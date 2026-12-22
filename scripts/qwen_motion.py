#!/usr/bin/env python3
"""Generate Kimodo motion (or a reusable F32 embedding) using the published Qwen adapter."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile

from tokenizers import Tokenizer


EMBEDDING_BYTES = 4096 * 4
MAX_BATCH = 256
MAX_PROMPT_LINE_BYTES = 65536
DEFAULT_BATCH_TIMEOUT = 900


def load_tokenizer(tokenizer_file):
    payload = tokenizer_file.read_bytes()
    if hashlib.sha256(payload).hexdigest() != "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a":
        raise ValueError("expected the pinned Qwen3-Embedding-0.6B tokenizer.json")
    tokenizer = Tokenizer.from_str(payload.decode("utf8"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=256, direction="right")
    return tokenizer


def encode_prompt(tokenizer, text):
    return tokenizer.encode(text).ids if text.strip() else []


def prompt_tokens(tokenizer_file, text):
    return encode_prompt(load_tokenizer(tokenizer_file), text)


def request_for(ids):
    return ",".join(map(str, ids))


def checked_embedding(payload):
    if len(payload) != EMBEDDING_BYTES:
        raise ValueError("encoder did not produce exactly 4096 F32 values")
    if not all(map(math.isfinite, struct.unpack("<4096f", payload))):
        raise ValueError("encoder produced a non-finite embedding")


def finite_stream(path):
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            if not all(math.isfinite(v) for (v,) in struct.iter_unpack("<f", chunk)):
                return False
    return True


def windows_runtime_env(bin_dir):
    if os.name != "nt" or bin_dir is None:
        return None
    env = os.environ.copy()
    runtime_dir = bin_dir.resolve() / "bin"
    # The standard CMake build places GGML DLLs in this child directory.
    if runtime_dir.is_dir():
        env["PATH"] = os.pathsep.join(filter(None, (str(runtime_dir), env.get("PATH", ""))))
    return env


def stage_batch(prompt_file, tokenizer, requests):
    count = 0
    with prompt_file.open("rb") as source:
        while line := source.readline(MAX_PROMPT_LINE_BYTES + 2):
            payload = line.removesuffix(b"\n")
            if line.endswith(b"\n"):
                payload = payload.removesuffix(b"\r")
            if len(payload) > MAX_PROMPT_LINE_BYTES:
                raise ValueError("prompt JSONL line exceeds 65536 bytes")
            if count >= MAX_BATCH:
                raise ValueError("prompt JSONL exceeds 256 prompts")
            text = json.loads(payload.decode("utf8"))
            if not isinstance(text, str):
                raise ValueError("each prompt JSONL line must contain a quoted JSON string")
            requests.write((request_for(encode_prompt(tokenizer, text)) + "\n").encode("ascii"))
            count += 1
    if count == 0:
        raise ValueError("prompt JSONL must contain at least one quoted prompt")
    requests.seek(0)
    return count


def publish_outputs(candidates, destination):
    destination.mkdir()
    linked = []
    try:
        for candidate in candidates:
            dest = destination / candidate.name
            os.link(candidate, dest)
            linked.append(dest)
    except BaseException:
        for dest in linked:
            dest.unlink()
        destination.rmdir()
        raise


def batch_embeddings(encoder, weights, tokenizer, prompt_file, output, timeout, *, child_env=None, child_cwd=None):
    with TemporaryDirectory(dir=output.parent) as stage, TemporaryFile() as requests, TemporaryFile() as responses:
        count = stage_batch(prompt_file, tokenizer, requests)
        # Real files avoid pipe backpressure while either side writes its half of the batch.
        subprocess.run([encoder, str(weights.resolve()), "--stdio"], stdin=requests,
                       stdout=responses, check=True, timeout=timeout, env=child_env, cwd=child_cwd)
        responses.seek(0)
        candidates = []
        for i in range(count):
            payload = responses.read(EMBEDDING_BYTES)
            checked_embedding(payload)
            candidate = Path(stage) / f"{i+1:04d}.f32"
            candidate.write_bytes(payload)
            candidates.append(candidate)
        if responses.read(1):
            raise ValueError("encoder returned unexpected trailing bytes")
        publish_outputs(candidates, output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, type=Path, help="directory with the pinned tokenizer.json")
    ap.add_argument("--weights", required=True, type=Path, help="converted Qwen+adapter GGUF")
    ap.add_argument("--bin-dir", type=Path, help="directory of the native executables (default: PATH)")
    prompt = ap.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt-file", type=Path, help="raw UTF-8 prompt; no chat template")
    prompt.add_argument("--prompt-jsonl", type=Path, help="one quoted UTF-8 prompt per line (embedding-only)")
    ap.add_argument("--output", required=True, type=Path, help="new motion directory or a new .f32 for --embedding-only")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--motion", type=Path, help="motion GGUF for seeded generation")
    mode.add_argument("--embedding-only", action="store_true", help="stop after encoding the prompt")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-timeout", type=float, default=DEFAULT_BATCH_TIMEOUT,
                    help="resident worker deadline in seconds (default: 900)")
    args = ap.parse_args()
    if not 1 <= args.frames <= 10000 or not 1 <= args.steps <= 1000 or not 0 <= args.seed < 2**64:
        ap.error("expected 1..10000 frames, 1..1000 steps and a uint64 seed")
    if not math.isfinite(args.batch_timeout) or args.batch_timeout <= 0:
        ap.error("--batch-timeout must be positive and finite")
    if not args.prompt_jsonl and args.batch_timeout != DEFAULT_BATCH_TIMEOUT:
        ap.error("--batch-timeout requires --prompt-jsonl")
    if args.prompt_jsonl and not args.embedding_only:
        ap.error("--prompt-jsonl requires --embedding-only")
    if args.output.exists():
        ap.error(f"output exists: {args.output}")

    def executable(name):
        if args.bin_dir is None:
            return name
        filename = name + (".exe" if os.name == "nt" else "")
        path = (args.bin_dir.resolve() / filename)
        if not path.is_file():
            ap.error(f"--bin-dir does not contain {filename}: {path.parent}")
        return str(path)

    encoder = executable("kmd-qwen-encode-ids")
    generator = None if args.embedding_only else executable("kmd-generate")
    child_env = windows_runtime_env(args.bin_dir)
    child_cwd = args.bin_dir.resolve() if child_env is not None else None
    if args.prompt_jsonl:
        batch_embeddings(encoder, args.weights, load_tokenizer(args.base / "tokenizer.json"),
                         args.prompt_jsonl, args.output, args.batch_timeout,
                         child_env=child_env, child_cwd=child_cwd)
        return
    ids = prompt_tokens(args.base / "tokenizer.json", args.prompt_file.read_bytes().decode("utf8"))
    with TemporaryDirectory(dir=args.output.parent) as work:
        candidate = Path(work).resolve() / "embedding.f32"
        subprocess.run([encoder, str(args.weights.resolve()), request_for(ids), str(candidate)],
                       check=True, env=child_env, cwd=child_cwd)
        checked_embedding(candidate.read_bytes())
        if args.embedding_only:
            os.link(candidate, args.output)
            return
        motion_dir = candidate.parent / "motion"
        subprocess.run([generator, str(args.motion.resolve()), "--embedding", str(candidate),
                        str(args.frames), str(args.steps), str(args.seed), str(motion_dir)], check=True, env=child_env, cwd=child_cwd)
        streams = [motion_dir / name for name in ("root_positions.f32", "local_rotations_xyzw.f32")]
        if streams[0].stat().st_size != args.frames * 3 * 4:
            raise ValueError("incomplete root positions from motion sampler")
        rotations = streams[1].stat().st_size
        if rotations not in (args.frames * joints * 4 * 4 for joints in (22, 30, 34)):
            raise ValueError("unexpected frame or joint count in local rotations")
        if not all(finite_stream(stream) for stream in streams):
            raise ValueError("non-finite value in motion output")
        publish_outputs(streams, args.output)


if __name__ == "__main__":
    main()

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

from export_glb import check_joint_rotations

from qwen_motion_batch import MAX_MOTION_CLIPS, MAX_MOTION_BATCH_FRAMES, batch_motion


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


def stage_embeddings(encoder, weights, tokenizer, prompt_file, stage, timeout, *, child_env, child_cwd,
                     frames=None):
    with TemporaryFile() as requests, TemporaryFile() as responses:
        count = stage_batch(prompt_file, tokenizer, requests)
        if frames is not None and (count > MAX_MOTION_CLIPS or count * frames > MAX_MOTION_BATCH_FRAMES):
            raise ValueError("motion batch exceeds 64 clips or 9600 total frames")
        # Files avoid pipe backpressure. run() waits for the text worker before a motion model can load.
        subprocess.run([encoder, str(weights.resolve()), "--stdio"], stdin=requests,
                       stdout=responses, check=True, timeout=timeout, env=child_env, cwd=child_cwd)
        candidates = []
        responses.seek(0)
        for i in range(count):
            payload = responses.read(EMBEDDING_BYTES)
            checked_embedding(payload)
            candidate = stage / f"{i+1:04d}.f32"
            candidate.write_bytes(payload)
            candidates.append(candidate)
        if responses.read(1):
            raise ValueError("encoder returned unexpected trailing bytes")
        return candidates


def batch_embeddings(encoder, weights, tokenizer, prompt_file, output, timeout, *, child_env=None, child_cwd=None):
    with TemporaryDirectory(dir=output.parent) as stage:
        candidates = stage_embeddings(encoder, weights, tokenizer, prompt_file, Path(stage), timeout,
                                      child_env=child_env, child_cwd=child_cwd)
        publish_outputs(candidates, output)


def motion_streams(directory, frames, joints=None):
    streams = [directory / name for name in ("root_positions.f32", "local_rotations_xyzw.f32")]
    if streams[0].stat().st_size != frames * 3 * 4:
        raise ValueError("incomplete root positions from motion sampler")
    allowed = (22, 30, 34) if joints is None else (joints,)
    rotation_bytes = streams[1].stat().st_size
    if rotation_bytes not in (frames * j * 4 * 4 for j in allowed):
        raise ValueError("unexpected frame or joint count in local rotations")
    if not finite_stream(streams[0]):
        raise ValueError("non-finite root position")
    joint_count = rotation_bytes // (frames * 16)
    with streams[1].open("rb") as stream:
        first_rotation = 0
        for chunk in iter(lambda: stream.read(65536), b""):
            check_joint_rotations(chunk, joint_count, first_rotation)
            first_rotation += len(chunk) // 16
    return streams


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, type=Path, help="directory with the pinned tokenizer.json")
    ap.add_argument("--weights", required=True, type=Path, help="converted Qwen+adapter GGUF")
    ap.add_argument("--bin-dir", type=Path, help="directory of the native executables (default: PATH)")
    prompt = ap.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt-file", type=Path, help="raw UTF-8 prompt; no chat template")
    prompt.add_argument("--prompt-jsonl", type=Path, help="one quoted UTF-8 prompt per line")
    ap.add_argument("--output", required=True, type=Path, help="new output directory, or new .f32 for single --embedding-only")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--motion", type=Path, help="motion GGUF for seeded generation")
    mode.add_argument("--embedding-only", action="store_true", help="stop after encoding the prompt")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-timeout", type=float, default=DEFAULT_BATCH_TIMEOUT,
                    help="resident worker deadline in seconds (default: 900)")
    ap.add_argument("--backend", choices=("cpu", "vulkan"),
                    help="batch motion backend for both phases (default: cpu; Vulkan is strict)")
    ap.add_argument("--batch-threads", type=int, help="native CPU threads for batch motion (1..16, default: 4)")
    ap.add_argument("--glb", action="store_true", help="export a SOMA 30-joint proxy GLB for each clip")
    args = ap.parse_args()
    if not 1 <= args.frames <= 10000 or not 1 <= args.steps <= 1000 or not 0 <= args.seed < 2**64:
        ap.error("expected 1..10000 frames, 1..1000 steps and a uint64 seed")
    if not math.isfinite(args.batch_timeout) or args.batch_timeout <= 0:
        ap.error("--batch-timeout must be positive and finite")
    if not args.prompt_jsonl and args.batch_timeout != DEFAULT_BATCH_TIMEOUT:
        ap.error("--batch-timeout requires --prompt-jsonl")
    is_motion_batch = args.prompt_jsonl is not None and args.motion is not None
    if (args.backend is not None or args.batch_threads is not None or args.glb) and not is_motion_batch:
        ap.error("--backend, --batch-threads and --glb require --prompt-jsonl with --motion")
    if is_motion_batch:
        if not 2 <= args.frames <= 300 or not 1 <= args.steps <= 100:
            ap.error("motion batch needs 2..300 frames and 1..100 steps per clip")
        if args.batch_threads is None:
            args.batch_threads = 4
        if not 1 <= args.batch_threads <= 16:
            ap.error("motion batch requires --batch-threads in 1..16")
        if args.backend is None:
            args.backend = "cpu"
    if os.path.lexists(args.output):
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
        tokenizer = load_tokenizer(args.base / "tokenizer.json")
        if is_motion_batch:
            batch_motion(encoder, generator, tokenizer, args, child_env, child_cwd, stage_embeddings, motion_streams)
        else:
            batch_embeddings(encoder, args.weights, tokenizer, args.prompt_jsonl, args.output, args.batch_timeout,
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
        streams = motion_streams(motion_dir, args.frames)
        publish_outputs(streams, args.output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Measure native Qwen text encoding only, with fresh vs resident CPU workers."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from qwen_motion import EMBEDDING_BYTES, checked_embedding, encode_prompt, load_tokenizer, request_for

VERBS = ("walks", "runs", "jumps", "dances", "turns", "steps", "marches", "crouches", "waves", "sidesteps")
DESCRIPTIONS = (
    "A person {verb} forward.",
    "A person {verb} to the right, slows down, looks over their shoulder, and comes to a comfortable stop.",
    "一个人向左迈出两步，然后转身看向后方。 A second person {verb} in place while facing forward.",
    "A person {verb} toward a quiet doorway with their elbows bent. They hesitate, reach forward with the right hand, step back, inspect the floor near their feet, and settle their weight into a loose stance. Repeat the opening gesture but do not leave the starting area.",
    "A person {verb} across an empty practice space. First they stand tall with feet parallel, then pause to turn their head towards their left hand. They take two careful steps, bend at the knees as if to inspect a low ledge, and straighten just enough to reach a raised handle. They slowly rotate away from it, glance over the shoulder, and put their weight back on the lead foot. After a short pause they repeat the first two steps in reverse, settle into a steady stance with both feet on the ground, and remain facing the same direction without any additional gesture.",
)
PHASE = re.compile(rb"^profile qwen\.(load|encode)(?: tokens=\d+)? ms=([\d.]+)$", re.M)


def trial(exe, bundle, requests, env, resident):
    phase = {"load": [], "encode": []}
    rss_values = []

    def call(argv, raw=None):
        with tempfile.TemporaryFile() as requests, tempfile.TemporaryFile() as responses, tempfile.TemporaryFile() as logs:
            requests.write(raw or b"")
            requests.seek(0)
            if hasattr(os, "wait4"):
                with subprocess.Popen(argv, stdin=requests, stdout=responses, stderr=logs, env=env) as child:
                    _, status, usage = os.wait4(child.pid, 0)
                    child.returncode = os.waitstatus_to_exitcode(status)
                rss_values.append(usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024)
                code = child.returncode
            else:
                code = subprocess.run(argv, stdin=requests, stdout=responses, stderr=logs, env=env).returncode
            logs.seek(0)
            stderr = logs.read()
            if code:
                raise subprocess.CalledProcessError(code, argv, stderr=stderr)
            for stage, value in PHASE.findall(stderr):
                phase[stage.decode()].append(float(value) / 1000)
            responses.seek(0)
            return responses.read()

    t0 = time.perf_counter()
    if resident:
        payload = call([exe, bundle, "--stdio"], ("\n".join(requests) + "\n").encode("ascii"))
    else:
        with tempfile.TemporaryDirectory() as d:
            outputs = []
            for i, ids in enumerate(requests):
                path = Path(d)/f"{i}.f32"
                call([exe, bundle, ids, path])
                outputs.append(path.read_bytes())
        payload = b"".join(outputs)
    wall = time.perf_counter() - t0
    if len(phase["load"]) != (1 if resident else len(requests)) or len(phase["encode"]) != len(requests):
        raise ValueError("bad profile: expected real work for every nonempty prompt")
    if len(payload) != len(requests) * EMBEDDING_BYTES:
        raise ValueError("response size mismatch")
    for i in range(len(requests)):
        checked_embedding(payload[i*EMBEDDING_BYTES:(i+1)*EMBEDDING_BYTES])
    encode = sorted(phase["encode"])
    return payload, {"wall_s": wall, "loads": len(phase["load"]), "weight_load_s": sum(phase["load"]),
                     "encode_s": sum(encode), "encode_p50_s": statistics.median(encode),
                     "encode_p95_s": encode[math.ceil(len(encode)*0.95)-1],
                     "peak_child_rss_bytes": max(rss_values, default=None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--counts", nargs="+", type=int, choices=(1,10,50), default=(1,10,50))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1 or args.repetitions < 1:
        parser.error("threads and repetitions must be positive")
    env = os.environ | {"KIMODO_BACKEND": "cpu", "KIMODO_THREADS": str(args.threads), "KIMODO_PROFILE": "1"}
    start = time.perf_counter()
    tok = load_tokenizer(args.tokenizer)
    prompts = [DESCRIPTIONS[(i + j) % len(DESCRIPTIONS)].format(verb=verb)
               for j in range(len(DESCRIPTIONS)) for i, verb in enumerate(VERBS)]
    tokens = [encode_prompt(tok, text) for text in prompts]
    requests = list(map(request_for, tokens))
    if len(set(requests)) != 50 or not all(requests):
        raise ValueError("expected 50 distinct nonempty tokenized prompts")
    print(json.dumps({"phase": "tokenization", "all_50_s": time.perf_counter()-start}), flush=True)
    # Warm only the weight file's OS cache. Both paths still create new binaries/worker processes.
    with args.weights.open("rb") as stream:
        for _ in iter(lambda: stream.read(4 << 20), b""):
            pass
    exe, bundle = args.binary.resolve(), args.weights.resolve()
    for n in args.counts:
        for repeat in range(args.repetitions):
            order = (True, False) if (repeat + (n == 10)) % 2 else (False, True)
            first, a = trial(exe, bundle, requests[:n], env, order[0])
            second, b = trial(exe, bundle, requests[:n], env, order[1])
            if first != second:
                raise ValueError("worker embeddings differ from the one-process-per-prompt baseline")
            fresh, resident = (b,a) if order[0] else (a,b)
            print(json.dumps({"prompts": n, "repeat": repeat+1, "fresh": fresh, "resident": resident,
                              "min_tokens": min(map(len, tokens[:n])), "max_tokens": max(map(len, tokens[:n])),
                              "wall_speedup": fresh["wall_s"]/resident["wall_s"], "byte_identical": True}), flush=True)


if __name__ == "__main__":
    main()

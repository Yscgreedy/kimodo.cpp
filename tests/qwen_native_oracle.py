#!/usr/bin/env python3
"""Check native Qwen against complete local golden suites; never download weights or fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

CORE = {"walk", "jump", "mixed", "unicode_nfc", "unicode_nfd", "empty", "whitespace", "special", "limit"}


def load_oracle(path):
    record = json.loads((path / "manifest.json").read_text())
    settings = record["settings"]
    if not (settings.get("source_sha256") == "347a008eea2879569e697bfab3681e85070dd32814d8f4b5326c4ea4ea833dfc"
            or settings.get("reference_git") == "9d78389a1478e1e622adf80adf9448e449cb5973"):
        raise ValueError("oracle does not identify the pinned reference implementation")
    cases = record["cases"]
    if not CORE.issubset(cases):
        raise ValueError(f"incomplete oracle, missing {sorted(CORE-set(cases))}")
    if record["settings"]["dtype"] not in {"float32", "bfloat16"}:
        raise ValueError("unsupported oracle dtype")
    if cases["empty"]["prompt"] or cases["whitespace"]["prompt"].strip():
        raise ValueError("blank controls missing")
    for name in CORE - {"empty", "whitespace"}:
        if not cases[name]["prompt"].strip() or not cases[name]["ids"] or cases[name]["ids"][-1] != 151643:
            raise ValueError(f"{name}: expected nonblank prompt and tokenizer EOS")
    if len(cases["limit"]["ids"]) != 256:
        raise ValueError("length-limit control must reach 256 tokens")
    for name, item in cases.items():
        if not name.replace("_", "").isalnum():
            raise ValueError("invalid case name")
        payload = (path / (name + ".f32")).read_bytes()
        if len(payload) != 16384 or hashlib.sha256(payload).hexdigest() != item["sha256"]:
            raise ValueError(f"{name}: incomplete or unbound golden data")
    return record


def compare(name, sample, expected, dtype, blank):
    if sample.shape != (4096,) or expected.shape != (4096,) or not np.isfinite(sample).all() or not np.isfinite(expected).all():
        raise ValueError(f"{name}: invalid embedding")
    if blank:
        if np.count_nonzero(sample) or np.count_nonzero(expected):
            raise ValueError(f"{name}: expected exact zeros")
        print(f"{dtype} {name}: zero")
        return
    rel = np.linalg.norm(sample - expected) / np.linalg.norm(expected)
    cos = np.dot(sample, expected) / (np.linalg.norm(sample) * np.linalg.norm(expected))
    min_cos, max_rel = (0.999, 0.025) if dtype == "bfloat16" else (0.99999, 0.002)
    print(f"{dtype} {name}: cosine={cos:.8f}, relL2={rel:.6f}, maxAbs={np.max(np.abs(sample-expected)):.6f}", flush=True)
    if not (cos >= min_cos and rel <= max_rel):
        raise ValueError(f"{name}: numerical mismatch")


def check(binary, weights, oracles):
    records = [load_oracle(path) for path in oracles]
    cases = records[0]["cases"]
    with tempfile.TemporaryDirectory() as temp:
        for name, item in cases.items():
            blank = not item["prompt"].strip()
            ids = [] if blank else item["ids"]
            dest = Path(temp) / (name + ".f32")
            subprocess.run([binary, weights, ",".join(map(str, ids)), dest], check=True)
            sample = np.fromfile(dest, dtype="<f4").astype(np.float64)
            for path, record in zip(oracles, records):
                other = record["cases"][name]
                if (other["prompt"], other["ids"]) != (item["prompt"], item["ids"]):
                    raise ValueError(f"{name}: mismatch between oracle prompts or tokenization")
                expected = np.fromfile(path / dest.name, dtype="<f4").astype(np.float64)
                compare(name, sample, expected, record["settings"]["dtype"], blank)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--oracle", required=True, action="append", type=Path)
    a = p.parse_args()
    check(a.binary.resolve(), a.weights.resolve(), a.oracle)

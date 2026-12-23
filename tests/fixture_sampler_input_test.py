"""Exercise the real historical sampler executable without model assets."""
from pathlib import Path
from struct import pack
import subprocess
import sys
from tempfile import TemporaryDirectory


def f32(values):
    return pack(f"={len(values)}f", *values)


def verify(sampler):
    root = [1.0] * 5 + [2.0] * 5 + [3.0] * 5
    body = [3.0] * 268 + [4.0] * 268 + [5.0] * 268
    expected = [-3.0] * 5 + [-1.0] * 268
    cases = {
        "valid": (f32(root), f32(body), f32(expected), 0),
        "different golden": (f32(root), f32(body), f32([0.0] + expected[1:]), 1),
        "empty": (b"", b"", b"", 1),
        "truncated": (f32(root), f32(body)[:-1], f32(expected), 1),
        "NaN prediction input": (f32([float("nan")] + root[1:]), f32(body), f32(expected), 1),
        "NaN golden": (f32(root), f32(body), f32([float("nan")] + expected[1:]), 1),
        "infinite golden": (f32(root), f32(body), f32([float("inf")] + expected[1:]), 1),
        "arithmetic overflow": (f32([3.4e38] + root[1:]), f32(body), f32(expected), 1),
    }
    with TemporaryDirectory(prefix="kimodo-sampler-input-") as directory:
        for name, (roots, bodies, oracle, status) in cases.items():
            for filename, payload in (
                ("root_output.f32", roots),
                ("body_output.f32", bodies),
                ("sampling_output_0.f32", oracle),
            ):
                (Path(directory) / filename).write_bytes(payload)
            result = subprocess.run([sampler, directory], capture_output=True, text=True, timeout=10)
            if result.returncode != status:
                raise RuntimeError(f"{name}: expected exit {status}, got {result.returncode}\n"
                                   f"{result.stdout}{result.stderr}")


if __name__ == "__main__":
    verify(sys.argv[1])

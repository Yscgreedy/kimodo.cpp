"""Exercise both CFG layouts in the native replay CLI, including motion decode."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import struct
import sys
import tempfile


def verify(sampler, model, embedding, noise, frames, steps):
    with tempfile.TemporaryDirectory(prefix="kimodo-cfg-") as directory:
        outputs = []
        for enabled, rows in (("0", "3"), ("1", "2")):
            output = Path(directory) / enabled
            run = subprocess.run(
                [sampler, model, embedding, noise, frames, steps, output],
                env={**os.environ, "KIMODO_MOTION_TEXT_ONLY_CFG": enabled, "KIMODO_PROFILE": "1"},
                check=True, stderr=subprocess.PIPE, text=True,
            )
            if re.findall(r"^profile motion\.cfg rows=(\d+)$", run.stderr, re.MULTILINE) != [rows] * int(steps):
                raise RuntimeError(f"expected {steps} diffusion steps with {rows} CFG rows")
            outputs.append(output)
        skeleton = json.loads((outputs[0] / "skeleton.json").read_text())
        count = int(frames)
        joints = len(skeleton["names"])
        if skeleton["frames"] != count or joints == 0 or len(skeleton["parents"]) != joints:
            raise RuntimeError("invalid skeleton or frame count")
        counts = {"sampling_final_state.f32": count * (9 + 12 * joints),
                  "root_positions.f32": count * 3, "local_rotations_xyzw.f32": count * joints * 4}
        for name in (*counts, "skeleton.json"):
            reference = (outputs[0] / name).read_bytes()
            if name in counts and (len(reference) != counts[name] * 4 or not all(
                math.isfinite(value) for (value,) in struct.iter_unpack("=f", reference)
            )):
                raise RuntimeError(f"invalid dimensions or nonfinite {name}")
            if not reference or reference != (outputs[1] / name).read_bytes():
                raise RuntimeError(f"compact CFG changed {name}")


if __name__ == "__main__":
    verify(*sys.argv[1:])

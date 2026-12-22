"""Verify compound BVH rotations by replaying the serialized channel order."""
import contextlib
import io
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_bvh import convert_motion_to_bvh, quat_to_euler_zxy


def multiply(a, b):
    x, y, z, w = a
    i, j, k, r = b
    return (w*i + x*r + y*k - z*j, w*j - x*k + y*r + z*i,
            w*k + x*j - y*i + z*r, w*r - x*i - y*j - z*k)


def axis(index, angle):
    half = math.radians(angle) / 2
    return tuple(math.sin(half) if i == index else 0.0 for i in range(3)) + (math.cos(half),)


def replay(z, x, y):
    return multiply(multiply(axis(2, z), axis(0, x)), axis(1, y))


def distance_up_to_sign(a, b):
    a = [v / math.hypot(*a) for v in a]
    return min(math.dist(a, b), math.dist(a, [-v for v in b]))


class BVHExport(unittest.TestCase):
    def test_reconstructs_input_orientations_in_declared_channel_order(self):
        for x in (-150, -90.000001, -90, -89.999999, -30, 0, 45, 89.999999, 90, 90.000001, 150):
            for z, y in ((23, -77), (-155, 94), (0, 0)):
                q = replay(z, x, y)
                for scale in (1, -1, 1.0003):
                    with self.subTest(angles=(z,x,y), scale=scale):
                        raw = [v * scale for v in q]
                        self.assertLess(distance_up_to_sign(raw, replay(*quat_to_euler_zxy(*raw))), 2e-8)

    def test_serialized_root_and_joint_match_native_rotations(self):
        with tempfile.TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()):
            root = Path(path)
            (root / "root_positions.f32").write_bytes(struct.pack("<3f", 1, 2, 3))
            first, second = replay(-36, 41, 73), replay(89, -57, 28)
            quats = [first, second] + [(0, 0, 0, 1)] * 28
            (root / "local_rotations_xyzw.f32").write_bytes(b"".join(struct.pack("<4f", *q) for q in quats))
            dest = root / "motion.bvh"
            convert_motion_to_bvh(root, dest)
            data = dest.read_text()
            self.assertIn("CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation", data)
            self.assertIn("CHANNELS 3 Zrotation Xrotation Yrotation", data)
            row = [float(s) for s in data.splitlines()[-1].split()]
            self.assertEqual(row[:3], [100, 200, 300])
            self.assertEqual(len(row), 3 + len(quats) * 3)
            for j, q in enumerate(quats):
                self.assertLess(distance_up_to_sign(q, replay(*row[3+3*j:6+3*j])), 2e-6)

    def test_invalid_rotation_fails(self):
        for w in (0, 2, math.inf, math.nan):
            with self.subTest(w=w), self.assertRaises(ValueError):
                quat_to_euler_zxy(0, 0, 0, w)


if __name__ == "__main__":
    unittest.main()

"""Standalone SOMA proxy exporter: reject malformed input, preserve unit rotations."""
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class ExportMotion(unittest.TestCase):
    def test_standalone_motion_contract(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "export_glb.py"
        unit = struct.pack("<4f", 0, 0, 0, -1)
        frames = 140  # includes more than 4,096 rotations
        roots = bytes(frames * 12)
        rotations = unit * (frames * 30)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            destination = directory / "standalone.glb"
            args = [sys.executable, str(script), "--motion-dir", str(directory), "--output", str(destination)]
            for name, positions, poses, flags, message in [
                ("zero", roots, rotations[:-16] + bytes(16), [], "frame 139 joint 29"),
                ("scaled", roots, rotations[:-4] + struct.pack("<f", -0.99), [], "frame 139 joint 29"),
                ("nan", roots, rotations[:-4] + struct.pack("<f", float("nan")), [], "frame 139 joint 29"),
                ("root", roots[:-4] + struct.pack("<f", float("inf")), rotations, [], "non-finite root position"),
                ("partial", roots, rotations[:-1], [], "incomplete motion streams"),
                ("empty", b"", b"", [], "incomplete motion streams"),
                ("fps", roots, rotations, ["--fps", "nan"], "fps must be positive and finite"),
                ("tiny_step", roots, rotations, ["--fps", "1e60"], "strictly increasing"),
                ("overflow_step", roots, rotations, ["--fps", "1e-40"], "float32 range"),
                ("unit", roots, rotations, [], ""),
            ]:
                with self.subTest(name=name):
                    (directory / "root_positions.f32").write_bytes(positions)
                    (directory / "local_rotations_xyzw.f32").write_bytes(poses)
                    rc = subprocess.run(args + flags, capture_output=True, text=True)
                    if message:
                        self.assertNotEqual(rc.returncode, 0)
                        self.assertIn(message, rc.stderr)
                        self.assertFalse(destination.exists())
                    else:
                        self.assertEqual(rc.returncode, 0, rc.stderr)
                        self.assertEqual(destination.read_bytes()[:4], b"glTF")


if __name__ == "__main__":
    unittest.main()

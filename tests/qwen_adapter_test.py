"""Offline integration checks. Requires pinned local files; never fetches models."""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import qwen_motion as qwen


class QwenAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.prompt = self.dir / "prompt.txt"
        self.prompt.write_text("A person walks forward.")
        self.output = self.dir / "result.f32"

    def run_cli(self, base, *options):
        return subprocess.run([sys.executable, str(SCRIPTS / "qwen_motion.py"), "--base", str(base),
                               "--prompt-file", str(self.prompt), "--output", str(self.output), *options],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def test_windows_runtime_env_precedes_global_path_for_children_only(self):
        root = self.dir
        runtime_dir = root / "bin"
        before = os.environ.get("PATH", "")
        with patch.object(os, "name", "nt"):
            no_bin = qwen.windows_runtime_env(root)
            runtime_dir.mkdir()
            env = qwen.windows_runtime_env(root)
        self.assertEqual(no_bin.get("PATH", ""), before)
        self.assertEqual(env["PATH"].split(os.pathsep)[0], str(runtime_dir.resolve()))
        self.assertEqual(os.environ.get("PATH", ""), before)
        with patch.object(os, "name", "posix"):
            self.assertIsNone(qwen.windows_runtime_env(root))

    def test_missing_executable_dir_does_not_search_path(self):
        result = self.run_cli(self.dir, "--weights", "unused.gguf", "--embedding-only",
                              "--bin-dir", str(self.dir))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--bin-dir does not contain", result.stderr)
        self.assertFalse(self.output.exists())

    def test_foreign_tokenizer(self):
        (self.dir / "tokenizer.json").write_text("{}")
        result = self.run_cli(self.dir, "--weights", "unused.gguf", "--embedding-only")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pinned", result.stderr)
        self.assertFalse(self.output.exists())

    def test_no_overwrite(self):
        self.output.write_bytes(b"keep me")
        result = self.run_cli(self.dir, "--weights", "unused", "--embedding-only")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.output.read_bytes(), b"keep me")

    def test_bad_native_result_is_not_published(self):
        for payload in (b"", struct.pack("<f", float("nan")) * 4096):
            with self.subTest(size=len(payload)):
                with patch.object(qwen, "prompt_tokens", return_value=[32]), patch.object(
                        qwen.subprocess, "run", side_effect=lambda args, check, env, cwd: Path(args[-1]).write_bytes(payload)):
                    with patch.object(sys, "argv", ["encode", "--base", str(self.dir), "--weights", "x", "--embedding-only",
                                                    "--prompt-file", str(self.prompt), "--output", str(self.output)]):
                        with self.assertRaises(ValueError):
                            qwen.main()
                self.assertFalse(self.output.exists())

    def run_motion(self, joints=30, root_value=0., last_w=1.):
        def invoke(args, check, env, cwd):
            out = Path(args[-1])
            if args[0] == "kmd-qwen-encode-ids":
                out.write_bytes(bytes(4096 * 4))
                return
            out.mkdir()
            (out / "root_positions.f32").write_bytes(struct.pack("<f", root_value) * 6)
            unit = struct.pack("<4f", 0, 0, 0, 1)
            last = struct.pack("<4f", 0, 0, 0, last_w)
            (out / "local_rotations_xyzw.f32").write_bytes(unit * (2 * joints - 1) + last)
        argv = ["encode", "--base", str(self.dir), "--weights", "x", "--motion", "m",
                "--prompt-file", str(self.prompt), "--output", str(self.output), "--frames", "2"]
        with patch.object(qwen, "prompt_tokens", return_value=[32]), patch.object(
                qwen.subprocess, "run", side_effect=invoke), patch.object(sys, "argv", argv):
            qwen.main()

    def test_invalid_motion_not_published(self):
        for kwargs in ({"joints": 1}, {"root_value": float("inf")}, {"last_w": 0.}, {"last_w": 1.01}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_motion(**kwargs)
            self.assertFalse(self.output.exists())

    def test_chunk_boundary_preserves_rotation_index_and_sign(self):
        joints, frames = 34, 121
        count = joints * frames
        self.assertGreater(count, 4096)
        (self.dir / "root_positions.f32").write_bytes(bytes(frames * 12))
        path = self.dir / "local_rotations_xyzw.f32"
        almost_unit = struct.pack("<4f", 0, 0, 0, -1.0005)
        original = almost_unit * count
        path.write_bytes(original)
        self.assertEqual(qwen.motion_streams(self.dir, frames, joints)[1], path)
        self.assertEqual(path.read_bytes(), original)
        path.write_bytes(original[:-16] + bytes(16))
        with self.assertRaisesRegex(ValueError, "frame 120 joint 33"):
            qwen.motion_streams(self.dir, frames, joints)

    def test_partial_motion_publish_can_retry(self):
        link = os.link
        def fail_second(source, dest):
            if source.name.startswith("local_"):
                raise OSError("cannot link second stream")
            return link(source, dest)
        with patch.object(qwen.os, "link", side_effect=fail_second), self.assertRaises(OSError):
            self.run_motion()
        self.assertFalse(self.output.exists())
        self.run_motion()
        self.assertEqual(sorted(p.name for p in self.output.iterdir()),
                         ["local_rotations_xyzw.f32", "root_positions.f32"])

    @unittest.skipUnless(os.getenv("KIMODO_QWEN_BASE"), "local tokenizer not provided")
    def test_official_tokenizer(self):
        vocab = Path(os.environ["KIMODO_QWEN_BASE"]) / "tokenizer.json"
        self.assertEqual(qwen.prompt_tokens(vocab, "A person walks forward."), [32,1697,22479,4637,13,151643])
        self.assertEqual(qwen.prompt_tokens(vocab, " \t\u2003\r\n"), [])
        self.assertEqual(qwen.prompt_tokens(vocab, " x" * 400), [856] * 255 + [151643])


if __name__ == "__main__":
    unittest.main()

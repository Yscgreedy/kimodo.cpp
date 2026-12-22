"""Cloud/Windows portable coverage for the two-step Qwen batch launcher."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_motion as qwen
import qwen_motion_batch as batch


class FakeTokenizer:
    def encode(self, text):
        return type("Tokens", (), {"ids": [len(text), 151643]})()


class IntegrationBatch(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="qwen unified ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.inputs = self.root / "输入 prompts.jsonl"
        self.inputs.write_text('"walk"\n"向左转"\n', encoding="utf8")
        self.output = self.root / "finished"
        self.calls = []
        self.args = ["qwen_motion.py", "--base", str(self.root), "--weights", "relative Qwen.gguf",
                     "--motion", "relative SOMA.gguf", "--prompt-jsonl", str(self.inputs),
                     "--output", str(self.output), "--frames", "30", "--steps", "4",
                     "--seed", str(2**64-1), "--batch-timeout", "5", "--batch-threads", "3"]

    def invoke(self, *extra, faults=()):
        def step(cmd, *, stdin, stdout, env, **options):
            stage = cmd[0]
            self.calls.append((stage, env["KIMODO_BACKEND"], env["KIMODO_THREADS"], options["timeout"]))
            lines = stdin.read().splitlines()
            if stage == "kmd-qwen-encode-ids":
                self.assertEqual(cmd[2], "--stdio")
                self.assertTrue(Path(cmd[1]).is_absolute())
                self.assertEqual(lines, [b"4,151643", b"3,151643"])
                for i in range(len(lines)):
                    stdout.write(struct.pack("<4096f", *([i+1.0]*4096)))
                return
            self.assertEqual(cmd[1], "--embedding-batch")
            self.assertTrue(Path(cmd[2]).is_absolute())
            self.assertEqual(len(lines), 2)
            for i, line in enumerate(lines):
                embedding, frames, steps, seed, leaf = line.decode("utf8").split("\t")
                self.assertEqual((frames,steps,seed),("30","4",str(2**64-1)))
                self.assertEqual(Path(embedding).read_bytes(), struct.pack("<4096f",*([i+1.0]*4096)))
                target = Path(leaf)
                self.assertNotEqual(target.parent, self.output)
                target.mkdir()
                if "missing" not in faults:
                    (target/"root_positions.f32").write_bytes(bytes(30*3*4))
                rot=struct.pack("<4f", 0, 0, 0, 1) * (30*30)
                if i == 1 and "nonunit" in faults:
                    rot = rot[:-16] + bytes(16)
                if i == 1 and "nan" in faults:
                    rot=struct.pack("<f",float("nan"))+rot[4:]
                (target/"local_rotations_xyzw.f32").write_bytes(rot)
                if i == 1 and "late_err" in faults:
                    stdout.write(b"ERR\tfailed even with 0 exit status\n")
                elif i == 1 and "truncated" in faults:
                    stdout.write(b"OK\t30")
                else:
                    stdout.write(b"OK\t30\t30\r\n")
            if "extra" in faults:
                stdout.write(b"OK\t30\t30\r\n")
            if "timeout" in faults:
                raise subprocess.TimeoutExpired(cmd, options["timeout"])
        with patch.object(sys, "argv", self.args + list(extra)), patch.object(
                qwen, "load_tokenizer", return_value=FakeTokenizer()), patch.object(
                qwen.subprocess, "run", side_effect=step):
            qwen.main()

    def test_order_phase_backend_and_glb(self):
        self.invoke("--backend", "vulkan", "--glb")
        self.assertEqual(self.calls,[("kmd-qwen-encode-ids","vulkan","3",5),("kmd-generate","vulkan-strict","3",5)])
        result=json.loads((self.output/"manifest.json").read_text())
        self.assertEqual(result["clips"],["0001","0002"])
        self.assertEqual(result["seed_per_clip"],str(2**64-1))
        self.assertTrue(result["proxy_glb"])
        for dir in result["clips"]:
            magic,ver,total,num,kind=struct.unpack_from("<4sIIII",(self.output/dir/"animation.glb").read_bytes())
            self.assertEqual((magic,ver,kind),(b"glTF",2,0x4e4f534a))

    def test_batch_default_overrides_parent_backend(self):
        with patch.dict(os.environ, {"KIMODO_BACKEND":"vulkan"}):
            self.invoke()
        self.assertEqual([backend for _,backend,*_ in self.calls],["cpu","cpu"])

    def test_no_publish_on_late_failure(self):
        for err, faults in ((ValueError,["late_err"]), (ValueError,["truncated"]), (ValueError,["extra"]),
                            (ValueError,["nan"]), (FileNotFoundError,["missing"]), (subprocess.TimeoutExpired,["timeout"])):
            with self.subTest(faults=faults), self.assertRaises(err):
                self.invoke(faults=faults)
            self.assertFalse(self.output.exists())

    def test_last_clip_nonunit_rotation_blocks_all_publication(self):
        for flags in ([], ["--glb"]):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "frame 29 joint 29"):
                self.invoke(*flags, faults=["nonunit"])
            self.assertFalse(self.output.exists())

    def test_failed_glb_never_claims_success(self):
        import export_glb
        output=io.StringIO()
        with redirect_stdout(output), patch.object(
                export_glb,"convert_motion_to_glb",side_effect=OSError("disk write failed")), self.assertRaises(OSError):
            self.invoke("--glb")
        self.assertFalse(self.output.exists())
        self.assertEqual(output.getvalue(),"")

    def test_existing_destination_never_modified(self):
        self.output.mkdir()
        flag=self.output/"keep"
        flag.write_text("old")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.invoke()
        self.assertEqual(flag.read_text(),"old")
        self.assertFalse(self.calls)

    def test_caps_and_tsv_check(self):
        for n,frames in ((65,30),(33,300)):
            with self.subTest(n=n,frames=frames):
                self.inputs.write_text('"walk"\n'*n)
                with self.assertRaises(ValueError):
                    self.invoke("--frames",str(frames))
                self.assertFalse(self.output.exists())
                self.assertFalse(self.calls)
        with self.assertRaises(ValueError):
            batch.motion_record(Path("invalid\tname"),30,4,0,Path("x"))

    def test_interrupt_after_manifest_commit_keeps_clip_files(self):
        source=self.root/"staged"
        source.mkdir()
        clip=source/"clip.f32"
        manifest=source/"manifest.json"
        clip.write_bytes(b"done")
        manifest.write_text("{}")
        link=os.link
        def interrupt_after_link(source,destination):
            link(source,destination)
            if source==manifest:
                raise KeyboardInterrupt()
        with patch.object(batch.os,"link",side_effect=interrupt_after_link), self.assertRaises(KeyboardInterrupt):
            batch.publish_motion_batch(self.output,[(source,[clip])],manifest)
        self.assertTrue((self.output/"manifest.json").samefile(manifest))
        self.assertEqual((self.output/"staged/clip.f32").read_bytes(), b"done")

    def test_publish_rolls_back_owned_files(self):
        source=self.root/"staged"
        source.mkdir()
        first=source/"a"; second=source/"b"; manifest=source/"manifest.json"
        for file in (first,second,manifest): file.touch()
        link=os.link
        def fail(source,destination):
            if source==second: raise OSError("simulated link failure")
            link(source,destination)
        with patch.object(batch.os,"link",side_effect=fail), self.assertRaises(OSError):
            batch.publish_motion_batch(self.output,[(source,[first,second])],manifest)
        self.assertFalse(self.output.exists())
        self.assertTrue(first.exists() and second.exists())


if __name__ == "__main__":
    unittest.main()

"""Offline Qwen resident transport and prompt-batch checks."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_motion as qwen

BINARY = os.getenv("KIMODO_QWEN_RESIDENT_BINARY")
WEIGHTS = os.getenv("KIMODO_QWEN_RESIDENT_WEIGHTS")
BASE = os.getenv("KIMODO_QWEN_BASE")
SIZE = qwen.EMBEDDING_BYTES


class FakeTokenizer:
    def encode(self, text):
        return type("Tokens", (), {"ids": [len(text), 151643]})()


class Batch(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.prompts = self.root/"prompts.jsonl"
        self.prompts.write_text('"walk"\n"  "\n"run"\n', encoding="utf8")
        self.output = self.root/"embeddings"
        self.worker = self.root/"worker.py"

    def invoke(self, script, timeout=5):
        self.worker.write_text(script, encoding="utf8")
        qwen.batch_embeddings(sys.executable, self.worker, FakeTokenizer(), self.prompts, self.output, timeout)

    def test_order_from_binary_stream(self):
        self.prompts.write_bytes(b'"walk"\r\n"  "\n"run"')  # final newline optional for JSONL
        self.invoke(
            "import sys, struct\nfor line in sys.stdin.buffer:\n"
            " val=int(line.split(b',')[0]) if line.strip() else 0\n"
            " sys.stdout.buffer.write(struct.pack('<f', val)*4096)\n"
        )
        self.assertEqual(sorted(p.name for p in self.output.iterdir()), ["0001.f32","0002.f32","0003.f32"])
        for i, value in enumerate((4,0,3), 1):
            self.assertEqual((self.output/f"{i:04d}.f32").read_bytes(), struct.pack("<f", value)*4096)

    def test_invalid_prompts_never_publish(self):
        overlong = b'"walk"'.ljust(qwen.MAX_PROMPT_LINE_BYTES)+b'\r\r"run"\n'
        for payload in (b'', b'\n', b'["walk"]\n', b'null\n', b'"\xff"\n', b'"walk"\n'*257, overlong):
            with self.subTest(prefix=payload[:12]):
                self.prompts.write_bytes(payload)
                with self.assertRaises(ValueError):
                    self.invoke("raise SystemExit(77)")
                self.assertFalse(self.output.exists())

    def test_worker_failures_never_publish(self):
        for payload in ("bytes(2)", f"bytes({SIZE*3+1})", f"struct.pack('<f', float('inf')) * {SIZE*3//4}"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.invoke(f"import sys, struct; sys.stdout.buffer.write({payload})")
            self.assertFalse(self.output.exists())
        with self.assertRaises(subprocess.CalledProcessError):
            self.invoke(f"import sys; sys.stdout.buffer.write(bytes({SIZE*3})); raise SystemExit(1)")
        self.assertFalse(self.output.exists())

    def test_timeout_kills_and_waits_for_worker(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            self.invoke("import time; time.sleep(30)", timeout=0.35)
        self.assertFalse(self.output.exists())
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["prompts.jsonl","worker.py"])


@unittest.skipUnless(BINARY, "local native binary not provided")
class Protocol(unittest.TestCase):
    def call(self, data, bundle="missing.gguf"):
        env = os.environ | {"KIMODO_PROFILE":"1"}
        return subprocess.run([str(Path(BINARY).resolve()), bundle, "--stdio"], input=data,
                              capture_output=True, timeout=180, env=env)

    def test_eof_and_request_errors(self):
        proc = self.call(b"")
        self.assertEqual((proc.returncode,proc.stdout), (0,b""))
        for request in (b"32", b"32,\n", b",32\n", b"32,,1\n", b"32\x00\n", b"32\r2\n",
                        b"151669\n", b"-1\n", b" 32\n", b"0000001\n", b"1,"*256+b"1\n", b"0"*1792+b"\n"):
            with self.subTest(request=request[:14]):
                proc = self.call(request)
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(proc.stdout,b"")
                self.assertNotIn(b"profile qwen.load",proc.stderr)
        proc = self.call(b"32\n")
        self.assertNotEqual(proc.returncode,0)
        self.assertFalse(proc.stdout)

    @unittest.skipUnless(WEIGHTS and BASE, "local model or tokenizer not provided")
    def test_real_prompt_cli_order_and_original_output_parity(self):
        cases = ["", "A person walks forward.", "向左走，再转身。", " x"*300, "A person walks forward."]
        expected = []
        with TemporaryDirectory() as work:
            work = Path(work)
            out = work/"embeddings"
            prompt = work/"prompts.jsonl"
            token = qwen.load_tokenizer(Path(BASE)/"tokenizer.json")
            for i, text in enumerate(cases[:-1]):
                dest = work/f"{i}.f32"
                ids = qwen.request_for(qwen.encode_prompt(token, text))
                subprocess.run([str(Path(BINARY).resolve()),WEIGHTS,ids,str(dest)], check=True, timeout=120)
                expected.append(dest.read_bytes())
            expected.append(expected[1])
            self.assertEqual(expected[0], bytes(SIZE))
            self.assertEqual(len(set(expected)), 4)
            prompt.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in cases), encoding="utf8")
            launcher = Path(qwen.__file__).resolve()
            subprocess.run([sys.executable,str(launcher),"--base",BASE,"--weights",WEIGHTS,"--bin-dir",
                            str(Path(BINARY).resolve().parent),"--prompt-jsonl",str(prompt),
                            "--output",str(out),"--embedding-only"],check=True,timeout=180)
            self.assertEqual([f.read_bytes() for f in sorted(out.iterdir())],expected)
        proc = self.call(b"\r\n32,1697,22479,4637,13,151643\r\n151669\n", WEIGHTS)
        self.assertNotEqual(proc.returncode,0)
        self.assertEqual(proc.stdout,expected[0]+expected[1])
        self.assertEqual(proc.stderr.count(b"profile qwen.load"),1)


if __name__ == "__main__":
    unittest.main()

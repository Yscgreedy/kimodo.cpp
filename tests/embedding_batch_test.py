"""Acceptance for the opt-in raw embedding command and local stdin worker."""
import hashlib
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


def run(argv, *, payload=None, **kwargs):
    result = subprocess.run(argv, input=None if payload is None else payload.encode("utf-8"),
                            capture_output=True, timeout=360,
                            env={**os.environ, "KIMODO_PROFILE": "1"}, **kwargs)
    result.stdout = result.stdout.decode("utf-8", errors="replace")
    result.stderr = result.stderr.decode("utf-8", errors="replace")
    return result


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def outputs(directory, frames, joints):
    values = {}
    for name, size in (("root_positions.f32", frames * 3),
                       ("local_rotations_xyzw.f32", frames * joints * 4)):
        data = (directory / name).read_bytes()
        check(len(data) == size * 4 and all(math.isfinite(v) for (v,) in struct.iter_unpack("=f", data)),
              f"bad shape or nonfinite {name}")
        values[name] = hashlib.sha256(data).hexdigest()
    return values


if __name__ == "__main__":
    binary, model = map(str, sys.argv[1:3])
    with tempfile.TemporaryDirectory(prefix="kimodo-embedding-") as name:
        root = Path(name)
        a, b, truncated, extra, nan = [root / name for name in ("a.f32", "b.f32", "short.f32", "extra.f32", "nan.f32")]
        a.write_bytes(struct.pack("=4096f", *(.025 * math.sin(i) for i in range(4096))))
        b.write_bytes(struct.pack("=4096f", *(.025 * math.cos(i) for i in range(4096))))
        truncated.write_bytes(a.read_bytes()[:-4])
        extra.write_bytes(a.read_bytes() + b"x")
        nan.write_bytes(struct.pack("=f", float("nan")) + a.read_bytes()[4:])

        def line(embedding, output, *, frames=8, steps=2, seed=1234):
            return "\t".join(map(str, (embedding, frames, steps, seed, output)))

        target = root / "keep"
        target.mkdir()
        sentinel = target / "do-not-overwrite.txt"
        sentinel.write_text("keep")
        rejects = [line(nan, root / "no-nan"), line(truncated, root / "no-short"),
                   line(extra, root / "no-extra"), line(a, target), line(a, root / "no-tail", frames="8suffix"),
                   line(a, root / "no-range", frames=301), line(a, root / "no-step", steps=0),
                   line(a, root / "no-overflow", seed=2**64), line(a, root / "no-negative", seed=-1),
                   line(a, root / "no-tab") + "\t", "not-a-request"]
        worker = [binary, "--embedding-batch", model]
        only_bad = run(worker, payload="\n".join(rejects) + "\n")
        check(only_bad.returncode == 0 and not re.search(r"motion\.weights_ready_ms", only_bad.stderr)
              and len(only_bad.stdout.splitlines()) == len(rejects)
              and all(line.startswith("ERR\t") for line in only_bad.stdout.splitlines()), "malformed inputs not rejected before inference")
        check(not list(root.glob("no-*")) and sentinel.read_text() == "keep", "invalid inputs changed files")

        truncated_record_target = root / "no-unterminated"
        truncated_record = run(worker, payload=line(a, truncated_record_target))
        check(truncated_record.returncode == 1 and "unterminated" in truncated_record.stdout
              and "motion.weights_ready_ms" not in truncated_record.stderr and not truncated_record_target.exists(),
              "unterminated valid record performed work")
        control_target = root / "no-control"
        after_control = run(worker, payload=line(a, control_target) + "\x1a\r\nbad\r\n")
        check(after_control.returncode == 0 and len(after_control.stdout.splitlines()) == 2
              and all(x.startswith("ERR\t") for x in after_control.stdout.splitlines())
              and "motion.weights_ready_ms" not in after_control.stderr and not control_target.exists(),
              "control byte was interpreted as EOF or bypassed validation")
        exact_limit = run(worker, payload="x" * 8192 + "\r\nbad\n")
        check(exact_limit.returncode == 0 and len(exact_limit.stdout.splitlines()) == 2,
              "8192 byte CRLF boundary not handled")
        too_long = run(worker, payload="x" * 8193 + "\n")
        check(too_long.returncode == 1 and too_long.stdout.startswith("ERR\t"), "oversized line not bounded")
        cap = run(worker, payload=("bad\n" * 257))
        check(cap.returncode == 0 and len(cap.stdout.splitlines()) == 256, "request count not bounded")

        original, different, longer, repeated, fresh = [root / name for name in ("first", "different", "longer", "again", "fresh")]
        batch = run(worker, payload="\n".join((line(a, original), line(nan, root / "no-mid"),
                                               line(b, different), line(a, longer, frames=11),
                                               line(a, repeated))) + "\n")
        replies = batch.stdout.splitlines()
        check(batch.returncode == 0 and len(replies) == 5 and replies[1].startswith("ERR\t") and
              len(re.findall(r"motion\.weights_ready_ms", batch.stderr)) == 1,
              f"malformed response or more than one load: {replies}")
        _, frames, joints = replies[0].split("\t")
        check(frames == "8" and int(joints) > 0, "bad response dimensions")
        joints = int(joints)
        check(replies[0] == replies[2] == replies[4] == f"OK\t8\t{joints}" and replies[3] == f"OK\t11\t{joints}",
              "unexpected output dimensions")
        single = run([binary, "--embedding", model, a, "8", "2", "1234", fresh])
        check(single.returncode == 0, single.stderr)
        expected = outputs(fresh, 8, joints)
        check(expected == outputs(original, 8, joints) == outputs(repeated, 8, joints),
              "resident and fresh outputs differ")
        check(expected != outputs(different, 8, joints), "conditioning ignored second embedding")
        outputs(longer, 11, joints)

        if os.name == "posix":
            import resource
            import signal

            def cap_output_size(size):
                signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
                resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))

            cut_first = root / "limited-root"
            single_cmd = [binary, "--embedding", model, a, "2", "1", "1234", cut_first]
            limited = run(single_cmd, preexec_fn=lambda: cap_output_size(16))
            check(limited.returncode != 0 and "cannot finish writing" in limited.stderr
                  and "root_positions.f32" in limited.stderr and "generated" not in limited.stdout
                  and not cut_first.exists(), "short root write reported success or left partial output")
            check(run(single_cmd).returncode == 0, "failed to retry after short root write")
            outputs(cut_first, 2, joints)

            cut_second = root / "limited-rotations"
            request = line(a, cut_second, frames=2, steps=1) + "\n"
            limited_batch = run(worker, payload=request, preexec_fn=lambda: cap_output_size(32))
            check(limited_batch.returncode == 0 and limited_batch.stdout.startswith("ERR\t")
                  and "local_rotations_xyzw.f32" in limited_batch.stdout and not cut_second.exists(),
                  "short rotations write reported success or left partial output")
            retry_batch = run(worker, payload=request)
            check(retry_batch.returncode == 0 and retry_batch.stdout.strip() == f"OK\t2\t{joints}",
                  "failed to retry after short rotations write")
            outputs(cut_second, 2, joints)
        print(f"validated {joints} joints, identical fresh/reused motion, different conditioning, 1 model load")

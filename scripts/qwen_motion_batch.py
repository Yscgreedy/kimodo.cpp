"""Private staging of the resident motion worker's files and receipts."""
import json
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile


MAX_MOTION_CLIPS = 64
MAX_MOTION_BATCH_FRAMES = 9600
MAX_MOTION_RECORD_BYTES = 8192


def motion_record(embedding, frames, steps, seed, destination):
    source, target = [str(path).encode("utf8") for path in (embedding, destination)]
    if any(c < 32 or c == 127 for path in (source, target) for c in path):
        raise ValueError("motion staging path contains characters not supported by the native worker")
    numbers = [str(n).encode("ascii") for n in (frames, steps, seed)]
    record = b"\t".join([source, *numbers, target])
    if len(record) > MAX_MOTION_RECORD_BYTES:
        raise ValueError("motion staging path exceeds the native request limit")
    return record + b"\n"


def check_receipts(receipts, clips, frames):
    joint_count = None
    for index in range(1, clips+1):
        line = receipts.readline(MAX_MOTION_RECORD_BYTES + 2)
        if not line.endswith(b"\n"):
            raise ValueError(f"missing or incomplete motion receipt for clip {index}")
        fields = line[:-1].removesuffix(b"\r").split(b"\t")
        if fields[0] == b"ERR":
            detail = b" ".join(fields[1:]).decode("utf8", errors="replace")
            raise ValueError(f"motion worker rejected clip {index}: {detail}")
        if len(fields) != 3 or fields[:2] != [b"OK", str(frames).encode()] or fields[2] not in (b"22", b"30", b"34"):
            raise ValueError(f"invalid motion receipt for clip {index}")
        joints = int(fields[2])
        if joint_count is not None and joints != joint_count:
            raise ValueError("motion worker changed skeleton within the batch")
        joint_count = joints
    if receipts.read(1):
        raise ValueError("motion worker returned unexpected trailing receipts")
    return joint_count


def run_motion_batch(generator, model, embeddings, destinations, frames, steps, seed, timeout, *, child_env, child_cwd):
    with TemporaryFile() as requests, TemporaryFile() as receipts:
        for embedding, output in zip(embeddings, destinations, strict=True):
            requests.write(motion_record(embedding, frames, steps, seed, output))
        requests.seek(0)
        subprocess.run([generator, "--embedding-batch", str(model.resolve())], stdin=requests, stdout=receipts,
                       check=True, timeout=timeout, env=child_env, cwd=child_cwd)
        receipts.seek(0)
        return check_receipts(receipts, len(destinations), frames)


def publish_motion_batch(output, clips, manifest):
    # Claim only new directories and paths; link the manifest last as a completion marker.
    output.mkdir()
    dirs = [output]
    linked = []
    marker = output / manifest.name
    try:
        for source, files in clips:
            destination = output / source.name
            destination.mkdir()
            dirs.append(destination)
            for path in files:
                target = destination / path.name
                os.link(path, target)
                linked.append(target)
        os.link(manifest, marker)
    except BaseException:
        # An interrupt can land just after the link syscall commits the manifest.
        # It must not turn an already published marker into a false completion.
        try:
            committed = marker.samefile(manifest)
        except OSError:
            committed = False
        if committed:
            raise
        for path in reversed(linked):
            try:
                path.unlink()
            except OSError:
                pass
        for path in reversed(dirs):
            try:
                path.rmdir()
            except OSError:
                pass
        raise


def batch_motion(encoder, generator, tokenizer, args, windows_env, child_cwd, stage_embeddings, motion_streams):
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        stage = Path(temporary).resolve()
        env = (windows_env if windows_env is not None else os.environ).copy()
        env["KIMODO_BACKEND"] = args.backend
        env["KIMODO_THREADS"] = str(args.batch_threads)
        embeddings = stage_embeddings(encoder, args.weights, tokenizer, args.prompt_jsonl, stage,
                                      args.batch_timeout, child_env=env, child_cwd=child_cwd, frames=args.frames)
        # stage_embeddings waits for the text worker to exit before the motion worker starts.
        motion_env = env | {"KIMODO_BACKEND": "vulkan-strict"} if args.backend == "vulkan" else env
        targets = [stage / path.stem for path in embeddings]
        joints = run_motion_batch(generator, args.motion, embeddings, targets, args.frames, args.steps, args.seed,
                                  args.batch_timeout, child_env=motion_env, child_cwd=child_cwd)
        if args.glb and joints != 30:
            raise ValueError("GLB export is supported only for the SOMA 30-joint proxy")
        results = []
        for target in targets:
            files = motion_streams(target, args.frames, joints)
            if args.glb:
                from export_glb import convert_motion_to_glb
                glb = target / "animation.glb"
                convert_motion_to_glb(target, glb, skeleton_key="soma30", fps=30.0, quiet=True)
                files.append(glb)
            results.append((target, files))
        manifest = stage / "manifest.json"
        done = {"schema_version": 1, "frames_per_clip": args.frames, "steps": args.steps,
                "seed_per_clip": str(args.seed), "joints": joints,
                "backend": args.backend, "clips": [target.name for target in targets], "proxy_glb": args.glb}
        manifest.write_text(json.dumps(done, indent=2) + "\n", encoding="utf8")
        publish_motion_batch(args.output, results, manifest)
        print(f"Generated {len(results)} clips in {args.output}")

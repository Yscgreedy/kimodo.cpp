# Qwen adapter on the native GGML backend

This optional encoder replaces the text stage only. It does not retrain the
motion model, retarget characters, or change the default Llama encoder.
Python's official tokenizer supplies up to 256 IDs; all 28 transformer blocks,
last-token selection, L2 normalization and the 4096-float projection execute
in C++/GGML. The motion sampler consumes the usual raw little-endian F32 file.
No Torch, Transformers, llama.cpp, or network connection is needed to run either
native executable.

1. Use a local copy of [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3)
   and the [Kimodo adapter](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter/tree/96a6b9eb31a396d2c3600e874cada0a82a0ea94d).
   Do not substitute the Qwen chat model. Keep their original model cards and
   licenses; the fork does not ship these weights. Motion checkpoint terms are separate.
2. Convert once locally (Python 3.11+, NumPy). This verifies both published
   weight SHA-256 hashes, fuses all 196 rank-32 LoRA updates, and writes one new
   1,250,483,744-byte GGUF. Budget about 2.6 GB of disk for sources + output.
   Write to a new filename on a volume that supports hard links.

   ```sh
   OPENBLAS_NUM_THREADS=2 python scripts/convert_qwen_native.py \
     --base /models/qwen/model.safetensors --adapter /models/adapter/adapter.safetensors \
     --output /models/qwen-kimodo.gguf
   ```

3. Build the additional target in your regular GGML-enabled build:

   ```sh
   cmake --build build/release --target kmd-qwen-encode-ids
   ```

4. Native smoke with official tokens for "A person walks forward.":

   ```sh
   KIMODO_BACKEND=cpu KIMODO_THREADS=4 build/release/kmd-qwen-encode-ids \
     /models/qwen-kimodo.gguf '32,1697,22479,4637,13,151643' walking.f32
   ```

   For new text, use [the prompt-facing Qwen launcher](../scripts/qwen_motion.py), not hand-assembled IDs.
   Raw prompts have no instruction/chat template. Keep the official tokenizer's
   final special token and truncation; for empty or whitespace-only input pass
   an empty ID list to produce an exact zero embedding. The tool refuses to
   overwrite an existing output.

The native format stores merged backbone matrix weights in FP16 (BF16 source
values are expanded before the merge) and projection parameters and norms in
FP32. It is intended to match a floating-point reference numerically, not
bit-for-bit. A single-prompt invocation loads the bundle once. An optional
resident worker avoids reloading the weights across prompts; it does not cache
embeddings or reuse compute graphs. CPU is the default for this tool;
`KIMODO_BACKEND=vulkan` explicitly requests a compiled, compatible Vulkan
backend and fails rather than silently falling back. Physical Vulkan device
parity and performance have not been established. The published adapter targets
Kimodo-SOMA-RP-v1.2; compatibility of other motion models is not proven.

### Reproduce numerical validation (optional; not runtime dependencies)

Use a separate reference environment. The cloud check used Python 3.12,
CPU Torch 2.7.1, Transformers 4.56.2 and PEFT 0.17.1. The reference checkout
is [ubaada/kimodo-qwen-adapter at 9d78389](https://github.com/ubaada/kimodo-qwen-adapter/tree/9d78389a1478e1e622adf80adf9448e449cb5973).
The commands below are offline once those packages and the original inputs
are present. The oracle tool verifies their hashes and requires a system
where local symbolic links can be created. Supply new output directory names.

```sh
python reference/dump_qwen_oracle.py --upstream /src/kimodo-qwen-adapter \
  --base /models/qwen --adapter /models/adapter --dtype bfloat16 --output /tmp/oracle-bf16
python reference/dump_qwen_oracle.py --upstream /src/kimodo-qwen-adapter \
  --base /models/qwen --adapter /models/adapter --dtype float32 --output /tmp/oracle-f32
python tests/qwen_native_oracle.py --binary build/release/kmd-qwen-encode-ids \
  --weights /models/qwen-kimodo.gguf --oracle /tmp/oracle-bf16 --oracle /tmp/oracle-f32
```

The checker requires nine completed hash-bound cases rather than accepting an
empty manifest. It uses the published tokenizer's recorded IDs to isolate
encoder parity. It does not certify new motion quality or tokenizer correctness.

### Encode a batch without reloading Qwen

Write a UTF-8 JSONL file: one quoted JSON string per line, no surrounding list.
For example, `"A person walks forward."` on line one and `"向左走，再转身。"`
on line two. A quoted empty string produces all zeros. The batch accepts up
to 256 prompts, each at most 65,536 bytes as serialized JSON. As in single mode,
the official tokenizer truncates each prompt to 256 tokens.

```sh
python scripts/qwen_motion.py --base /models/qwen --weights /models/qwen-kimodo.gguf \
  --bin-dir build/release --prompt-jsonl motions.jsonl --embedding-only \
  --output motion-embeddings
```

The launcher runs the tokenizer and encoder once and writes `0001.f32`,
`0002.f32`, and so on to a new directory, in input order. It checks the
worker's exit status and all frame lengths and values before publishing. The
worker deadline is 900 seconds by default; set `--batch-timeout` in seconds
for longer batches. A failed or timed-out worker publishes no output. This
mode makes embeddings only. The existing single-prompt syntax does not change.

### Generate an ordered batch of clips

Use the same JSONL input, but supply the motion GGUF instead of
`--embedding-only`:

```sh
python scripts/qwen_motion.py --base /models/qwen --weights /models/qwen-kimodo.gguf \
  --bin-dir build/release --prompt-jsonl motions.jsonl --motion /models/soma-rp-v1.2.gguf \
  --frames 45 --steps 12 --seed 42 --output clips --glb
```

The command first tokenizes and encodes all prompts using one Qwen process.
It waits for that process to exit before starting the motion process, which
reuses the loaded motion model while generating one clip at a time.
Both phases are native; the Python launcher handles tokenization and files.
It does not hold both model bundles in a process or run the phases concurrently.
Each clip uses the exact `--seed` given, not an incremented seed.

Results are `0001/root_positions.f32` and `0001/local_rotations_xyzw.f32`,
then `0002/…` in input order. Optional `--glb` adds a 30 fps skinned **SOMA30
proxy**, not a retargeted character. Omit it for other skeletons. On success
the final `manifest.json` lists the clip directories and parameters; wait for
success and that manifest before consuming any clips. The seed is recorded
as a decimal string to preserve all 64 bits. Both workers' outputs
and the optional export are checked/staged before publication. The destination
must not already exist; the selected filesystem needs to support local hard
links. File publication is not a single atomic rename, so an externally
interrupted publication can leave an incomplete directory without a manifest.

Motion batches allow 2–300 frames/1–100 steps per clip, at most 64 clips and
9,600 total frames; `--batch-threads` is 1–16 (default 4). The `--batch-timeout`
limit applies separately to each native worker, not to export. Batch motion defaults to CPU
even if the shell's `KIMODO_BACKEND` is set. Use `--backend vulkan` only with a
compiled, compatible Vulkan backend. Both workers fail instead of falling back
to CPU when explicit Vulkan is unavailable. The existing single-prompt and
embeddings-only modes keep their prior backend behavior.

To integrate a local interactive client, launch `kmd-qwen-encode-ids
BUNDLE.gguf --stdio` as a subprocess. There is no network listener.

- stdin: one line of comma-separated decimal token IDs (0–151668, 1–6
  digits each, at most 256 IDs), terminated with LF or CRLF. A blank line
  requests the zero vector.
- stdout: exactly 16,384 binary bytes per valid request, 4,096 little-endian
  floats, no headers. For pipes, send one request and drain its frame
  before sending the next, or drain concurrently. Never use a text-mode
  reader. Diagnostics, including optional `KIMODO_PROFILE`, go to stderr.
- The first nonempty request uploads the immutable model selected at
  startup. Restart the process to change the model or backend. EOF between
  lines shuts it down (empty stream performs no model validation). Bad
  requests, incomplete final lines and backend failures exit nonzero.
  Earlier complete raw frames may exist, but no frame is sent for a bad
  request; treat a missing/short frame or nonzero exit as failure. Clients
  own the worker deadline and can terminate it to cancel outstanding work.

The opt-in mixed-length benchmark exercises the native encoder only. It warms
the file cache first, matches all token IDs and output bytes, and reports
weight-loading and per-prompt graph time separately. Without `wait4` it does
not report RSS. It is not a Vulkan or motion-generation benchmark.

```sh
python benchmarks/qwen/resident.py --binary build/release/kmd-qwen-encode-ids \
  --weights /models/qwen-kimodo.gguf --tokenizer /models/qwen/tokenizer.json \
  --counts 1 10 50 --threads 3
```

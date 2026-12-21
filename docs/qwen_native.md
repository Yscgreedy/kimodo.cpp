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
bit-for-bit. The process uploads/loads the fixed bundle for each invocation;
it is not a persistent text service. CPU is the default for this tool;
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

# Qwen text encoder (opt-in)

Encode a UTF-8 prompt with [ubaada's text adapter](https://github.com/ubaada/kimodo-qwen-adapter/tree/9d78389a1478e1e622adf80adf9448e449cb5973), then pass the 4096 F32 values to the normal seeded native motion sampler. This does **not** change the default LLM2Vec encoder, Go demo, or motion weights. It does not implement character retargeting. This adapter is a replacement encoder, not a LoRA for the motion model.

Use the official **Qwen3-Embedding-0.6B**, not Qwen3-0.6B chat or Base. Keep both snapshots local; no inference step fetches models or executes model repository Python. Example one-time downloads, if you use the Hugging Face CLI:

```sh
hf download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --local-dir models/qwen model.safetensors tokenizer.json config.json
hf download ubaada/kimodo-qwen3-0.6b-adapter --revision 96a6b9eb31a396d2c3600e874cada0a82a0ea94d --local-dir models/adapter adapter.safetensors config.json
```

The [base weights](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3), [adapter weights](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter/tree/96a6b9eb31a396d2c3600e874cada0a82a0ea94d) and adapter source are identified as Apache-2.0 by their publishers. The separate NVIDIA motion checkpoints retain [their own terms](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2/blob/main/LICENSE). No weights are included. The adapter was trained/evaluated for SOMA-RP-v1.2. A compatible file width or a successful generation on another checkpoint does not establish its motion quality.

## Encode, then animate

The native encoder uses the official Rust-backed tokenizer through a small Python front end; it does not require PyTorch, Transformers, PEFT or SciPy. In a virtual environment install `python -m pip install 'tokenizers==0.22.2'`. To convert once, install NumPy in the converter environment. The converter needs the actual safetensors files (not directories); it verifies the published weights. After conversion only the GGUF and the pinned tokenizer.json are required for text inference. Keep source snapshots if you want to repeat conversion.

```sh
OPENBLAS_NUM_THREADS=2 python scripts/convert_qwen_native.py --base models/qwen/model.safetensors \
  --adapter models/adapter/adapter.safetensors --output models/qwen-kimodo.gguf
```

Prepare [the pinned SOMA-RP-v1.2 motion GGUF](../README.md#soma-rp-v12-local-conversion) and build `kmd-generate` and `kmd-qwen-encode-ids` in the same build directory. From then on, one command generates a motion without loading the old Llama text bundle:

```sh
mkdir -p generated
printf '%s' 'A person walks forward.' > generated/prompt.txt
python scripts/qwen_motion.py --base models/qwen --weights models/qwen-kimodo.gguf \
  --bin-dir build/release --prompt-file generated/prompt.txt --motion motion-soma-rp-v1.2.gguf \
  --frames 90 --steps 50 --seed 42 --output generated/walk
```

`generated/walk/` contains the two existing native motion streams: `root_positions.f32` and `local_rotations_xyzw.f32`. Before publishing, the launcher rejects malformed streams, non-finite roots, or rotations whose squared length differs from 1 by more than 0.002. It never silently normalizes a clip. On Windows pass the directory that **contains the built .exe files** to `--bin-dir`. For a standard CMake build, the launcher also makes the sibling `bin/` DLLs visible only to those child processes. Use a new output path on a disk supporting hard links (e.g. NTFS or ext4).

For reuse with other seeds or the C/C++ API, replace `--motion motion-soma-rp-v1.2.gguf` with `--embedding-only` and choose e.g. `--output generated/walk.f32`. This writes 4096 little-endian F32 values (16,384 bytes). Replay with `kmd-generate motion-soma-rp-v1.2.gguf --embedding generated/walk.f32 90 50 42 generated/another-run`.

For a viewable SOMA30 skeleton proxy with this checkpoint, run `python scripts/export_glb.py --model soma30 --motion-dir generated/walk --output generated/walk.glb`. This exports an animated preview skeleton, not motion retargeted onto a supplied character.

See [native implementation and oracle checks](qwen_native.md) for precision, resource requirements, and reproduction details. The encoder checks the exact published tokenizer; do not wrap prompts in chat instructions. It maps whitespace-only input to a zero embedding. Other prompts truncate to 256 tokens *including* the appended 151643 token. It uses last-token pooling, L2 normalization and the trained nonlinear projector, not a generic Qwen sentence embedding.

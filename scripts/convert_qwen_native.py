#!/usr/bin/env python3
"""Pack the exact, user-supplied Qwen3-Embedding-0.6B and Kimodo adapter into a local GGUF."""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

from convert_llm2vec_layer_to_gguf import ALIGN, F32, MAGIC, VERSION, meta_string, safe_file, tensor_info

BASE = "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"
ADAPTER = "f629c5ce870ee4ab36db9b9351abe981495c73ca71982a77dcdfa95b59ff6bf2"
TARGETS = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
           "o": "self_attn.o_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
ARCH = "kimodo-qwen3-embedding-0.6b-ubaada-v1"
F16 = 1


def checked_weights(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{path}: not the supported, pinned safetensors")
    return safe_file(path)


def unique_suffix(tensors, suffix):
    matches = [t for k, t in tensors.items() if k == suffix or k.endswith("." + suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one tensor ending in {suffix!r}")
    return matches[0]


def tensor_plan(base, adapter):
    def backbone(name):
        return unique_suffix(base, name)
    yield "tokens", backbone("embed_tokens.weight"), F16, None
    yield "norm", backbone("norm.weight"), F32, None
    for i in range(28):
        prefix = f"layers.{i}."
        for short, block in [("in", "input_layernorm"), ("post", "post_attention_layernorm"),
                             ("qn", "self_attn.q_norm"), ("kn", "self_attn.k_norm")]:
            yield f"b{i}.{short}", backbone(prefix + block + ".weight"), F32, None
        for short, block in TARGETS.items():
            stem = prefix + block
            a = unique_suffix(adapter, stem + ".lora_A.weight")
            b = unique_suffix(adapter, stem + ".lora_B.weight")
            yield f"b{i}.{short}", backbone(stem + ".weight"), F16, (a, b)
    for i in (0, 1, 4, 5, 8):
        for param in ("weight", "bias"):
            yield f"p{i}.{param}", adapter[f"projector.net.{i}.{param}"], F32, None


def float_rows(array):
    if array.dtype == np.dtype("<f4"):
        return np.asarray(array)
    return (array.astype("<u4") << 16).view("<f4")


def pack(base_path: Path, adapter_path: Path, output: Path):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    plan = list(tensor_plan(checked_weights(base_path, BASE), checked_weights(adapter_path, ADAPTER)))
    descriptors, offsets, offset = [], [], 0
    for name, tensor, kind, lora in plan:
        if lora:
            a, b = lora
            out_features, in_features = tensor.shape
            if a.shape != (32, in_features) or b.shape != (out_features, 32):
                raise ValueError(f"{name}: wrong LoRA dimensions")
        offset = (offset + ALIGN - 1) // ALIGN * ALIGN
        offsets.append(offset)
        descriptors.append(tensor_info(name, tensor.shape, kind, offset))
        offset += math.prod(tensor.shape) * (4 if kind == F32 else 2)
    meta = [meta_string("general.architecture", ARCH)]
    header = struct.pack("<IIQQ", MAGIC, VERSION, len(plan), len(meta)) + b"".join(meta + descriptors)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", delete=False) as f:
            temp = Path(f.name)
            f.write(header)
            f.write(bytes(-len(header) % ALIGN))
            start = f.tell()
            for (_, tensor, kind, lora), at in zip(plan, offsets):
                f.write(bytes((start + at) - f.tell()))
                raw = tensor.array()
                if lora:
                    a, b = [float_rows(t.array()) for t in lora]
                for i in range(0, raw.shape[0], 256):
                    rows = float_rows(raw[i:i + 256])
                    if lora:
                        rows = rows + 2 * (b[i:i + 256] @ a)
                    f.write(rows.astype("<f4" if kind == F32 else "<f2", copy=False).tobytes())
        # Publish only a complete file, without replacing the winner of a concurrent conversion.
        os.link(temp, output)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("base", "adapter", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    pack(args.base, args.adapter, args.output)

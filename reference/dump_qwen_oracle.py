#!/usr/bin/env python3
"""Run the pinned publisher's code offline to produce a CPU BF16 or float32 test oracle (optional)."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile

SOURCE = "347a008eea2879569e697bfab3681e85070dd32814d8f4b5326c4ea4ea833dfc"
BASE = {"model.safetensors": "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
        "config.json": "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
        "tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
        "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0"}
ADAPTER = {"adapter.safetensors": "f629c5ce870ee4ab36db9b9351abe981495c73ca71982a77dcdfa95b59ff6bf2",
           "config.json": "8f4e78460bf10faad5ae709091c104a4aa94c3df405d290cba3563e4081808c6"}
PROMPTS = {"walk": "A person walks forward.", "jump": "A person runs forward and then jumps.",
           "mixed": "向左走，再转身。 Café's runner—jumps!", "unicode_nfd": "Cafe\u0301's runner—jumps!",
           "unicode_nfc": "Café's runner—jumps!", "special": "A person <|endoftext|> walks.",
           "empty": "", "whitespace": " \n\t\u3000", "limit": "walk " * 270}


def verified(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"hash mismatch: {path}")
    return path.resolve()


def dump(args):
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    source = verified(args.upstream / "kimodo_qwen_encoder.py", SOURCE)
    base = {k: verified(args.base/k, v) for k, v in BASE.items()}
    adapter = {k: verified(args.adapter/k, v) for k, v in ADAPTER.items()}
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import numpy as np
    import torch
    import peft
    import transformers
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    module_spec = importlib.util.spec_from_file_location("pinned_ubaada_encoder", source)
    upstream = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(upstream)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        clean_base = root / "base"
        clean_base.mkdir()
        # Present only hash-verified JSON and safetensors, never model pickle or remote code.
        for name, original in base.items():
            (clean_base/name).symlink_to(original)
        cfg = json.loads(adapter["config.json"].read_text())
        cfg["base_model_name_or_path"] = str(clean_base)
        (root/"config.json").write_text(json.dumps(cfg))
        (root/"adapter.safetensors").symlink_to(adapter["adapter.safetensors"])
        ref = upstream.QwenKimodoEncoder.from_pretrained(root, device="cpu", dtype=args.dtype)
        args.output.mkdir(parents=False, exist_ok=False)
        record = {"settings": {"dtype": args.dtype, "device": "cpu", "torch": torch.__version__,
                              "transformers": transformers.__version__, "peft": peft.__version__,
                              "source_sha256": SOURCE}, "cases": {}}
        for name, text in PROMPTS.items():
            ids = ref.tokenizer(text, padding=True, truncation=True, max_length=ref.max_length).input_ids
            encoded, length = ref(text)
            vec = encoded.detach().cpu().numpy().reshape(-1).astype("<f4")
            if int(length) != 1 or vec.shape != (4096,) or not np.isfinite(vec).all():
                raise ValueError(f"invalid official result: {name}")
            out = vec.tobytes()
            (args.output/(name+".f32")).write_bytes(out)
            record["cases"][name] = {"prompt": text, "ids": ids,
                                     "sha256": hashlib.sha256(out).hexdigest()}
        # An interrupted export lacks this final manifest and cannot pass the checker.
        (args.output/"manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("upstream", "adapter", "base", "output"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), required=True)
    dump(p.parse_args())

"""Export a trained checkpoint to ONNX (float32 and int8) with a SHA-256 manifest.

The ONNX graph maps (input_ids, attention_mask) -> site logits; pooling over sites, thresholds and
policies stay in `infer`, in numpy, so inference needs only onnxruntime + the tokenizer file.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from faultline.model.train import load_checkpoint

OPSET = 17


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(ckpt_dir: Path, out_dir: Path, quantize: bool = True) -> dict[str, str]:
    import torch

    model, tokenizer, config = load_checkpoint(ckpt_dir)
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = tokenizer(["<site> x = 1"], padding="max_length", max_length=16, return_tensors="pt")
    torch.onnx.export(
        model,
        (enc["input_ids"], enc["attention_mask"]),
        str(out_dir / "model.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["site_logits"],
        dynamic_axes={
            "input_ids": {0: "sites", 1: "tokens"},
            "attention_mask": {0: "sites", 1: "tokens"},
            "site_logits": {0: "sites"},
        },
        opset_version=OPSET,
        dynamo=False,
    )
    files = ["model.onnx"]
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-untyped]

        quantize_dynamic(
            str(out_dir / "model.onnx"), str(out_dir / "model.int8.onnx"), weight_type=QuantType.QInt8
        )
        files.append("model.int8.onnx")
    tokenizer.save_pretrained(out_dir / "tokenizer")
    tok = out_dir / "tokenizer" / "tokenizer.json"
    if not tok.exists():
        raise FileNotFoundError(
            "the tokenizer has no tokenizer.json (a fast tokenizer is required for inference)"
        )
    shutil.copy(tok, out_dir / "tokenizer.json")
    files.append("tokenizer.json")
    runtime: dict[str, Any] = {
        k: config[k] for k in ("version", "base", "types", "max_tokens", "thresholds", "policies")
    }
    (out_dir / "config.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    files.append("config.json")
    hashes = {f: sha256(out_dir / f) for f in files}
    (out_dir / "MANIFEST.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return hashes

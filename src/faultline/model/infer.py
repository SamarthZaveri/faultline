"""Run the exported code encoder on CPU: onnxruntime + the `tokenizers` file, no torch.

`EncoderModel.load(dir)` verifies MANIFEST.json (SHA-256 of every artifact) before loading; a
release pins the expected manifest hash in `PINNED` so a swapped model file is refused.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from faultline.discovery.sources import SourceFile
from faultline.model.sites import Site, notebook_sites_with_prefix

PINNED: dict[str, str] = {}  # version -> sha256 of MANIFEST.json for released models (empty: unreleased)


@dataclass(frozen=True)
class Prediction:
    type: str
    probability: float
    line: int  # the site with the highest probability
    site_kind: str


class EncoderModel:
    def __init__(self, session: Any, tokenizer: Any, config: dict[str, Any]) -> None:
        self.session = session
        self.tokenizer = tokenizer
        self.config = config
        self.types: list[str] = list(config["types"])
        self.thresholds = {t: float(config["thresholds"][t]) for t in self.types}
        self.policies = {t: str(config["policies"][t]) for t in self.types}

    @classmethod
    def load(cls, model_dir: Path, int8: bool = True) -> EncoderModel:
        import onnxruntime as ort  # type: ignore[import-untyped]
        from tokenizers import Tokenizer

        manifest_path = model_dir / "MANIFEST.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, digest in manifest.items():
            actual = hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
            if actual != digest:
                raise ValueError(
                    f"{name} does not match MANIFEST.json (expected {digest[:12]}, got {actual[:12]})"
                )
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        pinned = PINNED.get(str(config.get("version")))
        if pinned and hashlib.sha256(manifest_path.read_bytes()).hexdigest() != pinned:
            raise ValueError("MANIFEST.json does not match the pinned release hash")
        graph = "model.int8.onnx" if int8 and "model.int8.onnx" in manifest else "model.onnx"
        session = ort.InferenceSession(str(model_dir / graph), providers=["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tokenizer.enable_truncation(int(config["max_tokens"]))
        pad_id = tokenizer.token_to_id("<pad>")
        tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 0, pad_token="<pad>")
        return cls(session, tokenizer, config)

    def site_probabilities(self, sites: list[Site]) -> np.ndarray:
        if not sites:
            return np.zeros((0, len(self.types)))
        enc = self.tokenizer.encode_batch([s.text for s in sites])
        ids = np.asarray([e.ids for e in enc], dtype=np.int64)
        mask = np.asarray([e.attention_mask for e in enc], dtype=np.int64)
        (logits,) = self.session.run(["site_logits"], {"input_ids": ids, "attention_mask": mask})
        return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))

    def predict(self, src: SourceFile, prefix: str) -> list[Prediction]:
        sites = notebook_sites_with_prefix(src, prefix)
        probs = self.site_probabilities(sites)
        out = []
        for k, t in enumerate(self.types):
            if not len(probs):
                continue
            best = int(np.argmax(probs[:, k]))
            out.append(Prediction(t, float(probs[best, k]), sites[best].line, sites[best].kind))
        return out

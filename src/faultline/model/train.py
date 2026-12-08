"""Fine-tune the code encoder on site windows (needs the `dl` extra and, in practice, a GPU).

Model: a pretrained encoder (default microsoft/unixcoder-base) reads each window; a linear head on
the first token gives per-site logits for every issue type; the notebook's logit per type is the
max over its sites, so the best site is also the reported line. Loss = BCE on notebook logits +
BCE on site logits (a labeled line marks its site positive; every site of a clean notebook is
negative).

Discipline: examples are split by competition into fit / val groups (val ≈ 20% of the train
competitions, seeded). Early stopping, thresholds and the per-type policy (rules / model / either /
both) all come from val. Dev is never seen here: `faultline model v2 eval --split dev` scores the
saved model once. Checkpoints are safetensors + JSON; nothing is pickled.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from faultline.model.dataset import TYPES, Example

DEFAULT_BASE = "microsoft/unixcoder-base"
MAX_TOKENS = 320
Policy = str


@dataclass
class TrainConfig:
    base: str = DEFAULT_BASE
    epochs: int = 6
    lr: float = 2e-5
    batch_notebooks: int = 4
    max_tokens: int = MAX_TOKENS
    site_loss_weight: float = 0.5
    val_share: float = 0.2
    seed: int = 0
    max_steps: int | None = None  # smoke tests
    fp16: bool = True
    patience: int = 2


def split_groups(examples: Sequence[Example], share: float, seed: int) -> tuple[list[Example], list[Example]]:
    groups = sorted({e.group for e in examples})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_val = max(1, round(len(groups) * share)) if len(groups) > 1 else 0
    val = set(groups[:n_val])
    return [e for e in examples if e.group not in val], [e for e in examples if e.group in val]


def build_model(base: str, n_types: int = len(TYPES), config: Any = None) -> Any:
    import torch
    from transformers import AutoModel

    class SiteEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = (
                AutoModel.from_config(config) if config is not None else AutoModel.from_pretrained(base)
            )
            hidden = int(self.encoder.config.hidden_size)
            self.head = torch.nn.Linear(hidden, n_types)

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return self.head(out[:, 0])  # (n_sites, n_types)

    return SiteEncoder()


def encode_batch(tokenizer: Any, batch: Sequence[Example], max_tokens: int) -> tuple[Any, list[int]]:
    texts = [s.text for ex in batch for s in ex.sites]
    owner = [i for i, ex in enumerate(batch) for _ in ex.sites]
    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_tokens, return_tensors="pt")
    return enc, owner


def pool(site_logits: Any, owner: list[int], n: int) -> Any:
    """Notebook logits = max over each notebook's sites."""
    import torch

    idx = torch.as_tensor(owner, device=site_logits.device)
    out = torch.full((n, site_logits.shape[1]), -1e4, device=site_logits.device, dtype=site_logits.dtype)
    return out.scatter_reduce(
        0, idx[:, None].expand_as(site_logits), site_logits, reduce="amax", include_self=True
    )


def predict_examples(
    model: Any, tokenizer: Any, examples: Sequence[Example], cfg: TrainConfig, device: Any
) -> np.ndarray:
    """Notebook probabilities (n_examples, n_types), in order."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(examples), cfg.batch_notebooks):
            batch = examples[i : i + cfg.batch_notebooks]
            enc, owner = encode_batch(tokenizer, batch, cfg.max_tokens)
            logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            out.append(torch.sigmoid(pool(logits.float(), owner, len(batch))).cpu().numpy())
    return np.vstack(out) if out else np.zeros((0, len(TYPES)))


def labels_matrix(examples: Sequence[Example]) -> np.ndarray:
    return np.asarray([[ex.labels.get(t, 0) for t in TYPES] for ex in examples], dtype=np.int64)


def rules_matrix(examples: Sequence[Example]) -> np.ndarray:
    return np.asarray([[ex.rule_pred.get(t, 0) for t in TYPES] for ex in examples], dtype=np.int64)


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def pick_thresholds(y: np.ndarray, prob: np.ndarray) -> list[float]:
    out = []
    for k in range(y.shape[1]):
        best, best_f1 = 0.5, -1.0
        for th in np.arange(0.05, 0.96, 0.05):
            f1 = _f1(y[:, k], prob[:, k] >= th)
            if f1 > best_f1:
                best, best_f1 = float(th), f1
        out.append(round(best, 2))
    return out


def combine(policy: str, rules: np.ndarray, model: np.ndarray) -> np.ndarray:
    r, m = rules.astype(bool), model.astype(bool)
    return {"rules": r, "model": m, "either": r | m, "both": r & m}[policy]


def pick_policies(y: np.ndarray, rules: np.ndarray, model: np.ndarray) -> list[str]:
    out = []
    for k in range(y.shape[1]):
        best, best_f1 = "rules", _f1(y[:, k], rules[:, k].astype(bool))
        for p in ("model", "either", "both"):
            f1 = _f1(y[:, k], combine(p, rules[:, k], model[:, k]))
            if f1 > best_f1 + 1e-9:
                best, best_f1 = p, f1
        out.append(best)
    return out


def micro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return _f1(y.ravel(), pred.ravel().astype(bool))


def train(
    examples: Sequence[Example],
    out_dir: Path,
    cfg: TrainConfig | None = None,
    tokenizer: Any = None,
    model: Any = None,
    log: Any = print,
) -> dict[str, Any]:
    """Fine-tune, pick thresholds + policies on the val groups, save the best checkpoint."""
    import torch
    from transformers import AutoTokenizer

    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(cfg.base)
    model = (model or build_model(cfg.base)).to(device)
    fit, val = split_groups(examples, cfg.val_share, cfg.seed)
    y_fit = labels_matrix(fit)
    pos = y_fit.sum(0)
    pos_weight = torch.as_tensor(
        np.clip((len(fit) - pos) / np.maximum(pos, 1), 1.0, 20.0), dtype=torch.float32, device=device
    )
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    bce_site = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    use_amp = cfg.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    rng = random.Random(cfg.seed)
    best, best_state, bad_epochs, step = -1.0, None, 0, 0
    history = []
    for epoch in range(cfg.epochs):
        model.train()
        order = list(range(len(fit)))
        rng.shuffle(order)
        t0, losses = time.time(), []
        for i in range(0, len(order), cfg.batch_notebooks):
            batch = [fit[j] for j in order[i : i + cfg.batch_notebooks]]
            enc, owner = encode_batch(tokenizer, batch, cfg.max_tokens)
            y_nb = torch.as_tensor(labels_matrix(batch), dtype=torch.float32, device=device)
            y_site = torch.as_tensor(
                [[ex.site_labels[t][k] for t in TYPES] for ex in batch for k in range(len(ex.sites))],
                dtype=torch.float32,
                device=device,
            )
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                site_logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            site_logits = site_logits.float()
            loss = bce(pool(site_logits, owner, len(batch)), y_nb) + cfg.site_loss_weight * bce_site(
                site_logits, y_site
            )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss))
            step += 1
            if cfg.max_steps and step >= cfg.max_steps:
                break
        prob = predict_examples(model, tokenizer, val, cfg, device) if val else np.zeros((0, len(TYPES)))
        y_val = labels_matrix(val)
        ths = pick_thresholds(y_val, prob) if len(val) else [0.5] * len(TYPES)
        f1 = micro_f1(y_val, prob >= np.asarray(ths)) if len(val) else -float(np.mean(losses))
        history.append(
            {"epoch": epoch, "loss": float(np.mean(losses)), "val_micro_f1": f1, "seconds": time.time() - t0}
        )
        log(f"epoch {epoch}: loss {np.mean(losses):.4f}  val micro F1 {f1:.3f}  ({time.time() - t0:.0f}s)")
        if f1 > best:
            best, bad_epochs = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break
        if cfg.max_steps and step >= cfg.max_steps:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    prob = predict_examples(model, tokenizer, val, cfg, device) if val else np.zeros((0, len(TYPES)))
    y_val = labels_matrix(val)
    thresholds = pick_thresholds(y_val, prob) if len(val) else [0.5] * len(TYPES)
    policies = (
        pick_policies(y_val, rules_matrix(val), prob >= np.asarray(thresholds))
        if len(val)
        else ["rules"] * len(TYPES)
    )
    save_checkpoint(out_dir, model, tokenizer, cfg, thresholds, policies, history, len(fit), len(val))
    return {"best_val_micro_f1": best, "thresholds": thresholds, "policies": policies, "history": history}


def save_checkpoint(
    out_dir: Path, model: Any, tokenizer: Any, cfg: TrainConfig, thresholds: list[float], policies: list[str],
    history: list[dict[str, Any]], n_fit: int, n_val: int,
) -> None:  # fmt: skip
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(out_dir / "encoder", safe_serialization=True)
    tokenizer.save_pretrained(out_dir / "encoder")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in model.head.state_dict().items()},
        str(out_dir / "head.safetensors"),
    )
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "version": "2.0",
                "base": cfg.base,
                "types": list(TYPES),
                "max_tokens": cfg.max_tokens,
                "thresholds": dict(zip(TYPES, thresholds, strict=True)),
                "policies": dict(zip(TYPES, policies, strict=True)),
                "train": {
                    "fit_examples": n_fit,
                    "val_examples": n_val,
                    "epochs": cfg.epochs,
                    "lr": cfg.lr,
                    "seed": cfg.seed,
                },
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_checkpoint(out_dir: Path) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    model = build_model(
        config["base"], len(config["types"]), config=AutoModel.from_pretrained(out_dir / "encoder").config
    )
    model.encoder = AutoModel.from_pretrained(out_dir / "encoder")
    model.head.load_state_dict(
        {k: torch.as_tensor(v) for k, v in load_file(str(out_dir / "head.safetensors")).items()}
    )
    return model, AutoTokenizer.from_pretrained(out_dir / "encoder"), config


def evaluate(examples: Sequence[Example], out_dir: Path, cfg: TrainConfig | None = None) -> dict[str, Any]:
    """Score a saved checkpoint on examples (dev once; test with --final), next to the rules."""
    import torch

    cfg = cfg or TrainConfig()
    model, tokenizer, config = load_checkpoint(out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    cfg.max_tokens = int(config["max_tokens"])
    prob = predict_examples(model, tokenizer, examples, cfg, device)
    return score(examples, prob, config)


def score(examples: Sequence[Example], prob: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    y, rules = labels_matrix(examples), rules_matrix(examples)
    ths = np.asarray([config["thresholds"][t] for t in TYPES])
    pred = (prob >= ths).astype(int)
    policy = np.stack(
        [combine(config["policies"][t], rules[:, k], pred[:, k]) for k, t in enumerate(TYPES)], 1
    )
    per_type = {}
    for k, t in enumerate(TYPES):
        per_type[t] = {
            "n": int(y[:, k].sum()),
            "rules_f1": _f1(y[:, k], rules[:, k].astype(bool)),
            "model_f1": _f1(y[:, k], pred[:, k].astype(bool)),
            "policy": config["policies"][t],
            "policy_f1": _f1(y[:, k], policy[:, k].astype(bool)),
        }
    return {
        "examples": len(examples),
        "micro": {"rules": micro_f1(y, rules), "model": micro_f1(y, pred), "policy": micro_f1(y, policy)},
        "per_type": per_type,
    }


def summarize(report: dict[str, Any], split: str) -> str:
    rows = [
        f"code encoder v2 on {report['examples']} {split} notebooks",
        f"{'type':42} {'rules':>6} {'model':>6} {'policy':>6} {'n':>4}",
    ]
    for t, r in report["per_type"].items():
        rows.append(
            f"{t:42} {r['rules_f1']:6.1%} {r['model_f1']:6.1%} {r['policy_f1']:6.1%} {r['policy']:>6} {r['n']:4d}"
        )
    m = report["micro"]
    rows.append(f"{'micro F1':42} {m['rules']:6.1%} {m['model']:6.1%} {m['policy']:6.1%}")
    return "\n".join(rows)

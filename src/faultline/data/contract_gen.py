"""Data contract (PHASES 3b, step 3): one YAML per dataset, derived from its profile.

It states what a pipeline on this data must do (split strategy and keys, metrics) and how each
column is watched (schema, nullability, allowed categories, drift test and threshold). Phase 5
turns it into checks; the drift detectors read their per-column setup from it. Aggregates only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from faultline.contract import DatasetProfile

PSI_ALERT = 0.2
MISSING_MARGIN = 0.05  # allowed rise in a column's missing rate
HIGH_CARDINALITY = 50


def split_requirement(p: DatasetProfile) -> dict[str, Any]:
    if p.time_ordered and p.time_columns:
        return {
            "strategy": "temporal",
            "time_column": p.time_columns[0],
            "how": "validate on rows after the training rows (TimeSeriesSplit or shuffle=False)",
        }
    if p.group_keys:
        return {
            "strategy": "group",
            "group_key": p.group_keys[0],
            "how": "GroupKFold / GroupShuffleSplit with groups=df[key]",
        }
    if p.task == "classification" and p.imbalanced:
        return {"strategy": "stratified", "how": "stratify=y / StratifiedKFold"}
    return {"strategy": "random", "how": "train_test_split / KFold"}


def metrics_requirement(p: DatasetProfile) -> list[str]:
    if p.metric:
        return [p.metric]
    if p.task == "regression":
        return ["rmse", "mae"]
    if p.imbalanced:
        return ["average_precision", "balanced_accuracy", "roc_auc"]
    return ["accuracy", "log_loss"] if p.task == "classification" else []


def column_contract(
    c: Any, counts: dict[str, int] | None, lo: float | None, hi: float | None
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": c.kind,
        "max_missing_rate": round(min(1.0, c.missing_rate + MISSING_MARGIN), 4),
    }
    if c.identifier:
        out["role"] = "identifier"
        out["drift"] = {"test": "none"}
        return out
    if c.kind == "numeric":
        if lo is not None and hi is not None:
            pad = 0.1 * (hi - lo) if hi > lo else 1.0
            out["range"] = [round(lo - pad, 6), round(hi + pad, 6)]
        out["drift"] = {"test": "psi+ks", "psi_alert": PSI_ALERT}
    elif c.kind == "categorical":
        if counts and len(counts) <= HIGH_CARDINALITY:
            out["allowed"] = sorted(counts)
            out["drift"] = {"test": "psi+chi2", "psi_alert": PSI_ALERT}
        else:
            out["drift"] = {"test": "unseen_rate", "max_unseen_rate": 0.05}
    elif c.kind == "datetime":
        out["drift"] = {"test": "range", "note": "new rows must not predate the reference window"}
    else:
        out["drift"] = {"test": "none"}
    return out


def build_contract(profile: DatasetProfile, full_profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """`full_profile` is one file's entry from `sample.stream_profile` (ranges and category counts
    from the whole file); without it the contract carries types and nullability only."""
    cols = (full_profile or {}).get("columns", {})
    return {
        "dataset": profile.name,
        "rows": (full_profile or {}).get("rows", profile.rows),
        "target": profile.target,
        "task": profile.task,
        "split": split_requirement(profile),
        "metrics": metrics_requirement(profile),
        "max_duplicate_rate": round(
            max(profile.duplicate_rate or 0.0, (full_profile or {}).get("duplicate_rate", 0.0)) + 0.01, 4
        ),
        "columns": {
            c.name: column_contract(
                c,
                (cols.get(c.name) or {}).get("counts"),
                (cols.get(c.name) or {}).get("min"),
                (cols.get(c.name) or {}).get("max"),
            )
            for c in profile.columns
        },
    }


def save_contract(contract: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(contract, sort_keys=False), encoding="utf-8", newline="\n")


def load_contract(path: Path) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")))

"""Whole-file understanding of a competition's data: aggregates only, never cell values.

`profile_file` makes one streaming pass over every row of one file.
  Exact over all rows: row count; per column missing rate, distinct count (capped at 100,000),
  min / max, mean / std (numeric), value counts (target and low-cardinality columns); the
  duplicate-row rate; for date columns the range and the share of rows already in time order.
  From a uniform reservoir of rows drawn from the whole file (exact when the file is smaller than
  the reservoir): quantiles, and each column's single-feature predictive power for the target. A
  column that predicts the target almost perfectly on its own is the classic leak or target proxy.

`compare_files` relates a train file to a test file: the exact number of test rows that also
appear in train (one more pass over each, hashed on the shared feature columns), PSI per shared
column from the two reservoirs, and whether test dates come after train dates.

`profile_competition` does both for a competition's files.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from faultline.contract import looks_like_id_name
from faultline.data.frame import column_kind, row_hashes
from faultline.data.sample import (
    LOW_CARDINALITY,
    TEST_NAME,
    hashable,
    is_submission,
    iter_chunks,
    main_table,
)

RESERVOIR_ROWS = 100_000
RESERVOIR_CELLS = 20_000_000  # wide files (springleaf: ~1,900 columns) keep fewer rows
DISTINCT_CAP = 100_000
HASH_CAP = 5_000_000
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
NEAR_PERFECT = 0.98  # AUC or |Spearman| of one column alone
STRONG = 0.90
PSI_DRIFT = 0.2
MIN_ROWS = 50
MIN_SHARED = 0.5  # a test file is the main table's counterpart only if half its columns are shared


def is_test_labels(path: Path) -> bool:
    """The answers for the test set (jigsaw's test_labels.csv, a solution file): released after
    the competition, so neither a prediction-time input nor a place to measure association."""
    name = path.name.lower()
    return any(k in name for k in TEST_NAME) and any(k in name for k in ("label", "solution"))


# ---------------------------------------------------------------------------- one file


def _date_columns(chunk: pd.DataFrame, hint: str | None) -> list[str]:
    """Columns whose values parse as dates (text columns only, plus the labeled time key)."""
    out = []
    for c in chunk.columns:
        s = chunk[c]
        if column_kind(s) == "datetime":
            out.append(str(c))
            continue
        if column_kind(s) != "categorical":  # numbers (a day index, a year) are not parsed as dates
            continue
        head = s.dropna().astype(str).head(200)
        if len(head) < 20:
            continue
        looks = head.str.contains(r"\d{1,4}[-/:.]\d{1,2}", regex=True).mean() > 0.95
        if not looks and str(c) != hint:
            continue
        if pd.to_datetime(head, errors="coerce", format="mixed").notna().mean() > 0.95:
            out.append(str(c))
    return out


def _to_dates(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s, errors="coerce", format="mixed")


def _keep_reservoir(
    res: pd.DataFrame | None, chunk: pd.DataFrame, k: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Uniform sample of k rows over everything seen: every row gets a random key, the k smallest
    keys are kept."""
    chunk = pd.concat([chunk, pd.DataFrame({"_key": rng.random(len(chunk))}, index=chunk.index)], axis=1)
    both = chunk if res is None else pd.concat([res, chunk], ignore_index=True)
    return both.nsmallest(k, "_key") if len(both) > k else both


def profile_file(
    path: Path, target: str | None = None, time_hint: str | None = None, seed: int = 0
) -> tuple[dict[str, Any], pd.DataFrame]:
    """The whole-file profile and the row reservoir (kept in memory only, never written)."""
    rng = np.random.default_rng(seed)
    rows = 0
    columns: list[str] = []
    nulls: dict[str, int] = {}
    distinct: dict[str, set[Any]] = {}
    capped: set[str] = set()
    lo: dict[str, float] = {}
    hi: dict[str, float] = {}
    total: dict[str, float] = {}
    total_sq: dict[str, float] = {}
    numeric_n: dict[str, int] = {}
    counts: dict[str, dict[str, int]] = {}
    seen_hashes: set[int] = set()
    dupes = 0
    dates: list[str] = []
    d_lo: dict[str, pd.Timestamp] = {}
    d_hi: dict[str, pd.Timestamp] = {}
    d_last: dict[str, pd.Timestamp] = {}
    d_steps: dict[str, int] = {}
    d_back: dict[str, int] = {}
    res: pd.DataFrame | None = None
    k = RESERVOIR_ROWS
    for raw_chunk in iter_chunks(path):
        chunk = hashable(raw_chunk)
        if not columns:
            columns = [str(c) for c in chunk.columns]
            k = max(1_000, min(RESERVOIR_ROWS, RESERVOIR_CELLS // max(len(columns), 1)))
            dates = _date_columns(chunk, time_hint)
        rows += len(chunk)
        for c in chunk.columns:
            s = chunk[c]
            nulls[c] = nulls.get(c, 0) + int(s.isna().sum())
            if c not in capped:
                vals = distinct.setdefault(c, set())
                vals.update(s.dropna().unique().tolist()[:DISTINCT_CAP])
                if len(vals) > DISTINCT_CAP:
                    capped.add(c)
                    distinct[c] = set()
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.notna().any():
                v = s.dropna().astype("float64")
                v = v[np.isfinite(v)]
                if len(v):
                    lo[c] = min(lo.get(c, math.inf), float(v.min()))
                    hi[c] = max(hi.get(c, -math.inf), float(v.max()))
                    total[c] = total.get(c, 0.0) + float(v.sum())
                    total_sq[c] = total_sq.get(c, 0.0) + float((v * v).sum())
                    numeric_n[c] = numeric_n.get(c, 0) + len(v)
            if c == target or (c in distinct and len(distinct[c]) <= LOW_CARDINALITY and c not in capped):
                bucket = counts.setdefault(c, {})
                for key, n in s.astype("string").value_counts().items():
                    bucket[str(key)] = bucket.get(str(key), 0) + int(n)
                if len(bucket) > LOW_CARDINALITY and c != target:
                    counts.pop(c, None)
        for c in dates:
            d = _to_dates(chunk[c]).dropna()
            if d.empty:
                continue
            d_lo[c] = min(d_lo.get(c, d.min()), d.min())
            d_hi[c] = max(d_hi.get(c, d.max()), d.max())
            seq = d.to_numpy()
            back = int((seq[1:] < seq[:-1]).sum())
            if c in d_last and seq[0] < d_last[c].to_datetime64():
                back += 1
            d_back[c] = d_back.get(c, 0) + back
            d_steps[c] = d_steps.get(c, 0) + len(seq) - (0 if c in d_last else 1)
            d_last[c] = pd.Timestamp(seq[-1])
        content = [c for c in chunk.columns if not looks_like_id_name(str(c))]
        if content:
            for h in row_hashes(chunk, content):
                hv = int(hashlib.blake2b(str(h).encode(), digest_size=8).hexdigest(), 16)
                if hv in seen_hashes:
                    dupes += 1
                elif len(seen_hashes) < HASH_CAP:
                    seen_hashes.add(hv)
        res = _keep_reservoir(res, raw_chunk, k, rng)
    reservoir = (res if res is not None else pd.DataFrame()).drop(columns="_key", errors="ignore")
    flat = hashable(reservoir)

    def column(c: str) -> dict[str, Any]:
        out: dict[str, Any] = {
            "missing_rate": round(nulls.get(c, 0) / rows, 6) if rows else 0.0,
            "distinct": None if c in capped else len(distinct.get(c, set())),
            "min": lo.get(c),
            "max": hi.get(c),
            "counts": counts.get(c),
        }
        n = numeric_n.get(c, 0)
        if n:
            mean = total[c] / n
            out["mean"] = round(mean, 6)
            out["std"] = round(math.sqrt(max(total_sq[c] / n - mean * mean, 0.0)), 6)
            q = (
                pd.to_numeric(flat[c], errors="coerce").dropna()
                if c in flat.columns
                else pd.Series(dtype=float)
            )
            if len(q):
                out["quantiles"] = {str(p): round(float(q.quantile(p)), 6) for p in QUANTILES}
        if c in d_lo:
            out["date_min"] = str(d_lo[c])
            out["date_max"] = str(d_hi[c])
            out["in_time_order"] = round(1 - d_back.get(c, 0) / max(d_steps.get(c, 1), 1), 4)
        return out

    profile: dict[str, Any] = {
        "file": path.name,
        "rows": rows,
        "columns": {c: column(c) for c in columns},
        "duplicate_rate": round(dupes / rows, 6) if rows else 0.0,
        "duplicates_exact": len(seen_hashes) < HASH_CAP,
        "reservoir_rows": len(reservoir),
        "date_columns": [c for c in dates if c in d_lo],
    }
    if target and target in flat.columns:
        profile["target_association"] = target_association(flat, target)
    return profile, reservoir


# ---------------------------------------------------------------------------- target association


def _task(y: pd.Series) -> str:
    n = y.nunique(dropna=True)
    if column_kind(y) == "numeric" and n > 20:
        return "regression"
    return "binary" if n == 2 else "multiclass"


def _auc(score: np.ndarray, y01: np.ndarray) -> float | None:
    pos = int(y01.sum())
    neg = len(y01) - pos
    if pos == 0 or neg == 0:
        return None
    r = pd.Series(score).rank().to_numpy()
    auc = (r[y01 == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)
    return float(max(auc, 1 - auc))


def _oof_mean(x: pd.Series, y: np.ndarray, rng: np.random.Generator, folds: int = 5) -> np.ndarray:
    """Out-of-fold mean of y per category: a unique id carries no signal (its fold never saw it),
    a category that really predicts y does."""
    keys = x.astype("string").fillna("<na>").to_numpy()
    fold = rng.integers(0, folds, len(keys))
    out = np.full(len(keys), float(np.mean(y)))
    for f in range(folds):
        fit = fold != f
        means = pd.Series(y[fit]).groupby(keys[fit]).mean()
        held = ~fit
        out[held] = pd.Series(keys[held]).map(means).fillna(float(np.mean(y[fit]))).to_numpy()
    return out


def _numeric_score(x: pd.Series) -> np.ndarray:
    v = pd.to_numeric(x, errors="coerce").astype("float64")
    if v.notna().any():
        v = v.fillna(v.min() - 1)  # missingness can itself carry the label: rank it below everything
    return v.fillna(0).to_numpy()


def target_association(df: pd.DataFrame, target: str, seed: int = 0) -> dict[str, Any]:
    """Each column's power to predict the target on its own (AUC for classes, |Spearman| for a
    numeric target), on the reservoir rows that have a target."""
    rng = np.random.default_rng(seed)
    data = df[df[target].notna()]
    if len(data) < MIN_ROWS:
        return {"task": None, "rows_used": len(data), "top": [], "near_perfect": [], "strong": []}
    y = data[target]
    task = _task(y)
    if task == "regression":
        yv = pd.to_numeric(y, errors="coerce").to_numpy(dtype="float64")
        y_rank = pd.Series(yv).rank().to_numpy()
    else:
        classes = y.astype("string").value_counts().index[:10]
        indicators = [(y.astype("string") == cl).to_numpy().astype(int) for cl in classes]
        weights = [ind.mean() for ind in indicators]
        if task == "binary":
            indicators, weights = indicators[:1], [1.0]
    scores: list[dict[str, Any]] = []
    for c in data.columns:
        if c == target:
            continue
        x = data[c]
        if x.nunique(dropna=False) <= 1:
            continue
        numeric = column_kind(x) == "numeric"
        if task == "regression":
            s = _numeric_score(x) if numeric else _oof_mean(x, yv, rng)
            rho = np.corrcoef(pd.Series(s).rank().to_numpy(), y_rank)[0, 1]
            value = None if np.isnan(rho) else abs(float(rho))
            measure = "spearman"
        else:
            parts = []
            for ind, w in zip(indicators, weights, strict=True):
                s = _numeric_score(x) if numeric else _oof_mean(x, ind.astype(float), rng)
                a = _auc(s, ind)
                if a is not None:
                    parts.append((a, w))
            value = sum(a * w for a, w in parts) / sum(w for _, w in parts) if parts else None
            measure = "auc"
        if value is not None:
            scores.append({"column": str(c), "score": round(value, 4), "measure": measure})
    scores.sort(key=lambda d: -d["score"])
    return {
        "task": task,
        "rows_used": len(data),
        "top": scores[:10],
        "near_perfect": [d["column"] for d in scores if d["score"] >= NEAR_PERFECT],
        "strong": [d["column"] for d in scores if STRONG <= d["score"] < NEAR_PERFECT],
    }


# ---------------------------------------------------------------------------- train vs test


def row_counter(s: pd.Series) -> bool:
    """An unnamed row number (0, 1, 2, ... or any strictly increasing distinct integers): it makes
    every row unique and "drifts" only because test is a different length, so it is left out of
    the overlap hash and the drift comparison. Free text is kept: identical text is a real overlap."""
    v = s.dropna()
    if len(v) < 20 or not pd.api.types.is_integer_dtype(v) or v.nunique() != len(v):
        return False
    return bool(v.sort_values().diff().dropna().eq(1).mean() > 0.99 or v.is_monotonic_increasing)


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float | None:
    """Population stability index of cur against ref (quantile bins of ref; top categories)."""
    ref, cur = ref.dropna(), cur.dropna()
    if len(ref) < MIN_ROWS or len(cur) < MIN_ROWS:
        return None
    if column_kind(ref) == "numeric" and column_kind(cur) == "numeric":
        edges = np.unique(np.quantile(ref.astype("float64"), np.linspace(0, 1, bins + 1)[1:-1]))
        p = np.bincount(np.digitize(ref.astype("float64"), edges), minlength=len(edges) + 1)
        q = np.bincount(np.digitize(cur.astype("float64"), edges), minlength=len(edges) + 1)
    else:
        top = ref.astype("string").value_counts().index[:20]
        r = ref.astype("string").where(ref.astype("string").isin(top), "<other>")
        k = cur.astype("string").where(cur.astype("string").isin(top), "<other>")
        cats = sorted(set(r) | set(k))
        p = r.value_counts().reindex(cats, fill_value=0).to_numpy()
        q = k.value_counts().reindex(cats, fill_value=0).to_numpy()
    p_ = np.clip(p / p.sum(), 1e-4, None)
    q_ = np.clip(q / q.sum(), 1e-4, None)
    return round(float(np.sum((q_ - p_) * np.log(q_ / p_))), 4)


def _hashes(path: Path, columns: Sequence[str]) -> Any:
    for raw_chunk in iter_chunks(path):
        chunk = hashable(raw_chunk)
        if all(c in chunk.columns for c in columns):
            yield row_hashes(chunk, columns)


def compare_files(
    train: Path,
    test: Path,
    target: str | None,
    train_profile: dict[str, Any],
    test_profile: dict[str, Any],
    train_res: pd.DataFrame,
    test_res: pd.DataFrame,
) -> dict[str, Any]:
    shared = [c for c in train_profile["columns"] if c in test_profile["columns"] and c != target]
    counters = {c for c in shared if c in train_res.columns and row_counter(train_res[c])}
    features = [c for c in shared if not looks_like_id_name(c) and c not in counters]
    out: dict[str, Any] = {
        "train": train.name,
        "test": test.name,
        "shared_columns": len(shared),
        # in train, absent from test (target aside): not known at prediction time, so a model that
        # uses them cannot be scored on test and leaks in validation (rossmann's Customers)
        "train_only_columns": [
            c for c in train_profile["columns"] if c not in test_profile["columns"] and c != target
        ],
    }
    if features:
        kept: list[np.ndarray] = []
        n_kept = 0
        partial = False
        for hs in _hashes(train, features):
            if n_kept + len(hs) > HASH_CAP:
                hs = hs[: HASH_CAP - n_kept]
                partial = True
            kept.append(hs.astype("uint64"))
            n_kept += len(hs)
            if partial:
                break
        train_hashes = np.unique(np.concatenate(kept)) if kept else np.array([], dtype="uint64")
        hits = 0
        if len(train_hashes):
            for hs in _hashes(test, features):
                hits += int(np.isin(hs.astype("uint64"), train_hashes, assume_unique=False).sum())
        rows = test_profile["rows"]
        out |= {
            "test_rows": rows,
            "test_rows_in_train": hits,
            "test_share_in_train": round(hits / rows, 6) if rows else 0.0,
            "overlap_exact": not partial,
        }
    flat_tr, flat_te = hashable(train_res), hashable(test_res)
    scores = {
        c: v
        for c in features
        if c in flat_tr.columns and c in flat_te.columns and (v := psi(flat_tr[c], flat_te[c])) is not None
    }
    out["psi_top"] = dict(sorted(scores.items(), key=lambda kv: -kv[1])[:15])
    out["drifted"] = sorted(c for c, v in scores.items() if v > PSI_DRIFT)
    order = {}
    for c in train_profile.get("date_columns", []):
        a, b = train_profile["columns"][c], (test_profile["columns"].get(c) or {})
        if "date_max" in a and "date_min" in b:
            order[c] = {
                "train": [a["date_min"], a["date_max"]],
                "test": [b["date_min"], b["date_max"]],
                "test_after_train": pd.Timestamp(b["date_min"]) >= pd.Timestamp(a["date_max"]),
            }
    if order:
        out["time"] = order
    return out


# ---------------------------------------------------------------------------- competition


def profile_competition(
    files: Sequence[Path], target: str | None, time_hint: str | None = None, seed: int = 0
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Profiles of every file and the train-vs-test comparisons (submission templates are
    profiled but never compared)."""
    profiles: dict[str, dict[str, Any]] = {}
    reservoirs: dict[str, pd.DataFrame] = {}
    for p in files:  # a submission template's target column holds placeholders, not labels
        skip_target = is_submission(p) or is_test_labels(p)
        profiles[p.name], reservoirs[p.name] = profile_file(
            p, None if skip_target else target, time_hint, seed
        )
    by_name = {p.name: p for p in files}
    data = {
        n: r
        for n, r in reservoirs.items()
        if not is_submission(by_name[n]) and not is_test_labels(by_name[n])
    }
    pairs: list[dict[str, Any]] = []
    if not data:
        return profiles, pairs
    main = main_table(data, target)
    for name in data:
        if name == main or not any(k in name.lower() for k in TEST_NAME):
            continue
        cols = profiles[name]["columns"]
        shared = sum(c in profiles[main]["columns"] for c in cols)
        if not cols or shared / len(cols) < MIN_SHARED:  # another table (ieee test_identity), or junk
            continue
        pairs.append(
            compare_files(
                by_name[main],
                by_name[name],
                target,
                profiles[main],
                profiles[name],
                reservoirs[main],
                reservoirs[name],
            )
        )
    return profiles, pairs


def summary(profiles: dict[str, dict[str, Any]], pairs: list[dict[str, Any]]) -> str:
    """One line: what a reader should know first."""
    bits = []
    for prof in profiles.values():
        ta = prof.get("target_association")
        if ta and ta.get("task"):
            bits.append(f"{prof['file']}: {prof['rows']:,} rows, {ta['task']}")
            if ta["near_perfect"]:
                bits.append(f"near-perfect single predictors: {', '.join(ta['near_perfect'][:3])}")
            elif ta["top"]:
                bits.append(f"best single column {ta['top'][0]['column']} {ta['top'][0]['score']}")
    for pr in pairs:
        if pr.get("train_only_columns"):
            cols = pr["train_only_columns"]
            bits.append(
                f"train-only (unknown at prediction time): {', '.join(cols[:3])}{'...' if len(cols) > 3 else ''}"
            )
        if "test_rows_in_train" in pr:
            bits.append(
                f"{pr['test']} rows also in train: {pr['test_rows_in_train']:,} ({pr['test_share_in_train']:.1%})"
            )
        if pr["drifted"]:
            bits.append(f"{len(pr['drifted'])} columns drift train->test (PSI>{PSI_DRIFT})")
        for c, t in (pr.get("time") or {}).items():
            bits.append(f"{c}: test {'after' if t['test_after_train'] else 'overlaps'} train")
    if not bits and profiles:  # no target column anywhere (m5: one column per day)
        big = max(profiles.values(), key=lambda p: p.get("rows", 0))
        bits.append(
            f"{len(profiles)} files, no target column found; largest {big['file']}: "
            f"{big.get('rows', 0):,} rows x {len(big.get('columns', {}))} cols"
        )
    return "; ".join(bits)

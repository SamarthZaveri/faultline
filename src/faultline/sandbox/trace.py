"""Read a runtime trace back: which lines saw test rows, which rows crossed the split.

Events are JSON lines from the in-container tracer (`sandbox/tracer`). Rows are content hashes.
From them:
- test rows (the test side of a split) reaching a later `fit`/`fit_transform`
  -> `data.leakage.test_in_training` when the fitted object is a model, else
     `data.leakage.preprocessing_before_split`, at the fit's line;
- a `fit` on rows that are later split (the fit happened before the split and its rows include
  the future test side) -> `data.leakage.preprocessing_before_split` at the fit's line;
- row hashes present on both sides of one split -> `data.leakage.duplicate_across_split`.
These are runtime labels: exact for the rows the run saw, silent for code paths that did not run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODEL_HINT = ("Classifier", "Regressor", "Booster", "SVC", "SVR", "LogisticRegression", "LinearRegression", "xgb.train", "lgb.train", "KNeighbors", "MLP", "Ridge", "Lasso", "NB")  # fmt: skip
TRANSFORM_METHODS = ("transform", "fit_transform")


@dataclass
class TraceEvent:
    op: str
    kind: str
    file: str
    line: int
    rows: set[int]
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceFinding:
    type: str
    line: int
    detail: str
    rows: int


@dataclass
class TraceSummary:
    status: str
    error: str | None
    events: int
    findings: list[TraceFinding]


def read_trace(path: Path) -> tuple[list[TraceEvent], str, str | None]:
    events, status, error = [], "unknown", None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue  # a damaged line (traces written before atomic appends): skip, keep the rest
        op = ev.get("op")
        if op == "end":
            status, error = str(ev.get("status")), ev.get("error")
        elif op in (
            "read",
            "split",
            "fit",
            "fit_transform",
            "transform",
            "predict",
            "predict_proba",
            "score",
            "decision_function",
            "fit_predict",
        ):
            events.append(
                TraceEvent(
                    op,
                    str(ev.get("kind", "")),
                    str(ev.get("file", "")),
                    int(ev.get("line") or 0),
                    set(ev.get("rows") or []),
                    {"rows_list": list(ev.get("rows") or [])}
                    | {k: v for k, v in ev.items() if k not in ("op", "kind", "file", "line", "rows")},
                )
            )
    return events, status, error


def _is_model(kind: str) -> bool:
    return any(h in kind for h in MODEL_HINT)


def canonicalize(events: list[TraceEvent]) -> list[TraceEvent]:
    """Follow transform lineage: a scaled row is the same row as the raw one it came from, so every
    hash is replaced by the hash of its earliest ancestor."""
    root: dict[int, int] = {}
    for e in events:
        out_rows = e.extra.get("out_rows")
        src = e.extra.get("rows_list") or []
        e.rows = {root.get(h, h) for h in e.rows}
        if out_rows and len(src) == len(out_rows):
            for o, i in zip(out_rows, src, strict=True):
                root[o] = root.get(i, i)
    return events


def analyze(events: list[TraceEvent], min_rows: int = 5) -> list[TraceFinding]:
    events = canonicalize(events)
    out: list[TraceFinding] = []
    seen: set[tuple[str, int]] = set()

    def add(t: str, line: int, detail: str, n: int) -> None:
        if (t, line) not in seen and n >= min_rows:
            seen.add((t, line))
            out.append(TraceFinding(t, line, detail, n))

    splits = [(i, e) for i, e in enumerate(events) if e.op == "split"]
    test_sides = [(i, e) for i, e in splits if e.extra.get("side") == "test"]
    train_sides = [(i, e) for i, e in splits if e.extra.get("side") == "train"]
    # rows on both sides of the same split
    for i, te in test_sides:
        for j, tr in train_sides:
            if tr.extra.get("pair") == te.extra.get("pair") and abs(i - j) <= 1:
                shared = te.rows & tr.rows
                add(
                    "data.leakage.duplicate_across_split",
                    te.line,
                    f"{len(shared)} identical rows on both sides",
                    len(shared),
                )
    fits = [(i, e) for i, e in enumerate(events) if e.op in ("fit", "fit_transform", "fit_predict")]
    for i, f in fits:
        if not f.rows:
            continue
        # test rows from an earlier split reach this fit
        for j, te in test_sides:
            if j < i and f.rows & te.rows:
                n = len(f.rows & te.rows)
                is_model = _is_model(f.kind) and f.op == "fit"
                t = "data.leakage.test_in_training" if is_model else "data.leakage.preprocessing_before_split"
                add(
                    t,
                    f.line,
                    f"{n} rows of the test side (split at line {te.line}) were seen by {f.kind}.{f.op}",
                    n,
                )
        # a fit before a split whose test side it already saw
        for j, te in test_sides:
            if j > i and f.rows & te.rows and not _is_model(f.kind):
                n = len(f.rows & te.rows)
                add(
                    "data.leakage.preprocessing_before_split",
                    f.line,
                    f"{f.kind}.{f.op} saw {n} rows that the split at line {te.line} later held out",
                    n,
                )
    return out


def summarize(path: Path) -> TraceSummary:
    events, status, error = read_trace(path)
    return TraceSummary(status, error, len(events), analyze(events))

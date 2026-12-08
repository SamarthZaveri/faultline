"""Check specs, how they are generated, ranked and evaluated."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel

from faultline.contract import DatasetProfile, looks_like_id_name
from faultline.data.frame import row_hashes
from faultline.data.stats import psi, psi_from_counts
from faultline.schema import Finding, PipelineGraph, Severity

SEVERITY_WEIGHT = {
    Severity.critical: 5.0,
    Severity.high: 4.0,
    Severity.medium: 2.5,
    Severity.low: 1.5,
    Severity.info: 1.0,
}
KIND_WEIGHT = {
    "disjoint_rows": 3.0, "disjoint_keys": 3.0, "time_order": 3.0, "schema": 2.5, "drift_psi": 2.0,
    "categories": 1.5, "range": 1.5, "missing": 1.5, "duplicates": 1.5, "class_balance": 1.0,
}  # fmt: skip
Frames = Mapping[str, pd.DataFrame]  # data | train | test | reference


class CheckSpec(BaseModel):
    id: str
    kind: str
    dataset: str
    column: str | None = None
    params: dict[str, Any] = {}
    needs: list[str] = ["data"]  # which frames it reads
    reason: str  # the risk it guards and why this point was chosen
    node_id: str | None = None
    guards: str | None = None  # finding type it guards, or None for a contract check
    risk: float = 0.0
    proven: bool | None = None  # set by mutation.prove


class CheckResult(BaseModel):
    id: str
    passed: bool | None  # None: the frames it needs were not given
    detail: str


# ---- criticality ------------------------------------------------------------------------------------
def criticality(graph: PipelineGraph, findings: Sequence[Finding]) -> dict[str, float]:
    """Risk per graph node: centrality x external exposure x the findings on it (severity x
    confidence, which carries the model's probability for learned findings)."""
    degree: dict[str, int] = {n.id: 0 for n in graph.nodes}
    for e in graph.edges:
        degree[e.src] = degree.get(e.src, 0) + 1
        degree[e.dst] = degree.get(e.dst, 0) + 1
    top = max(degree.values(), default=0) or 1
    boundary = {e.dst for e in graph.edges if e.trust_boundary} | {
        e.src for e in graph.edges if e.trust_boundary
    }
    by_node: dict[str, float] = {}
    for f in findings:
        if f.location.node_id:
            w = SEVERITY_WEIGHT[f.severity] * max(f.confidence, 0.1)
            by_node[f.location.node_id] = by_node.get(f.location.node_id, 0.0) + w
    out = {}
    for n in graph.nodes:
        centrality = 0.5 + 0.5 * degree[n.id] / top
        exposure = 2.0 if (n.external or n.id in boundary) else 1.0
        out[n.id] = round(centrality * exposure * (1.0 + by_node.get(n.id, 0.0)), 3)
    return out


# ---- generation ---------------------------------------------------------------------------------------
def generate(
    contract: Mapping[str, Any],
    profile: DatasetProfile,
    findings: Sequence[Finding] = (),
    node_risk: Mapping[str, float] | None = None,
) -> list[CheckSpec]:
    name = str(contract["dataset"])
    node = f"data:{name}"
    base = (node_risk or {}).get(node, 1.0)
    types = {f.type for f in findings}
    out: list[CheckSpec] = []

    def add(kind: str, reason: str, column: str | None = None, params: dict[str, Any] | None = None,
            needs: Sequence[str] = ("data",), guards: str | None = None) -> None:  # fmt: skip
        boost = 2.0 if guards and guards in types else 1.0
        out.append(
            CheckSpec(
                id=f"{kind}:{name}" + (f":{column}" if column else ""),
                kind=kind,
                dataset=name,
                column=column,
                params=params or {},
                needs=list(needs),
                reason=reason,
                node_id=node,
                guards=guards,
                risk=round(base * KIND_WEIGHT[kind] * boost, 3),
            )
        )

    cols = dict(contract.get("columns") or {})
    add("schema", "The pipeline reads these columns; a missing or renamed one breaks it or silently drops a feature.",
        params={"columns": sorted(cols)}, guards="data.drift.schema")  # fmt: skip
    for c, spec in cols.items():
        if spec.get("role") == "identifier":
            continue
        add("missing", f"{c} is {profile_missing(profile, c):.1%} missing today; a jump means an upstream change.",
            c, {"max_missing_rate": spec["max_missing_rate"]}, guards="data.drift.missing_spike")  # fmt: skip
        if "range" in spec:
            add("range", f"{c} stays inside the range seen in the full data; values outside it are unit changes or injected rows.",
                c, {"lo": spec["range"][0], "hi": spec["range"][1], "min_share": 0.995}, guards="data.poisoning.injected_rows")  # fmt: skip
        if "allowed" in spec:
            add("categories", f"{c} has a fixed set of values; a new one is unseen by every encoder fit on training data.",
                c, {"allowed": spec["allowed"]}, guards="data.drift.new_category")  # fmt: skip
        drift = spec.get("drift", {})
        if drift.get("test", "").startswith("psi"):
            add("drift_psi", f"{c} is compared with the reference data (PSI); above {drift['psi_alert']} the model sees a different distribution.",
                c, {"psi_alert": drift["psi_alert"], "categorical": spec["kind"] == "categorical"},
                needs=("reference", "data"), guards="data.drift.covariate")  # fmt: skip
    add("duplicates", "Repeated rows inflate scores when copies land on both sides of a split.",
        params={"max_duplicate_rate": contract.get("max_duplicate_rate", 0.01)}, guards="data.leakage.duplicate_across_split")  # fmt: skip
    add("disjoint_rows", "Train and test must not share rows: the leakage invariant every score depends on.",
        needs=("train", "test"), guards="data.leakage.duplicate_across_split")  # fmt: skip
    split = dict(contract.get("split") or {})
    if split.get("strategy") == "group":
        add("disjoint_keys", f"The same {split['group_key']} on both sides lets the model recognise entities instead of generalising.",
            split["group_key"], needs=("train", "test"), guards="data.leakage.group_split")  # fmt: skip
    if split.get("strategy") == "temporal":
        add("time_order", f"Test rows must come after training rows in {split['time_column']}; otherwise the model sees the future.",
            split["time_column"], needs=("train", "test"), guards="data.leakage.temporal_split")  # fmt: skip
    if contract.get("target") and profile.minority_share is not None:
        add("class_balance", "The rare class must still be present; losing it makes every metric meaningless.",
            str(contract["target"]), {"min_share": round(profile.minority_share / 2, 5)}, guards="data.drift.label_prior")  # fmt: skip
    return out


def profile_missing(profile: DatasetProfile, column: str) -> float:
    return next((c.missing_rate for c in profile.columns if c.name == column), 0.0)


def budget(specs: Sequence[CheckSpec], n: int) -> list[CheckSpec]:
    """Greedy by risk covered per check (every check costs the same: one pass over sampled data)."""
    return sorted(specs, key=lambda s: (-s.risk, s.id))[:n]


# ---- evaluation -----------------------------------------------------------------------------------------
def _content(df: pd.DataFrame) -> list[str]:
    return [str(c) for c in df.columns if not looks_like_id_name(str(c))]


def evaluate(spec: CheckSpec, frames: Frames) -> CheckResult:
    if any(k not in frames for k in spec.needs):
        return CheckResult(id=spec.id, passed=None, detail=f"needs {spec.needs}")
    p, col = spec.params, spec.column
    df = frames.get("data", frames.get("train"))
    assert df is not None
    ok, detail = True, "ok"
    if spec.kind == "schema":
        missing = [c for c in p["columns"] if c not in df.columns]
        ok, detail = not missing, f"missing columns: {missing}" if missing else "ok"
    elif (
        col is not None
        and spec.kind in ("missing", "range", "categories", "class_balance")
        and col not in df.columns
    ):
        ok, detail = False, f"column {col} is absent"
    elif spec.kind == "missing":
        rate = float(df[col].isna().mean())
        ok, detail = rate <= p["max_missing_rate"], f"missing rate {rate:.3f} (max {p['max_missing_rate']})"
    elif spec.kind == "range":
        v = pd.to_numeric(df[col], errors="coerce").dropna()
        share = float(((v >= p["lo"]) & (v <= p["hi"])).mean()) if len(v) else 1.0
        ok, detail = share >= p["min_share"], f"{share:.4f} of values inside [{p['lo']}, {p['hi']}]"
    elif spec.kind == "categories":
        unseen = sorted(set(df[col].dropna().astype(str)) - {str(a) for a in p["allowed"]})
        ok, detail = not unseen, f"{len(unseen)} unseen values" if unseen else "ok"
    elif spec.kind == "class_balance":
        share = float(df[col].value_counts(normalize=True).min()) if df[col].notna().any() else 0.0
        classes_ok = df[col].nunique(dropna=True) >= 2
        ok, detail = (
            classes_ok and share >= p["min_share"],
            f"smallest class share {share:.4f} (min {p['min_share']})",
        )
    elif spec.kind == "duplicates":
        cols = _content(df)
        rate = float(pd.Series(row_hashes(df, cols)).duplicated().mean()) if cols and len(df) else 0.0
        ok, detail = (
            rate <= p["max_duplicate_rate"],
            f"duplicate rate {rate:.4f} (max {p['max_duplicate_rate']})",
        )
    elif spec.kind == "disjoint_rows":
        tr, te = frames["train"], frames["test"]
        cols = [c for c in _content(te) if c in tr.columns]
        shared = len(set(row_hashes(tr, cols)) & set(row_hashes(te, cols))) if cols else 0
        ok, detail = shared == 0, f"{shared} rows on both sides"
    elif spec.kind == "disjoint_keys":
        shared = len(set(frames["train"][col].dropna()) & set(frames["test"][col].dropna()))
        ok, detail = shared == 0, f"{shared} {col} values on both sides"
    elif spec.kind == "time_order":
        last = pd.to_datetime(frames["train"][col], errors="coerce").max()
        first = pd.to_datetime(frames["test"][col], errors="coerce").min()
        ok, detail = bool(last <= first), f"train ends {last}, test starts {first}"
    elif spec.kind == "drift_psi":
        ref, cur = frames["reference"], frames["data"]
        if col not in ref.columns or col not in cur.columns:
            ok, detail = False, f"column {col} is absent"
        elif p.get("categorical"):
            keys = sorted(set(ref[col].dropna().astype(str)) | set(cur[col].dropna().astype(str)))
            rc = ref[col].astype(str).value_counts().reindex(keys, fill_value=0).to_numpy()
            cc = cur[col].astype(str).value_counts().reindex(keys, fill_value=0).to_numpy()
            value = float(psi_from_counts(rc, cc))
            ok, detail = value <= p["psi_alert"], f"PSI {value:.3f} (alert {p['psi_alert']})"
        else:
            r = pd.to_numeric(ref[col], errors="coerce").dropna().to_numpy()
            c = pd.to_numeric(cur[col], errors="coerce").dropna().to_numpy()
            value = float(psi(r, c)) if len(r) and len(c) else 0.0
            ok, detail = value <= p["psi_alert"], f"PSI {value:.3f} (alert {p['psi_alert']})"
    else:
        return CheckResult(id=spec.id, passed=None, detail=f"unknown kind {spec.kind}")
    return CheckResult(id=spec.id, passed=bool(ok), detail=detail)


def run_checks(specs: Sequence[CheckSpec], frames: Frames) -> list[CheckResult]:
    return [evaluate(s, frames) for s in specs]


# ---- mutation proof ---------------------------------------------------------------------------------------
def mutate(spec: CheckSpec, frames: Frames, seed: int = 0) -> dict[str, pd.DataFrame] | None:
    """The frames with the fault this check guards put in; None when the fault can't be made here."""
    rng = np.random.default_rng(seed)
    out = {k: v.copy() for k, v in frames.items()}
    col, p = spec.column, spec.params
    key = "data" if "data" in out else "train"
    df = out.get(key)
    if df is None or len(df) < 10:
        return None
    n = len(df)
    pick = rng.choice(n, size=max(1, n // 3), replace=False)
    if spec.kind == "schema":
        if not p["columns"]:
            return None
        out[key] = df.drop(columns=[p["columns"][0]])
    elif spec.kind == "missing" and col:
        df.iloc[
            rng.choice(n, size=min(n, int(n * (p["max_missing_rate"] + 0.3)) + 1), replace=False),
            df.columns.get_loc(col),
        ] = np.nan
    elif spec.kind == "range" and col:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        df.iloc[pick, df.columns.get_loc(col)] = (
            float(p["hi"]) + abs(float(p["hi"]) - float(p["lo"])) * 10 + 1
        )
    elif spec.kind == "categories" and col:
        df[col] = df[col].astype(object)
        df.iloc[pick, df.columns.get_loc(col)] = "__unseen__"
    elif spec.kind == "class_balance" and col:
        rare = df[col].value_counts().idxmin()
        out[key] = df[df[col] != rare]
    elif spec.kind == "duplicates":
        out[key] = pd.concat([df, df.iloc[pick]], ignore_index=True)
    elif spec.kind == "disjoint_rows":
        tr, te = out["train"], out["test"]
        out["test"] = pd.concat(
            [te, tr.iloc[: max(5, len(tr) // 20)][[c for c in te.columns if c in tr.columns]]],
            ignore_index=True,
        )
    elif spec.kind == "disjoint_keys" and col:
        te = out["test"]
        te.iloc[: max(1, len(te) // 10), te.columns.get_loc(col)] = out["train"][col].iloc[0]
    elif spec.kind == "time_order" and col:
        out["train"], out["test"] = out["test"], out["train"]
    elif spec.kind == "drift_psi" and col:
        cur = out["data"]
        if p.get("categorical"):
            top = cur[col].mode().iloc[0]
            cur.iloc[
                rng.choice(len(cur), size=int(len(cur) * 0.7), replace=False), cur.columns.get_loc(col)
            ] = top
        else:
            v = pd.to_numeric(cur[col], errors="coerce")
            cur[col] = v + 3 * (float(v.std()) or 1.0)
    else:
        return None
    return out


def prove(specs: Sequence[CheckSpec], frames: Frames, seed: int = 0) -> list[CheckSpec]:
    """Keep checks that pass on clean data and fail on their fault; `proven` records the outcome.
    A check that can't be evaluated on the given frames stays, marked proven=None."""
    kept = []
    for s in specs:
        clean = evaluate(s, frames)
        if clean.passed is None:
            kept.append(s.model_copy(update={"proven": None}))
            continue
        mutated = mutate(s, frames, seed)
        fails = mutated is not None and evaluate(s, mutated).passed is False
        if clean.passed and fails:
            kept.append(s.model_copy(update={"proven": True}))
    return kept

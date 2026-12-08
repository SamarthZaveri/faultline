"""Phase 4 v1.1: a LightGBM classifier for pipeline issues, trained on the per-notebook labels.

One row per (notebook, issue type). Features are what the rules already collect (findings per
type and rule, with confidence), the structural facts the rule dataflow sees (`dataflow_facts`,
`fit_facts`: how holdouts are cut, what is fit before them, what is picked on them) and the
competition label (what the data requires). The target is whether the notebook is labeled with
that issue type.

v1 used ~35 regex code facts and the notebook length; v1.1 replaces them with the structural facts
(the regexes were the noisiest features on dev) and adds a per-type **policy**: on train
out-of-fold predictions each type picks whichever of rules / model / either / both scores best,
so the model only speaks where it beats the rules (DECISIONS 2026-11-04: best method wins).

Training uses the train split only. Thresholds and policies come from out-of-fold train
predictions (folds grouped by competition, like the corpus splits); dev is scored once, next to
the rules on the same rows. Test needs final=True. Artifacts are LightGBM text + JSON (no pickle)
under models/notebook_lgbm/<version>/ with a SHA-256 manifest.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from faultline.detectors.fit import fit_facts
from faultline.detectors.leakage import FACT_KEYS, dataflow_facts
from faultline.discovery.sources import SourceFile, SourceKind
from faultline.eval.notebooks import LabeledNotebook, TypeScore, competition_profile, rule_findings
from faultline.schema import Finding

VERSION = "1.1"
# Issue types the model predicts: the labeled data issues with enough train examples to learn from.
MODEL_TYPES = (
    "data.leakage.preprocessing_before_split",
    "data.leakage.tuning_on_test",
    "data.leakage.temporal_split",
    "data.leakage.feature_selection_full",
    "data.leakage.group_split",
    "data.leakage.target_derived",
    "data.leakage.test_in_training",
    "data.leakage.resampling_before_split",
    "data.fit.unstratified_split",
    "data.fit.single_split_small",
    "data.fit.metric_mismatch",
    "data.fit.id_as_feature",
)
SPLIT_TYPES = ("random", "group", "temporal")
TASKS = ("binary", "multiclass", "multilabel", "ordinal", "regression")
Policy = Literal["rules", "model", "either", "both"]
POLICIES: tuple[Policy, ...] = ("rules", "model", "either", "both")
FIT_FACT_KEYS = tuple(fit_facts(SourceFile("x.py", SourceKind.python, "")))  # the fit-fact names, in order


def feature_names(rule_ids: Sequence[str]) -> list[str]:
    return [
        *(f"type={t}" for t in MODEL_TYPES),
        "rule_hits_this_type",
        "rule_max_conf_this_type",
        *(f"rule={r}" for r in rule_ids),
        *(f"flow={k}" for k in FACT_KEYS),
        *(f"fit={k}" for k in FIT_FACT_KEYS),
        *(f"split={s}" for s in SPLIT_TYPES),
        *(f"task={t}" for t in TASKS),
        "stratify",
        "small",
    ]


def notebook_facts(nb: LabeledNotebook) -> list[float]:
    """Structural facts with the competition context the rules get (profile + group keys)."""
    lab = nb.competition_label
    profiles = [competition_profile(nb.competition, lab)] if lab is not None else []
    keys = frozenset(k for p in profiles for k in p.group_keys)
    flow = dataflow_facts(nb.src, keys)
    fit = fit_facts(nb.src, profiles)
    return [*(flow[k] for k in FACT_KEYS), *(fit[k] for k in FIT_FACT_KEYS)]


def notebook_rows(nb: LabeledNotebook, findings: list[Finding], rule_ids: Sequence[str]) -> np.ndarray:
    """One feature row per MODEL_TYPES entry for this notebook."""
    by_rule = [float(sum(f.evidence.rule_id == r for f in findings)) for r in rule_ids]
    facts = notebook_facts(nb)
    lab = nb.competition_label
    comp = [
        *(float(lab is not None and lab.split_type == s) for s in SPLIT_TYPES),
        *(float(lab is not None and lab.task == t) for t in TASKS),
        float(lab is not None and lab.stratify),
        float(lab is not None and lab.small),
    ]
    rows = []
    for t in MODEL_TYPES:
        hits = [f for f in findings if f.type == t]
        rows.append(
            [
                *(float(t == u) for u in MODEL_TYPES),
                float(len(hits)),
                max((f.confidence for f in hits), default=0.0),
                *by_rule,
                *facts,
                *comp,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


class Dataset(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    X: Any  # np.ndarray (n_notebooks * len(MODEL_TYPES), n_features)
    y: Any  # np.ndarray of 0/1
    groups: list[str]  # competition per row
    rule_pred: Any  # np.ndarray of 0/1: the rules flag this type in this notebook
    notebooks: list[str]


def build_dataset(
    notebooks: Sequence[LabeledNotebook], rule_ids: Sequence[str] | None = None
) -> tuple[Dataset, list[str]]:
    scanned = [(nb, rule_findings(nb, context=True)) for nb in notebooks]
    if rule_ids is None:  # fixed by the train split; dev/test reuse it
        rule_ids = sorted({f.evidence.rule_id for _, fs in scanned for f in fs})
    xs, ys, groups, rule_pred, names = [], [], [], [], []
    for nb, findings in scanned:
        xs.append(notebook_rows(nb, findings, rule_ids))
        labeled = {i.type for i in nb.label.issues}
        found = {f.type for f in findings}
        for t in MODEL_TYPES:
            ys.append(int(t in labeled))
            rule_pred.append(int(t in found))
            groups.append(nb.competition)
            names.append(f"{nb.competition}/{nb.rel}::{t}")
    width = len(feature_names(rule_ids))
    X = np.vstack(xs) if xs else np.zeros((0, width))
    return (
        Dataset(X=X, y=np.asarray(ys), groups=groups, rule_pred=np.asarray(rule_pred), notebooks=names),
        list(rule_ids),
    )


PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "n_estimators": 300,
    "num_leaves": 15,
    "min_child_samples": 10,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "verbose": -1,
}


def _model(seed: int) -> Any:
    import lightgbm as lgb  # the ml extra

    return lgb.LGBMClassifier(**PARAMS, random_state=seed)


def oof_predictions(ds: Dataset, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold probabilities, folds grouped by competition."""
    from sklearn.model_selection import GroupKFold

    oof = np.zeros(len(ds.y))
    for trn, val in GroupKFold(n_splits=n_folds).split(ds.X, ds.y, ds.groups):
        m = _model(seed).fit(ds.X[trn], ds.y[trn])
        oof[val] = m.predict_proba(ds.X[val])[:, 1]
    return oof


def type_index(n_rows: int) -> np.ndarray:
    return np.tile(np.arange(len(MODEL_TYPES)), n_rows // len(MODEL_TYPES))


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def pick_thresholds(y: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    """Per type, the threshold with the best F1 on out-of-fold predictions (0.5 if no positives)."""
    idx = type_index(len(y))
    out: dict[str, float] = {}
    for k, t in enumerate(MODEL_TYPES):
        yt, pt = y[idx == k], prob[idx == k]
        best, best_f1 = 0.5, -1.0
        for th in np.arange(0.05, 0.96, 0.05):
            f1 = _f1(yt, pt >= th)
            if f1 > best_f1:
                best, best_f1 = float(th), f1
        out[t] = round(best, 2)
    return out


def combine(policy: Policy, rules: np.ndarray, model: np.ndarray) -> np.ndarray:
    r, m = rules.astype(bool), model.astype(bool)
    if policy == "rules":
        return r.astype(int)
    if policy == "model":
        return m.astype(int)
    if policy == "either":
        return (r | m).astype(int)
    return (r & m).astype(int)


def pick_policies(y: np.ndarray, rules: np.ndarray, model: np.ndarray) -> dict[str, Policy]:
    """Per type, the combination with the best out-of-fold F1; ties go to the rules (simpler,
    explainable), then to the fewest moving parts."""
    idx = type_index(len(y))
    out: dict[str, Policy] = {}
    for k, t in enumerate(MODEL_TYPES):
        sel = idx == k
        best: Policy = "rules"
        best_f1 = _f1(y[sel], rules[sel].astype(bool))
        for p in POLICIES[1:]:
            f1 = _f1(y[sel], combine(p, rules[sel], model[sel]).astype(bool))
            if f1 > best_f1 + 1e-9:
                best, best_f1 = p, f1
        out[t] = best
    return out


def apply_policies(policies: dict[str, Policy], rules: np.ndarray, model: np.ndarray) -> np.ndarray:
    idx = type_index(len(rules))
    out = np.zeros(len(rules), dtype=int)
    for k, t in enumerate(MODEL_TYPES):
        sel = idx == k
        out[sel] = combine(policies[t], rules[sel], model[sel])
    return out


def score_by_type(y: np.ndarray, pred: np.ndarray) -> dict[str, TypeScore]:
    idx = type_index(len(y))
    return {
        t: TypeScore(
            tp=int(((pred == 1) & (y == 1) & (idx == k)).sum()),
            fp=int(((pred == 1) & (y == 0) & (idx == k)).sum()),
            fn=int(((pred == 0) & (y == 1) & (idx == k)).sum()),
        )
        for k, t in enumerate(MODEL_TYPES)
    }


class ModelReport(BaseModel):
    version: str = VERSION
    train_notebooks: int
    eval_split: str
    eval_notebooks: int
    thresholds: dict[str, float]
    policies: dict[str, str]
    oof_model: dict[str, TypeScore]  # train, out of fold
    oof_rules: dict[str, TypeScore]
    oof_policy: dict[str, TypeScore]
    eval_model: dict[str, TypeScore]
    eval_rules: dict[str, TypeScore]
    eval_policy: dict[str, TypeScore]
    top_features: list[tuple[str, float]]
    artifacts: dict[str, str] = {}  # file -> sha256


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_artifacts(
    out_dir: Path,
    model: Any,
    rule_ids: Sequence[str],
    thresholds: dict[str, float],
    policies: dict[str, Policy],
) -> dict[str, str]:
    """LightGBM text + JSON config, with a manifest of SHA-256 hashes (loaders verify it)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(out_dir / "model.txt"))
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "version": VERSION,
                "types": list(MODEL_TYPES),
                "rule_ids": list(rule_ids),
                "features": feature_names(rule_ids),
                "thresholds": thresholds,
                "policies": policies,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    hashes = {name: _sha256(out_dir / name) for name in ("model.txt", "config.json")}
    (out_dir / "MANIFEST.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return hashes


def train_and_evaluate(
    train: Sequence[LabeledNotebook],
    evaluate: Sequence[LabeledNotebook],
    eval_split: str,
    out_dir: Path | None = None,
    seed: int = 0,
) -> ModelReport:
    tr, rule_ids = build_dataset(train)
    ev, _ = build_dataset(evaluate, rule_ids)
    oof = oof_predictions(tr, seed=seed)
    thresholds = pick_thresholds(tr.y, oof)
    th_tr = np.array([thresholds[MODEL_TYPES[k]] for k in type_index(len(tr.y))])
    oof_pred = (oof >= th_tr).astype(int)
    policies = pick_policies(tr.y, tr.rule_pred, oof_pred)
    model = _model(seed).fit(tr.X, tr.y)
    prob = model.predict_proba(ev.X)[:, 1] if len(ev.y) else np.zeros(0)
    th_ev = np.array([thresholds[MODEL_TYPES[k]] for k in type_index(len(ev.y))])
    ev_pred = (prob >= th_ev).astype(int)
    names = feature_names(rule_ids)
    gains = model.booster_.feature_importance(importance_type="gain")
    top = sorted(zip(names, (float(g) for g in gains), strict=True), key=lambda x: -x[1])[:15]
    artifacts = save_artifacts(out_dir, model, rule_ids, thresholds, policies) if out_dir else {}
    return ModelReport(
        train_notebooks=len(tr.y) // len(MODEL_TYPES),
        eval_split=eval_split,
        eval_notebooks=len(ev.y) // len(MODEL_TYPES),
        thresholds=thresholds,
        policies=dict(policies),
        oof_model=score_by_type(tr.y, oof_pred),
        oof_rules=score_by_type(tr.y, tr.rule_pred),
        oof_policy=score_by_type(tr.y, apply_policies(policies, tr.rule_pred, oof_pred)),
        eval_model=score_by_type(ev.y, ev_pred),
        eval_rules=score_by_type(ev.y, ev.rule_pred),
        eval_policy=score_by_type(ev.y, apply_policies(policies, ev.rule_pred, ev_pred)),
        top_features=top,
        artifacts=artifacts,
    )


def _micro(scores: dict[str, TypeScore]) -> TypeScore:
    return TypeScore(
        tp=sum(s.tp for s in scores.values()),
        fp=sum(s.fp for s in scores.values()),
        fn=sum(s.fn for s in scores.values()),
    )


def _f(v: float | None) -> str:
    return "  –  " if v is None else f"{v:5.1%}"


def summarize_model(r: ModelReport) -> str:
    def block(
        title: str, rules: dict[str, TypeScore], model: dict[str, TypeScore], policy: dict[str, TypeScore]
    ) -> list[str]:
        rows = [
            title,
            f"{'type':42} {'rules P/R/F1':>21}   {'model P/R/F1':>21}   {'policy F1':>9}  {'n':>4}",
        ]
        for t in MODEL_TYPES:
            ru, m, po = rules[t], model[t], policy[t]
            rows.append(
                f"{t:42} {_f(ru.precision)} {_f(ru.recall)} {_f(ru.f1)}   {_f(m.precision)} {_f(m.recall)} "
                f"{_f(m.f1)}   {_f(po.f1)} {r.policies[t]:>6}  {m.tp + m.fn:4d}"
            )
        mr, mm, mp = _micro(rules), _micro(model), _micro(policy)
        rows.append(
            f"{'micro':42} {_f(mr.precision)} {_f(mr.recall)} {_f(mr.f1)}   {_f(mm.precision)} {_f(mm.recall)} "
            f"{_f(mm.f1)}   {_f(mp.f1)}"
        )
        return rows

    out = [
        (
            f"LightGBM v{r.version}: trained on {r.train_notebooks} train notebooks, evaluated on "
            f"{r.eval_notebooks} {r.eval_split} notebooks (thresholds and per-type policy from out-of-fold "
            "train predictions)"
        ),
        "",
        *block(f"{r.eval_split} (held out)", r.eval_rules, r.eval_model, r.eval_policy),
        "",
        *block("train, out of fold (folds grouped by competition)", r.oof_rules, r.oof_model, r.oof_policy),
        "",
        "top features (gain): " + ", ".join(f"{n} {g:.0f}" for n, g in r.top_features[:10]),
    ]
    return "\n".join(out)

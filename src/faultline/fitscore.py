"""Fit score (pillar 3): how well a pipeline matches the data it runs on, 0-100, with coverage.

Weighted checks over five areas (split validity, leakage, data handling, evaluation, robustness).
A check counts only when it can be judged: the code has the construct it is about, and, for the
data-dependent ones, a dataset profile says what the data needs. Coverage (judged / all checks)
is reported next to the score, so a score built on 3 of 16 checks doesn't look as certain as one
built on 14. The weights are hand-set (v0); PHASES 3b replaces them with a model fit to the
measured optimism gap only if that predicts better on dev.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import BaseModel

from faultline.contract import DatasetProfile
from faultline.detectors.fit import fit_facts
from faultline.detectors.leakage import dataflow_facts
from faultline.discovery.sources import SourceFile
from faultline.schema import Finding

Facts = dict[str, float]


@dataclass(frozen=True)
class Check:
    id: str
    area: str
    weight: float
    types: tuple[str, ...]  # finding types that fail it
    judged: Callable[[Facts], bool]
    what: str


def _split(f: Facts) -> bool:
    return f["splits"] > 0 or f["fit_splits"] > 0


CHECKS: tuple[Check, ...] = (
    Check("split.temporal", "split validity", 3, ("data.leakage.temporal_split",), lambda f: _split(f) and f["has_profile"] > 0, "validation respects time order when the data is time-ordered"),
    Check("split.group", "split validity", 3, ("data.leakage.group_split",), lambda f: _split(f) and f["has_profile"] > 0, "an entity's rows stay on one side of the split"),
    Check("split.stratify", "split validity", 1, ("data.fit.unstratified_split",), lambda f: _split(f) and f["profile_classification"] > 0, "rare classes are stratified"),
    Check("split.single_small", "split validity", 1, ("data.fit.single_split_small",), lambda f: _split(f) and f["has_profile"] > 0, "small data is cross-validated, not scored on one holdout"),
    Check("leak.preprocessing", "leakage", 3, ("data.leakage.preprocessing_before_split",), lambda f: _split(f) and f["fits_transformer"] + f["fits_stat"] > 0, "transforms and statistics are fit on training rows only"),
    Check("leak.selection", "leakage", 2, ("data.leakage.feature_selection_full",), lambda f: _split(f) and f["fits_transformer"] + f["importances"] > 0, "features are selected inside the training rows"),
    Check("leak.resampling", "leakage", 2, ("data.leakage.resampling_before_split",), lambda f: _split(f) and f["fits_resample"] > 0, "resampling happens after the split"),
    Check("leak.target", "leakage", 3, ("data.leakage.target_derived",), _split, "no feature is computed from the label of held-out rows"),
    Check("leak.test_in_training", "leakage", 4, ("data.leakage.test_in_training",), lambda f: _split(f) and f["fits_model"] > 0, "the model never trains on rows it is scored on"),
    Check("leak.tuning", "leakage", 2, ("data.leakage.tuning_on_test",), lambda f: _split(f) and f["fits_early_stop"] + f["best_loops"] + f["sweep_loops"] > 0, "choices are not made on the set that is reported"),
    Check("leak.duplicates", "leakage", 2, ("data.leakage.duplicate_across_split",), lambda f: _split(f) and f["has_profile"] > 0, "identical rows don't sit on both sides"),
    Check("data.schema", "data handling", 2, ("data.fit.schema_mismatch",), lambda f: f["has_columns"] > 0, "the code reads columns the data has"),
    Check("data.id", "data handling", 1, ("data.fit.id_as_feature",), lambda f: f["has_columns"] + f["fit_feature_lists"] > 0, "row identifiers are not model features"),
    Check("eval.metric", "evaluation", 2, ("data.fit.metric_mismatch",), lambda f: f["has_profile"] > 0 and f["fit_accuracy_lines"] + f["fit_score_lines"] + f["fit_other_metric_lines"] + f["fit_auc"] + f["fit_logloss"] > 0, "the reported metric suits the data and the task"),
    Check("robust.dependencies", "robustness", 1, ("pipeline.dependency.unpinned", "pipeline.dependency.suspicious_package"), lambda f: True, "dependencies are pinned and real"),
    Check("robust.loading", "robustness", 1, ("pipeline.deserialization.unsafe", "pipeline.supply_chain.unverified_download", "pipeline.supply_chain.trust_remote_code"), lambda f: True, "data and models are loaded safely"),
)  # fmt: skip


class CheckResult(BaseModel):
    id: str
    area: str
    weight: float
    judged: bool
    passed: bool | None  # None: not judged
    what: str
    lines: list[int] = []


class FitScore(BaseModel):
    file: str
    score: float | None  # None when nothing could be judged
    coverage: float  # judged checks / all checks
    judged: int
    total: int
    by_area: dict[str, float]
    checks: list[CheckResult]

    def summary(self) -> str:
        if self.score is None:
            return f"{self.file}: no check could be judged (coverage 0/{self.total})"
        failed = [c for c in self.checks if c.passed is False]
        rows = [
            f"{self.file}: fit score {self.score:.0f}/100, coverage {self.judged}/{self.total} checks ({self.coverage:.0%})"
        ]
        rows += [f"  FAIL {c.id:22s} (-{c.weight:g}) {c.what}; lines {c.lines}" for c in failed]
        return "\n".join(rows)


def collect_facts(src: SourceFile, profile: DatasetProfile | None) -> Facts:
    profiles = [profile] if profile is not None else []
    keys = frozenset(profile.group_keys) if profile is not None else frozenset()
    facts = {**dataflow_facts(src, keys), **fit_facts(src, profiles)}
    facts["has_profile"] = float(profile is not None)
    facts["has_columns"] = float(profile is not None and bool(profile.columns))
    return facts


def fit_score(
    src: SourceFile, findings: Sequence[Finding], profile: DatasetProfile | None = None
) -> FitScore:
    """Score one file from its own findings (`findings` may hold other files' too; they are ignored)."""
    facts = collect_facts(src, profile)
    mine = [f for f in findings if f.location.file == src.path]
    results: list[CheckResult] = []
    for c in CHECKS:
        hits = [f for f in mine if f.type in c.types]
        judged = c.judged(facts) or bool(hits)  # a finding proves the check applies
        results.append(
            CheckResult(
                id=c.id,
                area=c.area,
                weight=c.weight,
                judged=judged,
                passed=(not hits) if judged else None,
                what=c.what,
                lines=sorted({f.location.line_start for f in hits if f.location.line_start}),
            )
        )
    done = [r for r in results if r.judged]
    total_w = sum(r.weight for r in done)
    lost = sum(r.weight for r in done if r.passed is False)
    areas: dict[str, float] = {}
    for area in dict.fromkeys(c.area for c in CHECKS):
        rs = [r for r in done if r.area == area]
        w = sum(r.weight for r in rs)
        if w:
            areas[area] = round(100 * (1 - sum(r.weight for r in rs if r.passed is False) / w), 1)
    return FitScore(
        file=src.path,
        score=round(100 * (1 - lost / total_w), 1) if total_w else None,
        coverage=round(len(done) / len(results), 3),
        judged=len(done),
        total=len(results),
        by_area=areas,
        checks=results,
    )

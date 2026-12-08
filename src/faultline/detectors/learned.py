"""The learned detector: findings from the exported code encoder (Phase 4 v2).

It speaks only where its per-type policy (chosen on held-out train competitions at training time)
says the model adds something: `model` or `either` types get findings at the best site; `both`
types are handled in `scan` by dropping rule findings the model doesn't confirm; `rules` types get
nothing from here. Confidence is the model's probability.
"""

from __future__ import annotations

from pathlib import Path

from faultline.contract import DatasetProfile
from faultline.detectors.base import make_finding
from faultline.discovery.sources import SourceFile
from faultline.model.infer import EncoderModel
from faultline.model.sites import context_from_profile
from faultline.schema import Finding, Severity

SEVERITY = {
    "data.leakage.preprocessing_before_split": Severity.high,
    "data.leakage.tuning_on_test": Severity.high,
    "data.leakage.temporal_split": Severity.high,
    "data.leakage.feature_selection_full": Severity.high,
    "data.leakage.group_split": Severity.high,
    "data.leakage.target_derived": Severity.high,
    "data.leakage.test_in_training": Severity.critical,
    "data.leakage.resampling_before_split": Severity.high,
    "data.fit.unstratified_split": Severity.low,
    "data.fit.single_split_small": Severity.low,
    "data.fit.metric_mismatch": Severity.medium,
    "data.fit.id_as_feature": Severity.medium,
}


class LearnedDetector:
    name = "encoder"
    version = "2.0"

    def __init__(self, model: EncoderModel, prefix: str = "<split:unknown>") -> None:
        self.model = model
        self.prefix = prefix

    @classmethod
    def load(cls, model_dir: Path) -> LearnedDetector:
        return cls(EncoderModel.load(model_dir))

    def with_profile(self, profile: DatasetProfile | None) -> LearnedDetector:
        return LearnedDetector(self.model, context_from_profile(profile))

    def confirmed(self, src: SourceFile) -> set[str]:
        """Types the model confirms (probability over threshold), for the `both` policy."""
        return {
            p.type
            for p in self.model.predict(src, self.prefix)
            if p.probability >= self.model.thresholds[p.type]
        }

    def detect(self, src: SourceFile) -> list[Finding]:
        if not src.is_code:
            return []
        out = []
        for p in self.model.predict(src, self.prefix):
            policy = self.model.policies[p.type]
            if policy not in ("model", "either") or p.probability < self.model.thresholds[p.type]:
                continue
            short = p.type.split(".")[-1].replace("_", " ")
            out.append(
                make_finding(
                    self,
                    src,
                    type=p.type,
                    title=f"Learned: {short} (p={p.probability:.2f})",
                    severity=SEVERITY.get(p.type, Severity.medium),
                    confidence=round(p.probability, 3),
                    line=p.line,
                    rule_id="model.encoder_v2",
                    explanation=f"The code encoder scores this {p.site_kind} site {p.probability:.0%} for "
                    f"{p.type}; the rules did not report it here. Check the site and the data it touches.",
                    metrics={"probability": round(p.probability, 4), "site_kind": p.site_kind},
                )
            )
        return out

"""Triage: fix, escalate or skip, by expected reward.

The judge's reward for each action is fixed once two facts are known: is the finding a real
problem, and does a verified patch exist. The second is known at decision time; only the first is
uncertain. So triage is cost-sensitive classification, not reinforcement learning: estimate
P(real) and take the action with the highest expected reward under the judge's table
(`expected_rewards`). Exploration (the earlier LinUCB bandit) adds nothing when every action's
reward can be computed from the labels (DECISIONS 2026-12-08).

P(real) is a logistic regression on the finding features: whether a verified template exists,
the rule's confidence and severity, the finding family, and the trained code encoder's
probability for this issue type in this file (0.5 and has_model=0 when no encoder is loaded). It
is fit on train-split sites (`agents.train`) and saved as JSON. Untrained, `heuristic` is used:
fix when a verified patch exists, escalate real-looking problems without one, skip the weakest.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from faultline.agents.judge import ACTIONS, REWARDS, Action
from faultline.discovery.sources import SourceKind
from faultline.schema import Finding, Tier

FEATURES = (
    "bias", "has_patch", "patch_verified", "tier1", "confidence", "severity", "model_prob", "has_model",
    "is_leakage", "is_fit", "is_pipeline", "is_notebook",
)  # fmt: skip


def features(
    finding: Finding,
    has_patch: bool,
    patch_verified: bool,
    model_prob: float | None = None,
    kind: SourceKind = SourceKind.python,
) -> np.ndarray:
    t = finding.type
    return np.asarray(
        [
            1.0,
            float(has_patch),
            float(patch_verified),
            float(finding.tier == Tier.tier1),
            finding.confidence,
            1.0 - finding.severity.rank / 4.0,
            0.5 if model_prob is None else model_prob,
            float(model_prob is not None),
            float(t.startswith("data.leakage")),
            float(t.startswith("data.fit")),
            float(t.startswith("pipeline.")),
            float(kind == SourceKind.notebook),
        ],
        dtype=np.float64,
    )


def heuristic(x: np.ndarray) -> Action:
    f = dict(zip(FEATURES, x, strict=True))
    if f["patch_verified"]:
        return "fix"
    belief = max(f["confidence"], f["model_prob"] if f["has_model"] else 0.0)
    return "escalate" if belief >= 0.5 or f["severity"] >= 0.75 else "skip"


def expected_rewards(p_real: float, verified: bool) -> dict[Action, float]:
    """Expected judge reward of each action, given P(real) and whether a verified patch exists.
    The episode bonus (all needed fixes correct) is left out: it only ever favours fixing, and a
    fix already wins whenever P(real) is past about 0.3. A verified patch that fails a hidden check
    cannot be foreseen here; the judge still charges it."""
    r, p = REWARDS, p_real
    skip = p * r["skip_needed_fix"] + (1 - p) * r["skip_no_fix_needed"]
    if verified:
        fix = p * r["correct_fix"] + (1 - p) * r["wrong_fix_caught"]
        escalate = r["escalate_trivial"]
    else:
        fix = r["wrong_fix_caught"]
        escalate = p * r["escalate_needed_human"] + (1 - p) * r["escalate_trivial"]
    return {"fix": fix, "escalate": escalate, "skip": skip}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class TriagePolicy:
    """Logistic regression for P(real), then the best action by expected reward."""

    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = l2
        self.w: np.ndarray | None = None
        self.sites = 0

    def fit(self, x: np.ndarray, y: np.ndarray) -> TriagePolicy:
        """Newton's method with an L2 penalty (the bias is not penalized)."""
        w = np.zeros(x.shape[1])
        penalty = np.full(x.shape[1], self.l2)
        penalty[FEATURES.index("bias")] = 0.0
        for _ in range(100):
            p = _sigmoid(x @ w)
            grad = x.T @ (p - y) + penalty * w
            hess = x.T @ (x * (p * (1 - p))[:, None]) + np.diag(penalty + 1e-9)
            step = np.linalg.solve(hess, grad)
            w -= step
            if float(np.max(np.abs(step))) < 1e-8:
                break
        self.w, self.sites = w, len(y)
        return self

    def p_real(self, x: np.ndarray) -> float:
        if self.w is None:
            raise ValueError("the policy is not trained")
        return float(_sigmoid(np.asarray(x @ self.w)))

    def expected(self, x: np.ndarray) -> dict[Action, float]:
        return expected_rewards(self.p_real(x), bool(x[FEATURES.index("patch_verified")]))

    def choose(self, x: np.ndarray) -> Action:
        if self.w is None:
            return heuristic(x)
        scores = self.expected(x)
        return max(ACTIONS, key=lambda a: scores[a])

    def save(self, path: Path) -> None:
        if self.w is None:
            raise ValueError("the policy is not trained")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "2.0",
            "kind": "logistic P(real) + expected reward",
            "features": list(FEATURES),
            "l2": self.l2,
            "sites": self.sites,
            "w": self.w.tolist(),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> TriagePolicy:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d["features"] != list(FEATURES):
            raise ValueError("the saved policy was trained with a different feature list")
        if "w" not in d:
            raise ValueError("an old bandit policy file: retrain with `faultline agents train`")
        p = cls(l2=float(d["l2"]))
        p.w = np.asarray(d["w"], dtype=np.float64)
        p.sites = int(d["sites"])
        return p

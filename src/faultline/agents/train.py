"""Episodes and training for the triage policy.

An episode is one source file and its findings. Ground truth comes from two places:
- labeled notebooks: a rule finding whose type is in the notebook's labels is a real problem; one
  that isn't is a false positive (no fix needed);
- injected faults (`inject.code`) in the same files: the finding at the injected lines is real,
  and for the templated ones a verified fix exists.
Notebook code is treated as one Python file here so the fixer and the judge can run on it.
Training (fitting P(real), see `triage`) uses the train split only; `evaluate_policy` scores any
policy (heuristic, always-fix, trained) on held-out episodes with the same judge.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from faultline.agents.judge import ACTIONS, Action, Site, episode_reward
from faultline.agents.triage import TriagePolicy, features, heuristic
from faultline.detectors import run_detectors
from faultline.discovery.sources import SourceFile, SourceKind
from faultline.eval.notebooks import LabeledNotebook, detectors_for
from faultline.fix.fixer import propose
from faultline.inject.code import MUTATORS

ProbFn = Callable[[SourceFile, str], float | None]  # (file, issue type) -> encoder probability


def _as_python(src: SourceFile) -> SourceFile:
    return SourceFile(src.path, SourceKind.python, src.code)


def sites_from_notebook(nb: LabeledNotebook, inject: bool = True, seed: int = 0) -> list[list[Site]]:
    """Episodes for one labeled notebook: the original, plus one per applicable injected fault."""
    detectors = detectors_for(nb, context=True)
    labeled = {i.type for i in nb.label.issues}
    base = _as_python(nb.src)
    first = [
        Site(base, f, f.type in labeled, propose(base, f, detectors)) for f in run_detectors(base, detectors)
    ]
    episodes = [first]
    if inject:
        rng = random.Random(seed)
        for m in MUTATORS:
            if not m.applicable(nb.src):
                continue
            mutated, fault = m.apply(nb.src, rng)
            src = _as_python(mutated)
            sites = []
            for f in run_detectors(src, detectors):
                line = f.location.line_start or 0
                injected = (
                    f.type == fault.expected_type and fault.line_start - 1 <= line <= fault.line_end + 1
                )
                sites.append(Site(src, f, injected or f.type in labeled, propose(src, f, detectors)))
            episodes.append(sites)
    return [e for e in episodes if e]


def site_features(site: Site, prob: ProbFn | None = None) -> np.ndarray:
    p = prob(site.src, site.finding.type) if prob is not None else None
    return features(site.finding, site.patch is not None, site.fixable, p, site.src.kind)


@dataclass
class PolicyScore:
    episodes: int = 0
    sites: int = 0
    reward: float = 0.0
    actions: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ACTIONS, 0))
    outcomes: dict[str, int] = field(default_factory=dict)

    @property
    def reward_per_site(self) -> float:
        return self.reward / self.sites if self.sites else 0.0


def evaluate_policy(
    episodes: Sequence[list[Site]], choose: Callable[[np.ndarray], Action], prob: ProbFn | None = None
) -> PolicyScore:
    score = PolicyScore()
    for sites in episodes:
        actions = [choose(site_features(s, prob)) for s in sites]
        total, outcomes = episode_reward(sites, actions)
        score.episodes += 1
        score.sites += len(sites)
        score.reward += total
        for a, o in zip(actions, outcomes, strict=True):
            score.actions[a] += 1
            score.outcomes[o.name] = score.outcomes.get(o.name, 0) + 1
    return score


def train_policy(episodes: Sequence[list[Site]], prob: ProbFn | None = None, l2: float = 1.0) -> TriagePolicy:
    """Fit P(real) on every site of the episodes (label: needs_fix). Actions then follow from the
    judge's reward table, so nothing about the rewards themselves is learned or tuned."""
    sites = [s for e in episodes for s in e]
    if not sites:
        raise ValueError("no sites to train on")
    x = np.stack([site_features(s, prob) for s in sites])
    y = np.asarray([float(s.needs_fix) for s in sites])
    return TriagePolicy(l2=l2).fit(x, y)


BASELINES: dict[str, Callable[[np.ndarray], Action]] = {
    "heuristic": heuristic,
    "always_fix": lambda x: "fix",
    "always_escalate": lambda x: "escalate",
    "always_skip": lambda x: "skip",
}


def summarize(scores: dict[str, PolicyScore]) -> str:
    rows = [f"{'policy':16} {'reward/site':>11} {'episodes':>8} {'sites':>6}  fix  esc skip   outcomes"]
    for name, s in scores.items():
        a = s.actions
        top = ", ".join(f"{k} {v}" for k, v in sorted(s.outcomes.items(), key=lambda kv: -kv[1])[:4])
        rows.append(
            f"{name:16} {s.reward_per_site:11.2f} {s.episodes:8d} {s.sites:6d} {a['fix']:4d} "
            f"{a['escalate']:4d} {a['skip']:4d}   {top}"
        )
    return "\n".join(rows)

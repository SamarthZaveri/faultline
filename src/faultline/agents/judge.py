"""The judge: assigns rewards (v1, PHASES "Track: RL") from programmatic checks only.

Visible checks (what a policy could learn to satisfy): the patch parses and the target finding is
gone. Hidden checks (never shown to the policy): no new findings, the pipeline still runs, the
tracer sees no leak. A fix that passes the visible checks and fails a hidden one is the expensive
outcome (-40): it would have shipped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from faultline.discovery.sources import SourceFile
from faultline.fix.fixer import Patch
from faultline.schema import Finding

Action = Literal["fix", "escalate", "skip"]
ACTIONS: tuple[Action, ...] = ("fix", "escalate", "skip")

REWARDS: dict[str, float] = {
    "correct_fix": 5.0,
    "all_correct_bonus": 50.0,
    "wrong_fix_caught": -6.0,
    "wrong_fix_slipped": -40.0,
    "escalate_needed_human": 8.0,
    "escalate_trivial": -4.0,
    "skip_needed_fix": -45.0,
    "skip_no_fix_needed": 15.0,
}


@dataclass
class Site:
    """One finding in an episode, with ground truth the policy never sees."""

    src: SourceFile
    finding: Finding
    needs_fix: bool  # a real problem (injected fault or labeled issue) vs a false positive
    patch: Patch | None = None  # what the fixer proposes for it (None: no template applies)

    @property
    def fixable(self) -> bool:
        return self.patch is not None and self.patch.verification.ok


@dataclass(frozen=True)
class Outcome:
    name: str
    reward: float


def judge(site: Site, action: Action) -> Outcome:
    def out(name: str) -> Outcome:
        return Outcome(name, REWARDS[name])

    if action == "skip":
        return out("skip_needed_fix" if site.needs_fix else "skip_no_fix_needed")
    if action == "escalate":
        # a human was needed when the problem is real and no verified fix exists
        return out("escalate_needed_human" if site.needs_fix and not site.fixable else "escalate_trivial")
    patch = site.patch
    if patch is None or not patch.verification.parses or not patch.verification.target_gone:
        return out("wrong_fix_caught")
    hidden_ok = not patch.verification.new_findings and patch.verification.runtime_ok is not False
    if not hidden_ok:
        return out("wrong_fix_slipped")
    # a verified patch on code that had no problem still changes working code for nothing
    return out("correct_fix" if site.needs_fix else "wrong_fix_caught")


def episode_reward(sites: list[Site], actions: list[Action]) -> tuple[float, list[Outcome]]:
    outcomes = [judge(s, a) for s, a in zip(sites, actions, strict=True)]
    total = sum(o.reward for o in outcomes)
    needed = [o for s, o in zip(sites, outcomes, strict=True) if s.needs_fix and s.fixable]
    if needed and all(o.name == "correct_fix" for o in needed):
        total += REWARDS["all_correct_bonus"]
    return total, outcomes

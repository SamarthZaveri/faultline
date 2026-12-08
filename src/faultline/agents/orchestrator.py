"""Orchestrator: scan a repo, triage every finding, write what a human or a PR needs.

Per finding: features -> triage action. `fix`: the fixer proposes a patch and the verifier checks
it; a patch that fails is escalated instead (never shipped). `escalate`: an evidence report goes to
the review queue. `skip`: logged with its reason. Output directory:
  patches/<n>-<rule>.diff + .md (PR body)   issues/<n>-<type>.md   summary.json
Nothing is pushed or merged; the user opens the PRs/issues (rule 6).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from faultline.agents.report import escalation_report, pr_body
from faultline.agents.triage import TriagePolicy, features
from faultline.contract import DatasetProfile
from faultline.detectors import DETECTORS, run_detectors, with_profiles
from faultline.discovery.sources import SourceFile, SourceKind, iter_sources
from faultline.fix.fixer import Patch, propose
from faultline.schema import Finding


@dataclass
class Decision:
    finding: Finding
    action: str  # fix | escalate | skip
    reason: str
    patch: Patch | None = None
    model_prob: float | None = None
    artifact: str | None = None  # file written for it


@dataclass
class AgentRun:
    root: str
    decisions: list[Decision] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out = {"fix": 0, "escalate": 0, "skip": 0}
        for d in self.decisions:
            out[d.action] += 1
        return out


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text).strip("-")[:50]


def run(
    root: Path,
    out_dir: Path,
    profiles: Sequence[DatasetProfile] = (),
    policy: TriagePolicy | None = None,
    model_dir: Path | None = None,
) -> AgentRun:
    detectors = with_profiles(DETECTORS, profiles) if profiles else DETECTORS
    policy = policy or TriagePolicy()  # untrained: the heuristic
    learned = None
    if model_dir is not None:
        from faultline.detectors.learned import LearnedDetector

        learned = LearnedDetector.load(model_dir).with_profile(profiles[0] if profiles else None)
    result = AgentRun(str(root))
    (out_dir / "patches").mkdir(parents=True, exist_ok=True)
    (out_dir / "issues").mkdir(parents=True, exist_ok=True)
    n = 0
    for src in iter_sources(root):
        findings = run_detectors(src, detectors)
        if not findings:
            continue
        probs = _probabilities(learned, src)
        current = src
        # bottom-up within a file, so an applied patch never moves the lines of the next finding
        for f in sorted(findings, key=lambda f: -(f.location.line_start or 0)):
            n += 1
            patch = propose(current, f, detectors) if current.kind == SourceKind.python else None
            prob = probs.get(f.type)
            verified = patch is not None and patch.verification.ok
            action = policy.choose(features(f, patch is not None, verified, prob, src.kind))
            d = Decision(f, action, "", patch, prob)
            if action == "fix" and patch is not None and verified:
                d.reason = "a verified template fix exists"
                stem = f"{n:03d}-{_slug(f.evidence.rule_id)}"
                (out_dir / "patches" / f"{stem}.diff").write_text(patch.diff, encoding="utf-8")
                (out_dir / "patches" / f"{stem}.md").write_text(pr_body(f, patch), encoding="utf-8")
                d.artifact = f"patches/{stem}.diff"
                current = SourceFile(src.path, src.kind, patch.new_code)
            elif action == "skip":
                d.reason = "low confidence and low severity: logged, not acted on"
            else:
                d.action = "escalate"
                d.reason = _why_escalated(src, patch, action)
                stem = f"{n:03d}-{_slug(f.type.split('.')[-1])}"
                report = escalation_report(f, d.reason, None if verified else patch, prob)
                (out_dir / "issues" / f"{stem}.md").write_text(report, encoding="utf-8")
                d.artifact = f"issues/{stem}.md"
            result.decisions.append(d)
    (out_dir / "summary.json").write_text(json.dumps(summary(result), indent=2), encoding="utf-8")
    return result


def _probabilities(learned: Any, src: SourceFile) -> dict[str, float]:
    if learned is None or not src.is_code:
        return {}
    return {p.type: p.probability for p in learned.model.predict(src, learned.prefix)}


def _why_escalated(src: SourceFile, patch: Patch | None, action: str) -> str:
    if patch is not None and patch.verification.ok:
        return "the triage policy asked for a human decision although a template fix exists"
    if src.kind != SourceKind.python:
        return "notebooks are not rewritten automatically; the suggested fix is listed under Options"
    if patch is None:
        return "no deterministic template applies to this code"
    v = patch.verification
    problems = []
    if not v.parses:
        problems.append("the patched code does not parse")
    if not v.target_gone:
        problems.append("the finding is still there after the patch")
    if v.new_findings:
        problems.append(f"the patch introduces new findings: {', '.join(v.new_findings)}")
    if v.runtime_ok is False:
        problems.append("the patched pipeline no longer runs cleanly on sampled data")
    return "the template fix failed verification: " + "; ".join(problems)


def summary(run_: AgentRun) -> dict[str, Any]:
    return {
        "root": run_.root,
        "counts": run_.counts(),
        "decisions": [
            {
                "id": d.finding.id,
                "type": d.finding.type,
                "file": d.finding.location.file,
                "line": d.finding.location.line_start,
                "severity": str(d.finding.severity),
                "action": d.action,
                "reason": d.reason,
                "model_prob": d.model_prob,
                "artifact": d.artifact,
            }
            for d in run_.decisions
        ],
    }

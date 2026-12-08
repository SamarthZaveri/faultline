"""Text for humans: the PR body for a verified fix and the escalation report for everything else.

Both are built only from the finding's evidence and the verifier's results (no LLM, nothing
invented). Snippets are already masked by the detectors (rule 2).
"""

from __future__ import annotations

from faultline.fix.fixer import Patch
from faultline.schema import Finding

SCORE_NOTE = (
    "If this pipeline reports a validation score, expect it to drop after this change. The lower "
    "number is the honest one: the old score was measured with information the model won't have "
    "in production."
)


def _where(f: Finding) -> str:
    loc = f.location
    cell = f", cell {loc.cell}" if loc.cell is not None else ""
    return f"`{loc.file}`, line {loc.line_start}{cell}"


def pr_body(f: Finding, patch: Patch) -> str:
    v = patch.verification
    lines = [
        f"## FaultLine: {f.title}",
        "",
        f"**Where:** {_where(f)}  ",
        f"**Type:** `{f.type}` (severity {f.severity}, rule `{f.evidence.rule_id}`)",
        "",
        "### Problem",
        f.evidence.explanation,
        "",
        "### Change",
        patch.explanation,
        "",
        "### Verification (automatic)",
        f"- patched code parses: {'yes' if v.parses else 'NO'}",
        f"- finding gone on re-scan: {'yes' if v.target_gone else 'NO'}",
        f"- new findings introduced: {', '.join(v.new_findings) if v.new_findings else 'none'}",
        "- pipeline re-run on sampled data: "
        + ("passed" if v.runtime_ok else "not run" if v.runtime_ok is None else "FAILED"),
    ]
    if f.type.startswith("data.leakage") or f.type.startswith("data.fit"):
        lines += ["", "### Note on scores", SCORE_NOTE]
    lines += ["", "Opened by FaultLine. Review before merging; nothing was pushed automatically."]
    return "\n".join(lines) + "\n"


def escalation_report(
    f: Finding, reason: str, patch: Patch | None = None, model_prob: float | None = None
) -> str:
    lines = [
        f"## Needs a human: {f.title}",
        "",
        f"**Where:** {_where(f)}  ",
        f"**Type:** `{f.type}` (severity {f.severity}, confidence {f.confidence:.2f}, rule `{f.evidence.rule_id}`)",
    ]
    if model_prob is not None:
        lines.append(f"**Code model:** {model_prob:.0%} that this file has `{f.type}`")
    lines += ["", "### Evidence", f.evidence.explanation]
    if f.evidence.snippet:
        lines += ["", "```python", f.evidence.snippet, "```"]
    if f.evidence.metrics:
        lines += ["", "Measured: " + ", ".join(f"{k}={v}" for k, v in f.evidence.metrics.items())]
    lines += ["", "### Why this was not fixed automatically", reason]
    lines += ["", "### Options"]
    if f.suggested_fix:
        lines.append(f"1. **Fix by hand (recommended):** {f.suggested_fix}")
    else:
        lines.append("1. **Fix by hand:** change the code at the line above so the problem can't occur.")
    lines.append(
        "2. **Accept the risk:** mark the finding as suppressed with a reason; it stays in the history."
    )
    lines.append(
        "3. **Not a problem:** mark it as a false positive; that decision is used to improve triage."
    )
    if patch is not None:
        lines += [
            "",
            "### Attempted patch (failed verification, shown for reference)",
            "```diff",
            patch.diff.rstrip(),
            "```",
        ]
    return "\n".join(lines) + "\n"

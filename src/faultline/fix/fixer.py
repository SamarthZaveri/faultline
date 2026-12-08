"""Propose a patch for one finding and verify it.

Verification (PHASES 3b, step 4): 1. the patched code parses; 2. a re-scan with the same detectors
shows the target finding gone and no new findings; 3. (optional, `sandbox_check`) the patched
script still runs on its data and the tracer reports no leakage finding. A patch that fails any
step is not offered: the caller escalates instead.
"""

from __future__ import annotations

import ast
import difflib
from collections.abc import Callable
from dataclasses import dataclass, field

from faultline.detectors import DETECTORS, run_detectors
from faultline.detectors.base import Detector
from faultline.discovery.sources import SourceFile, SourceKind
from faultline.fix.templates import template_for
from faultline.schema import Finding


@dataclass
class Verification:
    parses: bool = False
    target_gone: bool = False
    new_findings: list[str] = field(default_factory=list)  # "type@line" introduced by the patch
    runtime_ok: bool | None = None  # None: not checked

    @property
    def ok(self) -> bool:
        return self.parses and self.target_gone and not self.new_findings and self.runtime_ok is not False


@dataclass
class Patch:
    file: str
    finding_id: str
    rule_id: str
    explanation: str
    old_code: str
    new_code: str
    verification: Verification

    @property
    def diff(self) -> str:
        return "".join(
            difflib.unified_diff(
                self.old_code.splitlines(keepends=True),
                self.new_code.splitlines(keepends=True),
                fromfile=f"a/{self.file}",
                tofile=f"b/{self.file}",
            )
        )


def _key(f: Finding) -> tuple[str, str]:
    return f.type, f.evidence.rule_id


def verify(
    src: SourceFile,
    new_code: str,
    finding: Finding,
    detectors: tuple[Detector, ...] = DETECTORS,
    sandbox_check: Callable[[str], bool] | None = None,
) -> Verification:
    v = Verification()
    try:
        ast.parse(new_code)
    except SyntaxError:
        return v
    v.parses = True
    before = run_detectors(src, detectors)
    patched = SourceFile(src.path, src.kind, new_code)
    after = run_detectors(patched, detectors)
    # the same rule may fire elsewhere in the file: the patch must remove one occurrence
    n_before = sum(_key(f) == _key(finding) for f in before)
    n_after = sum(_key(f) == _key(finding) for f in after)
    v.target_gone = n_after < n_before
    counts: dict[tuple[str, str], int] = {}
    for f in before:
        counts[_key(f)] = counts.get(_key(f), 0) + 1
    for f in after:
        k = _key(f)
        if counts.get(k, 0) > 0:
            counts[k] -= 1
        else:
            v.new_findings.append(f"{f.type}@{f.location.line_start}")
    if sandbox_check is not None and v.parses and v.target_gone and not v.new_findings:
        v.runtime_ok = sandbox_check(new_code)
    return v


def has_template(finding: Finding) -> bool:
    return template_for(finding.evidence.rule_id) is not None


def propose(
    src: SourceFile,
    finding: Finding,
    detectors: tuple[Detector, ...] = DETECTORS,
    sandbox_check: Callable[[str], bool] | None = None,
) -> Patch | None:
    """A verified-or-not patch for the finding, or None when no template applies to this code."""
    if src.kind != SourceKind.python:
        return None
    found = template_for(finding.evidence.rule_id)
    line = finding.location.line_start
    if found is None or line is None:
        return None
    template, explanation = found
    new_code = template(src.code, line)
    if new_code is None:
        return None
    return Patch(
        src.path,
        finding.id,
        finding.evidence.rule_id,
        explanation,
        src.code,
        new_code,
        verify(src, new_code, finding, detectors, sandbox_check),
    )

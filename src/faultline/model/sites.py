"""Sites and windows: what the code encoder reads.

A site is a split / fit / statistic / evaluation call found by the leakage dataflow
(`leakage.site_lines`). Its window is the surrounding lines of code, prefixed with the competition
context as plain tokens (`<split:temporal> <task:binary> <metric:auc> <stratify>`), so the encoder
sees the same knowledge the rules get from the dataset profile. Windows keep comments out and
collapse blank lines; a notebook with no sites gets one window at its first fit-looking line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from faultline.contract import DatasetProfile
from faultline.detectors.leakage import site_lines
from faultline.discovery.sources import SourceFile
from faultline.eval.labels import CompetitionLabel

WINDOW_BEFORE = 12  # lines of code before the site
WINDOW_AFTER = 6
MAX_SITES = 24  # per notebook; a long notebook keeps its first and last sites
MAX_CHARS = 1600  # per window, before tokenization (≈ 256-400 tokens)
FALLBACK = re.compile(r"\.fit\(|train_test_split\(|cross_val|\.predict\(")


@dataclass(frozen=True)
class Site:
    line: int
    kind: str  # split | fit | transform | stat | resample | eval | metric | importance
    text: str  # the window, context prefix included


@dataclass
class Example:
    """One notebook: its windows, its notebook-level labels, and which sites each label points at."""

    key: str  # competition/rel
    group: str  # competition, for grouped folds
    sites: list[Site]
    labels: dict[str, int] = field(default_factory=dict)  # issue type -> 0/1
    site_labels: dict[str, list[int]] = field(default_factory=dict)  # type -> 0/1 per site (±tolerance)
    rule_pred: dict[str, int] = field(default_factory=dict)  # type -> 0/1: the rules flag it (for the policy)


def context_prefix(label: CompetitionLabel | None) -> str:
    if label is None:
        return "<split:unknown>"
    parts = [f"<split:{label.split_type}>", f"<task:{label.task}>", f"<metric:{label.metric.lower()}>"]
    if label.stratify:
        parts.append("<stratify>")
    if label.small:
        parts.append("<small>")
    if label.group_key:
        parts.append(f"<group:{label.group_key}>")
    if label.time_key:
        parts.append(f"<time:{label.time_key}>")
    return " ".join(parts)


def _clean(lines: list[str]) -> list[str]:
    out = []
    for raw in lines:
        s = raw.rstrip()
        if not s.strip() or s.lstrip().startswith("#"):
            continue
        s = re.sub(r"\s+#.*$", "", s)  # trailing comments
        out.append(s)
    return out


def window(src: SourceFile, line: int, prefix: str) -> str:
    lines = src.lines
    lo, hi = max(0, line - 1 - WINDOW_BEFORE), min(len(lines), line + WINDOW_AFTER)
    before = _clean(lines[lo : line - 1])
    here = lines[line - 1].rstrip() if 0 < line <= len(lines) else ""
    after = _clean(lines[line:hi])
    text = "\n".join([*before, f"<site> {here.strip()}", *after])
    if len(text) > MAX_CHARS:  # keep the site: trim the before part first
        text = text[-MAX_CHARS:] if text.index("<site>") > MAX_CHARS // 2 else text[:MAX_CHARS]
    return f"{prefix}\n{text}"


def context_from_profile(profile: DatasetProfile | None) -> str:
    """The same prefix from a dataset profile (what `scan --profiles` knows)."""
    if profile is None:
        return "<split:unknown>"
    split = "temporal" if profile.time_ordered else "group" if profile.group_keys else "random"
    parts = [f"<split:{split}>", f"<task:{profile.task}>"]
    if profile.metric:
        parts.append(f"<metric:{profile.metric.lower()}>")
    if profile.imbalanced:
        parts.append("<stratify>")
    if profile.rows < 1000:
        parts.append("<small>")
    parts.extend(f"<group:{k}>" for k in profile.group_keys[:1])
    parts.extend(f"<time:{c}>" for c in profile.time_columns[:1])
    return " ".join(parts)


def notebook_sites(src: SourceFile, label: CompetitionLabel | None) -> list[Site]:
    return notebook_sites_with_prefix(src, context_prefix(label))


def notebook_sites_with_prefix(src: SourceFile, prefix: str) -> list[Site]:
    found = site_lines(src)
    if not found:
        for i, text in enumerate(src.lines, 1):
            if FALLBACK.search(text):
                found = [(i, "fit")]
                break
    if not found:
        found = [(1, "none")]
    if len(found) > MAX_SITES:
        head = MAX_SITES * 2 // 3
        found = found[:head] + found[-(MAX_SITES - head) :]
    return [Site(line, kind, window(src, line, prefix)) for line, kind in found]


def site_label_vector(sites: list[Site], lines: list[int], tolerance: int = 3) -> list[int]:
    return [int(any(abs(s.line - ln) <= tolerance for ln in lines)) for s in sites]

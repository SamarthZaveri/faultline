"""Scan a pipeline repo: discover the graph and run every detector."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from faultline.contract import DatasetProfile
from faultline.detectors import DETECTORS, run_detectors, with_profiles
from faultline.discovery.graph import build_graph
from faultline.discovery.sources import iter_sources
from faultline.schema import Finding, PipelineGraph


class ScanResult(BaseModel):
    root: str
    files_scanned: int
    parse_errors: list[str]
    graph: PipelineGraph
    findings: list[Finding]


def scan(root: Path, profiles: Sequence[DatasetProfile] = (), model_dir: Path | None = None) -> ScanResult:
    """With dataset profiles, the data-fit rules also check the pipeline against its data. With a
    model directory (an exported code encoder), the learned detector runs next to the rules under
    its per-type policy: it adds findings for `model`/`either` types and, for `both` types, drops
    rule findings it does not confirm."""
    sources = list(iter_sources(root))
    detectors = with_profiles(DETECTORS, profiles) if profiles else DETECTORS
    learned = None
    if model_dir is not None:
        from faultline.detectors.learned import LearnedDetector  # onnxruntime: the infer extra

        learned = LearnedDetector.load(model_dir).with_profile(profiles[0] if profiles else None)
        detectors = (*detectors, learned)
    findings = [f for src in sources for f in run_detectors(src, detectors)]
    if learned is not None:
        gated = {t for t, p in learned.model.policies.items() if p == "both"}
        if gated:
            by_file = {src.path: learned.confirmed(src) for src in sources if src.is_code}
            findings = [
                f for f in findings if f.type not in gated or f.type in by_file.get(f.location.file, set())
            ]
    findings.sort(key=lambda f: (f.severity.rank, f.location.file, f.location.line_start or 0))
    return ScanResult(
        root=str(root),
        files_scanned=len(sources),
        parse_errors=[s.path for s in sources if s.is_code and s.tree is None],
        graph=build_graph(sources),
        findings=findings,
    )

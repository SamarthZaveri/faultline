"""Examples for the code encoder: hand-labeled notebooks plus injected faults (train only).

`build_examples(notebooks)` turns LabeledNotebooks into Examples. `augment(notebooks, seed)` adds
copies of train notebooks mutated by `inject.code` (preprocessing / feature selection /
test-in-training, inserted at real split sites) with exact labels; augmented copies keep their
source notebook's group so grouped folds never put a copy and its original on different sides.
Everything is written as JSON lines (no pickle), one example per line.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from pathlib import Path

from faultline.eval.notebooks import LabeledNotebook, rule_findings
from faultline.inject.code import MUTATORS
from faultline.model.sites import Example, Site, notebook_sites, site_label_vector

TYPES = (
    "data.leakage.preprocessing_before_split",
    "data.leakage.tuning_on_test",
    "data.leakage.temporal_split",
    "data.leakage.feature_selection_full",
    "data.leakage.group_split",
    "data.leakage.target_derived",
    "data.leakage.test_in_training",
    "data.leakage.resampling_before_split",
    "data.fit.unstratified_split",
    "data.fit.single_split_small",
    "data.fit.metric_mismatch",
    "data.fit.id_as_feature",
)
INJECTED = ("preprocess_before_split", "feature_selection_full", "test_in_training")


def example_from(
    nb: LabeledNotebook, extra: dict[str, list[int]] | None = None, key: str | None = None
) -> Example:
    sites = notebook_sites(nb.src, nb.competition_label)
    lines_by_type: dict[str, list[int]] = {}
    for issue in nb.label.issues:
        lines_by_type.setdefault(issue.type, []).append(issue.line)
    for t, lines in (extra or {}).items():
        lines_by_type.setdefault(t, []).extend(lines)
    ex = Example(key or f"{nb.competition}/{nb.rel}", nb.competition, sites)
    found = {f.type for f in rule_findings(nb, context=True)}
    for t in TYPES:
        lines = lines_by_type.get(t, [])
        ex.labels[t] = int(bool(lines))
        ex.site_labels[t] = site_label_vector(sites, lines)
        ex.rule_pred[t] = int(t in found)
    return ex


def build_examples(notebooks: Iterable[LabeledNotebook]) -> list[Example]:
    return [example_from(nb) for nb in notebooks]


def augment(notebooks: Sequence[LabeledNotebook], copies: int = 1, seed: int = 0) -> list[Example]:
    """Injected-fault copies of notebooks that have a train_test_split site."""
    rng = random.Random(seed)
    out: list[Example] = []
    mutators = [m for m in MUTATORS if m.name in INJECTED]
    for nb in notebooks:
        for m in mutators:
            if not m.applicable(nb.src):
                continue
            for k in range(copies):
                mutated, fault = m.apply(nb.src, rng)
                # the original's labeled lines shift by the inserted length when they come after it
                shifted: dict[str, list[int]] = {}
                for issue in nb.label.issues:
                    n = fault.line_end - fault.line_start + 1
                    line = issue.line + n if issue.line >= fault.line_start else issue.line
                    shifted.setdefault(issue.type, []).append(line)
                extra = {fault.expected_type: [fault.line_start]} | {
                    t: ls for t, ls in shifted.items() if t != fault.expected_type
                }
                base = LabeledNotebook(
                    nb.competition,
                    nb.rel,
                    mutated,
                    nb.label.model_copy(update={"issues": []}),
                    nb.competition_label,
                )
                out.append(example_from(base, extra, key=f"{nb.competition}/{nb.rel}#inj:{m.name}:{k}"))
    return out


def write_jsonl(examples: Iterable[Example], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(
                json.dumps(
                    {
                        "key": ex.key,
                        "group": ex.group,
                        "sites": [{"line": s.line, "kind": s.kind, "text": s.text} for s in ex.sites],
                        "labels": ex.labels,
                        "site_labels": ex.site_labels,
                        "rule_pred": ex.rule_pred,
                    }
                )
                + "\n"
            )
            n += 1
    return n


def read_jsonl(path: Path) -> list[Example]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        out.append(
            Example(
                d["key"],
                d["group"],
                [Site(s["line"], s["kind"], s["text"]) for s in d["sites"]],
                d["labels"],
                d["site_labels"],
                d.get("rule_pred", {}),
            )
        )
    return out

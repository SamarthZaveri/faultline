"""Data detector bench: inject known data faults, measure what the detectors find (Phase 3).

For every dataset (scikit-learn's bundled sets now; corpus/data/<competition>/detector/ tables when
they exist) and every injector in `inject.data`: split the frame into a reference half and a
current half, inject the fault into the current half, run the drift / poisoning / overlap
detectors, and count a hit when the expected finding type appears naming the injected columns
(or any columns, when the fault names none). The clean current half gives the false-alarm rate.
Reported together: injected recall per fault, false alarms per detector (CLAUDE.md rule 4).
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel

from faultline.inject.data import DRIFT_INJECTORS, POISONING_INJECTORS, DataInjector, leak_duplicates
from faultline.schema import Finding

DATA_DIR = Path("corpus/data")
MIN_ROWS = 400
MAX_ROWS = 20_000
MAX_FEATURES = 60
# sklearn 1.9 + joblib 1.6 warn once per IsolationForest fit; harmless and it buries the output
NOISY = r".*sklearn\.utils\.parallel\.delayed.*"


@dataclass
class BenchDataset:
    name: str
    frame: pd.DataFrame
    target: str | None


def bundled_datasets() -> list[BenchDataset]:
    from sklearn import datasets as skd

    out = []
    for loader, name in (
        (skd.load_breast_cancer, "breast_cancer"),
        (skd.load_wine, "wine"),
        (skd.load_digits, "digits"),
    ):
        d = loader(as_frame=True)
        df = d.frame.copy()
        if name == "digits":
            df = df.iloc[:, -17:]  # the last 16 pixels + target: enough columns, fast
        out.append(BenchDataset(f"sklearn/{name}", df, "target"))
    rng = np.random.default_rng(0)
    n = 4000
    cat = rng.choice(["a", "b", "c", "d"], n, p=[0.4, 0.3, 0.2, 0.1])
    df = pd.DataFrame(
        {
            "amount": rng.lognormal(3, 1, n),
            "age": rng.integers(18, 80, n),
            "segment": cat,
            "score": rng.normal(size=n),
        }
    )
    df["label"] = ((df.score + (df.segment == "a")) > 0.8).astype(int)
    out.append(BenchDataset("synthetic/mixed", df, "label"))
    return out


def corpus_datasets(data_dir: Path = DATA_DIR) -> list[BenchDataset]:
    out = []
    for comp in sorted(p for p in data_dir.glob("*") if (p / "detector").is_dir()):
        from faultline.data.sample import csv_files, hashable, read_table
        from faultline.eval.labels import load_labels

        label = load_labels().get(comp.name)
        frames = {
            p: hashable(read_table(p))  # list cells (two-sigma json) as text
            for p in csv_files(comp / "detector")
            if not any(k in p.name.lower() for k in ("test", "submission"))
        }
        if not frames:
            continue
        # the file holding the labeled target (ieee: train_transaction, not train_identity; recruit:
        # air_visit_data), else a train file, else the largest
        with_target = [p for p, f in frames.items() if label and label.target in f.columns]
        named = [p for p in frames if "train" in p.name.lower()]
        train = (with_target or named or [max(frames, key=lambda p: len(frames[p]))])[0]
        df = frames[train]
        if len(df) > MAX_ROWS:
            df = df.sample(n=MAX_ROWS, random_state=0)
        target = label.target if label and label.target in df.columns else _guess_target(comp, df)
        out.append(BenchDataset(f"{comp.name}/{train.name}", narrow(df, target), target))
    return out


def narrow(df: pd.DataFrame, target: str | None, max_features: int = MAX_FEATURES) -> pd.DataFrame:
    """At most `max_features` columns plus the target: ids and constants out, then a fixed-seed
    random pick. Wide competitions (santander-value: ~5,000 columns) would otherwise cost hours;
    the detectors are per column, so a random subset measures them the same way."""
    from faultline.contract import looks_like_id_name

    cols = [
        c
        for c in df.columns
        if c != target and not looks_like_id_name(str(c)) and df[c].nunique(dropna=True) > 1
    ]
    if len(cols) > max_features:
        rng = np.random.default_rng(0)
        cols = [cols[i] for i in sorted(rng.choice(len(cols), max_features, replace=False))]
    keep = cols + ([target] if target and target in df.columns else [])
    return df[keep]


def _guess_target(comp: Path, df: pd.DataFrame) -> str | None:
    import yaml

    for p in (comp / "profiles").glob("*.yaml"):
        t = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("target")
        if t in df.columns:
            return str(t)
    return None


class FaultScore(BaseModel):
    injector: str
    expected_type: str
    tried: int = 0
    hit: int = 0  # expected type found, naming the injected columns
    found_other: int = 0  # the type appeared but on other columns

    @property
    def recall(self) -> float | None:
        return self.hit / self.tried if self.tried else None


class AlarmScore(BaseModel):
    type: str
    clean_runs: int = 0
    alarms: int = 0

    @property
    def rate(self) -> float | None:
        return self.alarms / self.clean_runs if self.clean_runs else None


class DataBenchReport(BaseModel):
    datasets: list[str]
    faults: dict[str, FaultScore]
    alarms: dict[str, AlarmScore]
    details: list[dict[str, Any]] = []


def dedupe(df: pd.DataFrame, target: str | None) -> pd.DataFrame:
    """One copy of each row, compared on the columns the overlap detector compares (not the
    target, not ids). Real data repeats rows (and narrowing to MAX_FEATURES makes more repeats),
    so random halves of the raw frame share rows for real: that is a correct finding, not a false
    alarm. Halves of the deduped frame share none by construction."""
    from faultline.data.frame import as_str_columns, row_hashes
    from faultline.data.overlap import MIN_IDENTIFYING, compared_columns, identifying_share

    s = as_str_columns(df)
    cols = compared_columns(s, s, target)
    if not cols or identifying_share(s, cols) < MIN_IDENTIFYING:
        return df  # the detector does not compare on such columns: nothing to dedupe for it
    keep = ~pd.Series(row_hashes(s, cols)).duplicated().to_numpy()
    return df.loc[keep].reset_index(drop=True)


def _halves(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    half = len(df) // 2
    return df.iloc[idx[:half]].reset_index(drop=True), df.iloc[idx[half:]].reset_index(drop=True)


def _matches(findings: list[Finding], expected: str, columns: tuple[str, ...]) -> tuple[bool, bool]:
    same_type = [f for f in findings if f.type == expected]
    if not same_type:
        return False, False
    if not columns:
        return True, False
    named = any(set(columns) & set(f.location.columns) for f in same_type)
    return named, not named


def run_data_bench(
    datasets: Iterable[BenchDataset],
    seeds: int = 2,
    injectors: tuple[DataInjector, ...] | None = None,
    progress: Callable[[str], None] | None = None,
) -> DataBenchReport:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=NOISY, category=UserWarning)
        return _run(list(datasets), seeds, injectors, progress)


def _run(
    datasets: list[BenchDataset],
    seeds: int,
    injectors: tuple[DataInjector, ...] | None,
    progress: Callable[[str], None] | None,
) -> DataBenchReport:
    from faultline.data.drift import DriftDetector
    from faultline.data.overlap import SplitOverlapDetector
    from faultline.data.poisoning import PoisoningDetector

    injectors = injectors or (*DRIFT_INJECTORS, *POISONING_INJECTORS)
    faults = {i.name: FaultScore(injector=i.name, expected_type=i.expected_type) for i in injectors}
    faults["leak_duplicates"] = FaultScore(
        injector="leak_duplicates", expected_type="data.leakage.duplicate_across_split"
    )
    alarms: dict[str, AlarmScore] = {}
    details: list[dict[str, Any]] = []
    names = []
    drift, poison, overlap = DriftDetector(), PoisoningDetector(), SplitOverlapDetector()
    for i, ds in enumerate(datasets, 1):
        if len(ds.frame) < MIN_ROWS:
            if progress:
                progress(f"[{i}/{len(datasets)}] {ds.name}: skipped, {len(ds.frame)} rows < {MIN_ROWS}")
            continue
        names.append(ds.name)
        started = time.perf_counter()
        frame = dedupe(ds.frame, ds.target)
        for seed in range(seeds):
            ref, cur = _halves(frame, seed)
            clean = drift.compare(ref, cur, dataset=ds.name, target=ds.target, seed=seed)
            clean += poison.check(cur, dataset=ds.name, target=ds.target, reference=ref, seed=seed)
            clean += overlap.check(ref, cur, dataset=ds.name, target=ds.target)
            for t in {f.type for f in clean} | {s.expected_type for s in faults.values()}:
                a = alarms.setdefault(t, AlarmScore(type=t))
                a.clean_runs += 1
                a.alarms += int(any(f.type == t for f in clean))
            details.append(
                {
                    "dataset": ds.name,
                    "seed": seed,
                    "injector": "clean",
                    "rows_deduped": len(ds.frame) - len(frame),
                    "found": sorted({f.type for f in clean}),
                    "columns": sorted({c for f in clean for c in f.location.columns}),
                }
            )
            rng = np.random.default_rng(seed)
            for inj in injectors:
                if not inj.applicable(cur, ds.target):
                    continue
                poisoned, fault = inj.apply(cur, ds.target, rng)
                if inj in POISONING_INJECTORS:
                    found = poison.check(
                        poisoned, dataset=ds.name, target=ds.target, reference=ref, seed=seed
                    )
                else:
                    found = drift.compare(ref, poisoned, dataset=ds.name, target=ds.target, seed=seed)
                hit, other = _matches(found, fault.expected_type, fault.columns)
                s = faults[inj.name]
                s.tried += 1
                s.hit += int(hit)
                s.found_other += int(other)
                details.append(
                    {
                        "dataset": ds.name,
                        "seed": seed,
                        "injector": inj.name,
                        "hit": hit,
                        "columns": list(fault.columns),
                        "found": sorted({f.type for f in found}),
                    }
                )
            leaked, fault = leak_duplicates(ref, cur, rate=0.05, rng=rng)
            found = overlap.check(ref, leaked, dataset=ds.name, target=ds.target)
            hit, _ = _matches(found, fault.expected_type, ())
            faults["leak_duplicates"].tried += 1
            faults["leak_duplicates"].hit += int(hit)
            details.append(
                {
                    "dataset": ds.name,
                    "seed": seed,
                    "injector": "leak_duplicates",
                    "hit": hit,
                    "columns": [],
                    "found": sorted({f.type for f in found}),
                }
            )
        if progress:
            rows, cols = ds.frame.shape
            progress(
                f"[{i}/{len(datasets)}] {ds.name}: {rows:,} rows x {cols} cols, {time.perf_counter() - started:.0f}s"
            )
    return DataBenchReport(datasets=names, faults=faults, alarms=alarms, details=details)


def summarize_data_bench(r: DataBenchReport) -> str:
    rows = [
        f"data bench on {len(r.datasets)} datasets: " + ", ".join(r.datasets),
        "",
        f"{'injected fault':22} {'expected type':40} {'recall':>7} {'tried':>5} {'other cols':>10}",
    ]
    for s in r.faults.values():
        rec = "  –  " if s.recall is None else f"{s.recall:6.1%}"
        rows.append(f"{s.injector:22} {s.expected_type:40} {rec:>7} {s.tried:5d} {s.found_other:10d}")
    rows += ["", f"{'false alarms on clean halves':62} {'rate':>7} {'runs':>5}"]
    for a in sorted(r.alarms.values(), key=lambda x: x.type):
        rate = "  –  " if a.rate is None else f"{a.rate:6.1%}"
        rows.append(f"{a.type:62} {rate:>7} {a.clean_runs:5d}")
    return "\n".join(rows)

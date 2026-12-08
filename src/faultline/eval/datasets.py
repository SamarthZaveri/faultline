"""Competition data for the sandbox: download (Kaggle API), sample, profile, delete the raw files.

`corpus/datasets.yaml` says what is allowed (size cap, explicit skips). For every Kaggle entry in
the manifest that is allowed, `faultline corpus data` produces under corpus/data/<competition>/:
  run/        ~2,000-row tables the notebooks run on in the sandbox (same file names)
  detector/   up to 100,000-row tables for the drift / poisoning bench
  profile.json  whole-file aggregates from one streaming pass over every row (no cell values):
                ranges, moments, quantiles, value counts, duplicates, date ranges, and each
                column's single-feature power to predict the target (data/fullprofile.py)
  pairs.json    train vs each test file: exact shared rows, PSI per column, date order
  profiles/<file>.yaml  DatasetProfile of each run table, for `scan --profiles`
Raw downloads live in corpus/data/<competition>/raw/ only until sampling is done (--keep-raw keeps
them). Competition rules must be accepted on kaggle.com first (scripts/kaggle_accept_rules.py).
"""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from faultline.eval.corpus import Manifest
from faultline.eval.labels import CompetitionLabel

DEFAULT_CONFIG = Path("corpus/datasets.yaml")
DEFAULT_DATA = Path("corpus/data")


@dataclass
class DataConfig:
    max_gb: float = 2.0
    skip: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG) -> DataConfig:
        if not path.exists():
            return cls()
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls(
            float(raw.get("max_gb", 2.0)), {str(k): str(v) for k, v in (raw.get("skip") or {}).items()}
        )


@dataclass
class DataStatus:
    competition: str
    split: str
    state: str  # skipped | missing | raw | unsupported | sampled | profiled
    reason: str = ""
    size_gb: float | None = None


def competitions(
    manifest: Manifest, config: DataConfig, splits: tuple[str, ...] = ("train", "dev", "test")
) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for e in manifest.repos:
        if e.source == "kaggle" and e.split in splits and e.competition:
            out.append((e.competition, e.split))
    return out


def status(manifest: Manifest, config: DataConfig, data_dir: Path = DEFAULT_DATA) -> list[DataStatus]:
    out = []
    for comp, split in competitions(manifest, config):
        if comp in config.skip:
            out.append(DataStatus(comp, split, "skipped", config.skip[comp]))
        elif (data_dir / comp / "run").exists():
            out.append(DataStatus(comp, split, "sampled"))
        else:
            st = raw_state(data_dir / comp / "raw")
            out.append(DataStatus(comp, split, st.state, st.reason))
    return out


def raw_state(raw: Path) -> DataStatus:
    """raw/ is fetched when it holds a data file (csv, tsv, json) other than a submission template
    and no archive we cannot open; with files but not that, unsupported; empty or absent, missing
    (a refused download used to leave an empty raw/ behind)."""
    from faultline.data.sample import archives, csv_files, is_submission

    comp = raw.parent.name
    files = [p for p in raw.rglob("*") if p.is_file()] if raw.exists() else []
    if not files:
        return DataStatus(comp, "", "missing")
    packed = archives(raw)
    if packed:
        names = ", ".join(p.name for p in packed)[:80]
        return DataStatus(comp, "", "unsupported", f"needs extracting: {names}")
    if any(not is_submission(p) for p in csv_files(raw)):
        return DataStatus(comp, "", "raw")
    exts = sorted({"".join(p.suffixes).lower() or p.name for p in files})
    return DataStatus(comp, "", "unsupported", f"no data file; found {', '.join(exts)[:80]}")


def listed_size_gb(api: Any, comp: str) -> float:
    files = getattr(api.competition_list_files(comp), "files", None) or []
    return sum(int(getattr(f, "total_bytes", 0) or 0) for f in files) / 1e9


def fetch(comp: str, data_dir: Path, config: DataConfig, api: Any = None) -> DataStatus:
    """Download and unzip one competition's files (needs accepted rules and the kaggle extra)."""
    if comp in config.skip:
        return DataStatus(comp, "", "skipped", config.skip[comp])
    if api is None:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore[import-untyped]

        api = KaggleApi()
        api.authenticate()
    size = listed_size_gb(api, comp)
    if size > config.max_gb:
        return DataStatus(comp, "", "skipped", f"{size:.2f} GB over max_gb {config.max_gb}", size)
    raw = data_dir / comp / "raw"
    shutil.rmtree(raw, ignore_errors=True)  # leftovers of an earlier refused or partial download
    raw.mkdir(parents=True, exist_ok=True)
    try:
        api.competition_download_files(comp, path=str(raw), quiet=True)
    except Exception:
        shutil.rmtree(raw, ignore_errors=True)  # never leave an empty raw/ that looks fetched
        raise
    for z in sorted(raw.glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw)
        z.unlink()
    for z in sorted(raw.rglob("*.zip")):  # nested archives (train.csv.zip)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z.parent)
        z.unlink()
    st = raw_state(raw)
    return DataStatus(comp, "", st.state, st.reason, size)


def sample(
    comp: str, data_dir: Path, label: CompetitionLabel | None, keep_raw: bool = False, seed: int = 0
) -> DataStatus:
    """Raw files -> run sample, detector sample, full-data profile, DatasetProfiles."""
    from faultline.contract import save_profile
    from faultline.data.profile import profile_frame
    from faultline.data.sample import (
        DETECTOR_ROWS,
        RUN_ROWS,
        csv_files,
        hashable,
        read_sampled,
        sample_tables,
        write_tables,
    )

    root = data_dir / comp
    raw = root / "raw"
    files = list(csv_files(raw))
    if not files:
        return DataStatus(comp, "", "missing", "no csv files under raw/")
    import pandas as pd

    time_hint = label.time_key if label else None
    tail = bool(label and label.split_type == "temporal")
    detector = {}
    repaired = []
    for p in files:
        try:
            detector[p.name] = read_sampled(p, DETECTOR_ROWS, seed, tail=tail)
        except pd.errors.ParserError as e:
            if "EOF inside string" not in str(e):
                raise
            drop_last_line(p)  # a truncated final row with an open quote (allstate test.csv)
            repaired.append(p.name)
            detector[p.name] = read_sampled(p, DETECTOR_ROWS, seed, tail=tail)
    target = (label.target if label else None) or guess_target(detector)
    run = sample_tables(detector, RUN_ROWS, target, time_hint, seed)
    write_tables(run, root / "run")
    write_tables(detector, root / "detector")
    seen = write_full_profile(root, files, target, time_hint)
    for name, df in run.items():
        prof = profile_frame(hashable(df), f"{comp}/{name}", target if target in df.columns else None)
        save_profile(prof, root / "profiles" / f"{Path(name).stem}.yaml")
    if not keep_raw:
        shutil.rmtree(raw, ignore_errors=True)
    note = f"dropped a truncated last row in {', '.join(repaired)}; " if repaired else ""
    return DataStatus(comp, "", "sampled", note + seen)


def write_full_profile(root: Path, files: list[Path], target: str | None, time_hint: str | None) -> str:
    """profile.json (every file, all rows) and pairs.json (train vs each test file); returns the
    one-line summary."""
    from faultline.data.fullprofile import profile_competition, summary
    from faultline.data.sample import write_json

    profiles, pairs = profile_competition(files, target, time_hint)
    write_json(profiles, root / "profile.json")
    write_json(pairs, root / "pairs.json")
    return summary(profiles, pairs)


def reprofile(comp: str, data_dir: Path, label: CompetitionLabel | None) -> DataStatus:
    """Rewrite profiles/*.yaml from the run tables with the labeled target, then recompute the
    whole-file profile from kept raw files (`corpus data --keep-raw`)."""
    from faultline.contract import save_profile
    from faultline.data.profile import profile_frame
    from faultline.data.sample import DETECTOR_ROWS, csv_files, hashable, read_sampled, read_table

    root = data_dir / comp
    files = list(csv_files(root / "raw"))
    target = label.target if label else None
    if not target and files:
        target = guess_target({p.name: read_sampled(p, DETECTOR_ROWS) for p in files})
    rewritten = 0
    if (root / "run").is_dir():  # the DatasetProfiles scan --profiles reads
        for p in csv_files(root / "run"):
            df = hashable(read_table(p))
            prof = profile_frame(df, f"{comp}/{p.name}", target if target in df.columns else None)
            save_profile(prof, root / "profiles" / f"{p.stem}.yaml")
            rewritten += 1
    if not files:
        done = f"profiles/ rewritten ({rewritten}); " if rewritten else ""
        return DataStatus(comp, "", "missing", done + "no raw files: rerun with --reprofile --fetch")
    note = write_full_profile(root, files, target, label.time_key if label else None)
    return DataStatus(comp, "", "profiled", note)


def drop_last_line(path: Path) -> None:
    """Cut the file at the start of its last non-empty line."""
    with path.open("rb+") as f:
        f.seek(0, 2)
        end = f.tell()
        block = min(end, 1 << 20)
        f.seek(end - block)
        tail = f.read(block).rstrip(b"\r\n")
        cut = tail.rfind(b"\n")
        if cut < 0 and block < end:
            raise ValueError(f"{path.name}: last line longer than 1 MB, not cutting")
        f.truncate(end - block + cut + 1 if cut >= 0 else 0)


def guess_target(tables: dict[str, Any]) -> str | None:
    """The submission template's scored column when train has it; else the one column the train
    file has and the test file lacks (ids aside); else a usual name."""
    from faultline.contract import looks_like_id_name

    train = next((df for n, df in tables.items() if "train" in n.lower()), None)
    sub = next((df for n, df in tables.items() if "submission" in n.lower()), None)
    if train is not None and sub is not None:
        scored = [c for c in sub.columns if not looks_like_id_name(str(c)) and c in train.columns]
        if len(scored) == 1:
            return str(scored[0])
    test = next((df for n, df in tables.items() if "test" in n.lower()), None)
    if train is not None and test is not None:
        only = [c for c in train.columns if c not in test.columns and not looks_like_id_name(str(c))]
        if len(only) == 1:
            return str(only[0])
    in_test = set(test.columns) if test is not None else set()
    for df in tables.values():
        for c in df.columns:  # a column the test file also has is an input (sf-crime's Y coordinate)
            if str(c).lower() in ("target", "label", "y", "class", "outcome") and c not in in_test:
                return str(c)
    return None

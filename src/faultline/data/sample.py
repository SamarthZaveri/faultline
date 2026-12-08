"""Sampled datasets for the sandbox (Phase 3): small tables that keep what pipeline code depends on.

`sample_tables` keeps, per competition:
- the same files, columns and dtypes;
- the target's class balance (stratified) and every low-cardinality category at least once, so
  encoders and dummies keep their shape;
- time order: a contiguous tail window when the main table is time-ordered (test data comes after
  train), not random rows;
- join keys: secondary tables are filtered to keys present in the sampled main table;
- duplicate groups: exact duplicates of sampled rows come along, so duplicate leakage is not
  sampled away.

`stream_profile` makes one chunked pass over a full file and writes aggregates only (row count,
null rates, distinct counts, numeric ranges, duplicate rate), so detectors can compare a sample
against the real distribution after the raw file is deleted. No cell values are kept.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from faultline.contract import looks_like_id_name
from faultline.data.frame import column_kind, row_hashes

RUN_ROWS = 2_000
DETECTOR_ROWS = 100_000
LOW_CARDINALITY = 50
CHUNK = 200_000
TEST_NAME = ("test", "submission")
# Kaggle files sometimes end in a truncated row (allstate-claims-severity test.csv): skip rows with
# the wrong field count instead of failing the whole file.
CSV_OPTS: dict[str, Any] = {"low_memory": False, "on_bad_lines": "skip"}


def main_table(tables: Mapping[str, pd.DataFrame], target: str | None) -> str:
    """The training table: has the target if any table does, else the largest non-test file."""
    train = [n for n in tables if not any(k in n.lower() for k in TEST_NAME)]
    names = train or list(tables)
    with_target = [n for n in names if target and target in tables[n].columns]
    pool = with_target or names
    return max(pool, key=lambda n: len(tables[n]))


def time_column(df: pd.DataFrame, hint: str | None) -> str | None:
    if hint and hint in df.columns:
        return hint
    for c in df.columns:
        if column_kind(df[c]) == "datetime":
            return str(c)
    return None


def _ordered(s: pd.Series) -> bool:
    v = pd.to_datetime(s, errors="coerce") if column_kind(s) != "numeric" else s
    v = v.dropna()
    if len(v) < 20:
        return False
    return bool(
        v.is_monotonic_increasing
        or (
            np.diff(v.to_numpy()) >= np.timedelta64(0) if v.dtype.kind == "M" else np.diff(v.to_numpy()) >= 0
        ).mean()
        >= 0.99
    )


def sample_main(
    df: pd.DataFrame, n: int, target: str | None, time_col: str | None, seed: int
) -> pd.DataFrame:
    if len(df) <= n:
        return df
    original, df = df, hashable(df)  # decide on hashable values, return the original rows
    if time_col and time_col in df.columns and _ordered(df[time_col]):
        return original.tail(n)  # a contiguous window: the latest rows, as a test set would be
    rng = np.random.default_rng(seed)
    if target and target in df.columns and df[target].nunique(dropna=True) <= 20:
        parts = []
        shares = df[target].value_counts(normalize=True, dropna=False)
        for value, share in shares.items():
            rows = df[df[target].isna()] if pd.isna(value) else df[df[target] == value]
            k = max(1, round(share * n))
            parts.append(rows.sample(n=min(k, len(rows)), random_state=int(rng.integers(0, 2**31 - 1))))
        out = pd.concat(parts)
    else:
        out = df.sample(n=n, random_state=seed)
    # every low-cardinality category at least once
    extra: list[pd.DataFrame] = []
    for c in df.columns:
        s = df[c]
        if column_kind(s) != "categorical" or s.nunique(dropna=True) > LOW_CARDINALITY:
            continue
        missing = set(s.dropna().unique()) - set(out[c].dropna().unique())
        for value in list(missing)[:LOW_CARDINALITY]:
            extra.append(df[s == value].head(1))
    if extra:
        out = pd.concat([out, *extra])
    # exact duplicates of sampled rows come along (duplicate leakage must survive sampling)
    content = [c for c in df.columns if not looks_like_id_name(str(c))]
    if content and len(content) < len(df.columns) + 1:
        hashes = pd.Series(row_hashes(df, content), index=df.index)
        picked = set(hashes.loc[out.index])
        dupes = df[hashes.isin(picked) & ~df.index.isin(out.index)].head(n // 10)
        out = pd.concat([out, dupes])
    keep = out.index[~out.index.duplicated()]
    return original.loc[keep].sort_index()


def shared_keys(main: pd.DataFrame, other: pd.DataFrame) -> list[str]:
    """Join keys: id-like columns in both tables that repeat in the main table (an entity key),
    or are unique in the other (a lookup table). A row id unique on both sides is not a join."""
    out = []
    for c in main.columns:
        if c not in other.columns or not looks_like_id_name(str(c)):
            continue
        repeated = main[c].nunique(dropna=True) < 0.8 * len(main)
        lookup = other[c].nunique(dropna=True) == len(other)
        if repeated or lookup:
            out.append(str(c))
    return out


def sample_tables(
    tables: Mapping[str, pd.DataFrame],
    n: int = RUN_ROWS,
    target: str | None = None,
    time_hint: str | None = None,
    seed: int = 0,
) -> dict[str, pd.DataFrame]:
    main = main_table(tables, target)
    tcol = time_column(hashable(tables[main]), time_hint)
    out = {main: sample_main(tables[main], n, target, tcol, seed)}
    for name, df in tables.items():
        if name == main:
            continue
        is_test = any(k in name.lower() for k in TEST_NAME)
        keys = [] if is_test else shared_keys(out[main], df)
        if keys:
            key = keys[0]
            kept = df[df[key].isin(set(out[main][key]))]
            out[name] = kept if len(kept) <= n * 5 else kept.sample(n=n * 5, random_state=seed)
            if out[name].empty:  # keys don't overlap (a lookup table): plain sample
                out[name] = df.head(n)
        elif tcol and tcol in df.columns and _ordered(df[tcol]):
            out[name] = df.tail(n)
        else:
            out[name] = df if len(df) <= n else df.sample(n=n, random_state=seed)
    return out


def read_sampled(path: Path, max_rows: int, seed: int = 0, tail: bool = False) -> pd.DataFrame:
    """Read a CSV keeping at most ~max_rows rows without loading all of it: a random share of every
    chunk (or the last chunks when `tail`), then a final sample."""
    size = path.stat().st_size
    if size < 64 * 1024 * 1024 or path.suffix.lower() == ".json":
        df = read_table(path)
        if len(df) <= max_rows:
            return df
        return df.tail(max_rows) if tail else df.sample(n=max_rows, random_state=seed)
    rng = np.random.default_rng(seed)
    kept: list[pd.DataFrame] = []
    total = 0
    for chunk in iter_chunks(path):
        total += len(chunk)
        if tail:
            kept.append(chunk)
            if sum(len(k) for k in kept) > 2 * max_rows:
                kept = kept[-2:]
            continue
        est_rows = max(total, int(size / max(1, path.stat().st_size / max(total, 1))))
        share = min(1.0, 3 * max_rows / max(est_rows, 1))
        mask = rng.random(len(chunk)) < share
        kept.append(chunk[mask])
    df = pd.concat(kept) if kept else pd.DataFrame()
    if len(df) <= max_rows:
        return df
    return df.tail(max_rows) if tail else df.sample(n=max_rows, random_state=seed)


def stream_profile(path: Path, target: str | None = None) -> dict[str, Any]:
    """One pass over the whole file: aggregates per column, duplicate rate, row count, plus the
    whole-file statistics of `fullprofile.profile_file` (moments, quantiles, dates, target power)."""
    from faultline.data.fullprofile import profile_file

    return profile_file(path, target)[0]


def write_tables(tables: Mapping[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, df in tables.items():
        p = out_dir / name
        write_table(df, p)
        written.append(p)
    return written


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


DATA_SUFFIXES = (".csv", ".tsv", ".json")
ARCHIVE_SUFFIXES = (".7z", ".rar", ".gz", ".bz2")


def _junk(p: Path, root: Path) -> bool:
    """macOS archive metadata (__MACOSX/, ._name: binary despite the .csv name) and dotfiles."""
    parts = p.relative_to(root).parts
    return any(part == "__MACOSX" or part.startswith(".") for part in parts)


def is_submission(p: Path) -> bool:
    return "submission" in p.name.lower()


def csv_files(root: Path) -> Iterable[Path]:
    """Data files (csv, tsv, json) under root, without archive junk. A file name that appears more
    than once (a zip holding a copy of itself in a subfolder) is kept at its shallowest path."""
    found = sorted(
        (
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in DATA_SUFFIXES and not _junk(p, root)
        ),
        key=lambda p: (len(p.relative_to(root).parts), str(p)),
    )
    seen: set[str] = set()
    out = []
    for p in found:
        if p.name not in seen:
            seen.add(p.name)
            out.append(p)
    return sorted(out)


def archives(root: Path) -> list[Path]:
    """Archives the downloader cannot open (zip is handled at fetch time)."""
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in ARCHIVE_SUFFIXES and not _junk(p, root)
    )


def hashable(df: pd.DataFrame) -> pd.DataFrame:
    """A copy with list / dict cells as JSON strings, for hashing, distinct counts and dtype checks
    (JSON datasets such as two-sigma carry lists of photos and features per row)."""
    nested = [
        c
        for c in df.columns
        if df[c].dtype == object and df[c].map(lambda v: isinstance(v, (list, dict))).any()
    ]
    if not nested:
        return df
    out = df.copy()
    for c in nested:
        out[c] = out[c].map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
    return out


def read_table(path: Path) -> pd.DataFrame:
    """The whole file. JSON is read as pandas reads it in a notebook (pd.read_json)."""
    if path.suffix.lower() == ".json":
        return pd.read_json(path)
    return pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",", **CSV_OPTS)


def iter_chunks(path: Path) -> Iterable[pd.DataFrame]:
    if path.suffix.lower() == ".json":  # not line-delimited: pandas cannot stream it
        df = read_table(path)
        for i in range(0, max(len(df), 1), CHUNK):
            yield df.iloc[i : i + CHUNK]
        return
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    yield from pd.read_csv(path, sep=sep, chunksize=CHUNK, **CSV_OPTS)


def write_table(df: pd.DataFrame, path: Path) -> None:
    """Same format as the original, so the notebook's own read call works on the sample."""
    if path.suffix.lower() == ".json":
        df.to_json(path)
    else:
        df.to_csv(path, index=False, sep="\t" if path.suffix.lower() == ".tsv" else ",")

import json
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from faultline.data.sample import main_table, read_sampled, sample_tables, stream_profile
from faultline.eval.datasets import DataConfig, guess_target


def frames(n: int = 5000, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train = pd.DataFrame(
        {
            "id": np.arange(n),
            "store_id": rng.integers(0, 40, n),
            "color": rng.choice(["red", "green", "blue", "rare"], n, p=[0.5, 0.3, 0.198, 0.002]),
            "x": rng.normal(size=n),
            "y": rng.choice([0, 1], n, p=[0.95, 0.05]),
        }
    )
    train = pd.concat([train, train.iloc[:50]], ignore_index=True)  # exact duplicate rows
    stores = pd.DataFrame({"store_id": np.arange(40), "size": rng.integers(1, 9, 40)})
    test = train.drop(columns=["y"]).sample(1000, random_state=1)
    return {"train.csv": train, "stores.csv": stores, "test.csv": test}


def test_main_table_prefers_the_file_with_the_target() -> None:
    assert main_table(frames(), "y") == "train.csv"
    assert guess_target(frames()) == "y"


def test_sample_keeps_balance_categories_keys_and_duplicates() -> None:
    out = sample_tables(frames(), n=500, target="y", seed=0)
    train = out["train.csv"]
    assert 450 <= len(train) <= 700
    assert abs(train["y"].mean() - 0.05) < 0.02  # stratified
    assert set(train["color"]) == {"red", "green", "blue", "rare"}  # every category at least once
    assert set(out["stores.csv"]["store_id"]) <= set(train["store_id"])  # join keys consistent
    content = train.drop(columns=["id"])
    assert content.duplicated().any()  # duplicate groups survive sampling
    assert len(out["test.csv"]) == 500


def test_time_ordered_main_table_keeps_a_contiguous_tail() -> None:
    n = 3000
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="h"), "v": np.arange(n)})
    out = sample_tables({"train.csv": df}, n=200, target=None, time_hint="date")
    assert list(out["train.csv"]["v"]) == list(range(n - 200, n))


def test_read_sampled_and_stream_profile(tmp_path: Path) -> None:
    df = frames()["train.csv"]
    p = tmp_path / "train.csv"
    df.to_csv(p, index=False)
    small = read_sampled(p, 300)
    assert len(small) == 300 and list(small.columns) == list(df.columns)
    prof = stream_profile(p, target="y")
    assert prof["rows"] == len(df)
    assert prof["columns"]["y"]["counts"] == {"0": int((df.y == 0).sum()), "1": int((df.y == 1).sum())}
    assert prof["columns"]["x"]["min"] == pytest.approx(float(df.x.min()))
    assert prof["duplicate_rate"] == pytest.approx(50 / len(df), abs=1e-4)
    assert "x" not in str(prof["columns"]["color"]["counts"])  # aggregates only


def test_data_config_defaults_and_skips(tmp_path: Path) -> None:
    cfg = DataConfig.load(tmp_path / "none.yaml")
    assert cfg.max_gb == 2.0 and cfg.skip == {}
    (tmp_path / "d.yaml").write_text("max_gb: 1.5\nskip:\n  big-comp: 9 GB\n", encoding="utf-8")
    cfg = DataConfig.load(tmp_path / "d.yaml")
    assert cfg.max_gb == 1.5 and "big-comp" in cfg.skip


def test_empty_raw_dir_is_missing_not_fetched(tmp_path: Path) -> None:
    from faultline.eval.datasets import raw_state

    (tmp_path / "comp" / "raw").mkdir(parents=True)
    assert raw_state(tmp_path / "comp" / "raw").state == "missing"
    (tmp_path / "comp" / "raw" / "train.csv").write_text("a,b\n1,2\n")
    assert raw_state(tmp_path / "comp" / "raw").state == "raw"


def test_non_csv_download_is_unsupported(tmp_path: Path) -> None:
    from faultline.eval.datasets import raw_state

    raw = tmp_path / "comp" / "raw"
    raw.mkdir(parents=True)
    (raw / "train.parquet").write_bytes(b"PAR1")
    st = raw_state(raw)
    assert st.state == "unsupported"
    assert ".parquet" in st.reason


class _RefusingApi:
    def competition_list_files(self, comp: str) -> object:
        from types import SimpleNamespace

        return SimpleNamespace(files=[])

    def competition_download_files(self, comp: str, path: str, quiet: bool) -> None:
        raise PermissionError("403")


def test_refused_fetch_leaves_no_raw_dir(tmp_path: Path) -> None:
    from faultline.eval.datasets import fetch

    with pytest.raises(PermissionError):
        fetch("comp", tmp_path, DataConfig(), api=_RefusingApi())
    assert not (tmp_path / "comp" / "raw").exists()


def test_row_with_extra_fields_is_skipped(tmp_path: Path) -> None:
    p = tmp_path / "test.csv"
    p.write_text("id,a,b\n1,2,3\n4,5,6,7\n8,9,10\n", encoding="utf-8")
    assert len(read_sampled(p, 100)) == 2
    assert stream_profile(p)["rows"] == 2


def test_truncated_last_row_with_open_quote_is_dropped(tmp_path: Path) -> None:
    from faultline.eval.datasets import sample

    raw = tmp_path / "comp" / "raw"
    raw.mkdir(parents=True)
    (raw / "train.csv").write_text("id,x,y\n" + "".join(f"{i},{i * 0.5},{i % 2}\n" for i in range(50)))
    (raw / "test.csv").write_text('id,x\n1,0.5\n2,1.0\n9, .5, .6,"\n', encoding="utf-8")
    st = sample("comp", tmp_path, None, keep_raw=True)
    assert st.state == "sampled"
    assert "test.csv" in st.reason
    assert len(pd.read_csv(raw / "test.csv")) == 2


def test_quoted_multiline_text_is_kept(tmp_path: Path) -> None:
    p = tmp_path / "train.csv"
    p.write_text('id,text,y\n1,"line one\nline two",0\n2,plain,1\n', encoding="utf-8")
    df = read_sampled(p, 100)
    assert len(df) == 2
    assert "line two" in df["text"].iloc[0]


def test_mac_junk_and_nested_copies_are_ignored(tmp_path: Path) -> None:
    from faultline.data.sample import csv_files

    (tmp_path / "__MACOSX").mkdir()
    (tmp_path / "__MACOSX" / "._train.csv").write_bytes(b"\x00\x05\x16\x07\xbc\x9f")
    (tmp_path / "nested" / "input").mkdir(parents=True)
    (tmp_path / "train.csv").write_text("a\n1\n")
    (tmp_path / "nested" / "input" / "train.csv").write_text("a\n1\n")
    (tmp_path / "nested" / "input" / "weather.csv").write_text("b\n2\n")
    assert [p.relative_to(tmp_path).as_posix() for p in csv_files(tmp_path)] == [
        "nested/input/weather.csv",
        "train.csv",
    ]


def test_submission_only_or_7z_is_unsupported(tmp_path: Path) -> None:
    from faultline.eval.datasets import raw_state

    raw = tmp_path / "comp" / "raw"
    raw.mkdir(parents=True)
    (raw / "sample_submission.csv").write_text("id,y\n1,0\n")
    (raw / "train.json").write_text("{}")
    assert raw_state(raw).state == "raw"
    (raw / "train.json").unlink()
    assert raw_state(raw).state == "unsupported"
    (raw / "train.tsv.7z").write_bytes(b"7z")
    (raw / "test.tsv").write_text("a\n1\n")
    st = raw_state(raw)
    assert st.state == "unsupported" and "train.tsv.7z" in st.reason


def test_tsv_and_json_with_list_cells_sample_in_their_own_format(tmp_path: Path) -> None:
    from faultline.eval.datasets import sample

    raw = tmp_path / "comp" / "raw"
    raw.mkdir(parents=True)
    n = 3000
    train = pd.DataFrame(
        {
            "listing_id": range(n),
            "features": [["Elevator", "Doorman"][: i % 3] for i in range(n)],
            "price": np.arange(n) * 1.5,
            "interest_level": ["low", "medium", "high"] * (n // 3),
        },
        index=[str(i * 7) for i in range(n)],
    )
    train.to_json(raw / "train.json")
    train.drop(columns=["interest_level"]).head(500).to_json(raw / "test.json")
    pd.DataFrame({"id": range(50), "name": ["x"] * 50, "price": range(50)}).to_csv(
        raw / "items.tsv", sep="\t", index=False
    )
    st = sample("comp", tmp_path, None, keep_raw=True)
    assert st.state == "sampled"
    run = pd.read_json(tmp_path / "comp" / "run" / "train.json")
    assert isinstance(run["features"].iloc[0], list)
    assert len(run) < n and set(run["interest_level"]) == {"low", "medium", "high"}
    assert list(pd.read_csv(tmp_path / "comp" / "run" / "items.tsv", sep="\t").columns) == [
        "id",
        "name",
        "price",
    ]
    prof = json.loads((tmp_path / "comp" / "profile.json").read_text())
    assert prof["train.json"]["rows"] == n

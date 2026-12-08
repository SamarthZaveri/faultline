from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from faultline.data import fullprofile, sample
from faultline.data.fullprofile import profile_competition, profile_file, psi, target_association


def binary_frame(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.choice([0, 1], n, p=[0.8, 0.2])
    flip = rng.random(n) < 0.005
    return pd.DataFrame(
        {
            "row_id": [f"r{i:06d}" for i in range(n)],  # unique text id: no signal out of fold
            "seq": np.arange(n),
            "noise": rng.normal(size=n),
            "useful": y + rng.normal(scale=1.0, size=n),
            "leak": np.where(flip, 1 - y, y) * 3.0 + 1,  # the label, slightly noisy
            "leak_cat": np.where(y == 1, "approved", "rejected"),
            "y": y,
        }
    )


def test_near_perfect_single_predictors_are_flagged() -> None:
    ta = target_association(binary_frame(), "y")
    assert ta["task"] == "binary"
    assert {"leak", "leak_cat"} <= set(ta["near_perfect"])
    assert ta["top"][0]["column"] in {"leak", "leak_cat"}


def test_noise_ids_and_honest_features_are_not_flagged() -> None:
    ta = target_association(binary_frame(), "y")
    flagged = set(ta["near_perfect"]) | set(ta["strong"])
    assert not flagged & {"row_id", "seq", "noise", "useful"}


def test_regression_proxy_uses_spearman() -> None:
    rng = np.random.default_rng(1)
    price = rng.lognormal(10, 1, 3000)
    df = pd.DataFrame({"price": price, "price_x": price * 1.01, "rooms": rng.integers(1, 6, 3000)})
    ta = target_association(df, "price")
    assert ta["task"] == "regression"
    assert ta["near_perfect"] == ["price_x"]
    assert ta["top"][0]["measure"] == "spearman"


def test_exact_moments_across_chunks_and_a_bounded_reservoir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sample, "CHUNK", 700)
    monkeypatch.setattr(fullprofile, "RESERVOIR_ROWS", 1000)
    df = binary_frame(5000)
    p = tmp_path / "train.csv"
    df.to_csv(p, index=False)
    prof, res = profile_file(p, "y")
    assert prof["rows"] == 5000
    assert len(res) == 1000 and prof["reservoir_rows"] == 1000
    col = prof["columns"]["noise"]
    assert col["mean"] == pytest.approx(df["noise"].mean(), abs=1e-6)
    assert col["std"] == pytest.approx(df["noise"].std(ddof=0), abs=1e-5)
    assert col["min"] == pytest.approx(df["noise"].min())
    assert prof["columns"]["y"]["counts"] == {"0": int((df.y == 0).sum()), "1": int((df.y == 1).sum())}
    assert 0 < res["seq"].min() < 500 and res["seq"].max() > 4500  # drawn from the whole file


def test_wide_files_keep_fewer_reservoir_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fullprofile, "RESERVOIR_CELLS", 100_000)
    wide = pd.DataFrame(
        np.random.default_rng(0).normal(size=(3000, 200)), columns=[f"c{i}" for i in range(200)]
    )
    p = tmp_path / "wide.csv"
    wide.to_csv(p, index=False)
    _, res = profile_file(p)
    assert len(res) == 1000  # floor, not 100_000 / 200 * ... above the cell budget


def write(tmp_path: Path, frames: dict[str, pd.DataFrame]) -> list[Path]:
    out = []
    for name, df in frames.items():
        df.to_csv(tmp_path / name, index=False)
        out.append(tmp_path / name)
    return out


def test_test_rows_copied_from_train_are_counted_exactly(tmp_path: Path) -> None:
    train = binary_frame(2000)
    test = binary_frame(400, seed=5).drop(columns="y")
    copied = train.drop(columns="y").iloc[:37].copy()
    copied["row_id"] = [f"t{i}" for i in range(37)]  # new ids: the rows are still the same rows
    copied["seq"] = np.arange(10_000, 10_037)
    test = pd.concat([test, copied], ignore_index=True)
    _, pairs = profile_competition(write(tmp_path, {"train.csv": train, "test.csv": test}), "y")
    assert pairs[0]["test_rows_in_train"] == 37
    assert pairs[0]["overlap_exact"]


def test_independent_test_rows_do_not_overlap(tmp_path: Path) -> None:
    train = binary_frame(2000)
    test = binary_frame(400, seed=5).drop(columns="y")
    _, pairs = profile_competition(write(tmp_path, {"train.csv": train, "test.csv": test}), "y")
    assert pairs[0]["test_rows_in_train"] == 0
    assert pairs[0]["drifted"] == [] or "seq" not in pairs[0]["drifted"]


def test_psi_flags_a_shifted_column_only() -> None:
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(size=5000))
    assert (psi(ref, pd.Series(rng.normal(size=5000))) or 0) < 0.05
    assert (psi(ref, pd.Series(rng.normal(loc=1.5, size=5000))) or 0) > 0.2
    cats = pd.Series(rng.choice(["a", "b", "c"], 5000, p=[0.6, 0.3, 0.1]))
    assert (psi(cats, pd.Series(rng.choice(["a", "b", "c"], 5000, p=[0.1, 0.3, 0.6]))) or 0) > 0.2


def test_dates_range_order_and_test_after_train(tmp_path: Path) -> None:
    n = 600
    train = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "year": 2020,
            "sales": np.arange(n) % 17,
        }
    )
    test = pd.DataFrame(
        {"date": pd.date_range("2021-09-01", periods=60, freq="D").strftime("%Y-%m-%d"), "year": 2021}
    )
    profiles, pairs = profile_competition(write(tmp_path, {"train.csv": train, "test.csv": test}), "sales")
    assert profiles["train.csv"]["date_columns"] == ["date"]  # "year" is a number, not a date
    assert profiles["train.csv"]["columns"]["date"]["in_time_order"] == 1.0
    assert pairs[0]["time"]["date"]["test_after_train"] is True


def test_shuffled_dates_are_not_in_order_and_overlapping_test_is_not_after(tmp_path: Path) -> None:
    days = pd.date_range("2020-01-01", periods=500, freq="D").strftime("%Y-%m-%d").to_numpy()
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"date": rng.permutation(days), "sales": np.arange(500) % 5})
    test = pd.DataFrame({"date": rng.permutation(days)[:100]})
    profiles, pairs = profile_competition(write(tmp_path, {"train.csv": train, "test.csv": test}), "sales")
    assert profiles["train.csv"]["columns"]["date"]["in_time_order"] < 0.7
    assert pairs[0]["time"]["date"]["test_after_train"] is False


def test_submission_templates_are_profiled_but_never_compared(tmp_path: Path) -> None:
    train = binary_frame(500)
    sub = pd.DataFrame({"row_id": train.row_id[:100], "y": 0})
    profiles, pairs = profile_competition(
        write(tmp_path, {"train.csv": train, "sample_submission.csv": sub}), "y"
    )
    assert set(profiles) == {"train.csv", "sample_submission.csv"}
    assert pairs == []
    assert "target_association" in profiles["train.csv"]
    assert "target_association" not in profiles["sample_submission.csv"]


def test_row_counter_vs_a_real_distinct_integer_feature() -> None:
    from faultline.data.fullprofile import row_counter

    assert row_counter(pd.Series(np.arange(100, 600)))
    prices = pd.Series(np.random.default_rng(0).permutation(np.arange(1000, 1500) * 7))
    assert not row_counter(prices)
    assert not row_counter(pd.Series(["q1", "q2"] * 50))


def test_train_only_columns_are_reported(tmp_path: Path) -> None:
    train = pd.DataFrame({"store": [1, 2] * 100, "customers": range(200), "sales": range(200)})
    test = pd.DataFrame({"store": [1, 2] * 20})
    _, pairs = profile_competition(write(tmp_path, {"train.csv": train, "test.csv": test}), "sales")
    assert pairs[0]["train_only_columns"] == ["customers"]


def test_no_train_only_columns_when_test_has_every_feature(tmp_path: Path) -> None:
    train = pd.DataFrame({"store": [1, 2] * 100, "sales": range(200)})
    test = pd.DataFrame({"store": [1, 2] * 20})
    _, pairs = profile_competition(write(tmp_path, {"train.csv": train, "test.csv": test}), "sales")
    assert pairs[0]["train_only_columns"] == []


def test_test_file_of_another_table_is_not_compared(tmp_path: Path) -> None:
    """ieee: test_identity shares only the key with train_transaction; forest-cover: a stray toy
    test3.csv shares nothing. Neither is the main table's test side."""
    train = pd.DataFrame({"key": range(200), "amt": np.arange(200) * 1.5, "y": [0, 1] * 100})
    test = pd.DataFrame({"key": range(50), "amt": np.arange(50) * 1.5})
    identity = pd.DataFrame({"key": range(50), "dev": ["a"] * 50, "os": ["b"] * 50, "br": ["c"] * 50})
    toy = pd.DataFrame({"fruit": ["apple"] * 5, "count": range(5)})
    files = {
        "train.csv": train,
        "test_transaction.csv": test,
        "test_identity.csv": identity,
        "test3.csv": toy,
    }
    _, pairs = profile_competition(write(tmp_path, files), "y")
    assert [p["test"] for p in pairs] == ["test_transaction.csv"]
    assert pairs[0]["train_only_columns"] == []


def test_test_labels_file_is_neither_compared_nor_given_target_association(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    train = pd.DataFrame(
        {"text": [f"t{i}" for i in range(300)], "toxic": rng.integers(0, 2, 300), "threat": 0}
    )
    test = pd.DataFrame({"text": [f"u{i}" for i in range(100)]})
    labels = pd.DataFrame({"toxic": [-1] * 100, "threat": [-1] * 100})
    profiles, pairs = profile_competition(
        write(tmp_path, {"train.csv": train, "test.csv": test, "test_labels.csv": labels}), "toxic"
    )
    assert [p["test"] for p in pairs] == ["test.csv"]
    assert "target_association" not in profiles["test_labels.csv"]
    assert pairs[0]["train_only_columns"] == ["threat"]  # a sibling label: unknown at prediction time


def test_summary_without_any_target_still_says_what_is_there(tmp_path: Path) -> None:
    wide = pd.DataFrame({"item": [f"i{k}" for k in range(60)], **{f"d_{d}": range(60) for d in range(5)}})
    profiles, pairs = profile_competition(write(tmp_path, {"sales_train.csv": wide}), None)
    line = fullprofile.summary(profiles, pairs)
    assert "no target column" in line and "sales_train.csv: 60 rows x 6 cols" in line


def test_target_from_the_submission_template() -> None:
    from faultline.eval.datasets import guess_target

    train = pd.DataFrame({"Store": [1], "Sales": [5.0], "Customers": [3]})
    test = pd.DataFrame({"Id": [1], "Store": [1]})
    sub = pd.DataFrame({"Id": [1], "Sales": [0]})
    assert guess_target({"train.csv": train, "test.csv": test, "sample_submission.csv": sub}) == "Sales"
    assert guess_target({"train.csv": train, "test.csv": test}) is None  # two candidates: no guess


def test_usual_target_name_present_in_test_is_an_input() -> None:
    from faultline.eval.datasets import guess_target

    train = pd.DataFrame({"X": [1.0], "Y": [2.0], "Category": ["a"], "Descript": ["b"]})
    test = pd.DataFrame({"Id": [1], "X": [1.0], "Y": [2.0]})
    assert guess_target({"train.csv": train, "test.csv": test}) is None
    assert guess_target({"train.csv": pd.DataFrame({"y": [1], "a": [2]})}) == "y"

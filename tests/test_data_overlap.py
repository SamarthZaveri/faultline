import numpy as np
import pandas as pd
from data_helpers import cancer, halves

from faultline.data.overlap import SplitOverlapDetector
from faultline.inject.data import leak_duplicates


def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_clean_split_has_no_overlap() -> None:
    train, test = halves(cancer())
    assert SplitOverlapDetector().check(train, test, dataset="cancer.csv", target="target") == []


def test_training_rows_copied_into_test_are_found() -> None:
    train, test = halves(cancer())
    test, fault = leak_duplicates(train, test, rate=0.1, rng=rng())
    [hit] = SplitOverlapDetector().check(train, test, dataset="cancer.csv", target="target")
    assert hit.type == "data.leakage.duplicate_across_split"
    assert hit.evidence.metrics["shared_rows"] == len(fault.rows)
    assert hit.severity == "high"


def test_id_columns_do_not_hide_copies() -> None:
    train, test = halves(cancer())
    train["row_id"] = [f"tr{i}" for i in range(len(train))]
    test["row_id"] = [f"te{i}" for i in range(len(test))]
    test, fault = leak_duplicates(train, test, rate=0.1, rng=rng())
    test["row_id"] = [f"new{i}" for i in range(len(test))]  # copies got fresh ids
    [hit] = SplitOverlapDetector().check(train, test, dataset="cancer.csv", target="target")
    assert hit.evidence.metrics["shared_rows"] == len(fault.rows)


def test_one_shared_row_is_below_the_rate_threshold() -> None:
    train, test = halves(cancer())
    test, fault = leak_duplicates(train, test, rate=0.001, rng=rng())
    assert len(fault.rows) == 1
    assert SplitOverlapDetector().check(train, test, dataset="cancer.csv", target="target") == []


def test_int_and_float_copies_hash_the_same() -> None:
    train, test = halves(cancer())
    test, fault = leak_duplicates(train, test, rate=0.1, rng=rng())
    test["target"] = test["target"].astype(float)  # e.g. re-read with a missing value elsewhere
    [hit] = SplitOverlapDetector().check(train, test, dataset="cancer.csv")  # target compared too
    assert hit.evidence.metrics["shared_rows"] == len(fault.rows)


def test_rows_matching_on_a_few_flags_are_not_called_copies() -> None:
    """jigsaw with its comment text left out (unique per row, so treated as an id): five 0/1
    labels remain and most rows match some row on the other side by coincidence."""
    import pandas as pd

    g = np.random.default_rng(0)
    df = pd.DataFrame({"text": [f"comment {i}" for i in range(2000)]})
    for c in ("obscene", "threat", "insult", "identity_hate"):
        df[c] = g.integers(0, 2, 2000)
    df["toxic"] = g.integers(0, 2, 2000)
    tr, te = halves(df)
    assert SplitOverlapDetector().check(tr, te, dataset="jigsaw", target="toxic") == []


def _comments(n: int, seed: int) -> pd.DataFrame:
    g = np.random.default_rng(seed)
    words = ["the", "edit", "was", "reverted", "please", "stop", "this", "page", "talk", "source"]
    text = [" ".join(g.choice(words, 12)) + f" #{seed}-{i}" for i in range(n)]
    df = pd.DataFrame({"comment_text": text})
    for c in ("obscene", "threat", "insult"):
        df[c] = g.integers(0, 2, n)
    df["toxic"] = g.integers(0, 2, n)
    return df


def test_comments_copied_into_test_are_found_through_the_text() -> None:
    tr, te = _comments(1000, 0), _comments(1000, 1)
    te.iloc[:80] = tr.iloc[:80].to_numpy()  # 8% of test comments copied from train
    [hit] = SplitOverlapDetector().check(tr, te, dataset="jigsaw", target="toxic")
    assert hit.evidence.metrics["shared_rows"] == 80


def test_unique_comments_with_matching_flags_are_not_copies() -> None:
    tr, te = _comments(1000, 0), _comments(1000, 1)
    assert SplitOverlapDetector().check(tr, te, dataset="jigsaw", target="toxic") == []

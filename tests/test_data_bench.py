import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from faultline.eval.data_bench import bundled_datasets, run_data_bench, summarize_data_bench
from faultline.inject.data import CovariateShift, LabelFlip, MissingSpike


def test_data_bench_scores_injected_faults_and_clean_alarms() -> None:
    ds = [d for d in bundled_datasets() if d.name == "synthetic/mixed"]
    report = run_data_bench(ds, seeds=1, injectors=(CovariateShift(), MissingSpike(), LabelFlip()))
    assert report.datasets == ["synthetic/mixed"]
    assert report.faults["covariate_shift"].tried == 1
    assert report.faults["missing_spike"].hit == 1  # a 30% null spike on one column must be found
    assert report.faults["leak_duplicates"].hit == 1
    assert all(a.clean_runs == 1 for a in report.alarms.values())
    text = summarize_data_bench(report)
    assert "missing_spike" in text and "false alarms" in text


def test_narrow_keeps_the_target_and_caps_features() -> None:
    import numpy as np
    import pandas as pd

    from faultline.eval.data_bench import narrow

    rng = np.random.default_rng(0)
    wide = pd.DataFrame(rng.normal(size=(50, 300)), columns=[f"f{i}" for i in range(300)])
    wide["ID"] = range(50)
    wide["const"] = 1
    wide["y"] = rng.integers(0, 2, 50)
    out = narrow(wide, "y", max_features=60)
    assert out.shape[1] == 61 and out.columns[-1] == "y"
    assert "ID" not in out.columns and "const" not in out.columns
    assert list(narrow(wide, "y", max_features=60).columns) == list(out.columns)  # same pick every run


def test_rows_repeated_in_the_raw_data_are_not_counted_as_false_alarms() -> None:
    """mercedes: 15% of rows are real copies, so random halves share rows for real. The bench
    dedupes first; the detector itself still flags real repeats."""
    import numpy as np
    import pandas as pd

    from faultline.data.overlap import SplitOverlapDetector
    from faultline.eval.data_bench import BenchDataset, _halves, dedupe

    rng = np.random.default_rng(0)
    base = pd.DataFrame(
        {"a": rng.normal(size=1700), "b": rng.integers(0, 5, 1700), "y": rng.normal(size=1700)}
    )
    df = pd.concat([base, base.sample(300, random_state=0)], ignore_index=True)
    ref, cur = _halves(df, 0)
    assert SplitOverlapDetector().check(ref, cur, dataset="d", target="y")  # the copies are real
    deduped = dedupe(df, "y")
    assert len(deduped) == 1700
    ref, cur = _halves(deduped, 0)
    assert SplitOverlapDetector().check(ref, cur, dataset="d", target="y") == []
    report = run_data_bench(
        [BenchDataset(name="dupes", frame=df, target="y")], seeds=1, injectors=(MissingSpike(),)
    )
    assert report.alarms["data.leakage.duplicate_across_split"].alarms == 0
    clean = [d for d in report.details if d["injector"] == "clean"]
    assert clean and clean[0]["rows_deduped"] == len(df) - len(deduped)


def test_columns_that_cannot_tell_rows_apart_are_not_deduped() -> None:
    """jigsaw once its free text is left out: five 0/1 labels. Deduping would leave ~30 rows."""
    import numpy as np
    import pandas as pd

    from faultline.eval.data_bench import dedupe

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"text": [f"comment {i}" for i in range(2000)]})
    for c in ("obscene", "threat", "insult"):
        df[c] = rng.integers(0, 2, 2000)
    df["toxic"] = rng.integers(0, 2, 2000)
    assert len(dedupe(df, "toxic")) == 2000


def test_narrow_leaves_small_frames_alone() -> None:
    import pandas as pd

    from faultline.eval.data_bench import narrow

    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "x"], "y": [0, 1, 0]})
    assert list(narrow(df, "y").columns) == ["a", "b", "y"]

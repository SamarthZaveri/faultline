"""The tracer and the trace analyzer, run locally (no Docker): a leaky script must produce a trace
whose test rows reach a fit; a clean one must not."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from faultline.sandbox.runner import run
from faultline.sandbox.trace import summarize

DATA = """
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
df = pd.DataFrame({'a': rng.normal(size=300), 'b': rng.normal(size=300)})
df['y'] = (df.a + df.b > 0).astype(int)
df.to_csv('train.csv', index=False)
"""
LEAKY = """
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
df = pd.read_csv('train.csv')
X, y = df[['a', 'b']], df['y']
X = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
m = LogisticRegression().fit(X, y)
print(m.score(X_te, y_te))
"""
CLEAN = """
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
df = pd.read_csv('train.csv')
X, y = df[['a', 'b']], df['y']
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
sc = StandardScaler().fit(X_tr)
m = LogisticRegression().fit(sc.transform(X_tr), y_tr)
print(m.score(sc.transform(X_te), y_te))
"""


def _run(tmp_path: Path, code: str, name: str):  # type: ignore[no-untyped-def]
    (tmp_path / "make.py").write_text(DATA, encoding="utf-8")
    run(tmp_path / "make.py", tmp_path / "out0", local=True)
    (tmp_path / name).write_text(code, encoding="utf-8")
    result = run(tmp_path / name, tmp_path / "out", local=True, timeout=120)
    assert result.status == "ok", (result.error, (tmp_path / "out" / "stderr.txt").read_text())
    return summarize(result.trace)


def test_leaky_script_trace_shows_test_rows_in_fits(tmp_path: Path) -> None:
    s = _run(tmp_path, LEAKY, "leaky.py")
    assert s.status == "ok" and s.events >= 4
    types = {f.type: f.line for f in s.findings}
    assert types.get("data.leakage.preprocessing_before_split") == 8  # scaler saw rows later held out
    assert types.get("data.leakage.test_in_training") == 10  # the model was fit on the test side


def test_clean_script_trace_is_clean(tmp_path: Path) -> None:
    s = _run(tmp_path, CLEAN, "clean.py")
    assert s.status == "ok" and s.findings == []


def test_runtime_error_is_reported_with_its_line(tmp_path: Path) -> None:
    (tmp_path / "bad.py").write_text(
        "import pandas as pd\nx = 1\nraise ValueError('boom')\n", encoding="utf-8"
    )
    result = run(tmp_path / "bad.py", tmp_path / "out", local=True)
    assert result.status == "error" and "boom" in (result.error or "")


def _lazy():  # type: ignore[no-untyped-def]
    import sys

    tracer = str(Path(__file__).resolve().parents[1] / "sandbox" / "tracer")
    if tracer not in sys.path:
        sys.path.insert(0, tracer)
    from faultline_tracer import lazy

    return lazy


def test_callback_runs_when_the_module_is_first_imported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    import sys

    lazy = _lazy()
    (tmp_path / "fl_lazy_demo.py").write_text("def train():\n    return 'real'\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    seen: list[str] = []
    lazy.when_imported("fl_lazy_demo", lambda m: seen.append(m.train()))
    assert seen == []  # nothing imported yet
    importlib.import_module("fl_lazy_demo")
    assert seen == ["real"]
    sys.modules.pop("fl_lazy_demo", None)


def test_failing_callback_is_reported_not_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    import sys

    lazy = _lazy()
    (tmp_path / "fl_lazy_bad.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    errors: list[str] = []
    lazy.on_error(lambda name, e: errors.append(f"{name}:{e}"))

    def boom(m: object) -> None:
        raise OSError("libgomp.so.1: cannot open shared object file")

    lazy.when_imported("fl_lazy_bad", boom)
    mod = importlib.import_module("fl_lazy_bad")  # the import itself still works
    assert mod.X == 1
    assert errors and errors[-1].startswith("fl_lazy_bad:libgomp")
    sys.modules.pop("fl_lazy_bad", None)


OLD_API = """
import pandas as pd
from sklearn.cross_validation import train_test_split
from pandas.tools.plotting import scatter_matrix
df = pd.read_csv('train.csv')
X_tr, X_te, y_tr, y_te = train_test_split(df[['a', 'b']], df['y'], random_state=0)
print(len(X_tr), scatter_matrix.__name__)
"""


def test_removed_modules_old_notebooks_import_are_aliased(tmp_path: Path) -> None:
    s = _run(tmp_path, OLD_API, "old.py")
    trace = (tmp_path / "out" / "trace.jsonl").read_text(encoding="utf-8")
    assert '"split"' in trace  # the alias is the wrapped train_test_split: still traced
    assert s.status == "ok"


OLD_2016 = """
import numpy as np, pandas as pd
from sklearn.cross_validation import KFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
df = pd.read_csv('train.csv')
df['name'] = 'Braund, Mr. Owen Harris'
print(df.corr().shape, df.mean().shape)              # pandas < 2 dropped the text column
df = df.append(df.iloc[:2], ignore_index=True)        # removed in pandas 2
x = df[['a', 'b']].values.astype(np.float)            # removed in numpy 1.24
y = df['y'].values
kf = KFold(len(df), n_folds=4, shuffle=True, random_state=0)
assert len(kf) == 4
for tr, te in kf:
    LogisticRegression().fit(x[tr], y[tr]).score(x[te], y[te])
folds = list(StratifiedKFold(y, n_folds=3))
assert len(folds) == 3 and sum(len(te) for _, te in folds) == len(df)
df = df.drop('name', 1)                                # axis was positional before pandas 2
assert 'name' not in df.columns
from sklearn.preprocessing import Imputer             # removed in sklearn 0.22
from sklearn import model_selection
x[0, 0] = np.nan
x = Imputer(missing_values='NaN', strategy='median', axis=0).fit_transform(x)
assert not np.isnan(x).any()
cv = model_selection.cross_validate(LogisticRegression(), x, y, cv=3)
assert 'train_score' in cv                             # default until sklearn 0.21
"""


def test_a_2016_notebook_runs_on_todays_libraries(tmp_path: Path) -> None:
    s = _run(tmp_path, OLD_2016, "old2016.py")
    assert s.status == "ok"
    trace = (tmp_path / "out" / "trace.jsonl").read_text(encoding="utf-8")
    assert trace.count('"op": "fit"') >= 4  # every fold's fit traced


BUDGET = """
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score
df = pd.read_csv('train.csv')
x, y = df[['a', 'b']].values, df['y'].values
rf = RandomForestClassifier(n_estimators=300)
assert rf.n_estimators == 300                       # the constructor is left alone
clone(RandomForestClassifier())                     # clone used to fail on the capped default
cross_val_score(RandomForestClassifier(), x, y, cv=KFold(3, random_state=0))  # error since 0.24
rf.fit(x, y)
assert len(rf.estimators_) == 10                    # capped when it trains
gs = GridSearchCV(RandomForestClassifier(), {'max_depth': [2, 3, 4]}, cv=StratifiedKFold(3)).fit(x, y)
assert len(gs.cv_results_['params']) == 1
assert np.isnan(np.NaN) and np.float_ is np.float64  # removed in numpy 2
"""


def test_budget_caps_at_fit_and_keeps_clone_working(tmp_path: Path) -> None:
    s = _run(tmp_path, BUDGET, "budget.py")
    assert s.status == "ok"


def test_modern_calls_never_take_a_shim_path(tmp_path: Path) -> None:
    code = """
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
df = pd.DataFrame({'a': [1.0, 2.0], 'b': ['x', 'y']})
try:
    df.corr(numeric_only=False)   # explicit: the pandas 2 error must still surface
    raise SystemExit('expected an error')
except ValueError:
    pass
assert KFold(5).get_n_splits() == 5   # modern KFold(n_splits) untouched
assert KFold(5, shuffle=True, random_state=1).random_state == 1
"""
    s = _run(tmp_path, code, "modern.py")
    assert s.status == "ok"


def test_seaborn_size_is_renamed_height(tmp_path: Path) -> None:
    pytest.importorskip("seaborn")
    code = """
import pandas as pd, seaborn as sns
df = pd.read_csv('train.csv')
sns.FacetGrid(df, col='y', size=2.2, aspect=1.6)   # TypeError on seaborn >= 0.9 without the shim
sns.countplot('y', data=df)                          # x was the first positional before 0.12
sns.barplot('y', 'a', data=df)
sns.countplot(x='y', data=df)                        # modern call untouched
"""
    assert _run(tmp_path, code, "sns_old.py").status == "ok"


OLD_PANDAS = """
import pandas as pd
df = pd.read_csv('train.csv.zip')                    # Kaggle shipped zips; the sample is plain csv
df['d'] = pd.date_range('2016-01-04', periods=len(df), freq='D')
assert df.d.dt.week.iloc[0] == 1 and df.d.dt.weekofyear.iloc[7] == 2
assert df.ix[0, 'a'] == df.loc[0, 'a'] and df.a.ix[3] == df.a.iloc[3]
assert [k for k, _ in df.iteritems()][:2] == ['a', 'b']
assert df.a.order().iloc[0] == df.a.min()
display(df.head())                                   # a kernel builtin
import missingno as msno                             # chart-only package, not installed: stubbed
msno.matrix(df)
from sklearn.preprocessing import OneHotEncoder
OneHotEncoder(sparse=False).fit_transform(df[['y']])
"""


def test_old_pandas_zip_paths_and_chart_packages(tmp_path: Path) -> None:
    import importlib.util

    if importlib.util.find_spec("missingno") is not None:
        pytest.skip("missingno is installed here: the stub is not exercised")
    s = _run(tmp_path, OLD_PANDAS, "old_pandas.py")
    assert s.status == "ok"
    trace = (tmp_path / "out" / "trace.jsonl").read_text(encoding="utf-8")
    assert '"op": "stub", "module": "missingno"' in trace  # stubs are recorded, never silent
    assert '"op": "read"' in trace  # the read was traced through the fallback


def test_unknown_package_is_not_stubbed(tmp_path: Path) -> None:
    (tmp_path / "make.py").write_text(DATA, encoding="utf-8")
    run(tmp_path / "make.py", tmp_path / "out0", local=True)
    (tmp_path / "nb.py").write_text("import optuna_not_here\n", encoding="utf-8")
    result = run(tmp_path / "nb.py", tmp_path / "out", local=True)
    assert result.status == "error" and "ModuleNotFoundError" in (result.error or "")


def test_lightgbm_early_stopping_rounds_becomes_a_callback(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    code = """
import pandas as pd, lightgbm as lgb
df = pd.read_csv('train.csv')
dtr, dva = lgb.Dataset(df[['a','b']][:200], df.y[:200]), lgb.Dataset(df[['a','b']][200:], df.y[200:])
lgb.train({'objective': 'binary', 'verbose': -1}, dtr, 50, valid_sets=[dva],
          early_stopping_rounds=5, verbose_eval=0)
m = lgb.LGBMClassifier(n_estimators=20, verbose=-1)
m.fit(df[['a','b']][:200], df.y[:200], eval_set=[(df[['a','b']][200:], df.y[200:])],
      early_stopping_rounds=5, verbose=False)
"""
    assert _run(tmp_path, code, "lgb_old.py").status == "ok"


def test_numeric_string_rotation_is_accepted(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    code = """
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.xticks([0, 1], ['a', 'b'], rotation='90')
"""
    assert _run(tmp_path, code, "rot.py").status == "ok"


def test_a_missing_module_with_no_alias_still_fails() -> None:
    lazy = _lazy()  # puts the tracer on sys.path
    del lazy
    import importlib

    from faultline_tracer import compat

    compat.install()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("learntools.core")


def test_flat_input_links_one_competition_and_never_overwrites(tmp_path: Path) -> None:
    _lazy()
    from faultline_tracer.run import flat_input

    comp = tmp_path / "input" / "titanic"
    comp.mkdir(parents=True)
    (comp / "train.csv").write_text("a\n1\n", encoding="utf-8")
    (comp / "test.csv").write_text("a\n2\n", encoding="utf-8")
    (tmp_path / "input" / "test.csv").write_text("mine\n", encoding="utf-8")
    try:
        linked = flat_input(tmp_path / "input")
    except NotImplementedError:
        pytest.skip("symlinks unavailable")
    if not linked:
        pytest.skip("this OS user may not create symlinks (Windows without developer mode)")
    assert linked == ["train.csv"]
    assert (tmp_path / "input" / "train.csv").read_text(encoding="utf-8") == "a\n1\n"
    assert (tmp_path / "input" / "test.csv").read_text(encoding="utf-8") == "mine\n"


def test_flat_input_does_nothing_with_two_competitions(tmp_path: Path) -> None:
    _lazy()
    from faultline_tracer.run import flat_input

    for c in ("a", "b"):
        (tmp_path / c).mkdir()
        (tmp_path / c / "train.csv").write_text("x\n", encoding="utf-8")
    assert flat_input(tmp_path) == []


def test_failure_causes_separate_environment_from_notebook_bugs() -> None:
    from faultline.sandbox.runner import failure_cause

    assert failure_cause("ok", None) is None
    assert failure_cause("error", "ModuleNotFoundError: No module named 'learntools'") == "missing-package"
    assert failure_cause("error", "FileNotFoundError: [Errno 2] ... '/kaggle/input/x.csv'") == "missing-file"
    assert (
        failure_cause("error", "TypeError: __init__() got an unexpected keyword argument 'n_folds'")
        == "api-changed"
    )
    assert failure_cause("error", "ValueError: could not convert string to float") == "notebook-error"
    assert failure_cause("docker-error", "OSError") == "docker-error"


LGB = """
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
df = pd.read_csv('train.csv')
X_tr, X_te, y_tr, y_te = train_test_split(df[['a', 'b']], df['y'], random_state=0)
booster = lgb.train({'objective': 'binary', 'verbose': -1}, lgb.Dataset(X_tr, y_tr), num_boost_round=5)
print(booster.predict(X_te)[:3])
"""


def test_boosters_imported_by_the_notebook_are_still_traced(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    s = _run(tmp_path, LGB, "lgb_nb.py")
    assert s.status == "ok"
    trace = (tmp_path / "out" / "trace.jsonl").read_text(encoding="utf-8")
    assert '"lgb.train"' in trace  # wrapped although the tracer never imported lightgbm itself
    assert "tracer_error" not in trace
    assert not any(f.type == "data.leakage.test_in_training" for f in s.findings)

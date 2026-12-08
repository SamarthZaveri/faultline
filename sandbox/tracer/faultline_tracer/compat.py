"""Old Kaggle notebooks on today's libraries: restore what was removed, the way it behaved then.

A 2016-2019 notebook stops on its first removed API, usually before any data flows, so the tracer
sees nothing. Each shim reproduces the old library's behavior for code written against it, and
only where the modern call fails or no longer exists; modern code never takes a shim path.

- modules: sklearn.cross_validation / grid_search / learning_curve, pandas.tools.plotting
- sklearn.cross_validation's iterables: KFold(n, n_folds), StratifiedKFold(y, n_folds),
  ShuffleSplit(n, n_iter), StratifiedShuffleSplit(y, n_iter)
- pandas 2: DataFrame.append / Series.append (removed); corr, cov, mean, ... that dropped text
  columns silently before (numeric_only default changed): retried with numeric_only=True on failure
- seaborn: size= renamed height=; factorplot renamed catplot
- numpy 1.24: np.int, np.float, np.bool, np.object, np.str (aliases of the builtins) removed
"""

from __future__ import annotations

import functools
import importlib
import importlib.abc
import importlib.machinery
import sys
import types
from collections.abc import Iterator, Sequence
from typing import Any, Self

ALIASES = {
    "sklearn.cross_validation": "sklearn.model_selection",
    "sklearn.grid_search": "sklearn.model_selection",
    "sklearn.learning_curve": "sklearn.model_selection",
    "pandas.tools.plotting": "pandas.plotting",
}
PACKAGES = {"pandas.tools": {"plotting": "pandas.plotting"}}  # old parent packages, rebuilt


# ---------------------------------------------------------------- sklearn.cross_validation


class _OldSplits:
    """The pre-0.18 splitters: built with the data size (or labels), iterated directly."""

    def __init__(self, splitter: Any, n: int, y: Any = None) -> None:
        self._splitter, self._n, self._y = splitter, n, y

    def __iter__(self) -> Iterator[Any]:
        import numpy as np

        return iter(self._splitter.split(np.zeros((self._n, 1)), self._y))

    def __len__(self) -> int:
        return int(self._splitter.get_n_splits())


def _old_cv() -> dict[str, Any]:
    from sklearn import model_selection as ms

    def kfold(n: int, n_folds: int = 3, shuffle: bool = False, random_state: Any = None) -> _OldSplits:
        rs = random_state if shuffle else None
        return _OldSplits(ms.KFold(n_splits=n_folds, shuffle=shuffle, random_state=rs), n)

    def stratified_kfold(
        y: Any, n_folds: int = 3, shuffle: bool = False, random_state: Any = None
    ) -> _OldSplits:
        rs = random_state if shuffle else None
        return _OldSplits(ms.StratifiedKFold(n_splits=n_folds, shuffle=shuffle, random_state=rs), len(y), y)

    def shuffle_split(
        n: int, n_iter: int = 10, test_size: Any = 0.1, train_size: Any = None, random_state: Any = None
    ) -> _OldSplits:
        return _OldSplits(
            ms.ShuffleSplit(
                n_splits=n_iter, test_size=test_size, train_size=train_size, random_state=random_state
            ),
            n,
        )

    def stratified_shuffle_split(
        y: Any, n_iter: int = 10, test_size: Any = 0.1, train_size: Any = None, random_state: Any = None
    ) -> _OldSplits:
        s = ms.StratifiedShuffleSplit(
            n_splits=n_iter, test_size=test_size, train_size=train_size, random_state=random_state
        )
        return _OldSplits(s, len(y), y)

    return {
        "KFold": kfold,
        "StratifiedKFold": stratified_kfold,
        "ShuffleSplit": shuffle_split,
        "StratifiedShuffleSplit": stratified_shuffle_split,
    }


OVERRIDES = {"sklearn.cross_validation": _old_cv}


class _Loader(importlib.abc.Loader):
    def __init__(self, name: str) -> None:
        self.name = name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        mod = types.ModuleType(self.name)
        if self.name in ALIASES:  # a copy of the namespace: importlib rewrites the module's __spec__
            real = importlib.import_module(ALIASES[self.name])
            mod.__dict__.update({k: v for k, v in vars(real).items() if not k.startswith("__")})
            if self.name in OVERRIDES:
                mod.__dict__.update(OVERRIDES[self.name]())
            return mod
        mod.__path__ = []  # a package, so `pandas.tools.plotting` can be found under it
        for attr, target in PACKAGES[self.name].items():
            setattr(mod, attr, importlib.import_module(target))
        return mod

    def exec_module(self, module: types.ModuleType) -> None:
        return None


# Packages that only draw or report: when not installed, a no-op stand-in lets the notebook keep
# running, since they never change the data the tracer follows. Each use is recorded in the trace.
VIEW_ONLY = frozenset({
    "missingno", "plotly", "chart_studio", "cufflinks", "folium", "pandas_profiling",
    "ydata_profiling", "sweetviz", "wordcloud", "bokeh", "pyLDAvis", "squarify", "pydotplus",
    "graphviz", "IPython",
})  # fmt: skip


class _Stub:
    """Absorbs any use: calls, attributes, indexing, iteration, context managers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __call__(self, *args: Any, **kwargs: Any) -> _Stub:
        return _Stub()

    def __getattr__(self, name: str) -> _Stub:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Stub()

    def __getitem__(self, key: Any) -> _Stub:
        return _Stub()

    def __setitem__(self, key: Any, value: Any) -> None:
        pass

    def __iter__(self) -> Iterator[Any]:
        return iter(())

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def __bool__(self) -> bool:
        return False


class _StubModule(types.ModuleType):
    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Stub


class _StubLoader(importlib.abc.Loader):
    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        mod = _StubModule(spec.name)
        mod.__path__ = []
        try:
            from faultline_tracer.hooks import _emit

            _emit({"op": "stub", "module": spec.name})
        except Exception:  # noqa: BLE001, S110  recording the stub is best effort
            pass
        return mod

    def exec_module(self, module: types.ModuleType) -> None:
        return None


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: Any = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname in ALIASES or fullname in PACKAGES:
            return importlib.machinery.ModuleSpec(
                fullname, _Loader(fullname), is_package=fullname in PACKAGES
            )
        top = fullname.split(".")[0]
        parent = sys.modules.get(top)
        if top in VIEW_ONLY and (parent is None or isinstance(parent, _StubModule)):
            # reached only when the real package is missing: finders before this one failed
            return importlib.machinery.ModuleSpec(fullname, _StubLoader(), is_package=True)
        return None


# ---------------------------------------------------------------- pandas, seaborn, numpy

NUMERIC_ONLY = ("corr", "cov", "mean", "median", "std", "var", "sem", "skew", "kurt", "quantile")


def _retry_numeric_only(original: Any) -> Any:
    @functools.wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return original(self, *args, **kwargs)
        except (TypeError, ValueError):
            if "numeric_only" in kwargs:
                raise
            return original(self, *args, numeric_only=True, **kwargs)  # pandas < 2 dropped text

    wrapped._faultline_compat = True  # type: ignore[attr-defined]
    return wrapped


def _patch_pandas(pd: Any) -> None:
    from pandas.core.groupby import DataFrameGroupBy

    for cls in (pd.DataFrame, DataFrameGroupBy):
        for name in NUMERIC_ONLY:
            fn = getattr(cls, name, None)
            if fn is not None and not getattr(fn, "_faultline_compat", False):
                setattr(cls, name, _retry_numeric_only(fn))

    class _Ix:
        """.ix (removed in pandas 1.0): labels first, positions when the labels don't apply."""

        def __init__(self, obj: Any) -> None:
            self.obj = obj

        def __getitem__(self, key: Any) -> Any:
            try:
                return self.obj.loc[key]
            except (KeyError, TypeError):
                return self.obj.iloc[key]

        def __setitem__(self, key: Any, value: Any) -> None:
            try:
                self.obj.loc[key] = value
            except (KeyError, TypeError):
                self.obj.iloc[key] = value

    for cls in (pd.DataFrame, pd.Series):
        if not hasattr(cls, "ix"):
            cls.ix = property(lambda self: _Ix(self))
        if not hasattr(cls, "iteritems"):
            cls.iteritems = cls.items
    if not hasattr(pd.Series, "order"):
        pd.Series.order = pd.Series.sort_values
    from pandas.core.indexes.accessors import DatetimeProperties

    for name in ("week", "weekofyear"):
        if not hasattr(DatetimeProperties, name):
            setattr(DatetimeProperties, name, property(lambda self: self.isocalendar().week.astype("int64")))
        if not hasattr(pd.DatetimeIndex, name):
            setattr(
                pd.DatetimeIndex,
                name,
                property(lambda self: pd.Index(self.isocalendar().week.astype("int64").to_numpy())),
            )
    drop = pd.DataFrame.drop
    if not getattr(drop, "_faultline_compat", False):

        @functools.wraps(drop)
        def drop_positional_axis(self: Any, *args: Any, **kwargs: Any) -> Any:
            if len(args) >= 2 and "axis" not in kwargs:  # df.drop('col', 1): axis was positional
                kwargs["axis"] = args[1]
                args = args[:1] + args[2:]
            return drop(self, *args, **kwargs)

        drop_positional_axis._faultline_compat = True  # type: ignore[attr-defined]
        pd.DataFrame.drop = drop_positional_axis
    if not hasattr(pd.DataFrame, "append"):

        def append(self: Any, other: Any, ignore_index: bool = False, sort: bool = False) -> Any:
            if isinstance(other, dict):
                other = pd.DataFrame([other])
            elif isinstance(other, pd.Series) and isinstance(self, pd.DataFrame):
                other = other.to_frame().T
            items = other if isinstance(other, list) else [other]
            return pd.concat([self, *items], ignore_index=ignore_index, sort=sort)

        pd.DataFrame.append = append
        pd.Series.append = append


SEABORN_SIZE = ("FacetGrid", "PairGrid", "JointGrid", "lmplot", "catplot", "pairplot", "jointplot")
SEABORN_XY = (
    "countplot", "barplot", "boxplot", "violinplot", "stripplot", "swarmplot", "pointplot",
    "boxenplot", "catplot", "lmplot", "regplot", "residplot", "jointplot", "scatterplot", "lineplot",
)  # fmt: skip


def _patch_seaborn(sns: Any) -> None:
    def rename_size(original: Any) -> Any:
        @functools.wraps(original)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if "size" in kwargs and "height" not in kwargs:
                kwargs["height"] = kwargs.pop("size")
            return original(*args, **kwargs)

        return wrapped

    def positional_xy(original: Any) -> Any:
        """seaborn < 0.12: countplot('Sex', data=df) meant x='Sex'. Now the first positional is
        data, so the call fails with 'got multiple values for argument data'."""

        @functools.wraps(original)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            named = "data" in kwargs and all(isinstance(a, str) or a is None for a in args[:3])
            if args and (named or len(args) >= 2):  # barplot(x_values, y_values): two positionals
                for key, value in zip(("x", "y", "hue"), args[:3], strict=False):
                    kwargs.setdefault(key, value)
                args = args[3:]
            return original(*args, **kwargs)

        return wrapped

    for name in SEABORN_SIZE:
        obj = getattr(sns, name, None)
        if obj is None:
            continue
        if isinstance(obj, type):
            obj.__init__ = rename_size(obj.__init__)
        else:
            setattr(sns, name, rename_size(obj))
    for name in SEABORN_XY:
        fn = getattr(sns, name, None)
        if fn is not None and not isinstance(fn, type):
            setattr(sns, name, positional_xy(fn))
    if not hasattr(sns, "factorplot") and hasattr(sns, "catplot"):
        sns.factorplot = sns.catplot


NUMPY_ALIASES = {"int": int, "float": float, "bool": bool, "object": object, "str": str, "long": int}


def _patch_numpy(np: Any) -> None:
    removed_in_2 = {
        "NaN": np.nan, "NAN": np.nan, "Inf": np.inf, "Infinity": np.inf, "PINF": np.inf,
        "NINF": -np.inf, "float_": np.float64, "complex_": np.complex128,
    }  # fmt: skip
    for name, value in {**NUMPY_ALIASES, **removed_in_2}.items():
        if name not in np.__dict__:
            setattr(np, name, value)


def _patch_preprocessing(pre: Any) -> None:
    """sklearn.preprocessing.Imputer (removed in 0.22) -> SimpleImputer; 'NaN' meant np.nan."""
    if hasattr(pre, "Imputer"):
        return
    import numpy as np
    from sklearn.impute import SimpleImputer

    class Imputer(SimpleImputer):  # type: ignore[misc]
        def __init__(
            self,
            missing_values: Any = np.nan,
            strategy: str = "mean",
            axis: int = 0,
            verbose: int = 0,
            copy: bool = True,
        ) -> None:
            self.axis, self.verbose = axis, verbose
            nan = isinstance(missing_values, str) and missing_values.lower() == "nan"
            super().__init__(missing_values=np.nan if nan else missing_values, strategy=strategy, copy=copy)

    pre.Imputer = Imputer


def _patch_model_selection(ms: Any) -> None:
    """cross_validate returned train scores by default until 0.21; old code reads 'train_score'."""
    cv = ms.cross_validate
    if getattr(cv, "_faultline_compat", False):
        return

    @functools.wraps(cv)
    def cross_validate(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("return_train_score", True)
        return cv(*args, **kwargs)

    cross_validate._faultline_compat = True  # type: ignore[attr-defined]
    ms.cross_validate = cross_validate
    for name in ("KFold", "StratifiedKFold"):  # random_state without shuffle: ignored < 0.24, error now
        cls = getattr(ms, name)
        init = cls.__init__

        def make(init: Any) -> Any:
            @functools.wraps(init)
            def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
                shuffle = args[1] if len(args) > 1 else kwargs.get("shuffle", False)
                if not shuffle and len(args) < 3:
                    kwargs.pop("random_state", None)
                init(self, *args, **kwargs)

            return __init__

        cls.__init__ = make(init)


def _patch_matplotlib_text(text: Any) -> None:
    """Old matplotlib accepted numeric strings for rotation (rotation='90')."""
    original = text.Text.set_rotation

    @functools.wraps(original)
    def set_rotation(self: Any, s: Any) -> Any:
        if isinstance(s, str):
            try:
                s = float(s)
            except ValueError:
                pass
        return original(self, s)

    text.Text.set_rotation = set_rotation


def _patch_matplotlib_style(style: Any) -> None:
    """matplotlib 3.6 renamed the bundled seaborn styles: 'seaborn' -> 'seaborn-v0_8'."""
    original = style.use

    @functools.wraps(original)
    def use(name: Any) -> Any:
        if isinstance(name, str) and name.startswith("seaborn") and "v0_8" not in name:
            name = name.replace("seaborn", "seaborn-v0_8", 1)
        return original(name)

    style.use = use


def _patch_onehot(pre: Any) -> None:
    """OneHotEncoder(sparse=...) was renamed sparse_output in sklearn 1.2 and removed in 1.4."""
    cls = pre.OneHotEncoder
    original = cls.__init__
    if getattr(original, "_faultline_compat", False):
        return

    @functools.wraps(original)
    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        if "sparse" in kwargs and "sparse_output" not in kwargs:
            kwargs["sparse_output"] = kwargs.pop("sparse")
        original(self, *args, **kwargs)

    init._faultline_compat = True  # type: ignore[attr-defined]
    cls.__init__ = init


def _patch_imblearn(base: Any) -> None:
    """fit_sample was renamed fit_resample in imbalanced-learn 0.4 and removed in 0.8."""
    for name in ("BaseSampler", "SamplerMixin"):
        cls = getattr(base, name, None)
        if cls is not None and not hasattr(cls, "fit_sample") and hasattr(cls, "fit_resample"):
            cls.fit_sample = cls.fit_resample


def _patch_lightgbm(lgb: Any) -> None:
    """lightgbm 4 removed early_stopping_rounds / verbose_eval from train, cv and fit: callbacks."""

    def to_callbacks(kwargs: dict[str, Any]) -> dict[str, Any]:
        callbacks = list(kwargs.pop("callbacks", None) or [])
        if (n := kwargs.pop("early_stopping_rounds", None)) is not None:
            callbacks.append(lgb.early_stopping(n, verbose=False))
        verbose = kwargs.pop("verbose_eval", None)
        if verbose is None and "verbose" in kwargs and not isinstance(kwargs.get("verbose"), dict):
            verbose = kwargs.pop("verbose")
        if isinstance(verbose, int) and not isinstance(verbose, bool) and verbose > 0:
            callbacks.append(lgb.log_evaluation(verbose))
        if callbacks:
            kwargs["callbacks"] = callbacks
        return kwargs

    for name in ("train", "cv"):
        fn = getattr(lgb, name, None)
        if fn is None or getattr(fn, "_faultline_compat", False):
            continue

        def make(orig: Any) -> Any:
            @functools.wraps(orig)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                return orig(*args, **to_callbacks(kwargs))

            wrapped._faultline_compat = True  # type: ignore[attr-defined]
            return wrapped

        setattr(lgb, name, make(fn))
    for cls in _estimators(lgb, "LGBM"):

        def make_fit(fit: Any) -> Any:
            @functools.wraps(fit)
            def model_fit(self: Any, *args: Any, **kwargs: Any) -> Any:
                return fit(self, *args, **to_callbacks(kwargs))

            model_fit._faultline_compat = True  # type: ignore[attr-defined]
            return model_fit

        cls.fit = make_fit(cls.__dict__["fit"])


def _estimators(mod: Any, prefix: str) -> list[Any]:
    """Classes of a booster module that define their own fit (each subclass overrides it)."""
    out = []
    for name in dir(mod):
        cls = getattr(mod, name)
        if (
            isinstance(cls, type)
            and name.startswith(prefix)
            and "fit" in cls.__dict__
            and not getattr(cls.__dict__["fit"], "_faultline_compat", False)
        ):
            out.append(cls)
    return out


def _patch_xgboost(xgb: Any) -> None:
    """xgboost 2 moved early_stopping_rounds (and eval_metric) from fit() to the constructor."""
    for cls in _estimators(xgb, "XGB"):

        def make_fit(fit: Any) -> Any:
            @functools.wraps(fit)
            def model_fit(self: Any, *args: Any, **kwargs: Any) -> Any:
                moved = {k: kwargs.pop(k) for k in ("early_stopping_rounds", "eval_metric") if k in kwargs}
                if moved:
                    self.set_params(**moved)
                return fit(self, *args, **kwargs)

            model_fit._faultline_compat = True  # type: ignore[attr-defined]
            return model_fit

        cls.fit = make_fit(cls.__dict__["fit"])


def install() -> None:
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.append(_Finder())  # last: a real module of that name always wins
    from faultline_tracer.lazy import when_imported

    when_imported("numpy", _patch_numpy)
    when_imported("pandas", _patch_pandas)
    when_imported("seaborn", _patch_seaborn)
    when_imported("sklearn.preprocessing", _patch_preprocessing)
    when_imported("sklearn.model_selection", _patch_model_selection)
    when_imported("matplotlib.text", _patch_matplotlib_text)
    when_imported("matplotlib.style", _patch_matplotlib_style)
    when_imported("sklearn.preprocessing", _patch_onehot)
    when_imported("imblearn.base", _patch_imblearn)
    when_imported("lightgbm", _patch_lightgbm)
    when_imported("xgboost", _patch_xgboost)

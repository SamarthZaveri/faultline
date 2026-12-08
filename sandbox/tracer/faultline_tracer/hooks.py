"""Import hooks: tag rows at every read, split, fit, transform and predict.

Rows are identified by a content hash (blake2b of the row's values, 8 bytes), so the trace can say
"rows seen by fit at line 40 were later predicted at line 55" without storing any value. Every
event records the user code location: the innermost frame whose file is the traced notebook/script
(`FAULTLINE_USER_FILE`), so library internals never count as the site.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import sys
import time
from typing import Any

_OUT: int | None = None  # an O_APPEND file descriptor
_USER_FILE = os.environ.get("FAULTLINE_USER_FILE", "")
_MAX_HASHES = 50_000


def _emit(event: dict[str, Any]) -> None:
    """One os.write per event on an O_APPEND descriptor: worker processes (joblib, multiprocessing)
    load the tracer too and append to the same file, and a buffered writer flushed large events
    in 8 KB pieces that interleaved with theirs."""
    if _OUT is None:
        return
    event["t"] = round(time.time(), 3)
    event["pid"] = os.getpid()
    data = (json.dumps(event, default=str) + "\n").encode("utf-8")
    while data:
        written = os.write(_OUT, data)
        data = data[written:]


def _site() -> tuple[str, int]:
    f = sys._getframe(2)
    best: tuple[str, int] = ("", 0)
    while f is not None:
        name = f.f_code.co_filename
        if name.startswith(("<cell", "<ipython")) or _USER_FILE and name.endswith(_USER_FILE):
            return name, f.f_lineno
        if "site-packages" not in name and not name.startswith("<frozen") and not best[0]:
            best = (name, f.f_lineno)
        f = f.f_back
    return best


def _row_hashes(obj: Any) -> list[int]:
    try:
        import numpy as np
        import pandas as pd

        if isinstance(obj, pd.DataFrame):
            arr = obj.head(_MAX_HASHES).to_numpy()
        elif isinstance(obj, pd.Series):
            arr = obj.head(_MAX_HASHES).to_numpy().reshape(-1, 1)
        elif isinstance(obj, np.ndarray) and obj.ndim >= 1:
            arr = obj[:_MAX_HASHES].reshape(len(obj[:_MAX_HASHES]), -1)
        elif hasattr(obj, "toarray"):
            arr = obj[:_MAX_HASHES].toarray()
        else:
            return []
        out = []
        for row in arr:
            h = hashlib.blake2b(np.asarray(row).astype(str).tobytes(), digest_size=8).digest()
            out.append(int.from_bytes(h, "big"))
        return out
    except Exception:  # noqa: BLE001
        return []


def _shape(obj: Any) -> list[int] | None:
    shape = getattr(obj, "shape", None)
    if shape is None and hasattr(obj, "__len__"):
        try:
            return [len(obj)]
        except TypeError:
            return None
    return list(shape) if shape is not None else None


def _event(op: str, kind: str, data: Any, extra: dict[str, Any] | None = None) -> None:
    file, line = _site()
    _emit(
        {
            "op": op,
            "kind": kind,
            "file": file,
            "line": line,
            "shape": _shape(data),
            "rows": _row_hashes(data),
            **(extra or {}),
        }
    )


def _wrap_method(cls: Any, name: str, op: str, arg_index: int = 0) -> None:
    original = getattr(cls, name, None)
    if original is None or getattr(original, "_faultline_wrapped", False):
        return

    @functools.wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        data = args[arg_index] if len(args) > arg_index else kwargs.get("X")
        result = original(self, *args, **kwargs)
        extra: dict[str, Any] = {"method": name}
        if name in ("transform", "fit_transform", "predict", "predict_proba", "decision_function"):
            out_rows = _row_hashes(result)  # row i of the output is row i of the input: lineage
            if out_rows and len(out_rows) == len(_row_hashes(data)):
                extra["out_rows"] = out_rows
        _event(op, type(self).__name__, data, extra)
        return result

    wrapped._faultline_wrapped = True  # type: ignore[attr-defined]
    setattr(cls, name, wrapped)


COMPRESSED = (".zip", ".gz", ".bz2", ".xz", ".7z")


def uncompressed_fallback(path: Any) -> Any:
    """Kaggle once shipped train.csv.zip; the sandbox sample holds train.csv with the same rows.
    pandas reads either transparently, so a missing compressed path falls back to the plain file."""
    p = os.fspath(path)
    if os.path.exists(p) or not p.lower().endswith(COMPRESSED):
        return path
    plain = p[: p.rfind(".")]
    return plain if os.path.exists(plain) else path


def _wrap_readers() -> None:
    import pandas as pd

    for name in ("read_csv", "read_parquet", "read_feather", "read_pickle", "read_json", "read_excel"):
        original = getattr(pd, name, None)
        if original is None:
            continue

        def make(orig: Any, nm: str) -> Any:
            @functools.wraps(orig)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                if args and isinstance(args[0], (str, os.PathLike)):
                    plain = uncompressed_fallback(args[0])
                    if plain is not args[0]:
                        kwargs.pop("compression", None)  # compression='zip' would fail on the plain file
                    args = (plain, *args[1:])
                df = orig(*args, **kwargs)
                path = args[0] if args else kwargs.get("filepath_or_buffer", kwargs.get("path", ""))
                if hasattr(df, "shape"):
                    _event("read", nm, df, {"path": str(path)})
                return df

            return wrapped

        setattr(pd, name, make(original, name))


def _wrap_split() -> None:
    from sklearn import model_selection as ms

    original = ms.train_test_split

    @functools.wraps(original)
    def wrapped(*arrays: Any, **kwargs: Any) -> Any:
        out = original(*arrays, **kwargs)
        for i in range(0, len(out), 2):
            _event("split", "train_test_split", out[i], {"side": "train", "pair": i // 2})
            _event("split", "train_test_split", out[i + 1], {"side": "test", "pair": i // 2})
        return out

    ms.train_test_split = wrapped
    for mod in ("sklearn.model_selection._split", "sklearn.model_selection"):
        m = sys.modules.get(mod)
        if m is not None:
            m.train_test_split = wrapped  # type: ignore[attr-defined]


TRACED_METHODS = (
    "fit",
    "predict",
    "predict_proba",
    "decision_function",
    "score",
    "transform",
    "fit_transform",
    "fit_predict",
)
SKLEARN_MODULES = (
    "sklearn.linear_model", "sklearn.ensemble", "sklearn.svm", "sklearn.neighbors", "sklearn.tree",
    "sklearn.naive_bayes", "sklearn.preprocessing", "sklearn.decomposition", "sklearn.feature_selection",
    "sklearn.pipeline", "sklearn.impute", "sklearn.cluster", "sklearn.model_selection",
    "sklearn.feature_extraction.text", "sklearn.neural_network", "sklearn.discriminant_analysis",
    "sklearn.kernel_ridge", "sklearn.gaussian_process", "sklearn.compose", "sklearn.calibration",
)  # fmt: skip


def _wrap_class(cls: Any) -> None:
    """Wrap the traced methods this class defines itself (inherited ones are wrapped on the parent)."""
    for name in TRACED_METHODS:
        if name in cls.__dict__:
            _wrap_method(cls, name, name)


def _all_subclasses(cls: Any) -> set[Any]:
    out, stack = set(), [cls]
    while stack:
        c = stack.pop()
        for sub in c.__subclasses__():
            if sub not in out:
                out.add(sub)
                stack.append(sub)
    return out


def _wrap_sklearn() -> None:
    """Every estimator class, now and later: sklearn defines fit/predict on concrete classes, so the
    base class has nothing to wrap. Classes created after install (xgboost/lightgbm sklearn
    wrappers, user subclasses) are wrapped through __init_subclass__."""
    import importlib

    from sklearn import base

    for mod in SKLEARN_MODULES:
        with contextlib.suppress(Exception):
            importlib.import_module(mod)
    roots = [
        getattr(base, n)
        for n in ("BaseEstimator", "TransformerMixin", "ClassifierMixin", "RegressorMixin", "ClusterMixin")
        if hasattr(base, n)
    ]
    seen: set[Any] = set()
    for root in roots:
        for cls in [root, *_all_subclasses(root)]:
            if cls not in seen:
                seen.add(cls)
                _wrap_class(cls)
    original = base.BaseEstimator.__dict__.get("__init_subclass__")

    def init_subclass(cls: Any, **kwargs: Any) -> None:
        if original is not None:
            original.__func__(cls, **kwargs)
        else:
            super(base.BaseEstimator, cls).__init_subclass__(**kwargs)
        _wrap_class(cls)

    base.BaseEstimator.__init_subclass__ = classmethod(init_subclass)  # type: ignore[method-assign]


def _wrap_boosters() -> None:
    """xgb.train / lgb.train, wrapped when the notebook imports the library (never imported here:
    that costs seconds per run and a broken install would kill notebooks that don't use it)."""
    from faultline_tracer.lazy import when_imported

    def wrap_train(kind: str) -> Any:
        def apply(mod: Any) -> None:
            orig = mod.train

            @functools.wraps(orig)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                data = args[1] if len(args) > 1 else kwargs.get("dtrain", kwargs.get("train_set"))
                _event("fit", kind, getattr(data, "data", data), {"method": "train"})
                return orig(*args, **kwargs)

            mod.train = wrapped

        return apply

    when_imported("xgboost", wrap_train("xgb.train"))
    when_imported("lightgbm", wrap_train("lgb.train"))


def _tracer_error(where: str, e: BaseException) -> None:
    _emit({"op": "tracer_error", "where": where, "error": f"{type(e).__name__}: {e}"[:300]})


def install(path: str) -> None:
    global _OUT
    _OUT = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    from faultline_tracer.lazy import on_error

    on_error(_tracer_error)
    for step in (_wrap_readers, _wrap_split, _wrap_sklearn, _wrap_boosters):
        try:
            step()
        except Exception as e:  # noqa: BLE001  a hook that fails must not stop the notebook
            _tracer_error(step.__name__, e)
    _emit({"op": "start", "user_file": _USER_FILE})

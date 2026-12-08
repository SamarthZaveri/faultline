"""Cheap training: cap boosting rounds, trees, epochs and search candidates.

Model quality is irrelevant in the sandbox; the data flow is what we trace. Calls are unchanged,
only the numbers are smaller, so every fit/predict still runs on the real code path.
"""

from __future__ import annotations

import functools
from typing import Any

MAX_TREES = 10
MAX_EPOCHS = 1
MAX_CANDIDATES = 1


def _cap_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    out = dict(kwargs)
    for k in ("n_estimators", "num_boost_round", "num_iterations", "iterations", "max_iter"):
        if k in out and isinstance(out[k], int) and out[k] > MAX_TREES:
            out[k] = MAX_TREES
    for k in ("epochs", "nb_epoch", "n_epochs"):
        if k in out and isinstance(out[k], int) and out[k] > MAX_EPOCHS:
            out[k] = MAX_EPOCHS
    if "n_iter" in out and isinstance(out["n_iter"], int):
        out["n_iter"] = min(out["n_iter"], MAX_CANDIDATES)
    return out


def _cap_params(est: Any) -> None:
    """Lower the estimator's own attributes just before it trains. The constructor is never
    touched: sklearn's clone() rebuilds an estimator from get_params() and fails if __init__
    changes a value (n_estimators=100 coming back as 10)."""
    for k, v in vars(est).items():
        capped = _cap_kwargs({k: v}).get(k, v)
        if capped is not v:
            setattr(est, k, capped)
    init_params = getattr(est, "_init_params", None)  # catboost keeps its params here
    if isinstance(init_params, dict):
        init_params.update(_cap_kwargs(init_params))
    grid = getattr(est, "param_grid", None)
    if isinstance(grid, dict):
        est.param_grid = {k: (v[:1] if isinstance(v, (list, tuple)) else v) for k, v in grid.items()}
    elif isinstance(grid, list):
        est.param_grid = grid[:1]


def _wrap_fit(cls: Any) -> None:
    original = cls.__dict__.get("fit") or getattr(cls, "fit", None)
    if original is None or getattr(original, "_faultline_budget", False):
        return

    @functools.wraps(original)
    def fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        _cap_params(self)
        return original(self, *args, **kwargs)

    fit._faultline_budget = True  # type: ignore[attr-defined]
    cls.fit = fit


def install() -> None:
    try:
        from sklearn.ensemble import (
            ExtraTreesClassifier,
            ExtraTreesRegressor,
            GradientBoostingClassifier,
            GradientBoostingRegressor,
            RandomForestClassifier,
            RandomForestRegressor,
        )
        from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

        for cls in (
            RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor,
            GradientBoostingClassifier, GradientBoostingRegressor, RandomizedSearchCV, GridSearchCV,
        ):  # fmt: skip
            _wrap_fit(cls)
    except ImportError:
        pass
    from faultline_tracer.lazy import when_imported

    for mod_name in ("xgboost", "lightgbm", "catboost"):  # capped when the notebook imports them
        when_imported(mod_name, _cap_booster_module)


def _cap_booster_module(mod: Any) -> None:
    for name in dir(mod):
        obj = getattr(mod, name)
        if isinstance(obj, type) and (name.endswith(("Classifier", "Regressor", "Ranker"))):
            _wrap_fit(obj)
    if hasattr(mod, "train"):
        orig = mod.train

        @functools.wraps(orig)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            args = list(args)
            if len(args) > 2 and isinstance(args[2], int):
                args[2] = min(args[2], MAX_TREES)
            return orig(*args, **_cap_kwargs(kwargs))

        mod.train = wrapped

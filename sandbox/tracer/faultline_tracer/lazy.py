"""Run a callback when a module is first imported (or now, if it already is).

The tracer wraps xgboost / lightgbm / catboost, but importing them eagerly costs seconds per run
and can fail outright (lightgbm without libgomp raises OSError), which killed notebooks that
never used them. Callbacks run right after the module's own code, and a failing callback is
reported, never raised.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

_PENDING: dict[str, list[Callable[[ModuleType], None]]] = {}
_ON_ERROR: list[Callable[[str, BaseException], None]] = []


def _run(name: str, module: ModuleType) -> None:
    for cb in _PENDING.pop(name, []):
        try:
            cb(module)
        except Exception as e:  # noqa: BLE001  the notebook must keep running
            for report in _ON_ERROR:
                report(name, e)


class _AfterImport(importlib.abc.MetaPathFinder):
    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname not in _PENDING:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
                continue
            loader: Any = spec.loader
            original = loader.exec_module

            def exec_module(module: ModuleType, _orig: Any = original) -> None:
                _orig(module)
                _run(fullname, module)

            loader.exec_module = exec_module
            return spec
        return None


_FINDER = _AfterImport()


def when_imported(name: str, callback: Callable[[ModuleType], None]) -> None:
    if name in sys.modules:
        _PENDING.setdefault(name, []).append(callback)
        _run(name, sys.modules[name])
        return
    _PENDING.setdefault(name, []).append(callback)
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)


def on_error(report: Callable[[str, BaseException], None]) -> None:
    _ON_ERROR.append(report)

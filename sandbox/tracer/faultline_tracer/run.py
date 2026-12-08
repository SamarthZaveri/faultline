"""Run one notebook or script inside the sandbox with the tracer and the training budget.

    python -m faultline_tracer.run <file> --trace /out/trace.jsonl [--timeout 600]

Notebooks are executed cell by cell in-process (so every cell shares one namespace, like the
kernel does) with the code concatenated the way faultline numbers lines: a `<cell:N>` filename per
cell lets the tracer report the cell and line. Shell lines (`!pip ...`) are skipped: the sandbox
has no network and its environment is fixed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def cells(path: Path) -> list[tuple[int, str]]:
    if path.suffix != ".ipynb":
        return [(1, path.read_text(encoding="utf-8"))]
    nb = json.loads(path.read_text(encoding="utf-8"))
    out, line = [], 1
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        kept = []
        for raw in src.splitlines():
            s = raw.strip()
            if s.startswith(("!", "%", "get_ipython")):
                kept.append("")  # keep line numbers aligned with faultline's notebook_to_code
            else:
                kept.append(raw)
        code = "\n".join(kept)
        out.append((line, code))
        line += len(kept) + 1
    return out


def flat_input(input_root: Path) -> list[str]:
    """Kaggle once mounted a competition's files straight under ../input/ (`../input/train.csv`);
    now they sit under ../input/<competition>/. With one competition mounted, link its files one
    level up so both spellings resolve. Existing names are never replaced."""
    comps = [d for d in input_root.iterdir() if d.is_dir()] if input_root.is_dir() else []
    if len(comps) != 1:
        return []
    linked = []
    for f in comps[0].iterdir():
        dest = input_root / f.name
        if not dest.exists():
            try:
                dest.symlink_to(f)
                linked.append(f.name)
            except OSError:
                return linked
    return linked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--trace", required=True)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--no-budget", action="store_true")
    ap.add_argument("--workdir", help="cwd for the notebook (default: its own directory)")
    ap.add_argument("--input", help="the Kaggle-style input root holding <competition>/")
    args = ap.parse_args()
    path = Path(args.file)
    os.environ["FAULTLINE_TRACE"] = args.trace
    os.environ["FAULTLINE_USER_FILE"] = path.name
    from faultline_tracer import compat, hooks

    hooks.install(args.trace)
    compat.install()
    if not args.no_budget:
        from faultline_tracer import budget

        budget.install()
    if args.input:
        flat_input(Path(args.input))
    os.chdir(args.workdir or path.parent)
    sys.path.insert(0, str(path.parent))
    ns: dict[str, Any] = {
        "__name__": "__main__",
        "__file__": str(path),
        "display": lambda *a, **k: None,  # a Jupyter kernel builtin; output is not needed here
    }
    started = time.time()
    status, error = "ok", None
    for start, code in cells(path):
        if time.time() - started > args.timeout:
            status, error = "timeout", f"exceeded {args.timeout}s"
            break
        padded = "\n" * (start - 1) + code  # line numbers match faultline's concatenated numbering
        try:
            exec(compile(padded, path.name, "exec"), ns)  # noqa: S102
        except SystemExit:
            break
        except BaseException as e:  # noqa: BLE001
            status, error = "error", f"{type(e).__name__}: {e}"
            tb = traceback.extract_tb(e.__traceback__)
            user = [f for f in tb if f.filename == path.name]
            hooks._emit({"op": "error", "line": user[-1].lineno if user else None, "error": error})
            break
    hooks._emit({"op": "end", "status": status, "error": error, "seconds": round(time.time() - started, 1)})
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

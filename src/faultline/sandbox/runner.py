"""Run one notebook/script in the sandbox image with CPU, memory, time limits and no network.

Layout inside the container (Kaggle's, so `/kaggle/input/<competition>/train.csv`,
`../input/<competition>/train.csv` and the old flat `../input/train.csv` all resolve):
  /kaggle/nb/                    the notebook's directory (read-only)
  /kaggle/input/<competition>/   the run sample (read-only); its files are also linked one level up
  /kaggle/working/               the notebook's cwd (writable: submission.csv)
  /out/trace.jsonl               the trace (written by the tracer)
Without Docker (`local=True`) the same tracer runs in the current interpreter's environment; that
is for tests and quick checks, not for untrusted code.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

IMAGE = "faultline-sandbox"
TRACER_DIR = Path(__file__).resolve().parents[3] / "sandbox" / "tracer"


@dataclass(frozen=True)
class RunResult:
    notebook: str
    status: str  # ok | error | timeout | docker-error
    seconds: float
    trace: Path
    error: str | None = None


def docker_available() -> bool:
    return (
        shutil.which("docker") is not None
        and subprocess.run(["docker", "info"], capture_output=True, text=True, check=False).returncode == 0
    )


def build_image(context: Path = TRACER_DIR.parent) -> int:
    return subprocess.run(["docker", "build", "-t", IMAGE, str(context)], check=False).returncode


def run(
    notebook: Path,
    out_dir: Path,
    data_dir: Path | None = None,
    competition: str | None = None,
    timeout: int = 600,
    cpus: float = 2.0,
    memory: str = "4g",
    local: bool = False,
) -> RunResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = out_dir / "trace.jsonl"
    if trace.exists():
        trace.unlink()
    nb_dir = notebook.resolve().parent
    started = time.time()
    if local:
        env = {"PYTHONPATH": str(TRACER_DIR)}
        cmd = [
            sys.executable,
            "-m",
            "faultline_tracer.run",
            str(notebook.resolve()),
            "--trace",
            str(trace),
            "--timeout",
            str(timeout),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout + 60,
            env={**_env(), **env},
        )
    else:
        mounts = ["-v", f"{nb_dir}:/kaggle/nb:ro", "-v", f"{out_dir.resolve()}:/out"]
        if data_dir is not None and competition:
            mounts += ["-v", f"{data_dir.resolve()}:/kaggle/input/{competition}:ro"]
        cmd = [
            "docker", "run", "--rm", "--network", "none", f"--cpus={cpus}", f"--memory={memory}", "--pids-limit", "256",
            *mounts, "-w", "/kaggle/working", IMAGE, f"/kaggle/nb/{notebook.name}", "--trace", "/out/trace.jsonl",
            "--timeout", str(timeout), "--workdir", "/kaggle/working", "--input", "/kaggle/input",
        ]  # fmt: skip
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=timeout + 120,
            )
        except subprocess.TimeoutExpired:
            return RunResult(
                str(notebook), "timeout", time.time() - started, trace, "docker run exceeded the timeout"
            )
    (out_dir / "stdout.txt").write_text((proc.stdout or "")[-200_000:], encoding="utf-8")
    (out_dir / "stderr.txt").write_text((proc.stderr or "")[-200_000:], encoding="utf-8")
    status, error = _end_status(trace)
    if status is None:
        status = "ok" if proc.returncode == 0 else "docker-error"
        err = (proc.stderr or "").strip()
        error = error or (err.splitlines()[-1] if err else None)
    return RunResult(str(notebook), status, round(time.time() - started, 1), trace, error)


def failure_cause(status: str, error: str | None) -> str | None:
    """Why a run stopped, so the report separates the sandbox's environment (a Kaggle-only package,
    a file the sample lacks, an API removed since the notebook was written) from the notebook's own
    bugs and from the sandbox itself."""
    if status == "ok":
        return None
    if status in ("timeout", "docker-error", "runner-error"):
        return status
    e = error or ""
    if e.startswith(("ModuleNotFoundError", "ImportError")):
        return "missing-package"
    if e.startswith(("FileNotFoundError", "IsADirectoryError")):
        return "missing-file"
    if e.startswith(("AttributeError", "TypeError")) and ("has no attribute" in e or "argument" in e):
        return "api-changed"
    if e.startswith("MemoryError"):
        return "memory"
    return "notebook-error"


def _env() -> dict[str, str]:
    import os

    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


def _end_status(trace: Path) -> tuple[str | None, str | None]:
    if not trace.exists():
        return None, None
    for line in reversed(trace.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("op") == "end":
            return str(ev.get("status")), ev.get("error")
    return None, None

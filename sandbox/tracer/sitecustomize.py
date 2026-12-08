"""Loaded by every Python process in the sandbox (PYTHONPATH): installs the runtime tracer."""

import os

if os.environ.get("FAULTLINE_TRACE"):
    try:
        from faultline_tracer.hooks import install

        install(os.environ["FAULTLINE_TRACE"])
    except Exception as e:  # noqa: BLE001  never break the pipeline because the tracer failed
        import sys

        print(f"faultline tracer not installed: {e}", file=sys.stderr)

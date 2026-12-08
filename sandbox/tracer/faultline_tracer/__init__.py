"""Runtime tracer for the sandbox (Phase 3). Standalone: no dependency on the faultline package.

`hooks.install(path)` wraps pandas readers, train_test_split, sklearn fit/transform/predict and
the XGBoost/LightGBM trainers. Each call appends one JSON line to `path`: the operation, the file
and line (cell) that made it, the row hashes it saw (content hashes, never values) and sizes.
`budget` caps training cost so runs stay cheap. `run` executes a notebook or script under both.
"""

# FaultLine

Finds vulnerabilities in ML data pipelines (data poisoning, drift, leakage; pipeline
vulnerabilities), hardens the most critical points with checks, and uses agents to fix simple
problems and escalate complex ones. Whole picture (scope, architecture, every file, future
scope): `doc.txt`. Plan: `docs/PLAN.md`. Phases and scope: `docs/PHASES.md`. Past decisions (don't
re-litigate): `docs/DECISIONS.md`.

## Layout
```
src/faultline/
  schema.py          Finding, PipelineGraph: the contract (FINDING_TYPES is the taxonomy)
  discovery/         sources.py (files, notebooks → code), graph.py (files ↔ datasets)
  contract.py        DatasetProfile (aggregates only), loaded by `scan --profiles`
  detectors/         pipeline_vulns.py, leakage.py, fit.py (data-pipeline fit); registry in __init__.py
  data/              data detectors: drift.py, poisoning.py, overlap.py (frame.py, stats.py helpers)
  inject/code.py     fault mutators for real code (labeled ground truth)
  inject/data.py     data fault injectors (drift, poisoning, leaked duplicates) with exact rows/columns
  eval/              corpus.py (manifest, fetch), discover.py (GitHub/Kaggle), dedupe.py + build.py,
                     bench.py (injected recall, real-code precision), yang.py (public labels),
                     labels.py (per-competition + per-notebook labels), notebooks.py (rules vs labels),
                     notebook_model.py (LightGBM v1.1 + per-type policy), datasets.py (competition
                     data: fetch/sample/profile), data_bench.py (injected data faults vs detectors)
  model/             v2 code encoder: sites.py (windows), dataset.py, train.py, export.py (ONNX), infer.py
  detectors/learned.py  findings from the exported encoder under its policy (scan --model)
  sandbox/           host side: runner.py (docker run, limits), trace.py (trace -> findings)
sandbox/             Dockerfile + tracer/ (in-container: hooks, budget, run; standalone)
scripts/kaggle_accept_rules.py   one-time rules acceptance in a real browser (playwright)
  fix/               templates.py (libcst rewrites per rule), fixer.py (propose + verify)
  fitscore.py        fit score 0-100 with coverage; data/contract_gen.py: data contract YAML
  checks/            core.py (criticality, generate, evaluate, mutate/prove, budget), emit.py (suite)
  agents/            judge.py (rewards v1), triage.py (P(real) + expected reward), train.py, orchestrator.py, report.py
  web/               store.py (sqlite3), views.py (Jinja2 pages), app.py (FastAPI, web extra)
  eval/final.py      the one test-split run (refuses a second)
docs/MODELS.md       v1.1 / v2 design, commands, label sources, results
docs/RUNBOOK.md      every step to run, in order; docs/RESULTS.md: the results table
  scan.py, cli.py
corpus/manifest.yaml   real repos with train/dev/test split; checkouts in corpus/repos/ (ignored)
corpus/triage/         hand labels (tp/fp) for findings on untouched real code
corpus/labels/competitions.yaml   what each Kaggle dataset requires (split type, keys, metric), from its test setup
corpus/datasets.yaml   size cap + skipped competitions for sandbox data; corpus/data/ (ignored) holds samples
```

## Commands (Windows or Linux; tools run from .venv)
```
make setup                 # .venv (Python 3.11) + pip install -e .[dev,data,ml]
make test lint             # pytest; ruff check + format --check; mypy
make scan PIPELINE=path    # scan a repo
make corpus                # fetch pinned corpus repos
make bench SPLIT=train     # train | dev ; test needs: faultline bench --split test --final
faultline corpus discover --github N | --kaggle N   # add repos / competitions (Kaggle needs token)
faultline corpus dedupe   # exact + near-duplicate removal across splits (bench skips them)
faultline corpus extract --split train   # notebook extracts for labeling (corpus/labels/GUIDELINES.md)
faultline benchmark yang --split dev [--fetch]      # public labeled leakage set (test half: --final)
faultline data compare REF.csv CUR.csv --target y   # drift + poisoning; data overlap TRAIN.csv TEST.csv
faultline data profile DATA.csv --target y          # -> profiles/DATA.yaml; then scan REPO --profiles profiles
faultline labels bench --split dev                  # rules vs per-notebook labels (make labels-bench SPLIT=dev)
faultline labels model --eval dev                   # LightGBM v1.1: train labels -> dev, next to the rules
make setup-dl                                       # torch (CUDA 12.8) + transformers + onnx + onnxruntime
faultline model v2 build|train|eval|export          # code encoder (docs/MODELS.md); scan REPO --model DIR
faultline corpus data [--fetch] [--sample]          # competition data -> corpus/data/<comp>/{run,detector,profile}
make sandbox; faultline sandbox run NB --competition C | batch --split train   # Docker + runtime tracer
faultline data bench [--corpus]                     # injected data faults: recall + false alarms
faultline data contract DATA.csv --target y         # -> contracts/DATA.yaml (split, metrics, column checks)
faultline fitscore REPO --profiles profiles         # fit score + coverage; faultline fix REPO [--apply]
faultline checks generate --data D.csv --target y --repo REPO --out checks; pytest checks
faultline agents train|eval|run REPO [--model DIR] [--db faultline.db]   # triage, fix, escalate (files only)
faultline monitor REPO --db faultline.db; faultline serve --db faultline.db   # trends; dashboard (web extra)
faultline final --confirm                           # Phase 8: test split, once (docs/RUNBOOK.md)
```

## Rules
1. Detectors return `Finding` from `faultline.schema`; new types go in `FINDING_TYPES` first.
2. Never put raw secrets or PII in findings: mask them (`pipeline_vulns.mask`).
3. Splits are by repository. Write rules against `train`, calibrate on `dev`, never tune on
   `test`. Don't change rules just to fix a dev result: reproduce it in a unit test written from
   the train side, or log it in PLAN.md "Open issues".
4. Report injected recall only together with real-code precision and public-benchmark results.
5. Test first. Every new rule needs a true-positive and a false-positive test.
6. Agents only open PRs or issues; production collectors are read-only and aggregate-only.
7. Python 3.11+, full type hints, pydantic v2, no bare `except`. Ask before adding a dependency.
8. Fake credentials in tests are built by joining strings at runtime (GitHub push protection).

# Runbook: every step, in order

PowerShell, from the repo root. Each command prints a table and writes a timestamped JSON under
`reports/`. Steps marked **GPU** need the RTX; **data** needs the Kaggle samples; **web** needs
`pip install -e ".[web]"`. Never pass `--split test` / `--final` / `final --confirm` until rules
and models are frozen: test is scored once.

## 0. Setup (once)
```powershell
make setup                      # .venv + dev, data, ml extras
make setup-dl                   # torch (CUDA 12.8), transformers, onnx, onnxruntime
.venv\Scripts\pip install -e ".[web]"          # dashboard: fastapi, uvicorn, httpx
.venv\Scripts\pip install -e ".[corpus]"; .venv\Scripts\playwright install chromium
make lint test
```

## 1. Detection baselines (Phases 1-2)
```powershell
.venv\Scripts\faultline labels bench --split train
.venv\Scripts\faultline labels bench --split dev
.venv\Scripts\faultline benchmark yang --split dev
```

## 2. Data and sandbox (Phase 3, **data**)
```powershell
.venv\Scripts\python scripts\kaggle_accept_rules.py     # browser opens; log in once
.venv\Scripts\faultline corpus data --fetch --sample --keep-raw   # 40 of 43 competitions (3 skipped: corpus/datasets.yaml)
.venv\Scripts\faultline corpus data --reprofile --fetch # whole-file profile.json + pairs.json; downloads raw files deleted earlier
make sandbox
.venv\Scripts\faultline sandbox batch --split train     # runtime traces -> reports/sandbox_train_*.json
.venv\Scripts\faultline data bench --corpus             # drift/poisoning detectors on real samples
```

## 3. Own models (Phase 4)
```powershell
.venv\Scripts\faultline labels model --eval dev                 # LightGBM v1.1 -> models/notebook_lgbm/v1.1
.venv\Scripts\faultline model v2 build --split train            # examples (labels + injected)
.venv\Scripts\faultline model v2 train --batch 2                # GPU, hours -> models/encoder/v2.0/checkpoint
.venv\Scripts\faultline model v2 eval --split dev               # once
.venv\Scripts\faultline model v2 export                         # -> models/encoder/v2.0/onnx
```
`--base microsoft/codebert-base` or `microsoft/graphcodebert-base` trains CodeBERT / GraphCodeBERT
instead of UniXcoder (use a different `--out-dir` per base and keep the best on dev).

## 4. Fit, contract, fixes (Phase 3b) on your own pipeline
```powershell
.venv\Scripts\faultline data profile DATA.csv --target y        # -> profiles/DATA.yaml
.venv\Scripts\faultline data contract DATA.csv --target y       # -> contracts/DATA.yaml
.venv\Scripts\faultline scan REPO --profiles profiles --model models/encoder/v2.0/onnx
.venv\Scripts\faultline fitscore REPO --profiles profiles
.venv\Scripts\faultline fix REPO --profiles profiles            # verified diffs -> reports/fixes (add --apply to write them)
```

## 5. Test suite at the vulnerable points (Phase 5)
```powershell
.venv\Scripts\faultline checks generate --data DATA.csv --train TRAIN.csv --test TEST.csv --reference REF.csv `
    --target y --repo REPO --budget 25 --out checks
pytest checks                                                  # or: faultline checks run checks\checks.yaml --db faultline.db
```

## 6. Agents (Phase 6)
```powershell
.venv\Scripts\faultline agents train --model models/encoder/v2.0/onnx     # triage P(real) on train findings; actions by expected judge reward
.venv\Scripts\faultline agents eval --split dev --model models/encoder/v2.0/onnx
.venv\Scripts\faultline agents run REPO --profiles profiles --model models/encoder/v2.0/onnx --db faultline.db
# patches + PR bodies: reports/agents/patches; escalations: reports/agents/issues. Nothing is pushed.
# open a PR yourself:  git checkout -b faultline/fix-1; git apply reports\agents\patches\001-*.diff; git commit ...; gh pr create --body-file reports\agents\patches\001-*.md
```
Without `--model` the agents run on rule evidence alone; the code encoder's probability is one
triage feature, not a requirement.

## 7. Dashboard and monitoring (Phase 7, **web**)
```powershell
.venv\Scripts\faultline monitor REPO --profiles profiles --db faultline.db    # run on a schedule (Task Scheduler / CI)
.venv\Scripts\faultline serve --db faultline.db                               # http://127.0.0.1:8000
```
Pages: 1 Architecture (red edges at vulnerable points, trend), 2 Tests, 3 Fit score, 4 Agents
(review queue: approve / reject / edited). Production collectors POST a dataset profile
(aggregates only) to `/api/collect`.

## 8. Final evaluation (Phase 8): once
```powershell
.venv\Scripts\faultline corpus extract --split test --final     # only if test notebooks still need labels
.venv\Scripts\faultline final --confirm                         # writes reports/FINAL.json; refuses to run twice
```
Copy the numbers into `docs/RESULTS.md`.

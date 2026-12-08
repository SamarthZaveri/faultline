# FaultLine's own models (Phase 4)

Two learned detectors for the pipeline issues the notebook labels cover (12 types: 8 leakage,
4 data–pipeline fit). Both are trained on the **train** split only, calibrated on held-out train
competitions, scored once on **dev**, and reported on **test** only with `--final`. Each ships only
where it beats the rules for an issue type (DECISIONS 2026-11-04: best method wins), through a
per-type **policy**: `rules` | `model` | `either` (rules OR model) | `both` (rules AND model).

Drift, poisoning and code-vulnerability detection are not covered by these models: drift and
poisoning use the statistical detectors in `data/` (measured by `faultline data bench`), code
vulnerabilities use rules.

## v1.1: LightGBM on structural facts (`eval/notebook_model.py`)

| | |
|---|---|
| Unit | one row per (notebook, issue type) |
| Features | rule hits + max confidence for the type; hits per rule id; 39 dataflow facts (`leakage.dataflow_facts`: how holdouts are cut, what is fit before them, what is picked on them); 36 data-fit facts (`fit.fit_facts`: split kinds, metrics, profile flags); competition label (split type, task, stratify, small) |
| Changed from v1 | the ~35 regex code facts and the line count are gone (they were the noisiest features on dev); the policy is new |
| Thresholds, policy | from 5-fold out-of-fold train predictions, folds grouped by competition |
| Artifacts | `models/notebook_lgbm/v1.1/model.txt` (LightGBM text), `config.json` (features, thresholds, policies), `MANIFEST.json` (SHA-256) |
| Command | `faultline labels model --eval dev` (train on train, score dev once) |

## v2: code encoder (`model/`)

| | |
|---|---|
| Base | `microsoft/unixcoder-base` (125M, Apache-2.0); any encoder with a fast tokenizer works (`--base`) |
| Unit | a **site**: every split / fit / transform / statistic / evaluation call the leakage dataflow finds (`leakage.site_lines`), at most 24 per notebook |
| Input | a window of code around the site (12 lines before, 6 after, comments and blanks removed, ≤ 1,600 chars) prefixed with the competition context as tokens: `<split:temporal> <task:binary> <metric:auc> <stratify> <small> <group:k> <time:t>`. At scan time the same prefix comes from the dataset profile (`scan --profiles`). |
| Model | encoder → first-token embedding → linear head → 12 site logits; notebook logit per type = max over its sites, so the top site is the reported line |
| Loss | BCE on notebook logits (positive class weighted) + 0.5 × BCE on site logits (a labeled line marks its site ±3 lines) |
| Data | train labels (312 notebooks) + injected copies (`inject.code`: preprocessing / feature selection / test-in-training inserted at real split sites, labels exact; 247 copies at `--copies 1`) = 559 examples. Copies keep their source competition for grouping. |
| Discipline | train competitions are split 80/20 into fit / val groups (seeded). Early stopping (patience 2), per-type thresholds and the policy come from val. Dev is scored once by `eval`. |
| Export | ONNX opset 17 (float32, 500 MB) + dynamic int8 (126 MB); tokenizer.json; config.json; MANIFEST.json with SHA-256 of every file. Loading verifies the manifest; `infer.PINNED` pins a released manifest hash. |
| Inference | onnxruntime on CPU + `tokenizers`, no torch (`infer` extra): ≈ 3 s to load, ≈ 2–3 s per notebook. `detectors/learned.py` turns predictions into findings under the policy; `scan --model <dir>` runs it next to the rules. |
| Hardware | fine-tuning: one GPU (RTX 5050 8 GB: `--batch 2`); a 3-step smoke run with the real base is in `models/encoder/smoke/`. |

### Commands (in order)

```
faultline model v2 build --split train          # models/encoder/data/train.jsonl (labels + injected)
faultline model v2 train --batch 2              # GPU, ~hours; models/encoder/v2.0/checkpoint
faultline model v2 eval --split dev             # once; reports/encoder_v2_dev_*.json
faultline model v2 export                       # models/encoder/v2.0/onnx (fp32 + int8 + manifest)
faultline scan REPO --profiles profiles --model models/encoder/v2.0/onnx
```
`make setup-dl` installs torch (CUDA 12.8) + transformers + onnx + onnxruntime. Training needs
the Hugging Face hub once (the base weights, ~500 MB, cached by transformers).

## Triage policy (agents, Phase 6)

Cost-sensitive classification (`agents/triage.py`), not RL. The judge's reward for each action
is fixed once two facts are known: is the finding real, and does a verified patch exist. The
second is known when deciding, so the only thing to learn is P(real):
- **P(real):** a logistic regression (L2, Newton's method, numpy) over 12 features: a verified
  patch exists, the rule's confidence and severity, tier, finding family, notebook or script, and
  the code encoder's probability for the finding's type in that file (`--model DIR`; 0.5 with
  `has_model=0` when absent).
- **Action:** the one with the highest expected reward under the judge's table
  (`expected_rewards`). With a verified patch, fix when P(real) > ~0.3, else skip; without one,
  escalate when P(real) > ~0.26, else skip.
- **Training data:** train-split findings (labeled notebooks: a rule hit whose type is labeled is
  real, one that isn't is a false positive; plus injected faults).
- **Compared with** four baselines (heuristic, always fix / escalate / skip) on the judge's
  reward per finding. Saved as JSON (`models/triage/v2/policy.json`). Untrained, the heuristic
  runs. `faultline agents train|eval`.

v1 was a LinUCB contextual bandit on the same features; replaced 2026-12-08 (DECISIONS).

## Label sources

| source | status | used by |
|---|---|---|
| per-notebook hand labels (373: 316 train, 57 dev) | done | v1.1, v2, the rule bench |
| injected code faults (`inject/code.py`) | done | v2 training only (never scored as the main number) |
| competition labels (`corpus/labels/competitions.yaml`) | done | context for rules and both models |
| runtime traces (`sandbox/`) | built, waiting for data | next: confirm/deny rule findings, add labels for the types the tracer sees (test rows reaching a fit, duplicates across the split) |
| Yang et al. (dev half) | done | leakage benchmark |

## Results

Numbers come from the user's runs (reports/*.json); the rule baseline on the same labels is in
every report. As of 2026-11-10: rules micro F1 81.2 (train), 64.2 (dev, 57 notebooks); v1 (regex
features) matched the rules on train OOF and lost on dev. v1.1 and v2 have not been trained on the
full data yet. The target is ≥ 0.85 on held-out data; the honest path there is more labeled
competitions (dev is 40 labeled issues, ±2.5 points per notebook) and runtime labels, not more
tuning on dev (rule 3 in CLAUDE.md).

**Data detectors** (`faultline data bench`, 2026-11-11, bundled sets, 2 seeds): 10 of 11 injected
faults found 100% of the time (label_prior 66.7%), 0% false alarms on clean halves for every
type. These are easy, synthetic conditions; the same bench runs on corpus samples with `--corpus`
once the data is downloaded, and those are the numbers that count.

## Model cards

Each released version gets `models/<name>/<version>/CARD.md`: base model and license, training
data (competitions, counts, injected share), splits, dev/test metrics next to the rules, the
MANIFEST hash, and known failure modes. Weights are GitHub release assets, not git.

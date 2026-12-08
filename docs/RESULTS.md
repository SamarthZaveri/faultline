# Results

Filled from `reports/*.json`. A blank cell means that run has not happened yet; nothing here is
estimated. Splits are by competition/repository: rules are written against train, calibrated on
dev, and test is scored once (`faultline final --confirm`).

## Detection on labeled notebooks (micro F1, notebook level)

| | train (312) | dev (57) | test |
|---|---|---|---|
| Rules with competition context | 81.2 (P 87.4 / R 75.8) | 64.2 (P 63.4 / R 65.0) | |
| Rules without context (ablation) | | 30.5 (before the 2026-11-08 rule work) | |
| LightGBM v1 (regex facts) | 81.2 out-of-fold | 57.1 | not run (replaced by v1.1) |
| Rules, rerun with the v1.1 report (2026-12-08) | 81.1 out-of-fold (P 87.1 / R 75.8) | 66.7 (P 68.4 / R 65.0) | |
| LightGBM v1.1 model alone | 81.6 out-of-fold (P 89.6 / R 75.0) | 67.5 (P 67.5 / R 67.5) | |
| LightGBM v1.1 policy | 81.9 out-of-fold (P 90.9 / R 74.6; false positives 27 → 18) | 66.7 (same as rules on dev) | |
| Code encoder v2 alone (2026-12-08) | val (train competitions held out): 67.6 at epoch 4 | 31.2 | |
| Code encoder v2 policy | | 65.0 (rules on the same run: 66.7) | |

Dev is 40 labeled issues: one notebook moves the score about 2.5 points.

v1.1 (`reports/labels_model_dev_20261208-124859.json`): the policy picks the model for 4 of 12
types (preprocessing_before_split, test_in_training, metric_mismatch, id_as_feature) and the rules
for the rest. On train out-of-fold it keeps recall and cuts false positives by a third. On dev,
the policy matches the rules (66.7), and the model alone is one issue better (67.5). The gain over
the rules is not measurable on 40 dev issues. Top features are the rule's own hits and confidence,
then dataflow facts (fits, fits before the first split, splits).

v2 (`reports/encoder_v2_dev_20261208-152244.json`; UniXcoder, 431 fit / 128 val examples, 6
epochs, about 65 min on the RTX 5050): val micro F1 rose from 43.9 to 67.6 on held-out train
competitions, but dev is 31.2 alone. It matches the rules only on preprocessing_before_split
(0.57); it scores 0 on unstratified_split (rules 0.82), 0.24 on temporal_split (rules 0.80) and
0.50 on tuning_on_test (rules 0.71). Its policy picked the rules for 9 of 12 types and lost one
issue on feature_selection_full (either: 0.50 vs 0.67), so 65.0 vs 66.7. Dev has been used once
for v2; it is not retuned against it.

## Public benchmark: Yang et al. ASE'22 (dev half, 29 notebooks)

| kind | FaultLine P / R / F1 | their tool P / R / F1 |
|---|---|---|
| preprocessing leakage | 87.5 / 63.6 / 73.7 | 100 / 72.7 / 84.2 |
| overlap | 100 / 25.0 / 40.0 | 100 / 100 / 100 |
| multi-test | 100 / 12.5 / 22.2 | 100 / 62.5 / 76.9 |

`multi` is narrower by design (DECISIONS 2026-11-08); `overlap` is a data fact the runtime tracer
checks, not the static rules.

## Data detectors (`faultline data bench`)

| | bundled sets (2026-11-11) | 41 sets: 3 bundled + 38 competitions, 20k-row samples (2026-11-21) |
|---|---|---|
| Injected recall, 11 fault kinds | 10 at 100%, label_prior 66.7% | 6 at 97.5-100%; label_flip 93.8, concept_shift 88.6, injected_rows 74.3, label_prior 72.9 |
| False alarms on clean halves | 0% for every type | 0% for 7 types; new_category 19.5, duplicate_across_split 26.8 (both fixed after this run: rerun pending) |

**Current: 2026-12-05 run 2 (`reports/data_bench_20261205-072750.json`), 41 datasets:**
- Recall 100% on covariate_shift, unit_change, missing_spike and schema_drop.
- Recall 97.5% on new_category and 97.6% on duplicate_flood.
- label_flip 85.4%, concept_shift 81.8%, injected_rows 74.3%, label_prior 70.8%.
- leak_duplicates 92.7%: misses on jigsaw (text was not compared), recruit and the narrowed
  santander sample. Text is now compared (DECISIONS 2026-12-05); rerun pending.
- False alarms 0% on 8 of 9 types; new_category 3.7% (3 of 82).

2026-12-05 run 1 (`reports/data_bench_20261205-054010.json`), after the new_category and dedupe
fixes:
- False alarms: 0% on 7 of 9 types; new_category 3.7%, injected_rows 1.2%.
- Recall fell on several faults. Most of the drop came from deduping jigsaw and recruit down to
  a few dozen rows, now fixed (DECISIONS 2026-12-05); rerun pending.

The 2026-11-21 run is `reports/data_bench_20261121-064345.json`. Two causes, both in DECISIONS
2026-11-21:
- new_category flagged long-tail values that any random half misses.
- Duplicates were rows that really repeat in the raw data.

Weakest recalls, still open: label_prior, injected_rows.

## Fixer and agents (judge rewards v1)

| | train episodes | dev episodes | test episodes |
|---|---|---|---|
| Tier-1 fixes proposed / verified | | | |
| Reward per site: heuristic | | | |
| Reward per site: trained triage (no encoder) | | | |
| Reward per site: trained triage (with encoder) | | | |
| Escalation precision (human approved / decided) | | | |

## Sandbox

| | train | dev |
|---|---|---|
| Notebooks run / completed | 255 / 52 (`reports/sandbox_train_20261206-123135.json`, 27 competitions, 18 with a completed run). Stopped: missing-package 78, notebook-error 73, api-changed 26, missing-file 23, other 3. First run that day: 37 completed. After this run: training cap moved from `__init__` to `fit` (it broke `clone()` in 11 runs), `np.NaN` and `KFold(random_state, shuffle=False)` shims | |
| Runs with tracer findings | 26 (duplicate_across_split 25, test_in_training 24, preprocessing_before_split 11); first run that day 15 | |
| Rule findings confirmed by the tracer | | |
| Rule findings contradicted by the tracer | | |

## Known limits
- Fixes are templates for seven rules; notebooks are escalated, not rewritten.
- The tracer sees only code paths that ran on the sample; it confirms, it does not prove absence.
- Backdoor / clean-label poisoning, IAM and bucket config, and vulnerable-dependency lookup have
  no detector yet (8 of 39 finding types).

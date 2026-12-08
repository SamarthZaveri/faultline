"""Phase 8: the one run on the held-out test split.

`run_final` scores everything that exists on test, once: the rules against the notebook labels
(with and without competition context: the ablation), LightGBM v1.1 and its policy, the code
encoder checkpoint (when trained), the triage policy against the judge (when trained), and the
Yang et al. test half. It writes reports/FINAL.json and refuses to run again while that file
exists: a second look at test would turn it into a tuning set. `--again` needs a written reason,
which is recorded in the report.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from faultline.eval.notebooks import LabeledNotebook, run_label_bench

MARKER = Path("reports/FINAL.json")


class FinalAlreadyRun(RuntimeError):
    pass


def _micro(by_type: dict[str, Any]) -> dict[str, float | int | None]:
    tp = sum(s.tp for s in by_type.values())
    fp = sum(s.fp for s in by_type.values())
    fn = sum(s.fn for s in by_type.values())
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def run_final(
    train: Sequence[LabeledNotebook],
    test: Sequence[LabeledNotebook],
    marker: Path = MARKER,
    again: str | None = None,
    encoder_ckpt: Path | None = None,
    triage_policy: Path | None = None,
    yang_report: Callable[[], Any] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    if marker.exists() and not again:
        raise FinalAlreadyRun(
            f"{marker} exists: the test split was already scored. Re-running would tune on test; "
            "pass again='<reason>' only if the first run was invalid."
        )
    report: dict[str, Any] = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rerun_reason": again,
        "test_notebooks": len(test),
        "train_notebooks": len(train),
        "sections": {},
    }
    sections = report["sections"]

    log("rules vs labels (test), with and without competition context")
    with_ctx = run_label_bench(list(test), "test", context=True)
    without = run_label_bench(list(test), "test", context=False)
    sections["rules"] = {
        "notebook_level": _micro(with_ctx.by_type),
        "line_level": _micro(with_ctx.by_type_lines),
        "ablation_no_context": _micro(without.by_type),
        "per_type": {t: s.model_dump() for t, s in with_ctx.by_type.items()},
    }

    log("LightGBM v1.1 (train -> test)")
    try:
        from faultline.eval.notebook_model import _micro as lgb_micro
        from faultline.eval.notebook_model import train_and_evaluate

        m = train_and_evaluate(train, test, "test")
        sections["lightgbm_v1_1"] = {
            "rules_f1": lgb_micro(m.eval_rules).f1,
            "model_f1": lgb_micro(m.eval_model).f1,
            "policy_f1": lgb_micro(m.eval_policy).f1,
            "policies": m.policies,
        }
    except ImportError as e:
        sections["lightgbm_v1_1"] = {"skipped": f"missing dependency: {e.name}"}

    if encoder_ckpt is not None and (encoder_ckpt / "config.json").exists():
        log("code encoder v2 (checkpoint -> test)")
        from faultline.model.dataset import build_examples
        from faultline.model.train import evaluate

        sections["encoder_v2"] = evaluate(build_examples(test), encoder_ckpt)
    else:
        sections["encoder_v2"] = {"skipped": "no trained checkpoint"}

    log("triage policy vs the judge (test episodes)")
    from faultline.agents.train import BASELINES, evaluate_policy, sites_from_notebook
    from faultline.agents.triage import TriagePolicy

    episodes = [e for nb in test for e in sites_from_notebook(nb)]
    policies: dict[str, Callable[[Any], Any]] = dict(BASELINES)
    if triage_policy is not None and triage_policy.exists():
        policies["trained"] = TriagePolicy.load(triage_policy).choose
    sections["agents"] = {
        name: {
            "reward_per_site": s.reward_per_site,
            "sites": s.sites,
            "actions": s.actions,
            "outcomes": s.outcomes,
        }
        for name, s in ((n, evaluate_policy(episodes, c)) for n, c in policies.items())
    }

    if yang_report is not None:
        log("Yang et al. (test half)")
        y = yang_report()
        sections["yang_test"] = json.loads(y.model_dump_json()) if hasattr(y, "model_dump_json") else y

    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def summarize_final(report: dict[str, Any]) -> str:
    s = report["sections"]
    r = s["rules"]

    def pct(v: Any) -> str:
        return "  –  " if v is None else f"{100 * float(v):5.1f}%"

    rows = [
        f"FINAL (test split, {report['test_notebooks']} notebooks) run at {report['run_at']}",
        "",
        f"rules, notebook level      P {pct(r['notebook_level']['precision'])}  R {pct(r['notebook_level']['recall'])}  F1 {pct(r['notebook_level']['f1'])}",
        f"rules, line level (±3)     P {pct(r['line_level']['precision'])}  R {pct(r['line_level']['recall'])}  F1 {pct(r['line_level']['f1'])}",
        f"rules without context      F1 {pct(r['ablation_no_context']['f1'])}   (ablation)",
    ]
    lgb = s.get("lightgbm_v1_1", {})
    if "policy_f1" in lgb:
        rows.append(
            f"LightGBM v1.1              model F1 {pct(lgb['model_f1'])}  policy F1 {pct(lgb['policy_f1'])}"
        )
    enc = s.get("encoder_v2", {})
    if "micro" in enc:
        rows.append(
            f"code encoder v2            model F1 {pct(enc['micro']['model'])}  policy F1 {pct(enc['micro']['policy'])}"
        )
    else:
        rows.append(f"code encoder v2            {enc.get('skipped', 'not run')}")
    rows.append("")
    rows.append("agents (reward per site, judge rewards v1)")
    for name, a in s.get("agents", {}).items():
        rows.append(f"  {name:16s} {a['reward_per_site']:7.2f}   actions {a['actions']}")
    return "\n".join(rows)

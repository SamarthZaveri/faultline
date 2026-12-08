import json
from pathlib import Path

import numpy as np
import pytest
from helpers import py

from faultline.agents.judge import REWARDS, Site, episode_reward, judge
from faultline.agents.orchestrator import run
from faultline.agents.train import BASELINES, evaluate_policy, sites_from_notebook, train_policy
from faultline.agents.triage import FEATURES, TriagePolicy, expected_rewards, features, heuristic
from faultline.detectors import run_detectors
from faultline.eval.labels import CompetitionLabel, Issue, NotebookLabel
from faultline.eval.notebooks import LabeledNotebook
from faultline.fix.fixer import propose

LEAKY = """import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
df = pd.read_csv("orders.csv")
X, y = df.drop(columns=["label"]), df["label"]
X = StandardScaler().fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)
model = LogisticRegression().fit(X_tr, y_tr)
print(model.score(X_te, y_te))
"""
PREP = "data.leakage.preprocessing_before_split"


def leaky_site(needs_fix: bool = True) -> Site:
    src = py(LEAKY)
    f = next(f for f in run_detectors(src) if f.type == PREP)
    return Site(src, f, needs_fix, propose(src, f))


def test_judge_applies_the_v1_reward_table() -> None:
    real = leaky_site()
    assert real.fixable
    assert judge(real, "fix").reward == REWARDS["correct_fix"] == 5
    assert judge(real, "escalate").name == "escalate_trivial"  # a verified fix existed
    assert judge(real, "skip").reward == -45
    fp = leaky_site(needs_fix=False)
    assert judge(fp, "skip").reward == 15 and judge(fp, "fix").reward == -6
    hard = Site(real.src, real.finding, True, None)  # real problem, no template
    assert judge(hard, "escalate").reward == 8 and judge(hard, "fix").reward == -6
    slipped = leaky_site()
    assert slipped.patch is not None
    slipped.patch.verification.new_findings.append("data.leakage.test_in_training@9")
    assert judge(slipped, "fix").reward == -40  # passes the visible checks, fails a hidden one
    total, _ = episode_reward([real], ["fix"])
    assert total == 5 + 50  # all needed fixes correct: the bonus


def test_heuristic_and_features() -> None:
    s = leaky_site()
    x = features(s.finding, True, True, model_prob=0.9)
    assert len(x) == len(FEATURES) and heuristic(x) == "fix"
    no_patch = features(s.finding, False, False)
    assert heuristic(no_patch) == "escalate"  # confident rule, nothing to apply
    weak = no_patch.copy()
    weak[FEATURES.index("confidence")] = 0.2
    weak[FEATURES.index("severity")] = 0.25
    assert heuristic(weak) == "skip"


def labeled(code: str, issues: list[Issue], comp: str, name: str) -> LabeledNotebook:
    label = CompetitionLabel(split_type="random", task="binary", metric="auc", reason="r")
    return LabeledNotebook(
        comp, f"{name}/nb.py", py(code), NotebookLabel(validation="random", issues=issues), label
    )


def test_expected_rewards_follow_the_judge_table() -> None:
    sure = expected_rewards(1.0, verified=True)
    assert sure == {"fix": 5.0, "escalate": -4.0, "skip": -45.0}
    clean = expected_rewards(0.0, verified=False)
    assert max(clean, key=lambda a: clean[a]) == "skip" and clean["skip"] == 15.0
    hard = expected_rewards(0.9, verified=False)  # real-looking, nothing verified to apply
    assert max(hard, key=lambda a: hard[a]) == "escalate"


def test_policy_fits_p_real_and_beats_fixed_baselines(tmp_path: Path) -> None:
    real = labeled(LEAKY, [Issue(type=PREP, line=7, note="scaler before split")], "a", "real")
    false_alarm = labeled(LEAKY, [], "b", "fp")  # same code, labeled clean: the rule hit is a false positive
    episodes = [e for nb in (real, false_alarm) for e in sites_from_notebook(nb, inject=True)] * 6
    assert any(s.needs_fix and s.fixable for e in episodes for s in e)
    policy = train_policy(episodes)
    assert policy.sites == sum(len(e) for e in episodes)
    trained = evaluate_policy(episodes, policy.choose)
    for name, choose in BASELINES.items():
        assert trained.reward_per_site >= evaluate_policy(episodes, choose).reward_per_site - 1e-9, name
    policy.save(tmp_path / "policy.json")
    back = TriagePolicy.load(tmp_path / "policy.json")
    x = features(episodes[0][0].finding, True, True)
    assert back.choose(x) == policy.choose(x) and np.isclose(back.p_real(x), policy.p_real(x))
    bad = json.loads((tmp_path / "policy.json").read_text())
    bad["features"] = ["x"]
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="feature list"):
        TriagePolicy.load(tmp_path / "bad.json")
    old = {"features": list(FEATURES), "alpha": 0.5, "A": {}, "b": {}, "updates": 3}
    (tmp_path / "old.json").write_text(json.dumps(old))
    with pytest.raises(ValueError, match="retrain"):
        TriagePolicy.load(tmp_path / "old.json")


def test_orchestrator_writes_patches_and_escalations(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "train.py").write_text(LEAKY, encoding="utf-8")
    (repo / "load.py").write_text(
        "import pickle\nmodel = pickle.load(open('model.pkl', 'rb'))\n", encoding="utf-8"
    )
    out = tmp_path / "out"
    result = run(repo, out)
    counts = result.counts()
    assert counts["fix"] >= 1 and counts["escalate"] >= 1
    diffs = list((out / "patches").glob("*.diff"))
    assert diffs and "+_fl_prep = StandardScaler()" in diffs[0].read_text()
    body = next((out / "patches").glob("*.md")).read_text()
    assert "finding gone on re-scan: yes" in body and "expect it to drop" in body
    issue = next((out / "issues").glob("*.md")).read_text()
    assert "Why this was not fixed automatically" in issue and "no deterministic template" in issue
    assert (repo / "train.py").read_text() == LEAKY  # the repo itself is never modified
    summary = json.loads((out / "summary.json").read_text())
    assert summary["counts"] == counts and all(
        d["artifact"] for d in summary["decisions"] if d["action"] != "skip"
    )

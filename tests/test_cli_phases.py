"""The Phase 3b-8 commands end to end through the CLI, on a tiny repo and a tiny dataset."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import py

from faultline.cli import main
from faultline.eval.final import FinalAlreadyRun, run_final, summarize_final
from faultline.eval.labels import CompetitionLabel, Issue, NotebookLabel
from faultline.eval.notebooks import LabeledNotebook
from faultline.web.store import Store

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


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "train.py").write_text(LEAKY, encoding="utf-8")
    (root / "load.py").write_text("import pickle\nm = pickle.load(open('m.pkl', 'rb'))\n", encoding="utf-8")
    return root


@pytest.fixture
def orders(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    n = 1500
    df = pd.DataFrame(
        {"order_id": np.arange(n), "amount": rng.lognormal(3, 1, n), "channel": rng.choice(["web", "app"], n)}
    )
    df["label"] = (rng.random(n) < 0.1).astype(int)
    path = tmp_path / "orders.csv"
    df.to_csv(path, index=False)
    return path


def test_fix_writes_verified_diffs_and_apply_changes_the_file(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "fixes"
    assert main(["fix", str(repo), "--out", str(out)]) == 0
    assert "1 verified fixes" in capsys.readouterr().out
    assert "_fl_prep" in next(out.glob("*.diff")).read_text()
    assert (repo / "train.py").read_text() == LEAKY  # without --apply nothing changes
    assert main(["fix", str(repo), "--out", str(out), "--apply"]) == 0
    assert "_fl_prep = StandardScaler()" in (repo / "train.py").read_text()
    assert main(["fix", str(repo), "--out", str(out)]) == 0
    assert (
        "0 verified fixes" in capsys.readouterr().out.splitlines()[-1]
    )  # fixed code has nothing left to fix


def test_fitscore_contract_and_checks(
    repo: Path, orders: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["fitscore", str(repo), "--min-judged", "1"]) == 0
    assert "FAIL leak.preprocessing" in capsys.readouterr().out
    contract = tmp_path / "c.yaml"
    assert main(["data", "contract", str(orders), "--target", "label", "--out", str(contract)]) == 0
    assert "split stratified" in capsys.readouterr().out and contract.exists()
    suite = tmp_path / "suite"
    assert (
        main(
            [
                "checks",
                "generate",
                "--data",
                str(orders),
                "--target",
                "label",
                "--out",
                str(suite),
                "--budget",
                "8",
            ]
        )
        == 0
    )
    assert "8 kept within budget 8" in capsys.readouterr().out
    assert main(["checks", "run", str(suite / "checks.yaml")]) == 0
    bad = pd.read_csv(orders).drop(columns=["amount"])
    bad.to_csv(tmp_path / "bad.csv", index=False)
    assert main(["checks", "run", str(suite / "checks.yaml"), "--data", str(tmp_path / "bad.csv")]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_agents_run_monitor_and_queue(repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "f.db"
    out = tmp_path / "agents"
    assert (
        main(
            [
                "agents",
                "run",
                str(repo),
                "--out",
                str(out),
                "--db",
                str(db),
                "--policy",
                str(tmp_path / "none.json"),
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "verified fixes" in text and "nothing was pushed" in text
    store = Store(db)
    pending = store.queue(status="pending")
    assert pending and pending[0]["report"].startswith("## Needs a human")
    assert any(r["action"] == "fix" and r["patch"] for r in store.queue())
    assert main(["monitor", str(repo), "--db", str(db)]) == 0
    assert len(store.scans()) == 2 and store.scan(store.latest_scan() or 0)["fit"]


def test_final_needs_confirm_and_runs_once(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["final"]) == 2 and "once" in capsys.readouterr().out
    pytest.importorskip("lightgbm")
    comp = CompetitionLabel(split_type="random", task="binary", metric="auc", reason="r")

    def nbs(prefix: str) -> list[LabeledNotebook]:
        issue = [Issue(type="data.leakage.preprocessing_before_split", line=7, note="n")]
        return [
            LabeledNotebook(
                f"{prefix}{i % 5}",
                f"n{i}/nb.py",
                py(LEAKY),
                NotebookLabel(validation="random", issues=issue if i % 2 else []),
                comp,
            )
            for i in range(10)
        ]

    marker = tmp_path / "FINAL.json"
    report = run_final(nbs("a"), nbs("t"), marker=marker, log=lambda _m: None)
    assert marker.exists() and report["sections"]["rules"]["notebook_level"]["tp"] == 5
    assert "trained" not in report["sections"]["agents"] and "heuristic" in report["sections"]["agents"]
    assert "FINAL (test split, 10 notebooks)" in summarize_final(report)
    with pytest.raises(FinalAlreadyRun):
        run_final(nbs("a"), nbs("t"), marker=marker, log=lambda _m: None)
    again = run_final(
        nbs("a"), nbs("t"), marker=marker, again="first run used a stale checkout", log=lambda _m: None
    )
    assert (
        json.loads(marker.read_text())["rerun_reason"]
        == again["rerun_reason"]
        == "first run used a stale checkout"
    )

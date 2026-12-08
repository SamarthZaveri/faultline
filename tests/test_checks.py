import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import py

pd = pytest.importorskip("pandas")

from faultline.checks.core import budget, criticality, evaluate, generate, prove, run_checks
from faultline.checks.emit import load_suite, write_suite
from faultline.data.contract_gen import build_contract
from faultline.data.profile import profile_frame
from faultline.data.sample import stream_profile
from faultline.detectors import run_detectors
from faultline.discovery.graph import build_graph
from faultline.fitscore import fit_score


def data(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "order_id": np.arange(n),
            "customer_id": rng.integers(0, 300, n),
            "amount": rng.lognormal(3, 1, n),
            "channel": rng.choice(["web", "app", "store"], n),
        }
    )
    df["label"] = (rng.random(n) < 0.08).astype(int)
    return df


def suite(tmp_path: Path):  # type: ignore[no-untyped-def]
    df = data()
    p = tmp_path / "orders.csv"
    df.to_csv(p, index=False)
    profile = profile_frame(df, "orders.csv", target="label")
    contract = build_contract(profile, stream_profile(p, "label"))
    return df, profile, contract


def test_contract_states_split_metrics_and_columns(tmp_path: Path) -> None:
    _, _profile, contract = suite(tmp_path)
    assert contract["split"]["strategy"] == "group" and contract["split"]["group_key"] == "customer_id"
    assert "average_precision" in contract["metrics"]
    assert contract["columns"]["channel"]["allowed"] == ["app", "store", "web"]
    assert contract["columns"]["amount"]["range"][0] < contract["columns"]["amount"]["range"][1]
    assert contract["columns"]["order_id"]["role"] == "identifier"


def test_generated_checks_pass_clean_and_are_proven_by_mutation(tmp_path: Path) -> None:
    df, profile, contract = suite(tmp_path)
    train, test = df.iloc[:1500], df.iloc[1500:]
    train = train[~train.customer_id.isin(set(test.customer_id))]
    frames = {"data": df, "train": train, "test": test, "reference": data(seed=1)}
    specs = generate(contract, profile)
    kinds = {s.kind for s in specs}
    assert {
        "schema",
        "missing",
        "range",
        "categories",
        "drift_psi",
        "duplicates",
        "disjoint_rows",
        "disjoint_keys",
        "class_balance",
    } <= kinds
    assert all(s.reason for s in specs)
    assert all(r.passed for r in run_checks(specs, frames)), [
        r for r in run_checks(specs, frames) if not r.passed
    ]
    proven = prove(specs, frames)
    assert len(proven) == len(specs) and all(s.proven for s in proven)  # every check fails on its fault
    never_fails = specs[0].model_copy(update={"id": "x", "kind": "schema", "params": {"columns": []}})
    assert prove([never_fails], frames) == []  # a test that can't fail is dropped


def test_budget_keeps_the_riskiest_and_findings_raise_risk(tmp_path: Path) -> None:
    _df, profile, contract = suite(tmp_path)
    src = py("import pandas as pd\ndf = pd.read_csv('orders.csv')\n")
    graph = build_graph([src])
    risk = criticality(graph, run_detectors(src))
    specs = generate(contract, profile, node_risk=risk)
    top = budget(specs, 3)
    assert len(top) == 3 and top[0].risk >= top[-1].risk >= max(s.risk for s in specs if s not in top) - 1e-9
    assert {s.kind for s in top} <= {"disjoint_rows", "disjoint_keys", "schema", "time_order"}


def test_emitted_suite_runs_under_pytest(tmp_path: Path) -> None:
    df, profile, contract = suite(tmp_path)
    specs = [s for s in generate(contract, profile) if s.needs == ["data"]]
    out = tmp_path / "suite"
    write_suite(specs, out, {"data": str(tmp_path / "orders.csv")})
    back, paths = load_suite(out / "checks.yaml")
    assert len(back) == len(specs) and paths["data"].endswith("orders.csv")
    ok = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(out)], capture_output=True, text=True, check=False
    )
    assert ok.returncode == 0, ok.stdout[-600:]
    bad = df.copy()
    bad.loc[:900, "channel"] = "fax"
    bad.to_csv(tmp_path / "orders.csv", index=False)
    fail = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(out)], capture_output=True, text=True, check=False
    )
    assert fail.returncode == 1 and "Why this test exists" in fail.stdout


def test_fit_score_reports_coverage_and_failures() -> None:
    leaky = py(
        "import pandas as pd\nfrom sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split\ndf = pd.read_csv('orders.csv')\n"
        "X = StandardScaler().fit_transform(df)\nX_tr, X_te = train_test_split(X)\n"
    )
    s = fit_score(leaky, run_detectors(leaky))
    assert s.score is not None and s.score < 100 and 0 < s.coverage < 1
    assert any(c.id == "leak.preprocessing" and c.passed is False and c.lines == [5] for c in s.checks)
    assert any(c.id == "split.temporal" and not c.judged for c in s.checks)  # no profile: can't be judged
    clean = py(
        "import pandas as pd\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te = train_test_split(pd.read_csv('a.csv'))\n"
    )
    c = fit_score(clean, run_detectors(clean))
    assert c.score == 100 and "FAIL" not in c.summary()
    assert (
        evaluate(generate({"dataset": "d", "columns": {}}, profile_frame(data(50), "d"))[0], {}).passed
        is None
    )

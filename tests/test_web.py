from pathlib import Path

import pytest
from helpers import py

from faultline.detectors import run_detectors
from faultline.discovery.graph import build_graph
from faultline.fitscore import fit_score
from faultline.web.store import Store
from faultline.web.views import graph_elements, render

CODE = (
    "import pandas as pd\nfrom sklearn.preprocessing import StandardScaler\n"
    "from sklearn.model_selection import train_test_split\ndf = pd.read_csv('orders.csv')\n"
    "X = StandardScaler().fit_transform(df)\nX_tr, X_te = train_test_split(X)\n"
)


def filled(tmp_path: Path) -> tuple[Store, int]:
    src = py(CODE, "train.py")
    findings = run_detectors(src)
    store = Store(tmp_path / "f.db")
    fit = [fit_score(src, findings).model_dump(mode="json")]
    scan_id = store.save_scan("repo", 1, build_graph([src]), findings, fit)
    return store, scan_id


def test_store_round_trips_scans_findings_checks_and_trend(tmp_path: Path) -> None:
    store, scan_id = filled(tmp_path)
    assert store.latest_scan() == scan_id and store.latest_scan("repo") == scan_id
    rows = store.findings(scan_id)
    assert rows and rows[0]["type"] == "data.leakage.preprocessing_before_split" and rows[0]["line"] == 5
    store.save_checks(
        scan_id,
        [
            {
                "id": "schema:orders.csv",
                "kind": "schema",
                "dataset": "orders.csv",
                "reason": "r",
                "risk": 2.5,
                "proven": True,
                "passed": False,
                "detail": "missing columns: ['x']",
            }
        ],
    )
    assert store.checks(scan_id)[0]["passed"] == 0 and store.checks(scan_id)[0]["proven"] == 1
    store.save_scan("repo", 1, build_graph([]), [])
    trend = store.trend("repo")
    assert [t["findings"] for t in trend] == [len(rows), 0]  # oldest first: the problem was fixed


def test_review_queue_decisions_become_feedback(tmp_path: Path) -> None:
    store, scan_id = filled(tmp_path)
    fid = store.findings(scan_id)[0]["id"]
    q = store.enqueue(scan_id, fid, "escalate", "no template", report="## Needs a human", model_prob=0.8)
    auto = store.enqueue(scan_id, fid, "fix", "verified template", patch="--- a/train.py")
    assert [r["id"] for r in store.queue(scan_id, "pending")] == [q]
    with pytest.raises(ValueError, match="decision"):
        store.decide(q, "maybe")
    assert store.decide(q, "rejected", "test fixture") and not store.decide(q, "approved")  # only once
    assert not store.decide(auto, "approved")  # automatic fixes are not queue items
    fb = store.feedback()
    assert len(fb) == 1 and fb[0]["status"] == "rejected" and fb[0]["type"].startswith("data.leakage")


def test_pages_render_and_escape(tmp_path: Path) -> None:
    store, scan_id = filled(tmp_path)
    fid = store.findings(scan_id)[0]["id"]
    store.enqueue(scan_id, fid, "escalate", "no template", report="<script>alert(1)</script>")
    index = render(store, "index")
    assert "Architecture map" in index and "preprocessing_before_split" in index and '"hot": true' in index
    agents = render(store, "agents", scan_id)
    assert "Needs your decision (1)" in agents and "<script>alert(1)</script>" not in agents
    assert "&lt;script&gt;" in agents  # report text is escaped
    fit = render(store, "fit")
    assert "/100" in fit and "Coverage:" in fit
    assert "No checks yet" in render(store, "checks")
    assert "No scans stored yet" in render(Store(tmp_path / "empty.db"), "index")


def test_graph_elements_mark_edges_at_vulnerable_nodes() -> None:
    graph = {
        "nodes": [
            {"id": "data:a.csv", "label": "a.csv", "kind": "dataset"},
            {"id": "file:t.py", "label": "t.py", "kind": "train"},
        ],
        "edges": [
            {"src": "data:a.csv", "dst": "file:t.py", "trust_boundary": True},
            {"src": "file:t.py", "dst": "gone"},
        ],
    }
    els = graph_elements(graph, [{"node_id": "file:t.py"}])
    edges = [e["data"] for e in els if "source" in e["data"]]
    assert len(edges) == 1 and edges[0]["hot"] and edges[0]["boundary"]
    assert [e["data"]["hot"] for e in els if "source" not in e["data"]] == [False, True]


def test_app_serves_pages_decisions_and_collector(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from faultline.web.app import create_app

    store, scan_id = filled(tmp_path)
    q = store.enqueue(scan_id, store.findings(scan_id)[0]["id"], "escalate", "no template", report="r")
    client = TestClient(create_app(tmp_path / "f.db"))
    assert client.get("/").status_code == 200 and "Architecture map" in client.get("/").text
    assert client.get("/api/findings").json()[0]["line"] == 5
    assert (
        client.post(
            f"/queue/{q}", data={"status": "approved", "note": "ok"}, follow_redirects=False
        ).status_code
        == 303
    )
    assert client.post(f"/queue/{q}", data={"status": "approved"}).status_code == 404
    ok = client.post("/api/collect", json={"name": "prod/orders", "rows": 10, "columns": []})
    assert ok.status_code == 200 and store.profiles()[0]["name"] == "prod/orders"
    assert client.post("/api/collect", json={"rows": [[1, 2]]}).status_code == 422  # rows are refused

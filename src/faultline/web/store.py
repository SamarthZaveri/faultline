"""SQLite store (stdlib sqlite3): scans, findings, checks, agent decisions, the review queue.

One file (`faultline.db` by default). Findings keep their full JSON; no raw data values are ever
stored (findings carry aggregates and masked snippets only). The review queue is the human in the
loop: each escalation waits for approve / reject / edit, and decided rows are the feedback the
triage policy is retrained on (`feedback()`).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from faultline.schema import Finding, PipelineGraph

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
  id INTEGER PRIMARY KEY AUTOINCREMENT, root TEXT NOT NULL, created_at TEXT NOT NULL,
  files INTEGER NOT NULL, graph TEXT NOT NULL, fit TEXT NOT NULL DEFAULT '[]');
CREATE TABLE IF NOT EXISTS findings (
  scan_id INTEGER NOT NULL, id TEXT NOT NULL, type TEXT NOT NULL, severity TEXT NOT NULL,
  confidence REAL NOT NULL, file TEXT NOT NULL, line INTEGER, node_id TEXT, title TEXT NOT NULL,
  rule_id TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY (scan_id, id));
CREATE TABLE IF NOT EXISTS checks (
  scan_id INTEGER NOT NULL, id TEXT NOT NULL, kind TEXT NOT NULL, dataset TEXT NOT NULL,
  reason TEXT NOT NULL, risk REAL NOT NULL, proven INTEGER, passed INTEGER, detail TEXT,
  PRIMARY KEY (scan_id, id));
CREATE TABLE IF NOT EXISTS queue (
  id INTEGER PRIMARY KEY AUTOINCREMENT, scan_id INTEGER NOT NULL, finding_id TEXT NOT NULL,
  action TEXT NOT NULL, reason TEXT NOT NULL, report TEXT NOT NULL DEFAULT '',
  patch TEXT NOT NULL DEFAULT '', model_prob REAL, status TEXT NOT NULL DEFAULT 'pending',
  note TEXT NOT NULL DEFAULT '', decided_at TEXT);
CREATE TABLE IF NOT EXISTS profiles (
  name TEXT PRIMARY KEY, received_at TEXT NOT NULL, body TEXT NOT NULL);
"""
DECISIONS = ("approved", "rejected", "edited")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path | str = "faultline.db") -> None:
        self.path = str(path)
        with self._db() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    # ---- scans and findings
    def save_scan(
        self,
        root: str,
        files: int,
        graph: PipelineGraph,
        findings: Sequence[Finding],
        fit: Sequence[dict[str, Any]] = (),
    ) -> int:
        with self._db() as db:
            cur = db.execute(
                "INSERT INTO scans (root, created_at, files, graph, fit) VALUES (?, ?, ?, ?, ?)",
                (root, _now(), files, graph.model_dump_json(), json.dumps(list(fit))),
            )
            scan_id = int(cur.lastrowid or 0)
            db.executemany(
                "INSERT OR REPLACE INTO findings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        scan_id,
                        f.id,
                        f.type,
                        str(f.severity),
                        f.confidence,
                        f.location.file,
                        f.location.line_start,
                        f.location.node_id,
                        f.title,
                        f.evidence.rule_id,
                        f.model_dump_json(),
                    )
                    for f in findings
                ],
            )
        return scan_id

    def scans(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._db() as db:
            rows = db.execute(
                "SELECT s.id, s.root, s.created_at, s.files, COUNT(f.id) AS findings FROM scans s "
                "LEFT JOIN findings f ON f.scan_id = s.id GROUP BY s.id ORDER BY s.id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def latest_scan(self, root: str | None = None) -> int | None:
        with self._db() as db:
            q = "SELECT MAX(id) AS id FROM scans" + (" WHERE root = ?" if root else "")
            row = db.execute(q, (root,) if root else ()).fetchone()
        return int(row["id"]) if row and row["id"] is not None else None

    def scan(self, scan_id: int) -> dict[str, Any] | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["graph"] = json.loads(out["graph"])
        out["fit"] = json.loads(out["fit"])
        return out

    def findings(self, scan_id: int) -> list[dict[str, Any]]:
        order = "CASE severity WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 WHEN 'low' THEN 3 ELSE 4 END"
        with self._db() as db:
            rows = db.execute(
                f"SELECT * FROM findings WHERE scan_id = ? ORDER BY {order}, file, line",
                (scan_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def trend(self, root: str, limit: int = 30) -> list[dict[str, Any]]:
        """Findings per scan of one repo, oldest first: the monitoring view."""
        with self._db() as db:
            rows = db.execute(
                "SELECT s.id, s.created_at, COUNT(f.id) AS findings, "
                "SUM(CASE WHEN f.severity IN ('critical', 'high') THEN 1 ELSE 0 END) AS serious "
                "FROM scans s LEFT JOIN findings f ON f.scan_id = s.id WHERE s.root = ? "
                "GROUP BY s.id ORDER BY s.id DESC LIMIT ?",
                (root, limit),
            ).fetchall()
        return [dict(r) | {"serious": r["serious"] or 0} for r in reversed(rows)]

    # ---- checks
    def save_checks(self, scan_id: int, checks: Sequence[dict[str, Any]]) -> None:
        with self._db() as db:
            db.executemany(
                "INSERT OR REPLACE INTO checks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        scan_id,
                        c["id"],
                        c["kind"],
                        c["dataset"],
                        c["reason"],
                        c.get("risk", 0.0),
                        _flag(c.get("proven")),
                        _flag(c.get("passed")),
                        c.get("detail"),
                    )
                    for c in checks
                ],
            )

    def checks(self, scan_id: int) -> list[dict[str, Any]]:
        with self._db() as db:
            rows = db.execute(
                "SELECT * FROM checks WHERE scan_id = ? ORDER BY risk DESC, id", (scan_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- agents and the review queue
    def enqueue(
        self, scan_id: int, finding_id: str, action: str, reason: str, report: str = "", patch: str = "",
        model_prob: float | None = None,
    ) -> int:  # fmt: skip
        status = "pending" if action == "escalate" else "auto"
        with self._db() as db:
            cur = db.execute(
                "INSERT INTO queue (scan_id, finding_id, action, reason, report, patch, model_prob, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (scan_id, finding_id, action, reason, report, patch, model_prob, status),
            )
            return int(cur.lastrowid or 0)

    def queue(self, scan_id: int | None = None, status: str | None = None) -> list[dict[str, Any]]:
        where: list[str] = []
        args: list[Any] = []
        if scan_id is not None:
            where.append("q.scan_id = ?")
            args.append(scan_id)
        if status is not None:
            where.append("q.status = ?")
            args.append(status)
        sql = (
            "SELECT q.*, f.type, f.severity, f.file, f.line, f.title FROM queue q "
            "LEFT JOIN findings f ON f.scan_id = q.scan_id AND f.id = q.finding_id"
            + (" WHERE " + " AND ".join(where) if where else "")
            + " ORDER BY q.id"
        )
        with self._db() as db:
            return [dict(r) for r in db.execute(sql, args).fetchall()]

    def decide(self, queue_id: int, status: str, note: str = "") -> bool:
        if status not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}")
        with self._db() as db:
            cur = db.execute(
                "UPDATE queue SET status = ?, note = ?, decided_at = ? WHERE id = ? AND status = 'pending'",
                (status, note, _now(), queue_id),
            )
            return cur.rowcount == 1

    def feedback(self) -> list[dict[str, Any]]:
        """Decided escalations: the human's verdict per finding type, for retraining triage."""
        return [r for r in self.queue() if r["status"] in DECISIONS]

    # ---- production collectors (aggregates only)
    def save_profile(self, name: str, body: dict[str, Any]) -> None:
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO profiles VALUES (?, ?, ?)", (name, _now(), json.dumps(body)))

    def profiles(self) -> list[dict[str, Any]]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM profiles ORDER BY name").fetchall()
        return [dict(r) | {"body": json.loads(r["body"])} for r in rows]


def _flag(v: Any) -> int | None:
    return None if v is None else int(bool(v))

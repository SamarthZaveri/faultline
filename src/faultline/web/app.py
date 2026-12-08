"""FastAPI app: the dashboard pages, the review-queue decisions, and the aggregate-only collector.

Needs the `web` extra (`pip install -e ".[web]"`). All logic is in `store` and `views`; this file
only maps URLs to them. The collector endpoint accepts a DatasetProfile (aggregates: counts,
rates, kinds) and rejects anything else, so production never sends rows (rule 6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from faultline.contract import DatasetProfile
from faultline.web.store import DECISIONS, Store
from faultline.web.views import render


def create_app(db: Path | str = "faultline.db") -> Any:
    from fastapi import FastAPI, Form, HTTPException
    from fastapi.responses import HTMLResponse, RedirectResponse

    store = Store(db)
    app = FastAPI(title="FaultLine", docs_url=None, redoc_url=None)

    def page(name: str, scan: int | None) -> HTMLResponse:
        return HTMLResponse(render(store, name, scan))

    @app.get("/", response_class=HTMLResponse)
    def index(scan: int | None = None) -> HTMLResponse:
        return page("index", scan)

    @app.get("/checks", response_class=HTMLResponse)
    def checks(scan: int | None = None) -> HTMLResponse:
        return page("checks", scan)

    @app.get("/fit", response_class=HTMLResponse)
    def fit(scan: int | None = None) -> HTMLResponse:
        return page("fit", scan)

    @app.get("/agents", response_class=HTMLResponse)
    def agents(scan: int | None = None) -> HTMLResponse:
        return page("agents", scan)

    @app.post("/queue/{queue_id}")
    def decide(queue_id: int, status: str = Form(...), note: str = Form("")) -> RedirectResponse:
        if status not in DECISIONS:
            raise HTTPException(400, f"status must be one of {DECISIONS}")
        if not store.decide(queue_id, status, note):
            raise HTTPException(404, "no pending item with that id")
        return RedirectResponse("/agents", status_code=303)

    @app.get("/api/scans")
    def scans() -> list[dict[str, Any]]:
        return store.scans()

    @app.get("/api/findings")
    def findings(scan: int | None = None) -> list[dict[str, Any]]:
        sid = scan or store.latest_scan()
        return store.findings(sid) if sid is not None else []

    @app.post("/api/collect")
    def collect(profile: DatasetProfile) -> dict[str, str]:
        """Production collectors post a dataset profile: aggregates only, validated by the schema."""
        store.save_profile(profile.name, profile.model_dump(mode="json"))
        return {"stored": profile.name}

    return app

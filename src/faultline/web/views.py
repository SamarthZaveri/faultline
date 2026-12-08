"""The dashboard pages, rendered from the store with Jinja2 (no web framework needed here).

Sections, in the order PHASES 7 sets: 1. architecture map (red edges at vulnerable points),
2. test suite, 3. fit score, 4. agents (decisions and the human review queue). Templates live in
this module so the package ships without data files. Everything is escaped by Jinja2 autoescape;
the graph goes to the page as JSON for Cytoscape.js.
"""

from __future__ import annotations

import json
from typing import Any

from jinja2 import DictLoader, Environment, select_autoescape
from markupsafe import Markup

from faultline.web.store import Store

BASE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FaultLine · {{ title }}</title>
<style>
:root{--bg:#fafafa;--fg:#1c1c1c;--muted:#666;--card:#fff;--line:#ddd;--red:#c0392b;--amber:#b9770e;--green:#1e8449;--blue:#1f5fa8}
@media (prefers-color-scheme: dark){:root{--bg:#161616;--fg:#eee;--muted:#aaa;--card:#202020;--line:#383838;--red:#ff7b6b;--amber:#f0b24a;--green:#5fd08a;--blue:#7fb4ff}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
header{padding:12px 16px;border-bottom:1px solid var(--line);display:flex;gap:16px;flex-wrap:wrap;align-items:baseline}
header a{color:var(--blue);text-decoration:none}header b{font-size:17px}
main{padding:16px;max-width:1200px;margin:auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;margin-bottom:16px;overflow-x:auto}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}.muted{color:var(--muted)}
.sev-critical,.sev-high,.fail{color:var(--red);font-weight:600}.sev-medium{color:var(--amber)}.pass{color:var(--green)}
#graph{height:460px}pre{white-space:pre-wrap;margin:0;font-size:13px}
button,select,input{font:inherit;padding:4px 8px}details{margin:4px 0}
</style></head><body>
<header><b>FaultLine</b>
<a href="/?scan={{ scan_id }}">1 Architecture</a><a href="/checks?scan={{ scan_id }}">2 Tests</a>
<a href="/fit?scan={{ scan_id }}">3 Fit score</a><a href="/agents?scan={{ scan_id }}">4 Agents</a>
<span class="muted">scan {{ scan_id }} · {{ root }}</span></header>
<main>{% block main %}{% endblock %}</main></body></html>"""

INDEX = """{% extends "base" %}{% block main %}
<div class="card"><h3>Architecture map</h3>
<p class="muted">Files and the datasets they read or write; red marks a file with findings, dashed edges are data
crossing the trust boundary. Files with no data link and no finding are left out{% if hidden %} ({{ hidden }}){% endif %}.
Hover a node for its path; scroll to zoom.</p>
<div id="graph"></div></div>
<div class="card"><h3>Findings ({{ findings|length }})</h3>
<table><tr><th>Severity</th><th>Type</th><th>Where</th><th>What</th></tr>
{% for f in findings %}<tr><td class="sev-{{ f.severity }}">{{ f.severity }}</td><td>{{ f.type }}</td>
<td>{{ f.file }}{% if f.line %}:{{ f.line }}{% endif %}</td><td>{{ f.title }}</td></tr>
{% else %}<tr><td colspan="4" class="muted">No findings.</td></tr>{% endfor %}</table></div>
<div class="card"><h3>Trend</h3><table><tr><th>Scan</th><th>When</th><th>Findings</th><th>Critical + high</th></tr>
{% for t in trend %}<tr><td>{{ t.id }}</td><td>{{ t.created_at }}</td><td>{{ t.findings }}</td><td>{{ t.serious }}</td></tr>{% endfor %}
</table></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/cytoscape/3.30.2/cytoscape.min.js"></script>
<script>
const g = {{ graph_json }};
if (window.cytoscape) {
 const cy = cytoscape({container: document.getElementById('graph'), elements: g,
  layout: {name: 'cose', padding: 30, nodeRepulsion: 9000, idealEdgeLength: 70, componentSpacing: 60, animate: false},
  style: [
    {selector: 'node', style: {'label': 'data(label)', 'font-size': 10, 'background-color': '#7f8c8d', 'color': '#888'}},
    {selector: 'node[kind = "dataset"]', style: {'shape': 'round-rectangle', 'background-color': '#1f5fa8'}},
    {selector: 'node[?hot]', style: {'background-color': '#c0392b'}},
    {selector: 'edge', style: {'width': 1.5, 'curve-style': 'bezier', 'target-arrow-shape': 'triangle', 'line-color': '#999', 'target-arrow-color': '#999'}},
    {selector: 'edge[?hot]', style: {'line-color': '#c0392b', 'target-arrow-color': '#c0392b', 'width': 3}},
    {selector: 'edge[?boundary]', style: {'line-style': 'dashed'}}
  ]});
 cy.nodes().forEach(n => n.on('mouseover', () => { document.getElementById('graph').title = n.data('path'); }));
}
</script>{% endblock %}"""

CHECKS = """{% extends "base" %}{% block main %}
<div class="card"><h3>Test suite ({{ checks|length }} checks)</h3>
<p class="muted">Highest risk first. Each check was proven by mutation: it fails on the fault it guards and passes on clean data.</p>
<table><tr><th>Risk</th><th>Check</th><th>Proven</th><th>Last run</th><th>Why it exists</th></tr>
{% for c in checks %}<tr><td>{{ "%.1f"|format(c.risk) }}</td><td>{{ c.id }}</td>
<td>{{ "yes" if c.proven == 1 else "not yet" if c.proven is none else "no" }}</td>
<td class="{{ 'pass' if c.passed == 1 else 'fail' if c.passed == 0 else 'muted' }}">{{ "pass" if c.passed == 1 else "FAIL" if c.passed == 0 else "not run" }}{% if c.detail %} · {{ c.detail }}{% endif %}</td>
<td>{{ c.reason }}</td></tr>
{% else %}<tr><td colspan="5" class="muted">No checks yet: run <code>faultline checks generate</code>.</td></tr>{% endfor %}
</table></div>{% endblock %}"""

FIT = """{% extends "base" %}{% block main %}
{% for s in fit %}<div class="card"><h3>{{ s.file }}: {% if s.score is none %}not judged{% else %}{{ "%.0f"|format(s.score) }}/100{% endif %}</h3>
<p class="muted">Coverage: {{ s.judged }} of {{ s.total }} checks could be judged ({{ "%.0f"|format(s.coverage * 100) }}%).
A score on low coverage is less certain.</p>
<table><tr><th>Area</th><th>Check</th><th>Result</th><th>Lines</th></tr>
{% for c in s.checks %}{% if c.judged %}<tr><td>{{ c.area }}</td><td>{{ c.what }}</td>
<td class="{{ 'pass' if c.passed else 'fail' }}">{{ "pass" if c.passed else "FAIL (-" ~ c.weight ~ ")" }}</td>
<td>{{ c.lines|join(", ") }}</td></tr>{% endif %}{% endfor %}</table></div>
{% else %}<div class="card muted">No fit scores: scan with a dataset profile (<code>--profiles</code>).</div>{% endfor %}
{% endblock %}"""

AGENTS = """{% extends "base" %}{% block main %}
<div class="card"><h3>Needs your decision ({{ pending|length }})</h3>
{% for q in pending %}<details><summary><span class="sev-{{ q.severity }}">{{ q.severity }}</span> {{ q.type }} · {{ q.file }}{% if q.line %}:{{ q.line }}{% endif %}</summary>
<pre>{{ q.report }}</pre>
<form method="post" action="/queue/{{ q.id }}"><select name="status"><option value="approved">Approve (real problem, I'll fix it)</option>
<option value="rejected">Reject (false positive)</option><option value="edited">Edited (fixed differently)</option></select>
<input name="note" placeholder="note" size="40"> <button>Save</button></form></details>
{% else %}<p class="muted">Nothing is waiting.</p>{% endfor %}</div>
<div class="card"><h3>What the agents did</h3>
<table><tr><th>Action</th><th>Finding</th><th>Where</th><th>Reason</th><th>Status</th></tr>
{% for q in done %}<tr><td>{{ q.action }}</td><td>{{ q.type }}</td><td>{{ q.file }}{% if q.line %}:{{ q.line }}{% endif %}</td>
<td>{{ q.reason }}{% if q.patch %}<details><summary>patch</summary><pre>{{ q.patch }}</pre></details>{% endif %}</td>
<td>{{ q.status }}{% if q.note %} · {{ q.note }}{% endif %}</td></tr>
{% else %}<tr><td colspan="5" class="muted">No agent run stored: <code>faultline agents run REPO --db faultline.db</code>.</td></tr>{% endfor %}
</table></div>{% endblock %}"""

ENV = Environment(
    loader=DictLoader({"base": BASE, "index": INDEX, "checks": CHECKS, "fit": FIT, "agents": AGENTS}),
    autoescape=select_autoescape(default=True, default_for_string=True),
)


def graph_elements(graph: dict[str, Any], findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cytoscape elements; `hot` marks nodes with findings and every edge touching one. Nodes with
    neither an edge nor a finding are left out (a big repo has many unconnected files)."""
    hot = {f["node_id"] for f in findings if f.get("node_id")}
    ids = {n["id"] for n in graph.get("nodes", [])}
    edges = [e for e in graph.get("edges", []) if e["src"] in ids and e["dst"] in ids]
    linked = {e["src"] for e in edges} | {e["dst"] for e in edges}
    out: list[dict[str, Any]] = [
        {
            "data": {
                "id": n["id"],
                "label": str(n["label"]).replace("\\", "/").rsplit("/", 1)[-1],
                "path": n["label"],
                "kind": n["kind"],
                "hot": n["id"] in hot,
            }
        }
        for n in graph.get("nodes", [])
        if n["id"] in linked or n["id"] in hot
    ]
    out += [
        {
            "data": {
                "id": f"e{i}",
                "source": e["src"],
                "target": e["dst"],
                "hot": e["src"] in hot or e["dst"] in hot,
                "boundary": bool(e.get("trust_boundary")),
            }
        }
        for i, e in enumerate(edges)
    ]
    return out


def _context(store: Store, scan_id: int | None) -> dict[str, Any] | None:
    scan_id = scan_id or store.latest_scan()
    scan = store.scan(scan_id) if scan_id is not None else None
    if scan is None:
        return None
    return {"scan_id": scan["id"], "root": scan["root"], "scan": scan}


EMPTY = "<!doctype html><title>FaultLine</title><p>No scans stored yet. Run <code>faultline monitor REPO --db faultline.db</code>.</p>"


def render(store: Store, page: str, scan_id: int | None = None) -> str:
    ctx = _context(store, scan_id)
    if ctx is None:
        return EMPTY
    sid, scan = ctx["scan_id"], ctx["scan"]
    if page == "index":
        findings = store.findings(sid)
        elements = graph_elements(scan["graph"], findings)
        graph = json.dumps(elements).replace("</", "<\\/")
        shown = sum(1 for e in elements if "source" not in e["data"])
        ctx |= {
            "hidden": len(scan["graph"].get("nodes", [])) - shown,
            "title": "Architecture",
            "findings": findings,
            "trend": store.trend(scan["root"]),
            "graph_json": Markup(graph),
        }
    elif page == "checks":
        ctx |= {"title": "Tests", "checks": store.checks(sid)}
    elif page == "fit":
        ctx |= {"title": "Fit score", "fit": scan["fit"]}
    elif page == "agents":
        rows = store.queue(sid)
        ctx |= {
            "title": "Agents",
            "pending": [r for r in rows if r["status"] == "pending"],
            "done": [r for r in rows if r["status"] != "pending"],
        }
    else:
        raise KeyError(page)
    return ENV.get_template(page).render(**ctx)

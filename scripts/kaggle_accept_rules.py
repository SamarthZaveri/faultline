"""Accept competition rules on kaggle.com for every allowed competition in the corpus (one time).

The Kaggle API cannot accept rules, and a download fails with 403 until they are. This script
opens a real browser with a persistent profile (you sign in once; later runs reuse the session).

For each competition:
1. ask the API for its smallest file: if that downloads, access is already granted;
2. otherwise open the competition page, click "Join Competition" / "Late Submission" (finished
   competitions) or "I Understand and Accept", then accept the rules dialog that opens;
3. ask the API again. Only a successful download counts as accepted.
When no button matches, the visible button labels are printed so the flow can be fixed. It never
submits anything else and never stores your password.

    .venv\\Scripts\\pip install -e ".[corpus]" && .venv\\Scripts\\playwright install chromium
    .venv\\Scripts\\python scripts\\kaggle_accept_rules.py [--only slug ...] [--dry-run]
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from faultline.eval.corpus import DEFAULT_MANIFEST, load_manifest
from faultline.eval.datasets import DataConfig, competitions

PROFILE_DIR = Path.home() / ".faultline" / "kaggle-browser"
OPEN_DIALOG = re.compile(
    r"join competition|late submission|accept rules|i understand and accept", re.IGNORECASE
)
CONFIRM = re.compile(r"i understand and accept|^accept$|i agree", re.IGNORECASE)


def can_download(api: Any, slug: str) -> bool:
    """Download the competition's smallest file to a temp dir: the only reliable access check."""
    try:
        files = getattr(api.competition_list_files(slug), "files", None) or []
        if not files:
            return False
        smallest = min(files, key=lambda f: int(getattr(f, "total_bytes", 0) or 0))
        with tempfile.TemporaryDirectory() as tmp:
            api.competition_download_file(slug, smallest.name, path=tmp, quiet=True)
        return True
    except Exception:  # noqa: BLE001  the kaggle client raises plain HTTPError / ApiException on 403
        return False


def click_first(page: Any, pattern: re.Pattern[str]) -> bool:
    for role in ("button", "link"):
        loc = page.get_by_role(role, name=pattern)
        if loc.count():
            loc.first.click()
            return True
    return False


def visible_buttons(page: Any) -> list[str]:
    names = []
    for b in page.get_by_role("button").all()[:40]:
        try:
            text = (b.inner_text(timeout=500) or "").strip()
        except Exception:  # noqa: BLE001, S112  a button that vanished mid-read: skip it
            continue
        if text and len(text) < 40:
            names.append(text)
    return sorted(set(names))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true", help="check access and open pages, click nothing")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    args = ap.parse_args()
    from kaggle.api.kaggle_api_extended import KaggleApi
    from playwright.sync_api import Error as PwError
    from playwright.sync_api import sync_playwright

    api = KaggleApi()
    api.authenticate()
    config = DataConfig.load()
    slugs = [c for c, _ in competitions(load_manifest(Path(args.manifest)), config) if c not in config.skip]
    if args.only:
        slugs = [c for c in slugs if c in set(args.only)]
    todo = []
    already = []
    for slug in slugs:
        if can_download(api, slug):
            already.append(slug)
            print(f"ok       {slug} (download allowed)")
        else:
            todo.append(slug)
    print(f"\n{len(already)} already allowed, {len(todo)} need the rules accepted\n", flush=True)
    if not todo:
        return 0
    done: list[str] = []
    failed: list[str] = []
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        ctx = pw.chromium.launch_persistent_context(str(PROFILE_DIR), headless=False)
        page = ctx.new_page()
        page.goto("https://www.kaggle.com/")
        input(
            "Log in to Kaggle in the browser window (skip if it already shows you signed in).\n"
            "When the Kaggle home page shows your avatar, press Enter here... "
        )
        for slug in todo:
            url = f"https://www.kaggle.com/competitions/{slug}"
            try:
                for attempt in range(2):  # a late login redirect can interrupt the first navigation
                    try:
                        page.goto(url, wait_until="domcontentloaded")
                        break
                    except PwError:
                        if attempt:
                            raise
                        time.sleep(3)
                page.wait_for_timeout(3000)
                if args.dry_run:
                    print(f"would    {slug}   buttons: {visible_buttons(page)}")
                    continue
                opened = click_first(page, OPEN_DIALOG)
                if not opened:  # some competitions put the button on the rules tab
                    page.goto(f"{url}/rules", wait_until="domcontentloaded")
                    page.wait_for_timeout(3000)
                    opened = click_first(page, OPEN_DIALOG)
                if opened:
                    page.wait_for_timeout(2000)
                    click_first(page, CONFIRM)  # the rules dialog (absent when one click was enough)
                    page.wait_for_timeout(3000)
                if can_download(api, slug):
                    done.append(slug)
                    print(f"accepted {slug}")
                else:
                    failed.append(slug)
                    seen = visible_buttons(page)
                    why = (
                        "clicked, but downloads are still refused"
                        if opened
                        else "no join/accept button found"
                    )
                    print(f"FAILED   {slug} ({why}; buttons on the page: {seen})")
            except PwError as e:  # timeouts and interrupted navigations: report and go on
                failed.append(slug)
                print(f"FAILED   {slug} ({type(e).__name__}: {str(e).splitlines()[0][:80]})")
        ctx.close()
    print(f"\naccepted {len(done)}, already {len(already)}, failed {len(failed)}")
    if failed:
        print("open these by hand (Join Competition / Late Submission, then accept):")
        for s in failed:
            print(f"  https://www.kaggle.com/competitions/{s}/rules")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

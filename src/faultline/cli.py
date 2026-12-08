"""faultline scan | corpus | bench | benchmark | data | baseline"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from faultline.contract import load_profiles, save_profile
from faultline.eval import baseline, yang
from faultline.eval.bench import run_bench, summarize
from faultline.eval.build import dedupe_corpus, load_excluded, save_dedupe
from faultline.eval.corpus import (
    DEFAULT_DEDUPE,
    DEFAULT_MANIFEST,
    DEFAULT_REPOS,
    Manifest,
    fetch,
    fetch_kaggle,
    kernel_changed,
    load_manifest,
    save_manifest,
)
from faultline.eval.discover import (
    KaggleApiSource,
    discover_github,
    discover_kaggle,
    resolve_author_overlap,
)
from faultline.eval.extract import DEFAULT_EXTRACTS, write_extracts
from faultline.eval.labels import load_labels, load_notebook_labels
from faultline.eval.notebooks import LabeledNotebook, iter_labeled, run_label_bench, summarize_label_bench
from faultline.scan import scan
from faultline.schema import Finding, Severity

REPORTS = Path("reports")


def _cmd_scan(args: argparse.Namespace) -> int:
    profiles = load_profiles(Path(args.profiles)) if args.profiles else []
    result = scan(Path(args.path), profiles, Path(args.model) if args.model else None)
    if args.out:
        Path(args.out).write_text(result.model_dump_json(indent=2), encoding="utf-8")
    kinds: dict[str, int] = {}
    for n in result.graph.nodes:
        kinds[n.kind.value] = kinds.get(n.kind.value, 0) + 1
    print(f"{result.files_scanned} files, graph: {kinds}, parse errors: {len(result.parse_errors)}")
    for f in result.findings:
        loc = f"{f.location.file}:{f.location.line_start}"
        print(f"[{f.severity:8s}] {f.type:42s} {loc}  {f.title}")
    print(f"{len(result.findings)} findings")
    if args.fail_on:
        threshold = Severity(args.fail_on).rank
        if any(f.severity.rank <= threshold for f in result.findings):
            return 1
    return 0


# Projects that use ML pipelines (not ML frameworks/tools), where data and pipeline bugs live.
GITHUB_QUERIES = (
    "topic:kaggle-solution stars:>20",
    "topic:kaggle-competition language:Jupyter Notebook stars:>20",
    "end-to-end machine learning project language:Jupyter Notebook stars:>20",
    "topic:machine-learning-projects language:Jupyter Notebook stars:>20",
    "topic:data-science-project stars:>20",
    "mlops project pipeline language:Python stars:>20",
    "topic:airflow topic:machine-learning stars:>20",
    "churn prediction language:Jupyter Notebook stars:>20",
    "fraud detection model language:Jupyter Notebook stars:>20",
    "credit risk model language:Jupyter Notebook stars:>20",
    "house price prediction language:Jupyter Notebook stars:>20",
    "feature engineering pipeline language:Jupyter Notebook stars:>20",
)
COMPETITIONS = Path(DEFAULT_MANIFEST).parent / "kaggle_competitions.txt"


def _kaggle_source() -> KaggleApiSource | None:
    try:
        return KaggleApiSource()
    except ModuleNotFoundError as e:
        print(f"kaggle client unavailable ({e.name} missing): pip install -e .[corpus]")
    except (OSError, ValueError, SystemExit) as e:  # kaggle's client exits when not logged in
        print(rf"kaggle auth failed ({e}). Log in once with: .venv\Scripts\kaggle auth login")
    return None


def _cmd_corpus_discover(args: argparse.Namespace) -> int:
    path = Path(args.manifest)
    manifest = load_manifest(path)
    new = []
    if args.github:
        found = discover_github(list(GITHUB_QUERIES), manifest, limit=args.github)
        print(f"github: {len(found)} new repos")
        new += found
    if args.kaggle:
        source = _kaggle_source()
        if source is None:
            return 1
        known = {e.competition for e in manifest.repos}
        comps = [c.strip() for c in COMPETITIONS.read_text(encoding="utf-8").splitlines()]
        comps = [c for c in comps if c and not c.startswith("#") and c not in known]
        found, skipped = discover_kaggle(source, comps, per_competition=args.kaggle)
        print(f"kaggle: {len(found)} competitions, {sum(len(e.kernels) for e in found)} notebooks")
        if skipped:
            print(f"kaggle: skipped (not found / no python notebooks): {', '.join(skipped)}")
        new += found
    entries, dropped = resolve_author_overlap([*manifest.repos, *new])
    if dropped:
        print(f"dropped {len(dropped)} notebooks whose author lives in another split")
    save_manifest(Manifest(repos=entries), path)
    print(f"manifest: {len(entries)} entries -> {path}")
    return 0


def _cmd_corpus_data(args: argparse.Namespace) -> int:
    from faultline.eval import datasets

    config = datasets.DataConfig.load(Path(args.config))
    manifest = load_manifest(Path(args.manifest))
    data_dir = Path(args.data_dir)
    labels = load_labels()
    wanted = {c for c, s in datasets.competitions(manifest, config) if not args.split or s == args.split}
    if args.only:
        wanted &= set(args.only)
    failed: list[str] = []
    for st in datasets.status(manifest, config, data_dir):
        if st.competition not in wanted:
            continue
        if args.fetch and st.state == "missing":
            try:
                st = datasets.fetch(st.competition, data_dir, config)
                print(
                    f"fetched  {st.competition:50s} {st.reason or (f'{st.size_gb:.2f} GB' if st.size_gb else '')}"
                )
            except Exception as e:  # noqa: BLE001  (kaggle raises plain exceptions for 403: rules)
                failed.append(st.competition)
                print(f"FAILED   {st.competition:50s} {type(e).__name__}: {str(e)[:80]}")
                continue
        if args.reprofile and st.state != "skipped":
            try:
                if args.fetch and datasets.raw_state(data_dir / st.competition / "raw").state != "raw":
                    datasets.fetch(st.competition, data_dir, config)  # raw deleted by an earlier --sample
                st = datasets.reprofile(st.competition, data_dir, labels.get(st.competition))
            except Exception as e:  # noqa: BLE001  one odd file must not stop the other competitions
                failed.append(st.competition)
                print(f"FAILED   {st.competition:50s} profiling: {type(e).__name__}: {str(e)[:80]}")
                continue
            print(f"{st.state:8s} {st.competition:50s} {st.reason}")
            continue
        if args.sample and st.state == "raw":
            try:
                st = datasets.sample(
                    st.competition, data_dir, labels.get(st.competition), keep_raw=args.keep_raw
                )
            except Exception as e:  # noqa: BLE001  one odd file must not stop the other competitions
                failed.append(st.competition)
                print(f"FAILED   {st.competition:50s} sampling: {type(e).__name__}: {str(e)[:80]}")
                continue
            print(f"{st.state:8s} {st.competition:50s} {st.reason}")
        elif not (args.fetch or args.sample):
            print(f"{st.state:8s} {st.competition:50s} {st.reason}")
    if failed:
        print(
            f"\n{len(failed)} failed: {', '.join(failed)}. A 403 means the rules are not accepted"
            " (scripts/kaggle_accept_rules.py); anything else, paste the FAILED lines"
        )
        return 1
    return 0


def _cmd_corpus_fetch(args: argparse.Namespace) -> int:
    path = Path(args.manifest)
    manifest = load_manifest(path)
    repos = Path(args.repos)
    source = None
    updated = []
    failed: list[str] = []
    for entry in manifest.repos:
        if args.split and entry.split != args.split:
            updated.append(entry)
            continue
        if entry.source == "github":
            print(f"fetching {entry.name} ({entry.split}) @ {(entry.commit or '')[:10]}", flush=True)
            try:
                fetch(entry, repos)
            except subprocess.CalledProcessError as e:
                failed.append(entry.name)
                print(f"  failed: {(e.stderr or '').strip().splitlines()[-1:] or e}")
            updated.append(entry)
            continue
        source = source or _kaggle_source()
        if source is None:
            return 1
        print(f"fetching {entry.name} ({entry.split}): {len(entry.kernels)} notebooks", flush=True)
        entry = fetch_kaggle(entry, source, repos)
        changed = [k.ref for k in entry.kernels if kernel_changed(k, repos, entry.name)]
        if changed:
            print(f"  warning: changed since first pull: {', '.join(changed)}")
        updated.append(entry)
    save_manifest(Manifest(repos=updated), path)
    if failed:
        print(f"{len(failed)} failed (bench reports them as missing): {', '.join(failed)}")
    return 0


def _cmd_corpus_dedupe(args: argparse.Namespace) -> int:
    report = dedupe_corpus(load_manifest(Path(args.manifest)), Path(args.repos))
    save_dedupe(report, DEFAULT_DEDUPE)
    near = sum(d.kind == "near" for d in report.excluded.values())
    print(f"files by split: {report.files_by_split}")
    print(f"kept by split:  {report.kept_by_split}")
    print(
        f"excluded {len(report.excluded)} ({near} near-duplicates); {report.cross_split} copied across splits"
    )
    return 0


def _cmd_corpus_extract(args: argparse.Namespace) -> int:
    if args.split == "test" and not args.final:
        print("the test split is held out: label it last, with --final")
        return 2
    out = Path(args.out)
    n = write_extracts(
        load_manifest(Path(args.manifest)), Path(args.repos), args.split, load_excluded(DEFAULT_DEDUPE), out
    )
    print(f"{n} notebooks -> {out / args.split}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    report = run_bench(
        load_manifest(Path(args.manifest)),
        args.split,
        Path(args.repos),
        per_mutator=args.per_mutator,
        seed=args.seed,
        final=args.final,
        triage_dir=Path(args.manifest).parent / "triage",
        excluded=load_excluded(DEFAULT_DEDUPE),
    )
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out = REPORTS / f"bench_{args.split}_{stamp}.json"
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(summarize(report))
    print(f"\nwrote {out}")
    return 0


def _labeled(split: str, final: bool, manifest: str, repos: str) -> list[LabeledNotebook]:
    return list(
        iter_labeled(
            load_manifest(Path(manifest)),
            Path(repos),
            split,  # type: ignore[arg-type]
            load_notebook_labels(),
            load_labels(),
            excluded=load_excluded(DEFAULT_DEDUPE),
            final=final,
        )
    )


def _write_report(name: str, payload: str) -> Path:
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"{name}_{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    out.write_text(payload, encoding="utf-8")
    return out


def _cmd_labels_bench(args: argparse.Namespace) -> int:
    if args.split == "test" and not args.final:
        print("the test split is held out: run it once, with --final")
        return 2
    notebooks = _labeled(args.split, args.final, args.manifest, args.repos)
    report = run_label_bench(notebooks, args.split, context=not args.no_context)
    print(summarize_label_bench(report))
    print(f"\nwrote {_write_report(f'labels_rules_{args.split}', report.model_dump_json(indent=2))}")
    return 0


def _cmd_labels_model(args: argparse.Namespace) -> int:
    if args.eval == "test" and not args.final:
        print("the test split is held out: run it once, with --final")
        return 2
    from faultline.eval.notebook_model import summarize_model, train_and_evaluate  # data + ml extras

    train = _labeled("train", False, args.manifest, args.repos)
    evaluate = _labeled(args.eval, args.final, args.manifest, args.repos)
    report = train_and_evaluate(train, evaluate, args.eval, out_dir=Path(args.out_dir), seed=args.seed)
    print(summarize_model(report))
    print(f"\nmodel -> {args.out_dir} (model.txt, config.json, MANIFEST.json)")
    print(f"wrote {_write_report(f'labels_model_{args.eval}', report.model_dump_json(indent=2))}")
    return 0


def _cmd_model_v2_build(args: argparse.Namespace) -> int:
    if args.split == "test" and not args.final:
        print("the test split is held out: run it once, with --final")
        return 2
    from faultline.model.dataset import augment, build_examples, write_jsonl

    notebooks = _labeled(args.split, args.final, args.manifest, args.repos)
    examples = build_examples(notebooks)
    if args.split == "train" and args.copies > 0:
        examples += augment(notebooks, copies=args.copies)
    out = Path(args.out) if args.out else Path("models/encoder/data") / f"{args.split}.jsonl"
    n = write_jsonl(examples, out)
    print(f"{n} examples ({len(notebooks)} labeled notebooks) -> {out}")
    return 0


def _cmd_model_v2_train(args: argparse.Namespace) -> int:
    from faultline.model.dataset import read_jsonl
    from faultline.model.train import TrainConfig, train

    cfg = TrainConfig(
        base=args.base,
        epochs=args.epochs,
        lr=args.lr,
        batch_notebooks=args.batch,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    result = train(read_jsonl(Path(args.data)), Path(args.out_dir), cfg)
    print(f"best val micro F1 {result['best_val_micro_f1']:.3f}; policies {result['policies']}")
    print(f"checkpoint -> {args.out_dir}")
    return 0


def _cmd_model_v2_eval(args: argparse.Namespace) -> int:
    if args.split == "test" and not args.final:
        print("the test split is held out: run it once, with --final")
        return 2
    from faultline.model.dataset import build_examples
    from faultline.model.train import evaluate, summarize

    examples = build_examples(_labeled(args.split, args.final, args.manifest, args.repos))
    report = evaluate(examples, Path(args.ckpt))
    print(summarize(report, args.split))
    print(f"\nwrote {_write_report(f'encoder_v2_{args.split}', json.dumps(report, indent=2))}")
    return 0


def _cmd_model_v2_export(args: argparse.Namespace) -> int:
    from faultline.model.export import export

    hashes = export(Path(args.ckpt), Path(args.out_dir), quantize=not args.no_quantize)
    for name, digest in hashes.items():
        print(f"{digest[:16]}  {name}")
    print(f"exported -> {args.out_dir}")
    return 0


def _cmd_data_bench(args: argparse.Namespace) -> int:
    from faultline.eval.data_bench import (
        bundled_datasets,
        corpus_datasets,
        run_data_bench,
        summarize_data_bench,
    )

    datasets = bundled_datasets() + (corpus_datasets() if args.corpus else [])
    print(f"{len(datasets)} datasets, {args.seeds} seeds; one line per dataset as it finishes", flush=True)
    report = run_data_bench(datasets, seeds=args.seeds, progress=lambda s: print(s, flush=True))
    print()
    print(summarize_data_bench(report))
    print(f"\nwrote {_write_report('data_bench', report.model_dump_json(indent=2))}")
    return 0


def _cmd_sandbox_build(args: argparse.Namespace) -> int:
    from faultline.sandbox.runner import build_image, docker_available

    if not docker_available():
        print("docker is not available (is Docker Desktop running?)")
        return 1
    return build_image()


def _cmd_sandbox_run(args: argparse.Namespace) -> int:
    from faultline.sandbox.runner import docker_available, run
    from faultline.sandbox.trace import summarize

    nb = Path(args.notebook)
    if not args.local and not docker_available():
        print("docker is not available; use --local only for code you trust")
        return 1
    data = Path(args.data_dir) / args.competition / "run" if args.competition else None
    out = Path(args.out) if args.out else REPORTS / "traces" / nb.stem
    result = run(nb, out, data, args.competition, timeout=args.timeout, local=args.local)
    print(f"{result.status:8s} {result.seconds:6.1f}s  {nb}  {result.error or ''}")
    if result.trace.exists():
        for f in summarize(result.trace).findings:
            print(f"  {f.type:42s} line {f.line:4d}  {f.detail}")
    return 0 if result.status == "ok" else 1


def _cmd_sandbox_batch(args: argparse.Namespace) -> int:
    if args.split == "test" and not args.final:
        print("the test split is held out: run it once, with --final")
        return 2
    from faultline.sandbox.runner import RunResult, _end_status, docker_available, failure_cause, run
    from faultline.sandbox.trace import summarize

    if not args.local and not docker_available():
        print("docker is not available; use --local only for code you trust")
        return 1
    causes: dict[str, int] = {}
    data_dir = Path(args.data_dir)
    notebooks = _labeled(args.split, args.final, args.manifest, args.repos)
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for nb in notebooks[: args.limit]:
        run_dir = data_dir / nb.competition / "run"
        if not run_dir.exists():
            continue
        path = Path(args.repos) / f"kaggle-{nb.competition}" / nb.rel
        out = Path(args.out) / nb.competition / Path(nb.rel).parent.name
        try:
            done = _end_status(out / "trace.jsonl") if args.resume else (None, None)
            if done[0] == "ok":  # finished earlier: reuse; failed runs are retried (fixes may help)
                result = RunResult(str(path), "ok", 0.0, out / "trace.jsonl", None)
            else:
                result = run(path, out, run_dir, nb.competition, timeout=args.timeout, local=args.local)
            summary = summarize(result.trace) if result.trace.exists() else None
        except Exception as e:  # noqa: BLE001  one broken run must not end a multi-hour batch
            result = RunResult(
                str(path), "runner-error", 0.0, out / "trace.jsonl", f"{type(e).__name__}: {e}"
            )
            summary = None
        counts[result.status] = counts.get(result.status, 0) + 1
        cause = failure_cause(result.status, result.error)
        if cause:
            causes[cause] = causes.get(cause, 0) + 1
        found = [
            {"type": f.type, "line": f.line, "detail": f.detail}
            for f in (summary.findings if summary else [])
        ]
        rows.append(
            {
                "competition": nb.competition,
                "notebook": nb.rel,
                "status": result.status,
                "cause": cause,
                "seconds": result.seconds,
                "error": result.error,
                "findings": found,
            }
        )
        print(
            f"{result.status:8s} {result.seconds:6.1f}s {len(found):2d} findings  {nb.competition}/{nb.rel[:60]}"
        )
        if result.error:
            print(f"         {cause}: {result.error[:110]}")
    total = sum(counts.values())
    print(
        f"\n{total} runs: "
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        + (f"; success rate {counts.get('ok', 0) / total:.0%}" if total else "")
    )
    if causes:
        print("why runs stopped: " + ", ".join(f"{k} {v}" for k, v in sorted(causes.items())))
    print(f"wrote {_write_report(f'sandbox_{args.split}', json.dumps(rows, indent=2))}")
    return 0


def _sources_with_findings(path: str, profiles_dir: str | None) -> tuple[list[Any], Any, list[Any]]:
    from faultline.detectors import DETECTORS, with_profiles
    from faultline.discovery.sources import iter_sources

    profiles = load_profiles(Path(profiles_dir)) if profiles_dir else []
    detectors = with_profiles(DETECTORS, profiles) if profiles else DETECTORS
    return list(iter_sources(Path(path))), detectors, profiles


def _cmd_fix(args: argparse.Namespace) -> int:
    from faultline.detectors import run_detectors
    from faultline.fix.fixer import propose

    sources, detectors, _ = _sources_with_findings(args.path, args.profiles)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.path)
    n_ok = n_failed = n_none = 0
    for src in sources:
        current = src
        for f in sorted(run_detectors(src, detectors), key=lambda f: -(f.location.line_start or 0)):
            patch = propose(current, f, detectors)
            where = f"{f.location.file}:{f.location.line_start}"
            if patch is None:
                n_none += 1
                continue
            if not patch.verification.ok:
                n_failed += 1
                print(f"FAILED verification  {f.type:42s} {where}  {patch.verification}")
                continue
            n_ok += 1
            name = f"{n_ok:03d}-{f.evidence.rule_id.replace('.', '-')}.diff"
            (out / name).write_text(patch.diff, encoding="utf-8")
            print(f"verified fix         {f.type:42s} {where}  -> {out / name}")
            current = type(src)(src.path, src.kind, patch.new_code)
        if args.apply and current is not src:
            target = root / src.path if root.is_dir() else root
            target.write_text(current.code, encoding="utf-8")
            print(f"applied              {target}")
    print(f"{n_ok} verified fixes, {n_failed} failed verification, {n_none} findings without a template")
    return 0


def _cmd_fitscore(args: argparse.Namespace) -> int:
    from faultline.detectors import run_detectors
    from faultline.fitscore import fit_score

    sources, detectors, profiles = _sources_with_findings(args.path, args.profiles)
    scores = []
    for src in sources:
        if not src.is_code:
            continue
        profile = next((p for p in profiles), None)
        score = fit_score(src, run_detectors(src, detectors), profile)
        if score.score is not None and score.judged >= args.min_judged:
            scores.append(score)
            print(score.summary())
    if args.out:
        Path(args.out).write_text(
            json.dumps([s.model_dump(mode="json") for s in scores], indent=2), encoding="utf-8"
        )
    return 0


def _cmd_data_contract(args: argparse.Namespace) -> int:
    from faultline.data.contract_gen import build_contract, save_contract
    from faultline.data.profile import profile_frame
    from faultline.data.sample import stream_profile

    data = Path(args.data)
    name = args.dataset or data.name
    profile = profile_frame(_read_table(args.data), name, target=args.target)
    contract = build_contract(profile, stream_profile(data, args.target))
    out = Path(args.out) if args.out else Path("contracts") / f"{data.stem}.yaml"
    save_contract(contract, out)
    print(
        f"{name}: split {contract['split']['strategy']}, metrics {contract['metrics']}, {len(contract['columns'])} columns -> {out}"
    )
    return 0


def _frames(args: argparse.Namespace) -> dict[str, Any]:
    return {
        k: _read_table(v) for k in ("data", "train", "test", "reference") if (v := getattr(args, k, None))
    }


def _cmd_checks_generate(args: argparse.Namespace) -> int:
    from faultline.checks.core import budget, criticality, generate, prove
    from faultline.checks.emit import write_suite
    from faultline.data.contract_gen import build_contract
    from faultline.data.profile import profile_frame
    from faultline.data.sample import stream_profile

    frames = _frames(args)
    main_key = "data" if "data" in frames else "train"
    main_path = Path(getattr(args, main_key))
    profile = profile_frame(frames[main_key], args.dataset or main_path.name, target=args.target)
    contract = build_contract(profile, stream_profile(main_path, args.target))
    findings, risk = [], None
    if args.repo:
        result = scan(Path(args.repo), [profile])
        findings, risk = result.findings, criticality(result.graph, result.findings)
    specs = generate(contract, profile, findings, risk)
    proven = prove(specs, frames)
    kept = budget(proven, args.budget)
    paths = {k: str(Path(getattr(args, k)).resolve()) for k in frames}
    files = write_suite(kept, Path(args.out), paths)
    dropped = len(specs) - len(proven)
    print(
        f"{len(specs)} checks generated, {dropped} dropped (never fail on their fault), {len(kept)} kept within budget {args.budget}"
    )
    for c in kept[:10]:
        print(f"  risk {c.risk:5.1f}  {c.id:45s} {'proven' if c.proven else 'unproven (frames missing)'}")
    print("suite -> " + ", ".join(str(f) for f in files) + f"   run: pytest {args.out}")
    return 0


def _cmd_checks_run(args: argparse.Namespace) -> int:
    from faultline.checks.core import run_checks
    from faultline.checks.emit import load_suite

    specs, paths = load_suite(Path(args.suite))
    frames = {k: _read_table(v) for k, v in paths.items() if v} | _frames(args)
    results = run_checks(specs, frames)
    failed = [r for r in results if r.passed is False]
    for r in results:
        state = "pass" if r.passed else "FAIL" if r.passed is False else "skip"
        print(f"{state:5s} {r.id:50s} {r.detail}")
    print(f"{len(results) - len(failed)} of {len(results)} ok, {len(failed)} failed")
    if args.db:
        from faultline.web.store import Store

        store = Store(args.db)
        scan_id = store.latest_scan()
        if scan_id is not None:
            by_id = {r.id: r for r in results}
            store.save_checks(
                scan_id,
                [
                    s.model_dump() | {"passed": by_id[s.id].passed, "detail": by_id[s.id].detail}
                    for s in specs
                ],
            )
    return 1 if failed else 0


def _encoder_prob(model_dir: str | None) -> Any:
    if not model_dir:
        return None
    from faultline.detectors.learned import LearnedDetector

    learned = LearnedDetector.load(Path(model_dir))
    cache: dict[int, dict[str, float]] = {}

    def prob(src: Any, issue_type: str) -> float | None:
        key = hash(src.code)
        if key not in cache:
            cache[key] = {p.type: p.probability for p in learned.model.predict(src, learned.prefix)}
        return cache[key].get(issue_type)

    return prob


def _cmd_agents_train(args: argparse.Namespace) -> int:
    from faultline.agents.train import (
        BASELINES,
        evaluate_policy,
        sites_from_notebook,
        summarize,
        train_policy,
    )

    prob = _encoder_prob(args.model)
    episodes = [
        e for nb in _labeled("train", False, args.manifest, args.repos) for e in sites_from_notebook(nb)
    ]
    policy = train_policy(episodes, prob=prob)
    scores = {name: evaluate_policy(episodes, choose, prob) for name, choose in BASELINES.items()}
    scores["trained"] = evaluate_policy(episodes, policy.choose, prob)
    real = sum(s.needs_fix for e in episodes for s in e)
    print(f"{len(episodes)} train episodes; P(real) fit on {policy.sites} findings ({real} real)")
    print(summarize(scores))
    policy.save(Path(args.out))
    print(
        f"policy -> {args.out}"
        + ("" if args.model else "  (trained without the code encoder: pass --model to use it)")
    )
    return 0


def _cmd_agents_eval(args: argparse.Namespace) -> int:
    if args.split == "test" and not args.final:
        print("the test split is held out: run it once, with --final")
        return 2
    from faultline.agents.train import BASELINES, evaluate_policy, sites_from_notebook, summarize
    from faultline.agents.triage import TriagePolicy

    prob = _encoder_prob(args.model)
    episodes = [
        e
        for nb in _labeled(args.split, args.final, args.manifest, args.repos)
        for e in sites_from_notebook(nb)
    ]
    scores = {name: evaluate_policy(episodes, choose, prob) for name, choose in BASELINES.items()}
    if Path(args.policy).exists():
        scores["trained"] = evaluate_policy(episodes, TriagePolicy.load(Path(args.policy)).choose, prob)
    print(f"{args.split}: {len(episodes)} episodes")
    print(summarize(scores))
    return 0


def _cmd_agents_run(args: argparse.Namespace) -> int:
    from faultline.agents.orchestrator import run as run_agents
    from faultline.agents.triage import TriagePolicy

    profiles = load_profiles(Path(args.profiles)) if args.profiles else []
    policy = TriagePolicy.load(Path(args.policy)) if args.policy and Path(args.policy).exists() else None
    out = Path(args.out)
    result = run_agents(Path(args.path), out, profiles, policy, Path(args.model) if args.model else None)
    counts = result.counts()
    print(
        f"{len(result.decisions)} findings: {counts['fix']} verified fixes, {counts['escalate']} escalated, {counts['skip']} skipped"
    )
    for d in result.decisions:
        print(
            f"  {d.action:8s} {d.finding.type:42s} {d.finding.location.file}:{d.finding.location.line_start}  {d.artifact or ''}"
        )
    print(
        f"patches, PR bodies and reports -> {out}   (nothing was pushed; open PRs with `gh pr create --body-file ...`)"
    )
    if args.db:
        from faultline.web.store import Store

        store = Store(args.db)
        res = scan(Path(args.path), profiles)
        scan_id = store.save_scan(str(Path(args.path)), res.files_scanned, res.graph, res.findings)
        for d in result.decisions:
            report = (
                (out / d.artifact).read_text(encoding="utf-8")
                if d.artifact and d.action == "escalate"
                else ""
            )
            diff = d.patch.diff if d.patch is not None and d.action == "fix" else ""
            store.enqueue(scan_id, d.finding.id, d.action, d.reason, report, diff, d.model_prob)
        print(f"review queue -> {args.db} (scan {scan_id}); `faultline serve --db {args.db}`")
    return 0


def _cmd_monitor(args: argparse.Namespace) -> int:
    from faultline.discovery.sources import iter_sources
    from faultline.fitscore import fit_score
    from faultline.web.store import Store

    profiles = load_profiles(Path(args.profiles)) if args.profiles else []
    result = scan(Path(args.path), profiles, Path(args.model) if args.model else None)
    fit = []
    for src in iter_sources(Path(args.path)):
        if src.is_code:
            score = fit_score(src, result.findings, profiles[0] if profiles else None)
            if score.score is not None and score.judged >= 3:
                fit.append(score.model_dump(mode="json"))
    store = Store(args.db)
    root = str(Path(args.path))
    scan_id = store.save_scan(root, result.files_scanned, result.graph, result.findings, fit)
    print(f"scan {scan_id}: {result.files_scanned} files, {len(result.findings)} findings -> {args.db}")
    for t in store.trend(root)[-5:]:
        print(
            f"  scan {t['id']:4d} {t['created_at']}  findings {t['findings']:4d}  critical+high {t['serious']:4d}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from faultline.web.app import create_app
    except ImportError:
        print('the dashboard needs the web extra: pip install -e ".[web]"')
        return 1
    uvicorn.run(create_app(args.db), host=args.host, port=args.port)
    return 0


def _cmd_final(args: argparse.Namespace) -> int:
    from faultline.eval.final import FinalAlreadyRun, run_final, summarize_final

    if not args.confirm:
        print(
            "this scores the held-out test split, once. Freeze rules and models first, then pass --confirm."
        )
        return 2

    def yang_test() -> Any:
        root = yang.DEFAULT_DIR
        return (
            yang.evaluate(yang.load_benchmark(root), "test", final=True)
            if (root / "ground-truth.csv").exists()
            else {"skipped": "not downloaded"}
        )

    try:
        report = run_final(
            _labeled("train", False, args.manifest, args.repos),
            _labeled("test", True, args.manifest, args.repos),
            again=args.again,
            encoder_ckpt=Path(args.ckpt),
            triage_policy=Path(args.policy),
            yang_report=yang_test,
        )
    except FinalAlreadyRun as e:
        print(e)
        return 2
    print(summarize_final(report))
    print("\nwrote reports/FINAL.json; copy the numbers into docs/RESULTS.md")
    return 0


def _cmd_benchmark_yang(args: argparse.Namespace) -> int:
    root = yang.fetch() if args.fetch else yang.DEFAULT_DIR
    if not (root / "ground-truth.csv").exists():
        print("benchmark not downloaded; rerun with --fetch")
        return 1
    report = yang.evaluate(yang.load_benchmark(root), args.split, final=args.final)
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out = REPORTS / f"yang2022_{args.split}_{stamp}.json"
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(yang.summarize(report))
    print(f"\nwrote {out}")
    return 0


def _read_table(path: str) -> Any:
    import pandas as pd  # the data extra is only needed for data commands

    return pd.read_csv(path, sep="\t" if path.lower().endswith(".tsv") else ",")


def _report_data(findings: list[Finding], out: str | None) -> int:
    if out:
        payload = [f.model_dump(mode="json") for f in findings]
        Path(out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for f in findings:
        cols = ",".join(f.location.columns) or "-"
        print(f"[{f.severity:8s}] {f.type:38s} {cols[:40]:40s} {f.title}")
    print(f"{len(findings)} findings")
    return 0


def _cmd_data_compare(args: argparse.Namespace) -> int:
    from faultline.data.drift import DriftDetector
    from faultline.data.poisoning import PoisoningDetector

    ref, cur = _read_table(args.reference), _read_table(args.current)
    dataset = args.dataset or args.current
    findings = DriftDetector().compare(ref, cur, dataset=dataset, target=args.target, seed=args.seed)
    findings += PoisoningDetector().check(
        cur, dataset=dataset, target=args.target, reference=ref, seed=args.seed
    )
    return _report_data(findings, args.out)


def _cmd_data_profile(args: argparse.Namespace) -> int:
    from faultline.data.profile import profile_frame

    data = Path(args.data)
    profile = profile_frame(_read_table(args.data), args.dataset or data.name, target=args.target)
    out = Path(args.out) if args.out else Path("profiles") / f"{data.stem}.yaml"
    save_profile(profile, out)
    task = f"{profile.task}" + (
        f", smallest class {profile.minority_share:.1%}" if profile.minority_share else ""
    )
    print(f"{profile.name}: {profile.rows} rows, {len(profile.columns)} columns, {task}")
    print(f"  time columns: {profile.time_columns or '-'} (ordered: {profile.time_ordered})")
    print(f"  entity keys: {profile.group_keys or '-'}; duplicate rows: {profile.duplicate_rate:.1%}")
    print(f"wrote {out}  (use: faultline scan REPO --profiles {out.parent})")
    return 0


def _cmd_data_overlap(args: argparse.Namespace) -> int:
    from faultline.data.overlap import SplitOverlapDetector

    train, test = _read_table(args.train), _read_table(args.test)
    findings = SplitOverlapDetector().check(
        train, test, dataset=args.dataset or args.test, target=args.target
    )
    return _report_data(findings, args.out)


def _cmd_baseline_freeze(args: argparse.Namespace) -> int:
    out = baseline.freeze(args.name, REPORTS)
    print(f"froze baseline -> {out}")
    print((out / "SUMMARY.md").read_text(encoding="utf-8"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="faultline")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="scan a pipeline repo")
    s.add_argument("--model", help="exported code encoder directory (faultline model v2 export)")
    s.add_argument("path")
    s.add_argument("--out", help="write the full result (graph + findings) as JSON")
    s.add_argument("--fail-on", choices=[x.value for x in Severity], help="exit 1 at this severity or worse")
    s.add_argument(
        "--profiles", help="folder of dataset profiles (faultline data profile) to check the code against"
    )
    s.set_defaults(func=_cmd_scan)

    c = sub.add_parser("corpus", help="manage the real-pipeline corpus")
    csub = c.add_subparsers(dest="corpus_cmd", required=True)
    f = csub.add_parser("fetch", help="fetch pinned repos from the manifest")
    f.add_argument("--split", choices=["train", "dev", "test"])
    f.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    f.add_argument("--repos", default=str(DEFAULT_REPOS))
    f.set_defaults(func=_cmd_corpus_fetch)
    d = csub.add_parser("discover", help="add new Kaggle competitions / GitHub repos to the manifest")
    d.add_argument(
        "--kaggle", type=int, default=0, metavar="N", help="top-N python notebooks per competition"
    )
    d.add_argument("--github", type=int, default=0, metavar="N", help="up to N new GitHub repos")
    d.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    d.set_defaults(func=_cmd_corpus_discover)
    dd = csub.add_parser("dedupe", help="find exact/near-duplicate files across the corpus")
    dd.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    dd.add_argument("--repos", default=str(DEFAULT_REPOS))
    dd.set_defaults(func=_cmd_corpus_dedupe)
    cd = csub.add_parser("data", help="competition data for the sandbox: fetch, sample, profile")
    cd.add_argument("--fetch", action="store_true", help="download allowed competitions (rules accepted)")
    cd.add_argument("--sample", action="store_true", help="sample + profile raw downloads, then delete raw")
    cd.add_argument("--keep-raw", action="store_true")
    cd.add_argument(
        "--reprofile",
        action="store_true",
        help="recompute profile.json + pairs.json from kept raw files (every row), no download",
    )
    cd.add_argument("--only", action="append", default=[], help="competition slug (repeatable)")
    cd.add_argument("--split", choices=["train", "dev", "test"], default=None)
    cd.add_argument("--config", default="corpus/datasets.yaml")
    cd.add_argument("--data-dir", default="corpus/data")
    cd.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    cd.set_defaults(func=_cmd_corpus_data)
    x = csub.add_parser("extract", help="write compact notebook extracts for hand labeling")
    x.add_argument("--split", choices=["train", "dev", "test"], default="train")
    x.add_argument("--final", action="store_true", help="required for the held-out test split")
    x.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    x.add_argument("--repos", default=str(DEFAULT_REPOS))
    x.add_argument("--out", default=str(DEFAULT_EXTRACTS))
    x.set_defaults(func=_cmd_corpus_extract)

    b = sub.add_parser("bench", help="benchmark detectors on one corpus split")
    b.add_argument("--split", choices=["train", "dev", "test"], default="train")
    b.add_argument("--final", action="store_true", help="required for the held-out test split")
    b.add_argument("--per-mutator", type=int, default=3)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    b.add_argument("--repos", default=str(DEFAULT_REPOS))
    b.set_defaults(func=_cmd_bench)
    lb = sub.add_parser("labels", help="score against the per-notebook hand labels")
    lbsub = lb.add_subparsers(dest="labels_cmd", required=True)
    lr = lbsub.add_parser("bench", help="rule detectors vs the labels of one split")
    lr.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    lr.add_argument(
        "--no-context", action="store_true", help="don't give the data-fit rules the competition label"
    )
    lr.set_defaults(func=_cmd_labels_bench)
    lm = lbsub.add_parser("model", help="train LightGBM v1.1 on train labels, evaluate next to the rules")
    lm.add_argument("--eval", choices=["dev", "test"], default="dev")
    lm.add_argument("--seed", type=int, default=0)
    lm.add_argument("--out-dir", default="models/notebook_lgbm/v1.1")
    lm.set_defaults(func=_cmd_labels_model)
    for p_ in (lr, lm):
        p_.add_argument("--final", action="store_true", help="required for the held-out test split")
        p_.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
        p_.add_argument("--repos", default=str(DEFAULT_REPOS))

    mo = sub.add_parser("model", help="FaultLine's own models (Phase 4)")
    mosub = mo.add_subparsers(dest="model_cmd", required=True)
    v2 = mosub.add_parser("v2", help="code encoder: build examples, train, eval, export")
    v2sub = v2.add_subparsers(dest="v2_cmd", required=True)
    vb = v2sub.add_parser("build", help="write examples (train: labels + injected faults; dev/test: labels)")
    vb.add_argument("--split", choices=["train", "dev", "test"], default="train")
    vb.add_argument("--copies", type=int, default=1, help="injected copies per mutator per notebook (train)")
    vb.add_argument("--out", default=None, help="default models/encoder/data/<split>.jsonl")
    vb.set_defaults(func=_cmd_model_v2_build)
    vt = v2sub.add_parser("train", help="fine-tune on models/encoder/data/train.jsonl (GPU)")
    vt.add_argument("--base", default="microsoft/unixcoder-base")
    vt.add_argument("--epochs", type=int, default=6)
    vt.add_argument("--lr", type=float, default=2e-5)
    vt.add_argument("--batch", type=int, default=4, help="notebooks per step")
    vt.add_argument("--max-steps", type=int, default=None, help="stop early (smoke test)")
    vt.add_argument("--seed", type=int, default=0)
    vt.add_argument("--data", default="models/encoder/data/train.jsonl")
    vt.add_argument("--out-dir", default="models/encoder/v2.0/checkpoint")
    vt.set_defaults(func=_cmd_model_v2_train)
    ve = v2sub.add_parser("eval", help="score a checkpoint on dev (once) next to the rules")
    ve.add_argument("--split", choices=["dev", "test"], default="dev")
    ve.add_argument("--ckpt", default="models/encoder/v2.0/checkpoint")
    ve.set_defaults(func=_cmd_model_v2_eval)
    vx = v2sub.add_parser("export", help="ONNX (float32 + int8) with a SHA-256 manifest")
    vx.add_argument("--ckpt", default="models/encoder/v2.0/checkpoint")
    vx.add_argument("--out-dir", default="models/encoder/v2.0/onnx")
    vx.add_argument("--no-quantize", action="store_true")
    vx.set_defaults(func=_cmd_model_v2_export)
    for p_ in (vb, ve):
        p_.add_argument("--final", action="store_true", help="required for the held-out test split")
        p_.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
        p_.add_argument("--repos", default=str(DEFAULT_REPOS))

    sb = sub.add_parser("sandbox", help="run pipelines on sampled data in Docker with the runtime tracer")
    sbsub = sb.add_subparsers(dest="sandbox_cmd", required=True)
    sbb = sbsub.add_parser("build", help="build the faultline-sandbox image")
    sbb.set_defaults(func=_cmd_sandbox_build)
    sbr = sbsub.add_parser("run", help="run one notebook/script; print the trace findings")
    sbr.add_argument("notebook")
    sbr.add_argument("--competition", help="mount corpus/data/<competition>/run as ../input/<competition>")
    sbr.add_argument("--data-dir", default="corpus/data")
    sbr.add_argument("--out", default=None, help="default reports/traces/<notebook stem>")
    sbr.add_argument("--timeout", type=int, default=600)
    sbr.add_argument("--local", action="store_true", help="no Docker: this interpreter (trusted code only)")
    sbr.set_defaults(func=_cmd_sandbox_run)
    sba = sbsub.add_parser("batch", help="run every labeled notebook of a split that has sampled data")
    sba.add_argument("--split", choices=["train", "dev", "test"], default="train")
    sba.add_argument("--final", action="store_true", help="required for the held-out test split")
    sba.add_argument("--data-dir", default="corpus/data")
    sba.add_argument("--out", default="reports/traces")
    sba.add_argument("--timeout", type=int, default=600)
    sba.add_argument("--limit", type=int, default=None)
    sba.add_argument("--resume", action="store_true", help="reuse traces of runs that finished ok")
    sba.add_argument("--local", action="store_true")
    sba.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    sba.add_argument("--repos", default=str(DEFAULT_REPOS))
    sba.set_defaults(func=_cmd_sandbox_batch)

    fx = sub.add_parser(
        "fix", help="verified template fixes for tier-1 findings (diffs; --apply writes them)"
    )
    fx.add_argument("path")
    fx.add_argument("--profiles")
    fx.add_argument("--out", default="reports/fixes")
    fx.add_argument("--apply", action="store_true", help="write the verified fixes into the working tree")
    fx.set_defaults(func=_cmd_fix)
    fs = sub.add_parser("fitscore", help="fit score (0-100) with coverage per file")
    fs.add_argument("path")
    fs.add_argument("--profiles")
    fs.add_argument("--min-judged", type=int, default=3, help="hide files where fewer checks could be judged")
    fs.add_argument("--out")
    fs.set_defaults(func=_cmd_fitscore)
    ck = sub.add_parser("checks", help="generated test suite at the most vulnerable points (Phase 5)")
    cksub = ck.add_subparsers(dest="checks_cmd", required=True)
    cg = cksub.add_parser(
        "generate", help="contract + findings -> checks, proven by mutation, within a budget"
    )
    cg.add_argument("--target")
    cg.add_argument("--dataset")
    cg.add_argument("--repo", help="scan this repo so checks guarding its findings rank higher")
    cg.add_argument("--budget", type=int, default=25)
    cg.add_argument("--out", default="checks")
    cg.set_defaults(func=_cmd_checks_generate)
    cr = cksub.add_parser("run", help="run a generated suite on data")
    cr.add_argument("suite", help="path to checks.yaml")
    cr.add_argument("--db", help="store the results for the dashboard")
    cr.set_defaults(func=_cmd_checks_run)
    for p_ in (cg, cr):
        for key in ("data", "train", "test", "reference"):
            p_.add_argument(f"--{key}", help=f"{key} CSV")
    ag = sub.add_parser(
        "agents", help="triage, fix or escalate (Phase 6); writes patches and reports, never pushes"
    )
    agsub = ag.add_subparsers(dest="agents_cmd", required=True)
    at = agsub.add_parser(
        "train", help="fit the triage P(real) model on train findings; actions follow the judge's rewards"
    )
    at.add_argument("--out", default="models/triage/v2/policy.json")
    at.set_defaults(func=_cmd_agents_train)
    ae = agsub.add_parser("eval", help="policies vs the judge on dev episodes")
    ae.add_argument("--split", choices=["dev", "test"], default="dev")
    ae.add_argument("--final", action="store_true")
    ae.add_argument("--policy", default="models/triage/v2/policy.json")
    ae.set_defaults(func=_cmd_agents_eval)
    ar = agsub.add_parser("run", help="run the agents on a repo")
    ar.add_argument("path")
    ar.add_argument("--profiles")
    ar.add_argument("--policy", default="models/triage/v2/policy.json")
    ar.add_argument("--out", default="reports/agents")
    ar.add_argument("--db", help="also store the run and the review queue for the dashboard")
    ar.set_defaults(func=_cmd_agents_run)
    for p_ in (at, ae, ar):
        p_.add_argument(
            "--model", help="exported code encoder directory: its probability is a triage feature"
        )
    for p_ in (at, ae):
        p_.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
        p_.add_argument("--repos", default=str(DEFAULT_REPOS))
    mn = sub.add_parser("monitor", help="scan and store the result (run it on a schedule for trends)")
    mn.add_argument("path")
    mn.add_argument("--profiles")
    mn.add_argument("--model")
    mn.add_argument("--db", default="faultline.db")
    mn.set_defaults(func=_cmd_monitor)
    sv = sub.add_parser("serve", help="the dashboard (needs the web extra)")
    sv.add_argument("--db", default="faultline.db")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=_cmd_serve)
    fn = sub.add_parser("final", help="Phase 8: score the held-out test split, once")
    fn.add_argument("--confirm", action="store_true")
    fn.add_argument("--again", help="reason for a second run (recorded); only if the first was invalid")
    fn.add_argument("--ckpt", default="models/encoder/v2.0/checkpoint")
    fn.add_argument("--policy", default="models/triage/v2/policy.json")
    fn.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    fn.add_argument("--repos", default=str(DEFAULT_REPOS))
    fn.set_defaults(func=_cmd_final)

    pb = sub.add_parser("benchmark", help="public labeled benchmarks")
    pbsub = pb.add_subparsers(dest="benchmark_cmd", required=True)
    y = pbsub.add_parser("yang", help="Yang et al. ASE'22 notebook leakage labels")
    y.add_argument("--split", choices=["dev", "test"], default="dev")
    y.add_argument("--final", action="store_true", help="required for the held-out test half")
    y.add_argument(
        "--fetch", action="store_true", help="download the materials first (local only, not committed)"
    )
    y.set_defaults(func=_cmd_benchmark_yang)

    dt = sub.add_parser("data", help="check data (CSV/TSV) for drift, poisoning and split overlap")
    dtsub = dt.add_subparsers(dest="data_cmd", required=True)
    dc = dtsub.add_parser("compare", help="reference vs current data: drift + poisoning")
    dc.add_argument("reference", help="trusted data the pipeline was built on")
    dc.add_argument("current", help="new batch / later snapshot")
    dc.set_defaults(func=_cmd_data_compare)
    do = dtsub.add_parser("overlap", help="rows shared by train and test")
    do.add_argument("train")
    do.add_argument("test")
    do.set_defaults(func=_cmd_data_overlap)
    db = dtsub.add_parser(
        "bench", help="inject data faults into bundled/corpus datasets; recall + false alarms"
    )
    db.add_argument("--seeds", type=int, default=2)
    db.add_argument(
        "--corpus", action="store_true", help="also corpus/data/*/detector tables (after corpus data)"
    )
    db.set_defaults(func=_cmd_data_bench)
    dp = dtsub.add_parser("profile", help="profile a dataset (aggregates only) for scan --profiles")
    dp.add_argument("data")
    dp.set_defaults(func=_cmd_data_profile)
    dk = dtsub.add_parser(
        "contract", help="data contract (split, metrics, per-column checks) -> contracts/<name>.yaml"
    )
    dk.add_argument("data")
    dk.set_defaults(func=_cmd_data_contract)
    for p_ in (dc, do, dp, dk):
        p_.add_argument("--target", help="label column")
        p_.add_argument("--dataset", help="name used in findings/profile (default: the file path or name)")
        p_.add_argument(
            "--out", help="output file (findings JSON; profile YAML, default profiles/<name>.yaml)"
        )
    for p_ in (dc, do):
        p_.add_argument("--seed", type=int, default=0)

    bl = sub.add_parser("baseline", help="freeze benchmark results as a named, committed baseline")
    blsub = bl.add_subparsers(dest="baseline_cmd", required=True)
    fr = blsub.add_parser(
        "freeze", help="copy the latest reports into results/baselines/<name>/ + SUMMARY.md"
    )
    fr.add_argument("name", help="e.g. rules-v0.2 (baselines are never overwritten)")
    fr.set_defaults(func=_cmd_baseline_freeze)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())

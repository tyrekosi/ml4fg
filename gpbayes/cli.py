"""Command-line runner for the GP-Bayes pipeline, studies, figures, interface, and tests.

Usage (via uv):
    uv run gpbayes fast              # tests + fast steps + all figures + static explorer
    uv run gpbayes all               # full rebuild from data/processed/
    uv run gpbayes all --from-raw    # full rebuild starting from data/aadr/
    uv run gpbayes pipeline [--from-raw] [--only NAME]
    uv run gpbayes studies [--from-raw] [--only NAME]
    uv run gpbayes figures
    uv run gpbayes interface [--serve]
    uv run gpbayes test
    uv run gpbayes list
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from gpbayes.paths import CASE_STUDIES_DIR, ROOT

PIPELINE_RAW = [
    ("01_data", "pipeline/01_data.py"),
    ("02_features", "pipeline/02_features.py"),
    ("03_splits", "pipeline/03_splits.py"),
]

PIPELINE_CORE = [
    ("04_eda", "pipeline/04_eda.py"),
    ("05_crossval", "pipeline/05_crossval.py"),
    ("06_harder_splits", "pipeline/06_harder_splits.py"),
    ("09_group_performance", "pipeline/09_group_performance.py"),
    ("10_case_studies", "pipeline/10_case_studies.py"),
]

PIPELINE_RAW_POST = [
    ("07_coverage", "pipeline/07_coverage.py"),
    ("08_fstats", "pipeline/08_fstats.py"),
]

PIPELINE_FAST = [
    ("04_eda", "pipeline/04_eda.py"),
    ("09_group_performance", "pipeline/09_group_performance.py"),
]

STUDIES_FAST = [
    ("knn_sensitivity", ["studies/knn_sensitivity/run.py"]),
    ("sampling_structure", ["studies/sampling_structure/run.py"]),
    ("mesolithic", ["studies/mesolithic/run.py"]),
]

STUDIES_FULL = STUDIES_FAST + [
    ("context_dates", ["studies/context_dates/run.py"]),
    ("priors_p3k14c", ["studies/priors_p3k14c/evaluate.py"]),
    ("multimodality", ["studies/multimodality/detect_peaks.py", "studies/multimodality/flow_signal.py"]),
]

STUDIES_RAW = [
    ("outliers", ["studies/outliers/run.py"]),
    ("qpadm", ["studies/qpadm/run.py"]),   # analysis only; needs R + admixtools
]


def _run_script(rel: str, extra_args: list[str] | None = None) -> None:
    path = ROOT / rel
    if not path.exists():
        raise FileNotFoundError(f"script not found: {rel}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, str(path)] + (extra_args or [])
    t0 = time.time()
    print(f"==> {rel}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    print(f"    ok ({time.time() - t0:.1f}s)\n", flush=True)


def cmd_test(_args: argparse.Namespace) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    print("==> unittest discover -s tests -v", flush=True)
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=str(ROOT), env=env, check=True)


def cmd_pipeline(args: argparse.Namespace) -> None:
    steps = []
    if args.from_raw:
        steps += PIPELINE_RAW
    steps += [
        ("04_eda", "pipeline/04_eda.py"),
        ("05_crossval", "pipeline/05_crossval.py"),
        ("06_harder_splits", "pipeline/06_harder_splits.py"),
    ]
    if args.from_raw:
        steps += PIPELINE_RAW_POST
    steps += [
        ("09_group_performance", "pipeline/09_group_performance.py"),
        ("10_case_studies", "pipeline/10_case_studies.py"),
    ]
    if args.only:
        all_known = dict(PIPELINE_RAW + PIPELINE_CORE + PIPELINE_RAW_POST)
        if args.only not in all_known:
            raise SystemExit(f"unknown pipeline step {args.only!r}; choose from {sorted(all_known)}")
        _run_script(all_known[args.only])
        return
    for _, script in steps:
        _run_script(script)


def cmd_studies(args: argparse.Namespace) -> None:
    all_studies = dict(STUDIES_FULL + STUDIES_RAW)
    if args.only:
        if args.only not in all_studies:
            raise SystemExit(f"unknown study {args.only!r}; choose from {sorted(all_studies)}")
        for script in all_studies[args.only]:
            _run_script(script)
        return
    selected = list(STUDIES_FULL) + (list(STUDIES_RAW) if args.from_raw else [])
    for _, scripts in selected:
        for script in scripts:
            _run_script(script)


def _ensure_case_study_caches(force: bool = False) -> None:
    needed = [
        CASE_STUDIES_DIR / "walk_cache.pkl",
        CASE_STUDIES_DIR / "walk_motya.pkl",
        CASE_STUDIES_DIR / "motya_ctx.parquet",
        CASE_STUDIES_DIR / "tryp.pkl",
    ]
    if force or not all(p.exists() for p in needed):
        print("Case-study caches missing (gitignored); running pipeline/10_case_studies.py first...", flush=True)
        _run_script("pipeline/10_case_studies.py")


def cmd_figures(args: argparse.Namespace) -> None:
    _ensure_case_study_caches(force=getattr(args, "force", False))
    for path in sorted((ROOT / "figures").glob("fig*.py")):
        _run_script(str(path.relative_to(ROOT)))


def _build_explorer() -> None:
    """Held-out fields per site fold (fit once, ~1 min), then the static explorer's data files."""
    from gpbayes.paths import WEB_RESULTS_DIR
    from gpbayes.splits import N_FOLDS
    if not all((WEB_RESULTS_DIR / f"field_fold{k}.npz").exists() for k in range(N_FOLDS)):
        _run_script("interface/export_fields.py")
    _run_script("interface/build.py")


def cmd_interface(args: argparse.Namespace) -> None:
    if args.serve:
        _run_script("interface/serve.py")
    else:
        _build_explorer()


def cmd_fast(args: argparse.Namespace) -> None:
    cmd_test(args)
    for _, script in PIPELINE_FAST:
        _run_script(script)
    for _, scripts in STUDIES_FAST:
        for script in scripts:
            _run_script(script)
    cmd_figures(args)
    _build_explorer()


def cmd_all(args: argparse.Namespace) -> None:
    cmd_test(args)
    args_pipe = argparse.Namespace(from_raw=args.from_raw, only=None)
    cmd_pipeline(args_pipe)
    cmd_studies(args_pipe)
    cmd_figures(argparse.Namespace(force=False))
    _run_script("interface/export_fields.py")
    _build_explorer()


def cmd_list(_args: argparse.Namespace) -> None:
    print("Pipeline steps:")
    for name, path in PIPELINE_RAW:
        print(f"  {name:22s} {path}  [requires data/aadr/]")
    for name, path in PIPELINE_CORE:
        print(f"  {name:22s} {path}")
    for name, path in PIPELINE_RAW_POST:
        print(f"  {name:22s} {path}  [requires data/aadr/]")
    print("\nStudies:")
    for name, scripts in STUDIES_FULL:
        print(f"  {name:22s} {', '.join(scripts)}")
    for name, scripts in STUDIES_RAW:
        print(f"  {name:22s} {', '.join(scripts)}  [requires data/aadr/]")
    print("  mobest_parity          studies/mobest_parity/ (see its README; uses R)")
    print("\nFigures (plot-only):")
    for path in sorted((ROOT / "figures").glob("fig*.py")):
        print(f"  {path.stem:22s} {path.relative_to(ROOT)}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpbayes", description="Automate the GP-Bayes pipeline, studies, figures, and explorer.")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("fast", help="Run tests, fast pipeline/studies, all figures, and static explorer build")
    sp.add_argument("--force", action="store_true", help="Recompute case-study caches even if present")
    sp.set_defaults(func=cmd_fast)

    sp = sub.add_parser("all", help="Run full pipeline, studies, figures, explorer build, and tests")
    sp.add_argument("--from-raw", action="store_true", help="Include raw AADR steps (requires data/aadr/)")
    sp.set_defaults(func=cmd_all)

    sp = sub.add_parser("pipeline", help="Run pipeline steps")
    sp.add_argument("--from-raw", action="store_true", help="Include raw AADR steps")
    sp.add_argument("--only", help="Run a single named pipeline step (see `gpbayes list`)")
    sp.set_defaults(func=cmd_pipeline)

    sp = sub.add_parser("studies", help="Run report-backing studies")
    sp.add_argument("--from-raw", action="store_true", help="Include raw AADR studies (outliers)")
    sp.add_argument("--only", help="Run a single named study (see `gpbayes list`)")
    sp.set_defaults(func=cmd_studies)

    sp = sub.add_parser("figures", help="Regenerate all 14 plot-only figures")
    sp.add_argument("--force", action="store_true", help="Recompute case-study caches even if present")
    sp.set_defaults(func=cmd_figures)

    sp = sub.add_parser("interface", help="Build static GitHub Pages explorer (or launch local server with --serve)")
    sp.add_argument("--serve", action="store_true", help="Launch local 127.0.0.1 consumer-DNA server")
    sp.set_defaults(func=cmd_interface)

    sp = sub.add_parser("test", help="Run unit tests")
    sp.set_defaults(func=cmd_test)

    sp = sub.add_parser("list", help="List all runnable steps")
    sp.set_defaults(func=cmd_list)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

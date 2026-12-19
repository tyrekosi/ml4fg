#!/usr/bin/env bash
# Reproduce the pipeline, studies, figures, and static explorer data.
# Run from the repository root:
#   ./reproduce.sh              # full rebuild from data/processed/ (skips raw AADR/R steps unless --from-raw)
#   ./reproduce.sh --from-raw   # also rerun AADR genotype extraction (requires data/aadr/)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
if [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
fi

FROM_RAW=0
if [ "${1:-}" = "--from-raw" ]; then
  FROM_RAW=1
fi

run() {
  local s="$1"
  printf '%-44s' "$s"
  local t0=$SECONDS
  PYTHONPATH="$ROOT" "$PY" "$ROOT/$s"
  echo "  ok ($((SECONDS - t0))s)"
}

if [ "$FROM_RAW" -eq 1 ]; then
  run pipeline/01_data.py
  run pipeline/02_features.py
  run pipeline/03_splits.py
fi

run pipeline/04_eda.py
run pipeline/05_crossval.py
run pipeline/06_harder_splits.py
if [ "$FROM_RAW" -eq 1 ]; then
  run pipeline/07_coverage.py
  run pipeline/08_fstats.py
fi
run pipeline/09_group_performance.py
run pipeline/10_case_studies.py

# Report-backing studies (Python-only core; MOBEST R step documented in studies/mobest_parity/README.md)
run studies/knn_sensitivity/run.py
run studies/sampling_structure/run.py
run studies/mesolithic/run.py
run studies/context_dates/run.py
run studies/priors_p3k14c/evaluate.py
run studies/multimodality/detect_peaks.py
run studies/multimodality/flow_signal.py
if [ "$FROM_RAW" -eq 1 ]; then
  run studies/outliers/run.py
fi

# Plot-only figures (never fit a model)
for f in figures/fig*.py; do
  run "$f"
done

# Static GitHub Pages explorer data
run interface/build.py

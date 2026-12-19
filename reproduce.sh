#!/usr/bin/env bash
# Thin wrapper around `uv run gpbayes` (see `uv run gpbayes --help` for all commands).
#
#   ./reproduce.sh              # fast check: tests + fast steps + all figures + static explorer
#   ./reproduce.sh all          # full rebuild from data/processed/
#   ./reproduce.sh all --from-raw
set -euo pipefail

cd "$(dirname "$0")"
if [ $# -eq 0 ]; then
  exec uv run gpbayes fast
else
  exec uv run gpbayes "$@"
fi

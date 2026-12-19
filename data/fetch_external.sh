#!/usr/bin/env bash
# Fetch the external datasets used by 41_p3k14c_prior.py / 42_external_prior.py.
# Both are open access; neither is committed (data/* is gitignored).
#
#   p3k14c   Bird et al. 2022, Sci Data 9:27, CC-BY   10.1038/s41597-022-01118-7
#            169k archaeological radiocarbon dates. ALL UNCALIBRATED.
#   IntCal20 Reimer et al. 2020. The atmospheric calibration curve.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$ROOT/data/external"
mkdir -p "$EXT"

echo "==> IntCal20"
curl -fsSL -o "$EXT/intcal20.14c" "https://intcal.org/curves/intcal20.14c"

echo "==> p3k14c (R .rda -> csv; needs Rscript)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
curl -fsSL -o "$TMP/p3k14c_data.rda" \
  "https://github.com/people3k/p3k14c/raw/HEAD/data/p3k14c_data.rda"
Rscript -e '
  e <- new.env(); load(commandArgs(TRUE)[1], envir = e)
  d <- get(ls(e)[1], envir = e)
  write.csv(d, commandArgs(TRUE)[2], row.names = FALSE, na = "")
  cat("rows:", nrow(d), "\n")
' "$TMP/p3k14c_data.rda" "$EXT/p3k14c_data.csv"

echo "==> done:"
ls -la "$EXT"

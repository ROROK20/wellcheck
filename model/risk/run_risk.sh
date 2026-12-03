#!/usr/bin/env bash
# WellCheck "Rank" step: Gaston arsenic risk score, its test against the county's 1,000-ft buffer method, and a
# statewide method check. Needs the DHHS statewide pull (../dhhs/run_statewide.sh) and the Gaston house table and
# model scores (../run_all.sh) first.
#
# Usage: bash run_risk.sh [DATA_DIR]
#   DATA_DIR defaults to <workspace>/data (PRIVATE, git-ignored). House-level outputs go to DATA_DIR/gaston/risk/
#   (home_risk.parquet, tested-well tables, results_risk_private.json); only aggregate JSON is written here.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../../.." && pwd)"
D="${1:-$ROOT/data}"; PY="${PY:-$ROOT/.venv/bin/python}"
"$PY" "$HERE/arsenic_risk.py" "$D/dhhs/pwqd_nc.parquet" "$D/gaston" "$D/raw/census_counties/cb_2023_us_county_5m.zip" \
  "$HERE/results_risk.json" --bg-json "$D/gaston/risk/blockgroup_risk.json"  # kept private until the county OKs a public arsenic map
"$PY" "$HERE/statewide_method_check.py" "$D/dhhs/pwqd_nc.parquet" "$HERE/statewide_method_check.json"
"$PY" -m pytest -q "$HERE/tests"

#!/usr/bin/env bash
# Real-label test in Mecklenburg County: download, build the home table, label, featurize, evaluate.
# Needs the Gaston run first (public/model/run_all.sh): it uses the saved Gaston model, its CV predictions,
# and DATA_DIR/pilot_counties_blocks.csv (EPA block estimates, built by pipeline/build_block_table.py).
#
# Usage: bash run_meck.sh [DATA_DIR] [TIGER_ZIP]
#   DATA_DIR defaults to /Users/rohank/wellcheck/data (PRIVATE, gitignored); Mecklenburg files go in DATA_DIR/mecklenburg
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../../.." && pwd)"
D="${1:-$ROOT/data}"; TIGER="${2:-$HOME/Downloads/tl_2024_37_tabblock20.zip}"
M="$D/mecklenburg"; G="$D/gaston"; PY="$ROOT/.venv/bin/python"; OUT="$HERE/results_meck.json"
PERMIT_START_YEAR=2005   # first build year in which most well homes carry a 'New' construction-permit record
                         # (at most 15% for every earlier decade, 8% for 2004, then 51-92% in every year 2005-2023;
                         #  printed by labels_meck.py)
mkdir -p "$M"
bash "$HERE/fetch_meck.sh" "$M" "$PY" "$TIGER"
cd "$HERE"
"$PY" build_homes_meck.py "$M" "$D"
"$PY" labels_meck.py "$M"
"$PY" features_meck.py "$M"
"$PY" evaluate_meck.py "$M" "$G" "$OUT" --permit-start-year "$PERMIT_START_YEAR"
"$PY" epa_gap_meck.py "$M" "$HERE/epa_gap_meck.json" --permit-start-year "$PERMIT_START_YEAR"
"$PY" -m pytest -q "$HERE/tests"

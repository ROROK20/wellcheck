#!/usr/bin/env bash
# Real-label test in Buncombe County, NC: download, build the home table, label, featurize, evaluate (local and
# transfer from Mecklenburg), learning curve, EPA gap, tests.
# Needs the Mecklenburg run first (mecklenburg/run_meck.sh: DATA_DIR/mecklenburg/features.parquet, labels.parquet,
# homes.parquet) and, for the secondary Gaston-model transfer, the Gaston run (public/model/run_all.sh).
#
# Usage: bash run_buncombe.sh [DATA_DIR] [TIGER_ZIP]
#   DATA_DIR defaults to /Users/rohank/wellcheck/data (PRIVATE, gitignored); Buncombe files go in DATA_DIR/buncombe
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../../.." && pwd)"
D="${1:-$ROOT/data}"; TIGER="${2:-$HOME/Downloads/tl_2024_37_tabblock20.zip}"
B="$D/buncombe"; M="$D/mecklenburg"; G="$D/gaston"; PY="$ROOT/.venv/bin/python"
RECORDS_START_YEAR=2005  # first build year of the cleaner subset, read from the labels before any model was run:
                         # among homes in WellCheck's likely-well group (outside every service area and outside town
                         # limits), the share with a well record is 0.07-0.21 for every build year 1975-2004 and
                         # 0.33-0.68 for every build year 2005-2023 (printed by labels_buncombe.py)
mkdir -p "$B"
bash "$HERE/fetch_buncombe.sh" "$B" "$PY" "$TIGER"
cd "$HERE"
"$PY" build_homes_buncombe.py "$B"
"$PY" labels_buncombe.py "$B"
"$PY" features_buncombe.py "$B"
"$PY" evaluate_buncombe.py "$B" "$M" "$G" "$HERE/results_buncombe.json" --records-start-year "$RECORDS_START_YEAR"
"$PY" posthoc_buncombe.py "$B" "$HERE/results_buncombe.json" --records-start-year "$RECORDS_START_YEAR"  # added after results
"$PY" learning_curve_buncombe.py "$B" "$HERE/learning_curve_buncombe.json" --sizes 50 100 300 --repeats 5
"$PY" epa_gap_buncombe.py "$B" "$HERE/epa_gap_buncombe.json" --records-start-year "$RECORDS_START_YEAR"
"$PY" -m pytest -q "$HERE/tests"

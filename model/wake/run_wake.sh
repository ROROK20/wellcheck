#!/usr/bin/env bash
# Real-label test in Wake County, NC: download, build the home table, label, featurize, evaluate, transfer, learning
# curve, EPA gap, tests. Needs the Gaston run (public/model/run_all.sh: saved Gaston model and CV predictions) and the
# Mecklenburg run (mecklenburg/run_meck.sh: DATA_DIR/mecklenburg/{homes,features,labels}.parquet) first.
#
# Usage: bash run_wake.sh [DATA_DIR] [TIGER_ZIP]
#   DATA_DIR defaults to /Users/rohank/wellcheck/data (PRIVATE, gitignored); Wake files go in DATA_DIR/wake
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../../.." && pwd)"
D="${1:-$ROOT/data}"; TIGER="${2:-$HOME/Downloads/tl_2024_37_tabblock20.zip}"
W="$D/wake"; MK="$D/mecklenburg"; G="$D/gaston"; PY="$ROOT/.venv/bin/python"
mkdir -p "$W"
bash "$HERE/fetch_wake.sh" "$W" "$PY" "$TIGER"
cd "$HERE"
"$PY" build_homes_wake.py "$W"
"$PY" labels_wake.py "$W"            # also fixes the permit-record start year BY RULE -> $W/permit_start_year.json
PERMIT_START_YEAR=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['permit_start_year'])" "$W/permit_start_year.json")
echo "permit-record start year (rule in labels_wake.py): $PERMIT_START_YEAR"
"$PY" features_wake.py "$W"
"$PY" evaluate_wake.py "$W" "$MK" "$G" "$HERE/results_wake.json" --permit-start-year "$PERMIT_START_YEAR"   # ~1-2 h
"$PY" summary_wake.py "$W" "$HERE/results_wake.json"     # adds home-table, well-record and source counts
"$PY" learning_curve_wake.py "$W" "$HERE/learning_curve_wake.json" --sizes 50 100 300 --repeats 5
"$PY" epa_gap_wake.py "$W" "$HERE/epa_gap_wake.json" --permit-start-year "$PERMIT_START_YEAR"
"$PY" -m pytest -q "$HERE/tests"

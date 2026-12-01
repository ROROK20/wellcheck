#!/usr/bin/env bash
# Rebuild everything from public sources: house table (private), labels, features, spatial CV, metrics.
# Usage: bash run_all.sh [DATA_DIR] [DOWNLOADS_DIR]
# Defaults: DATA_DIR=/Users/rohank/wellcheck/data (PRIVATE, gitignored), DOWNLOADS_DIR=~/Downloads
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
D="${1:-$ROOT/data}"; DL="${2:-$HOME/Downloads}"; G="$D/gaston"; PY="$ROOT/.venv/bin/python"
OUT="$HERE/results.json"; TAGS=pos25_neg300,pos50_neg150,pos50_neg500,pos100_neg300,v1rules,strictdomain
mkdir -p "$G"

bash "$HERE/fetch_sources.sh" "$D" "$PY"
cd "$ROOT/public/pipeline"
"$PY" build_block_table.py "$D" "$D/raw/epa_mbfp/NC_MBFP_Blocks.csv"
cd "$HERE"
"$PY" load_downloads.py "$DL" "$D/raw" "$G" "$D"
cd "$ROOT/public/pipeline"
"$PY" build_homes.py "$G" "$D"
"$PY" compare_epa.py "$G" "$D"            # prints the published totals: 117,114 / 24,781 / 282 split blocks / 9,837
cd "$HERE"
"$PY" labels.py "$G" "$D" "$D/raw" --sensitivity
"$PY" features.py "$G" "$D/raw"
"$PY" train.py "$G"
for t in ${TAGS//,/ }; do "$PY" train.py "$G" --labels "labels_$t.parquet" --tag "$t" --schemes bg5; done
rm -f "$OUT"
"$PY" evaluate.py "$G" "$OUT" --tags "$TAGS"
"$PY" groups_with_mains.py "$G" "$D" "$D/raw" "$OUT"
"$PY" -m pytest -q tests

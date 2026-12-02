#!/usr/bin/env bash
# Statewide check of EPA's 2020 block well estimates against every geocoded NC DHHS state-lab private-well test.
# Usage: bash run_statewide.sh DATA_DIR [TIGER_ZIP]
#   DATA_DIR is PRIVATE (gitignored): the downloaded rows stay there. Only aggregate JSON is written here.
# Downloads only the fields listed below (no owner names or mailing addresses).
set -euo pipefail
D="${1:?data dir}"; TIGER="${2:-$HOME/Downloads/tl_2024_37_tabblock20.zip}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-$D/../.venv/bin/python}"
URL="https://services.arcgis.com/iFBq2AW9XO0jYYF7/arcgis/rest/services/Private_Well_Testing_Database_FULL/FeatureServer/0"
FIELDS="StarLIMSID,WellType,TestType,WellPermit_,CollectionDate,Year,Address1,City,ZipCode,County,GPS,LatitudeG,LongitudeG,Arsenic__mg_L_,Total_Coliform,TotalColiform_Colisure,E_Coli,E_Coli_Colisure,Nitrate__mg_L_,Lead__mg_L_,Manganese__mg_L_"
mkdir -p "$D/dhhs"
[ -s "$D/dhhs/pwqd_nc.parquet" ] || "$PY" -I "$HERE/../mecklenburg/fetch_layer.py" "$URL" "$D/dhhs/pwqd_nc.parquet" "$FIELDS" --no-geometry --batch 2000
"$PY" "$HERE/statewide_epa_gap.py" "$D/dhhs/pwqd_nc.parquet" "$TIGER" "$D/raw/epa_well_estimates_2020_blocks_NC.csv" "$HERE/statewide_epa_gap.json" \
  --sab-blocks "$D/raw/epa_sab_v3_blocks_NC_raw.csv"
"$PY" -m pytest -q "$HERE/tests"

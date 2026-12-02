#!/usr/bin/env bash
# Pull Gaston and Mecklenburg rows of the NC DHHS Private Well Water Quality Database (public ArcGIS table) with a
# field allowlist (no owner names; the table has none), then measure how many tested wells each method finds.
# Raw rows stay in DATA_DIR/dhhs (private, git-ignored); only aggregate JSON is written here.
# Usage: bash run_pwqd.sh DATA_DIR
set -euo pipefail
D="${1:?data dir}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-$D/../.venv/bin/python}"
URL="https://services.arcgis.com/iFBq2AW9XO0jYYF7/arcgis/rest/services/Private_Well_Testing_Database_FULL/FeatureServer/0"
FIELDS="StarLIMSID,WellType,TestType,WellPermit_,CollectionDate,Year,Address1,City,ZipCode,County,GPS,LatitudeG,LongitudeG,Arsenic__mg_L_,Total_Coliform,TotalColiform_Colisure,E_Coli,E_Coli_Colisure,Nitrate__mg_L_,Lead__mg_L_,Manganese__mg_L_"
mkdir -p "$D/dhhs"
"$PY" -I "$HERE/../mecklenburg/fetch_layer.py" "$URL" "$D/dhhs/pwqd_gaston_meck.parquet" "$FIELDS" \
  --where "UPPER(County) IN ('GASTON','MECKLENBURG')" --no-geometry
"$PY" "$HERE/check_pwqd.py" "$D/dhhs/pwqd_gaston_meck.parquet" "$D/gaston" "$HERE/pwqd_gaston.json" --county-name Gaston

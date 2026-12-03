#!/usr/bin/env bash
# Download every public Buncombe County, NC input into BUNC_DIR (PRIVATE folder; never commit it).
# Polite: one request at a time per server, with pauses (fetch_layer_buncombe.py); the server groups below run side by
# side (different servers). Only the listed fields are requested: no owner names, mailing or site addresses, street
# names, deed or sale fields ever reach the disk.
#
# Usage: bash fetch_buncombe.sh BUNC_DIR PYTHON [TIGER_ZIP]
set -euo pipefail
B="$1"; PY="$2"; TIGER="${3:-$HOME/Downloads/tl_2024_37_tabblock20.zip}"
HERE="$(cd "$(dirname "$0")" && pwd)"; R="$B/raw"
FL="$PY -I $HERE/fetch_layer_buncombe.py"
BC=https://gis.buncombecounty.org/arcgis/rest/services                      # Buncombe County GIS (ArcGIS Server)
AGOL=https://services6.arcgis.com/VLA0ImJ33zhtGEaP/arcgis/rest/services     # Buncombe County's ArcGIS Online org
AVL=https://gis.ashevillenc.gov/server/rest/services                        # City of Asheville GIS
mkdir -p "$R"/{address,parcels,buildings,jurisdictions,resbldg,mfgbldg,hydrants,fema_nfhl,lsl,blocks}

county_gis() {
  # Homes: county address points (only the location id; no house number, street or full address text)
  [ -s "$R/address/address.parquet" ] || $FL $BC/opendata/FeatureServer/2 "$R/address/address.parquet" LocationID --batch 2000 --id-ranges
  # Parcels with tax attributes (no owner, care-of, mailing, site-address, deed or sale fields)
  [ -s "$R/parcels/parcels.parquet" ] || $FL $BC/Accela/MapServer/0 "$R/parcels/parcels.parquet" pinnum,pin,pinext,nmptype,Class,Improved,Acreage,City,CondoUnit,BuildingValue,ImprovementValue,LandValue --batch 1000
  # Building footprints (roof outlines with the parcel PIN)
  [ -s "$R/buildings/buildings.parquet" ] || $FL $BC/opendata_2/MapServer/5 "$R/buildings/buildings.parquet" PIN,Status --batch 2000
  # Town limits (6 incorporated towns)
  [ -s "$R/jurisdictions/towns.parquet" ] || $FL $BC/opendata/FeatureServer/4 "$R/jurisdictions/towns.parquet" DistCode,Description --id-ranges
}

county_agol() {
  # Labels: "Buncombe County Well Data" (layer DistinctWells_Geocoded1, published Oct 11, 2024). Geocoder fields,
  # parcel number and well type only; the input address, matched address, site location and ZIP are not taken.
  [ -s "$B/wells_buncombe.parquet" ] || $FL $AGOL/Buncombe_County_Well_Data/FeatureServer/0 "$B/wells_buncombe.parquet" Score,Match_type,Addr_type,Status,USER_parcel_num,USER_well_type
  # Year built and style per residential building (tax year 2025 appraisal table; manufactured homes are not in it)
  [ -s "$R/resbldg/resbldg.parquet" ] || $FL "$AGOL/Real%20Estate%20Appraisal%20Residential%20Building%202025/FeatureServer/0" "$R/resbldg/resbldg.parquet" PIN,BldgNo,Style,SqFeet,YearBuilt,BldgValue --no-geometry --batch 2000
  # Fire hydrants ("buncombe county fire hydrants", county org; install dates run only to 2004)
  [ -s "$R/hydrants/hydrants.parquet" ] || $FL $AGOL/Hydrants/FeatureServer/0 "$R/hydrants/hydrants.parquet" INSTALLDAT,LIFECYCLES,SOURCE --batch 2000
}

asheville() {
  # Manufactured and modular homes: building type and year built from the county appraisal building table, as served
  # by the City of Asheville (one row per building sub-area; deduplicated in build_homes_buncombe.py)
  [ -s "$R/mfgbldg/mfgbldg.parquet" ] || $FL $AVL/Property/PropertyTables/FeatureServer/58 "$R/mfgbldg/mfgbldg.parquet" parcelid,buildingid,buildingtype,yearbuilt,landuse --where "buildingtype IN ('MHD','MHS','MHT','MHC','MHP','MOD.OFF','MOD.ON')" --no-geometry --batch 2000
  # Asheville Water's public service-line inventory: used ONLY as a label-noise check (never a model input).
  # Parcel number and account type only; no address.
  [ -s "$R/lsl/lsl.parquet" ] || $FL $AVL/Water/WaterLSLPublic/FeatureServer/0 "$R/lsl/lsl.parquet" parcel_num,mun_account_type --batch 2000
}

others() {
  # FEMA NFHL 1%-annual-chance zones for Buncombe (DFIRM 37021C); small batches because the polygons are large
  [ -s "$R/fema_nfhl/fema_sfha_37021C.parquet" ] || $FL https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28 "$R/fema_nfhl/fema_sfha_37021C.parquet" DFIRM_ID,FLD_ZONE,ZONE_SUBTY,SFHA_TF --where "DFIRM_ID='37021C' AND SFHA_TF='T'" --batch 25
  # TIGER blocks, EPA SAB v3 polygons (byte-range read, no 686 MB download), EPA block table
  $PY "$HERE/prep_buncombe.py" "$B" "$TIGER" "$(cd "$HERE/../../.." && pwd)/data"
}

county_gis > "$R/log_county_gis.txt" 2>&1 & p1=$!
county_agol > "$R/log_county_agol.txt" 2>&1 & p2=$!
asheville > "$R/log_asheville.txt" 2>&1 & p3=$!
others > "$R/log_others.txt" 2>&1 & p4=$!
fail=0
for p in $p1 $p2 $p3 $p4; do wait $p || fail=1; done
tail -n 3 "$R"/log_*.txt
[ $fail -eq 0 ] || { echo "a download group failed; see $R/log_*.txt"; exit 1; }
# Old outlines (2016/2019/2022 county parcel snapshots) for well records whose PIN no longer exists; needs the wells
# and today's parcels first. PIN and outline only.
$PY -I "$HERE/fetch_retired_pins.py" "$B"
echo "fetch complete: $R"

#!/usr/bin/env bash
# Download every public Wake County, NC input into WAKE_DIR/raw (PRIVATE folder; never commit it).
# Polite: one request at a time per server, with pauses (fetch_layer.py). Only the listed fields are requested: no owner
# names, mailing or site addresses, street names, deed/sale fields, well-contractor or pump-installer names, notes or
# editor names ever reach the disk. The four server groups below run side by side (different servers).
#
# Usage: bash fetch_wake.sh WAKE_DIR PYTHON [TIGER_ZIP]
set -euo pipefail
W="$1"; PY="$2"; TIGER="${3:-$HOME/Downloads/tl_2024_37_tabblock20.zip}"
HERE="$(cd "$(dirname "$0")" && pwd)"; R="$W/raw"
FL="$PY -I $HERE/fetch_layer_wake.py"   # Mecklenburg downloader + id-paging guard (field allowlist)
AGOL=https://services1.arcgis.com/a7CWfuGP5ZnLYE7I/arcgis/rest/services   # Wake County's ArcGIS Online organization
WG=https://maps.wakegov.com/arcgis/rest/services                         # Wake County GIS (iMAPS)
mkdir -p "$R"/{wells_full,wells_wellseptic,mar,fire,parcels,jurisdictions,fema_nfhl,buildings,blocks,hydrants_fv,hydrants_cary}

wake_agol() {
  # Labels (1/2): Wake County Environmental Services well records, WellSeptic service (the older 9,318-record snapshot)
  [ -s "$R/wells_wellseptic/wells.parquet" ] || $FL $AGOL/WellSeptic/FeatureServer/1 "$R/wells_wellseptic/wells.parquet" PIN_NUM,PERMITNUM,STATUS,WELL_DEPTH,CASING_DEPTH,WELL_YIELD,STATIC_LEVEL,SOURCE
  # Homes: Master Address Repository points (feature type, unit type, city limits; no street or number text)
  [ -s "$R/mar/mar.parquet" ] || $FL $AGOL/Wake_County_MAR_Address_Data_Public/FeatureServer/0 "$R/mar/mar.parquet" CSAID,FEATURETYPE,SUBADDR_TYPE,CORP_CITY,PLAN_JURIS,COUNTY,CREATE_DATE
  # Hydrant distance: the county's nightly road-network distance from every active address to the nearest hydrant
  # (one row per address and fire-station rank; rank 1 is enough, the hydrant distance repeats on every rank)
  [ -s "$R/fire/fire_protection.parquet" ] || $FL $AGOL/MAR_Fire_Protection_Data_view/FeatureServer/0 "$R/fire/fire_protection.parquet" CSAID,Hydrant_Distance,STATION_RANK --where "STATION_RANK=1" --no-geometry
}

wake_gis() {
  # Parcels with tax attributes (no owner, mailing, site-address, deed, sale or exemption fields)
  [ -s "$R/parcels/parcels.parquet" ] || $FL $WG/Property/Parcels/FeatureServer/0 "$R/parcels/parcels.parquet" PIN_NUM,REID,CALC_AREA,DEED_ACRES,BLDG_VAL,LAND_VAL,TOTAL_VALUE_ASSD,BILLING_CLASS_DECODE,HEATEDAREA,CITY,CITY_DECODE,PLANNING_JURISDICTION,YEAR_BUILT,TYPE_AND_USE,TYPE_USE_DECODE,DESIGNSTYL,DESIGN_STYLE_DECODE,UNITS,LAND_CLASS,LAND_CLASS_DECODE,ACTIVITY,FUNCTION,STRUCTURE,TOTSTRUCTS,TOTUNITS,LAND_CODE --batch 1000
  # Town limits (cross-check of the address point's own city-limits field)
  [ -s "$R/jurisdictions/corporate_limits.parquet" ] || $FL $WG/Jurisdictions/Jurisdictions/FeatureServer/0 "$R/jurisdictions/corporate_limits.parquet" SHORT_NAME,LONG_NAME
}

others() {
  # Labels (2/2): the same county well records as served by the City of Raleigh's GIS ("Septic and Well Layers",
  # access: Wake County ES / Wake County GIS). Superset of the WellSeptic snapshot plus about 3,900 newer GPS-located
  # wells (GW-/WS- permits, 2017 on) and a drill date for some records.
  [ -s "$R/wells_full/wells_full.parquet" ] || $FL https://maps.raleighnc.gov/arcgis/rest/services/Environmental/Wells/MapServer/0 "$R/wells_full/wells_full.parquet" PIN_NUM,PERMITNUM,STATUS,WELL_DEPTH,CASING_DEPTH,WELL_YIELD,STATIC_LEVEL,DRILL_DATE,SOURCE,CREATED_DATE,LAST_EDITED_DATE
  # FEMA NFHL 1%-annual-chance zones for Wake (DFIRM 37183C); small batches because the polygons are large
  [ -s "$R/fema_nfhl/fema_sfha_37183C.parquet" ] || $FL https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28 "$R/fema_nfhl/fema_sfha_37183C.parquet" DFIRM_ID,FLD_ZONE,ZONE_SUBTY,SFHA_TF --where "DFIRM_ID='37183C' AND SFHA_TF='T'" --batch 25
  # Hydrant points from the two Wake utilities found publishing them (Fuquay-Varina; Cary, which also serves
  # Morrisville). No public hydrant layer was found for Raleigh Water (Raleigh, Garner, Knightdale, Rolesville, Wake
  # Forest, Wendell, Zebulon), Apex or Holly Springs, so these are used only to compare the county's road distance with
  # a straight-line distance inside those two towns (build_homes_wake.py), not as a feature.
  [ -s "$R/hydrants_fv/hydrants.parquet" ] || $FL https://gis1.fuquay-varina.org/server/rest/services/Public/All_Utilities/MapServer/8 "$R/hydrants_fv/hydrants.parquet" OBJECTID
  [ -s "$R/hydrants_cary/hydrants.parquet" ] || $FL https://maps-apis.carync.gov/server/rest/services/Infrastructure/WaterDistribution/MapServer/0 "$R/hydrants_cary/hydrants.parquet" OWNEDBY,ACTIVEFLAG
}

statics() {
  # Building footprints: Wake publishes none countywide (Raleigh and Fuquay-Varina only), so Microsoft's US building
  # footprints (roof outlines from imagery, like Mecklenburg's county roof footprints) for North Carolina, clipped to
  # Wake by prep_wake.py; the 176 MB statewide zip is deleted afterwards.
  if [ ! -s "$R/buildings/buildings.parquet" ]; then
    Z="$R/buildings/NorthCarolina.geojson.zip"
    [ -s "$Z" ] || curl -sf -o "$Z" https://minedbuildings.z5.web.core.windows.net/legacy/usbuildings-v2/NorthCarolina.geojson.zip
  fi
  # TIGER blocks, EPA SAB v3 polygons (read by byte range from EPA's GitHub file, no 686 MB download), EPA block table
  $PY "$HERE/prep_wake.py" "$W" "$TIGER" "$(dirname "$W")"   # DATA_DIR holds raw/epa_*.csv
  rm -f "$R/buildings/NorthCarolina.geojson.zip"
}

wake_agol > "$R/log_agol.txt" 2>&1 & p1=$!
wake_gis > "$R/log_gis.txt" 2>&1 & p2=$!
others > "$R/log_others.txt" 2>&1 & p3=$!
statics > "$R/log_statics.txt" 2>&1 & p4=$!
fail=0
for p in $p1 $p2 $p3 $p4; do wait $p || fail=1; done
tail -n 3 "$R"/log_*.txt
[ $fail -eq 0 ] || { echo "a download failed: see $R/log_*.txt"; exit 1; }
echo "fetch complete: $R"

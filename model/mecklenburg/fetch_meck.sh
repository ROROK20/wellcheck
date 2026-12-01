#!/usr/bin/env bash
# Download every public Mecklenburg County input into MECK_DIR/raw (PRIVATE folder; never commit it).
# Polite: one request at a time with pauses. Only the listed fields are requested: no owner names, mailing addresses,
# site addresses, well-contractor names or account fields ever reach the disk.
#
# Usage: bash fetch_meck.sh MECK_DIR PYTHON [TIGER_ZIP]
#   e.g. bash fetch_meck.sh /Users/rohank/wellcheck/data/mecklenburg /Users/rohank/wellcheck/.venv/bin/python ~/Downloads/tl_2024_37_tabblock20.zip
set -euo pipefail
M="$1"; PY="$2"; TIGER="${3:-$HOME/Downloads/tl_2024_37_tabblock20.zip}"
HERE="$(cd "$(dirname "$0")" && pwd)"; R="$M/raw"
FL="$PY -I $HERE/fetch_layer.py"; RD="$PY -I $HERE/../fetch/rest_download.py"
S=https://meckgis.mecklenburgcountync.gov/server/rest/services
mkdir -p "$R"/{wells,address,parcels_cama,buildings,jurisdictions,hydrants_cltw,fema_nfhl,blocks,epa_sab}

# Labels: permitted private wells (Mecklenburg County Groundwater & Wastewater Services). Address and contractor not taken.
[ -s "$R/wells/wells.parquet" ] || $FL $S/PrivateWells/FeatureServer/0 "$R/wells/wells.parquet" Well_Type,Well_Use,Well_Status,application_type,WELL_PARCEL,Total_Depth --batch 2000
# Homes: master address points (use code, jurisdiction, status, parent parcel id; no street or unit text)
[ -s "$R/address/address.parquet" ] || $FL $S/MasterAddressPoints/FeatureServer/0 "$R/address/address.parquet" cde_use,txt_cdeuse,cde_juris,nme_city,cde_status,num_parent_parcel,num_units,txt_model,dte_add,effective_to_date --batch 2000
# Parcels (polygons) and CAMA attributes (no owner, mailing or sale fields)
[ -s "$R/parcels_cama/parcels.parquet" ] || $FL $S/TaxParcelBoundaries/FeatureServer/0 "$R/parcels_cama/parcels.parquet" pid,gisacres,parcel_type,condo_town_flag --batch 1000
[ -s "$R/parcels_cama/cama.parquet" ] || $FL $S/TaxParcel_camadata/FeatureServer/0 "$R/parcels_cama/cama.parquet" pid,parcelid,commonpid,yearid,gisacres,totalac,legalacres,lusecode,landuse_description,totalbldgval,totalyardval,totlandval,totalvalue,yearbuilt,effyearblt,bldgtype,bldgcode,heatedarea,vacorimprov,resunits,comunits,condo_town_flag,parcel_type,taxmundist,dateannex --no-geometry --batch 2000
[ -s "$R/buildings/buildings.parquet" ] || $FL $S/BuildingFootprints/FeatureServer/0 "$R/buildings/buildings.parquet" layer,source,sourceyear --batch 1000
# Town limits (cross-check of the address jurisdiction code only)
[ -s "$R/jurisdictions/jurisdictions.parquet" ] || $FL $S/Jurisdictions/FeatureServer/0 "$R/jurisdictions/jurisdictions.parquet" name
# Fire hydrants: Charlotte Water (the water utility for every town in the county). Only the object id is taken.
[ -s "$R/hydrants_cltw/hydrants.geojson" ] || $RD https://services6.arcgis.com/mPOesUQpvBzlaIKQ/arcgis/rest/services/CLTW_VFD_Hydrants_view/FeatureServer/0 "$R/hydrants_cltw/hydrants.geojson" OBJECTID
# FEMA NFHL 1%-annual-chance zones for Mecklenburg (DFIRM 37119C); small batches because the polygons are large
[ -s "$R/fema_nfhl/fema_sfha_37119C.parquet" ] || $FL https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28 "$R/fema_nfhl/fema_sfha_37119C.parquet" DFIRM_ID,FLD_ZONE,ZONE_SUBTY,SFHA_TF --where "DFIRM_ID='37119C' AND SFHA_TF='T'" --batch 25
# EPA SAB v3 service areas (686 MB national file): extract Mecklenburg's NC systems, then delete the national file
if [ ! -s "$M/meck_cws_service_areas.geojson" ] || [ ! -s "$R/blocks/blocks.parquet" ]; then
  G="$R/epa_sab/Service_Areas_V_3_0.gpkg"
  [ -s "$G" ] || curl -sf -o "$G" "https://media.githubusercontent.com/media/USEPA/ORD_SAB_Model/main/Version_History/3_0/Service_Areas_V_3_0.gpkg"
  $PY "$HERE/prep_meck.py" "$M" "$TIGER" "$G"
  rm -f "$G"
fi
echo "fetch complete: $R"

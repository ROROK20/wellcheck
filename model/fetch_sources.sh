#!/usr/bin/env bash
# Download every public input the model needs into DATA_DIR/raw (PRIVATE folder; never commit it).
# Polite: one request at a time with pauses; only non-personal fields are requested from utility layers
# (no account numbers, serial numbers, names or addresses).
#
# Usage: bash fetch_sources.sh DATA_DIR PYTHON
#   e.g. bash fetch_sources.sh /Users/rohank/wellcheck/data /Users/rohank/wellcheck/.venv/bin/python
# Also needed in ~/Downloads (from the Gaston County GIS download page and Census TIGER, see public/README.md):
#   wellcheck_parcels_p01..p12.geojson, wellcheck_parcel_flood_acres.geojson, Address.zip, tl_2024_37_tabblock20.zip
set -euo pipefail
D="$1"; PY="$2"; R="$D/raw"; HERE="$(cd "$(dirname "$0")" && pwd)"
RD="$PY -I $HERE/fetch/rest_download.py"; SF="$PY -I $HERE/fetch/stream_filter.py"
mkdir -p "$R"/{epa_wells,epa_sab_blocks,epa_mbfp,epa_sab_gpkg,gaston_bldg2021,fema_nfhl,gastonia_meters,gastonia_tru_area,gastonia_hydrants,county_hydrants,belmont_servicelines,km_mains,km_hydrants,nconemap_ws2004}

# EPA (GitHub LFS). The two big CSVs are streamed and filtered to North Carolina; the full files are never stored.
GH=https://media.githubusercontent.com/media/USEPA
[ -s "$R/epa_wells/epa_well_estimates_2020_blocks_NC.csv" ] || $SF "$GH/ORD_Water_Source_2020/main/outputs/Well_Estimates_2020_Blocks.csv" State_Fips 37 "$R/epa_wells/epa_well_estimates_2020_blocks_NC.csv"
[ -s "$R/epa_sab_blocks/epa_sab_v3_blocks_NC_raw.csv" ] || $SF "$GH/ORD_SAB_Model/main/Version_History/3_0/Census_Tables/Blocks_V_3_0.csv" GEOID20 37 "$R/epa_sab_blocks/epa_sab_v3_blocks_NC_raw.csv"
[ -s "$R/epa_mbfp/NC_MBFP_Blocks.csv" ] || curl -sf -o "$R/epa_mbfp/NC_MBFP_Blocks.csv" https://raw.githubusercontent.com/USEPA/ORD_SAB_Model/main/Input_Data/MBFP/NC_MBFP_Blocks.csv
[ -s "$D/gaston_cws_service_areas.geojson" ] || [ -s "$R/epa_sab_gpkg/Service_Areas_V_3_0.gpkg" ] || curl -sf -o "$R/epa_sab_gpkg/Service_Areas_V_3_0.gpkg" "$GH/ORD_SAB_Model/main/Version_History/3_0/Service_Areas_V_3_0.gpkg"
ln -sf "$R/epa_wells/epa_well_estimates_2020_blocks_NC.csv" "$R/epa_well_estimates_2020_blocks_NC.csv"
ln -sf "$R/epa_sab_blocks/epa_sab_v3_blocks_NC_raw.csv" "$R/epa_sab_v3_blocks_NC_raw.csv"

# Gaston County open data download directory (2021 building outlines)
[ -s "$R/gaston_bldg2021/BldgOutline2021.zip" ] || curl -sf -o "$R/gaston_bldg2021/BldgOutline2021.zip" https://gis.gastoncountync.gov/DataDownloads/Infrastructure/BldgOutline2021.zip

# FEMA NFHL flood hazard zones for Gaston (DFIRM 37071C); small batches because the polygons are large
[ -s "$R/fema_nfhl/s_fld_haz_ar_37071C.geojson" ] || BATCH=25 $RD https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28 "$R/fema_nfhl/s_fld_haz_ar_37071C.geojson" OBJECTID,DFIRM_ID,FLD_ZONE,ZONE_SUBTY,SFHA_TF "DFIRM_ID='37071C'"

# Utility layers (label sources and main proxies)
C=https://cogserver.gastonianc.gov/serverweb/rest/services
[ -s "$R/gastonia_meters/meters.geojson" ] || $RD $C/Water/COG_Water_Meters/MapServer/0 "$R/gastonia_meters/meters.geojson" OBJECTID,SERVICE_TP,METER_TP,SLOC_STATUS
[ -s "$R/gastonia_tru_area/tru_water_area_2024.geojson" ] || $RD $C/Water/Water_Service_Area_2024/MapServer/0 "$R/gastonia_tru_area/tru_water_area_2024.geojson" OBJECTID
[ -s "$R/gastonia_hydrants/hydrants.geojson" ] || $RD $C/Water/HydrantsCallCenter/MapServer/0 "$R/gastonia_hydrants/hydrants.geojson" OBJECTID,SERVSTAT,OPSTAT,OWNER,DIAMETER,INSTALL_YEAR
[ -s "$R/county_hydrants/hydrants.geojson" ] || $RD https://gis.gastoncountync.gov/publicgis/rest/services/PublicGIS/FIRE/MapServer/0 "$R/county_hydrants/hydrants.geojson" OBJECTID,TYPE,PIPESIZE,CITY,PURPOSE
[ -s "$R/belmont_servicelines/servicelines.geojson" ] || $RD https://services6.arcgis.com/ZNP0WS6Guwu8So5l/arcgis/rest/services/ServiceLine_viewing_631f4b69890f4cf18b9de6b79e20fdbb/FeatureServer/0 "$R/belmont_servicelines/servicelines.geojson" OBJECTID,buildingtype,utilstatus
KM=https://services6.arcgis.com/2mzSgEVuNJwBvEDM/arcgis/rest/services/WaterDistributionSystem_Public/FeatureServer
[ -s "$R/km_mains/mains.geojson" ] || $RD $KM/515001 "$R/km_mains/mains.geojson" OBJECTID,assettype,diameter,lifecyclestatus
[ -s "$R/km_hydrants/hydrants.geojson" ] || $RD $KM/501007 "$R/km_hydrants/hydrants.geojson" OBJECTID
[ -s "$R/nconemap_ws2004/type_a_current_water_2004.geojson" ] || BATCH=10 $RD https://services.nconemap.gov/secure/rest/services/NC1Map_Water_Sewer_2004/FeatureServer/4 "$R/nconemap_ws2004/type_a_current_water_2004.geojson" objectid,wasyid,wasyname,waownty "1=1" "-81.46,35.13,-80.92,35.43"
echo "fetch complete: $R"

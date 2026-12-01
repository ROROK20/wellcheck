# Label sources checked (Gaston County, NC)

Search done Nov 30 to Dec 1, 2026. Goal: openly published house- or point-level evidence of a home's water source.
Rules followed: only data its owner publishes for open download or anonymous query; one request at a time with
pauses; from utility layers only non-personal fields were requested (no account numbers, meter serials, names or
addresses); no form submissions, no contact with anyone, no scraping of sites that say they offer no downloads, no
property cards or listing sites. Raw downloads are kept only in the private `data/raw/` folder.

## Used

| # | Source (owner) | URL | What it holds | How it is used |
|---|---|---|---|---|
| 1 | City of Gastonia / Two Rivers Utilities (TRU): water meters | https://cogserver.gastonianc.gov/serverweb/rest/services/Water/COG_Water_Meters/MapServer/0 | 39,617 meter points (36,477 `SERVICE_TP = WAT`, 2,708 irrigation, 431 fire); 241 have no location. Anonymous query is enabled and the city lists the layer publicly on ArcGIS Online ("Gastonia Water Meters"). The layer also holds account number, meter serial and address: **not downloaded**. Fields taken: OBJECTID, SERVICE_TP, METER_TP, SLOC_STATUS. | Public-water evidence for labels (`labels.py`) |
| 2 | TRU 2024 water service area | https://cogserver.gastonianc.gov/serverweb/rest/services/Water/Water_Service_Area_2024/MapServer/0 | 1 polygon, 85.8 sq mi (EPA v3's TRU polygon: 50.0 sq mi) | Defines where "no meter" can mean "well" (label domain) |
| 3 | City of Belmont: lead service line inventory (published under the federal Lead and Copper Rule Revisions; public viewer at https://lead-safe-community-belmont-belmontnc.hub.arcgis.com) | https://services6.arcgis.com/ZNP0WS6Guwu8So5l/arcgis/rest/services/ServiceLine_viewing_631f4b69890f4cf18b9de6b79e20fdbb/FeatureServer/0 | 8,986 service-line points, all "Non-Lead"; 3,415 lie outside EPA's Belmont polygon. Account and address fields **not downloaded**. Fields taken: OBJECTID, buildingtype, utilstatus. | Public-water evidence for labels |
| 4 | Gaston County: fire hydrants (all towns) | https://gis.gastoncountync.gov/publicgis/rest/services/PublicGIS/FIRE/MapServer/0 | 6,256 hydrants | Model feature `dist_hydrant_ft`; main proxy (Task 5) |
| 5 | City of Gastonia: hydrants | https://cogserver.gastonianc.gov/serverweb/rest/services/Water/HydrantsCallCenter/MapServer/0 | 4,958 hydrants (Gastonia only) | Main proxy (Task 5) only; not a model feature because it covers one city |
| 6 | City of Kings Mountain: water distribution system | https://services6.arcgis.com/2mzSgEVuNJwBvEDM/arcgis/rest/services/WaterDistributionSystem_Public/FeatureServer (layers 515001 Water Main, 501007 Fire Hydrant); also `KM_Waterline/FeatureServer` | 684 main segments (9.8 miles inside Gaston), 529 hydrants | The only true water-main layer found. Main proxy (Task 5) |
| 7 | NC OneMap: Type A Current Public Water Systems, 2004 (NC Rural Center inventory) | https://services.nconemap.gov/secure/rest/services/NC1Map_Water_Sewer_2004/FeatureServer/4 | 17 system **polygons** touching Gaston (2004-06), not pipe lines | Vintage comparison with EPA v3 only (`groups_with_mains.py`) |
| 8 | Gaston County open data downloads | https://gis.gastoncountync.gov/DataDownloads/ (`Infrastructure/BldgOutline2021.zip`) | 336,111 building outlines (2021) | Rebuild input (buildings per parcel) |
| 9 | FEMA National Flood Hazard Layer | https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28 (DFIRM_ID 37071C) | 2,687 flood-zone polygons | Rebuild input |
| 10 | EPA ORD well estimates and service areas v3 | https://github.com/USEPA/ORD_Water_Source_2020 , https://github.com/USEPA/ORD_SAB_Model | Block estimates (streamed, NC rows kept), v3 polygons (Gaston subset kept, national file deleted) | Rebuild input and baseline |
| 11 | EPA hosted service areas | https://services.arcgis.com/cJ9YHowT8TU7DUyn/arcgis/rest/services/Water_System_Boundaries/FeatureServer/0 | Same systems as v3; its `Feature_Type` field says all 15 municipal and regional polygons touching Gaston come from the 2004 NC OneMap inventory | Diagnosis only |

## Checked, not usable for Gaston labels

| Source | URL | Result |
|---|---|---|
| Gaston County REST services (149 layers walked) | https://gis.gastoncountync.gov/publicgis/rest/services | No water mains, meters, well permits, septic or environmental-health layers. `BCS` and `EnerGov` (the permit system) folders require a login: not accessed. |
| Gaston County CAMA tables | https://gis.gastoncountync.gov/DataDownloads/Tax/ (`DevNetCAMA.zip`, `ResidentialData2025_2026.xlsx`, `ParcelFieldNames2025.pdf`) | No water, sewer, well or septic field (checked every column). Files deleted after checking. |
| Gaston County portal search | https://gis.gastoncountync.gov/portal/sharing/rest/search | Public items only point to the services above. |
| Gaston Environmental Health well permits | (no public layer found) | Not openly published; requested by the student, no reply yet. |
| gastonwatermap.org | https://gastonwatermap.org/ | Excluded on purpose (site says it offers no downloads). One request to see if it was up got no response; nothing was taken. |
| Gastonia `Cityworks` and `Hosted` folders | https://cogserver.gastonianc.gov/serverweb/rest/services | Login required: not accessed. No water-main layer is published anonymously. |
| Mount Holly ArcGIS Online | https://services7.arcgis.com/R3hvotzf6HmfdzVd/arcgis/rest/services | Hydrants and plant layers only; no meters, mains or service-line inventory found. |
| Cherryville, Bessemer City, Dallas, Lowell, Cramerton, Stanley, McAdenville, Ranlo, High Shoals | ArcGIS Online search (https://www.arcgis.com/sharing/rest/search) by town name, by org and by map extent | No water main, meter or service-line inventory layer found. Stanley has a resident self-assessment Survey123 form and Lowell a replacement-agreement form: resident submissions, not used. |
| Lincoln County water/sewer mains | https://services8.arcgis.com/TaX0xkzgvxdv4n56/arcgis/rest/services/Water_And_Sewer_Mains/FeatureServer | Buffer polygons, Lincoln County system; 1 feature in Gaston's extent. Not used. |
| NC DEQ Division of Water Resources | e.g. https://services2.arcgis.com/kCu40SDxsCGcuUWO/arcgis/rest/services/dwractivewells_wl/FeatureServer , https://services1.arcgis.com/ITtWh5MaoQucXt9D/arcgis/rest/services/DEQ_PWS_Wells/FeatureServer , https://services.nconemap.gov/secure/rest/services/NC1Map_Water_Sources/MapServer/1 | Monitoring wells, public-supply wells and wellhead areas only. No open statewide GW-1 (private well construction) layer with coordinates was found. |
| NC DHHS well-owner map | ArcGIS Online item "NC_Well_Owner_Resources" | County boundaries and certified labs only. |
| UNC NCWELL | ArcGIS Online `TractSamples_Mitchell`, `TractSamples_Buncombe`; `Gaston_WWC2022.pdf` | Tract-level layers for two other counties; the Gaston PDF is a one-page county summary of test results (e.g. arsenic tested in 2,764 wells, 77 above the standard). No point data. Requested by the student, no reply yet. |
| USGS | ScienceBase catalog search | No house-level domestic-well product found. |
| Mecklenburg County private wells (neighboring county) | https://meckgis.mecklenburgcountync.gov/server/rest/services/PrivateWells/FeatureServer/0 | 11,817 permitted wells (9,494 drinking water), openly queryable. **Not Gaston**, so not used for Gaston labels; used for the real-label test in Mecklenburg (next section). |

# Sources for the real-label test in Mecklenburg County, NC

Downloaded Dec 1, 2026 by `mecklenburg/fetch_meck.sh` (one request at a time, with pauses). Every layer was queried with an
explicit field list, so owner names, mailing addresses, site addresses, sale and deed fields, and well-contractor names
were **never downloaded**. Raw files stay in the private `data/mecklenburg/raw/` folder; only aggregate numbers are
published (`mecklenburg/results_meck.json`).

## Used

| # | Source (owner) | URL | What it holds | Fields taken | How it is used |
|---|---|---|---|---|---|
| M1 | Mecklenburg County Groundwater & Wastewater Services: private wells | https://meckgis.mecklenburgcountync.gov/server/rest/services/PrivateWells/FeatureServer/0 | 11,817 well records (points; 63% sit exactly on an address point, so they are geocoded to the home, not surveyed). **No permit date field.** | OBJECTID, Well_Use, Well_Type, Well_Status, application_type, WELL_PARCEL (parcel id), Total_Depth | **Labels** (`labels_meck.py`) |
| M2 | Mecklenburg County: master address points | https://meckgis.mecklenburgcountync.gov/server/rest/services/MasterAddressPoints/FeatureServer/0 | 679,544 points | objectid, cde_use, txt_cdeuse (use), cde_juris, nme_city (jurisdiction), cde_status, num_parent_parcel, num_units, txt_model, dte_add, effective_to_date. Street, unit, ZIP and coordinate text fields **not taken**. | Homes; home type; unincorporated (`cde_juris = '00'`) |
| M3 | Mecklenburg County: tax parcel boundaries | https://meckgis.mecklenburgcountync.gov/server/rest/services/TaxParcelBoundaries/FeatureServer/0 | 398,699 polygons | objectid, pid, gisacres, parcel_type, condo_town_flag | Parcel of each home; lot acres |
| M4 | Mecklenburg County: CAMA data | https://meckgis.mecklenburgcountync.gov/server/rest/services/TaxParcel_camadata/FeatureServer/0 | 450,005 rows, one per building (attributes only, no geometry requested) | pid, parcelid, commonpid, yearid, gisacres, totalac, legalacres, lusecode, landuse_description, totalbldgval, totalyardval, totlandval, totalvalue, yearbuilt, effyearblt, bldgtype, bldgcode, heatedarea, vacorimprov, resunits, comunits, condo_town_flag, parcel_type, taxmundist, dateannex. Owner, mailing, site-address, sale, deed, grantor and legal-description fields **not taken**. | Year built, home type (single-wide, double-wide, modular, mobile-home park), improvement value, vacant flag |
| M5 | Mecklenburg County: building footprints | https://meckgis.mecklenburgcountync.gov/server/rest/services/BuildingFootprints/FeatureServer/0 | 452,140 polygons | objectid, layer, source, sourceyear | Buildings per parcel, largest footprint |
| M6 | Mecklenburg County: jurisdictions | https://meckgis.mecklenburgcountync.gov/server/rest/services/Jurisdictions/FeatureServer/0 | 122 polygons (town limits; "Mecklenburg" = unincorporated, 116 sq mi) | objectid, name | Cross-check of the address jurisdiction code only |
| M7 | Charlotte Water: hydrants (view published for volunteer fire departments) | https://services6.arcgis.com/mPOesUQpvBzlaIKQ/arcgis/rest/services/CLTW_VFD_Hydrants_view/FeatureServer/0 | 19,205 hydrants across the whole county. Coverage check: single-family homes in Charlotte are a median 263 ft (90th percentile 458 ft) from one; 56 to 88 hydrants per 1,000 single-family addresses in each town (47 in the unincorporated county; none in Stallings' 109 Mecklenburg addresses, served by Union County). | OBJECTID | Model feature `dist_hydrant_ft` |
| M8 | FEMA National Flood Hazard Layer | https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28 (DFIRM_ID 37119C, SFHA_TF = 'T') | 8,694 flood-zone polygons | OBJECTID, DFIRM_ID, FLD_ZONE, ZONE_SUBTY, SFHA_TF | Model feature `in_flood` |
| M9 | EPA ORD service areas v3 | https://github.com/USEPA/ORD_SAB_Model (`Version_History/3_0/Service_Areas_V_3_0.gpkg`, re-downloaded, Mecklenburg subset kept, national file deleted) | 33 systems touch the county; 31 North Carolina systems kept, 2 South Carolina systems dropped (SC4650035 BGWC Carowood, SC4620002 York County East WD), the same rule as Gaston. They cover 502 of the county's 546 sq mi (Charlotte Water alone 486). | PWSID, PWS_Name, Data_Provider_Type, Model_Method | Service-area features and both rules |
| M10 | EPA ORD well estimates 2020 | https://github.com/USEPA/ORD_Water_Source_2020 (the NC rows already kept for Gaston; County_Fips 119) | Block estimates | as for Gaston | EPA baseline and features |
| M11 | US Census TIGER/Line 2024 blocks | `tl_2024_37_tabblock20.zip` (same file as Gaston), COUNTYFP20 = 119 | 12,132 blocks | GEOID20, UR20, HOUSING20 | Block, block group, urban flag |

## Checked, not used

| Source | URL | Result |
|---|---|---|
| Mecklenburg Well Information System | https://edmsgis.mecklenburgcountync.gov/server/rest/services/GWS/WIS/MapServer (layer 2) | The same private-well records and fields as M1, also without dates. Its "Ambient Wells" layer has install dates but is a groundwater-monitoring network, not a permit record. |
| Charlotte Water full water view | https://services6.arcgis.com/mPOesUQpvBzlaIKQ/arcgis/rest/services/CLTW_Water_View/FeatureServer | Token required: not accessed. |
| Mecklenburg groundwater well regulations | https://mecknc.widen.net/s/ltwqwbzvdx/gws---groundwater-well-regulations | Password-protected PDF; the adoption date could not be read. The permit-record start year was therefore read from the data (METHOD.md). |
| Mecklenburg mobile-home parcels | https://meckgis.mecklenburgcountync.gov/server/rest/services/Mobile_Homes/FeatureServer/0 | Not needed: CAMA building codes (single-wide, double-wide) and land use (mobile-home park) give the same split. |

## Note on one number

`wellcheck_parcel_flood_acres.geojson` (Gaston "Parcel Flood Acres") has exactly 8,087 rows, the same figure quoted for
Gaston Environmental Health's geocoded well permits. It may be a coincidence; check where the 8,087 came from before
quoting it.

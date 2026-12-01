"""Adapter for pipeline/load_gaston.py: reads the raw downloads as they arrive from the public sources
(12 parcel GeoJSON parts, the Address.zip shapefile, the 2021 building-outline zip, TIGER blocks, the FEMA NFHL
flood-hazard layer and parcel flood acres) and writes the same six parquet files load_gaston.py writes, in
NC State Plane feet (EPSG:2264). It also writes gaston_cws_service_areas.geojson (EPA SAB v3 CWS polygons that touch
the county), which build_homes.py and the later scripts expect in DATA_DIR.

Usage:
    python load_downloads.py DOWNLOADS_DIR RAW_DIR GASTON_DIR DATA_DIR

DOWNLOADS_DIR  wellcheck_parcels_p01..p12.geojson, wellcheck_parcel_flood_acres.geojson, Address.zip,
               tl_2024_37_tabblock20.zip
RAW_DIR        gaston_bldg2021/BldgOutline2021.zip, fema_nfhl/s_fld_haz_ar_37071C.geojson,
               epa_sab_gpkg/Service_Areas_V_3_0.gpkg
GASTON_DIR     output parquet folder (private)
DATA_DIR       output folder for gaston_cws_service_areas.geojson
"""
import glob
import os
import sys

import geopandas as gpd
import pandas as pd
import pyogrio

DL, RAW, G, D = sys.argv[1:5]


def rd(path, **kw):
    layer = pyogrio.list_layers(path)[0][0]
    return gpd.read_file(path, layer=layer, engine="pyogrio", **kw)


parts = sorted(glob.glob(f"{DL}/wellcheck_parcels_p*.geojson"))
assert len(parts) == 12, parts
parcels = pd.concat([rd(p) for p in parts], ignore_index=True)
blocks = rd(f"/vsizip/{DL}/tl_2024_37_tabblock20.zip", where="COUNTYFP20 = '071'")
layers = dict(
    parcels=parcels,
    buildings=rd(f"/vsizip/{RAW}/gaston_bldg2021/BldgOutline2021.zip"),
    address=rd(f"/vsizip/{DL}/Address.zip"),
    blocks=blocks,
    fema=rd(f"{RAW}/fema_nfhl/s_fld_haz_ar_37071C.geojson"),
    floodacres=rd(f"{DL}/wellcheck_parcel_flood_acres.geojson"),
)
for k, g in layers.items():
    g = gpd.GeoDataFrame(g, geometry="geometry", crs=g.crs)
    print(k, len(g), g.crs.to_epsg(), "null geom:", int(g.geometry.isna().sum()), "invalid:", int((~g.geometry.is_valid).sum()))
    g = g[g.geometry.notna()].to_crs(2264)
    g.to_parquet(f"{G}/{k}.parquet")

# EPA SAB v3 community water system polygons that touch Gaston County, North Carolina systems only.
# Two South Carolina systems (SC4620003 York County West WD, SC4660064 Glen at Clover) have v3 polygons that cross
# the state line onto 252 Gaston homes. Keeping NC systems only (PWSID starting "NC") reproduces the published
# counts exactly (79,338 homes inside; 24,781 likely well; 12,995 town map gap).
# The national gpkg is 686 MB; once the Gaston subset exists it can be deleted and is not needed again.
GPKG = f"{RAW}/epa_sab_gpkg/Service_Areas_V_3_0.gpkg"
if os.path.exists(GPKG):
    county = blocks.to_crs(4269).union_all()
    cws = gpd.read_file(GPKG, layer="CWS", engine="pyogrio", bbox=tuple(county.bounds))
    cws = cws[cws.intersects(county) & cws.PWSID.str.startswith("NC")]
    cws.to_file(f"{D}/gaston_cws_service_areas.geojson", driver="GeoJSON")
    print("CWS polygons touching Gaston:", len(cws), sorted(cws.PWS_Name.unique()))
else:
    assert os.path.exists(f"{D}/gaston_cws_service_areas.geojson"), "need the EPA v3 gpkg or the Gaston subset"
    print("using existing", f"{D}/gaston_cws_service_areas.geojson")

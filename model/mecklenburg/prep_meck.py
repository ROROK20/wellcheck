"""Two small extracts the Mecklenburg build needs, from files already used for Gaston:

  1. TIGER 2024 blocks (2020 census geography) for Mecklenburg (COUNTYFP20 119) from tl_2024_37_tabblock20.zip
     -> MECK_DIR/raw/blocks/blocks.parquet (EPSG:2264)
  2. EPA SAB v3 community water system polygons touching Mecklenburg, NORTH CAROLINA SYSTEMS ONLY
     -> MECK_DIR/meck_cws_service_areas.geojson
     Same rule as Gaston (load_downloads.py): South Carolina systems are dropped. Two touch Mecklenburg here
     (SC4650035 BGWC Carowood, SC4620002 York County East WD); in Gaston, SC polygons crossing the state line put 252
     homes wrongly "inside" a service area.

Usage:
    python prep_meck.py MECK_DIR TIGER_ZIP GPKG
"""
import sys

import geopandas as gpd
import pyogrio

M, TIGER, GPKG = sys.argv[1:4]
layer = pyogrio.list_layers(f"/vsizip/{TIGER}")[0][0]
blk = gpd.read_file(f"/vsizip/{TIGER}", layer=layer, engine="pyogrio", where="COUNTYFP20 = '119'")
blk.to_crs(2264).to_parquet(f"{M}/raw/blocks/blocks.parquet")
print("blocks:", len(blk))

county = blk.to_crs(4269).union_all()
cws = gpd.read_file(GPKG, layer="CWS", engine="pyogrio", bbox=tuple(county.bounds)).to_crs(4269)
touch = cws[cws.intersects(county)]
nc = touch[touch.PWSID.str.startswith("NC")]
nc.to_file(f"{M}/meck_cws_service_areas.geojson", driver="GeoJSON")
print("CWS polygons touching Mecklenburg:", len(touch), "| kept (NC):", len(nc),
      "| dropped (not NC):", sorted(touch.loc[~touch.PWSID.str.startswith("NC"), "PWSID"]))

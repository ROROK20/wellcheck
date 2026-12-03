"""Extracts the Buncombe build needs from statewide or national public files:

  1. TIGER 2024 blocks (2020 census geography) for Buncombe (COUNTYFP20 021)
     -> BUNC_DIR/raw/blocks/blocks.parquet (EPSG:2264)
  2. EPA SAB v3 community water system polygons touching Buncombe, NORTH CAROLINA SYSTEMS ONLY (same rule as Gaston and
     Mecklenburg) -> BUNC_DIR/buncombe_cws_service_areas.geojson. Read by byte range from EPA's GitHub GeoPackage with a
     bounding-box filter, so the 686 MB national file is never downloaded.
  3. EPA 2020 block well estimates for Buncombe with the SAB v3 block area share: the same columns
     mecklenburg/build_homes_meck.py reads from pilot_counties_blocks.csv (pipeline/build_block_table.py)
     -> BUNC_DIR/buncombe_blocks.csv

Usage:
    python prep_buncombe.py BUNC_DIR TIGER_ZIP DATA_DIR
"""
import os
import sys

import geopandas as gpd
import pandas as pd
import pyogrio

GPKG = ("/vsicurl/https://media.githubusercontent.com/media/USEPA/ORD_SAB_Model/main/Version_History/3_0/"
        "Service_Areas_V_3_0.gpkg")
COUNTY = "021"


def epa_block_table(D, county=COUNTY):
    """EPA 2020 block well estimates + SAB v3 block assignment, as pipeline/build_block_table.py builds them."""
    w = pd.read_csv(f"{D}/raw/epa_well_estimates_2020_blocks_NC.csv",
                    dtype={"State_Fips": str, "County_Fips": str, "GEOID_Block": str, "GEOID_BlockGroup": str})
    w = w[w.County_Fips == county].copy()
    s = pd.read_csv(f"{D}/raw/epa_sab_v3_blocks_NC_raw.csv", dtype={"GEOID20": str, "PWSID": str})
    s = s[s.GEOID20.str[2:5] == county]
    sab = s.groupby("GEOID20").agg(cws_ids=("PWSID", lambda x: ";".join(sorted(set(x)))),
                                   cws_count=("PWSID", "nunique"), cws_area_share=("Area_Weight", "sum"),
                                   cws_building_share=("Bldg_Weight", "sum")).reset_index()
    sab["cws_area_share"] = sab.cws_area_share.clip(upper=1)
    sab["cws_building_share"] = sab.cws_building_share.clip(upper=1)
    t = w.merge(sab, left_on="GEOID_Block", right_on="GEOID20", how="left").drop(columns="GEOID20")
    t["inside_cws_area"] = t.cws_count.fillna(0) > 0
    t["cws_area_share"] = t.cws_area_share.fillna(0)
    t["cws_building_share"] = t.cws_building_share.fillna(0)
    t["cws_count"] = t.cws_count.fillna(0).astype(int)
    t["County"] = "Buncombe"
    return t


def main():
    B, TIGER, D = sys.argv[1:4]
    os.makedirs(f"{B}/raw/blocks", exist_ok=True)
    out_blk = f"{B}/raw/blocks/blocks.parquet"
    if not os.path.exists(out_blk):
        layer = pyogrio.list_layers(f"/vsizip/{TIGER}")[0][0]
        blk = gpd.read_file(f"/vsizip/{TIGER}", layer=layer, engine="pyogrio", where=f"COUNTYFP20 = '{COUNTY}'")
        blk.to_crs(2264).to_parquet(out_blk)
        print("blocks:", len(blk))
    blk = gpd.read_parquet(out_blk)
    county = blk.to_crs(4269).union_all()

    out_cws = f"{B}/buncombe_cws_service_areas.geojson"
    if not os.path.exists(out_cws):
        cws = gpd.read_file(GPKG, layer="CWS", engine="pyogrio", bbox=tuple(county.bounds)).to_crs(4269)
        touch = cws[cws.intersects(county)]
        nc = touch[touch.PWSID.str.startswith("NC")]
        nc.to_file(out_cws, driver="GeoJSON")
        print("CWS polygons touching Buncombe:", len(touch), "| kept (NC):", len(nc),
              "| dropped (not NC):", sorted(touch.loc[~touch.PWSID.str.startswith("NC"), "PWSID"]))

    out_epa = f"{B}/buncombe_blocks.csv"
    if not os.path.exists(out_epa):
        t = epa_block_table(D)
        t.to_csv(out_epa, index=False)
        print(f"EPA blocks: {len(t)} | well households {t.Est_Wells_2020.sum():,.0f} of "
              f"{t.Housing_Units.sum():,.0f} housing units")


if __name__ == "__main__":
    main()

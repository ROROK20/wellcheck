"""Extracts the Wake build needs from statewide or national public files:

  1. TIGER 2024 blocks (2020 census geography) for Wake (COUNTYFP20 183) -> WAKE_DIR/raw/blocks/blocks.parquet (EPSG:2264)
  2. EPA SAB v3 community water system polygons touching Wake, NORTH CAROLINA SYSTEMS ONLY (same rule as Gaston and
     Mecklenburg) -> WAKE_DIR/wake_cws_service_areas.geojson. Read by byte range from EPA's GitHub GeoPackage with a
     bounding-box filter, so the 686 MB national file is never downloaded.
  3. EPA 2020 block well estimates for Wake, with the SAB v3 block area share, the same columns build_homes_meck.py
     reads from pilot_counties_blocks.csv (pipeline/build_block_table.py) -> WAKE_DIR/wake_blocks.csv
  4. Microsoft US building footprints clipped to Wake -> WAKE_DIR/raw/buildings/buildings.parquet (EPSG:2264)

Usage:
    python prep_wake.py WAKE_DIR TIGER_ZIP DATA_DIR
"""
import os
import sys

import geopandas as gpd
import pandas as pd
import pyogrio

GPKG = ("/vsicurl/https://media.githubusercontent.com/media/USEPA/ORD_SAB_Model/main/Version_History/3_0/"
        "Service_Areas_V_3_0.gpkg")
COUNTY = "183"


def main():
    W, TIGER, D = sys.argv[1:4]
    out_blk = f"{W}/raw/blocks/blocks.parquet"
    if not os.path.exists(out_blk):
        layer = pyogrio.list_layers(f"/vsizip/{TIGER}")[0][0]
        blk = gpd.read_file(f"/vsizip/{TIGER}", layer=layer, engine="pyogrio", where=f"COUNTYFP20 = '{COUNTY}'")
        blk.to_crs(2264).to_parquet(out_blk)
        print("blocks:", len(blk))
    blk = gpd.read_parquet(out_blk)
    county = blk.to_crs(4269).union_all()

    out_cws = f"{W}/wake_cws_service_areas.geojson"
    if not os.path.exists(out_cws):
        cws = gpd.read_file(GPKG, layer="CWS", engine="pyogrio", bbox=tuple(county.bounds)).to_crs(4269)
        touch = cws[cws.intersects(county)]
        nc = touch[touch.PWSID.str.startswith("NC")]
        nc.to_file(out_cws, driver="GeoJSON")
        print("CWS polygons touching Wake:", len(touch), "| kept (NC):", len(nc),
              "| dropped (not NC):", sorted(touch.loc[~touch.PWSID.str.startswith("NC"), "PWSID"]))

    out_epa = f"{W}/wake_blocks.csv"
    if not os.path.exists(out_epa):
        w = pd.read_csv(f"{D}/raw/epa_well_estimates_2020_blocks_NC.csv",
                        dtype={"State_Fips": str, "County_Fips": str, "GEOID_Block": str, "GEOID_BlockGroup": str})
        w = w[w.County_Fips == COUNTY].copy()
        s = pd.read_csv(f"{D}/raw/epa_sab_v3_blocks_NC_raw.csv", dtype={"GEOID20": str, "PWSID": str})
        s = s[s.GEOID20.str[2:5] == COUNTY]
        sab = s.groupby("GEOID20").agg(cws_ids=("PWSID", lambda x: ";".join(sorted(set(x)))),
                                       cws_count=("PWSID", "nunique"), cws_area_share=("Area_Weight", "sum"),
                                       cws_building_share=("Bldg_Weight", "sum")).reset_index()
        sab["cws_area_share"] = sab.cws_area_share.clip(upper=1)
        sab["cws_building_share"] = sab.cws_building_share.clip(upper=1)
        t = w.merge(sab, left_on="GEOID_Block", right_on="GEOID20", how="left").drop(columns="GEOID20")
        t["inside_cws_area"] = t.cws_count.fillna(0) > 0
        t["cws_area_share"] = t.cws_area_share.fillna(0)
        t["cws_count"] = t.cws_count.fillna(0).astype(int)
        t["County"] = "Wake"
        t.to_csv(out_epa, index=False)
        print(f"EPA blocks: {len(t)} | well households {t.Est_Wells_2020.sum():,.0f} of "
              f"{t.Housing_Units.sum():,.0f} housing units")

    out_b = f"{W}/raw/buildings/buildings.parquet"
    zp = f"{W}/raw/buildings/NorthCarolina.geojson.zip"
    if not os.path.exists(out_b) and os.path.exists(zp):
        inner = pyogrio.list_layers(f"/vsizip/{zp}")[0][0]
        b = gpd.read_file(f"/vsizip/{zp}", layer=inner, engine="pyogrio", bbox=tuple(county.bounds), columns=[])
        b = b.set_crs(4326, allow_override=True)
        b = b[b.intersects(county.buffer(0.01))]
        b.to_crs(2264)[["geometry"]].to_parquet(out_b)
        print("building footprints in Wake:", len(b))


if __name__ == "__main__":
    main()

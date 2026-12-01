"""One row per home (existing residential address point) in Mecklenburg County, NC, built the way
pipeline/build_homes.py and pipeline/compare_epa.py build Gaston's table, with the SAME column names that
model/features.py reads, so the Gaston feature code runs unchanged.

Inputs (MECK_DIR/raw, downloaded by fetch_meck.sh; PRIVATE, never committed):
  address/address.parquet              Master Address Points: use code, jurisdiction, status, parent parcel id
                                       (no street, unit or owner text was downloaded)
  parcels_cama/parcels.parquet         tax parcel polygons (pid, GIS acres)
  parcels_cama/cama.parquet            CAMA attributes per parcel (year built, land use, building type, values)
  buildings/buildings.parquet          building footprints
  blocks/blocks.parquet                TIGER 2024 (2020 census) blocks, county 119, with UR20 and HOUSING20
  fema_nfhl/fema_sfha_37119C.parquet   FEMA NFHL flood zones for DFIRM 37119C with SFHA_TF = 'T'
MECK_DIR/meck_cws_service_areas.geojson  EPA SAB v3 community water system polygons touching the county, NC only
DATA_DIR/pilot_counties_blocks.csv       EPA 2020 block well estimates for the pilot counties (build_block_table.py)

Writes (PRIVATE, house-level): MECK_DIR/homes.parquet, MECK_DIR/meck_block_comparison.csv. Prints aggregates only.

Usage:
    python build_homes_meck.py MECK_DIR DATA_DIR
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

# Address use code -> Gaston DUSE code (model/features.py DUSE_CODES). Gaston's address layer codes townhouses and
# condos as SFR (its parcel-use field tells them apart: 3,462 townhouse and 853 condo points are SFR), per-unit
# apartment and duplex addresses mostly as MFR (8,774 of its apartment-complex points), and apartment buildings as
# APT. Accessory dwellings (ADU) and the 10 "rural homesite" points are single dwellings, so SFR.
# Manufactured homes (02) are split below into SW / DW / MHP from the parcel's CAMA record, like Gaston's SW, DW, MHP.
USE_TO_DUSE = {"01": "SFR", "09": "SFR", "04": "SFR", "119": "SFR", "50": "SFR",
               "62": "MFR", "60": "MFR", "61": "MFR",
               "63": "APT", "06": "APT",
               "02": "MANUF"}
UNINCORPORATED_JURIS = {"00"}          # cde_juris '00' = nme_city 'MECKLENBURG' (the county, no town)
MHP_LANDUSE = {"R210"}                 # CAMA land use MOBILE HOME PARK
SINGLEWIDE, DOUBLEWIDE, MODULAR = "03", "02", "08"   # CAMA building codes


def home_types(addr_use, cama_bldgcode, cama_lusecode):
    """Gaston DUSE code per home from the address use code and the parcel's CAMA building and land-use codes."""
    duse = pd.Series(addr_use).map(USE_TO_DUSE).values.astype(object)
    manuf = duse == "MANUF"
    b = pd.Series(cama_bldgcode).fillna("").str.strip().values
    lu = pd.Series(cama_lusecode).fillna("").values
    duse[manuf] = np.select([np.isin(lu[manuf], list(MHP_LANDUSE)), b[manuf] == DOUBLEWIDE], ["MHP", "DW"], "SW")
    duse[(duse == "SFR") & (b == MODULAR) & (pd.Series(addr_use).values == "01")] = "MOD"
    return duse


def collapse_cama(cama):
    """One CAMA row per parcel id. Where a parcel has several rows (several buildings), keep the one with the largest
    heated area, as the main dwelling; parcel-level values are the same on every row."""
    c = cama.copy()
    c["_ha"] = c.heatedarea.fillna(-1)
    c = c.sort_values(["pid", "_ha"], ascending=[True, False]).drop_duplicates("pid").drop(columns="_ha")
    return c


def improvement_value(c):
    """Assessed value of everything on the lot except land: buildings plus yard items (sheds, pools, barns), the
    analog of Gaston's FMV_IMPRV."""
    return c.totalbldgval.fillna(0) + c.totalyardval.fillna(0)


def main():
    M, D = sys.argv[1], sys.argv[2]
    R = f"{M}/raw"
    a = gpd.read_parquet(f"{R}/address/address.parquet")
    homes = a[(a.cde_status == "A") & a.cde_use.isin(USE_TO_DUSE)].copy()
    homes = homes.rename(columns={"txt_cdeuse": "use_desc"}).reset_index(drop=True)
    print("homes (active residential address points):", len(homes))

    # parcel by point-in-polygon; where a point falls in stacked polygons, prefer the address's own parent parcel
    p = gpd.read_parquet(f"{R}/parcels_cama/parcels.parquet")[["pid", "gisacres", "geometry"]]
    p = p[p.geometry.notna()].copy(); p["geometry"] = p.geometry.make_valid()
    j = gpd.sjoin(homes[["num_parent_parcel", "geometry"]], p, how="left", predicate="within")
    j["_own"] = (j.pid == j.num_parent_parcel).astype(int)
    j = j.sort_values("_own", ascending=False)
    j = j[~j.index.duplicated(keep="first")].sort_index()
    homes["AKPAR"] = j.pid
    homes["CALCAC"] = j.gisacres
    print("homes matched to a parcel polygon:", round(homes.AKPAR.notna().mean(), 3),
          "| matched parcel = address parent parcel:", round((homes.AKPAR == homes.num_parent_parcel).mean(), 3))

    cama = collapse_cama(pd.read_parquet(f"{R}/parcels_cama/cama.parquet"))
    cama = cama.assign(FMV_IMPRV=improvement_value(cama))
    keep = ["pid", "yearbuilt", "FMV_IMPRV", "lusecode", "landuse_description", "bldgcode", "bldgtype", "vacorimprov",
            "heatedarea", "totlandval", "totalvalue"]
    homes = homes.merge(cama[keep].rename(columns={"pid": "AKPAR", "yearbuilt": "YEARBLT"}), on="AKPAR", how="left")
    homes["DESC1_DESC"] = homes.landuse_description
    print("homes with a CAMA record:", round(homes.YEARBLT.notna().mean(), 3))
    homes["DUSE"] = home_types(homes.cde_use.values, homes.bldgcode.values, homes.lusecode.values)
    print("home types:", homes.DUSE.value_counts().to_dict())

    # building footprints per parcel (footprint assigned to the parcel holding its representative point)
    b = gpd.read_parquet(f"{R}/buildings/buildings.parquet")
    b = b[b.geometry.notna() & ~b.geometry.is_empty].copy()
    b["area"] = b.geometry.area
    bp = gpd.GeoDataFrame({"area": b.area.values}, geometry=b.geometry.representative_point().values, crs=b.crs)
    bj = gpd.sjoin(bp, p[["pid", "geometry"]], how="inner", predicate="within")
    bj = bj[~bj.index.duplicated(keep="first")]
    bs = bj.groupby("pid").agg(n_buildings=("area", "size"), largest_bldg_sqft=("area", "max")).reset_index()
    homes = homes.merge(bs.rename(columns={"pid": "AKPAR"}), on="AKPAR", how="left")
    print("footprints:", len(b), "| assigned to a parcel:", round(len(bj) / len(b), 3))

    homes = gpd.GeoDataFrame(homes, geometry="geometry", crs=2264)
    # census block + EPA block estimates
    blk = gpd.read_parquet(f"{R}/blocks/blocks.parquet")[["GEOID20", "UR20", "HOUSING20", "geometry"]]
    j = gpd.sjoin(homes[["geometry"]], blk, how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    for c in ["GEOID20", "UR20", "HOUSING20"]:
        homes[c] = j[c]
    miss = homes.GEOID20.isna()
    if miss.any():  # points on block edges or just outside the TIGER county line: nearest block
        near = gpd.sjoin_nearest(homes.loc[miss, ["geometry"]], blk, how="left", distance_col="blk_dist_ft")
        near = near[~near.index.duplicated(keep="first")]
        for c in ["GEOID20", "UR20", "HOUSING20"]:
            homes.loc[miss, c] = near[c]
        print("homes assigned to nearest block:", int(miss.sum()), "| max distance ft:", round(near.blk_dist_ft.max()))
    epa = pd.read_csv(f"{D}/pilot_counties_blocks.csv", dtype={"GEOID_Block": str, "County_Fips": str})
    epa = epa[epa.County_Fips == "119"]
    epa[epa.columns].to_csv(f"{M}/meck_blocks.csv", index=False)
    cols = ["GEOID_Block", "Probability_Public", "Final_Class", "Est_Wells_2020", "Housing_Units", "cws_area_share"]
    homes = homes.merge(epa[cols].rename(columns={"GEOID_Block": "GEOID20"}), on="GEOID20", how="left")
    homes = gpd.GeoDataFrame(homes, geometry="geometry", crs=2264)

    # public water service areas (EPA v3, NC systems only), exactly as build_homes.py
    cws = gpd.read_file(f"{M}/meck_cws_service_areas.geojson").to_crs(2264)[
        ["PWSID", "PWS_Name", "Data_Provider_Type", "Model_Method", "geometry"]]
    cws["geometry"] = cws.geometry.make_valid()
    inside = gpd.sjoin(homes[["geometry"]], cws, how="inner", predicate="within")
    first = inside[~inside.index.duplicated(keep="first")]
    homes["in_service_area"] = homes.index.isin(first.index)
    homes["cws_pwsid"] = first["PWSID"].reindex(homes.index)
    homes["cws_name"] = first["PWS_Name"].reindex(homes.index)
    homes["cws_source"] = first["Data_Provider_Type"].reindex(homes.index)
    union = cws.union_all()
    homes["dist_to_service_area_ft"] = homes.geometry.distance(union).round(0)
    homes["dist_to_service_edge_ft"] = homes.geometry.distance(union.boundary).round(0)

    fe = gpd.read_parquet(f"{R}/fema_nfhl/fema_sfha_37119C.parquet")
    fe = fe[fe.SFHA_TF == "T"].copy(); fe["geometry"] = fe.geometry.make_valid()
    sf = gpd.sjoin(homes[["geometry"]], fe[["FLD_ZONE", "geometry"]], how="inner", predicate="within")
    homes["in_fema_100yr_flood"] = homes.index.isin(sf.index)
    homes["x_ft"], homes["y_ft"] = homes.geometry.x.round(1), homes.geometry.y.round(1)

    # groups, exactly as compare_epa.py (unincorporated from the address point's own jurisdiction code, as in Gaston)
    homes["JURISDICT"] = homes.nme_city
    homes["unincorporated"] = homes.cde_juris.isin(UNINCORPORATED_JURIS)
    homes["group"] = np.select(
        [~homes.in_service_area & homes.unincorporated, ~homes.in_service_area,
         homes.dist_to_service_edge_ft <= 500],
        ["likely_well", "gap_town_outside_polygons", "edge_inside_within_500ft"], default="likely_public")
    homes["likely_well"] = homes.group == "likely_well"
    homes.to_parquet(f"{M}/homes.parquet")

    blk_t = homes.groupby("GEOID20").agg(homes=("likely_well", "size"), likely_well=("likely_well", "sum"),
                                         gap=("group", lambda g: (g == "gap_town_outside_polygons").sum())).reset_index()
    blk_t = epa[["GEOID_Block", "Housing_Units", "Est_Wells_2020", "Final_Class", "Probability_Public"]].rename(
        columns={"GEOID_Block": "GEOID20"}).merge(blk_t, on="GEOID20", how="left").fillna({"homes": 0, "likely_well": 0,
                                                                                           "gap": 0})
    blk_t["split_block"] = (blk_t.likely_well > 0) & (blk_t.likely_well < blk_t.homes - blk_t.gap)
    blk_t.to_csv(f"{M}/meck_block_comparison.csv", index=False)

    print("rows:", len(homes), "| in service area:", int(homes.in_service_area.sum()), "| unincorporated:",
          int(homes.unincorporated.sum()), "| no block:", int(homes.GEOID20.isna().sum()), "| in FEMA flood zone:",
          int(homes.in_fema_100yr_flood.sum()))
    print(homes.group.value_counts().to_string())
    print("split blocks:", int(blk_t.split_block.sum()), "| likely-well homes in them:",
          int(blk_t.loc[blk_t.split_block, "likely_well"].sum()))
    print(f"EPA: {blk_t.Est_Wells_2020.sum():,.0f} well households of {blk_t.Housing_Units.sum():,.0f} housing units")


if __name__ == "__main__":
    main()

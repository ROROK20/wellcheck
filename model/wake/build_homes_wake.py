"""One row per home (residential address point) in Wake County, NC, built the way mecklenburg/build_homes_meck.py
(and Gaston's pipeline/build_homes.py + compare_epa.py) build theirs, with the SAME column names that
model/features.py reads, so the Gaston feature code runs unchanged.

Inputs (WAKE_DIR/raw, downloaded by fetch_wake.sh; PRIVATE, never committed):
  mar/mar.parquet                       Master Address Repository points: feature type, unit type, city limits
                                        (no street, number or unit text was downloaded)
  parcels/parcels.parquet               tax parcels with year built, use, design style, land class, values
  buildings/buildings.parquet           Microsoft building footprints clipped to Wake
  jurisdictions/corporate_limits.parquet town limits (cross-check only)
  blocks/blocks.parquet                 TIGER 2024 (2020 census) blocks, county 183
  fema_nfhl/fema_sfha_37183C.parquet    FEMA NFHL flood zones, DFIRM 37183C, SFHA_TF = 'T'
WAKE_DIR/wake_cws_service_areas.geojson EPA SAB v3 community water system polygons touching Wake, NC systems only
WAKE_DIR/wake_blocks.csv                EPA 2020 block well estimates for Wake (prep_wake.py)

Writes (PRIVATE, house-level): WAKE_DIR/homes.parquet, WAKE_DIR/wake_block_comparison.csv. Prints aggregates only.

Usage:
    python build_homes_wake.py WAKE_DIR
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

# MAR feature types that are homes. 'Parcel' points (an address placed on the lot, not on a building) count only when
# they sit on a residential parcel that holds no residential-structure address, so a house is not counted twice.
# 'Parcel Corner Lot' points are second addresses for corner lots and 'Multi-unit structure' points sit almost all on
# office, retail and warehouse parcels: neither is a home.
HOME_TYPES = {"Residential Structure", "Multi-family structure"}
PARCEL_TYPES = {"Parcel"}
UNIT_SUBADDR = {"APT", "UNIT"}
# Parcel use codes (TYPE_USE_DECODE) that are dwellings, and how they map to Gaston's DUSE codes
APT_USES = {"GRDN APT", "ELEV APT", "THSE APT", "STUDENT", "MUTFAM", "STOR/APT", "OFC/APT", "DORMTY"}
MFR_USES = {"TWOFAM", "THREEFAM", "FOURFAM"}
RES_USES = {"SINGLFAM", "MOBILE", "RES CONV", "RES/BUS"} | MFR_USES | APT_USES
MHP_LAND = {"Mobile Home Park"}
UNINCORPORATED = {"", "UNINCORPORATED"}
def home_types(featuretype, subaddr, use, design, land_class):
    """Gaston DUSE code per home from the MAR point and its parcel's use, design style and land class.
    Single-family (any design, townhouses included as in Gaston's address layer) -> SFR; modular -> MOD;
    manufactured single-section -> SW, multi-section -> DW; on a mobile-home-park parcel -> MHP;
    two- to four-family -> MFR; apartment parcels, MAR building-level multi-family points -> APT;
    other unit addresses (APT/UNIT sub-address) -> MFR."""
    ft = pd.Series(featuretype).fillna("").values
    sub = pd.Series(subaddr).fillna("").str.upper().values
    u = pd.Series(use).fillna("").values
    d = pd.Series(design).fillna("").str.upper().values
    lc = pd.Series(land_class).fillna("").values
    return np.select(
        [np.isin(lc, list(MHP_LAND)),
         u == "MOBILE",
         np.isin(u, list(APT_USES)) | (ft == "Multi-family structure"),
         np.isin(u, list(MFR_USES)) | np.isin(sub, list(UNIT_SUBADDR)),
         d == "MODULAR"],
        ["MHP", np.where(d == "MANUF SNGL", "SW", "DW"), "APT", "MFR", "MOD"], "SFR")


def is_vacant(land_class, year_built, bldg_val):
    """Vacant on the tax roll: land class Vacant, or no year built and no building value."""
    lc = pd.Series(land_class).fillna("").values
    yb = pd.Series(year_built).fillna(0).values
    bv = pd.Series(bldg_val).fillna(0).values
    return (lc == "Vacant") | ((yb <= 0) & (bv <= 0))


def main():
    W = sys.argv[1]
    R = f"{W}/raw"
    blk = gpd.read_parquet(f"{R}/blocks/blocks.parquet")[["GEOID20", "UR20", "HOUSING20", "geometry"]]
    m = gpd.read_parquet(f"{R}/mar/mar.parquet")
    m = m[m.geometry.notna() & ~m.geometry.is_empty].reset_index(drop=True)
    print("MAR points:", len(m), "| by county field:", m.COUNTY.value_counts(dropna=False).to_dict())

    p = gpd.read_parquet(f"{R}/parcels/parcels.parquet")
    p = p[p.geometry.notna()].copy()
    p["PIN_NUM"] = p.PIN_NUM.astype(str).str.strip()
    p["geometry"] = p.geometry.make_valid()
    # one parcel per point; where polygons are stacked (condo units), prefer the record with a year built
    j = gpd.sjoin(m[["geometry"]], p, how="left", predicate="within")
    j["_yb"] = j.YEAR_BUILT.fillna(0)
    j = j.sort_values("_yb", ascending=False)
    j = j[~j.index.duplicated(keep="first")].reindex(m.index)
    pcols = ["PIN_NUM", "CALC_AREA", "BLDG_VAL", "YEAR_BUILT", "TYPE_USE_DECODE", "DESIGN_STYLE_DECODE",
             "LAND_CLASS_DECODE", "BILLING_CLASS_DECODE", "UNITS", "HEATEDAREA", "CITY_DECODE"]
    for c in pcols:
        m[c] = j[c].values
    res_parcel = m.TYPE_USE_DECODE.isin(RES_USES)
    is_home = m.FEATURETYPE.isin(HOME_TYPES)
    has_res_addr = set(m.loc[is_home & m.PIN_NUM.notna(), "PIN_NUM"])
    parcel_pt = m.FEATURETYPE.isin(PARCEL_TYPES) & res_parcel & ~m.PIN_NUM.isin(has_res_addr)
    homes = m[(is_home | parcel_pt) & m.COUNTY.fillna("").str.upper().isin({"WAKE", ""})].copy()
    print("homes (residential MAR points):", len(homes), "| from 'Parcel' points:", int(parcel_pt[homes.index].sum()))

    # keep homes inside Wake's 2020 census blocks (MAR also holds a few Durham/Franklin/Johnston addresses)
    jb = gpd.sjoin(homes[["geometry"]], blk, how="left", predicate="within")
    jb = jb[~jb.index.duplicated(keep="first")]
    for c in ["GEOID20", "UR20", "HOUSING20"]:
        homes[c] = jb[c]
    miss = homes.GEOID20.isna()
    if miss.any():
        near = gpd.sjoin_nearest(homes.loc[miss, ["geometry"]], blk, how="left", distance_col="blk_dist_ft")
        near = near[~near.index.duplicated(keep="first")]
        inside_200 = near.blk_dist_ft <= 200
        for c in ["GEOID20", "UR20", "HOUSING20"]:
            homes.loc[near.index[inside_200], c] = near.loc[inside_200, c]
        print("homes off the county's blocks:", int(miss.sum()), "| within 200 ft, given the nearest block:",
              int(inside_200.sum()))
    homes = homes[homes.GEOID20.notna()].reset_index(drop=True)

    homes = homes.rename(columns={"PIN_NUM": "PIN", "CALC_AREA": "CALCAC", "BLDG_VAL": "FMV_IMPRV",
                                  "YEAR_BUILT": "YEARBLT"})
    homes["AKPAR"] = homes.PIN
    homes["DESC1_DESC"] = homes.TYPE_USE_DECODE
    homes["use_desc"] = homes.FEATURETYPE
    homes["DUSE"] = home_types(homes.FEATURETYPE.values, homes.SUBADDR_TYPE.values, homes.TYPE_USE_DECODE.values,
                               homes.DESIGN_STYLE_DECODE.values, homes.LAND_CLASS_DECODE.values)
    homes["vacant"] = is_vacant(homes.LAND_CLASS_DECODE.values, homes.YEARBLT.values, homes.FMV_IMPRV.values)
    print("homes matched to a parcel:", round(homes.PIN.notna().mean(), 3), "| with year built:",
          round((homes.YEARBLT.fillna(0) > 0).mean(), 3))
    print("home types:", homes.DUSE.value_counts().to_dict())

    # building footprints per parcel (footprint assigned to the parcel holding its representative point)
    b = gpd.read_parquet(f"{R}/buildings/buildings.parquet")
    b = b[b.geometry.notna() & ~b.geometry.is_empty].copy()
    b["area"] = b.geometry.area
    bp = gpd.GeoDataFrame({"area": b.area.values}, geometry=b.geometry.representative_point().values, crs=b.crs)
    bj = gpd.sjoin(bp, p[["PIN_NUM", "geometry"]], how="inner", predicate="within")
    bj = bj[~bj.index.duplicated(keep="first")]
    bs = bj.groupby("PIN_NUM").agg(n_buildings=("area", "size"), largest_bldg_sqft=("area", "max"))
    homes["n_buildings"] = homes.PIN.map(bs.n_buildings)
    homes["largest_bldg_sqft"] = homes.PIN.map(bs.largest_bldg_sqft)
    print("footprints:", len(b), "| assigned to a parcel:", round(len(bj) / len(b), 3))

    homes = gpd.GeoDataFrame(homes, geometry="geometry", crs=2264)
    epa = pd.read_csv(f"{W}/wake_blocks.csv", dtype={"GEOID_Block": str, "County_Fips": str})
    cols = ["GEOID_Block", "Probability_Public", "Final_Class", "Est_Wells_2020", "Housing_Units", "cws_area_share"]
    homes = homes.merge(epa[cols].rename(columns={"GEOID_Block": "GEOID20"}), on="GEOID20", how="left")
    homes = gpd.GeoDataFrame(homes, geometry="geometry", crs=2264)

    # public water service areas (EPA v3, NC systems only), exactly as build_homes_meck.py
    cws = gpd.read_file(f"{W}/wake_cws_service_areas.geojson").to_crs(2264)[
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

    fe = gpd.read_parquet(f"{R}/fema_nfhl/fema_sfha_37183C.parquet")
    fe = fe[fe.SFHA_TF == "T"].copy(); fe["geometry"] = fe.geometry.make_valid()
    sf = gpd.sjoin(homes[["geometry"]], fe[["FLD_ZONE", "geometry"]], how="inner", predicate="within")
    homes["in_fema_100yr_flood"] = homes.index.isin(sf.index)
    homes["x_ft"], homes["y_ft"] = homes.geometry.x.round(1), homes.geometry.y.round(1)

    # groups, exactly as compare_epa.py; unincorporated from the address point's own city-limits field (as in Gaston
    # and Mecklenburg), cross-checked against the county's corporate-limits polygons
    homes["JURISDICT"] = homes.CORP_CITY
    homes["unincorporated"] = homes.CORP_CITY.fillna("").str.strip().str.upper().isin(UNINCORPORATED)
    lim = gpd.read_parquet(f"{R}/jurisdictions/corporate_limits.parquet")
    lim["geometry"] = lim.geometry.make_valid()
    in_lim = homes.index.isin(gpd.sjoin(homes[["geometry"]], lim[["geometry"]], predicate="within").index)
    print("share of homes where the city-limits field and the town polygons disagree:",
          round(float((homes.unincorporated.values == in_lim).mean()), 4))
    homes["group"] = np.select(
        [~homes.in_service_area & homes.unincorporated, ~homes.in_service_area,
         homes.dist_to_service_edge_ft <= 500],
        ["likely_well", "gap_town_outside_polygons", "edge_inside_within_500ft"], default="likely_public")
    homes["likely_well"] = homes.group == "likely_well"
    homes.to_parquet(f"{W}/homes.parquet")

    blk_t = homes.groupby("GEOID20").agg(homes=("likely_well", "size"), likely_well=("likely_well", "sum"),
                                         gap=("group", lambda g: (g == "gap_town_outside_polygons").sum())).reset_index()
    blk_t = epa[["GEOID_Block", "Housing_Units", "Est_Wells_2020", "Final_Class", "Probability_Public"]].rename(
        columns={"GEOID_Block": "GEOID20"}).merge(blk_t, on="GEOID20", how="left").fillna({"homes": 0, "likely_well": 0,
                                                                                           "gap": 0})
    blk_t["split_block"] = (blk_t.likely_well > 0) & (blk_t.likely_well < blk_t.homes - blk_t.gap)
    blk_t.to_csv(f"{W}/wake_block_comparison.csv", index=False)

    print("rows:", len(homes), "| in service area:", int(homes.in_service_area.sum()), "| unincorporated:",
          int(homes.unincorporated.sum()), "| in FEMA flood zone:", int(homes.in_fema_100yr_flood.sum()))
    print(homes.group.value_counts().to_string())
    print("split blocks:", int(blk_t.split_block.sum()), "| likely-well homes in them:",
          int(blk_t.loc[blk_t.split_block, "likely_well"].sum()))
    print(f"EPA: {blk_t.Est_Wells_2020.sum():,.0f} well households of {blk_t.Housing_Units.sum():,.0f} housing units")


if __name__ == "__main__":
    main()

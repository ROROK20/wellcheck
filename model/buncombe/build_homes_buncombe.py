"""One row per home (residential address point) in Buncombe County, NC, built the way mecklenburg/build_homes_meck.py
builds Mecklenburg's table (and pipeline/build_homes.py + compare_epa.py build Gaston's), with the SAME column names that
model/features.py reads, so the Gaston feature code runs unchanged.

Buncombe's address points carry no use code, so a home is an address point that falls inside a parcel whose tax class
is residential (RES_CLASS below), or inside a parcel of another class (vacant land, farmland, common area, government)
whose appraisal roll lists a dwelling (a residential building other than a garage or studio, or a manufactured home).
Home type, year built and building value come from the parcel and the county's appraisal tables.

Inputs (BUNC_DIR/raw, downloaded by fetch_buncombe.sh; PRIVATE, never committed):
  address/address.parquet              county address points (location id only)
  parcels/parcels.parquet              tax parcels: PIN, class, improved flag, town code, building and improvement values
  resbldg/resbldg.parquet              residential buildings, tax year 2025: PIN, building no., style, sq ft, year built
  mfgbldg/mfgbldg.parquet              manufactured and modular buildings (type, year built) from the appraisal building
                                       table served by the City of Asheville; one row per building sub-area
  buildings/buildings.parquet          building footprints (roof outlines)
  jurisdictions/towns.parquet          incorporated town limits
  blocks/blocks.parquet                TIGER 2024 (2020 census) blocks, county 021, with UR20 and HOUSING20
  fema_nfhl/fema_sfha_37021C.parquet   FEMA NFHL flood zones for DFIRM 37021C with SFHA_TF = 'T'
BUNC_DIR/buncombe_cws_service_areas.geojson  EPA SAB v3 community water system polygons touching the county, NC only
BUNC_DIR/buncombe_blocks.csv                 EPA 2020 block well estimates (prep_buncombe.py)

Writes (PRIVATE, house-level): BUNC_DIR/homes.parquet, BUNC_DIR/buncombe_block_comparison.csv. Prints aggregates only.

Usage:
    python build_homes_buncombe.py BUNC_DIR
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

# Parcel tax class (Buncombe "Class"; descriptions from NC OneMap's statewide parcel layer) -> Gaston DUSE code
# (model/features.py DUSE_CODES). As in Gaston's address layer and the Mecklenburg build, townhouses and condos are
# SFR (they are excluded from labels separately); manufactured-home sites are split into SW / DW below.
CLASS_TO_DUSE = {"100": "SFR",    # RESIDENTIAL
                 "101": "SFR",    # Residential
                 "173": "SFR",    # OTHER HOUSING
                 "180": "SFR",    # MULTIPLE RESIDENCES (several dwellings on one lot; 3+ homes are excluded from labels)
                 "120": "SFR",    # CONDOMINIUM
                 "121": "SFR",    # TOWNHOME
                 "170": "MANUF",  # MFG HOME SITE
                 "416": "MHP",    # MFGHOME PARK =>3 UN
                 "411": "APT",    # APARTMENTS
                 "635": "APT"}    # LOW INCOME HOUSING
RES_CLASS = set(CLASS_TO_DUSE)
CONDO_CLASS, TOWNHOUSE_CLASS = {"120"}, {"121"}
MULTI_UNIT_STYLES = {"DUPLEX (2UNITS)", "TRIPLEX(3 UNITS)"}           # Mecklenburg: duplex addresses -> MFR
NON_DWELLING_STYLES = {"DETACHED GARAGE", "DET/ATTD STUDIO NOT L"}     # residential-table buildings that are not homes
MODULAR_STYLES = {"MODULAR"}
# Appraisal building types for manufactured and modular homes (City of Asheville copy of the county table)
MFG_TO_DUSE = {"MHS": "SW",       # MFG HOUSING SWIDE
               "MHC": "SW",       # MH CONVERSION (a manufactured home converted to real property; width not recorded)
               "MHD": "DW",       # MFG HOUSING DWIDE
               "MHT": "DW",       # MFG HOUSING TRPWIDE
               "MHP": "MHP",      # MFG HOME PARK
               "MOD.OFF": "MOD", "MOD.ON": "MOD"}
MANUF_DEFAULT = "SW"   # manufactured-home site with no manufactured building on the appraisal roll (personal property)
TOWNS = {"CAS", "CBF", "CBM", "CMT", "CWV", "CWO"}


def num(s):
    return pd.to_numeric(pd.Series(s), errors="coerce")


def main_dwelling(resbldg):
    """One residential-building row per PIN: the largest by square feet (the main dwelling), as Mecklenburg keeps the
    CAMA row with the largest heated area."""
    r = resbldg.copy()
    r["SqFeet"] = num(r.SqFeet).values
    r["YearBuilt"] = num(r.YearBuilt).values
    r["_dw"] = (~r.Style.isin(NON_DWELLING_STYLES)).astype(int)      # a garage or studio is never the main dwelling
    r = r.sort_values(["PIN", "_dw", "SqFeet"], ascending=[True, False, False], na_position="last")
    return r.drop_duplicates("PIN")[["PIN", "Style", "SqFeet", "YearBuilt"]]


def dwelling_pins(resbldg, mfg):
    """Parcels whose appraisal roll lists a dwelling: a residential building other than a garage or studio, or a
    manufactured or modular home."""
    return set(resbldg.loc[~resbldg.Style.isin(NON_DWELLING_STYLES), "PIN"].dropna()) | set(mfg.parcelid.dropna())


def mfg_by_parcel(mfg):
    """One manufactured/modular building per parcel: deduplicate sub-area rows to buildings, then keep the most recently
    built one (a replaced home is the newer). Returns PIN -> (mfg_type, mfg_year)."""
    m = mfg.copy()
    m["yb"] = num(m.yearbuilt).values
    m = m.dropna(subset=["parcelid"]).drop_duplicates(["parcelid", "buildingid"])
    m = m.sort_values(["parcelid", "yb"], ascending=[True, False], na_position="last").drop_duplicates("parcelid")
    return m.rename(columns={"parcelid": "PIN", "buildingtype": "mfg_type", "yb": "mfg_year"})[
        ["PIN", "mfg_type", "mfg_year"]]


def home_types(parcel_class, style, mfg_type):
    """Gaston DUSE code per home from the parcel class, the main dwelling's style and any manufactured building."""
    cls = pd.Series(parcel_class).fillna("").values
    st = pd.Series(style).fillna("").values
    mt = pd.Series(mfg_type).fillna("").values
    duse = pd.Series(cls).map(CLASS_TO_DUSE).fillna("SFR").values.astype(object)   # other classes: a dwelling on the roll
    mfg_code = pd.Series(mt).map(MFG_TO_DUSE).fillna("").values
    has_res = st != ""
    manuf = duse == "MANUF"
    # manufactured-home sites: the manufactured building's type, else the default
    duse[manuf] = np.where(mfg_code[manuf] != "", mfg_code[manuf], MANUF_DEFAULT)
    duse[manuf & has_res & np.isin(st, list(MODULAR_STYLES))] = "MOD"
    sfr = duse == "SFR"
    # single-family classes with no residential building but a manufactured one on the roll: that home's type
    swap = sfr & ~has_res & (mfg_code != "")
    duse[swap] = mfg_code[swap]
    duse[sfr & np.isin(st, list(MULTI_UNIT_STYLES))] = "MFR"
    duse[sfr & np.isin(st, list(MODULAR_STYLES))] = "MOD"
    return duse


def improvement_value(p):
    """Assessed value of everything on the lot except land: buildings plus other improvements (sheds, barns, pools),
    the analog of Gaston's FMV_IMPRV and Mecklenburg's buildings + yard items."""
    return num(p.BuildingValue).fillna(0).values + num(p.ImprovementValue).fillna(0).values


def main():
    B = sys.argv[1]
    R = f"{B}/raw"
    a = gpd.read_parquet(f"{R}/address/address.parquet")
    a = a[a.geometry.notna() & ~a.geometry.is_empty].reset_index(drop=True)
    print("address points:", len(a))

    p = gpd.read_parquet(f"{R}/parcels/parcels.parquet")
    p = p[p.geometry.notna() & ~p.geometry.is_empty].copy()
    p["geometry"] = p.geometry.make_valid()
    p["gis_acres"] = p.geometry.area / 43560.0
    p["Class"] = p.Class.fillna("").str.strip()
    # an address point can fall in stacked polygons (condo units over the common parcel): prefer a residential class,
    # then the base parcel (extension 00000)
    resbldg = pd.read_parquet(f"{R}/resbldg/resbldg.parquet")
    mfg = pd.read_parquet(f"{R}/mfgbldg/mfgbldg.parquet")
    dw = dwelling_pins(resbldg, mfg)
    j = gpd.sjoin(a[["LocationID", "geometry"]], p[["pinnum", "pinext", "Class", "geometry"]], how="inner",
                  predicate="within")
    j["_rescls"] = j.Class.isin(RES_CLASS).astype(int)
    j["_res"] = (j.Class.isin(RES_CLASS) | j.pinnum.isin(dw)).astype(int)
    j["_base"] = (j.pinext == "00000").astype(int)
    j = j.sort_values(["_res", "_rescls", "_base"], ascending=False)
    j = j[~j.index.duplicated(keep="first")].sort_index()
    print("address points inside a parcel:", len(j), "| in a residential-class parcel:", int(j._rescls.sum()),
          "| in another class's parcel with a dwelling on the roll:", int((j._res - j._rescls).sum()))
    homes = a.loc[j.index[j._res == 1]].copy()
    homes["AKPAR"] = j.loc[homes.index, "pinnum"].values
    homes = homes.reset_index(drop=True)
    pa = p.drop_duplicates("pinnum").set_index("pinnum")
    for c in ["pin", "pinext", "Class", "Improved", "City", "CondoUnit", "nmptype", "Acreage"]:
        homes[c] = homes.AKPAR.map(pa[c]).values
    homes["CALCAC"] = homes.AKPAR.map(pa.gis_acres).values
    homes["FMV_IMPRV"] = homes.AKPAR.map(pd.Series(improvement_value(pa), index=pa.index)).values
    homes["num_parent_parcel"] = None   # Buncombe address points carry no parent-parcel id

    homes["residential_class"] = homes.Class.isin(RES_CLASS)
    rb = main_dwelling(resbldg)
    mf = mfg_by_parcel(mfg)
    homes = homes.merge(rb.rename(columns={"PIN": "AKPAR", "Style": "style", "SqFeet": "main_sqft",
                                           "YearBuilt": "res_year"}), on="AKPAR", how="left")
    homes = homes.merge(mf.rename(columns={"PIN": "AKPAR"}), on="AKPAR", how="left")
    homes["DUSE"] = home_types(homes.Class.values, homes["style"].values, homes.mfg_type.values)
    manuf_home = homes.DUSE.isin(["SW", "DW", "MHP"]) | (homes.DUSE.eq("MOD") & homes["style"].isna())
    homes["YEARBLT"] = np.where(manuf_home & homes.mfg_year.notna(), homes.mfg_year,
                                homes.res_year.where(homes.res_year.notna(), homes.mfg_year))
    homes["YEARBLT"] = homes.YEARBLT.where(homes.YEARBLT > 0)
    homes["DESC1_DESC"] = homes.Class
    print("home types:", homes.DUSE.value_counts().to_dict())
    print("year built known:", round(float(homes.YEARBLT.notna().mean()), 3), "| by type:",
          homes.groupby("DUSE").YEARBLT.apply(lambda s: round(float(s.notna().mean()), 3)).to_dict())
    print("manufactured-home sites with no manufactured building on the roll (typed SW by default):",
          int((homes.Class.eq("170") & homes.mfg_type.isna() & homes["style"].isna()).sum()))

    # building footprints per parcel (footprint assigned to the parcel holding its representative point)
    b = gpd.read_parquet(f"{R}/buildings/buildings.parquet")
    b = b[b.geometry.notna() & ~b.geometry.is_empty].copy()
    b["area"] = b.geometry.area
    bp = gpd.GeoDataFrame({"area": b.area.values}, geometry=b.geometry.representative_point().values, crs=b.crs)
    base = p[p.pinext == "00000"] if (p.pinext == "00000").any() else p
    bj = gpd.sjoin(bp, base[["pinnum", "geometry"]], how="inner", predicate="within")
    bj = bj[~bj.index.duplicated(keep="first")]
    bs = bj.groupby("pinnum").agg(n_buildings=("area", "size"), largest_bldg_sqft=("area", "max")).reset_index()
    homes = homes.merge(bs.rename(columns={"pinnum": "AKPAR"}), on="AKPAR", how="left")
    print("footprints:", len(b), "| assigned to a parcel:", round(len(bj) / len(b), 3))

    homes = gpd.GeoDataFrame(homes, geometry="geometry", crs=2264)
    blk = gpd.read_parquet(f"{R}/blocks/blocks.parquet")[["GEOID20", "UR20", "HOUSING20", "geometry"]]
    j = gpd.sjoin(homes[["geometry"]], blk, how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    for c in ["GEOID20", "UR20", "HOUSING20"]:
        homes[c] = j[c]
    miss = homes.GEOID20.isna()
    if miss.any():
        near = gpd.sjoin_nearest(homes.loc[miss, ["geometry"]], blk, how="left", distance_col="blk_dist_ft")
        near = near[~near.index.duplicated(keep="first")]
        for c in ["GEOID20", "UR20", "HOUSING20"]:
            homes.loc[miss, c] = near[c]
        print("homes assigned to nearest block:", int(miss.sum()), "| max distance ft:", round(near.blk_dist_ft.max()))
    epa = pd.read_csv(f"{B}/buncombe_blocks.csv", dtype={"GEOID_Block": str, "County_Fips": str})
    cols = ["GEOID_Block", "Probability_Public", "Final_Class", "Est_Wells_2020", "Housing_Units", "cws_area_share"]
    homes = homes.merge(epa[cols].rename(columns={"GEOID_Block": "GEOID20"}), on="GEOID20", how="left")
    homes = gpd.GeoDataFrame(homes, geometry="geometry", crs=2264)

    cws = gpd.read_file(f"{B}/buncombe_cws_service_areas.geojson").to_crs(2264)[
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

    fe = gpd.read_parquet(f"{R}/fema_nfhl/fema_sfha_37021C.parquet")
    fe = fe[fe.SFHA_TF == "T"].copy(); fe["geometry"] = fe.geometry.make_valid()
    sf = gpd.sjoin(homes[["geometry"]], fe[["FLD_ZONE", "geometry"]], how="inner", predicate="within")
    homes["in_fema_100yr_flood"] = homes.index.isin(sf.index)
    homes["x_ft"], homes["y_ft"] = homes.geometry.x.round(1), homes.geometry.y.round(1)

    # town limits: point in an incorporated-town polygon (cross-checked against the parcel's own town code)
    t = gpd.read_parquet(f"{R}/jurisdictions/towns.parquet")
    t = t[t.DistCode.isin(TOWNS)].copy(); t["geometry"] = t.geometry.make_valid()
    tj = gpd.sjoin(homes[["geometry"]], t[["DistCode", "geometry"]], how="left", predicate="within")
    tj = tj[~tj.index.duplicated(keep="first")]
    homes["town"] = tj.DistCode.reindex(homes.index)
    homes["JURISDICT"] = homes.town.fillna("BUNCOMBE")
    homes["unincorporated"] = homes.town.isna()
    agree = (homes.unincorporated == ~homes.City.fillna("").isin(TOWNS)).mean()
    print("unincorporated (outside every town polygon):", int(homes.unincorporated.sum()),
          "| agrees with the parcel's town code:", round(float(agree), 4))

    homes["group"] = np.select(
        [~homes.in_service_area & homes.unincorporated, ~homes.in_service_area,
         homes.dist_to_service_edge_ft <= 500],
        ["likely_well", "gap_town_outside_polygons", "edge_inside_within_500ft"], default="likely_public")
    homes["likely_well"] = homes.group == "likely_well"
    homes.to_parquet(f"{B}/homes.parquet")

    blk_t = homes.groupby("GEOID20").agg(homes=("likely_well", "size"), likely_well=("likely_well", "sum"),
                                         gap=("group", lambda g: (g == "gap_town_outside_polygons").sum())).reset_index()
    blk_t = epa[["GEOID_Block", "Housing_Units", "Est_Wells_2020", "Final_Class", "Probability_Public"]].rename(
        columns={"GEOID_Block": "GEOID20"}).merge(blk_t, on="GEOID20", how="left").fillna({"homes": 0, "likely_well": 0,
                                                                                           "gap": 0})
    blk_t["split_block"] = (blk_t.likely_well > 0) & (blk_t.likely_well < blk_t.homes - blk_t.gap)
    blk_t.to_csv(f"{B}/buncombe_block_comparison.csv", index=False)

    print("rows:", len(homes), "| in service area:", int(homes.in_service_area.sum()), "| unincorporated:",
          int(homes.unincorporated.sum()), "| no block:", int(homes.GEOID20.isna().sum()), "| in FEMA flood zone:",
          int(homes.in_fema_100yr_flood.sum()))
    print(homes.group.value_counts().to_string())
    print("split blocks:", int(blk_t.split_block.sum()), "| likely-well homes in them:",
          int(blk_t.loc[blk_t.split_block, "likely_well"].sum()))
    print(f"EPA: {blk_t.Est_Wells_2020.sum():,.0f} well households of {blk_t.Housing_Units.sum():,.0f} housing units")


if __name__ == "__main__":
    main()

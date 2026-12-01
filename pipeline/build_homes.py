"""One row per home (existing residential address point) in Gaston County, with public-water, block, EPA and flood context.
Owner names and mailing addresses are dropped; keep this file private (house-level)."""
import sys, numpy as np, pandas as pd, geopandas as gpd
G, D = sys.argv[1], sys.argv[2]          # G = data/gaston (parquet), D = data (EPA tables, service areas)
RES_USE = ["SFR", "MFR", "MHP", "DW", "SW", "APT", "MOD"]

a = gpd.read_parquet(f"{G}/address.parquet")
homes = a[(a.STATUS == "EXISTING") & (a.DWELLTYPE == "RES") & (a.DUSE.isin(RES_USE))][["ADDRESS_ID", "PID", "DUSE", "SUBD", "geometry"]].copy()
homes = homes.rename(columns={"PID": "addr_PID"}).reset_index(drop=True)
print("homes (existing residential address points):", len(homes))

# parcel attributes by point-in-parcel
p = gpd.read_parquet(f"{G}/parcels.parquet")
keep = ["PID", "AKPAR", "YEARBLT", "CALCAC", "FMV_IMPRV", "FMV_LAND", "TOTVAL", "SQFT", "DESC1_DESC", "property_use",
        "LAND_TYPE", "STRUCTTYPE", "FLOODAREA", "NBHDNAME", "SALE_YEAR", "geometry"]
p = p[keep].copy(); p["geometry"] = p.geometry.make_valid()
j = gpd.sjoin(homes, p, how="left", predicate="within").drop(columns="index_right")
j = j[~j.index.duplicated(keep="first")]
print("homes matched to a parcel:", round(j["AKPAR"].notna().mean(), 3))

# buildings per parcel
b = gpd.read_parquet(f"{G}/buildings.parquet")
b["area"] = b.geometry.area
bs = b.groupby("AKPAR").agg(n_buildings=("area", "size"), largest_bldg_sqft=("area", "max")).reset_index()
j = j.merge(bs, on="AKPAR", how="left")

# census block + EPA block estimates
blk = gpd.read_parquet(f"{G}/blocks.parquet")[["GEOID20", "UR20", "HOUSING20", "geometry"]]
j = gpd.sjoin(j, blk, how="left", predicate="within").drop(columns="index_right")
j = j[~j.index.duplicated(keep="first")]
miss = j["GEOID20"].isna()
if miss.any():  # points on block edges or just outside the TIGER county line: use the nearest block
    near = gpd.sjoin_nearest(j.loc[miss, ["geometry"]], blk, how="left", distance_col="blk_dist_ft")
    near = near[~near.index.duplicated(keep="first")]
    for c in ["GEOID20", "UR20", "HOUSING20"]:
        j.loc[miss, c] = near[c]
    print("homes assigned to nearest block:", int(miss.sum()), "| max distance ft:", round(near.blk_dist_ft.max()))
epa = pd.read_csv(f"{D}/gaston_blocks.csv", dtype={"GEOID_Block": str})[["GEOID_Block", "Probability_Public", "Final_Class", "Est_Wells_2020", "Housing_Units", "cws_area_share"]]
j = j.merge(epa.rename(columns={"GEOID_Block": "GEOID20"}), on="GEOID20", how="left")

# public water service areas (EPA v3): inside or not, which system, distance to nearest service area
cws = gpd.read_file(f"{D}/gaston_cws_service_areas.geojson").to_crs(2264)[["PWSID", "PWS_Name", "Data_Provider_Type", "Model_Method", "geometry"]]
cws["geometry"] = cws.geometry.make_valid()
inside = gpd.sjoin(j[["geometry"]], cws, how="inner", predicate="within")
first = inside[~inside.index.duplicated(keep="first")]
j["in_service_area"] = j.index.isin(first.index)
j["cws_pwsid"] = first["PWSID"].reindex(j.index)
j["cws_name"] = first["PWS_Name"].reindex(j.index)
j["cws_source"] = first["Data_Provider_Type"].reindex(j.index)
union = cws.union_all()
j["dist_to_service_area_ft"] = j.geometry.distance(union).round(0)          # 0 if inside
j["dist_to_service_edge_ft"] = j.geometry.distance(union.boundary).round(0)  # distance to the boundary either way

# FEMA 1%-annual-chance flood zone
fe = gpd.read_parquet(f"{G}/fema.parquet"); fe["geometry"] = fe.geometry.make_valid()
sf = gpd.sjoin(j[["geometry"]], fe[fe.SFHA_TF == "T"][["FLD_ZONE", "geometry"]], how="inner", predicate="within")
j["in_fema_100yr_flood"] = j.index.isin(sf.index)

j["x_ft"], j["y_ft"] = j.geometry.x.round(1), j.geometry.y.round(1)
j = gpd.GeoDataFrame(j, geometry="geometry", crs=2264)
j.to_parquet(f"{G}/homes.parquet")
j.drop(columns="geometry").to_csv(f"{G}/gaston_homes.csv", index=False)
print("rows:", len(j), "| in service area:", int(j.in_service_area.sum()), "| outside:", int((~j.in_service_area).sum()),
      "| no block:", int(j.GEOID20.isna().sum()), "| in FEMA flood zone:", int(j.in_fema_100yr_flood.sum()))
print(j.cws_source.value_counts(dropna=False).head())

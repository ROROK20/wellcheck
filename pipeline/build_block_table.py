"""Build a block-level starter table for the WellCheck pilot counties.

Inputs (all public, from EPA GitHub repositories):
  raw/epa_well_estimates_2020_blocks_NC.csv   EPA ORD well-use estimates by 2020 census block
  raw/epa_sab_v3_blocks_NC_raw.csv            EPA community water system (CWS) service areas v3, block assignments
  ../sab/Input_Data/MBFP/NC_MBFP_Blocks.csv  Microsoft building footprint counts by block (from the EPA SAB repo)
"""
import sys
import pandas as pd

DATA = sys.argv[1]
MBFP = sys.argv[2]
COUNTIES = {"071": "Gaston", "097": "Iredell", "159": "Rowan", "109": "Lincoln", "119": "Mecklenburg"}

w = pd.read_csv(f"{DATA}/raw/epa_well_estimates_2020_blocks_NC.csv", dtype={"State_Fips": str, "County_Fips": str, "GEOID_Block": str, "GEOID_BlockGroup": str})
w = w[w["County_Fips"].isin(COUNTIES)].copy()
w["County"] = w["County_Fips"].map(COUNTIES)

s = pd.read_csv(f"{DATA}/raw/epa_sab_v3_blocks_NC_raw.csv", dtype={"GEOID20": str, "PWSID": str})
s = s[s["GEOID20"].str[2:5].isin(COUNTIES)]
sab = s.groupby("GEOID20").agg(
    cws_ids=("PWSID", lambda x: ";".join(sorted(set(x)))),
    cws_count=("PWSID", "nunique"),
    cws_area_share=("Area_Weight", "sum"),
    cws_building_share=("Bldg_Weight", "sum"),
).reset_index()
sab["cws_area_share"] = sab["cws_area_share"].clip(upper=1)
sab["cws_building_share"] = sab["cws_building_share"].clip(upper=1)

m = pd.read_csv(MBFP, dtype={"GISJOIN": str})
# GISJOIN G SS 0 CCC 0 TTTTTT BBBB  ->  GEOID20 SS CCC TTTTTT BBBB
m["GEOID20"] = m["GISJOIN"].str[1:3] + m["GISJOIN"].str[4:7] + m["GISJOIN"].str[8:]
m = m[m["GEOID20"].str[2:5].isin(COUNTIES)][["GEOID20", "nBuildings", "meanBldg_m"]]

t = (w.merge(sab, left_on="GEOID_Block", right_on="GEOID20", how="left").drop(columns="GEOID20")
       .merge(m, left_on="GEOID_Block", right_on="GEOID20", how="left").drop(columns="GEOID20"))
t["inside_cws_area"] = t["cws_count"].fillna(0) > 0
t["cws_area_share"] = t["cws_area_share"].fillna(0)
t["cws_building_share"] = t["cws_building_share"].fillna(0)
t["cws_count"] = t["cws_count"].fillna(0).astype(int)
t = t.rename(columns={"nBuildings": "buildings_msft", "meanBldg_m": "mean_building_m2"})
t.to_csv(f"{DATA}/pilot_counties_blocks.csv", index=False)
t[t["County"] == "Gaston"].to_csv(f"{DATA}/gaston_blocks.csv", index=False)

print("match rates: sab", round(t["inside_cws_area"].mean(), 3), "mbfp", round(t["buildings_msft"].notna().mean(), 3))
rows = []
for c, g in t.groupby("County"):
    wells = g["Est_Wells_2020"].sum()
    inside = g.loc[g["inside_cws_area"], "Est_Wells_2020"].sum()
    rows.append(dict(County=c, blocks=len(g), housing_units=int(g["Housing_Units"].sum()),
                     est_well_households=int(round(wells)),
                     pct_households_on_wells=round(100 * wells / g["Housing_Units"].sum(), 1),
                     well_households_in_blocks_touching_cws=int(round(inside)),
                     pct_of_wells_near_public_water=round(100 * inside / wells, 1) if wells else 0,
                     well_households_in_blocks_mostly_inside_cws=int(round(g.loc[g["cws_area_share"] >= 0.5, "Est_Wells_2020"].sum()))))
summary = pd.DataFrame(rows).sort_values("est_well_households", ascending=False)
summary.to_csv(f"{DATA}/pilot_county_summary.csv", index=False)
print(summary.to_string(index=False))

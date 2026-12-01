"""Label-free baseline vs EPA's block estimates for Gaston County.
Groups: likely_well = outside every public water service area AND in unincorporated county;
        gap = outside every service area but inside a town (likely missing service-area polygons, e.g. Cramerton);
        edge = inside a service area within 500 ft of its edge; likely_public = the rest."""
import sys, numpy as np, pandas as pd, geopandas as gpd
G, D = sys.argv[1], sys.argv[2]
UNINC = {"GASTON COUNTY", "COUNTY", "GASTON"}
h = gpd.read_parquet(f"{G}/homes.parquet")
a = pd.read_parquet(f"{G}/address.parquet", columns=["ADDRESS_ID", "JURISDICT"])
h = h.merge(a, on="ADDRESS_ID", how="left")
h["unincorporated"] = h.JURISDICT.isin(UNINC)
h["group"] = np.select(
    [~h.in_service_area & h.unincorporated, ~h.in_service_area, h.dist_to_service_edge_ft <= 500],
    ["likely_well", "gap_town_outside_polygons", "edge_inside_within_500ft"], default="likely_public")
h["likely_well"] = h.group == "likely_well"
h.to_parquet(f"{G}/homes.parquet")
h.drop(columns="geometry").to_csv(f"{G}/gaston_homes.csv", index=False)

epa = pd.read_csv(f"{D}/gaston_blocks.csv", dtype={"GEOID_Block": str}).rename(columns={"GEOID_Block": "GEOID20"})
blk = h.groupby("GEOID20").agg(homes=("likely_well", "size"), likely_well=("likely_well", "sum"),
                               gap=("group", lambda g: (g == "gap_town_outside_polygons").sum())).reset_index()
blk = epa[["GEOID20", "Housing_Units", "Est_Wells_2020", "Final_Class", "Probability_Public"]].merge(blk, on="GEOID20", how="left").fillna({"homes": 0, "likely_well": 0, "gap": 0})
blk["share_likely_well"] = np.where(blk.homes > 0, blk.likely_well / blk.homes, np.nan)
blk["split_block"] = (blk.likely_well > 0) & (blk.likely_well < blk.homes - blk.gap)
blk.to_csv(f"{G}/gaston_block_comparison.csv", index=False)

n = len(h); hu = epa.Housing_Units.sum(); ew = epa.Est_Wells_2020.sum()
print(h.group.value_counts().to_string()); print()
lw = int(h.likely_well.sum())
print(f"likely-well homes: {lw:,} of {n:,} ({100*lw/n:.1f}%)  | EPA: {ew:,.0f} of {hu:,} housing units ({100*ew/hu:.1f}%)")
print("gap homes by town:", h[h.group == "gap_town_outside_polygons"].JURISDICT.value_counts().head(6).to_dict())

b = blk[(blk.homes - blk.gap) > 0].copy()
maj = b.share_likely_well >= 0.5; priv = b.Final_Class == "Private"
print(f"\nblocks with homes (excluding pure data-gap blocks): {len(b):,} | agree on block label: {100*(maj == priv).mean():.1f}%")
print(f"  EPA 'public' but most homes likely wells: {(~priv & maj).sum():,} blocks, {int(b.loc[~priv & maj, 'likely_well'].sum()):,} likely-well homes")
print(f"  EPA 'private' but most homes inside service areas: {(priv & ~maj).sum():,} blocks, {int((b.loc[priv & ~maj, 'homes'] - b.loc[priv & ~maj, 'likely_well'] - b.loc[priv & ~maj, 'gap']).sum()):,} homes")
s = b[b.split_block]
print(f"split blocks: {len(s):,} | homes in them: {int(s.homes.sum()):,} | likely-well homes in them: {int(s.likely_well.sum()):,} ({100*s.likely_well.sum()/lw:.1f}% of all likely-well homes)")
lwh = h[h.likely_well]; pub = h[h.group == "likely_public"]
print(f"\nmedian year built likely-well / likely-public: {lwh.YEARBLT.replace(0, np.nan).median():.0f} / {pub.YEARBLT.replace(0, np.nan).median():.0f}")
print(f"median acres likely-well / likely-public: {lwh.CALCAC.median():.2f} / {pub.CALCAC.median():.2f}")
print(f"likely-well homes built 2021 or later: {int((lwh.YEARBLT >= 2021).sum()):,}")
print("likely-well by type:", lwh.DUSE.value_counts().to_dict())
print(f"likely-well in FEMA 100-yr flood zone: {int(lwh.in_fema_100yr_flood.sum())}")

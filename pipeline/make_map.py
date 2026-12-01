"""Block-level map: where EPA's whole-block well label agrees, disagrees, or is split by a service-area line."""
import sys, numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
G, D, OUT = sys.argv[1:4]
blk = gpd.read_parquet(f"{G}/blocks.parquet")[["GEOID20", "geometry"]]
c = pd.read_csv(f"{G}/gaston_block_comparison.csv", dtype={"GEOID20": str})
b = blk.merge(c, on="GEOID20", how="left")
priv = b.Final_Class == "Private"; maj = b.share_likely_well >= 0.5
b["cat"] = np.select(
    [b.homes == 0, b.split_block, b.gap >= b.homes / 2, (priv & ~maj) | (~priv & maj), priv & maj],
    ["none", "split", "gap", "disagree", "agree_wells"], default="agree_public")
col = {"none": "#ffffff", "agree_public": "#e9e9e9", "agree_wells": "#b5b5b5",
       "disagree": "#257de0", "split": "#f47230", "gap": "#00b894"}
cws = gpd.read_file(f"{D}/gaston_cws_service_areas.geojson").to_crs(2264)
county = b.dissolve().geometry.iloc[0]
cws = cws.clip(county)

fig, ax = plt.subplots(figsize=(14, 7.2), dpi=160)
fig.subplots_adjust(left=0.01, right=0.62, top=0.88, bottom=0.07)
for k, v in col.items():
    s = b[b.cat == k]
    if len(s): s.plot(ax=ax, color=v, edgecolor="#ffffff", linewidth=0.15)
cws.boundary.plot(ax=ax, color="#191919", linewidth=0.45)
gpd.GeoSeries([county], crs=2264).boundary.plot(ax=ax, color="#666666", linewidth=0.8)
ax.set_axis_off()
n = b.cat.value_counts()
hc = b.groupby("cat").homes.sum()
lw = b.groupby("cat").likely_well.sum()
leg = [Patch(fc=col["split"], label=f"Split: homes on both sides of a service-area line\n({n.get('split',0)} blocks, {int(hc.get('split',0)):,} homes)"),
       Patch(fc=col["disagree"], label=f"EPA's block label disagrees with\nhouse-level data ({n.get('disagree',0)} blocks)"),
       Patch(fc=col["gap"], label=f"Town homes outside mapped service areas\n(data gap, {n.get('gap',0)} blocks)"),
       Patch(fc=col["agree_wells"], label=f"Agree: mostly wells ({n.get('agree_wells',0)} blocks)"),
       Patch(fc=col["agree_public"], label=f"Agree: public water ({n.get('agree_public',0)} blocks)"),
       Line2D([0], [0], color="#191919", lw=0.8, label="Public water service area (EPA v3)")]
ax.legend(handles=leg, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=10, labelcolor="#191919", handlelength=1.6, labelspacing=0.9)
fig.text(0.01, 0.95, "Gaston County: where a block-level well map can't be right for every home", ha="left", fontsize=15, color="#191919")
fig.text(0.01, 0.91, "Census blocks compared: EPA's 2020 whole-block label vs. 117,114 homes placed inside or outside public water service areas", ha="left", fontsize=10, color="#666666")
fig.text(0.01, 0.02, "Sources: EPA ORD well estimates (2020) and community water system service areas v3; Gaston County GIS address points and parcels; US Census 2020 blocks. "
         "Block-level only: no individual homes shown.", fontsize=7, color="#666666")
fig.savefig(OUT, facecolor="#ffffff"); print(n.to_dict())

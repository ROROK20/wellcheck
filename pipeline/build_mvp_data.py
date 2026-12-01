"""Block-level data for the public WellCheck prototype. No house-level records leave this script:
counts per census block only, with counts under 5 suppressed in the output file itself (see suppress.py)."""
import sys, json, numpy as np, pandas as pd, geopandas as gpd
G, D, OUT = sys.argv[1:4]
h = gpd.read_parquet(f"{G}/homes.parquet")
h["lw"] = h.group == "likely_well"
h["pre1980"] = h.lw & h.YEARBLT.between(1, 1979)
h["manuf"] = h.lw & h.DUSE.isin(["DW", "SW", "MHP"])
h["flood"] = h.lw & h.in_fema_100yr_flood
h["edge"] = h.group == "edge_inside_within_500ft"
h["gap"] = h.group == "gap_town_outside_polygons"
mode = lambda x: x.dropna().value_counts().index[0] if x.notna().any() else ""
agg = h.groupby("GEOID20").agg(homes=("lw", "size"), lw=("lw", "sum"), edge=("edge", "sum"), gap=("gap", "sum"),
                               pre1980=("pre1980", "sum"), manuf=("manuf", "sum"), flood=("flood", "sum"),
                               nbhd=("NBHDNAME", mode), town=("JURISDICT", mode)).reset_index()
cmp_ = pd.read_csv(f"{G}/gaston_block_comparison.csv", dtype={"GEOID20": str})[["GEOID20", "Est_Wells_2020", "Final_Class", "split_block"]]
blk = gpd.read_parquet(f"{G}/blocks.parquet")[["GEOID20", "geometry"]].merge(cmp_, on="GEOID20", how="left").merge(agg, on="GEOID20", how="left")
for c in ["homes", "lw", "edge", "gap", "pre1980", "manuf", "flood"]:
    blk[c] = blk[c].fillna(0).astype(int)
blk["inside"] = blk.homes - blk.lw - blk.gap
priv = blk.Final_Class == "Private"; maj = (blk.lw / blk.homes.where(blk.homes > 0)) >= 0.5
blk["cat"] = np.select([blk.homes == 0, blk.split_block.fillna(False).astype(bool), blk.gap >= blk.homes / 2,
                        (priv & ~maj) | (~priv & maj), priv & maj], ["none", "split", "gap", "disagree", "agree_wells"], "agree_public")
# prototype outreach priority: each likely-well home = 1 point + 1 per risk factor; x1.5 where EPA's map calls the block public
blk["score"] = ((blk.lw + blk.pre1980 + blk.manuf + blk.flood) * np.where(blk.Final_Class == "Public", 1.5, 1.0)).round(1)

# project to an SVG frame (EPSG:2264 feet -> 1000 units wide, y flipped)
county = blk.union_all()
x0, y0, x1, y1 = county.bounds; S = 1000 / (x1 - x0); H = (y1 - y0) * S
def path(geom, tol):
    g = geom.simplify(tol, preserve_topology=True)
    polys = [g] if g.geom_type == "Polygon" else list(getattr(g, "geoms", []))
    out = []
    for p in polys:
        if p.geom_type != "Polygon" or p.is_empty: continue
        for ring in [p.exterior, *p.interiors]:
            pts = [f"{(x - x0) * S:.1f} {(y1 - y) * S:.1f}" for x, y in ring.coords[:-1]]
            if len(pts) >= 3: out.append("M" + "L".join(pts) + "Z")
    return "".join(out)
rows = []
for r in blk.itertuples():
    if r.homes == 0: continue
    c = r.geometry.representative_point()
    rows.append([r.GEOID20[5:], path(r.geometry, 60), r.cat, r.homes, r.lw, r.edge, r.gap, r.inside, int(round(r.Est_Wells_2020 or 0)),
                 r.Final_Class or "", r.pre1980, r.manuf, r.flood, float(r.score), r.nbhd or "", (r.town or "").title(),
                 round((c.x - x0) * S, 1), round((y1 - c.y) * S, 1)])
cws = gpd.read_file(f"{D}/gaston_cws_service_areas.geojson").to_crs(2264)
cws_path = path(cws.union_all().intersection(county), 80)
a = pd.read_parquet(f"{G}/address.parquet", columns=["JURISDICT", "geometry"])
a = gpd.GeoDataFrame(a, geometry=gpd.GeoSeries.from_wkb(a.geometry) if a.geometry.dtype == object else a.geometry, crs=2264)
towns = []
for t, g in a[~a.JURISDICT.isin(["GASTON COUNTY", "COUNTY", "GASTON"])].groupby("JURISDICT"):
    if len(g) < 400: continue
    towns.append([t.title(), round((g.geometry.x.median() - x0) * S, 1), round((y1 - g.geometry.y.median()) * S, 1), len(g)])
tot = dict(homes=int(len(h)), lw=int(h.lw.sum()), gap=int(h.gap.sum()), edge=int(h.edge.sum()),
           split_blocks=int(blk.split_block.fillna(False).astype(bool).sum()),
           lw_in_split=int(blk.loc[blk.split_block.fillna(False).astype(bool), "lw"].sum()),
           epa_wells=int(round(cmp_.Est_Wells_2020.sum())), epa_hu=98136, blocks_with_homes=len(rows))
cols = ["id", "d", "cat", "homes", "lw", "edge", "gap", "inside", "epa", "epaClass", "pre1980", "manuf", "flood", "score", "nbhd", "town", "cx", "cy"]
top = sorted(rows, key=lambda r: -r[13])[:12]  # console check uses exact counts; the file gets suppressed ones
from suppress import suppress_rows, check
pub = suppress_rows(cols, rows)
assert check(cols, rows, pub) == 0
data = dict(w=1000, h=round(H, 1), county=path(county, 80), cws=cws_path, towns=towns, totals=tot, cols=cols, blocks=pub)
json.dump(data, open(OUT, "w"), separators=(",", ":"))
print(tot, "| towns", [t[0] for t in towns], "| size KB", round(len(json.dumps(data, separators=(",", ":"))) / 1024))
for r in top: print(r[0], r[14], r[15], "homes", r[3], "lw", r[4], "pre80", r[10], "manuf", r[11], "flood", r[12], r[9], "score", r[13])

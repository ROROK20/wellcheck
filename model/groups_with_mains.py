"""Recompute WellCheck's four label-free groups with water-main evidence, and compare service-area vintages.

No countywide water-main layer is published for Gaston County. What is published (see LABEL_SOURCES.md):
  * City of Kings Mountain water mains (only a small part of Gaston County is in that system);
  * fire hydrants: Gaston County (all towns), City of Gastonia, City of Kings Mountain. A hydrant sits on a
    public water main, so "distance to the nearest hydrant or main" is used as a stand-in for distance to a main;
  * the Two Rivers Utilities (Gastonia) 2024 water service area polygon;
  * the 2004 NC OneMap "Type A Current Public Water Systems" polygons (NC Rural Center inventory, 2004-2006).

Outputs are AGGREGATE only (county totals and counts of census blocks); they are merged into results.json under
"main_proxy_groups" and "service_area_vintages". Any block-level table written for the public site must go through
pipeline/suppress.py; this script writes none.

Usage:
    python groups_with_mains.py GASTON_DIR DATA_DIR RAW_DIR OUT_JSON
"""
import json
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree

NEAR_FT = 500      # same distance the published "edge" group uses
FAR_FT = 1500      # inside a service area but this far from any hydrant or main
SENSITIVITY_FT = [300, 1000]


def nearest_distance(points, targets):
    tree = STRtree(targets)
    idx = tree.nearest(points.values)
    return np.asarray(points.distance(gpd.GeoSeries(np.asarray(targets)[idx], crs=points.crs, index=points.index)))


def regroup(h, d_main, near_ft=NEAR_FT, far_ft=FAR_FT):
    """Published groups, refined with distance to the nearest hydrant/main."""
    g = h.group.values
    return np.select(
        [(g == "likely_well") & (d_main <= near_ft),
         g == "likely_well",
         g == "gap_town_outside_polygons",
         (g != "gap_town_outside_polygons") & h.in_service_area.values & (d_main > far_ft),
         g == "edge_inside_within_500ft"],
        ["outside_but_main_nearby", "likely_well", "gap_town_outside_polygons", "inside_but_no_main_nearby",
         "edge_inside_within_500ft"], "likely_public")


def block_summary(h, grp):
    t = pd.DataFrame({"GEOID20": h.GEOID20.values, "lw": grp == "likely_well", "gap": grp == "gap_town_outside_polygons"})
    b = t.groupby("GEOID20").agg(homes=("lw", "size"), lw=("lw", "sum"), gap=("gap", "sum"))
    return int(((b.lw > 0) & (b.lw < b.homes - b.gap)).sum()), int(b.loc[(b.lw > 0) & (b.lw < b.homes - b.gap), "lw"].sum())


def homes_inside(h, polys):
    j = gpd.sjoin(h[["geometry"]], polys[["geometry"]], predicate="within")
    return h.index.isin(j.index)


def main():
    G, D, RAW, OUT = sys.argv[1:5]
    h = gpd.read_parquet(f"{G}/homes.parquet")
    county = gpd.read_parquet(f"{G}/blocks.parquet").union_all()

    hyd = pd.concat([gpd.read_file(f"{RAW}/{d}/hydrants.geojson").to_crs(2264).geometry
                     for d in ["county_hydrants", "gastonia_hydrants", "km_hydrants"]], ignore_index=True)
    hyd = hyd[hyd.notna() & ~hyd.is_empty]
    mains = gpd.read_file(f"{RAW}/km_mains/mains.geojson").to_crs(2264).geometry
    mains = mains[mains.notna() & ~mains.is_empty]
    d_hyd = nearest_distance(h.geometry, hyd.values)
    d_main = nearest_distance(h.geometry, mains.values)
    d_any = np.minimum(d_hyd, d_main)

    res = {"sources": {"hydrants": int(len(hyd)), "kings_mountain_main_segments": int(len(mains)),
                       "kings_mountain_main_miles_in_gaston": round(float(mains.intersection(county).length.sum()) / 5280, 1)},
           "definitions": {"outside_but_main_nearby": f"likely_well home within {NEAR_FT} ft of a hydrant or main",
                           "inside_but_no_main_nearby": f"inside a service area, more than {FAR_FT} ft from any hydrant or main"}}
    pub = h.group.value_counts().to_dict()
    res["published_groups"] = {k: int(v) for k, v in pub.items()}
    res["homes_within_500ft_of_kings_mountain_main"] = int((d_main <= 500).sum())
    grp = regroup(h, d_any)
    res["refined_groups"] = {k: int(v) for k, v in pd.Series(grp).value_counts().items()}
    sb, lw_sb = block_summary(h, np.where(grp == "outside_but_main_nearby", "edge_inside_within_500ft", grp))
    res["split_blocks_after_refinement"] = {"split_blocks": sb, "likely_well_homes_in_split_blocks": lw_sb,
                                            "published": {"split_blocks": 282, "likely_well_homes_in_split_blocks": 9837}}
    blk = pd.DataFrame({"GEOID20": h.GEOID20.values, "moved": grp == "outside_but_main_nearby",
                        "inside_far": grp == "inside_but_no_main_nearby"}).groupby("GEOID20").sum()
    res["blocks_with_any_reclassified_home"] = {"outside_but_main_nearby": int((blk.moved > 0).sum()),
                                                "inside_but_no_main_nearby": int((blk.inside_far > 0).sum())}
    res["sensitivity"] = {f"near_{n}ft": {k: int(v) for k, v in pd.Series(regroup(h, d_any, near_ft=n))
                                          .value_counts().items()} for n in SENSITIVITY_FT}
    res["median_ft_to_hydrant_or_main_by_published_group"] = {
        k: int(np.median(d_any[h.group.values == k])) for k in pub}

    # Service-area vintages: 2004 NC OneMap polygons vs EPA v3, and TRU 2024 vs EPA v3
    cws = gpd.read_file(f"{D}/gaston_cws_service_areas.geojson").to_crs(2264)
    cws["geometry"] = cws.geometry.make_valid()
    ws04 = gpd.read_file(f"{RAW}/nconemap_ws2004/type_a_current_water_2004.geojson").to_crs(2264)
    ws04["geometry"] = ws04.geometry.make_valid()
    ws04 = ws04[ws04.intersects(county)]
    in_v3 = h.in_service_area.values.astype(bool)
    in_04 = homes_inside(h, ws04)
    v3_muni = cws[cws.Data_Provider_Type == "State Agency"]
    in_v3_muni = homes_inside(h, v3_muni)
    a04, av3 = ws04.union_all().intersection(county), v3_muni.union_all().intersection(county)
    vint = {"nconemap_2004_polygons_in_gaston": int(len(ws04)),
            "epa_v3_state_agency_polygons_touching_gaston": int(len(v3_muni)),
            "area_sq_mi": {"nconemap_2004": round(a04.area / 27878400, 1), "epa_v3_state_agency": round(av3.area / 27878400, 1),
                           "overlap": round(a04.intersection(av3).area / 27878400, 1)},
            "homes": {"inside_2004": int(in_04.sum()), "inside_epa_v3_state_agency": int(in_v3_muni.sum()),
                      "inside_epa_v3_any": int(in_v3.sum()), "inside_both_2004_and_v3_state_agency": int((in_04 & in_v3_muni).sum()),
                      "inside_2004_only": int((in_04 & ~in_v3_muni).sum()), "inside_v3_state_agency_only": int((~in_04 & in_v3_muni).sum())}}
    tru = gpd.read_file(f"{RAW}/gastonia_tru_area/tru_water_area_2024.geojson").to_crs(2264).geometry.make_valid()
    in_tru24 = homes_inside(h, gpd.GeoDataFrame(geometry=tru))
    in_tru_v3 = homes_inside(h, cws[cws.PWSID == "NC0136010"])
    vint["tru_2024_vs_epa_v3"] = {
        "area_sq_mi": {"tru_2024": round(tru.union_all().area / 27878400, 1),
                       "epa_v3_tru": round(cws[cws.PWSID == "NC0136010"].union_all().area / 27878400, 1)},
        "homes_inside_tru_2024": int(in_tru24.sum()), "homes_inside_epa_v3_tru": int(in_tru_v3.sum()),
        "homes_in_tru_2024_not_in_epa_v3_tru": int((in_tru24 & ~in_tru_v3).sum()),
        "published_likely_well_homes_inside_tru_2024": int((in_tru24 & (h.group.values == "likely_well")).sum()),
        "published_gap_homes_inside_tru_2024": int((in_tru24 & (h.group.values == "gap_town_outside_polygons")).sum())}

    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    out["main_proxy_groups"] = res
    out["service_area_vintages"] = vint
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({"main_proxy_groups": res, "service_area_vintages": vint}, indent=1))


if __name__ == "__main__":
    main()

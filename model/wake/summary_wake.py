"""Aggregate description of the Wake inputs and home table, merged into results_wake.json under 'home_table' and
'sources', so every number in README_wake.md comes from a file the code wrote. Counts under 5 suppressed.

Usage:
    python summary_wake.py WAKE_DIR RESULTS_JSON
"""
import json
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import labels_wake  # noqa: E402
from suppress_wake import suppress  # noqa: E402


def main():
    W, OUT = sys.argv[1], sys.argv[2]
    R = f"{W}/raw"
    h = pd.read_parquet(f"{W}/homes.parquet", columns=["group", "in_service_area", "unincorporated", "DUSE", "PIN",
                                                       "in_fema_100yr_flood", "n_buildings", "YEARBLT"])
    cmp_ = pd.read_csv(f"{W}/wake_block_comparison.csv", dtype={"GEOID20": str})
    epa = pd.read_csv(f"{W}/wake_blocks.csv", dtype={"GEOID_Block": str})
    feats = pd.read_parquet(f"{W}/features.parquet", columns=["dist_hydrant_ft", "n_buildings"])
    cws = gpd.read_file(f"{W}/wake_cws_service_areas.geojson")
    homes_tab = {
        "homes": int(len(h)),
        "homes_by_group": {k: int(v) for k, v in h.group.value_counts().items()},
        "inside_epa_service_area": int(h.in_service_area.sum()),
        "unincorporated": int(h.unincorporated.sum()),
        "in_fema_1pct_flood_zone": int(h.in_fema_100yr_flood.sum()),
        "home_types": {k: int(v) for k, v in h.DUSE.value_counts().items()},
        "split_blocks": int(cmp_.split_block.sum()),
        "likely_well_homes_in_split_blocks": int(cmp_.loc[cmp_.split_block, "likely_well"].sum()),
        "epa_well_households_county": round(float(epa.Est_Wells_2020.sum())),
        "epa_housing_units_county": round(float(epa.Housing_Units.sum())),
        "epa_cws_polygons_touching_wake_nc_only": int(len(cws)),
        "homes_with_county_hydrant_distance_share": round(float(feats.dist_hydrant_ft.notna().mean()), 4),
        "homes_on_a_parcel_with_a_footprint_share": round(float((feats.n_buildings > 0).mean()), 4),
        "median_footprints_per_home_parcel": float(np.median(feats.n_buildings[feats.n_buildings > 0])),
    }
    full = gpd.read_parquet(f"{R}/wells_full/wells_full.parquet").to_crs(2264)
    snap = gpd.read_parquet(f"{R}/wells_wellseptic/wells.parquet").to_crs(2264)
    wells = labels_wake.pool_records(full, snap)
    wells["cls"] = labels_wake.well_class(wells)
    homes_g = gpd.read_parquet(f"{W}/homes.parquet", columns=["PIN", "geometry"])
    parcels = gpd.read_parquet(f"{R}/parcels/parcels.parquet", columns=["PIN_NUM", "geometry"])
    parcels["PIN_NUM"] = parcels.PIN_NUM.astype(str).str.strip()
    parcels["geometry"] = parcels.geometry.make_valid()
    ties, orphans = labels_wake.tie_wells(homes_g, parcels, wells)
    pre = labels_wake.norm_permit(wells.PERMITNUM).str.split("-").str[0]
    st = labels_wake.norm_status(wells.STATUS).replace("", "blank")
    recs = {"layer_rows": {"wells_full": int(len(full)), "wells_wellseptic": int(len(snap))},
            "pooled_records": int(len(wells)), "pooled_by_layer": {k: int(v) for k, v in wells.layer.value_counts().items()},
            "by_status": {k: int(v) for k, v in st.value_counts().items()},
            "by_class": {k: int(v) for k, v in wells.cls.value_counts().items()},
            "by_permit_series": {(k or "blank"): int(v) for k, v in pre.value_counts().items() if v >= 25},
            "by_location_source": {(str(k).strip() or "blank"): int(v) for k, v in
                                   wells.SOURCE.fillna("").value_counts().items()},
            "with_well_depth": int((pd.to_numeric(wells.WELL_DEPTH, errors="coerce").fillna(0) > 0).sum()),
            "tied_to_a_home": {c: int((wells.cls == c).sum() - len(orphans[c])) for c in orphans},
            "orphans": {c: int(len(v)) for c, v in orphans.items()}}
    src = {"mar_address_points": int(len(pd.read_parquet(f"{R}/mar/mar.parquet", columns=["CSAID"]))),
           "parcels": int(len(pd.read_parquet(f"{R}/parcels/parcels.parquet", columns=["PIN_NUM"]))),
           "fire_protection_rows_rank1": int(len(pd.read_parquet(f"{R}/fire/fire_protection.parquet"))),
           "corporate_limit_polygons": int(len(gpd.read_parquet(f"{R}/jurisdictions/corporate_limits.parquet"))),
           "fema_sfha_polygons_37183C": int(len(gpd.read_parquet(f"{R}/fema_nfhl/fema_sfha_37183C.parquet"))),
           "microsoft_footprints_in_wake": int(len(gpd.read_parquet(f"{R}/buildings/buildings.parquet"))),
           "census_blocks": int(len(gpd.read_parquet(f"{R}/blocks/blocks.parquet"))),
           "hydrant_points_cary": int(len(gpd.read_parquet(f"{R}/hydrants_cary/hydrants.parquet"))),
           "hydrant_points_fuquay_varina": int(len(gpd.read_parquet(f"{R}/hydrants_fv/hydrants.parquet")))}
    res = json.load(open(OUT))
    res["home_table"] = homes_tab
    res["well_records"] = recs
    res["sources"] = src
    json.dump(suppress(res), open(OUT, "w"), indent=1)
    print(json.dumps(suppress({"home_table": homes_tab, "well_records": recs, "sources": src}), indent=1))


if __name__ == "__main__":
    main()

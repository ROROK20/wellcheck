"""Buncombe feature table: runs model/features.py build() UNCHANGED on the Buncombe home table, with the county's
fire-hydrant layer ("buncombe county fire hydrants", Buncombe County ArcGIS Online) in place of Gaston County's.

That hydrant layer is an older snapshot: its install dates run from 1963 to 2004, so hydrants added since (new
subdivisions, extensions) are missing and some homes look farther from a hydrant than they are. Its coverage by town is
printed here; evaluate_buncombe.py also tests every model without this feature.

Writes BUNC_DIR/features.parquet (PRIVATE, house-level) and BUNC_DIR/features_summary.json (aggregate counts of the
home table and hydrant coverage by town, copied into results_buncombe.json). Prints aggregates only.

Usage:
    python features_buncombe.py BUNC_DIR
"""
import json
import os
import sys

import geopandas as gpd
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import features  # noqa: E402  (the Gaston feature code, imported, not copied)


def hydrants(B):
    h = gpd.read_parquet(f"{B}/raw/hydrants/hydrants.parquet").to_crs(2264)
    h = h[h.geometry.notna() & ~h.geometry.is_empty]
    return h[h.LIFECYCLES.fillna("") != "Abandoned"]


def hydrant_coverage(B, homes, f, hyd):
    """Aggregate coverage check of the hydrant layer by town (BUNCOMBE = outside every town)."""
    sfr = homes.DUSE.eq("SFR")
    med = f.dist_hydrant_ft[sfr].groupby(homes.JURISDICT[sfr]).median().round(0)
    t = gpd.read_parquet(f"{B}/raw/jurisdictions/towns.parquet")
    t = t[t.DistCode.isin(set(homes.JURISDICT))]
    tj = gpd.sjoin(hyd[["geometry"]], t[["DistCode", "geometry"]], how="left", predicate="within")
    tj = tj[~tj.index.duplicated(keep="first")]
    n_hyd = tj.DistCode.fillna("BUNCOMBE").value_counts()
    n_sfr = homes[sfr].JURISDICT.value_counts()
    inst = pd.to_datetime(hyd.INSTALLDAT, errors="coerce", unit="ms" if hyd.INSTALLDAT.dtype.kind in "if" else None)
    return {"hydrants": int(len(hyd)),
            "install_year_range_where_recorded": [int(inst.dt.year.min()), int(inst.dt.year.max())],
            "hydrants_with_install_date": int(inst.notna().sum()),
            "by_town": {k: {"single_family_homes": int(v), "hydrants": int(n_hyd.get(k, 0)),
                            "hydrants_per_1000_single_family_homes": round(1000 * n_hyd.get(k, 0) / v, 1),
                            "median_ft_single_family_home_to_hydrant": float(med.get(k))}
                        for k, v in n_sfr.items()}}


def main():
    B = sys.argv[1]
    homes = gpd.read_parquet(f"{B}/homes.parquet")
    hyd = hydrants(B)
    f = features.build(homes, hyd.geometry)
    f.to_parquet(f"{B}/features.parquet")
    print("features:", f.shape, "| hydrants:", len(hyd), "| missing share by column:")
    print(f.isna().mean().round(3).to_string())
    cov = hydrant_coverage(B, homes, f, hyd)
    print("hydrant coverage:", json.dumps(cov))
    summary = {"hydrant_coverage": cov,
               "homes": int(len(homes)), "homes_by_type": {k: int(v) for k, v in homes.DUSE.value_counts().items()},
               "homes_on_residential_class_parcels": int(homes.residential_class.sum()),
               "homes_on_other_parcels_with_a_dwelling_on_the_roll": int((~homes.residential_class).sum()),
               "year_built_known_share": round(float(homes.YEARBLT.notna().mean()), 4),
               "homes_by_published_group": {k: int(v) for k, v in homes.group.value_counts().items()},
               "in_epa_service_area": int(homes.in_service_area.sum()),
               "unincorporated": int(homes.unincorporated.sum()),
               "in_fema_flood_zone": int(homes.in_fema_100yr_flood.sum()),
               "epa_service_area_systems": int(homes.cws_pwsid.nunique()),
               "feature_missing_share_all_homes": {c: round(float(v), 4) for c, v in f.isna().mean().items()}}
    json.dump(summary, open(f"{B}/features_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()

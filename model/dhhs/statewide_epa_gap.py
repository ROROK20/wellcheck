"""Statewide check: where do North Carolina's state-lab-tested private wells sit relative to EPA's 2020 block-level
well estimates? Writes AGGREGATE numbers only (no addresses, no coordinates, no house-level rows).

Input rows are NC DHHS Private Well Water Quality Database results (state-lab tests of private wells, 2009 on,
all counties; only the fields in run_statewide.sh are downloaded, never owner names). Every row is a private well
that someone tested, so each location is a confirmed well. The question: how many of these real wells sit in
census blocks where EPA's 2020 estimate (Murray, Hall & Riveros-Iregui, 2025) assigns zero wells?

Method (fixed before looking at the statewide result; same 0.5 cutoff as epa_gap_meck.py):
  1. Keep rows whose geocoded point (LatitudeG/LongitudeG) has at least 4 decimals and falls inside NC's bounding
     box. In Gaston, 94.7% of such points fall in the same 2020 block as the address-matched home (3,384 checks).
  2. Drop points shared by 5 or more different street addresses (likely ZIP or town centroids, not homes).
  3. One location per well: street key (house number + first street word + ZIP) when the address parses,
     otherwise the point rounded to 5 decimals (about 1 m).
  4. Point in 2020 census block (TIGER), joined to EPA's 2020 estimate. "EPA assigns zero wells" = Est_Wells_2020
     below 0.5.
  5. Robustness to geocoding error: the share that is also at least 100 m (and 250 m) from every block EPA
     credits with wells.
  6. Results: statewide share, by county (counts under 5 hidden), by test period, new vs existing wells, and for
     wells with a result over a health limit (arsenic > 0.010 mg/L, lead > 0.015 mg/L, nitrate > 10 mg/L,
     E. coli present, total coliform present).

Only tests from 2009-2018 carry a geocoded point (none from 2019 on in Gaston and Mecklenburg), so every located
well was tested before EPA's 2020 estimate. Later tests are not geocoded here (addresses are never sent to an
outside geocoder).

Limits: tested wells are not a random sample of wells (testing programs differ by county, and new wells must be
tested); about 5% of geocoded points may fall in a neighboring block; this measures recall only (it can't say how
many EPA "well" blocks have no wells).

Usage:
    python statewide_epa_gap.py PWQD_NC.parquet TIGER_BLOCKS_ZIP EPA_WELL_ESTIMATES_CSV OUT_JSON
"""
import argparse
import datetime
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pwqd import key_from_free_text  # noqa: E402

MIN_COUNT = 5
NC_BBOX = (-84.4, 33.7, -75.3, 36.7)  # lon_min, lat_min, lon_max, lat_max
LIMITS = {"arsenic_over_0.010": ("Arsenic__mg_L_", 0.010), "lead_over_0.015": ("Lead__mg_L_", 0.015),
          "nitrate_over_10": ("Nitrate__mg_L_", 10.0)}


def decimals(v):
    s = repr(float(v))
    return len(s.split(".")[-1]) if "." in s else 0


def parse_result(v):
    """'< 0.005' and '<1' are below the reporting limit -> 0.0; numbers -> float; anything else -> NaN."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip()
    if s.startswith("<"):
        return 0.0
    m = re.match(r"^[0-9]*\.?[0-9]+", s)
    return float(m.group(0)) if m else np.nan


def present(v):
    return str(v).strip().lower().startswith("present")


def share(mask, denom, key="in_epa_zero_blocks"):
    n = int(denom.sum()); k = int((mask & denom).sum())
    if n < MIN_COUNT:
        return {"n": None, key: None, "share": None, "note": f"fewer than {MIN_COUNT}"}
    return {"n": n, key: k if (k >= MIN_COUNT or k == 0) else None, "share": round(k / n, 4)}


def locations(t):
    """One row per tested well location, with flags carried over from all of its tests."""
    t = t.copy()
    t["lat"] = pd.to_numeric(t.LatitudeG, errors="coerce"); t["lon"] = pd.to_numeric(t.LongitudeG, errors="coerce")
    n_rows = len(t)
    t = t[t.lat.notna() & t.lon.notna()]
    n_coords = len(t)
    t = t[t.lat.map(decimals).ge(4) & t.lon.map(decimals).ge(4)]
    lo0, la0, lo1, la1 = NC_BBOX
    t = t[t.lon.between(lo0, lo1) & t.lat.between(la0, la1)]
    n_precise = len(t)
    t["key"] = [key_from_free_text(r.Address1, r.ZipCode) for r in t.itertuples()]
    t["pt4"] = t.lat.round(4).astype(str) + "," + t.lon.round(4).astype(str)
    # points shared by many different street addresses = centroids, not homes
    addr_per_pt = t.dropna(subset=["key"]).groupby("pt4").key.nunique()
    centroid_pts = set(addr_per_pt[addr_per_pt >= 5].index)
    t = t[~t.pt4.isin(centroid_pts)]
    n_after_centroid = len(t)
    t["loc"] = t.key.where(t.key.notna(), "pt:" + t.lat.round(5).astype(str) + "," + t.lon.round(5).astype(str))
    t["year"] = pd.to_numeric(t.Year, errors="coerce")
    t["new_well"] = t.WellType.astype(str).str.startswith("New")
    for name, (col, lim) in LIMITS.items():
        t[name] = t[col].map(parse_result) > lim
    t["ecoli_present"] = t.E_Coli.map(present) | t.E_Coli_Colisure.map(present)
    t["coliform_present"] = t.Total_Coliform.map(present) | t.TotalColiform_Colisure.map(present)
    flags = list(LIMITS) + ["ecoli_present", "coliform_present"]
    agg = {"lat": ("lat", "median"), "lon": ("lon", "median"), "county": ("County", "first"),
           "first_year": ("year", "min"), "last_year": ("year", "max"), "any_new_well_test": ("new_well", "max")}
    agg.update({f: (f, "max") for f in flags})
    loc = t.groupby("loc").agg(**agg).reset_index(drop=True)
    counts = {"rows_in_database": n_rows, "rows_with_coordinates": n_coords, "rows_precise_in_nc": n_precise,
              "centroid_points_dropped": len(centroid_pts), "rows_after_centroid_filter": n_after_centroid,
              "tested_well_locations": len(loc)}
    return loc, counts, flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pwqd"); ap.add_argument("tiger_zip"); ap.add_argument("epa_csv"); ap.add_argument("out_json")
    ap.add_argument("--sab-blocks", help="EPA SAB v3 block assignments CSV (GEOID20, PWSID, Area_Weight)")
    a = ap.parse_args()
    import geopandas as gpd

    t = pd.read_parquet(a.pwqd)
    loc, counts, flags = locations(t)

    blocks = gpd.read_file(f"zip://{a.tiger_zip}", columns=["GEOID20"])
    pts = gpd.GeoDataFrame(loc, geometry=gpd.points_from_xy(loc.lon, loc.lat), crs=4326).to_crs(blocks.crs)
    j = gpd.sjoin(pts, blocks[["GEOID20", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    epa = pd.read_csv(a.epa_csv, dtype={"GEOID_Block": str},
                      usecols=["GEOID_Block", "Est_Wells_2020", "Housing_Units", "Final_Class"])
    j = j.merge(epa, left_on="GEOID20", right_on="GEOID_Block", how="left")
    in_block = j.GEOID20.notna()
    has_epa = j.Est_Wells_2020.notna()
    counts["locations_in_a_2020_block"] = int(in_block.sum())
    counts["locations_with_epa_estimate"] = int(has_epa.sum())
    j = j[has_epa].copy()
    zero = j.Est_Wells_2020 < 0.5
    allw = pd.Series(True, index=j.index)

    # Robustness to geocoding error: distance from each tested well to the nearest block EPA credits with wells.
    well_blocks = blocks.merge(epa[epa.Est_Wells_2020 >= 0.5][["GEOID_Block"]], left_on="GEOID20",
                               right_on="GEOID_Block")[["geometry"]].to_crs(32119)
    pz = gpd.GeoDataFrame(j[zero][[]], geometry=gpd.points_from_xy(j[zero].lon, j[zero].lat), crs=4326).to_crs(32119)
    near = gpd.sjoin_nearest(pz, well_blocks, how="left", distance_col="d_m", max_distance=5000)
    d_m = near.groupby(level=0).d_m.min().reindex(pz.index).fillna(5000.0)
    far100 = pd.Series(False, index=j.index); far100.loc[d_m.index[d_m >= 100]] = True
    far250 = pd.Series(False, index=j.index); far250.loc[d_m.index[d_m >= 250]] = True

    sab_part = {}
    if a.sab_blocks:
        sab = pd.read_csv(a.sab_blocks, dtype={"GEOID20": str, "PWSID": str}, usecols=["GEOID20", "Area_Weight"])
        in_sab = j.GEOID20.map(sab.groupby("GEOID20").Area_Weight.sum()).fillna(0) >= 0.5
        sab_part = {"why_mapped_service_areas": {
            "what": "Share of tested wells whose 2020 block is at least half inside a mapped community water system "
                    "service area (EPA SAB v3 block assignments).",
            "wells_in_epa_zero_blocks": share(in_sab, zero, "inside_service_area"),
            "wells_in_blocks_epa_credits_with_wells": share(in_sab, ~zero, "inside_service_area"),
            "east_of_lon_minus_78": {"in_epa_zero_blocks": share(zero, j.lon > -78.0),
                                     "zero_block_wells_inside_service_areas": share(in_sab, zero & (j.lon > -78.0),
                                                                                    "inside_service_area")},
        }}
    out = {
        "generated": datetime.date.today().isoformat(),
        "what": ("NC DHHS state-lab-tested private wells (2009 on, all counties): share sitting in 2020 census blocks "
                 "where EPA's 2020 estimate assigns zero wells (Est_Wells_2020 < 0.5). Recall-type only; tested wells "
                 "are not a random sample of wells."),
        "counts": counts,
        "epa_context": {"nc_est_well_households_2020": int(round(epa.Est_Wells_2020.sum())),
                        "nc_blocks": int(len(epa)), "nc_blocks_epa_assigns_zero_wells": int((epa.Est_Wells_2020 < 0.5).sum())},
        "statewide": share(zero, allw),
        "epa_final_class_public": share(j.Final_Class.eq("Public"), allw),
        "robust_in_zero_block_and_100m_from_any_well_block": share(far100, allw),
        "robust_in_zero_block_and_250m_from_any_well_block": share(far250, allw),
        # a handful of rows carry pre-2009 dates (data entry); report the range holding 99.8% of located wells
        "located_test_years": [int(j.first_year.quantile(0.001)), int(j.last_year.quantile(0.999))],
        "by_period_last_test": {
            "2009_2013": share(zero, j.last_year.between(2009, 2013)),
            "2014_2018": share(zero, j.last_year.between(2014, 2018)),
        },
        "new_well_test_on_record": share(zero, j.any_new_well_test.astype(bool)),
        "existing_wells_only": share(zero, ~j.any_new_well_test.astype(bool)),
        "over_a_health_limit": {f: share(zero, j[f].astype(bool)) for f in flags},
        "any_health_limit_exceeded": share(zero, j[flags].any(axis=1)),
        **sab_part,
    }
    by_c = {}
    for c, g in j.groupby(j.county.astype(str).str.title()):
        by_c[c] = share(g.Est_Wells_2020 < 0.5, pd.Series(True, index=g.index))
    out["by_county"] = dict(sorted(by_c.items()))
    big = {c: v for c, v in by_c.items() if v["n"] and v["n"] >= 100}
    out["counties_with_100plus_locations"] = {
        "count": len(big),
        "median_share": round(float(np.median([v["share"] for v in big.values()])), 4) if big else None,
        "counties_with_share_at_least_0.25": sum(v["share"] >= 0.25 for v in big.values()),
    }
    Path(a.out_json).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("counts", "statewide", "robust_in_zero_block_and_100m_from_any_well_block",
                                          "robust_in_zero_block_and_250m_from_any_well_block", "by_period_last_test", "new_well_test_on_record",
                                          "any_health_limit_exceeded", "counties_with_100plus_locations")}, indent=1))


if __name__ == "__main__":
    main()

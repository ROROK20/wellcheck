"""Real "has a well" labels from the NC DHHS Private Well Water Quality Database: how many tested wells does each
method find? Writes AGGREGATE numbers only (no addresses, no house-level rows).

The database holds state-lab results for private-well samples sent in by county health departments (2009 on). Every
row is a private well that someone tested, so a matched home is a confirmed well. It is NOT a list of all wells, and
it has no "no well" rows, so only recall-type numbers (share of real wells a method flags) can be measured here.

Matching (address first, then coordinates):
  1. Street address: house number + street name + ZIP, matched to the county's residential address points.
  2. Otherwise the geocoded point (LatitudeG/LongitudeG), if it has at least 4 decimals, to the nearest residential
     address point within 150 ft.
Rows that match neither are reported as unmatched.

Usage:
    python check_pwqd.py PWQD.parquet COUNTY_DIR OUT_JSON [--county-name Gaston] [--recent-year 2015]
COUNTY_DIR holds homes.parquet, address.parquet (Gaston layout) and home_scores.parquet.
"""
import argparse
import datetime
import json
import re

import numpy as np
import pandas as pd

SUFFIX = {"ROAD": "RD", "STREET": "ST", "DRIVE": "DR", "AVENUE": "AVE", "LANE": "LN", "COURT": "CT", "CIRCLE": "CIR",
          "HIGHWAY": "HWY", "HWY.": "HWY", "PLACE": "PL", "TRAIL": "TRL", "BOULEVARD": "BLVD", "PARKWAY": "PKWY",
          "TERRACE": "TER", "EXTENSION": "EXT", "EXTN": "EXT", "COVE": "CV", "POINT": "PT", "RIDGE": "RDG"}
DIRS = {"NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W"}
MIN_COUNT = 5  # hide any count below this in the output


def norm_tokens(s):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())
    toks = [DIRS.get(t, SUFFIX.get(t, t)) for t in s.split()]
    return toks


def key_from_free_text(addr, zipc):
    toks = norm_tokens(addr)
    if not toks or not toks[0].isdigit():
        return None
    num = toks[0]
    rest = [t for t in toks[1:] if t not in DIRS.values() and t not in SUFFIX.values()]
    if not rest:
        return None
    z = re.sub(r"\D", "", str(zipc))[:5]
    return f"{num}|{rest[0]}|{z}"


def address_keys(addr_pts):
    stname = addr_pts.STNAME.fillna("").map(lambda s: (norm_tokens(s) or [""])[0])
    z = addr_pts.ZIP.astype(str).str.replace(r"\D", "", regex=True).str[:5]
    return addr_pts.HOUSENO.astype(str).str.replace(r"\.0$", "", regex=True) + "|" + stname + "|" + z


def share(mask, denom):
    n = int(denom.sum()); k = int((mask & denom).sum())
    if n < MIN_COUNT:
        return {"n": None, "flagged": None, "share": None, "note": f"fewer than {MIN_COUNT}"}
    return {"n": n, "flagged": k if k >= MIN_COUNT or k == 0 else None, "share": round(k / n, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pwqd"); ap.add_argument("county_dir"); ap.add_argument("out_json")
    ap.add_argument("--county-name", default="Gaston"); ap.add_argument("--recent-year", type=int, default=2015)
    a = ap.parse_args()
    C = a.county_dir

    t = pd.read_parquet(a.pwqd)
    t = t[t.County.str.upper() == a.county_name.upper()].copy()
    homes = pd.read_parquet(f"{C}/homes.parquet",
                            columns=["ADDRESS_ID", "x_ft", "y_ft", "in_service_area", "group", "unincorporated",
                                     "Est_Wells_2020", "GEOID20", "YEARBLT"])
    scores = pd.read_parquet(f"{C}/home_scores.parquet")
    homes["p_well"] = scores.p_well.values; homes["pred_well"] = scores.pred_well.values.astype(bool)
    addr = pd.read_parquet(f"{C}/address.parquet", columns=["ADDRESS_ID", "HOUSENO", "STNAME", "ZIP"])
    addr = addr[addr.ADDRESS_ID.isin(homes.ADDRESS_ID)]
    addr["key"] = address_keys(addr)
    key_to_id = addr.drop_duplicates("key", keep="first").set_index("key").ADDRESS_ID  # same number+street+ZIP = same building

    # 1) address match
    t["key"] = [key_from_free_text(r.Address1, r.ZipCode) for r in t.itertuples()]
    t["ADDRESS_ID"] = t.key.map(key_to_id)
    by_addr = t.ADDRESS_ID.notna()

    # 2) coordinate match for the rest
    import geopandas as gpd
    from scipy.spatial import cKDTree
    rest = t[~by_addr & t.LatitudeG.notna() & t.LongitudeG.notna()].copy()
    decimals_ok = rest.LatitudeG.map(lambda v: len(repr(float(v)).split(".")[-1]) >= 4)
    rest = rest[decimals_ok]
    if len(rest):
        pts = gpd.GeoSeries(gpd.points_from_xy(rest.LongitudeG, rest.LatitudeG), crs=4326).to_crs(2264)
        tree = cKDTree(np.c_[homes.x_ft.values, homes.y_ft.values])
        dist, idx = tree.query(np.c_[pts.x.values, pts.y.values])
        ok = dist <= 150
        t.loc[rest.index[ok], "ADDRESS_ID"] = homes.ADDRESS_ID.values[idx[ok]]
    by_coord = t.ADDRESS_ID.notna() & ~by_addr

    t["year"] = pd.to_numeric(t.Year, errors="coerce")
    matched = t[t.ADDRESS_ID.notna()]
    last = matched.sort_values("year").groupby("ADDRESS_ID").agg(year=("year", "max"), welltype=("WellType", "last"))
    h = homes.set_index("ADDRESS_ID")
    tested = pd.Series(False, index=h.index); tested.loc[last.index] = True
    recent = pd.Series(False, index=h.index); recent.loc[last.index[last.year >= a.recent_year]] = True
    built_recent = pd.to_numeric(h.YEARBLT, errors="coerce") >= 2005

    rule = h.group.eq("likely_well"); inside = h.in_service_area.astype(bool)
    epa_zero = h.Est_Wells_2020.fillna(0) < 0.5
    model = h.pred_well
    budget = int(rule.sum())
    top_budget = pd.Series(False, index=h.index)
    top_budget.loc[h.p_well.sort_values(ascending=False).index[:budget]] = True

    def block(denom):
        return {"tested_well_homes": int(denom.sum()),
                "rule_flags": share(rule, denom), "model_flags": share(model, denom),
                "model_top_same_count_as_rule": share(top_budget, denom),
                "epa_block_says_wells": share(~epa_zero, denom),
                "inside_epa_service_area": share(inside, denom),
                "in_blocks_epa_assigns_no_wells": share(epa_zero, denom),
                "inside_town_limits": share(~h.unincorporated.astype(bool), denom)}

    out = {"generated": datetime.date.today().isoformat(), "county": a.county_name,
           "what": "Homes with at least one NC DHHS state-lab private-well test (confirmed wells): share flagged by "
                   "each method. Recall-type numbers only; the database has no 'no well' rows.",
           "rows_in_database": int(len(t)), "rows_matched_by_address": int(by_addr.sum()),
           "rows_matched_by_coordinates": int(by_coord.sum()), "rows_unmatched": int(t.ADDRESS_ID.isna().sum()),
           "homes_scored": int(len(h)), "model_flags_total": int(model.sum()), "rule_flags_total": budget,
           "all_tested_homes": block(tested),
           f"tested_{a.recent_year}_or_later": block(recent),
           "tested_homes_built_2005_or_later": block(tested & built_recent),
           "min_count_shown": MIN_COUNT}

    # Arsenic, aggregated to the whole county and to urban/rural EPA block class only (no small areas).
    if "Arsenic__mg_L_" in t.columns:
        ars = pd.to_numeric(t.Arsenic__mg_L_.astype(str).str.replace("<", "", regex=False), errors="coerce")
        has = ars.notna()
        out["arsenic"] = {"tests_with_arsenic_result": int(has.sum()),
                          "share_above_0.010_mg_L": round(float((ars[has] > 0.010).mean()), 4) if has.sum() >= MIN_COUNT else None,
                          "note": "'<' values are treated as at the reporting limit (not above 0.010)."}
    with open(a.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

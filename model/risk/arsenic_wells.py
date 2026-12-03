"""Tested-well locations for the arsenic risk score: NC DHHS state-lab private-well results in Gaston County and within
5 km of its line, one location per well, with every arsenic result kept (year and value) so that any time window can
be summarized later without peeking at other years.

PRIVATE: the tables built here hold well locations and results. They are written only under data/ (git-ignored) and
never published. Only aggregate counts leave this module.

Reuses, without editing them:
  * result parsing, the geocode precision rule and NC bounding box from ../dhhs/statewide_epa_gap.py
  * street-address keys and Gaston address matching from ../dhhs/check_pwqd.py

How a test row becomes a well location (fixed before any risk result was computed):
  1. Keep rows with an arsenic result. Values starting with "<" are below the reporting limit and count as 0.
  2. A geocoded point (LatitudeG/LongitudeG, 2009-2018 tests only) is usable if it has at least 4 decimals, lies in
     NC, and is not shared by 5 or more different street addresses statewide (town/ZIP centroids), as in the
     statewide check.
  3. Gaston rows are matched to a county residential address point: street key (house number + street + ZIP) first,
     else a usable geocoded point within 150 ft of a home. A matched well sits at the home's address point and its
     well id is the home's ADDRESS_ID. This is how 2019+ tests (no coordinates) get a location.
  4. Other rows (unmatched Gaston rows, neighboring counties) use the usable geocoded point; well id = street key,
     else the point rounded to 5 decimals (about 1 m). Kept only if inside Gaston or within BUFFER_KM of its line.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dhhs"))
from check_pwqd import address_keys, key_from_free_text  # noqa: E402
from statewide_epa_gap import NC_BBOX, decimals, parse_result  # noqa: E402

ARSENIC_LIMIT = 0.010     # mg/L, federal MCL; "over the limit" means strictly above
BUFFER_KM = 5.0           # neighbors outside the county line kept for edge homes
MATCH_FT = 150.0          # geocoded point -> nearest home, as in check_pwqd.py
CENTROID_MIN_ADDRS = 5    # a point shared by this many street addresses is a centroid, not a home
FT_PER_M = 1 / 0.3048006096012192


def arsenic_value(v):
    """mg/L as float; '<' values -> 0.0 (below the reporting limit); unparseable -> NaN."""
    return parse_result(v)


def usable_points(t):
    """Boolean Series: row has a precise, in-NC geocoded point that is not a shared centroid (statewide rule)."""
    lat = pd.to_numeric(t.LatitudeG, errors="coerce"); lon = pd.to_numeric(t.LongitudeG, errors="coerce")
    ok = lat.notna() & lon.notna()
    ok &= lat.where(ok, 0).map(decimals).ge(4) & lon.where(ok, 0).map(decimals).ge(4)
    lo0, la0, lo1, la1 = NC_BBOX
    ok &= lon.between(lo0, lo1) & lat.between(la0, la1)
    key = pd.Series([key_from_free_text(a, z) for a, z in zip(t.Address1, t.ZipCode)], index=t.index)
    pt4 = lat.round(4).astype(str) + "," + lon.round(4).astype(str)
    per_pt = key[ok & key.notna()].groupby(pt4[ok & key.notna()]).nunique()
    centroids = set(per_pt[per_pt >= CENTROID_MIN_ADDRS].index)
    ok &= ~pt4.isin(centroids)
    return ok, key, len(centroids)


def build_wells(t, homes, addr, county_2264, buffer_km=BUFFER_KM, county_name="GASTON"):
    """Return (rows, wells, counts).

    rows : one row per arsenic result: well_id, year, ars (mg/L), new_well (bool)
    wells: one row per well: well_id, x_ft, y_ft (EPSG:2264), ADDRESS_ID (Gaston match or None), in_county (bool)
    t        : DHHS rows (any counties); homes: Gaston homes with ADDRESS_ID, x_ft, y_ft;
    addr     : Gaston address points (ADDRESS_ID, HOUSENO, STNAME, ZIP); county_2264: shapely polygon in EPSG:2264
    """
    import geopandas as gpd
    from scipy.spatial import cKDTree
    from shapely import prepared

    counts = {"rows_in_input": int(len(t))}
    usable, key, n_centroids = usable_points(t)   # centroid rule computed on every input row, as statewide
    t = t.assign(ars=t.Arsenic__mg_L_.map(arsenic_value), year=pd.to_numeric(t.Year, errors="coerce"),
                 key=key, usable=usable)
    t = t[t.ars.notna() & t.year.notna()].copy()
    counts["rows_with_arsenic_result"] = int(len(t))
    counts["centroid_points_dropped_statewide"] = n_centroids

    # project usable points once
    xy = np.full((len(t), 2), np.nan)
    u = t.usable.values
    if u.any():
        g = gpd.GeoSeries(gpd.points_from_xy(t.LongitudeG[u], t.LatitudeG[u]), crs=4326).to_crs(2264)
        xy[u, 0], xy[u, 1] = g.x.values, g.y.values
    t["px"], t["py"] = xy[:, 0], xy[:, 1]

    # Gaston rows -> homes (skipped when homes is None: point locations only, e.g. the statewide method check)
    t["ADDRESS_ID"] = pd.Series(None, index=t.index, dtype=object)   # county ADDRESS_IDs are strings
    if homes is None:
        is_cty = pd.Series(False, index=t.index)
        homes = pd.DataFrame({"ADDRESS_ID": pd.Series([], dtype=str), "x_ft": [], "y_ft": []})
    else:
        is_cty = t.County.astype(str).str.upper().eq(county_name)
        a = addr[addr.ADDRESS_ID.isin(homes.ADDRESS_ID)].copy()
        a["k"] = address_keys(a)
        key_to_id = a.drop_duplicates("k", keep="first").set_index("k").ADDRESS_ID
        hit = is_cty & t.key.isin(key_to_id.index)
        t.loc[hit, "ADDRESS_ID"] = t.key[hit].map(key_to_id).astype(str).values
    by_addr = t.ADDRESS_ID.notna()
    need = is_cty & ~by_addr & t.usable
    if need.any():
        tree = cKDTree(np.c_[homes.x_ft.values, homes.y_ft.values])
        d, i = tree.query(np.c_[t.px[need].values, t.py[need].values])
        ok = d <= MATCH_FT
        t.loc[t.index[need][ok], "ADDRESS_ID"] = homes.ADDRESS_ID.astype(str).values[i[ok]]
    matched = t.ADDRESS_ID.notna()
    counts["county_rows_with_arsenic"] = int(is_cty.sum())
    counts["county_rows_matched_by_address"] = int((is_cty & by_addr).sum())
    counts["county_rows_matched_by_point"] = int((is_cty & matched & ~by_addr).sum())

    # well ids and locations
    hx = homes.assign(ADDRESS_ID=homes.ADDRESS_ID.astype(str)).set_index("ADDRESS_ID")[["x_ft", "y_ft"]]
    pt_id = "pt:" + pd.to_numeric(t.LatitudeG, errors="coerce").round(5).astype(str) + "," + \
        pd.to_numeric(t.LongitudeG, errors="coerce").round(5).astype(str)
    t["well_id"] = np.where(matched, "home:" + t.ADDRESS_ID.astype(str),
                            np.where(t.key.notna(), "key:" + t.key.astype(str), pt_id))
    t["x_ft"] = np.where(matched, t.ADDRESS_ID.map(hx.x_ft).astype(float), t.px)
    t["y_ft"] = np.where(matched, t.ADDRESS_ID.map(hx.y_ft).astype(float), t.py)
    located = matched | t.usable
    counts["county_rows_not_located"] = int((is_cty & ~located).sum())
    t = t[located].copy()

    # region: county or within buffer of its line (county_2264 None: keep every location, in_county False)
    loc = t.groupby("well_id").agg(x_ft=("x_ft", "median"), y_ft=("y_ft", "median"),
                                   ADDRESS_ID=("ADDRESS_ID", "first"), county=("County", "first")).reset_index()
    if county_2264 is None:
        loc["in_region"] = True; loc["in_county"] = False
    else:
        from shapely.geometry import Point
        region = prepared.prep(county_2264.buffer(buffer_km * 1000 * FT_PER_M))
        cty = prepared.prep(county_2264)
        pts = [Point(x, y) for x, y in zip(loc.x_ft, loc.y_ft)]
        loc["in_region"] = [region.contains(p) for p in pts]
        loc["in_county"] = [cty.contains(p) for p in pts]
    loc.loc[loc.ADDRESS_ID.notna(), "in_county"] = True   # matched to a Gaston home
    loc.loc[loc.ADDRESS_ID.notna(), "in_region"] = True
    wells = loc[loc.in_region].drop(columns="in_region").reset_index(drop=True)
    t = t[t.well_id.isin(wells.well_id)]
    rows = pd.DataFrame({"well_id": t.well_id.values, "year": t.year.astype(int).values, "ars": t.ars.values,
                         "new_well": t.WellType.astype(str).str.startswith("New").values})
    counts["arsenic_results_in_region"] = int(len(rows))
    counts["wells_in_region"] = int(len(wells))
    counts["wells_in_county"] = int(wells.in_county.sum())
    counts["wells_outside_county_within_buffer"] = int((~wells.in_county).sum())
    return rows, wells, counts


def summarize(rows, wells, years):
    """Wells with at least one arsenic result in the inclusive year range: first year, max arsenic, ever over limit."""
    y0, y1 = years
    r = rows[(rows.year >= y0) & (rows.year <= y1)]
    s = r.groupby("well_id").agg(first_year=("year", "min"), last_year=("year", "max"), max_ars=("ars", "max"),
                                 n_tests=("ars", "size"), any_new_well_test=("new_well", "max"))
    s["over"] = s.max_ars > ARSENIC_LIMIT
    return wells.merge(s, left_on="well_id", right_index=True, how="inner").reset_index(drop=True)


def first_year_any(rows):
    return rows.groupby("well_id").year.min()

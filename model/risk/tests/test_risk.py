"""Behaviour tests for the arsenic risk step: result parsing, tested-well locations (address match, centroid filter,
one location per well, 5-km edge zone, time windows), the kernel score, the county buffer list, small-count
suppression, and that every public JSON holds aggregates only.

Run:  .venv/bin/python -m pytest -q public/model/risk/tests
"""
import json
import os
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

HERE = os.path.dirname(os.path.abspath(__file__))
RISK = os.path.dirname(HERE)
sys.path.insert(0, RISK)

import arsenic_risk as ar  # noqa: E402
import arsenic_wells as aw  # noqa: E402
import suppress_risk as sr  # noqa: E402

LAT, LON = 35.301234, -81.201234   # a point in Gaston


def xy(lat, lon):
    p = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(2264).iloc[0]
    return p.x, p.y


# ---------------------------------------------------------------- parsing
def test_arsenic_parsing_and_strict_limit():
    assert aw.arsenic_value("< 0.005") == 0.0 and aw.arsenic_value("<0.001") == 0.0
    assert aw.arsenic_value("0.012") == 0.012
    assert np.isnan(aw.arsenic_value(None)) and np.isnan(aw.arsenic_value("see note"))
    rows = pd.DataFrame({"well_id": ["a", "b", "c"], "year": [2010] * 3, "ars": [0.010, 0.0101, 0.0],
                         "new_well": [False] * 3})
    wells = pd.DataFrame({"well_id": ["a", "b", "c"], "x_ft": [0.0] * 3, "y_ft": [0.0] * 3})
    s = aw.summarize(rows, wells, (2009, 2013)).set_index("well_id")
    assert not s.over["a"] and s.over["b"] and not s.over["c"]     # exactly 0.010 is not over the limit


# ---------------------------------------------------------------- well table
def _row(addr, lat, lon, year, ars, county="GASTON", zipc="28012"):
    return {"Address1": addr, "ZipCode": zipc, "County": county, "LatitudeG": lat, "LongitudeG": lon,
            "Year": str(year), "Arsenic__mg_L_": ars, "WellType": "Existing Well"}


def _fixture():
    hx, hy = xy(LAT, LON)
    homes = pd.DataFrame({"ADDRESS_ID": ["100", "200"], "x_ft": [hx, hx + 3000], "y_ft": [hy, hy]})
    addr = pd.DataFrame({"ADDRESS_ID": ["100", "200"], "HOUSENO": ["12", "40"], "STNAME": ["OAK", "PINE"],
                         "ZIP": ["28012", "28012"]})
    county = box(hx - 10000, hy - 10000, hx + 10000, hy + 10000)
    rows = [
        _row("12 Oak Rd", LAT, LON, 2011, "0.012"),            # matched by address
        _row("12 OAK ROAD", None, None, 2016, "< 0.005"),      # same home later, no point: still matched
        _row("999 Nowhere Ln", 35.0, -80.0, 2012, "0.002"),    # point far outside the 5-km zone: dropped
    ]
    # a neighbor-county well about 2 km outside the box: kept as an edge neighbor
    nx, ny = hx + 10000 + 2000 / 0.3048, hy
    p = gpd.GeoSeries([Point(nx, ny)], crs=2264).to_crs(4326).iloc[0]
    rows.append(_row("5 Elm St", round(p.y, 6), round(p.x, 6), 2012, "0.020", county="LINCOLN", zipc="28092"))
    # six addresses on one point = a centroid: not usable
    rows += [_row(f"{i} Main St", 35.251234, -81.151234, 2012, "< 0.005", county="LINCOLN") for i in range(1, 7)]
    # coarse point (2 decimals): not usable
    rows.append(_row("7 Ash St", 35.31, -81.21, 2012, "< 0.005", county="LINCOLN"))
    return pd.DataFrame(rows), homes, addr, county


def test_build_wells_matching_edge_zone_and_filters():
    t, homes, addr, county = _fixture()
    rows, wells, counts = aw.build_wells(t, homes, addr, county)
    w = wells.set_index("well_id")
    assert "home:100" in w.index and w.loc["home:100", "in_county"]
    assert w.loc["home:100", "x_ft"] == pytest.approx(homes.x_ft[0])        # placed at the home's address point
    assert (rows.well_id == "home:100").sum() == 2                          # 2011 and 2016 tests, one well
    assert counts["centroid_points_dropped_statewide"] == 1
    edge = w[~w.in_county]
    assert len(edge) == 1                                                  # Lincoln neighbor kept; far, centroid, coarse dropped
    assert not any("MAIN" in i or "ASH" in i or "NOWHERE" in i for i in w.index)


def test_time_windows_do_not_peek():
    t, homes, addr, county = _fixture()
    rows, wells, _ = aw.build_wells(t, homes, addr, county)
    tr = aw.summarize(rows, wells, (2009, 2013)).set_index("well_id")
    ho = aw.summarize(rows, wells, (2014, 2018)).set_index("well_id")
    assert tr.over["home:100"] and not ho.over["home:100"]                  # 2011 high, 2016 low
    assert aw.first_year_any(rows)["home:100"] == 2011                      # so it is NOT a new held-out well


# ---------------------------------------------------------------- score
def test_kernel_risk_shrinks_to_county_rate_and_follows_neighbors():
    t_xy = np.array([[0.0, 0.0], [100.0, 0.0], [50000.0, 0.0]])
    t_y = np.array([1.0, 1.0, 0.0])
    q = np.array([[0.0, 0.0], [1e7, 1e7]])
    r, sw = ar.kernel_risk(t_xy, t_y, q, h=1000, m=1, p0=0.1)
    assert r[1] == pytest.approx(0.1) and sw[1] == 0                       # no neighbors: county rate
    w2 = np.exp(-0.5 * 0.1 ** 2)
    assert r[0] == pytest.approx((1 + w2 + 0.1) / (1 + w2 + 1))            # own well at distance 0 counts fully
    near, _ = ar.kernel_risk(t_xy, t_y, np.array([[500.0, 0.0], [5000.0, 0.0]]), h=1000, m=1, p0=0.1)
    assert near[0] > near[1]


def test_cv_out_of_fold_never_uses_own_label():
    # one isolated positive far from everything: its out-of-fold risk must be the fold's county rate
    rng = np.random.default_rng(0)
    xy_ = np.r_[rng.uniform(0, 5000, (60, 2)), [[1e6, 1e6]]]
    y = np.r_[np.zeros(60), 1.0]
    _, best, oof, F = ar.cv_kernel(xy_, y, [1000], [3], folds=5, repeats=1, seed=1)
    f = F[0]
    assert oof[0][-1] == pytest.approx(y[f != f[-1]].mean())


def test_top_n_is_reproducible_on_ties():
    s = np.array([0.5, 0.5, 0.9, 0.1]); ids = np.array(["b", "a", "c", "d"])
    m = ar.top_n(s, 2, ids)
    assert list(m) == [False, True, True, False]


def test_buffer_list_uses_parcels_that_touch_the_buffer():
    seeds = np.array([[0.0, 0.0]])
    parcels = gpd.GeoDataFrame({"AKPAR": ["P1", "P2"]},
                               geometry=[box(900, -50, 1500, 50), box(3000, -50, 3100, 50)], crs=2264)
    homes = pd.DataFrame({"AKPAR": ["P1", "P2", "NONE", "NONE"],
                          "x_ft": [1400.0, 3050.0, 800.0, 1200.0], "y_ft": [0.0, 0.0, 0.0, 0.0]})
    m = ar.buffer_list(seeds, 1000, homes, parcels)
    # home 0 is 1,400 ft away but its parcel touches the buffer; home 2 has no parcel and sits inside
    assert list(m) == [True, False, True, False]


# ---------------------------------------------------------------- suppression
def test_suppression_hides_small_counts_and_complements():
    out = sr.suppress({"a": sr.frac(3, 40), "b": sr.frac(37, 40), "c": sr.frac(0, 9), "d": sr.frac(2, 3),
                       "e": 4, "f": 12, "h_ft": 3})
    assert out["a"]["k"] == "hidden" and out["a"]["share"] is None
    assert out["b"]["k"] == "hidden"                                        # 40 - 37 = 3 would be revealed
    assert out["c"]["k"] == 0 and out["c"]["share"] == 0.0
    assert out["d"]["n"] == "<5"
    assert out["e"] == "<5" and out["f"] == 12 and out["h_ft"] == 3          # settings are not counts
    assert not sr.leaks(out)


def test_linked_shares_hide_together():
    # the same 6 over-limit wells reached, out of 9 positives (complement 3: hidden) and out of 15 reached tested wells
    raw = {"x": sr.frac(6, 9, link="over|L"), "y": sr.frac(6, 15, link="over|L"), "z": sr.frac(6, 15)}
    out = sr.suppress(raw)
    assert out["x"]["k"] == "hidden" and out["y"]["k"] == "hidden" and out["z"]["k"] == 6
    assert sr.leaks(raw) and not sr.leaks(out)
    # zero reached out of a hidden total of 1-4 must not hide the zero elsewhere
    out = sr.suppress({"x": sr.frac(0, 9, link="L2"), "y": sr.frac(0, 3, link="L2")})
    assert out["x"]["k"] == 0 and out["y"]["n"] == "<5"


def test_difference_hidden_when_either_side_is():
    a, b = sr.frac(6, 9), sr.frac(0, 9)                                    # 9 - 6 = 3 -> a is hidden
    assert "hidden" in sr.suppress({"x": sr.diff(a, b, ci95=[0, 5])})["x"]
    a, b = sr.frac(12, 40), sr.frac(5, 40)
    assert sr.suppress({"x": sr.diff(a, b, ci95=[1, 9])})["x"]["diff"] == 7
    assert sr.leaks({"x": sr.diff(sr.frac(3, 40), b)})                       # unsuppressed small side is a leak


# ---------------------------------------------------------------- public outputs
PUBLIC = ["results_risk.json", "statewide_method_check.json"]
BANNED = ["ADDRESS_ID", "Address1", "LatitudeG", "LongitudeG", "x_ft", "y_ft", "well_id", "home:", "key:", "pt:",
          "lat", "lon", "PID", "AKPAR", "OWNER", "NAME1"]


@pytest.mark.parametrize("name", PUBLIC)
def test_public_json_is_aggregate_only(name):
    p = os.path.join(RISK, name)
    if not os.path.exists(p):
        pytest.skip(f"{name} not built yet")
    text = open(p).read()
    d = json.loads(text)
    for word in BANNED:
        assert not re.search(rf'"{re.escape(word)}"|{re.escape(word)}\d', text), (name, word)
    assert not sr.leaks(d), sr.leaks(d)
    # no coordinates: no floats that look like lat/lon or state-plane feet
    floats = [float(x) for x in re.findall(r"-?\d+\.\d+", text)]
    assert not any(33 < abs(v) < 37 and len(str(v).split(".")[1]) >= 4 for v in floats if abs(v) < 90)
    assert not any(abs(v) > 100000 for v in floats)


def test_blockgroup_summary_only_groups_with_5_tested_wells():
    p = os.path.join(RISK, "..", "..", "..", "data", "gaston", "risk", "blockgroup_risk.json")  # private copy
    if not os.path.exists(p):
        pytest.skip("not built")
    d = json.load(open(p))
    for g in d["block_groups"]:
        assert set(g) == {"block_group", "tested_wells_2009_2018", "likely_well_homes", "mean_risk_likely_well_homes"}
        assert isinstance(g["tested_wells_2009_2018"], int) and g["tested_wells_2009_2018"] >= 5
        assert len(g["block_group"]) == 12


def test_no_house_level_files_in_public_folder():
    for root, _, files in os.walk(RISK):
        for f in files:
            assert not f.endswith((".parquet", ".csv", ".geojson")), os.path.join(root, f)

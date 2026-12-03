"""Behaviour tests for the Wake real-label test: home-type mapping, vacant rule, well-record rules, home-to-well ties
(on a tiny synthetic map), the permit-record start-year rule, small-count suppression, the id-paging guard of the
downloader, and that the published JSON files hold aggregates only.

Run:  cd public/model/wake && ../../../.venv/bin/python -m pytest -q tests
"""
import json
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

HERE = os.path.dirname(os.path.abspath(__file__))
WAKE = os.path.dirname(HERE)
sys.path.insert(0, WAKE)
sys.path.insert(0, os.path.dirname(WAKE))

import build_homes_wake  # noqa: E402
import fetch_layer_wake  # noqa: E402
import labels_wake  # noqa: E402
from suppress_wake import leaks, suppress  # noqa: E402

CRS = 2264


def test_home_types_follow_gaston_codes():
    ft = ["Residential Structure"] * 9 + ["Multi-family structure", "Parcel"]
    sub = [None, None, None, None, None, "APT", None, None, None, None, None]
    use = ["SINGLFAM", "SINGLFAM", "MOBILE", "MOBILE", "TWOFAM", "SINGLFAM", "GRDN APT", "MOBILE", "SINGLFAM",
           "FOURFAM", "SINGLFAM"]
    design = ["Conventional", "MODULAR", "MANUF SNGL", "MANUF MULTI", "Duplex", "Conventional", "Conventional",
              "MANUF SNGL", "Townhouse", "Conventional", "Ranch"]
    land = ["Residential Less Than 10 Acres"] * 7 + ["Mobile Home Park"] + ["Residential Less Than 10 Acres"] * 3
    got = list(build_homes_wake.home_types(ft, sub, use, design, land))
    assert got == ["SFR", "MOD", "SW", "DW", "MFR", "MFR", "APT", "MHP", "SFR", "APT", "SFR"]


def test_vacant_rule():
    v = build_homes_wake.is_vacant(["Vacant", "Residential Less Than 10 Acres", "Residential Less Than 10 Acres"],
                                   [1990, None, 2001], [100.0, 0.0, 0.0])
    assert list(v) == [True, True, False]


def _rec(status, depth=200.0):
    return {"STATUS": status, "WELL_DEPTH": depth}


def test_well_record_classes():
    w = pd.DataFrame([_rec("ACTIVE"), _rec(" "), _rec(None), _rec("INACTIVE"), _rec("ABANDONED"), _rec(" ACTIVE"),
                      _rec("ACTIVE", 0.0), _rec("ODD")])
    assert list(labels_wake.well_class(w)) == ["qualifying", "qualifying", "qualifying", "uncertain", "abandoned",
                                               "qualifying", "qualifying", "other"]
    act = labels_wake.well_class(w, qualify={"ACTIVE"}, uncertain={"INACTIVE", ""})
    assert list(act)[:4] == ["qualifying", "uncertain", "uncertain", "uncertain"]
    dr = labels_wake.well_class(w, drilled_only=True)
    assert dr[6] == "uncertain" and dr[0] == "qualifying"


def test_pool_records_drops_duplicates_from_the_snapshot():
    full = gpd.GeoDataFrame({"PIN_NUM": ["A", "B"], "PERMITNUM": ["D001", "GW-1-2020"], "STATUS": ["ACTIVE", "ACTIVE"],
                             "WELL_DEPTH": [1.0, 2.0], "SOURCE": ["GPS", "GPS"]},
                            geometry=[Point(0, 0), Point(1, 1)], crs=CRS)
    # same permit under an older PIN (dropped); a new permit (kept); blank permits: on a PIN wells_full already has
    # (dropped), 20 ft from a wells_full point (dropped), far from everything on a new PIN (kept)
    snap = gpd.GeoDataFrame({"PIN_NUM": ["OLD", "C", "A", "Y", "Z"],
                             "PERMITNUM": [" d0001", "D002", " ", None, ""], "STATUS": [" "] * 5,
                             "WELL_DEPTH": [1.0, 3.0, 0.0, 0.0, 0.0], "SOURCE": ["ESTIMATED"] * 5},
                            geometry=[Point(0, 0), Point(2000, 2000), Point(500, 0), Point(20, 0), Point(900, 900)],
                            crs=CRS)
    w = labels_wake.pool_records(full, snap)
    assert sorted(w.PIN_NUM) == ["A", "B", "C", "Z"] and (w.layer == "wellseptic").sum() == 2
    assert list(labels_wake.norm_permit(pd.Series(["D049511", " d49511", "D-49511", " ", None]))) == [
        "D-49511", "D-49511", "D-49511", "", ""]


def synthetic():
    """Seven 100 ft x 100 ft lots in a row (P0..P6) plus one lot (P7) far away, one home per lot."""
    xs = [0, 100, 200, 300, 400, 500, 600, 5000]
    pids = [f"P{i}" for i in range(8)]
    parcels = gpd.GeoDataFrame({"PIN_NUM": pids}, geometry=[box(x, 0, x + 100, 100) for x in xs], crs=CRS)
    homes = gpd.GeoDataFrame({
        "PIN": pids, "DUSE": ["SFR"] * 7 + ["APT"], "DESIGN_STYLE_DECODE": ["Conventional"] * 8,
        "LAND_CLASS_DECODE": ["Residential Less Than 10 Acres"] * 8, "TYPE_USE_DECODE": ["SINGLFAM"] * 8,
        "vacant": [False] * 8, "YEARBLT": [1995] * 8}, geometry=[Point(x + 50, 50) for x in xs], crs=CRS)
    wells = gpd.GeoDataFrame({
        "PIN_NUM": ["P1", "OLD9", "P5", "GONE", "P6"],
        "PERMITNUM": ["D1", "D2", "D3", "D4", "D5"],
        "STATUS": [" ", "ACTIVE", "INACTIVE", "ACTIVE", "ABANDONED"],
        "WELL_DEPTH": [300.0, 0.0, 250.0, 200.0, 100.0], "SOURCE": ["ESTIMATED"] * 5, "layer": ["full"] * 5},
        # 0: tied to P1 by PIN; 1: stale PIN but its point sits in P3; 2: inactive on P5; 3: orphan on the road 60 ft
        # north of the P4/P5 line; 4: abandoned only, on P6
        geometry=[Point(150, 50), Point(350, 50), Point(550, 50), Point(450, 160), Point(650, 50)], crs=CRS)
    return homes, parcels, wells


def test_ties_neighbours_orphans_and_abandoned():
    homes, parcels, wells = synthetic()
    lab, stats = labels_wake.build(homes, parcels, wells)
    # P0 neighbour stays negative; P1 tied by PIN; P2 negative; P3 tied by point; P4 near the orphan (ambiguous);
    # P5 inactive record (ambiguous); P6 abandoned only (ambiguous); P7 apartment (excluded)
    assert list(lab.label) == ["public", "well", "public", "well", "ambiguous", "ambiguous", "ambiguous", "excluded"]
    assert stats["orphan_records"]["qualifying"] == 1
    lab_ab, _ = labels_wake.build(homes, parcels, wells, abandoned_public=True)
    assert lab_ab.label.iloc[6] == "public"
    lab_near, _ = labels_wake.build(homes, parcels, wells, near_positive=True)
    assert lab_near.label.iloc[4] == "well"
    lab_dr, _ = labels_wake.build(homes, parcels, wells, drilled_only=True)
    assert lab_dr.label.iloc[3] == "ambiguous"          # depth 0: not counted as a drilled well
    lab_all, _ = labels_wake.build(homes, parcels, wells, rules="alltypes")
    assert lab_all.label.iloc[7] == "public"


def test_exclusions_match_gaston_and_mecklenburg():
    homes, _, _ = synthetic()
    h = homes.copy()
    h.loc[0, "DESIGN_STYLE_DECODE"] = "Townhouse"
    h.loc[1, "LAND_CLASS_DECODE"] = "Condo Complex"
    h.loc[2, "vacant"] = True
    h.loc[3, "YEARBLT"] = 2024
    h.loc[4:6, "PIN"] = "SHARED"            # three homes on one parcel
    assert list(labels_wake.excluded_homes(h)) == [True] * 8
    h2 = homes.copy()
    h2.loc[5:6, "PIN"] = "PAIR"             # two homes on one parcel are allowed
    assert list(labels_wake.excluded_homes(h2)) == [False] * 7 + [True]


def test_permit_start_year_rule():
    g = pd.DataFrame({"size": [10] * 6, "mean": [0.2, 0.6, 0.4, 0.55, 0.7, 0.9]}, index=[2018, 2019, 2020, 2021, 2022,
                                                                                       2023])
    assert labels_wake.permit_start_year(g) == 2021
    assert labels_wake.permit_start_year(g.assign(mean=0.1)) is None


def test_suppression():
    d = {"provenance": {"model_params": {"subsample_freq": 1}}, "homes": 3, "big": 12, "flag": True,
         "table": {"model": {"n": 100, "n_well": 3, "f1": 0.5}, "rule": {"n": 100, "n_well": 40, "tp": 2, "f1": 0.1}},
         "runs": [{"repeat": 2, "n": 50, "n_well": 10}]}
    s = suppress(d)
    assert s["homes"] == "<5" and s["big"] == 12 and s["flag"] is True
    assert s["provenance"]["model_params"]["subsample_freq"] == 1
    assert "suppressed" in s["table"]["model"] and s["table"]["rule"]["tp"] == "<5"
    assert s["runs"][0]["repeat"] == 2
    assert leaks(s) == []


class _Resp:
    def __init__(self, d):
        self.d = d

    def json(self):
        return self.d


def test_id_listing_pages_past_the_hosted_cap(monkeypatch):
    allids = list(range(1, 120001))

    def fake_post(url, data, tries=6):
        if data.get("returnCountOnly"):
            return _Resp({"count": len(allids)})
        if "outStatistics" in data:
            return _Resp({"features": [{"attributes": {"min": 1, "max": 120000}}]})
        w = data["where"]
        if "OBJECTID >=" in w:
            lo = int(w.split("OBJECTID >= ")[1].split(" ")[0]); hi = int(w.split("OBJECTID < ")[1])
            return _Resp({"objectIds": [i for i in allids if lo <= i < hi]})
        return _Resp({"objectIds": allids[:100000]})   # the hosted-layer cap
    monkeypatch.setattr(fetch_layer_wake, "post", fake_post)
    assert len(fetch_layer_wake.list_ids("u", "1=1", "OBJECTID")) == 120000


FORBIDDEN_KEYS = {"PIN", "PIN_NUM", "AKPAR", "CSAID", "PERMITNUM", "x_ft", "y_ft", "geometry", "row", "address",
                  "lat", "lon", "OBJECTID"}


def _walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            assert k not in FORBIDDEN_KEYS, f"house-level key {k} at {path}"
            _walk(v, f"{path}/{k}")
    elif isinstance(o, list):
        assert len(o) <= 40, f"long list at {path}: published JSON must hold aggregates only"
        for i, v in enumerate(o):
            _walk(v, f"{path}[{i}]")


@pytest.mark.parametrize("name", ["results_wake.json", "epa_gap_wake.json", "learning_curve_wake.json"])
def test_published_json_is_aggregate_only_and_suppressed(name):
    p = os.path.join(WAKE, name)
    if not os.path.exists(p):
        pytest.skip(f"{name} not built yet")
    res = json.load(open(p))
    _walk(res)
    assert leaks(res) == [], f"{name}: counts of 1-4 left at {leaks(res)[:5]}"


def test_results_cover_identical_homes():
    p = os.path.join(WAKE, "results_wake.json")
    if not os.path.exists(p):
        pytest.skip("results_wake.json not built yet")
    res = json.load(open(p))
    n = res["labeled_homes"]["total"]
    for fs in ("full16", "no_bldg", "no_hydrant"):
        assert res["transfer_from_mecklenburg"][fs]["pooled"]["model"]["n"] == n
    assert res["local"]["bg5"]["pooled"]["model"]["n"] == n
    pooled = res["local"]["bg5"]["pooled"]
    assert pooled["epa_block_050"]["n"] == pooled["model"]["n"] == pooled["rule_wellcheck"]["n"]


def test_permit_start_fallback_change_point():
    years = list(range(1985, 2011))
    share = [0.05] * 12 + [0.3] * 14            # records begin in 1997
    g = pd.DataFrame({"size": [100] * len(years), "mean": share}, index=years)
    assert labels_wake.permit_start_year(g) is None
    assert labels_wake.choose_start_year(g) == (1997, "fallback_change_point")


def test_learning_curve_sample_has_enough_block_groups():
    import learning_curve_wake
    y = np.array([1] * 60 + [0] * 40 + [1, 0, 0, 0])
    bg = np.array(["A"] * 100 + ["B", "C", "D", "E"])
    rows = learning_curve_wake.sample_blockgroups(np.arange(len(y)), y, bg, 50, np.random.default_rng(0))
    assert len(set(bg[rows])) >= 3 and y[rows].sum() >= 50

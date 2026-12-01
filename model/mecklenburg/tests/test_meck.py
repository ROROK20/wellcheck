"""Behaviour tests for the Mecklenburg real-label test: home-type mapping, well-record rules, home-to-well ties
(on a tiny synthetic map), the equal-budget comparison, and that results_meck.json holds aggregates only.

Run:  cd public/model/mecklenburg && ../../../.venv/bin/python -m pytest -q tests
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
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import build_homes_meck  # noqa: E402
import evaluate_meck  # noqa: E402
import labels_meck  # noqa: E402

CRS = 2264


def test_home_types_follow_gaston_codes():
    use = ["01", "01", "09", "04", "62", "60", "63", "02", "02", "02", "02", "119"]
    bldg = ["01", "08", "09", "04", "62", None, None, "03", "02", None, "02", "01"]
    lu = ["R100", "R100", "R309", "R300", "R100", "R100", "R100", "R200", "R200", "R100", "R210", "R100"]
    got = list(build_homes_meck.home_types(use, bldg, lu))
    assert got == ["SFR", "MOD", "SFR", "SFR", "MFR", "MFR", "APT", "SW", "DW", "SW", "MHP", "SFR"]


def test_improvement_value_is_buildings_plus_yard_items():
    c = pd.DataFrame({"totalbldgval": [100.0, np.nan], "totalyardval": [5.0, 7.0]})
    assert list(build_homes_meck.improvement_value(c)) == [105.0, 7.0]


def _wells(rows):
    return pd.DataFrame(rows, columns=["Well_Use", "Well_Type", "Well_Status", "application_type"])


def test_well_record_classes():
    w = _wells([["Drinking Water", "PRV", "Active", "Registration"],       # qualifying
                ["Drinking Water", "PRV", "Unknown", "New"],               # qualifying
                ["Drinking Water", "PRV", "Unknown", "Abandoned"],         # abandonment record: other
                ["Drinking Water", "PRV", "Permanent Abandoned", "New"],   # other
                ["Drinking Water", "PRV", "Inactive", "Registration"],     # uncertain
                ["Drinking Water", "PUB", "Active", "New"],                # public-supply well: uncertain
                ["Irrigation", "PRV", "Active", "New"],                    # not drinking water: other
                ["Drinking Water", "PRV", "Application Denied", "New"]])   # never drilled: other
    assert list(labels_meck.well_class(w)) == ["qualifying", "qualifying", "other", "other", "uncertain",
                                               "uncertain", "other", "other"]
    assert list(labels_meck.well_class(w, statuses={"Active"}))[:2] == ["qualifying", "uncertain"]


def synthetic():
    """Six 100 ft x 100 ft lots in a row (P0..P5) plus one lot (P6) far away, one home per lot."""
    xs = [0, 100, 200, 300, 400, 500, 5000]
    pids = [f"P{i}" for i in range(7)]
    parcels = gpd.GeoDataFrame({"pid": pids}, geometry=[box(x, 0, x + 100, 100) for x in xs], crs=CRS)
    homes = gpd.GeoDataFrame({
        "AKPAR": pids, "num_parent_parcel": pids, "DUSE": ["SFR"] * 6 + ["APT"], "use_desc": ["SINGLE FAMILY"] * 7,
        "landuse_description": ["SINGLE FAMILY RESIDENTIAL"] * 7, "vacorimprov": ["IMP"] * 7,
        "YEARBLT": [1995] * 7}, geometry=[Point(x + 50, 50) for x in xs], crs=CRS)
    wells = gpd.GeoDataFrame({
        "Well_Use": ["Drinking Water"] * 4, "Well_Type": ["PRV"] * 4,
        "Well_Status": ["Active", "Active", "Inactive", "Active"],
        "application_type": ["Registration", "New", "Registration", "New"],
        # well 0 tied to P1 by id (point on P1); well 1 has a stale id but its point sits in P3;
        # well 2 (inactive) tied to P5; well 3 is an orphan on the road 40 ft north of the P4/P5 lot line
        "WELL_PARCEL": ["P1", "OLD9", "P5", "GONE"]},
        geometry=[Point(150, 50), Point(350, 50), Point(550, 50), Point(450, 160)], crs=CRS)
    return homes, parcels, wells


def test_ties_neighbours_and_orphans():
    homes, parcels, wells = synthetic()
    lab, stats = labels_meck.build(homes, parcels, wells)
    # P0 neighbour of a tied well stays negative; P1 tied by id; P2 negative; P3 tied by point; P4 near the orphan
    # (ambiguous); P5 has only an inactive well, and is also near the orphan (ambiguous); P6 is an apartment.
    assert list(lab.label) == ["public", "well", "public", "well", "ambiguous", "ambiguous", "excluded"]
    assert stats["orphan_wells"] == {"qualifying": 1, "uncertain": 0}
    lab2, _ = labels_meck.build(homes, parcels, wells, near_positive=True)
    assert list(lab2.label)[:6] == ["public", "well", "public", "well", "well", "ambiguous"]
    lab3, _ = labels_meck.build(homes, parcels, wells, rules="alltypes")
    assert lab3.label.iloc[6] == "public"


def test_exclusions_match_gaston():
    homes, _, _ = synthetic()
    h = homes.copy()
    h.loc[0, "use_desc"] = "TOWNHOUSE"
    h.loc[1, "vacorimprov"] = "VAC"
    h.loc[2, "YEARBLT"] = 2024
    h.loc[3:5, "AKPAR"] = "SHARED"          # three homes on one parcel
    ex = labels_meck.excluded_homes(h)
    assert list(ex) == [True, True, True, True, True, True, True]
    h2 = homes.copy()
    h2.loc[4:5, "AKPAR"] = "PAIR"           # two homes on one parcel are allowed, as in Gaston
    assert list(labels_meck.excluded_homes(h2)) == [False] * 6 + [True]


def test_recall_at_equal_budget():
    d = pd.DataFrame({"y": [1, 1, 0, 0, 1, 0], "model_score": [0.9, 0.8, 0.7, 0.1, 0.05, 0.0],
                      "rule_wellcheck_pred": [True, False, False, False, True, True]})
    r = evaluate_meck.recall_at_budget(d, "rule_wellcheck")
    assert r["homes_flagged"] == 3
    assert r["model_recall"] == round(2 / 3, 4) and r["rule_wellcheck_recall"] == round(2 / 3, 4)
    assert r["model_precision"] == round(2 / 3, 4)


FORBIDDEN_KEYS = {"ADDRESS_ID", "AKPAR", "PID", "pid", "x_ft", "y_ft", "geometry", "row", "address", "WELL_PARCEL",
                  "num_parent_parcel", "lat", "lon"}


def _walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            assert k not in FORBIDDEN_KEYS, f"house-level key {k} at {path}"
            _walk(v, f"{path}/{k}")
    elif isinstance(o, list):
        assert len(o) <= 20, f"long list at {path}: results_meck.json must hold aggregates only"
        for i, v in enumerate(o):
            _walk(v, f"{path}[{i}]")


def test_results_json_is_aggregate_only():
    p = os.path.join(os.path.dirname(HERE), "results_meck.json")
    if not os.path.exists(p):
        pytest.skip("results_meck.json not built yet")
    res = json.load(open(p))
    _walk(res)
    for design in ("full16", "no_bldg"):
        n = res["transfer"][design]["pooled"]["model"]["n"]
        assert n == res["labeled_homes"]["total"]

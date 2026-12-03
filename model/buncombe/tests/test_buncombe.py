"""Behaviour tests for the Buncombe real-label test: well-record classes, geocode cutoff, parcel-number handling,
home-to-record ties (on a tiny synthetic map), home-type mapping, exclusions, small-count suppression, and that the
published JSON files hold aggregates only.

Run:  cd public/model/buncombe && ../../../.venv/bin/python -m pytest -q tests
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

import build_homes_buncombe as bh  # noqa: E402
import evaluate_buncombe  # noqa: E402
import labels_buncombe as lb  # noqa: E402

CRS = 2264
PUB = os.path.dirname(HERE)


def test_well_record_classes():
    w = pd.DataFrame({"USER_well_type": ["Individual Well", "Shared Well", "Municipal", "Community Well", "SPRING",
                                        "Spring", "", None, "Livestock Well", "Something New"]})
    assert list(lb.well_class(w)) == ["qualifying", "qualifying", "nonprivate", "nonprivate", "uncertain",
                                      "uncertain", "uncertain", "uncertain", "other", "uncertain"]
    broad = lb.well_class(w, qualify=lb.QUALIFY_TYPES | {"spring", ""}, uncertain=set())
    assert list(broad)[:8] == ["qualifying", "qualifying", "nonprivate", "nonprivate", "qualifying", "qualifying",
                               "qualifying", "qualifying"]


def test_pin_and_geocode_cutoff():
    assert list(lb.norm_pin(["964951125300000", "9649511253", " 964951125300000 ", "", None])) == \
        ["964951125300000", "964951125300000", "964951125300000", "", ""]
    w = gpd.GeoDataFrame({"Status": ["M", "M", "U", "M"], "Score": [100.0, 85.0, 0.0, 98.13]},
                         geometry=[Point(0, 0), Point(1, 1), None, Point(2, 2)], crs=CRS)
    assert list(lb.usable_point(w)) == [True, False, False, True]


def synthetic():
    """Seven 100 ft x 100 ft lots in a row (P0..P6), one home each, plus P7 (an apartment) far away."""
    xs = [0, 100, 200, 300, 400, 500, 600, 5000]
    pins = [f"{i:015d}" for i in range(8)]
    parcels = gpd.GeoDataFrame({"pinnum": pins}, geometry=[box(x, 0, x + 100, 100) for x in xs], crs=CRS)
    homes = gpd.GeoDataFrame({
        "AKPAR": pins, "DUSE": ["SFR"] * 7 + ["APT"], "Class": ["100"] * 8, "style": ["RANCH"] * 8,
        "Improved": ["Y"] * 8, "YEARBLT": [1995.0] * 8}, geometry=[Point(x + 50, 50) for x in xs], crs=CRS)
    rec = lambda t, pin, st, sc, pt: {"USER_well_type": t, "USER_parcel_num": pin, "Status": st, "Score": sc,
                                      "geometry": pt}
    wells = gpd.GeoDataFrame([
        rec("Individual Well", pins[1], "U", 0.0, None),               # P1: tied by parcel number, no point
        rec("Individual Well", "999999999900000", "M", 100.0, Point(350, 50)),  # P3: stale PIN, point inside P3
        rec("Individual Well", pins[5], "M", 100.0, Point(550, 50)),   # P5: well ...
        rec("Municipal", pins[5], "M", 100.0, Point(560, 50)),         # ... and a municipal record: conflict
        rec("Community Well", pins[6], "U", 0.0, None),                # P6: only a non-private record
        rec("Individual Well", "", "M", 100.0, Point(450, 160)),       # orphan 60 ft north of P4 (and P3/P5 corners)
        rec("Individual Well", "", "M", 85.0, Point(50, 50)),          # below the geocode cutoff: ignored
        rec("Livestock Well", pins[2], "M", 100.0, Point(250, 50)),    # not drinking water: ignored
    ], geometry="geometry", crs=CRS)
    return homes, parcels, wells


def test_ties_conflicts_and_orphans():
    homes, parcels, wells = synthetic()
    lab, stats = lb.build(homes, parcels, wells)
    # P0: point below the cutoff -> public; P1 tied by PIN; P2 livestock only -> public; P3 tied by point;
    # P4 near the orphan -> ambiguous; P5 conflict -> ambiguous; P6 community only -> ambiguous; P7 apartment
    assert list(lab.label) == ["public", "well", "public", "well", "ambiguous", "ambiguous", "ambiguous", "excluded"]
    assert stats["orphan_records_with_point"]["qualifying"] == 1
    assert stats["homes_conflict_qualifying_and_nonprivate"] == 1
    l2, _ = lb.build(homes, parcels, wells, near_positive=True)
    assert l2.label.iloc[4] == "well"
    l3, _ = lb.build(homes, parcels, wells, nonprivate_public=True)
    assert list(l3.label)[5:7] == ["ambiguous", "public"]
    l4, _ = lb.build(homes, parcels, wells, use_points=False)
    assert l4.label.iloc[3] == "public" and l4.label.iloc[1] == "well"
    l5, _ = lb.build(homes, parcels, wells, drop_pins=frozenset({homes.AKPAR.iloc[1]}))
    assert l5.label.iloc[1] == "ambiguous"
    l6, _ = lb.build(homes, parcels, wells, rules="alltypes")
    assert l6.label.iloc[7] == "public"


def test_retired_pins_use_old_outlines():
    homes, parcels, wells = synthetic()
    w = gpd.GeoDataFrame([
        {"USER_well_type": "Individual Well", "USER_parcel_num": "111111111100000", "Status": "U", "Score": 0.0,
         "geometry": None},     # old outline covers P0 only -> P0 is a well
        {"USER_well_type": "Individual Well", "USER_parcel_num": "222222222200000", "Status": "U", "Score": 0.0,
         "geometry": None},     # old outline spans P2 and P3 -> both ambiguous
        {"USER_well_type": "Individual Well", "USER_parcel_num": "333333333300000", "Status": "U", "Score": 0.0,
         "geometry": None}],    # old outline holds no home -> unplaced
        geometry="geometry", crs=CRS)
    retired = gpd.GeoDataFrame({"PIN": ["111111111100000", "222222222200000", "333333333300000"],
                                "snapshot": [2016, 2016, 2019]},
                               geometry=[box(-10, -10, 110, 110), box(190, -10, 410, 110), box(9000, 0, 9100, 100)],
                               crs=CRS)
    lab, stats = lb.build(homes, parcels, w, retired=retired)
    assert list(lab.label)[:5] == ["well", "public", "ambiguous", "ambiguous", "public"]
    q = stats["retired_pin_records"]["qualifying"]
    assert q == {"tied_by_old_outline": 1, "old_outline_spans_several_parcels": 1}
    assert stats["unplaced_records_no_point_no_home_pin"]["qualifying"] == 1
    lab0, _ = lb.build(homes, parcels, w)            # without the snapshot outlines nothing ties
    assert set(lab0.label.iloc[:7]) == {"public"}


def test_exclusions_match_gaston_and_mecklenburg():
    homes, _, _ = synthetic()
    h = homes.iloc[:7].copy()
    h.loc[0, "Class"] = "121"            # townhome
    h.loc[1, "style"] = "CONDO"
    h.loc[2, "Improved"] = "N"           # not improved on the tax roll
    h.loc[3, "YEARBLT"] = 2024.0
    h.loc[4, "DUSE"] = "MFR"
    assert list(lb.excluded_homes(h)) == [True, True, True, True, True, False, False]
    h2 = homes.iloc[:7].copy()
    h2.loc[4:6, "AKPAR"] = "SHARED"      # three homes on one parcel
    assert list(lb.excluded_homes(h2)) == [False] * 4 + [True] * 3
    h2.loc[4, "AKPAR"] = "OTHER"         # two homes on one parcel are allowed
    assert list(lb.excluded_homes(h2)) == [False] * 7


def test_home_types():
    cls = ["100", "100", "100", "170", "170", "170", "416", "411", "120", "100", "170"]
    style = ["RANCH", "DUPLEX (2UNITS)", "MODULAR", None, None, None, None, None, "CONDO", None, "MODULAR"]
    mfg = [None, None, None, "MHS", "MHD", None, None, None, None, "MHD", None]
    assert list(bh.home_types(cls, style, mfg)) == ["SFR", "MFR", "MOD", "SW", "DW", "SW", "MHP", "APT", "SFR",
                                                    "DW", "MOD"]


def test_building_tables():
    r = pd.DataFrame({"PIN": ["A", "A", "B"], "Style": ["RANCH", "GARAGE APARTMENT", "MODULAR"],
                      "SqFeet": [1500, 600, 1200], "YearBuilt": [1980, 2001, 1999]})
    m = bh.main_dwelling(r).set_index("PIN")
    assert m.loc["A", "Style"] == "RANCH" and m.loc["A", "YearBuilt"] == 1980
    f = pd.DataFrame({"parcelid": ["A", "A", "A", "B"], "buildingid": [1, 1, 2, 3],
                      "buildingtype": ["MHS", "MHS", "MHD", "MHS"], "yearbuilt": ["1975", "1975", "1998", "1990"],
                      "landuse": ["170"] * 4})
    g = bh.mfg_by_parcel(f).set_index("PIN")
    assert g.loc["A", "mfg_type"] == "MHD" and g.loc["A", "mfg_year"] == 1998 and len(g) == 2
    p = pd.DataFrame({"BuildingValue": ["100", None], "ImprovementValue": ["5", "7"]})
    assert list(bh.improvement_value(p)) == [105.0, 7.0]


def test_suppress_small_counts():
    o = {"n": 3, "n_well": 12, "precision": 0.5, "label_counts": {"well": 4, "public": 100},
         "params": {"num_leaves": 3}, "fold": "bg5_f1", "flag": True}
    s = evaluate_buncombe.suppress(o)
    assert s["n"] == "<5" and s["n_well"] == 12 and s["label_counts"]["well"] == "<5"
    assert s["params"]["num_leaves"] == 3 and s["flag"] is True


FORBIDDEN_KEYS = {"AKPAR", "PIN", "pin", "pinnum", "x_ft", "y_ft", "geometry", "row", "address", "USER_parcel_num",
                  "LocationID", "parcel_num", "lat", "lon"}


def _walk(o, path="", parent=""):
    if isinstance(o, dict):
        for k, v in o.items():
            assert k not in FORBIDDEN_KEYS, f"house-level key {k} at {path}"
            if (k in evaluate_buncombe.COUNT_KEYS or parent in evaluate_buncombe.COUNT_PARENTS) and \
                    isinstance(v, int) and not isinstance(v, bool):
                assert not 0 < v < 5, f"unsuppressed small count {k}={v} at {path}"
            _walk(v, f"{path}/{k}", k)
    elif isinstance(o, list):
        assert len(o) <= 40, f"long list at {path}: JSON must hold aggregates only"
        for i, v in enumerate(o):
            _walk(v, f"{path}[{i}]", parent)


@pytest.mark.parametrize("name", ["results_buncombe.json", "epa_gap_buncombe.json", "learning_curve_buncombe.json"])
def test_published_json_is_aggregate_only(name):
    p = os.path.join(PUB, name)
    if not os.path.exists(p):
        pytest.skip(f"{name} not built yet")
    _walk(json.load(open(p)))


def test_results_scored_on_the_labeled_homes():
    p = os.path.join(PUB, "results_buncombe.json")
    if not os.path.exists(p):
        pytest.skip("results_buncombe.json not built yet")
    res = json.load(open(p))
    n = res["labeled_homes"]["total"]
    assert res["transfer"]["full16"]["pooled"]["model"]["n"] == n
    assert res["local"]["bg5"]["pooled"]["model"]["n"] == n
    assert res["transfer"]["full16"]["pooled"]["model"]["n_well"] == res["wells_among_labeled"]["total"]

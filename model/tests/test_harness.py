"""End-to-end smoke tests for the WellCheck model harness on a small SYNTHETIC county.

The synthetic data has a planted signal (homes far from hydrants are on wells), so these tests only show that the
code runs and can recover an obvious pattern. They say nothing about accuracy on real homes.

Run:  cd public/model && ../../.venv/bin/python -m pytest -q tests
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

import evaluate  # noqa: E402
import features  # noqa: E402
import labels  # noqa: E402
import train  # noqa: E402

CRS = 2264
SPACING = 800.0   # ft between homes, so an unconnected parcel is > 300 ft from any other parcel's meter
HALF = 50.0       # parcels are 100 ft squares


def synthetic_county(seed=0, nx=40, ny=30):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(nx) * SPACING, np.arange(ny) * SPACING)
    x, y = xs.ravel() + 1_000_000, ys.ravel() + 500_000
    n = len(x)
    left = xs.ravel() < (nx / 2) * SPACING
    # Wells cluster in the "rural" outer band (top rows); planted signal: no hydrants there.
    rural = ys.ravel() >= (ny * 0.7) * SPACING
    is_well = rural & (rng.random(n) < 0.8)
    homes = gpd.GeoDataFrame({
        "ADDRESS_ID": np.arange(n), "AKPAR": [f"P{i}" for i in range(n)], "DUSE": "SFR",
        "DESC1_DESC": "Residential 1 Family", "JURISDICT": np.where(left, "GASTONIA", "BELMONT"),
        "YEARBLT": rng.integers(1950, 2020, n), "CALCAC": np.where(rural, 2.0, 0.3) * rng.uniform(0.5, 1.5, n),
        "FMV_IMPRV": rng.uniform(5e4, 3e5, n), "n_buildings": rng.integers(1, 3, n).astype(float),
        "largest_bldg_sqft": rng.uniform(800, 3000, n), "Est_Wells_2020": np.where(rural, 10.0, 0.0),
        "Housing_Units": 10.0, "Probability_Public": np.where(rural, 0.2, 0.9), "UR20": np.where(rural, "R", "U"),
        "unincorporated": rural, "in_fema_100yr_flood": False, "in_service_area": ~rural,
        "dist_to_service_edge_ft": np.abs(ys.ravel() - (ny * 0.7) * SPACING),
        "group": np.where(rural, "likely_well", "likely_public"),
        "GEOID20": [f"37071{(i // 7):06d}{(i % 7):04d}" for i in range(n)], "x_ft": x, "y_ft": y,
    }, geometry=[Point(a, b) for a, b in zip(x, y)], crs=CRS)
    parcels = gpd.GeoDataFrame({"AKPAR": homes.AKPAR}, geometry=[box(a - HALF, b - HALF, a + HALF, b + HALF)
                                                                  for a, b in zip(x, y)], crs=CRS)
    connected = ~is_well
    m_pts = homes[left & connected].geometry.translate(0, -HALF - 5)        # meter at the curb
    meters = gpd.GeoDataFrame({"SERVICE_TP": ["WAT"] * len(m_pts)}, geometry=m_pts.values, crs=CRS)
    sl = gpd.GeoDataFrame(geometry=homes[~left & connected].geometry.values, crs=CRS)
    xmid = 1_000_000 + (nx / 2) * SPACING - SPACING / 2
    full = box(x.min() - 400, y.min() - 400, x.max() + 400, y.max() + 400)
    tru_area = full.intersection(box(-1e9, -1e9, xmid, 1e9))
    cws = gpd.GeoDataFrame({"PWSID": ["NC0136010", "NC0136015"]},
                           geometry=[tru_area, full.intersection(box(xmid, -1e9, 1e9, 1e9))], crs=CRS)
    hyd = homes[~rural].geometry.translate(30, 30)
    return homes, parcels, cws, tru_area, meters, sl, hyd, is_well


@pytest.fixture(scope="module")
def pipeline():
    homes, parcels, cws, tru, meters, sl, hyd, is_well = synthetic_county()
    lab = labels.build(homes, parcels, cws, tru, meters, sl)
    feats = features.build(homes, hyd)
    return homes, lab, feats, is_well


def test_labels_recover_planted_truth(pipeline):
    homes, lab, _, is_well = pipeline
    assert set(lab.domain.unique()) == {"TRU", "Belmont"}
    assert (lab.label == "ambiguous").sum() == 0
    np.testing.assert_array_equal(lab.y_well.values == 1, is_well)


def test_label_rules():
    d = np.array([0, 50, 51, 300, 301])
    assert list(labels.label_from_distance(d)) == ["public", "public", "ambiguous", "ambiguous", "well"]
    h = pd.DataFrame({"DUSE": ["SFR", "APT", "SFR", "SFR", "SFR", "SFR", "SFR"],
                      "DESC1_DESC": ["Residential 1 Family", "Residential 1 Family", "Townhouse", "Residential 1 Family",
                                     "Residential 1 Family", "Residential 1 Family", "Residential 1 Family"],
                      "YEARBLT": [1990, 1990, 1990, 2025, 1990, 1990, 1990],
                      "AKPAR": ["a", "b", "c", "d", "e", "e", "e"]})
    assert list(labels.master_meter_prone(h)) == [False, True, True, True, True, True, True]
    assert list(labels.master_meter_prone(h, rules="v1")) == [False, True, False, True, False, False, False]


def test_features_shape_and_no_label_columns(pipeline):
    _, _, feats, _ = pipeline
    assert list(feats.columns) == features.FEATURES
    assert not any("meter" in c or "label" in c or "connection" in c for c in feats.columns)
    assert feats.dist_hydrant_ft.min() >= 0


def test_count_within():
    xy = np.array([[0, 0], [100, 0], [1000, 0]], dtype=float)
    assert list(features.count_within(xy, 150)) == [1, 1, 0]


def test_threshold_picker():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = train.best_f1_threshold(y, p)
    assert 0.3 < t <= 0.8


def test_end_to_end_cv_and_metrics(pipeline):
    homes, lab, feats, _ = pipeline
    keep = lab.y_well.values >= 0
    X = feats.loc[keep]
    y = lab.y_well.values[keep]
    bg = homes.GEOID20.str[:12].values[keep]
    tl = train.tiles(homes.x_ft.values[keep], homes.y_ft.values[keep])
    cv = train.run_cv(X, y, bg, tl, lab.domain.values[keep], ["bg5", "tile2km5", "utility"])
    assert set(cv.scheme) == {"bg5", "tile2km5", "utility"}
    for s in ["bg5", "tile2km5"]:
        assert sorted(cv[cv.scheme == s].row) == sorted(X.index)   # every labeled home held out exactly once
    base = pd.DataFrame(index=homes.index)
    base["epa_share"] = (homes.Est_Wells_2020 / homes.Housing_Units).values
    base["rule_outside"] = ~homes.in_service_area.values
    base["rule_wellcheck"] = homes.group.eq("likely_well").values
    d = evaluate.predictions(cv, base, lab.y_well)
    tab = evaluate.method_table(d[d.scheme == "bg5"])
    assert set(tab) == set(evaluate.METHODS)
    for m in tab.values():
        assert 0 <= m["f1"] <= 1 and m["tp"] + m["fp"] + m["fn"] + m["tn"] == m["n"]
    assert tab["model"]["auc"] > 0.8          # the planted signal is recoverable
    boot = evaluate.cluster_bootstrap(d[d.scheme == "bg5"], pd.Series(homes.GEOID20.str[:12].values, index=homes.index))
    assert boot["n_resamples"] > 900


FORBIDDEN_KEYS = {"ADDRESS_ID", "AKPAR", "PID", "x_ft", "y_ft", "geometry", "row", "address", "WHOLE_ADDRESS", "lat",
                  "lon"}


def _walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            assert k not in FORBIDDEN_KEYS, f"house-level key {k} at {path}"
            _walk(v, f"{path}/{k}")
    elif isinstance(o, list):
        assert len(o) <= 20, f"long list at {path}: results.json must hold aggregates only"
        for i, v in enumerate(o):
            _walk(v, f"{path}[{i}]")


def test_results_json_is_aggregate_only():
    p = os.path.join(os.path.dirname(HERE), "results.json")
    if not os.path.exists(p):
        pytest.skip("results.json not built yet")
    _walk(json.load(open(p)))

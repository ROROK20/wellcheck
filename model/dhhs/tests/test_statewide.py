"""Behaviour tests for statewide_epa_gap.py: result parsing, the centroid filter, one location per well,
and that the written JSON holds aggregates only.

Run:  cd public/model/dhhs && ../../../.venv/bin/python -m pytest -q tests
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import statewide_epa_gap as sw  # noqa: E402


def test_parse_result_below_limit_is_zero_and_numbers_parse():
    assert sw.parse_result("< 0.005") == 0.0
    assert sw.parse_result("<1") == 0.0
    assert sw.parse_result("0.012") == 0.012
    assert sw.parse_result("1.20") == 1.2
    assert np.isnan(sw.parse_result(None))
    assert np.isnan(sw.parse_result("see note"))


def test_present_flag():
    assert sw.present("Present") and not sw.present("Absent") and not sw.present(None)


def _rows(addresses, lat, lon, year="2012", arsenic="< 0.005"):
    return pd.DataFrame({
        "Address1": addresses, "ZipCode": ["28012"] * len(addresses), "County": ["GASTON"] * len(addresses),
        "LatitudeG": [lat] * len(addresses), "LongitudeG": [lon] * len(addresses), "Year": [year] * len(addresses),
        "WellType": ["Existing Well"] * len(addresses), "Arsenic__mg_L_": [arsenic] * len(addresses),
        "Lead__mg_L_": ["<0.003"] * len(addresses), "Nitrate__mg_L_": ["<1"] * len(addresses),
        "E_Coli": [None] * len(addresses), "E_Coli_Colisure": [None] * len(addresses),
        "Total_Coliform": [None] * len(addresses), "TotalColiform_Colisure": [None] * len(addresses),
    })


def test_centroid_points_dropped_and_repeat_tests_collapse():
    centroid = _rows([f"{i} MAIN ST" for i in range(1, 7)], 35.2601, -81.1801)      # 6 addresses, one point
    home = _rows(["12 OAK RD", "12 OAK RD", "12 Oak Road"], 35.3123456, -81.2234567, arsenic="0.012")
    coarse = _rows(["99 ELM ST"], 35.3, -81.2)                                       # 1 decimal: dropped
    loc, counts, flags = sw.locations(pd.concat([centroid, home, coarse], ignore_index=True))
    assert counts["centroid_points_dropped"] == 1
    assert len(loc) == 1                       # three tests of one well -> one location
    assert bool(loc["arsenic_over_0.010"].iloc[0])


def test_share_hides_small_counts():
    d = pd.Series([True] * 4); m = pd.Series([True] * 4)
    assert sw.share(m, d)["n"] is None
    d = pd.Series([True] * 10); m = pd.Series([True] * 3 + [False] * 7)
    out = sw.share(m, d)
    assert out["n"] == 10 and out["in_epa_zero_blocks"] is None and out["share"] == 0.3


def test_output_json_is_aggregate_only():
    p = os.path.join(os.path.dirname(HERE), "statewide_epa_gap.json")
    if not os.path.exists(p):
        return
    text = open(p).read()
    d = json.loads(text)
    assert "Address1" not in text and "LatitudeG" not in text
    for c, v in d["by_county"].items():
        assert v["n"] is None or v["n"] >= sw.MIN_COUNT
        assert v["in_epa_zero_blocks"] is None or v["in_epa_zero_blocks"] == 0 or v["in_epa_zero_blocks"] >= sw.MIN_COUNT

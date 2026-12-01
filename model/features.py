"""House-level feature table for the WellCheck well model.

Reads GASTON_DIR/homes.parquet (written by pipeline/build_homes.py and pipeline/compare_epa.py) and the county
hydrant layer, and writes GASTON_DIR/features.parquet. That file is house-level and PRIVATE: it stays in data/.

No label source (water meters, service lines) is read here, so no feature can leak the label.

Usage:
    python features.py GASTON_DIR RAW_DIR
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree

# Home types in the address layer (DUSE). Fixed list so the categorical codes are stable across runs.
DUSE_CODES = ["SFR", "MFR", "MHP", "DW", "SW", "APT", "MOD"]

FEATURES = [
    "in_service_area",       # inside any EPA v3 community water system polygon (0/1)
    "signed_edge_ft",        # distance to the nearest service-area edge; negative inside, positive outside
    "dist_hydrant_ft",       # distance to the nearest fire hydrant (Gaston County FIRE layer, countywide)
    "acres",                 # parcel acres (CALCAC)
    "year_built",            # YEARBLT, 0 treated as missing
    "duse",                  # home type code (categorical)
    "bldg_value",            # FMV_IMPRV, assessed value of improvements
    "n_buildings",           # building outlines on the parcel (2021)
    "largest_bldg_sqft",     # footprint of the largest building on the parcel
    "homes_500ft",           # other homes within 500 ft
    "homes_1500ft",          # other homes within 1,500 ft
    "epa_well_share",        # EPA 2020 estimated wells / housing units for the home's block
    "epa_prob_public",       # EPA block probability of public water
    "urban_block",           # Census 2020 urban block (UR20 == 'U')
    "unincorporated",        # address jurisdiction is the county, not a town
    "in_flood",              # inside a FEMA 1%-annual-chance flood zone
]
CATEGORICAL = ["duse"]


def count_within(xy, radius):
    """Number of other points within `radius` of each point (points in the same CRS units)."""
    pts = gpd.points_from_xy(xy[:, 0], xy[:, 1])
    tree = STRtree(pts)
    left, _ = tree.query(pts, predicate="dwithin", distance=radius)
    return np.bincount(left, minlength=len(pts)) - 1  # minus self


def nearest_distance(points, targets):
    """Distance from each point to the nearest target geometry (same CRS)."""
    tree = STRtree(targets)
    idx = tree.nearest(points)
    return np.asarray(points.distance(gpd.GeoSeries(np.asarray(targets)[idx], crs=points.crs, index=points.index)))


def build(homes: gpd.GeoDataFrame, hydrants: gpd.GeoSeries) -> pd.DataFrame:
    h = homes
    f = pd.DataFrame(index=h.index)
    f["in_service_area"] = h["in_service_area"].astype(int)
    f["signed_edge_ft"] = np.where(h["in_service_area"], -h["dist_to_service_edge_ft"], h["dist_to_service_edge_ft"])
    f["dist_hydrant_ft"] = nearest_distance(h.geometry, hydrants.values)
    f["acres"] = h["CALCAC"]
    f["year_built"] = h["YEARBLT"].where(h["YEARBLT"] > 0)
    f["duse"] = pd.Categorical(h["DUSE"], categories=DUSE_CODES).codes.astype(int)
    f["bldg_value"] = h["FMV_IMPRV"]
    f["n_buildings"] = h["n_buildings"].fillna(0)
    f["largest_bldg_sqft"] = h["largest_bldg_sqft"]
    xy = np.column_stack([h.geometry.x, h.geometry.y])
    f["homes_500ft"] = count_within(xy, 500)
    f["homes_1500ft"] = count_within(xy, 1500)
    share = h["Est_Wells_2020"] / h["Housing_Units"].where(h["Housing_Units"] > 0)
    f["epa_well_share"] = share.clip(0, 1)
    f["epa_prob_public"] = h["Probability_Public"]
    f["urban_block"] = (h["UR20"] == "U").astype(int)
    f["unincorporated"] = h["unincorporated"].astype(int)
    f["in_flood"] = h["in_fema_100yr_flood"].astype(int)
    return f[FEATURES]


def main():
    G, RAW = sys.argv[1], sys.argv[2]
    homes = gpd.read_parquet(f"{G}/homes.parquet")
    hyd = gpd.read_file(f"{RAW}/county_hydrants/hydrants.geojson").to_crs(2264)
    hyd = hyd[hyd.geometry.notna() & ~hyd.geometry.is_empty]
    f = build(homes, hyd.geometry)
    f.to_parquet(f"{G}/features.parquet")
    print("features:", f.shape, "| missing share by column:")
    print(f.isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()

"""Wake feature table: runs model/features.py build() UNCHANGED on the Wake home table, then replaces one column.

dist_hydrant_ft: no public countywide hydrant point layer was found for Wake (none for Raleigh Water, which serves
Raleigh, Garner, Knightdale, Rolesville, Wake Forest, Wendell and Zebulon). The county publishes, for every active address, the ROAD-NETWORK distance to the
nearest hydrant (MAR_Fire_Protection_Data_view, computed nightly with Esri's origin-destination cost matrix). That
value is used here. It is NOT the same quantity as Gaston's and Mecklenburg's straight-line distance: it runs along the
street network between the points where the address and the hydrant meet it, so near a hydrant it is often SHORTER
than the straight line from the address point (median ratio about 0.8 in the towns checked below) and far from one
it can be much longer. Every test is therefore also run without this feature (evaluate_wake.py, 'no_hydrant').
Addresses missing from the county table keep a missing value (LightGBM handles missing values).

Check only (not a feature): the straight-line distance to the nearest published hydrant point for homes in the towns
whose utility publishes hydrant points (Cary and Morrisville: Town of Cary; Fuquay-Varina), so the two distances can
be compared (evaluate_wake.py reports the comparison).

Writes WAKE_DIR/features.parquet and WAKE_DIR/hydrant_check.parquet (PRIVATE, house-level). Prints aggregates only.

Usage:
    python features_wake.py WAKE_DIR
"""
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import features  # noqa: E402  (the Gaston feature code, imported, not copied)

CHECK_TOWNS = {"CARY", "MORRISVILLE", "FUQUAY-VARINA"}


def main():
    W = sys.argv[1]
    R = f"{W}/raw"
    homes = gpd.read_parquet(f"{W}/homes.parquet")
    placeholder = gpd.GeoSeries([Point(0, 0)], crs=homes.crs)   # straight-line hydrant distance is replaced below
    f = features.build(homes, placeholder)
    fire = pd.read_parquet(f"{R}/fire/fire_protection.parquet")
    fire = fire[fire.STATION_RANK == 1].drop_duplicates("CSAID").set_index("CSAID").Hydrant_Distance
    road = homes.CSAID.map(fire)
    f["dist_hydrant_ft"] = road.values
    print("homes with a county hydrant distance:", round(float(road.notna().mean()), 4))

    hyd = pd.concat([gpd.read_parquet(f"{R}/hydrants_cary/hydrants.parquet"),
                     gpd.read_parquet(f"{R}/hydrants_fv/hydrants.parquet")], ignore_index=True)
    hyd = gpd.GeoSeries(hyd.geometry.values, crs=2264)
    hyd = hyd[hyd.notna() & ~hyd.is_empty]
    town = homes.CORP_CITY.fillna("").str.upper().str.replace(" ", "-").isin(CHECK_TOWNS).values
    line = np.full(len(homes), np.nan)
    line[town] = features.nearest_distance(homes.geometry[town], hyd.values)
    pd.DataFrame({"hydrant_road_ft": road.values, "hydrant_line_ft_check": line},
                 index=homes.index).to_parquet(f"{W}/hydrant_check.parquet")
    ok = town & (line > 0) & road.notna().values
    print("road / straight-line hydrant distance, Cary, Morrisville, Fuquay-Varina homes: median",
          round(float(np.median(road.values[ok] / line[ok])), 2))
    f.to_parquet(f"{W}/features.parquet")
    print("features:", f.shape, "| missing share by column:")
    print(f.isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()

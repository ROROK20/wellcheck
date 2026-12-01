"""Mecklenburg feature table: runs model/features.py build() UNCHANGED on the Mecklenburg home table, with Charlotte
Water's hydrant layer in place of Gaston County's fire-hydrant layer.

Writes MECK_DIR/features.parquet (PRIVATE, house-level). Prints missing shares only.

Usage:
    python features_meck.py MECK_DIR
"""
import os
import sys

import geopandas as gpd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import features  # noqa: E402  (the Gaston feature code, imported, not copied)


def main():
    M = sys.argv[1]
    homes = gpd.read_parquet(f"{M}/homes.parquet")
    hyd = gpd.read_file(f"{M}/raw/hydrants_cltw/hydrants.geojson").to_crs(2264)
    hyd = hyd[hyd.geometry.notna() & ~hyd.geometry.is_empty]
    f = features.build(homes, hyd.geometry)
    f.to_parquet(f"{M}/features.parquet")
    print("features:", f.shape, "| hydrants:", len(hyd), "| missing share by column:")
    print(f.isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()

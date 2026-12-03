"""Old parcel outlines for well records whose parcel number (PIN) no longer exists.

About a quarter of the well records carry a PIN that is not in today's parcel layer (the parcel was later split,
combined or renumbered); the county's address locator could not place those records either (geocoder Status 'U').
Buncombe County publishes yearly parcel snapshots (opendata_2 MapServer: Property_2016 ... Property_2025). For every
retired PIN this script asks the 2016 snapshot (the oldest published), then 2019, then 2022, for that PIN's polygon,
in batches of PINs in the where clause. Only the PIN and the outline are taken (no owner or address fields).

Writes BUNC_DIR/raw/retired_parcels/retired_parcels.parquet (PIN, snapshot year, polygon; EPSG:2264; PRIVATE).

Usage:
    python -I fetch_retired_pins.py BUNC_DIR
"""
import io
import json
import os
import sys
import time

import geopandas as gpd
import pandas as pd
import requests

SNAPSHOTS = [(2016, 8), (2019, 11), (2022, 15)]   # (year, layer id) in opendata_2/MapServer
URL = "https://gis.buncombecounty.org/arcgis/rest/services/opendata_2/MapServer"
H = {"User-Agent": "Mozilla/5.0 (research script; student project)"}
BATCH, PAUSE = 150, 0.5


def norm_pin(s):
    s = pd.Series(s).fillna("").astype(str).str.strip()
    return s.where(s.str.len() != 10, s + "00000")


def post(url, data, tries=6):
    for k in range(tries):
        try:
            r = requests.post(url, data=data, headers=H, timeout=300)
            r.raise_for_status()
            time.sleep(PAUSE)
            return r
        except Exception as e:  # network hiccups: back off and retry
            print(f"retry {k}: {e}", file=sys.stderr)
            time.sleep(5 * (k + 1))
    raise SystemExit(f"failed: {url}")


def main():
    B = sys.argv[1]
    out = f"{B}/raw/retired_parcels/retired_parcels.parquet"
    if os.path.exists(out):
        print("exists:", out)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    w = gpd.read_parquet(f"{B}/wells_buncombe.parquet")
    cur = set(pd.read_parquet(f"{B}/raw/parcels/parcels.parquet", columns=["pinnum"]).pinnum)
    pins = norm_pin(w.USER_parcel_num)
    todo = sorted(p for p in set(pins) if p and p.isdigit() and len(p) == 15 and p not in cur)
    print("retired PINs to look up:", len(todo))
    found = []
    for year, layer in SNAPSHOTS:
        got = set()
        for k in range(0, len(todo), BATCH):
            chunk = todo[k:k + BATCH]
            where = "PIN IN (" + ",".join(f"'{p}'" for p in chunk) + ")"
            gj = post(f"{URL}/{layer}/query", {"where": where, "outFields": "PIN", "returnGeometry": "true",
                                               "outSR": 4326, "geometryPrecision": 7, "f": "geojson"}).json()
            if "features" not in gj:
                raise SystemExit(gj)
            if len(gj["features"]) >= 2000:
                raise SystemExit("batch hit the server's record cap; lower BATCH")
            if gj["features"]:
                g = gpd.read_file(io.StringIO(json.dumps(gj)), engine="pyogrio").set_crs(4326, allow_override=True)
                g["snapshot"] = year
                found.append(g[["PIN", "snapshot", "geometry"]])
                got |= set(g.PIN)
        todo = [p for p in todo if p not in got]
        print(f"snapshot {year}: found {len(got)} | still missing {len(todo)}")
    g = pd.concat(found, ignore_index=True) if found else gpd.GeoDataFrame(columns=["PIN", "snapshot", "geometry"])
    g = gpd.GeoDataFrame(g, geometry="geometry", crs=4326).to_crs(2264)
    g["geometry"] = g.geometry.make_valid()
    g = g.dissolve(by=["PIN", "snapshot"], as_index=False)     # a PIN drawn as several pieces -> one outline
    g.to_parquet(out)
    print(out, "rows:", len(g))


if __name__ == "__main__":
    main()

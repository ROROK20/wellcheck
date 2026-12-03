"""Download one anonymous ArcGIS REST layer to GeoParquet (EPSG:2264), with an explicit field allowlist.

Polite: one request at a time with a pause; batches are cached so an interrupted run resumes. Only the fields listed
are requested, so personal fields (owner names, mailing addresses, site addresses) never reach the disk.

Usage:
    python -I fetch_layer.py LAYER_URL OUT.parquet FIELDS [--where SQL] [--no-geometry] [--batch N]
"""
import argparse
import io
import json
import os
import sys
import time

import geopandas as gpd
import pandas as pd
import requests

H = {"User-Agent": "Mozilla/5.0 (research script; student project)"}
PAUSE = 0.5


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


def check_complete(got, wanted, k):
    if got != wanted:
        raise SystemExit(f"batch at {k}: server returned {got} of {wanted} requested features; lower --batch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("out"); ap.add_argument("fields")
    ap.add_argument("--where", default="1=1"); ap.add_argument("--no-geometry", action="store_true")
    ap.add_argument("--batch", type=int, default=1000)
    a = ap.parse_args()
    url = a.url.rstrip("/")
    meta = requests.get(url, params={"f": "json"}, headers=H, timeout=60).json()
    oid = next(f["name"] for f in meta["fields"] if f["type"] == "esriFieldTypeOID")
    fields = a.fields.split(",")
    if oid not in fields:
        fields = [oid] + fields
    # The server returns at most maxRecordCount features per request, silently dropping the rest of a larger
    # objectIds batch. Never ask for more than that, and check every batch comes back complete.
    batch = min(a.batch, int(meta.get("maxRecordCount") or 1000))
    ids = sorted(post(url + "/query", {"where": a.where, "returnIdsOnly": "true", "f": "json"}).json()["objectIds"] or [])
    # ArcGIS Online returns at most 100,000 ids per request: page by object id until the server count is reached.
    count = post(url + "/query", {"where": a.where, "returnCountOnly": "true", "f": "json"}).json().get("count")
    while count is not None and ids and len(ids) < count:
        more = post(url + "/query", {"where": f"({a.where}) AND {oid} > {ids[-1]}", "returnIdsOnly": "true",
                                     "f": "json"}).json()["objectIds"] or []
        if not more:
            break
        ids = sorted(set(ids) | set(more))
    if count is not None and len(ids) != count:
        raise SystemExit(f"id list has {len(ids)} ids but the server counts {count}")
    print(url, "ids:", len(ids), "batch:", batch, file=sys.stderr)
    cache = a.out + ".parts"
    os.makedirs(cache, exist_ok=True)
    for k in range(0, len(ids), batch):
        part = f"{cache}/{k:08d}.parquet"
        if os.path.exists(part):
            continue
        want = ids[k:k + batch]
        q = {"objectIds": ",".join(map(str, want)), "outFields": ",".join(fields)}
        if a.no_geometry:
            d = post(url + "/query", {**q, "returnGeometry": "false", "f": "json"}).json()
            if "error" in d:
                raise SystemExit(d["error"])
            df = pd.DataFrame([f["attributes"] for f in d["features"]])
            check_complete(len(df), len(want), k)
            df.to_parquet(part)
        else:
            r = post(url + "/query", {**q, "returnGeometry": "true", "outSR": 4326, "geometryPrecision": 7,
                                      "f": "geojson"})
            gj = r.json()
            if "features" not in gj:
                raise SystemExit(gj)
            g = gpd.read_file(io.StringIO(json.dumps(gj)), engine="pyogrio") if gj["features"] else gpd.GeoDataFrame(
                columns=fields + ["geometry"], geometry="geometry", crs=4326)
            g = g.set_crs(4326, allow_override=True).to_crs(2264)
            check_complete(len(g), len(want), k)
            g.to_parquet(part)
        if (k // batch) % 25 == 0:
            print(f"  {k + batch} / {len(ids)}", file=sys.stderr)
    parts = [pd.read_parquet(f"{cache}/{p}") if a.no_geometry else gpd.read_parquet(f"{cache}/{p}")
             for p in sorted(os.listdir(cache))]
    out = pd.concat(parts, ignore_index=True)
    if not a.no_geometry:
        out = gpd.GeoDataFrame(out, geometry="geometry", crs=2264)
    out = out[[c for c in fields if c in out.columns] + ([] if a.no_geometry else ["geometry"])]
    out.to_parquet(a.out)
    for p in os.listdir(cache):
        os.remove(f"{cache}/{p}")
    os.rmdir(cache)
    print(a.out, "rows:", len(out), "expected:", len(ids))
    if len(out) != len(ids):
        raise SystemExit(f"row count mismatch: got {len(out)}, expected {len(ids)}")


if __name__ == "__main__":
    main()

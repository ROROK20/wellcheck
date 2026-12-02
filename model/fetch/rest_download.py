"""Download an ArcGIS REST layer (anonymous) to GeoJSON in WGS84, by object-ID batches, with an explicit field allowlist.
Usage: rest_download.py LAYER_URL OUT.geojson FIELDS(comma, no spaces; OBJECTID-like first) [WHERE] [BBOX xmin,ymin,xmax,ymax WGS84]
Polite: one request at a time, 0.5 s pause. Only fields listed are requested (no names, accounts, addresses)."""
import json, sys, time, requests
URL, OUT, FIELDS = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
WHERE = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else "1=1"
BBOX = sys.argv[5] if len(sys.argv) > 5 else None
H = {"User-Agent": "Mozilla/5.0 (research script; student project)"}
def q(params):
    for attempt in range(5):
        try:
            r = requests.post(URL + "/query", data=params, headers=H, timeout=180); r.raise_for_status()
            d = r.json()
            if "error" in d: raise RuntimeError(d["error"])
            time.sleep(0.5); return d
        except Exception as e:
            print("retry", attempt, e, file=sys.stderr); time.sleep(5 * (attempt + 1))
    raise SystemExit("failed: " + URL)
base = {"where": WHERE, "f": "json"}
if BBOX:
    base.update(geometry=BBOX, geometryType="esriGeometryEnvelope", inSR=4326, spatialRel="esriSpatialRelIntersects")
ids = sorted(q({**base, "returnIdsOnly": "true"}).get("objectIds") or [])
print(URL, "ids:", len(ids))
feats = []
B = int(__import__("os").environ.get("BATCH", "500"))
for k in range(0, len(ids), B):
    chunk = ids[k:k + B]
    d = requests.post(URL + "/query", data={"objectIds": ",".join(map(str, chunk)), "outFields": FIELDS, "outSR": 4326,
                                            "returnGeometry": "true", "f": "geojson"}, headers=H, timeout=180)
    time.sleep(0.5)
    try:
        gj = d.json(); assert "features" in gj, gj
    except Exception:
        gj = {"features": []}
        # fall back to esri json -> geojson-lite for servers without f=geojson
        dj = q({"objectIds": ",".join(map(str, chunk)), "outFields": FIELDS, "outSR": 4326, "returnGeometry": "true"})
        for f in dj.get("features", []):
            g = f.get("geometry") or {}
            if "x" in g: geom = {"type": "Point", "coordinates": [g["x"], g["y"]]}
            elif "paths" in g: geom = {"type": "MultiLineString", "coordinates": g["paths"]}
            elif "rings" in g: geom = {"type": "Polygon", "coordinates": g["rings"]}  # rings orientation fixed later by make_valid
            else: geom = None
            gj["features"].append({"type": "Feature", "properties": f.get("attributes", {}), "geometry": geom})
    feats += gj["features"]
    if (k // B) % 20 == 0: print(" ", k + len(chunk), "/", len(ids), file=sys.stderr)
json.dump({"type": "FeatureCollection", "features": feats}, open(OUT, "w"))
print(OUT, "features:", len(feats), "null geom:", sum(f.get("geometry") is None for f in feats))
if len(feats) != len(ids):  # servers silently cap features per request (maxRecordCount); lower BATCH and rerun
    print(f"WARNING: got {len(feats)} features for {len(ids)} ids; lower BATCH (env) and rerun", file=sys.stderr)

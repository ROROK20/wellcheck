"""House-level labels for Wake County, NC from the county's private-well records (REAL well records).

Source: Wake County Environmental Services well records, two public copies of the same layer (see fetch_wake.sh):
  wells_full        City of Raleigh GIS, Environmental/Wells (13,276 records, includes GW-/WS- permits from 2017 on)
  wells_wellseptic  Wake County ArcGIS Online, WellSeptic layer 1 (9,318 records, an older snapshot)
wells_full is the label source. Most WellSeptic records repeat a wells_full permit, often under an older PIN (lots
re-platted since), so a WellSeptic record is added only when its permit number (letters + number, leading zeros
ignored) is not in wells_full, or, for a blank permit number, when its PIN has no wells_full record and no wells_full
point lies within 50 ft.
Fields used: PIN_NUM (parcel id), PERMITNUM, STATUS, WELL_DEPTH and the point location. There is NO well-use field
(drinking water vs irrigation) and no permit date (DRILL_DATE is filled for about 1 in 8 records, mostly 2017 on).

Rules (fixed before any model was run on Wake; the numbers are printed, not tuned):
  qualifying well   STATUS 'ACTIVE' or blank / missing (Mecklenburg's 'Unknown'; 7,000+ older records carry no status).
  uncertain well    STATUS 'INACTIVE'.
  abandoned well    STATUS 'ABANDONED'. A home whose ONLY records are abandoned wells is left out ('ambiguous'): the
                    well may have been replaced by a city connection (a switch-over) or by a new well that was never
                    recorded, and the data cannot tell which. Sensitivity version 'abandoned_public' instead treats such
                    homes as public, which is what Mecklenburg's rules did with abandonment records.
  all permit series count (D-, I-, GW-, WS- and others): the layer has no use field, so irrigation or geothermal wells
                    at homes on public water cannot be removed (caveat: some positives may not be drinking-water wells).
  tie to a home     the record's PIN_NUM equals the PIN of the parcel the home's address point falls in, or the record's
                    point lies inside that parcel. Most points are 'ESTIMATED' locations, so the PIN is the main link.
  orphan well       a qualifying, uncertain or abandoned record tied to no home that way (PIN retired by a re-plat,
                    point off any home parcel). Homes within NEAR_FT (100 ft) of a qualifying or uncertain orphan are
                    'ambiguous'. Neighbours of tied wells are NOT dropped: they stay negatives (hard negatives stay in).
  label             'well' if tied to a qualifying record; 'ambiguous' if tied only to uncertain or abandoned records, or
                    near an orphan; otherwise 'public' (no well on record; this side is noisy, because wells drilled
                    before the county kept records may never have been recorded, so PRECISION IS A LOWER BOUND).
  excluded          the same home types Gaston and Mecklenburg leave out, so all three tests score the same kind of
                    home: home types APT, MFR, MHP; townhouses and condos; parcels with 3 or more homes; parcels vacant
                    on the tax roll (land class Vacant, or no year built and no building value); homes built 2024 or
                    later. Excluded homes are still scored by the model, just not used to train or test.

Permit-record start year (cleaner "recent homes" subset), fixed by rule before any model run: among homes in the
WellCheck "likely well" group (outside every EPA service area AND outside town limits, where nearly every home is on a
private well), the share carrying a qualifying well record, by year built. The start year is the first year built from
which that share is at least 50% in every year through 2023 ("most well homes carry a record"). Fallback, written
down after a check on a partial download showed the share below 50% in almost every year and before any model was
run: if no year qualifies, the start year is the change point where record keeping begins, i.e. the year Y
(1980-2018) with the largest rise in pooled share between the five build years before Y and Y plus the four after.
Recent homes are then a LESS noisy subset, not a clean one.

Sensitivity versions (written alongside, also fixed in advance): active_only (only 'ACTIVE' qualifies; blank is
uncertain), drilled_only (only records with a recorded well depth > 0 qualify; others uncertain), abandoned_public,
near100_pos (homes within 100 ft of a qualifying orphan count as wells), alltypes (no home-type exclusions).

Writes WAKE_DIR/labels.parquet and WAKE_DIR/labels_<variant>.parquet (PRIVATE, house-level). Prints aggregates only.

Usage:
    python labels_wake.py WAKE_DIR
"""
import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree

QUALIFY_STATUS = {"ACTIVE", ""}
UNCERTAIN_STATUS = {"INACTIVE"}
ABANDONED_STATUS = {"ABANDONED"}
NEAR_FT = 100
LABEL_DUSE = {"SFR", "DW", "SW", "MOD"}
EXCLUDE_WORDS = ("TOWNHOUSE", "TOWN HOUSE", "CONDO")    # parcel design style / land class / use, as Gaston's exclusions
MAX_HOMES_PER_PARCEL = 2
NEW_BUILD_YEAR = 2024
START_SHARE = 0.5          # "most well homes carry a record"
START_LAST_YEAR = 2023     # check every year from the candidate through this year


def norm_status(s):
    return s.fillna("").astype(str).str.strip().str.upper()


def norm_permit(s):
    """'D049511', ' d49511' and 'D-49511' -> 'D-49511'; blank -> ''."""
    x = s.fillna("").astype(str).str.strip().str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    m = x.str.extract(r"^([A-Z]*)0*(\d*)")
    k = m[0].fillna("") + "-" + m[1].fillna("")
    return k.where(x != "", "")


def pool_records(full, snap, near_ft=50):
    """wells_full plus the WellSeptic records it does not already hold (see module docstring)."""
    f = full.copy(); f["layer"] = "full"
    s = snap.copy(); s["layer"] = "wellseptic"
    fk, sk = norm_permit(f.PERMITNUM), norm_permit(s.PERMITNUM)
    new_permit = (sk != "") & ~sk.isin(set(fk[fk != ""]))
    blank = sk == ""
    far = ~near_any(s.geometry, f[f.geometry.notna()], near_ft)
    blank_new = blank & ~s.PIN_NUM.isin(set(f.PIN_NUM.dropna())) & far
    s = s[new_permit | blank_new]
    cols = ["PIN_NUM", "PERMITNUM", "STATUS", "WELL_DEPTH", "SOURCE", "layer", "geometry"]
    w = pd.concat([f[cols], s[cols]], ignore_index=True)
    w["PIN_NUM"] = w.PIN_NUM.fillna("").astype(str).str.strip()
    return gpd.GeoDataFrame(w, geometry="geometry", crs=full.crs)


def well_class(w, qualify=QUALIFY_STATUS, uncertain=UNCERTAIN_STATUS, drilled_only=False):
    """'qualifying', 'uncertain', 'abandoned' or 'other' for every record."""
    st = norm_status(w.STATUS).values
    q = np.isin(st, list(qualify))
    if drilled_only:
        q &= (pd.to_numeric(w.WELL_DEPTH, errors="coerce").fillna(0) > 0).values
    ab = np.isin(st, list(ABANDONED_STATUS))
    u = ~q & ~ab & (np.isin(st, list(uncertain)) | np.isin(st, list(QUALIFY_STATUS)))
    return np.select([q, u, ab], ["qualifying", "uncertain", "abandoned"], "other")


def tie_wells(homes, parcels, wells):
    """Per class: the set of home parcel PINs tied to it, and the orphan records (tied to no home)."""
    pts = wells[wells.geometry.notna() & ~wells.geometry.is_empty]
    inside = gpd.sjoin(pts[["geometry"]], parcels[["PIN_NUM", "geometry"]], how="left", predicate="within")
    in_pid = inside.groupby(level=0).PIN_NUM.apply(lambda s: set(s.dropna()))
    home_keys = set(homes.PIN.dropna())
    ties, orphans = {}, {}
    for cls in ["qualifying", "uncertain", "abandoned"]:
        sub = wells[wells.cls == cls]
        pid_sets = [({p} if isinstance(p, str) and p else set()) | in_pid.get(i, set())
                    for i, p in zip(sub.index, sub.PIN_NUM)]
        ties[cls] = (set().union(*pid_sets) if pid_sets else set()) & home_keys
        tied = np.array([bool(s & home_keys) for s in pid_sets], dtype=bool)
        orphans[cls] = sub[~tied & sub.geometry.notna().values]
    return ties, orphans


def near_any(geoms, points, dist):
    if len(points) == 0:
        return np.zeros(len(geoms), dtype=bool)
    tree = STRtree(points.geometry.values)
    left, _ = tree.query(geoms.values, predicate="dwithin", distance=dist)
    out = np.zeros(len(geoms), dtype=bool)
    out[np.unique(left)] = True
    return out


def excluded_homes(h, rules="default"):
    if rules == "alltypes":
        return (h.YEARBLT >= NEW_BUILD_YEAR).values
    desc = (h.DESIGN_STYLE_DECODE.fillna("") + " " + h.LAND_CLASS_DECODE.fillna("") + " " +
            h.TYPE_USE_DECODE.fillna("")).str.upper()
    ex = ~h.DUSE.isin(LABEL_DUSE).values
    ex |= np.logical_or.reduce([desc.str.contains(w, regex=False).values for w in EXCLUDE_WORDS])
    ex |= h.vacant.values.astype(bool) | (h.YEARBLT >= NEW_BUILD_YEAR).values
    per_parcel = h.groupby("PIN").PIN.transform("size")
    ex |= (h.PIN.notna() & (per_parcel > MAX_HOMES_PER_PARCEL)).values
    return ex


def build(homes, parcels, wells, qualify=QUALIFY_STATUS, uncertain=UNCERTAIN_STATUS, drilled_only=False,
          abandoned_public=False, near_positive=False, rules="default"):
    w = wells.copy()
    w["cls"] = well_class(w, qualify, uncertain, drilled_only)
    ties, orphans = tie_wells(homes, parcels, w)
    keys = homes.PIN.values
    tied = {c: np.isin(keys, list(ties[c])) for c in ties}

    pg = parcels.drop_duplicates("PIN_NUM").set_index("PIN_NUM").geometry
    geom = gpd.GeoSeries(np.where(homes.PIN.isin(pg.index), homes.PIN.map(pg).values, homes.geometry.values),
                         crs=homes.crs, index=homes.index)
    near_q = near_any(geom, orphans["qualifying"], NEAR_FT)
    near_u = near_any(geom, orphans["uncertain"], NEAR_FT)
    pos = tied["qualifying"] | (near_positive & near_q & ~tied["uncertain"] & ~tied["abandoned"])
    ab_only = tied["abandoned"] & ~tied["uncertain"] & ~pos
    amb = ~pos & (tied["uncertain"] | near_q | near_u | (ab_only & (not abandoned_public)))
    out = pd.DataFrame(index=homes.index)
    lab = np.select([pos, amb], ["well", "ambiguous"], "public")
    out["label"] = np.where(excluded_homes(homes, rules), "excluded", lab)
    out["label_before_exclusion"] = lab
    out["y_well"] = np.select([out.label == "well", out.label == "public"], [1, 0], -1)
    out["tied_qualifying"] = tied["qualifying"]
    out["tied_abandoned_only"] = ab_only
    stats = {"records_by_class": {k: int(v) for k, v in w.cls.value_counts().items()},
             "records_tied_to_a_home": {c: int((w.cls == c).sum() - len(orphans[c])) for c in orphans},
             "orphan_records": {c: int(len(v)) for c, v in orphans.items()}}
    return out, stats


def start_year_table(lab, homes, first=1960, last=START_LAST_YEAR):
    """Share of likely-well-group homes (labelable home types only) tied to a qualifying record, by year built."""
    t = homes[["group", "YEARBLT"]].join(lab[["label", "tied_qualifying"]])
    t = t[(t.group == "likely_well") & (t.label != "excluded") & t.YEARBLT.between(first, last)]
    g = t.groupby("YEARBLT").tied_qualifying.agg(["size", "mean"])
    return g


def permit_start_year(g, share=START_SHARE, last=START_LAST_YEAR):
    """First year built Y such that the share is >= `share` in Y and every later year through `last`."""
    years = [int(y) for y in g.index if y <= last]
    for y in years:
        later = g.loc[(g.index >= y) & (g.index <= last), "mean"]
        if len(later) and (later >= share).all():
            return y
    return None


def permit_start_changepoint(g, first=1980, last=2018, w=5):
    """Year Y maximizing pooled share(Y .. Y+w-1) - pooled share(Y-w .. Y-1) (shares pooled by homes, not averaged)."""
    best, best_y = -np.inf, None
    for y in range(first, last + 1):
        after = g.loc[(g.index >= y) & (g.index < y + w)]
        before = g.loc[(g.index >= y - w) & (g.index < y)]
        if after["size"].sum() == 0 or before["size"].sum() == 0:
            continue
        rise = (np.average(after["mean"], weights=after["size"]) - np.average(before["mean"], weights=before["size"]))
        if rise > best:
            best, best_y = rise, y
    return best_y


def choose_start_year(g):
    y = permit_start_year(g)
    if y is not None:
        return y, "most_well_homes_carry_a_record"
    return permit_start_changepoint(g), "fallback_change_point"


VARIANTS = {"active_only": dict(qualify={"ACTIVE"}, uncertain={"INACTIVE", ""}),
            "drilled_only": dict(drilled_only=True),
            "abandoned_public": dict(abandoned_public=True),
            "near100_pos": dict(near_positive=True),
            "alltypes": dict(rules="alltypes")}


def load(W):
    homes = gpd.read_parquet(f"{W}/homes.parquet")
    parcels = gpd.read_parquet(f"{W}/raw/parcels/parcels.parquet")[["PIN_NUM", "geometry"]]
    parcels = parcels[parcels.geometry.notna()].copy()
    parcels["PIN_NUM"] = parcels.PIN_NUM.astype(str).str.strip()
    parcels["geometry"] = parcels.geometry.make_valid()
    full = gpd.read_parquet(f"{W}/raw/wells_full/wells_full.parquet").to_crs(2264)
    snap = gpd.read_parquet(f"{W}/raw/wells_wellseptic/wells.parquet").to_crs(2264)
    return homes, parcels, pool_records(full, snap)


def main():
    W = sys.argv[1]
    homes, parcels, wells = load(W)
    print("pooled well records:", len(wells), wells.layer.value_counts().to_dict())
    lab, stats = build(homes, parcels, wells)
    lab.to_parquet(f"{W}/labels.parquet")
    print("records:", json.dumps(stats))
    print("labels:", lab.label.value_counts().to_dict())
    print("before exclusions:", lab.label_before_exclusion.value_counts().to_dict())
    print("homes tied only to abandoned records:", int(lab.tied_abandoned_only.sum()))
    t = lab.join(homes[["group", "in_service_area", "unincorporated", "YEARBLT"]])
    print("labeled by WellCheck group:", t[t.y_well >= 0].groupby(["group", "label"]).size().to_dict())
    print("wells inside an EPA service area:", int(t[(t.y_well == 1) & t.in_service_area].shape[0]),
          "of", int((t.y_well == 1).sum()))
    g = start_year_table(lab, homes)
    print("likely-well-group homes: share with a qualifying well record, by year built (n, share)")
    print({int(y): (int(r["size"]), round(float(r["mean"]), 2)) for y, r in g.iterrows() if y >= 1970})
    print("start year by the main rule (share >= 0.5 every year through 2023):", permit_start_year(g))
    year, rule = choose_start_year(g)
    print("permit-record start year used:", year, "| rule:", rule)
    with open(f"{W}/permit_start_year.json", "w") as fh:
        json.dump({"permit_start_year": year, "rule_used": rule}, fh)
    lb = t[t.y_well >= 0]
    print("share of labeled homes that are wells, by year built:",
          lb.groupby(pd.cut(lb.YEARBLT, [0, 1980, 1990, 2000, 2010, 2024], right=False), observed=False)
          .y_well.mean().round(4).to_dict())
    for tag, kw in VARIANTS.items():
        alt, s = build(homes, parcels, wells, **kw)
        alt.to_parquet(f"{W}/labels_{tag}.parquet")
        print(f"{tag}:", alt.label.value_counts().to_dict())


if __name__ == "__main__":
    main()

"""House-level labels for Buncombe County, NC from the county's "Buncombe County Well Data" layer (REAL well records).

Source: Buncombe County ArcGIS Online organization, Buncombe_County_Well_Data FeatureServer layer 0
("DistinctWells_Geocoded1", published Oct 11, 2024; no description, no date field). Fields used: USER_well_type,
USER_parcel_num (15-digit parcel PIN), and the geocoder's Status / Score with the point. Status and Score describe the
GEOCODING of each record's address with the county's address locator (Status M = matched, U = unmatched; Score 0-100),
NOT the well's condition. See README_buncombe.md.

Rules (fixed in this file before any model was run on Buncombe; the numbers are printed, not tuned):
  qualifying well   USER_well_type 'Individual Well' or 'Shared Well' (a household's own private well, alone or shared
                    by a few homes).
  non-private       'Municipal' or 'Community Well' (public or community water system supply): never a household's own
                    well. A home tied only to these is 'ambiguous' (left out), like Mecklenburg's public-supply (PUB) wells.
  uncertain         'Spring'/'SPRING' and blank type: a private source that is not a well, or unknown -> 'ambiguous'.
  other             'Livestock Well': not drinking water; never makes a home a well and never makes it ambiguous.
  geocode cutoff    a record's point is used only if Status == 'M' and Score >= MIN_SCORE (90; the locator's own minimum
                    match score is 80). Unmatched records have no point and tie by parcel number only.
  tie to a home     the record's parcel number equals the home's parcel PIN (10-digit numbers get the '00000' extension),
                    or the record's (usable) point lies inside the home's parcel.
  retired PIN       a record whose PIN is no longer a parcel (later split, combined or renumbered; the geocoder could
                    not place these either) is placed with that PIN's outline in the oldest county parcel snapshot that
                    has it (2016, else 2019, else 2022; fetch_retired_pins.py). If the homes inside that old outline sit
                    on exactly one current parcel, the record ties to that parcel; if they sit on 2 or more parcels,
                    those homes are 'ambiguous' (the record belongs to one of them); if none, the record is unplaced.
  conflict          a home tied to a qualifying record AND to a non-private record is 'ambiguous' (no dates, so it is
                    unknown which came later).
  orphan record     a qualifying or uncertain record with a usable point that ties to no home. Homes within NEAR_FT
                    (100 ft) of one are 'ambiguous'. Neighbours of tied wells stay negatives (hard negatives stay in).
  label             'well' if tied to a qualifying record (no conflict); 'ambiguous' as above; otherwise 'public'
                    ("no well record": noisy, since many wells have no record in this layer).
  excluded          the home types Gaston and Mecklenburg leave out: types APT, MFR, MHP; townhouses and condos; parcels
                    with 3 or more homes; parcels not improved on the tax roll; homes built 2024 or later. Excluded
                    homes are still scored, just not used to train or test.
  multi-record PINs a parcel with several records is tied to all of them; every home on it gets the same label.

Sensitivity versions (also fixed in advance): broad (springs and blank-type records count as wells), muni_public
(homes tied only to Municipal/Community records count as public), near100_pos (homes within 100 ft of an orphan
qualifying record count as wells), pin_only (ties by parcel number only, no geocoded points), no_snapshot (retired PINs
are not looked up in old parcel snapshots), alltypes (no home-type exclusions), lsl_dropped (well homes whose parcel is in Asheville Water's public service-line inventory are moved to
'ambiguous': wells that may since have been connected to city water).

Writes BUNC_DIR/labels.parquet, BUNC_DIR/labels_<variant>.parquet (PRIVATE, house-level) and
BUNC_DIR/labels_summary.json (aggregate counts only). Prints aggregates only.

Usage:
    python labels_buncombe.py BUNC_DIR
"""
import json
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree

QUALIFY_TYPES = {"individual well", "shared well"}
NON_PRIVATE_TYPES = {"municipal", "community well"}
UNCERTAIN_TYPES = {"spring", ""}
OTHER_TYPES = {"livestock well"}
MIN_SCORE = 90
NEAR_FT = 100
LABEL_DUSE = {"SFR", "DW", "SW", "MOD"}
CONDO_CLASS, TOWNHOUSE_CLASS = {"120"}, {"121"}
CONDO_STYLES, TOWNHOUSE_STYLES = {"CONDO"}, {"TOWNHOUSE"}
MAX_HOMES_PER_PARCEL = 2
NEW_BUILD_YEAR = 2024


def norm_type(t):
    return pd.Series(t).fillna("").astype(str).str.strip().str.lower()


def well_class(w, qualify=QUALIFY_TYPES, uncertain=UNCERTAIN_TYPES):
    """'qualifying', 'nonprivate', 'uncertain' or 'other' for every record. Unknown new types are 'uncertain'."""
    t = norm_type(w.USER_well_type).values
    q = np.isin(t, list(qualify))
    npv = np.isin(t, list(NON_PRIVATE_TYPES)) & ~q
    o = np.isin(t, list(OTHER_TYPES)) & ~q
    u = ~q & ~npv & ~o & (np.isin(t, list(uncertain)) | ~np.isin(t, list(QUALIFY_TYPES | NON_PRIVATE_TYPES
                                                                       | UNCERTAIN_TYPES | OTHER_TYPES)))
    return np.select([q, npv, u], ["qualifying", "nonprivate", "uncertain"], "other")


def norm_pin(s):
    """15-digit parcel PIN; 10-digit numbers get the base extension '00000'; anything else is kept as is."""
    s = pd.Series(s).fillna("").astype(str).str.strip()
    return s.where(s.str.len() != 10, s + "00000")


def usable_point(w):
    """Geocode-quality cutoff: matched records with Score >= MIN_SCORE and a non-empty point."""
    ok = (w.Status.fillna("") == "M").values & (pd.to_numeric(w.Score, errors="coerce").fillna(0) >= MIN_SCORE).values
    return ok & w.geometry.notna().values & ~w.geometry.is_empty.fillna(True).values


def old_outline_ties(homes, retired):
    """Retired PIN -> the current parcels whose homes (address points) lie inside its old outline.
    Returns (single, multi): PINs whose homes sit on exactly one current parcel, and PINs whose homes span 2+."""
    if retired is None or len(retired) == 0:
        return {}, {}
    hj = gpd.sjoin(homes[["AKPAR", "geometry"]], retired[["PIN", "geometry"]], how="inner", predicate="within")
    keys = hj.dropna(subset=["AKPAR"]).groupby("PIN").AKPAR.apply(set)
    return ({p: k for p, k in keys.items() if len(k) == 1}, {p: k for p, k in keys.items() if len(k) > 1})


def tie_records(homes, parcels, wells, use_points=True, retired=None):
    """Per class: the parcel PINs its records tie to, the parcels of homes left ambiguous by a retired PIN whose old
    outline spans several current parcels, the orphan records (usable point, no home) and counts."""
    w = wells.copy()
    w["pin15"] = norm_pin(w.USER_parcel_num).values
    w["pt_ok"] = usable_point(w) if use_points else np.zeros(len(w), dtype=bool)
    pts = w[w.pt_ok]
    inside = gpd.sjoin(pts[["geometry"]], parcels[["pinnum", "geometry"]], how="left", predicate="within")
    in_pin = inside.groupby(level=0).pinnum.apply(lambda s: set(s.dropna()))
    home_keys = set(homes.AKPAR.dropna())
    current = set(parcels.pinnum)
    single, multi = old_outline_ties(homes, retired)
    ties, multis, orphans, unplaced, via_old = {}, {}, {}, {}, {}
    for cls in ["qualifying", "uncertain", "nonprivate"]:
        sub = w[w.cls == cls]
        base_sets = [({p} if p else set()) | in_pin.get(i, set()) for i, p in zip(sub.index, sub.pin15)]
        old_sets = [single.get(p, set()) if p not in current else set() for p in sub.pin15]
        pin_sets = [a | b for a, b in zip(base_sets, old_sets)]
        tied = np.array([bool(s & home_keys) for s in pin_sets], dtype=bool)
        tied_before = np.array([bool(s & home_keys) for s in base_sets], dtype=bool)
        multi_sets = [multi.get(p, set()) if (p not in current and not t) else set()
                      for p, t in zip(sub.pin15, tied)]
        has_multi = np.array([bool(m) for m in multi_sets], dtype=bool)
        ties[cls] = set().union(*pin_sets) if pin_sets else set()
        multis[cls] = set().union(*multi_sets) if multi_sets else set()
        orphans[cls] = sub[~tied & ~has_multi & sub.pt_ok.values]
        unplaced[cls] = int((~tied & ~has_multi & ~sub.pt_ok.values).sum())
        via_old[cls] = {"tied_by_old_outline": int((tied & ~tied_before).sum()),
                        "old_outline_spans_several_parcels": int(has_multi.sum())}
    return ties, multis, orphans, unplaced, via_old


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
    cls = h.Class.fillna("").values
    st = h["style"].fillna("").values
    ex = ~h.DUSE.isin(LABEL_DUSE).values
    ex |= np.isin(cls, list(CONDO_CLASS | TOWNHOUSE_CLASS)) | np.isin(st, list(CONDO_STYLES | TOWNHOUSE_STYLES))
    ex |= (h.Improved.fillna("") == "N").values | (h.YEARBLT >= NEW_BUILD_YEAR).values
    per_parcel = h.groupby("AKPAR").AKPAR.transform("size")
    ex |= (h.AKPAR.notna() & (per_parcel > MAX_HOMES_PER_PARCEL)).values
    return ex


def build(homes, parcels, wells, qualify=QUALIFY_TYPES, uncertain=UNCERTAIN_TYPES, near_positive=False,
          rules="default", use_points=True, nonprivate_public=False, drop_pins=frozenset(), retired=None):
    w = wells.copy()
    w["cls"] = well_class(w, qualify, uncertain)
    ties, multis, orphans, unplaced, via_old = tie_records(homes, parcels, w, use_points, retired)
    keys = homes.AKPAR.values

    def tied(cls, d=ties):
        s = d[cls]
        return np.array([k in s for k in keys], dtype=bool)

    pg = parcels.drop_duplicates("pinnum").set_index("pinnum").geometry
    geom = gpd.GeoSeries(np.where(homes.AKPAR.isin(pg.index), homes.AKPAR.map(pg).values, homes.geometry.values),
                         crs=homes.crs, index=homes.index)
    t_q, t_u, t_n = tied("qualifying"), tied("uncertain"), tied("nonprivate")
    m_any = tied("qualifying", multis) | tied("uncertain", multis) | tied("nonprivate", multis)
    near_q = near_any(geom, orphans["qualifying"], NEAR_FT)
    near_u = near_any(geom, orphans["uncertain"], NEAR_FT)
    conflict = t_q & t_n
    dropped = t_q & homes.AKPAR.isin(drop_pins).values
    pos = (t_q & ~conflict & ~dropped) | (near_positive & near_q & ~t_u & ~t_n & ~t_q)
    amb_n = t_n & ~t_q & ~t_u & ~near_q & ~near_u & ~m_any
    amb = ~pos & (t_q | t_u | t_n | near_q | near_u | m_any)
    if nonprivate_public:
        amb &= ~amb_n
    out = pd.DataFrame(index=homes.index)
    lab = np.select([pos, amb], ["well", "ambiguous"], "public")
    out["label"] = np.where(excluded_homes(homes, rules), "excluded", lab)
    out["label_before_exclusion"] = lab
    out["y_well"] = np.select([out.label == "well", out.label == "public"], [1, 0], -1)
    out["tied_qualifying"] = t_q
    out["tied_nonprivate"] = t_n
    out["conflict"] = conflict
    stats = {"records_by_class": {k: int(v) for k, v in w.cls.value_counts().items()},
             "records_with_usable_point": int(usable_point(w).sum()),
             "records_tied_to_a_home": {c: int((w.cls == c).sum() - len(orphans[c]) - unplaced[c]
                                               - via_old[c]["old_outline_spans_several_parcels"]) for c in orphans},
             "retired_pin_records": via_old,
             "orphan_records_with_point": {c: int(len(v)) for c, v in orphans.items()},
             "unplaced_records_no_point_no_home_pin": unplaced,
             "homes_tied_qualifying": int(t_q.sum()), "homes_conflict_qualifying_and_nonprivate": int(conflict.sum())}
    return out, stats


def asheville_lsl_pins(B):
    p = f"{B}/raw/lsl/lsl.parquet"
    if not os.path.exists(p):
        return None
    lsl = pd.read_parquet(p, columns=["parcel_num"])
    return frozenset(norm_pin(lsl.parcel_num).replace("", np.nan).dropna())


def variants(B):
    v = {"broad": dict(qualify=QUALIFY_TYPES | {"spring", ""}, uncertain=set()),
         "muni_public": dict(nonprivate_public=True),
         "near100_pos": dict(near_positive=True),
         "pin_only": dict(use_points=False),
         "no_snapshot": dict(use_snapshot=False),
         "alltypes": dict(rules="alltypes")}
    pins = asheville_lsl_pins(B)
    if pins is not None:
        v["lsl_dropped"] = dict(drop_pins=pins)
    return v


def load(B):
    homes = gpd.read_parquet(f"{B}/homes.parquet")
    parcels = gpd.read_parquet(f"{B}/raw/parcels/parcels.parquet")[["pinnum", "geometry"]]
    parcels = parcels[parcels.geometry.notna()].copy()
    parcels["geometry"] = parcels.geometry.make_valid()
    wells = gpd.read_parquet(f"{B}/wells_buncombe.parquet").to_crs(2264)
    rp = f"{B}/raw/retired_parcels/retired_parcels.parquet"
    retired = gpd.read_parquet(rp) if os.path.exists(rp) else None
    if retired is not None:   # one outline per PIN: the oldest snapshot that has it
        retired = retired.sort_values("snapshot").drop_duplicates("PIN")
    return homes, parcels, wells, retired


def run(homes, parcels, wells, retired, use_snapshot=True, **kw):
    return build(homes, parcels, wells, retired=retired if use_snapshot else None, **kw)


def coverage_tables(lab, homes):
    """Share of labeled homes with a well record by year built: all labeled homes, and homes in WellCheck's
    'likely_well' group (outside every service area and outside town limits, where most homes are on wells).
    A jump in the second row shows when the record series starts covering new wells."""
    t = lab[lab.y_well >= 0].join(homes[["YEARBLT", "group"]])
    t["yb"] = t.YEARBLT.where(t.YEARBLT > 0)
    bins = [0, 1950, 1960, 1970, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024]
    t["built"] = pd.cut(t.yb, bins, right=False)
    out = {}
    for name, m in {"all_labeled": np.ones(len(t), bool), "likely_well_group": (t.group == "likely_well").values}.items():
        g = t[m].groupby("built", observed=False).y_well.agg(["size", "mean"])
        out[name] = {str(k): {"homes": int(r["size"]), "share_with_record": round(float(r["mean"]), 4)
                              if r["size"] else None} for k, r in g.iterrows()}
        yr = t[m & (t.yb >= 1975) & (t.yb <= 2023)].groupby("yb").y_well.agg(["size", "mean"])
        out[name + "_by_year"] = {int(k): {"homes": int(r["size"]), "share_with_record": round(float(r["mean"]), 3)}
                                  for k, r in yr.iterrows()}
    return out


def record_profile(wells, parcels, retired):
    """Aggregate description of the well layer itself (types, geocoder status, parcel numbers)."""
    t = wells.USER_well_type.fillna("").str.strip().replace("", "(blank)")
    pin = norm_pin(wells.USER_parcel_num)
    cur = set(parcels.pinnum)
    gone = pin[(pin != "") & ~pin.isin(cur)]
    prof = {"records": int(len(wells)),
            "by_type": {k: int(v) for k, v in t.value_counts().items()},
            "by_geocode_status": {k: int(v) for k, v in wells.Status.fillna("").value_counts().items()},
            "geocode_score_100": int((pd.to_numeric(wells.Score, errors="coerce") == 100).sum()),
            "with_point": int(wells.geometry.notna().sum()),
            "with_parcel_number": int((pin != "").sum()),
            "parcel_number_not_a_current_parcel": int(len(gone)),
            "distinct_retired_parcel_numbers": int(gone.nunique())}
    if retired is not None:
        prof["retired_parcel_numbers_found_in_snapshot"] = {str(k): int(v) for k, v in
                                                            retired.snapshot.value_counts().sort_index().items()}
    return prof


def main():
    B = sys.argv[1]
    homes, parcels, wells, retired = load(B)
    lab, stats = run(homes, parcels, wells, retired)
    lab.to_parquet(f"{B}/labels.parquet")
    print("records:", json.dumps(stats))
    print("labels:", lab.label.value_counts().to_dict())
    print("before exclusions:", lab.label_before_exclusion.value_counts().to_dict())
    t = lab.join(homes[["group", "in_service_area", "unincorporated", "YEARBLT"]])
    print("labeled by WellCheck group:", t[t.y_well >= 0].groupby(["group", "label"]).size().to_dict())
    print("wells inside an EPA service area:", int(t[(t.y_well == 1) & t.in_service_area].shape[0]),
          "of", int((t.y_well == 1).sum()))
    cov = coverage_tables(lab, homes)
    print("share of labeled homes with a well record, by year built (likely-well group, then all labeled):")
    for name in ["likely_well_group", "all_labeled"]:
        print(" ", name, {k: v["share_with_record"] for k, v in cov[name].items()})
    print("  likely-well group by single year 1975-2023 [homes, share]:",
          {k: [v["homes"], v["share_with_record"]] for k, v in cov["likely_well_group_by_year"].items()})
    summary = {"well_records": stats, "label_counts": {k: int(v) for k, v in lab.label.value_counts().items()},
               "record_coverage_by_year_built": cov, "record_profile": record_profile(wells, parcels, retired)}
    print("record profile:", json.dumps(summary["record_profile"]))
    pins = asheville_lsl_pins(B)
    if pins is not None:
        well = lab.y_well == 1
        conn = homes.AKPAR.isin(pins)
        summary["asheville_water_service_line_check"] = {
            "inventory_parcels": len(pins), "labeled_well_homes": int(well.sum()),
            "labeled_well_homes_on_a_parcel_in_the_inventory": int((well & conn).sum()),
            "labeled_public_homes_on_a_parcel_in_the_inventory": int(((lab.y_well == 0) & conn).sum())}
        print("Asheville Water service-line check:", summary["asheville_water_service_line_check"])
    for tag, kw in variants(B).items():
        alt, s = run(homes, parcels, wells, retired, **kw)
        alt.to_parquet(f"{B}/labels_{tag}.parquet")
        print(f"{tag}:", alt.label.value_counts().to_dict())
        summary.setdefault("variants", {})[tag] = {k: int(v) for k, v in alt.label.value_counts().items()}
    json.dump(summary, open(f"{B}/labels_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()

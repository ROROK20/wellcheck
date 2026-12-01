"""House-level labels for Mecklenburg County, NC from the county's permitted private-well layer (REAL well records).

Source: Mecklenburg County Groundwater & Wastewater Services, PrivateWells FeatureServer layer 0 (see LABEL_SOURCES.md).
Fields used: Well_Use, Well_Type, Well_Status, application_type, WELL_PARCEL (parcel id) and the point location.
The layer has no permit date.

Rules (fixed before any model was run on Mecklenburg; the numbers are printed, not tuned):
  qualifying well   Well_Use 'Drinking Water'; Well_Type not 'PUB' (a public-supply well) or 'MON' (monitoring);
                    application_type not 'Abandoned'/'Abandonment' (abandonment records); Well_Status 'Active' or
                    'Unknown' (not marked abandoned, denied, expired or inactive).
  uncertain well    any other drinking-water record that is not marked abandoned or denied: status 'Inactive',
                    'Temporary Abandoned' or 'Permit Expired', or type PUB/MON.
  tie to a home     the well's WELL_PARCEL equals the home's parcel id (the parcel its address point falls in, or the
                    address point's own parent parcel), or the well point lies inside the home's parcel.
  orphan well       a qualifying or uncertain well tied to no home that way (e.g. parcel renumbered, point on a
                    road). Homes within NEAR_FT (100 ft) of an orphan well are 'ambiguous'. Neighbours of wells
                    that are tied to a home are NOT dropped: they stay negatives, so hard negatives stay in the test.
  label             'well' if tied to a qualifying well; 'ambiguous' if tied only to an uncertain well or near an
                    orphan well; otherwise 'public' (no permitted drinking-water well on record; this side is noisy,
                    because wells drilled before permits were required may never have been recorded).
  excluded          the same home types Gaston leaves out of training and testing, so both tests score the same kind
                    of home: home types APT, MFR, MHP; townhouses, condos and accessory dwellings; parcels with 3 or
                    more homes; parcels vacant on the tax roll; homes built 2024 or later. Excluded homes are still
                    scored by the model, just not used to train or test.

Sensitivity versions (written alongside, also fixed in advance): active_only (only 'Active' qualifies; 'Unknown' is
uncertain), broad (every drinking-water record not marked abandoned or denied qualifies, including PUB/MON types),
near100_pos (homes within 100 ft of an orphan well count as wells), alltypes (no home-type exclusions).

Writes MECK_DIR/labels.parquet and MECK_DIR/labels_<variant>.parquet (PRIVATE, house-level). Prints aggregates only.

Usage:
    python labels_meck.py MECK_DIR
"""
import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree

DRINKING = "Drinking Water"
QUALIFY_STATUS = {"Active", "Unknown"}
NEVER_STATUS = {"Permanent Abandoned", "Application Denied"}
ABANDON_APPS = {"Abandoned", "Abandonment"}
NON_PRIVATE_TYPES = {"PUB", "MON"}
NEAR_FT = 100
LABEL_DUSE = {"SFR", "DW", "SW", "MOD"}
EXCLUDE_USE = {"TOWNHOUSE", "CONDO", "ADU"}            # address use (txt_cdeuse)
EXCLUDE_LANDUSE_WORDS = ("TOWN HOUSE", "TOWNHOUSE", "CONDO")  # CAMA land use, as Gaston's parcel-use exclusions
MAX_HOMES_PER_PARCEL = 2
NEW_BUILD_YEAR = 2024


def well_class(w, statuses=QUALIFY_STATUS, non_private=NON_PRIVATE_TYPES):
    """'qualifying', 'uncertain' or 'other' for every well record."""
    dw = (w.Well_Use == DRINKING).values
    gone = (w.application_type.isin(ABANDON_APPS) | w.Well_Status.isin(NEVER_STATUS)).values
    q = dw & ~gone & ~w.Well_Type.isin(non_private).values & w.Well_Status.isin(statuses).values
    u = dw & ~gone & ~q
    return np.select([q, u], ["qualifying", "uncertain"], "other")


def tie_wells(homes, parcels, wells):
    """Per well: the parcel ids it ties to (its WELL_PARCEL and the parcel its point falls in).
    Returns (pid_sets_by_class, orphan_points_by_class)."""
    pts = wells[wells.geometry.notna() & ~wells.geometry.is_empty]
    inside = gpd.sjoin(pts[["geometry"]], parcels[["pid", "geometry"]], how="left", predicate="within")
    in_pid = inside.groupby(level=0).pid.apply(lambda s: set(s.dropna()))
    home_keys = set(homes.AKPAR.dropna()) | set(homes.num_parent_parcel.dropna())
    ties, orphans = {}, {}
    for cls in ["qualifying", "uncertain"]:
        sub = wells[wells.cls == cls]
        pid_sets = [({p} if isinstance(p, str) and p else set()) | in_pid.get(i, set())
                    for i, p in zip(sub.index, sub.WELL_PARCEL)]
        ties[cls] = set().union(*pid_sets) if pid_sets else set()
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
    lu = h.landuse_description.fillna("").str.upper()
    ex = ~h.DUSE.isin(LABEL_DUSE).values | h.use_desc.isin(EXCLUDE_USE).values
    ex |= np.logical_or.reduce([lu.str.contains(w, regex=False).values for w in EXCLUDE_LANDUSE_WORDS])
    ex |= (h.vacorimprov == "VAC").values | (h.YEARBLT >= NEW_BUILD_YEAR).values
    per_parcel = h.groupby("AKPAR").AKPAR.transform("size")
    ex |= (h.AKPAR.notna() & (per_parcel > MAX_HOMES_PER_PARCEL)).values
    return ex


def build(homes, parcels, wells, statuses=QUALIFY_STATUS, non_private=NON_PRIVATE_TYPES, near_positive=False,
          rules="default"):
    w = wells.copy()
    w["cls"] = well_class(w, statuses, non_private)
    ties, orphans = tie_wells(homes, parcels, w)
    keys_a, keys_b = homes.AKPAR.values, homes.num_parent_parcel.values

    def tied(cls):
        s = ties[cls]
        return np.array([(a in s) or (b in s) for a, b in zip(keys_a, keys_b)], dtype=bool)

    pg = parcels.drop_duplicates("pid").set_index("pid").geometry
    geom = gpd.GeoSeries(np.where(homes.AKPAR.isin(pg.index), homes.AKPAR.map(pg).values, homes.geometry.values),
                         crs=homes.crs, index=homes.index)
    t_q, t_u = tied("qualifying"), tied("uncertain")
    near_q = near_any(geom, orphans["qualifying"], NEAR_FT)
    near_u = near_any(geom, orphans["uncertain"], NEAR_FT)
    pos = t_q | (near_positive & near_q & ~t_u)
    amb = ~pos & (t_u | near_q | near_u)
    out = pd.DataFrame(index=homes.index)
    lab = np.select([pos, amb], ["well", "ambiguous"], "public")
    out["label"] = np.where(excluded_homes(homes, rules), "excluded", lab)
    out["label_before_exclusion"] = lab
    out["y_well"] = np.select([out.label == "well", out.label == "public"], [1, 0], -1)
    out["tied_qualifying"] = t_q
    w_tied = {c: int(len(w[w.cls == c]) - len(orphans[c])) for c in orphans}
    stats = {"wells_by_class": w.cls.value_counts().to_dict(), "wells_tied_to_a_home": w_tied,
             "orphan_wells": {c: int(len(v)) for c, v in orphans.items()}}
    return out, stats


def well_record_kind(homes, wells):
    """For positive homes: does the tied qualifying record come from a 'New' construction permit or another kind
    (mostly 'Registration' of an existing well)? Used only to locate the permit-program start year."""
    w = wells.copy(); w["cls"] = well_class(w)
    q = w[w.cls == "qualifying"]
    new_pids = set(q.loc[q.application_type == "New", "WELL_PARCEL"].dropna())
    return homes.AKPAR.isin(new_pids) | homes.num_parent_parcel.isin(new_pids)


VARIANTS = {"active_only": dict(statuses={"Active"}),
            "broad": dict(statuses={"Active", "Unknown", "Inactive", "Temporary Abandoned", "Permit Expired"},
                          non_private=set()),
            "near100_pos": dict(near_positive=True),
            "alltypes": dict(rules="alltypes")}


def load(M):
    homes = gpd.read_parquet(f"{M}/homes.parquet")
    parcels = gpd.read_parquet(f"{M}/raw/parcels_cama/parcels.parquet")[["pid", "geometry"]]
    parcels = parcels[parcels.geometry.notna()].copy()
    parcels["geometry"] = parcels.geometry.make_valid()
    wells = gpd.read_parquet(f"{M}/raw/wells/wells.parquet").to_crs(2264)
    return homes, parcels, wells


def main():
    M = sys.argv[1]
    homes, parcels, wells = load(M)
    lab, stats = build(homes, parcels, wells)
    lab.to_parquet(f"{M}/labels.parquet")
    print("wells:", json.dumps(stats))
    print("labels:", lab.label.value_counts().to_dict())
    print("before exclusions:", lab.label_before_exclusion.value_counts().to_dict())
    t = lab.join(homes[["group", "in_service_area", "unincorporated", "YEARBLT"]])
    print("labeled by WellCheck group:", t[t.y_well >= 0].groupby(["group", "label"]).size().to_dict())
    print("wells inside an EPA service area:", int(t[(t.y_well == 1) & t.in_service_area].shape[0]),
          "of", int((t.y_well == 1).sum()))
    # permit-program start: share of well homes whose record is a 'New' construction permit, by year built
    t["new_permit"] = well_record_kind(homes, wells)
    pos = t[t.y_well == 1].copy()
    pos["built"] = pd.cut(pos.YEARBLT.where(pos.YEARBLT > 0), [0, 1960, 1970, 1975, 1980, 1985, 1990, 1995, 2000,
                                                               2005, 2010, 2024], right=False)
    print("well homes by year built: count and share with a 'New' construction permit")
    print(pos.groupby("built", observed=False).new_permit.agg(["size", "mean"]).round(3).to_string())
    yr = pos[(pos.YEARBLT >= 2000) & (pos.YEARBLT <= 2012)].groupby("YEARBLT").new_permit.agg(["size", "mean"])
    print("by single year 2000-2012 (share with a 'New' permit):", {int(k): round(float(v), 2) for k, v in yr["mean"].items()})
    lb = t[t.y_well >= 0]
    print("share of labeled homes that are wells, by year built:",
          lb.groupby(pd.cut(lb.YEARBLT, [0, 1990, 2005, 2024], right=False), observed=False).y_well.mean().round(4).to_dict())
    for tag, kw in VARIANTS.items():
        alt, s = build(homes, parcels, wells, **kw)
        alt.to_parquet(f"{M}/labels_{tag}.parquet")
        print(f"{tag}:", alt.label.value_counts().to_dict())


if __name__ == "__main__":
    main()

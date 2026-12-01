"""Weak house-level labels for WellCheck from openly published utility connection points.

Sources (see LABEL_SOURCES.md):
  * City of Gastonia / Two Rivers Utilities (TRU): water meter points (COG_Water_Meters, SERVICE_TP = 'WAT') and the
    TRU 2024 water service area polygon.
  * City of Belmont: lead service line inventory points (every service connection, published under the federal Lead
    and Copper Rule Revisions).

Rules (fixed before any model was trained; the numbers are printed, not tuned):
  domain_tru  home inside the TRU 2024 water service area, in a place where TRU is the retail water provider
              (Gastonia, Cramerton or unincorporated county; the other towns inside TRU's polygon run their own
              systems: under 15% of their homes have a TRU meter nearby), and NOT inside any other community water
              system polygon (EPA v3), because those homes have public water from another system.
  domain_bel  home in the Town of Belmont or inside Belmont's EPA v3 polygon, NOT inside any other system's polygon.
  evidence    distance from the home's parcel (address point if no parcel) to the nearest connection point of that
              domain's utility.
  label       'public' if the distance is <= POS_FT; 'well' (presumed) if > NEG_FT; otherwise 'ambiguous' (dropped).
  excluded    homes where "no meter nearby" says nothing about the water source, because many homes can share one
              master meter or the meter may not be mapped yet:
                - address home type apartment, multi-family or mobile-home park (DUSE APT, MFR, MHP);
                - parcel use townhouse, apartment complex, mobile home park, Section 42 housing, multiple homes on
                  one parcel, condominium, or vacant on the tax roll (DESC1_DESC);
                - parcels shared by 3 or more homes;
                - homes built 2024 or later.
              Excluded homes are still scored by the model; they are only left out of training and evaluation.
              Revision note: version 1 of these rules lacked the parcel-use and shared-parcel exclusions. Checking
              the largest clusters of presumed wells showed 156 of them were townhomes in one complex (Cramerton
              Village: 0.03-acre lots, a hydrant 195 ft away, no meter inside 300 ft, i.e. a master meter) and 89 were
              homes on a single mobile-home-park parcel. Version 1 results are kept in results.json for comparison.

'well' here means "no public connection on or next to the parcel inside a utility's own service area". It is a
presumption, not a test result. Label noise sources are listed in METHOD.md.

Writes GASTON_DIR/labels.parquet (PRIVATE, house-level: stays in data/). Prints aggregate counts only.

Usage:
    python labels.py GASTON_DIR DATA_DIR RAW_DIR [--sensitivity]
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree

POS_FT = 50
NEG_FT = 300
TRU_PWSID = "NC0136010"
BEL_PWSID = "NC0136015"
TRU_PLACES = {"GASTONIA", "CRAMERTON", "GASTON COUNTY", "COUNTY", "GASTON"}
EXCLUDE_DUSE = {"APT", "MFR", "MHP"}
EXCLUDE_PARCEL_USE = {"Townhouse", "Apt Complex/Multi-Family", "Mobile Home Park", "Section 42 Housing",
                      "Res Multiple Homes", "Vacant"}
MAX_HOMES_PER_PARCEL = 2
NEW_BUILD_YEAR = 2024


def parcel_geometry(homes, parcels):
    """Each home's parcel polygon, or its address point where no parcel matched."""
    p = parcels[["AKPAR", "geometry"]].drop_duplicates("AKPAR").copy()
    p["geometry"] = p.geometry.make_valid()
    pg = homes[["AKPAR"]].merge(p, on="AKPAR", how="left")["geometry"].values
    return gpd.GeoSeries(np.where(pd.isna(pg), homes.geometry.values, pg), crs=homes.crs, index=homes.index)


def nearest_distance(geoms, points):
    tree = STRtree(points.values)
    idx = tree.nearest(geoms.values)
    return np.asarray(geoms.distance(gpd.GeoSeries(points.values[idx], crs=geoms.crs, index=geoms.index)))


def inside_other_system(homes, cws, own_pwsid):
    other = cws[cws.PWSID != own_pwsid]
    j = gpd.sjoin(homes[["geometry"]], other[["geometry"]], predicate="within")
    return homes.index.isin(j.index)


def label_from_distance(d, pos_ft=POS_FT, neg_ft=NEG_FT):
    return np.select([d <= pos_ft, d > neg_ft], ["public", "well"], "ambiguous")


def master_meter_prone(homes, rules="v2"):
    """Homes whose water connection may be a shared or unmapped meter (see the module docstring)."""
    ex = homes.DUSE.isin(EXCLUDE_DUSE).values | (homes.YEARBLT >= NEW_BUILD_YEAR).values
    if rules == "v2":
        desc = homes.DESC1_DESC.fillna("")
        ex |= desc.isin(EXCLUDE_PARCEL_USE).values | desc.str.contains("condo", case=False).values
        per_parcel = homes.groupby("AKPAR").AKPAR.transform("size")
        ex |= (homes.AKPAR.notna() & (per_parcel > MAX_HOMES_PER_PARCEL)).values
    return ex


def build(homes, parcels, cws, tru_area, meters, servicelines, pos_ft=POS_FT, neg_ft=NEG_FT, rules="v2"):
    h = homes
    geom = parcel_geometry(h, parcels)
    wat = meters[(meters.SERVICE_TP == "WAT") & meters.geometry.notna() & ~meters.geometry.is_empty].geometry
    sl = servicelines[servicelines.geometry.notna() & ~servicelines.geometry.is_empty].geometry
    bel_poly = cws[cws.PWSID == BEL_PWSID].union_all()

    out = pd.DataFrame(index=h.index)
    in_tru = np.asarray(h.within(tru_area))
    dom_tru = in_tru & h.JURISDICT.isin(TRU_PLACES).values & ~inside_other_system(h, cws, TRU_PWSID)
    in_bel = np.asarray(h.within(bel_poly)) | (h.JURISDICT == "BELMONT").values
    dom_bel = in_bel & ~inside_other_system(h, cws, BEL_PWSID) & ~dom_tru
    out["domain"] = np.select([dom_tru, dom_bel], ["TRU", "Belmont"], "none")
    d = np.full(len(h), np.nan)
    d[dom_tru] = nearest_distance(geom[dom_tru], wat)
    d[dom_bel] = nearest_distance(geom[dom_bel], sl)
    out["dist_connection_ft"] = d
    lab = np.where(out.domain == "none", "unlabeled", label_from_distance(np.nan_to_num(d, nan=-1), pos_ft, neg_ft))
    excluded = master_meter_prone(h, rules)
    out["label"] = np.where((out.domain != "none") & excluded, "excluded", lab)
    out["y_well"] = np.select([out.label == "well", out.label == "public"], [1, 0], -1)
    return out


def load(G, D, RAW):
    homes = gpd.read_parquet(f"{G}/homes.parquet")
    parcels = gpd.read_parquet(f"{G}/parcels.parquet")
    cws = gpd.read_file(f"{D}/gaston_cws_service_areas.geojson").to_crs(2264)
    cws["geometry"] = cws.geometry.make_valid()
    tru = gpd.read_file(f"{RAW}/gastonia_tru_area/tru_water_area_2024.geojson").to_crs(2264).geometry.make_valid().union_all()
    meters = gpd.read_file(f"{RAW}/gastonia_meters/meters.geojson").to_crs(2264)
    sl = gpd.read_file(f"{RAW}/belmont_servicelines/servicelines.geojson").to_crs(2264)
    return homes, parcels, cws, tru, meters, sl


def summary(lab, homes):
    t = lab.join(homes[["group"]])
    return {
        "by_domain_label": {f"{k[0]}|{k[1]}": int(v) for k, v in t.groupby(["domain", "label"]).size().items()},
        "labeled_by_group": {f"{k[0]}|{k[1]}": int(v) for k, v in
                             t[t.y_well >= 0].groupby(["group", "label"]).size().items()},
    }


def main():
    G, D, RAW = sys.argv[1:4]
    homes, parcels, cws, tru, meters, sl = load(G, D, RAW)
    lab = build(homes, parcels, cws, tru, meters, sl)
    lab.to_parquet(f"{G}/labels.parquet")
    s = summary(lab, homes)
    for k, v in s.items():
        print(k); [print("  ", a, b) for a, b in v.items()]
    if "--sensitivity" in sys.argv:
        variants = {f"pos{p}_neg{n}": dict(pos_ft=p, neg_ft=n) for p, n in [(25, 300), (50, 150), (50, 500), (100, 300)]}
        variants["v1rules"] = dict(rules="v1")
        for tag, kw in variants.items():
            alt = build(homes, parcels, cws, tru, meters, sl, **kw)
            alt.to_parquet(f"{G}/labels_{tag}.parquet")
            print(f"{tag}:", alt.label.value_counts().to_dict())
        # stricter domain: drop homes within 1,500 ft of another system's polygon (provider less certain there)
        others = cws[~cws.PWSID.isin([TRU_PWSID, BEL_PWSID])].union_all().buffer(1500)
        near = np.asarray(homes.within(others))
        strict = lab.copy()
        strict.loc[near & (strict.domain != "none"), ["label", "y_well"]] = ["excluded", -1]
        strict.to_parquet(f"{G}/labels_strictdomain.parquet")
        print("strictdomain:", strict.label.value_counts().to_dict())


if __name__ == "__main__":
    main()

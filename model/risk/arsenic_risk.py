"""WellCheck "Rank" step: a neighborhood arsenic risk score for every Gaston home, tested against the county's current
targeting method (mail every parcel within 1,000 ft of a well with an elevated arsenic result).

PRIVATE inputs and outputs: tested-well locations, results and each home's risk stay under data/ (git-ignored).
Only aggregate numbers go to the public JSON, with counts of 1-4 hidden (suppress_risk.py).

THE SCORE (simple and explainable)
  risk(home) = (sum_i w_i * over_i + m * p0) / (sum_i w_i + m)
  over_i  = 1 if tested well i ever had arsenic above 0.010 mg/L, else 0
  w_i     = exp(-d_i^2 / (2 h^2)), d_i = distance from the home to well i (Gaussian kernel, cut at 4 h)
  p0      = share of all tested wells over the limit; m = prior strength in "wells' worth" of the county rate
  So a home with many nearby tested wells gets the local share over the limit; a home with few or none stays near
  the county rate (this is the minimum-neighbor rule, done smoothly). h and m are chosen by cross-validation on the
  training period only. Priority for outreach = risk x p_well (chance the home is on a well AND its well is over).

VALIDATION (design fixed in this file before any result was computed; see DESIGN below)
  Train on wells tested 2009-2013 (labels from 2009-2013 results only). Test on Gaston wells whose FIRST arsenic test
  was 2014-2018, dropping any within 50 ft of a training well (likely the same well under another address).
  (a) AUC of the risk score for "over 0.010" among held-out wells, against two versions of the county's rule
      (inside a 1,000-ft buffer; distance to the nearest training-period elevated well).
  (b) Equal mailing size: the buffer method mails N homes (homes on parcels touching a 1,000-ft buffer around each
      training-period well over 0.010); WellCheck mails the top N homes by risk x p_well, and by risk alone. Same for
      the buffer restricted to likely-well homes (model's predicted wells). Count held-out over-limit wells reached
      and how many listed homes are likely on city water. 500 and 2,000 ft buffers as a sensitivity check.
  Intervals: bootstrap over block groups (2,000 resamples).
  Secondary outcome (more positives, same score): held-out wells with arsenic at or above 0.005 mg/L.
  Only 2009-2018 tests carry a location (2019+ rows have no address or coordinates), so no later test is possible.

Usage:
  python arsenic_risk.py PWQD_NC.parquet GASTON_DIR COUNTIES_ZIP OUT_PUBLIC_JSON [--bg-json PATH]
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arsenic_wells as aw  # noqa: E402
from suppress_risk import diff, frac, leaks, suppress  # noqa: E402

# ----------------------------------------------------------------------------------------------------------------
# DESIGN: fixed before computing any validation result. Do not tune these after looking at held-out numbers.
DESIGN = {
    "train_years": [2009, 2013],
    "test_years": [2014, 2018],
    "same_well_ft": 50.0,             # held-out well this close to a training well = possibly the same well: dropped
    "h_grid_ft": [1000, 2000, 3000, 5000, 8000, 12000, 20000],
    "m_grid": [1, 3, 10, 30],
    "cv_folds": 10, "cv_repeats": 5, "seed": 20261202,
    "cv_criterion": "mean log loss of out-of-fold predictions (random folds over training-period wells)",
    "trunc_bandwidths": 4.0,
    "radii_ft": [500, 1000, 2000],    # 1000 = the county's method (primary); 500 and 2000 = sensitivity
    "primary_radius_ft": 1000,
    "secondary_threshold_mg_L": 0.005,
    "n_boot": 2000,
    "yearblt_bins": [1969, 1989],     # built <=1969, 1970-1989, 1990+, unknown
    "yearblt_rule": "add YEARBLT bins only if they cut cross-validated log loss by at least 1% (training period)",
    "bg_min_tested_wells": 5,
    "likely_well": "model's predicted wells (home_scores.pred_well)",
    "geology": "not used (see README)",
}
# ----------------------------------------------------------------------------------------------------------------


def pairs_within(q_xy, t_xy, rmax, chunk=20000):
    """All (query, train, distance) pairs closer than rmax, in chunks of queries."""
    tt = cKDTree(t_xy)
    I, J, D = [], [], []
    for s in range(0, len(q_xy), chunk):
        r = cKDTree(q_xy[s:s + chunk]).sparse_distance_matrix(tt, rmax, output_type="ndarray")
        I.append(r["i"] + s); J.append(r["j"]); D.append(r["v"])
    return np.concatenate(I), np.concatenate(J), np.concatenate(D)


def kernel_sums(t_xy, t_y, q_xy, h, trunc=DESIGN["trunc_bandwidths"]):
    if len(t_xy) == 0:
        return np.zeros(len(q_xy)), np.zeros(len(q_xy))
    sw = np.zeros(len(q_xy)); swy = np.zeros(len(q_xy))
    for s in range(0, len(q_xy), 20000):   # chunk to keep memory flat for 100k+ homes
        i, j, d = pairs_within(q_xy[s:s + 20000], t_xy, trunc * h)
        w = np.exp(-0.5 * (d / h) ** 2)
        sw[s:s + 20000] = np.bincount(i, w, minlength=len(q_xy[s:s + 20000]))
        swy[s:s + 20000] = np.bincount(i, w * t_y[j], minlength=len(q_xy[s:s + 20000]))
    return sw, swy


def kernel_risk(t_xy, t_y, q_xy, h, m, p0=None):
    """Smoothed share of nearby tested wells over the limit, shrunk toward p0 by m wells' worth. Returns (risk, sum_w)."""
    t_y = np.asarray(t_y, float)
    p0 = float(t_y.mean()) if p0 is None else p0
    sw, swy = kernel_sums(np.asarray(t_xy, float), t_y, np.asarray(q_xy, float), h)
    return (swy + m * p0) / (sw + m), sw


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fold_ids(n, folds, repeats, seed):
    rng = np.random.default_rng(seed)
    return [rng.permutation(np.arange(n) % folds) for _ in range(repeats)]


def cv_kernel(xy, y, h_grid, m_grid, folds, repeats, seed, trunc=DESIGN["trunc_bandwidths"]):
    """Out-of-fold kernel risk for every (h, m) on the grid. Returns (table, best, oof_best list per repeat)."""
    y = np.asarray(y, float); xy = np.asarray(xy, float)
    F = fold_ids(len(y), folds, repeats, seed)
    rows, oof = [], {}
    for h in h_grid:
        i, j, d = pairs_within(xy, xy, trunc * h)
        w = np.exp(-0.5 * (d / h) ** 2)
        for r, f in enumerate(F):
            keep = f[i] != f[j]
            sw = np.bincount(i[keep], w[keep], minlength=len(y))
            swy = np.bincount(i[keep], w[keep] * y[j[keep]], minlength=len(y))
            p0_fold = np.array([y[f != k].mean() for k in range(folds)])
            p0 = p0_fold[f]
            for m in m_grid:
                p = (swy + m * p0) / (sw + m)
                auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
                rows.append({"h_ft": h, "m": m, "repeat": r, "log_loss": log_loss(y, p), "auc": auc})
                oof[(h, m, r)] = p
    tab = pd.DataFrame(rows).groupby(["h_ft", "m"]).agg(log_loss=("log_loss", "mean"), auc=("auc", "mean")).reset_index()
    base = log_loss(y, np.full(len(y), y.mean()))
    best = tab.loc[tab.log_loss.idxmin()]
    best = {"h_ft": int(best.h_ft), "m": int(best.m), "log_loss": round(float(best.log_loss), 5),
            "auc": round(float(best.auc), 4), "log_loss_county_rate_only": round(base, 5)}
    oof_best = [oof[(best["h_ft"], best["m"], r)] for r in range(repeats)]
    return tab, best, oof_best, F


def yearblt_bin(yb):
    yb = pd.to_numeric(yb, errors="coerce")
    lo, hi = DESIGN["yearblt_bins"]
    return np.select([yb.isna(), yb <= lo, yb <= hi], ["unknown", f"<= {lo}", f"{lo + 1}-{hi}"], f">= {hi + 1}")


def yearblt_check(y, oof_best, yb_bins, folds, seed):
    """Does adding house age (YEARBLT bins) to the kernel score lower cross-validated log loss? Training wells only."""
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(y, int)
    X_b = pd.get_dummies(pd.Series(yb_bins)).astype(float).values
    ll_a, ll_b = [], []
    for r, p in enumerate(oof_best):
        x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
        f = fold_ids(len(y), folds, 1, seed + 100 + r)[0]
        pa = np.zeros(len(y)); pb = np.zeros(len(y))
        for k in range(folds):
            tr, te = f != k, f == k
            if y[tr].sum() == 0:
                pa[te] = pb[te] = y[tr].mean(); continue
            pa[te] = LogisticRegression().fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
            Xb = np.c_[x, X_b]
            pb[te] = LogisticRegression().fit(Xb[tr], y[tr]).predict_proba(Xb[te])[:, 1]
        ll_a.append(log_loss(y, pa)); ll_b.append(log_loss(y, pb))
    a, b = float(np.mean(ll_a)), float(np.mean(ll_b))
    gain = (a - b) / a
    return {"wells_used": int(len(y)), "over_limit_wells_used": int(y.sum()),
            "log_loss_kernel_only": round(a, 5), "log_loss_kernel_plus_yearblt": round(b, 5),
            "relative_gain": round(gain, 4), "included": bool(gain >= 0.01)}


def buffer_list(seed_xy, radius_ft, homes, parcels):
    """County method: every home on a parcel that touches a radius_ft buffer around any seed well. Homes without a
    parcel polygon count if their address point is inside the buffer."""
    import geopandas as gpd
    mask = np.zeros(len(homes), bool)
    if len(seed_xy) == 0:
        return mask
    buf = gpd.GeoDataFrame(geometry=gpd.GeoSeries(gpd.points_from_xy(seed_xy[:, 0], seed_xy[:, 1]), crs=2264)
                           .buffer(radius_ft), crs=2264)
    hit = gpd.sjoin(parcels[["AKPAR", "geometry"]], buf, predicate="intersects", how="inner")
    on_parcel = homes.AKPAR.isin(set(hit.AKPAR)).values
    no_parcel = ~homes.AKPAR.isin(set(parcels.AKPAR)).values
    d, _ = cKDTree(seed_xy).query(np.c_[homes.x_ft.values, homes.y_ft.values])
    return on_parcel | (no_parcel & (d <= radius_ft))


def top_n(score, n, ids):
    """Boolean mask of the n highest scores; ties broken by id so the list is reproducible."""
    order = np.lexsort((np.asarray(ids).astype(str), -np.asarray(score, float)))
    mask = np.zeros(len(score), bool); mask[order[:n]] = True
    return mask


def boot_weights(groups, n_boot, seed):
    """Cluster bootstrap: each replicate draws block groups with replacement; returns (unique groups, counts matrix)."""
    g = pd.Index(pd.unique(groups))
    rng = np.random.default_rng(seed)
    C = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=n_boot)
    return g, C


def boot_auc(y, s, groups, n_boot, seed):
    g, C = boot_weights(groups, n_boot, seed)
    gi = g.get_indexer(groups)
    out = []
    for c in C:
        w = c[gi]
        if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0:
            continue
        out.append(roc_auc_score(y, s, sample_weight=w))
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)] if out else None


def boot_auc_diff(y, s1, s2, groups, n_boot, seed):
    g, C = boot_weights(groups, n_boot, seed)
    gi = g.get_indexer(groups)
    out = []
    for c in C:
        w = c[gi]
        if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0:
            continue
        out.append(roc_auc_score(y, s1, sample_weight=w) - roc_auc_score(y, s2, sample_weight=w))
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)] if out else None


def auc_block(y, s, groups, seed):
    y = np.asarray(y, int)
    if y.sum() < 1 or y.sum() == len(y):
        return {"auc": None}
    return {"auc": round(float(roc_auc_score(y, s)), 4), "ci95": boot_auc(y, s, groups, DESIGN["n_boot"], seed)}


def list_stats(mask, homes, ho, groups_seed, tag):
    """What one mailing list reaches. ho: held-out wells matched to homes (home_idx, over, over_sec, bg)."""
    on = mask[ho.home_idx.values]
    pred = homes.pred_well.values; svc = homes.in_service_area.values
    n = int(mask.sum())
    pos = ho.over.values; sec = ho.over_sec.values
    g, C = boot_weights(ho.bg.values, DESIGN["n_boot"], groups_seed)
    gi = g.get_indexer(ho.bg.values)
    cap_g = np.bincount(gi, (on & pos).astype(float), minlength=len(g))
    pos_g = np.bincount(gi, pos.astype(float), minlength=len(g))
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = (C @ cap_g) / (C @ pos_g)
    rates = rates[np.isfinite(rates)]
    ci = [round(float(np.percentile(rates, 2.5)), 4), round(float(np.percentile(rates, 97.5)), 4)] if len(rates) else None
    return {
        "homes_on_list": n,
        "homes_not_predicted_wells": frac((mask & ~pred).sum(), n),
        "homes_inside_service_areas": frac((mask & svc).sum(), n),
        "heldout_over_limit_wells_reached": frac((on & pos).sum(), pos.sum(), link=f"over|{tag}", ci95=ci),
        "heldout_tested_wells_reached": frac(on.sum(), len(ho)),
        "over_limit_share_among_reached_tested_wells": frac((on & pos).sum(), on.sum(), link=f"over|{tag}"),
        "heldout_wells_at_or_above_0.005_reached": frac((on & sec).sum(), sec.sum()),
        "_on": on,   # removed before writing
    }


def diff_ci(on_a, on_b, pos, groups, seed, n_boot=DESIGN["n_boot"]):
    """Cluster-bootstrap 95% intervals for list a vs list b: (1) difference in over-limit wells reached (count), and
    (2) difference in the SHARE of held-out over-limit wells reached. (2) is the steadier one: resampled clusters
    change how many positives there are in total, which widens (1)."""
    g, C = boot_weights(groups, n_boot, seed)
    gi = g.get_indexer(groups)
    pos = np.asarray(pos, bool)
    da = np.bincount(gi, (on_a & pos).astype(float), minlength=len(g)) - \
        np.bincount(gi, (on_b & pos).astype(float), minlength=len(g))
    pg = np.bincount(gi, pos.astype(float), minlength=len(g))
    d = C @ da; tot = C @ pg
    sd = d[tot > 0] / tot[tot > 0]
    share_diff = float(((on_a & pos).sum() - (on_b & pos).sum()) / pos.sum()) if pos.sum() else None
    return {"ci95": [int(np.percentile(d, 2.5)), int(np.percentile(d, 97.5))],
            "share_diff": round(share_diff, 4) if share_diff is not None else None,
            "share_diff_ci95": [round(float(np.percentile(sd, 2.5)), 4), round(float(np.percentile(sd, 97.5)), 4)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pwqd"); ap.add_argument("gaston_dir"); ap.add_argument("counties_zip"); ap.add_argument("out_json")
    ap.add_argument("--bg-json", help="public block-group summary (written only for groups with >= 5 tested wells)")
    a = ap.parse_args()
    import geopandas as gpd
    G = Path(a.gaston_dir); P = G / "risk"; P.mkdir(exist_ok=True)
    seed = DESIGN["seed"]

    # ---------------- data ----------------
    t = pd.read_parquet(a.pwqd)
    homes = gpd.read_parquet(G / "homes.parquet", columns=["ADDRESS_ID", "AKPAR", "x_ft", "y_ft", "YEARBLT", "GEOID20",
                                                           "in_service_area", "group", "geometry"])
    homes = pd.DataFrame(homes.drop(columns="geometry"))
    homes["ADDRESS_ID"] = homes.ADDRESS_ID.astype(str)
    sc = pd.read_parquet(G / "home_scores.parquet")
    assert len(sc) == len(homes), "home_scores must be row-aligned with homes"
    homes["p_well"] = sc.p_well.values; homes["pred_well"] = sc.pred_well.values.astype(bool)
    homes["in_service_area"] = homes.in_service_area.fillna(False).astype(bool)
    addr = pd.read_parquet(G / "address.parquet", columns=["ADDRESS_ID", "HOUSENO", "STNAME", "ZIP"])
    addr["ADDRESS_ID"] = addr.ADDRESS_ID.astype(str)
    parcels = gpd.read_parquet(G / "parcels.parquet", columns=["AKPAR", "geometry"])
    cty = gpd.read_file(f"zip://{a.counties_zip}")
    county = cty[(cty.STATEFP == "37") & (cty.COUNTYFP == "071")].to_crs(2264).geometry.iloc[0]
    blocks = gpd.read_parquet(G / "blocks.parquet", columns=["GEOID20", "geometry"])

    rows, wells, wcounts = aw.build_wells(t, homes[["ADDRESS_ID", "x_ft", "y_ft"]], addr, county)
    rows.to_parquet(P / "tested_well_results.parquet"); wells.to_parquet(P / "tested_well_locations.parquet")
    hidx = pd.Series(np.arange(len(homes)), index=homes.ADDRESS_ID)
    # block group of every in-county well (home's block if matched, else point in block)
    wells["bg"] = wells.ADDRESS_ID.map(homes.set_index("ADDRESS_ID").GEOID20).astype(object)
    miss = wells.bg.isna() & wells.in_county
    if miss.any():
        pts = gpd.GeoDataFrame(wells[miss][[]], geometry=gpd.points_from_xy(wells.x_ft[miss], wells.y_ft[miss]), crs=2264)
        j = gpd.sjoin(pts, blocks, how="left", predicate="within")
        j = j[~j.index.duplicated()]
        wells.loc[miss, "bg"] = j.GEOID20.values
    wells["bg"] = wells.bg.astype(str).str[:12]

    # ---------------- training period ----------------
    tr = aw.summarize(rows, wells, DESIGN["train_years"])
    tr_xy = tr[["x_ft", "y_ft"]].values; tr_y = tr.over.values.astype(float)
    tab, best, oof_best, _ = cv_kernel(tr_xy, tr_y, DESIGN["h_grid_ft"], DESIGN["m_grid"], DESIGN["cv_folds"],
                                       DESIGN["cv_repeats"], seed)
    h, m = best["h_ft"], best["m"]
    # well age check, training wells matched to Gaston homes only
    mt = tr.ADDRESS_ID.notna().values
    yb_tr = yearblt_bin(tr.ADDRESS_ID[mt].map(homes.set_index("ADDRESS_ID").YEARBLT))
    yb = yearblt_check(tr_y[mt], [p[mt] for p in oof_best], yb_tr, DESIGN["cv_folds"], seed)
    if yb["included"]:
        raise SystemExit("YEARBLT rule says include: implement the recalibrated score before reporting (not built).")

    # ---------------- held-out wells ----------------
    first = aw.first_year_any(rows)
    ho_all = aw.summarize(rows, wells, DESIGN["test_years"])
    ho_all = ho_all[ho_all.well_id.map(first) >= DESIGN["test_years"][0]]
    n_ho_region = len(ho_all)
    ho_all = ho_all[ho_all.in_county]
    d_tr, _ = cKDTree(tr_xy).query(ho_all[["x_ft", "y_ft"]].values)
    same = d_tr <= DESIGN["same_well_ft"]
    ho = ho_all[~same].reset_index(drop=True)
    ho["over_sec"] = ho.max_ars >= DESIGN["secondary_threshold_mg_L"]
    ho_xy = ho[["x_ft", "y_ft"]].values

    # scores at held-out wells, from training-period wells only
    ho["risk"], _ = kernel_risk(tr_xy, tr_y, ho_xy, h, m)
    seeds = tr[tr.over][["x_ft", "y_ft"]].values
    ho["d_seed"], _ = cKDTree(seeds).query(ho_xy)
    ho["in_buf"] = ho.d_seed <= DESIGN["primary_radius_ft"]
    y = ho.over.values.astype(int); ys = ho.over_sec.values.astype(int); g = ho.bg.values
    auc = {
        "outcome_over_0.010": {
            "wellcheck_risk": auc_block(y, ho.risk.values, g, seed + 1),
            "county_buffer_1000ft_inside": auc_block(y, ho.in_buf.values.astype(float), g, seed + 2),
            "county_distance_to_nearest_elevated_well": auc_block(y, -ho.d_seed.values, g, seed + 3),
            "risk_minus_distance_auc_ci95": boot_auc_diff(y, ho.risk.values, -ho.d_seed.values, g, DESIGN["n_boot"], seed + 4)
            if 0 < y.sum() < len(y) else None,
        },
        "outcome_at_or_above_0.005": {
            "wellcheck_risk": auc_block(ys, ho.risk.values, g, seed + 5),
            "county_buffer_1000ft_inside": auc_block(ys, ho.in_buf.values.astype(float), g, seed + 6),
            "county_distance_to_nearest_elevated_well": auc_block(ys, -ho.d_seed.values, g, seed + 7),
        },
    }

    # ---------------- head-to-head at equal mailing size ----------------
    home_xy = homes[["x_ft", "y_ft"]].values
    risk_tr, _ = kernel_risk(tr_xy, tr_y, home_xy, h, m)
    pri_tr = risk_tr * homes.p_well.values
    hom = ho[ho.ADDRESS_ID.notna()].copy()
    hom["home_idx"] = hom.ADDRESS_ID.map(hidx).values
    ids = homes.ADDRESS_ID.values
    likely = homes.pred_well.values
    h2h, diffs = {}, {}
    for k, radius in enumerate(DESIGN["radii_ft"]):
        buf = buffer_list(seeds, radius, homes, parcels)
        buf_w = buf & likely
        n_all, n_w = int(buf.sum()), int(buf_w.sum())
        lists = {
            "county_buffer_all_homes": buf,
            "wellcheck_top_n_all_risk_x_pwell": top_n(pri_tr, n_all, ids),
            "wellcheck_top_n_all_risk_only": top_n(risk_tr, n_all, ids),
            "county_buffer_likely_well_homes_only": buf_w,
            "wellcheck_top_n_likely_risk_x_pwell": top_n(pri_tr, n_w, ids),
            "wellcheck_top_n_likely_risk_only": top_n(risk_tr, n_w, ids),
        }
        st = {name: list_stats(msk, homes, hom, seed + 10 + k, f"{radius}|{name}") for name, msk in lists.items()}
        dd = {}
        for wc, base in [("wellcheck_top_n_all_risk_x_pwell", "county_buffer_all_homes"),
                         ("wellcheck_top_n_all_risk_only", "county_buffer_all_homes"),
                         ("wellcheck_top_n_likely_risk_x_pwell", "county_buffer_likely_well_homes_only"),
                         ("wellcheck_top_n_likely_risk_only", "county_buffer_likely_well_homes_only"),
                         ("county_buffer_likely_well_homes_only", "county_buffer_all_homes")]:
            dd[f"{wc}__minus__{base}"] = diff(st[wc]["heldout_over_limit_wells_reached"],
                                              st[base]["heldout_over_limit_wells_reached"],
                                              **diff_ci(st[wc]["_on"], st[base]["_on"], hom.over.values,
                                                        hom.bg.values, seed + 20 + k))
        for v in st.values():
            v.pop("_on")
        h2h[f"radius_{radius}ft"] = {"radius_ft": radius, "lists": st}
        diffs[f"radius_{radius}ft"] = dd

    # ---------------- production score (all located wells, same h and m) ----------------
    allw = aw.summarize(rows, wells, (2009, 2100))
    risk, sw = kernel_risk(allw[["x_ft", "y_ft"]].values, allw.over.values.astype(float), home_xy, h, m)
    out_h = pd.DataFrame({"ADDRESS_ID": homes.ADDRESS_ID.values, "risk": risk, "p_well": homes.p_well.values,
                          "priority": risk * homes.p_well.values, "nearby_tested_wells": sw})
    out_h["rank"] = 0
    order = np.lexsort((out_h.ADDRESS_ID.values, -out_h.priority.values))
    out_h.loc[order, "rank"] = np.arange(1, len(out_h) + 1)
    out_h.to_parquet(P / "home_risk.parquet", index=False)
    p0_all = float(allw.over.mean())
    lw = homes.pred_well.values

    # ---------------- assemble ----------------
    res = {
        "generated": datetime.date.today().isoformat(),
        "what": ("Gaston arsenic risk score (WellCheck 'Rank' step) tested against the county's 1,000-ft buffer "
                 "method on NC DHHS state-lab private-well tests. Aggregate numbers only; counts of 1-4 hidden."),
        "design": DESIGN,
        "data": {
            "well_table": wcounts,
            "training_wells_2009_2013": {"all": int(len(tr)), "in_county": int(tr.in_county.sum()),
                                         "outside_county_within_5km": int((~tr.in_county).sum()),
                                         "over_limit": int(tr.over.sum()),
                                         "over_limit_in_county": int((tr.over & tr.in_county).sum()),
                                         "over_limit_share": round(float(tr.over.mean()), 4)},
            "heldout_wells_first_tested_2014_2018": {
                "in_region": n_ho_region, "in_county": int(len(ho_all)),
                "dropped_within_50ft_of_a_training_well": int(same.sum()),
                "used": int(len(ho)), "over_limit": int(ho.over.sum()),
                "at_or_above_0.005": int(ho.over_sec.sum()),
                "matched_to_a_home": int(len(hom)), "over_limit_matched_to_a_home": int(hom.over.sum()),
                "at_or_above_0.005_matched_to_a_home": int(hom.over_sec.sum()),
                "with_a_new_well_test": int(ho.any_new_well_test.sum()),
                "block_groups": int(pd.Series(g).nunique())},
            "seed_wells_for_buffer_over_limit_2009_2013": int(len(seeds)),
        },
        "cv_training_period": {"chosen": best, "grid": [
            {"h_ft": int(r.h_ft), "m": int(r.m), "log_loss": round(float(r.log_loss), 5), "auc": round(float(r.auc), 4)}
            for r in tab.itertuples()]},
        "well_age_check": yb,
        "auc_heldout_wells": auc,
        "head_to_head_equal_mailing_size": h2h,
        "differences_over_limit_wells_reached": diffs,
        "production_score": {
            "wells_used": int(len(allw)), "over_limit_wells": int(allw.over.sum()),
            "county_rate_p0": round(p0_all, 4), "bandwidth_ft": h, "prior_strength": m,
            "homes_scored": int(len(out_h)),
            "risk_quantiles_likely_well_homes": {str(q): round(float(np.quantile(risk[lw], q)), 4)
                                                 for q in (0.5, 0.75, 0.9, 0.99)},
            "likely_well_homes_with_risk_at_least_2x_county_rate": int((risk[lw] >= 2 * p0_all).sum()),
            "likely_well_homes_with_risk_at_least_5x_county_rate": int((risk[lw] >= 5 * p0_all).sum()),
        },
    }
    priv = P / "results_risk_private.json"
    priv.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    pub = suppress(json.loads(priv.read_text()))
    assert not leaks(pub), leaks(pub)
    Path(a.out_json).write_text(json.dumps(pub, indent=2) + "\n")

    # ---------------- public block-group summary (>= 5 tested wells per reported group) ----------------
    if a.bg_json:
        tested = allw[allw.in_county].groupby("bg").size()
        keep = tested[tested >= DESIGN["bg_min_tested_wells"]].index
        hb = pd.DataFrame({"bg": homes.GEOID20.astype(str).str[:12].values, "risk": risk, "likely": lw})
        hb = hb[hb.likely]
        grp = hb.groupby("bg").agg(likely_well_homes=("risk", "size"), mean_risk=("risk", "mean"))
        bg_rows = []
        for b in sorted(keep):
            r = {"block_group": b, "tested_wells_2009_2018": int(tested[b]),
                 "likely_well_homes": int(grp.likely_well_homes.get(b, 0)),
                 "mean_risk_likely_well_homes": round(float(grp.mean_risk.get(b, np.nan)), 3)
                 if b in grp.index else None}
            bg_rows.append(r)
        bg_out = {"generated": res["generated"],
                  "what": ("Block groups with at least 5 tested wells (2009-2018): count of tested wells, likely-well "
                           "homes and their mean arsenic risk score. No test results, no over-limit counts, no homes."),
                  "county_rate_p0": round(p0_all, 4),
                  "block_groups_reported": len(bg_rows),
                  "block_groups_with_likely_well_homes": int(grp.shape[0]),
                  # share only, rounded to 1% so hidden per-group counts can't be recovered from a total
                  "share_of_likely_well_homes_in_reported_groups":
                      round(sum(r["likely_well_homes"] for r in bg_rows) / int(lw.sum()), 2),
                  "block_groups": bg_rows}
        bg_pub = suppress(bg_out)
        assert not leaks(bg_pub), leaks(bg_pub)
        Path(a.bg_json).write_text(json.dumps(bg_pub, indent=2) + "\n")

    print(json.dumps({k: pub[k] for k in ("data", "auc_heldout_wells")}, indent=1))
    print(json.dumps(pub["cv_training_period"]["chosen"]), json.dumps(pub["well_age_check"]))


if __name__ == "__main__":
    main()

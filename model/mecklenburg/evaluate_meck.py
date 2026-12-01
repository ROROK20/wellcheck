"""Real-label test of the WellCheck well model in Mecklenburg County, NC. Writes AGGREGATE metrics to results_meck.json.

(a) TRANSFER  The final Gaston model (GASTON_DIR/model_lgbm.txt, trained on PRESUMED Gaston labels) applied unchanged,
              with Gaston's deployment cutoff (the F1-maximizing cutoff on Gaston's bg5 out-of-fold predictions).
              Variant 'no_bldg': the same recipe retrained on Gaston without the two building-outline features
              (n_buildings, largest_bldg_sqft), which cannot be built identically here: Gaston's outlines are assessor
              sketch pieces (median 4 per house), Mecklenburg's are roof footprints.
(b) LOCAL     Trained on Mecklenburg's REAL labels with train.py's spatial CV: 5 folds holding out whole 2020 census
              block groups (and 2 km tiles), cutoff picked by an inner spatial split of each training set.
Baselines on exactly the same homes (evaluate.py): EPA block estimate >= 0.5; EPA with its cutoff re-picked on
training homes (Gaston's labeled homes for transfer, the training folds for local); outside every service area;
WellCheck's rule (outside every service area AND unincorporated).

Positive = home tied to a permitted drinking-water well (labels_meck.py). Negative = no permitted well on record:
some negatives are unrecorded older wells, so measured PRECISION IS A LOWER BOUND for every method, and recall on
permitted-well homes is the cleanest number. Cleaner subsets: homes built after permits were required for new wells.

Usage:
    python evaluate_meck.py MECK_DIR GASTON_DIR OUT_JSON [--permit-start-year YEAR]
"""
import argparse
import datetime
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import evaluate  # noqa: E402
import labels_meck  # noqa: E402
from evaluate import cluster_bootstrap, method_table, metrics, predictions  # noqa: E402
from features import FEATURES  # noqa: E402
from train import PARAMS, best_f1_threshold, fit, load_xy, run_cv, tiles  # noqa: E402

BLDG_FEATURES = ("n_buildings", "largest_bldg_sqft")
NO_BLDG = [f for f in FEATURES if f not in BLDG_FEATURES]
STATUTE_YEAR = 2009   # NC law: every new private drinking-water well needs a county permit from July 1, 2008
LABEL_VARIANTS = list(labels_meck.VARIANTS)


def gaston_side(G):
    """Gaston labeled data, the saved final model, its deployment cutoff, and the no_bldg retrain."""
    feats_g, X, y, bg, tl, dom = load_xy(G, "labels.parquet")
    booster = lgb.Booster(model_file=f"{G}/model_lgbm.txt")
    scores = pd.read_parquet(f"{G}/home_scores.parquet")
    drift = float(np.abs(booster.predict(feats_g[FEATURES]) - scores.p_well.values).max())
    cv = pd.read_parquet(f"{G}/cv_predictions.parquet")
    lab = pd.read_parquet(f"{G}/labels.parquet")
    bg5 = cv[cv.scheme == "bg5"]
    thr = best_f1_threshold(lab.y_well.loc[bg5.row].values, bg5.p_model.values)
    assert int((scores.p_well >= thr).sum()) == int(scores.pred_well.sum()), "deployment cutoff does not reproduce"
    print(f"Gaston final model reproduces saved scores (max abs diff {drift:.2e}); deployment cutoff {thr:.4f}")
    cv_nb = run_cv(X[NO_BLDG], y, bg, tl, dom, ["bg5"])
    ys = pd.Series(y, index=X.index)
    thr_nb = best_f1_threshold(ys.loc[cv_nb.row].values, cv_nb.p_model.values)
    model_nb = fit(X[NO_BLDG], y)
    nb_cv_table = metrics(ys.loc[cv_nb.row].values, cv_nb.p_model.values >= cv_nb.thr_model.values, cv_nb.p_model.values)
    epa_share_g = feats_g.epa_well_share.fillna(0.0).loc[X.index].values
    thr_epa = best_f1_threshold(y, epa_share_g)
    return dict(booster=booster, thr=thr, drift=drift, model_nb=model_nb, thr_nb=thr_nb, nb_cv=nb_cv_table,
                thr_epa=thr_epa, X=X, y=y)


def base_table(M, homes, feats):
    cmp_ = pd.read_csv(f"{M}/meck_block_comparison.csv", dtype={"GEOID20": str})
    base = pd.DataFrame(index=homes.index)
    base["epa_share"] = feats.epa_well_share.fillna(0.0)
    base["epa_missing"] = feats.epa_well_share.isna()
    base["rule_outside"] = ~homes.in_service_area.astype(bool)
    base["rule_wellcheck"] = homes.group.eq("likely_well")
    base["inside_service_area"] = homes.in_service_area.astype(bool)
    base["unincorporated"] = homes.unincorporated.astype(bool)
    base["group"] = homes.group
    base["blockgroup"] = homes.GEOID20.str[:12]
    base["split_block"] = homes.GEOID20.map(cmp_.set_index("GEOID20").split_block).fillna(False).astype(bool)
    base["year_built"] = feats.year_built
    return base


def transfer_frame(rows, y, p, thr, base, thr_epa):
    """Same columns as evaluate.predictions(), so evaluate.method_table / cluster_bootstrap apply unchanged."""
    d = pd.DataFrame({"row": rows, "scheme": "transfer", "fold": "transfer", "y": y})
    d["model_score"], d["model_pred"] = p, p >= thr
    s = base.epa_share.loc[rows].values
    d["epa_block_050_score"], d["epa_block_050_pred"] = s, s >= 0.5
    d["epa_block_cal_score"], d["epa_block_cal_pred"], d["epa_block_cal_thr"] = s, s >= thr_epa, thr_epa
    for r in ["rule_outside", "rule_wellcheck"]:
        d[f"{r}_score"] = base[r].loc[rows].values.astype(float)
        d[f"{r}_pred"] = base[r].loc[rows].values
    return d


def subgroup_masks(d, base, permit_year):
    rows = d.row.values
    yb = base.year_built.loc[rows].values
    inside = base.inside_service_area.loc[rows].values
    uninc = base.unincorporated.loc[rows].values
    return {"inside_epa_service_area": inside, "outside_epa_service_area": ~inside,
            "in_split_blocks": base.split_block.loc[rows].values,
            "unincorporated": uninc, "incorporated": ~uninc,
            f"built_{permit_year}_or_later": yb >= permit_year, f"built_before_{permit_year}": yb < permit_year,
            f"built_{STATUTE_YEAR}_or_later": yb >= STATUTE_YEAR}


def recall_at_budget(d, method):
    """Model recall when it flags exactly as many homes as `method` flags (threshold-free comparison)."""
    k = int(d[f"{method}_pred"].sum())
    order = np.argsort(-d.model_score.values, kind="stable")
    top = np.zeros(len(d), dtype=bool)
    top[order[:k]] = True
    y = d.y.values == 1
    return {"homes_flagged": k, "model_recall": round(float((top & y).sum() / max(y.sum(), 1)), 4),
            "model_precision": round(float((top & y).sum() / max(k, 1)), 4),
            f"{method}_recall": round(float((d[f"{method}_pred"].values & y).sum() / max(y.sum(), 1)), 4),
            f"{method}_precision": round(float((d[f"{method}_pred"].values & y).sum() / max(k, 1)), 4)}


def block(d, base, permit_year, boot=True):
    """Pooled table, subgroups, equal-budget comparison and (optionally) block-group bootstrap for one design."""
    out = {"pooled": method_table(d)}
    masks = subgroup_masks(d, base, permit_year)
    out["subgroups"] = {k: method_table(d[m]) for k, m in masks.items() if m.sum() > 0}
    out["equal_budget"] = {m: recall_at_budget(d, m) for m in ["rule_wellcheck", "rule_outside", "epa_block_050"]}
    if boot:
        out["bootstrap"] = cluster_bootstrap(d, base.blockgroup)
        clean = masks[f"built_{permit_year}_or_later"]
        if d[clean].y.sum() >= 20:
            out["bootstrap_cleaner_subset"] = cluster_bootstrap(d[clean].reset_index(drop=True), base.blockgroup)
    return out


def short(t):
    return {m: {k: v[k] for k in ("n", "n_well", "precision", "recall", "f1", "auc")} for m, v in t.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("M"); ap.add_argument("G"); ap.add_argument("OUT")
    ap.add_argument("--permit-start-year", type=int, default=2005)
    ap.add_argument("--no-boot", action="store_true", help="skip bootstraps (quick check)")
    a = ap.parse_args()
    py = a.permit_start_year
    homes = pd.read_parquet(f"{a.M}/homes.parquet", columns=["GEOID20", "x_ft", "y_ft", "in_service_area", "group",
                                                             "unincorporated", "DUSE"])
    feats = pd.read_parquet(f"{a.M}/features.parquet")
    lab = pd.read_parquet(f"{a.M}/labels.parquet")
    base = base_table(a.M, homes, feats)
    g = gaston_side(a.G)

    res = {"generated": datetime.date.today().isoformat(),
           "what": "Real-label test in Mecklenburg County, NC: permitted private drinking-water wells as positives",
           "positive_class": "home tied to a permitted drinking-water well (Mecklenburg County well records)",
           "negative_class": "no permitted drinking-water well on record (noisy: unrecorded older wells exist)",
           "precision_note": "precision is a LOWER bound for every method, because some negatives are unrecorded wells",
           "provenance": {
               "scripts": ["public/model/mecklenburg/fetch_meck.sh", "public/model/mecklenburg/prep_meck.py",
                           "public/model/mecklenburg/build_homes_meck.py", "public/model/mecklenburg/labels_meck.py",
                           "public/model/mecklenburg/features_meck.py", "public/model/mecklenburg/evaluate_meck.py",
                           "public/model/features.py", "public/model/train.py", "public/model/evaluate.py"],
               "label_rules": {"qualifying_status": sorted(labels_meck.QUALIFY_STATUS),
                               "never_status": sorted(labels_meck.NEVER_STATUS),
                               "abandonment_application_types": sorted(labels_meck.ABANDON_APPS),
                               "non_private_types": sorted(labels_meck.NON_PRIVATE_TYPES),
                               "orphan_well_radius_ft": labels_meck.NEAR_FT,
                               "label_home_types": sorted(labels_meck.LABEL_DUSE),
                               "excluded_address_uses": sorted(labels_meck.EXCLUDE_USE),
                               "max_homes_per_parcel": labels_meck.MAX_HOMES_PER_PARCEL,
                               "new_build_year": labels_meck.NEW_BUILD_YEAR},
               "features": FEATURES, "model_params": PARAMS,
               "transfer_model": "Gaston final model (model_lgbm.txt), unchanged",
               "transfer_cutoff": round(g["thr"], 4),
               "transfer_model_reproduces_gaston_scores_max_abs_diff": g["drift"],
               "no_bldg_variant": {"dropped": list(BLDG_FEATURES), "gaston_cutoff": round(g["thr_nb"], 4),
                                   "gaston_bg5_cv": {k: g["nb_cv"][k] for k in ("precision", "recall", "f1", "auc")}},
               "epa_cutoff_repicked_on_gaston": round(g["thr_epa"], 4),
               "cleaner_subset_years": {"permit_program_start_year": py, "statewide_permit_law_year": STATUTE_YEAR},
               "bootstrap": f"{evaluate.N_BOOT} resamples of whole 2020 census block groups"}}

    keep = lab.y_well.values >= 0
    rows = lab.index[keep]
    y = lab.y_well.values[keep].astype(int)
    res["label_counts"] = {k: int(v) for k, v in lab.label.value_counts().items()}
    res["label_counts_before_exclusions"] = {k: int(v) for k, v in lab.label_before_exclusion.value_counts().items()}
    t = lab[keep].join(base[["group", "inside_service_area", "unincorporated", "year_built"]])
    res["labeled_by_wellcheck_group"] = {f"{k[0]}|{k[1]}": int(v) for k, v in t.groupby(["group", "label"]).size().items()}
    res["wells_among_labeled"] = {"total": int(y.sum()), "inside_epa_service_area": int((t.y_well.eq(1) & t.inside_service_area).sum()),
                                  "unincorporated": int((t.y_well.eq(1) & t.unincorporated).sum()),
                                  f"built_{py}_or_later": int((t.y_well.eq(1) & (t.year_built >= py)).sum()),
                                  f"built_{STATUTE_YEAR}_or_later": int((t.y_well.eq(1) & (t.year_built >= STATUTE_YEAR)).sum())}
    res["labeled_homes"] = {"total": int(keep.sum()), "block_groups": int(base.blockgroup.loc[rows].nunique()),
                            f"built_{py}_or_later": int((t.year_built >= py).sum())}
    res["epa_share_missing_among_labeled"] = int(base.epa_missing.loc[rows].sum())
    fr = feats.loc[rows]
    prof = {}
    for name, m in {"well": y == 1, "public": y == 0}.items():
        prof[name] = {"homes": int(m.sum()),
                      "inside_epa_service_area": round(float(fr.in_service_area.values[m].mean()), 4),
                      "unincorporated": round(float(fr.unincorporated.values[m].mean()), 4),
                      "within_300ft_of_hydrant": round(float((fr.dist_hydrant_ft.values[m] <= 300).mean()), 4),
                      "median_hydrant_ft": round(float(np.median(fr.dist_hydrant_ft.values[m])), 1),
                      "median_homes_500ft": float(np.median(fr.homes_500ft.values[m])),
                      "median_acres": round(float(np.nanmedian(fr.acres.values[m])), 3),
                      "median_year_built": float(np.nanmedian(fr.year_built.values[m]))}
    near_hyd_old = (y == 1) & (fr.dist_hydrant_ft.values <= 300) & ~(fr.year_built.values >= py)
    prof["wells_within_300ft_of_hydrant_built_before_cleaner_year_or_unknown"] = int(near_hyd_old.sum())
    res["label_profile"] = prof
    res["feature_medians_labeled_homes"] = {
        f: {"gaston": None if pd.isna(g["X"][f].median()) else round(float(g["X"][f].median()), 2),
            "mecklenburg": None if pd.isna(feats.loc[rows, f].median()) else round(float(feats.loc[rows, f].median()), 2)}
        for f in FEATURES}
    res["feature_means_labeled_homes_binary"] = {
        f: {"gaston": round(float(g["X"][f].mean()), 4), "mecklenburg": round(float(feats.loc[rows, f].mean()), 4)}
        for f in ["in_service_area", "urban_block", "unincorporated", "in_flood"]}

    # (a) TRANSFER
    Fm = feats.loc[rows]
    p_full = g["booster"].predict(Fm[FEATURES])
    p_nb = g["model_nb"].predict_proba(Fm[NO_BLDG])[:, 1]
    boot = not a.no_boot
    d_full = transfer_frame(rows, y, p_full, g["thr"], base, g["thr_epa"])
    d_nb = transfer_frame(rows, y, p_nb, g["thr_nb"], base, g["thr_epa"])
    res["transfer"] = {"full16": block(d_full, base, py, boot), "no_bldg": block(d_nb, base, py, boot)}
    all_p = g["booster"].predict(feats[FEATURES])
    res["transfer_deployment_all_homes"] = {
        "homes": int(len(feats)), "predicted_well": int((all_p >= g["thr"]).sum()),
        "predicted_well_by_published_group": {k: int(v) for k, v in
                                              pd.Series(all_p >= g["thr"]).groupby(base.group.values).sum().items()},
        "homes_by_published_group": {k: int(v) for k, v in base.group.value_counts().items()}}
    print("\n== TRANSFER full16"); [print(" ", m, v) for m, v in short(res["transfer"]["full16"]["pooled"]).items()]
    print("== TRANSFER no_bldg"); [print(" ", m, v) for m, v in short(res["transfer"]["no_bldg"]["pooled"]).items()]

    # (b) LOCAL
    bgm = base.blockgroup.loc[rows].values
    tlm = tiles(homes.x_ft.loc[rows].values, homes.y_ft.loc[rows].values)
    dom = np.full(len(rows), "mecklenburg")
    X = feats.loc[rows, FEATURES]
    cv = run_cv(X, y, bgm, tlm, dom, ["bg5", "tile2km5"])
    d = predictions(cv, base, lab.y_well)
    res["local"] = {}
    for scheme, ds in d.groupby("scheme", sort=False):
        folds = []
        for fold, df in ds.groupby("fold", sort=False):
            folds.append({"fold": fold, "n": int(len(df)), "n_well": int(df.y.sum()),
                          "model_threshold": round(float(cv.loc[cv.fold == fold, "thr_model"].iloc[0]), 4),
                          **{m: {k: v[k] for k in ("precision", "recall", "f1", "auc")}
                             for m, v in method_table(df).items()}})
        res["local"][scheme] = {**block(ds.reset_index(drop=True), base, py, boot and scheme == "bg5"),
                                "folds": folds}
    cv_nb = run_cv(feats.loc[rows, NO_BLDG], y, bgm, tlm, dom, ["bg5"])
    res["local"]["bg5_no_bldg"] = {"pooled": method_table(predictions(cv_nb, base, lab.y_well))}
    final = fit(X, y)
    gain = final.booster_.feature_importance("gain")
    res["local_feature_importance_gain_share"] = {f: round(float(v / gain.sum()), 4) for f, v in
                                                  sorted(zip(FEATURES, gain), key=lambda z: -z[1])}
    print("== LOCAL bg5"); [print(" ", m, v) for m, v in short(res["local"]["bg5"]["pooled"]).items()]

    # label-rule sensitivity: transfer (full16) and local bg5 under each pre-registered label version
    sens = {}
    for tag in LABEL_VARIANTS:
        lt = pd.read_parquet(f"{a.M}/labels_{tag}.parquet")
        k = lt.y_well.values >= 0
        r_t, y_t = lt.index[k], lt.y_well.values[k].astype(int)
        p_t = g["booster"].predict(feats.loc[r_t, FEATURES])
        cv_t = run_cv(feats.loc[r_t, FEATURES], y_t, base.blockgroup.loc[r_t].values,
                      tiles(homes.x_ft.loc[r_t].values, homes.y_ft.loc[r_t].values), np.full(len(r_t), "m"), ["bg5"])
        sens[tag] = {"n": int(k.sum()), "n_well": int(y_t.sum()),
                     "transfer_full16": short(method_table(transfer_frame(r_t, y_t, p_t, g["thr"], base, g["thr_epa"]))),
                     "local_bg5": short(method_table(predictions(cv_t, base, lt.y_well)))}
        print(f"== label variant {tag}: transfer F1 {sens[tag]['transfer_full16']['model']['f1']} "
              f"local F1 {sens[tag]['local_bg5']['model']['f1']}")
    res["label_sensitivity"] = sens
    json.dump(res, open(a.OUT, "w"), indent=1)
    print("wrote", a.OUT)


if __name__ == "__main__":
    main()

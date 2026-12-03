"""Real-label test of the WellCheck well model in Wake County, NC. Writes AGGREGATE metrics to results_wake.json.

(a) TRANSFER   No Wake labels used. The model trained on ALL of Mecklenburg's real labels (same 16 features, same fixed
               LightGBM settings), with Mecklenburg's cutoff (the F1-maximizing cutoff on its own bg5 out-of-fold
               predictions), applied unchanged to Wake. Variants: without the two building-outline features
               ('no_bldg'), and without the hydrant feature ('no_hydrant', because Wake's hydrant distance is a road
               distance, not a straight line). The saved Gaston model (presumed labels) is scored too.
(b) LOCAL      Trained on Wake's real labels with train.py's spatial CV: 5 folds holding out whole 2020 census block
               groups (and 2 km tiles), cutoff picked by an inner spatial split of each training set (never the test
               fold). Variants 'no_bldg' and 'no_hydrant'.
(c) REVERSE    The model trained on all Wake labels, with Wake's bg5 out-of-fold cutoff, applied to Mecklenburg's
               labeled homes.
Baselines on exactly the same homes (evaluate.py): EPA 2020 block estimate >= 0.5 ('epa_block_050'); EPA with its
cutoff re-picked on training homes; outside every service area; WellCheck's rule (outside AND unincorporated).
Block-group cluster bootstrap (1,000 resamples) for intervals.

Positive = home tied to a qualifying Wake well record (labels_wake.py). Negative = no well on record: some negatives
are unrecorded older wells, so measured PRECISION IS A LOWER BOUND for every method.

Writes AGGREGATES to OUT_JSON (counts under 5 suppressed, suppress_wake.py) and, privately, WAKE_DIR/transfer_scores.parquet
(house-level Mecklenburg-model scores for the learning curve; never published).

Usage:
    python evaluate_wake.py WAKE_DIR MECK_DIR GASTON_DIR OUT_JSON --permit-start-year YEAR [--no-boot]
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
MODEL = os.path.dirname(HERE)
sys.path.insert(0, MODEL)
sys.path.insert(0, os.path.join(MODEL, "mecklenburg"))
sys.path.insert(0, HERE)
import evaluate  # noqa: E402
import evaluate_meck  # noqa: E402  (Mecklenburg's evaluation helpers, imported unchanged)
import labels_wake  # noqa: E402
from evaluate import cluster_bootstrap, method_table, metrics, predictions  # noqa: E402
from evaluate_meck import block, recall_at_budget, short, transfer_frame  # noqa: E402
from features import FEATURES  # noqa: E402
from suppress_wake import suppress  # noqa: E402
from train import PARAMS, best_f1_threshold, fit, run_cv, tiles  # noqa: E402

BLDG = ("n_buildings", "largest_bldg_sqft")
HYD = ("dist_hydrant_ft",)
FEATURE_SETS = {"full16": list(FEATURES),
                "no_bldg": [f for f in FEATURES if f not in BLDG],
                "no_hydrant": [f for f in FEATURES if f not in HYD]}
STATUTE_YEAR = evaluate_meck.STATUTE_YEAR


def labeled(D, labels_file="labels.parquet"):
    feats = pd.read_parquet(f"{D}/features.parquet")
    lab = pd.read_parquet(f"{D}/{labels_file}")
    homes = pd.read_parquet(f"{D}/homes.parquet", columns=["GEOID20", "x_ft", "y_ft"])
    keep = lab.y_well.values >= 0
    rows = lab.index[keep]
    y = lab.y_well.values[keep].astype(int)
    bg = homes.GEOID20.str[:12].values[keep]
    tl = tiles(homes.x_ft.values[keep], homes.y_ft.values[keep])
    return feats, lab, rows, y, bg, tl


def trained_side(D, name):
    """Final model per feature set trained on ALL labels of county D, plus its bg5 out-of-fold F1 cutoff."""
    feats, lab, rows, y, bg, tl = labeled(D)
    out = {}
    ys = pd.Series(y, index=rows)
    for fs, cols in FEATURE_SETS.items():
        X = feats.loc[rows, cols]
        cv = run_cv(X, y, bg, tl, np.full(len(y), name), ["bg5"])
        thr = best_f1_threshold(ys.loc[cv.row].values, cv.p_model.values)
        oof = metrics(ys.loc[cv.row].values, cv.p_model.values >= cv.thr_model.values, cv.p_model.values)
        out[fs] = {"model": fit(X, y), "thr": thr, "cols": cols,
                   "oof": {k: oof[k] for k in ("n", "n_well", "precision", "recall", "f1", "auc")}}
        print(f"{name} {fs}: cutoff {thr:.4f} | own bg5 F1 {oof['f1']} AUC {oof['auc']}")
    out["epa_thr"] = best_f1_threshold(y, feats.loc[rows, "epa_well_share"].fillna(0.0).values)
    return out


def base_table(W, homes, feats):
    cmp_ = pd.read_csv(f"{W}/wake_block_comparison.csv", dtype={"GEOID20": str})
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


def profile(rows, y, feats, py):
    fr = feats.loc[rows]
    prof = {}
    for name, m in {"well": y == 1, "public": y == 0}.items():
        prof[name] = {"homes": int(m.sum()),
                      "inside_epa_service_area": round(float(fr.in_service_area.values[m].mean()), 4),
                      "unincorporated": round(float(fr.unincorporated.values[m].mean()), 4),
                      "hydrant_road_distance_missing": round(float(np.isnan(fr.dist_hydrant_ft.values[m]).mean()), 4),
                      "within_300ft_road_of_hydrant": round(float((fr.dist_hydrant_ft.values[m] <= 300).mean()), 4),
                      "median_hydrant_road_ft": round(float(np.nanmedian(fr.dist_hydrant_ft.values[m])), 1),
                      "median_homes_500ft": float(np.median(fr.homes_500ft.values[m])),
                      "median_acres": round(float(np.nanmedian(fr.acres.values[m])), 3),
                      "median_year_built": float(np.nanmedian(fr.year_built.values[m]))}
    prof["wells_within_300ft_road_of_hydrant_built_before_cleaner_year_or_unknown"] = int(
        ((y == 1) & (fr.dist_hydrant_ft.values <= 300) & ~(fr.year_built.values >= py)).sum())
    return prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("W"); ap.add_argument("MK"); ap.add_argument("G"); ap.add_argument("OUT")
    ap.add_argument("--permit-start-year", type=int, required=True)
    ap.add_argument("--no-boot", action="store_true")
    a = ap.parse_args()
    py, boot = a.permit_start_year, not a.no_boot
    homes_full = pd.read_parquet(f"{a.W}/homes.parquet", columns=["GEOID20", "x_ft", "y_ft", "in_service_area", "group",
                                                                  "unincorporated", "DUSE", "YEARBLT"])
    feats, lab, rows, y, bgw, tlw = labeled(a.W)
    base = base_table(a.W, homes_full, feats)

    res = {"generated": datetime.date.today().isoformat(),
           "what": "Real-label test in Wake County, NC: homes tied to a county private-well record as positives",
           "positive_class": "home tied to a qualifying Wake County well record (labels_wake.py)",
           "negative_class": "no well on record (noisy: unrecorded older wells exist)",
           "precision_note": "precision is a LOWER bound for every method, because some negatives are unrecorded wells",
           "suppression": "counts of 1 to 4 are shown as '<5'; metric rows with 1 to 4 wells or non-wells are suppressed",
           "provenance": {
               "scripts": ["public/model/wake/fetch_wake.sh", "public/model/wake/fetch_layer_wake.py",
                           "public/model/wake/prep_wake.py", "public/model/wake/build_homes_wake.py",
                           "public/model/wake/labels_wake.py", "public/model/wake/features_wake.py",
                           "public/model/wake/evaluate_wake.py", "public/model/features.py", "public/model/train.py",
                           "public/model/evaluate.py", "public/model/mecklenburg/evaluate_meck.py"],
               "label_rules": {"qualifying_status": sorted(labels_wake.QUALIFY_STATUS),
                               "uncertain_status": sorted(labels_wake.UNCERTAIN_STATUS),
                               "abandoned_status": sorted(labels_wake.ABANDONED_STATUS),
                               "abandoned_only_homes": "left out (ambiguous); counted as public in 'abandoned_public'",
                               "orphan_well_radius_ft": labels_wake.NEAR_FT,
                               "label_home_types": sorted(labels_wake.LABEL_DUSE),
                               "excluded_words": list(labels_wake.EXCLUDE_WORDS),
                               "max_homes_per_parcel": labels_wake.MAX_HOMES_PER_PARCEL,
                               "new_build_year": labels_wake.NEW_BUILD_YEAR},
               "features": FEATURES, "model_params": PARAMS,
               "feature_not_built_identically": {
                   "dist_hydrant_ft": "county road-network distance to the nearest hydrant (no public countywide "
                                      "hydrant points); Gaston and Mecklenburg use straight-line distance",
                   "n_buildings, largest_bldg_sqft": "Microsoft roof footprints (Mecklenburg: county roof footprints; "
                                                     "Gaston: assessor sketch pieces)"},
               "cleaner_subset_years": {"permit_start_year": py, "statewide_permit_law_year": STATUTE_YEAR},
               "bootstrap": f"{evaluate.N_BOOT} resamples of whole 2020 census block groups"}}

    # ---- labels and profile
    res["label_counts"] = {k: int(v) for k, v in lab.label.value_counts().items()}
    res["label_counts_before_exclusions"] = {k: int(v) for k, v in lab.label_before_exclusion.value_counts().items()}
    res["homes_tied_only_to_abandoned_records"] = int(lab.tied_abandoned_only.sum())
    t = lab.loc[rows].join(base[["group", "inside_service_area", "unincorporated", "year_built"]])
    res["labeled_by_wellcheck_group"] = {f"{k[0]}|{k[1]}": int(v) for k, v in t.groupby(["group", "label"]).size().items()}
    res["wells_among_labeled"] = {
        "total": int(y.sum()), "inside_epa_service_area": int((t.y_well.eq(1) & t.inside_service_area).sum()),
        "unincorporated": int((t.y_well.eq(1) & t.unincorporated).sum()),
        f"built_{py}_or_later": int((t.y_well.eq(1) & (t.year_built >= py)).sum()),
        f"built_{STATUTE_YEAR}_or_later": int((t.y_well.eq(1) & (t.year_built >= STATUTE_YEAR)).sum())}
    res["labeled_homes"] = {"total": int(len(rows)), "block_groups": int(len(np.unique(bgw))),
                            f"built_{py}_or_later": int((t.year_built >= py).sum())}
    res["epa_share_missing_among_labeled"] = int(base.epa_missing.loc[rows].sum())
    homes_lw = pd.read_parquet(f"{a.W}/homes.parquet", columns=["group", "YEARBLT"])
    g = labels_wake.start_year_table(lab, homes_lw)
    res["permit_start_year_evidence"] = {
        "rule": "first year built from which >= 50% of likely-well-group homes carry a qualifying record, every year "
                "through 2023; if none, the change point (largest rise in pooled share, 5 build years before vs from)",
        "year_by_main_rule": labels_wake.permit_start_year(g),
        "year_used_and_rule": list(labels_wake.choose_start_year(g)),
        "by_year_built": {str(int(k)): {"homes": int(r["size"]), "share_with_record": round(float(r["mean"]), 3)}
                          for k, r in g.iterrows() if k >= 1975}}
    res["label_profile"] = profile(rows, y, feats, py)
    hc = pd.read_parquet(f"{a.W}/hydrant_check.parquet").loc[rows]
    hc = hc[hc.hydrant_line_ft_check.notna() & hc.hydrant_road_ft.notna() & (hc.hydrant_line_ft_check > 0)]
    res["hydrant_distance_check"] = {
        "what": "labeled homes in Cary, Morrisville and Fuquay-Varina (the towns whose utility publishes hydrant points): "
                "county road distance vs straight-line distance to the nearest published hydrant",
        "homes": int(len(hc)),
        "median_road_ft": round(float(hc.hydrant_road_ft.median()), 1),
        "median_straight_line_ft": round(float(hc.hydrant_line_ft_check.median()), 1),
        "median_ratio_road_to_straight": round(float((hc.hydrant_road_ft / hc.hydrant_line_ft_check).median()), 3),
        "share_within_300ft_road": round(float((hc.hydrant_road_ft <= 300).mean()), 4),
        "share_within_300ft_straight": round(float((hc.hydrant_line_ft_check <= 300).mean()), 4)}

    # ---- (a) TRANSFER from Mecklenburg (and the saved Gaston model)
    mk = trained_side(a.MK, "mecklenburg")
    Fw = feats.loc[rows]
    res["transfer_from_mecklenburg"] = {}
    scores = pd.DataFrame(index=feats.index)
    for fs in FEATURE_SETS:
        m = mk[fs]
        p = m["model"].predict_proba(Fw[m["cols"]])[:, 1]
        scores[f"meck_{fs}"] = m["model"].predict_proba(feats[m["cols"]])[:, 1]
        d = transfer_frame(rows, y, p, m["thr"], base, mk["epa_thr"])
        res["transfer_from_mecklenburg"][fs] = {"mecklenburg_cutoff": round(m["thr"], 4),
                                                "mecklenburg_own_bg5": m["oof"],
                                                **block(d, base, py, boot and fs == "full16")}
        print(f"== TRANSFER meck {fs}"); [print(" ", k, v) for k, v in short(res["transfer_from_mecklenburg"][fs]["pooled"]).items()]
    pd.DataFrame({"thr": [mk[fs]["thr"] for fs in FEATURE_SETS]}, index=list(FEATURE_SETS)).to_csv(f"{a.W}/transfer_cutoffs.csv")
    scores.to_parquet(f"{a.W}/transfer_scores.parquet")

    booster = lgb.Booster(model_file=f"{a.G}/model_lgbm.txt")
    cvg = pd.read_parquet(f"{a.G}/cv_predictions.parquet")
    labg = pd.read_parquet(f"{a.G}/labels.parquet")
    bg5 = cvg[cvg.scheme == "bg5"]
    thr_g = best_f1_threshold(labg.y_well.loc[bg5.row].values, bg5.p_model.values)
    d = transfer_frame(rows, y, booster.predict(Fw[FEATURES]), thr_g, base, mk["epa_thr"])
    res["transfer_from_gaston_presumed_labels"] = {"gaston_cutoff": round(thr_g, 4), **block(d, base, py, False)}
    print("== TRANSFER gaston", short(res["transfer_from_gaston_presumed_labels"]["pooled"])["model"])

    # ---- (b) LOCAL
    X = feats.loc[rows, FEATURES]
    dom = np.full(len(rows), "wake")
    cv = run_cv(X, y, bgw, tlw, dom, ["bg5", "tile2km5"])
    d = predictions(cv, base, lab.y_well)
    res["local"] = {}
    for scheme, ds in d.groupby("scheme", sort=False):
        folds = []
        for fold, df in ds.groupby("fold", sort=False):
            folds.append({"fold": fold, "n": int(len(df)), "n_well": int(df.y.sum()),
                          "model_threshold": round(float(cv.loc[cv.fold == fold, "thr_model"].iloc[0]), 4),
                          **{m: {k: v[k] for k in ("precision", "recall", "f1", "auc")}
                             for m, v in method_table(df).items()}})
        res["local"][scheme] = {**block(ds.reset_index(drop=True), base, py, boot and scheme == "bg5"), "folds": folds}
    cv_var = {}
    for fs in ("no_bldg", "no_hydrant"):
        cv_var[fs] = run_cv(feats.loc[rows, FEATURE_SETS[fs]], y, bgw, tlw, dom, ["bg5"])
        res["local"][f"bg5_{fs}"] = {"pooled": method_table(predictions(cv_var[fs], base, lab.y_well))}
    print("== LOCAL bg5"); [print(" ", k, v) for k, v in short(res["local"]["bg5"]["pooled"]).items()]
    bg5w = cv[cv.scheme == "bg5"]
    thr_w = best_f1_threshold(pd.Series(y, index=rows).loc[bg5w.row].values, bg5w.p_model.values)
    final = fit(X, y)
    gain = final.booster_.feature_importance("gain")
    res["local_feature_importance_gain_share"] = {f: round(float(v / gain.sum()), 4) for f, v in
                                                  sorted(zip(FEATURES, gain), key=lambda z: -z[1])}
    res["local_deployment_cutoff"] = round(thr_w, 4)

    # ---- (c) REVERSE: Wake model -> Mecklenburg labeled homes
    fm, labm, rows_m, y_m, _, _ = labeled(a.MK)
    homes_m = pd.read_parquet(f"{a.MK}/homes.parquet", columns=["GEOID20", "in_service_area", "group", "unincorporated"])
    base_m = evaluate_meck.base_table(a.MK, homes_m, fm)
    thr_epa_w = best_f1_threshold(y, feats.loc[rows, "epa_well_share"].fillna(0.0).values)
    res["reverse_wake_to_mecklenburg"] = {"wake_cutoff": round(thr_w, 4)}
    p_m = final.predict_proba(fm.loc[rows_m, FEATURES])[:, 1]
    dm = transfer_frame(rows_m, y_m, p_m, thr_w, base_m, thr_epa_w)
    res["reverse_wake_to_mecklenburg"]["full16"] = {"pooled": method_table(dm),
                                                    "equal_budget": {m: recall_at_budget(dm, m) for m in
                                                                     ["rule_wellcheck", "epa_block_050"]}}
    if boot:
        res["reverse_wake_to_mecklenburg"]["full16"]["bootstrap"] = cluster_bootstrap(dm, base_m.blockgroup)
    cols_nh = FEATURE_SETS["no_hydrant"]
    cv_nh = cv_var["no_hydrant"]
    thr_nh = best_f1_threshold(pd.Series(y, index=rows).loc[cv_nh.row].values, cv_nh.p_model.values)
    p_nh = fit(X[cols_nh], y).predict_proba(fm.loc[rows_m, cols_nh])[:, 1]
    res["reverse_wake_to_mecklenburg"]["no_hydrant"] = {
        "wake_cutoff": round(thr_nh, 4),
        "pooled": method_table(transfer_frame(rows_m, y_m, p_nh, thr_nh, base_m, thr_epa_w))}
    print("== REVERSE", short(res["reverse_wake_to_mecklenburg"]["full16"]["pooled"])["model"])

    # ---- label-rule sensitivity (versions fixed in advance in labels_wake.VARIANTS)
    sens = {}
    for tag in labels_wake.VARIANTS:
        lt = pd.read_parquet(f"{a.W}/labels_{tag}.parquet")
        k = lt.y_well.values >= 0
        r_t, y_t = lt.index[k], lt.y_well.values[k].astype(int)
        m = mk["full16"]
        p_t = m["model"].predict_proba(feats.loc[r_t, FEATURES])[:, 1]
        cv_t = run_cv(feats.loc[r_t, FEATURES], y_t, base.blockgroup.loc[r_t].values,
                      tiles(homes_full.x_ft.loc[r_t].values, homes_full.y_ft.loc[r_t].values), np.full(len(r_t), "w"),
                      ["bg5"])
        sens[tag] = {"n": int(k.sum()), "n_well": int(y_t.sum()),
                     "transfer_from_mecklenburg_full16": short(method_table(
                         transfer_frame(r_t, y_t, p_t, m["thr"], base, mk["epa_thr"]))),
                     "local_bg5": short(method_table(predictions(cv_t, base, lt.y_well)))}
        print(f"== label variant {tag}: transfer F1 {sens[tag]['transfer_from_mecklenburg_full16']['model']['f1']} "
              f"local F1 {sens[tag]['local_bg5']['model']['f1']}")
    res["label_sensitivity"] = sens

    json.dump(suppress(res), open(a.OUT, "w"), indent=1)
    print("wrote", a.OUT)


if __name__ == "__main__":
    main()

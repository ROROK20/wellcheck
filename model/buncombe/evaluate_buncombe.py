"""Real-label test of the WellCheck well model in Buncombe County, NC. Writes AGGREGATE metrics to results_buncombe.json.

(a) LOCAL     Trained on Buncombe's well records with train.py's spatial CV: 5 folds holding out whole 2020 census
              block groups (and 2 km tiles as a check); LightGBM with train.PARAMS (fixed, no tuning); the yes/no cutoff
              is picked by an inner spatial split of each training set. Same protocol as Mecklenburg.
(b) TRANSFER  The model trained on ALL of Mecklenburg's labeled homes (its real permitted-well labels), applied to
              Buncombe with no Buncombe labels. Its cutoff comes from an inner spatial split of Mecklenburg's labeled
              homes (train.inner_threshold over Mecklenburg block groups), the same way every fold picks its cutoff.
              The Gaston model (trained on PRESUMED Gaston labels, Gaston deployment cutoff) is reported alongside.
Baselines on exactly the same homes (evaluate.py): EPA 2020 block estimate >= 0.5 (epa_block_050); EPA with its cutoff
re-picked on training homes; outside every service area; WellCheck's rule (outside every service area AND outside town
limits).

Features not built identically to Mecklenburg/Gaston are tested by dropping them (models retrained without them, in
both designs): hydrant distance (the only public hydrant layer has install dates up to 2004) and home type (the
single-/double-wide split comes from a different table, and manufactured-home sites with no building on the appraisal
roll default to single-wide).

Positive = home tied to an individual or shared well record (labels_buncombe.py). Negative = no well record: many wells
have no record in this layer, so measured PRECISION IS A LOWER BOUND for every method and recall is the cleanest number.

Privacy: aggregate numbers only; subgroup tables with fewer than 5 wells or 5 homes are dropped and every count from 1 to
4 is replaced by "<5" (suppress()).

Usage:
    python evaluate_buncombe.py BUNC_DIR MECK_DIR GASTON_DIR OUT_JSON --records-start-year YEAR [--no-boot]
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
sys.path.insert(0, HERE)
import evaluate  # noqa: E402
import labels_buncombe  # noqa: E402
import train  # noqa: E402
from evaluate import cluster_bootstrap, method_table, metrics, predictions  # noqa: E402
from features import CATEGORICAL, FEATURES  # noqa: E402
from train import PARAMS, best_f1_threshold, run_cv, tiles  # noqa: E402

STATUTE_YEAR = 2009   # NC law: every new private drinking-water well needs a county permit from July 1, 2008
FEATURE_SETS = {"full16": FEATURES,
                "no_hydrant": [f for f in FEATURES if f != "dist_hydrant_ft"],
                "no_duse": [f for f in FEATURES if f != "duse"],
                "no_hydrant_no_duse": [f for f in FEATURES if f not in ("dist_hydrant_ft", "duse")]}
MIN_REPORT = 5
COUNT_KEYS = {"n", "n_well", "tp", "fp", "fn", "tn", "homes", "homes_flagged", "wells", "total", "records",
              "labeled_well_homes_on_a_parcel_in_the_inventory", "labeled_public_homes_on_a_parcel_in_the_inventory",
              "labeled_well_homes", "inventory_parcels", "tied_by_old_outline", "old_outline_spans_several_parcels",
              "records_with_usable_point", "homes_tied_qualifying", "homes_conflict_qualifying_and_nonprivate",
              "block_groups", "predicted_well", "geocode_score_100", "with_point", "with_parcel_number",
              "parcel_number_not_a_current_parcel", "distinct_retired_parcel_numbers", "single_family_homes",
              "hydrants", "hydrants_with_install_date", "homes_on_residential_class_parcels",
              "homes_on_other_parcels_with_a_dwelling_on_the_roll", "in_epa_service_area", "unincorporated",
              "in_fema_flood_zone", "epa_service_area_systems"}
COUNT_PARENTS = {"label_counts", "label_counts_before_exclusions", "labeled_by_wellcheck_group", "wells_among_labeled",
                 "labeled_homes", "records_by_class", "records_tied_to_a_home", "orphan_records_with_point",
                 "unplaced_records_no_point_no_home_pin", "predicted_well_by_published_group",
                 "homes_by_published_group", "variants", "well_records", "label_counts_variant", "home_types_labeled",
                 "by_type", "by_geocode_status", "record_profile", "retired_parcel_numbers_found_in_snapshot",
                 "homes_by_type", "home_table"}


def fit(X, y):
    """train.fit, but passes the categorical column only when it is present (the no_duse feature sets drop it)."""
    m = lgb.LGBMClassifier(**PARAMS)
    cats = [c for c in CATEGORICAL if c in X.columns]
    m.fit(X, y, categorical_feature=cats if cats else "auto")
    return m


train.fit = fit   # run_cv / inner_threshold look `fit` up in train's namespace


def suppress(o, parent=""):
    """Replace every count from 1 to 4 under a count key by '<5' (privacy rule: no reported count under 5)."""
    if isinstance(o, dict):
        return {k: ("<5" if (k in COUNT_KEYS or parent in COUNT_PARENTS) and isinstance(v, (int, np.integer))
                    and not isinstance(v, bool) and 0 < v < MIN_REPORT else suppress(v, k)) for k, v in o.items()}
    if isinstance(o, list):
        return [suppress(v, parent) for v in o]
    return o


def base_table(B, homes, feats):
    cmp_ = pd.read_csv(f"{B}/buncombe_block_comparison.csv", dtype={"GEOID20": str})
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
    base["duse"] = homes.DUSE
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


def subgroup_masks(d, base, start_year):
    rows = d.row.values
    yb = base.year_built.loc[rows].values
    inside = base.inside_service_area.loc[rows].values
    uninc = base.unincorporated.loc[rows].values
    manuf = base.duse.loc[rows].isin(["SW", "DW"]).values
    return {"inside_epa_service_area": inside, "outside_epa_service_area": ~inside,
            "in_split_blocks": base.split_block.loc[rows].values,
            "unincorporated": uninc, "incorporated": ~uninc,
            f"built_{start_year}_or_later": yb >= start_year, f"built_before_{start_year}": yb < start_year,
            "year_built_unknown": np.isnan(yb), f"built_{STATUTE_YEAR}_or_later": yb >= STATUTE_YEAR,
            "manufactured_homes": manuf}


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


def reportable(df):
    return len(df) >= MIN_REPORT and int(df.y.sum()) >= MIN_REPORT


def block(d, base, start_year, boot=True):
    """Pooled table, subgroups, equal-budget comparison and (optionally) block-group bootstrap for one design."""
    out = {"pooled": method_table(d)}
    masks = subgroup_masks(d, base, start_year)
    out["subgroups"] = {k: method_table(d[m]) for k, m in masks.items() if reportable(d[m])}
    out["subgroups_suppressed_fewer_than_5_wells"] = sorted(k for k, m in masks.items() if not reportable(d[m]))
    out["equal_budget"] = {m: recall_at_budget(d, m) for m in ["rule_wellcheck", "rule_outside", "epa_block_050"]}
    if boot:
        out["bootstrap"] = cluster_bootstrap(d, base.blockgroup)
        clean = masks[f"built_{start_year}_or_later"]
        if d[clean].y.sum() >= 20:
            out["bootstrap_cleaner_subset"] = cluster_bootstrap(d[clean].reset_index(drop=True), base.blockgroup)
    return out


def short(t):
    return {m: {k: v[k] for k in ("n", "n_well", "precision", "recall", "f1", "auc")} for m, v in t.items()}


def meck_models(M, B, feature_sets):
    """For each feature set: a model trained on every labeled Mecklenburg home, its cutoff from an inner spatial split
    of those homes (Mecklenburg block groups), and EPA's F1-best cutoff on Mecklenburg. Models are cached (private)."""
    feats = pd.read_parquet(f"{M}/features.parquet")
    lab = pd.read_parquet(f"{M}/labels.parquet", columns=["y_well"])
    homes = pd.read_parquet(f"{M}/homes.parquet", columns=["GEOID20"])
    keep = lab.y_well.values >= 0
    X, y = feats.loc[keep], lab.y_well.values[keep].astype(int)
    bg = homes.GEOID20.str[:12].values[keep]
    thr_epa = best_f1_threshold(y, X.epa_well_share.fillna(0.0).values)
    out = {}
    for name, cols in feature_sets.items():
        path, meta = f"{B}/meck_model_{name}.txt", f"{B}/meck_model_{name}.json"
        if os.path.exists(path) and os.path.exists(meta):
            booster, thr = lgb.Booster(model_file=path), json.load(open(meta))["threshold"]
        else:
            thr = train.inner_threshold(X[cols], y, bg)
            booster = fit(X[cols], y).booster_
            booster.save_model(path)
            json.dump({"threshold": thr, "features": cols}, open(meta, "w"))
        out[name] = {"booster": booster, "thr": float(thr), "cols": cols}
        print(f"Mecklenburg model {name}: {len(y)} homes, {int(y.sum())} wells, inner-split cutoff {thr:.4f}")
    return out, {"homes": int(len(y)), "wells": int(y.sum()), "epa_cutoff": round(float(thr_epa), 4)}, thr_epa


def gaston_model(G):
    booster = lgb.Booster(model_file=f"{G}/model_lgbm.txt")
    cv = pd.read_parquet(f"{G}/cv_predictions.parquet")
    lab = pd.read_parquet(f"{G}/labels.parquet")
    bg5 = cv[cv.scheme == "bg5"]
    thr = best_f1_threshold(lab.y_well.loc[bg5.row].values, bg5.p_model.values)
    feats = pd.read_parquet(f"{G}/features.parquet")
    keep = lab.y_well.values >= 0
    thr_epa = best_f1_threshold(lab.y_well.values[keep], feats.epa_well_share.fillna(0.0).values[keep])
    return booster, thr, thr_epa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("B"); ap.add_argument("M"); ap.add_argument("G"); ap.add_argument("OUT")
    ap.add_argument("--records-start-year", type=int, required=True)
    ap.add_argument("--no-boot", action="store_true", help="skip bootstraps (quick check)")
    a = ap.parse_args()
    sy, boot = a.records_start_year, not a.no_boot
    homes = pd.read_parquet(f"{a.B}/homes.parquet", columns=["GEOID20", "x_ft", "y_ft", "in_service_area", "group",
                                                             "unincorporated", "DUSE"])
    feats = pd.read_parquet(f"{a.B}/features.parquet")
    lab = pd.read_parquet(f"{a.B}/labels.parquet")
    base = base_table(a.B, homes, feats)
    lsum = json.load(open(f"{a.B}/labels_summary.json"))

    res = {"generated": datetime.date.today().isoformat(),
           "what": "Real-label test in Buncombe County, NC: individual and shared well records as positives",
           "positive_class": "home tied to an 'Individual Well' or 'Shared Well' record (Buncombe County Well Data)",
           "negative_class": "no well record (noisy: many wells have no record in this layer)",
           "precision_note": "precision is a LOWER bound for every method, because some negatives are unrecorded wells",
           "privacy": "aggregates only; counts from 1 to 4 shown as '<5'; subgroups with fewer than 5 wells dropped",
           "provenance": {
               "scripts": ["public/model/buncombe/fetch_buncombe.sh", "public/model/buncombe/fetch_layer_buncombe.py",
                           "public/model/buncombe/prep_buncombe.py", "public/model/buncombe/build_homes_buncombe.py",
                           "public/model/buncombe/labels_buncombe.py", "public/model/buncombe/features_buncombe.py",
                           "public/model/buncombe/evaluate_buncombe.py", "public/model/features.py",
                           "public/model/train.py", "public/model/evaluate.py"],
               "label_rules": {"qualifying_types": sorted(labels_buncombe.QUALIFY_TYPES),
                               "non_private_types": sorted(labels_buncombe.NON_PRIVATE_TYPES),
                               "uncertain_types": sorted(labels_buncombe.UNCERTAIN_TYPES),
                               "other_types": sorted(labels_buncombe.OTHER_TYPES),
                               "geocode_point_used_if": f"Status == 'M' and Score >= {labels_buncombe.MIN_SCORE}",
                               "orphan_record_radius_ft": labels_buncombe.NEAR_FT,
                               "label_home_types": sorted(labels_buncombe.LABEL_DUSE),
                               "max_homes_per_parcel": labels_buncombe.MAX_HOMES_PER_PARCEL,
                               "new_build_year": labels_buncombe.NEW_BUILD_YEAR},
               "features": FEATURES, "model_params": PARAMS,
               "feature_sets_tested": {k: [f for f in FEATURES if f not in v] for k, v in FEATURE_SETS.items()},
               "cleaner_subset_years": {"records_start_year": sy, "statewide_permit_law_year": STATUTE_YEAR},
               "bootstrap": f"{evaluate.N_BOOT} resamples of whole 2020 census block groups"}}

    keep = lab.y_well.values >= 0
    rows = lab.index[keep]
    y = lab.y_well.values[keep].astype(int)
    res["well_record_profile"] = lsum.get("record_profile")
    fs = f"{a.B}/features_summary.json"
    res["home_table"] = json.load(open(fs)) if os.path.exists(fs) else None
    res["well_records"] = lsum["well_records"]
    res["record_coverage_by_year_built"] = lsum["record_coverage_by_year_built"]
    if "asheville_water_service_line_check" in lsum:
        res["asheville_water_service_line_check"] = lsum["asheville_water_service_line_check"]
    res["label_counts"] = {k: int(v) for k, v in lab.label.value_counts().items()}
    res["label_counts_before_exclusions"] = {k: int(v) for k, v in lab.label_before_exclusion.value_counts().items()}
    t = lab[keep].join(base[["group", "inside_service_area", "unincorporated", "year_built"]])
    res["labeled_by_wellcheck_group"] = {f"{k[0]}|{k[1]}": int(v) for k, v in t.groupby(["group", "label"]).size().items()}
    res["wells_among_labeled"] = {"total": int(y.sum()),
                                  "inside_epa_service_area": int((t.y_well.eq(1) & t.inside_service_area).sum()),
                                  "unincorporated": int((t.y_well.eq(1) & t.unincorporated).sum()),
                                  f"built_{sy}_or_later": int((t.y_well.eq(1) & (t.year_built >= sy)).sum()),
                                  f"built_{STATUTE_YEAR}_or_later": int((t.y_well.eq(1) & (t.year_built >= STATUTE_YEAR)).sum())}
    res["labeled_homes"] = {"total": int(keep.sum()), "block_groups": int(base.blockgroup.loc[rows].nunique()),
                            f"built_{sy}_or_later": int((t.year_built >= sy).sum())}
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
                      "median_year_built": float(np.nanmedian(fr.year_built.values[m])),
                      "year_built_unknown": round(float(np.isnan(fr.year_built.values[m]).mean()), 4)}
    res["label_profile"] = prof
    mfeats = pd.read_parquet(f"{a.M}/features.parquet")
    mlab = pd.read_parquet(f"{a.M}/labels.parquet", columns=["y_well"])
    mrows = mlab.index[mlab.y_well.values >= 0]
    res["feature_medians_labeled_homes"] = {
        f: {"mecklenburg": None if pd.isna(mfeats.loc[mrows, f].median()) else round(float(mfeats.loc[mrows, f].median()), 2),
            "buncombe": None if pd.isna(fr[f].median()) else round(float(fr[f].median()), 2)} for f in FEATURES}
    res["feature_missing_share_labeled_homes"] = {f: round(float(fr[f].isna().mean()), 4) for f in FEATURES}
    res["home_types_labeled"] = {k: int(v) for k, v in base.duse.loc[rows].value_counts().items()}

    # (b) TRANSFER from Mecklenburg (and Gaston, full features only)
    mm, minfo, thr_epa_m = meck_models(a.M, a.B, FEATURE_SETS)
    res["provenance"]["transfer_model"] = ("LightGBM (train.PARAMS) trained on every labeled Mecklenburg home "
                                           "(results_meck.json label rules); cutoff from a 3-fold inner spatial split "
                                           "of those homes by block group")
    res["provenance"]["mecklenburg_training"] = {**minfo, "cutoffs": {k: round(v["thr"], 4) for k, v in mm.items()}}
    res["transfer"] = {}
    for name, m in mm.items():
        p = m["booster"].predict(feats.loc[rows, m["cols"]])
        d = transfer_frame(rows, y, p, m["thr"], base, thr_epa_m)
        res["transfer"][name] = block(d, base, sy, boot and name == "full16")
        print(f"== TRANSFER (Mecklenburg model) {name}")
        [print("  ", k, v) for k, v in short(res["transfer"][name]["pooled"]).items()]
    p_all = mm["full16"]["booster"].predict(feats[FEATURES])
    res["transfer_deployment_all_homes"] = {
        "homes": int(len(feats)), "predicted_well": int((p_all >= mm["full16"]["thr"]).sum()),
        "predicted_well_by_published_group": {k: int(v) for k, v in
                                              pd.Series(p_all >= mm["full16"]["thr"]).groupby(base.group.values).sum().items()},
        "homes_by_published_group": {k: int(v) for k, v in base.group.value_counts().items()}}
    if os.path.exists(f"{a.G}/model_lgbm.txt"):
        gb, gthr, gthr_epa = gaston_model(a.G)
        dg = transfer_frame(rows, y, gb.predict(feats.loc[rows, FEATURES]), gthr, base, gthr_epa)
        res["transfer_gaston_model"] = {"cutoff": round(float(gthr), 4), **block(dg, base, sy, boot=False)}
        print("== TRANSFER (Gaston model)")
        [print("  ", k, v) for k, v in short(res["transfer_gaston_model"]["pooled"]).items()]

    # (a) LOCAL
    bgm = base.blockgroup.loc[rows].values
    tlm = tiles(homes.x_ft.loc[rows].values, homes.y_ft.loc[rows].values)
    dom = np.full(len(rows), "buncombe")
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
        res["local"][scheme] = {**block(ds.reset_index(drop=True), base, sy, boot and scheme == "bg5"), "folds": folds}
    for name, cols in FEATURE_SETS.items():
        if name == "full16":
            continue
        cv_v = run_cv(feats.loc[rows, cols], y, bgm, tlm, dom, ["bg5"])
        dv = predictions(cv_v, base, lab.y_well)
        res["local"][f"bg5_{name}"] = {"pooled": method_table(dv),
                                       "subgroups": {k: method_table(dv[mk]) for k, mk in
                                                     subgroup_masks(dv, base, sy).items() if reportable(dv[mk])}}
    final = fit(X, y)
    gain = final.booster_.feature_importance("gain")
    res["local_feature_importance_gain_share"] = {f: round(float(v / gain.sum()), 4) for f, v in
                                                  sorted(zip(FEATURES, gain), key=lambda z: -z[1])}
    print("== LOCAL bg5"); [print("  ", k, v) for k, v in short(res["local"]["bg5"]["pooled"]).items()]

    # label-rule sensitivity: transfer (Mecklenburg model, full16) and local bg5 under each pre-registered version
    sens = {}
    for tag in labels_buncombe.variants(a.B):
        f = f"{a.B}/labels_{tag}.parquet"
        if not os.path.exists(f):
            continue
        lt = pd.read_parquet(f)
        k = lt.y_well.values >= 0
        r_t, y_t = lt.index[k], lt.y_well.values[k].astype(int)
        p_t = mm["full16"]["booster"].predict(feats.loc[r_t, FEATURES])
        cv_t = run_cv(feats.loc[r_t, FEATURES], y_t, base.blockgroup.loc[r_t].values,
                      tiles(homes.x_ft.loc[r_t].values, homes.y_ft.loc[r_t].values), np.full(len(r_t), "b"), ["bg5"])
        sens[tag] = {"n": int(k.sum()), "n_well": int(y_t.sum()),
                     "transfer_full16": short(method_table(transfer_frame(r_t, y_t, p_t, mm["full16"]["thr"], base,
                                                                          thr_epa_m))),
                     "local_bg5": short(method_table(predictions(cv_t, base, lt.y_well)))}
        print(f"== label variant {tag}: transfer F1 {sens[tag]['transfer_full16']['model']['f1']} "
              f"local F1 {sens[tag]['local_bg5']['model']['f1']}")
    res["label_sensitivity"] = sens
    json.dump(suppress(res), open(a.OUT, "w"), indent=1, default=float)
    print("wrote", a.OUT)


if __name__ == "__main__":
    main()

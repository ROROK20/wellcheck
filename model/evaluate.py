"""Score the cross-validated model against the baselines and write AGGREGATE metrics to results.json.

Methods compared on exactly the same held-out homes:
  model            gradient boosting probability, cutoff chosen inside the training folds (train.py)
  epa_block_050    EPA 2020 block estimate applied to every home: well if block wells / housing units >= 0.5
  epa_block_cal    same EPA block share, cutoff re-chosen on each fold's TRAINING homes to maximize F1
  rule_outside     "outside every public water service area (EPA v3) = well"
  rule_wellcheck   WellCheck's published label-free rule: outside every service area AND in unincorporated county
Positive class = well (presumed; see labels.py). AUC for the yes/no rules equals their balanced accuracy.

Only aggregate numbers are written (no house-level rows). Usage:
    python evaluate.py GASTON_DIR OUT_JSON [--tags pos25_neg300,...]
"""
import argparse
import datetime
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from train import best_f1_threshold

METHODS = ["model", "epa_block_050", "epa_block_cal", "rule_outside", "rule_wellcheck"]
N_BOOT = 1000


def metrics(y, pred, score):
    y = np.asarray(y).astype(int); pred = np.asarray(pred).astype(bool); score = np.asarray(score, dtype=float)
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    both = 0 < y.sum() < len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(n=int(len(y)), n_well=int(y.sum()), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=round(prec, 4), recall=round(rec, 4),
                f1=round(f1_score(y, pred, zero_division=0), 4),
                auc=round(roc_auc_score(y, score), 4) if both else None,
                avg_precision=round(average_precision_score(y, score), 4) if both else None,
                balanced_accuracy=round(0.5 * (rec + (tn / (tn + fp) if tn + fp else 0.0)), 4))


def predictions(cv, base, y_all):
    """Per held-out home: prediction and score for every method. Calibrated EPA cutoff from the fold's train rows."""
    out = []
    for fold, te in cv.groupby("fold", sort=False):
        rows = te.row.values
        train_rows = cv.loc[(cv.scheme == te.scheme.iloc[0]) & (cv.fold != fold), "row"].values
        if te.scheme.iloc[0] == "utility":  # train rows for the utility scheme = the other utility
            train_rows = np.setdiff1d(cv.loc[cv.scheme == "utility", "row"].values, rows)
        share = base.epa_share
        thr_epa = best_f1_threshold(y_all.loc[train_rows].values, share.loc[train_rows].values)
        d = pd.DataFrame({"row": rows, "scheme": te.scheme.values, "fold": fold, "y": y_all.loc[rows].values})
        d["model_score"] = te.p_model.values
        d["model_pred"] = te.p_model.values >= te.thr_model.values
        d["epa_block_050_score"] = share.loc[rows].values
        d["epa_block_050_pred"] = share.loc[rows].values >= 0.5
        d["epa_block_cal_score"] = share.loc[rows].values
        d["epa_block_cal_pred"] = share.loc[rows].values >= thr_epa
        d["epa_block_cal_thr"] = thr_epa
        for r in ["rule_outside", "rule_wellcheck"]:
            d[f"{r}_score"] = base[r].loc[rows].values.astype(float)
            d[f"{r}_pred"] = base[r].loc[rows].values
        out.append(d)
    return pd.concat(out, ignore_index=True)


def method_table(d):
    return {m: metrics(d.y, d[f"{m}_pred"], d[f"{m}_score"]) for m in METHODS}


def cluster_bootstrap(d, groups, seed=0):
    """95% intervals for pooled F1/AUC of each method and for model-minus-baseline differences, resampling whole
    block groups with replacement."""
    rng = np.random.default_rng(seed)
    g = pd.Series(groups.loc[d.row].values)
    idx_by_g = {k: v.values for k, v in g.groupby(g).groups.items()}
    keys = np.array(list(idx_by_g))
    stats = {f"{m}_{s}": [] for m in METHODS for s in ("f1", "auc")}
    for _ in range(N_BOOT):
        take = np.concatenate([idx_by_g[k] for k in rng.choice(keys, len(keys), replace=True)])
        b = d.iloc[take]
        if not 0 < b.y.sum() < len(b):
            continue
        for m in METHODS:
            stats[f"{m}_f1"].append(f1_score(b.y, b[f"{m}_pred"], zero_division=0))
            stats[f"{m}_auc"].append(roc_auc_score(b.y, b[f"{m}_score"]))
    ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    res = {k: ci(v) for k, v in stats.items()}
    for m in METHODS[1:]:
        for s in ("f1", "auc"):
            diff = np.array(stats[f"model_{s}"]) - np.array(stats[f"{m}_{s}"])
            res[f"model_minus_{m}_{s}"] = ci(diff)
            res[f"model_minus_{m}_{s}_share_above_0"] = round(float((diff > 0).mean()), 4)
    res["n_resamples"] = len(stats["model_f1"]); res["resampled_unit"] = "2020 census block group"
    return res


def load_base(G):
    homes = pd.read_parquet(f"{G}/homes.parquet", columns=["GEOID20", "in_service_area", "group", "Est_Wells_2020",
                                                           "Housing_Units"])
    feats = pd.read_parquet(f"{G}/features.parquet", columns=["epa_well_share"])
    cmp_ = pd.read_csv(f"{G}/gaston_block_comparison.csv", dtype={"GEOID20": str})[["GEOID20", "split_block"]]
    base = pd.DataFrame(index=homes.index)
    base["epa_share"] = feats.epa_well_share.fillna(0.0)  # no EPA estimate for the block -> treated as not well
    base["epa_missing"] = feats.epa_well_share.isna()
    base["rule_outside"] = ~homes.in_service_area.astype(bool)
    base["rule_wellcheck"] = homes.group.eq("likely_well")
    base["inside_service_area"] = homes.in_service_area.astype(bool)
    base["group"] = homes.group
    base["blockgroup"] = homes.GEOID20.str[:12]
    base["split_block"] = homes.GEOID20.map(cmp_.set_index("GEOID20").split_block).fillna(False).astype(bool)
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("G"); ap.add_argument("OUT")
    ap.add_argument("--tags", default="")
    a = ap.parse_args()
    base = load_base(a.G)
    cv = pd.read_parquet(f"{a.G}/cv_predictions.parquet")
    lab = pd.read_parquet(f"{a.G}/labels.parquet")
    d = predictions(cv, base, lab.y_well)

    res = json.load(open(a.OUT)) if os.path.exists(a.OUT) else {}
    res["generated"] = datetime.date.today().isoformat()
    import features, labels, train  # noqa: E401  (constants recorded so every number traces to the code)
    res["provenance"] = {
        "scripts": ["public/model/load_downloads.py", "public/pipeline/build_block_table.py",
                    "public/pipeline/build_homes.py", "public/pipeline/compare_epa.py", "public/model/labels.py",
                    "public/model/features.py", "public/model/train.py", "public/model/evaluate.py",
                    "public/model/groups_with_mains.py"],
        "label_rules": {"public_if_connection_within_ft": labels.POS_FT, "well_if_no_connection_within_ft": labels.NEG_FT,
                        "tru_places": sorted(labels.TRU_PLACES), "excluded_home_types": sorted(labels.EXCLUDE_DUSE),
                        "excluded_parcel_uses": sorted(labels.EXCLUDE_PARCEL_USE),
                        "max_homes_per_parcel": labels.MAX_HOMES_PER_PARCEL, "new_build_year": labels.NEW_BUILD_YEAR},
        "features": features.FEATURES,
        "model": {"engine": "lightgbm" if train.HAVE_LGB else "sklearn HistGradientBoosting", "params": train.PARAMS,
                  "threshold": "F1-maximizing cutoff from a 3-fold spatial inner split of each outer training set"},
        "cv_schemes": {"bg5": "5 folds grouped by 2020 block group, stratified by label",
                       "tile2km5": "5 folds grouped by 2 km x 2 km tiles, stratified by label",
                       "utility": "train on one utility's labels, test on the other (TRU <-> Belmont)"},
        "bootstrap": f"{N_BOOT} resamples of whole block groups (bg5 out-of-fold predictions)"}
    res["positive_class"] = "well (presumed from absence of a utility connection; see METHOD.md)"
    lc = lab.groupby(["domain", "label"]).size()
    res["label_counts"] = {f"{k[0]}|{k[1]}": int(v) for k, v in lc.items()}
    res["labeled_by_wellcheck_group"] = {f"{k[0]}|{k[1]}": int(v) for k, v in
                                         lab[lab.y_well >= 0].join(base.group).groupby(["group", "label"]).size().items()}
    res["epa_share_missing_among_labeled"] = int(base.epa_missing.loc[lab.index[lab.y_well >= 0]].sum())
    res["schemes"] = {}
    for scheme, ds in d.groupby("scheme", sort=False):
        folds = []
        for fold, df in ds.groupby("fold", sort=False):
            folds.append({"fold": fold, "n": int(len(df)), "n_well": int(df.y.sum()),
                          "model_threshold": round(float(cv.loc[cv.fold == fold, "thr_model"].iloc[0]), 4),
                          "epa_calibrated_threshold": round(float(df.epa_block_cal_thr.iloc[0]), 4),
                          **{m: metrics(df.y, df[f"{m}_pred"], df[f"{m}_score"]) for m in METHODS}})
        res["schemes"][scheme] = {"pooled": method_table(ds), "folds": folds}
    bg = d[d.scheme == "bg5"]
    res["bootstrap_bg5"] = cluster_bootstrap(bg, base.blockgroup)
    sub = {}
    rows = bg.row.values
    for name, mask in {"inside_epa_service_area": base.inside_service_area.loc[rows].values,
                       "outside_epa_service_area": ~base.inside_service_area.loc[rows].values,
                       "in_split_blocks": base.split_block.loc[rows].values,
                       "domain_TRU": lab.domain.loc[rows].values == "TRU",
                       "domain_Belmont": lab.domain.loc[rows].values == "Belmont"}.items():
        sub[name] = method_table(bg[mask])
    res["subgroups_bg5"] = sub
    if os.path.exists(f"{a.G}/home_scores.parquet"):
        sc = pd.read_parquet(f"{a.G}/home_scores.parquet").join(base.group).join(lab.domain)
        res["deployment_all_homes"] = {
            "note": "final model applied to every home; accuracy is measured only inside the labeled utility areas",
            "homes": int(len(sc)), "predicted_well": int(sc.pred_well.sum()),
            "predicted_well_by_published_group": {k: int(v) for k, v in sc.groupby("group").pred_well.sum().items()},
            "homes_by_published_group": {k: int(v) for k, v in sc.group.value_counts().items()},
            "predicted_well_outside_labeled_areas": int(sc.pred_well[sc.domain == "none"].sum())}
    imp = pd.read_csv(f"{a.G}/feature_importance.csv")
    res["feature_importance_gain_share"] = {r.feature: round(float(r.gain_share), 4) for r in imp.itertuples()}

    sens = {}
    for tag in [t for t in a.tags.split(",") if t]:
        cvt = pd.read_parquet(f"{a.G}/cv_predictions_{tag}.parquet")
        labt = pd.read_parquet(f"{a.G}/labels_{tag}.parquet")
        dt = predictions(cvt, base, labt.y_well)
        sens[tag] = method_table(dt[dt.scheme == "bg5"])
    if sens:
        res["label_sensitivity_bg5"] = sens
    json.dump(res, open(a.OUT, "w"), indent=1)
    for scheme, v in res["schemes"].items():
        print(f"\n== {scheme} pooled")
        for m, s in v["pooled"].items():
            print(f"  {m:15s} P {s['precision']:.3f} R {s['recall']:.3f} F1 {s['f1']:.3f} AUC {s['auc']} AP {s['avg_precision']}")
    print("\nbootstrap (bg5):", {k: v for k, v in res["bootstrap_bg5"].items() if k.startswith("model_minus")})


if __name__ == "__main__":
    main()

"""How many local well records does a county need? Learning curve on Buncombe's well records. AGGREGATE output only.

Same logic as mecklenburg/learning_curve_meck.py (copied and adapted, not imported): the 5 outer folds of the local test
(StratifiedGroupKFold over whole 2020 census block groups, seed 0). Inside each fold's training side, whole block groups
are added in random order until they hold at least N well-record homes (and number at least 3, so the inner cutoff
split can run); the model trains on every labeled home in them
(wells and non-wells), its cutoff picked by an inner spatial split of that sample (train.inner_threshold); it is scored on
the untouched held-out fold. 5 draws per N. Baselines need no Buncombe labels and are scored on the same held-out homes:
EPA block estimate >= 0.5, WellCheck rule, and the model trained on all of Mecklenburg (transfer; saved by
evaluate_buncombe.py as BUNC_DIR/meck_model_full16.txt with its cutoff).

Positive = individual or shared well record; negatives include unrecorded wells, so precision is a lower bound.

Usage:
    python learning_curve_buncombe.py BUNC_DIR OUT_JSON [--sizes 50 100 300] [--repeats 5]
"""
import argparse
import datetime
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from evaluate import metrics  # noqa: E402
from features import FEATURES  # noqa: E402
from train import SEED, fit, inner_threshold  # noqa: E402


def load(B):
    feats = pd.read_parquet(f"{B}/features.parquet")
    lab = pd.read_parquet(f"{B}/labels.parquet", columns=["y_well"])
    homes = pd.read_parquet(f"{B}/homes.parquet", columns=["GEOID20", "group"])
    keep = lab.y_well.values >= 0
    X = feats.loc[keep, FEATURES].reset_index(drop=True)
    y = lab.y_well.values[keep].astype(int)
    bg = homes.GEOID20.str[:12].values[keep]
    epa = feats.epa_well_share.fillna(0.0).values[keep]
    rule = homes.group.eq("likely_well").values[keep]
    return X, y, bg, epa, rule


MIN_BLOCK_GROUPS = 3   # the inner spatial split that picks the cutoff (train.inner_threshold) needs 3 block groups


def sample_blockgroups(train_idx, y, bg, n_wells, rng):
    """Whole block groups, in random order, until they hold >= n_wells wells AND number at least MIN_BLOCK_GROUPS.
    (Mecklenburg's version had no minimum: its block groups hold few wells each. Many Buncombe block groups hold more
    than 50 well-record homes, so one block group could reach N alone.) Returns row indices."""
    tr_bg = bg[train_idx]
    wells_by_bg = pd.Series(y[train_idx]).groupby(tr_bg).sum()
    order = rng.permutation(wells_by_bg.index.values)
    cum = wells_by_bg.loc[order].cumsum().values
    k = max(int(np.searchsorted(cum, n_wells)) + 1, MIN_BLOCK_GROUPS)
    chosen = set(order[:k])
    return train_idx[np.isin(tr_bg, list(chosen))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("B")
    ap.add_argument("out_json")
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 300])
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()

    X, y, bg, epa, rule = load(a.B)
    print(f"labeled homes {len(y)}, well-record homes {y.sum()}, block groups {len(np.unique(bg))}")
    outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, bg))
    test_rows = np.concatenate([te for _, te in outer])
    base = {"epa_block_050": metrics(y[test_rows], epa[test_rows] >= 0.5, epa[test_rows]),
            "rule_wellcheck": metrics(y[test_rows], rule[test_rows], rule[test_rows].astype(float))}
    mpath = f"{a.B}/meck_model_full16.txt"
    if os.path.exists(mpath):
        thr = json.load(open(f"{a.B}/meck_model_full16.json"))["threshold"]
        p = lgb.Booster(model_file=mpath).predict(X)
        base["transfer_mecklenburg_model"] = metrics(y[test_rows], p[test_rows] >= thr, p[test_rows])

    sizes = sorted(a.sizes) + ["all"]
    results = []
    t0 = time.time()
    for n in sizes:
        reps = 1 if n == "all" else a.repeats
        for r in range(reps):
            rng = np.random.default_rng(1000 + r)
            p_all = np.zeros(len(y)); pred_all = np.zeros(len(y), dtype=bool)
            used_wells, used_homes = [], []
            for tr, te in outer:
                rows = tr if n == "all" else sample_blockgroups(tr, y, bg, n, rng)
                Xs, ys, gs = X.iloc[rows], y[rows], bg[rows]
                thr = inner_threshold(Xs, ys, gs)
                p = fit(Xs, ys).predict_proba(X.iloc[te])[:, 1]
                p_all[te] = p; pred_all[te] = p >= thr
                used_wells.append(int(ys.sum())); used_homes.append(len(rows))
            m = metrics(y[test_rows], pred_all[test_rows], p_all[test_rows])
            m.update(n_target=n, repeat=r, mean_train_wells=float(np.mean(used_wells)),
                     mean_train_homes=float(np.mean(used_homes)))
            results.append(m)
            print(f"N={n} rep={r} wells~{np.mean(used_wells):.0f} homes~{np.mean(used_homes):.0f} "
                  f"F1 {m['f1']:.3f} AUC {m['auc']:.3f} recall {m['recall']:.3f} prec {m['precision']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(results)
    summary = []
    for n, g in df.groupby("n_target", sort=False):
        row = {"n_target": n, "repeats": len(g), "mean_train_wells": round(g.mean_train_wells.mean(), 1),
               "mean_train_homes": round(g.mean_train_homes.mean(), 1)}
        for k in ["f1", "auc", "avg_precision", "recall", "precision"]:
            row[k] = {"mean": round(g[k].mean(), 4), "min": round(g[k].min(), 4), "max": round(g[k].max(), 4)}
        for b in base:
            row[f"beats_{b}_f1_all_repeats"] = bool((g.f1 > base[b]["f1"]).all())
            row[f"beats_{b}_auc_all_repeats"] = bool((g.auc > base[b]["auc"]).all())
        summary.append(row)
    first = next((s["n_target"] for s in summary
                  if s["beats_epa_block_050_f1_all_repeats"] and s["beats_rule_wellcheck_f1_all_repeats"]), None)
    out = {"generated": datetime.date.today().isoformat(),
           "what": "Learning curve: model trained on whole Buncombe block groups holding >= N well-record homes, scored "
                   "on held-out block groups (5 outer folds); baselines need no Buncombe labels.",
           "precision_note": "Precision is a lower bound: unrecorded wells count as negatives.",
           "baselines": base, "summary": summary,
           "smallest_n_beating_epa_and_rule_on_f1_in_every_repeat": first,
           "runs": [{k: r[k] for k in ("n_target", "repeat", "mean_train_wells", "mean_train_homes", "f1", "auc",
                                       "recall", "precision", "avg_precision")} for r in results]}
    with open(a.out_json, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(json.dumps({"baselines_f1": {k: v["f1"] for k, v in base.items()}, "smallest_n": first}, indent=2))


if __name__ == "__main__":
    main()

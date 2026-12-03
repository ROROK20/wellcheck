"""How many local well records does a new county need? Learning curve on Wake's real labels. AGGREGATE output only.

Same logic as mecklenburg/learning_curve_meck.py. Outer test: the same
5 folds as the local test (StratifiedGroupKFold over whole 2020 census block groups, seed 0). Inside each fold's
training side, simulate a county that has digitized records for only part of its area: shuffle the training block
groups and add whole block groups until they hold at least N recorded wells; train on every labeled home in those
block groups. One change from Mecklenburg: the sample also needs at least 3 block groups, because the cutoff is picked
by a 3-fold inner spatial split of the sample (train.inner_threshold) and some Wake block groups alone hold 50+ wells.
Score on the untouched held-out fold. Several draws per N.

Reference points on the same held-out homes: EPA block estimate >= 0.5 and the WellCheck rule (no local labels), and
N = 0: the Mecklenburg-trained model applied unchanged (evaluate_wake.py writes its scores privately to
WAKE_DIR/transfer_scores.parquet and its cutoff to WAKE_DIR/transfer_cutoffs.csv).

Positive = home tied to a qualifying well record; precision is a lower bound for every method.

Usage:
    python learning_curve_wake.py WAKE_DIR OUT_JSON [--sizes 50 100 300] [--repeats 5]
"""
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, MODEL)
sys.path.insert(0, os.path.join(MODEL, "mecklenburg"))
sys.path.insert(0, HERE)
from evaluate import metrics  # noqa: E402
from features import FEATURES  # noqa: E402
from suppress_wake import suppress  # noqa: E402
from train import SEED, fit, inner_threshold  # noqa: E402


MIN_GROUPS = 3


def sample_blockgroups(train_idx, y, bg, n_wells, rng, min_groups=MIN_GROUPS):
    """Whole block groups, in random order, until they hold >= n_wells wells AND number >= min_groups.
    (mecklenburg/learning_curve_meck.py's sampler plus the min_groups condition.) Returns row indices."""
    tr_bg = bg[train_idx]
    wells_by_bg = pd.Series(y[train_idx]).groupby(tr_bg).sum()
    order = rng.permutation(wells_by_bg.index.values)
    cum = wells_by_bg.loc[order].cumsum().values
    k = max(int(np.searchsorted(cum, n_wells)) + 1, min_groups)
    chosen = set(order[:k])
    return train_idx[np.isin(tr_bg, list(chosen))]


def load(W):
    feats = pd.read_parquet(f"{W}/features.parquet")
    lab = pd.read_parquet(f"{W}/labels.parquet", columns=["y_well"])
    homes = pd.read_parquet(f"{W}/homes.parquet", columns=["GEOID20", "group"])
    sc = pd.read_parquet(f"{W}/transfer_scores.parquet", columns=["meck_full16"])
    thr = float(pd.read_csv(f"{W}/transfer_cutoffs.csv", index_col=0).loc["full16", "thr"])
    keep = lab.y_well.values >= 0
    X = feats.loc[keep, FEATURES].reset_index(drop=True)
    y = lab.y_well.values[keep].astype(int)
    bg = homes.GEOID20.str[:12].values[keep]
    epa = feats.epa_well_share.fillna(0.0).values[keep]
    rule = homes.group.eq("likely_well").values[keep]
    meck = sc.meck_full16.values[keep]
    return X, y, bg, epa, rule, meck, thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("W")
    ap.add_argument("out_json")
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 300])
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()

    X, y, bg, epa, rule, meck, thr = load(a.W)
    print(f"labeled homes {len(y)}, wells {y.sum()}, block groups {len(np.unique(bg))}")
    outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, bg))
    test_rows = np.concatenate([te for _, te in outer])
    base = {"epa_block_050": metrics(y[test_rows], epa[test_rows] >= 0.5, epa[test_rows]),
            "rule_wellcheck": metrics(y[test_rows], rule[test_rows], rule[test_rows].astype(float)),
            "transfer_from_mecklenburg_n0": metrics(y[test_rows], meck[test_rows] >= thr, meck[test_rows])}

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
                thr_s = inner_threshold(Xs, ys, gs)
                p = fit(Xs, ys).predict_proba(X.iloc[te])[:, 1]
                p_all[te] = p; pred_all[te] = p >= thr_s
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
    first_t = next((s["n_target"] for s in summary if s["beats_transfer_from_mecklenburg_n0_f1_all_repeats"]), None)
    out = {"generated": datetime.date.today().isoformat(),
           "what": "Learning curve (Wake): model trained on whole block groups holding >= N recorded wells, scored on "
                   "held-out block groups (5 outer folds); EPA, the rule and the Mecklenburg-trained model (N = 0) "
                   "need no Wake labels.",
           "precision_note": "Precision is a lower bound: unrecorded older wells count as negatives.",
           "baselines": base, "summary": summary,
           "smallest_n_beating_epa_and_rule_on_f1_in_every_repeat": first,
           "smallest_n_beating_mecklenburg_transfer_on_f1_in_every_repeat": first_t,
           "runs": df.to_dict(orient="records")}
    with open(a.out_json, "w") as f:
        json.dump(suppress(out), f, indent=2, default=str)
    print(json.dumps({"baselines_f1": {k: v["f1"] for k, v in base.items()},
                      "baselines_auc": {k: v["auc"] for k, v in base.items()},
                      "smallest_n": first, "smallest_n_beating_transfer": first_t}, indent=2))


if __name__ == "__main__":
    main()

"""How many local well records does a county need? Learning curve on Mecklenburg's real labels. AGGREGATE output only.

Outer test: the same 5 folds as the local test (StratifiedGroupKFold over whole 2020 census block groups, seed 0).
Inside each fold's training side, simulate a county that has digitized records for only part of its area: shuffle
the training block groups and add whole block groups until they hold at least N permitted wells; train on every
labeled home in those block groups (wells and non-wells). The yes/no cutoff is picked by an inner spatial split of
that training sample (train.inner_threshold), exactly as in the main test. Score on the untouched held-out fold.
Repeat each N several times with different block-group draws. Baselines (EPA block estimate >= 0.5, WellCheck rule)
are scored on the same held-out homes; they need no local labels.

Positive = permitted drinking-water well on record; negatives include unrecorded older wells, so precision is a
lower bound for every method (see METHOD.md).

Usage:
    python learning_curve_meck.py MECK_DIR OUT_JSON [--sizes 25 50 100 250 500 1000] [--repeats 5]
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
sys.path.insert(0, os.path.dirname(HERE))
from evaluate import metrics  # noqa: E402
from features import FEATURES  # noqa: E402
from train import SEED, fit, inner_threshold  # noqa: E402


def load(M):
    feats = pd.read_parquet(f"{M}/features.parquet")
    lab = pd.read_parquet(f"{M}/labels.parquet", columns=["y_well"])
    homes = pd.read_parquet(f"{M}/homes.parquet", columns=["GEOID20", "group"])
    keep = lab.y_well.values >= 0
    X = feats.loc[keep, FEATURES].reset_index(drop=True)
    y = lab.y_well.values[keep].astype(int)
    bg = homes.GEOID20.str[:12].values[keep]
    epa = feats.epa_well_share.fillna(0.0).values[keep]
    rule = homes.group.eq("likely_well").values[keep]
    return X, y, bg, epa, rule


def sample_blockgroups(train_idx, y, bg, n_wells, rng):
    """Whole block groups, in random order, until they hold >= n_wells wells. Returns row indices."""
    tr_bg = bg[train_idx]
    wells_by_bg = pd.Series(y[train_idx]).groupby(tr_bg).sum()
    order = rng.permutation(wells_by_bg.index.values)
    cum = wells_by_bg.loc[order].cumsum().values
    k = int(np.searchsorted(cum, n_wells)) + 1
    chosen = set(order[:k])
    return train_idx[np.isin(tr_bg, list(chosen))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("M")
    ap.add_argument("out_json")
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 250, 500, 1000])
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()

    X, y, bg, epa, rule = load(a.M)
    print(f"labeled homes {len(y)}, permitted wells {y.sum()}, block groups {len(np.unique(bg))}")
    outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, bg))

    # Baselines on the pooled held-out homes (identical for every N).
    test_rows = np.concatenate([te for _, te in outer])
    base = {"epa_block_050": metrics(y[test_rows], epa[test_rows] >= 0.5, epa[test_rows]),
            "rule_wellcheck": metrics(y[test_rows], rule[test_rows], rule[test_rows].astype(float))}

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
        row["beats_epa_f1_all_repeats"] = bool((g.f1 > base["epa_block_050"]["f1"]).all())
        row["beats_rule_f1_all_repeats"] = bool((g.f1 > base["rule_wellcheck"]["f1"]).all())
        summary.append(row)
    first = next((s["n_target"] for s in summary
                  if s["beats_epa_f1_all_repeats"] and s["beats_rule_f1_all_repeats"]), None)
    out = {"generated": datetime.date.today().isoformat(),
           "what": "Learning curve: model trained on whole block groups holding >= N permitted wells, scored on "
                   "held-out block groups (5 outer folds); baselines need no local labels.",
           "precision_note": "Precision is a lower bound: unrecorded older wells count as negatives.",
           "baselines": base, "summary": summary,
           "smallest_n_beating_epa_and_rule_on_f1_in_every_repeat": first,
           "runs": df.to_dict(orient="records")}
    with open(a.out_json, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(json.dumps({"baselines_f1": {k: v["f1"] for k, v in base.items()},
                      "smallest_n": first}, indent=2))


if __name__ == "__main__":
    main()

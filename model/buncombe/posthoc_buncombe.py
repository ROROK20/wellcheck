"""POST-HOC checks on the Buncombe local model, added AFTER the main results were seen. Writes AGGREGATE metrics into
results_buncombe.json under "posthoc" (the pre-registered results in that file are not changed).

Why: in the main local test the model's yes/no picks almost never include homes built before 2005 (recall on those
well-record homes is about 2%), and year built is its second-largest feature. Records before 2005 are sparse (about
1 in 7 likely-well homes built 1975-2004 has one, against about half of those built 2005 or later), so a model trained
on these labels can learn where records exist rather than where wells are. Two checks, same protocol as the main
local test (5 folds holding out whole 2020 block groups, LightGBM train.PARAMS, cutoff from an inner spatial split):

  no_year_built        all labeled homes, the 15 features other than year built.
  cleaner_subset_only  trained AND tested only on homes built in or after the records-start year (2005), where records
                       are much more complete; block-group bootstrap (1,000) for intervals.

Usage:
    python posthoc_buncombe.py BUNC_DIR RESULTS_JSON --records-start-year YEAR
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import evaluate_buncombe as eb  # noqa: E402  (also patches train.fit for feature sets without the categorical column)
from evaluate import cluster_bootstrap, method_table, predictions  # noqa: E402
from features import FEATURES  # noqa: E402
from train import run_cv, tiles  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("B"); ap.add_argument("RESULTS")
    ap.add_argument("--records-start-year", type=int, required=True)
    a = ap.parse_args()
    sy = a.records_start_year
    homes = pd.read_parquet(f"{a.B}/homes.parquet", columns=["GEOID20", "x_ft", "y_ft", "in_service_area", "group",
                                                             "unincorporated", "DUSE"])
    feats = pd.read_parquet(f"{a.B}/features.parquet")
    lab = pd.read_parquet(f"{a.B}/labels.parquet")
    base = eb.base_table(a.B, homes, feats)
    keep = lab.y_well.values >= 0
    rows = lab.index[keep]
    y = lab.y_well.values[keep].astype(int)
    out = {"note": "POST-HOC: decided after seeing the main results; see posthoc_buncombe.py for why"}

    cols = [f for f in FEATURES if f != "year_built"]
    cv = run_cv(feats.loc[rows, cols], y, base.blockgroup.loc[rows].values,
                tiles(homes.x_ft.loc[rows].values, homes.y_ft.loc[rows].values), np.full(len(rows), "b"), ["bg5"])
    d = predictions(cv, base, lab.y_well)
    masks = eb.subgroup_masks(d, base, sy)
    out["no_year_built"] = {"pooled": method_table(d),
                            "subgroups": {k: method_table(d[m]) for k, m in masks.items() if eb.reportable(d[m])},
                            "equal_budget": {m: eb.recall_at_budget(d, m) for m in ["rule_wellcheck", "epa_block_050"]}}
    print("no_year_built:", eb.short(out["no_year_built"]["pooled"])["model"])

    clean = keep & (feats.year_built.values >= sy)
    r2 = lab.index[clean]
    y2 = lab.y_well.values[clean].astype(int)
    cv2 = run_cv(feats.loc[r2, FEATURES], y2, base.blockgroup.loc[r2].values,
                 tiles(homes.x_ft.loc[r2].values, homes.y_ft.loc[r2].values), np.full(len(r2), "b"), ["bg5"])
    d2 = predictions(cv2, base, lab.y_well)
    m2 = eb.subgroup_masks(d2, base, sy)
    out["cleaner_subset_only"] = {
        "trained_and_tested_on": f"homes built {sy} or later", "n": int(len(r2)), "n_well": int(y2.sum()),
        "pooled": method_table(d2),
        "subgroups": {k: method_table(d2[m2[k]]) for k in ["inside_epa_service_area", "outside_epa_service_area",
                                                           "unincorporated", "incorporated"] if eb.reportable(d2[m2[k]])},
        "equal_budget": {m: eb.recall_at_budget(d2, m) for m in ["rule_wellcheck", "epa_block_050"]},
        "bootstrap": cluster_bootstrap(d2, base.blockgroup)}
    print("cleaner_subset_only:", eb.short(out["cleaner_subset_only"]["pooled"])["model"])

    res = json.load(open(a.RESULTS))
    res["posthoc"] = eb.suppress(out)
    # For side-by-side reading only: Mecklenburg's headline numbers, copied from its own results file
    mp = os.path.join(os.path.dirname(HERE), "mecklenburg", "results_meck.json")
    if os.path.exists(mp):
        rm = json.load(open(mp))
        pick = lambda t: {m: {k: t[m][k] for k in ("n", "n_well", "precision", "recall", "f1", "auc")}
                          for m in ("model", "epa_block_050", "rule_wellcheck")}
        res["reference_mecklenburg"] = {
            "source": "public/model/mecklenburg/results_meck.json (copied, not recomputed)",
            "local_bg5": pick(rm["local"]["bg5"]["pooled"]),
            "local_bg5_cleaner_subset_2005": pick(rm["local"]["bg5"]["subgroups"]["built_2005_or_later"]),
            "local_bg5_inside_epa_service_area": pick(rm["local"]["bg5"]["subgroups"]["inside_epa_service_area"]),
            "transfer_gaston_model": pick(rm["transfer"]["full16"]["pooled"])}
    json.dump(res, open(a.RESULTS, "w"), indent=1, default=float)
    print("updated", a.RESULTS)


if __name__ == "__main__":
    main()

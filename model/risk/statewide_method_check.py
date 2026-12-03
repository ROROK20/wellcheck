"""Method check with more positives: does the arsenic risk score rank NEW over-limit wells better than a fixed
1,000-ft buffer around known ones, across all of North Carolina?

Why: Gaston alone has only about a dozen held-out wells over the limit, too few for a firm answer. This repeats the
same temporal design on every located state-lab test in NC. It checks the METHOD (kernel score vs buffer), not
Gaston's list. There is no statewide home table, so "equal mailing size" here means an equal number of held-out
TESTED WELLS flagged: the buffer flags the K held-out wells within R ft of a training-period over-limit well; the
score flags its top K held-out wells. (Gaston's head-to-head on homes is in arsenic_risk.py.)

Design (fixed before running; same rules as arsenic_risk.DESIGN):
  * Locations: statewide rule (precise geocoded point, not a shared centroid; one location per street key or point).
  * Train: wells with arsenic results 2009-2013 (labels from those years). Held out: wells first tested 2014-2018,
    more than 50 ft from every training well.
  * Score: same kernel; h and m chosen by cross-validated log loss on statewide training wells (same grid).
  * AUC with county-cluster bootstrap; equal-K comparison at R = 500, 1,000, 2,000 ft with bootstrap intervals.
Aggregate only; counts of 1-4 hidden.

Usage: python statewide_method_check.py PWQD_NC.parquet OUT_PUBLIC_JSON
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arsenic_wells as aw  # noqa: E402
from arsenic_risk import DESIGN, auc_block, boot_auc_diff, cv_kernel, diff_ci, kernel_risk, top_n  # noqa: E402
from suppress_risk import diff, frac, leaks, suppress  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pwqd"); ap.add_argument("out_json")
    a = ap.parse_args()
    seed = DESIGN["seed"] + 500
    t = pd.read_parquet(a.pwqd)
    rows, wells, wcounts = aw.build_wells(t, None, None, None)
    wcounts = {k: wcounts[k] for k in ("rows_in_input", "rows_with_arsenic_result",
                                       "centroid_points_dropped_statewide", "arsenic_results_in_region")}
    wcounts["located_arsenic_results"] = wcounts.pop("arsenic_results_in_region")
    wcounts["located_wells"] = int(len(wells))
    wells["cluster"] = wells.county.astype(str).str.upper()

    tr = aw.summarize(rows, wells, DESIGN["train_years"])
    tr_xy = tr[["x_ft", "y_ft"]].values; tr_y = tr.over.values.astype(float)
    tab, best, _, _ = cv_kernel(tr_xy, tr_y, DESIGN["h_grid_ft"], DESIGN["m_grid"], DESIGN["cv_folds"],
                                DESIGN["cv_repeats"], seed)
    h, m = best["h_ft"], best["m"]

    first = aw.first_year_any(rows)
    ho = aw.summarize(rows, wells, DESIGN["test_years"])
    ho = ho[ho.well_id.map(first) >= DESIGN["test_years"][0]]
    d_tr, _ = cKDTree(tr_xy).query(ho[["x_ft", "y_ft"]].values)
    n_same = int((d_tr <= DESIGN["same_well_ft"]).sum())
    ho = ho[d_tr > DESIGN["same_well_ft"]].reset_index(drop=True)
    xy = ho[["x_ft", "y_ft"]].values
    ho["risk"], _ = kernel_risk(tr_xy, tr_y, xy, h, m)
    seeds = tr[tr.over][["x_ft", "y_ft"]].values
    ho["d_seed"], _ = cKDTree(seeds).query(xy)
    y = ho.over.values.astype(int); g = ho.cluster.values

    auc = {"wellcheck_risk": auc_block(y, ho.risk.values, g, seed + 1),
           "county_buffer_1000ft_inside": auc_block(y, (ho.d_seed <= 1000).astype(float).values, g, seed + 2),
           "county_distance_to_nearest_elevated_well": auc_block(y, -ho.d_seed.values, g, seed + 3),
           "risk_minus_distance_auc_ci95": boot_auc_diff(y, ho.risk.values, -ho.d_seed.values, g,
                                                         DESIGN["n_boot"], seed + 4)}
    eq, eq_c = {}, {}
    pos = y.astype(bool)
    for radius in DESIGN["radii_ft"]:
        buf = (ho.d_seed <= radius).values
        k = int(buf.sum())
        top = top_n(ho.risk.values, k, ho.well_id.values)
        fb = frac((buf & pos).sum(), pos.sum(), link=f"buf|{radius}")
        ft = frac((top & pos).sum(), pos.sum(), link=f"top|{radius}")
        eq[f"radius_{radius}ft"] = {
            "radius_ft": radius, "heldout_wells_flagged_each": k,
            "buffer_over_limit_wells_reached": fb, "risk_top_k_over_limit_wells_reached": ft,
            "buffer_over_limit_share_of_flagged": frac((buf & pos).sum(), k, link=f"buf|{radius}"),
            "risk_over_limit_share_of_flagged": frac((top & pos).sum(), k, link=f"top|{radius}"),
            "risk_minus_buffer": diff(ft, fb, **diff_ci(top, buf, pos, g, seed + 5 + radius)),
        }
        # Added AFTER the first run (labelled as such in the output): each county ranks its own wells, as a health
        # department would; the global top K above lets a few counties take most of the list.
        top_c = np.zeros(len(ho), bool)
        for c, idx in ho.groupby("cluster").indices.items():
            kc = int(buf[idx].sum())
            if kc:
                top_c[idx[top_n(ho.risk.values[idx], kc, ho.well_id.values[idx])]] = True
        ftc = frac((top_c & pos).sum(), pos.sum(), link=f"topc|{radius}")
        eq_c[f"radius_{radius}ft"] = {
            "radius_ft": radius, "heldout_wells_flagged_each": k,
            "buffer_over_limit_wells_reached": fb, "risk_top_k_within_each_county_over_limit_wells_reached": ftc,
            "risk_within_county_minus_buffer": diff(ftc, fb, **diff_ci(top_c, buf, pos, g, seed + 7 + radius)),
        }
    res = {
        "generated": datetime.date.today().isoformat(),
        "what": ("Method check, all NC located state-lab tests: kernel arsenic risk vs a fixed buffer around known "
                 "over-limit wells, at an equal number of held-out tested wells flagged. Aggregate only."),
        "design": {k: DESIGN[k] for k in ("train_years", "test_years", "same_well_ft", "h_grid_ft", "m_grid",
                                          "cv_folds", "cv_repeats", "radii_ft", "n_boot")},
        "data": {"well_table": wcounts,
                 "training_wells": int(len(tr)), "training_over_limit": int(tr.over.sum()),
                 "heldout_dropped_within_50ft": n_same, "heldout_wells": int(len(ho)),
                 "heldout_over_limit": int(y.sum()), "counties_with_heldout_wells": int(pd.Series(g).nunique())},
        "cv_training_period": {"chosen": best},
        "auc_heldout_wells": auc,
        "equal_number_flagged": eq,
        "equal_number_flagged_within_each_county": {
            "note": ("Added after the first run (not in the original design): the same K per county, each county "
                     "ranking only its own held-out wells."), **eq_c},
    }
    pub = suppress(json.loads(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o))))
    assert not leaks(pub), leaks(pub)
    Path(a.out_json).write_text(json.dumps(pub, indent=2) + "\n")
    print(json.dumps({k: pub[k] for k in ("data", "cv_training_period", "auc_heldout_wells", "equal_number_flagged",
                                              "equal_number_flagged_within_each_county")},
                     indent=1))


if __name__ == "__main__":
    main()

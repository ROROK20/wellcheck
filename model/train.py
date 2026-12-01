"""Train and cross-validate the WellCheck house-level well classifier with SPATIAL folds.

Spatial schemes (whole areas are held out, never random homes):
  bg5       5 folds grouped by 2020 census block group, stratified so each fold has a similar share of wells
  tile2km5  5 folds grouped by 2 km x 2 km map tiles
  utility   leave one utility out: train on Two Rivers Utilities (Gastonia) labels, test on Belmont, and the reverse

Inside every outer training set, a 3-fold inner spatial split picks the probability threshold that maximizes F1;
the outer test fold never influences the model or the threshold.

Writes (PRIVATE, house-level, stay in data/):
  GASTON_DIR/cv_predictions[_TAG].parquet   out-of-fold probability, fold and threshold per labeled home
  GASTON_DIR/home_scores[_TAG].parquet      final model probability for every home (default tag only)
  GASTON_DIR/model_lgbm[_TAG].txt           final model trained on all labels (default tag only)
Writes aggregate feature importance to GASTON_DIR/feature_importance[_TAG].csv.

Usage:
    python train.py GASTON_DIR [--labels FILE] [--tag TAG] [--schemes bg5,tile2km5,utility]
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from features import CATEGORICAL, FEATURES

try:
    import lightgbm as lgb
    HAVE_LGB = True
except Exception:  # pragma: no cover - fallback when lightgbm cannot load
    HAVE_LGB = False
    from sklearn.ensemble import HistGradientBoostingClassifier

SEED = 0
TILE_FT = 2000 / 0.3048  # 2 km in feet
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1)


def new_model():
    if HAVE_LGB:
        return lgb.LGBMClassifier(**PARAMS)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED,
                                          categorical_features=[FEATURES.index(c) for c in CATEGORICAL])


def fit(X, y):
    m = new_model()
    if HAVE_LGB:
        m.fit(X, y, categorical_feature=CATEGORICAL)
    else:
        m.fit(X, y)
    return m


def best_f1_threshold(y, p):
    """Probability cutoff that maximizes F1 on (y, p). Ties go to the higher cutoff."""
    grid = np.unique(np.round(p, 4))
    if len(grid) > 400:
        grid = np.quantile(p, np.linspace(0, 1, 401))
    scores = [f1_score(y, p >= t, zero_division=0) for t in grid]
    best = np.flatnonzero(np.isclose(scores, max(scores)))[-1]
    return float(grid[best])


def inner_threshold(X, y, groups):
    """Spatial inner CV on a training set: out-of-fold probabilities -> F1-maximizing cutoff."""
    n_splits = min(3, len(np.unique(groups)))
    oof = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED + 1).split(X, y, groups):
        oof[te] = fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return best_f1_threshold(y, oof)


def tiles(x_ft, y_ft):
    return (np.floor(x_ft / TILE_FT).astype(int).astype(str) + "_" + np.floor(y_ft / TILE_FT).astype(int).astype(str))


def folds(scheme, y, blockgroup, tile, domain):
    """Yield (fold_name, train_idx, test_idx)."""
    if scheme in ("bg5", "tile2km5"):
        g = blockgroup if scheme == "bg5" else tile
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        for k, (tr, te) in enumerate(sgkf.split(np.zeros(len(y)), y, g)):
            yield f"{scheme}_f{k}", tr, te
    elif scheme == "utility":
        for test_dom in np.unique(domain):
            te = np.flatnonzero(domain == test_dom)
            tr = np.flatnonzero(domain != test_dom)
            yield f"utility_test_{test_dom}", tr, te
    else:
        raise ValueError(scheme)


def run_cv(X, y, blockgroup, tile, domain, schemes):
    rows = []
    for scheme in schemes:
        for name, tr, te in folds(scheme, y, blockgroup, tile, domain):
            if y[tr].sum() < 10 or y[te].sum() < 1:
                print(f"  skip {name}: too few wells (train {y[tr].sum()}, test {y[te].sum()})")
                continue
            thr = inner_threshold(X.iloc[tr], y[tr], blockgroup[tr] if scheme != "tile2km5" else tile[tr])
            p = fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            rows.append(pd.DataFrame({"row": X.index[te], "scheme": scheme, "fold": name, "p_model": p,
                                      "thr_model": thr}))
            print(f"  {name}: train {len(tr)} ({int(y[tr].sum())} wells) test {len(te)} ({int(y[te].sum())} wells) "
                  f"thr {thr:.3f}")
    return pd.concat(rows, ignore_index=True)


def load_xy(G, labels_file):
    feats = pd.read_parquet(f"{G}/features.parquet")
    lab = pd.read_parquet(f"{G}/{labels_file}")
    homes = pd.read_parquet(f"{G}/homes.parquet", columns=["GEOID20", "x_ft", "y_ft"])
    keep = lab.y_well.values >= 0
    X = feats.loc[keep, FEATURES]
    y = lab.y_well.values[keep].astype(int)
    bg = homes.GEOID20.str[:12].values[keep]
    tl = tiles(homes.x_ft.values[keep], homes.y_ft.values[keep])
    dom = lab.domain.values[keep]
    return feats, X, y, bg, tl, dom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("G")
    ap.add_argument("--labels", default="labels.parquet")
    ap.add_argument("--tag", default="")
    ap.add_argument("--schemes", default="bg5,tile2km5,utility")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    feats, X, y, bg, tl, dom = load_xy(a.G, a.labels)
    print(f"labeled homes {len(y)} | wells {int(y.sum())} ({100 * y.mean():.1f}%) | block groups {len(set(bg))} | "
          f"tiles {len(set(tl))} | engine {'lightgbm' if HAVE_LGB else 'sklearn HGB'}")
    cv = run_cv(X, y, bg, tl, dom, a.schemes.split(","))
    cv.to_parquet(f"{a.G}/cv_predictions{sfx}.parquet")

    final = fit(X, y)
    imp = pd.DataFrame({"feature": FEATURES,
                        "gain": final.booster_.feature_importance("gain") if HAVE_LGB else np.nan})
    imp["gain_share"] = imp.gain / imp.gain.sum()
    imp.sort_values("gain", ascending=False).to_csv(f"{a.G}/feature_importance{sfx}.csv", index=False)
    if not a.tag:
        bg5 = cv[cv.scheme == "bg5"]
        thr = best_f1_threshold(pd.Series(y, index=X.index).loc[bg5.row].values, bg5.p_model.values)
        scores = pd.DataFrame({"p_well": final.predict_proba(feats[FEATURES])[:, 1]}, index=feats.index)
        scores["pred_well"] = scores.p_well >= thr
        scores.to_parquet(f"{a.G}/home_scores.parquet")
        if HAVE_LGB:
            final.booster_.save_model(f"{a.G}/model_lgbm.txt")
        print(f"final model: deployment threshold {thr:.3f} | homes predicted well: {int(scores.pred_well.sum())}")


if __name__ == "__main__":
    main()

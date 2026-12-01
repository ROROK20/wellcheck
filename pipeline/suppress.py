"""Small-count suppression for the public block-level data (docs/blocks.json).

Promise on the public site: no count from 1 to 4 is shown, and none can be worked
out exactly from the other published numbers. Three steps:

1. Primary suppression: every count from 1 to 4 is blanked (null).
2. Complementary suppression: in each block, homes = likely well + town map gap +
   inside a service area, and the block's map category depends on those shares. If
   one of those is hidden, the block's total is hidden too, and if the category
   would still pin the hidden value, one more part is hidden. A blanked value is
   shown on the site as "hidden", because a complementary blank can be any size.
3. The published priority score is recomputed from published numbers only (a
   hidden risk-factor count counts as 2.5), so it can't be used to recover a hidden
   count. Blocks with a hidden or under-5 likely-well count get no score.

check() re-derives every hidden value from what's published and fails if any
can be pinned to a single value, or if any column with a published county total
has exactly one hidden value.

Used by build_mvp_data.py. To rebuild from an unsuppressed file:
    python3 pipeline/suppress.py RAW_blocks.json docs/blocks.json
"""
import json, sys
from itertools import product

COUNT_COLS = ["homes", "lw", "edge", "gap", "inside", "epa", "pre1980", "manuf", "flood"]
PARTS = ["lw", "gap", "inside"]           # homes = lw + gap + inside
TOTAL_COLS = ["homes", "lw", "gap", "edge"]  # columns with a published county total
MIN_SHOWN = 5
HIDDEN_RISK_VALUE = 2.5
DOMAIN = list(range(1, 41)) + [60, 100, 200, 400, 800, 1600]  # what an attacker could try for a blank


def _cat(L, G, I, priv):
    H = L + G + I
    if H == 0:
        return "none"
    if 2 * G >= H:
        return "gap"
    maj = 2 * L >= H
    if (priv and not maj) or (not priv and maj):
        return "disagree"
    if priv and maj:
        return "agree_wells"
    return "agree_public"


def _feasible(pub, target):
    """Values 1-4 the hidden `target` could take, given everything published for the block."""
    priv = pub["epaClass"] == "Private"
    hidden = [c for c in PARTS if pub[c] is None]
    lo = {"lw": max([pub[c] or 0 for c in ("pre1980", "manuf", "flood")]), "inside": pub["edge"] or 0, "gap": 0}
    ok = set()
    if target == "homes":
        others = hidden
    else:
        others = [c for c in hidden if c != target]
    for v in range(1, MIN_SHOWN):
        if target != "homes" and v < lo[target]:
            continue
        found = False
        for combo in product(DOMAIN, repeat=len(others)):
            val = {c: pub[c] for c in PARTS}
            if target != "homes":
                val[target] = v
            for c, x in zip(others, combo):
                val[c] = x
            if any(val[c] < lo[c] for c in PARTS):
                continue
            H = val["lw"] + val["gap"] + val["inside"]
            want_H = v if target == "homes" else pub["homes"]
            if want_H is not None and H != want_H:
                continue
            if pub["cat"] != "split" and _cat(val["lw"], val["gap"], val["inside"], priv) != pub["cat"]:
                continue
            found = True
            break
        if found:
            ok.add(v)
    return ok


def _leaks(pub, true):
    """Hidden 1-4 values in this block that can be pinned to one value."""
    out = []
    for c in ["homes"] + PARTS:
        if pub[c] is None and 0 < true[c] < MIN_SHOWN and len(_feasible(pub, c)) < 2:
            out.append(c)
    return out


def _score(pub):
    L = pub["lw"]
    if L is None or L < MIN_SHOWN:
        return None
    risk = sum(HIDDEN_RISK_VALUE if pub[c] is None else pub[c] for c in ("pre1980", "manuf", "flood"))
    return round((L + risk) * (1.5 if pub["epaClass"] == "Public" else 1.0), 1)


def suppress_rows(cols, rows):
    out = []
    for r in rows:
        true = dict(zip(cols, r))
        pub = dict(true)
        for c in COUNT_COLS:
            if pub[c] is not None and 0 < pub[c] < MIN_SHOWN:
                pub[c] = None
        if any(pub[c] is None for c in PARTS):
            pub["homes"] = None
        while True:
            bad = _leaks(pub, true)
            if not bad:
                break
            spare = [c for c in ("inside", "gap", "lw") if pub[c] is not None and true[c] > 0]
            if not spare:
                raise RuntimeError(f"block {true['id']}: can't protect {bad}")
            spare.sort(key=lambda c: (true[c] < MIN_SHOWN, ("inside", "gap", "lw").index(c)))
            pub[spare[0]] = None
            pub["homes"] = None
        pub["score"] = _score(pub)
        out.append([pub[c] for c in cols])
    # a column with a published county total must not have exactly one blank
    for c in TOTAL_COLS:
        idx = [i for i, r in enumerate(out) if r[cols.index(c)] is None]
        if len(idx) == 1:
            raise RuntimeError(f"column {c}: only one hidden value; county total would reveal it")
    return out


def check(cols, true_rows, pub_rows):
    """Number of problems in the published rows (should be 0)."""
    bad = 0
    ci = {c: cols.index(c) for c in cols}
    for t, p in zip(true_rows, pub_rows):
        T, P = dict(zip(cols, t)), dict(zip(cols, p))
        for c in COUNT_COLS:
            v = P[c]
            bad += v is not None and 0 < v < MIN_SHOWN           # shown small count
            bad += v is not None and v != T[c]                  # shown value altered
        bad += len(_leaks(P, T))                                # recoverable blank
        bad += P["score"] != _score(P)                          # score uses hidden data
    for c in TOTAL_COLS:
        bad += sum(1 for p in pub_rows if p[ci[c]] is None) == 1
    return bad


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    d = json.load(open(src))
    true_rows = d["blocks"]
    if any(r[d["cols"].index("lw")] is None for r in true_rows):
        sys.exit("source already suppressed; pass the unsuppressed blocks.json")
    pub = suppress_rows(d["cols"], true_rows)
    n = check(d["cols"], true_rows, pub)
    assert n == 0, f"{n} problems"
    d["blocks"] = pub
    json.dump(d, open(dst, "w"), separators=(",", ":"))
    blanks = {c: sum(1 for r in pub if r[d["cols"].index(c)] is None) for c in COUNT_COLS + ["score"]}
    print("wrote", dst, "| blanks per column:", blanks, "| problems:", n)

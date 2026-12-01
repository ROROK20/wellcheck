"""Small-count suppression for the public block-level data.

The public page promises that counts under 5 are hidden. Hiding them only in the
page isn't enough, because blocks.json is served next to the page and anyone can
open it. This module blanks counts of 1-4 (to null) in the data itself, and blanks
the priority score for blocks with fewer than 5 likely-well homes, since the score
is built from those counts.

Used by build_mvp_data.py. Can also be run on an existing file:
    python3 pipeline/suppress.py prototype/blocks.json
"""
import json, sys

COUNT_COLS = ["homes", "lw", "edge", "gap", "inside", "epa", "pre1980", "manuf", "flood"]
MIN_SHOWN = 5


def suppress_rows(cols, rows):
    idx = {c: cols.index(c) for c in COUNT_COLS}
    score_i, lw_i = cols.index("score"), cols.index("lw")
    out = []
    for r in rows:
        r = list(r)
        lw = r[lw_i]
        for c, i in idx.items():
            if r[i] is not None and 0 < r[i] < MIN_SHOWN:
                r[i] = None
        if lw is None or lw < MIN_SHOWN:
            r[score_i] = None
        out.append(r)
    return out


def check(cols, rows):
    """Return the number of published values that break the rule (should be 0)."""
    bad = 0
    for r in rows:
        for c in COUNT_COLS:
            v = r[cols.index(c)]
            bad += v is not None and 0 < v < MIN_SHOWN
        lw, sc = r[cols.index("lw")], r[cols.index("score")]
        bad += sc is not None and (lw is None or lw < MIN_SHOWN)
    return bad


if __name__ == "__main__":
    path = sys.argv[1]
    d = json.load(open(path))
    d["blocks"] = suppress_rows(d["cols"], d["blocks"])
    assert check(d["cols"], d["blocks"]) == 0
    json.dump(d, open(path, "w"), separators=(",", ":"))
    print("suppressed", path, "| violations left:", check(d["cols"], d["blocks"]))

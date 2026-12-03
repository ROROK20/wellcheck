"""Small-count suppression for the public arsenic-risk JSON (same rule as public/pipeline/suppress.py: counts of 1 to 4
are never published, and a hidden count must not be recoverable from what is published).

  * A share object {"n": total, "k": count, "share": k/n, ...} whose k OR n-k is 1 to 4 keeps n but shows k as
    "hidden" and drops the share and its interval (a share with n reveals k; n-k is the complement). The same word is
    used in both cases so a reader can't tell which one applied. If n itself is 1 to 4 the whole object is hidden.
  * Share objects carrying the same "link" hold the same count k over different totals; if one is hidden, all are.
  * A difference object {"a": count, "b": count, "diff": a-b, ...} is hidden unless both sides are publishable.
  * Any other integer from 1 to 4 under a count-like key becomes "<5".
Keys that are settings rather than counts (years, radii, grid values, fold numbers) are left alone.
"""
SMALL = range(1, 5)
MARK = "<5"
HIDDEN = "hidden"
NOT_COUNTS = {"design", "years", "train_years", "test_years", "h_ft", "m", "prior_strength", "bandwidth_ft",
              "h_grid_ft", "m_grid", "cv_folds", "cv_repeats", "seed", "n_boot", "buffer_ft", "radius_ft",
              "radii_ft", "same_well_ft", "trunc_bandwidths", "yearblt_bins", "bg_min_tested_wells", "rank",
              "quantile", "min_count_shown", "match_ft", "buffer_km", "centroid_min_addresses", "link",
              "diff", "ci95"}  # diff/ci95 only survive when both sides are publishable (see suppress)


def frac(k, n, link=None, **extra):
    k, n = int(k), int(n)
    out = {"n": n, "k": k, "share": round(k / n, 4) if n else None}
    if link:
        out["link"] = link
    out.update(extra)
    return out


def diff(fa, fb, **extra):
    """Difference of the counts k in two share objects (a - b); hidden later if either side is hidden."""
    a, b = int(fa["k"]), int(fb["k"])
    out = {"a": a, "b": b, "diff": a - b, "a_hidden": _hidden_frac(fa), "b_hidden": _hidden_frac(fb),
           "a_link": fa.get("link"), "b_link": fb.get("link")}
    out.update(extra)
    return out


def is_frac(o):
    return isinstance(o, dict) and {"n", "k", "share"} <= set(o)


def is_diff(o):
    return isinstance(o, dict) and {"a", "b", "diff"} <= set(o)


def _hidden_frac(o):
    n, k = o["n"], o["k"]
    if not (isinstance(n, int) and isinstance(k, int)):
        return True                     # already suppressed
    return n in SMALL or k in SMALL or (n - k) in SMALL


def _walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def _link_hides(o):
    """Does this share object hide its count k itself (k or its complement is 1-4 over a published total)?
    A total of 1-4 hides the total, not k, so it does not hide linked objects (e.g. 0 of a hidden total)."""
    n, k = o["n"], o["k"]
    if k == HIDDEN:
        return n != MARK
    if not (isinstance(n, int) and isinstance(k, int)):
        return False
    return k in SMALL or (n not in SMALL and (n - k) in SMALL)


def hidden_links(o):
    return {d["link"] for d in _walk(o) if is_frac(d) and d.get("link") and _link_hides(d)}


def suppress(o, key=None, _links=None):
    if _links is None:
        _links = hidden_links(o)
    if key in NOT_COUNTS:
        return o
    if is_frac(o):
        n, k = o["n"], o["k"]
        if n in SMALL:
            return {"n": MARK, "k": HIDDEN, "share": None, "note": "fewer than 5 in total"}
        if _hidden_frac(o) or o.get("link") in _links:
            out = {"n": n, "k": HIDDEN, "share": None, "note": "a count of 1-4 (or its complement) is hidden"}
            if o.get("link"):
                out["link"] = o["link"]
            return out
        return {kk: (v if kk in ("n", "k", "share") else suppress(v, kk, _links)) for kk, v in o.items()}
    if is_diff(o):
        hide = (o["a"] in SMALL or o["b"] in SMALL or o.get("a_hidden") or o.get("b_hidden")
                or o.get("a_link") in _links or o.get("b_link") in _links)
        if hide:
            return {"hidden": "one side is a count of 1-4 (or reveals one)"}
        return {kk: v for kk, v in o.items() if kk not in ("a_hidden", "b_hidden", "a_link", "b_link")}
    if isinstance(o, dict):
        return {k: suppress(v, k, _links) for k, v in o.items()}
    if isinstance(o, list):
        return [suppress(v, key, _links) for v in o]
    if isinstance(o, bool):
        return o
    if isinstance(o, int) and o in SMALL:
        return MARK
    return o


def leaks(o, key=None, path="", _links=None):
    """Paths of anything left that reveals a count of 1-4 (used by the tests and asserted before writing)."""
    if _links is None:
        _links = hidden_links(o)
    out = []
    if key in NOT_COUNTS:
        return out
    if is_frac(o) and isinstance(o["n"], int) and isinstance(o["k"], int) and \
            (_hidden_frac(o) or o.get("link") in _links):
        return [path]
    if is_diff(o) and (o.get("a_hidden") or o.get("b_hidden") or o.get("a_link") in _links
                       or o.get("b_link") in _links or o["a"] in SMALL or o["b"] in SMALL):
        return [path]
    if isinstance(o, dict):
        for k, v in o.items():
            out += leaks(v, k, f"{path}/{k}", _links)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            out += leaks(v, key, f"{path}[{i}]", _links)
    elif isinstance(o, int) and not isinstance(o, bool) and o in SMALL:
        out.append(path)
    return out

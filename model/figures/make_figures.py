"""Paper / proposal figures, drawn only from the aggregate results JSON files (no house-level data).

Usage: python make_figures.py            (writes PNG + PDF next to this file)

Inputs (all public, all aggregate):
  ../mecklenburg/learning_curve_meck.json   learning curve (Fig. 1)
  ../mecklenburg/results_meck.json          inside/outside service-area recall (Fig. 2)
  ../mecklenburg/epa_gap_meck.json          where EPA's block estimate assigns no wells (Fig. 3)
  ../dhhs/statewide_epa_gap.json            statewide tested wells vs EPA zero-well blocks (Fig. 4; county
                                            boundaries: public Census cartographic file)
  ../multicounty_summary.json               three counties: F1 and AUC by method (Fig. 5)

Colors: model blue, EPA orange, rule aqua (validated all-pairs for color-vision deficiency);
every series is also direct-labeled and baselines are dashed, so color is never the only cue.
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
MECK = HERE.parent / "mecklenburg"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "savefig.facecolor": "white",
})


def load(name):
    return json.loads((MECK / name).read_text())


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", stem)


def fig_learning_curve():
    d = load("learning_curve_meck.json")
    rows = d["summary"]
    x = [r["mean_train_wells"] for r in rows]
    base = d["baselines"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, metric, title, ylim in (
        (axes[0], "f1", "F1 (yes/no predictions)", (0, 0.45)),
        (axes[1], "auc", "AUC (ranking quality)", (0.5, 1.0)),
    ):
        mean = [r[metric]["mean"] for r in rows]
        lo = [r[metric]["min"] for r in rows]
        hi = [r[metric]["max"] for r in rows]
        ax.fill_between(x, lo, hi, color=BLUE, alpha=0.15, linewidth=0)
        ax.plot(x, mean, color=BLUE, linewidth=2, marker="o", markersize=5)
        e = base["epa_block_050"][metric]
        ru = base["rule_wellcheck"][metric]
        ax.axhline(e, color=ORANGE, linewidth=2, linestyle=(0, (5, 3)))
        ax.axhline(ru, color=AQUA, linewidth=2, linestyle=(0, (1.5, 2)))
        ax.set_xscale("log")
        ax.set_xlim(55, 5000)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Local permitted wells used for training (log scale)")
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        # direct labels
        ax.annotate("Model (range of 5 draws)", (x[-1], mean[-1]), xytext=(-6, 8),
                    textcoords="offset points", ha="right", color=INK, fontsize=9)
        if metric == "f1":
            ax.text(5000, e + 0.008, f"EPA block estimate {e:.2f}", ha="right", va="bottom", color=INK2, fontsize=9)
            ax.text(5000, ru - 0.012, f"Outside-waterline rule {ru:.2f}", ha="right", va="top", color=INK2, fontsize=9)
        else:
            ax.text(5000, max(e, ru) + 0.012, f"EPA {e:.2f} / rule {ru:.2f}", ha="right", va="bottom",
                    color=INK2, fontsize=9)
    fig.suptitle("How many local well records does the model need? (Mecklenburg County, held-out neighborhoods)",
                 x=0.01, y=1.06, ha="left", fontsize=11, color=INK)
    fig.text(0.01, -0.1, "F1 is a lower bound for every method: unrecorded older wells count as 'no well'.",
             fontsize=8.5, color=INK2)
    save(fig, "fig1_learning_curve_meck")


def fig_inside_outside():
    r = load("results_meck.json")["local"]["bg5"]["subgroups"]
    groups = [("inside_epa_service_area", "Inside public-water service areas"),
              ("outside_epa_service_area", "Outside every service area")]
    methods = [("model", "Model", BLUE), ("epa_block_050", "EPA block estimate", ORANGE),
               ("rule_wellcheck", "Outside-waterline rule", AQUA)]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    w = 0.26
    for gi, (g, glabel) in enumerate(groups):
        for mi, (m, mlabel, c) in enumerate(methods):
            v = r[g][m]["recall"]
            xpos = gi + (mi - 1) * (w + 0.02)
            ax.bar(xpos, v, width=w, color=c, edgecolor="white", linewidth=2)
            ax.text(xpos, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=9, color=INK)
    ns = [r[g]["model"]["n_well"] for g, _ in groups]
    ax.set_xticks(range(len(groups)), [f"{gl}\n({n:,} permitted-well homes)" for (_, gl), n in zip(groups, ns)])
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Share of permitted wells found (recall)")
    ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in methods]
    ax.legend(handles, [m[1] for m in methods], frameon=False, loc="upper left", fontsize=9)
    ax.set_title("Where the wells are found (Mecklenburg, model trained on local records, held-out block groups)",
                 loc="left", fontsize=10.5, color=INK)
    pr = {g: {m: r[g][m]["precision"] for m, _, _ in methods} for g, _ in groups}
    i, o = pr["inside_epa_service_area"], pr["outside_epa_service_area"]
    fig.text(0.01, -0.06,
             f"Precision (a lower bound): inside, model {i['model']:.0%} vs EPA {i['epa_block_050']:.0%} "
             f"(the rule flags no homes there); outside, model {o['model']:.0%}, EPA {o['epa_block_050']:.0%}, "
             f"rule {o['rule_wellcheck']:.0%}.", fontsize=8.5, color=INK2)
    save(fig, "fig2_inside_outside_meck")


def fig_epa_gap():
    d = load("epa_gap_meck.json")
    rows = [("All permitted-well homes", d["labeled_permitted_well_homes"]),
            ("Built 2005 or later", d["permitted_well_homes_built_2005_or_later"])]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for i, (label, v) in enumerate(rows):
        zero = v["in_blocks_epa_assigns_no_wells"]
        other = v["homes"] - zero
        y = len(rows) - 1 - i
        ax.barh(y, zero / v["homes"], color=ORANGE, edgecolor="white", linewidth=2, height=0.55)
        ax.barh(y, other / v["homes"], left=zero / v["homes"], color="#c9c8c2", edgecolor="white",
                linewidth=2, height=0.55)
        ax.text(zero / v["homes"] / 2, y, f"{v['share']:.0%}  ({zero:,} of {v['homes']:,})", ha="center",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color="#c9c8c2")]
    ax.legend(handles, ["In a census block EPA's 2020 estimate assigns zero wells", "Other blocks"],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.5)
    ax.set_title("Permitted wells that block-level estimates miss (Mecklenburg County)", loc="left",
                 fontsize=10.5, color=INK)
    save(fig, "fig3_epa_gap_meck")


COUNTIES_ZIP = Path(os.environ.get(
    "COUNTIES_ZIP", Path.home() / "wellcheck/data/raw/census_counties/cb_2023_us_county_5m.zip"))
COUNTIES_URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_5m.zip"  # public Census boundaries
SEQ = ["#fde5d6", "#f6b48f", "#eb6834", "#b4471b", "#6e2a0e"]  # one hue (EPA orange), light -> dark


def fig_statewide_map():
    """County map: share of state-lab-tested wells in blocks where EPA's 2020 estimate assigns zero wells."""
    p = HERE.parent / "dhhs" / "statewide_epa_gap.json"
    if not p.exists():
        print("skip fig4: run dhhs/run_statewide.sh first"); return
    import geopandas as gpd
    from matplotlib.patches import Patch
    d = json.loads(p.read_text())
    src = COUNTIES_ZIP if COUNTIES_ZIP.exists() else COUNTIES_URL
    c = gpd.read_file(f"zip://{src}" if COUNTIES_ZIP.exists() else src)
    c = c[c.STATEFP == "37"].to_crs(32119)
    rows = d["by_county"]
    min_n = 100
    c["share"] = c.NAME.map(lambda n: rows.get(n, {}).get("share") if (rows.get(n, {}).get("n") or 0) >= min_n else None)
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    labels = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(top=0.9, bottom=0.12, left=0.0, right=1.0)
    few = c[c.share.isna()]
    few.plot(ax=ax, color="#f1f0ec", edgecolor="white", linewidth=0.6, hatch="////")
    for i in range(5):
        part = c[c.share.notna() & (c.share >= bins[i]) & (c.share < bins[i + 1])]
        if len(part):
            part.plot(ax=ax, color=SEQ[i], edgecolor="white", linewidth=0.6)
    offsets = {"Gaston": (-40, -34), "Mecklenburg": (34, -46), "Wake": (30, 40), "Buncombe": (-20, 40)}
    for name, off in offsets.items():
        g = c[c.NAME == name]
        if len(g) and g.share.notna().iloc[0]:
            pt = g.geometry.iloc[0].representative_point()
            ax.annotate(f"{name} {g.share.iloc[0]:.0%}", (pt.x, pt.y), xytext=off, textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
                        arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
    ax.set_axis_off()
    handles = [Patch(facecolor=SEQ[i], edgecolor="white", label=labels[i]) for i in range(5)]
    handles.append(Patch(facecolor="#f1f0ec", edgecolor=INK2, hatch="////", label=f"Fewer than {min_n} located tests"))
    ax.legend(handles=handles, frameon=False, loc="lower left", fontsize=8.5, ncol=3, bbox_to_anchor=(0.0, -0.18))
    s = d["statewide"]
    yrs = d.get("located_test_years", ["", ""])
    r = d["robust_in_zero_block_and_250m_from_any_well_block"]
    fig.text(0.01, 0.97, f"Tested private wells that EPA's block estimate says aren't there: {s['share']:.0%} statewide "
             f"({s['in_epa_zero_blocks']:,} of {s['n']:,} well locations)", ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.92, f"Share of state-lab-tested wells ({yrs[0]}–{yrs[1]}) in census blocks where EPA's 2020 "
             f"estimate assigns zero wells, by county. {r['share']:.0%} are also at least 250 m from any block it "
             f"credits with wells.", ha="left", fontsize=8.5, color=INK2)
    save(fig, "fig4_statewide_epa_gap")


def fig_three_counties():
    """F1 and AUC by county: model trained on local records vs EPA's block estimate and the WellCheck rule."""
    p = HERE.parent / "multicounty_summary.json"
    if not p.exists():
        print("skip fig5: run multicounty_summary.py first"); return
    d = json.loads(p.read_text())
    counties = ["Mecklenburg", "Wake", "Buncombe"]
    methods = [("model", "WellCheck (local records)", BLUE), ("epa_block_050", "EPA block estimate", ORANGE),
               ("rule_wellcheck", "Outside-waterline rule", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    w = 0.26
    for ax, metric, title, ylim in ((axes[0], "f1", "F1 (yes/no predictions)", (0, 0.65)),
                                    (axes[1], "auc", "AUC (ranking quality)", (0.5, 1.0))):
        for ci, c in enumerate(counties):
            L = d[c]["local_model_heldout_block_groups"]
            for mi, (m, _, col) in enumerate(methods):
                v = L[m][metric]
                x = ci + (mi - 1) * (w + 0.02)
                base = ylim[0]
                ax.bar(x, v - base, bottom=base, width=w, color=col, edgecolor="white", linewidth=2)
                ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        n = [d[c]["local_model_heldout_block_groups"]["model"]["n_well"] for c in counties]
        ax.set_xticks(range(3), [f"{c}\n{k:,} wells" for c, k in zip(counties, n)], fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in methods]
    fig.legend(handles, [m[1] for m in methods], frameon=False, loc="lower center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, -0.13))
    fig.suptitle("Trained on each county's own well records, WellCheck beats EPA's block estimate and the simple rule "
                 "(held-out neighborhoods)", x=0.01, y=1.04, ha="left", fontsize=10.5, color=INK)
    fig.text(0.01, -0.2, "F1 is a lower bound for every method: unrecorded wells count as 'no well'. AUC axis starts "
             "at 0.5 (random ranking).", fontsize=8.5, color=INK2)
    save(fig, "fig5_three_counties")


if __name__ == "__main__":
    fig_learning_curve()
    fig_inside_outside()
    fig_epa_gap()
    fig_statewide_map()
    fig_three_counties()

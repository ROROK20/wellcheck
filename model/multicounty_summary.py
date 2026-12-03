"""Three-county summary of the real-label tests (Mecklenburg, Wake, Buncombe), read only from each county's results
JSON. Writes multicounty_summary.json (aggregate numbers only) and prints a markdown table.

Usage:  python multicounty_summary.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("model", "epa_block_050", "rule_wellcheck")


def load(p):
    return json.loads((HERE / p).read_text())


def pick(block):
    return {m: {k: block[m].get(k) for k in ("f1", "recall", "precision", "auc", "n_well")} for m in METHODS}


def county(name, res, local_key, transfer_path, gap, gap_key, recent_key):
    loc = res[local_key]["bg5"]
    out = {
        "local_model_heldout_block_groups": pick(loc["pooled"]),
        "local_model_f1_ci95": loc["bootstrap"]["model_f1"],
        "inside_epa_service_area_recall": {m: loc["subgroups"]["inside_epa_service_area"][m]["recall"] for m in METHODS},
        "epa_gap_share": gap[gap_key]["share"],
    }
    if recent_key and recent_key in loc["subgroups"]:
        out["recent_homes_" + recent_key] = {m: loc["subgroups"][recent_key][m]["f1"] for m in METHODS}
    if transfer_path:
        t = res
        for k in transfer_path:
            t = t[k]
        out["transfer_no_local_labels"] = pick(t["pooled"])
        out["transfer_inside_epa_service_area_recall"] = {
            m: t["subgroups"]["inside_epa_service_area"][m]["recall"] for m in METHODS}
    return out


def main():
    meck = county("Mecklenburg", load("mecklenburg/results_meck.json"), "local", None,
                  load("mecklenburg/epa_gap_meck.json"), "labeled_permitted_well_homes", None)
    wake = county("Wake", load("wake/results_wake.json"), "local", ("transfer_from_mecklenburg", "full16"),
                  load("wake/epa_gap_wake.json"), "labeled_recorded_well_homes", "built_1997_or_later")
    bun = county("Buncombe", load("buncombe/results_buncombe.json"), "local", ("transfer", "full16"),
                 load("buncombe/epa_gap_buncombe.json"), "labeled_well_record_homes", None)
    out = {"what": "Real-label tests in three NC counties: model trained on the county's own well records (spatial CV "
                   "by 2020 block group) vs EPA's 2020 block estimate and the WellCheck rule; and the Mecklenburg-trained "
                   "model applied with no local labels. Precision is a lower bound everywhere (unrecorded wells count "
                   "as 'no well').",
           "Mecklenburg": meck, "Wake": wake, "Buncombe": bun}
    (HERE / "multicounty_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    from decimal import Decimal, ROUND_HALF_UP
    f = lambda x: "—" if x is None else str(Decimal(str(x)).quantize(Decimal("0.01"), ROUND_HALF_UP))
    print("| County | Well homes | Local model F1 (95% CI) | EPA F1 | Rule F1 | Local AUC | EPA AUC | Mecklenburg model, no local labels: F1 / AUC / recall | EPA gap |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, c in (("Mecklenburg", meck), ("Wake", wake), ("Buncombe", bun)):
        L = c["local_model_heldout_block_groups"]; ci = c["local_model_f1_ci95"]; t = c.get("transfer_no_local_labels")
        tr = f"{f(t['model']['f1'])} / {f(t['model']['auc'])} / {t['model']['recall']:.0%}" if t else "(trained here)"
        print(f"| {name} | {L['model']['n_well']:,} | {f(L['model']['f1'])} ({f(ci[0])}–{f(ci[1])}) | "
              f"{f(L['epa_block_050']['f1'])} | {f(L['rule_wellcheck']['f1'])} | {f(L['model']['auc'])} | "
              f"{f(L['epa_block_050']['auc'])} | {tr} | {c['epa_gap_share']:.0%} |")


if __name__ == "__main__":
    main()

"""How many of Mecklenburg's permitted-well homes does EPA's block-level estimate miss? Writes AGGREGATE counts only.

Joins the house table (build_homes_meck.py) with the labels (labels_meck.py) and asks, for homes tied to a permitted
drinking-water well, whether EPA's 2020 block estimate (Est_Wells_2020, ord_water_source_2020) gives their census
block any well households. In Mecklenburg, EPA's block share is 0 or 1, so "Est_Wells_2020 < 0.5" means the block is
labeled public water.

Positives are homes with a permitted well on record; some may since have connected to public water, and older wells
are under-recorded, so the cleaner subset (homes built in or after the permit-complete year) is reported too.

Usage:
    python epa_gap_meck.py MECK_DIR OUT_JSON [--permit-start-year 2005]
"""
import argparse
import datetime
import json

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meck_dir")
    ap.add_argument("out_json")
    ap.add_argument("--permit-start-year", type=int, default=2005)
    a = ap.parse_args()

    homes = pd.read_parquet(f"{a.meck_dir}/homes.parquet",
                            columns=["GEOID20", "Est_Wells_2020", "Housing_Units", "YEARBLT"])
    labels = pd.read_parquet(f"{a.meck_dir}/labels.parquet", columns=["label", "label_before_exclusion"])
    if len(homes) != len(labels):
        raise SystemExit("homes and labels are not row-aligned")
    d = pd.concat([homes.reset_index(drop=True), labels.reset_index(drop=True)], axis=1)

    blocks = d.groupby("GEOID20").agg(epa=("Est_Wells_2020", "first"), hu=("Housing_Units", "first"))
    zero = d["Est_Wells_2020"].fillna(0) < 0.5

    def gap(mask):
        n = int(mask.sum())
        z = int((mask & zero).sum())
        return {"homes": n, "in_blocks_epa_assigns_no_wells": z, "share": round(z / n, 4) if n else None}

    well = d["label"] == "well"
    out = {
        "generated": datetime.date.today().isoformat(),
        "what": "Permitted-well homes in census blocks where EPA's 2020 block estimate assigns no well households.",
        "epa_well_households_county": round(float(blocks["epa"].sum())),
        "epa_housing_units_county": round(float(blocks["hu"].sum())),
        "labeled_permitted_well_homes": gap(well),
        "all_addresses_tied_to_a_permit": gap(d["label_before_exclusion"] == "well"),
        f"permitted_well_homes_built_{a.permit_start_year}_or_later": gap(well & (d["YEARBLT"] >= a.permit_start_year)),
        "blocks_with_a_permitted_well": int(d.loc[well, "GEOID20"].nunique()),
        "of_those_blocks_epa_assigns_no_wells": int(d.loc[well & zero, "GEOID20"].nunique()),
    }
    with open(a.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

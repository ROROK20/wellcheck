"""How many of Buncombe's well-record homes does EPA's block-level estimate miss? Writes AGGREGATE counts only.

Same question as mecklenburg/epa_gap_meck.py: for homes tied to an individual or shared well record (labels_buncombe.py),
does EPA's 2020 block estimate (Est_Wells_2020) give their census block any well households? In Buncombe, as in
Mecklenburg, EPA's block share is 0 or 1, so "Est_Wells_2020 < 0.5" means the block is labeled public water.

Positives are homes with a well record; some may since have connected to public water, and the record series misses
many wells (older ones especially), so the cleaner subset (homes built in or after the records-start year) is reported
too. Counts from 1 to 4 are shown as "<5".

Usage:
    python epa_gap_buncombe.py BUNC_DIR OUT_JSON --records-start-year YEAR
"""
import argparse
import datetime
import json

import pandas as pd

MIN_REPORT = 5


def hide(n):
    return "<5" if 0 < n < MIN_REPORT else n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bunc_dir")
    ap.add_argument("out_json")
    ap.add_argument("--records-start-year", type=int, required=True)
    a = ap.parse_args()

    homes = pd.read_parquet(f"{a.bunc_dir}/homes.parquet",
                            columns=["GEOID20", "Est_Wells_2020", "Housing_Units", "YEARBLT", "in_service_area"])
    labels = pd.read_parquet(f"{a.bunc_dir}/labels.parquet", columns=["label", "label_before_exclusion"])
    if len(homes) != len(labels):
        raise SystemExit("homes and labels are not row-aligned")
    d = pd.concat([homes.reset_index(drop=True), labels.reset_index(drop=True)], axis=1)
    epa = pd.read_csv(f"{a.bunc_dir}/buncombe_blocks.csv", dtype={"GEOID_Block": str})
    zero = d["Est_Wells_2020"].fillna(0) < 0.5

    def gap(mask):
        n = int(mask.sum())
        z = int((mask & zero).sum())
        return {"homes": hide(n), "in_blocks_epa_assigns_no_wells": hide(z),
                "share": round(z / n, 4) if n >= MIN_REPORT else None}

    well = d["label"] == "well"
    yb = d["YEARBLT"]
    out = {
        "generated": datetime.date.today().isoformat(),
        "what": "Well-record homes in census blocks where EPA's 2020 block estimate assigns no well households.",
        "epa_well_households_county": round(float(epa.Est_Wells_2020.sum())),
        "epa_housing_units_county": round(float(epa.Housing_Units.sum())),
        "epa_blocks_with_any_wells": int((epa.Est_Wells_2020 >= 0.5).sum()),
        "epa_blocks": int(len(epa)),
        "labeled_well_record_homes": gap(well),
        "all_addresses_tied_to_a_well_record": gap(d["label_before_exclusion"] == "well"),
        f"well_record_homes_built_{a.records_start_year}_or_later": gap(well & (yb >= a.records_start_year)),
        "well_record_homes_built_2009_or_later": gap(well & (yb >= 2009)),
        "well_record_homes_inside_epa_service_area": gap(well & d["in_service_area"]),
        "well_record_homes_outside_epa_service_area": gap(well & ~d["in_service_area"]),
        "blocks_with_a_well_record_home": hide(int(d.loc[well, "GEOID20"].nunique())),
        "of_those_blocks_epa_assigns_no_wells": hide(int(d.loc[well & zero, "GEOID20"].nunique())),
        "note": "positives are homes with a recorded individual or shared well; many wells have no record, so these "
                "counts are a floor on well homes, not a count of them",
    }
    with open(a.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

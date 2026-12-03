"""How many of Wake's recorded-well homes does EPA's block-level estimate miss? Writes AGGREGATE counts only
(counts under 5 suppressed). Same logic as mecklenburg/epa_gap_meck.py.

For homes tied to a qualifying well record (labels_wake.py), is their census block given any well households by
EPA's 2020 block estimate (Est_Wells_2020)? "Est_Wells_2020 < 0.5" means EPA assigns the block no wells. Some recorded
wells may since have been replaced by a city connection, and older wells are under-recorded, so the cleaner subset
(homes built in or after the permit-record start year) is reported too.

Usage:
    python epa_gap_wake.py WAKE_DIR OUT_JSON --permit-start-year YEAR
"""
import argparse
import datetime
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from suppress_wake import suppress  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wake_dir")
    ap.add_argument("out_json")
    ap.add_argument("--permit-start-year", type=int, required=True)
    a = ap.parse_args()

    homes = pd.read_parquet(f"{a.wake_dir}/homes.parquet",
                            columns=["GEOID20", "Est_Wells_2020", "Housing_Units", "YEARBLT", "in_service_area"])
    labels = pd.read_parquet(f"{a.wake_dir}/labels.parquet", columns=["label", "label_before_exclusion"])
    if len(homes) != len(labels):
        raise SystemExit("homes and labels are not row-aligned")
    d = pd.concat([homes.reset_index(drop=True), labels.reset_index(drop=True)], axis=1)
    epa = pd.read_csv(f"{a.wake_dir}/wake_blocks.csv", dtype={"GEOID_Block": str})
    blocks = d.groupby("GEOID20").agg(epa=("Est_Wells_2020", "first"), hu=("Housing_Units", "first"))
    zero = d["Est_Wells_2020"].fillna(0) < 0.5

    def gap(mask):
        n = int(mask.sum())
        z = int((mask & zero).sum())
        return {"homes": n, "in_blocks_epa_assigns_no_wells": z, "share": round(z / n, 4) if n else None}

    well = d["label"] == "well"
    py = a.permit_start_year
    out = {
        "generated": datetime.date.today().isoformat(),
        "what": "Wake homes tied to a county well record, in census blocks where EPA's 2020 block estimate assigns no "
                "well households.",
        "epa_well_households_county_all_blocks": round(float(epa.Est_Wells_2020.sum())),
        "epa_housing_units_county_all_blocks": round(float(epa.Housing_Units.sum())),
        "epa_well_households_blocks_with_a_home": round(float(blocks["epa"].sum())),
        "epa_housing_units_blocks_with_a_home": round(float(blocks["hu"].sum())),
        "labeled_recorded_well_homes": gap(well),
        "all_addresses_tied_to_a_record": gap(d["label_before_exclusion"] == "well"),
        f"recorded_well_homes_built_{py}_or_later": gap(well & (d["YEARBLT"] >= py)),
        "recorded_well_homes_inside_epa_service_area": gap(well & d.in_service_area),
        "recorded_well_homes_outside_epa_service_area": gap(well & ~d.in_service_area),
        "blocks_with_a_recorded_well_home": int(d.loc[well, "GEOID20"].nunique()),
        "of_those_blocks_epa_assigns_no_wells": int(d.loc[well & zero, "GEOID20"].nunique()),
        "epa_blocks_all_wells_none_or_partial": {
            "all_housing_units_wells": int(((epa.Est_Wells_2020 >= epa.Housing_Units) & (epa.Housing_Units > 0)).sum()),
            "no_wells": int((epa.Est_Wells_2020 < 0.5).sum()),
            "partial": int(((epa.Est_Wells_2020 >= 0.5) & (epa.Est_Wells_2020 < epa.Housing_Units)).sum())},
    }
    with open(a.out_json, "w") as f:
        json.dump(suppress(out), f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

# WellCheck house-level well model: method, results, limits

Last run: Dec 1, 2026. Every number below comes from `results.json`, which `run_all.sh` regenerates from public data.
House-level tables stay in the private `data/` folder; this folder holds code and aggregate numbers only.

## The short version

- There are still **no true well records** (no permits, no test results) for Gaston homes. What exists openly is the
  other side: where public water is connected. Gastonia's utility (Two Rivers Utilities, TRU) publishes its water
  meters, and Belmont publishes its service-line inventory.
- Inside those two utilities' own service areas, a home with **no connection on or next to its lot** is labeled a
  *presumed* well; a home with one is labeled public. That gives 31,435 labeled homes, 1,121 of them presumed wells.
- Tested with **spatial cross-validation** (whole census block groups held out), the model finds presumed wells far
  better than EPA's block estimate: F1 0.78 vs 0.38, AUC 0.99 vs 0.68. EPA's block label misses about 6 in 10 of
  these wells and is wrong about 6 times in 10 when it says "well".
- The model does **not** beat WellCheck's own simple rule (outside every service area and outside town limits) on
  F1: 0.78 vs 0.80, a difference within noise. It ranks homes better (AUC 0.99 vs 0.88), and it is the only method
  that finds some wells **inside** service areas (18% of them, at 48% precision; every rule and EPA find almost none).
- These numbers describe the Gastonia and Belmont utility areas only. Most of the homes the model calls wells
  (25,331 of 26,927) are outside those areas, where there is nothing to check against yet.

## 1. Rebuilding the house table

The pipeline (`public/pipeline/`) was rerun from public downloads with a small adapter (`load_downloads.py`) that
reads the raw files and writes the same parquet files `load_gaston.py` expects.

| | Published | Rebuilt |
|---|---|---|
| Homes (existing residential address points) | 117,114 | 117,114 |
| Likely well (outside every service area, unincorporated) | 24,781 | 24,781 |
| Town homes outside mapped areas (gap) | 12,995 | 12,995 |
| Edge (inside, within 500 ft of the line) | 14,757 | 14,760 |
| Split blocks / likely-well homes in them | 282 / 9,837 | 282 / 9,837 |
| EPA well households / housing units | 20,518 / 98,136 | 20,518 / 98,136 |

The first rebuild was off by 252 homes. The cause: two **South Carolina** systems (York County West WD, Glen at
Clover) have EPA v3 polygons that cross the state line onto 252 Gaston homes. Keeping North Carolina systems only
reproduces the published split exactly, so that is what the original run did, and it is the right choice. The
remaining 3-home difference in "edge" (4 of 3,693 block rows) comes from coordinate rounding at the 500 ft cutoff.

## 2. Labels (`labels.py`)

Sources and every dead end are listed in `LABEL_SOURCES.md`.

- **Where labels are allowed.** TRU: homes inside TRU's own 2024 service area in Gastonia, Cramerton or the
  unincorporated county. (Over 89% of Gastonia and Cramerton homes have a TRU meter next to the lot. In McAdenville,
  Dallas, Belmont, Lowell, Mount Holly and Ranlo, which TRU's polygon also touches, under 15% do, because those towns run
  their own systems, so they are left out.) Belmont: homes in the Town of Belmont or Belmont's EPA polygon. In both,
  homes inside **any other** water system's polygon are left out, since they get public water from someone else.
- **The rule.** Distance from the home's lot to the nearest connection point of that utility: within 50 ft =
  public; more than 300 ft = presumed well; in between = left out as unclear.
- **Left out** (no meter nearby proves nothing there, because one master meter can serve many homes or the meter is
  not mapped yet): apartments, multi-family, mobile-home parks, townhouses, Section 42 housing, lots with 3 or more
  homes, lots vacant on the tax roll, and homes built 2024 or later. These homes are still scored, just not used to
  train or test.
- **One revision, made in the open.** The first version of the rule lacked the townhouse and shared-lot exclusions.
  Looking at the biggest clusters of presumed wells showed 156 were townhomes in one complex (0.03-acre lots, a
  hydrant 195 ft away, clearly a master meter) and 89 were homes on one mobile-home-park lot. The rule was fixed and
  everything rerun; the first version's results are kept in `results.json` (`label_sensitivity_bg5.v1rules`).

| | Public | Presumed well | Unclear | Left out |
|---|---|---|---|---|
| TRU (Gastonia) | 25,049 | 1,069 | 995 | 16,686 |
| Belmont | 5,265 | 52 | 88 | 3,713 |

## 3. Features (`features.py`)

16 per-home features, none built from meters or service lines: inside or outside a service area (EPA v3); distance
to the service-area edge (negative inside, positive outside); distance to the nearest fire hydrant (county layer,
which covers every town); lot acres; year built; home type; building value; buildings on the lot and size of the
largest; homes within 500 ft and 1,500 ft; EPA's block well share and probability of public water; urban block;
unincorporated; FEMA flood zone. The ones the model leans on most: unincorporated (39% of gain), homes within 500 ft
(17%), hydrant distance (12%), distance to the service-area edge (9%), year built (6%).

## 4. Model and testing (`train.py`, `evaluate.py`)

LightGBM gradient boosting, fixed settings (no tuning against test data). Three spatial test designs:

- **bg5:** 5 folds, each holding out whole 2020 census block groups (122 block groups).
- **tile2km5:** 5 folds, each holding out whole 2 km x 2 km map squares.
- **utility:** train on one utility's homes, test on the other's.

The yes/no cutoff is picked inside each training set (a second, inner spatial split), so the held-out area never
influences it. Baselines, scored on exactly the same held-out homes:
(i) EPA's 2020 block estimate given to every home in the block, "well" if the block's well share is at least 0.5,
plus a version whose cutoff is re-picked on each training set; (ii) "outside every service area = well"; and
(iii) WellCheck's published rule (outside every service area and unincorporated).

### Results, held-out block groups (bg5), all 31,435 labeled homes, 1,121 presumed wells

| Method | Precision | Recall | F1 (95% interval) | AUC |
|---|---|---|---|---|
| **Model** | 0.87 | 0.71 | **0.78** (0.67 to 0.87) | **0.99** |
| EPA block estimate, cutoff 0.5 | 0.37 | 0.39 | 0.38 (0.19 to 0.60) | 0.68 |
| EPA block estimate, cutoff re-picked | same as above | | | |
| Outside every service area | 0.15 | 0.82 | 0.26 | 0.82 |
| WellCheck rule (outside and unincorporated) | 0.83 | 0.77 | 0.80 (0.67 to 0.88) | 0.88 |

Intervals come from resampling whole block groups 1,000 times. Model minus EPA: F1 +0.22 to +0.55, AUC +0.21 to
+0.39 (every resample above zero). Model minus WellCheck rule: F1 -0.08 to +0.07 (no real difference), AUC +0.06 to
+0.18. Re-picking EPA's cutoff changes nothing because EPA gives every block a share of 0 or 1: the whole block is
"public" or "wells".

Fold by fold (bg5), the model's F1 ranged 0.66 to 0.93 and AUC 0.98 to 1.00; EPA's F1 ranged 0.19 to 0.70. With 2 km
squares held out instead, the model scored F1 0.81, AUC 0.99. Across utilities: trained on Gastonia and tested on
Belmont (52 presumed wells), F1 0.74 and AUC 0.98 (EPA 0.12; the WellCheck rule 0, since every Belmont home is inside
town limits). Trained on Belmont's 52 wells and tested on Gastonia, F1 0.54 and AUC 0.93 (EPA 0.49, rule 0.82): with
so few examples the model learns much less.

Where it matters most:
- **Homes inside a service area** (25,397, 207 presumed wells): the model finds 18% of these wells with 48% of its
  picks right (AUC 0.97). EPA finds 2%; both rules find none, by design.
- **Homes in split blocks** (1,590, 792 presumed wells): model F1 0.83, WellCheck rule 0.86, EPA 0.57.

Label-rule sensitivity (bg5 F1, model / EPA / WellCheck rule): stricter or looser distances 0.73 to 0.82 /
0.36 to 0.39 / 0.74 to 0.82; first-version rules 0.69 / 0.38 / 0.71; dropping homes within 1,500 ft of another water
system 0.79 / 0.49 / 0.84. The ranking (model and rule far ahead of EPA; model and rule close) holds in every version.

## 5. Distance to water mains (`groups_with_mains.py`)

No countywide water-main map is published. Kings Mountain publishes its mains (9.8 miles inside Gaston), and
hydrants are published countywide (11,743 from the county, Gastonia and Kings Mountain). A hydrant sits on a public
main, so distance to the nearest hydrant or main stands in for distance to a main. Counts only, county totals:

| Group | Published | With main distance |
|---|---|---|
| Likely well | 24,781 | 22,475 (2,306 are within 500 ft of a hydrant or main, so a main likely runs past them) |
| Town gap | 12,995 | 12,995 |
| Edge | 14,760 | 10,590 |
| Likely public | 64,578 | 62,331 |
| New: inside a service area but more than 1,500 ft from any hydrant or main | | 6,417 |

With a 300 ft or 1,000 ft cutoff, 1,257 or 4,510 likely-well homes move instead. Split blocks rise from 282 to 347.
The hydrant layers miss some new subdivisions (one built in 2022 is 5,724 ft from the nearest mapped hydrant but has
public water), so the 6,417 figure is an upper bound.

**Service-area age.** The 2004 NC OneMap water-system layer is polygons, not pipes. EPA v3's 15 municipal and regional
polygons around Gaston *are* those 2004 polygons (EPA's own source field says so; 99.5 of their 99.7 sq mi overlap).
The 2004 layer also has Cramerton and Spencer Mountain, which EPA dropped; 5,663 homes fall only in 2004 polygons
(3,243 of them in Cramerton's); 3,075 of those 5,663 are in today's "town gap" group. TRU's own 2024 service area is 85.8 sq mi against
EPA's 50.0 and covers 11,502 more homes. The 2004 layer is used here only for this comparison, not as a model input.

## Limits (read before quoting any number)

1. **Presumed, not confirmed, wells.** "Well" means no public connection at the lot inside a utility's own area. Some
   of those homes may be served another way, or have a meter the GIS does not show. Some "public" homes may have a
   meter but still drink well water. No home's water source was confirmed in person or by test.
2. **Only two utilities.** Labels exist only where Gastonia and Belmont publish connection points: denser, more
   suburban places than the rural county where most wells are. 25,331 of the 26,927 homes the final model calls
   wells are outside those areas, where its accuracy is unknown.
3. **The test is partly easy.** Most labeled homes are in-town homes that every method gets right, which is why AUC
   is near 0.99. The hard cases (inside service areas, split blocks) are reported separately above.
4. **Small Belmont sample.** 52 presumed wells; treat Belmont numbers as rough.
5. **Unstable cutoff.** The best yes/no cutoff picked inside training sets ranged 0.21 to 0.89 across folds, so
   precision and recall trade off a lot by area. A ranked list is the safer way to use the model.
6. **Old service areas.** The "outside every service area" feature uses EPA v3 polygons, which in Gaston are mostly
   2004 boundaries.

## Next steps that would make this a real accuracy claim

- **Gaston Environmental Health permits** (requested): true well positives; rerun `evaluate.py` with them as labels.
- **Mecklenburg County publishes 9,494 permitted drinking-water wells** openly
  (`LABEL_SOURCES.md`). Building the same features there would give a true-well test in a neighboring county.
- Ask other Gaston utilities for their service-line inventories (all community systems had to make one by Oct 2024).

## Reproduce

```
cd /Users/rohank/wellcheck
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -m venv .venv
.venv/bin/pip install geopandas pyogrio shapely pyproj pyarrow pandas matplotlib scikit-learn lightgbm requests pytest
bash public/model/run_all.sh /Users/rohank/wellcheck/data ~/Downloads
```

`run_all.sh` downloads what is missing (`fetch_sources.sh`), rebuilds the house table, builds labels and features,
runs all cross-validation, writes `results.json`, and runs the tests (`tests/test_harness.py`: an end-to-end run on a
small synthetic county plus a check that `results.json` holds no house-level data).

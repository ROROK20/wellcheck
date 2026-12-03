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
  (`LABEL_SOURCES.md`). Done Dec 1, 2026: see "Real-label test: Mecklenburg County" below.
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

## Real-label test: Mecklenburg County

Run Dec 1, 2026. Every number in this section comes from `mecklenburg/results_meck.json`, which
`mecklenburg/run_meck.sh` regenerates from public data. House-level tables stay in the private `data/mecklenburg/` folder.

Gaston publishes no well permits, so everything above is scored against *presumed* wells. Mecklenburg County, next door,
publishes its permitted private wells. This is WellCheck's first test against **real well records**. It asks two
questions: (a) does the model trained in Gaston work **unchanged** in a new county ("transfer"), and (b) how well does
the same recipe do when **trained on real labels**, with whole census block groups held out ("local")?

### The short version

- **Everything scores far lower on real labels** than on Gaston's presumed ones. Part of the drop is the labels.
  "No permit on record" does not prove a home is on public water: wells drilled before permits were kept were often never
  recorded. So **every precision number here is a lower bound**, and recall on permitted-well homes is the cleanest number.
- **WellCheck's simple rule breaks down here.** It finds 17% of permitted-well homes (F1 0.20, against 0.80 in Gaston).
  The reason is geography: 77% of these homes sit inside an EPA service-area polygon (Charlotte Water's alone covers 486
  of the county's 546 sq mi), and 63% are inside town limits (the town of Mint Hill alone has 1,165).
- **The Gaston model, unchanged:** F1 0.27, AUC 0.90.
  - It beats the WellCheck rule on F1 (difference +0.02 to +0.13) and "outside every service area" (+0.04 to +0.16).
  - Its F1 lead over EPA's block estimate (0.23) is **within noise** (-0.03 to +0.11).
  - It ranks homes far better than every baseline: AUC 0.90 against 0.58 to 0.60.
  - At Gaston's cutoff it finds only 23% of permitted-well homes, and 4% of those inside town limits. It learned
    "unincorporated" as its main signal in Gaston, and that signal fails here.
- **Retrained on Mecklenburg's real labels:** F1 0.39 (0.31 to 0.46), recall 51%, precision at least 32%, AUC 0.96.
  - It beats EPA (F1 +0.05 to +0.30) and the WellCheck rule (+0.07 to +0.33) in essentially every resample.
  - It finds 42% of the wells that sit **inside** service areas. EPA finds 1% of those and both rules find none.
- **Cleaner subset** (homes built 2005 or later, when the county's permit records become complete): retrained model
  F1 0.57 (0.41 to 0.70), recall 69%, precision at least 49%. The unchanged Gaston model: F1 0.46, precision at least 68%,
  recall 35%. EPA: 0.36. WellCheck rule: 0.25.

### 1. The house table (`build_homes_meck.py`, `features_meck.py`)

Built the same way as Gaston's (`pipeline/build_homes.py`, `pipeline/compare_epa.py`), with the same column names, so
Gaston's `features.py` runs on it **unchanged**. Sources and the exact fields taken are in `LABEL_SOURCES.md`
(no owner, address or sale fields were downloaded).

| | Mecklenburg |
|---|---|
| Homes (active residential address points) | 574,952 |
| Inside an EPA v3 service area (NC systems only; 2 South Carolina systems dropped, as in Gaston) | 561,583 (97.7%) |
| Unincorporated (address jurisdiction code = county) | 37,202 |
| Likely well (outside every service area and unincorporated) | 5,631 |
| Town homes outside mapped areas (gap) | 7,738 |
| Split blocks / likely-well homes in them | 41 / 1,295 |
| EPA well households / housing units | 2,769 / 478,966 |
| Hydrants (Charlotte Water) / building footprints | 19,205 / 452,140 |

How each of the 16 features was built:

- **Built the same way:** service area and signed distance to its edge, unincorporated, EPA block well share and
  probability of public water, urban block, FEMA flood zone, homes within 500 ft and 1,500 ft.
- **Lot acres, year built, building value:** the same quantities from Mecklenburg's tax records. Building value is
  buildings plus yard items, the same thing as Gaston's improvement value.
- **Hydrant distance:** from Charlotte Water's hydrant layer instead of a county fire layer. Coverage was checked:
  single-family homes in Charlotte are a median 263 ft from a hydrant, and each town has 56 to 88 hydrants per 1,000
  single-family addresses (47 in the unincorporated county; none in the 109 Mecklenburg addresses of Stallings, which
  Union County serves).
- **Home type:** mapped to Gaston's codes. Single-family, townhouse, condo and accessory dwelling become SFR, as in
  Gaston's address layer. Duplex and per-unit apartment addresses become MFR; high-rise apartments and high-rise condos
  become APT. Manufactured homes become single-wide (SW), double-wide (DW) or mobile-home park (MHP) from the tax record's
  building code and land use. Modular homes become MOD.
- **Not built identically: buildings on the lot and largest building.** Gaston's "building outlines" are assessor sketch
  pieces: house, porch and garage are drawn separately, a median of 4 per house. Mecklenburg's are roof footprints, a
  median of 1. Both tests were therefore also run **without these two features** (results below: almost no change).
- **Other differences:** labeled Mecklenburg homes are newer (median year built 1994 vs 1973) and sit much deeper inside
  the service-area polygon (median 16,586 ft from its edge vs 3,023 ft).

### 2. Labels (`labels_meck.py`)

These rules, their four alternative versions and the 2005 cleaner-subset year were all fixed **before any model was run**
on Mecklenburg.

**What the well layer holds.** The county layer (11,817 records) has **no permit date**. Its fields:

| Field | Values |
|---|---|
| `Well_Use` | Drinking Water 9,494; Irrigation; Other Private; Geothermal |
| `Well_Type` | PRV (private); PUB (public-supply well); MON (monitoring); blank or N/A |
| `Well_Status` | Active; Unknown; Inactive; Permanent Abandoned; Temporary Abandoned; Permit Expired; Application Denied |
| `application_type` | Registration (an existing well); New (a construction permit); Abandoned / Abandonment; Repair; Existing System |

The points are geocoded to the home: 63% sit exactly on an address point. Each record also carries a parcel id.

**Which records count.**

- **Qualifying well** (6,600 records): drinking water; not a public-supply or monitoring well; not an abandonment
  record; status Active or Unknown.
- **Uncertain** (566 records): other drinking-water records not marked abandoned or denied, such as Inactive or
  Temporary Abandoned.
- Irrigation, geothermal, abandoned and denied records never make a home a well.

**How a home is labeled.**

- **Well:** the home's parcel matches a qualifying record's parcel id, or the record's point lies inside the home's
  parcel. 6,257 of the 6,600 qualifying records tie to a home this way.
- **Orphan records:** the other 343 tie to no home. Homes within 100 ft of one are left out as unclear.
- **Neighbors stay in.** Homes next to a matched well remain negatives, so the hard cases stay in the test.
- **Public:** no permitted drinking-water well on record.
- **Left out:** the same home types Gaston leaves out, so both tests score the same kind of home. That means apartments,
  multi-family, mobile-home parks, townhouses, condos, accessory dwellings, lots with 3 or more homes, lots vacant on the
  tax roll, and homes built 2024 or later.

| | Homes |
|---|---|
| Labeled (in 597 block groups) | 270,438 |
| Permitted well | 4,889 |
| Public (no permit on record) | 265,549 |
| Unclear (left out) | 517 |
| Excluded home types (still scored) | 303,997 |

**When the permit records become complete.** With no date field, and the county's well-regulation PDF
password-protected, the start year was read from the data.

- **New permits by year built.** Among homes on wells, the share whose record is a "New" construction permit is 4% to 15%
  for every year-built decade up to 2004 (8% for homes built in 2004). It jumps to 66% for homes built in 2005 and stays
  between 51% and 92% in every year from 2005 through 2023.
- **Well share by year built.** Permitted wells make up 0.7% of labeled homes built 1990 to 2004 but 1.2% of those built
  2005 or later. Wells at homes built before 2005 are under-recorded.
- **The cleaner subset** is therefore homes built 2005 or later: 68,830 homes, 822 permitted wells. Homes built 2009 or
  later (after North Carolina's July 2008 statewide permit law) are reported as a check.

**Label noise runs both ways.**

- **Negatives:** some are older wells that were never recorded.
- **Positives:** some may since have connected to city water without the well record being closed. 1,191 well homes
  built before 2005 (or with no year) are within 300 ft of a hydrant.

### 3. Results

Same metrics as Gaston, scored on exactly the same 270,438 homes. Intervals come from resampling whole block groups
1,000 times.

**(a) Transfer: the Gaston model, unchanged, with Gaston's cutoff (0.415)**

| Method | Precision (lower bound) | Recall | F1 (95% interval) | AUC |
|---|---|---|---|---|
| **Gaston model** | 0.33 | 0.23 | **0.27** (0.16 to 0.37) | **0.90** |
| EPA block estimate, cutoff 0.5 | 0.30 | 0.19 | 0.23 (0.09 to 0.35) | 0.59 |
| EPA block estimate, cutoff re-picked on Gaston | same as above | | | |
| Outside every service area | 0.13 | 0.23 | 0.16 (0.07 to 0.26) | 0.60 |
| WellCheck rule (outside and unincorporated) | 0.24 | 0.17 | 0.20 (0.07 to 0.33) | 0.58 |

Model minus EPA: F1 -0.03 to +0.11 (above zero in 87% of resamples, so **not a clear win**), AUC +0.25 to +0.37.
Model minus WellCheck rule: F1 +0.02 to +0.13 (100%), AUC +0.27 to +0.38. Flagging as many homes as the rule does
(3,492), the model finds 23% of permitted-well homes and the rule 17%.

Without the two building-outline features (retrained on Gaston, same recipe, Gaston cutoff 0.58): F1 0.26, AUC 0.90.
Model minus EPA F1 -0.04 to +0.09; model minus rule +0.01 to +0.11.

**(b) Local: trained on Mecklenburg's real labels, 5 folds holding out whole block groups**

| Method | Precision (lower bound) | Recall | F1 (95% interval) | AUC |
|---|---|---|---|---|
| **Model** | 0.32 | 0.51 | **0.39** (0.31 to 0.46) | **0.96** |
| EPA block estimate, cutoff 0.5 | 0.30 | 0.19 | 0.23 (0.09 to 0.35) | 0.59 |
| EPA block estimate, cutoff re-picked | same as above | | | |
| Outside every service area | 0.13 | 0.23 | 0.16 (0.07 to 0.26) | 0.60 |
| WellCheck rule | 0.24 | 0.17 | 0.20 (0.07 to 0.33) | 0.58 |

Model minus EPA: F1 +0.05 to +0.30 (above zero in 99.9% of resamples), AUC +0.30 to +0.43. Model minus WellCheck rule:
F1 +0.07 to +0.33 (100%), AUC +0.31 to +0.43.

- **Fold by fold:** model F1 0.33 to 0.46 and AUC 0.94 to 0.96. EPA ranged 0.00 to 0.42 and the rule 0.00 to 0.42.
- **Cutoff stability:** the cutoff picked inside training sets was stable (0.16 to 0.19), unlike Gaston's.
- **Other spatial splits:** with 2 km squares held out instead, F1 0.40 and AUC 0.96. Without the two building-outline
  features, F1 0.39 and AUC 0.96.
- **What the model leans on:** lot acres (41% of gain), EPA's probability of public water (12%), homes within 500 ft
  (10%), distance to the service-area edge (8%) and year built (7%). Unincorporated, the top feature in Gaston, carries
  under 1%.

**Cleaner subset: homes built 2005 or later (68,830 homes, 822 permitted wells)**

| Method | Precision (lower bound) | Recall | F1 (95% interval) | AUC |
|---|---|---|---|---|
| Model, local | 0.49 | 0.69 | **0.57** (0.41 to 0.70) | 0.97 |
| Gaston model, transfer | 0.68 | 0.35 | 0.46 (0.22 to 0.62) | 0.92 |
| EPA block estimate | 0.34 | 0.37 | 0.36 (0.11 to 0.59) | 0.68 |
| Outside every service area | 0.07 | 0.43 | 0.13 (0.05 to 0.26) | 0.68 |
| WellCheck rule | 0.20 | 0.34 | 0.25 (0.06 to 0.56) | 0.66 |

- **Local model:** minus EPA F1 +0.07 to +0.34; minus rule +0.07 to +0.44.
- **Transfer:** minus EPA F1 -0.03 to +0.20 (92% of resamples above zero); minus rule +0.01 to +0.30.
- **Built 2009 or later:** local F1 0.57, transfer F1 0.46 (precision at least 0.66), EPA 0.33, rule 0.22.

**Where it matters most** (local model; transfer in brackets)

- **Inside a service area** (261,679 homes, 3,766 permitted wells): the model finds 42% at a precision of at least 28%
  (F1 0.33, AUC 0.95) [transfer: finds 8%, F1 0.13]. EPA finds 1%; both rules find none, by design.
- **Outside every service area** (8,759 homes, 1,123 wells): model F1 0.56 [0.48]; EPA 0.44; WellCheck rule 0.36.
- **Split blocks** (2,165 homes, 330 wells): model F1 0.57 [0.46]; WellCheck rule 0.36; EPA 0.34.
- **Inside town limits** (248,105 homes, 3,057 wells): model F1 0.34, recall 38% [transfer: F1 0.06, recall 4%];
  EPA 0.12; WellCheck rule 0 (by definition).

**Label-rule sensitivity** (F1 for model, EPA, WellCheck rule; transfer / local). Every version below was fixed in
advance:

| Label version | Transfer | Local |
|---|---|---|
| Main rule | 0.27 / 0.23 / 0.20 | 0.39 / 0.23 / 0.20 |
| Only "Active" counts as a well | 0.24 / 0.21 / 0.17 | 0.36 |
| Every drinking-water record not marked abandoned | 0.26 / 0.23 / 0.19 | 0.38 |
| Homes within 100 ft of an orphan record count as wells | 0.27 / 0.23 / 0.20 | 0.37 |
| All home types, including apartments and townhouses (540,657 homes) | 0.20 / 0.16 / 0.14 | 0.30 |

The ranking (model first, EPA and the rule behind) holds in every version.

### Where EPA's block estimate misses wells (`epa_gap_meck.py`)

Counts from `mecklenburg/epa_gap_meck.json`. EPA's 2020 block estimate adds up to **2,769** well households in the
whole county (over the 474,637 housing units in blocks that hold an address point).

- **81%** of the 4,889 labeled permitted-well homes (3,939) sit in census blocks where EPA's estimate assigns **no**
  well households. Counting every address tied to a permit, including apartments and townhouses: 88% (7,957 of 9,092).
- Of the 1,117 blocks with at least one permitted-well home, EPA assigns zero wells to 1,013.
- **Cleaner subset** (homes built 2005 or later, when permit records are complete and a recent well is unlikely to
  have been replaced by a city connection): 63% (520 of 822) are still in blocks EPA assigns no wells.
- Caveat: some older permitted wells may since have connected to public water (1,191 pre-2005 well homes are within
  300 ft of a hydrant). Even removing all of them, 3,698 single-family permitted-well homes remain, more than EPA's
  2,769 well households for the entire county.

### How many local records are needed? (`learning_curve_meck.py`)

Numbers from `mecklenburg/learning_curve_meck.json`. Same 5 outer folds as the local test. Inside each fold's training
side, whole block groups are added in random order until they hold at least N permitted wells (a county that has
digitized records for only part of its area); the model trains on every labeled home in them and is scored on the
untouched held-out fold. 5 random draws per N. EPA and the WellCheck rule need no local labels: F1 0.23 and 0.20,
AUC 0.59 and 0.58, on the same homes.

| Target N | Wells used (mean) | Homes used (mean) | F1 mean (range over draws) | AUC mean (range) |
|---|---|---|---|---|
| 25 | 71 | 3,985 | 0.13 (0.07 to 0.22) | 0.88 (0.86 to 0.90) |
| 50 | 101 | 5,378 | 0.14 (0.08 to 0.23) | 0.90 (0.88 to 0.91) |
| 100 | 159 | 9,030 | 0.22 (0.09 to 0.26) | 0.92 (0.91 to 0.93) |
| 250 | 315 | 18,482 | 0.26 (0.24 to 0.28) | 0.93 (0.92 to 0.93) |
| 500 | 563 | 30,624 | 0.30 (0.27 to 0.33) | 0.94 (0.93 to 0.94) |
| 1,000 | 1,043 | 62,272 | 0.32 (0.30 to 0.34) | 0.95 (0.95 to 0.95) |
| 2,000 | 2,051 | 111,761 | 0.37 (0.35 to 0.38) | 0.95 (0.95 to 0.95) |
| all | 3,911 | 216,350 | 0.39 | 0.96 |

- **Ranking:** with records for only about 70 wells, the model already ranks homes far better than EPA or the rule
  (AUC 0.88 vs 0.59). A ranked outreach list is useful almost immediately.
- **Yes/no labels:** from about 300 local wells (block groups holding about 18,000 labeled homes), the model's F1
  beats both EPA and the rule in every draw, though narrowly at first (0.24 to 0.28 vs 0.23); it keeps improving up
  to the full set (0.39). Below about 150 wells the chosen cutoff is unstable and F1 swings widely.
- Same caveat as above: precision is a lower bound, and these are Mecklenburg numbers, not Gaston's.

### What this shows, and what it does not

1. **The headline Gaston numbers do not carry over.** F1 0.78 against presumed Gaston labels became 0.27 against real
   Mecklenburg labels for the same model. The WellCheck rule fell from 0.80 to 0.20. Gaston's presumed labels came from
   two city utilities, where "outside town limits" was nearly the whole story. Mecklenburg's wells sit inside towns and
   inside a county-wide service-area polygon.
2. **The model's lasting advantage is ranking.** In both tests it orders homes far better than EPA's block estimate or
   either rule (AUC 0.90 to 0.96 against 0.58 to 0.60). A ranked list for outreach is a safer use than a yes/no label.
3. **Retraining on local records matters.** The same recipe trained on real Mecklenburg labels found twice as many
   permitted-well homes (51% against 23%) at about the same precision.
4. **Precision is a lower bound.** Some "false alarms" are real, unrecorded wells. The cleaner subset suggests how much
   this matters: precision rises from 0.32 to 0.49 (local) and from 0.33 to 0.68 (transfer).
5. **Not Gaston.** This tests the method in a neighboring, more urban county with real labels. It does not measure
   accuracy in rural Gaston.

### Reproduce

```
bash public/model/run_all.sh /Users/rohank/wellcheck/data ~/Downloads   # Gaston first (saved model, EPA block table)
bash public/model/mecklenburg/run_meck.sh /Users/rohank/wellcheck/data ~/Downloads/tl_2024_37_tabblock20.zip
```

`run_meck.sh` downloads what is missing (`fetch_meck.sh`, about 1,000 polite requests), builds the house table, labels
and features, runs transfer and local tests with bootstraps (`evaluate_meck.py`, about 45 minutes), writes
`results_meck.json`, and runs `mecklenburg/tests/test_meck.py`. Those tests cover the label rules on a small synthetic
map, the home-type mapping, and a check that `results_meck.json` holds no house-level data.

## Gaston check against state well-test records (`dhhs/check_pwqd.py`)

Added Dec 2, 2026. Source: the NC DHHS Private Well Water Quality Database (public ArcGIS table of state-lab results
for private-well samples sent in by county health departments, 2009 on). Only the fields listed in `dhhs/run_pwqd.sh`
are downloaded; raw rows stay in the private data folder. Output: `dhhs/pwqd_gaston.json` (county totals only,
counts under 5 hidden).

Every row is a private well someone tested, so a matched home is a confirmed well. There are no "no well" rows, so
**only recall can be measured here** (the share of known wells each method flags), not precision or false alarms.
Tested wells are also not a random sample of wells: 28% of the records are required new-well tests (permitted wells),
and the county's grant-funded free testing was offered to residents it knew were on wells. Both lean toward wells the
county already knows about, which favors every method that relies on service-area maps.

- Gaston has 7,111 test records on 1,273 distinct addresses. 1,045 residential homes matched (by house number, street
  and ZIP, else by the geocoded point within 150 ft).
- Of those 1,045 confirmed-well homes: the model flags 85% (it flags 26,927 homes countywide); the WellCheck rule 80%
  (24,781 homes); the model's top 24,781 homes, the same list size as the rule, 81%; EPA's 2020 block estimate 65%
  (26,565 homes sit in blocks it credits with any wells, so its list is about as long as the model's).
- 18% of the confirmed-well homes sit inside EPA service-area polygons, 35% sit in census blocks EPA assigns zero
  wells, and 7% are inside town limits.
- Same pattern for homes tested 2015 or later (518 homes: model 88%, rule 82%, EPA 66%) and for homes built 2005 or
  later (235 homes: model 87%, rule 84%, EPA 64%).
- About 2.5% of arsenic results are above 0.010 mg/L (6,153 results; "<" values counted at the reporting limit).

What this shows: on real Gaston wells, the house-level list catches about 20 points more known wells than EPA's block
estimate. At the same list size, the model and the simple rule are about even here (81% vs 80%), which matches the
earlier finding that the Gaston model, trained on presumed labels, mostly reproduces the rule. The real accuracy test
in Gaston still needs the county's permit records.

## Statewide check: tested wells in blocks EPA assigns no wells (`dhhs/statewide_epa_gap.py`)

Added Dec 2, 2026. Same NC DHHS database, all 100 counties (345,558 result rows; same field list, no
owner fields; `dhhs/run_statewide.sh`). Output: `dhhs/statewide_epa_gap.json` (statewide and county totals only,
counts under 5 hidden). Figure: `figures/fig4_statewide_epa_gap`.

Method, fixed before the statewide run: keep rows whose geocoded point has at least 4 decimals and lies in NC; drop
points shared by 5 or more street addresses (town or ZIP centroids; 294 points); one location per well
(street key, else the point); place it in its 2020 census block and join EPA's 2020 estimate; "EPA assigns zero
wells" = `Est_Wells_2020` below 0.5, as in `epa_gap_meck.py`. Only tests from 2009 to 2018 carry a geocoded point, so
every located well was tested before EPA's 2020 estimate. Check of the geocoding: in Gaston, 94.7% of geocoded
points fall in the same block as the address-matched home (3,384 checks), and this method gives Gaston 37% and
Mecklenburg 85%, against 35% (matched homes) and 81% (permit records) from the county-level checks above.

- 45,112 tested-well locations. **37% (16,712) sit in census blocks where EPA's 2020 estimate
  assigns zero wells.** 36% sit in blocks EPA classes as public water.
- Robust to geocoding error: 32% are also at least 100 m from every block EPA credits with wells, and 28%
  (12,787) at least 250 m.
- By last test: 2009–2013 38%, 2014–2018 36%. Wells with a required new-well test on record
  36%; existing wells only 37%.
- Wells with a result over a health limit: 39% of 6,141 (arsenic over 0.010 mg/L 41% of 515; lead over 0.015
  35% of 777; nitrate over 10 36% of 161; E. coli 36% of 372; total coliform 39% of 4,871).
- 82 counties have at least 100 located wells; the median county share is 36%, and 48
  of them are at 25% or more. Highest shares cluster in the central and northeastern Coastal Plain (map).
- Context: EPA's 2020 estimate puts 810,901 NC households on wells and assigns zero wells to
  196,797 of 234,828 blocks.

What this shows: the gap found in Mecklenburg is statewide. More than a third of the private wells the state lab
tested, and four in ten of those with arsenic over the limit, are in blocks that block-level maps treat as having no
wells, so outreach planned from those maps would skip them. Limits: tested wells are not a random sample (testing
programs differ by county; new wells must be tested); some wells tested in 2009–2018 may have switched to public
water by 2020; the database has no "no well" rows, so this says nothing about blocks EPA credits with wells that have
none.

Why EPA's estimate misses them (`why_mapped_service_areas` in the JSON; run with `--sab-blocks`): 70% (11,639 of
16,712) of the tested wells in zero-well blocks are in blocks at least half inside a mapped community water system
service area (EPA SAB v3), against 3% of tested wells in blocks EPA credits with wells. East of longitude -78 (roughly
the Coastal Plain), 71% of tested wells are in zero-well blocks and 89% of those are inside mapped service areas. So
the estimate effectively treats "inside a service area" as "connected", and a home can sit inside a service area,
often a large county or rural system, and still use its own well. This is the case WellCheck's house-level model is
built for.

## Three counties with real well records: Mecklenburg, Wake, Buncombe (`multicounty_summary.py`)

Added Dec 2, 2026. Wake (`wake/`, county WellSeptic wells plus Raleigh's well layer) and Buncombe (`buncombe/`, the
county's well-record layer) were built with the Mecklenburg protocol: label rules written before any model run, the
same 16 features, spatial cross-validation by whole 2020 block groups, block-group bootstrap intervals, baselines on
identical homes. Details and every caveat: `wake/README_wake.md`, `buncombe/README_buncombe.md`. Summary:
`multicounty_summary.json`. Precision is a lower bound everywhere (unrecorded wells count as "no well").

| County | Well homes | Local model F1 (95% CI) | EPA F1 | Rule F1 | Local AUC | EPA AUC | Mecklenburg model, no local labels: F1 / AUC / recall | EPA gap |
|---|---|---|---|---|---|---|---|---|
| Mecklenburg | 4,889 | 0.39 (0.31–0.46) | 0.23 | 0.20 | 0.96 | 0.59 | (trained here) | 81% |
| Wake | 9,603 | 0.50 (0.47–0.52) | 0.22 | 0.34 | 0.96 | 0.75 | 0.26 / 0.91 / 86% | 37% |
| Buncombe | 7,908 | 0.51 (0.48–0.54) | 0.34 | 0.35 | 0.89 | 0.70 | 0.34 / 0.87 / 90% | 43% |

"EPA gap" = share of well homes in blocks where EPA's 2020 estimate assigns zero wells.

What holds across all three counties:
- **Trained on the county's own records, the model beats EPA's block estimate and the WellCheck rule** on F1 and
  ranking (AUC), in held-out neighborhoods. Homes built after each county's records become fairly complete: Wake
  (1997+) F1 0.62 vs rule 0.52 and EPA 0.26; Buncombe (2005+) 0.68 vs rule 0.60 and EPA 0.58; Mecklenburg (2005+)
  0.57 vs EPA 0.36.
- **Ranking carries over between counties; yes/no cutoffs don't.** With no local labels, the Mecklenburg model ranks
  homes better than EPA (AUC 0.91 in Wake, 0.87 in Buncombe vs 0.75 and 0.70) and flags most recorded wells (86%,
  90%), but its cutoff flags too many homes, so its F1 does not beat the simple rule (0.26 vs 0.34 in Wake; 0.34 vs
  0.35 in Buncombe). Wake's model applied to Mecklenburg ranks well (AUC 0.94) but scores F1 0.13. A few hundred local
  records fix the cutoff: with about 340 Wake wells, F1 0.38 (AUC 0.94) beats EPA and the Mecklenburg model in every
  one of 5 draws (it passes the rule in every draw only with all labels); with about 360 Buncombe records, F1
  0.40–0.43 beats EPA, the rule and the Mecklenburg model in every draw. This matches the Mecklenburg learning curve.
- **Wells inside mapped service areas:** without local labels, the Mecklenburg model flags 69% (Wake) and 74%
  (Buncombe) of recorded wells there; EPA's estimate 41% and 3%; the rule none by design.

The main caveat: Wake's and Buncombe's well records are far from complete for older homes (in Wake, no build year
reaches 50% record coverage, change point 1997; Buncombe's records become fairly complete from 2005). A model trained
on those records partly learns *where records exist*: the local models find only 3% (Wake, built before 1997) and 2%
(Buncombe, before 2005) of the recorded wells at older homes, while the Mecklenburg model finds 84% in Wake. So for
older homes the useful tools are a model trained where records are more complete, or better local records; and every
precision number here is a loose floor. Wake's layer has no well-use field, so some irrigation wells may count.

## Arsenic risk ranking: first test against the county's postcard method (`risk/`)

Added Dec 2, 2026. Gaston County currently mails free-test postcards to every parcel within 1,000 ft of a well with
an elevated arsenic result (county data analyst, Dec 2 call). WellCheck's first risk score is the smoothed share of
nearby tested wells that ever exceeded 0.010 mg/L (NC DHHS state-lab results, geocoded 2009–2018; smoothing distance
5,000 ft chosen by cross-validation on training-period wells only; well age was tested and left out because it made
predictions worse). Test that mimics use: fit on wells tested 2009–2013, score Gaston wells first tested 2014–2018
(593 wells, 11 over the limit). Details, every count and caveat: `risk/README_risk.md`, `risk/results_risk.json`.

- Ranking held-out wells by arsenic: AUC 0.95 (0.84–0.99). But plain distance to the nearest earlier high well scores
  0.94; the difference is within noise. Being inside a 1,000-ft circle scores 0.54.
- At the same mailing size, there are too few new over-limit wells in Gaston to show that either list finds more
  arsenic (counts under 5 are hidden; see the README). Statewide (13,636 held-out wells, 197 over the limit), a
  1,000-ft buffer drawn within each county finds more new over-limit wells than the risk score (17 vs 9), so the
  score is not better at finding arsenic.
- What the list does change: 34% of the homes inside the county-style 1,000-ft circles are homes the model predicts
  are on city water. Restricting a mailing to likely-well homes would save about a third of the postcards; the
  model's well predictions in Gaston are not yet checked against permits.

So the honest claim for the "Rank" step today is narrow: keep the county's circles, skip homes likely on city water,
and add likely-well homes with no permit nearby. A block-group arsenic summary exists but stays private until Gaston
County agrees to a public arsenic map (the county keeps its own off the web).

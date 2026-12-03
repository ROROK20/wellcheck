# WellCheck "Rank" step: arsenic risk score vs the county's 1,000-ft buffer

Added Dec 2, 2026. Code: `arsenic_wells.py`, `arsenic_risk.py`, `statewide_method_check.py`, `suppress_risk.py`;
run with `bash run_risk.sh`. Public results (aggregate only, counts of 1-4 hidden): `results_risk.json`,
`statewide_method_check.json` (the block-group file is kept private: see below). Every number below is copied from those files.
House-level outputs (each home's risk, tested-well locations and results, and an unsuppressed results file) stay in
the private `data/gaston/risk/` folder for the health department only.

## The short version

- **Ranking works in Gaston, but so does the county's own logic used as a ranking.** On 593 Gaston wells first tested
  in 2014-2018 (11 over 0.010 mg/L), the score built only from 2009-2013 tests has AUC 0.95 (95% interval 0.84-0.99).
  Plain distance to the nearest earlier over-limit well does about as well: 0.94 (0.85-0.97); difference interval
  -0.04 to +0.04. Arsenic clusters, and both capture that.
- **At the same mailing size, the 1,000-ft buffer list reached none of the 9 held-out over-limit wells** that matched a
  home (0 of 9 at 500, 1,000 and 2,000 ft). The WellCheck lists of the same sizes reached some, but the exact counts
  fall under the small-count rule and are hidden (a zero would be shown, so "hidden" here is never zero). With arsenic at or above 0.005 mg/L (16 held-out wells), the
  1,000-ft comparison is visible: WellCheck (risk x p_well) 5 of 16, buffer 0 of 16.
- **A third of the buffer's mail goes to homes the model puts on city water** (142 of 423 at 1,000 ft; 141 inside
  water service areas). The WellCheck list of the same size has 0 of either.
- **Too few positives for a firm Gaston answer.** Only 21 training wells (13 in the county) and 11 held-out wells were
  over the limit. Treat the Gaston head-to-head as a pilot result.
- **Statewide method check (197 held-out over-limit wells) tempers the claim.** Across NC the score ranks better than
  distance (AUC 0.88 vs 0.83; difference interval 0.01 to 0.10), but most of that is telling high-arsenic counties
  from low ones. When each county flags the same number of its own wells as the buffer would, the buffer reached
  more: 17 vs 9 at 1,000 ft, 32 vs 30 at 2,000 ft (this county-by-county version was added after the first run).
- **What can be claimed now:** the WellCheck list avoids city-water homes and extends past the 1,000-ft circle in a
  ranked order; it is not shown to find more arsenic than the buffer at the very top of the list.

## Data: tested-well locations

Source: the NC DHHS Private Well Water Quality Database pull already on disk (`../dhhs/run_statewide.sh`, no owner
fields). Rules (`arsenic_wells.py`, reusing `../dhhs/statewide_epa_gap.py` and `../dhhs/check_pwqd.py` unchanged):

- Keep results with an arsenic value; values starting with "<" are below the reporting limit and count as 0.
  "Over the limit" means above 0.010 mg/L (exactly 0.010 is not over).
- Gaston results are matched to a county residential address point (street key, else the DHHS geocoded point within
  150 ft) and placed at that home. Other results use the DHHS geocoded point if it is precise and not a shared
  centroid (the statewide rule). Wells within 5 km outside the county line are kept as neighbors for edge homes.
- One location per well; every result keeps its year, so each time window is summarized separately.

Counts (`results_risk.json` > `data`): 6,153 Gaston arsenic results; 2,958 matched by address, 393 by point,
2,589 could not be placed (in this table, Gaston tests from 2019 on carry neither an address nor a point, so they
cannot be used). 1,413 tested-well locations in the region: 1,086 in Gaston, 327 within 5 km outside it.

## The score

`risk(home) = (sum of w_i * over_i + m * p0) / (sum of w_i + m)`, with `w_i = exp(-d_i^2 / 2h^2)` for tested well i
at distance d_i (cut at 4h), `over_i` = 1 if that well ever tested above 0.010, `p0` = share of tested wells over the
limit. It is the local share of nearby tested wells over the limit, pulled toward the county rate when few wells are
nearby (the minimum-neighbor rule, done smoothly; m is how many wells' worth of pull). Outreach priority =
`risk x p_well` (chance the home is on a well and its well is over the limit).

- **Parameters by cross-validation on 2009-2013 wells only** (10 random folds x 5 repeats, log loss; grid h = 1,000 to
  20,000 ft, m = 1 to 30): h = 5,000 ft, m = 1 (cross-validated log loss 0.102 vs 0.144 for the county rate alone;
  AUC 0.88). m = 1 is the smallest value on the grid.
- **House age (YEARBLT) did not help:** adding built-year groups raised cross-validated log loss (0.0919 vs 0.0882,
  440 matched training wells, 10 over), so it is left out by the pre-set 1% rule.
- **Geology: not used.** No public geology layer at a neighborhood scale was on hand, the state geologic map is far
  coarser than the 5,000-ft kernel, and 21 training positives cannot support another map variable. The kernel already
  picks up the northwest pattern from the test results themselves.
- **Production score** (`data/gaston/risk/home_risk.parquet`, private): same h and m, all 1,413 located wells
  (36 ever over the limit; county rate 0.0255), every one of 117,114 homes scored. Among likely-well homes the median
  risk is 0.0018 and the 90th percentile 0.0616; 3,129 likely-well homes are at 2x the county rate or more, 1,466 at 5x
  or more. Columns: ADDRESS_ID, risk, p_well, priority, nearby_tested_wells (kernel-weighted count), rank (by priority).

## Validation design (fixed in `arsenic_risk.py` before any result was computed)

- **Train:** wells with an arsenic result in 2009-2013, labels from those results only: 645 wells (493 in Gaston),
  21 over the limit (13 in Gaston).
- **Test:** Gaston wells whose first arsenic result was in 2014-2018, dropping any within 50 ft of a training well
  (none were): 593 wells in 110 block groups, 11 over the limit, 21 at or above 0.005 mg/L; 556 matched to a home
  (9 over, 16 at or above 0.005). 149 had a required new-well test.
- **County method:** seeds = the 21 training wells over 0.010 (inside Gaston or within 5 km; both methods get the
  same information). Mail every home on a parcel that touches a 1,000-ft circle around a seed (homes without a
  parcel polygon: address point inside the circle). 500 and 2,000 ft as a sensitivity check.
- **WellCheck at equal size:** the top N homes by risk x p_well, and by risk alone, from the training-period score.
  Also the buffer restricted to likely-well homes (the model's predicted wells) vs WellCheck's top N at that size.
- **Measures:** held-out over-limit wells reached (their home is on the list); held-out tested wells reached; listed
  homes the model puts on city water / inside service areas. Intervals: bootstrap over block groups, 2,000 draws.
- Not possible: a later test. Tests from 2019 on have no location in the public table.

## Results

AUC among the 593 held-out wells (`auc_heldout_wells`):

| Ranking | Over 0.010 (11 wells) | At or above 0.005 (21 wells) |
|---|---|---|
| WellCheck risk | 0.95 (0.84-0.99) | 0.87 (0.69-0.95) |
| Distance to nearest earlier over-limit well | 0.94 (0.85-0.97) | 0.88 (0.74-0.94) |
| Inside a 1,000-ft buffer (yes/no) | 0.54 (0.50-0.57) | 0.52 (0.50-0.55) |

Equal mailing size, 1,000 ft (`head_to_head_equal_mailing_size` > `radius_1000ft`; "hidden" = a count of 1-4, or a
count whose complement is 1-4):

| List | Homes | Over-limit wells reached (of 9) | Wells at or above 0.005 reached (of 16) | Held-out tested wells reached (of 556) | Model says city water | Inside service area |
|---|---|---|---|---|---|---|
| County buffer, all homes | 423 | 0 | 0 | hidden | 142 (34%) | 141 (33%) |
| WellCheck top 423, risk x p_well | 423 | hidden | 5 | 9 | 0 | 0 |
| WellCheck top 423, risk only | 423 | hidden | hidden | 6 | 42 (10%) | 7 (2%) |
| County buffer, likely-well homes only | 281 | 0 | 0 | hidden | 0 | 0 |
| WellCheck top 281, risk x p_well | 281 | hidden | hidden | hidden | 0 | 0 |
| WellCheck top 281, risk only | 281 | hidden | hidden | hidden | 21 (7%) | 0 |

Other radii: at 500 ft the buffer mails 239 homes (94 on likely city water) and reaches 0 of 9; at 2,000 ft it mails
1,230 homes (520 the model puts on city water, 515 inside service areas) and still reaches 0 of 9, while the
WellCheck top 1,230 (risk x p_well) reaches 7 of the 16 wells at or above 0.005 and 15 held-out tested wells (buffer:
7). Restricting the buffer to likely-well homes cuts the list by a third (423 to 281 at 1,000 ft).

## Statewide method check (`statewide_method_check.json`)

Same design on every located NC test, to see how the method behaves with more positives (no statewide home table,
so "equal size" = the same number of held-out tested wells flagged). 29,600 located wells; training 15,876 wells
(306 over); held out 13,636 wells (197 over) in 99 counties; cross-validation chose h = 20,000 ft (the largest on
the grid) and m = 10.

- AUC: risk 0.88 (0.80-0.93), distance to nearest earlier over-limit well 0.83 (0.73-0.88), inside a 1,000-ft buffer
  0.54. Risk minus distance: 0.01 to 0.10.
- Statewide top K (pre-set): the buffer flags 77 held-out wells at 1,000 ft, 17 of them over the limit (22%); the
  score's top 77 hold 38 (49%). At 500 ft: 12 vs 25 of 41; at 2,000 ft: 32 vs 62 of 186. The county-clustered
  interval for the difference in share reached includes zero at every radius (1,000 ft: -0.125 to 0.309).
- Within each county (added after the first run, because no health department mails outside its county): the
  buffer reached 17 of the 197, the score 9, at 1,000 ft; 12 vs 5 at 500 ft; 32 vs 30 at 2,000 ft.

So the score's statewide edge comes mostly from separating high-arsenic regions from low ones. Inside one county, at
the buffer's small list sizes, "next door to a known high well" is as strong as or stronger than the smoothed score.
In Gaston none of the 9 matched held-out over-limit homes fell inside even the 2,000-ft buffer list, which is why the
buffer reached none of them there; that may not repeat.

## Caveats (read before quoting)

- **Few positives.** 13 training and 11 held-out over-limit wells in Gaston. Intervals are wide; a single cluster of
  wells can move every Gaston number. The intervals for the WellCheck-minus-buffer differences are in the private
  results file only (the counts behind them are under 5).
- **Tested wells are not a random sample.** New wells must be tested; grant-funded free testing reached people the
  county knew about; worried owners test more. Held-out "positives" are wells someone chose to test.
- **Geocoding.** 2009-2018 locations are DHHS geocodes or matched address points, not wellheads (see the statewide
  section of `../METHOD.md` for the geocoding check). A well can be placed at a neighboring home.
- **Labels.** "Ever over 0.010" from one or more tests; single samples vary. Reporting limits differ (0.001 and 0.005),
  so the secondary threshold is 0.005.
- **The county's real method may differ.** Its seeds are its own records and its "elevated" cutoff is not known to
  us; we used over 0.010 and counted homes (residential address points) on parcels touching the buffer.
- **Likely-well flags are the model's** (trained on presumed labels; see `../METHOD.md`), so "on city water" counts
  are model estimates, not confirmed connections.
- **No later test.** Tests from 2019 on have no location in the public table. The county's own records (with
  addresses) would allow a proper 2019-2026 check.
- **Block-group file (private, `data/gaston/risk/`; not published until Gaston County OKs a public arsenic map, since the county keeps its own arsenic map off the web).** `blockgroup_risk.json` lists only the 68 block groups with at least 5 tested wells (86% of
  likely-well homes): tested-well count, likely-well homes, mean risk. No over-limit counts. The county keeps its own
  arsenic map off the web, so ask the health department before putting this file on the site.

## Reproduce

```
bash public/model/risk/run_risk.sh            # ~1 min; writes the three JSON files and runs the tests
.venv/bin/python -m pytest -q public/model/risk/tests
```
Needs `data/dhhs/pwqd_nc.parquet` (`../dhhs/run_statewide.sh`), `data/gaston/{homes,home_scores,address,parcels,
blocks}.parquet` (`../run_all.sh`) and `data/raw/census_counties/cb_2023_us_county_5m.zip`.

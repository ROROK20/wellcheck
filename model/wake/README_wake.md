# Real-label test: Wake County, NC

Second real-label county after Mecklenburg. Every number below comes from `results_wake.json`, `epa_gap_wake.json` or
`learning_curve_wake.json`, which `run_wake.sh` regenerates from public data. House-level tables stay in the private
`data/wake/` folder. Counts of 1 to 4 are shown as "<5" in the JSON files.

## The short version

- **Wake's well records are far from complete, so the labels are mostly "recorded well vs. no record".** In the
  WellCheck "likely well" group (outside every EPA service area and outside town limits), only 21.7% of labeled homes
  carry a well record. For homes built 1975-1996 the share is 14% or less in every build year. Every precision below
  is a loose lower bound, and recall on recorded wells is the cleanest number.
- **Mecklenburg model, no Wake labels (transfer):** F1 0.26 (0.24 to 0.28), recall 86%, precision at least 16%,
  AUC 0.91. It beats EPA's block estimate (F1 0.22, AUC 0.75) in every resample, but the simple WellCheck rule scores
  higher on F1 (0.34) here. It ranks homes better than both (AUC 0.91 vs 0.75 and 0.84).
- **Retrained on Wake's labels (local, block groups held out):** F1 0.50 (0.47 to 0.52), recall 51%, precision at
  least 48%, AUC 0.96; beats EPA and the rule in every resample. **But it partly learned where records exist:** it finds
  only 3% of recorded wells at homes built before 1997, where the unchanged Mecklenburg model finds 84%.
- **Learning curve:** about 340 local wells give F1 0.38 and AUC 0.94, beating EPA and the Mecklenburg transfer in
  every draw. Even 95 wells give AUC 0.91 (above EPA and the rule).
- **EPA gap:** 37% of Wake's recorded-well homes sit in census blocks where EPA's 2020 estimate assigns no wells
  (59% of those inside EPA service areas).

## Data (endpoints; only listed fields were requested)

| Layer | Endpoint | Rows |
|---|---|---|
| Well records (labels, main) | `maps.raleighnc.gov/arcgis/rest/services/Environmental/Wells/MapServer/0` ("Septic and Well Layers", Wake County data on the City of Raleigh server) | 13,276 |
| Well records (older snapshot) | `services1.arcgis.com/a7CWfuGP5ZnLYE7I/.../WellSeptic/FeatureServer/1` (Wake County) | 9,318 |
| Homes: Master Address Repository | `.../Wake_County_MAR_Address_Data_Public/FeatureServer/0` (feature type, unit type, city limits; no address text) | 696,590 |
| Hydrant distance per address | `.../MAR_Fire_Protection_Data_view/FeatureServer/0` (station rank 1) | 696,296 |
| Parcels (year built, use, design style, land class, values, acres) | `maps.wakegov.com/arcgis/rest/services/Property/Parcels/FeatureServer/0` (no owner, mailing, site-address, deed or sale fields) | 439,944 |
| Town limits (cross-check) | `maps.wakegov.com/.../Jurisdictions/Jurisdictions/FeatureServer/0` | 4,271 |
| FEMA NFHL 1% flood zones, DFIRM 37183C | `hazards.fema.gov/.../NFHL/MapServer/28` | 3,565 |
| Building footprints | Microsoft US building footprints, North Carolina file, clipped to Wake | 338,183 |
| EPA SAB v3 service areas | EPA GitHub GeoPackage, read by byte range (NC systems only) | 299 polygons |
| EPA 2020 block well estimates, TIGER 2020 blocks | files already on disk | 14,470 blocks |
| Hydrant points (check only) | Cary `maps-apis.carync.gov/.../WaterDistribution/MapServer/0`; Fuquay-Varina `gis1.fuquay-varina.org/.../All_Utilities/MapServer/8` | 11,450; 4,944 |

Gaps: no countywide hydrant point layer was found (published points only for Cary and Fuquay-Varina, none found for
Raleigh Water); no countywide county footprint layer (Raleigh and Fuquay-Varina only); the well layer has no use field and no permit date.
Download note: ArcGIS Online hosted layers return at most 100,000 ids per request, so `fetch_layer_wake.py` (a copy of
Mecklenburg's fixed downloader) lists ids in windows and checks every layer against the server count. All row counts
above match the server. The FEMA server reset connections repeatedly; a rerun resumes from cached batches.

## Home table

583,821 homes (residential MAR points), 389,130 inside an EPA service-area polygon, 78,163 outside town limits.
Groups: likely well 40,285; town homes outside mapped areas 154,406; edge 102,059; likely public 287,071. 573 split
blocks hold 18,366 likely-well homes. EPA's block estimate adds up to 40,232 well households of 462,582 housing units.
Home types: SFR 375,544; APT 165,561; MFR 31,803; MHP 6,365; DW 3,778; SW 422; MOD 348.

The 16 features are Gaston's `features.py`, run unchanged, except:

- **Hydrant distance is not built identically.** It is the county's road-network distance from each address to the
  nearest hydrant (computed nightly by the county), not a straight line. Checked on 58,495 labeled homes in Cary,
  Morrisville and Fuquay-Varina against published hydrant points: median 133 ft by road vs 154 ft straight (median
  ratio 0.84); 92% vs 94% within 300 ft. Every test was also run without it (below: almost no change).
- **Building outlines** are Microsoft roof footprints (Mecklenburg: county roof footprints). 75.8% of homes sit on a
  parcel with a footprint; being imagery-based, the file may miss the newest homes. Also tested without the two building features.
- Home types come from the parcel's use code and design style plus the MAR feature and unit type; unincorporated
  comes from the MAR point's own city-limits field (cross-checked against the town polygons).

## Labels (`labels_wake.py`): rules fixed before any model run

**Records.** wells_full is the label source; a WellSeptic record is added only if its permit number is not in
wells_full (37 added; most repeat a wells_full permit under an older PIN). Pooled: 13,313 records. Status: blank
7,384; ACTIVE 5,189; ABANDONED 675; INACTIVE 65. Permit series: D 9,141; GW 2,009; I 933; WS 493; blank 602.
Locations: estimated 6,947, GPS 6,308. 3,952 records carry a well depth.

- **Qualifying well:** status ACTIVE or blank (12,573 records). **Uncertain:** INACTIVE. **Abandoned:** a home whose
  only records are abandoned wells is left out (possible switch to city water, or an unrecorded replacement well).
- **All permit series count**: there is no use field, so irrigation or geothermal wells cannot be removed.
- **Tie to a home:** the record's PIN equals the home's parcel PIN, or its point lies in that parcel. 11,179 qualifying
  records tie to a home; 1,394 are orphans, and homes within 100 ft of an orphan are left out. Neighbors stay negatives.
- **Excluded home types** (same as Gaston and Mecklenburg): APT, MFR, MHP, townhouses, condos, parcels with 3+ homes,
  vacant parcels, homes built 2024 or later.

| | Homes |
|---|---|
| Labeled (579 block groups) | 288,867 |
| Recorded well | 9,603 (1,939 inside EPA service areas; 9,193 outside town limits) |
| Public (no record) | 279,264 |
| Ambiguous (left out) | 990 |
| Excluded types | 293,964 |

**Permit-record start year.** The Mecklenburg-style rule (first build year from which at least half of likely-well
homes carry a record, every year through 2023) **found no year**: the share is 0.09 to 0.14 for every build year
1975-1996, 0.42 to 0.49 for 1997-2005, 0.11 to 0.13 for 2006-2007 (a gap in the records) and 0.23 to 0.58 after.
The fallback, written down before any model run, takes the change point: **1997**. "Recent homes" (built 1997 or
later: 161,703 homes, 5,902 wells) are a less noisy subset, not a clean one.

## Results

Same metrics and code as Mecklenburg (`evaluate.py`, `train.py`), scored on the same 288,867 homes; intervals from
1,000 block-group resamples. Precision is a lower bound throughout.

| Method | Precision (lower bound) | Recall | F1 (95% interval) | AUC |
|---|---|---|---|---|
| **Local model** (Wake labels, bg5) | 0.48 | 0.51 | **0.50** (0.47 to 0.52) | **0.96** |
| **Transfer: Mecklenburg model**, its cutoff 0.169 | 0.16 | 0.86 | 0.26 (0.24 to 0.28) | 0.91 |
| Transfer: Gaston model (presumed labels) | 0.19 | 0.82 | 0.31 | 0.92 |
| EPA block estimate (`epa_block_050`) | 0.13 | 0.63 | 0.22 (0.20 to 0.24) | 0.75 |
| Outside every service area | 0.08 | 0.80 | 0.14 | 0.73 |
| WellCheck rule | 0.22 | 0.79 | 0.34 (0.32 to 0.36) | 0.84 |

- Local minus EPA: F1 +0.25 to +0.30; minus rule: +0.13 to +0.18 (both above zero in every resample).
- Mecklenburg transfer minus EPA: F1 +0.02 to +0.06 (every resample); minus rule: -0.10 to -0.06 (never above zero);
  AUC +0.14 to +0.19 over EPA and +0.05 to +0.08 over the rule.
- Same list size as the rule (34,680 homes): local model finds 87% of recorded wells, Mecklenburg transfer 61%,
  Gaston model 76%, rule 79%. Same list size as EPA (45,251): local 93%, transfer 77%, EPA 63%.
- Local folds: F1 0.46 to 0.52, cutoffs 0.27 to 0.29. 2 km tiles held out instead: F1 0.50, AUC 0.96.
- Without the hydrant feature: local F1 0.49, transfer 0.27. Without building features: local 0.50, transfer 0.26.
- Local model leans on: unincorporated (35% of gain), lot acres (21%), distance to service-area edge (16%), year built
  (12%), hydrant distance (4%).

**Where it matters** (local; Mecklenburg transfer in brackets)

| Subgroup | Homes / wells | Local | [Transfer] | EPA | Rule |
|---|---|---|---|---|---|
| Inside EPA service areas | 189,130 / 1,939 | recall 23%, F1 0.30 | [recall 69%, F1 0.10] | recall 41%, F1 0.09 | 0 |
| Outside service areas | 99,737 / 7,664 | F1 0.53 | [0.38] | 0.29 | 0.36 |
| Split blocks | 39,148 / 4,971 | F1 0.51 | [0.25] | 0.23 | 0.37 |
| Inside town limits | 219,427 / 410 | recall 1%, F1 0.02 | [recall 20%, F1 0.08] | 0.01 | 0 |
| **Built 1997 or later** | 161,703 / 5,902 | **F1 0.62** (0.60 to 0.64), P 0.50, R 0.80, AUC 0.98 | [F1 0.37 (0.33 to 0.41), R 0.87] | 0.26 | 0.52 |
| Built before 1997 | 126,548 / 3,630 | **recall 3%**, F1 0.06 | [recall 84%, F1 0.18] | 0.17 | 0.21 |
| Built 2009 or later | 73,290 / 2,037 | F1 0.60 | [0.36] | 0.19 | 0.51 |

Recent homes: local minus rule F1 +0.06 to +0.13; transfer minus rule -0.20 to -0.11; transfer minus EPA +0.08 to +0.16.

**Reverse transfer (Wake model on Mecklenburg's 270,438 labeled homes, Wake cutoff 0.253):** F1 0.13 (0.06 to 0.21),
recall 8%, precision at least 44%, AUC 0.94 (0.93 to 0.95). EPA there: F1 0.23, AUC 0.59; rule 0.20, AUC 0.58. Model
minus EPA F1 -0.17 to -0.01. At the rule's list size (3,492 homes) it finds 22% of Mecklenburg's permitted wells vs the
rule's 17%. Without hydrant distance: F1 0.12, AUC 0.94. (Mecklenburg's own model, same CV: F1 0.39, AUC 0.96.)

**Label-rule sensitivity** (F1: transfer / EPA / rule, then local; all fixed in advance)

| Version | Wells | Transfer / EPA / rule | Local |
|---|---|---|---|
| Main | 9,603 | 0.26 / 0.22 / 0.34 | 0.50 |
| Only ACTIVE counts | 4,015 | 0.14 / 0.12 / 0.19 | 0.45 |
| Only records with a well depth | 2,895 | 0.10 / 0.09 / 0.14 | 0.49 |
| Abandoned-only homes count as public | 9,603 | 0.26 / 0.22 / 0.34 | 0.49 |
| Homes within 100 ft of an orphan count as wells | 10,432 | 0.28 / 0.23 / 0.35 | 0.48 |
| All home types (537,876 homes) | 15,932 | 0.24 / 0.22 / 0.31 | 0.39 |

The order holds in every version: local model first, then the rule, the Mecklenburg transfer, EPA.

## Learning curve (`learning_curve_wake.py`)

Same design as Mecklenburg (whole training block groups added until they hold N recorded wells; 5 draws), plus a
minimum of 3 block groups per sample (a single Wake block group can hold more than N wells, which leaves the inner
cutoff split nothing to split). No-label references on the same
homes: EPA F1 0.22 / AUC 0.75, rule 0.34 / 0.84, Mecklenburg transfer 0.26 / 0.91.

| Target N | Wells used (mean) | Homes used (mean) | F1 mean (range) | AUC mean (range) |
|---|---|---|---|---|
| 50 | 95 | 3,327 | 0.20 (0.13 to 0.32) | 0.91 (0.89 to 0.92) |
| 100 | 150 | 4,508 | 0.28 (0.15 to 0.36) | 0.92 (0.89 to 0.93) |
| 300 | 343 | 9,651 | 0.38 (0.33 to 0.39) | 0.94 (0.93 to 0.94) |
| all | 7,682 | 231,094 | 0.50 | 0.96 |

From about 340 wells the local model beats EPA and the Mecklenburg transfer on F1 and AUC in every draw; it beats
the rule's F1 in every draw only with all labels. With 95 wells its AUC already beats EPA and the rule in every draw,
but not the Mecklenburg transfer.

## EPA gap (`epa_gap_wake.py`)

EPA's 2020 block estimate gives Wake 40,232 well households; every Wake block is all-wells (1,366) or no-wells (13,104).
- 37% of labeled recorded-well homes (3,541 of 9,603) sit in blocks EPA assigns no wells; 33% (1,953 of 5,902) of
  those built 1997 or later.
- Inside EPA service areas: 59% (1,136 of 1,939); outside: 31% (2,405 of 7,664).
- 871 of the 1,697 blocks holding a recorded-well home get no wells from EPA.

## Caveats (read before quoting)

1. **Incomplete records dominate.** Unrecorded wells are labeled "public", so precision is a loose lower bound and the
   local model is rewarded for predicting *where records exist* (build years 1997-2005 above all), not only
   where wells are. Its 3% recall on pre-1997 recorded wells shows this; for an outreach list, the transfer model's
   behaviour on older homes matters. Recall on recorded wells and equal-list-size recall are the safest numbers.
2. **No use field:** some positives may be irrigation or geothermal wells at homes on city water (1,939 recorded wells
   sit inside service areas; 687 recorded-well homes built before 1997 or of unknown age are within 300 ft by road of
   a hydrant). Some recorded wells may since have been replaced by a city connection.
3. **Start year by fallback:** no build year has half of likely-well homes recorded; 1997 is a change point.
4. **Hydrant feature** is a road-network distance (different from Gaston and Mecklenburg); results barely move
   without it. **Footprints** are Microsoft's, missing newer homes.
5. **EPA polygons** leave 154,406 town homes outside every mapped service area; the "outside" rule and the WellCheck
   rule inherit that.
6. **Cross-county:** the Mecklenburg-trained cutoff flags many more homes in Wake (precision 0.16); its ranking holds
   (AUC 0.91). The Wake-trained model applied to Mecklenburg flags too few (recall 8%) but ranks well (AUC 0.94).
   Cutoffs do not travel between counties; rankings do.
7. Not Gaston: this tests the method in a third county, it does not measure accuracy in Gaston.

## Reproduce

```
bash public/model/run_all.sh /Users/rohank/wellcheck/data ~/Downloads                     # Gaston (saved model)
bash public/model/mecklenburg/run_meck.sh /Users/rohank/wellcheck/data ~/Downloads/tl_2024_37_tabblock20.zip
bash public/model/wake/run_wake.sh /Users/rohank/wellcheck/data ~/Downloads/tl_2024_37_tabblock20.zip
```

`run_wake.sh` downloads what is missing (`fetch_wake.sh`: polite, resumable requests; the statewide footprint file is
deleted after clipping), builds homes, labels (and the start year), features, runs `evaluate_wake.py` (the slow step),
`summary_wake.py`, `learning_curve_wake.py`, `epa_gap_wake.py` and `tests/test_wake.py` (label rules on
a synthetic map, home types, permit pooling, start-year rules, suppression, id paging, and aggregate-only JSON).

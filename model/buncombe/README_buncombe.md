# Real-label test: Buncombe County, NC (third county, mountains)

Run Dec 2, 2026. Every number in this file comes from `results_buncombe.json`, `epa_gap_buncombe.json` or
`learning_curve_buncombe.json`, which `run_buncombe.sh` regenerates from public data. House-level tables (addresses,
parcel numbers, predictions) stay in the private `data/buncombe/` folder; the JSON files hold county totals only, with
counts from 1 to 4 shown as "<5".

Same protocol as Mecklenburg: spatial CV holding out whole 2020 block groups, LightGBM with fixed settings, yes/no cutoff
from an inner spatial split, 1,000 block-group bootstrap resamples for intervals, and baselines scored on exactly the
same homes. **Precision is a lower bound everywhere**: "public" only means "no well record", and many wells have no
record. Recall on well-record homes is the cleanest number.

## The short version

- **Labels:** 91,642 labeled homes in 167 block groups; 7,908 are tied to an individual or shared well record. 96% of
  those homes are outside town limits and 30% sit inside an EPA service-area polygon.
- **WellCheck's simple rule does far better here than in Mecklenburg:** F1 0.35 and recall 69% (Mecklenburg: 0.20 and
  17%), because most recorded wells are in the unincorporated county. EPA's block estimate: F1 0.34, recall 57%.
- **Transfer (model trained on all of Mecklenburg's labels, no Buncombe labels): a tie on F1, a clear win on ranking.**
  F1 0.34 (0.31 to 0.36), the same as EPA and the rule (model minus rule -0.023 to +0.002). It finds far more of the
  recorded wells (recall 90% against 57% and 69%) at a lower measured precision (at least 0.21 against 0.25 and 0.23),
  and it orders homes much better: AUC 0.87 against 0.70 and 0.74, ahead in every resample. Flagging as many homes as
  the rule does, it finds 76% of well-record homes against the rule's 69%.
- **Local (trained on Buncombe's records, block groups held out):** F1 0.51 (0.48 to 0.54), recall 48%, precision at
  least 0.55, AUC 0.89; ahead of EPA and the rule by +0.14 to +0.18 F1 in every resample. **Much of that edge is the
  record-keeping, not the wells:** records are sparse before 2005, and the local model flags almost no older homes
  (it finds 2% of the well-record homes built before 2005). See the post-hoc checks.
- **Cleaner subset (homes built 2005 or later; 20,848 homes, 4,306 well-record homes):** local F1 0.68 (0.65 to 0.71),
  transfer 0.61 (0.57 to 0.66), the rule 0.60, EPA 0.58.
- **Inside EPA service areas** (66,731 homes, 2,352 well-record homes): the local model finds 31% of these wells with at
  least 43% of its picks right; the transfer model finds 74% (precision at least 0.14); EPA finds 3%; both rules find
  none, by design.
- **EPA gap:** 43% of well-record homes (3,369 of 7,908) sit in census blocks where EPA's 2020 estimate assigns no
  wells; 41% even for homes built 2005 or later. EPA counts 20,416 well households in the whole county.
- **Learning curve:** a local model needs about 360 well records (block groups holding 4,839 labeled homes on average) before
  its F1 beats EPA, the rule and the Mecklenburg model in every draw; even then the Mecklenburg model still ranks homes
  slightly better (AUC 0.87 against 0.86). Only the full local set (6,326 records per fold on average) ranks better.

### Across counties (real labels; Mecklenburg numbers copied into `results_buncombe.json` from `results_meck.json`)

| | Mecklenburg | Buncombe |
|---|---|---|
| Labeled homes / well-record homes | 270,438 / 4,889 | 91,642 / 7,908 |
| Local model F1 / AUC | 0.39 / 0.96 | 0.51 / 0.89 |
| EPA block estimate F1 / AUC | 0.23 / 0.59 | 0.34 / 0.70 |
| WellCheck rule F1 / recall | 0.20 / 17% | 0.35 / 69% |
| Transferred model F1 / AUC | 0.27 / 0.90 (Gaston model) | 0.34 / 0.87 (Mecklenburg model) |
| Cleaner subset (built 2005+): local / EPA / rule F1 | 0.57 / 0.36 / 0.25 | 0.68 / 0.58 / 0.60 |
| Inside service areas: local model finds / EPA finds | 42% / 1% | 31% / 3% |

In both counties the house-level model ranks homes far better than EPA's block estimate and the simple rule, and a
model trained on local records beats both on F1. A transferred model ranks well but, on yes/no picks, only ties the
baselines in Buncombe, where the simple rule already does well.

## 1. What the well records are

Source: "Buncombe County Well Data", a public but unlisted hosted layer in **Buncombe County's own ArcGIS Online
organization** (organization name "Buncombe County", URL key `bunco`; its staff accounts use `@buncombenc.gov`):
https://services6.arcgis.com/VLA0ImJ33zhtGEaP/arcgis/rest/services/Buncombe_County_Well_Data/FeatureServer/0
(item 9105c930f8354d0ab9cd4ff6520490dc).

- **No description, tags, license or date field.** The layer's internal name is `DistinctWells_Geocoded1`. It was created
  and last edited on Oct 11, 2024, two weeks after Hurricane Helene; the same account published the county's Helene
  "Wellness Check" survey and map that October. So the list was probably compiled for the Helene response, but that is
  an inference from timing: the county does not say what the source table is or which years it covers.
- **13,466 records.** `USER_well_type`: Individual Well 11,612; Shared Well 998; Municipal 421; blank 175; Community Well
  125; SPRING 108 (plus "Spring" <5); Livestock Well 24.
- **`Status` and `Score` describe geocoding, not the well.** The layer's metadata names the county's own `pinn` locator
  (gis.buncombecounty.org/arcgis/rest/services/pinn/GeocodeServer). Status M (matched) 9,455, every one with a point and
  9,454 with Score 100; Status U (unmatched) 4,011, no point. `Match_type` is A (automatic) for every record.
- **Parcel numbers:** 12,810 records carry one. 3,592 of those (3,077 distinct numbers) are not in today's parcel layer:
  the parcel was later split, combined or renumbered, which is also why the locator could not place them. The county's
  yearly parcel snapshots still hold 1,168 of those numbers in 2016, 123 more in 2019 and 75 more in 2022 (used below).
- **What "Municipal" means is unclear.** It could be a public-supply well or a property on public water. Such records
  sit in the same kinds of places as individual wells, so they are left out of both classes.
- **Which years?** There is no date, but coverage can be read from the data. Among homes in WellCheck's likely-well group
  (outside every service area and outside town limits, where most homes are on wells), the share with a well record is
  between 0.073 and 0.205 for every build year from 1975 to 2004, then between 0.333 and 0.677 for every build year
  from 2005 to 2023. By five-year span: 0.11 to 0.16 before 2005, 0.42 to 0.66 from 2005 on. So the series is much more
  complete for wells at homes built from 2005 (the same break Mecklenburg's permits show) and runs to at least 2023;
  older wells appear only when a later record touched them. Even among likely-well homes built since 2005, a third
  to two thirds have no record, so the "no record" side is noisy throughout.
- Not downloaded: the input address, matched address, site location and ZIP fields.

## 2. Layers fetched (`fetch_buncombe.sh`, explicit field allowlists)

No owner, care-of, mailing, site-address, deed or sale field was requested from any layer.

| Layer | Endpoint | Fields taken |
|---|---|---|
| Well records (labels) | services6.arcgis.com/VLA0ImJ33zhtGEaP/arcgis/rest/services/Buncombe_County_Well_Data/FeatureServer/0 | Score, Match_type, Addr_type, Status, USER_parcel_num, USER_well_type |
| Address points (homes) | gis.buncombecounty.org/arcgis/rest/services/opendata/FeatureServer/2 | LocationID |
| Parcels with tax values | gis.buncombecounty.org/arcgis/rest/services/Accela/MapServer/0 | pinnum, pin, pinext, nmptype, Class, Improved, Acreage, City, CondoUnit, BuildingValue, ImprovementValue, LandValue |
| Residential buildings, tax year 2025 | services6.arcgis.com/VLA0ImJ33zhtGEaP/arcgis/rest/services/Real Estate Appraisal Residential Building 2025/FeatureServer/0 | PIN, BldgNo, Style, SqFeet, YearBuilt, BldgValue |
| Manufactured and modular homes (the county's appraisal building table as served by the City of Asheville) | gis.ashevillenc.gov/server/rest/services/Property/PropertyTables/FeatureServer/58 | parcelid, buildingid, buildingtype, yearbuilt, landuse |
| Building footprints | gis.buncombecounty.org/arcgis/rest/services/opendata_2/MapServer/5 | PIN, Status |
| Town limits | gis.buncombecounty.org/arcgis/rest/services/opendata/FeatureServer/4 | DistCode, Description |
| Fire hydrants | services6.arcgis.com/VLA0ImJ33zhtGEaP/arcgis/rest/services/Hydrants/FeatureServer/0 | INSTALLDAT, LIFECYCLES, SOURCE |
| FEMA NFHL flood zones (DFIRM 37021C) | hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28 | DFIRM_ID, FLD_ZONE, ZONE_SUBTY, SFHA_TF |
| EPA SAB v3 service areas | EPA ORD_SAB_Model GitHub GeoPackage, read by byte range with a bounding box | NC systems touching the county |
| Old outlines for retired parcel numbers | gis.buncombecounty.org/arcgis/rest/services/opendata_2/MapServer/8, /11, /15 (2016, 2019, 2022 snapshots) | PIN |
| Asheville Water service-line inventory (label-noise check only, never a model input) | gis.ashevillenc.gov/server/rest/services/Water/WaterLSLPublic/FeatureServer/0 | parcel_num, mun_account_type |
| EPA 2020 block well estimates, SAB v3 block table, 2020 TIGER blocks | statewide files already on disk | county 021 |

Gaps: no public water-main layer and no current hydrant layer exist (the City of Asheville's water-district service
needs a login); the only hydrant layer is old (below). Looked at and not used: the county's "Well OP Finals" (a short
list of old operation-permit cases) and "Septic OPs Finaled" (septic permits say nothing about the water source).

## 3. The house table and the 16 features (`build_homes_buncombe.py`, `features_buncombe.py`)

Same column names as Mecklenburg's table, so `model/features.py` runs **unchanged**.

- **Homes:** Buncombe's address points carry no use code, so a home is an address point inside a residential-class
  parcel (single-family, condo, townhome, manufactured-home site, multiple residences, apartments, mobile-home park) or
  inside a parcel of another class whose appraisal roll lists a dwelling. 151,174 homes: 146,485 on residential-class
  parcels and 4,689 on other parcels with a dwelling on the roll.
- **Built the same way as Mecklenburg:** inside an EPA v3 service area (NC systems only) and signed distance to its edge;
  EPA block well share and probability of public water; urban block; FEMA flood zone; homes within 500 ft and 1,500 ft;
  lot acres (GIS area of the parcel); building value (buildings plus other improvements, the analog of Mecklenburg's
  buildings plus yard items); buildings on the lot and the largest one (county roof footprints, the same kind of outline
  Mecklenburg uses); unincorporated (outside all six town polygons).
- **Year built:** the largest dwelling in the tax-year-2025 residential building table, or the manufactured home's year
  from the appraisal building table. Missing for 2.4% of labeled homes.
- **Not built identically, so every model was also run without them:**
  - **Hydrant distance.** The only public hydrant layer ("buncombe county fire hydrants") is an old snapshot: the install
    dates it records run from 1963 to 2004. Coverage is uneven: 105.5 hydrants per 1,000 single-family homes in
    Asheville, 106.4 in Weaverville and 317.2 in Biltmore Forest, but 31.7 in Black Mountain, 20.4 in Woodfin and 5.9 in
    Montreat, so homes there look far from a hydrant even on town water.
  - **Home type.** Single- vs double-wide comes from the appraisal building type, not an address-layer code; triple-wides
    count as double-wide, "MH conversion" as single-wide, and manufactured-home sites with no building on the roll
    default to single-wide.
- **The two counties differ:** labeled Buncombe homes sit far closer to a service-area edge (median 2,946 ft inside,
  against 16,586 ft in Mecklenburg), on bigger lots (0.55 against 0.28 acres), with fewer neighbours (19 against 41
  homes within 500 ft), and most are unincorporated.

## 4. Label rules (`labels_buncombe.py`), fixed before any model was run on Buncombe

- **Well (positive):** the home's parcel is tied to an **Individual Well** or **Shared Well** record.
- **Never a household's own well:** **Municipal** and **Community Well** records. A home tied only to these is left out
  as ambiguous, like Mecklenburg's public-supply wells.
- **Uncertain:** **Spring** and blank-type records (a private source that is not a well, or unknown): left out.
- **Ignored:** **Livestock Well** (not drinking water).
- **Geocode cutoff:** a record's point is used only if Status is M and Score is at least 90.
- **Tie to a home:** the record's parcel number equals the home's parcel number, or its point lies inside the home's
  parcel.
- **Retired parcel numbers:** a record whose parcel number no longer exists is placed with that parcel's outline in the
  oldest county snapshot that has it (2016, else 2019, else 2022). If the homes inside that old outline sit on exactly
  one current parcel, the record ties to it; if they sit on several, those homes are left out.
- **Conflict:** a home tied to a well record and also to a Municipal or Community record is left out (no dates, so the
  order is unknown).
- **Orphans:** homes within 100 ft of a well or spring record that ties to no home are left out. Neighbours of tied wells
  stay in as negatives.
- **Public (negative):** no well record.
- **Excluded home types** (scored, but not used to train or test), the same as Gaston and Mecklenburg: apartments,
  duplexes and triplexes, mobile-home parks, townhouses, condos, parcels with 3 or more homes, parcels not improved on
  the tax roll, homes built 2024 or later.
- **Cleaner subset:** homes built 2005 or later, read from the record coverage above before any model was run.

| | Records / homes |
|---|---|
| Individual or shared well records | 12,610 |
| tied to a home (622 of them through an old snapshot outline) | 8,579 |
| old outline spans several current parcels (homes left out) | 608 |
| placed on no home but with a point (orphans) | 867 |
| no point and no current home parcel (unusable) | 2,556 |
| Homes tied to a well record, before type exclusions | 10,986 |
| Labeled homes: well / public | 7,908 / 83,734 |
| Ambiguous (left out) / excluded home types | 1,867 / 57,665 |

Label noise runs both ways. Negatives include unrecorded wells (older ones above all, plus 2,556 records that could not be
placed). Some positives may since have joined a public system: 236 of the 7,908 well-record homes sit on a parcel listed
in Asheville Water's service-line inventory.

## 5. Results

Intervals: 95%, from 1,000 resamples of whole block groups. "Rule" = WellCheck's rule (outside every service area and
outside town limits). EPA = EPA's 2020 block estimate, "well" if the block's share is at least 0.5 (in Buncombe every
block's share is 0 or 1, so re-picking the cutoff changes nothing).

### (a) Transfer: the model trained on all of Mecklenburg's labeled homes, applied unchanged

Trained on 270,438 Mecklenburg homes (4,889 permitted wells); cutoff 0.1805 from an inner spatial split there.

| Method | Precision (lower bound) | Recall | F1 (95% interval) | AUC |
|---|---|---|---|---|
| **Mecklenburg model** | 0.21 | 0.90 | **0.34** (0.31 to 0.36) | **0.87** |
| EPA block estimate | 0.25 | 0.57 | 0.34 (0.31 to 0.37) | 0.70 |
| Outside every service area | 0.22 | 0.70 | 0.34 (0.31 to 0.36) | 0.74 |
| WellCheck rule | 0.23 | 0.69 | 0.35 (0.32 to 0.37) | 0.74 |

- Model minus EPA: F1 -0.023 to +0.010 (above zero in 23% of resamples), AUC +0.15 to +0.20 (100%).
- Model minus rule: F1 -0.023 to +0.002 (7%), AUC +0.12 to +0.16 (100%).
- **Same list size:** flagging as many homes as the rule (23,756), the model finds 76% of well-record homes (rule 69%);
  as many as EPA (18,491), 67% (EPA 57%).
- Countywide it flags 49,710 of 151,174 homes, including 27,344 of the 30,335 in the likely-well group.
- **The Gaston model** (presumed Gaston labels, Gaston cutoff 0.4151): F1 0.34, recall 79%, precision at least 0.22,
  AUC 0.80. At the rule's list size it finds 69%, the same as the rule.

### (b) Local: trained on Buncombe's records, 5 folds holding out whole block groups

| Method | Precision (lower bound) | Recall | F1 (95% interval) | AUC |
|---|---|---|---|---|
| **Model** | 0.55 | 0.48 | **0.51** (0.48 to 0.54) | **0.89** |
| EPA block estimate | 0.25 | 0.57 | 0.34 (0.31 to 0.37) | 0.70 |
| WellCheck rule | 0.23 | 0.69 | 0.35 (0.32 to 0.37) | 0.74 |

- Model minus EPA: F1 +0.15 to +0.18, AUC +0.16 to +0.23; minus rule: F1 +0.14 to +0.18, AUC +0.14 to +0.18 (every
  resample above zero).
- Fold by fold F1 0.48 to 0.53, AUC 0.88 to 0.90; cutoffs stable (0.26 to 0.32). With 2 km squares held out instead:
  F1 0.51, AUC 0.90.
- Same list size as the rule: 80% of well-record homes (rule 69%); as EPA: 71% (EPA 57%).
- What it leans on: hydrant distance (31.5% of gain), year built (18.8%), lot acres (10.8%), homes within 1,500 ft and
  500 ft (7.4% and 6.5%). Unincorporated carries 1.8%.

### Cleaner subset: homes built 2005 or later (20,848 homes, 4,306 well-record homes)

| Method | Precision (lower bound) | Recall | F1 (95% interval) | AUC |
|---|---|---|---|---|
| Model, local | 0.57 | 0.85 | **0.68** (0.65 to 0.71) | 0.91 |
| Mecklenburg model, transfer | 0.45 | 0.95 | 0.61 (0.57 to 0.66) | 0.89 |
| EPA block estimate | 0.56 | 0.59 | 0.58 (0.50 to 0.64) | 0.74 |
| WellCheck rule | 0.53 | 0.71 | 0.60 (0.54 to 0.66) | 0.77 |

- Local minus EPA: F1 +0.07 to +0.16; minus rule +0.04 to +0.12 (every resample above zero).
- Transfer minus EPA: F1 -0.005 to +0.085 (96% of resamples above zero); minus rule -0.030 to +0.056 (70%).
- Built 2009 or later: local F1 0.71, transfer 0.63, EPA 0.59, rule 0.62.

### Where it matters most (local; transfer in brackets)

- **Inside an EPA service area** (66,731 homes, 2,352 well-record homes): finds 31% at precision at least 0.43 (F1 0.36,
  AUC 0.91) [transfer: finds 74% at precision at least 0.14, F1 0.24]. EPA finds 3%; both rules find none.
- **Outside every service area** (24,911 homes, 5,556): F1 0.57 [0.39]; EPA 0.38; rule 0.37.
- **Split blocks** (15,659 homes, 2,453): F1 0.50 [0.33]; EPA 0.32; rule 0.33.
- **Inside town limits** (35,321 homes, 289): few recorded wells; F1 0.02 [0.13], EPA 0.12, rule 0.
- **Manufactured homes** (9,811 homes, 1,128): F1 0.37 [0.27]; EPA 0.26; rule 0.27.
- **Built before 2005** (68,635 homes, 3,367): the local model finds only 2% (F1 0.04) though it still ranks them
  (AUC 0.83); transfer finds 85% (F1 0.21); EPA 0.22; rule 0.22.

### Features not built identically (F1 / AUC of the model; baselines unchanged)

| Feature set | Transfer | Local |
|---|---|---|
| All 16 | 0.34 / 0.87 | 0.51 / 0.89 |
| Without hydrant distance | 0.33 / 0.86 | 0.50 / 0.89 |
| Without home type | 0.33 / 0.87 | 0.51 / 0.89 |
| Without both | 0.33 / 0.86 | 0.50 / 0.89 |

Dropping them barely matters: hydrant distance is the local model's top feature, but other features carry the same
information.

### Label-rule sensitivity (F1 for model / EPA / rule in transfer; model F1 in local)

| Label version | Homes / wells | Transfer | Local |
|---|---|---|---|
| Main rule | 91,642 / 7,908 | 0.34 / 0.34 / 0.35 | 0.51 |
| Springs and blank types count as wells | 91,774 / 8,040 | 0.34 / 0.35 / 0.35 | 0.50 |
| Municipal/Community-only homes count as public | 91,904 / 7,908 | 0.34 / 0.34 / 0.345 | 0.51 |
| Homes near an orphan well record count as wells | 92,073 / 8,339 | 0.35 / 0.35 / 0.36 | 0.50 |
| Parcel numbers only (no geocoded points) | 92,017 / 7,868 | 0.33 / 0.34 / 0.34 | 0.51 |
| No old-snapshot outlines for retired parcel numbers | 92,549 / 7,353 | 0.31 / 0.32 / 0.32 | 0.47 |
| All home types, including apartments and townhouses | 146,965 / 10,645 | 0.30 / 0.33 / 0.33 | 0.45 |
| Well homes in Asheville Water's service-line inventory left out | 91,406 / 7,672 | 0.34 / 0.35 / 0.35 | 0.52 |

The picture holds in every version: transfer ties EPA and the rule on F1, local is well ahead. Recovering retired parcel
numbers from old snapshots raises every method's F1 (fewer unrecorded-looking wells among the negatives).

### Post-hoc checks (decided after seeing the results above; `posthoc_buncombe.py`)

The local model's picks almost never include homes built before 2005, and year built is its second feature, so it may
be learning where records exist. Two checks, same protocol:

- **Without year built** (15 features): F1 0.42, recall 56%, precision at least 0.33, AUC 0.87, still ahead of EPA
  (0.34) and the rule (0.35). It now finds 35% of the pre-2005 well-record homes (F1 0.21; EPA 0.22, rule 0.22) and
  72% of those built 2005 or later. At the rule's list size it finds 78% (rule 69%).
- **Trained and tested only on homes built 2005 or later:** F1 0.68 (0.65 to 0.71), recall 82%, precision at least
  0.58, AUC 0.91; ahead of EPA by +0.06 to +0.15 and of the rule by +0.04 to +0.12 F1 in every resample. Inside
  service areas it finds 53% of these wells (precision at least 0.45); EPA finds 2%.

So a real edge remains once the record-keeping pattern is removed, but it is smaller than the headline 0.51 suggests for
the whole county, and a list for outreach to older homes should not come from the local model as trained here.

## 6. How many local records are needed? (`learning_curve_buncombe.py`)

Same logic as Mecklenburg's: the same 5 outer folds; inside each fold's training side whole block groups are added in
random order until they hold at least N well-record homes; 5 draws per N. One change: at least 3 block groups are always
taken, because the inner cutoff split needs 3 and many Buncombe block groups hold over 50 records each. So the smallest
target (50) actually used about 138 records. Baselines on the same held-out homes need no Buncombe labels: EPA F1 0.34 /
AUC 0.70, rule 0.35 / 0.74, Mecklenburg model 0.34 / 0.87.

| Target N | Records used (mean) | Homes used (mean) | F1 mean (range over draws) | AUC mean (range) |
|---|---|---|---|---|
| 50 | 137.9 | 2,046.6 | 0.33 (0.26 to 0.36) | 0.83 (0.82 to 0.85) |
| 100 | 183.0 | 2,461.4 | 0.34 (0.26 to 0.38) | 0.84 (0.82 to 0.85) |
| 300 | 360.0 | 4,839.3 | 0.42 (0.40 to 0.43) | 0.86 (0.84 to 0.86) |
| all | 6,326.4 | 73,313.6 | 0.51 | 0.89 |

- With about 138 to 183 records, the local model already ranks better than EPA and the rule in every draw, but not on
  F1, and not as well as the Mecklenburg model.
- From about 360 records its F1 beats EPA, the rule and the Mecklenburg model in every draw. Its AUC passes the
  Mecklenburg model's only with the full set.
- These local models carry the record-keeping caveat above.

## 7. Where EPA's block estimate misses recorded wells (`epa_gap_buncombe.py`)

Counts from `epa_gap_buncombe.json`. EPA's 2020 block estimate adds up to 20,416 well households in the county (of
129,141 housing units); 564 of its 4,841 blocks get any wells.

- **43%** of the 7,908 labeled well-record homes (3,369) sit in blocks where EPA assigns **no** wells. Counting every
  address tied to a well record, including apartments and townhouses: 49% (5,435 of 10,986).
- Built 2005 or later: 41% (1,759 of 4,306); built 2009 or later: 42% (1,276 of 3,064).
- Inside an EPA service area: 97% (2,271 of 2,352). Outside: 20% (1,098 of 5,556).
- Of the 1,035 blocks with at least one well-record home, EPA assigns zero wells to 636.
- These are recorded wells only, so they are a floor; and some recorded wells may since have joined a public system
  (236 sit on a parcel in Asheville Water's service-line inventory).

## Caveats

1. **Labels are records, not wells.** A "public" home only lacks a record. The share of likely-well homes with a record
   (at most about two in three even for the newest homes, near one in eight for older ones) shows how noisy the negative
   side is, so every precision here is a floor, likely a low one.
2. **The source is undocumented.** No description, no dates, no statement of what the list holds or why. "Municipal" and
   "Community Well" types are unexplained. The Helene link is an inference from timing.
3. **The record series is far more complete from about 2005.** Results on older homes mostly measure where records exist.
   The local model learned this (it almost never flags pre-2005 homes); a list built from it would miss older wells,
   which matter most for outreach. The transfer model does not have this blind spot.
4. **2,556 well records could not be placed** (no point, no current parcel, no snapshot outline), and 608 more fall on old
   parcels that now hold several homes. Their homes stay among the negatives or are left out.
5. **Hydrants are a 2004-era snapshot** with very uneven coverage by town; models without them score nearly the same.
6. **Home type and year built come from appraisal tables**, not an address layer: the single/double-wide split is
   approximate, and year built is missing for most apartments (excluded from labels anyway).
7. **Few labeled homes inside town limits have a record** (289), so in-town numbers are rough.
8. **Not Gaston.** This tests the method in a third, mountain county. It does not measure accuracy in Gaston.

## Reproduce

```
bash public/model/run_all.sh /Users/rohank/wellcheck/data ~/Downloads                      # Gaston (Gaston-model transfer)
bash public/model/mecklenburg/run_meck.sh /Users/rohank/wellcheck/data ~/Downloads/tl_2024_37_tabblock20.zip
bash public/model/buncombe/run_buncombe.sh /Users/rohank/wellcheck/data ~/Downloads/tl_2024_37_tabblock20.zip
```

`run_buncombe.sh` downloads what is missing (`fetch_buncombe.sh`, `fetch_retired_pins.py`; one request at a time per
server), builds the home table, labels and features, runs transfer and local tests with bootstraps
(`evaluate_buncombe.py`), the post-hoc checks (`posthoc_buncombe.py`), the learning curve and the EPA gap, then
`tests/test_buncombe.py` (label rules and ties on a small synthetic map, retired-parcel outlines, home-type mapping,
exclusions, small-count suppression, and a check that the three JSON files hold aggregates only).

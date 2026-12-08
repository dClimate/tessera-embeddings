# Scoring TESSERA on a published benchmark

**Status:** proposed 2026-12-04, revised 2026-12-08. Nothing here is built yet.

**Decision asked of the reviewer:** whether to score our published TESSERA v1.1 embeddings, side
by side with Google's AlphaEarth embeddings and the Allen Institute for AI's OlmoEarth embeddings,
on the AlphaEarth evaluation labels, following the
scoring method published with the Clay v1.5 paper (Clay is another open embedding model, from the
Clay Foundation). The work reads public data only. We intend the
whole read to cost under $100.

## Background

TESSERA turns a year of satellite images of a place into an **embedding**: a list of 128 numbers
for every 10 m × 10 m square of land (a **pixel**), for each year from 2017. Places that look and
change alike through the year get similar numbers. People use embeddings to make maps, for example
of crop types, by showing a simple classifier a few examples and letting it label the rest.

The TESSERA model was developed by a team centered on the University of Cambridge; we at dClimate
have collaborated with them to produce an open source model inference pipeline capable of
efficient operations at any scale.

We publish these embeddings for the whole world in a **store**: a large collection of files in a
cloud bucket that anyone can read without an account. The store is kept with Icechunk, a format
that keeps every past state of the data as a saved **version**, so a reader can go back to exactly
what was there on a given day, unless that version has since been deleted (see
[step 5](#5-record-where-every-number-came-from)). The store follows the standard UTM map
projection: it divides the world into 60 north–south strips, each 6° of longitude wide (the UTM
zones), and splits each strip into a northern and a southern half, each with its own flat map grid
in metres: 120 **groups** in all. It is built in **processing shards**: squares of 2048 × 2048 pixels, about
20 km a side. The store proposed for scoring holds TESSERA v1.1. A newer model, TESSERA v2, is
being run worldwide; its store is not yet complete.

## The problem

We have one way of judging our embeddings, described in
[`docs/evaluation.md`](../../docs/evaluation.md). It answers a narrow question: is a new version
of our pipeline no worse than the one we already trust? It runs both over six farming areas,
100–700 km across, and compares them on labelled fields. Its scores mean something only next to
each other, because the areas and the scoring are our own choices. They cannot be set beside a
number in anyone else's paper.

Others do publish numbers about TESSERA. The Clay v1.5 paper (December 2026,
[repository](https://github.com/Clay-foundation/clay-v1.5-paper)) compares Clay, TESSERA,
AlphaEarth and other models on a published set of labels from Google's AlphaEarth team. We have no
numbers of our own to set beside theirs, and no record that would let anyone say which version of
our store a published number was read from.

## What we want

1. **Our embeddings read at every label in the benchmark**, with a mark on each label saying
   whether our store holds an embedding there.
2. **Scores for TESSERA, AlphaEarth and OlmoEarth on all 15 tasks**, each with a 95% range
   showing how much it depends on which test places happened to be sampled, and a range on the
   difference between TESSERA's score and each other model's, all computed the same way for every
   model.
3. **Anyone can repeat the scores** from public data and public code, and get the same numbers
   when running the recorded software versions. Our readings repeat exactly from a named version of
   the store. AlphaEarth's and OlmoEarth's files keep no past versions, so all three reading
   tables are published, named by store version; the scores can then be repeated from them even if
   those files change.
4. **Each score also given without the labels read from less certain pixels**: those filled by
   the October 2026 updates, which accepted pixels with a single clear view (see step 1), and those
   with no radar views.

## What this does not do

1. It produces no new embeddings. Only data already published is read.
2. It does not score benchmarks made of image snippets (see
   [Alternatives considered](#alternatives-considered)).
3. It does not test the TESSERA model run in other ways, only the yearly embeddings we publish.
4. It does not change our six-area test.

## The benchmark: the AlphaEarth evaluation labels

Google's AlphaEarth team published 15 sets of labels for judging embeddings
([Zenodo record 16585402](https://zenodo.org/records/16585402), version 1.0.0). Each label is a
point on the map with a date range and an answer: a crop type, a land-cover class, or a measured
quantity such as the water a patch of land loses to the air in a month. Every label is already
marked as either **training** (shown to the classifier) or **test** (used only to score it). Using
this fixed split is what makes scores from different groups comparable.

| task | what is predicted | training labels | test labels | label years |
|---|---|---|---|---|
| Africa crop mask | cropland or not | 400 | 2,156 | 2019–2020 |
| ASTER emissivity | heat emitted by the ground (a number) | 2,000 | 15,636 | 2017 |
| Canada crops, coarse | crop type | 2,831 | 13,248 | 2017–2022 |
| Canada crops, fine | crop type | 5,565 | 9,001 | 2017–2022 |
| Oil palm (Descals) | oil palm plantations | 600 | 16,877 | 2019–2021 |
| Ethiopia crops | crop type on small farms | 574 | 1,956 | 2020–2021 |
| GLanCE | land cover, worldwide | 3,300 | 31,585 | 2017–2020 |
| LCMAP land cover | land cover, United States | 1,800 | 24,710 | 2017–2021 |
| LCMAP land use | land use, United States | 1,800 | 24,713 | 2017–2021 |
| LCMAP cover change | change in land cover between two years | 600 | 1,720 | 2017–2021, two years each |
| LCMAP use change | change in land use between two years | 300 | 691 | 2017–2021, two years each |
| LUCAS land cover | land cover, Europe | 12,000 | 191,569 | 2018–2019 |
| LUCAS land use | land use, Europe | 4,500 | 222,358 | 2018–2019 |
| OpenET | monthly water loss from land (a number) | 3,000 | 32,683 | 2017–2023 |
| US tree genera | tree type, United States | 11,700 | 33,682 | 2017–2023 |
| **all 15** | | **50,970** | **622,585** | |

The years listed are the ones read for each label (see step 1). The two change tasks need an embedding
for the year before and the year after, so the whole set needs 676,866 readings.

## How it works

Our store, AlphaEarth's published embeddings and OlmoEarth's published embeddings are each read
once at every label, and each set of readings is kept in a table. The scores are computed from those tables by a short script of our own
that follows Clay's published method, and written to a results file that records exactly what
produced them. The exact formats are in
[Details for whoever builds it](#appendix-details-for-whoever-builds-it).

### 1. Read our embeddings at every label

**How a label becomes a pixel.** Each label is read from the group for its strip and hemisphere:
the strip its longitude falls in, never a neighbouring strip that overlaps it, as
[`docs/global-store.md`](../../docs/global-store.md) requires, and the half its latitude falls
in. Its latitude and longitude are converted to that group's grid, and the pixel containing the
point is read. The year read is the calendar year of the midpoint of the label's date range, the
rule Clay's published list of label years uses. (Our six-area test uses each label's starting year
instead, which is why it gives LUCAS as 2017–2018.) LUCAS points are the survey's planned spots,
not where the surveyor stood, so a few fall in the neighbouring field; this affects every model
alike.

**How the store is read.** With the short, standard code that
[`docs/global-store.md`](../../docs/global-store.md#reading-it) shows any user: open the store
anonymously with the Icechunk library, read the pixels with xarray (a widely used Python library
for gridded data), and multiply the stored numbers by their stored scale. The one difference from
the docs is that the store is opened at a named version rather than the latest. No special library
and no private code. This also tests the code every user runs. The recipe fits the v1.1
layout; v2 stores are laid out as 60 whole strips, so their reading code will differ slightly.

**How much of the benchmark our store covers.** Our store holds every year and group the labels
need, checked on 2026-12-04 against the list of completed years each group keeps. The reading code
checks this again at the store version being scored, from each group's list of completed years, and stops if any is missing, so a year that was
never filled cannot be mistaken for labels without embeddings. Within filled years, some pixels
still lack an embedding. The first v1.1 release embedded a pixel only if the year had at least 15
clear views of it from Sentinel-2, the European optical satellites, so cloudy places have gaps, and
so does 2017: only one of the two Sentinel-2 satellites was imaging for part of that year, and the
processed Sentinel-2 archive our pipeline reads begins partway through it. A rough estimate made on
2026-12-04 from the store's own records, not by reading pixels:

| task or year | labels with an embedding (estimate) |
|---|---|
| most tasks | 97–100% |
| Oil palm, ASTER emissivity | 92% |
| GLanCE | 90% (78% in 2017) |
| Canada crops, 2017 | 73% |

Clay's notes from an earlier run report fewer gaps, 1–6% of labels, most likely because that run
filled a missing year from the nearest year that had one. Reading every label replaces these estimates with exact counts. The
gaps fall on cloudy places and years with few satellite views, which are also hard to label, so every score says how
many labels were left out.

**Not every pixel had radar.** About a quarter of land has no views from Sentinel-1, the European
radar satellites, in 2022–2024 ([`docs/global-store.md`](../../docs/global-store.md)); those pixels
were embedded from optical views alone. The table of readings (see "What is kept" below) keeps each pixel's radar view counts, so those
labels can be scored apart.

**One place follows a looser rule.** In October 2026 three updates embedded any pixel with at
least one clear view. Two of them, which refilled gaps in Latin America and added small islands,
cover only 2024–2025, after the label years. The third, on 23 October, refilled the 679 processing shards
touching Kenya for 2020, which falls within the label years. The store records each update against
the groups and years it changed, and the table of readings keeps each pixel's number of views, so labels read
from those pixels can be picked out.

**What is kept.** One table, one row per reading: the embedding, whether one exists, and how many
optical and radar views the pixel had that year. It holds no labels, only each label's task and row
number and a fingerprint of its location, so anyone can check each reading is matched to the right
label. One label set, the US tree genera, comes from iNaturalist observations and
may not be used commercially (CC BY-NC 4.0); a table that copied those labels would carry that
restriction. All three reading tables, ours, AlphaEarth's and OlmoEarth's, are published beside the store,
named by store version. AlphaEarth's carries the credit its CC BY 4.0 licence asks for (anyone may
reuse it if AlphaEarth is credited). OlmoEarth's carries what its licence asks for (see step 3).
Together they come to under a gigabyte.

### 2. Read AlphaEarth's embeddings at the same labels

AlphaEarth's yearly embeddings are published on Source Cooperative
([`tge-labs/aef`](https://source.coop/tge-labs/aef)) as image files, one set per year and UTM
group, with 64 numbers per 10 m pixel. AlphaEarth's grid is not ours, so each label is read at the
AlphaEarth pixel that contains its point, from the file for the label's own strip and half, into a
second table of the same shape.

Source Cooperative, a public data-hosting service, keeps them in the same cloud region as our
store. Reads that fail are retried.

**A check that the readings sit in the right place.** A mistake in our reading code, such as
reading a file upside down, would go unnoticed in the scores, so a few dozen readings are checked
for position: each 10 m reading is compared with the same Source Cooperative file's own
low-resolution version of the same
spot, and a few points on coastlines are read to confirm land and water fall on the right side.
Our store's and OlmoEarth's readings are checked against coastlines the same way.

The files need care in reading: they are stored upside down, and their values are stored as whole numbers that must be converted back. The
appendix gives the details.

### 3. Read OlmoEarth's embeddings at the same labels

The Allen Institute for AI (Ai2) publishes yearly OlmoEarth v1.3 embeddings on Source Cooperative
([`olmoearth/olmoearth-v1-3-embeddings`](https://source.coop/olmoearth/olmoearth-v1-3-embeddings)):
128 numbers per 10 m pixel, for every year from 2017 to 2025, worldwide. The store is laid out much
like ours: one group per UTM strip, processing shards of 2048 × 2048 pixels, and values stored as
whole numbers decoded the same way as AlphaEarth's. It sits in the same cloud region as our store.
Its grid is not ours, so each label is read at the OlmoEarth pixel that contains its point, into a
third table of the same shape. All 128 numbers are read. Reads that fail are retried.

OlmoEarth's licence lets anyone use and share the embeddings, on three conditions that also apply
to its published reading table: Ai2 is credited, the licence is linked, and its two restrictions
are kept (no military use, and no use to extract oil, gas or minerals).

### 4. Score all three

The scoring is a short script of our own. It uses Clay's published building blocks (one 88-line
file, Apache-2.0, copied unchanged at a fixed version of Clay's repository) and follows the
choices made in Clay's main scoring script. That script cannot be run as it is, because it reads
Clay's own unpublished cached embeddings. For each task and model the script:

- **uses the same labels for every model**: each trains on the training labels all three can
  read, with the same randomly chosen training labels, and is tested on the test labels all three
  can read;
- **trains a simple classifier** on the embeddings: logistic regression (a standard method for
  sorting into classes) for classes, ridge regression (a standard method for predicting a number,
  which tunes itself on the training labels) for numbers, after rescaling each of the embedding's numbers to average 0 and spread 1;
- **trains at two sizes**: 10 training labels per class, and the largest size Clay allows for that
  task, a cap per class (for example 75 for Canada crops, coarse) high enough to take the whole
  training set for most tasks. For the two number-valued tasks, "per class" means per range of values, as
  marked in the label files. Each size is drawn five times with different random picks, and the
  results are averaged; where the cap covers every training label, the five picks are the same.
  Each score reports how many training labels were actually used beside the number intended;
- **reads change as a difference**: for the two change tasks, the embedding for the year after
  minus the embedding for the year before;
- **scores on the test set**: balanced accuracy for classes (the average, over classes, of the
  share predicted correctly) and R² for numbers (the share of the spread in the true values that
  the predictions explain: 1 is perfect, 0 is no better than guessing the average, and it can fall
  below 0);
- **gives each score a 95% range**: it re-picks test labels at random 1,000 times, from a fixed
  starting point so the result repeats, and rescores. It re-picks 100 km × 100 km squares of labels
  rather than single labels, because neighbouring labels tend to be right or wrong together and
  would otherwise count as more evidence than they are.

**Comparing the models.** Because all three use the same labels, none is scored on easier ground
than another. Each model's share of the published
test set that it can read is reported beside its score, with the number of labels the score
actually uses, so gaps are not hidden. The
difference between TESSERA's score and each other model's gets its own range, made, as Clay's
script does, by using the same re-picked squares of labels for every model.

### 5. Record where every number came from

Each results file records:

- the version of our code, with fingerprints of our scoring script and of the copied Clay file;
- the scoring choices: the training sizes, the random seeds, the number of re-picks of test labels
  and the size of the squares they are drawn in, and the settings of each classifier (see the appendix);
- the versions of the software used;
- the label set's version and a fingerprint of its files;
- the store and the version read;
- a fingerprint (SHA-256) of each of the three reading tables the scores were computed from;
- each AlphaEarth and OlmoEarth file read, with its ETag (the fingerprint the storage service
  gives each file), since neither source keeps past versions.

Old store versions can be deleted during routine maintenance. This proposal commits us to give
each version that gets scored a permanent name (for example `benchmark-v1.1-2026-12`) before reading starts, so every read
opens the same version, and never to delete a named version. The store as it stood before the Kenya update has been kept the same way so
far (`update-infill-kenya-2020-base`), though that tag is not yet protected. If nothing has changed since the last update, the new name points
at the same store version the last update ended on. A kept version holds the data later updates
replace: about 365 GB for an update the size of Kenya's. These names are listed as permanent in
[`docs/updates.md`](../../docs/updates.md), the steps maintainers follow. This matters because the v1.1 store has already changed since its
first release, with the three October updates. Naming a version needs write access to the store,
which only its maintainers hold; everything else in this proposal reads anonymously.

## How these numbers relate to Clay's

Clay's paper reports TESSERA v1.1 on these labels, read most likely from the copy of our store on
Source Cooperative, through geotessera. Our numbers will
differ from Clay's, for four reasons:

- Clay tested on at most 50 labels per class (500 for the number-valued tasks), a small share of
  the published test sets; we use the published test sets, less the labels any of the three models cannot
  read.
- Clay kept only the labels every model in its comparison could read; we compare three models.
- Clay's records disagree on which year it read for each label
  ([Appendix](#appendix-where-clays-tessera-figures-came-from)); we read the middle of each label's
  date range.
- Clay's Table 2 read AlphaEarth at 320 m; its results file (`RESULTS.md`) also compares averages over 1.28 km.
  Clay read AlphaEarth's 10 m pixels only for part of the labels (8,868 readings, complete on 4
  tasks and only at 10 labels per class), because its reads failed. We read 10 m pixels
  throughout.

Clay's scores at the largest training size were also often trained on fewer labels than intended,
because labels without a year (see the [Appendix](#appendix-where-clays-tessera-figures-came-from))
or without an embedding from every model were dropped: LUCAS land cover, for example, trained on
1,861 labels rather than 12,000.

Some of the TESSERA figures in Clay's paper were not computed by Clay at all but copied from other
papers, which used other methods. We do not try to reproduce Clay's figures. If Clay's authors
share the list of labels they scored, a label-for-label check becomes possible.

## Where this fits, and its limits

Our six-area test decides, before a worldwide run, whether a new version of the pipeline is fit to
run. It produces embeddings for 1,099 processing shards: every one in six areas chosen because they hold many
labels. This benchmark instead describes a finished product to others. Its labels are scattered
over about 79,000 processing shards, so it is scored only on stores already produced: v1.1 now, and v2 once its
worldwide store is complete.

**The benchmark may favour AlphaEarth.** These are the labels AlphaEarth's own team chose to
evaluate AlphaEarth, and the data AlphaEarth was trained on is not published, so it may include
these places. A TESSERA score below AlphaEarth's on these labels is not a like-for-like verdict.

**OlmoEarth's team has also used these labels.** The first OlmoEarth paper reports results on 8 of
these tasks. Whether its team chose among its candidate models using them is not known; if it did,
OlmoEarth's scores carry the same caveat as v2's below.

**This benchmark cannot fairly judge v2 on its own.** Clay's results file records that the team
behind TESSERA v2 chose among its candidate models using these labels. Whether v1.1 was chosen the
same way is not known. A v2 score is still worth publishing, since others will compare against it,
but it needs beside it a benchmark that was never used to choose v2.

## Alternatives considered

| alternative | why not, or not yet |
|---|---|
| Inventing our own scoring method | Others would have to check a new method. Clay's is short, openly licensed, and already used on these labels by an independent group. |
| The AlphaEarth paper's or the TESSERA v2 paper's own scoring | Each would line our numbers up with that one paper. The cost of choosing Clay's: our numbers do not sit directly beside those papers' figures. |
| Clay's smaller test sets | The published test sets, less the labels any of the three models cannot read, give steadier scores that line up with anyone using the published split. |
| Counting a label with no embedding as a wrong answer | A stricter comparison that rewards coverage. Reporting coverage separately shows the same thing without mixing it into accuracy. |
| Reading with `geotessera`, the library Clay used | By default it reads a copy of the store that keeps no past versions ([`store.py`](https://github.com/ucam-eo/geotessera/blob/db254871a12dff3d02478c439fa4ac0b033e90cd/geotessera/store.py)), so a score could not be tied to a version. The plain reading code in our own docs is what users run. |
| Reading the second copy of our store on Source Cooperative, in a simpler format | It keeps no past versions, so a score could not be tied to a version. |
| Reading AlphaEarth at 320 m, as Clay's Table 2 did, or as 1.28 km averages | Far cheaper, but it compares a 10 m reading with a coarser one; Clay's own results score AlphaEarth higher at 10 m (0.795 at 10 m against 0.621 for the 1.28 km average, on LCMAP land use). |
| Reading AlphaEarth through Google Earth Engine | Rejected: it charges for use, is awkward to script, and is not how files are read anywhere else in this work. |
| Benchmarks of image snippets (such as the SatML leaderboard and GEO-Bench, two public collections of image-based tasks), run through our model | Not possible: our model needs a year of images of each pixel, and a snippet holds one date. |
| The same benchmarks, read from our store over each snippet's area | Possible for snippets with a location and a date from 2017 on, though one date is then compared with a year's summary. A later step, if this benchmark leaves a gap. |
| Producing embeddings early to score v2 before its worldwide run | The labels are spread over about 79,000 processing shards. Only finished stores are scored. |
| A TorchGeo reader for our store | TorchGeo, a widely used library for machine learning on maps, has included a TESSERA dataset since version 0.9 (released 14 February 2026), but it reads Cambridge's downloadable image files, not our store. A reader for our store would be more code to maintain and would not help this comparison. |

## Risks

| risk | what we do about it |
|---|---|
| Our coverage differs from the estimate | Reading every label counts it exactly, per task and year. |
| Labels with no embedding are the hard ones, which flatters the score | Every score states how many labels were left out; the models are compared only on labels all three read. |
| Some labels were read from pixels filled by the October 2026 updates, or without radar | Each reading keeps its pixel's view counts, so those labels can be scored apart. |
| The benchmark favours AlphaEarth | Every published comparison says so. |
| The benchmark is used to judge v2 alone | A v2 score is published only beside a benchmark never used to choose v2 (open question 2). |
| Reads from Source Cooperative fail | Every failed read is retried, and readings are saved as they come in. |
| AlphaEarth's files are read upside down or wrongly decoded | A few dozen readings are checked for position against the files' low-resolution versions and against coastlines. |
| OlmoEarth's licence restrictions are lost when its table is shared | The table is published with Ai2's credit, a link to the licence and its two restrictions. |
| AlphaEarth's or OlmoEarth's files change or disappear | Each file read is recorded with its fingerprint, so a change shows, and the published reading tables keep the values read. |
| The store changes while labels are being read | The version is named before reading starts, and every read opens that name, so later writes are not read. |
| The scored store version is deleted in maintenance | It carries a permanent name, and named versions are never deleted. |
| Kept versions hold data that later updates replace, so storage grows | About 365 GB for an update the size of Kenya's; reviewed if a much larger update follows. |
| Clay's repository moves or changes | We keep our own copy of the scoring building blocks, with their version and fingerprint. |
| The label files change, or rows are numbered differently | The label set's version and file fingerprint are recorded, and the location fingerprints confirm every match. |
| Reading stops part-way | Readings are saved chunk by chunk, so a rerun continues where it stopped. |
| Labels that may not be used commercially are redistributed | The reading tables hold no labels or locations. |
| A TESSERA score compares badly | Scores are published whatever they show, with the method and coverage beside them. |

## Open questions for the reviewer

1. **Where the code lives.** The reading and scoring code would be short and read only public data.
   Putting it in this public repository lets anyone rerun it; our six-area scoring code lives in a
   private repository today. Should this code be public?
2. **Which benchmark to set beside a v2 score.** It must be one the TESSERA v2 team did not use to
   choose models. Our six-area test does not count against a benchmark: it is a pass/fail check
   that our pipeline changes have not made the embeddings worse, and it does not pick between
   versions. Four of these 15 tasks (Ethiopia crops, Canada crops coarse, and the two LUCAS tasks)
   also appear in that check. Cambridge's
   [`ucam-eo/tessera-eval`](https://github.com/ucam-eo/tessera-eval) repository may show what
   their own evaluation used; it has not been read yet.
3. **What to ask Clay's authors**, and when: the list of labels they scored, how each label's year
   was set, and the sources of the TESSERA figures they copied.

## Appendix: details for whoever builds it

**The reading table**, one row per reading:

| column | meaning |
|---|---|
| `task`, `row` | which label: the task name and the label's row number in that task's file, counting from 0 |
| `year` | the year read |
| `location_check` | the SHA-256 of the UTF-8 text `"{lon:.5f},{lat:.5f}"`, rounded as Python formats it. It catches rows renumbered or reordered between copies of the same label release, except among rows at the same place |
| `embedded` | whether the store holds an embedding there |
| `s2_obs_count`, `s1_asc_obs_count`, `s1_desc_obs_count` | the year's Sentinel-2 views, and Sentinel-1 views from ascending and descending passes |
| 128 numbers (64 for AlphaEarth) | the embedding, empty where there is none |

**Reading our store.** Check each group's `years_complete` at the store version being scored before reading a
year. The Kenya update is recorded in the store itself: the groups' `updates[year]` attributes and
the registry's `update_name` column ([`docs/global-store.md`](../../docs/global-store.md)).

**Reading AlphaEarth's files.**

- Each of the 64 numbers is a separate layer, compressed in squares of 1,024 × 1,024 pixels, so one
  pixel needs one square from each layer. The layout was measured on one file on 2026-12-04.
- The files are stored bottom row first; read them through the companion `.vrt` files (small text
  files that describe how to turn them the right way up).
- Stored values are whole numbers from −127 to 127, decoded as the sign of the value times
  (value ÷ 127.5)². A stored −128 means no embedding.
- Google also publishes the same files in `gs://alphaearth_foundations/satellite_embedding/v1/annual/`
  (`https://storage.googleapis.com/alphaearth_foundations/satellite_embedding/v1/annual/` over
  plain HTTPS), with a file list in `manifest.txt` and an index of what each file covers in
  `aef_index.csv` (also `.parquet` and `.gpkg`). Its file names match the Source Cooperative copy's.
- The Source Cooperative files are in `s3://us-west-2.opendata.source.coop/tge-labs/aef/`, readable
  without an account. Record each file's ETag.

**Reading OlmoEarth's store.**

- It is a Zarr v3 store at `s3://olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr`, read
  through Source Cooperative's endpoint `https://data.source.coop` without an account (the README
  reads it with `obstore` and `zarr`). Groups are `utm01`–`utm60`, each holding one `embeddings`
  array of shape (year, 128, y, x), int8, with years 2017–2025 in the `time` array.
- Every group, southern ones included, uses the northern UTM projection (`EPSG:326NN`), so southern
  points have negative northings. The pixel comes from the group's `proj:code` and
  `spatial:transform` attributes.
- Values decode as for AlphaEarth: the sign of the value times (value ÷ 127.5)², with −128 meaning
  no embedding.
- With zarr 3.3 or later, set `array.sharding_coalesce_max_gap_bytes` to 0 so small reads do not
  fetch the gaps between them.

**Scoring.** Clay's building blocks are
[`evalkit.py`](https://github.com/Clay-foundation/clay-v1.5-paper/blob/4afabc749d94d91ac7f42efede5939e2c303c7b3/experiments/suite/common/evalkit.py);
the choices followed are those of
[`run_e1_e5_complete.py`](https://github.com/Clay-foundation/clay-v1.5-paper/blob/4afabc749d94d91ac7f42efede5939e2c303c7b3/experiments/suite/E5_sota_comparators/code/run_e1_e5_complete.py)
(its `NMAX` caps per task, training seeds 0–4, 1,000 re-picks from seed 1729). The label set's
MD5 checksum is `dabf937b8b404ce399afc19fb041dcc4`. The copied file does not hold everything the
main script uses: balanced accuracy and the single set of 1,000 re-picks shared by every model are
defined in the main script itself. Ridge regression tries 13 strengths from 0.001 to 1,000 and keeps
the best by cross-validation on the training labels; logistic regression is fixed (`C=1`).

**Sizing the reads.** One pixel of our store fetches about 9 MB, because the smallest piece that can
be fetched is a stored chunk of 256 × 256 pixels
([`docs/global-store.md`](../../docs/global-store.md#what-a-read-costs)); the three view counts add
about 5%. Labels in the same chunk share a fetch, so the whole read is at most about 6 TB. The store
is in AWS us-west-2. Reading 6 TB in a few hours needs many reads at once and about 5 gigabits a
second of network. One AlphaEarth pixel fetches perhaps 30–60 MB (one compressed square from each
of 64 layers); labels within about 10 km of each other share the fetches. OlmoEarth's chunks are 256 × 256 pixels of 64 numbers,
so one pixel's 128 numbers fetch about 8 MB, and its whole read is about the size of ours. All three
sources are in us-west-2, so there is no transfer charge and the cost is mostly machine time.

## Appendix: where Clay's TESSERA figures came from

From Table 2 of the Clay v1.5 paper and its caption:

- TESSERA appears in Table 2 only where it is the best model other than Clay: LCMAP use change,
  LUCAS land cover and Ethiopia crops. Clay's paper reports its full TESSERA results in its
  repository (`experiments/suite/E5_sota_comparators/RESULTS.md`).
- Figures trained on 10 labels per class were most likely computed by Clay, from our published
  v1.1 store.
- Figures trained on the whole training set, where marked in the table, most likely come from other
  papers: for the 8 tasks the OlmoEarth paper (on another embedding model, from the Allen Institute
  for AI) also covers, from that paper's ridge regression on published embeddings; for the rest,
  from the AlphaEarth paper's Figure 1A or the TESSERA v2 paper's Table 2. The TESSERA v2 paper's
  Table 2 reports only OpenET, so the 0.41 for TESSERA on LUCAS land cover most likely comes from
  the OlmoEarth paper; this has not been checked against that paper.
- Clay's records disagree on how each label's year was set. Its published list gives every label
  the middle of its date range; its results file says the published scores instead used the years
  Clay had downloaded for each location, which left 34,413 of 68,730 labels without a year.
- On OpenET, Clay's readings of the yearly v1.1 store give a negative R². The TESSERA v2 paper
  reports 0.51 for its v2 model with a yearly window and 0.69 with a monthly window, scored
  differently (negative R² counted as 0). A monthly quantity may need monthly embeddings, but these
  figures do not show how much of v1.1's result is the yearly window and how much the model.

## Sources

- The Clay v1.5 paper and its repository at version
  [`4afabc74`](https://github.com/Clay-foundation/clay-v1.5-paper/tree/4afabc749d94d91ac7f42efede5939e2c303c7b3)
  (code Apache-2.0): `experiments/suite/common/evalkit.py`,
  `experiments/suite/E5_sota_comparators/RESULTS.md` and its scoring scripts,
  `experiments/results/e1_e5_label_years.csv` and `openet_published_reference.json`. Figures from the
  AlphaEarth, OlmoEarth and TESSERA v2 papers are taken from Clay's repository, not read in those
  papers.
- The AlphaEarth evaluation labels, [Zenodo record 16585402](https://zenodo.org/records/16585402),
  version 1.0.0, including each task's README (licences: `us_trees/README.md`).
- AlphaEarth's yearly embeddings: [`source.coop/tge-labs/aef`](https://source.coop/tge-labs/aef);
  the bucket's region was checked on 2026-12-07. Google's copy:
  [`gs://alphaearth_foundations/satellite_embedding/v1/annual/`](https://developers.google.com/earth-engine/guides/aef_on_gcs_readme),
  read without an account on 2026-12-07.
- OlmoEarth's yearly embeddings:
  [`source.coop/olmoearth/olmoearth-v1-3-embeddings`](https://source.coop/olmoearth/olmoearth-v1-3-embeddings),
  its README and `LICENSE.txt` (the OlmoEarth Artifact License), read on 2026-12-07; the
  [OlmoEarth v1.3 paper](https://allenai.org/papers/olmoearth-v1-3).
- TorchGeo's TESSERA dataset:
  [`torchgeo/datasets/tessera.py`](https://github.com/microsoft/torchgeo/blob/v0.9.0/torchgeo/datasets/tessera.py)
  at version 0.9.0.
- Label and processing-shard counts: computed on 2026-12-04 from the label files; to be replaced by the
  counts from reading every label. Coverage: estimated the same day from the store's records.
- The October 2026 updates: [`context_docs/campaign/latin-america-update.md`](../campaign/latin-america-update.md)
  for Latin America; the Kenya update is recorded in the store itself (see the first appendix).

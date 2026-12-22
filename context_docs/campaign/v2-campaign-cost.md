# What the 2019–2025 v2 campaign cost, and how to cost the next run

**The v2 campaign embedded the world's land outside Antarctica for seven years, 2019 to 2025, for about $361,000 at AWS
list prices.** That is 2,698,449 tile-years at **$0.134 each**, or about **$51,600 per global year**. The v1.1
campaign cost $0.255 per tile-year and $92,000 per global year.

This document breaks that cost down by line, by pipeline stage, and by the things that make one place dearer
than another. Section 5 turns it into rates for costing a new campaign, a single zone, or an update.
[`v2-campaign-cost-by-zone.md`](v2-campaign-cost-by-zone.md) lists every zone. The v1.1 record is
[`campaign-cost-model.md`](campaign-cost-model.md) §12.

**If you only need a number:**

| to cost | use |
|---|---|
| one more global year | about $47,000 with one Sentinel-1 satellite (as 2022–2024), $54,000–58,000 with two |
| one zone for a year | the per-zone table, scaled by year (§4.1) |
| a region, or a few tiles | the rates in §5 |
| an update that fills only gaps | §5.3 |

**Terms.** A **tile** is a 2048 × 2048 pixel square at 10 m, about 20 km across; a **tile-year** is one tile for
one year, the unit of work. A **half-zone** is the northern or southern half of a UTM zone, such as `utm35n`, and
a **zone-year** is one half-zone for one year, the unit the campaign ingests and publishes. A **mosaic** is the
satellite imagery ingested for a zone-year; it is deleted once inference has used it. A **date** is one day with
imagery over a tile. An **observation** is one date on which a given pixel was usable. A **worker-hour** is one
ingest worker (4 vCPU, 24 GiB, ARM) running for an hour.

## 1. Cost by line

Usage from 7 to 22 December 2026, priced at us-west-2 on-demand list rates. It is not a bill: discounts and
credits are not shown.

| line | usage | cost | share |
|---|---|---:|---:|
| GPU machines | 120,377 h of g6e.xlarge, 708 h of g7e.2xlarge | $226,400 | 62.7% |
| containers (Fargate) | 1.39 M vCPU-h, 8.30 M GB-h, 96% of it on ARM | $74,900 | 20.8% |
| storage requests | 3.01 B writes and lists, 48.2 B reads | $34,400 | 9.5% |
| temporary storage | 1.08 M GB-months | $23,200 | 6.4% |
| GPU machine disks | 13,349 GB-months | $1,070 | 0.3% |
| Ray head nodes | 2,742 h of m5.2xlarge | $1,050 | 0.3% |
| **total** | | **$361,000** | |

Supporting services add about $1,340 that the total leaves out, as v1.1's did: AWS Config records ($711), network
address translation ($242), log queries ($140), private endpoints ($99), log ingestion ($95) and traffic between
availability zones ($56). The published store is also left out, because AWS Open Data sponsors it.

**Prices used:** g6e.xlarge $1.861/h; g7e.2xlarge $3.363/h; m5.2xlarge $0.384/h; Fargate ARM $0.03238 per
vCPU-hour and $0.00356 per GB-hour; Fargate x86 $0.04048 and $0.004445; writes and lists $5.00 per million; reads
$0.40 per million; storage $0.023, $0.022 and $0.021 per GB-month in its three tiers; gp3 disk $0.08 per GB-month.

## 2. Cost by stage

| stage | GPU machines | containers | requests | storage | **total** | share |
|---|---:|---:|---:|---:|---:|---:|
| ingest: building the mosaics | | $63,900 | $10,600 | $22,700 | **$97,200** | 27% |
| inference and assembly | $228,500 | $5,600 | $23,800 | $500 | **$258,400** | 72% |
| provenance | | $3,100 | *in inference* | | **$3,100** | 0.9% |
| campaign coordination | | $300 | | | **$300** | 0.1% |
| stray containers (§6) | | $2,100 | | | **$2,100** | 0.6% |

- **GPU machines** here include their disks and head nodes.
- **Ingest** built 11.1 PB of mosaics (range 10.6–11.5), at **$8.80 per TB**: $5.80 for containers, $1.00 for
  requests and $2.00 for storage. Workers were $58,000 of the containers; Dask schedulers and coordinating tasks
  were the other $5,900.
- **Temporary storage** depends on how long mosaics wait. They were kept 3.2 days on average, so each extra day of
  waiting would have cost about $7,300. Ingest was paused from 14 to 16 December to work off a backlog.
- **The split of requests is estimated,** by fitting each day's requests to that day's ingest worker-hours and
  GPU-hours. The fit is within 8% of every day's writes and 11% of its reads. The inference share includes
  assembly and provenance.

## 3. Against v1.1 and the forecast

Per global year. The forecast is `campaign-cost-model.md` §13, divided by its nine years.

| line | v1.1 measured | v2 forecast | **v2 measured** |
|---|---:|---:|---:|
| GPU machines | $59,600 | $40,300 | **$32,300** |
| containers | $20,800 | $10,600 | **$10,700** |
| storage | $8,100 | $7,900 | **$3,300** |
| requests | $2,900 | $3,100 | **$4,900** |
| disks and head nodes | $500 | $600 | **$300** |
| **total** | **$92,000** | **$62,000** | **$51,600** |
| GPU-hours | 40,000 | 27,100 | **17,300** |
| tile-years | 360,800 | 360,800 | **385,500** |

- **The two campaigns are not a controlled comparison.** v2 changed the model, the code and the machines at once,
  covered different years, and embedded pixels with a single optical observation, which v1.1 did not. More than half
  of v1.1's GPU-hours were on the slower g5.2xlarge.
- **Storage came in below forecast** because mosaics were consumed sooner.
- **Requests are the one line that rose,** and they came in 60% above forecast. Reads per tile-year roughly doubled,
  from 9,200 to 17,900.

**GPUs almost always had a tile to work on.** The time spent on tiles is 99.8% of the GPU-hours billed over the settled days,
9 to 20 December. Ingest stayed ahead, so machines had a queue throughout. The fleet averaged 377 GPUs over the 321
hours between the first tile and the last. A run that starves its GPUs will cost more than the rates here.

Within that tile time, the GPU sat idle for 10%, or about 12,100 GPU-hours ($26,000 at §5's rate), waiting for a
tile's first imagery to arrive from S3. The rates include this wait.

## 4. What makes a tile-year cheap or expensive

GPU time was measured on all 2,698,449 tile-years. In this section, "all-in" includes every line in §1. Ingest
is measured per zone-year, counting every attempt, and shared among its tiles by their dates; storage is shared evenly.

**A tile's GPU time depends on the observations its pixels have:**

> GPU seconds per tile = 14.8 + 1.06 × clear optical observations per pixel + 1.27 × radar observations per pixel
> + 0.16 × optical dates

This explains 94% of the variation between tiles. For zone-years above 200 tiles, it is within about 6% in nine
cases out of ten. Fitted on half the zones, it predicts the other half's total within 0.3%; fitted on 2019–2024, it
predicts 2025 3.5% low. The first and last terms are mostly reading: every date is read, however cloudy.

**A tile's ingest cost depends on its dates and on how full its zone is.** Cloud does not reduce it.

### 4.1 Year: radar coverage moves the cost by a sixth

| year | GPU s per tile | optical obs. per pixel | radar obs. per pixel | all-in per 1,000 tiles | global year |
|---|---:|---:|---:|---:|---:|
| 2019 | 171 | 58 | 61 | $140 | $54,100 |
| 2020 | 174 | 58 | 64 | $142 | $54,600 |
| 2021 | 174 | 58 | 63 | $141 | $54,300 |
| 2022 | 141 | 58 | 36 | $121 | $46,800 |
| 2023 | 143 | 59 | 37 | $121 | $46,700 |
| 2024 | 142 | 58 | 37 | $121 | $46,800 |
| 2025 | 183 | 67 | 55 | $150 | $57,800 |

Sentinel-1B failed in December 2021, which cut radar observations by about 40% until Sentinel-1C came into service
in 2025. The formula attributes all of the 2022 fall in GPU time to that. 2025 is the dearest year because radar
returned and there were 16% more optical observations. **Cost a future year from 2025, not from the average.**

### 4.2 Latitude

| latitude, both hemispheres | share of tiles | optical dates | clear | optical obs. | radar obs. | GPU s | inference | ingest | **all-in per 1,000** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–23.5° | 37% | 89 | 57% | 50 | 42 | 133 | $79 | $21 | **$111** |
| 23.5–35° | 19% | 99 | 68% | 65 | 53 | 166 | $98 | $23 | **$131** |
| 35–50° | 20% | 118 | 54% | 63 | 74 | 197 | $117 | $28 | **$155** |
| 50–60° | 11% | 150 | 39% | 58 | 53 | 174 | $103 | $34 | **$148** |
| 60–70° | 10% | 167 | 40% | 66 | 46 | 171 | $102 | $42 | **$154** |
| above 70° | 4% | 206 | 44% | 89 | 12 | 159 | $95 | $53 | **$158** |

- **Low latitudes are cheapest.** Satellite orbits overlap least there, so there are fewest dates, and near the
  equator cloud leaves few of them usable.
- **Mid latitudes have the dearest GPU time.** Radar is densest at 30–50° north, above all over Europe.
- **High latitudes have the dearest ingest.** Overlapping orbits more than double the dates, and all are downloaded.
  GPU time does not follow, because only about 40% of a tile is clear on a typical date and radar is sparse.

### 4.3 Dense and sparse zones

By the number of tiles in the zone-year.

| tiles in the zone-year | half-zones | share of cost | GPU s per tile | inference | ingest | **all-in per 1,000** |
|---|---:|---:|---:|---:|---:|---:|
| up to 50 | 15 | 0.1% | 80 | $48 | $64 | **$122** |
| 51–250 | 8 | 0.3% | 100 | $59 | $58 | **$128** |
| 251–1,000 | 19 | 4% | 154 | $91 | $59 | **$160** |
| 1,001–3,000 | 19 | 8% | 147 | $87 | $39 | **$137** |
| 3,001–6,000 | 24 | 27% | 147 | $87 | $25 | **$123** |
| over 6,000 | 29 | 60% | 171 | $101 | $25 | **$137** |

Ingest worker-seconds per tile, which §5 uses:

| tiles in the zone-year | tiles below 50° latitude | tiles above 50° |
|---|---:|---:|
| up to 250 | 770 | *too few to say* |
| 251–1,000 | 570 | 960 |
| 1,001–3,000 | 370 | 650 |
| over 3,000 | 295 | 465 |

- **Density does not change GPU cost.** Among tiles of similar depth, those in small zones take no longer than
  those in large ones. The differences above are latitude and radar: the smallest zones are ocean islands that
  Sentinel-1 rarely covers, and the largest include Europe.
- **Density does change ingest.** Per tile and date, ingest takes 3 worker-seconds in zones over 3,000 tiles and
  10 in those under 50, because every zone-year starts its own fleet and a sparse zone uses little of each image.
- **Sparse zones barely matter to a campaign.** The 42 half-zones with up to 1,000 tiles are 4.3% of its cost.
  They matter to an island or coastal update, where ingest can cost as much as inference.

The two effects combine, and sparse high-latitude zones are the dearest per tile (all-in per 1,000 tiles):

| | sparse, up to 1,000 tiles | medium, 1,001–6,000 | dense, over 6,000 |
|---|---:|---:|---:|
| low, 0–23.5° | $120 | $107 | $114 |
| mid, 23.5–50° | $169 | $133 | $148 |
| high, above 50° | $188 | $149 | $150 |

### 4.4 Cloud and radar

Mean GPU seconds per tile, with ingest worker-seconds in brackets. "Clear" is the average share of a tile usable on
a date.

| clear | no radar | one orbit direction | both directions |
|---|---:|---:|---:|
| under 20% | 75 (639) | 101 (414) | 152 (414) |
| 20–40% | 108 (557) | 126 (401) | 199 (437) |
| 40–60% | 127 (512) | 141 (347) | 198 (377) |
| 60–80% | 113 (395) | 138 (269) | 208 (315) |
| over 80% | 109 (217) | 146 (241) | 208 (282) |

- **Radar matters more than cloud.** Tiles with both orbit directions take 50–75 seconds longer than tiles with one,
  at any cloudiness.
- **Cloud lowers GPU time but not ingest.** With other things equal, a pixel usable on 70% rather than 30% of 110
  dates adds 47 GPU seconds. The table shows a smaller effect because cloudy places tend to be at high latitudes,
  where there are more dates. That is also why ingest is dearest in the cloudy rows: it follows the dates.
- **Do not cost from tokens per second across climates.** The usual count, dates × pixels, includes dates that were
  cloudy for most pixels. By that count GPUs process 5.3 M tokens a second on tiles 10–20% clear and 3.3 M on tiles
  over 90% clear. The campaign average is 4.15 M, at 159 tokens per pixel.

## 5. Rates for costing new work

These are campaign costs divided by campaign work. Applied to the whole campaign, they return its total.

| rate | value | covers |
|---|---:|---|
| **per GPU-hour of work** | **$2.14** | machine $1.875, requests $0.197, the fill's container $0.046, disks and head node $0.018 |
| **per ingest worker-hour** | **$0.275** | worker $0.214, requests $0.039, schedulers and coordinators $0.022 |
| **per tile-year, temporary storage** | **$0.0086** | 4.1 GB for 3.2 days; $0.0027 for each day |
| **per tile-year, other** | **$0.0020** | provenance, campaign coordination, stray containers |

### 5.1 The estimate

1. **GPU-hours** = tiles × GPU seconds per tile ÷ 3,600. Take the seconds from the formula in §4 if you know the
   observations, or from the per-zone table.
2. **Ingest worker-hours** = tiles × worker-seconds per tile ÷ 3,600, from §4.3 by latitude and by the number of
   tiles in the zone-year **you will ingest**, not in the whole zone.
3. **Cost** = GPU-hours × $2.14 + worker-hours × $0.275 + tile-years × $0.0106.

If you know the dates, a finer ingest estimate for one zone-year is 7 + 0.00078 × (tiles × optical dates)
worker-hours for optical, and 2.7 + 0.00017 × (tiles × radar dates, both directions) for radar.

**How good it is.** We applied the GPU formula and the finer ingest formula to each zone-year and compared the result
with its measured cost. This tests the formulas on the campaign they were fitted to, not on a new one:

| tiles in the zone-year | together | eight in ten zone-years fall within |
|---|---:|---|
| over 3,000 | 2% high | −2% to +5% |
| 1,001–3,000 | 4% low | −13% to +2% |
| 251–1,000 | 14% low | −26% to 0% |
| up to 250 | 7% low | −27% to three times the measured cost |

The whole campaign comes out 0.5% high. Below 1,000 tiles, use the worker-seconds in §4.3 rather than the finer
formula. For a handful of tiles, expect a few dollars and do not rely on the estimate.

### 5.2 Worked examples

| work | tiles | GPU-hours | worker-hours | measured cost | estimated |
|---|---:|---:|---:|---:|---:|
| `utm35n` 2025: dense, Europe to central Africa | 10,067 | 691 | 970 | $1,850 | $1,880 |
| `utm35n` 2023: the same with one radar satellite | 10,067 | 474 | 761 | $1,330 | $1,390 |
| `utm20s` 2025: dense, Amazon and Chaco | 7,083 | 296 | 578 | $870 | $890 |
| `utm24n` 2025: Greenland, sparse, no radar | 1,046 | 38 | 289 | $172 | $140 |
| `utm09s` 2025: seven island tiles | 7 | 0.2 | 4.5 | $1.70 | $2.40 |

### 5.3 Updates

**An update that reprocesses whole tiles** costs what §5.1 gives. Its zone-years are usually small, so use the
sparse ingest rows.

**An update that fills gaps** in existing tiles still ingests and reads each tile's whole year, but computes only
the missing pixels. Scale just the two observation terms by the share of pixels to fill:

> GPU seconds = 14.8 + 0.16 × dates + share filled × (1.06 × optical obs. + 1.27 × radar obs.)

With 100 dates, 50 optical and 45 radar observations, filling 15% of a tile takes about 47 seconds, against 141 for
the whole tile. **Ingest then costs more than inference.** In a zone-year of 251–1,000 tiles below 50° latitude, a
tile costs about $0.043 to ingest, $0.028 to infer and $0.011 for the rest: about **$80 per 1,000 tiles**.

*This was not measured on v2.* The nearest check is the [Latin America update](latin-america-update.md), which
filled 15% of the pixels in 13,029 tiles on v1.1. The formula gives about 175 GPU-hours on v2. v1.1 takes about 1.2
times as long (`campaign-cost-model.md` §13, comparing the two without the later optimisations), which makes about
210; the update measured 201. At those hours the rates give about $1,150 in total. It cost about $1,430, over two
attempts, so **allow 25% over the estimate for an update**.

**An update that needs no new imagery**, such as republishing provenance, uses neither GPUs nor ingest. Publishing
provenance cost $0.0011 per tile-year in containers.

### 5.4 When the rates will not hold

- **Idle GPUs.** The rates assume 99.8% of paid time is work. A short run pays start-up and wind-down on few tiles:
  the Latin America updates worked 94–98% and 96% of the hours they paid for. Divide the GPU cost by the share you
  expect.
- **Another GPU type.** All but 0.6% of the hours were on g6e.xlarge.
- **Slower inference, or ingest further ahead.** Add $0.0027 per tile-year for each extra day a mosaic waits.
- **Another imagery source.** These costs are for the sources v2 used, read from within us-west-2.
- **Another observation rule.** v2 embeds any pixel with at least one optical observation.
- **Buying speed.** Cost does not depend on fleet size, within what AWS can supply; duration does. A global year
  is about 17,300 GPU-hours, or 46 hours at this campaign's average of 377 GPUs.

## 6. What a cleaner run would save

**Very little work was wasted.**

- **Stray containers cost $2,100.** Four fill containers did not exit when their run was cancelled on 11 December, and
  they ran until they were stopped by hand on 22 December. Three of them kept writing shards for up to 80 minutes
  after the cancel; none were committed. Prefect showed the runs as cancelled, so only the container list reveals
  them. **After cancelling a campaign, list the running containers, not just the runs.**
- **Restarts lost almost no ingest.** The campaign was cancelled and restarted on 8, 10 and 11 December, which
  interrupted 16,900 worker-hours of ingest. Ingest resumes from the dates already written: the interrupted large zone-years took
  36,200 worker-hours in all, against 37,000 expected at the rate of the uninterrupted ones.
- **Outages at NASA's Earthdata service** failed 283 radar ingests, which also resumed. They cost a few hundred
  worker-hours, about $100.
- **GPU work was hardly repeated:** 249 of 2.7 million tile-years were computed more than once.

Containers are also larger than their work:

| container | average CPU used | average memory used | cost |
|---|---:|---:|---:|
| ingest workers, 4 vCPU and 24 GiB | 54% | 15% | $58,000 |
| fill and provenance, 32 vCPU and 244 GiB | 12% | 9% | $10,800 |
| zone-year ingest coordinator, 16 vCPU and 64 GiB | 0.5% | 0.8% | $3,200 |

The coordinator only starts and watches other tasks. On 4 vCPU and 16 GiB it would save about $2,400 a campaign.
The other two need their peaks measured before any change, because these are averages.

## 7. How this was measured

| figure | source |
|---|---|
| usage by line | Cost Explorer `UsageQuantity` by usage type, one day at a time; prices from the AWS Pricing API |
| GPU time per tile | the `CHUNK_SUMMARY` line each GPU worker logs, joined to the v2 registry; every registry row matched |
| observations, dates, clear share | the provenance record's `shard_dates` table, and the registry |
| ingest worker-hours | each ingest run's duration in Prefect × its fleet width, failed and cancelled runs included; within 1% of Container Insights |
| containers by stage | Container Insights reserved vCPU and memory by task family; within 1% of Cost Explorer |
| mosaic volume | S3 Inventory snapshots, with 3% estimated |

- **The last two days are estimated.** Cost Explorer had not settled 21 and 22 December when this was written. Their
  GPU-hours come from tile records, containers from Container Insights, and requests from 20 December's rate per
  GPU-hour. They are about 6% of the total, so an error of a tenth in them would move it by 0.6%. To check, run
  `scripts/scoping/campaign_cost_actuals.py --start 2026-12-07 --end 2026-12-23`. It counts everything in the account,
  including a small always-on service (about $120) that this document leaves out.
- **The timings are kept in [`v2-campaign-cost-data/`](v2-campaign-cost-data/README.md),** because AWS deletes the logs
  after 30 days. That folder holds the GPU time of every tile-year and the length and width of every ingest run. The
  observations are in the public registry.
- **A v1.1 update to Cameroon ran on 10 December.** Its tiles are excluded, but its cost, about 6 GPU-hours, is not.
- **Zone and latitude costs are allocations.** GPU time is measured per tile. Ingest is measured per zone-year and
  requests per day, and both are then shared out as §2 and §4 describe.

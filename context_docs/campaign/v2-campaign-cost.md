# What the 2019–2025 v2 campaign cost, and how to cost the next run

TESSERA turns a year of satellite images into an *embedding*: 128 numbers that describe each 10 m pixel of land. In
December 2026 this project computed embeddings for the world's land outside Antarctica for the seven years 2019 to
2025, using version 2 of the TESSERA model. This document calls that run **the v2 campaign**. An earlier run with
version 1.1 of the model is **the v1.1 campaign**.

**The v2 campaign cost about $361,000 at AWS list prices, or $51,600 for each year of the globe.** The last two days,
6% of the total, are estimated; an error of a tenth in them would move the total by 0.6%.

**If you only need a number:**

| to cost | use | eight in ten estimates fall within |
|---|---|---|
| one more global year | **$60,000**: what 2025 cost, $58,000, plus radar for the full year (§2.4). Years with one radar satellite, 2022 to 2024, cost $47,000 | not tested; we suggest a 10% margin (§2.4) |
| one half-zone for a year | [the per-zone tables](v2-campaign-cost-by-zone.md), which give the cost of 2025, of a future year and of an average year | 2025 is measured; 2019–2024 7% for more than 1,000 tiles; a future year is not tested |
| any other set of tiles | the method in §2 | 6% to 30%, by size (§2.4) |
| an update that fills gaps in existing tiles | §2.6 | not measured on v2: add 25%, or double it for scattered islands |

Section 2 is the costing guide. Sections 3 to 6 explain what drives the cost and where the money went. Section 7 says
how it was measured.

## 1. Terms

| term | meaning |
|---|---|
| tile | a square of 2048 × 2048 pixels at 10 m, about 20 km across |
| tile-year | one tile for one year: the unit of work. The campaign processed 2,698,449, or 385,500 for each year |
| half-zone | the northern or southern half of a UTM zone (a 6° band of longitude), such as `utm35n` |
| zone-year | one half-zone for one year. The campaign downloads and publishes one zone-year at a time |
| ingest | downloading a zone-year's satellite images and building a **mosaic**, a working copy that is deleted after use |
| inference | running the model over the mosaic on GPU machines |
| assembly, provenance | writing the embeddings to the published store, and the record of which images each one came from |
| optical, radar | images from the Sentinel-2 and Sentinel-1 satellites. Radar images are taken in two **directions**, on the ascending and descending halves of the orbit |
| optical dates | the days in the year with optical imagery over a tile, however cloudy |
| observations per pixel | the dates on which a pixel was usable, averaged over the tile. Cloud removes optical observations but not radar ones |
| clear share | the average share of a tile that was usable on an optical date |
| GPU-hour | one GPU machine (`g6e.xlarge`) working for an hour |
| worker-hour | one ingest worker (4 vCPU, 24 GiB, ARM) running for an hour |

## 2. Cost a job

### 2.1 What you need to know

| input | where to find it | if you do not know it |
|---|---|---|
| number of tiles in each zone-year | the per-zone tables; for part of a zone, count its tiles in the [public registry](v2-campaign-cost-data/README.md) | required |
| share of tiles above 50° latitude, north or south | the per-zone tables | use the zone's share |
| optical dates, optical observations and radar observations | the per-zone tables. **For a future year use the 2025 table,** with its full-year radar column, not the average. For single tiles, the [public provenance table](v2-campaign-cost-data/README.md) | use the zone's averages, or GPU seconds from §3.2 |
| for an update, the share of pixels to fill | the update's plan | cost it at a low and a high share |

### 2.2 Rates

These are the campaign's costs divided by its work. They include every line in §4.1, so applied to the whole campaign
they return its total.

| rate | value | what it includes |
|---|---:|---|
| GPU-hour | **$2.14** | machine $1.875, storage requests $0.197, the container that directs the work $0.046, disks and head node $0.018 |
| ingest worker-hour | **$0.275** | worker $0.214, storage requests $0.039, schedulers and coordinators $0.022 |
| tile-year | **$0.0106** | storing the mosaic for 3.2 days $0.0086, provenance and everything else $0.0020 |

**Not included:** the published store, which AWS Open Data hosts free of charge, and about 0.4% for supporting services
(§4.1).

### 2.3 The method

Work out each zone-year separately, then add them up.

```text
GPU seconds per tile = 14.8
                     + 1.06 × optical observations per pixel
                     + 1.27 × radar observations per pixel (both directions added together)
                     + 0.16 × optical dates

GPU-hours    = tiles × GPU seconds per tile ÷ 3,600
worker-hours = tiles × worker-seconds per tile ÷ 3,600
cost         = GPU-hours × $2.14 + worker-hours × $0.275 + tiles × $0.0106
```

Take the ingest **worker-seconds per tile** from this table. Use the number of tiles you will ingest, not the number in
the whole zone.

| tiles ingested in the zone-year | tiles below 50° latitude | tiles above 50° |
|---|---:|---:|
| up to 250 | 770 | 770 (assumed: too few to measure) |
| 251–1,000 | 570 | 960 |
| 1,001–3,000 | 370 | 650 |
| over 3,000 | 295 | 465 |

- **For 2025 or later, add 11% to the worker-seconds.** A third Sentinel-2 satellite supplied images throughout 2025,
  so there are more dates to download.
- **For a zone-year of up to 25 tiles, use 5 worker-hours instead,** about $1.40. Most took 2 to 4, mainly to start up.
- **Near a boundary between rows, cost both.** Real costs do not jump there.

### 2.4 How accurate it is

We fitted the method on half the zones, estimated the other half, and compared the result with what each zone-year
cost. The 2025 adjustment was not applied.

| tiles in the zone-year | all of them together | eight in ten zone-years fall within |
|---|---:|---|
| over 3,000 | 0% | −5% to +6% |
| 1,001–3,000 | 1% high | −9% to +11% |
| 251–1,000 | 1% high | −15% to +17% |
| up to 250 | 2% low | −31% to +27% |

- **These figures assume you know the observations.** A future year's are unknown until it has been imaged.
- **A new year is harder than a new zone.** Fitted on 2019–2024 and given 2025's observations, the method came out 5%
  low without the 2025 adjustment. That is why we suggest a 10% margin for a future global year.
- **Why $60,000 for a future year.** The second radar satellite returned only partway through 2025, which averaged 55
  radar observations per pixel. Two satellites gave about 63 in 2019–2021. By the formula, the other 8 add about $2,300.
  The effect differs by place, from nothing to about 16%, so [the per-zone table](v2-campaign-cost-by-zone.md#2025-and-a-future-year)
  gives a future-year cost for each half-zone.
- **The per-zone averages, times the ratio for the year,** give a single year to within about 7% for half-zones above
  1,000 tiles, and 15% for those of 251–1,000.

### 2.5 Worked examples

For `utm35n` in 2025, 20% of the 10,067 tiles are above 50°. They average 79 optical and 93 radar observations and 134
optical dates.

```text
GPU seconds per tile = 14.8 + 1.06 × 79 + 1.27 × 93 + 0.16 × 134     = 238
GPU-hours            = 10,067 × 238 ÷ 3,600                          = 666
worker-seconds       = (0.80 × 295 + 0.20 × 465) × 1.11              = 365
worker-hours         = 10,067 × 365 ÷ 3,600                          = 1,021
cost                 = 666 × $2.14 + 1,021 × $0.275 + 10,067 × $0.0106 = $1,810, against $1,850 measured
```

| zone-year | tiles | optical, radar, dates | GPU-hours, estimated and measured | worker-hours, estimated and measured | cost, estimated and measured |
|---|---:|---:|---:|---:|---:|
| `utm35n` 2025: dense, Europe to central Africa | 10,067 | 79, 93, 134 | 666 / 691 | 1,021 / 970 | $1,810 / $1,850 |
| `utm35n` 2023: the same with one radar satellite | 10,067 | 63, 55, 110 | 472 / 474 | 922 / 761 | $1,370 / $1,330 |
| `utm20s` 2025: dense, Amazon and Chaco | 7,083 | 57, 43, 113 | 290 / 296 | 649 / 578 | $870 / $870 |
| `utm27n` 2025: sparse, mostly far north | 864 | 95, 49, 196 | 50 / 51 | 245 / 322 | $184 / $207 |
| `utm24n` 2025: Greenland, no radar | 1,046 | 75, 0, 209 | 37 / 38 | 210 / 289 | $148 / $173 |

### 2.6 Updates

**An update that reprocesses whole tiles** is costed as in §2.3, plus the allowance below. Its zone-years are
usually small, so ingest costs more per tile.

**An update that fills gaps** in existing tiles still downloads and reads each tile's whole year, but computes only the
missing pixels. Scale the two observation terms by the share of the tile to be filled:

```text
GPU seconds per tile = 14.8 + 0.16 × optical dates
                     + share to fill × (1.06 × optical observations + 1.27 × radar observations)
```

For example, take a tile with 100 dates, 50 optical and 45 radar observations. Filling 15% of it takes 47 GPU seconds,
against 141 for the whole tile. In a zone-year of 251–1,000 tiles below 50° latitude, 1,000 such tiles cost $28 to
infer, $44 to ingest and $11 for the rest: **$83 before any allowance.** Ingest costs more than inference.

**No update has been run on v2.** The check below uses two [v1.1 updates](latin-america-update.md), with their measured
GPU-hours and the ingest rows for tiles below 50°. It tests the rates but not the formula above.

| v1.1 update | tile-years | tiles per zone-year | GPU-hours | the rates give | it cost |
|---|---:|---:|---:|---:|---:|
| Latin America | 13,029 | 326 | 201 | $1,140 | $1,430 |
| Latin American islands | 743 | 20 | 35 | $127 | $225 |

**So for either kind of update, add 25% to the estimate where zone-years hold hundreds of tiles, and double it for
scattered islands.** Small, scattered work spends more on starting up and on the containers that direct it. Two updates are
little evidence, so treat the result as a rough figure.

### 2.7 Variations

- **Inference only.** GPU-hours × $2.14 + tiles × $0.0020: about $37,700 for an average global year, or $42,700 for
  2025. This is possible only if the mosaics were kept, and normally they are deleted. Keeping them costs $0.0027 per
  tile per day, or $1,040 a day for a global year, so after about ten days it is cheaper to ingest again.
- **Provenance only.** $0.0011 per tile-year.
- **A different GPU price.** Change only the $1.875 in the GPU-hour rate.
- **Faster or slower inference.** Storage requests follow the tiles, not the hours. Use $1.94 per GPU-hour plus
  $0.0088 per tile-year in place of $2.14. About 10% of GPU time is spent waiting for data, which a faster GPU will
  not shorten: new GPU-hours = old GPU-hours × (0.1 + 0.9 ÷ speed-up), where a speed-up of 1.3 means 30% more tiles in
  each hour of model time. If the price changes too, add the difference to the $1.94.
- **Mosaics kept longer or shorter than 3.2 days.** Add or subtract $0.0027 per tile-year for each day.
- **Finishing sooner.** Adding machines does not raise the cost, as long as AWS can supply them. A global year is 17,300
  to 19,600 GPU-hours: about two days on this campaign's average of 377 GPUs.

### 2.8 When these rates do not apply

- **The GPUs will sit idle.** The rates assume that almost every paid hour has a tile to work on, as here. In the two
  v1.1 updates that share was 94–98% and 96%. If you expect less, divide the GPU cost by the share.
- **Another GPU type.** Over 99% of the hours were on `g6e.xlarge`.
- **Other imagery, or another region.** These costs are for the sources v2 used, read from machines in `us-west-2`.
- **Another rule for which pixels to embed.** v2 embeds every pixel with at least one optical observation.

## 3. What drives the cost of a tile-year

**Radar coverage matters most, then latitude, then how many tiles the zone holds.** GPU time was measured on every
tile. Ingest was measured on every zone-year, retries included, and shared among its tiles by their dates.

- **GPU time follows observations.** The formula in §2.3 explains 94% of the variation between tiles.
- **Ingest follows dates, and how full the zone is.** Cloudy images are downloaded like any others.

In this section "all-in" is every line in §4.1. It includes $10.60 per 1,000 tiles for storage and other costs, so it is
more than inference and ingest added together.

### 3.1 Year

| year | GPU s per tile | optical obs. per pixel | radar obs. per pixel | all-in per 1,000 tiles | global year |
|---|---:|---:|---:|---:|---:|
| 2019 | 171 | 58 | 61 | $140 | $54,100 |
| 2020 | 174 | 58 | 64 | $142 | $54,600 |
| 2021 | 174 | 58 | 63 | $141 | $54,300 |
| 2022 | 141 | 58 | 36 | $121 | $46,800 |
| 2023 | 143 | 59 | 37 | $121 | $46,700 |
| 2024 | 142 | 58 | 37 | $121 | $46,800 |
| 2025 | 183 | 67 | 55 | $150 | $57,800 |

- **2022 to 2024 are cheap because radar was sparse.** The satellite Sentinel-1B failed in December 2021, which cut
  radar observations by about 40%. That accounts for all of the fall in GPU time.
- **2025 cost the most.** Sentinel-1C brought much of the radar back. A third optical satellite, Sentinel-2C, was also
  supplying images, and optical observations rose by 16%.
- **Cost a future year from 2025, not from the average,** and allow for a full year of radar (§2.4).

### 3.2 Latitude

| latitude, both hemispheres | share of tiles | optical dates | clear share | optical obs. | radar obs. | GPU s | inference | ingest | **all-in per 1,000** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–23.5° | 37% | 89 | 57% | 50 | 42 | 133 | $79 | $21 | **$111** |
| 23.5–35° | 19% | 99 | 68% | 65 | 53 | 166 | $98 | $23 | **$131** |
| 35–50° | 20% | 118 | 54% | 63 | 74 | 197 | $117 | $28 | **$155** |
| 50–60° | 11% | 150 | 39% | 58 | 53 | 174 | $103 | $34 | **$148** |
| 60–70° | 10% | 167 | 40% | 66 | 46 | 171 | $102 | $42 | **$154** |
| above 70° | 4% | 206 | 44% | 89 | 12 | 159 | $95 | $53 | **$158** |

- **Low latitudes are cheapest.** Satellite orbits overlap least there, so there are fewest dates to download and
  read. The band covers both cloudy forest near the equator and clear desert.
- **Mid latitudes need the most GPU time.** Radar is densest at 30–50° north, above all over Europe.
- **High latitudes cost the most to ingest.** Overlapping orbits more than double the dates, and all are downloaded.
  GPU time does not follow, because only about 40% of a tile is clear on a typical date and radar is sparse.

### 3.3 Dense and sparse zones

By the number of tiles in the zone-year.

| tiles in the zone-year | half-zones | share of cost | GPU s per tile | inference | ingest | **all-in per 1,000** |
|---|---:|---:|---:|---:|---:|---:|
| up to 50 | 15 | 0.1% | 80 | $48 | $64 | **$122** |
| 51–250 | 8 | 0.3% | 100 | $59 | $58 | **$128** |
| 251–1,000 | 19 | 4% | 154 | $91 | $59 | **$160** |
| 1,001–3,000 | 19 | 8% | 147 | $87 | $39 | **$137** |
| 3,001–6,000 | 24 | 27% | 147 | $87 | $25 | **$123** |
| over 6,000 | 29 | 60% | 171 | $101 | $25 | **$137** |

- **Density does not change GPU cost.** Among tiles of similar depth, those in small zones take no longer than
  those in large ones. The differences above are latitude and radar: the smallest zones are ocean islands that
  Sentinel-1 rarely covers, and the largest include Europe.
- **Density does change ingest.** Per tile and date, ingest takes 3 worker-seconds in zones over 3,000 tiles and
  10 in those under 50, because every zone-year starts its own fleet and a sparse zone uses little of each image.
- **Sparse zones barely matter to a campaign.** The 42 half-zones with up to 1,000 tiles are 4.3% of its cost.
  They matter to an island or coastal update, where ingest can cost as much as inference.

The two effects combine, and sparse high-latitude zones cost the most per tile (all-in per 1,000 tiles):

| | sparse, up to 1,000 tiles | medium, 1,001–6,000 | dense, over 6,000 |
|---|---:|---:|---:|
| low, 0–23.5° | $120 | $107 | $114 |
| mid, 23.5–50° | $169 | $133 | $148 |
| high, above 50° | $188 | $149 | $150 |

### 3.4 Cloud and radar

Mean GPU seconds per tile, with ingest worker-seconds in brackets.

| clear share | no radar | one orbit direction | both directions |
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
  where there are more dates. That is also why ingest costs most in the cloudy rows: it follows the dates.
- **Do not cost from tokens per second.** Model throughput is often quoted as dates × pixels per second, but that counts
  dates on which most pixels were cloudy. By that measure a GPU handles 5.3 million a second on tiles 10–20% clear and
  3.3 million on tiles over 90% clear. The campaign average is 4.15 million.

## 4. Where the money went

### 4.1 By line

Usage from 7 to 22 December 2026, priced at us-west-2 on-demand list rates. It is not a bill: discounts and
credits are not shown.

| line | usage | cost | share |
|---|---|---:|---:|
| GPU machines | 120,377 h of g6e.xlarge, 708 h of g7e.2xlarge | $226,400 | 62.7% |
| containers (Fargate) | 1.39 M vCPU-h, 8.30 M GB-h, 96% of it on ARM | $74,900 | 20.8% |
| storage requests | 3.01 B writes and lists, 48.2 B reads | $34,400 | 9.5% |
| temporary storage | 1.08 M GB-months | $23,200 | 6.4% |
| GPU machine disks | 13,349 GB-months | $1,070 | 0.3% |
| head nodes, one for each GPU cluster | 2,742 h of m5.2xlarge | $1,050 | 0.3% |
| **total** | | **$361,000** | |

Supporting services add about $1,340 that the total leaves out, as v1.1's did: AWS Config records ($711), network
address translation ($242), log queries ($140), private endpoints ($99), log ingestion ($95) and traffic between
availability zones ($56). The published store is also left out, because AWS Open Data sponsors it.

**Prices used:** g6e.xlarge $1.861/h; g7e.2xlarge $3.363/h; m5.2xlarge $0.384/h; Fargate ARM $0.03238 per
vCPU-hour and $0.00356 per GB-hour; Fargate x86 $0.04048 and $0.004445; writes and lists $5.00 per million; reads
$0.40 per million; storage $0.023, $0.022 and $0.021 per GB-month in its three tiers; gp3 disk $0.08 per GB-month.

### 4.2 By stage

| stage | GPU machines | containers | requests | storage | **total** | share |
|---|---:|---:|---:|---:|---:|---:|
| ingest: building the mosaics | | $63,900 | $10,600 | $22,700 | **$97,200** | 27% |
| inference and assembly | $228,500 | $5,600 | $23,800 | $500 | **$258,400** | 72% |
| provenance | | $3,100 | | | **$3,100** | 0.9% |
| campaign coordination | | $300 | | | **$300** | 0.1% |
| stray containers (§6) | | $2,100 | | | **$2,100** | 0.6% |

- **GPU machines** here include their disks and head nodes.
- **GPUs almost always had a tile to work on.** Between 9 and 20 December, the days AWS had finished metering, the hours
  spent on tiles were 99.8% of the hours billed. For 10% of those
  hours, or $26,000, the GPU was waiting for a tile's first images to arrive from storage. The rates in §2.2 include
  this.
- **Ingest** built 11.1 PB of mosaics (range 10.6–11.5), at **$8.80 per TB**: $5.80 for containers, $1.00 for
  requests and $2.00 for storage. Workers were $58,000 of the containers, and the tasks that schedule and coordinate
  them $5,900.
- **Temporary storage** depends on how long mosaics wait. They were kept 3.2 days on average, so each extra day of
  waiting would have cost about $7,300. Ingest was paused from 14 to 16 December to work off a backlog.
- **The split of requests is estimated,** by fitting each day's requests to that day's ingest worker-hours and
  GPU-hours. The fit is within 8% of every day's writes and 11% of its reads. The inference figure includes the
  requests made by assembly and provenance.

## 5. Against v1.1 and the forecast

Costs are per global year. v1.1 is from [`campaign-cost-model.md`](campaign-cost-model.md) §12, and the forecast from its
§13. v1.1 cost $0.255 per tile-year and v2 cost $0.134. Lines are rounded, so they may not add up exactly
to the totals.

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
- **Only requests cost more than in v1.1,** and they were 60% above forecast. Reads per tile-year roughly doubled,
  from 9,200 to 17,900.

## 6. Waste, and what a cleaner run would save

**Very little work was wasted.**

- **Stray containers cost $2,100.** Four containers kept running after their run was cancelled, until they were stopped
  by hand 11 days later. The workflow tool showed the runs as cancelled, so only the list of running containers revealed
  them. **After cancelling a campaign, check that list.**
- **Restarts lost almost no ingest.** The campaign was cancelled and restarted three times, which interrupted 16,900
  worker-hours of ingest. Ingest resumes from the dates already written: the interrupted large zone-years took 36,200
  worker-hours in all, against 37,000 expected at the rate of the uninterrupted ones.
- **Outages at NASA's Earthdata service,** which supplies the radar images, failed 283 radar ingests. These also
  resumed. They cost a few hundred worker-hours, about $100.
- **GPU work was hardly repeated:** 249 of 2.7 million tile-years were computed more than once.

**Containers are larger than their work needs:**

| container | average CPU used | average memory used | cost |
|---|---:|---:|---:|
| ingest workers, 4 vCPU and 24 GiB | 54% | 15% | $58,000 |
| directing inference, assembly and provenance, 32 vCPU and 244 GiB | 12% | 9% | $10,800 |
| zone-year ingest coordinator, 16 vCPU and 64 GiB | 0.5% | 0.8% | $3,200 |

The coordinator only starts and watches other tasks. On 4 vCPU and 16 GiB it would save about $2,400 a campaign.
The other two need their peaks measured before any change, because these are averages.

## 7. How this was measured

| figure | source |
|---|---|
| usage by line | Cost Explorer `UsageQuantity` by usage type, one day at a time; prices from the AWS Pricing API |
| GPU time per tile | the `CHUNK_SUMMARY` line each GPU worker logs, matched to all 2,698,449 rows of the v2 registry |
| observations, dates, clear share | the published provenance tables ([how to read them](v2-campaign-cost-data/README.md)) |
| ingest worker-hours | each ingest run's duration in Prefect × its fleet width, failed and cancelled runs included; within 1% of Container Insights |
| containers by stage | Container Insights reserved vCPU and memory by task family; within 1% of Cost Explorer |
| mosaic volume | S3 Inventory snapshots, with 3% estimated |

- **The last two days are estimated.** Cost Explorer had not settled 21 and 22 December when this was written. Their
  GPU-hours come from tile records, containers from Container Insights, and requests from 20 December's rate per
  GPU-hour. They are about 6% of the total, so an error of a tenth in them would move it by 0.6%. Anyone with access to
  the project's AWS account can check with
  `scripts/scoping/campaign_cost_actuals.py --start 2026-12-07 --end 2026-12-23`. It counts everything in the account,
  including a small always-on service (about $120) that this document leaves out.
- **The timings are kept in [`v2-campaign-cost-data/`](v2-campaign-cost-data/README.md),** because AWS deletes the logs
  after 30 days. That folder holds the GPU time of every tile-year and the length and width of every ingest run.
- **1,753 tile-years were not embedded,** because no pixel could be. They are counted as processed: their images were
  still downloaded and read.
- **A v1.1 update to Cameroon ran on 10 December.** Its tiles are excluded, but its cost, about 6 GPU-hours, is not.
- **Zone and latitude costs are allocations.** GPU time is measured per tile. Ingest is measured per zone-year and
  requests per day, and both are then shared out as §4.2 and §3 describe.

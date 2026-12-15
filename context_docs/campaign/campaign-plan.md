# Global TESSERA campaign — the plan

**The standing plan for building 9 years × 112 land zones of 10 m embeddings into one
Icechunk store.** Everything here is settled. One measurement is still outstanding before launch,
and it is item 8 of §7.

This document is the entry point and the source of truth for **operations** — what runs, with
what settings, in what order, what comes out, and what to do when it breaks. It states the
current position rather than how that position was reached: a finding that changed a decision is
folded into the section it changed, and the measurement behind it lives in the document named
beside it (§11).

[`campaign-cost-model.md`](campaign-cost-model.md) is the source of truth for **figures**:
every cost, rate, fleet size and the arithmetic behind them. Numbers appear here as results
with a pointer, never as derivations; where the two disagree, the cost model is right.

---

## Campaign overview — what runs, per zone

**A UTM zone is a 6°-wide north-south strip of the globe**, the standard way satellite imagery is
projected onto a flat grid. Each zone gets its own map projection, which is what keeps distances
and areas honest inside it. There are 120 of them, and the campaign fills the **112 that contain
land** — the other 8 are all ocean (`10S 11S 13S 14S 27S 44S 45S 46S`).

Each zone is processed independently, one calendar year at a time. A **cell** is one zone in one
year, so the campaign is 112 zones × 9 years ≈ **1,008 cells**, over 360,953 live 2048-pixel tiles.
Every per-cell cost multiplies by that 112, so the count is worth being exact about:
`yield-embeddings/scripts/rank_zones.py` reads it from the mask, and it is the authority if the mask is ever
rebuilt.

Every cell goes through the same four steps:

```
  1. INGEST (three, in parallel)          2. INFERENCE           3. ASSEMBLY        4. VALIDATION
  ┌──────────────────────────┐
  │ Sentinel-2  optical      │──┐         read the mosaics,     write the tiles    figures + a
  │ Sentinel-1  radar, asc   │──┼──▶ 3 ──▶ embed each 2048 px ──▶ into the store ──▶ machine-readable
  │ Sentinel-1  radar, desc  │──┘  mosaics  tile on a GPU        as whole shards    verdict
  └──────────────────────────┘             ↓                          ↓                 ↓
     a year of imagery, on CPU        staged tiles in S3        one zone-year of    published beside
     (Fargate/Dask)                   (the intermediate)        the final store     the data
                                                                 + a write-once tag
```

1. **Ingest** builds three mosaics for the cell — one optical and one per radar orbit — from public
   catalogues. CPU work, and the only step that touches the outside world.
2. **Inference** reads those mosaics and runs the TESSERA encoder on a GPU, tile by tile, writing
   each result to a staging area in S3.
3. **Assembly** collects the staged tiles into the published store as whole shards and tags the
   cell, which is what marks it complete. The mosaics are then deleted; they are transient.
4. **Validation** re-opens the published cell, renders figures, and writes a verdict saying whether
   it is sound. It runs as its own flow and does not hold up the next cell (§5).

The rest of this document is how 1,008 of those are scheduled, what they cost, and what happens
when one fails.

---

## 1. Shape


```
   a naive run             ingest then inference     ~12 days     14 PB of mosaics at once
   the campaign             ingest alongside it       ~5.1 days    ~850 TB at once (ran at 9.97 PiB)
```

**~5.1 days is the campaign's wall clock.** It is ~60 cells of ingest feeding 2,500 GPU actors
across 10 clusters, with every year dispatched in one batch — the settings of §3, and the only
configuration this plan describes. The campaign is **GPU-bound**: ingest finishes its 1,008
zone-years in 4.2 days and the fleet needs 5.1 to consume them, so the schedule is
`307,854 GPU-hours ÷ 2,500 actors` and nothing about ingest moves it. §6 says why those numbers.

Two design properties get it there, and neither is an optimisation the campaign could drop.

**Ingest and inference are staged, not sequential.** Ingest builds a zone-year's mosaic on
Fargate; inference consumes it on GPU and the mosaic is deleted. They use different resource
pools, so overlapping them costs neither side. And because mosaics are transient, what is held at
once is `cells in flight × 14.12 TB` rather than the whole **14.04 PB** of mosaics the campaign
writes — counted object by object from S3 Inventory,
[`campaign-cost-model.md`](campaign-cost-model.md) §12c. Run sequentially, that full volume is held
at once and storage alone becomes a six-figure monthly bill instead of the transient line measured
at **$73,180** for the whole campaign (cost-model §12).

**The design property held; the number this paragraph predicts did not.** At 60 cells in flight the
arithmetic above gives ~850 TB resident, and the campaign peaked at **9.97 PiB — 13× that, or 795
cells' worth of mosaic resident at once** out of 1,008. Mosaics are deleted after *assembly*, not
after inference, and assembly is what this campaign was short of, so they accumulated instead of
draining. Staging still earned its keep — 9.97 PiB is well under the 14.04 PB a sequential run
would have held, and that gap is the whole benefit — but **this arithmetic sizes the floor, not the
exposure.** Size storage on how fast the *deletions* land, not on how many ingests are admitted.

> **The three stages are also UNGATED with respect to each other, and that was a measured
> correction** (PR #149, 2026-08-26). The campaign asked for 60 concurrent ingests and **ran 7**,
> with the configuration correct all along: the fleet-wide Prefect gate never engaged, because two
> *in-process* semaphores bound first and **both released their slot only after a cell's ASSEMBLY
> landed.** `_MosaicBudget` admitted ingest starts, so ingest throughput was set by assembly
> throughput; `zone_slots` admitted cells to the inference stream, so inference stalled once
> `look_ahead + 2` cells were awaiting assembly.
>
> Both were sized as a storage budget on the assumption that assembly is cheap — a docstring said
> 10–15% of inference wall time. **Measured on this campaign's first three assemblies it is ~1,380
> tiles/hour** (1,369 / 1,354 / 1,424, within 5% across three cells), which on a dense cell is a
> plausible per-cell critical path. **A gate released by assembly gates the slowest stage.** The
> storage rationale had lapsed independently: the flow ingests a whole cluster before requesting
> GPUs, so peak storage is a cluster's mosaics by design (ADR-011).
>
> So GPUs now wait for nothing but their own input: ingest runs each cluster's share of the ingest gate,
> inference admits without bound and waits on its chosen cell's mosaic, and assembly runs one
> trailing thread per cluster that may lag arbitrarily far behind. A failed cell keeps its mosaic
> for staged resume and is counted, and on reaching `max_retained_failures` the feeder logs
> `FAILURE CAP EXCEEDED`, stops admitting, and finishes its in-flight work — it does not tear the
> fill down, because ending a fill spends its Ray cluster and every actor on it. The price of
> decoupling is an assembly backlog, which is the cheap direction to fail.
>
> **That cap is a ceiling against a systematic fault, not a bound on retained mosaics.** The feeder
> checks it only before admitting, so when mosaics have already landed it can admit a whole
> cluster before any inference or assembly failure is reported — the cap observes zero, and more
> than `look_ahead + 2` mosaics are retained. **Do not size retained-mosaic exposure to the
> configured value.** This was reviewed twice as a P1 and declined both times: the alternatives are
> an admission bound released by inference, which is exactly the coupling this change removes, or
> halting at the cap, which would destroy inference throughput that is wanted. A run that infers
> everything and fails everything is an acceptable outcome — the staged tiles are kept and a re-run
> assembles from staging. Assembly's own margin against the next cell's inference is in
> [`../storage/writing-to-the-global-store.md`](../storage/writing-to-the-global-store.md) §1.

**Every year is dispatched in one batch** (`overlap_years=true`), **so there is no year barrier.**
A cluster works a multi-year zone list, which makes the makespan `total work ÷ cells` rather than
`max(longest zone, work ÷ cells)` *per year*. That is what lets cell count and GPU quota buy wall
clock at all: with the barrier, cells stop helping at about 45 and no quota purchase moves the date.
It also costs 10 `ray up` cycles instead of 90, worth ~$8,000 of the ramp line — a saving, not the
reason; the schedule is the reason.

Within that, work is organised as **10 long-lived Ray clusters**, each owning a set of UTM zones
and streaming them through one persistent set of 250 GPU actors. A cluster pays `ray up` and model
load once for its whole set, rather than once per zone-year.

```
   campaign
   └── 10 clusters x 250 actors, each opening on one of the 10 densest zones
       ├── cluster 1 ── 35N 2017…2025 → 12S 2017…2025 → 04N …   (densest zone first)
       ├── cluster 2 ── 38N 2017…2025 → …
       └── … every requested year dispatched as one batch
```

> **Why running years together is safe.** Concurrent zone-years cannot collide in the data:
> different groups rebase cleanly, and even two years of the same zone write strictly disjoint
> objects, because every chunk and shard is 1 in the time dimension.
>
> No zone-disjointness scheduler is needed: **the partition is over zones**, so a zone's every
> year lands in one cluster, where assemblies serialize on that cluster's single trailing
> thread. That is also what bounds concurrent assembly memory to one cluster's worth.
>
> **Each cell carries its own year.** The months to read travel with the work item rather than
> with the GPU actor, which is built once and reused for every cell that passes through it. That
> is what lets one cluster mix years at all: without it, a 2019 cell handed to an actor set up for
> 2025 would be embedded over the wrong twelve months, and nothing would have said so.

---

## 2. What comes out — the store a downstream user opens

**One Icechunk repository, 120 UTM-zone groups, 9 annual timesteps, a 128-dimensional
embedding per 10 m pixel.** The seed creates 120 zone groups, of which about 112 hold land, and
the whole store is 0.9–1.8 PB. Read-only consumers need `icechunk` plus `zarr`
(v3); beyond that it is ordinary Zarr with named dimensions and coordinate arrays, so `xarray`
opens it with no custom reader.

**It is published to AWS Open Data, at `s3://tessera-embeddings/v1.1/dclimate.icechunk`.** Not to a
bucket of ours: AWS Open Data carries the storage cost of the finished dataset and serves it
publicly. Two things a reader should know about that address. **The suffix says what the format is**:
an Icechunk repository, opened with `icechunk.Repository.open` rather than `xr.open_zarr` — which is
why it is not named `.zarr` like the bucket's other resident, `v1.1/cambridge.zarr`, a genuine plain
Zarr v3 hierarchy. That also leaves `.zarr` free for the Zarr v3 translation Cambridge intends to
publish from this data. And only the published store lives there: mosaics, ROI masks, staged tiles,
figures and verdicts stay in our own buckets, because they are working state.

**A second published prefix sits beside the store, `v1.1/dclimate.registry/`**, holding the index a
client reads to learn what the store contains without opening it. It is a sibling rather than a folder
inside the store because Icechunk owns every key under its own prefix — its garbage collection
enumerates that prefix and reconciles it against its own manifests, so a foreign file in there is at
best unrecognised and at worst collected. The prefix is named in the access request because it has to
be in the bucket policy, and renaming it later means asking Cambridge twice.

**What the registry contains is settled and built** (2026-08-19): a Parquet dataset of one row per
2048-pixel tile per year, under `runs/zone=<Z>/year=<Y>/<run_id>.parquet`, written as each cell
lands. Each row carries its WGS84 bounding box, whether the tile holds embeddings, how much of its
land the depth rule removed and for which reason, how deep the pixels that fell short actually got,
the depth rule they were judged against, whether radar reached the tile at all, and the build that
produced the judgement. Verified against two live cells. The schema, the decisions behind it, and the
five defects the first live runs exposed are in
[`../storage/writing-to-the-global-store.md`](../storage/writing-to-the-global-store.md) §6; the reader-facing
notes — WGS84, the antimeridian convention, and stating the schema on a whole-dataset read — are in
the access request itself.

```
s3://tessera-embeddings/v1.1/dclimate.icechunk     ← one repository, branch `main`
├── (root attrs)  geoemb:dimensions=128, geoemb:data_type=int8, geoemb:gsd=10.0,
│                 geoemb:model=<encoder URL>, spatial_layout=utm_zones
├── 01N/                                       ← one group per UTM zone, 120 of them
│   ├── embeddings      (time, northing, easting, band)  int8     ← the payload
│   ├── scales          (time, northing, easting)        float32  ← the dequantizer
│   ├── s2_obs_count    (time, northing, easting)        uint16   ← optical depth
│   ├── s1_asc_obs_count / s1_desc_obs_count             uint16   ← radar depth, per orbit
│   ├── time (9) · time_bnds (9,2) · northing · easting · band    ← coordinates
│   └── (zone attrs)  crs=EPSG:32601, years_complete=[…], runs={…},
│                     time_convention=calendar_year, proj:* / spatial:*
├── 02N/  …
└── 60S/
```

**Grid.** Each zone group is its own UTM CRS on a fixed 10 m grid, snapped to the 2048-px shard
pitch, so a zone is about **933,888 × 67,584 px** (~63 Gpx per year, pole to pole and
across the 6° zone). `northing`/`easting` are coordinate arrays in projected metres, holding pixel CENTRES, and the
affine transform is on the group as `spatial:transform`, whose origin is the outer CORNER of the
first pixel — half a pixel apart, per the convention. Nothing is reprojected or mosaicked
across zones: **a study area crossing a zone boundary reads two groups** and is the consumer's
join. Zones overlap slightly, which is what makes that join possible.

**Time is exactly nine calendar years**, 2017–2025, one slot each. A `time` point is Jan 1 of its
year, and `time_bnds` states the real half-open interval, because the slot holds a whole Jan–Dec
window rather than an instant. The axis is fixed at seeding: nothing appends years.

### The one thing every reader must do

`embeddings` is int8 and meaningless on its own. The real value is `embeddings * scales`, broadcast
over the band axis. There is one scale per **pixel**, taken as that pixel's largest absolute value,
so each pixel's largest dimension sits on the ±127 rail.

```python
import icechunk, xarray as xr

repo    = icechunk.Repository.open(icechunk.s3_storage(bucket=..., prefix=...))
session = repo.readonly_session(branch="main")          # or snapshot_id=<a tag's snapshot>
ds      = xr.open_zarr(session.store, group="33N", consolidated=False, chunks=None)

# One pixel's 128-d vector, dequantized. Two small reads, one chunk each.
px = ds.isel(time=8, northing=500_000, easting=30_000)
vector = px.embeddings.astype("float32") * px.scales                 # (band: 128)

# A 2048-px tile for one year, dequantized in one expression.
tile = ds.isel(time=8, northing=slice(0, 2048), easting=slice(0, 2048))
values = tile.embeddings.astype("float32") * tile.scales             # broadcasts over band
```

`scales` is **NaN wherever no embedding exists**: ocean, a tile with no valid observation all year,
an unfilled year. That NaN is the authoritative "no data" mask: multiplying through it
propagates, so a consumer who dequantizes never silently reads fill as zero. (`embeddings`
itself fills with 0, which is a legal value; the counts fill with 0, which is a legal count.
`scales` is the only one whose fill cannot be mistaken for data.)

### The effective API — what is cheap and what is not

Chunking decides this, and it was chosen for the per-pixel case:

| read | cost |
|---|---|
| one pixel's full 128-d vector | **one object.** The band axis is never split, so a vector is never assembled from parts |
| a 256-px chunk, all bands | one object, ~8 MB logical |
| a 2048-px tile, one year | 64 objects — a shard, which is also the unit inference wrote |
| the same pixel across 9 years | **9 objects.** Every chunk is 1 in time, so a time series costs one read per year |
| a whole zone-year | ~15,000 shards, most of which do not exist (see below) |

**Most of the grid has no objects behind it at all.** A zone is mostly ocean and nothing is written there;
Zarr v3 omits an all-fill shard entirely, so most of the grid has no objects behind it and
reads return fill. This is why the store is 0.9–1.8 PB rather than the 8.5 PB its logical
extent implies. It also means **"no object" and "no data" are the same thing** at the pixel
level, and a consumer cannot tell ocean from a tile that yielded nothing. The provenance below is what
answers that.

### How a consumer knows what is actually there

Three records, in increasing detail:

1. **`years_complete`** on each zone group — the years that finished. A year absent from this
   list may hold partial data and should not be read as published.
2. **A tag per landed cell**, `zone-<ZONE>-<YEAR>`, pinning the snapshot that cell landed in.
   Tags are write-once, so a tag is a permanent, reproducible handle:
   `repo.readonly_session(snapshot_id=repo.lookup_tag("zone-33N-2025"))` reads that cell exactly
   as it was published, regardless of what landed afterwards.
3. **`runs`** in the zone group `attrs`, one entry per year: the run id, when it was assembled, its
   shard commit and the runs a refill replaced (for fills since v1.1), the input window it was built over, which live tiles produced no data at all
   (`optical_skips` — this is what separates ocean from a tile that yielded nothing), and the
   observation-depth summary (`s1_free_pct`, `s1_thin_pct`, `s2_thin_pct`).

**`optical_skips` is a real coverage record, not a diagnostic.** Skipped tiles are deterministic
and spatially clustered: independent fills of the same cell produce byte-identical skip sets. They
publish as fill, and so does ocean. So the store records them per year, and
**what ships with the data should say so** — alongside the 6.8% of pixel-years embedded without
radar, which is the other thing a reader cannot infer from the pixels (§6).

Alongside the data, each published cell has **figures** under `windows/<zone>/` and a
**machine-readable verdict** under `verdicts/<zone>/` in the same bucket. The figures are a
coverage map, sampled native-resolution windows and the per-dimension distributions; the verdict
holds the checks of §5 with the cell's own optical depth. They are separate prefixes because the
figures are looked at and the verdict is read by programs, and one folder holding both makes every
consumer of either wade through the other. The figures are the fastest way to see what a cell looks
like before reading a terabyte of it.

> **One thing a downstream reader will notice and should not chase.** The observation counts
> step at MGRS tile edges, because neighbouring tiles keep different date sets after cloud
> screening. The embeddings built from those dates show no matching discontinuity, which is
> checked per cell (§5) — it is an upstream property of the imagery, not a seam in our grid.

---

## 3. Settings

These are the values to run. **★ marks the five that differ from the shipped defaults**, which is
exactly the set an operator has to pass explicitly; everything else is already the default. The first
row is the exception and carries no star deliberately: the published store is not a parameter at all —
it is a property of the production account's paths, so it cannot be passed, mistyped or omitted. It
is in this table because it is the most consequential value in it.

> **BOTH FLEET SHAPES ARE SUPPORTED AND THE CHOICE IS FREE.** These defaults are **10 clusters
> of 250 actors**; **25 clusters of 100** is equally valid, and the campaign ran both — the
> dispatches up to 2026-09-08 on the first and the 2026-09-09 relaunch on the second.
>
> **It barely changes the cost.** The bill is dominated by total card-hours times price, and
> splitting a given actor total across more or fewer clusters moves neither term. The one term it
> does move is the Ray head node each cluster carries: fifteen extra `m5.2xlarge` at $0.384 an hour
> over a campaign this long is on the order of **$2,000 against $828,364**, about 0.2%. §12's
> figures are shape-independent at that tolerance, and not exactly.
>
> **It does change the assembly crossover**, which is per cluster: a cluster's single assembly
> thread does not speed up as its actor count rises. **There is no single ceiling.** The crossover
> is a function of the assembly POOL WIDTH *and* of which cell's inference rate the assembly rate
> is divided by, and the two available inference figures are 2.5× apart — so at the shipped 16
> workers it lands anywhere from **158 to 394 actors**. **250 sits inside that range, so nothing
> measured says which side of the line a 250-actor cluster runs on**; the only matched pair of
> measurements, both from 48N-2017, puts it on the safe side. **100 actors is under every
> crossover on every basis**, which is the one statement that needs no argument, and widening the
> pool raises the crossover on every basis — that one mechanically, since more workers cannot slow
> a fixed cell down, but NOT by a measured factor: the 16- and 32-worker assembly rates are
> themselves from different cells. Arithmetic in `campaign-cost-model.md` §6c and
> `scripts/scoping/gpu_starvation.py`; outturn in §12.

| parameter | value | why |
|---|---|---|
| **published store** | **`s3://tessera-embeddings/v1.1/dclimate.icechunk`** | the AWS Open Data bucket, not ours — it carries the storage cost and serves the dataset publicly. Set as `BucketPaths.global_store_uri` on the PROD account's paths, so it is a property of the account rather than a parameter an operator can get wrong. Every producer and consumer of the store reads it from that one method, and no dev or branch deployment carries it, so nothing but production can reach the public bucket |
| **`max_parallel_clusters`** | **10** ★ — **also run at 25** | 10 x 250 actors reaches the full 2,500-actor quota, and each cluster opens on one of the 10 densest zones; balance holds to ~16. **There is no single assembly ceiling — see the note above the table. 25 clusters is the other supported shape, chosen so a cluster that finishes early releases quota the survivors climb into; it costs the same to within about 0.2%, the difference being one Ray head node per cluster** |
| **`max_parallel_ingest`** | **60** ★ | fleet-wide cap on simultaneous zone-ingests. With every year in one batch the ingest knee is gone, so this is set by quota and by what the GPU fleet can absorb (§6). Any value divides: each cluster runs its exact share of the live limit (61 over 10 is one cluster at 7 and nine at 6), so the shares sum to the cap; keep it at or above the cluster count. Now the flow DEFAULT, so it needs no passing |
| `max_dispatch_rounds` | 2 | **The outer recovery.** How many times the campaign re-dispatches whatever is still missing — rounds, not a per-zone budget. It is the only thing that recovers a child run that DIED, since a killed or cancelled run takes its own retry counter with it (§8) |
| `immediate_refill` | `true` | **On by default since 2026-12-14**, after the v2 restart of 2026-12-11 ran with it off: a cluster aborting there would have parked roughly 73 of its 84 zone-years until every other cluster finished. A dispatch round is a barrier — it collects every cluster's outcome before re-reading the store — so a cluster that dies early makes its whole roster wait for the round's slowest sibling. On, a settled cluster's still-missing cells go straight back out into the slot it vacated, inheriting its ingest share so fleet width and cost do not move. Admitted only when the predecessor's terminal state shows its own writers stopped AND a settling delay has passed, so the asynchronous cancellation of its descendants has had time to take effect; the delay is derived from the confirmation budget the fill's own teardown already spends. A crash or a cancellation waits, because neither carries that proof and re-dispatching them automatically is what §8's write-fencing note is about. It admits, it does not RESERVE: nothing locks a cell, so a writer dispatched from outside the campaign is not excluded — the same residual the round's own re-dispatch has always carried, bounded by mosaic commits refusing a second writer rather than merging. Off is byte-for-byte the old barrier path (§8) |
| `hold_gpus_when_ingest_starved` | `true` | **Added 2026-12-14.** A cluster whose next zone-year is still ingesting keeps its whole GPU fleet idle until the mosaic lands, instead of winding down to one actor and asking again. In the v2 restart, cluster friendly-koala wound down for a 1 h 51 min ingest wait and then could not get its GPUs back: AWS refused g6e.xlarge and g7e.2xlarge for hours and it ran on 3 to 4 of its 55. Holding trades idle GPU hours for keeping capacity under the fleet-wide ceiling. `false` restores the wind-down, for jobs where capacity is plentiful ([`the-fleet-and-the-work-source.md`](../inference/the-fleet-and-the-work-source.md)) |
| `ingest_settings.max_workers` | 60 | S2 fleet width. Shortens each cell, and so the tail of the cluster holding the densest zone (§6) |
| `ingest_settings.s1_worker_fraction` | 0.22 | → 13 workers per S1 orbit at the recommended 60w, sized to finish inside S2 |
| `ingest_settings.batch_days` | 30 | S1 batch length |
| **`num_actors`** | **250** ★ — **also run at 100** | GPU actors per cluster. 10 clusters x 250 = the 2,500-actor quota, which is ~82% of what 60 cells of ingest can feed — under it by policy, so the fleet never idles (§6). **Either way this is a CEILING rather than a request: placement settled at a 1,307-card peak against a 2,500-card ask. At 100 per cluster the assembly crossover is not a constraint at either pool width. At 250 it is UNDETERMINED — see the note above the table: the shipped-width crossover lies between 158 and 394 actors depending on which cell's inference rate it is derived from, and 250 is inside that range** |
| `s1_orbit` | `"both"` | downgrades per zone when an orbit has no imagery. `"none"` is a *resolved* value, not a request: passing it in is refused, since it would defeat `require_s1` and publish optical-only embeddings that report success |
| `cleanup_mosaics` | `true` | **required** — the storage figure depends on it |
| `allow_partial_window` | `false` | a zone-year is a full calendar year or it fails |
| **`allow_s2_only`** | **`true`** ★ | On for the global campaign. A fifth of the land has no radar for 2022–24 (§6); without this those pixels produce nothing. Cambridge validated radar-free embeddings, which cleared ADR 013's blocking follow-up. Registered on the campaign's own deployments, so a global run gets it without anyone passing it — see the note below |
| `require_s1` | `false` | Also registered on the campaign's deployments. A global run never refuses a cell for having no radar; that option exists for an operator filling one named zone-year who wants to be told (§8) |
| **`optical_min_obs`** | **1** | **The one data-quality line.** Any pixel with a clear optical observation in the year is embedded; only a pixel with none is left empty, as the dataset leaves it under any rule. Stamped on the store's root when it is seeded and never moved. v1.1 was filled at 15; a targeted update with a lower line of its own embeds the rest in place, and each updated cell's update records state that line ([ADR 028](../decisions/028-embed-every-pixel-with-an-optical-observation.md)). Nothing about radar enters this decision |
| **`overlap_years`** | **`true`** ★ | every requested year dispatched as one batch, so a zone's later years overlap the inference of its earlier ones and the campaign boots 8 clusters rather than 72. Certified on six cells that each carry both radar orbits, including a same-zone year rollover inside one cluster |
| `attempts_per_cell_in_cluster` | 2 | **The cheap retry.** One more go at a failed cell on the GPU fleet that is still standing — the cell re-enters the live work stream, reusing its kept mosaic and staged tiles. Covers "the work failed but the machine is fine"; a dead run is `max_dispatch_rounds`' job (§8). The retry happens inside the live work stream precisely so that a retried cell does not rebuild a GPU fleet — `context_docs/inference/the-fleet-and-the-work-source.md` |
| `force_staging_reuse` | `false` | Escape hatch, and it cannot reach staging created without it: setting it changes the prefix, so it only preserves reuse between runs that both set it. To RESTART onto an earlier campaign's staged tiles, pass `staging_code_identity` (§8) |
| `staging_code_identity` | `""` | The restart lever. States the fingerprint's code component outright instead of deriving it, which is the only form that reaches an existing prefix. Copy the value from the driver's log of the campaign being resumed. Mutually exclusive with both rows around it (§8) |
| `force_staging_restage` | `""` | Any new token forces a fresh staging prefix, for a change the source hash cannot see (a dependency upgrade). Abandoning stale staged work is always safe, so unlike the row above this one is usable in production |
| leg retry wall-clock budget | **6 h** (`max_leg_wall_clock_s`) | **Ingest.** A zone-year's ingest is three legs (optical, plus one per radar orbit), and each retries on its own when a source misbehaves. This caps how long ONE leg may keep retrying, so a single stuck source cannot hold a whole zone (and the Dask fleet it is paying for) indefinitely. **Counted per leg**, from that leg's first try, so one slow leg cannot spend another's budget. Measured in time rather than tries because one try can itself take minutes. Nothing is lost when it fires: ingest commits date by date, so everything already fetched is kept, the cell goes back on the work list, and the next dispatch carries on from where it stopped — giving up early costs latency, not work. Six hours still clears three legs of the slowest dense zone |
| pause between leg tries | **30 s, doubling to a 2-minute ceiling** (`leg_retry_backoff_s`) | Deliberately short. A retry picks up from the dates already committed, so it costs only the work actually lost, and the campaign's pace depends on legs landing — a long pause leaves a GPU fleet waiting on a mosaic. The pause exists only to tell a momentary refusal from a permanent one, which does not take minutes; a failure no retry can fix waits not at all (§8) |
| Earth Search page size | 100 | Set per provider. This catalogue refuses some (area, window) pairs at 250 and answers the same query at 100 — see the note below |

The remaining gates are **Prefect global concurrency limits**, because clusters are separate flow
runs on separate machines and only a server-side gate can bound them together.

**There is no commits gate**, and none is to be added — see
[`../storage/writing-to-the-global-store.md`](../storage/writing-to-the-global-store.md) §5 for the
measurement and the commit-latency detector.

| gate | who creates it | if it is absent |
|---|---|---|
| `tessera-global-ingests` | **the campaign, at start.** `run_global_campaign` upserts it from `max_parallel_ingest`, so that parameter is the single place the number lives | nothing to fix. Absent is the expected state on an account no campaign has run on |
| `tessera-global-inference` | **the campaign, at start**, always at 1 | inference simply runs. It is a pause flag, not a cap, so its absence removes a lever rather than a limit |

So the ingest gate needs no pre-provisioning and **should not be created by hand**: a hand-set
value is overwritten by `max_parallel_ingest` at the next start, which reintroduces exactly the
drift the upsert exists to prevent. The registration script's asymmetry — a `--commit-limit` flag
and no ingest equivalent — is intentional, not an omission.

**Changing a gate while the campaign runs is a different matter, and it is the only way to throttle
or pause one in flight.** The campaign writes all three gates at start and never again, so a value
set by hand mid-campaign holds until the next campaign start. Raise `tessera-global-ingests` to
widen the intake or lower it to slow it (every fill ingests its exact share of the live value; a
raise lands within about a minute, a lowering as running cells finish), or set it to **zero to pause
ingest**; set `tessera-global-inference` to **zero to pause
inference** (§8). Change the parameter as well as the gate if a new width is meant to survive a
re-dispatch.

**The inference gate is read, not acquired**, which is why it can sit inside a dispatch loop: there
is no slot to hold, no lease to renew, and nothing to release if a process dies mid-pause. **Zero
means paused and any positive value means run** — the campaign writes 1 — so its number carries no
capacity meaning, and a read that fails is treated as "not paused" rather than stopping the
campaign.

> **Page size is a per-provider setting and must never become a rule.** A deterministic catalogue
> refusal — one that defeats the whole retry ladder, because retrying an unacceptable request
> cannot help — can be a page-size sensitivity rather than missing data or our own load: Earth
> Search answers a query at 100 items per page and refuses the same one at 250, while the adjacent
> year answers at 250. Raising it for CMR-STAC made that catalogue's 500s *worse*. Tune it against
> the provider in front of you.

---

## 4. Order

Zones are dealt to clusters **longest-processing-time first**, so each of the 10 clusters
opens on one of the 10 densest zones and totals land within 0.0% of each other. Within a
cluster, zones run densest to sparsest.

That ordering does two jobs, and it is **not** a barrier: a cluster requests GPUs
as soon as *any* mosaic in its opening window lands, not its densest one. Blocking on the
densest, which is also the slowest to ingest, idles a fleet about six hours per cluster-year with
finished mosaics already on disk. The ingest adapter's pool runs the cluster's share of the
ingest gate, the same width the flow primes at: at one cell wide a sibling queues behind the head
cell, which silently restores the barrier.

---

## 5. Validation — every cell is checked as it lands

**A cell is not finished when it is assembled. It is finished when it has been checked.** Each fill
dispatches one `validate-zone-year` run per cell the moment that cell is tagged, and **does not wait
for it**: cell N is checked while cell N+1 is still being inferred and assembled.

Three things follow from it being a separate flow rather than a step:

* **It is off the critical path entirely.** Nothing joins the validation run, so no GPU fleet waits on
  it and the campaign's throughput is untouched.
* **A failure is addressable.** One run per cell, named for the cell, so monitoring escalates a
  coordinate rather than a line buried in a multi-hour fill's log.
* **It runs on the ingestion image**, needing neither Ray nor a GPU, so the thing that judges the
  product does not inherit the inference image's release cadence.

**The cell is already tagged when the check runs, and it must be.** Withholding the tag until a
separate run agrees would make campaign progress depend on a run nothing joins — and a validation
that never ran would then look exactly like a cell that never landed. So the two facts get two
records: **the tag says the cell landed, the verdict says it is sound.** A blocking finding surfaces
as a failed validation run.

**Nothing is retried or reopened automatically.** A refill costs hours and real money, so remediation
is a decision. A failed cell stays published and flagged until someone makes it.

**Cost: about 3 minutes and under three cents on the densest cell** (8,714 shards), under a minute on
small ones. The full check runs, pixels included: coverage, placement, provenance, the input window,
seams, dimension health, the quantization invariant, and 10 native-resolution windows.

**What fails a cell**, in one line each: a shard written outside the land mask; a coverage
reconciliation that does not close; an input window with a month gap nothing accounts for; a completion
mark with no run record; an embedding seam median outside 0.80–1.25; a constant embedding dimension or
scale-setting shares far from 1.0.

**Four rules the campaign depends on:**

1. **A finding fails the cell, not the run.** One validation run per cell, so the campaign and every
   other cell keep moving.
2. **Monitoring can tell this error from any other.** It raises its own exception
   type, and the **cell validation** check is last in `campaign_health.py`'s list so its PROBLEM wins
   a verdict tie: a published-data defect outranks every throughput signal in §9.
3. **"Found a defect" and "could not run" are different.** A cell that cannot be read, or whose
   dispatch was lost, leaves **no verdict on file** — and monitoring reads published cells against the
   verdicts beside them, so such a cell reports as *unvalidated* rather than as fine. The absence is
   the record; the log line is not, because a log line does not survive retention.
4. **Figures go to `windows/<zone>/` and the verdict to `verdicts/<zone>/`** in the outputs
   bucket, and an **AI
   reviews the figures as part of the monitoring round** — 10 windows per cell, reporting named
   features and named artifacts plus plausible / cannot-tell / suspicious. Judged against that cell's
   own optical depth (published in the verdict as `s2_obs_mean`), because a noise-like window on a
   thin cell is the correct output. Suspicious **flags for a human, never blocks**.

Two readings that will appear constantly and are **not** defects: the observation-count arrays step at
tile edges on every cell (upstream of assembly, from cloud masking), and a **thin cell is not a broken
cell** — picture quality tracks optical depth and nothing else, which `OPTICAL_THIN_MAX_OBS` records
per pixel as a share of embedded area. Publish thin cells; label them.

**Cells marked empty are not validated.** Nothing was embedded, so every pixel-level check has no
subject; the coverage question that remains is settled by the fill's own `written + skipped == live`
reconciliation. All three consumers share one definition of the validated set, so the exclusion cannot
read as a missing verdict.

**A corrected cell needs a fresh tag name** — icechunk tags are write-once forever, so a refill can
never re-pin the canonical name (`yield-embeddings/scripts/reopen_zone_year.py`).

The whole design, its costs and its limits:
[`campaign-validation-and-monitoring.md`](campaign-validation-and-monitoring.md). A closing sweep over every
published cell runs once at the end, for final peace of mind rather than as a gate — it renders a
*second, differently sampled* set of windows so the inspectable total doubles. How the verdicts and
the figures reach a person, and which findings justify stopping the campaign rather than shelving the
zone: [`campaign-validation-and-monitoring.md`](campaign-validation-and-monitoring.md).

---

## 6. Sizing, cost, and the two things that actually bind

**Figures here are results, not derivations.** [`campaign-cost-model.md`](campaign-cost-model.md) is
the source of truth for every number and the arithmetic behind it; where the two disagree, the cost
model is right. This section says what to run and what it costs, and nothing more; the derivations
are one click away.

| | |
|---|---|
| Shape | all years in one batch, 60 cells × 60 workers, 10 clusters × 250 actors |
| Campaign total | **~$700,000** (ingest ~$121,000, inference ~$573,000, the rest ~$6,000) |
| Wall clock | **~5.1 days** |
| Basis | 2.36 × 10¹⁵ combined S2+S1 tokens — 1.363 × 10¹³ pixels at a measured, land-weighted **173 tokens/pixel** — at **2.127 M combined tok/sec** per worker |
| Idle burn | $0, from provisioning at 85% of matched |

**Quote combined tok/sec, never px/s and never optical tok/sec.** Pixels per second mixes machine
speed with geography, and an optical rate is a *different unit* — the mismatch that put the line 19%
wrong once already.

**The two things that actually bind**, which is why this section exists at all rather than being a
link:

**The GPU quota, not the money.** 2,500 GPUs is the ceiling and the fleet is sized to it; the budget
has margin the quota does not.

**The ingest line is under review UPWARD by up to 3×.** Measured velocity on three virgin zones came
in 2.7–4.0× slower than the fit that produced $121,000. If it holds, ingest stops being the cheap
half. It does not touch the inference line. This is the one figure that could still change the
answer — cost-model §4.

## 7. Before launch

1. **Quotas, both applied in prod (verified 2026-08-06).** Fargate **25,000 vCPU**, which
   covers the recommended shape with room to spare. **The quota was sized against 61 cells
   (22,692 vCPU); the operating point is 60** — see `max_parallel_ingest` in §3 for why the cap
   divides by the cluster count. The headroom is therefore slightly larger than these figures
   state, never smaller, so no quota conclusion below changes. G-and-VT **10,000 vCPU**, which is 2,500
   `g6e.xlarge` actors — the full fleet the recommended shape provisions. Neither is slack: 61
   cells provisions all 2,500 actors, so the two are matched exactly, with no slack.
   Read the applied value in the account before relying on either; the request history lags
   amendments to an open case.
2. **No gate to provision.** Commits are ungated
   ([`../storage/writing-to-the-global-store.md`](../storage/writing-to-the-global-store.md) §5),
   and the ingest gate is not a pre-launch item either: the
   campaign upserts it from `max_parallel_ingest` at start (§3).
3. **Coverage/land mask built** for all 120 zones, and its `registry_sha256` frozen. A
   mask rebuild mid-campaign invalidates every completed zone-year's fingerprint.
4. **Store seeded** — all zone groups, all 9 year slots, `geoemb:model` and `checkpoint_id`
   stamped. The seed is the only writer of the time axis. **It seeds the published location**
   (`s3://tessera-embeddings/v1.1/dclimate.icechunk`), so it cannot run until item 4b lands.
4b. **Write access to the AWS Open Data bucket** — the one prerequisite that is not ours to
   complete. The bucket is Cambridge's, and it grants our production runner role write, read, list,
   delete and multipart-abort on **two prefixes**, `v1.1/dclimate.icechunk/*` and
   `v1.1/dclimate.registry/*` (delete included, or Icechunk garbage collection cannot run and
   superseded manifests become permanent). We extend our own identity policy to match; until both
   halves exist, seeding fails with `403`. The request is written and ready to send:
   `yield-embeddings/context_docs/monitoring/open-data-access-request.md`. The registry's name and
   contents are settled (§2), so the request is ready as written.

   **What was actually granted differs from what was asked for, and our side is not wired for it
   (established 2026-08-19).** The request asked the bucket owner to name our runner role directly in
   their bucket policy. Instead they created a role in THEIR account,
   `TesseraDClimateWriterRole`, for us to assume — stricter, and better, but a different mechanism.
   Two things are missing on our side, and either one alone blocks every write:

   - `global-tessera-prod-runner-task` has **no `sts:AssumeRole` permission at all**, so it cannot
     assume that role. Its only grant on the published bucket is `PartnerDeliveryRead` —
     `s3:GetObject` and `s3:ListBucket`, no write, no delete.
   - The application picks credentials per *call site*, not per destination. The assumed role is
     scoped to the two published prefixes, so handing it to everything would break every read and
     write against our OWN buckets — mosaics, staging, land mask, ROI masks. The credentials have to
     be chosen from the destination URI, which is the same structural rule that stopped the registry
     landing beside the wrong store
     ([`../storage/writing-to-the-global-store.md`](../storage/writing-to-the-global-store.md) §6).

   Measured, not inferred: `DeleteObject` on `v1.1/dclimate.icechunk/` returns `AccessDenied`
   reproducibly while `ListObjectsV2` on the same prefix succeeds in the same breath — so it is a
   permissions boundary, not a transient fault. The consequence is that **the blocking marker in 4c
   cannot be removed yet either**; that deletion needs this grant working first.

   Still needed from the bucket owner: the role's full ARN (its account is not ours — the role does
   not exist in 190444052100 or 658132200637), and whether an `ExternalId` is required for the trust. **Treat the lead time as the
   schedule risk it is** — the code was a day and the access is somebody else's queue.
4c. **The published prefixes must be EMPTY before the seed, not merely granted.** As delivered on
   2026-08-18 both `v1.1/dclimate.icechunk/` and `v1.1/dclimate.registry/` hold a single zero-byte
   directory marker — the object a console "create folder" leaves behind. `Repository.create` refuses
   any prefix that is not clean, and **one zero-byte marker is enough**: measured against a
   disposable prefix in our own bucket on 2026-08-19, an empty prefix created fine and the same
   prefix holding only `.../marker-test.icechunk/` failed with *"repositories can only be created in
   clean prefixes"*. So the seed cannot run against `dclimate.icechunk` until that marker is deleted,
   and the deletion needs the write grant — the marker is the grant's first real use, not an
   afterthought.

   Only the **icechunk** marker blocks anything. The registry is a plain Parquet dataset with no
   such rule, so its marker is harmless and can stay.

   This is the same failure that cost 14 mosaic prefixes on 2026-08-18, which is why it is worth a
   numbered item rather than a footnote: it is deterministic, it repeats on every retry, and the
   error names the prefix rather than the cause.

5. **Model checkpoint staged** at `{inputs}/models/` and matching the seed.
6. **Deployments registered** for `ingest-zone-year`, the chained fill, and the campaign.
6b. **No leftover input locations** — `audit_mosaic_prefixes.py` (in yield-embeddings), which
   exits non-zero if any is found and can therefore gate the dispatch. A location holding files but
   no readable store cannot be written to, and every retry fails the same way, so the cell dies
   after its fleet has been paid for. Found before launch it costs one listing and one delete;
   found during the campaign it costs a cell. Twelve per cent of the dev account's locations were in
   that state on 2026-08-18, all of them the residue of a cleanup nobody checked afterwards — which
   is the real lesson, since a cleanup that silently did nothing looks exactly like one that worked.
   The tool prints the deletes rather than running them, and deliberately passes a location whose
   store merely will not open: that one may hold real data, and is a person's call.
7. **Nothing to prepare for petabyte scale on our own buckets — done.** S3 Inventory delivers daily on both prod
   buckets and the audit path is exercised against a real manifest. The published store's own
   inventory is Cambridge's to configure and is asked for as an optional part of item 4b; nothing
   blocks on it (§7b). What remains is the standing constraints of §7b, which are rules rather than
   tasks.
8. **A dense zone-year at 60 and 80 workers — NOT being run. Decided 2026-08-13: too expensive
   for the margin it would buy.** It would have confirmed that the densest zone behaves at 60
   workers the way the model says, and priced an 80-worker arm the plan does not depend on. What
   we accept by skipping it: the ingest figure of 4.18 days (§6) is a model evaluated on the
   densest zones rather than a measurement of them, and per-window cost is **not** constant across
   zones, so the error on the deepest cells is unquantified rather than small.

   **Why that is affordable.** The campaign is fleet-bound, not ingest-bound: 61 cells supply
   ingest at 81% of what 2,500 actors consume, so ingest running slower than modelled spends the
   buffer before it touches the date. The signal that the buffer is gone is the one monitoring
   watches most closely — the GPUs stop being kept busy (§9) — and it appears in the first hours
   of the campaign rather than at the end. The lever if it happens is `max_parallel_ingest`, which
   is raisable in flight.

**Prod's state:** the coverage mask is built, all 112 land-zone ROIs are exported, the campaign
deployment set is registered in its branch-scoped form, the crash-recovery automations are armed, the
Slack alerts are registered, the monitoring round's read permissions are deployed (§9), and the
Prefect server is sized correctly. ~~**The published store is not
seeded, and cannot be until write access to the Open Data bucket exists** (item 4b).~~

> **SUPERSEDED 2026-09-10: the store is seeded, written and readable.** Write access was granted,
> the campaign ran to completion, and the published store now holds 120 zone groups with 992 cells
> filled. Verified by reading it: `years_complete` on `33N` lists all nine years. The unfilled
> cells are early years over tiny or remote land. **No tile-year total is quoted here on purpose:
> the closing census belongs to `campaign-cost-model.md` (PR 148), and the figures this paragraph
> carried until 2026-09-11 were read off a live store mid-drain, so they undercounted.** Until 148
> lands, this paragraph and `corrections-register.md` are the record of the fact; 148 is the record
> of the numbers. **This paragraph is kept struck rather
> than deleted because it was quoted, in review of another change, as evidence that the dataset
> should not be advertised as readable.** The store that
had been seeded in prod's own bucket before the publish target changed was deleted on 2026-08-13
(847 objects, all metadata), so the only global store prod will ever hold is the published one.

**Operate prod from the branch, not from `main`.** Every prod deployment is the
`-global-tessera` form, and branch-scoped registration is the supported path until the global
code merges. The consequence worth knowing: management scripts that resolve a deployment by name
need `--branch global-tessera` on prod, and fail with a bare object-not-found without it.

### 7b. What petabyte scale actually constrains

**Neither bucket size nor object count is limited**, and the only object cap is 5 TB against
chunks of a few megabytes. Two things do bind, and neither is a filing:

**Request rate is per prefix, not per bucket** — roughly 3,500 writes and 5,500 reads per second
per partitioned prefix. S3 splits the keyspace as load rises, but reactively, and a `503
SlowDown` on **our own** bucket is that split not yet having happened. The store's chunk keys are
flat, single-level, high-entropy identifiers directly under one short prefix. That is the layout S3 partitions cleanly
and repeatedly; the anti-pattern is monotonic keys, which pile every write
on one end of the keyspace. **Splitting the store across buckets addresses none of this** — the
constraint is prefix rate, the key layout already answers it, and a split costs two stores to
keep consistent and a broken single-URI story for public release.

Distinguishing a `SlowDown` that is ours from one that belongs to a source bucket is what makes
this observable rather than alarming: the campaign absorbs upstream refusals continuously and by
design.

**The only ceiling we have actually hit is the delete path, and it is not a quota.** Per-prefix
request rate is a service characteristic: no Service Quotas entry, no case to file, nothing to
raise. Every own-bucket refusal observed so far was **bulk mosaic deletion** hitting the prefix
write rate — never ingest, inference or assembly. Two things make the campaign's own cleanup a
materially easier problem: it runs per cell under its own
`staging/<zone>/<year>/<run-id>/` prefix, so the traffic is distributed rather than concentrated,
and `s5cmd rm` **batches** — measured at 3,000 objects in 2.84 s with a single worker, which is
`DeleteObjects` taking up to 1,000 keys per request rather than one call per key. That was an
open question worth three orders of magnitude and it is closed. A throttled delete costs time,
not correctness; the one real harm is delete traffic contending with a live measurement.

**Every audit of the store reads S3 Inventory, never LIST.** A flat bucket of tens of millions of
objects makes `list_objects_v2` slow enough to time out, so completeness, orphan detection and the
coverage census all read the scheduled Parquet manifest — one read of a known object instead of a
walk. Both prod buckets are configured daily with size and storage class, and
`audit_inventory_vs_list.py` is the exercised path. **Do not write a new audit against LIST**: it
would be rewritten under pressure, at the worst possible moment.

**The published store is the exception, and it is not ours to configure.** Inventory is a property of
a bucket, so the store's own audit depends on Cambridge or AWS Open Data adding a configuration on
`tessera-embeddings` filtered to `v1.1/dclimate`, delivered to a bucket of ours. That ask is in the
access request (§4 of it) as optional, because nothing blocks on it: without it the store's
completeness audit falls back to LIST against hundreds of millions of objects, which is slow and paid
rather than impossible. Our own buckets — mosaics, staging, figures, verdicts — are unaffected.

**Three standing constraints on both buckets:**

* **Versioning stays OFF** With versioning on, deletes leave markers and prior
  versions, so mosaics deleted after consumption keep billing and the true footprint silently
  diverges from the intended one. The ~$3,000 storage figure depends on deletion actually
  reclaiming space. The published bucket is not one of ours; the versioning its owner can enable
  for the registry keeps the store prefix unversioned with a one-day lifecycle rule
  ([`registry-master.md`](../storage/registry-master.md)).
* **Verify a deletion by listing the prefix, never by an exit code.** One pass is not reliably
  complete: a run has reported a single error while leaving residue in three prefixes, two of them
  with no error at all.

> **Two populations, opposite retention policies. Do not let a statement about one reach the
> other.**
>
> **The embeddings store is permanent.** It is the deliverable, it is destined for AWS Open Data,
> and nothing deletes from it. This is also a second, independent reason not to split it across
> buckets: a published dataset wants one stable URI.
>
> **The mosaics are transient, and deleting them is what keeps the storage bill at $3,000.** `cleanup_mosaics=true` is
> required, not preferred — deleting each zone-year's optical and radar inputs once inference has
> consumed them is what makes storage a throughput cost of a few thousand dollars instead of a
> six-figure balance. Deletion is per-cell and continuous rather than a periodic bulk sweep, but
> it still removes millions of objects over a campaign, so the listing rule above stands.

---

## 8. Failure handling

**One rule underlies all of it: what has landed is read from the store, never from what a run
reported.** Every dispatch round re-derives the work list from the store's own completion state and
tags, so a run that reported success while quietly leaving cells unattempted does not end the
campaign, and a cell that landed is never redone. Everything below is either a retry scope, a guard
that refuses a write, or the list of what is left at the end.

### What happens when something fails

Read this as the escalation path: each row is handled at the cheapest level that can handle it, and
falls to the row below only if that fails too.

| what fails | what happens | where it retries | if it keeps failing |
|---|---|---|---|
| one copy of a date's imagery is unreadable | ingest steps down to another copy of the same date, from every stage that can hit it | in place | the date's ingest fails loudly — only *unreadable* sources fall back |
| one ingest leg misbehaves (optical, or either radar orbit) | the leg retries on its own, capped at 6 h of wall clock (§3) | in the leg | the cell's ingest fails with everything fetched so far committed |
| a cell's ingest | the cell is recorded as failed; its partial mosaic is kept | in the cluster: the dead input production is dropped and re-run | the next dispatch round resumes the mosaic date by date |
| a cell's planning, inference or assembly | the cell is recorded as failed; **its mosaic and staged tiles are kept for exactly this** | in the cluster, on the fleet that is already up — usually minutes | the next dispatch round |
| many cells at once (`look_ahead + 2` failures holding mosaics) | the cluster stops admitting new cells and winds down; the unstarted ones are recorded as never attempted | **not in the cluster** — admitting more work is what that cap exists to prevent | the next dispatch round |
| the fill run itself — crash, cancellation, lost host | nothing in-process survives it | nowhere | the next dispatch round, which is the **only** recovery from a dead run |
| a whole round achieves nothing | read as a deterministic failure — a gate, a fingerprint mismatch, an unseeded group | rounds stop early for that batch rather than buying another fleet | straight to the unfilled list |
| everything, to the end | | | the cell goes on the **unfilled list**. The campaign still **succeeds** — a handful of cells failing at this scale is an expected outcome, not a failed campaign — and prints the whole list at the end under a `WARNING` banner, as well as returning it as data. That list is the second wave's work |
| a published cell fails validation | the cell stays published, flagged, with its verdict on file | **never automatically** — a refill is a human decision (§5) | it is on the list a human works through (§9) |

**Nothing is deleted on failure.** A failed cell keeps its mosaic and its staged tiles, which is
what makes the retry cheap; the only thing a failure releases is its slot in the storage budget, so
that a run full of failures cannot deadlock its own feeder.

**No ingest flow carries a Prefect-level retry — and you lose no visibility by that.** Prefect can
retry a flow run itself: on failure it puts the *same* run back to `AwaitingRetry` and runs its
function again, keeping one run record. We deliberately do not use that here, and the retries are
the campaign's own instead. Two reasons:

* **A Prefect retry re-enters a flow whose world has moved on.** An ingest run holds a Dask cluster
  and a slot in the fleet-wide ingest gate. When the run's process dies, both are gone — the
  cluster is torn down by the teardown hook and the gate slot's lease expires within about five
  minutes. Re-running the same function in the same run would rebuild a cluster nobody accounted
  for and proceed ungated, which is exactly what the fleet-wide cap exists to prevent.
* **The campaign's own retry re-decides what to do.** A Prefect retry repeats the same call with
  the same arguments. The driver instead re-reads the store, so a cell that landed in the meantime
  is not repeated, a cell that turned out empty is dropped, and the remaining cells are
  re-partitioned across clusters.

**Every attempt is a first-class Prefect flow run, so the UI shows more than a retry would, not
less.** A retried run collapses its attempts into one record; here each attempt is its own run with
its own name, id, logs and duration, all linked to the campaign run that dispatched it and tagged
with the cell. The failed attempt stays visible as FAILED rather than being overwritten by the
attempt that succeeded — which is what you want when the question is "how many times did 34N need
before it landed". The one thing to know is that a retry is a *different* run, so following one
cell across its attempts is not a matter of opening one run. Every child carries a tag naming the
campaign run that dispatched it, and the cell itself is in the run's **parameters** and in its log
lines — which is how `campaign_health.py` attributes work to cells, and the same route a person or
an agent has to take.

### What you can do to a campaign that is already running

Three levers, and it is worth knowing which one does what before needing them at 3 a.m.

| lever | how | what it does |
|---|---|---|
| **throttle** | lower `tessera-global-ingests` | fewer cells ingest at once. Work queues; nothing fails |
| **pause ingest** | set `tessera-global-ingests` to **0** | no new cell starts ingesting. Ingests in flight finish |
| **pause inference** | set `tessera-global-inference` to **0** | no new cell starts inferring. Each cluster finishes and lands the chunks it has already queued, keeps its actors, and waits |
| **stop** | cancel the runs — **tasks first** | the only thing that stops the spend. Cancel the campaign driver and its fills, and cancel the underlying tasks before stopping infrastructure, or runs sit in `CANCELLING` forever and look live to every guard |

```bash
prefect global-concurrency-limit update tessera-global-inference --limit 0  # pause inference
prefect global-concurrency-limit update tessera-global-ingests   --limit 0  # pause ingest
prefect global-concurrency-limit update tessera-global-inference --limit 1  # resume
prefect global-concurrency-limit update tessera-global-ingests   --limit 60 # resume
```

**Which one to reach for.** Pausing **inference** is the one that stops embeddings being
written, so it is the lever for "something about the output looks wrong". Pausing **ingest**
stops mosaics being built, which is the lever for "stop spending on inputs". Zero both to wind
the campaign down to the cells already in flight. The two are independent, and a campaign start
resets both to their running values, so a pause cannot be inherited by the next run.

**A pause does not stop the meter.** A cluster holds its GPU fleet for its whole multi-cell walk,
so a paused stream finishes its current cell and then idles at full width — the fleet is still
billed. Pausing buys time to decide without losing work; it is not a way to sit still cheaply.

**Never *deactivate* a gate to hold work back.** An inactive limit grants slots to everyone, so the
work it was throttling runs unthrottled — the opposite of the intent, and silent. That is true of
the inference gate too: it reads an inactive gate as running, so deactivating it un-pauses.

**The gates hold, they do not fail.** The server refuses a request for more slots than a limit
holds, and that refusal is not retried — so the two capacity gates wait on a zero limit and log
it, which is what makes zero a pause rather than a way to lose cells. A gate that does not
*exist* fails immediately, and must. The inference gate works differently by design — it is
**read** rather than acquired, so it holds no slot and needs no lease, and a read that fails
answers "not paused" so that a wobbly API can never stop the campaign working.

### The three retry scopes, and why they are three

| scope | setting | what it retries | what only it can fix |
|---|---|---|---|
| inside one **leg** | `max_leg_wall_clock_s` (6 h) | one of a cell's three imagery streams — optical, radar ascending, radar descending — inside the ingest that is already running | a stuck or flaky source, without failing the whole cell |
| inside one **cluster** | `attempts_per_cell_in_cluster` (2, so one retry) | one cell, re-admitted to the live work stream on the GPU fleet that is still standing | a cell that failed while its machinery is fine and its inputs are still on disk |
| across **dispatch rounds** | `max_dispatch_rounds` (2) | the whole missing work list, as brand-new flow runs | a run that is **gone** — nothing inside a dead process can retry anything |
| within **one round** | `immediate_refill` (on by default) | one settled cluster's still-missing cells, at once, in the slot it vacated | the WAIT itself — a roster that would otherwise sit behind the round's slowest sibling. It fixes latency, not a failure class: what it retries is what the next round would have retried anyway |

**A "leg" is one of the three imagery streams a cell needs.** Every cell is ingested as three
independent legs — Sentinel-2 optical, Sentinel-1 radar ascending, Sentinel-1 radar descending —
and each retries on its own when a source misbehaves. The 6-hour budget caps how long one leg may
keep retrying, so a single stuck source cannot hold the cell, or the Dask fleet it is paying for,
indefinitely.

**Independently means the legs do not wait for each other.** Each leg re-runs on its own clock,
after the short pause in §3. Holding a failed leg until all three had settled would put the wait
for the slowest leg onto the cell's own critical path — a radar leg that fails a minute in would
sit idle behind an optical leg with an hour still to go — and since a cell cannot begin inference
until all three have landed, that wait buys nothing.

**A failure no re-run can fix stops at once**, rather than spending the budget proving it. The clearest
case is a leftover location that a fresh store cannot be created in: its contents decide the error,
so every try returns the same one. One zone spent three tries re-reading the same twenty orphaned
files this way and learned nothing after the first. Two consequences follow, and they are opposite
on purpose: such a failure ends that leg immediately, and it also stops the *other* legs starting
further tries, because the cell can no longer succeed and each try holds a fleet. What it never does
is interrupt a leg already running — that leg's committed dates are useful to the next dispatch, and
cutting a write short is how a location becomes leftover in the first place.

**A "dispatch round" means the campaign starts the work again from scratch, as new flow runs.**
This is the part worth being precise about, because it is not a resumption of anything. At the end
of a round the driver re-reads the *store* to see which cells are still missing, groups them into
clusters again, and calls `run_deployment` for each — so what appears in Prefect is a **new fill
run**, with a new name and a new id, submitted to the work pool like any other and queued behind
whatever is already there. It is not the failed run resuming, and the failed run stays failed and
visible. What makes that cheap rather than wasteful is that the new run inherits everything already
on disk: committed mosaic dates, staged inference tiles, and completed cells, none of which are
recomputed (see "When a re-run is free" below).

At the shipped two rounds, the second round is the last whatever it achieves, so the
no-progress stop above only bites if that setting is ever raised.

They are separate settings because they are separate units, and one knob for two of them would
change both meanings at once. The in-cluster scope earns its keep because the driver's unit is a
whole dispatch: without it, a cell failing early in a multi-year list would wait for every cluster
to finish that list before being tried again.

**Cancelling a run takes effect after a delay, so a replacement must wait for it.** Prefect marks a
run as cancelling and a worker acts on it seconds later, during which the old run can still be
writing. A retry therefore waits for the old run to actually stop, and abandons the retry if it has
not stopped within five minutes. Losing a recoverable cell is the cheaper mistake: two runs writing
one mosaic produce a mosaic nothing downstream can detect as broken.

### The guards — what stops a resume or a restart from mixing data

Every one of these refuses a write rather than warning about it. They are what make "just re-run
it" safe.

| guard | what it refuses | what it would otherwise let through |
|---|---|---|
| **write-once zone-year tag** | re-publishing a cell that already landed; both fill paths refuse a complete cell | two versions of one cell, with the tag pointing at whichever won |
| **atomic date commits** | a half-written date existing at all | Icechunk commits a date's pixels and its time slot together, so a date present is complete and a date absent was never started. Without that, resume would have to distrust everything already there, and restarting from scratch would be the only safe option |
| **mosaic manifest identity** (`ConfigMismatchError`) | appending to a mosaic built under a different land mask, coverage threshold, orbit, pixel policy or ingest code — this is also what makes a changed parameter raise instead of continuing | one store holding dates built two different ways, indistinguishable afterwards |
| **completion marker validated in its own pass** | marking a mosaic finished when its recorded identity disagrees with the running code | a resume that appends nothing — every date already present — silently blessing a store built under different rules, after which every later run skips the cell |
| **absent-means-off fields** | a run with `allow_s2_only` on passing against a store that predates the field | both pixel policies mixed in one store, which is the exact append the field exists to prevent |
| **seeded model check** | filling a store seeded for a different encoder or checkpoint | embeddings from a new encoder under a root advertising the old one |
| **reflectance offset read from the copy actually opened** | taking the offset from the catalogue query instead | copies of one date can carry different processing baselines, and the baseline sets that offset, so the wrong constant would shift a whole date's values with nothing to show for it |
| **staged-tile completion marker** | assembling a tile whose upload was interrupted | a tile is many objects with no atomic commit, so its missing pieces read back as *fill values*, not as an error — holes that look like data |
| **staging fingerprint** | reusing staged tiles a different configuration or a different inference build produced | one cell assembled from two versions of the model's output |
| **frozen land-mask `registry_sha256`** | a mask rebuilt mid-campaign | every completed cell's identity invalidated at once, and no way to tell which side of the rebuild a cell came from |

**Guarded at assembly: the workers' library stack.** The code identity hashes our source, not
PyTorch or CUDA, so the stack (model, checkpoint, PyTorch, CUDA) has its own record
([ADR 025](../decisions/025-library-upgrades-ship-on-measured-usability-at-a-store-boundary.md)
rule 2). Each staging run records the stack its workers ran and refuses a worker on another, the
store's first write stamps PyTorch and CUDA on the root as `inference_stack` beside its model and
checkpoint, and assembly refuses a run from any other, a resume after a switch included. There is no
override flag. A stack still changes only between fills, and a store begun on one is finished on
it by naming that stack's worker image: the Ray flows pick it from the run's model through
`ami_ssm_name_by_model`, which the deployments set to the 2.5.1 image for v1.1, and refuse a v1.1
run without that entry. Every published year, 2017–2025, was inferred on **PyTorch 2.5.1 with CUDA
12.1**, and v1.1 stays on it while v2 moves to 2.14.1. The published store predates the record, so
its next update stamps it. Record each later switch here, with its date and worker image.

### When a re-run is free

A fresh campaign run recomputes nothing already done. Completed work is filtered at four
independent levels, each cheaper than the one below it:

1. **the work list** — the store's completion state and tags decide what is dispatched at all;
2. **the per-zone ingest marker** — a finished mosaic is not re-ingested;
3. **date-level resume inside ingest** — a partial mosaic continues from the first missing date;
4. **staged-tile resume inside inference** — finished tiles are not re-inferred.

Nothing has to be cleaned up by hand first: an interrupted staged tile is re-inferred and
overwritten. Two exceptions: a **changed parameter** raises rather than silently mixing
configurations, and a change to the **inference code** invalidates staged tiles, because the tiles
are what that code produced.

Two consequences of how recovery actually behaves, both of which remove work rather than add it. A
fill's terminal hook tears down its GPU fleet even when the flow body is killed outright, skipping
every `finally` — so a leaked Ray fleet is not an event to plan around. And nothing gates commits,
so a whole cluster dying leaves no slot behind to release.

> **Staged work is reused only when the run would produce the same tiles.** A run's staging prefix
> is derived from the inputs, the parameters and the inference source, so a re-run reuses tiles only
> when all three match. The code component is the inference source alone, so an orchestration or
> ingest fix reuses staging rather than abandoning it.
>
> **To RESTART a campaign onto the tiles it already staged, pass `staging_code_identity`**, copied
> from the driver's log of the run being resumed (it announces the value once, and once the
> inference source or the code tarball moves it cannot be recomputed). To resume one specific
> prefix for one cell, `fill-zone-year`'s explicit `run_id` still does that.
>
> **`run_id` is a per-cell lever and does not restart a campaign**: a driver derives its
> children's run ids, so there is no way to point one at its own staged work with `run_id` alone.
> The distinction is DERIVED versus STATED — both `force_staging_*` knobs
> compute the identity from the code in front of them, and no computation over changed code
> reproduces the identity that changed code replaced. The three are mutually exclusive and a run
> passing more than one is refused at preflight. None of them relaxes a gate on the published store.
>
> **Judge it the way `force_staging_reuse` is judged**: only for a change that cannot alter what a
> staged tile CONTAINS. Orchestration, scheduling, timeouts and preflight gates qualify; the model,
> the checkpoint and the pixel maths never do. What makes the case common is that the fingerprint
> covers the whole inference closure and, wherever `code_bucket` is set, the code tarball's ETag as
> well — so an orchestration fix and a re-upload each abandon every staged tile.
>
> **A change inside that fingerprint's import closure has a landing window.** It moves the
> fingerprint, so a mosaic caught mid-append refuses its next append and needs its interrupted store
> deleted by hand. `config/providers.py` and the ingest query modules are inside the closure, so
> anything touching the query, the collections or the provider settings is a between-campaigns
> change — land it only when nothing is mid-ingest: no ingest runner and no fleet up, only the
> Prefect worker service.
>
> The mechanism, the three guard properties that have each had a hole in them, and the full set of
> resume levers: [`../storage/staging-identity-and-resume.md`](../storage/staging-identity-and-resume.md).

---

## 9. Campaign monitoring

**Two things watch the campaign, and neither substitutes for the other.** Server-side Prefect
automations post the instant the orchestrator sees a run die — fast, and lossy by measurement, since
the event broker drops events under load and cannot fire when the server itself is the unwell thing.
So the reliable half is a poll: **`campaign-watch`, a flow on a five-minute cron** that runs
`campaign_health.py`, remembers what it has already said, and posts what is new to
`#alerts-global-tessera`. It grades nothing while the campaign is not running, publishes a record of
every round to `monitoring/` in the outputs bucket, and mutates nothing. Full design and posting
rules: [`campaign-validation-and-monitoring.md`](campaign-validation-and-monitoring.md).

**The round runs inside the account it is grading**, which is what makes it trustworthy and is also
why it needed permissions nothing in-account had ever asked for: CloudWatch Logs Insights, CloudWatch
metrics, Service Quotas and Cost Explorer. Those are granted to the runner task role by the
`ObservabilityReads` and `ObservabilityStartQuery` statements in `processing_infra.py`, deployed and
verified in both accounts. The failure mode if a grant is ever missing is visible rather than silent:
that check alone reports `DID NOT RUN` with the exception type, the rest of the checklist continues,
and the round posts — so a permissions gap reads as a permissions gap and not as a healthy campaign.

The signals below are what those two paths are watching for.

| signal | why it matters |
|---|---|
| **Mosaic backlog** (completed, not yet inferred) | the $3,000 storage figure assumes prompt deletion; a four-week backlog is ~400 TB and ~$9,200/month, and sooner a bucket-capacity problem |
| **How busy the GPUs are** | the whole of §6 rests on a fleet that stays busy; below about 80% busy it is being paid for idling. `campaign_health.py` reports it as "GPUs kept busy" |
| **Cells actually running** vs the cap | the ingest gate is fleet-wide and the campaign sets it from `max_parallel_ingest`, so it cannot be missing — but if that parameter is too low nothing complains, and the fleet simply runs narrow |
| **Zones failing twice** | the retry loop stops on no-progress; these need a human |
| **Coverage-gate rejection rate** | 365 dates per zone-year is measured on three zones; heavy rejection changes both time and cost |
| **A cell that failed validation** (§5) | the highest-priority signal here, and the only one about the product rather than the machinery. The cell stays published and flagged — nothing retries it, because a refill is a decision — so a single failure is a note on a list. **Four cells failing the same check** is a property of the campaign rather than of those cells, and wants a human before another day is spent writing the same defect. The monitoring script keeps the running total per check, campaign to date, and reports it from the first failure onward — the tally is the only thing that tells the two cases apart |
| **A published cell with no verdict** (§5) | **should not happen, and means the validation never ran.** Every landed cell dispatches one, so a missing verdict is a failure of the validation path itself — a dispatch that never reached the API, a validator run that died before writing, or a deployment that is not registered. It is reported separately from a *failed* verdict because the two need opposite responses: a failed verdict is a finding about the data, while a missing one says nothing about the data at all and is fixed by running the validator again. It is a `WARN` rather than a fault only because the cell itself is intact and the check is repeatable — not because it is expected |
| **The AI window review's `suspicious` verdicts** (§5) | a ranking, not a gate. Read the worst few per round; ignore a thin cell rated poorly for being thin |
| **How much of the product the review has looked at** | reported, never graded: the review is a deliberate worst-first sample and a thousand cells were never going to be seen. It runs as a session rather than as a flow, so it is the one signal here that can reach zero without anything failing — which is why it is counted rather than assumed |
| **A batch of reviews that agrees unanimously** | the one reading of the review that IS graded. A reviewer collapsed onto a single answer looks exactly like a campaign going well, and in production there are no labels, so unanimity is the only symptom available. Re-score it against the calibration set before trusting the next batch |

**Three reading rules, each because a wrong reading looked right.**

**Never read observation depth, tokens, throughput or cost off a run still in flight.** A run
sweeps its zone north to south while depth falls with latitude, so a partial run has measured only
its deepest part: zone 38N read `t_kept` 121 at one third complete and **73** at completion. The
bias is one-directional and predictable, not noise. How busy the GPUs are is the exception — that
rises legitimately as actor start-up amortises.

**Run the resume checks early in a fill, not late.** The work-list ratio (which needs the dispatch
intent) and orphaned staging (which needs none, and so catches the operator who meant to resume and
omitted `run_id`) both detect a resume that silently restarted — and that finding is only
actionable while killing the run still saves the money.

**Zeroing the ingest gate is the pause lever; deactivating a gate is not.** Setting
`tessera-global-ingests` to zero makes every stream hold before taking up its next cell — the cell
in flight finishes, nothing fails, and raising the limit resumes. Deactivating a gate does the
opposite of what it sounds like: the server grants slots against an inactive limit, so the work it
was throttling runs unthrottled. The monitoring view records a zeroed gate without grading it, since
that is a pause, and grades a deactivated one as a fault while any fill is live.

**A pause is not free, and nothing stops a fleet that is already up.** A cluster holds its GPU fleet
across its whole multi-cell walk, so a paused stream finishes its current cell and then idles at full
width and full cost. Pausing buys time to decide; only cancelling stops the meter (§8).

---

## 10. Cost and time determinants

**The figures in §6 are not derived here.** `campaign-cost-model.md` is the source of truth
for every number and the arithmetic behind it; this section is the index — what to look at
when something changes, and roughly what it moves. Anything quoted in this plan that is not
in the table below is a *chosen setting*, not a computed one.

| if this changes | it moves | look in the cost model |
|---|---|---|
| the coverage mask is rebuilt | tile count → every cost; zone durations → the wall-clock floor | §3, §4 |
| the longest zone gets faster or slower | the per-year floor, and therefore the whole schedule | §4 |
| S1 or S2 revisit changes (a satellite fails or launches) | tokens/pixel → inference cost and fleet size | §6 |
| cloud climatology or the SCL class set changes | the optical half of tokens/pixel | §6 |
| a measured `tok/sec` arrives from a real run | the inference rate directly — replaces the borrowed anchor | §6 |
| GPU or Fargate pricing | the totals, nothing structural | §3 |
| `allow_s2_only` is switched off | 6.8% of pixel-years stop producing output | §6 |

**Two uncertainties are carried rather than closed**, and together they are the widest driver of
the cost interval: an unexplained **~19% rate deficit** on the 20–45° both-orbit sample, and the
**35–50° latitude band is interpolated** rather than measured. No further measurement is planned;
if a cell of opportunity lands in that band, reading its observation counts refines the level
(cost model §9, §10 item 4b).

**Four mechanisms. If a number moves and none of these explains it, something else changed.**

1. **The GPU fleet, not ingest, sets the schedule.** The campaign is `GPU-hours ÷ actors`, so past
   ~52 cells every configuration lands near 5.1 days: extra cells buy buffer, and only extra
   actors buy time.
2. **Inference cost scales with tokens, not pixels — and the tokens are combined S2+S1.**
   Quote combined `tok/sec`. Pixels-per-second mixes machine speed with geography, and an
   *optical* tok/sec is a third unit again — `t_kept` counts optical timesteps only, so it cannot
   see the radar sequences the same forward pass encodes (cost model §6b). It is not purely
   token-bound either: a per-chunk read floor scales with pixels and bytes, and stops being hidden
   where sequences are short.
3. **Ingest worker-hours are width-neutral.** Halve the fleet, double the duration, same
   bill — so fleet width is schedule bought for free, and cost is nearly flat across every
   configuration in §6.
4. **Inference cost is invariant to the ingest configuration.** Same pixels, same rate. The
   ingest configuration decides only how fast mosaics arrive, and therefore how large a GPU
   fleet stays busy.

**Radar observation depth is regional, not latitudinal — do not model it against latitude.**
Across five measured latitude bands radar depth spans 66–147 tokens per pixel with a correlation
against latitude of **+0.009**, while optical depth over the same bands gives **+0.912**. The
deepest radar in that sample is the Middle East and the shallowest the Arctic, which points at
the Sentinel-1 observation plan rather than at geometry. Radar's *share* of a sequence does fall
with latitude, but only because the optical denominator rises. Planning form: a constant **90
tokens/px, range 66–147** (cost model §6b).

**Clusters are balanced on work, not on area.**
`zone_work_weight` weights live tiles by their latitude band's observation count, and by the number
of years a zone carries. At the campaign's **10 clusters** the resulting spread in true work is
**0.009%** (heaviest cluster over lightest), where balancing on tile counts alone would give
**21.8%**. Re-derive it with `scripts/scoping/cluster_work_spread.py`, which reads the current mask and runs
the campaign's own partitioner; rerun it if the mask is ever rebuilt. Both halves are load-bearing: cost
scales with area × observations, and a batch spanning years (which is the campaign setting) would
otherwise leave one cluster draining the extra years while the rest sit idle. A zone with no years
left weighs zero, which subsumes the retag-only case and skips its mask read.

Two properties to keep in mind if this is ever revisited. The imbalance is **not random** — latitude
drives it, so a cluster drawing high-latitude zones is heavy in *every* year. And clusters are
long-lived, so the last to finish sets the campaign date and a heavy one is never averaged away.
Within-cluster order still sorts on tile counts, which is correct: ordering and actor clamping are
properties of area, not of work.

## 11. Evidence

**Read this list as authority boundaries, not a bibliography.** Where two documents disagree, the
one named for that subject wins. A figure quoted outside its own document is a result with a
pointer, never a derivation.

| document | authoritative for | explicitly NOT for |
|---|---|---|
| this file | what runs, with what settings, in what order, and what to do when it breaks | any figure's derivation |
| [`campaign-cost-model.md`](campaign-cost-model.md) | every cost, rate, fleet size and GPU-hour figure; the per-pixel source-coverage census; and (§5b) how work balances across N clusters | operational order |
| [`../inference/inference-on-gpus.md`](../inference/inference-on-gpus.md) | everything the GPU does: the saturation work, which cards may be rented, how the batch is sized to one, and the measured per-cell campaign behaviour behind the cost basis | anything from a run still in flight, which it now refuses to carry |
| [`../ingest/campaign-ingest-measurements.md`](../ingest/campaign-ingest-measurements.md) | every ingest measurement — what each change bought, what failed, the graph and catalogue budgets, and the fleet-scale throughput work | any figure quoted without its season, since the duration basis is January-conditions |
| [`../storage/writing-to-the-global-store.md`](../storage/writing-to-the-global-store.md) | how a finished cell is written: the fork pool, the session catch-up, the credential incident, why commits are ungated, and the published registry | the store's user-facing layout, which is §2 here |
| [`radar-coverage-by-zone.md`](radar-coverage-by-zone.md) | which zones publish **no** usable radar at all, and the polarisation reason Greenland and Arctic Canada are optical-only | how much LAND has radar — that is a per-pixel question and belongs to the cost model |
| [`campaign-validation-and-monitoring.md`](campaign-validation-and-monitoring.md) | how each cell is checked, what blocks, and how a finding reaches a person | whether a given cell passed, which is its verdict on file |

**Those documents carry their own withdrawn claims beside the corrected ones, on purpose** — a
reviewer who sees only the final number learns nothing about how it went wrong, and
[`../corrections-register.md`](../corrections-register.md) indexes them by mechanism. **The
exception is [`campaign-cost-model.md`](campaign-cost-model.md)**, which states only current
figures; its withdrawals live in the register alone.

**This file carries none of them either.** It states the current position; how that position was reached
lives in the document that owns the measurement. A finding that changed a decision here is folded
into the section it changed, and history appears only where it explains a decision that would
otherwise look arbitrary.

The register groups them by the mechanism that produced them rather than by file. The mechanism is the part
that keeps repeating: nine mechanisms cover every one, and most recur across documents that
do not cite each other. **Read it before publishing a figure or reusing one.**

- [`campaign-cost-model.md`](campaign-cost-model.md) — costs, GPU fleet sizing, the idle-burn
  arithmetic, the observation-count model behind the throughput basis, and the cluster split.
- [`../ingest/campaign-ingest-measurements.md`](../ingest/campaign-ingest-measurements.md) — every ingest
  measurement: what each change bought and what failed.
- [`../decisions/011-campaign-zone-ingestion.md`](../decisions/011-campaign-zone-ingestion.md)
  — why the campaign triggers ingestion per zone.
- [`../decisions/008-global-store-architecture.md`](../decisions/008-global-store-architecture.md)
  — the store layout, write model, and commit behaviour.
- [`../decisions/013-optional-s1-s2-only-pixels.md`](../decisions/013-optional-s1-s2-only-pixels.md)
  — what the `allow_s2_only` flag does, the neutral-input convention, and the scientific
  validation it left open. **The flag is on for this campaign** (§3).
- `scripts/scoping/cluster_work_spread.py` — **the only thing that re-derives §10's cluster-balance
  figures**: it reads the current mask and runs the campaign's partitioner with the real
  `zone_work_weight`. Rerun it if the mask is rebuilt.
- `tests/unit/orchestration/flows/test_cluster_balance.py` — a related but DIFFERENT diagnostic. It
  substitutes raw tile counts for the work weights, deliberately, because its subject is the
  longest-processing-time dealing and the density ordering rather than the weighting — so it reports
  the **area-only** split, which is the metric §10 says is wrong. It also reads a 2026-07-24
  snapshot. Do not quote a campaign figure from it; see
  [`campaign-cost-model.md`](campaign-cost-model.md) §5b.

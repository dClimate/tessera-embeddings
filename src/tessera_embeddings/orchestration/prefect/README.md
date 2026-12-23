# Prefect orchestration layer

The reference orchestration for `tessera_embeddings`. Every file
under this subtree is allowed to `import prefect`; nothing outside
this subtree is. The import contracts in `.importlinter` at the
repository root enforce that rule.

```
orchestration/prefect/
├── flows/                  Layer 3: @flow definitions
│   │
│   │  single-ROI path
│   ├── generate_roi.py
│   ├── ingest_s2_roi_reflectance.py
│   ├── ingest_s1_roi_sar.py
│   ├── tessera_embeddings.py        # single-ROI: ROI -> mosaic -> inference -> assembly
│   ├── tessera_full_pipeline.py     # single-ROI master: chains the four above via run_deployment
│   │
│   │  global campaign (ADR-008)
│   ├── build_land_mask.py           # registry -> per-zone coverage bitmaps (no cluster)
│   ├── export_zone_rois.py          # per-zone ROI Zarrs from the coverage bitmaps
│   ├── seed_global_store.py         # seed the UTM-zone groups (metadata only, no cluster)
│   ├── ingest_zone_year.py          # one (zone, year) mosaic build
│   ├── fill_zone_year.py            # one (zone, year) via Ray -> assembly -> tag
│   ├── fill_zones_sequential.py     # many cells on one long-lived Ray cluster
│   ├── run_global_campaign.py       # driver: dispatch every pending (zone, year)
│   ├── publish_zone_provenance.py   # one run's provenance record, dispatched by a fill (no cluster)
│   ├── sweep_pending_provenance.py  # by hand: finish provenance records fills left owing (no cluster)
│   │
│   │  shared private helpers (underscore = not a public import surface)
│   ├── _cell_validation.py          # hand a tagged cell to its validator, don't wait
│   ├── _child_runs.py               # child deployment runs: cancel sweeps, terminal-state check
│   ├── _dask_lifecycle.py           # Dask/ECS teardown hook + run_on_cluster (task shell -> cluster)
│   ├── _ray_lifecycle.py            # Ray teardown hook (the Ray analogue of the above)
│   ├── _fleet_gate.py               # ingest gate (zero = pause) + inference pause flag
│   └── _overrides.py                # per-run flow option overrides
└── tasks/                  Layer 2: thin @task wrappers (~20 LOC each, ADR-002)
    ├── ingest.py                    # process_roi_reflectance, process_roi_sar
    ├── inference.py                 # run_inference_task, assemble_embeddings_task
    └── land_mask.py                 # build / verify / validate coverage (no-cluster steps)
```

## Contents

- [Global campaign (UTM zones)](#global-campaign-utm-zones)
- [Master pipeline](#master-pipeline)
- [Individual flows](#individual-flows)
- [Deliberate fault injection (supervised drills only)](#deliberate-fault-injection-supervised-drills-only)
- [One flow per ingest](#one-flow-per-ingest)
- [Task shells](#task-shells)
- [Provider selection](#provider-selection)
- [Running](#running)

---
## Global campaign (UTM zones)

The global 10 m embeddings campaign (ADR-008) has its own four flows, distinct
from the single-ROI path above. A store's zones are 60 `utm01`…`utm60` columns
from v2 on, or 120 `01N`…`60S` hemisphere zones for v1.1 (ADR 037): the seed
takes the model's layout, and `build_land_mask` and `export_zone_rois` take it
as `zone_layout`. The campaign fills a v2 column as two halves, `utm01n`…`utm60s`,
so it has 120 units a year either way (ADR 038): mask groups, mosaics, flow
parameters and zone-year tags use the half's name.

```text
build_land_mask   →   seed_global_store   →   run_global_campaign
(coverage bitmaps)    (metadata-only)          └─ per batch: K fill_zones_sequential runs (K long-lived Ray clusters)
```

`run_global_campaign` reads live progress via `storage.campaign.campaign_status`
and dispatches fills for every pending cell — by default every requested year in
ONE batch (`overlap_years`; `False` restores a batch per year) — as up to
`max_parallel_clusters` `fill-zones-sequential` runs, each owning ONE long-lived Ray
cluster whose actors are created once and **stream** through a
size-balanced share of the batch's zones — strictly ordered, with the next
  zone's tiles interleaving only once the current zone's queue is exhausted,
  so zone tails never idle the fleet and there is no per-zone teardown, actor
  churn, or model reload. Amortizes `ray up` (~5-10 min), per-worker EC2
  bringup (minutes of billed GPU idle each), the per-worker model-load cold
  start, and the EC2 capacity roll across the whole cluster instead of per zone
  (`max_parallel_clusters=1` = a single cluster for the whole batch). Zones whose
  mosaics resolve a different S1 orbit stream anyway, under their own orbit. **A
  failed cell is retried on that same fleet**, from the back of the feeder's queue
  rather than through a second inference session; when the source has nothing ready
  the fleet **winds down** to one actor and re-grows when work arrives
  (`context_docs/inference/the-fleet-and-the-work-source.md`).
  The shared fleet is kept busy at the seams by **ingest look-ahead**
  (the next zones' mosaics ingest while the current one infers) and **trailing
  assembly** (a zone's shard write runs on a background thread — assembly is
  ~10-15% of a zone's inference wall — while the next zone's inference keeps the
  GPUs busy). Retag-only, all-ocean and no-optical-imagery cells settle before the
  cluster exists, and the last two are never ingested at all. A no-optical-imagery cell
  is one whose optical preflight (`ingest/source_coverage.py`) found the catalogue holds
  no item over any of its live land for the year; it is marked complete with no data,
  like an all-ocean cell, with `runs[year].empty_reason` naming the reason, catalogue and
  collection.

`fill_zone_year` fills ONE cell on its own short-lived Ray cluster. The campaign
never dispatches it; it is the single-cell flow an operator runs by hand — a
deliberate refill that resumes a named `run_id`, a hand-provided mosaic
(`mosaic_base`), and the `die_between_commits` drill, which the shared-cluster
fill refuses (see [fault injection](#deliberate-fault-injection-supervised-drills-only)).

> **Naming.** A **zone** is always a UTM zone. A **cluster** is one Ray cluster
> and the UTM zones assigned to it. A **shard** is always a storage shard — never
> a group of zones.

### A failed zone does not cost the campaign

Interruptions are expected — the orphan sweeper cancels child runs by design, and
an interrupted mosaic is **resumed rather than rebuilt**, so no ingest work is lost.
What the campaign adds on top is a **bounded re-dispatch**: `max_dispatch_rounds`
(default 2) rounds, each re-reading the store for what is genuinely still missing, so a
retry never repeats a landed zone. It is the only recovery that survives a child run
DYING, since a killed or cancelled run takes its own `attempts_per_cell_in_cluster`
counter with it.

Failures are recorded, never raised mid-flight. A cluster that dies having landed
most of its zones keeps that work — every zone-year is committed and tagged
independently — and the next round picks up only the remainder. Later years still
run.

Retries stop early when a round makes **no progress at all**. That is what a
deterministic failure looks like from the driver: a coverage gate, a fingerprint
mismatch, an unseeded group. Those want a human, not another GPU fleet, so the
campaign logs them at ERROR and moves on rather than burning a cluster per attempt.

#### Not waiting for the round: `immediate_refill`

A dispatch round is a **barrier**: it collects every cluster's outcome before re-reading
the store. Since a cluster owns a roster of zones, one dying early costs that whole
roster the wait for the round's slowest sibling. `immediate_refill` (default **on**;
off restores the barrier above) re-dispatches a settled cluster's
still-missing cells into the slot it just vacated — so the replacement inherits its
ingest share and its place under `max_parallel_clusters`, and the
fleet's width and cost do not change.

**Nothing locks a zone; the zone partition IS the guarantee that a zone's years never
land on two clusters.** So a replacement is admitted only when both of these hold, and
declining is always safe because the cells then wait for the round exactly as they do
today:

1. **The predecessor reached a state that proves it stopped writing.** A fill that
   returned or raised has, by then, joined the trailing assembly thread that does its
   committing, cancelled its child ingests and waited for them to confirm terminal, and
   torn down its fleet — all inside `finally` blocks that complete before the state is
   set. The one case where that thread CANNOT be joined — a trailing assembly wedged inside
   icechunk, which `drain_trailing_assemblies` gives up on after `TRAILING_ASSEMBLY_CEILING_S`
   (2026-09-04) — is deliberately never allowed to become `FAILED`: the flow tears down and
   then ends its own process (`_end_process_after_wedged_drain`), so it surfaces as a crash
   and its cells wait for the round like any other crash's. A **crash** carries none of that (the process that would run the `finally` is the
   process that died, and the verdict can be reached from missed heartbeats while the run
   is still writing), and a **cancellation** is a request rather than a fact. Both wait.
2. **Enough time has passed for its descendants to have stopped.** Condition 1 covers the
   fill's own writers, and — because its teardown cancels its children and waits on them
   before the state is set — most of its direct children too. **That wait is best effort:**
   it gives up after its budget and logs whatever it could not confirm. And *their*
   grandchildren are only ever asked, by a hook that does not block. So condition 1 is not a
   guarantee about descendants, and the delay is not a belt on a working brace — it is the
   time those two unconfirmed levels actually need. The delay is that same confirmation budget again, for that level, derived from
   it rather than chosen. Counted from the cancellation request, the two together come to
   the interval the crash-recovery record already recommends between a run's death and
   re-dispatching its cells.

**Why a wait and not a check of who is writing.** A census of live runs was built and then
removed. It can only report what was true a moment ago, and it cannot make a lingering child
stop — the wrong instrument for settling an asynchronous cancellation. Two mechanisms already
*act* rather than observe, and the delay is simply what lets them finish: the fill's own
teardown, which waits for its children; and the orphan sweep, which independently finds and
stops whatever outlived a teardown, on its own schedule.

**It reserves nothing**, and should not be read as doing so. A dispatcher outside the campaign
could still start a writer. That is not introduced here — the round's own re-dispatch has
always worked this way — and closing it means fencing at the write, the same prerequisite the
crashed and cancelled cases are waiting on. The store keeps the residual affordable rather
than silent: mosaic commits do not rebase, so a second writer fails loudly.

Bounded per **cell**, for the life of the campaign rather than of a round: a cell that has
had its replacement is not eligible for another on a later round, a replacement is not
itself eligible for one, and none is issued unless a sibling is still running. A cell
therefore gains at most one attempt beyond `max_dispatch_rounds` in total.

Every read the decision makes declines on failure rather than propagating — the store's tip
and tags, and the replacement's own land-mask and SSM probes. Declining
costs a round's wait; an exception escaping mid-round would fail the campaign while sibling
fills were still writing, and an ordinary `FAILED` state does not fire the child-cancel hook
that would sweep them.

What it deliberately does not address: crashed and cancelled fills, which need fencing at
the write rather than an inference about who has stopped; the barrier itself, which still
closes the round for everything the immediate path declined; and the lifetime coupling
between a fill and its ingest children, which is load-bearing — see below.

#### A dying fill's ingest bytes are not lost

Worth stating plainly, because the opposite is the natural assumption. A failing fill
cancels its in-flight ingests and waits for them to stop, and that wait is deliberate: a
retry is a NEW parent run, deriving its child tag from its own run id, so it can neither
find an orphaned ingest nor be told about it — and mosaic commits do not rebase, so two
writers on one prefix is a failure nothing downstream detects. What is cancelled is the
*process*, not the work: a failed cell's mosaic is retained (cleanup runs only for a cell
that landed, and the orphan-mosaic sweep only touches cells that are complete AND tagged),
and an interrupted mosaic is resumed rather than rebuilt. So a fill's death costs the wall
clock of the wait, not the bytes — which is why shortening the wait is the whole fix, and
why loosening any teardown rule would be the wrong one.

At the very end — after every year has had its attempts — the campaign raises with
the complete list of unfilled cells. It fails loudly, but only once it has done
everything it could, and a re-run resumes from exactly there.

### Ingest runs wide, under one fleet-wide cap

Nothing throttles ingest against fill throughput. Ingest is the cheap half of the
campaign and measures far better across many narrow fleets than a few wide ones,
so the semaphore that used to make a cell hold a slot from ingest through to
cleanup is gone (see ADR-011, where the older "peak input storage is bounded by
in-flight cells" claim is marked superseded).

What remains is a single number: **`max_parallel_ingest` (60) is how many UTM
zones may ingest simultaneously across the whole campaign**, however many clusters
are running. With `max_parallel_clusters` at 10 that is 6 zones per cluster.

Because the clusters are separate Prefect flow runs on separate machines, no
in-process semaphore can see across them, so the cap is a **Prefect global
concurrency limit**, `tessera-global-ingests`. Each zone's ingest holds one slot
for its whole duration. The campaign upserts the limit to `max_parallel_ingest`
at start, and each cluster runs its exact share of it — `limit // clusters`, plus
one for the first `limit % clusters` clusters, so the shares sum to the limit.
Without shares, a fill that frees a slot on the bare limit re-takes it for its
own next cell, and another fill can starve.

**The limit is live.** Each fill re-reads it and resizes its share
(`_fleet_gate.fair_share_width` feeding `runners/ordered_pool.py`, a thread pool
that admits cells in densest-first order at a width it re-reads), logging
`Ingest width old -> new`. So `prefect global-concurrency-limit update
tessera-global-ingests --limit N` widens or narrows the whole fleet until the
next campaign start rewrites it. A raise takes effect within about a minute; a
lowering as running cells finish, since nothing running is interrupted. 0 pauses
ingest: each fill keeps one cell at the gate, which holds and says so. That floor
of one cell per fill means a limit below the cluster count is shared without
fairness, so keep it at or above the cluster count; a multiple of it gives every
fill the same width.

The share divides by the clusters dispatched in the round, not those still
ingesting, so the fleet runs below the limit as fills finish their ingests; raise
it to compensate if the tail matters. A fill run by hand, or without a share,
keeps the fixed `1 + look_ahead` width.

Mosaics can still pile up ahead of the fills that consume them — hundreds of
terabytes, transient. `cleanup_mosaics` deletes each one as its fill lands and
`sweep_orphan_mosaics` collects what a crash left behind. What was removed is the
*backpressure*, not the cleanup.

### GPUs are never booted speculatively — and density ordering keeps them fed

A cluster starts its ingest window, waits for the **first mosaic to land — any of
them** — then calls `ray up`, and thereafter its feeder always takes a landed cell
over its head cell. Waiting on a *named* zone would mean waiting on the densest
one, which is also the slowest to ingest: on real coverage counts a cluster's
opening window spans about 4 to 10 hours, so blocking on the head idles the fleet
for roughly six hours with finished mosaics already on disk.

A *failed* ingest is not a landed mosaic. Bad credentials or a bad parameter fail a
child within seconds, and treating that as the signal to start would boot the paid
fleet immediately for a mosaic that does not exist. The wait therefore passes over a
failed cell while any sibling is still running. If every cell in the window finishes
and every one has failed, it **raises** — no mosaic is coming, so requesting a fleet
would buy five to ten minutes of billed GPU bringup and then tear it straight back
down when the feeder hit the same failure. The underlying ingest error is chained as
the cause. The priming and the wait both sit inside the flow's shutdown guard, so a
failure anywhere in them still cancels the child ingests already dispatched rather
than leaving them writing to mosaic prefixes a retry would race.

The density ordering is still load-bearing in two places — it is just not a
barrier any more:

1. **Across clusters.** Zones are dealt out densest-first to the currently-lightest
   cluster, so the N densest zones of the year go one to each of the N clusters.
   Every cluster therefore *opens* on a big zone.
2. **Within a cluster.** Zones are sorted by their true live-tile count, descending,
   so a cluster works from dense to sparse.

The opening zone being dense is what makes the single-zone wait safe: it takes long
enough to infer that the rest of the window lands behind it, and inference is slower
than ingest in almost every case, so the stream does not run dry and the fleet does
not idle.

**When the stream does run dry, the fleet is held.** A cluster whose next zone-year
is still ingesting keeps its whole GPU fleet idle until the mosaic lands, and releases
it only when its roster is done. `hold_gpus_when_ingest_starved` (default `true`, set
on `run_global_campaign` or `fill_zones_sequential_flow`) controls this, because GPUs
given back under a capacity ceiling may not come back for hours. Set it `false` to
wind the fleet down to one actor after the 120 s idle grace and regrow it at the next
landing, which saves the idle cost when capacity is plentiful. An inference pause
holds the fleet only for work that is ready to run, whatever this is set to
([`the-fleet-and-the-work-source.md`](../../../../context_docs/inference/the-fleet-and-the-work-source.md)).

**A small job can hold the request for a backlog.** The density argument fails for a
small, scattered job, such as a targeted update whose zone-years ingest in minutes to
hours and infer in minutes: the first small mosaic boots the fleet, which finishes it
and then idles (or, with the hold off, winds down and regrows) at every landing. `inference_start_delay_minutes`, set per dispatch on `run_global_campaign`
(which forwards it to every chained fill) or on `fill_zones_sequential_flow`, keeps
holding the request for that many minutes after the first landing, and ends the hold
early once every ingest in the cluster has finished, landed or failed. The default, 0,
requests GPUs at the first landing; on the full campaign a hold would buy the
up-front ingest time the last bullet below rejects. The hold sits inside the same
shutdown guard as the wait. The inference pause gate is no substitute, since a paused
cluster still boots and keeps its full fleet while landed work waits
([`the-fleet-and-the-work-source.md`](../../../../context_docs/inference/the-fleet-and-the-work-source.md)).

```text
every zone starts ingesting, its share of the ingest gate at a time
   first lands ──►│ hold ─►│                     (densest lands much later)
                            ray up ──► stream, taking whichever zone has landed
                                       (density order preserved, minus the barrier)

hold: up to inference_start_delay_minutes (0 by default), ending early once every
      ingest has finished
```

Two subtleties worth knowing:

- Sort on the **unclamped** tile count. The per-cell actor request is
  `min(num_actors, n_tiles)`, so every zone bigger than the fleet collapses to the
  same value — sorting on that leaves the whole dense end of the list in arbitrary
  order, which is exactly the part that decides what the fleet opens on.
- Waiting for a cluster's *entire* ingest was tried and is worse: unoverlapped
  ingest time paid up front, for a risk the ordering already removes.

How this plays out on the real world — 112 live UTM zones, 360,953 land tiles —
and what happens if you move off 8 clusters is measured in
[`context_docs/campaign/campaign-cost-model.md`](../../../../context_docs/campaign/campaign-cost-model.md)
§5b.

**Read the short version below as the SUPERSEDED area-only diagnostic**: 8 splits
the year to within 0.0%, 16 costs 0.6%, and past ~20 the largest zones start to
dominate. Those figures balance on raw live-tile count, which is balancing on
AREA. The shipped partition weights each zone's tiles by its latitude band's
observation count — proportional to GPU-hours — and by the years it still carries,
and on that basis the campaign's **10** clusters spread by **0.009%** where the
tile-count split would give **21.8%**. Do not quote the row above for a cluster
count; run `scripts/scoping/cluster_work_spread.py --mask … --clusters …`, which reads the
current mask through the campaign's own partitioner.

> **Size the fleets to match.** These caps count *clusters* and *zones*, not
> machines. Eight inference clusters at the default `num_actors` plus forty
> concurrent ingests at the default `IngestSettings.max_workers` is a large amount
> of EC2; lower `num_actors` and `max_workers` alongside, since running many narrow
> fleets rather than few wide ones is the point of these defaults.

Zone-parallelism is safe because inference is independent across zones, and fills
that share a group write disjoint shards and retry their small attrs commit
(`commit_year_attrs`). That covers two years of one zone and the two halves of a
v2 column, which routinely land on different clusters (ADR 038). The partition is
over fill zones, so all of a fill zone's years land in one cluster on its single
trailing-assembly thread. **Commits are ungated.**
They contend on the branch-tip CAS, since every zone group shares one repo, but
run 1 measured that as 2.2 s at 16 committers and 15 s at 120 with zero
unresolvable conflicts. See `context_docs/storage/writing-to-the-global-store.md`. `build_land_mask` and `seed_global_store` are
cluster-less (they run on the flow runner like `generate_roi`); only
`fill_zone_year` / `fill_zones_sequential` provision Ray.

### Targeted updates of filled cells

An **update** re-runs chosen tiles of cells the campaign has already filled and writes nothing
else. How to plan, run, check and clean up an update is
[`docs/updates.md`](../../../../docs/updates.md); the design is
[ADR 027](../../../../context_docs/decisions/027-targeted-updates.md). Both fill flows take the
update's name as `update=<name>`, and treat its cells differently from a fill's:

| | campaign fill | update |
|---|---|---|
| work list | cells not yet in `years_complete` | plan cells without the update's record; a never-filled cell is refused |
| inferred | every valid pixel of every live tile | `holes`: only the store's hole pixels; `shards`: the target shards |
| a tile that embeds nothing | cleared to fill | kept (`on_skip: "clear"` for a `shards` defect fix) |
| recorded in | `years_complete`, `runs[year]`, the zone-year tag | `updates[year]` alone |
| ROI, mosaics, staging | the campaign's paths | `{inputs}/updates/<name>/`, `{outputs}/staging/updates/<name>/<store>/`; hole masks and staging per destination store |
| `min_valid_coverage`, month check | 0.1, every month | `1e-9`, relaxed: a partial-zone ROI must never block |
| radar policy | any | `holes` requires `allow_s2_only=True`, the campaign's, refused before ingest otherwise |

Run one update per cell at a time: two updates of one cell conflict on its chunks.

#### An update with a looser optical line

The store's minimum optical depth rule sits on its root and never moves. An update can apply a
looser line to its own cells: plan it with `--optical-min-obs`, and a `holes` update embeds exactly
the pixels the looser line admits
([ADR 028](../../../../context_docs/decisions/028-embed-every-pixel-with-an-optical-observation.md)).
The root and zone groups keep the store's rule, so they understate an updated cell; its update
records state the line, and `storage.update.cell_optical_min_obs` reads back the floor every
embedded pixel meets. A line stricter than the store's is refused, as is one stricter than an
earlier update applied to the same cell. The steps are in [`docs/updates.md`](../../../../docs/updates.md).

## Master pipeline

`tessera_full_pipeline.py` is the recommended entry point for end-to-end
runs. It dispatches the four child flows via `arun_deployment` so
cancelling the master cancels all running children:

```
generate_roi  →  ingest_s1_roi_sar       \
              →  ingest_s2_roi_reflectance ─→  tessera_embeddings
```

The two ingestion stages run concurrently. Cluster sizes are
auto-derived from ROI chunk count via
`config.dask.compute_pipeline_cluster_sizing`; pass explicit
`ingest_min_workers` / `ingest_max_workers` / `num_actors` to
override.

## Individual flows

| File | What it does |
|---|---|
| `generate_roi.py` | Rasterise a GeoJSON or S2-tile-footprint AOI into a chunked Zarr ROI mask. No cluster — runs entirely on the flow runner. Idempotent. |
| `ingest_s2_roi_reflectance.py` | Two-phase S2 L2A ingest: load only SCL for cloud screening, then load reflectance bands for days that pass coverage. Writes mosaicked `reflectance.zarr`. |
| `ingest_s1_roi_sar.py` | OPERA RTC-S1 ingest with EDL auth, batched windows, power-to-dB conversion, orbit filtering. Writes `sar_<orbit>.zarr`. |
| `tessera_embeddings.py` | Distributed GPU inference: spin up Ray cluster, work-stealing dispatch across actors, Dask-based assembly. On-cancellation hook tears down EC2 instances. |
| `tessera_full_pipeline.py` | Async master flow chaining the four above via `arun_deployment`. |
| `build_land_mask.py` | Global campaign: build per-zone coverage bitmaps from the partner delivery registry (ADR-010). Optional pre-build delivery verification + post-build validation. No cluster. |
| `seed_global_store.py` | Global campaign: create the global-store repo and seed every unseeded UTM-zone group (metadata-only, ADR-008 D1). Idempotent. No cluster. |
| `fill_zone_year.py` | Global campaign, single cell by hand: fill one `(zone, year)` on its own Ray cluster (coverage mask → inference → shard assembly → tag → registry master). Commits are ungated. Not dispatched by the campaign. |
| `fill_zones_sequential.py` | Global campaign: fill one cluster's zones sequentially on a SINGLE shared Ray cluster (densest-first, ingest look-ahead, trailing assembly, idle-retirement gated until the final zone). Requests GPUs as soon as its first mosaic lands. Pre-cluster triage settles retag, all-ocean and no-optical-imagery cells. |
| `ingest_zone_year.py` | Global campaign: build one cell's S1/S2 mosaics on the fixed zone grid by dispatching the ROI ingest deployments onto a synthesised zone-shaped ROI. Marker-gated and crash-safe: a stale or half-written mosaic is cleared and rebuilt, never appended onto. |
| `publish_zone_provenance.py` | Global campaign: publish one run's provenance record on its own runner, then settle the run if its commit has landed (`zone_fill.publish_marked_run`). Dispatched by `fill_zones_sequential` through its `provenance_deployment`, once per run id, as the run's assembly starts; never waited on. Ends FAILED when the record was not published or settling failed; the remedy is to retry that flow run. No cluster; see the inference README's provenance section. |
| `sweep_pending_provenance.py` | Global campaign, by hand: publish the provenance record of every committed run that still has a pending marker, then delete the staging and mosaics the record was copied from (`zone_fill.settle_provenance`). Safe beside a running campaign: it acts only on a zone-year the store records complete and no live fill or provenance run lists, and its run ends FAILED only when settling a marker failed, naming each. Deletes staging and mosaics only where the marker says its fill was allowed to. No cluster, no schedule; see the inference README's provenance section. |
| `run_global_campaign.py` | Global campaign driver: dispatch every pending `(zone, year)` as size-balanced `fill-zones-sequential` runs on long-lived clusters, with bounded re-dispatch rounds. |

### A landed cell is handed to a validator, and nothing waits for it

Both fill flows take a `validation_deployment`. As each cell is tagged, or a targeted update
writes or clears shards in it, they create one run of it and return immediately
(`flows/_cell_validation.py`), so cell N is checked while cell N+1 is still being filled — on the chained path the dispatch happens on the trailing
assembly thread, which already has that pipelining.

Three properties are deliberate. The default is `None`, because the validator is a
**consumer's** flow and this library names none — so unlike every other child ref here it
is not derived from `branch`. A cell that fails validation **is already tagged**: the tag
records that the cell landed and the verdict records that it is sound, which are different
questions and get different records. And every failure in the dispatch is **swallowed** — a
cell that has landed must not be undone by an unreachable API. What keeps that honest is
not the log line but the verdict: a dispatch that never happened leaves none, and the
consumer's monitoring reads published cells against the verdicts on file.

The trace tag (`validates-cell-of:<id>`) is deliberately *not* the tag the cancellation
hooks below sweep. A validation describes a cell that has already landed, holds no fleet,
and is worth finishing even when its parent fill is cancelled.

### A landed cell is merged into the registry master

Once a cell with live tiles has committed and published its run file, and before the tag, the
runner merges its registry run files into the cell's file under the registry's `master/`
(`runners/zone_fill.py`, `_merge_registry_master`), so consumers read every fill as soon as
it lands, including a deliberate refill, which fails at the tag step by design. Like the
validator dispatch, a failure there is logged and never fails the landed cell; the registry
census names the cell and `scripts/maintenance/rebuild_registry_measurements.py repair`
rebuilds it. Planning a retry of a cell that already landed, or of an update already recorded there, runs the merge again, on every runner
and in triage, so a process that died before it still reaches the master. The merge refuses while a run the store records writing the
year has no run file for a tile it last wrote; refilling those tiles clears it. See
[`registry-master.md`](../../../../context_docs/storage/registry-master.md).

### Cancelling reaches every level

`arun_deployment` creates an **independent** run: killing the flow that started
one does not touch it. A cancelled campaign would otherwise leave Dask and Ray
fleets billing, still writing into prefixes a retry is about to clear and
rebuild — the one race the clear-and-rebuild recovery cannot survive.

Each dispatching flow therefore stamps a tag derived from its own flow-run id on
every child, and cancels anything still live under that tag from **both** its
cancellation and its crashed hook (a crashed parent orphans children exactly like
a cancelled one). The tag is re-derived rather than remembered, because Prefect
runs terminal hooks in a fresh import after the flow process is gone. The shared
machinery is `flows/_child_runs.py`; the chain is three deep:

```text
run_global_campaign   --"campaign:<id>"-->        fill-zones-sequential
ingest_zone_year      --"ingest-zone-year:<id>"-->  ingest_s1_roi_sar, ingest_s2_roi_reflectance
fill_zones_sequential --"chained-ingest:<id>"-->    ingest-zone-year (look-ahead)
```

Each flow keeps its own teardown hook as well; the sweep stops the runs those
hooks then clean up after.

> **Why so many flow files?** One per deployment, and each ingest is a single flow
> (see [One flow per ingest](#one-flow-per-ingest)). The flows are kept thin — task-graph discipline
> (per-date iteration for S2, batched windows for S1, ChunkSpec-granularity
> assembly) lives in the domain modules. See
> [`docs/ingest/performance.md`](../../../../docs/ingest/performance.md#background-how-dask-task-graphs-consume-scheduler-ram)
> for the scheduler-RAM cost model that drives those choices, and
> [`inference/README.md`](../../inference/README.md#1-deciding-which-tiles-to-run)
> for the assembly-side equivalent.

## Deliberate fault injection (supervised drills only)

Two of the campaign's failure modes cannot be produced from outside a run. One
occupies the gap between a zone-year's two commits — bounded by two lines of one
function, so there is nothing external to aim a kill at. The other needs a GPU fleet
that is alive and holding nothing, a condition every healthy mechanism removes as soon
as it appears. A drill that cannot reach the failure it names produces a false pass, so
both are injected from inside the run.

`config/fault_injection.py` owns the mechanism, and its module docstring is the
authority on the guarantee. What matters at this layer:

| flow | parameter | fault it hosts | where it fires |
|---|---|---|---|
| `fill_zone_year.py` | `fault_injection` | `die_between_commits` | between the shard commit and the commit that marks the year complete (`storage.shard_writer.write_year_shards`) |
| `fill_zones_sequential.py` | `fault_injection` | `withhold_work` | where prepared work crosses from the feeder to the scheduler (`orchestration.runners.sequential_fill`) |

Both parameters default to nothing, and both flows *arm* before doing any work.
Arming refuses every deployment outside the drill allowlist — including a run whose
deployment identity does not resolve — and refuses a fault the flow does not host, so
an armed drill can never quietly inject nothing and be recorded as a pass. Identity is
read off the run's own injected Ray control-plane prefix rather than asked for. A run
carrying an armed fault says so at error level in its own logs under a fixed prefix, so
nobody reading those logs later mistakes a drill's artifacts for an incident.

Between the flow and the firing site the request travels as an explicit argument on
every hop (`fill_zone_year` → `assemble_zone_year` → `assemble_global` →
`write_year_shards`). Explicit rather than ambient, deliberately: one of these sits on
the commit path of the store that is the campaign's only output, and a reviewer of any
one of those functions should be able to see that it can be asked to fail.

## One flow per ingest

Each ingest deployment is one `@flow`. It provisions its Dask cluster, then runs its task shell
on that cluster with `run_on_cluster` (`flows/_dask_lifecycle.py`):

```
ingest_s2_roi_reflectance(...)                  ← the deployment's @flow
  with ecs_cluster(...) as cluster:             ← Fargate fleet (local_cluster() when use_local)
    with maybe_performance_report(...):         ← no-op unless perf_report_uri is set
      run_on_cluster(cluster.scheduler_address, ← PrefectDaskClient on that scheduler
                     process_roi_reflectance, ...)
        └── process_roi_reflectance             ← @task: a task run of the SAME flow run,
                                                  executing on a Dask worker
```

- **Why not `@flow(task_runner=DaskTaskRunner(...))`.** A task runner binds when the flow is
  defined, and the scheduler address exists only once the flow body has provisioned the
  cluster. Submitting through a `PrefectDaskClient` needs no task runner, so one flow can do both.
- **The driver runs on a worker.** The task shell is the ingest's driver loop, and it executes
  on one Dask worker: `get_client()` there returns that worker's client, and the worker sizing
  in `providers/aws/dask.py` is set for it.
- **Logs.** Prefect's task engine on that worker sends the shell's `get_run_logger()` lines to
  the API under the flow run, so the per-date and per-batch progress lines sit on the
  deployment's own run, beside the flow's lines.
- **Failure and teardown.** A failing task fails the flow with the task's exception.
  `ecs_cluster` tears the fleet down on exit, and the `on_cancellation` / `on_crashed` hook
  sweeps it by the flow-run tag when a kill skips that exit.

`export_zone_rois` is the one flow that calls an inner flow, because it sizes its
`ThreadPoolTaskRunner` per run. The decision record is
[ADR 029](../../../../context_docs/decisions/029-one-flow-per-ingest.md).

## Task shells

Each `@task` shell is ~20 LOC. The pattern:

```python
@task(name="...")
def some_task(*, ...):
    """Pull client + log from context, delegate to a domain function,
    convert the dataclass result to a dict at the boundary."""
    result = some_domain_function(
        client=get_client(),
        log=get_run_logger(),
        ...
    )
    return asdict(result)
```

Domain functions never reach for context — they take `client` and
`log` as explicit parameters. That keeps them testable without a
running orchestrator (see `tests/parity/`).

## Provider selection

Each flow accepts `use_local: bool = False`. When True, the flow
imports `providers.local.dask` / `providers.local.ray` instead of
`providers.aws.*` and runs against single-machine clusters. This is
how `runners.plain` and the parity tests exercise the same code path
without AWS.

To run on a non-AWS cloud, fork the relevant flow file and replace
the `from tessera_embeddings.providers.aws.dask import ecs_cluster`
import with your provider. The domain functions don't change. See
[`docs/providers/adding-your-own.md`](../../../../docs/providers/adding-your-own.md).

## Running

```bash
# Unit-test parity (no Prefect server needed — uses prefect_test_harness):
uv run pytest tests/parity -m parity

# Local end-to-end (Local Dask + Local Ray):
uv run python -m tessera_embeddings.orchestration.runners.plain \
    examples/quickstart/config.yaml

# Production (Prefect deployment):
prefect deploy --name tessera-embeddings flows/tessera_embeddings.py
prefect deployment run 'tessera-embeddings/tessera-embeddings'
```

For Prefect-server provisioning (work pool, Blocks, deployment
templates), see [`docs/prefect-setup.md`](../../../../docs/prefect-setup.md).

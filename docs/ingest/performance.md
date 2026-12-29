# Ingest performance: what bounds a run, and the levers against it

An ingest leg is one flow running worker processes in its own container. Each process takes one block of one date, a
4096 px square, from source read to stored object, and no block waits for another. So a leg is as fast as
its processes are busy, and three things leave them idle:

- **Waiting on reads.** A process mostly waits while its source files arrive. That is why there are more
  processes than cores.
- **The end of a batch.** A batch commits when its slowest block is done, and the rest of the pool waits
  for it.
- **The gap between batches**, if the next one is not ready when the last one commits.

The levers below either remove work or fill those gaps. Figures are measured; derivations are in
[`campaign-ingest-measurements.md`](../../context_docs/ingest/campaign-ingest-measurements.md). Why ingest
runs this way, and what it replaced, is [ADR 046](../../context_docs/decisions/046-ingest-runs-on-a-process-pool.md).

## How a leg runs

```text
 the flow's process (the driver)                          worker processes
 ───────────────────────────────                          ────────────────
 query the catalogue, a month at a time
 plan each date ── which sources reach which block
 gate the date ─────────── blocks ───────────────────►    read SCL, count usable pixels
            ◄───────────── counts ────────────────────
 open a session, append the time slots, fork it
 write ─────────────────── blocks + fork ────────────►    read each band, fuse, mask,
            ◄───────────── the fork, with references ─    store it, band by band
 merge each fork as it arrives, then commit
```

| Module | What it does |
|---|---|
| `ingest/block_load.py` | Plans a date once, and reads one planned block in numpy |
| `ingest/block_pool.py` | The pool: worker settings, failures that keep their cause, stalls, credentials |
| `storage.zarr_store.write_days_blocks` | One session, one commit, whatever the batch |

**No pixel passes through the driver.** What it gets back from a block is a fork of the store's session,
about 1.6 kB, that names the chunks the worker stored.

**The date is planned whole, not block by block.** Which copy of an image is used, the order sources fuse
in, the offset each is owed and each band's dtype all depend on the whole day. A block carries the outcome,
and is read by the same call odc's own loader makes for that chunk, so it is the chunk a lazy load of the
whole date would have computed.

### How many processes

State the count; nothing reads it from the machine. A container sees every core of the box it shares, not
its own share of them.

- **About 1.5 processes per vCPU.** On a 192-vCPU Graviton5 box, 288 processes and 384 took the same time,
  and 240 were about 10% slower.
- **About 1 GB of memory per process.** Workers keep freed image buffers for the next block, which saved 18%
  of the time per date, so each holds its peak, and that peak creeps up over many dates. Past 0.75 GiB a worker on average, the
  pool replaces them between two batches, which takes seconds and counts as no failure.

`ingest_zone_year` sizes its legs from the zone's land (`config.ingest.leg_processes`): 2.4 processes for
each ingest chunk that holds any, from 30 up to `IngestSettings.max_processes` (288), and
`s1_process_fraction` (0.15) of that for each radar orbit. `ingest_zone_year` runs all three
legs on its own machine, so the sizes are for one 192-vCPU box holding 374 processes. The CPU time radar frees when it
finishes goes to S2. Three legs together have not been measured.

### Chunk alignment

The ROI mask, the blocks and the store's chunks are the same 4096 px squares (`INGEST_CHUNK_SIZE`), so a
block's mask is one stored chunk and a block's write is one stored object per band. A write that covered part
of a chunk would have to read it back first, and two of them could overwrite each other, so
`write_days_blocks` refuses one.

Inference is the exception, deliberately: it reads 2048×2048 sub-tiles out of these chunks through
`zarr.Array.oindex`, which needs no alignment — see
[`inference/README.md`](../../src/tessera_embeddings/inference/README.md).

### Writing dates: one session, one commit

A missing store is seeded all-fill (schema only, so the cost does not depend on extent). Every batch of
dates, the first included, then appends its time slots together with its pixels:

```text
per batch (one writable session ── one commit)
   ├─ check the manifest          (a store built under other settings is refused here)
   ├─ append the time slots       (metadata only; a duplicate or older date is a loud error)
   ├─ merge attrs                 (baselines ∪, doy ++, last_appended, the radar census, granule lists)
   ├─ fork ──► blocks ──► merge   (blocks share no chunk, so their changes cannot conflict)
   └─ commit                      (a crash before here leaves nothing visible; the retry is clean)
```

**The time axis only ever lists dates whose pixels committed.** Three things read the axis and trust it —
`get_existing_dates` (the STAC dedupe), `check_time_window_coverage`, and the empty-timestep prunes — and all
three would be wrong if it could name a date whose pixels never landed.

**The batch has to be the commit unit.** Adding a date lengthens the time axis, which every date shares, so
two dates committed from the same starting point would collide on it.

**A failed write must not be retried if a second writer caused it.** Retrying a failed write is
normally free, because a write that did not commit changed nothing. Concurrent writers are the
one exception.

A store is meant to have exactly one writer, and the code enforces that rather than assuming it:

- These commits pass no `rebase_with`, so a commit that races another is **refused** instead of
  merged (`icechunk.ConflictError`).
- A date the other writer got to first is refused by the append guard (`DuplicateDateError`).

Retrying either refusal is what breaks it. The retry re-opens the session from the tip the other
writer just moved, so the second attempt succeeds — and the two writers interleave their dates
onto one axis. Both errors are therefore excluded by type in
`storage.zarr_store.store_write_retrying`, which is the single retry policy both sensors use.

## Doing less work

### Cropping to live windows (unconditional)

Ingest cost scales with the **extent it computes, not the land it keeps**, and a zone's grid is mostly ocean
or out of footprint. Every read and write is restricted to the chunk-aligned windows that intersect the ROI
mask, unconditionally and with no flag: on a zone where land is 0.238% of the extent, uncropped is ~420× the
volume. Across the campaign's land zones roughly three-quarters of the compute would otherwise go to ocean.

```text
zone / ROI extent (declared grid — UNCHANGED, the fill validates it)
┌──────────────────────────────────────────────┐
│ ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  │   · ocean / out-of-footprint:
│ · · · ┌────────────────────┐ ·  ·  ·  ·  ·   │     never loaded, never computed,
│ · · · │████████████████████│ ·  ·  ·  ·  ·   │     never written (reads back as
│ · · · └────────────────────┘ ·  ·  ·  ·  ·   │     fill — Zarr elides all-fill
│ · · · · · · ┌────────┐ ·  ·  ·  ·  ·  ·  ·   │     chunks anyway)
│ · · · · · · │████████│ ·  ·  ·  ·  ·  ·  ·   │
│ · · · · · · └────────┘ ·  ·  ·  ·  ·  ·  ·   │   █ live windows: chunk-aligned,
│ ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  │     4096 px, derived below
└──────────────────────────────────────────────┘
```

Windows come from `live_windows.py`, from the boolean ROI mask that both `rasterize_roi_zarr` and
`export_zone_roi` write. The mask is coarsened to the ingest chunk grid, normally from its chunk keys in one
listing. Windows are then derived in two stages:

1. **Row bands.** One window per live chunk-row, from that row's first live column to its last.
2. **Grouping.** Vertically adjacent bands are unioned while that is worth the dead chunks it pulls in. The
   price is `WINDOW_COST_IN_CHUNKS` (20): one window fewer is worth up to 20 chunks more.

```text
     live chunk grid        stage 1: row bands        stage 2: grouped
     c0 c1 c2 c3 c4 c5      c0 c1 c2 c3 c4 c5         c0 c1 c2 c3 c4 c5
r0    .  #  #  #  .  .       .  A  A  A  .  .          .  a  a  a  +  .
r1    .  #  #  #  #  .       .  B  B  B  B  .          .  a  a  a  a  .
r2    .  #  #  #  #  .       .  C  C  C  C  .          .  a  a  a  a  .
r3    .  .  #  #  #  .       .  .  D  D  D  .          .  +  a  a  a  .
r4    .  #  #  #  #  .       .  E  E  E  E  .          .  a  a  a  a  .
r5    .  .  .  .  .  .       .  .  .  .  .  .          .  .  .  .  .  .
r6    #  #  .  .  .  .       F  F  .  .  .  .          b  b  .  .  .  .
r7    #  #  .  .  .  .       G  G  .  .  .  .          b  b  .  .  .  .
r8    .  .  .  .  .  .       .  .  .  .  .  .          .  .  .  .  .  .

     # live chunk          7 windows                 2 windows
     . never written       A..G one per live row     a = r0-r4 x c1-c4
                           r5/r8 have no live        b = r6-r7 x c0-c1
                           chunk, so no window       + = dead chunk the
                                                         union pulled in
```


Grouping is solved exactly, by a dynamic program over consecutive bands. Windows stay chunk-aligned and never
share a chunk, which is what lets one session write a whole date.

- **The declared grid stays full-extent**, so the zone fill's exact-grid validation is
  unaffected — Zarr/Icechunk arrays are sparse and unwritten chunks read back as fill. That
  validation checks the declared grid COMPLETELY rather than just its corners, because matching
  length, CRS and endpoints still admit a reordered or non-affine interior, and inference writes
  positionally, so such a mosaic would publish real pixels at wrong coordinates silently. Uniform
  10 m spacing is asserted on both axes. Nothing this ingest produces can fail it, since odc
  builds every load against the zone geobox, but a fill run with `ingest=False` accepts a mosaic
  staged by hand.

### Narrowing a date's windows, and skipping dates that reach none

A run's live windows are the same on every date; one date is not, since a satellite images a fraction of a
wide ROI per pass. `windows_for_date` intersects the run's windows with that date's own STAC footprints —
reprojected onto the ingest grid and padded one cell, so a curved reprojection cannot under-cover — then
re-groups them at the same price.

```text
   run windows (where the ROI has land)   one date's items      that date writes
     c0 c1 c2 c3 c4                        c0 c1 c2 c3 c4        c0 c1 c2 c3 c4
r0    a  a  a  a  .                         .  F  F  .  .    r0   .  a  a  .  .
r1    a  a  a  a  .          ∩              .  F  F  F  .  = r1   .  a  a  a  .
r2    a  a  a  a  .                         .  .  .  .  .    r2   .  .  .  .  .
r3    b  b  .  .  .                         .  .  .  .  .    r3   .  .  .  .  .

     2 windows, every date                F = the swath           1 window; window b
                                            this date covers        is skipped entirely
```

This cannot change what a mosaic contains: a block no source reaches would only have stored nothing. On S2
the coverage gate counts over the same narrowed windows, and its denominator stays the ROI's whole land total,
so the ratio is still how much of the ROI's land the date saw. On the S1 zones measured, a date reached six
times fewer windows than the run has.

**A date whose imagery reaches NO live window is skipped entirely**, on both paths and
unconditionally. Writing it would commit a slot that holds nothing. On S1 this is not a rare case:
one zone skipped 13 of 58 dates, and some zones have an orbit that reaches land on *no* date of
the year. Skipping those creates no store, letting `resolve_s1_orbit` downgrade to single-orbit
rather than publishing a store of fill that inference would read as real signal. On S2 such a date
counts zero valid pixels at the coverage gate, so it is recorded as a `coverage` skip, or as
`no-live-window` under a zero threshold.

**The safety rule is to widen, never narrow.** A footprint that is too LARGE costs blocks that turn out
empty; one that is too SMALL drops imagery and nothing downstream notices. When a footprint cannot be
determined, the full window list is returned.

### Batches by catalogue, not by compute

Neither sensor holds a year of catalogue items. S2 streams the catalogue a month at a time
(`stream_stac_monthly`), holding the current and the prefetched month. S1 walks its window in batches of
`batch_days` (default 30), and plans every date of a batch when it is queried.

- Days are **solar** days on both sides, per
  [solar-days.md](solar-days.md#the-offset-arithmetic-must-match-the-loaders).
- S1's batches *own* ranges that do not overlap, and *query* a day past each end, so a solar day on a
  boundary is complete for the batch that owns it.
- The burst census that decides which of two overlapping bursts supplies a pixel covers the whole window
  once, so `batch_days` never changes which burst wins — see
  [Which burst wins an overlap](radar.md#which-burst-wins-an-overlap).
- A batch boundary is **not** a credential checkpoint: see
  [Renewal runs on a timer](authentication.md#renewal-runs-on-a-timer-not-on-the-work-loop).

## Keeping the pool busy

### Batching dates into one commit (`batch_dates`, `batch_blocks_per_process`)

Every batch ends with the pool draining: its last few blocks finish while the other processes wait. A larger
batch spreads that wait over more work, and lets one date's slow blocks run beside another's. S1 commits every
date on its own; this is S2's.

A batch fills with consecutive dates until it reaches either limit:

- **4 blocks per process** (`BATCH_BLOCKS_PER_PROCESS`): 1,152 on 288 processes. A dense date fills it alone.
- **16 dates** (`AUTO_BATCH_DATES`), which only sparse dates reach.

Both are provisional: Phase 0 ran with them, and neither has been swept. What a larger batch costs is that
more is lost when a leg fails: a batch commits all of its dates or none.

Blocks start costliest first across the whole batch, by how many sources each reads, so that the slow ones
are not what is left at the end.

Details that surprise:

- Batches are decided from geometry, before any date is gated, so a date that then fails the gate still used
  its share. A date whose imagery reaches no live window takes none.
- Each streamed month ends its own last batch.
- If a source in a batch will not read, the batch's dates are written one at a time, so that at most one date
  is lost — see [error-handling.md](error-handling.md).

### Preparing the next batch during the write (`pipeline_dates`)

While a batch writes, the next one is planned and gated on a background thread, in the same pool.

```text
One batch at a time — every batch waits out its own preparation:
 │ prep 1 │◄──── write 1 ────►│ prep 2 │◄──── write 2 ────►│ prep 3 │◄──── write 3 ────►│

Pipelined — the next batch is prepared during the current write:
 │ prep 1 │◄──── write 1 ────►│◄──── write 2 ────►│◄──── write 3 ────►│
          │ prep 2 │          │ prep 3 │          │ prep 4 │
```

On by default. A batch's dates are gated together, because one sparse date's few SCL blocks would leave most
of the pool idle. The write stays serial and in date order. Preparation must be **side-effect-free**, which is
what makes both modes leave identical stores; a parity test holds that, with a date that fails the gate
mid-run.

S1 has no coverage gate, and prepares its next batch's query and plans the same way (`pipeline_batches`).

### Several legs on one machine

A pool is never busy all the time: one S2 leg alone kept a 192-vCPU box 65% busy. Other legs on the same
machine can use what it leaves, so give a leg a CPU *reservation*, not a limit. They also share what the
machine has one of:

- **DNS.** The VPC resolver drops queries past 1,024 packets a second per network interface. One leg reached
  that; retried reads look the host up again, and none failed for it.
- **The credential endpoint.** One process per leg asks it, not every worker.

No run has yet had several legs on one machine.

## Reading a run's logs

| Line | Says |
|---|---|
| `Block pool: busy=…/… queued=… blocks/s=… mem=… rx=… tx=…` | Every 30 s: is the leg short of work (`busy` low, `queued` 0) or short of machine |
| `Batch timings …` | One S2 batch: planning, gate and write time, `stall`, `chunks`, and `total` since the last commit |
| `Stage timings …`, `Pipeline date=…` | The same for a date that committed alone |
| `S1 stage timings …`, `S1 batch timings …` | The radar leg's dates and batches |
| `Block pool lost …` | A worker died or none finished in time. The first loss is retried on a new pool, the second fails the leg |

`stall` is the preparation the previous write could not cover, and is the pipeline's health: near zero when
preparation hides fully. **`hidden` is not a saving.** It is time on a background thread that spans the
concurrent write, so it grows with contention.

`te-ingest-log-queries` collects all of these over a run: see
[`profiling/ingest/README.md`](../../src/tessera_embeddings/profiling/ingest/README.md).

## has_new_stac_dates pre-check

**Not yet wired into any flow** — this section describes something unbuilt, kept because the
reasons are worth having written down. `has_new_stac_dates` is meant to run before a leg is
dispatched: it queries the STAC catalog and checks for new dates without reading any raster data, so a
flow could exit early when nothing is new.

An overlapping date range is no longer a correctness problem:
each ROI ingest begins the day after the newest date its store holds, and a window wholly below
that line returns a skip without querying (see [Where a resumed run starts](error-handling.md#where-a-resumed-run-starts)). What the pre-check
would still buy is avoiding the leg's container, since the skip is decided inside the ingest. Tracked in
[issue #47](https://github.com/dClimate/tessera-embeddings/issues/47); when wiring it, do not
share one OPERA `item_provider_fn` between the pre-check and the real query, because the provider
re-queries CMR on every call.


# Capturing dropped radar dates before the mosaics are deleted

The v2 campaign stages radar provenance with a defect that only the mosaics can repair, and the
campaign deletes each cell's mosaics once the cell lands. This document records what was captured
from those mosaics before deletion, where it is, and how a later job turns it into the provenance
patch. The per-cell status is in
[`radar-dropped-capture-manifest.csv`](radar-dropped-capture-manifest.csv). The code is in
[`scripts/radar_dropped_capture/`](../../scripts/radar_dropped_capture/).

## The defect

The inference loader reads radar one strip at a time. A strip is a band of whole rows across the
2048-px tile, and its height is set at run time from the tile's optical depth (`strip_h` in
`inference/actors.py`; 256 rows at least, the whole tile at most). `_load_sar_bands_from_zarr`
drops a date from a strip when VV is zero at every pixel of the strip:

```python
valid_t = (vv != 0).any(axis=(1, 2))   # vv is (dates, strip rows, tile width)
```

The dB transform stores backscatter below about −25 dB as zero, so over calm water a real
measurement can floor a whole strip to zero (#292). Until PR #294, `_load_sar_orbit` read the
source index only for the dates it kept. A dropped date therefore recorded **0** at every pixel of
that strip, which a reader takes to mean that no granule covered the pixel. With #294 the
dropped date records **minus the source index**: the granule had data, and the model rejected it.

Tiles staged before #294 ships carry the 0s. Repairing them needs each dropped date's source index,
and that lives only in the mosaic.

## What was captured

`capture.py` reads each radar mosaic, `mosaics/<zone>/<year>/sar_<orbit>.zarr` in
`global-tessera-inputs`, read-only, at its `main` tip. It works through the mosaic's 4096-px
shards and visits every slot (mosaic time index) for which the shard's `source_index` chunk
exists. For each 2048-px tile in the shard, it computes `rowany`: for each tile row, whether VV is
nonzero anywhere across the full tile width.

A strip can only drop if every one of its rows has `rowany` false. The capture therefore saves a
record for a tile and slot when at least one row has `rowany` false and some `source_index` above
0. The record holds the raw uint16 `source_index` over the whole tile, zeroed outside those rows.
Because this works row by row, it covers every possible strip plan without knowing which one the
run used.

A slot absent from the shard's chunk index has no granule anywhere in the shard, so it has nothing
to capture and is not visited.

### Layout

Everything is under `s3://global-tessera-embeddings/_radar-dropped-capture/<zone>/<year>/<orbit>/`,
with `orbit` either `ascending` or `descending`:

| object | contents |
|---|---|
| `meta.json` | `store`, `snapshot` (the mosaic's icechunk snapshot ID that was read), `shard_px` (4096), `tile_px` (2048), `shape` of the mosaic arrays, `slot_time` and `slot_day` (the time coordinate and its solar day, for every slot), and `shards_with_index` (the number of shards in the chunk index) |
| `shard_<sy>_<sx>.npz` | One per shard in the chunk index. The arrays are listed below. |
| `part_<p>of<n>.json` | Written when a capture task finishes its part. It holds counts, the snapshot and the elapsed seconds. |

Each `shard_<sy>_<sx>.npz` holds these arrays:

| array | shape, dtype | meaning |
|---|---|---|
| `checked` | (n, 3) int32 | every `(tile_row, tile_col, slot)` examined, whether or not it has a record |
| `tile` | (k, 2) int32 | `tile_row, tile_col` of each record; the tile label is `chunk_<row>_<col>` |
| `slot` | (k,) int32 | the mosaic time index |
| `shape` | (k, 2) int32 | the tile's height and width, as staged |
| `rowany` | (k, 256) uint8 | `np.packbits` of the 2048-row test, padded with false beyond the tile's height |
| `si_off`, `si_blob` | (k+1,) int64; uint8 | record i's index is `si_blob[si_off[i]:si_off[i+1]]`, Blosc zstd 3 bitshuffle (`numcodecs.Blosc`) of a `(height, width)` uint16 array |

Tile `(r, c)` covers mosaic rows `r*2048 : r*2048+height` and columns `c*2048 : c*2048+width`.
These are the staged tile's own pixel grid (`inference/chunk_spec.enumerate_chunks`).

### Completeness

A cell-orbit is complete when every part of its partition has written its `part_*.json` and the
number of `shard_*.npz` files equals `meta.json`'s `shards_with_index`. The manifest checks both.
A `(tile, slot)` pair falls into one of three cases:

- It appears in `checked` with a record: captured.
- It appears in `checked` with no record: checked, with nothing to capture.
- It is absent from `checked`: its shard had no granule at that slot, so there is nothing to
  capture.

A shard file is written whole or not at all. A rerun skips the shards that already have a file.

## Turning the capture into the patch

For each staged or published tile and each radar sensor (`s1_asc` reads `ascending`, `s1_desc`
reads `descending`):

1. **Check the snapshot.** The run's `snapshot_s1_asc` or `snapshot_s1_desc` attribute must equal
   `meta.json`'s `snapshot`. Refuse the tile if it does not, because the capture describes a
   different mosaic.
2. **Rewrite the planes.** For each record of the tile whose slot is in the run's time window
   (`_filter_times_from_zarr`), decode the index. Wherever the staged plane for that slot is 0
   and the index is above 0, write minus the index. If the run staged no plane for that slot,
   every strip dropped it, so start from a zero plane.

   No strip plan is needed. A kept date always records a nonzero value wherever the index is
   above 0, so a staged 0 under a positive index can only come from a dropped strip. For a holes
   update, apply the rewrite only inside the run's `update_pixels`.
3. **Recompute the per-date summary.** Recompute `sources` (the fusion positions present) for each
   rewritten date, and add the dates that were previously absent. `valid_px` counts only positive
   values, so the rewrite leaves it unchanged.

## Verification

`verify.py` runs in-region. For each chosen record it loads the tile over a one-month window
around the record's slot, once with main's `_load_sar_orbit` and once with #294's version (the
three changed lines are inlined). It does this at two strip plans: eight 256-row strips, and one
2048-row strip. It applies step 2 above to main's planes using every capture of that tile, and
requires the result to equal #294's planes exactly, for every slot in the window.

On 48N-2020 (mosaic snapshots `CQ0ZG2TC54Z196EVXMGG` ascending and `PRKZWCJ1208D9B9CR6M0`
descending) it matched exactly on every tile tried. The tiles were picked because a 256-row strip
of theirs drops:

| orbit | tile | slot (day) | pixels rewritten, 256-row strips | full-tile strip |
|---|---|---|---|---|
| ascending | `chunk_443_20` | 101 (2020-05-01) | 1,572,864 | 0 |
| ascending | `chunk_444_0` | 99 (2020-04-29) | 620,405 | 0 |
| ascending | `chunk_399_8` | 269 (2020-11-15) | 2,742 | 0 |
| ascending | `chunk_440_22` | 101 (2020-05-01) | 108 | 0 |
| descending | `chunk_438_30` | 274 (2020-10-01) | 2,621,440 | 0 |
| descending | `chunk_233_5` | 39 (2020-02-09) | 26 | 0 |
| descending | `chunk_233_5` | 207 (2020-07-26) | 2 | 0 |

The full-tile column is the negative control. With one 2048-row strip none of these dates
drops, so the rule must rewrite nothing, and it rewrote nothing. Three further tiles whose
records drop no strip at either height also matched with nothing rewritten.

Drops are rare. Across 48N-2020's 724,228 tile-slots checked, 871 had a record, and 18 had a
fully dropped aligned 256-row strip.

## Deletion, and which cells need this

`fill_zones_sequential.py` deletes mosaics in its `cleanup`, which removes
`mosaics/<zone>/<year>` (reflectance and both radar stores) once the cell's fill lands, meaning
after assembly. `run_global_campaign` turns this on by default (`cleanup_mosaics=True`) and also
sweeps the mosaics of cells already complete at start (`sweep_orphan_mosaics`). The campaign logs
show no campaign mosaic deleted as of 2026-12-09, so no cell has been lost.

Every cell inferred before #294 is deployed needs the capture. Cells inferred after it do not.
The manifest is the record of which cells are captured. On 2026-12-09, 30 cells had mosaics.
The 14 whose ingest had completed were captured that day; 9 of them already had staged tiles. The
other 16 were still ingesting, and more cells appear as the campaign ingests them.

`capture.py` refuses a mosaic without `ingest_completed_at`. A capture of a mosaic that is still
being written would be incomplete, and it would compete with the mosaic's writer.
`poll_deferred.py`, below, captures each later cell once its ingest completes. 33N-2019 and 33N-2020 were
started early by mistake and stopped part-way. Their shard files describe a mid-ingest snapshot
and must not be used. The manifest marks them `pending: ingesting` while ingest runs and `stale`
once their snapshot is no longer the mosaic's tip. The poller deletes them before it recaptures. `capture.py`
also refuses to add to an output that holds a different snapshot's capture.

If a cell's mosaics had already gone, the STAC catalogue could not rebuild its record. Granule
footprints say where a granule had data, but whether a strip dropped depends on whether its VV
floored to zero, which only the backscatter values can tell. Rebuilding would mean re-ingesting
the radar for that cell.

## Running it

`launch.sh <script> <args>` runs one Fargate task on the prod inference flow-runner task
definition, with the fill runners' subnet and security group and `startedBy=radar-capture`. The
command fetches the script from `_radar-dropped-capture/_code/` and runs it, so no Prefect worker
starts. `capture.py <zone> <year> <orbit> <part> <nparts>` captures the shards whose row index is
`part` mod `nparts`. The campaign used 8 parts per orbit (32 for 48N-2020), with 4 read threads
per task: 16 threads drew S3 `SlowDown` on the mosaic prefixes. A part retries a shard after an
error, with backoff, before it fails. A failed part is simply relaunched, because the shards
already written are skipped.

`poll_deferred.py` runs as one long-lived Fargate task (1 vCPU, 4 GB, `startedBy=radar-capture-poller`)
on the same task definition. Every ten minutes it lists the cells under `mosaics/`, and launches the
16 parts of each new cell once its ingest completes, one launch every 15 s. Its state is in
`_radar-dropped-capture/_poller/`, so a restarted poller resumes. The live poller's state was seeded
with the cells captured by hand. A poller started without state still skips them: it records a cell
as captured when both orbits hold a complete capture of the mosaic's current tip. It should be stopped once every
cell inferred before #294's deployment is captured.

It cannot pause itself on S3 `SlowDown`, because the runner role cannot read logs. The operator's
health check enforces that, by stopping the poller task.

Before the campaign stops, `manifest.py --gate` lists every zone-year with staged tiles and exits 1,
naming each cell-orbit, unless all of them are `done`. `manifest.py <out.csv> [zone/year ...]`
rebuilds the manifest from S3. Its count columns are summed from the part files, so they
undercount where a part was stopped and rerun; the shard files themselves are complete.

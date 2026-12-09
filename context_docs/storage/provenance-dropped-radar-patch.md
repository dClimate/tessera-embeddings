# Patching dropped radar dates in the provenance record

A one-off correction to the `pixel_sources` planes that runs staged before
[#294](https://github.com/dClimate/tessera-embeddings/pull/294) published. The tool is
`scripts/maintenance/patch_provenance_dropped_radar.py`. Its input is a capture of the mosaics'
radar source index, saved before the campaign deletes the mosaics, as
[radar-dropped-dates-capture.md](radar-dropped-dates-capture.md) describes (on the branch
`chore/radar-dropped-capture` until it merges). `read_capture` reads that layout under
`--capture`, normally `s3://global-tessera-embeddings/_radar-dropped-capture`.

## What is wrong

The provenance record ([ADR 035](../decisions/035-a-provenance-record-for-the-published-store.md))
stores one signed value per pixel, sensor and date. A positive value names the granule the model
used. A negative value names a granule that had data the model rejected. 0 means no granule had
data. The value's magnitude is the mosaic's `source_index` at that pixel and slot.

The inference loader reads radar in horizontal strips of a tile. When VV is 0 at every pixel of a
strip on some date, it drops that date from the strip's model input (`_load_sar_bands_from_zarr`
in `inference/data_loading.py`). Before #294 it also staged no provenance for that strip and date,
so the published plane holds 0 ("no granule") there, even though a granule covered those pixels.
Dark surfaces cause this: the decibel transform stores backscatter below about −25 dB as 0
([#292](https://github.com/dClimate/tessera-embeddings/issues/292)). #294 records minus the index
there instead, as it does for a single pixel that falls below that floor. The embeddings are
unaffected. Only the record misreports these pixels.

**Which zone-years are affected.** Every zone-year whose provenance was published by a run staged
before #294 deployed. In practice that is every v2 zone-year assembled before that date. Within
them, only tiles and orbits where a whole strip was VV-dark on some date are affected. This is
common over open water and rare inland. A run staged after #294 already holds the right values,
and the patch leaves it unchanged (see below), so the operator can pass every published zone-year
without sorting runs by date.

## Exactly which values change

A cell is named by its fill zone and year, as the capture names it (`utm37n/2020`); a v2 half
publishes into its column's registry group (`utm37`). For each run group
`<group>/<year>/<run_id>` and each captured tile, orbit and slot, a value is
rewritten only if all of the following hold:

1. it is currently 0;
2. the captured `source_index` at that pixel is above 0;
3. the run staged a record for that tile and orbit, meaning its `shard_dates` table has rows for
   them;
4. for a holes update, the pixel is inside the run's `update_pixels` mask.

The new value is minus the captured index. Nothing else changes: positive and negative values, 0s
where the capture names no granule, other sensors, other tiles, and other zone-years all stay as
they are.

The rule picks out exactly the dropped strips, whatever rows the capture spans. In a strip the
loader kept, the plane holds plus or minus the index wherever the index is above 0, so it is never
0 there. The capture keeps the index on every row whose VV is 0 across the tile's full width.
Every dropped strip is made of such rows, so the capture covers it. The capture may also cover
rows in kept strips, and the rule leaves those alone.

**Refusals.**
- If a non-zero plane value disagrees with the captured index, the capture describes another
  mosaic than the one the run read. The whole zone-year is refused (`CaptureMismatchError`) before
  anything is committed.
- An orbit whose capture is incomplete (a missing `part_*.json`, or fewer shard files than
  `meta.json`'s `shards_with_index`) is refused (`CaptureIncompleteError`), because it may not
  name every dropped strip. Re-run the capture's missing parts first.
- An orbit with no capture at all (no `meta.json`) is refused (`CaptureIncompleteError`) as soon as
  a run that shares a tile with the capture has `shard_dates` rows for that orbit. A complete
  capture writes `meta.json` even when it found nothing, so a missing one means the capture never
  ran for that orbit.
- For a run whose `snapshot_s1_asc` or `snapshot_s1_desc` attribute differs from the snapshot the
  capture read, that orbit is skipped, and the skip is printed.
- Only slots whose solar day falls in the cell's year are used, the window a fill reads.
- A tile and orbit with no `shard_dates` row at all is left alone. That would mean every strip
  dropped every date of the year; the capture's own description would patch it from a zero plane,
  but a tile that staged nothing for a sensor cannot be told apart from one whose actor never read
  it.

**The `shard_dates` table follows the planes.** Each row lists the granules (`sources`) and the
model-valid pixel count (`valid_px`) of one tile, sensor and date, derived from the plane. After
the planes change, the rows of the captured slots are derived again, the same way publication
derives them. A dropped date gains its granule in `sources`. A date the tile dropped in every
strip, which had no row, gains one with `valid_px` 0. `valid_px` never changes, because the patch
writes only negative values.

## How it commits

All of a zone-year's writes go into one icechunk session on `main` of the registry's
`pixel_sources.icechunk` and land as one commit. The commit message is
`provenance patch #292: dropped radar dates <zone>/<year>`. Before that commit, the snapshot it
builds on is tagged `pre-radar-drop-patch-<zone>-<year>`. Other zone-years keep committing to the
same store throughout, so the commit rebases (`commit_with_rebase`). The patch touches only its own
zone-year's run groups, so a rebase cannot conflict. The run's `shard_dates` Parquet file is then
rewritten whole, as publication writes it. A cell with nothing to change creates no commit, no tag
and no file.

Patch a zone-year only after its assembly has finished. A retried publication of a run made before
#294 would overwrite the run group with the old 0s. Re-running the patch afterwards repairs that.

## Verification

**Before writing.** Run a dry run (the default) over the cells. It writes nothing to the store, not
even chunk objects that no commit references. It prints the number of values it
would change for each run, tile, orbit and slot, and a total for each cell. A mismatch refusal or a
snapshot skip is visible here, before anything is written. If the capture records which dates were
dropped, compare that list with the printed slots. For a zone-year from #292 (utm37n/2020, tile
`chunk_224_10`, descending), the counts should be of the same order as the 3.6 M strip-shaped zeros
that issue measured on slot 241.

**After writing.**
1. Run the dry run again. It must report 0 values. That proves no captured pixel is still 0 where
   the capture names a granule.
2. Run `repo.diff(from_tag="pre-radar-drop-patch-<zone>-<year>", to_snapshot_id=<the patch
   commit>)`. Under `/<group>/<year>/` it must list only `s1_asc` and `s1_desc` chunks of the
   captured tiles. Other zone-years' commits that landed in between also appear in the diff, under
   their own paths.
3. Read one patched tile at the tag and at `main`. Every pixel that differs must have been 0 and
   must now be negative.

## Rollback

The patch never deletes the earlier values: the tag keeps the snapshot before the patch readable.
To undo a zone-year, run `--rollback --apply`. It reads the tagged values over the same captured
windows, writes them back in a new commit (`rollback of provenance patch …`), and derives the
`shard_dates` rows again. Resetting `main` to the tag would also undo every other zone-year's
commits since then, so do not do that. A run group created after the tag is skipped, because the
patch never touched it. The rollback needs the same capture the patch used.

## Re-running and resuming

The script holds no state of its own. Every decision is read from the store. A value it has
already rewritten is no longer 0, so a second run finds nothing to do. It makes no commit and
writes no file. Interruptions resume as follows:

- **Before the commit:** nothing was written. Run it again.
- **Between the commit and the `shard_dates` write:** run it again. The planes are a no-op this
  time, and the rows are still derived from them and written. The rows are compared with the
  planes on every run, not only when a value changes.
- **After tagging but before committing:** the existing tag still names the snapshot before the
  patch, and it is kept.

## Where it runs, and what it costs

Run it in us-west-2, on a host in the account that can read the capture and write the registry.
For the published registry, that means the role named by `PUBLISHED_STORE_WRITER_ROLE_ARN`, as a
fill uses it. Every read and write is a registry object, and a laptop would pull them across
regions.

For each captured tile and orbit, the script reads that run's plane shard once and writes it once.
A radar plane shard holds every slot of the year for one 2048 × 2048 tile: 0.07–4.6 MB compressed
for each orbit ([provenance-dev-verification.md](provenance-dev-verification.md)). Decompressed,
it is about 8 MiB per slot, so 0.5–1 GiB for a year of 60–120 slots. One tile is in memory at a
time: the capture is held compressed and each tile's index arrays are decoded only when the
script reaches that tile, and a holes run's 4 MiB `update_pixels` mask is read for one tile at a
time too, so a host with 8 GiB is enough.

Time scales with the number of captured tile-orbits, which only the capture's manifest will show.
A tile-orbit costs one object read, decoding, re-encoding and one write. In the dev rehearsal, a
cell with one affected tile-orbit took 36 s as a whole task, start-up included, so most of that
is fixed cost. A zone-year with a thousand affected tile-orbits should take well under an hour.

## Zone-years with no capture

The patch needs the mosaic's index, which exists only in the mosaic or the capture. If the mosaic
was deleted before the capture reached it, the index cannot be recovered short of re-ingesting
radar for that zone-year, which is not worth it for a record of rejected data. For such a cell
the script fails when it reads the capture, and changes nothing. List these zone-years in
`docs/ingest/provenance.md`: there, a radar 0 at a dropped date stays 0, so the record
under-reports rejected radar, as it did before this patch.

## Dev rehearsal, 2026-12-09

The patch was rehearsed on `global-tessera-dev` against an independent oracle: the same cell
filled with #294's code. It passed.

**Setup.** A land mask of three 0.1° cells lit two tiles of utm37n for 2020: `chunk_224_10`, open
Black Sea, and `chunk_377_2`, in Sudan. These are the two tiles #292 found flooring heavily in
production. Each arm ran `run-global-campaign` from its own yield-embeddings dev branch:

- **Arm A**, the code before #294 (tessera-embeddings `main` at `8d3a749`), from
  `dev/global-tessera-prov-main`. It ingested the mosaics, kept them, and filled the cell, run
  `v2-utm37n-2020-d7fcc4ca`, in 56 minutes.
- **Arm B**, the same code plus #294 (`4c0b9df`), from `dev/global-tessera-prov294`. It filled the
  same tiles from arm A's mosaics, without ingesting, run `v2-utm37n-2020-365d2e97`, in 24 minutes.

Each arm had its own store and registry. Everything lived under `_prov-patch-rehearsal/` and has
since been deleted.

**Result.** Every step ran in-region, as a Fargate task on arm A's flow runner.

| step | result |
|---|---|
| capture (`chore/radar-dropped-capture`'s `capture.py`, its two bucket constants pointed at dev) | about 1 min an orbit; descending 680 tile-slots checked and 10 records, ascending 484 and 2 |
| compare before the patch | 3,637,248 values differ, all in `chunk_224_10`, descending, slot 126 (30 August), every one 0 in A and negative in B. That date's `shard_dates` row lists granules `[2, 4]` in A and `[0, 2, 4]` in B. Optical, ascending and the Sudan tile are identical |
| dry run | 3,637,248 values would change, on that tile, orbit and slot |
| apply | one commit; 36 s for the task, start-up included |
| compare | **equal**: every plane of all three sensors, and every `shard_dates` row |
| re-run | 0 values changed |
| rollback, then compare | 3,637,248 values restored; the difference from B is back exactly as before, rows included |
| apply again, then compare | equal |

The rehearsal found one defect, which is fixed. A v2 half such as `utm37n` publishes into its
column's registry group, `utm37`. The patch now takes the cell's fill zone, which names the
capture, and reads the registry group from the zone grid.

**Cost.** The two GPU clusters, each an m5.2xlarge head and g6e.xlarge workers, cost about $0.68
for arm A and $0.58 for arm B at list prices. The ingest's Fargate workers were not measured,
because ECS had stopped listing those tasks by the time this was written. The capture, patch and
comparison tasks ran for a minute or less each.

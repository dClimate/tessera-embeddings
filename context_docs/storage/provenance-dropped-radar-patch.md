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

For each run group `<zone>/<year>/<run_id>` and each captured tile, orbit and slot, a value is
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

**Before writing.** Run a dry run (the default) over the cells. It prints the number of values it
would change for each run, tile, orbit and slot, and a total for each cell. A mismatch refusal or a
snapshot skip is visible here, before anything is written. If the capture records which dates were
dropped, compare that list with the printed slots. For a zone-year from #292 (37N/2020, tile
`chunk_224_10`, descending), the counts should be of the same order as the 3.6 M strip-shaped zeros
that issue measured on slot 241.

**After writing.**
1. Run the dry run again. It must report 0 values. That proves no captured pixel is still 0 where
   the capture names a granule.
2. Run `repo.diff(from_tag="pre-radar-drop-patch-<zone>-<year>", to_snapshot_id=<the patch
   commit>)`. Under `/<zone>/<year>/` it must list only `s1_asc` and `s1_desc` chunks of the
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
script reaches that tile, so a host with 8 GiB is enough.

Time scales with the number of captured tile-orbits, which only the capture's manifest will show.
It is not yet measured. A tile-orbit costs one object read, decoding, re-encoding and one write,
which should take seconds. At that rate, a zone-year with a thousand affected tile-orbits would
take under an hour. The dev rehearsal below measures the real figure.

## Zone-years with no capture

The patch needs the mosaic's index, which exists only in the mosaic or the capture. If the mosaic
was deleted before the capture reached it, the index cannot be recovered short of re-ingesting
radar for that zone-year, which is not worth it for a record of rejected data. For such a cell
the script fails when it reads the capture, and changes nothing. List these zone-years in
`docs/ingest/provenance.md`: there, a radar 0 at a dropped date stays 0, so the record
under-reports rejected radar, as it did before this patch.

## Dev rehearsal (optional; not yet run)

The rehearsal is cheap and touches only `global-tessera-dev`:

1. Choose a dev zone-year whose provenance was published from mosaics that still exist. One way to
   get one is to fill a small `prov-test`-style mask over water, such as a coastal shard, with code
   from before #294.
2. Run the capture over it, writing to a scratch prefix.
3. Dry-run the patch and check the counts against strips found by hand.
4. Apply it, verify as above, roll it back, check the planes against the tag, and apply it again.
5. Re-fill the same cell with #294's code into a second scratch registry, and compare its planes
   with the patched ones. They must be equal. This is the independent check that the patch writes
   exactly what #294 would have written.

The rehearsal takes one small fill, a few minutes of capture, and seconds of patching. Ask before
running it.

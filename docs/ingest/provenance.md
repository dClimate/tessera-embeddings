# What the ingest records about its granules

When the `provenance` switch is on, the ingest writes two records into every mosaic it builds:
the list of granules fused into each day's slot, with the copies it dropped before the fuse, and,
for every pixel of the slot, which of the fused granules supplied it. Assembly later publishes them beside the registry, so a reader of the
store can answer "what imagery is behind this embedding" after the mosaics are deleted. This
document covers the ingest's half. The whole record, and why it is shaped as it is, is in
[`context_docs/storage/registry-provenance-plan.md`](../../context_docs/storage/registry-provenance-plan.md).

## The switch

The record is for the public global store, so it is on by default in the global store's flows and
off in the single-area ones, which Arbol's internal stores use. Nothing about a mosaic changes while
it is off.

| where | how it is set | default |
|---|---|---|
| the global store's flows (`ingest-zone-year`, `run-global-campaign`, `fill-zones-sequential`, targeted updates) | `ingest_settings.provenance` | on |
| the base ingest flows and their tasks | a flat `provenance` parameter | off |
| the domain functions | `ingest_s2_roi_reflectance(provenance=…)`, `ingest_s1_roi_sar(provenance=…)` | off |

The default sits on `IngestSettings` rather than on a deployment because a dispatch that passes any
`ingest_settings` replaces a registered dict whole. A dev test of the global store gets the record
too; pass `ingest_settings.provenance=false` to leave it out. **A targeted update to the v1.1
store must pass `ingest_settings.provenance=false`:** v1.1 publishes no record, and its mosaics were
built without one.

A mosaic records the choice in its ingest manifest as `provenance_version`, present only when the
record is on. Like the manifest's other terms it is checked on every write, and its absence means
off:

- a run with the switch on refuses a store seeded with it off, or seeded before the field existed;
- a run with the switch off refuses a store seeded with it on, so a granule list can never fall
  short of its time axis;
- a store from before the field resumes only with the switch off, so an existing dev mosaic built
  without the record needs `ingest_settings.provenance=false`.

The zone-year completion marker carries `provenance: true` when the switch is on, so a finished
mosaic marked without the record is refused by a run that wants it rather than embedded silently.

## The granule list

The mosaic gains a one-dimensional `granules` array along `time`, holding one JSON string per
slot. Each string is the day's granules in fusion order, then the copies the ingest dropped before
the fuse, one object per granule:

| field | meaning |
|---|---|
| `granule_id` | the catalogue id of the copy |
| `status` | `fused`; or `duplicate`, `unreadable` or `missing_bands` for a copy dropped before the fuse (below) |
| `image_key` | which image it is a copy of: Sentinel-2 `<datatake>/<datastrip sensing start>`, Sentinel-1 the burst id |
| `platform` | `S2A`, `S1C` and so on, from the id |
| `acquired_at` | the acquisition instant, which solar-day normalisation never overwrites |
| `cloud_cover`, `processing_baseline`, `product_uri` | Sentinel-2 only; null for radar |
| `provider`, `collection`, `stac_item_url` | where the item came from; the URL is rebuilt from the catalogue, collection and id |
| `assets` | asset key to the exact URL the loader read, after any bucket rewrite |
| `stepped_down` | this copy replaced one that would not read ([the fallback ladder](duplicate-copies.md#the-fallback-ladder)) |
| `geometry`, `bbox` | the footprint as the catalogue published it |

**Dropped copies.** The Sentinel-2 ingest keeps one copy of each image of a tile-date and holds
the others back as a [fallback ladder](duplicate-copies.md#the-fallback-ladder). Each copy held
back is marked `duplicate`. When a kept copy will not read and the ladder swaps in another, the
copy that failed is marked `unreadable` and its replacement `stepped_down`. Radar fuses every copy
of a burst, but the catalogue query sets aside a granule whose entry lacks its VV or VH file and
marks it `missing_bands`; the provider hands those back on a list of their own, so the loader never
sees them. All of these are listed after the fused granules, sorted by id. The marks live on the
catalogue items (`provenance.mark_dropped`, and `opera_query._granule_to_item` for radar) and are
cleared when a load reads the copy after all.

## Days skipped whole

A day the ingest considered and skipped writes no slot, so its list has nowhere to go beside its
pixels. The mosaic holds it instead in two one-dimensional arrays along `skipped_day`: the
`skipped_days` themselves and their `skipped_granules` lists, in the same shape as a slot's list.
Every copy is listed with the day's reason as its `status`, unless it was already dropped for its
own:

| why the day was skipped | `status` |
|---|---|
| too little clear ground for the coverage gate (optical) | `low_coverage` |
| no single offset correction fits the day's images (optical) | `producer_conflict` |
| every copy of some image failed to read (both sensors) | `unreadable` |

A day whose imagery reaches no live window is not recorded: none of it covered a pixel the store
embeds. The record is kept whether or not the `provenance` switch is on.

`provenance.SkippedDays` commits each day in a commit of its own as it is skipped
(`zarr_store.record_skipped_days`). The mosaic is created by a leg's first write, so a day skipped
before that waits in memory and is committed right after it. A skipped day never moves where a
resumed ingest restarts, so a crash before its commit is recovered when the retry reaches the day
again, and a day recorded twice keeps the latest list.

The list for a date is appended in the same Icechunk commit as the date's pixels, under both the
per-date and the batched write. A date that did not commit has no slot and no list, and a resumed
ingest skips dates already on the axis, so a list is written once and never touched again.

## The source index

The mosaic also gains a `source_index` band, `uint16`, one value per pixel per slot: the
granule's position in the day's fusion order plus one, or zero where no granule had data. It is
16 bits because a day's fusion order is zone-wide, and a long land zone can hold more than 255
scenes or bursts in one day. The model never reads it as a band; the inference actor reads it
beside each sensor's mask to stage its shard's share of the record
([inference README](../../src/tessera_embeddings/inference/README.md)).

odc's fuser keeps the first granule with data at each pixel and reports nothing about which one
that was. So one band per sensor — SCL for optical, VV for radar, the band each sensor's
validity is judged on — is read through a reader that packs the granule's position into the high
bits of every pixel it returns:

```text
  granule k's pixel  ──▶  (k + 1) << native bits | native bits      or 0 where the pixel is nodata
                                    │
  odc's fuser, unchanged: fills only where the destination is still 0, so the first granule
  with data wins, exactly as before
                                    │
  split after the load  ──▶  the band, identical to an unpacked load,  and  source_index
```

The packed value is zero exactly where the fuser's own nodata test says the granule has no data,
so the packed fuse keeps the same granule the plain fuse would, and the band comes back
bit-identical. The band is still read once, in its native dtype and resampling, and no fuse is
added. SCL packs into `uint32` and VV into `uint64` while it is in flight, and the index is one
more array for every window to write.

The parser stamps each mask-band source with its granule's position and native metadata
(`stac.SourceParser`), and the reader packs as it reads (`stac._SourceReader`) — the same
per-source hook that removes the Sentinel-2 reflectance offset. Positions are stamped on the
items just before the load (`provenance.stamp_fusion_positions`), so the granule list built from
them afterwards (`provenance.day_granules`) numbers the granules exactly as the index does.

On the optical path the index is masked to the ROI only, like SCL: it names the granule behind
every pixel, cloudy or clear. The model's stage later negates it wherever its own validity test
rejects the observation, so the published record keeps the granule behind a cloudy pixel and marks
it as not used. On the radar path the dB transform runs over the bands before the index
is added, so the index is never rescaled. The index follows the granule's own data, not the
stored value. The transform's floor sits at about −25 dB of true backscatter
([radar.md](radar.md#backscatter-to-decibels)), so over dark surfaces such as calm water a real
measurement is stored as zero in both bands, the store's nodata, while the index still names the
granule that supplied it. The model's validity test rejects such a pixel, and the published record
names the granule as rejected. A negative radar value therefore means the granule had data here
and the model did not use it, not that the pixel lay outside the granule's footprint: either both
bands fell below the floor, or VV did across the loader's whole strip on that date, which drops the
date from the model's input.

## What it costs

The granule lists are about 150 MB for a land-dense zone-year, inside the mosaic; published as the
`granules` table they are about 160 MB, the same lists in another encoding. The index band adds two
bytes a pixel per slot before compression; compressed, it is about 0.1% of an optical mosaic and
0.3% of a radar one, for as long as the mosaic exists.

The record's ingest time cost is inside run-to-run variation. Over seven paired runs of a dense
zone (35N, one week), per-date write time with the record on divided by off was 1.12, 1.01 and 0.87
for optical and 1.31, 1.30, 0.87 and 1.37 for radar, while the same arm varied up to 28% between
runs and workers sat at 30–48% CPU: the ingest is read-bound, and the record's arithmetic is about
40 ms per 4,096² chunk. What it adds for certain is one more chunk write per date, the index's: +8%
Dask tasks on an optical graph, +20% on a radar one. The write graph is fused before the compute
(`zarr_store._write_windows_overlapped`), which folds the index's cast into its write. The paired
measurements are in
[`provenance-dev-verification.md`](../../context_docs/storage/provenance-dev-verification.md).

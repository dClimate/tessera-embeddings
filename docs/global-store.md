# The global TESSERA store

A published dataset of satellite embeddings covering the world's land, one value per 10-metre
pixel per year. Each section links onward to the reference that goes deeper.

## What it is

[TESSERA](https://github.com/ucam-eo/tessera) is a geospatial foundation model. It reads a year of
satellite imagery over a pixel and returns 192 numbers summarising what that pixel looked like
across the year; this store publishes the first 128 of them. Those numbers work as input features
for classification, regression or change detection, so you can train against them without handling
raw imagery.

| | |
|---|---|
| resolution | 10 m per pixel |
| embedding | 128 dimensions, stored as int8 with a per-pixel scale |
| time steps | 9 — one per calendar year, 2017 to 2025 |
| each step covers | 1 January to 31 December |
| extent | land between 59.45°S and 83.65°N, poles and Antarctica excluded |
| land mask | GeoTESSERA's, delivered as 0.1° tiles (see below) |
| model | TESSERA v1.1, the AWS-optimised checkpoint (`tessera_v1_1_aws_encoder.pt`) |

The embeddings are quantised: each pixel-year holds 128 int8 values plus one float32
`scales` value, and multiplying the two recovers the original numbers. An unembedded pixel
has a `NaN` scale, which makes `scales` the array to ask about coverage.

The store records all of this in its root attributes, so you can check it against the data:
`geoemb:model` (`https://geotessera.org/model/1.1`), `checkpoint_id`, `geoemb:gsd`,
`geoemb:dimensions`, `geoemb:source_data` listing the Sentinel-2 and OPERA archives it read,
`optical_min_obs`, the quality rule described below, and, where recorded, `inference_stack`, the
PyTorch and CUDA that computed the embeddings (every published year: PyTorch 2.5.1 with CUDA 12.1).
A store seeded with a land mask also records it as `land_mask`: the registry's address, SHA-256 and
cell count, as given to the seed. It names the mask the store was seeded for; nothing checks later fills or updates against it, and an update may deliberately use another. The v1.1 store predates this and records none (see "What counts as land").
Every write into the store must match all of these; moving the store to another PyTorch is a
deliberate restamp after an equivalence check, not a flag. Each zone group adds its own `crs`, `proj:*` and `spatial:*` metadata, plus `years_complete` and `runs`, the fill behind each
year. A year a targeted update has since rewritten in part also has `updates`, a list per year of
which tiles each update rewrote: read `runs[year]`, then `updates[year]` in order
([`updates.md`](updates.md)).

Sentinel-2B reached routine operations partway through 2017, so that year rests on fewer
observations than the rest. Fourteen zone-years across 2017–2021 were also never filled, and a
preallocated slot reads back as fill rather than erroring — so **check the year is listed in the
group's `years_complete` before using it**. 2022 onwards covers all 120 zones.

### What counts as land

The mask arrives from GeoTESSERA as about 1.59 million GeoTIFFs, one per 0.1° cell, at
`s3://tessera-embeddings/v1.1/global_0.1_degree_tiff_all/` alongside a `registry.txt` listing
them. Every listed tile is entirely ones, so the listing itself is the mask and there is no
per-pixel land signal to read. The seed records the registry it is given (`land_mask` on the
`seed-global-store` flow) on the store's root; the v1.1 store was seeded before it could, so its
mask is the one named here.

Coverage extends about one cell, roughly 11 km, into the sea, since some users wanted a
generous ocean margin. A tile counts as live when any cell's footprint touches it, so expect
embedded ocean near coastlines.

## How the data is organised

The store is an [Icechunk](https://icechunk.io) repository. Icechunk, from
[Earthmover](https://earthmover.io), is an open-source storage engine for
[Zarr](https://zarr.dev) arrays that adds database-style ACID transactions: a write either
lands completely or not at all, and any past state can be read back by snapshot. At this size
that matters, since a half-finished write to a plain Zarr hierarchy on object storage leaves
no way to tell which parts are good.

Inside the repository the data splits into 120 Zarr *groups*, one per
[UTM zone](https://en.wikipedia.org/wiki/Universal_Transverse_Mercator_coordinate_system)
north and south: `01N` through `60N`, `01S` through `60S`. Each group is projected in its own
zone's coordinate reference system, so zone 22 north is EPSG:32622 and so on. Two things
follow. A query spanning several zones has to reproject, since the groups share no grid. And
adjacent groups overlap by up to a shard, because each zone's extent is snapped outward to
whole shards — so a multi-zone mosaic must take each point from its nominal 6° UTM group, or it
duplicates ground and picks arbitrarily between two independently computed embeddings.

Each group carries the attributes and metadata required by the
[Zarr Spatial](https://github.com/zarr-conventions/spatial) and
[GeoEmbeddings](https://github.com/geo-embeddings/embeddings-zarr-convention) conventions, so
a reader can discover the projection and grid from the data itself. The GeoEmbeddings
attributes — `geoemb:model`, the dimension count, the quantisation provenance — sit on the ROOT
group only, so open the root separately for those.

### Chunks and shards

The atomic unit is a chunk of 256 × 256 pixels × 128 dimensions × 1 year. Chunks are grouped
8 × 8 into a shard of 2048 × 2048 pixels, which is one object in the store.

| | pixels | size |
|---|---|---|
| inner chunk | 256 × 256 × 128 × 1 year | 8.4 MB |
| shard | 2048 × 2048 × 128 × 1 year | 537 MB |

Both figures describe the `embeddings` array. It is stored as int8 with a separate float32
scale per pixel, and that quantisation is what holds a shard to 537 MB; dequantised in memory
the same data is four times the size. The remaining arrays are much smaller — a `scales`
chunk is 0.26 MB, an observation-count chunk 0.13 MB.

Writing whole 2048-pixel shards keeps the object count manageable across the globe, while the
256-pixel chunks inside them keep small reads small: a reader fetches the shard's index, then
only the byte ranges it overlaps.

### What a read costs

Measured on a compute instance in the bucket's own region, and on one across the continent.

| | same region | cross-region |
|---|---|---|
| opening the store | 169 ms | 902 ms |
| one pixel, all 128 dimensions | 325 ms | 486 ms |
| a 1000 × 1000 tile | 0.4 s | 1.4 s |
| a 4096 × 4096 block (2.1 GB) | 2.8 s | 9.8 s |

A single pixel costs about 8.65 MB on the wire: the smallest fetchable unit is one full-depth
chunk, and a usable read needs two — the embeddings chunk and the `scales` chunk that dequantises
it. Scattered point lookups are the expensive access pattern, a window far cheaper per pixel, and
running in `us-west-2` alongside the bucket is worth roughly three times on bulk reads.

## Reading it

You need the Icechunk library; xarray and Zarr alone cannot resolve an Icechunk snapshot. No
AWS account is needed, because the bucket allows anonymous reads. `scales` is PCodec-encoded, so
`numcodecs[pcodec]` is needed as well, and the Source Coop recipe below also needs `s3fs`.

### With Icechunk

To open group `33N`

```python
import icechunk, xarray as xr

storage = icechunk.s3_storage(
    bucket="tessera-embeddings", prefix="v1.1/dclimate.icechunk",
    region="us-west-2", anonymous=True,
)
repo = icechunk.Repository.open(storage)
session = repo.readonly_session(branch="main")
ds = xr.open_zarr(session.store, group="33N", consolidated=False,
                  decode_coords="all", chunks=None)
```

Pass no configuration object. The store carries settings already tuned for readers, and
supplying your own replaces them wholesale.

Multiply by `scales` for usable numbers — approximately, to within one quantisation step, not
exactly. The band dimension broadcasts, so no reshaping:

```python
window = ds.isel(time=8, northing=slice(661604, 661620), easting=slice(49252, 49268))
embeddings = window.embeddings * window.scales      # int8 x float32 -> float32
```

Unembedded pixels come out as `NaN` rather than a misleading zero.

`chunks=None` skips building a Dask task graph over the array's 8.67 million chunks, which is
usually much faster — but without Dask there is no lazy wrapper, so slice with `.sel` or `.isel`
before reading any values or touching the unsliced array attempts the full 66 TiB.

### Without Icechunk

A plain Zarr v3 copy is [hosted on Source Coop][sc] and opens with xarray or Zarr alone. It
carries the same eight arrays and the same `scales` treatment, so everything above about
dequantisation and coverage applies.

```python
import xarray as xr

ds = xr.open_zarr(
    "s3://tessera/tessera/zarr/v1.1-dclimate", group="utm33",
    storage_options={"anon": True, "endpoint_url": "https://data.source.coop"},
    consolidated=False, chunks=None,
)
```

Three differences to watch for. Groups are `utm01` to `utm60`, each spanning both
hemispheres, so there is no `33N`. Spatial coordinates are `x` and `y`. And `embeddings` is
ordered `(time, band, y, x)`, so while `embeddings * scales` still works — xarray broadcasts
by name — anything indexing by position needs adjusting. Use the `s3://` form with that
`endpoint_url` rather than the browser URL: plain HTTPS cannot list a directory, so xarray
finds no arrays and returns an empty dataset.

[sc]: https://source.coop/tessera/tessera/zarr/v1.1-dclimate

## Stores built with v2

Everything above describes the published v1.1 store. A store built with the v2 model differs in
four ways ([ADR 031](../context_docs/decisions/031-the-v2-store-chunks-the-band-axis-at-16.md)):

- **Zones are full UTM columns**, `utm01` to `utm60`, each spanning both hemispheres
  ([ADR 037](../context_docs/decisions/037-v2-stores-use-the-utm-zones-layout.md)), so there is no
  `33N`; the campaign fills each column as two halves, `utm33n` and `utm33s`.
- **The arrays sit one group deeper**, in each zone's level group `0`: open `group="utm33/0"`. The
  column group `utm33` keeps the attributes (`crs`, `proj:`, `spatial:`, `years_complete`,
  `halves_complete`, `runs`, `updates`) and declares itself a `multiscales` pyramid whose only
  level so far is `0`. The library's own `open_store(path, group="utm33")` descends into `0` for
  you and carries the column's attributes onto the dataset.
- **`embeddings` is `(time, band, y, x)`**, in shards of 16 dimensions cut into 512 × 512-pixel
  chunks of 4. v2's first 16, 32 and 64 dimensions each work as a shorter embedding, listed in the
  root's `embedding_prefixes`, and a read of the first 16 fetches an eighth of what all 128 cost.
  `embeddings * scales` still broadcasts by name. `scales` and the other arrays keep their 2,048²
  shards, in 512 × 512-pixel chunks.
- **Spatial coordinates are `y` and `x`.**

Read with zarr 3.3 or later, which fetches a shard's neighbouring chunks in a few merged requests.
With Dask, give it one task per shard rather than one per chunk, which halves the time even for
full vectors:

```python
ds = xr.open_zarr(session.store, group="utm33/0", consolidated=False,
                  chunks={"time": 1, "band": 16, "y": 2048, "x": 2048})
first16 = ds.embeddings.isel(band=slice(0, 16)) * ds.scales
```

## Input data

Each yearly embedding is computed from 10 bands of Sentinel-2 L2A optical imagery and 2 bands of
Sentinel-1 RTC OPERA radar, using every observation that survived ingest's per-date coverage gate,
subsampled where a pixel carried more than 256. Coverage is uneven for three reasons, and all
three show up in the per-pixel counts below.

Sentinel-2 L2A arrives partway through 2017, beginning with Europe. Radar coverage becomes
spottier over much of the world from 2022 to 2024. Sentinel-1B failed in December 2021; its
replacement Sentinel-1C launched on 5 December 2024 but [opened to users only on 26 March
2025][s1c], with commissioning taking priority until that May. About a quarter of the land has no
radar for those three years. The store shows the gap and the recovery: sampling a live tile in
zone 33N gives roughly 24 to 30 ascending radar observations a year through 2021, exactly zero
for 2022, 2023 and 2024, then 17.5 in 2025 — around 60% of the earlier rate, for the nine months
the satellite was publishing.

[s1c]: https://dataspace.copernicus.eu/news/2025-3-25-sentinel-1c-user-data-opening-26th-march

Equatorial and remote areas get less imagery in the first place: overpasses are less frequent at
low latitudes and over small islands, and equatorial cloud cover is persistently high.

## Quality rules

One rule decides whether a pixel is embedded: a minimum number of valid, cloud-free optical
observations across the year, `optical_min_obs`. The campaign's line is **one**, so every pixel
imaged clearly at least once is embedded; a pixel with none is left empty and reads back as the
array's fill value. The published v1.1 store was filled at 15
([ADR 028](../context_docs/decisions/028-embed-every-pixel-with-an-optical-observation.md)).

A filled store's line never changes. A targeted update can embed the pixels a lower line admits,
with a line of its own that applies to its tiles only ([`updates.md`](updates.md)), so the root's
`optical_min_obs` understates a zone-year an update has reached. Each tile's registry row
(`optical_min_obs`, `update_name`) and the zone's `updates[year]` records say which line it was last
judged against, and `cell_optical_min_obs` in `storage/update.py` gives a zone-year's loosest.

Fewer observations make a less reproducible embedding: below about 25, two independent embeddings
of the same ground disagree at two to four times the pipeline's own noise floor
([evidence](../context_docs/inference/minimum-optical-depth.md)). `s2_obs_count` is published per
pixel, so apply a stricter line when you read if your use needs one.

There is no radar threshold. A pixel with zero Sentinel-1 observations, ascending or
descending, is still embedded, and is fed a neutral radar input in place of the missing data.
Global radar availability is too unpredictable to require: insisting on it would have left large
parts of the world with no embeddings for several years, and radar-free pixels stay identifiable
afterwards.

## Telling good coverage from bad

Every zone group ships the evidence alongside the data. Three arrays count usable observations per
pixel per year — `s2_obs_count` for optical, `s1_asc_obs_count` and `s1_desc_obs_count` for radar
on each pass — and three more record which months held any observation: `s2_month_covered`,
`s1_asc_month_covered` and `s1_desc_month_covered`. Together they separate a pixel observed
steadily through the year from one observed in a single burst.

A radar-free pixel is exactly one with a finite `scales` value and
`s1_asc_obs_count + s1_desc_obs_count == 0`.

### The registry

Coverage across a wide area is better answered without opening the store, from a Parquet table
beside it at `s3://tessera-embeddings/v1.1/dclimate.registry/master/`: one row per 2048-pixel tile
per year, with its WGS84 bounding box, whether it was embedded, how many of its pixels the quality
rule refused and why, and how deep the imagery was where it fell short. Every fill keeps it
current, and a zone-year query takes about 1.7 seconds in-region, so use it to screen areas before
committing to a read. Read `refused_px` alongside `embedded`, since a tile can be marked embedded
and still be largely holes. [`registry.md`](registry.md) is the guide: the columns, example
queries, the traps, and how it is maintained.

## Going deeper

- The coverage registry beside the store: [`registry.md`](registry.md).
- The model and the method: [`ucam-eo/tessera`](https://github.com/ucam-eo/tessera), the
  University of Cambridge repository and papers.
- One area versus the whole world, and when to use which:
  [`single-vs-global.md`](single-vs-global.md).
- Reading this store in detail, including the method behind every measurement above and the
  audit confirming all 120 zones match the declared design:
  [`reading-the-published-store.md`](../context_docs/storage/reading-the-published-store.md).
- Ingesting imagery: [`ingest/README.md`](../src/tessera_embeddings/ingest/README.md).
- Running inference: [`inference/README.md`](../src/tessera_embeddings/inference/README.md).

# TESSERA v2 global embeddings

TESSERA is a geospatial foundation model from the University of Cambridge. For each 10-metre pixel
it reads a year of Sentinel-2 optical and Sentinel-1 radar images and returns 128 numbers, an
*embedding*, that summarise what the pixel looked like across that year. This dataset holds those
embeddings for the world's land, one per pixel per year, for 2019 to 2025, made with TESSERA v2. Use
them as input features for classification, regression or change detection instead of handling raw
imagery.

Anyone can read it anonymously, without an AWS account, from the `us-west-2` region. The embeddings
are released under CC0 (see "Licence, citation and contact" at the end).

## What is here

- `s3://tessera-embeddings/v2/dclimate.icechunk/`: the embeddings. This is an Icechunk repository,
  a versioned store of Zarr arrays: open it with the `icechunk` library as below, not by listing
  its files.
- `s3://tessera-embeddings/v2/dclimate.registry/`: the registry, a Parquet table with one row per
  tile per year saying what is covered and how well. Its guide is
  `s3://tessera-embeddings/v2/dclimate.registry/README.md`.
- `s3://tessera-embeddings/v2/dclimate.registry/provenance/`: which satellite images made each
  embedding. Its guide is `s3://tessera-embeddings/v2/dclimate.registry/provenance/README.md`.

## Terms used on these pages

- **zone**: one 6-degree UTM zone, both hemispheres together, named `utm01` to `utm60`. Each zone is
  one group of the store.
- **half**: the part of a zone north (`n`) or south (`s`) of the equator. Each half is processed
  separately, so a zone-year is published in two steps.
- **tile**: a square of 2048 by 2048 pixels, about 20 km on a side, named `chunk_<row>_<col>` by its
  position in the zone, counted from the north-west corner. The registry has one row per tile per
  year. Names containing `chunk` or `shard` in the registry and provenance record (`chunk_229_6`,
  `chunk_px`, `shard_dates`, `shard_px`) all mean this tile, not the smaller storage chunk below.
- **band**: one of the 128 dimensions of an embedding, not a spectral band.
- **scale**: each embedding is stored as 128 small integers and one multiplier, `scales`. Multiply
  them to recover the model's values.
- **quality rule**: the fewest cloud-free optical observations a pixel needs in a year to be
  embedded: 1 in v2. A pixel below it is *refused* and left empty.

| property | value |
|---|---|
| model | TESSERA v2, [`TESSERA-V-2.0-2B-L`](https://huggingface.co/geotessera/TESSERA-V-2.0-2B-L), weights file `v2_student_large.pt` |
| pixel size | 10 m |
| embedding | 128 dimensions, stored as `int8` with one `float32` scale per pixel |
| years | 2019 to 2025, each 1 January to 31 December |
| zones | 60 groups, `utm01` to `utm60` |
| quality rule | at least 1 cloud-free optical observation in the year |

The store's root attributes record the same facts (`geoemb:model`, `checkpoint_id`,
`geoemb:dimensions`, `embedding_prefixes`, `optical_min_obs`, `inference_stack`).

## Reading one pixel

Install `icechunk`, `xarray`, `zarr` 3.3 or later, `numcodecs[pcodec]` (for `scales`) and `pyproj`.

```python
import math

import icechunk, numpy as np, xarray as xr, zarr
from pyproj import Transformer


def place(lat, lon):
    """A point's zone, map coordinates, tile, and pixel row and column within the tile."""
    nn = min(max(math.floor((lon + 180) / 6) + 1, 1), 60)  # plain 6-degree zones: no Norway or Svalbard exceptions
    x, y = Transformer.from_crs(4326, 32600 + nn, always_xy=True).transform(lon, lat)  # EPSG:326NN, both hemispheres
    row = math.floor((9_338_880 - y) / 10)  # pixel row in the zone; row 0 is the north edge
    col = math.floor((x - 163_840) / 10)    # pixel column in the zone; column 0 is the west edge
    return f"utm{nn:02d}", x, y, f"chunk_{row // 2048}_{col // 2048}", row % 2048, col % 2048


zone, x, y, tile, tile_row, tile_col = place(41.9, 12.5)  # Rome: 'utm33', ..., 'chunk_229_6', 726, 590

storage = icechunk.s3_storage(bucket="tessera-embeddings", prefix="v2/dclimate.icechunk",
                              region="us-west-2", anonymous=True)
session = icechunk.Repository.open(storage).readonly_session(branch="main")
ds = xr.open_zarr(session.store, group=f"{zone}/0", consolidated=False, decode_coords="all", chunks=None)

px = ds.sel(time="2024-01-01").sel(y=y, x=x, method="nearest", tolerance=5)  # KeyError off the grid
vector = (px.embeddings * px.scales).values  # 128 float32 values; all NaN if the pixel is not embedded
print(vector.shape, np.linalg.norm(vector))  # (128,) and about 11.31
```

- Do not use a UTM library's zone lookup: it applies exceptions for western Norway and Svalbard,
  and this store does not.
- Select `time` exactly, as above. With `method="nearest"` on `time`, a request for a year the store
  lacks silently returns another one. The time axis has one entry per year, dated 1 January, from
  2017; 2017 and 2018 are empty in v2.
- Do not take the last entry on `time` to be the latest embeddings. A new year is added to the axis
  before it is filled, so read `years_complete`, below, to see which years hold data.
- `y` decreases along its axis. Select a range of it from high to low, `y=slice(north, south)`; a
  low-to-high slice returns nothing.
- Pass no configuration to `Repository.open`: the store carries settings tuned for readers.
  `chunks=None` avoids building a Dask graph over the whole zone.

### Is the pixel valid?

```python
complete = {int(year) for year in zarr.open_group(session.store, path=zone, mode="r").attrs["years_complete"]}
valid = 2024 in complete and bool(np.isfinite(px.scales))
```

1. **The year is in the zone's `years_complete`.** A year is listed once both halves of the zone
   are published. A year not listed reads back as empty, not as an error. `halves_complete` maps
   each year, as a string such as `"2024"`, to the halves published so far: `["n", "s"]` when both.
2. **`scales` is finite.** A pixel that is not embedded has a `NaN` scale and zeros in `embeddings`.
3. **Optionally, enough observations for your purpose.** `s2_obs_count` gives the pixel's
   cloud-free optical observations that year (see "Coverage and limitations").

## Reading many pixels

Read with Dask, one task per 2048-pixel tile, and slice before computing:

```python
ds = xr.open_zarr(session.store, group="utm33/0", consolidated=False,
                  chunks={"time": 1, "band": 16, "y": 2048, "x": 2048})  # a warning about `time_bnds` is harmless
first16 = ds.embeddings.isel(band=slice(0, 16)) * ds.scales
```

## How the data is organised

- **One group per zone.** `utm33` covers longitudes 12 to 18 degrees east, from the southern edge
  of the land to the northern one. Zone `NN` is `NN = floor((lon + 180) / 6) + 1` and covers
  longitudes `6*NN - 186` to `6*NN - 180`.
- **One projection per zone, in both hemispheres.** Zone `NN` uses EPSG:326NN, the northern UTM
  code, south of the equator too, so southern `y` values are negative.
- **The arrays are in the zone's subgroup `0`**: open `group="utm33/0"`. The zone group `utm33`
  holds the attributes: `crs`, the `proj:` and `spatial:` metadata, `years_complete`,
  `halves_complete` and `runs`.
- **The same grid in every zone.** `x` runs from 163,840 m to 839,680 m and `y` from 9,338,880 m
  down to -8,888,320 m, in 10 m pixels whose centres end in 5 (the first is `x=163845`,
  `y=9338875`). That is 67,584 columns by 1,822,720 rows.
- **Arrays**, all per pixel and year:

  | array | dimensions | type | holds |
  |---|---|---|---|
  | `embeddings` | `(time, band, y, x)` | `int8` | the quantised embedding |
  | `scales` | `(time, y, x)` | `float32` | the multiplier; `NaN` where not embedded |
  | `s2_obs_count` | `(time, y, x)` | `uint16` | cloud-free Sentinel-2 observations |
  | `s1_asc_obs_count`, `s1_desc_obs_count` | `(time, y, x)` | `uint16` | Sentinel-1 observations, ascending and descending passes |
  | `s2_month_covered`, `s1_asc_month_covered`, `s1_desc_month_covered` | `(time, y, x, month)` | `bool` | whether each of the 12 months had an observation |

- **Storage.** `embeddings` is stored in shards of 16 dimensions by one tile, each cut into chunks
  of 4 dimensions by 512 × 512 pixels; every other array in one shard per tile. Reading the first
  16 dimensions fetches an eighth of what all 128 cost.
- **Neighbouring zones overlap** by up to one tile at their edges. When combining zones, take each
  point from the zone whose longitude band contains it.

## Properties of the embeddings

- **Every full vector has the same length.** The model's last step gives each pixel's 128 values a
  mean of 0 and a standard deviation of 1, so a vector's length is the square root of 128, about
  11.31, to within quantisation. Dot product and cosine similarity therefore rank pairs the same
  way.
- **Shorter embeddings are nested inside.** The first 16, 32 or 64 values each work as a shorter
  embedding (`embedding_prefixes` on the root). These shorter vectors do not have a fixed length.
- **Quantisation.** `embeddings * scales` recovers the model's values to within one quantisation
  step, not exactly.

## Coverage and limitations

- **Extent.** Land as the campaign's land mask defines it, which includes about 11 km of sea
  around every coast. Antarctica is not included.
- **An embedded pixel may be thinly observed.** The quality rule is one cloud-free optical
  observation, so some pixels rest on very few. Filter on `s2_obs_count` if that matters to you.
- **Radar is sparser from 2022 to 2024.** One of the two Sentinel-1 satellites failed in December
  2021. Pixels with no radar are still embedded; they have
  `s1_asc_obs_count + s1_desc_obs_count == 0`.
- **Tiles can be rewritten.** A later targeted update can replace a tile's embeddings; the
  registry's `update_name` names it. To reproduce a read exactly, record `session.snapshot_id` and
  reopen with `readonly_session(snapshot_id=...)`.

## Differences from the v1.1 store

The v1.1 store, `s3://tessera-embeddings/v1.1/dclimate.icechunk/`, is a different model on a
different layout. Code written for one needs changes to read the other, and the two models'
embeddings are not comparable value for value: do not mix them in one analysis.

| aspect | v1.1 | v2 |
|---|---|---|
| model | TESSERA v1.1, 192 outputs of which the first 128 are kept | TESSERA v2, 128 outputs, nested |
| years | 2017 to 2025 | 2019 to 2025 |
| groups | 120, one per zone and hemisphere: `33N`, `33S` | 60, one per zone: `utm33` |
| southern projection | EPSG:327NN, with a false northing of 10,000,000 m | EPSG:326NN, with negative `y` |
| where the arrays are | the zone group, `33N` | the zone's subgroup, `utm33/0` |
| spatial coordinates | `northing`, `easting` | `y`, `x` |
| `embeddings` dimensions | `(time, northing, easting, band)` | `(time, band, y, x)` |
| `embeddings` chunks | 256 × 256 pixels × all 128 dimensions | 512 × 512 pixels × 4 dimensions, in shards of 16 |
| vector length | varies by pixel | fixed at about 11.31 |
| quality rule (`optical_min_obs`) | 15, lower where an update rewrote a tile | 1 |
| year complete | `years_complete` on the zone group | `years_complete` on the zone group, plus `halves_complete` |
| provenance record | none | under `dclimate.registry/provenance/` |

Anything that indexes by position, or names `northing` and `easting`, needs changing.
`embeddings * scales` works in both, since xarray matches dimensions by name.

## Licence, citation and contact

- **Licence.** The embeddings are released under
  [CC0](https://creativecommons.org/publicdomain/zero/1.0/): free for any use. Attribution is not
  required, but it is requested.
- **Citation.** Cite the TESSERA model as its authors ask in
  [`ucam-eo/tessera`](https://github.com/ucam-eo/tessera), and this dataset as "TESSERA v2 global
  embeddings, published by dClimate, `s3://tessera-embeddings/v2/`".
- **Imagery.** Contains modified Copernicus Sentinel data 2019 to 2025. The optical images are
  Sentinel-2 Level-2A, from Element 84's Earth Search catalogue on AWS, and the radar is NASA's
  OPERA RTC-S1 product, from the Alaska Satellite Facility. The provenance record names each
  image's collection.
- **Contact.** Report a problem or ask a question at
  [github.com/dClimate/tessera-embeddings/issues](https://github.com/dClimate/tessera-embeddings/issues).

## Going deeper

- The registry's guide, for coverage without opening the store:
  `s3://tessera-embeddings/v2/dclimate.registry/README.md`, also at
  [docs/registry.md on GitHub](https://github.com/dClimate/tessera-embeddings/blob/main/docs/registry.md).
- The provenance record's guide, for which images made a pixel:
  `s3://tessera-embeddings/v2/dclimate.registry/provenance/README.md`, also at
  [docs/provenance.md on GitHub](https://github.com/dClimate/tessera-embeddings/blob/main/docs/provenance.md).
- [The v1.1 store's guide](https://github.com/dClimate/tessera-embeddings/blob/main/docs/global-store.md).
- [Decision record: why v2 uses whole UTM zones](https://github.com/dClimate/tessera-embeddings/blob/main/context_docs/decisions/037-v2-stores-use-the-utm-zones-layout.md),
  and [why its band axis is stored in groups of 16](https://github.com/dClimate/tessera-embeddings/blob/main/context_docs/decisions/031-the-v2-store-chunks-the-band-axis-at-16.md).
- The model and its method: [`ucam-eo/tessera`](https://github.com/ucam-eo/tessera).

## About this page

This page is published as `s3://tessera-embeddings/v2/README.md`. Its source is
[docs/store-v2.md](https://github.com/dClimate/tessera-embeddings/blob/main/docs/store-v2.md) in the
tessera-embeddings repository, which built the store.

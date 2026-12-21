# The TESSERA v2 global store

Satellite embeddings for the world's land from the TESSERA v2 model: 128 numbers per 10-metre pixel
per year, 2019 to 2025, summarising what that pixel looked like across the year. Use them as input
features for classification, regression or change detection instead of handling raw imagery.

This page is published as `README.md` in `s3://tessera-embeddings/v2/`, beside the store. Its
source is [`docs/store-v2.md`][self] in the tessera-embeddings repository, which built the store.
Anyone can read the store anonymously from `us-west-2`.

## What is here

```
  s3://tessera-embeddings/v2/
  ├── dclimate.icechunk/   THIS STORE: the embeddings, an Icechunk repository
  └── dclimate.registry/   one row per tile per year: what is covered and how well (see its README)
      └── provenance/      which satellite images made each embedding (see its README)
```

| | |
|---|---|
| model | TESSERA v2 ([`TESSERA-V-2.0-2B-L`](https://huggingface.co/geotessera/TESSERA-V-2.0-2B-L), checkpoint `v2_student_large.pt`) |
| resolution | 10 m per pixel |
| embedding | 128 dimensions, stored as `int8` with one `float32` scale per pixel |
| years filled | 2019 to 2025, each 1 January to 31 December |
| groups | 60, `utm01` to `utm60`: one per UTM column, each spanning both hemispheres |
| quality rule | a pixel is embedded if it had at least one usable optical observation in the year |

The store records all of this in its root attributes (`geoemb:model`, `checkpoint_id`,
`geoemb:dimensions`, `embedding_prefixes`, `optical_min_obs`, `inference_stack`), so you can check it
against the data.

## Reading it

You need `icechunk`, `xarray` and `zarr` 3.3 or later, plus `numcodecs[pcodec]` for `scales`. No
AWS account is needed.

```python
import icechunk, xarray as xr

storage = icechunk.s3_storage(bucket="tessera-embeddings", prefix="v2/dclimate.icechunk",
                              region="us-west-2", anonymous=True)
session = icechunk.Repository.open(storage).readonly_session(branch="main")
ds = xr.open_zarr(session.store, group="utm33/0", consolidated=False, decode_coords="all", chunks=None)

# Rome in 2024: zone 33 north, EPSG:32633. Select by coordinate, then dequantise.
px = ds.sel(time="2024-01-01", y=4641695.0, x=292625.0, method="nearest")
vector = px.embeddings * px.scales          # 128 float32 values; NaN where the pixel is not embedded
```

Pass no configuration object to `Repository.open`: the store carries settings tuned for readers,
and your own would replace them. `chunks=None` skips building a Dask graph over the whole array;
slice before reading values. For many pixels, read with Dask, one task per shard:

```python
ds = xr.open_zarr(session.store, group="utm33/0", consolidated=False,
                  chunks={"time": 1, "band": 16, "y": 2048, "x": 2048})
first16 = ds.embeddings.isel(band=slice(0, 16)) * ds.scales
```

### How the data is organised

- **A group is a whole UTM column.** `utm33` covers 12°E to 18°E from the southern edge of the land
  to the northern one, projected in the column's northern code, EPSG:32633. South of the equator
  northings are negative. Zone `NN` covers longitudes `6·NN − 186` to `6·NN − 180`.
- **The arrays sit in the column's level group `0`**: open `group="utm33/0"`. The column group
  `utm33` holds the attributes: `crs` and the `proj:` and `spatial:` metadata, `years_complete`,
  `halves_complete` and `runs`.
- **Arrays.** `embeddings` is `(time, band, y, x)` `int8`; `scales` is `(time, y, x)` `float32`.
  Beside them, per pixel and year, `s2_obs_count`, `s1_asc_obs_count` and `s1_desc_obs_count` count
  usable optical and radar observations, and `*_month_covered` say which months held any.
- **Shards and chunks.** `embeddings` is stored in shards of 16 dimensions by 2048 × 2048 pixels, cut
  into 512 × 512-pixel chunks of 4 dimensions; every other array in 2048 × 2048 shards. A read of the
  first 16 dimensions fetches an eighth of what all 128 cost.
- **A tile** in the registry, `chunk_<row>_<col>`, is one 2048 × 2048 shard: rows `row·2048` to
  `(row+1)·2048` of `y`, and the same for `col` along `x`.

### Before you use a year

- **Check the year is complete.** The time axis has slots for 2017 to 2025, but v2 fills only 2019
  to 2025, and a slot nobody filled reads back as fill rather than an error. Each column is filled
  as two halves, north and south. A year enters the column's `years_complete` once both halves have
  landed; `halves_complete[year]` lists the halves that have, `["n", "s"]` when both.
- **An unembedded pixel** has a `NaN` scale and zeros in `embeddings`, so `embeddings * scales` is
  `NaN` there. Use `scales` to ask about coverage.
- **Neighbouring columns overlap** by up to one shard. When combining columns, take each point from
  the column whose 6° band contains it.

## Properties of the embeddings

- **Every full vector has the same length.** The model ends in a normalisation that gives each
  pixel's 128 values a mean of 0 and a standard deviation of 1, so a dequantised vector's length is
  √128 ≈ 11.31, to within quantisation. Dot product and cosine similarity therefore rank pairs the
  same way. A prefix is not normalised: the first 16 values of a pixel have a length of their own.
- **The dimensions are nested.** The first 16, 32 or 64 values each work as a shorter embedding
  (`embedding_prefixes` on the root).
- **Quantisation.** `embeddings * scales` recovers the model's values to within one quantisation
  step, not exactly.

## Differences from the v1.1 store

The v1.1 store, `s3://tessera-embeddings/v1.1/dclimate.icechunk/`, is a different model on a
different layout. Code written for one needs changes to read the other.

| | v1.1 | v2 |
|---|---|---|
| model | TESSERA v1.1, 192 outputs of which the first 128 are kept | TESSERA v2, 128 outputs, nested |
| years | 2017 to 2025 | 2019 to 2025 |
| groups | 120, one per UTM zone and hemisphere: `33N`, `33S` | 60, one per UTM column: `utm33` |
| southern projection | EPSG:327NN, false northing of 10,000,000 m | the column's EPSG:326NN, negative northings |
| where the arrays are | the zone group, `33N` | the column's level group, `utm33/0` |
| spatial coordinates | `northing`, `easting` | `y`, `x` |
| `embeddings` dimensions | `(time, northing, easting, band)` | `(time, band, y, x)` |
| `embeddings` chunks | 256 × 256 pixels × all 128 dimensions | 512 × 512 pixels × 4 dimensions, in shards of 16 |
| vector length | varies by pixel | fixed at √128 |
| quality rule (`optical_min_obs`) | 15 at the campaign; lower where an update rewrote a tile | 1 |
| year complete | `years_complete` on the zone group | `years_complete` on the column, `halves_complete` per half |
| provenance record | none | beside the registry, under `provenance/` |

Anything that indexes by position, or names `northing` and `easting`, needs changing.
`embeddings * scales` still works in both, since xarray broadcasts by name. The two models'
embeddings are not comparable value for value: do not mix them in one analysis.

## Going deeper

- Coverage without opening the store, one row per tile per year: the registry's README,
  [`registry.md`][registry].
- Which satellite images made a pixel's embedding: the provenance README, [`provenance.md`][provenance].
- The v1.1 store in full, and the arrays they share: [`global-store.md`][store].
- Why v2 uses whole UTM columns: [ADR 037][adr037]; why its band axis is chunked by 16: [ADR 031][adr031].
- The model and the method: [`ucam-eo/tessera`](https://github.com/ucam-eo/tessera).

[self]: https://github.com/dClimate/tessera-embeddings/blob/main/docs/store-v2.md
[registry]: https://github.com/dClimate/tessera-embeddings/blob/main/docs/registry.md
[provenance]: https://github.com/dClimate/tessera-embeddings/blob/main/docs/provenance.md
[store]: https://github.com/dClimate/tessera-embeddings/blob/main/docs/global-store.md
[adr037]: https://github.com/dClimate/tessera-embeddings/blob/main/context_docs/decisions/037-v2-stores-use-the-utm-zones-layout.md
[adr031]: https://github.com/dClimate/tessera-embeddings/blob/main/context_docs/decisions/031-the-v2-store-chunks-the-band-axis-at-16.md

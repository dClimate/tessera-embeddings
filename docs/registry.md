# TESSERA v2 registry

A small Parquet table describing the TESSERA v2 global embeddings
(`s3://tessera-embeddings/v2/dclimate.icechunk/`), with **one row per tile per year**. A tile is a
square of 2048 by 2048 pixels, about 20 km on a side. Each row says whether the tile holds
embeddings, how many of its pixels were left empty and why, and how much imagery there was. Use it to
find out whether an area is covered, and how well, before opening the store. Anyone can read it
anonymously, without an AWS account, from the `us-west-2` region.

The embeddings themselves, and the terms used here, are described in the store's guide,
`s3://tessera-embeddings/v2/README.md`. In brief:

- **zone**: one 6-degree UTM zone, both hemispheres together, named `utm01` to `utm60`.
- **half**: the part of a zone north (`n`) or south (`s`) of the equator, processed separately.
- **tile**: named `chunk_<row>_<col>` by its position in the zone's grid of tiles, counted from the
  north-west corner. Every name containing `chunk` or `shard` here means this tile.
- **run**: one processing job for one half-zone and year. The first is the *fill*; a later
  *update* reprocesses some of its tiles.
- **evaluated** pixels are the ones the quality rule was applied to: the land mask's land, plus
  about 11 km of sea. A **refused** pixel was evaluated and left empty for failing the rule.

## What is in this folder

- `master/zone=<ZONE>/year=<YEAR>/part-0.parquet`: **read this**. One file per zone-year, one row
  per tile, describing the store as it is now. `master/_common_metadata` holds the schema.
- `runs/zone=<ZONE>/year=<YEAR>/<run_id>.parquet`: internal. Each run's own rows, from which
  `master/` is built. A tile can appear here more than once.
- `provenance/`: which satellite images made each embedding. Its guide is
  `s3://tessera-embeddings/v2/dclimate.registry/provenance/README.md`.

`<ZONE>` is `utm01` to `utm60` and `<YEAR>` is 2019 to 2025.

## Reading it

### Python

```python
import pyarrow.dataset as pads
import pyarrow.parquet as pq
from pyarrow.fs import S3FileSystem

fs = S3FileSystem(region="us-west-2", anonymous=True)
master = "tessera-embeddings/v2/dclimate.registry/master"
schema = pq.read_schema(f"{master}/_common_metadata", filesystem=fs)
registry = pads.dataset(master, filesystem=fs, schema=schema, partitioning="hive")
f = pads.field

# One pixel's tile: Rome in 2024. The store's guide shows how to get zone and tile from a point.
row = registry.to_table(filter=(f("zone") == "utm33") & (f("year") == 2024)
                        & (f("tile") == "chunk_229_6")).to_pandas()

# Every 2024 tile touching a box around Rome, in west, south, east, north degrees.
west, south, east, north = 12.3, 41.7, 12.7, 42.0
rows = registry.to_table(filter=(
    (f("zone") == "utm33") & (f("year") == 2024)
    & (f("bbox_west") <= east) & (f("bbox_east") >= west)
    & (f("bbox_south") <= north) & (f("bbox_north") >= south)
)).to_pandas()
```

- `zone`, `year` and `tile` together identify exactly one row. A point can fall inside several
  tiles' boxes, since their outlines in degrees overlap, so look a point up by its tile, not its box.
- Pass the schema as shown. Filtering on `zone` and `year` reads one file, in a fraction of a second
  from `us-west-2`; the whole table takes tens of seconds.
- Zone `NN` covers longitudes `6*NN - 186` to `6*NN - 180`; for a longitude,
  `NN = floor((lon + 180) / 6) + 1`. To search by box alone, drop the `zone` filter, at the cost of
  reading every file.

### SQL

With [DuckDB](https://duckdb.org) (`pip install duckdb`):

```sql
INSTALL httpfs; LOAD httpfs;
SET s3_region = 'us-west-2';
SELECT year,
       count(*)                                   AS tiles,
       count(*) FILTER (WHERE embedded)           AS embedded,
       round(100 * sum(refused_px) / sum(eligible_px), 2) AS pct_refused
FROM read_parquet('s3://tessera-embeddings/v2/dclimate.registry/master/*/*/part-0.parquet',
                  hive_partitioning = true)
WHERE zone = 'utm33'
GROUP BY year ORDER BY year;
```

### From a row to its pixels

`chunk_<row>_<col>` gives the tile's position: `<row>` counts tiles from the north edge of the
zone, `<col>` from the west edge.

```python
import icechunk, xarray as xr

storage = icechunk.s3_storage(bucket="tessera-embeddings", prefix="v2/dclimate.icechunk",
                              region="us-west-2", anonymous=True)
session = icechunk.Repository.open(storage).readonly_session(branch="main")
zone_ds = xr.open_zarr(session.store, group="utm33/0", consolidated=False, decode_coords="all", chunks=None)

tile_row, tile_col = (int(n) for n in "chunk_229_6".removeprefix("chunk_").split("_"))
pixels = zone_ds.sel(time="2024-01-01").isel(y=slice(tile_row * 2048, (tile_row + 1) * 2048),
                                             x=slice(tile_col * 2048, (tile_col + 1) * 2048))
```

## Fields

| field | type | meaning |
|---|---|---|
| `zone` | string | the zone, `utm01` to `utm60` |
| `year` | int32 | the year |
| `tile` | string | the tile, `chunk_<row>_<col>` |
| `bbox_west` | double | the tile's western edge, in WGS84 degrees |
| `bbox_south` | double | its southern edge |
| `bbox_east` | double | its eastern edge |
| `bbox_north` | double | its northern edge |
| `embedded` | bool | whether the tile holds any embeddings at all, not whether it is whole |
| `chunk_px` | int64 | the tile's pixel count, 4,194,304 |
| `eligible_px` | int64 | the pixels evaluated; less than `chunk_px` on a tile that is partly open sea |
| `refused_px` | int64 | evaluated pixels left empty: the sum of the next three fields |
| `refused_no_optical_px` | int64 | refused with no cloud-free optical observation all year |
| `refused_thin_px` | int64 | refused with fewer optical observations than `optical_min_obs`; always 0 in v2 |
| `refused_no_radar_px` | int64 | refused for having no radar; always 0, since v2 does not apply that rule |
| `px_with_any_optical` | int64 | pixels with at least one cloud-free optical observation |
| `obs_max` | int64 | the most cloud-free optical observations any pixel in the tile had |
| `median_obs_where_any` | double | the median optical observation count over pixels with at least one |
| `median_obs_where_thin` | double | the median over refused thin pixels; null when there are none |
| `px_with_any_radar` | int64 | evaluated pixels with at least one radar observation |
| `optical_min_obs` | int64 | the quality rule the row was judged against: 1 in v2, or an update's own |
| `radar_rule_enforced` | bool | whether pixels without radar were refused; false in v2 |
| `measured_by` | string | `"fill"` if the run measured the numbers, `"rebuild"` if they were re-derived from the store later |
| `filled_at` | string | when the run whose pixels the row describes was committed to the store |
| `run_id` | string | the run the row came from |
| `assembled_at` | string | when that run wrote the row |
| `code_version` | string | the version of the tessera-embeddings package that ran it |
| `code_commit` | string | its commit |
| `update_name` | string | the targeted update that last rewrote the tile; null if none has |
| `source_runs` | list of string | the runs whose pixels the tile holds, oldest first; the key into the provenance record |

Every count can be checked against the store's own per-pixel observation counts.

## What catches people out

- **`embedded` does not mean complete.** About one embedded tile in 65 has some refused pixels.
  Read `refused_px` alongside `embedded`.
- **A missing row**, once the year is in the zone's `years_complete` in the store, means the tile
  was never evaluated: open sea beyond the land mask's 11 km margin, or Antarctica. A row with
  `embedded = false` is land that was evaluated and refused in full.
- **A zone-year file can hold one half.** Each half's rows arrive when that half is published, so
  until both are, the file covers one hemisphere. The store's `years_complete` lists the year once
  both are.
- **Divide refusals by `eligible_px`**, not `chunk_px`, for the share of evaluated pixels refused.
- **`px_with_any_radar` counts evaluated pixels only.** The store's radar count arrays cover the
  whole tile, open sea included, so a count over the whole tile from the store can be higher.
- **Every v2 refusal is a pixel with no cloud-free optical observation all year**, since the rule
  is one observation. More of the same imagery would not fill it.
- **Rows crossing the antimeridian have `bbox_west > bbox_east`.** A few hundred rows in zones 01
  and 60 do. A test of `bbox_west <= lon <= bbox_east` silently drops them; for those rows use
  `lon >= bbox_west or lon <= bbox_east`.
- **Neighbouring zones overlap by up to one tile**, so a box near a zone boundary matches tiles in
  both. When combining zones, take each point from the zone whose longitude band contains it.

## Runs, and how `runs/` relates to `master/`

A run's ID is `v2-<ZONE><HALF>-<YEAR>-<fingerprint>`, for example `v2-utm38s-2023-0fd4993c` for the
southern half of zone 38 in 2023. The fingerprint hashes the run's settings, code and input imagery.

- A retry with unchanged inputs keeps its ID and replaces its own file in `runs/`.
- A run with any input changed gets a new ID and a new file beside the old one.
- `master/` takes each tile's row from the newest run that wrote that tile. An update that filled
  only a tile's empty pixels combines two runs' pixels, so its row is re-measured from the store.

## How it is kept current

Each run adds its rows to `runs/` and merges them into its zone-year's `master/` file right after
committing its pixels to the store. Each file is replaced in one write, so a reader sees the old
file or the new one, never a mixture. Every field can be derived from the store, which remains the
source of truth.

## Differences from the v1.1 registry

The v1.1 registry, `s3://tessera-embeddings/v1.1/dclimate.registry/`, has the same fields. What
differs is what they hold:

| field or folder | v1.1 | v2 |
|---|---|---|
| `zone` | a zone and hemisphere: `33N`, `33S` | a whole zone: `utm33` |
| `year` | 2017 to 2025 | 2019 to 2025 |
| runs per zone-year | one | two, one per half, before any update |
| `optical_min_obs` | 15, lower on tiles an update rewrote | 1 |
| `refused_thin_px` | often non-zero | always 0 |
| `measured_by` | many rows `"rebuild"`, with `eligible_px` null | `"fill"` |
| `source_runs` | null | filled |
| `provenance/` | absent | present |

## Licence and contact

The data is released under CC0. How to cite it, and where to report a problem, are in the store's
guide, `s3://tessera-embeddings/v2/README.md`.

## Going deeper

- [The store's guide on GitHub](https://github.com/dClimate/tessera-embeddings/blob/main/docs/store-v2.md).
- [The provenance record's guide on GitHub](https://github.com/dClimate/tessera-embeddings/blob/main/docs/provenance.md).
- [How the master is merged, checked, repaired and rolled back](https://github.com/dClimate/tessera-embeddings/blob/main/context_docs/storage/registry-master.md).
- [The v1.1 registry's guide](https://github.com/dClimate/tessera-embeddings/blob/main/docs/registry-v1-1.md).

## About this page

This page is published as `s3://tessera-embeddings/v2/dclimate.registry/README.md`. Its source is
[docs/registry.md](https://github.com/dClimate/tessera-embeddings/blob/main/docs/registry.md) in the
tessera-embeddings repository, which builds and maintains this table.

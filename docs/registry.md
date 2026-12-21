# The TESSERA v2 registry

A small Parquet table beside the v2 global TESSERA embeddings store
(`s3://tessera-embeddings/v2/dclimate.icechunk/`). It has **one row per tile per year**: a tile is
2048 × 2048 pixels, about 20 km on a side. Each row says whether the tile holds embeddings, how much
of its land the quality rule left empty and why, and how much imagery there was. Use it to find out
whether an area is covered, and how well, before opening the store. Anyone can read it anonymously
from `us-west-2`.

This page is published as `README.md` in `s3://tessera-embeddings/v2/dclimate.registry/`. Its
source is [`docs/registry.md`][self] in the tessera-embeddings repository, which built the store and
maintains this table. The v1.1 store's registry has its own page, [`registry-v1-1.md`][v1].

## What is in this folder

```
  dclimate.registry/
  ├── README.md     this page
  ├── master/       READ THIS: one row per tile per year, describing the store as it is now
  │   ├── _common_metadata                          the dataset's schema
  │   └── zone=<ZONE>/year=<YEAR>/part-0.parquet    one file per column-year
  ├── runs/         internal: one file per run, named by its run ID
  │   └── zone=<ZONE>/year=<YEAR>/<run_id>.parquet
  └── provenance/   which satellite images made each embedding (its own README)
```

`<ZONE>` is one of the store's 60 groups, a whole UTM column from `utm01` to `utm60`, and `<YEAR>`
runs from 2019 to 2025. A column is filled as two halves, north and south, each a run of its own, and
both halves' rows share the column's file. A row's `run_id` names its half: `v2-utm38s-2023-…` is
the southern half of column 38.

**Read `master/`, not `runs/`.** `runs/` is the raw record the master is built from, and can hold a
tile more than once, one row per run that wrote it.

### Runs, and how `runs/` relates to `master/`

A *run* is one fill of one half-column and year under one set of inputs. Its ID is
`v2-<ZONE><HALF>-<YEAR>-<fingerprint>`, where the fingerprint hashes everything that decides the
run's pixels: the fill's settings, its code and the imagery it read. Each run writes one file into
its column-year's folder and never touches another run's:

```
  runs/zone=utm38/year=2023/
  ├── v2-utm38n-2023-cdc1ffdb.parquet    the northern half's fill
  └── v2-utm38s-2023-0fd4993c.parquet    the southern half's fill
```

- **A re-run with unchanged inputs keeps its ID**, such as a retry after an interruption, so it
  replaces its own file rather than adding one.
- **A run with any input changed gets a new ID** and a new file beside the old one, so `runs/` keeps
  every run's own account of the tiles it wrote.
- **`master/` combines a column-year's runs tile by tile**, taking each tile's row from the newest
  run that wrote it.

## Reading it

### Python

```python
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from pyarrow.fs import S3FileSystem

fs = S3FileSystem(region="us-west-2", anonymous=True)
master = "tessera-embeddings/v2/dclimate.registry/master"
schema = pq.read_schema(f"{master}/_common_metadata", filesystem=fs)
registry = ds.dataset(master, filesystem=fs, schema=schema, partitioning="hive")

# Every 2024 tile that touches a box around Rome, which lies in UTM column 33.
west, south, east, north = 12.3, 41.7, 12.7, 42.0
f = ds.field
rows = registry.to_table(filter=(
    (f("zone") == "utm33") & (f("year") == 2024)
    & (f("bbox_west") <= east) & (f("bbox_east") >= west)
    & (f("bbox_south") <= north) & (f("bbox_north") >= south)
)).to_pandas()
```

Pass the schema as shown. Filtering on `zone` and `year` reads only that column-year's file, a
fraction of a second in `us-west-2`; the whole table takes tens of seconds. Column `NN` covers
longitudes from `6·NN − 186` to `6·NN − 180` degrees. Or drop the `zone` filter and let the box do
the work, at the cost of reading every file.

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

`tile` is `chunk_<row>_<col>`, the tile's position in its column's grid of 2048-pixel shards, and
each tile is exactly one shard in the store. Its embeddings for a year are

```python
tile, year = rows["tile"].iloc[0], 2024          # a row from the query above
row, col = (int(n) for n in tile.removeprefix("chunk_").split("_"))
pixels = column.isel(time=year - 2017,
                     y=slice(row * 2048, (row + 1) * 2048),
                     x=slice(col * 2048, (col + 1) * 2048))
```

where `column` is the column's level group, `utm33/0`, opened with xarray as in the store's README,
[`store-v2.md`][store]. The time axis starts at 2017, two years before v2's first.

## The columns

| column | what it says |
|---|---|
| `zone`, `year`, `tile` | which tile: the column, the year, and the tile's position in the column's shard grid |
| `bbox_west`, `bbox_south`, `bbox_east`, `bbox_north` | the tile's footprint in WGS84 degrees |
| `embedded` | whether the tile holds any embeddings at all, not whether it is whole |
| `chunk_px` | the tile's pixel count, 4,194,304 |
| `eligible_px` | the pixels the quality rule was applied to: fewer than `chunk_px` where the fill evaluated only part of the tile |
| `refused_px` | pixels the quality rule left empty: the sum of the next three columns |
| `refused_no_optical_px` | refused with no usable optical observation all year |
| `refused_thin_px` | refused with some optical observations, but fewer than `optical_min_obs`; always 0 at v2's line of one |
| `refused_no_radar_px` | refused for having no radar; always 0, since v2 does not apply that rule |
| `px_with_any_optical` | pixels with at least one usable optical observation |
| `obs_max` | the most usable optical observations any pixel in the tile had |
| `median_obs_where_any` | the median optical observation count over pixels with at least one |
| `median_obs_where_thin` | the median over the refused thin pixels only, null when there are none |
| `px_with_any_radar` | pixels with at least one radar observation, counted over the pixels the fill evaluated (see below) |
| `optical_min_obs` | the quality rule's line this row was judged against: 1 for v2's fill, or the line of an update that rewrote the tile |
| `radar_rule_enforced` | whether pixels without radar were refused; false in v2 |
| `measured_by` | `"fill"` if the fill measured this row's numbers, `"rebuild"` if they were re-derived from the store later |
| `filled_at` | when the fill whose pixels the row describes landed |
| `run_id`, `assembled_at` | the run the row came from, and when it was written |
| `code_version`, `code_commit` | the build of the tessera-embeddings repository that ran the fill |
| `update_name` | the targeted update that last rewrote the tile, null where the tile is still the campaign's fill |
| `source_runs` | on `master/` only: the runs whose pixels the tile holds, oldest first, the key into the provenance record |

Every count comes from the store's own per-pixel observation-count arrays, so any row can be checked
against the store.

## What catches people out

- **`embedded` is not the same as complete.** About one embedded tile in 65 has some refused pixels.
  Read `refused_px` alongside `embedded`.
- **A missing row means the tile was never evaluated**: open sea beyond the land mask's margin of
  about 11 km, or Antarctica. A row with `embedded = false` is land that was evaluated and refused in
  full.
- **`px_with_any_radar` covers only the pixels the fill evaluated.** On a tile that is only partly
  land, `eligible_px` is less than `chunk_px`, and the radar count stops at the same boundary. The
  store's `s1_*_obs_count` arrays cover the whole tile, ocean included, so a count over the whole
  tile from the store can read higher than the registry. Compare like with like: restrict the store's
  count to the evaluated pixels, or compare `px_with_any_radar` with `eligible_px`.
- **Divide refusals by `eligible_px`**, not `chunk_px`, for the share of evaluated land refused.
- **Rows crossing the antimeridian have `bbox_west > bbox_east`.** These are a few hundred rows in
  columns 01 and 60. A test of `bbox_west <= lon <= bbox_east` silently drops them; for those rows
  use `lon >= bbox_west or lon <= bbox_east`.
- **Every refusal in v2 is a pixel with no usable optical observation all year**, since the line is
  one. More of the same imagery would not fill it.
- **Neighbouring columns overlap by up to one tile**, so a box near a column boundary matches tiles
  in both. When combining columns, take each point from the column whose 6° band contains it.
- **A column-year file can hold one half.** Each half's rows arrive when that half lands, so while
  the other is still being filled the file covers only one hemisphere. The store's `years_complete`
  lists the year once both have landed, and `halves_complete` says which have.

## Differences from the v1.1 registry

The v1.1 registry, `s3://tessera-embeddings/v1.1/dclimate.registry/`, has the same columns. What
differs is what they hold:

| | v1.1 | v2 |
|---|---|---|
| `zone` | a zone and hemisphere: `33N`, `33S` | a whole column: `utm33` |
| `year` | 2017 to 2025 | 2019 to 2025 |
| runs per zone-year | one | two, a northern and a southern half, before any update |
| `optical_min_obs` | 15 at the campaign; lower on tiles an update rewrote | 1 |
| `refused_thin_px` | often non-zero | always 0 at the line of one |
| `measured_by = "rebuild"` | 1,519,045 rows re-derived on 2026-10-12, with `eligible_px` null | none |
| `source_runs` | null | filled, the key into the provenance record |
| `provenance/` | absent | present |

## How it is kept current

Every run, whether a half-column's first fill, a refill or a later update of some of its tiles,
reaches the registry right after its pixels are committed to the store:

```
  a run commits to the store ──▶ writes its rows as a new file in runs/
                             ──▶ merges them into master/zone=Z/year=Y/part-0.parquet
```

- **A tile's row comes from the newest run that wrote that tile.** A full refill replaces every row
  of its half. An update of some tiles replaces only the tiles it rewrote. An update that filled a
  tile's holes merged two runs' pixels, so its row is re-derived from the tile as committed.
- **Each column-year file is replaced in a single write**, so a reader sees the old file or the new
  one, never a mixture, and column-years never wait on each other.
- **`_common_metadata` follows the schema.** When a column is added, the next merge rewrites it;
  files written before it read the new column as null.
- **The registry is checked against the store.** Each merge compares the master's embedded tiles
  with the shards the store holds, and stamps the file with every run that had written shards into
  the year (`store_runs` in its key-value metadata). A census checks `master/` against `runs/`, and a
  verification pass checks each row's `source_runs` against the store's shard commits. Every column
  can be derived from the store, so the registry is a convenience, never a second source of truth.

## Going deeper

- Reading the embeddings themselves: the store's README, [`store-v2.md`][store].
- Which satellite images made each embedding: the provenance README, [`provenance.md`][provenance].
- The merge rule, its checks, repair and rollback: [`registry-master.md`][master].
- The v1.1 registry: [`registry-v1-1.md`][v1].

[self]: https://github.com/dClimate/tessera-embeddings/blob/main/docs/registry.md
[v1]: https://github.com/dClimate/tessera-embeddings/blob/main/docs/registry-v1-1.md
[store]: https://github.com/dClimate/tessera-embeddings/blob/main/docs/store-v2.md
[provenance]: https://github.com/dClimate/tessera-embeddings/blob/main/docs/provenance.md
[master]: https://github.com/dClimate/tessera-embeddings/blob/main/context_docs/storage/registry-master.md

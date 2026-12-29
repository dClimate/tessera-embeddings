# TESSERA v2 provenance record

Which satellite images made each embedding in the TESSERA v2 global embeddings, down to the one
image that supplied each pixel on each date. Anyone can read it anonymously, without an AWS account,
from the `us-west-2` region.

- `s3://tessera-embeddings/v2/dclimate.icechunk/`: the embeddings. Guide:
  `s3://tessera-embeddings/v2/README.md`.
- `s3://tessera-embeddings/v2/dclimate.registry/`: the registry, one row per tile per year. Guide:
  `s3://tessera-embeddings/v2/dclimate.registry/README.md`.
- `s3://tessera-embeddings/v2/dclimate.registry/provenance/`: this record.

## Terms used here

The store's guide defines *zone* (`utm01` to `utm60`), *half*, *tile* (`chunk_<row>_<col>`, 2048
by 2048 pixels) and *run* (one processing job for one half-zone and year). This record adds:

- **sensor**: `s2` is Sentinel-2 optical; `s1_asc` and `s1_desc` are Sentinel-1 radar on its
  ascending and descending passes.
- **image**: one satellite image as its catalogue lists it, also called a *granule*.
- **solar day**: the date an image was taken in local solar time, which can differ from its UTC
  date near the antimeridian.
- **mosaic**: one sensor's images from one solar day, layered into a single picture of the zone.
- **fusion order**: the order the images were layered, from 0. At each pixel the first image with
  data supplies it.
- **snapshot**: the version of the mosaic a run read, named by `snapshot_id`.
- **fill** and **update**: a run's *mode*. A fill or a `shards` update writes whole tiles; a
  `holes` update writes only the pixels earlier runs left empty.

## Reading the record with the helpers

The tessera-embeddings package answers the three usual questions as polars tables. It is not on
PyPI; install it from GitHub:

```
pip install "tessera_embeddings[aws] @ git+https://github.com/dClimate/tessera-embeddings.git"
```

```python
import datetime as dt
from tessera_embeddings.storage.provenance_reader import ProvenanceRecord, locate

REGISTRY = "s3://tessera-embeddings/v2/dclimate.registry"
record = ProvenanceRecord(REGISTRY, region="us-west-2", anonymous=True)

# A pixel (Rome): one row per sensor and date on which an image had data there.
pixel = record.pixel_granules(41.9, 12.5, 2024)
locate(41.9, 12.5)   # PixelLocation(zone='utm33', tile='chunk_229_6', row=726, col=590)

# A tile: per sensor and date, its valid pixels and every image with data there, for one run.
run_id = pixel["run_id"][0]   # or one of the tile's `source_runs` in the registry
record.shard_granules("utm33", 2024, "chunk_229_6", run_id)

# A day: every image in zone 33's optical mosaic of 9 May 2024, in fusion order.
record.day_granules("utm33", 2024, "s2", dt.date(2024, 5, 9))
```

Each pixel call takes several seconds from outside `us-west-2`. `row` and `col` from `locate` are
the pixel's row and column within its tile, counted from the tile's north-west corner.

**`pixel_granules(lat, lon, year)`**, or `pixel_granules_at(locate(lat, lon), year)`
- One row per sensor and date on which an image had data at the pixel.
- Columns: `run_id`, `sensor`, `solar_day`, `valid` (whether the model used the observation),
  `fusion_order`, `granule_id`, `platform`, `acquired_at`, `cloud_cover`, and `assets`, the
  catalogue's URLs of the files that were read.

**`shard_granules(zone, year, tile, run_id)`**
- One row per sensor, date and image with data anywhere in the tile.
- Columns: those of `shard_dates` (below), with `sources` unnested as `fusion_order`, joined to each
  image's `granules` row.

**`day_granules(zone, year, sensor, day, run_id=None)`**
- One row per image in the day's mosaic, then one per copy the mosaic left out.
- Columns: the `granules` row. Pass `run_id` to keep only the mosaic snapshot that run read.

The pixel calls raise `LookupError` when:
- the year has no record, as for 2017 and 2018, which v2 never filled;
- the tile has no complete record (see "Which run holds a pixel");
- the registry has not yet caught up with the store's latest run for that year.

They raise `ValueError` for a point outside its zone's grid.

The package places points on the v2 grid. For the v1.1 store's grid (`33N`, `33S`), pass
`layout="hemispheres"` to `ProvenanceRecord` or `locate`.

## What is in this folder

Every table is partitioned as `zone=<ZONE>/year=<YEAR>/`, with `<ZONE>` from `utm01` to `utm60` and
`<YEAR>` from 2019 to 2025. Both halves of a zone share its folder.

- `granules/zone=<ZONE>/year=<YEAR>/<sensor>-<snapshot_id>.parquet`: each mosaic's images, per day.
- `shard_dates/zone=<ZONE>/year=<YEAR>/<run_id>.parquet`: per run, tile, sensor and date.
- `update_pixels/zone=<ZONE>/year=<YEAR>/<run_id>.zarr`: for `holes` updates only, the pixels they
  embedded.
- `pixel_sources.icechunk/`: per run, pixel and date, which image supplied the pixel.

### `granules`

One row per image, per solar day, per sensor, for one mosaic snapshot. A file is written once, by
the first run that read that snapshot, and shared by every later run that read it.

- Each row carries the image's catalogue ID (`granule_id`), its catalogue entry (`stac_item_url`,
  `provider`, `collection`), `acquired_at`, `cloud_cover`, its footprint as GeoParquet
  (`geometry`), and `assets`, the URLs of the files that were read. A URL that no longer resolves
  means the catalogue entry has moved since.
- `status` says what the mosaic did with the image:
  - `fused`: layered into the mosaic, at position `fusion_order`.
  - `duplicate`: another copy of an image the mosaic used; left out.
  - `unreadable`: a copy that would not read and was replaced; left out.
  - `missing_bands`: a radar image whose catalogue entry lacks its VV or VH file; left out.
  - `low_coverage` or `producer_conflict`: the whole day was skipped, for that reason. Every image
    of a skipped day carries the day's reason, which can also be `unreadable`, or `missing_bands`
    when every radar image of the day lacked a polarisation.
- Rows that were left out have no `fusion_order`.

### `shard_dates`

One row per tile, sensor and date on which an image had data in the tile. It answers questions
about a whole tile; a pixel's lookup does not need it.

- `valid_px`: the tile's pixels whose observation the model used that day.
- `sources`: the `fusion_order` of every image with data at any of the tile's pixels, used or not.
- `snapshot_id`: the mosaic the run read, which is the key into `granules`.
- `embedded_px`: the run's count of embedded pixels in the whole tile, repeated on each row.

### `pixel_sources`

One Icechunk repository with a group per run, `<ZONE>/<YEAR>/<run_id>`. Each group holds:

- one `int16` array per sensor, with dimensions `(date, northing, easting)` on the zone's grid (the
  store's `y` and `x`), and its dates as `<sensor>_date`;
- attributes: `snapshot_<sensor>`, the mosaic each array describes; `mode`, which is `fill`,
  `shards` or `holes`; `grid_shape`, the arrays' height and width in pixels; and `shard_px`, a
  tile's side, 2048.

Each value `k` says which image supplied the pixel on that date:

- `k > 0`: the model used this observation.
- `k < 0`: an image had data here, but the model rejected it, as for cloud.
- `k == 0`: no image had data here.
- The image is the one at `fusion_order = abs(k) - 1` in that date's `granules` list for the
  group's snapshot.

The model reads at most 256 observations per sensor. At a pixel with more valid ones, it read a
fixed, evenly spaced subset of the positive values.

## Which run holds a pixel

A tile's pixels can come from more than one run, because a `holes` update fills only the pixels the
runs before it left empty. The registry's `source_runs` lists the runs whose pixels a tile holds,
oldest first. To find the run that holds one pixel:

1. Take the tile's `source_runs` from the registry's `master/` row.
2. Walk it from the newest run to the oldest.
3. A run whose `mode` is `fill` or `shards` holds every pixel of the tile: stop there.
4. A run whose `mode` is `holes` holds only the pixels its `update_pixels` mask marks. If the mask
   marks the pixel, stop there; otherwise go on to the next older run.

The registry is merged after each run, but it can lag. The helpers check that the registry has
caught up with the store before answering, and raise `LookupError` if not; step 1 of the code below
makes the same check by hand.

`source_runs` is null where the tile has no complete record, such as a tile processed before the
record existed. A tile its run refused in full may also have no record; that run's `shard_dates`
file lists such tiles in its `unrecorded_tiles` metadata.

## Advanced: reading the record without the package

With polars, zarr and icechunk. `TILE`, `PX_ROW` and `PX_COL` are what `locate` returns, or what the
`place` function in the store's guide returns.

```python
import icechunk, json, numpy as np, polars as pl, zarr

REGISTRY = "s3://tessera-embeddings/v2/dclimate.registry"
ZONE, YEAR, TILE, PX_ROW, PX_COL = "utm33", 2024, "chunk_229_6", 726, 590   # Rome
S3 = {"aws_region": "us-west-2", "skip_signature": "true"}   # anonymous reads
prov = f"{REGISTRY}/provenance"

# 1. The runs whose pixels the tile holds, oldest first. None: the tile has no complete record.
master_uri = f"{REGISTRY}/master/zone={ZONE}/year={YEAR}/part-0.parquet"
runs = pl.read_parquet(master_uri, storage_options=S3).filter(pl.col("tile") == TILE)["source_runs"].item()
#    Check the registry has caught up: its file is stamped with every run that had written to the
#    year in the store, as [run, time of the run's latest commit], oldest first.
s_bucket, s_key = (REGISTRY.removesuffix(".registry") + ".icechunk").removeprefix("s3://").split("/", 1)
s_repo = icechunk.Repository.open(icechunk.s3_storage(bucket=s_bucket, prefix=s_key, region="us-west-2", anonymous=True))
latest = {}
for s in reversed(list(s_repo.ancestry(branch="main"))):   # oldest first, so a run's last commit wins
    if (m := (s.metadata or {}).get("shard_write")) and m["zone"] == ZONE and m["year"] == YEAR:
        latest[m["run_id"]] = s.written_at.isoformat()
writes = sorted(([run, at] for run, at in latest.items()), key=lambda entry: entry[1])
stamp = pl.read_parquet_metadata(master_uri, storage_options=S3)["store_runs"]
assert json.loads(stamp) == writes, "the registry has not caught up with the store's latest commit"

# 2. The run that holds the pixel, by the steps in "Which run holds a pixel".
bucket, key = prov.removeprefix("s3://").split("/", 1)
repo = icechunk.Repository.open(icechunk.s3_storage(
    bucket=bucket, prefix=f"{key}/pixel_sources.icechunk", region="us-west-2", anonymous=True))
store = repo.readonly_session("main").store
for run_id in reversed(runs):
    run = zarr.open_group(store, path=f"{ZONE}/{YEAR}/{run_id}", mode="r")
    if run.attrs["mode"] != "holes":
        break
    try:
        mask = zarr.open_group(f"{prov}/update_pixels/zone={ZONE}/year={YEAR}/{run_id}.zarr",
                               mode="r", storage_options={"anon": True})
    except FileNotFoundError:
        continue                                   # a holes update that embedded nothing
    if TILE in mask and mask[TILE][PX_ROW, PX_COL]:
        break
else:
    raise LookupError(f"none of {runs} wrote this pixel")
meta = pl.read_parquet_metadata(f"{prov}/shard_dates/zone={ZONE}/year={YEAR}/{run_id}.parquet", storage_options=S3)
assert TILE not in meta.get("unrecorded_tiles", "").split(","), "a refused tile its run recorded nothing for"

# 3. The pixel's value on each date, per sensor, from that run's group.
tile_row, tile_col = (int(n) for n in TILE.removeprefix("chunk_").split("_"))
iy = tile_row * run.attrs["shard_px"] + PX_ROW   # array index on the zone's grid
ix = tile_col * run.attrs["shard_px"] + PX_COL
seen = []
for sensor in ("s2", "s1_asc", "s1_desc"):
    if sensor not in run:
        continue
    k = run[sensor][:, iy, ix].astype(np.int64)
    days = run[f"{sensor}_date"][:].astype("datetime64[ns]").astype("datetime64[D]")
    seen.append(pl.DataFrame({
        "sensor": sensor, "snapshot_id": run.attrs[f"snapshot_{sensor}"], "solar_day": days[k != 0],
        "valid": k[k != 0] > 0, "fusion_order": (np.abs(k[k != 0]) - 1).astype(np.int16),
    }))
seen = pl.concat(seen)

# 4. Join each value to its image through the snapshot, date and fusion order.
granules = pl.read_parquet(f"{prov}/granules/zone={ZONE}/year={YEAR}/*.parquet", storage_options=S3)
pixel = seen.join(granules, on=["sensor", "snapshot_id", "solar_day", "fusion_order"]).sort("sensor", "solar_day")
```

`pixel` holds the same rows as `pixel_granules`. Always join `granules` through `snapshot_id`,
never through `run_id`: a mosaic's list is written once and shared by every run that read it.

### With SQL

The tables are plain Parquet. With [DuckDB](https://duckdb.org) (`pip install duckdb`), continuing
from the code above; DuckDB shows times in your local time zone.

```python
import duckdb

con = duckdb.connect()
con.sql("INSTALL httpfs; LOAD httpfs; SET s3_region = 'us-west-2'")
table = f"{prov}/{{}}/zone={ZONE}/year={YEAR}/*.parquet"

# A day: the optical mosaic of 9 May, its images in fusion order, then those left out.
# One set per mosaic snapshot that holds the day.
con.sql(f"""
SELECT snapshot_id, fusion_order, status, granule_id, platform, acquired_at, cloud_cover
FROM read_parquet('{table.format("granules")}')
WHERE sensor = 's2' AND solar_day = DATE '2024-05-09'
ORDER BY snapshot_id, fusion_order NULLS LAST, granule_id""")

# A tile: per sensor and date the run recorded, every image with data at one of its pixels.
con.sql(f"""
SELECT d.sensor, d.solar_day, d.valid_px, g.fusion_order, g.granule_id, g.acquired_at, g.cloud_cover
FROM read_parquet('{table.format("shard_dates")}') AS d, UNNEST(d.sources) AS s(fusion_order)
JOIN read_parquet('{table.format("granules")}') AS g
  ON g.sensor = d.sensor AND g.snapshot_id = d.snapshot_id AND g.solar_day = d.solar_day
 AND g.fusion_order = s.fusion_order
WHERE d.run_id = '{run_id}' AND d.tile = '{TILE}'
ORDER BY d.sensor, d.solar_day, g.fusion_order""")

# The pixel, from the `seen` frame of step 3.
con.sql(f"""
SELECT p.sensor, p.solar_day, p.valid, g.fusion_order, g.granule_id, g.acquired_at, g.cloud_cover, g.assets
FROM seen AS p
JOIN read_parquet('{table.format("granules")}') AS g
  ON g.sensor = p.sensor AND g.snapshot_id = p.snapshot_id AND g.solar_day = p.solar_day
 AND g.fusion_order = p.fusion_order
ORDER BY p.sensor, p.solar_day""")
```

## Limits

- **The record lists the inputs, not their influence.** It says which images went into an
  embedding, not how much each one mattered; the model offers no such attribution.
- **Only runs that recorded provenance appear.** A zone-year processed without the record has no
  files here. The v1.1 store has no record at all.

## Licence and contact

The data is released under CC0. How to cite it, and where to report a problem, are in the store's
guide, `s3://tessera-embeddings/v2/README.md`.

## Going deeper

- [The store's guide on GitHub](https://github.com/dClimate/tessera-embeddings/blob/main/docs/store-v2.md).
- [The registry's guide on GitHub](https://github.com/dClimate/tessera-embeddings/blob/main/docs/registry.md).
- [How the record is made, sized and checked](https://github.com/dClimate/tessera-embeddings/blob/main/context_docs/storage/registry-provenance-plan.md).
- [Decision record: why the record is shaped as it is](https://github.com/dClimate/tessera-embeddings/blob/main/context_docs/decisions/035-a-provenance-record-for-the-published-store.md).

## About this page

This page is published as `s3://tessera-embeddings/v2/dclimate.registry/provenance/README.md`. Its
source is [docs/provenance.md](https://github.com/dClimate/tessera-embeddings/blob/main/docs/provenance.md)
in the tessera-embeddings repository, which built the store.

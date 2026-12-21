# The TESSERA v2 provenance record

Which satellite images made each embedding in the v2 global TESSERA store, down to the one image
that supplied each pixel on each date. It sits in the store's registry, under `provenance/`, beside
`master/` and `runs/`, and anyone can read it anonymously from `us-west-2`:

```
  s3://tessera-embeddings/v2/dclimate.icechunk/              the embeddings
  s3://tessera-embeddings/v2/dclimate.registry/              one row per tile per year
  s3://tessera-embeddings/v2/dclimate.registry/provenance/   this record
```

This page is published as `README.md` in that `provenance/` folder. Its source is
[`docs/provenance.md`][self] in the tessera-embeddings repository, which built the store. The
registry's README, [`registry.md`][registry], describes the table this record hangs from, and the
store's, [`store-v2.md`][store], the embeddings. The v1.1 store has no record: its imagery was
deleted before the record existed. A zone-year filled without the record has no files here.

## What is in this folder

```
  provenance/
  ├── granules/      zone=<ZONE>/year=<YEAR>/<sensor>-<snapshot_id>.parquet  each mosaic's images, per day
  ├── shard_dates/   zone=<ZONE>/year=<YEAR>/<run_id>.parquet   per run, tile, sensor and date
  ├── update_pixels/ zone=<ZONE>/year=<YEAR>/<run_id>.zarr      holes updates only: the pixels they embedded
  └── pixel_sources.icechunk/                                  per run, per pixel and date: which image
```

`<ZONE>` is a whole UTM column, `utm01` to `utm60`, and `<YEAR>` runs from 2019 to 2025. A tile
here is the same 2048-pixel unit as a registry row, and the `tile` column names it the same way. The sensors are `s2` (optical), `s1_asc` and `s1_desc` (radar by orbit direction).

- **`granules`**: one row per image per day per sensor, in the order the day's mosaic was built
  (`fusion_order`, 0 first; the first image with data at a pixel supplies it). A file holds one
  mosaic snapshot's lists, named on every row as `snapshot_id`, and is written once, by the first
  run that read that snapshot. Each row carries the image's catalogue ID and link, acquisition
  time, cloud cover, footprint (GeoParquet) and the URLs of the files that were read, as the
  catalogue published them (radar is read through rewritten links, which are not recorded). A URL that no
  longer resolves is itself information: the catalogue entry has moved since. After a day's fused
  images come the copies the ingest set aside before building the mosaic, with no `fusion_order`
  and a `status` saying why: `duplicate`, another copy of an image it used; `unreadable`, a copy
  that would not read and was replaced; or `missing_bands`, a radar image whose catalogue entry
  lacks its VV or VH file. Fused rows have `status` `fused`. A day the ingest skipped whole has
  no fused rows, only its images, each marked with the day's reason: `low_coverage`,
  `producer_conflict`, `unreadable`, or `missing_bands` when every radar image of the day lacked a
  polarisation.
- **`shard_dates`**: one row per tile, sensor and date on which an image had data at the tile, with
  `valid_px`, the tile's pixels whose observation the model used that day; `sources`, the
  `fusion_order` of every image with data at at least one of its pixels, used or not; and
  `snapshot_id`, the mosaic the run read, which is the key into `granules`; and `embedded_px`, the
  run's count of embedded pixels in the whole tile, repeated on each of its rows. It answers
  questions about a whole tile; a pixel's lookup does not need it.
- **`pixel_sources`**: one Icechunk repository with a group `<ZONE>/<YEAR>/<run_id>`, holding a
  `(date, northing, easting)` `int16` array per sensor on the column's grid (the store's `y` and `x`), and its dates as
  `<sensor>_date`. The group's attributes name the mosaic each sensor's array describes, as
  `snapshot_<sensor>`; the run's `mode`, `fill`, `shards` or `holes`; and the grid, as `grid_shape`
  (the arrays' height and width in pixels) and `shard_px` (a tile's side, 2048). A value `k` names the image at `fusion_order = |k| - 1` in that mosaic's
  `granules` list for the date. Positive means the model used that observation; negative means the
  image had data there and the model rejected it, a cloud for instance; `0` means no image had
  data. One caveat on "used": the model takes at most 256 observations per sensor, so at a pixel
  with more valid ones than that it read a fixed, evenly spaced subset of the positive values.

## Reading the record with the helpers

The tessera-embeddings package answers the three usual questions as polars tables. It is not on
PyPI; install it from GitHub:

```
pip install "tessera_embeddings[aws] @ git+https://github.com/dClimate/tessera-embeddings.git"
```

`anonymous=True` reads the record without an AWS account. The pixel calls also read the store's own
record of its runs, from the store the registry sits beside (`<name>.registry` beside
`<name>.icechunk`). Each pixel call takes several seconds from outside `us-west-2`.

```python
import datetime as dt
from tessera_embeddings.storage.provenance_reader import ProvenanceRecord, locate

REGISTRY = "s3://tessera-embeddings/v2/dclimate.registry"
record = ProvenanceRecord(REGISTRY, region="us-west-2", anonymous=True)

# A pixel: one row per sensor and date an image had data there, from the run that holds the pixel.
pixel = record.pixel_granules(45.5071, 14.3761, 2024)
locate(45.5071, 14.3761)   # PixelLocation(zone='utm33', tile='chunk_209_14', row=1908, col=70)

# A tile: per sensor and date one run recorded, its valid pixels and every image with data there.
run_id = pixel["run_id"][0]          # or a run from the tile's `source_runs` in the registry
record.shard_granules("utm33", 2024, "chunk_209_14", run_id)

# A day: every image in the optical mosaic of 9 May, in fusion order, then the copies set aside.
record.day_granules("utm33", 2024, "s2", dt.date(2024, 5, 9))
```

| call | one row per | columns |
|---|---|---|
| `pixel_granules(lat, lon, year)`, or `pixel_granules_at(locate(...), year)` | sensor and date with data at the pixel | `run_id`, `sensor`, `solar_day`, `valid` (did the model use it), `fusion_order`, `granule_id`, `platform`, `acquired_at`, `cloud_cover`, `assets` (the catalogue's URLs of the files read) |
| `shard_granules(zone, year, tile, run_id)` | sensor, date and image with data in the tile | `shard_dates`' columns, with `sources` unnested as `fusion_order`, and the image's `granules` row |
| `day_granules(zone, year, sensor, day, run_id=None)` | image in the day's mosaic, then each copy set aside | the `granules` row; `run_id` keeps the mosaic that run read |

The pixel calls raise `LookupError` where the tile has no complete record, or where the registry
has not yet caught up with the store's latest run for the year (both below), including any year
before 2019, which v2 never filled; and `ValueError` for a point outside its zone's grid. Points are placed on the v2 stores' grid, whose
zones are whole UTM columns (`utm33`); pass `layout="hemispheres"` to the record or to `locate` for
a store on v1.1's grid (`33N`, `33S`), which differs south of the equator. A column is filled as two
halves, `utm33n` and `utm33s`, each its own run, but both halves' records sit under the column's
`zone=utm33`, as its registry rows do.

## Which run holds a pixel

A tile's pixels can come from more than one run: a holes update fills only the pixels the run
before it left empty. The master row's `source_runs` lists the runs whose pixels the tile holds,
oldest first. Walk it from the newest: a run whose group's `mode` is `holes` holds the pixels its
`update_pixels` mask marks, the pixels it embedded, and a fill or a shards update holds every
pixel; the first run that holds the pixel has its record. Every merge derives `source_runs` afresh from the store's shard
commits, in the order they landed: a fill or a shards update starts the list again, and a holes
update adds itself.

A merge follows each run's commit, but it can lag or fail, and until it lands a run that has just
written the tile is missing from `source_runs`. So each merge stamps the master file with every run
that had written shards into the year, each as its run and the time of its latest commit, as
`store_runs` in its key-value metadata. The pixel calls build the same list from the store now, from its commit history
and its run records, and a difference raises `LookupError` rather than naming an older run's
images. That catches a run whose shards have committed but whose run record has not, and a retry
under the same run id. A by-hand reader makes the same check, step 1 below.

`source_runs` is null where the tile has no complete record, such as a run from before the record
existed. One more case has none: a refused tile whose run staged no record for it, which that
run's `shard_dates` file lists in its `unrecorded_tiles` metadata.

## Reading the record by hand

Without the package, with polars, zarr and icechunk (and `duckdb` for the SQL below). `TILE`, `ROW`
and `COL` are what `locate` returns; to place a point without it, project it to the column's
EPSG:326NN and divide by the 10 m pixel, as the store's README, [`store-v2.md`][store], describes.

```python
import icechunk, json, numpy as np, polars as pl, zarr

REGISTRY = "s3://tessera-embeddings/v2/dclimate.registry"
ZONE, YEAR, TILE, ROW, COL = "utm33", 2024, "chunk_209_14", 1908, 70
S3 = {"aws_region": "us-west-2", "skip_signature": "true"}   # anonymous reads
prov = f"{REGISTRY}/provenance"

# 1. The runs whose pixels the tile holds, oldest first. None: the tile has no complete record.
master_uri = f"{REGISTRY}/master/zone={ZONE}/year={YEAR}/part-0.parquet"
runs = pl.read_parquet(master_uri, storage_options=S3).filter(pl.col("tile") == TILE)["source_runs"].item()
#    Trust it only if the master was merged after every run that wrote shards into the year: its
#    stamp lists them, oldest first, as [run, time of the run's latest commit]. Each shard commit
#    names its run, zone and year in its metadata. (This reads the store's history; once the store's
#    old snapshots are expired, the package's reader also takes runs from the zone group's records.)
s_bucket, s_key = (REGISTRY.removesuffix(".registry") + ".icechunk").removeprefix("s3://").split("/", 1)
s_repo = icechunk.Repository.open(icechunk.s3_storage(bucket=s_bucket, prefix=s_key, region="us-west-2", anonymous=True))
latest = {}
for s in reversed(list(s_repo.ancestry(branch="main"))):   # oldest first, so a run's last commit wins
    if (m := (s.metadata or {}).get("shard_write")) and m["zone"] == ZONE and m["year"] == YEAR:
        latest[m["run_id"]] = s.written_at.isoformat()
writes = sorted(([run, at] for run, at in latest.items()), key=lambda entry: entry[1])
stamp = pl.read_parquet_metadata(master_uri, storage_options=S3)["store_runs"]
assert json.loads(stamp) == writes, "the registry has not caught up with the store's latest commit"

# 2. The run that holds the pixel: newest first, a holes update where its mask marks the pixel,
#    else a fill or a shards update. Each run's group in pixel_sources states its mode.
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
    if TILE in mask and mask[TILE][ROW, COL]:
        break
else:
    raise LookupError(f"none of {runs} wrote this pixel")
meta = pl.read_parquet_metadata(f"{prov}/shard_dates/zone={ZONE}/year={YEAR}/{run_id}.parquet", storage_options=S3)
assert TILE not in meta.get("unrecorded_tiles", "").split(","), "a refused tile its run recorded nothing for"

# 3. The pixel's value on each date, per sensor, from that run's group.
r, c = (int(n) for n in TILE.removeprefix("chunk_").split("_"))
y, x = r * run.attrs["shard_px"] + ROW, c * run.attrs["shard_px"] + COL   # on the zone's grid
seen = []
for sensor in ("s2", "s1_asc", "s1_desc"):
    if sensor not in run:
        continue
    k = run[sensor][:, y, x].astype(np.int64)        # 0: no image; > 0 used; < 0 rejected
    days = run[f"{sensor}_date"][:].astype("datetime64[ns]").astype("datetime64[D]")
    seen.append(pl.DataFrame({
        "sensor": sensor, "snapshot_id": run.attrs[f"snapshot_{sensor}"], "solar_day": days[k != 0],
        "valid": k[k != 0] > 0, "fusion_order": (np.abs(k[k != 0]) - 1).astype(np.int16),
    }))
seen = pl.concat(seen)

# 4. Each value, its date and the run's snapshot are a `granules` key: the image itself.
granules = pl.read_parquet(f"{prov}/granules/zone={ZONE}/year={YEAR}/*.parquet", storage_options=S3)
pixel = seen.join(granules, on=["sensor", "snapshot_id", "solar_day", "fusion_order"]).sort("sensor", "solar_day")
```

`pixel` holds the same rows as `pixel_granules`. The tables are plain Parquet, so SQL reads them
too; with [DuckDB](https://duckdb.org) (`pip install duckdb`), the pixel joins the `seen` frame from
step 3. DuckDB shows times in your local time zone.

```python
import duckdb

con = duckdb.connect()
con.sql("INSTALL httpfs; LOAD httpfs; SET s3_region = 'us-west-2'")
table = f"{prov}/{{}}/zone={ZONE}/year={YEAR}/*.parquet"

# A day: the optical mosaic of 9 May, its images in fusion order, then the copies set aside.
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

# The pixel.
con.sql(f"""
SELECT p.sensor, p.solar_day, p.valid, g.fusion_order, g.granule_id, g.acquired_at, g.cloud_cover, g.assets
FROM seen AS p
JOIN read_parquet('{table.format("granules")}') AS g
  ON g.sensor = p.sensor AND g.snapshot_id = p.snapshot_id AND g.solar_day = p.solar_day
 AND g.fusion_order = p.fusion_order
ORDER BY p.sensor, p.solar_day""")
```

Join `granules` through a snapshot, never through `run_id`: a mosaic's list is written once and
shared by every run that read that mosaic.

The record says what went in, not how much each image mattered: the model has no attribution. For
a pixel observed more often than the model's longest sequence, the model reads a fixed subset of
these dates, chosen by a deterministic rule from the dates alone.

## Going deeper

- How the record is made, sized and checked: [`registry-provenance-plan.md`][plan].
- Why it is shaped as it is: [ADR 035][adr].

[self]: https://github.com/dClimate/tessera-embeddings/blob/main/docs/provenance.md
[registry]: https://github.com/dClimate/tessera-embeddings/blob/main/docs/registry.md
[store]: https://github.com/dClimate/tessera-embeddings/blob/main/docs/store-v2.md
[plan]: https://github.com/dClimate/tessera-embeddings/blob/main/context_docs/storage/registry-provenance-plan.md
[adr]: https://github.com/dClimate/tessera-embeddings/blob/main/context_docs/decisions/035-a-provenance-record-for-the-published-store.md

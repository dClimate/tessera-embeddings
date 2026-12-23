# Data behind the v2 campaign cost record

The timings behind [`../v2-campaign-cost.md`](../v2-campaign-cost.md), which defines the terms. They came from logs
that AWS deletes after 30 days. Both files are Parquet.

**`gpu_time_per_tile.parquet`**: one row for each of the 2,698,449 tile-years.

| column | meaning |
|---|---|
| `zone`, `half`, `year` | the UTM zone, its half (`n` or `s`) and the year |
| `row`, `col` | the tile's position in the zone's grid; `chunk_<row>_<col>` is its `tile` name in the registry |
| `total_s` | GPU seconds the tile took |
| `prologue_s` | of those, seconds before inference started: reading the tile's cloud mask and first strip of imagery from S3 into the machine's memory, with the GPU idle. Near zero where this was fetched during the previous tile |
| `infer_s` | of those, seconds running inference: batching pixels on the CPU, copying them to the GPU and running the model, which were not timed apart |
| `t_kept`, `t_s1_asc`, `t_s1_desc` | dates the model used: optical, ascending radar, descending radar. The radar columns are empty for the 1,753 tile-years with no pixel to embed. `t_kept` leaves out dates with no usable pixel, so it is about 11% below the **optical dates** in the cost formula; do not use it there |
| `valid_px` | pixels embedded |

Where a tile was computed more than once, the row is the last time.

**`ingest_runs.parquet`**: one row for each of the campaign's ingest runs. A run that failed or was cancelled has its
own row, and the run that resumed it another.

| column | meaning |
|---|---|
| `zone`, `half`, `year` | the zone-year ingested |
| `sensor` | `s2` (optical), `s1_asc` or `s1_desc` (radar) |
| `state` | `COMPLETED`, `FAILED` or `CANCELLED` |
| `start_date`, `hours` | the day it started, in UTC, and how long it ran |
| `workers` | its fleet width; `hours` × `workers` is its worker-hours |

**To join the two files,** use `zone`, `half` and `year`.

## Observations, dates and location

These are in two public tables, which need no AWS account. Both join to `gpu_time_per_tile.parquet` on `zone`, `year`
and `tile`.

- **The registry** (`master/`) has one row per tile-year, with its bounding box in degrees and its median optical count.
- **The provenance table** (`provenance/shard_dates/`) has one row per run, tile, sensor and date, with the pixels
  usable on that date. It gives the inputs the cost formula needs. An update adds its own rows for the tiles it changes,
  so keep one run per tile, as the example does, or dates will be counted twice.

This example puts the formula's inputs beside the measured GPU time, for one zone and year. It reads about two million
rows.

```python
import polars as pl

ZONE, YEAR, TILE_PX = "utm33", 2024, 2048 * 2048
ROOT = "s3://tessera-embeddings/v2/dclimate.registry"
part = f"zone={ZONE}/year={YEAR}/*.parquet"
opts = {"storage_options": {"aws_region": "us-west-2", "skip_signature": "true"}, "hive_partitioning": False}

registry = (
    pl.scan_parquet(f"{ROOT}/master/{part}", **opts)
    .select(
        "tile",
        latitude=(pl.col("bbox_south") + pl.col("bbox_north")) / 2,
        run_id=pl.col("source_runs").list.first(),  # the run that computed the whole tile
    )
    .collect()
)
optical = pl.col("sensor") == "s2"
inputs = (
    pl.scan_parquet(f"{ROOT}/provenance/shard_dates/{part}", **opts)
    .join(registry.lazy(), on=["tile", "run_id"])
    .group_by("tile", "latitude")
    .agg(
        optical_dates=optical.sum(),
        optical_obs=pl.col("valid_px").filter(optical).sum() / TILE_PX,
        radar_obs=pl.col("valid_px").filter(~optical).sum() / TILE_PX,
    )
    .collect()
)
gpu = (
    pl.read_parquet("gpu_time_per_tile.parquet")
    .filter(pl.col("zone") == ZONE, pl.col("year") == YEAR)
    .with_columns(tile=pl.format("chunk_{}_{}", "row", "col"))
)
tiles = gpu.join(inputs, on="tile").with_columns(
    estimated_s=14.8 + 1.06 * pl.col("optical_obs") + 1.27 * pl.col("radar_obs") + 0.16 * pl.col("optical_dates")
)
print(tiles.select("tile", "latitude", "optical_dates", "optical_obs", "radar_obs", "total_s", "estimated_s"))
```

Machine names, run identifiers and account details were left out.

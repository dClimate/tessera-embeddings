# Data behind the v2 campaign cost record

The timings behind [`../v2-campaign-cost.md`](../v2-campaign-cost.md), which defines the terms. They came from logs
that AWS deletes after 30 days, so this is the only lasting copy. Both files are Parquet.

**`gpu_time_per_tile.parquet`**: one row for each of the 2,698,449 tile-years.

| column | meaning |
|---|---|
| `zone`, `half`, `year` | the UTM zone, its half (`n` or `s`) and the year |
| `row`, `col` | the tile's position in the zone's grid; `chunk_<row>_<col>` is its `tile` name in the registry |
| `total_s` | GPU seconds the tile took |
| `prologue_s` | of those, seconds before inference started: reading the tile's cloud mask and first strip of imagery from S3 into the machine's memory, with the GPU idle. Near zero where this was fetched during the previous tile |
| `infer_s` | of those, seconds running inference: batching pixels on the CPU, copying them to the GPU and running the model, which were not timed apart |
| `t_kept`, `t_s1_asc`, `t_s1_desc` | dates used: optical, ascending radar, descending radar. Empty where the tile was skipped |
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

**Observations, cloud and location** are in the public v2 registry, which joins on `zone`, `year` and `tile`:

```python
import polars as pl

s3 = {"aws_region": "us-west-2", "skip_signature": "true"}
registry = pl.scan_parquet(
    "s3://tessera-embeddings/v2/dclimate.registry/master/zone=utm33/year=2024/*.parquet",
    storage_options=s3, hive_partitioning=False,
).select("tile", "median_obs_where_any", "bbox_south").collect()
gpu = (
    pl.read_parquet("gpu_time_per_tile.parquet")
    .filter(pl.col("zone") == "utm33", pl.col("year") == 2024)
    .with_columns(tile=pl.format("chunk_{}_{}", "row", "col"))
)
print(gpu.join(registry, on="tile").select("tile", "total_s", "median_obs_where_any", "bbox_south"))
```

Machine names, run identifiers and account details were left out.

# Public API

This is the canonical list of names that the `tessera_embeddings`
package commits to. Anything not on this list is implementation
detail and may change in any release without warning.

CI checks that every name in `tessera_embeddings.__all__` resolves; keeping this page in step with `__all__` is a review duty, not a test.

## Configuration

- `BucketPaths` — pydantic model for storage URIs (inputs / outputs).
  Pass to flows / runners; never read from env inside the package.
- `InferenceConfig` — frozen-ish dataclass with model, sampling, and
  Ray-actor parameters.
- `AssemblyConfig` — worker-process pool sizing for the
  embedding-assembly phase (raw-zarr fork/merge writes).
- `TimeWindow` — 12-month rolling window.
- `parse_time_window(s: str) -> TimeWindow` — parses
  `"Month YYYY"` strings.
- `checkpoint_filename(norm_source: str | None = None, *, model_version) -> str`
  — canonical checkpoint filename for `model_version` (`"v1.1"` or
  `"v2-large"`). v1.1 ships two, chosen by `norm_source` (`"aws"`, the
  default, or `"mpc"`); v2 ships one and ignores it.
- `INFERENCE_CHUNK_SIZE` — pixel size of one spatial inference tile (2048).
  One tile is exactly one output shard, and both paths use this constant — the
  global fill rejects any `InferenceConfig.chunk_size` that is not the zone's
  shard pitch, so 2048 is a contract there rather than a default. The whole
  chain divides evenly: a 4096-px ingest chunk is 2×2 tiles, and a tile is 8×8
  of the 256-px inner chunks.
- `EMBEDDING_DIM` — output dimension of one Tessera embedding (128).

## Errors

- `ConfigMismatchError` — store config differs from the manifest.
- `CorruptedStoreError` — Icechunk store cannot be opened cleanly.
- `InsufficientCoverageError` — date range fails the time-window
  coverage check.

## Ingest (domain)

- `ingest_s2_roi_reflectance(*, roi_zarr_path, start_date, end_date,
  store_path, pool, ...) -> IngestResult` — pure-domain S2 L2A
  reflectance ingest. Caller supplies a running
  `ingest.block_pool.BlockPool`. `stream_stac_monthly` (default **True**)
  queries the catalog one month at a time instead of the whole window up
  front, bounding how many STAC items are retained at once. Loads and
  writes are always restricted to the chunk-aligned windows where the ROI
  mask has land — that behaviour is unconditional and has **no flag** (see
  [Cropping to live windows](ingest/performance.md#cropping-to-live-windows-unconditional)
  for why the former `crop_to_live_windows` parameter was removed rather
  than defaulted).
- `ingest_s1_roi_sar(*, roi_zarr_path, start_date, end_date,
  store_path, pool, orbit, ...) -> SarIngestResult` — pure-domain
  S1 OPERA RTC ingest with batched windows and a credential callback it
  calls as the credential nears expiry.
- `IngestResult` — dataclass returned from S2 ingest.
- `SarIngestResult` — dataclass returned from S1 ingest.
- `S1Orbit` — `Literal["ascending", "descending"]`.

## Inference (domain)

- `run_id_prefix(model_version) -> str` — the prefix a staging `run_id`
  must carry for `model_version`, empty for `v1.1`. **Mint every `run_id`
  through this**, including fresh ones: `run_inference` reads an
  unprefixed id as v1.1 and refuses a v2 config, because a staged chunk is
  `(H, W, 128)` int8 either way and the prefix is the only record of which
  encoder wrote it.

  ```python
  run_id = run_id_prefix(config.model_version) + uuid.uuid4().hex[:12]
  ```

- `run_inference(*, num_actors, config, chunks, mosaic_base,
  staging_base, run_id, t0, log, on_actor_retire=None) -> list[dict]`
  — pure-domain Ray-based inference run; `run_id` must be minted with
  `run_id_prefix` above. Caller is responsible for
  having connected to Ray (`ray.init` or attached to a cluster).
  `t0` is **accepted and ignored**. The progress line it fed now times
  inference from the dispatch loop's own start, because a run's start
  includes the ingest look-ahead, cluster bringup and model load — so
  reporting it beside a chunk counter read as though inference had been
  running that long. Kept so this surface does not break; drop it on the
  next deliberate pass here.

## Subpackages with their own surfaces

The following subpackages expose APIs that are documented per-module
rather than re-exported from the top-level package:

- `tessera_embeddings.ingest.block_pool` — `BlockPool`, the worker processes an
  ingest runs on. Used as a context manager; `processes` is required.
- `tessera_embeddings.providers.aws` — AWS Ray provisioning, credentials for worker
  processes (`credentials`), and the sweep of leftover ECS tasks (`ecs`).
  See `providers/aws/gotchas.md`.
- `tessera_embeddings.providers.local` — single-machine Ray.
- `tessera_embeddings.orchestration.prefect.flows` — `@flow`
  definitions for the reference Prefect deployment.
- `tessera_embeddings.orchestration.prefect.tasks` — thin task shells.
- `tessera_embeddings.orchestration.runners.plain` — orchestrator-free
  YAML-driven pipeline runner.
- `tessera_embeddings.profiling` — operator profiling harnesses for the
  ingest and inference (Ray GPU) stages. Installed as
  console scripts: `te-ingest-log-queries`,
  `te-ingest-report`, `te-observe-cluster`, `te-compare-outputs`,
  `te-compare-stores`; each also runs as
  `python -m tessera_embeddings.profiling.<stage>.<tool>`. The AWS-facing
  ones need the `aws` extra. See `profiling/README.md`.
- `tessera_embeddings.storage` — Icechunk/Zarr store management:
  `zarr_store` (open / create / append / batched region-write / a batch of dates
  written block by block from a process pool — `write_days_blocks`, with
  `MosaicTarget`, `DayBlocks` and `BlockWrite`) and
  `empty_store` (all-fill store seeding — `create_empty_store`,
  `create_empty_store_from_coords`, `VarSpec`) and `time_axis` (how a store
  encodes its time axis — `TIME_ENCODING`, `read_time_values`, `time_index_of`,
  `compute_doy`, `daily_times`, and the campaign calendar `CAMPAIGN_YEARS`,
  `year_timestamp`, `year_of`, `calendar_year_times`).

  **`daily_times` moved from `empty_store` to `time_axis`.** An explicit public-API
  change rather than a re-export: it belongs with the other time-axis symbols, and a
  second import path for one name is the sprawl this move exists to remove.

  **`global_store` and `published_store` are public, because the published dataset's
  own read recipe depends on them.** `global_store.open_global_repo` is the documented
  way to open TESSERA v1.1 — including `anonymous=True`, the unsigned read that needs no
  AWS account — so it cannot sit outside the surface this document promises to keep
  stable. Public with it: `create_global_repo`, `seed_zone_groups`,
  `append_years`, `set_saved_manifest_preload` (end-of-campaign maintenance) and the identity checks
  `stamp_root_identity` / `check_root_identity` / `check_destination_types`. From
  `published_store`, the reader-side audit helpers: `layout_departures`,
  `coordinate_departures`, `live_shards` / `live_shards_async`, `shard_pixel_window`,
  `sample_live_pixels`, `calendar_years`. `missing_seeded_arrays` is in `global_store`, not here.

## Privacy conventions

- `_`-prefixed module names → fully private (e.g.
  `orchestration.prefect.flows._ray_lifecycle`).
- `_`-prefixed function / attribute names → private to that module.
- `@typing.final` on public dataclasses / pydantic models → no
  subclassing. ty enforces statically.

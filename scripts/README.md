# scripts/

Code that runs against production on an ad-hoc basis, so it has no home inside the
orchestrated stack. Nothing here is imported by `src/tessera_embeddings/`, and the
architecture rules do not scan it ([ADR 014](../context_docs/decisions/014-architecture-rules-scan-the-package.md)).

## Two tiers, and why the distinction is written down

Every script below is either **supported tooling** — a failure is a bug to repair — or a
**kept-for-reference instrument**, written to settle one question, kept because its findings
are published and anyone re-opening those findings wants the thing that produced them, and
explicitly not maintained. A failure there raises whether to keep the script, not how to fix it.

[ADR 016](../context_docs/decisions/016-scripts-layout-and-shared-modules.md) makes this index
a safety mechanism rather than a courtesy. On 2026-08-17 three scripts were shortlisted for
deletion because nothing referenced them; reading them showed all three were still useful.
**Reference counting finds undocumented code, not dead code** — so an unlisted script is
indistinguishable from an abandoned one.

## `build/` — supported tooling

Produces artifacts the campaign depends on.

| script | what it does |
|---|---|
| `build_landmask_coverage.py` | Builds, verifies and validates the campaign land-mask coverage store from the partner TIFF delivery ([ADR 010](../context_docs/decisions/010-landmask-registry-coverage.md)). The mask is the campaign's work list. |
| `build_stac_collection.py` | Writes the STAC Collection that describes a global store, to sit beside it, from the store's root `geoemb:` attributes and its zones' `years_complete`, validated against STAC and its extensions. Reads the store anonymously and writes a local file; uploading it is a separate step. Rerun when a year first completes or the store's sources change. See [conforming-to-the-zarr-conventions.md §7](../context_docs/storage/conforming-to-the-zarr-conventions.md#7-the-stac-collection-beside-each-global-store). |
| `record_stac_cassettes.py` | Re-records the VCR cassette the S2 parity test replays. Hits the STAC endpoint only, never COG bodies. |

## `maintenance/` — supported tooling that MUTATES something already in service

Kept apart from the read-only tools because anything here changes something consumers are already
using. The bar is higher than for a diagnostic: dry-run by default, refuse rather than adapt when
the state was not what the evidence was gathered against, and be able to undo itself.

| script | what it does |
|---|---|
| `set_published_store_reader_config.py` | Switches the published store's SAVED manifest preload off, so consumers stop inheriting a setting sized for writing that costs them ~2.5 s of every open and returns nothing. On spec version 2 that rewrites the one object holding every tag and the branch pointers, verified non-destructive against a clone of the real store's reference state first. Dry run unless `--apply`; `--rollback` undoes it. |
| `rebuild_registry_measurements.py` | Repairs the registry's `master/`, which every fill otherwise keeps current itself. `repair` rebuilds cells (all, or `--zones`) from their run files, their existing master rows and a fresh re-derivation, from the store's observation-count arrays, of every row their fills left null, writing each cell conditionally through the fill's own `merge_cell`; a cell whose re-derivation or store check is blocked is left untouched. It visits every cell with a run file, a master file or a tagged shard commit, so a master file whose last run file was deleted is emptied. `gate` re-checks the identity the re-derivation rests on over every measured row, then reproduces measured rows from the store, and `repair` self-checks each cell the same way. `verify` audits `master/` cell by cell against `runs/`, and `runs/` against the store's record of who wrote each year, including a shard commit whose cell has no run file at all (`--runs-only` skips the store; `--zones` narrows it). `runs/` is never touched. Dry run unless `--write`; `--anonymous` plus a local `--registry` rehearses everything without credentials. It repaired v1.1's 1,519,045 unmeasured rows (47%), in 3.4 h and about $7 on one 32-vCPU host in us-west-2. See [registry-master.md](../context_docs/storage/registry-master.md) and [registry-backfill.md](../context_docs/storage/registry-backfill.md). |
| `rename_registry_parts_to_runs.py` | Moves a registry written before [ADR 036](../context_docs/decisions/036-the-registry-folder-is-runs.md) from `parts/` to `runs/`, the folder the code reads and writes, leaving `master/` and `provenance/` alone. It copies server-side on S3 and checks every copy against its source (size, then ETag, otherwise the bytes) before deleting a single source; a destination that already exists and differs is refused by name before anything is written, a rerun after a crash finishes the move, and a registry already moved says so. The registry has no lock, so no fill or update may run against it meanwhile. The published registry is written through `PUBLISHED_STORE_WRITER_ROLE_ARN`, as a fill writes it. Dry run unless `--apply`; `--rollback` moves it back. It prints the `verify` to run next. |
| `restamp_root_metadata.py` | Brings a global store root's descriptive metadata up to what the code writes today: `geoemb:model`, `geoemb:source_data`, the geoemb registration, and `geoemb:spatial_layout` (kept only on a `utm_zones` store). None of them decides what a fill writes; an old model URL is still read as the same model. One commit, the snapshot before it tagged once; dry run unless `--apply`, `--rollback --apply` restores it. The published store is written only through the ETLWriter role (`PUBLISHED_STORE_WRITER_ROLE_ARN`), so run it on a production box, after the code it matches is deployed. See [conforming-to-the-zarr-conventions.md §6](../context_docs/storage/conforming-to-the-zarr-conventions.md#6-the-published-v11-store). |
| `backfill_radar_coverage.py` | Adds the `radar_coverage` summary to completed years whose run record lacks it because their fill resumed onto staged tiles, which report no radar counts. It recomputes each tile's counts from the store's `scales` and observation-count arrays and reduces them with the fill's own summary, then writes the field through `commit_year_attrs`, the one writer of `runs`, which retries on conflict and refuses a year that is empty or already has it. Safe while fills run. `--find` lists the years; dry run unless `--apply`. |
| `mark_no_optical_imagery_empty.py` | Marks zone-years complete with no data where the optical catalogue holds no imagery over their live land, for cells the campaign refused before its fills marked such cells themselves. Re-runs each cell's optical preflight against the catalogue the fill would read (`--s2-sources` as the campaign passed it for a year it names, else a source an existing mosaic records, else the default table) and marks only on its decisive verdict, through `campaign.mark_zone_year_empty` with `runs[year].empty_reason` naming the catalogue and collection, then tags the cell. Refuses a cell already complete or holding staged tiles, an ingested mosaic or published shards. Takes `--cells zone/year ...`, or `--find --years ...` to report every incomplete cell of those years the preflight finds decisively empty. Safe beside a live campaign that is not filling the same cells, since the mark goes through the one writer of `years_complete` and `runs`. Dry run unless `--apply`; yield-embeddings `scripts/reopen_zone_year.py` reopens a marked cell. |
| `patch_provenance_dropped_radar.py` | One-off: rewrites the provenance planes' radar 0s that runs staged before #294 left at dates the loader dropped, to minus the granule's index, from a capture of the mosaics taken before they were deleted. It changes only a 0 where the capture names a granule, refuses a zone-year whose capture disagrees with the record, and re-derives the run's `shard_dates` rows from the planes. One commit per zone-year, after tagging the snapshot before it; `--rollback` writes the tagged values back. Dry run unless `--apply`. See [provenance-dropped-radar-patch.md](../context_docs/storage/provenance-dropped-radar-patch.md). |

## `update/` — supported tooling for targeted updates

Plans re-runs of chosen shards in zone-years the campaign has already filled
([ADR 027](../context_docs/decisions/027-targeted-updates.md)). The flows do the inference.

| script | what it does |
|---|---|
| `plan_update.py` | Writes a targeted update's immutable plan to `{inputs}/updates/<name>/plan.json`, from the registry's `master/` (tiles that refused pixels, `--refused`, narrowed by `--zones`, `--years` and an `--aoi` box; `--anonymous` for the public registry) or from a CSV of `zone,year,tile`; `--optical-min-obs` gives the update a depth rule lower than the store's, for its own tiles only ([ADR 028](../context_docs/decisions/028-embed-every-pixel-with-an-optical-observation.md)). Checks it against its land mask first, refusing a zone the mask lacks or a shard outside a zone's grid, and reports each cell's live and dead shards. Dry run unless `--write`. How to use it: [`docs/updates.md`](../docs/updates.md). |

## `diagnostic/` — supported tooling

Answers "why is this environment behaving that way?" and is expected to work on demand.

| script | what it does |
|---|---|
| `check_env.py` | Prints the installed torch variant and CUDA availability — which lock file this environment was actually built from. |
| `ingest_block_bench.py` | Times the S2 ingest as one process per block on one large box, with no Dask: query, plan, coverage gate, write and commit over real imagery, at one or more process counts, with cost per date, CPU, memory, network, pickled fork size and merge time. `--reference` ingests the same dates with the Dask path on the same box, and `--compare` counts the pixels that differ between two stores. It exists to decide whether ingest leaves Dask. Run it in us-west-2. |
| `probe_edl_bearer.py` | Whether a Bearer Earthdata token survives the full ASF redirect chain. Written for a specific auth failure and kept because that failure recurs. |
| `published_store_census.py` | Whether the published global store opens, conforms to the declared layout in all 120 zone groups, and agrees with its own completion tags about which cells are done. Exits non-zero on any disagreement. |
| `published_store_read_bench.py` | Read performance of the published store — open latency, point-vector percentiles, region throughput, bytes on the wire — using the same workloads and concurrency sweep as `scoping/scale_tests/t1_read_bench.py`, so the built store can be compared against the scoped one. |
| `published_registry_census.py` | Whether the published Parquet registry is shaped as designed, whether a whole-dataset read loses columns, how fast an area-of-interest coverage query answers, whether the embedded tiles `master/` names agree with the store's live shards (`--verify-zones`), how many rows of `master/` carry no measurements (fails above `--max-unmeasured`, zero by default, and fails outright if `master/` is absent), and whether every cell of `master/` matches its run files — every tile present, each from its latest run, its fill fields and measurements unaltered — naming each cell that does not. |

## `precision_gate/` — supported tooling for precision changes

The gate every precision change to the forward pass meets
([ADR 043](../context_docs/decisions/043-a-per-class-gate-for-precision-changes.md)). The rule itself is the
library's `profiling.inference.precision_gate`; these scripts feed it and apply it. A run embeds the lattice
four times, today's code on an L40S, A10G and L4 and the candidate branch on an L40S, then scores on CPU.

| script | what it does |
|---|---|
| `embed_lattice.py` | Embeds ADR 012's lattice with the production forward of the code it runs from, for one side (`l40s`, `a10g`, `l4` or `cand`). Refuses a box whose GPU is not the side's card. |
| `calibrate.py` | Per-pixel probe and kNN-20 predictions for every variant the gate scores on one tile (two card pairs, the candidate, a mixed store, 40 matched-noise draws, class-directed controls, refit redraws), sharded, one npz per variant; shard 0 also writes each comparison's ADR 012 envelope. |
| `apply_gate.py` | Applies the gate to one tile's predictions: one verdict per variant over envelope, losses and tripwire, the validity lists and the refit spread, as JSON. With `--exception`, holds failing comparisons to a named exception's bounds (ADR 043 decision 2); each failing comparison's report carries the bounds an exception for it would set. Exits 3 if any comparison neither passes nor stays inside the exception (1 is a crash). |
| `bootstrap.sh`, `launch.sh`, `watch.sh` | Run the above on EC2: `gpu-l40s`, `gpu-a10g`, `gpu-l4`, `gpu-cand`, then `cpu-score`. Every exit uploads the log and a status (`ok`, `not-passed`, or `failed:<step>`) and shuts the box down. `watch.sh` exits 3 when every box finished and a gate did not pass, and fails fast on a failure, a box gone without a status, an error in the log, or 20 minutes without progress. Account infrastructure comes from `GATE_*` environment variables. |

## `scoping/` — kept-for-reference instruments

Each answered one sizing question whose answer is published in `context_docs/`. Kept so a
figure can be re-derived rather than re-argued. **Not maintained**: re-running one against a
changed upstream may need repair first, and that is a decision, not a defect.

| script | the question it answered | where the answer lives |
|---|---|---|
| `census_s1_coverage.py` | Global OPERA radar coverage on an equal-area land grid | `context_docs/campaign/campaign-cost-model.md` §6 |
| `census_s2_coverage.py` | Global Sentinel-2 usable-observation counts on the same grid | `context_docs/inference/minimum-optical-depth.md` |
| `gpu_starvation.py` | Whether a cluster's GPU fleet starves while ingest feeds it, and which start policy prevents it; also the campaign's inference cost line and its reconciliation against the outturn. Run as `uv run python -m scripts.scoping.gpu_starvation` from the repository root: self-checks, then both reports | `context_docs/campaign/campaign-cost-model.md` §6c and §12, `campaign-plan.md` |
| `cluster_work_spread.py` | How evenly N Ray clusters divide the work, from the real mask — the campaign ends when the LAST cluster does | `context_docs/campaign/campaign-plan.md` §10, cost model §5b |
| `campaign_cost_actuals.py` | What a finished campaign cost: measured usage from Cost Explorer priced at list rates from the Pricing API. Not a bill — see its docstring for why this account cannot produce one | `context_docs/campaign/campaign-cost-model.md` §12 |
| `campaign_delivery_census.py` | What a finished campaign delivered: cells and tile-years published against the roster, reconciled, separating tiles carrying embeddings from tiles written as fill, with the per-day delivery curve | `context_docs/campaign/campaign-cost-model.md` §12 |
| `census_published_token_depth.py` | How deep the delivered embeddings actually are: per-pixel observation counts sampled from the published store, by year and by latitude band — the only depth measurement in this programme that is independent of the cost model. Public store, no credentials | `context_docs/campaign/campaign-cost-model.md` §12b |
| `scale_tests/` | Whether Icechunk holds up at campaign scale: read, write, prealloc, group count, contention, GC, ramp, sharding | [ADR 008](../context_docs/decisions/008-global-store-architecture.md), `context_docs/storage/icechunk-api-ledger.md`, and its own `README.md` |

`cluster_work_spread.py` is the exception worth knowing: it is the **only** thing that
re-derives the cluster-balance figure the campaign plan depends on, so it is closer to
supported than the rest of this tier.

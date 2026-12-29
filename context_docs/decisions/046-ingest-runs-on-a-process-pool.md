# 046 — Ingest runs on a process pool in one container

**Status:** Proposed 2026-12-23. Built on `feat/ingest-process-pool`; it reaches production only if the
validation runs below pass. Supersedes the run-on-a-Dask-worker half of
[ADR 029](029-one-flow-per-ingest.md). One flow per ingest stands.

## Context

Each ingest leg (S2, S1 ascending, S1 descending) ran on a Dask fleet of its own on Fargate. In the v2
campaign:

- the workers averaged 54% CPU and 15% memory, and cost about $61,000 with their schedulers;
- they sent 58 PB while writing about 11 PB of mosaics. Most of the rest is probably Dask moving blocks
  between workers. That is by elimination; it was not observed directly;
- the scheduler, one process on one CPU, was the ceiling that most of the ingest's settings existed to
  stay under.

`dask-cloudprovider`, which started the fleets, had one commit in 2026.

The work does not need a scheduler. A 4096 px block of one date depends on no other block. It is read,
fused, masked and stored on its own, and the only thing the blocks share is the commit at the end.

## Decision

**A leg is one flow that runs its own worker processes, all in one container.**

- **One process takes one block from source read to stored object** (`ingest/block_load.py`,
  `storage.zarr_store.write_days_blocks`). No pixel crosses between processes.
- **The flow's process is the driver.** It queries the catalogue, plans each date once, decides which
  dates to keep, and makes every commit.
- **`ingest/block_pool.py` is the pool**: spawned processes started once per leg, with bounded work in
  flight, failures that keep their cause, and an end to every wait.
- **Legs are meant to share large machines.** The provider and the machine's size are the deployment's
  business. This package only takes a process count.

Unchanged: pixels, stored bytes, attributes and granule lists; one commit per batch with dates in order;
the duplicate-copy ladder; which failures cost a date and which fail the leg.

## Evidence

Phase 0 ran S2 on one `c9g.48xlarge` against a same-day Fargate run
([measurements §17](../ingest/campaign-ingest-measurements.md)): 46% of Fargate's cost a date on a dense
zone and 42% on Iowa, no pixel different, 61% of the machine's memory. It did not cover radar, long runs, or
several legs on one machine.

While the drivers were switched, both arms ran whole ingests over the same small inputs and left the same
stores (§17.1).

**What still decides it** is a branch deployment against `main`'s: cost at most 60% of Fargate's, no zone-year
finishing later, a year-long run, three legs on one machine, and a killed container and a killed worker
both resuming to an identical store.

## Consequences

- **The process count has to be stated.** A container sees every core of the machine it shares, so nothing
  here reads the core count. About 1.5 processes a vCPU was fastest; two were no faster.
- **What a fleet spread thin is now concentrated.** One machine's processes share one credential endpoint
  and one DNS limit, and both refused a box that asked naively. One process resolves the role for all of
  them (`shared_role_credentials`), keeps every source token (`BlockPool.lending`), and retried reads look
  their host up again.
- **A zone-year is one container.** `ingest_zone_year` runs its optical and radar legs as child processes, so they
  always share a machine and there is one job to place or recover. Losing the container stops all three, and each
  resumes from its last commit. A leg waiting to retry keeps the machine up. Packing legs of different zone-years
  onto machines was estimated to cost no less.
- **A killed flow leaves nothing to sweep.** Its workers exit when it dies, so there is no teardown hook.
- **Planning uses five private odc-stac functions.** The version bounds cover them; the block parity tests
  say whether an upgrade moved them.
- **`dask` remains a dependency**, required by odc-stac and used by the lazy `load_stac_items`. Importing
  its scheduler is a lint error.

## Rejected alternatives

- **Keep Dask and tune it.** The settings that mattered were already tuned (measurements §3). What was left
  was the transfer between workers and the scheduler's ceiling, and both come with the design.
- **Dask on one large machine.** It would have kept the drivers as they were. On a 192-vCPU box it hung
  twice with a task pending and every worker idle, and the cause was not found.
- **An engine switch**, keeping both paths. Two write paths and two failure paths would have to stay
  equivalent for as long as the switch existed. Rolling back is moving yield-embeddings' version pin, which
  can only be done between campaigns either way, because the ingest code identity moves.
- **A filtered odc load per block**, in place of planning the date once. odc takes dtype and nodata from the
  first item it is given, and clips and resamples against the grid it is given, so a block's own load can
  differ from the same block of the whole date's.

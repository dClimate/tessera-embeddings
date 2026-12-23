<p align="center">
  <img src="docs/images/mississippi-meanders-tessera-2025.webp" width="100%"
       alt="TESSERA embeddings of the lower Mississippi meander belt near Greenville, rendered in false colour: the river and its oxbow lakes in deep blue, cropland and batture forest in pale green, built ground in terracotta.">
</p>

<p align="center">
  <em>TESSERA 2025 embeddings of the lower Mississippi meander belt &mdash; 128 numbers per
  10&nbsp;m pixel, reduced to three by principal component analysis and shown as colour.</em>
</p>

# TESSERA Inference

[![Lint](https://github.com/dClimate/tessera-embeddings/actions/workflows/lint.yml/badge.svg)](https://github.com/dClimate/tessera-embeddings/actions/workflows/lint.yml)
[![Unit tests](https://github.com/dClimate/tessera-embeddings/actions/workflows/unit.yml/badge.svg)](https://github.com/dClimate/tessera-embeddings/actions/workflows/unit.yml)
[![Architecture](https://github.com/dClimate/tessera-embeddings/actions/workflows/architecture.yml/badge.svg)](https://github.com/dClimate/tessera-embeddings/actions/workflows/architecture.yml)

Generate per-pixel (10m^2) TESSERA satellite embeddings at any scale. Ports the HPC-based
[Tessera](https://github.com/ucam-eo/tessera) embedding pipeline to a
cloud-native, distributed architecture that runs on any major cloud —
or on a laptop (slowly).

**TESSERA v1.1 is the default model, and the published global store is v1.1.** The
distilled **v2 Large student** is selected with `model_version="v2-large"`: per run on the
single-area paths, and once per global store, when it is seeded, because every zone fill follows
the model its store was seeded for. What differs between the two is in the
[inference README](src/tessera_embeddings/inference/README.md#model-architecture-constraint).

## Contents

- [Quickstart — data access](#quickstart--data-access)
- [What this is](#what-this-is)
- [One area, or the whole world](docs/single-vs-global.md)
- [What this isn't](#what-this-isnt)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Running at scale](#running-at-scale)
- [Architecture](#architecture)
- [The global embeddings store](#the-global-embeddings-store)
- [Repo structure](#repo-structure)
- [Documentation](#documentation)
- [Using this for your own project](#using-this-for-your-own-project)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

---
## Quickstart — data access

The finished global store is public: a 128-dimensional embedding per 10 m land pixel, one
value per year from 2017 to 2025. Coverage is near-complete rather than total — 14 of 1,080
zone-years never landed, and a pixel below the quality bar is left empty — so check the year
against the group's `years_complete` and treat a non-finite `scales` as absent data rather
than a read failure. **No AWS account is needed** — the bucket allows anonymous reads. You do
need the `icechunk` library, since xarray and Zarr alone cannot resolve an Icechunk snapshot,
and `numcodecs[pcodec]`, which is what decodes `scales`.

Embeddings are quantised: each pixel-year holds 128 int8 values plus one float32 `scales`
value, and multiplying the two dequantises them, to within about half a scale step.

```python
import icechunk, xarray as xr

storage = icechunk.s3_storage(
    bucket="tessera-embeddings", prefix="v1.1/dclimate.icechunk",
    region="us-west-2", anonymous=True,
)
repo = icechunk.Repository.open(storage)
session = repo.readonly_session(branch="main")
ds = xr.open_zarr(session.store, group="33N", consolidated=False,
                  decode_coords="all", chunks=None)
```

```python
window = ds.isel(time=8, northing=slice(661604, 661620), easting=slice(49252, 49268))
embeddings = window.embeddings * window.scales      # int8 x float32 -> float32
```

The band dimension broadcasts, so that needs no reshaping. A pixel that was never embedded
carries a `NaN` scale and so comes out as `NaN` rather than a misleading zero, which makes
`scales` the array to ask about coverage.

`group=` is a UTM zone, `01N`–`60N` or `01S`–`60S`. Pass no configuration object: the store
carries reader-tuned settings already, and supplying your own replaces them wholesale. Keep
`chunks=None`, which skips building a Dask graph over the array's 8.67 million chunks, and
slice with `.sel` or `.isel` before reading any values.

**Prefer plain Zarr?** A Zarr v3 copy is [hosted on Source Coop][sc], no Icechunk needed —
though it needs `s3fs`, which ships in this project's `aws` extra rather than the base install.
Groups there are `utm01`–`utm60` (each covering both hemispheres), spatial coordinates are
`x`/`y`, and `embeddings` is ordered `(time, band, y, x)` rather than band-last, so anything
indexing by position needs adjusting; the arrays and the `scales` treatment are the same. Use
the `s3://` form below rather than the browser URL — plain HTTPS cannot list a directory, so
xarray returns an empty dataset.

```python
import xarray as xr

ds = xr.open_zarr(
    "s3://tessera/tessera/zarr/v1.1-dclimate", group="utm33",
    storage_options={"anon": True, "endpoint_url": "https://data.source.coop"},
    consolidated=False, chunks=None,
)
```

[The global embeddings store](#the-global-embeddings-store) below covers the layout, the
coverage caveats and what a read costs.

[sc]: https://source.coop/tessera/tessera/zarr/v1.1-dclimate

---
## What this is

A Python library for:

- **Ingesting** Sentinel-1, Sentinel-2, and Landsat data from open
  STAC catalogs into chunked Zarr stores.
- **Cloud-masking and transforming** the data with scientifically
  validated pipelines.
- **Generating 128-dimensional Tessera embeddings** via distributed
  GPU inference with Ray.
- **Assembling** the output into analysis-ready stores
  at configurable resolution.

Output stores are self-describing via GeoZarr conventions: every embedding
store carries the [`proj:`](https://github.com/zarr-conventions/proj) and
[`spatial:`](https://github.com/zarr-conventions/spatial) conventions for
CRS/affine metadata, plus the
[`geoemb:` geoembeddings convention](https://github.com/geo-embeddings/embeddings-zarr-convention)
for encoder-model provenance and quantization. Each registration is exactly the object its
convention's schema requires. Every spatial array also repeats `spatial:dimensions`, as the
spatial spec requires (the transform and CRS stay on the group), and the Y/X coordinate arrays carry
CF `standard_name`, `units` and `axis` attributes whenever they hold real coordinates in a metre CRS.
The model names those axes: `y`/`x` for v2 stores, `northing`/`easting` for v1.1, whose published
store already uses them ([ADR 032](context_docs/decisions/032-v2-stores-name-their-axes-y-and-x.md)).
A v2 store also keeps its arrays in a level group `0` under each zone (`utm33/0`), declared with the
[`multiscales`](https://github.com/zarr-conventions/multiscales) convention so coarser levels can
be added beside it, and stores `embeddings` band-first in 16-band shards of 4-band chunks
([ADR 031](context_docs/decisions/031-the-v2-store-chunks-the-band-axis-at-16.md)). All of it is built in [`storage/conventions.py`](src/tessera_embeddings/storage/conventions.py);
the versions followed and how conformance is checked are in
[`context_docs/storage/conforming-to-the-zarr-conventions.md`](context_docs/storage/conforming-to-the-zarr-conventions.md).

The domain code — the scientific transformations, the inference
engine, the Zarr I/O — is cloud-agnostic and orchestrator-agnostic.
It's plain Python over `xarray`, `dask`, `zarr`, `ray`, and `fsspec`.
Runs on one laptop or a thousand GPUs.

Alongside the library we ship **reference orchestration**: opinionated
Prefect flows and AWS provisioning helpers that demonstrate how we
run this at production scale. They are examples, not requirements.

## Embeddings generation pathway

This repository supports two pathways, referred to in the code base as SINGLE and GLOBAL.

**One region of interest (ROI).** You supply an area of interest — a polygon, a set of Sentinel-2 tiles, or any mask
you can draw — and get embeddings for it over any twelve-month window you choose. This runs on a
cloud cluster or equally on one machine; the [quickstart](docs/quickstart.md) does it on a laptop
in a few minutes.

Our assumption is that the vast majority of users of this repository will follow the single ROI 
path for their custom workflows.

**The whole world.** The same pipeline, run as a campaign over the world's land between
**59.45°S and 83.65°N** (Antarctica is excluded), one UTM zone and one calendar year at a time.
The result is published as **global TESSERA v1.1** at
`s3://tessera-embeddings/v1.1/dclimate.icechunk/`, so in most cases you can read it rather than
compute anything — checking each zone's `years_complete` first, because unfilled cells read back
as fill values rather than as an error. Note that each UTM zone corresponds to one zarr group and
the data within is projected to the corresponding UTM-specific EPSG.

The global campaign is complex, long and expensive: with version 2 of the model it cost about $52,000 for each year of the
globe at AWS list prices (see [`context_docs/campaign/v2-campaign-cost.md`](context_docs/campaign/v2-campaign-cost.md)). When done it creates a more complex Icechunk Zarr with
Zarr Groups that require a very slightly more complex access pattern. We have primarily exposed
it here as a matter of transparency. However, if you wish to run a campaign yourself, the code as written
will do so efficiently with minor modifications to your use case.

Note that the global store's time intervals were fixed at Jan 1 - December 31st calendar years,
but with minimal intervention the inference code will absolutely support custom time intervals,
as it already does robustly for the single ROI use case. This was hard-coded purely as a matter
of convenience.

**The model and the ingest are the same code in both**, and assembly is shared up to the point of
writing. What differs is scale, how you include/exclude oceans and other unwanted areas, the
store's conventions — most importantly that the global store holds calendar years only, while a
single area can use any twelve-month window — and the campaign's different pixel-selection
settings — two of them looser than the library defaults and one stricter — which mean the same
area and year can give different results on the two paths.

**→ [`docs/single-vs-global.md`](docs/single-vs-global.md)** explains in greater detail the differences between
the two pathways, how to supply your own mask (it does not have to be land) and why the global store
insists on calendar years.

## What this isn't

- **Not a universal orchestration framework.** Prefect is the
  recommended and only core-maintained orchestrator. If you use
  Airflow, Dagster, Flyte, or Argo, the domain layer is a drop-in
  library — you'll rewrite the thin flow layer in your orchestrator's
  idiom. Community-maintained adapters for other orchestrators are
  welcome (see Contributing); we review them for fit and correctness
  but don't commit to maintaining them. See
  [`docs/orchestrator-swap.md`](docs/orchestrator-swap.md) for a
  worked example.
- **Not a multi-cloud abstraction.** AWS is the fully maintained
  reference cloud. Other clouds (GCP, Azure, Kubernetes) are
  supported by forking the provider templates —
  [`src/tessera_embeddings/providers/aws/ray.py`](src/tessera_embeddings/providers/aws/ray.py)
  and [`providers/aws/dask.py`](src/tessera_embeddings/providers/aws/dask.py)
  are explicit AWS glue you can use as a reference implementation,
  not an abstraction. See
  [`src/tessera_embeddings/providers/README.md`](src/tessera_embeddings/providers/README.md).
- **Not infrastructure-as-code.** We ship Ray cluster YAML templates
  and Python provisioning helpers, not Terraform or CDK. You bring
  your own IaC to create VPCs, security groups, and IAM.
- **Not a plugin system.** Providers aren't discovered via
  `entry_points`; you import the one you want.
- **Not a framework.** No base classes to inherit, no interfaces to
  implement. Flows are reference compositions; the domain layer is
  functions you call.

## Installation

`tessera_embeddings` is an inference library. The base install is the
ingestion pipeline (Sentinel-2/S1 data preparation, Zarr store management —
no torch, no Ray). Add `[inference]` for the Tessera embedding model and
distributed execution — that is what this library is for. The split is
practical: torch is large and CUDA variants are platform-specific.

```bash
# Typical install — ingestion pipeline + Tessera inference
pip install tessera_embeddings[inference]

# Full production stack — inference + Prefect orchestration + AWS:
pip install tessera_embeddings[inference,prefect,aws]

# GPU, v2 (CUDA 13.0, NVIDIA driver 580+, Python 3.12-3.13) — install torch first so pip keeps
# the CUDA wheel. cu130 is the only measured build (ADR 025); see docs/environment-setup.md.
pip install "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130
pip install "tessera_embeddings[inference]"

# GPU, v1.1 (the default model) INSTEAD: it stays on PyTorch 2.5.1, the stack its published
# store was inferred on (ADR 025), which needs Python 3.12. Run these in place of the two above:
#   pip install "torch==2.5.1+cu121" --index-url https://download.pytorch.org/whl/cu121
#   pip install "tessera_embeddings[inference]"

# 3.12-3.13 is the supported range: it is what CI tests. torch 2.14.1 publishes wheels up to
# Python 3.15, so 3.14 is untested rather than blocked -- see docs/environment-setup.md.
```

For contributors:

```bash
git clone https://github.com/dClimate/tessera-embeddings
cd tessera-embeddings
uv sync --all-extras   # resolves uv.lock; all extras + dev tools
```

`uv.lock` at repo root is the single lock file. See
[`docs/environment-setup.md`](docs/environment-setup.md) for CUDA GPU
installs and platform guidance.

## Quickstart

```bash
git clone https://github.com/dClimate/tessera-embeddings
cd tessera-embeddings
uv sync --all-extras   # resolves uv.lock; all extras + dev tools
source .venv/bin/activate   # REQUIRED — and use plain `python`, never `uv run python`:
                            # uv run spawns a subprocess that kills Ray's GCS on macOS.
                            # docs/quickstart.md has the detail.

# End-to-end pipeline on the bundled Denver, CO quickstart ROI.
# Ingest → cloud mask → CPU inference → assemble. About three and a half minutes on a
# laptop, most of it ingest; CPU inference of the single chunk takes about a minute.
python -m tessera_embeddings.orchestration.runners.plain examples/quickstart/config.yaml

# Ingest only — shorter, because it stops before inference. For contributors
# iterating on ingest changes without waiting for CPU torch.
python -m tessera_embeddings.orchestration.runners.plain \
    examples/quickstart/config.yaml --skip-inference
```

The default mode runs the full chain, and that is the primary demo: inference and
assembly are coupled, so ingest-only is a convenience rather than a full-stack run.
Production inference always runs on GPU. See
[`docs/quickstart.md`](docs/quickstart.md) for prerequisites
(Earthdata Login credentials for OPERA; the model checkpoint is
pulled from HuggingFace automatically).

**The quickstart is also this project's decoupling test — but only when it actually runs on a
CPU.** The bundled `examples/quickstart/config.yaml` sets `device: auto`, which probes
`torch.cuda.is_available()` at run time, so on a machine with a working CUDA setup the
quickstart runs on the GPU and proves nothing about CPU decoupling. **To run it as the
architectural check, set `device: cpu` in the config**, or run it on a machine without CUDA.
`auto` is the right default for the quickstart's actual job — one config that works on a
laptop and a dev box alike — so the flag is deliberate and it is the claim that needs the
qualification.

The runner behind it,
[`src/tessera_embeddings/orchestration/runners/plain.py`](src/tessera_embeddings/orchestration/runners/plain.py),
is an orchestrator-free sequencer: it calls the same domain functions as the Prefect
flows, without Prefect, through Ray's local mode. With torch pinned to CPU, three things
follow, and together they are why this is the bar we hold ourselves to:

- If CPU torch works without modification, no GPU-specific coupling has leaked into the
  domain layer. That is the strongest architectural separation check available without
  deploying to several cloud targets.
- Assembly has nothing to assemble without embeddings, so the ingest-only path cannot
  stand in for it.
- `plain.py` is the worked reference for anyone porting to Airflow, Dagster or Flyte:
  everything it does is the non-Prefect wiring they would have to reproduce.

**Neither variant runs in CI.** `plain.py --skip-inference` is the fast check to run by hand,
and the end-to-end run on the quickstart region of interest is verified by hand too
([ADR 023](context_docs/decisions/023-the-single-path-end-to-end-is-the-quickstart-run.md)).
Pull-request checks also apply the architecture contracts described under
[Architecture](#architecture), which catch Prefect leaks at the import level without
running the pipeline.

## Running at scale

Two supported paths:

1. **Prefect + AWS (reference):** Flows in
   [`src/tessera_embeddings/orchestration/prefect/flows/`](src/tessera_embeddings/orchestration/prefect/flows/)
   run against `providers/aws/ray.py` + `providers/aws/dask.py`. See
   [`docs/providers/aws.md`](docs/providers/aws.md) for AWS
   provisioning.
2. **Your orchestrator + your cloud:** Reuse the domain layer; port
   the flow layer to your orchestrator; fork the provider templates
   for your cloud. See
   [`docs/orchestrator-swap.md`](docs/orchestrator-swap.md) and
   [`docs/providers/adding-your-own.md`](docs/providers/adding-your-own.md).

Ingest cost scales with the area you actually keep, not your ROI's
bounding extent: mosaic loads and writes are restricted to the
chunk-aligned windows that intersect the ROI mask (measured
campaign-wide: ~4.3× less compute; a sparse island zone drops from
3,706 chunks per band-date to 4). This is unconditional and has no
flag — it serves a single sparse ROI and a global campaign zone alike.
See [the ingest performance notes](docs/ingest/performance.md#cropping-to-live-windows-unconditional).

### Profiling a run

Both compute stages ship a profiling harness — `te-watch-scheduler` and friends
for the Dask ingest scheduler, `te-observe-cluster` for the Ray GPU fleet. They
install as console scripts with the AWS extra:

```
pip install "tessera_embeddings[aws]"   # or: uv sync --extra aws
```

They are **AWS-specific** (CloudWatch, ECS, EC2, SSM) but are written to be a
template for other clouds, and PRs generalizing them are welcome. See
[`src/tessera_embeddings/profiling/README.md`](src/tessera_embeddings/profiling/README.md).

## Architecture

Three strict layers:

```
┌─────────────────────────────────────────────────────────────┐
│ Layer 3: Prefect flows                                      │
│   orchestration/prefect/flows/                              │
│   Reference orchestration. Swap this directory for yours.   │
└────────────────────────────┬────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────┐
│ Layer 2: Thin @task wrappers                                │
│   orchestration/prefect/tasks/                              │
│   Prefect-specific retry, caching, logger bridge.           │
└────────────────────────────┬────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────┐
│ Layer 1: Domain (ingest/, inference/, storage/, config/)    │
│   Plain Python. No Prefect. No AWS-specific code.           │
│   Uses Ray for GPU parallelism, Dask for CPU scale-out.     │
└─────────────────────────────────────────────────────────────┘

Prefect is 100% quarantined under orchestration/prefect/.
orchestration/runners/ is the Prefect-free peer.

Per-cloud provisioning lives separately:
┌─────────────────────────────────────────────────────────────┐
│ Providers (providers/aws/, providers/local/, …)             │
│   providers/aws/ contains ray.py and dask.py.               │
│   AWS is fully maintained; local is for demo/tests.         │
└─────────────────────────────────────────────────────────────┘
```

Six hard rules:

1. No `import prefect` outside the flow layer.
2. Stdlib `logging` in the domain layer, not `get_run_logger()`.
3. Config is plain config objects, not Prefect Blocks (a Block's
   values load into them at flow entry).
4. Storage is fsspec, not orchestrator-specific filesystem
   abstractions.
5. Secrets enter at flow entry and travel as plain values.
6. Dask/Ray clients are passed in, never summoned below the flow
   layer.

If those rules hold, you can rewrite the flow layer for any
orchestrator without touching the domain.

### What CI enforces

Rules 3–5 are held by review; the rest, and the layering itself, are checked on every pull
request ([ADR 039](context_docs/decisions/039-architecture-rules-run-on-import-linter-and-ruff.md)):

| Check | Tool | Where |
|---|---|---|
| The layers above import only downward: `profiling` > `orchestration` > `providers` > `ingest`, `inference`, `storage` > `config` > `errors`, `utils` | [import-linter](https://import-linter.readthedocs.io/) | [`.importlinter`](.importlinter) |
| No Prefect outside `orchestration/prefect/` (covers rule 2: `get_run_logger` comes from Prefect) | import-linter | `.importlinter` |
| No boto3 or botocore outside `providers/aws/` (boto3 also in `profiling/`) | import-linter | `.importlinter` |
| No Dask `get_client()` below the flow layer (rule 6) | ruff `TID251` banned API | [`ruff.toml`](ruff.toml) |
| The solar-day offset is applied only in `ingest/solar_days.py` | ruff `TID251` | `ruff.toml` |

Run them with `uv run lint-imports` and `uv run ruff check src/`; both scan the package, not
`scripts/` ([ADR 014](context_docs/decisions/014-architecture-rules-scan-the-package.md)). A
downstream repo adopts the contract by copying `.importlinter` and the `banned-api` table.
A ratchet also checks every pull request against the commit it merges into: code it writes may
not be a copy of existing code (jscpd: exact copies, copies with a few lines changed, functions of
the same shape); no function may cross or grow past McCabe complexity 15; and a new function may take
at most 5 arguments (Prefect flows exempt) and have at most 3 return statements
([ADR 040](context_docs/decisions/040-new-code-is-gated-on-duplication-and-complexity.md)).

## The global embeddings store

Alongside per-area stores, the library ships the storage layout and the write path for a
**global 10 m store**: one Icechunk repository holding one Zarr group per UTM zone, each
pre-allocated with a 2017–2025 annual time axis and filled one (zone, year) at a time. From v2 on
the groups are the 60 columns `utm01`–`utm60`, the geoembeddings `utm_zones` layout that the Source
Coop copy uses; v1.1 stores have 120, named by hemisphere (`01N`–`60N`, `01S`–`60S`). See
[ADR 037](context_docs/decisions/037-v2-stores-use-the-utm-zones-layout.md). The published result is **global
TESSERA v1.1** at `s3://tessera-embeddings/v1.1/dclimate.icechunk/`, and it is readable
without an AWS account.

It currently holds **about 1.6 PB** of embeddings (1.42 PiB, the same figure in binary
units), and it grows whenever a year is added.
`Repository.chunk_storage_stats().native_bytes` reports the exact chunk payload, excluding
manifests and snapshots.

**What "global" means here: land between 59.45°S and 83.65°N**, the extent of the coverage
registry the campaign is built from. **Antarctica is excluded by decision**, not omitted by
accident — the registry offers no Antarctic land cell, and the UTM grid could not place one
if it did (UTM's usable range stops at 80°S). See
[ADR-017](context_docs/decisions/017-no-antarctic-coverage.md).

```
one Icechunk repo (BucketPaths.global_store())
├── utm01/  embeddings (time, y, x, band)  int8      (v1.1: 01N … 60S; northing, easting)
│           (1, 256, 256, 128) inner chunks in (1, 2048, 2048, 128) shards
│           scales / obs counts sharded on the same 2048² spatial grid
├── utm02/  … one group per UTM zone, seeded metadata-only up front …
⋮
└── utm60/  attrs: crs, zone_scheme, years_complete, halves_complete, runs, conventions
```

`run_global_campaign` drives the fill year-serial with bounded zone parallelism and
triggers its own ingestion (ADR-011). It fills each `utm` column as two halves, `utm01n` …
`utm60s`, split on the equator's shard boundary (ADR 038); `orchestration/runners/zone_fill.py` is the
end-to-end (zone, year) callable, and `storage/campaign.py` holds the per-cell tags,
snapshot expiry and the zone×year progress reader. The
[Prefect flow README](src/tessera_embeddings/orchestration/prefect/README.md) documents
the dispatch chain, the cancellation sweep and the per-branch deployment routing.

**→ [`docs/single-vs-global.md`](docs/single-vs-global.md#the-published-global-dataset)**
is the reader's and writer's guide to this store: how to open a zone group, what its time
axis promises, what the per-pixel observation counts record, how shards and manifests are
laid out, why the chunk sizes are what they are — get that wrong and a scheduler drowns in
tasks or a worker runs out of memory — and, before you trust any of it, how to check that
the cell you want was actually filled. The architecture is settled in
[ADR-008](context_docs/decisions/008-global-store-architecture.md); the operational plan
for running a campaign is
[`context_docs/campaign/campaign-plan.md`](context_docs/campaign/campaign-plan.md).

## Repo structure

```
src/tessera_embeddings/
  config/                config objects, MIXED by design: plain dataclasses for
                         inference, assembly, store layout and time windows;
                         pydantic for ingest settings and bucket paths
  ingest/                STAC search and ingestion (Sentinel-2, Sentinel-1/OPERA),
                         ROI rasterization, the campaign land mask, auth
  inference/             GPU inference: Ray actors, work-stealing scheduler,
                         per-tile loading, quantization, staging and assembly
  storage/               Zarr and Icechunk stores, manifests, zone grids,
                         empty-store seeding, shard writer, campaign tags
  orchestration/
    prefect/             Prefect — 100% quarantined here
      flows/             @flow-decorated orchestration (Layer 3)
      tasks/             thin @task wrappers (Layer 2)
    runners/             non-Prefect entry points: plain.py (one area),
                         zone_fill.py (one campaign cell),
                         sequential_fill.py (many cells, one Ray session),
                         ordered_pool.py (live-width, in-order thread pool)
  providers/             concrete cloud-provisioning glue
    aws/                 ray.py, dask.py, credentials.py, fleet_mix.py,
                         cluster.yaml.template, gotchas.md
    local/               ray.py, dask.py — demo and tests
  profiling/             AWS-specific harnesses for watching a live run

docs/                    how to run, configure and port it  (docs/README.md)
context_docs/            why it is shaped this way, and what was measured
examples/quickstart/     the bundled Denver, CO area of interest and its config
scripts/                 scoping and analysis scripts, not part of the library
tests/                   unit, architecture, integration, parity and GPU tiers
.agents/skills/          step-by-step procedures for AI agents (Agent Skills format;
                         .claude/skills links here)
```

## Documentation

- [`docs/README.md`](docs/README.md) — what is in `docs/` and how it
  differs from `context_docs/`. Start here if you are not sure which
  you want.
- [`docs/single-vs-global.md`](docs/single-vs-global.md) — running for
  one area versus the global campaign: what is shared, what differs,
  how to supply your own mask, why the global store takes calendar
  years only, and how to read the published store — its layout, its
  chunk sizes, and how to check a cell was filled.
- [`docs/quickstart.md`](docs/quickstart.md) — laptop demo
  end-to-end, including GPU inference.
- [`docs/environment-setup.md`](docs/environment-setup.md) — lock
  files, CUDA variants, uv setup.
- [`docs/configuration.md`](docs/configuration.md) — the config
  tree.
- [`docs/prefect-setup.md`](docs/prefect-setup.md) — standing up your
  own Prefect server: work pool shape, Blocks used, deployment
  examples, common gotchas. We don't ship IaC for the server itself;
  this doc tells you what to build.
- [`docs/providers/aws.md`](docs/providers/aws.md) — running on AWS
  with Prefect.
- [`docs/providers/adding-your-own.md`](docs/providers/adding-your-own.md) —
  porting to GCP, Azure, k8s.
- [`docs/orchestrator-swap.md`](docs/orchestrator-swap.md) — running
  without Prefect.
- [`docs/public-api.md`](docs/public-api.md) — the documented public
  API surface covered by semver.
- [`src/tessera_embeddings/providers/aws/gotchas.md`](src/tessera_embeddings/providers/aws/gotchas.md) —
  operational knowledge for Ray clusters (head sizing, autoscaler,
  spot, AMI bake, teardown safety nets).
- [`context_docs/`](context_docs/) — design decisions, framing,
  rationale.

## Using this for your own project

The domain layer is a library, not a framework: there is nothing to inherit and nothing
to register. You import the functions you want and call them. Four things shape what you can
build on it.

**Depend only on the documented public API.** This library follows semver for the surface
listed in [`docs/public-api.md`](docs/public-api.md). Anything outside it —
underscore-prefixed names, and everything under
`tessera_embeddings.orchestration.prefect.*` — is implementation detail and may change
between minor releases.

**Keep your own orchestration and cloud glue separate.** The Prefect flows and the AWS
provider are reference implementations you are meant to replace, not extend.
[`docs/orchestrator-swap.md`](docs/orchestrator-swap.md) walks through running without
Prefect, and [`docs/providers/adding-your-own.md`](docs/providers/adding-your-own.md)
through targeting another cloud.

**Apply the same layering rules to your own code.** Copy `.importlinter` and the
`banned-api` table from `ruff.toml`, rename the root package, and write any deviation you
intend into the copy — see [What CI enforces](#what-ci-enforces).

**Consider a smoke test against your own project**, so a breaking change here is caught at
the point of change rather than after a release. Check the dependent project out beside this
one, install it against *this checkout* rather than the release its lock file pins — order
matters, since installing the lock afterwards puts the pinned version back — and run its fast
suite. Two things to hold to. Keep it **informational rather than blocking**: a project nobody
outside your team can see should not be able to veto a release here. And note that such a job
runs a pull request's code beside another repository's source, so only enable it where every
pull-request author may already read that project.

## Contributing

We accept:

- Bug fixes and improvements to the domain layer.
- Documentation and examples.
- Additional reference provider implementations (new clouds, new
  substrates). Ship them as concrete code under
  `providers/<your-target>/`, not as abstractions. See
  [`docs/providers/adding-your-own.md`](docs/providers/adding-your-own.md).
- **Community-maintained orchestrator adapters** (Airflow, Dagster,
  Flyte, Argo, …). These are welcome but are not core-maintained.
  Requirements for acceptance:
    1. **Explicit maintenance commitment** from the contributor,
       named in the adapter's own README. If the named maintainer
       goes silent and the adapter falls into disrepair, it will be
       moved to an `archived/` directory with a deprecation notice —
       not deleted, but clearly labeled as unmaintained.
    2. **Parity test against `runners/plain.py`** on the bundled
       quickstart ROI, in CI. Your adapter's flow must produce
       identical output to the plain runner for the same inputs. See
       [`tests/parity/adapter_template/`](tests/parity/adapter_template/)
       for the starter template.
    3. **Parity doc** — a short markdown file listing which features
       map cleanly from our Prefect reference, which have idiomatic
       equivalents in the new stack, and which have no analog.
    4. **Clear labeling** — the adapter's README and module docstring
       both state "community-maintained, not core-supported."
  Core maintainers will review for correctness and fit, but won't
  debug adapter-specific issues or unblock adapter-only breakages.

We don't accept:

- Abstract `Runner` / `Orchestrator` / `Provider` interfaces. The
  architecture deliberately avoids them. See
  [`context_docs/decisions/`](context_docs/decisions/) for the
  reasoning.

## License

This matches the original [TESSERA](https://github.com/ucam-eo/tessera#license)
project. The software is MIT-licensed; see [`LICENSE`](LICENSE). The embeddings it
publishes are released under
[CC0](https://creativecommons.org/publicdomain/zero/1.0/): free for commercial and
non-commercial use. Attribution is not legally required, but it is requested.

## Acknowledgments

Ports the [Tessera](https://github.com/ucam-eo/tessera) pipeline to a
cloud-native architecture. Built at
[Cyclops](https://cyclops-mrv.com).

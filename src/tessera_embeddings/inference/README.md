<p align="center">
  <img src="../../../docs/images/red-river-tessera-2025.webp" width="100%"
       alt="TESSERA embeddings of the Red River of the North in false colour: the river meandering tightly through a grid of section-line fields, each field a different colour.">
</p>

<p align="center">
  <em>The Red River of the North, 28&nbsp;km of it, as 2025 TESSERA embeddings. Each field
  reads as its own colour because each one behaved differently across the year.</em>
</p>

# Tessera Inference Pipeline

Distributed GPU inference that turns mosaicked Sentinel-2 reflectance and Sentinel-1 radar
into **128-dimensional embeddings, one per pixel** — at 10 m for the global store and by
default, though a single-area run sets its own `resolution` and gets one embedding per pixel
at whatever it chose.

Two encoders are selectable through `InferenceConfig.model_version`: Tessera v1.1, the
default, and the distilled v2 Large student (`"v2-large"`). They share every stage below
except the model itself, its band statistics and the rule that fills each observation
sequence; what differs, and why, is in [Model architecture constraint](#model-architecture-constraint).
Both single-area entry points below take `model_version`. The global campaign's zone fill
does not choose: it runs the model its store was seeded for ([One record per
model](models/README.md#one-record-per-model)).

Two entry points run the same domain code:

- [`orchestration/prefect/flows/tessera_embeddings.py`](../orchestration/prefect/flows/tessera_embeddings.py)
  is the production path. It starts a Ray cluster on EC2 GPU instances, runs inference in
  parallel across the area, and assembles the result into an Icechunk/Zarr store.
- [`orchestration/runners/plain.py`](../orchestration/runners/plain.py) is the
  orchestrator-free equivalent, calling the same functions for laptop and manual runs. It
  resolves `num_gpus` from the config's `device`, which defaults to `auto` — 0 on a CPU-only
  machine, 1 where CUDA is present — so it is not a CPU-only path by construction.

This file is the reference for what the code does. What was measured, and what was tried
and abandoned, is in
[`context_docs/inference/inference-on-gpus.md`](../../../context_docs/inference/inference-on-gpus.md).

---

## What all of this is for

**Every design choice below exists to keep the GPU busy — fully busy, as much and as often
as possible.**

A GPU-equipped machine costs many times what a CPU one does, and the model itself is quick.
On a naive pipeline the card sits idle roughly **half the time** — not waiting on
computation, but waiting for imagery to arrive from S3, for the next batch of pixels to be
prepared, and for finished results to be written back. Most of what follows removes a reason
for the card to wait rather than making the model faster.

**Not all of it, though.** The forward pass itself was also changed: each step of v1.1's
recurrent pooling head runs as one compiled kernel, positional encoding is kept from dragging
the whole graph into FP32, and the training-only heads never reach the model at
all. Those are changes to what runs on the card, and they are what gave the scheduling work a
fast forward pass to schedule around. They have their own section in the performance document.

Two consequences run through the rest of the design. Work is shaped so that reading, preparing
and writing happen *while* the GPU computes rather than in front of it. And the pipeline
deliberately leaves host memory unused, because the cost of running out of it — a killed
worker, and its tile redone — is far higher than the cost of a read that was not
overlapped.

[**docs/inference-performance.md**](../../../docs/inference-performance.md) maps every source of
that idle time onto the thing that closes it, with relative impact, and carries
[the model changes](../../../docs/inference-performance.md#the-model-itself-was-also-changed).
If you read one thing, read that; the phase-by-phase description below is the reference for what
each stage actually does.

## Words used here

The pipeline has its own vocabulary. These are the terms the rest of this file uses
without further explanation.

| term | what it means |
|---|---|
| **mosaic** | The input. Per-date Sentinel-2 reflectance and Sentinel-1 radar, already fetched and written to Zarr stores by the ingest stage. Inference never queries a satellite catalogue. |
| **tile** (`chunk` in the code) | The unit of work: a 2048 × 2048-pixel square of ground, one year deep. One tile becomes one shard **per output array** — the global layout has eight (`embeddings`, `scales`, three observation counts, three month masks), each written independently — so a tile is up to eight objects, not one; an array that is entirely fill, such as the radar counts on an optical-only tile, is elided. Count objects per array when sizing anything. |
| **actor** | A Ray worker process that reserves `config.num_gpus` of a card and processes whole tiles, one after another, holding the model in VRAM. **One whole GPU is the production default, not a rule**: `num_gpus` is a float, so a fractional value packs several actors onto one card (and shrinks each one's batch — see §7), and the laptop path sets it to `0` and runs on CPU. |
| **strip** | A horizontal slice of a tile — its full easting (east–west) width, and a range of its northing (north–south) rows. A tile too large to hold in memory is loaded one strip at a time. |
| **SCL** | Sentinel-2's Scene Classification Layer: the per-pixel mask saying which pixels on which dates are usable, and which are cloud, shadow, snow or no data. Most decisions in this pipeline start from it. |
| **optical depth** | How many usable optical observations a pixel has in its year. It varies by an order of magnitude with geography, and it drives both cost and quality. |
| **bucket** | A group of pixels sharing the same `(s2_bin, s1_bin)` target pair. Grouping them lets the model run over one rectangular tensor with no padding and no masking, which is much faster than variable-length input. The optical and radar counts are binned *independently*, each UP to the smallest checkpoint that is greater than or equal to it (`num_obs_checkpoints`) — so pixels in one bucket share a target shape, not an observation count. |
| **prefetch** | Starting a read before the thing that needs it asks for it. While the GPU works on the data it has, a background thread fetches what it will want next — so the read happens *during* compute instead of in front of it. |
| **staging** | Each finished tile is written to a scratch prefix on S3 first, and copied into the real store afterwards. Actors never write to the output store directly. |
| **shard** | One object in the output store: a 2048-pixel square holding an 8 × 8 grid of independently compressed 256-pixel **inner chunks**, plus an index of where each one sits inside it. A reader fetches the index, then only the inner chunks it needs. Size depends on the array — 537 MB for `embeddings`, 8 to 50 MB for the rest — so quote the array whenever you quote a shard size. |

## Contents

- [Architecture at a glance](#architecture-at-a-glance)
- [Inference: how a tile becomes embeddings](#inference-how-a-tile-becomes-embeddings)
- [Assembly: how staged tiles become a store](#assembly-how-staged-tiles-become-a-store)
- [Performance](../../../docs/inference-performance.md)
- [Fault tolerance](#fault-tolerance)
- [Key configuration (`config.py`)](#key-configuration-configpy)
- [Model architecture constraint](#model-architecture-constraint)
- [Provenance](#provenance)
- [Accessing the Ray dashboard](#accessing-the-ray-dashboard)

---

## Architecture at a glance

```
Input mosaic stores (Icechunk/Zarr on S3):
  reflectance.zarr / sar_ascending.zarr / sar_descending.zarr
            │
            ▼
  enumerate_chunks_from_dataset()     ← 2048 px tiles (== one output shard)
            │
            ▼
  filter_chunks_by_roi_mask()         ← drop tiles outside the area of interest
            │
            ▼
  ┌─────────────────────────────────────────────┐
  │  Ray cluster  (EC2, g6e.xlarge × N)         │
  │  ┌─────────────────────────────────────┐    │
  │  │ InferenceActor (1 GPU each)         │    │
  │  │  per strip, to bound memory:         │    │
  │  │   1. load_chunk(y_sub=…)             │    │
  │  │   2. choose pixels, group in buckets │    │
  │  │   3. build each pixel's sequence     │    │
  │  │   4. model forward  (BF16, B=7168)   │    │
  │  │  5. writer.write_chunk() → staging   │    │
  │  └─────────────────────────────────────┘    │
  │  Work-stealing: actors pull from a queue    │
  └─────────────────────────────────────────────┘
            │
            ▼
  Staged tiles (S3 staging prefix, per run_id) — live tiles only
            │
            ▼
  ┌─────────────────────────────────────────────┐
  │  Worker processes (on the flow runner)      │
  │  writer.assemble(): fork/merge raw-zarr     │
  │  writes into disjoint northing bands,       │
  │  one data commit (no Dask, no task graph;   │
  │  unstaged footprints stay at fill 0/NaN)    │
  └─────────────────────────────────────────────┘
            │
            ▼
  Output:  {roi_name}.zarr  (Icechunk; time axis extends on re-run)
           embeddings    (time, y, x, 128)
           obs counts    (time, y, x)  — s2 / s1_asc / s1_desc
           (a v1.1 store names y and x northing and easting; ADR 032)

  Global-campaign variant: writer.assemble_global() writes the same staged
  tiles as whole 2048-px shards into a pre-seeded UTM zone group of the
  global store (1 tile == 1 shard), driven by the zone-fill runner
  (orchestration/runners/zone_fill.py). See ADR-008.
```

---

## Inference: how a tile becomes embeddings

### 1. Deciding which tiles to run

The input mosaic is divided into a grid of square `ChunkSpec` tiles, **2048 px on both
paths** (`INFERENCE_CHUNK_SIZE`, equal to `SHARD_PX`); edge tiles may be smaller. That
size balances peak memory during inference against scheduling overhead, and makes one tile
exactly one output shard (ADR-008 D3), so assembly writes whole objects instead of
read-modify-writing a partial one at every tile boundary. The whole chain of sizes divides
evenly, so no stage rechunks another stage's output —
[`docs/single-vs-global.md`](../../../docs/single-vs-global.md#why-chunk-size-dominates-everything)
has the grid and why it matters.

`filter_chunks_by_roi_mask` then drops every tile whose footprint does not intersect the
area of interest. Only the survivors — the **live tiles** — are dispatched, and the cluster
is sized from that count.

This matters more than it sounds. An area that fills little of its own bounding box — a
polygon inscribed in a large rectangle — can leave most tiles empty, and an actor takes
tens of seconds just to open the store, read the SCL mask and discover that a tile has
nothing in it. On a GPU-priced machine that is pure waste, so the emptiness is established
once, cheaply, before any machine is asked for.

A tile that was never dispatched has nothing staged on S3. On a fresh store or an append,
assembly re-runs the same filter and simply never writes that footprint, so it reads back as
the store's fill value — `0` for the `int8` embeddings and `uint16` counts, `NaN` for the
`float32` scales. There are no placeholder files and no placeholder chunks.

**Overwriting an existing timestep is different, and the difference is a stale-data
guarantee.** When `overwrite` is set, assembly builds `clear_chunks` from every tile that is
*not* live this run and explicitly assigns fill across it. So if a region of interest shrinks
or moves, the previous run's embeddings cannot survive underneath the new one. Not writing
would leave them readable; clearing is what makes a re-run's output mean what it says.

### 2. Starting the GPU cluster

`ray_cluster()` resolves the cluster YAML at runtime from SSM parameters (security group,
subnets, instance profile, AMI, SSH key) through `_resolve_ray_config`, writes the resolved file
to a tempfile, and hands it to `_start_ray_cluster`, which runs `ray up`. The flow connects over
Ray Client (`ray://head-ip:10001`), and the cluster lives inside a context manager that encloses
**inference only** — `run_inference_task` is inside the `with`, and `_run_assembly` is called
after it exits. So the GPU fleet is released once the tiles are inferred and staged, and
**assembly runs with no graphics cards rented at all.** That is the right way round for billing:
assembly is the long, cheap tail, and paying L40S rates through it would be the single easiest
way to waste money on this pipeline.

- **Head:** m5.2xlarge — Ray's own bookkeeping and the autoscaler, no inference work.
- **Workers:** g6e.xlarge (one L40S, 4 vCPU, 32 GB RAM), on demand, across several
  availability zones; Ray fails over between subnets when one refuses capacity.
- Workers boot from a Packer-built AMI with every dependency already installed, and are
  ready in about a minute. Their first forward then waits on the new EBS volume loading the
  AMI, unless the AMI ships its venv as a mountable image
  ([`gotchas.md`](../providers/aws/gotchas.md)), which turns minutes into well under one.

[`docs/providers/aws.md`](../../../docs/providers/aws.md) covers what to provision, the
capacity-fallback rungs, and how the fleet mix is chosen.

### 3. The inference actors

One `InferenceActor` — a Ray actor holding one GPU — is created per worker slot. On start
it copies the model checkpoint from S3 to the instance's local NVMe disk, loads
`MultimodalBTInferenceModel`, and logs its VRAM use. A `ping()` call confirms it is ready
before any work is sent to it.

> **Why NVMe and not EBS?** Sequential reads from EBS saturate around 42 MB/s, and
> `torch.load` with memory mapping on EBS causes multi-minute hangs. The instance store is
> roughly 35× faster.

**Credentials are injected, never imported.** `InferenceActor` takes a `get_credentials`
callback and wraps each tile in `storage.zarr_store.credentials_provider(...)`, so every
store it opens resolves through that callback. The AWS-aware orchestration layer supplies
`providers.aws.credentials.iam_icechunk_credentials`; the actor imports no AWS module at
all, which is what keeps `inference/` cloud-agnostic (enforced by `tests/architecture`).
With no callback — a local or development run — icechunk falls back to its own default
credential chain.

This is not ceremony. An actor lives for hours, and the default Rust credential chain
resolves the instance-profile credential once and may fail to refresh it. When it lapses,
the tile in flight **and every tile that actor takes afterwards** fail with `no providers
in chain provided credentials`. A botocore-backed, self-refreshing callback fixes that. One
caveat carries over from
[ingest authentication](../../../docs/ingest/authentication.md#imds-throttling-why-_resolve_iam_credentials-is-cached):
`_resolve_iam_credentials` must stay `lru_cache`d, or the callback's re-invocation every
fifteen minutes triggers a cold instance-metadata lookup each time and runs into throttling.

### 4. Loading a tile's imagery

Everything in this stage reads the mosaic stores **directly as zarr arrays**
(`open_store_as_zarr_group`, `zarr.Array.oindex`), bypassing xarray and Dask entirely —
`data_loading.py` imports neither. One icechunk session is opened per store; the time
coordinate is decoded straight from `root["time"]` to work out which dates fall in the
window and what day of year each one is.

The output is a `ChunkData`: numpy arrays of Sentinel-2 bands, masks and days-of-year,
the same for both Sentinel-1 orbits, and per-pixel observation counts
(`s2_obs_count`, `s1_asc_obs_count`, `s1_desc_obs_count`) as `uint16` arrays.

**Which radar orbits are used.** Sentinel-1 flies both ascending and descending passes,
and `s1_orbit="both"` reads them both. `resolve_s1_orbit` probes for the stores that
actually exist and falls back gracefully to whichever single orbit was ingested, or to
`"none"` when neither is there. `allow_none` defaults to true because **parts of the globe
are radar-free as a matter of geography**, not as a matter of a failed ingest; pass the
flows' `require_s1` to demand radar instead, on a run over terrain you know is imaged. A
resolved `"none"` forces `allow_s2_only` on, because otherwise every pixel would fail the
default pixel filter and the run would complete having written nothing. The probe is
threaded the same credential callback and region as the rest of the run, so it does not
quietly fall back to the default credential chain.

#### 4.1 Read as little as possible

A tile's data is a cube of `time × northing × easting`, and most tiles are empty along at
least one axis. Four reductions exploit that, all unconditional and all bit-identical in
their output — they change which bytes are fetched, not what is computed.

**Drop dates that hold nothing (the *time* axis).** The loader reads the SCL mask first —
one byte per pixel, a few hundred megabytes — and discards every date with no usable pixel
anywhere in this tile. Only then does it read the reflectance bands, which are twenty
bytes per pixel per date. Most tiles intersect only a fraction of the area's date range,
so this typically halves the dates and cuts peak memory by the best part of an order of
magnitude:

```text
All dates in the area's time axis
T ≈ 126 dates  (a full year of Sentinel-2 acquisitions over this area)
      │
      │  Phase 1: read SCL only (~200 MB).
      │  Drop dates with no SCL-valid pixel in this tile.
      ▼
T_kept ≈ 63 dates
      │
      │  Phase 2: read the full reflectance bands, for those dates only.
      │  Both encoders use every valid observation; nothing is pre-sampled.
      ▼
Peak memory: ~2 GB, against ~15 GB reading the bands without the SCL pass first
```

**Crop to the columns that matter (the *easting* axis).** When a tile's valid pixels sit
in a narrow east–west window — a coastline, the edge of an area — the Sentinel-2 read is
restricted to that column bounding box (`x_sub`), applied when it saves at least 10% of
the width. Radar is still read full width, and the optical counts come from the mask, so
the saved provenance layers keep their full extent.

**Skip row bands that are empty (the *northing* axis).** A strip whose slice of the SCL
mask has no valid pixel skips the reflectance read altogether.

**Probe radar with one polarisation.** VV is read first to find the non-empty dates; VH is
read only for the survivors.

Together these turn a thin sliver of a tile from a fixed cost into a roughly
proportional one: a tile with 1,500 valid pixels and 82 kept dates went from about 39
seconds of loading to something close to the cost of its own bounding box.

#### 4.2 Loading a tile in strips

Dropping empty dates caps memory for a typical tile but does not *bound* it. The resident
Sentinel-2 band array is `T_kept × H × W × 10 bands × 2 bytes`, which still scales with
the date count — and on a dense area `T_kept` can reach 120, which makes a single tile's
bands alone about **10 GB in one allocation**. That has to share a 32 GB machine with the
radar stack, the output buffers and the model.

The date count is not something the pipeline can choose (both encoders use every valid
observation), so the only lever is how much ground is resident at once. `process_chunk`
therefore loads a tile as a sequence of **strips**: full easting width, a slice of the
northing rows. Each strip is a self-contained `ChunkData` that is grouped into buckets, run
through the model, and written into the whole-tile output buffers by row range.

```text
 one tile: 2048 px of easting (east–west) × 2048 px of northing (north–south).
 A strip is the FULL easting width and a slice of the northing rows.

         easting  0 ─────────────────────────────────────────────► 2047
  northing   0  ┌──────────────────────────────────────────────────┐
                │ strip 0   rows    0– 511  ░░░░░░░░░░░░░░░░░░░░░░ │ → bucket → GPU
         512    ├──────────────────────────────────────────────────┤
                │ strip 1   rows  512–1023  ░░░░░░░░░░░░░░░░░░░░░░ │ → bucket → GPU
        1024    ├──────────────────────────────────────────────────┤
                │ strip 2   rows 1024–1535  ░░░░░░░░░░░░░░░░░░░░░░ │ → bucket → GPU
        1536    ├──────────────────────────────────────────────────┤
                │ strip 3   rows 1536–2047  ░░░░░░░░░░░░░░░░░░░░░░ │ → bucket → GPU
        2047    └──────────────────────────────────────────────────┘

 Only the INPUT is sliced. The int8 output buffer for the whole tile
 (2048 × 2048 × 128, about half a gigabyte) is held whole and filled in by row
 range, so exactly one staging write leaves the actor — the write path, the
 observation-count maps and assembly.py never learn that striping happened.

 On a dense tile the reads are hidden behind the compute:

   GPU   │ strip 0 ██████████│ strip 1 ██████████│ strip 2 ██████████│
   loads │  strip 1 ░░░░░░   │  strip 2 ░░░░░░   │  strip 3 ░░░░░░   │
         └ each strip's read happens DURING the previous strip's forward passes
```

**How the strips are chosen.** `_strip_plan` sizes strips from the full-tile SCL mask it
already loaded: the tallest strip whose bands plus the tile's mask fit one byte budget. A
tile that fits one budget is a single strip.

```text
 per_set = T_kept·strip_h·W·(10 bands × 2 B) + T_kept·H·W·(1 B mask)
 budget  = _S2_STRIP_BYTE_BUDGET (3.5 GiB)

 whole tile fits the budget ──▶ ONE strip
 else                        ──▶ strips of the budget's height (the last one shorter), the
                                 next always loading in the background (floor: 256 rows)
```

**Strips run densest first, empty strips last.** Each strip's load hides behind the previous
strip's inference, so an empty or sparse strip early in the order — the top rows of a tile on a
footprint's edge — would leave the next load exposed with the card idle. The order does not change
which pixels share a sub-batch, so the outputs are the same in any order.

**A `holes` update reads only where its holes are.** Given a tile's hole mask (`ChunkSpec.pixels`),
`_chunk_read_plan` tiles only the rows between the first and last hole and drops every strip that
holds none, since the update keeps the store's values outside its holes. The column crop covers
the holes with an optical observation, the only ones it can embed. A strip whose holes cannot embed
is still read, last, because the update rewrites every hole's observation counts, radar's included.
A read still decompresses whole 512-row inner chunks (below), so a hole costs the rows of its
chunk; the column crop saves the per-pixel work after the read.

**Peak host memory has one ceiling.** The load pipeline is one strip deep, so at most two
band sets co-reside — the strip being inferred and the strip being read — and the pair is
bounded at twice the budget. A full year of Iowa peaked at 50% of a 32 GB worker, under the
60% ceiling, and the margin is what absorbs the memory spikes a global run does hit. The
arithmetic behind the budget is in its own comment.

**Two reads are decoupled.** The SCL mask — one byte per pixel — is read **once** for the
whole tile (`load_s2_mask_bundle`) and sliced per strip, never re-decompressed; it doubles
as the source of `T_kept` for sizing. The reflectance bands — twenty bytes per pixel — are
read per strip on the tiles that split, and that per-strip read is exactly the working set
the byte budget bounds. A tile that fits one budget is loaded whole, byte for byte the same
as if striping did not exist.

**A strip reads little more than its own rows, so strips are cheap.** The mosaics are sharded
(see the ingest README): each 4096-px block is one stored object holding inner chunks of 512
rows × one 2048-px tile, and a read decompresses only the inner chunks it touches. An extra
strip therefore costs one more background read of its own rows, where whole-block storage
charged every strip ~13 s to decompress the block; that is why one small budget costs no
throughput, and why strip heights are not rounded to the inner chunk (a straddling strip
decompresses one extra inner chunk, in the background). Each inner chunk is its own ranged
request, so reads wait on S3 latency at zarr's default of 10 requests in flight; every actor
raises that to 64 (`MOSAIC_READ_CONCURRENCY`) when it starts. Mosaics written before sharding
still read correctly, but every strip decompresses whole blocks.

#### 4.3 Starting the next tile early, and finishing the last one late

Every tile pays a **prologue** before its first forward pass: read the SCL mask, read the
first band set, build the dataset. Run serially, that is several seconds per tile in which
an expensive card does nothing.

The fix is to run it during the *previous* tile's last strip. The scheduler reserves each
actor's next tile one ahead (`ActorPool.reserved`, passed to the actor as `prefetch_hint`),
and the strip pipeline simply runs across the tile boundary: on tile N's last strip with
pixels, the "next strip" to load is tile N+1's first, together with its SCL mask. Any empty
strips after it load alongside, for their observation counts.

```text
 actor timeline, tile N → N+1 (prefetch hit)

 [═══ N strip k-1 ═══][═══ N last strip ═══][═══ N+1 strip 0 ═══][═══ N+1 strip 1 ═══]
     [N last strip loads] [mask + strip 0 of N+1]  [N+1 strip 1 loads]
  GPU:  busy ──────────── busy ──────────────── busy ──────────── busy
```

**It never holds more than the pair.** Tile N's last strip and tile N+1's first, each charged
its own mask, are the same two sets the budget is sized for. Prefetching a whole next tile
would co-reside two full working sets, which once exhausted a worker's memory at 92–95%.

**Every way this can miss degrades to the serial prologue** — slower, never bigger. Another
actor stealing the reserved tile, a credential window expiring, or a failed read all simply
mean the next tile loads the way it would have anyway.

**Two smaller overlaps ride on the same idea.** Bucketing rides the strip-prefetch thread:
`_load_strip` returns the built dataset alongside the data, so choosing pixels and grouping
them (about ten seconds) happens during the previous strip's GPU work rather than between
load and inference. Background loads do compete with the batch-prep workers for the four
cores — zarr decompresses on its own pool across all of them — but preparing a batch takes
about a quarter of the GPU's time per batch and the loop prepares two ahead, so the GPU still
runs at its standalone rate.

**The staging write is deferred too.** It goes to a single-slot writer thread and overlaps
the next tile's prologue — both are I/O, and the GPU is idle for either. The tile's result
comes back marked `write_deferred=True`, and the scheduler holds it out of the completed set
until the write outcome arrives, either piggybacked on that actor's next result or drained
by `flush_writes()` when the actor goes idle. A failed write requeues the tile without
killing the actor; an actor dying with a write in flight requeues too, which is safe because
staged writes are idempotent. One consequence for anyone reading the logs: a tile's "done"
can trail its inference by up to one tile.

**Waits on background I/O are bounded.** Every in-actor wait on a background future — the
previous tile's deferred write, a strip load, a cross-tile prefetch — times out after
`_BACKGROUND_IO_TIMEOUT_S` (600 s, matching the scheduler's own RPC timeout). Without it a
wedged S3 client with no socket timeout would hang `process_chunk` itself, where the
scheduler's recovery cannot reach it. A timeout always fails the tile, so the scheduler
replaces the actor — reaping the wedged worker — and requeues the work. That matters
because the writer and prefetch pools are single, *persistent* threads: one stuck task
would poison every later write and prefetch on that actor. A prefetch that merely errors,
leaving its worker free, degrades to the serial prologue instead.

### 5. Choosing which pixels to run, and grouping them (`dataset.py`)

`MosaicChunkInferenceDataset` decides which pixels are eligible and sorts them into
buckets.

1. **Which pixels are eligible.** A pixel needs at least one non-zero optical observation
   and — by default — at least one non-zero radar observation. The radar requirement is
   optional: with `InferenceConfig.allow_s2_only=True` (the flow parameter
   `allow_s2_only`, off by default), optical-valid pixels inside radar coverage gaps are
   embedded too. Each model gets its own upstream missing-radar input, an all-zeros radar
   slice *in normalised space*: v1.1 in the smallest bucket, bit-identical to what
   `ucam-eo/tessera`'s `_sample_s1_merged` returns for the same case, and v2 as a single step,
   as upstream v2 does, which costs seven fewer tokens per pixel. Nothing in the encoder
   requires a radar observation to exist. Radar-informed pixels are unaffected by the flag.
   Downstream, an optical-only pixel is exactly one with a finite `scales` value
   and `s1_asc_obs_count + s1_desc_obs_count == 0`. **The production gate on this is recorded
   as cleared** — [ADR-013](../../../context_docs/decisions/013-optional-s1-s2-only-pixels.md)
   §Quality caveat, and the global campaign runs with the flag on, because about a fifth of
   the land has no radar for 2022–24 and the choice there is radar-free embeddings or none.
   Two caveats that clearance does not remove: the study behind it is **not yet cited** in
   that ADR, and no *published* comparison of optical-only against radar-informed embeddings
   exists. If that distinction matters to you, read the two radar counts and decide per pixel.

2. **Which bucket each pixel goes in.** `compute_bin_keys` maps a pixel's
   `(optical count, radar count)` UP to the smallest entry in `num_obs_checkpoints` that is at
   least as large — 11 observations map to 16, not 8. Pixels
   sharing a `(s2_bin, s1_bin)` key form a bucket, and the model receives one rectangular
   `(B, seq_len, bands+1)` tensor per bucket — no padding, no attention masking, no
   variable-length overhead.

3. **The pixel data is fetched per batch, not up front.** Only the coordinates of each
   bucket's pixels are stored when the dataset is built; the band values are gathered by
   fancy indexing when a batch is actually needed. Pre-extracting every valid pixel used to
   double peak memory — 14 GB of source arrays plus a 17 GB copy, which was an
   out-of-memory kill. Per-batch indexing costs about 7 ms per batch and removes the spike
   entirely.

4. **A targeted update can narrow it further.** A tile whose `ChunkSpec.pixels` names a mask
   embeds only the pixels it marks, beside the gates above
   ([ADR 027](../../../context_docs/decisions/027-targeted-updates.md)). An update in `holes` mode
   masks each tile to the pixels that are holes in the store, so pixels already embedded never
   reach the GPU; the refusal counts still describe the whole strip.

**When no pixel qualifies.** A tile inside the area of interest whose every pixel fails the
filter takes the **skip path**: the actor writes a zero-byte `{chunk.label}.skipped` marker
and returns, and assembly fills that footprint with constant fill values. The marker is
what distinguishes a legitimate skip from a tile that failed silently —
`verify_staged_completeness` requires every live tile to have either a completed staged
store (§9) or a skip marker. A tile that staged on one attempt and skipped on a retry must
not appear to have done both, so `write_skip_marker` deletes the sibling store and its
completion marker first.

### 6. Building each pixel's observation sequence (`sampling.py`)

Each bucket needs a fixed-length sequence per pixel. For a bucket `(s2_bin, s1_bin)`:

- **`resample_s2_bucket`** selects `s2_bin` dates from each pixel's valid optical
  observations — deterministically, with no random repetition — and returns
  `(B, s2_bin, 11)`: ten normalised bands plus one day-of-year feature.
- **`resample_s1_bucket`** loads the ascending and descending observations and returns
  `(B, s1_bin, 3)`: the normalised VV/VH pair plus a day-of-year feature.

**Which observations fill the sequence is decided per encoder.** Each was trained under its
own padding and subsampling rule, and the dataset selects it by `model_version`. Both are
deterministic in both directions:

- **v1.1 — `build_resample_indices`.** Too **few** observations for the bucket target: every
  original index is kept, and the shortfall is filled with duplicate indices placed at evenly
  spaced positions across the whole observation range — `linspace` over `[0, valid_len - 1]`,
  rounded — so the duplicates are spread through the year rather than piled on the last date.
  Too **many**: each of `target` evenly split chunks contributes its median index.
- **v2 Large — `build_resample_indices_v2`**, a port of upstream v2's `_pad_pattern`. Too
  few: every original index is kept, and the shortfall is filled with the median of each of
  `shortfall` split groups, or, when the shortfall exceeds the observation count, by cycling
  through the series in order. Too many: `linspace` cast to integer, which truncates rather
  than rounds.

The two rules pick different indices for 97.7% of the (count, bucket) pairs a pixel can
reach, so they are different algorithms, not variants. A reimplementation that repeated the
final date, or used one encoder's rule for the other, would feed the model a sequence of the
right shape that it was never trained on, and nothing downstream could object.
`MosaicChunkInferenceDataset` therefore takes `model_version` and derives both the resampler
and the band statistics from it, so the two cannot describe different encoders. What this
means for validating a store across a model change is in
[`validating-a-model-change.md`](../../../context_docs/inference/validating-a-model-change.md) §2.

**Each radar orbit is normalised on its own statistics.** Ascending and descending
observations are standardised with their own mean and standard deviation *before* they are
concatenated, so the model sees per-orbit statistics rather than blended ones. The
statistics come from `band_stats(model_version, norm_source)` in `config/inference.py`:
v1.1's AWS or MPC set, or the single set hard-coded into v2, which keeps separate
ascending and descending values too.

> **Why `s1_orbit="both"` is safe for v1.1.** The v1.1 model uses a single merged radar
> backbone (`split_s1_modalities=False`), which might suggest the two orbits have to share
> normalisation. They do not: separate per-orbit normalisation before concatenation is what
> v1.1's training-time preprocessing did, and it is what this code does. Mixing both
> orbits is therefore correct, and preferred, because it gives every pixel more
> observations. This is a change from v1, where the two orbits *did* share normalisation
> statistics and mixing them was not safe.

### 7. The forward pass on the GPU (`inference.py`)

The arrangement below is what keeps the card from ever waiting.

**One bucket at a time, biggest sequence first.** `iter_buckets(largest_first=True)` sorts by
`s2_target × s1_target` descending, so the first bucket has the largest sequence shape — which
may hold very few pixels. The GPU memory that bucket needs is allocated once, and
every smaller bucket afterwards reuses it, so the run does not grow its memory footprint
after the first bucket.

**Pixels go through in sub-batches of up to 7,168.** A bucket can hold millions of pixels, so
they are run in fixed-size groups. 7,168 is the L40S-tuned default and a **ceiling, not the
runtime size**: every actor calls `batch_size_for_gpu` at start-up, which scales it down for
the card's VRAM, the actor's share of that card, and the deepest sequence its buckets can
reach. On the A10G and L4 fallback paths, and for any fractional-GPU actor, the real batch is
smaller — so read a throughput or memory figure against the batch that actor actually chose.
The size is not arbitrary. The model's work is
dominated by large matrix multiplications, and GPUs run those on dedicated hardware
(tensor cores) that is only efficient when the matrices are big — a larger batch makes each
multiplication bigger, so less of that hardware sits unused. 7,168 was measured as the
point where the matrices are large enough to saturate it without running out of VRAM;
smaller and larger were both tried. On an L40S or an L4, v2 then runs each sub-batch in small
chunks (below), so there the sub-batch size sets how many pixels move per copy and per output write,
not the size of the matrices the card multiplies.

**Two batches are in flight at once.** A batch has to be copied from host memory into the
GPU before the GPU can compute it, and a card cannot compute during a copy it is waiting
on. So batches are staged in **pinned** host memory — memory the operating system promises
not to move, which is what lets the copy proceed without the CPU shepherding it — and the
copies are issued non-blocking, so the host thread does not wait on them. **There is no
separate copy stream**: every operation goes on the current stream, in the serial loop's order.
What the pipeline buys is host-side queueing — while the GPU works through batch *i*, the host
has already enqueued batch *i+1*'s copy and forward and is draining batch *i−1*'s results, so
the card never waits for the host to catch up. It does **not** overlap a transfer with a
forward pass; same-stream work still runs in order. So if the question is whether transfer
bandwidth or host-side queueing is the constraint, this pipeline only answers the second.

```
 serial loop:     [H2D][═ fwd i ═][D2H][scatter][H2D][═ fwd i+1 ═][D2H][scatter]
                                   GPU idle ↑↑↑ between every sub-batch

 pipelined loop:  [H2D][═ fwd i ═][D2H][H2D][═ fwd i+1 ═][D2H][═ fwd i+2 ═] …
    host thread:        …enqueue i+1… …drain i… …enqueue i+2… …drain i+1…

  H2D = host to device, the copy in.   D2H = device to host, the results back.
```

The operations are issued in the same order, on the same stream, as the plain serial loop,
so the computation is unchanged and the outputs are **identical bit for bit**. Set
`TESSERA_SERIAL_GPU_LOOP=1` to use the serial version; the pipelined one is CUDA-only.

**Batch preparation had to be made faster than the GPU.** The resamplers in §6 are
vectorised: a pixel's resample indices depend only on `(valid_count, target)`, so they are
memoised, and a sub-batch costs a handful of `np.unique` lookups plus large gathers rather
than one Python iteration per pixel. Before that, preparing a batch took *longer* than the
forward pass it fed, which meant preparation — not the GPU — set the pipeline's speed. Prep
workers keep that many batches ready: `config.inference.prefetch_depth` runs one per two of the
actor's vCPUs (its share of the host when actors share a GPU), from two to four, because a fast
card running v2 outruns two workers and waits between batches. More workers change only scheduling, so outputs are the same at any depth. The
vectorised path is bit-identical to the loop it replaced, and golden-reference tests enforce
that.

**The output values are checked on the host, not on the card.** Each pixel's scale factor
is validated for finiteness after it has been copied back
(`raise_on_nonfinite_scales`). Checking it on the GPU instead forces the card to finish and
report before the host can read the answer, which stalls the pipeline once per sub-batch.

**The arithmetic runs in BF16** (`_prepare_gpu`) — a 16-bit float carrying the same eight-bit
exponent as a 32-bit one, so it spans roughly FP32's range at half the bytes, and overflow
stops being the practical concern it is in FP16. It is **not impossible**: a custom checkpoint
or an unstable activation can still exceed the finite range, and when it does the symptom is
the non-finite scale described above. So if you are chasing non-finite outputs, do not rule
out overflow on the grounds that the arithmetic is BF16. On cards older than Ampere, which
have no BF16, FP16 is a best-effort fallback, and there overflow is a routine hazard rather
than a remote one — anything above 65,504.

**The input stays FP32; each backbone casts only its bands.** The last channel of a bucket's
tensor is the raw integer day of year, and BF16's eight mantissa bits step by 2 above 256, so
casting the whole tensor would round day 257 to 256 and cost the last third of the year its
one-day resolution. `V11TransformerEncoder.forward` and `StudentTransformerEncoder.forward`
cast the band slice to the weights' dtype and hand the day-of-year column to
`TemporalPositionalEncoder` in FP32. Its sinusoidal frequencies are an FP32 per-device cache
rather than a registered buffer, so `model.bfloat16()` cannot round them either. Measured on
the v2 Large checkpoint, the mean per-channel deviation from the FP32 graph fell from 0.0075
to 0.0027. The copy to the GPU was already FP32, so this costs no bandwidth.

**Five things are deliberately off or replaced**, each because it was measured and made
things worse:

- **`torch.compile` is off for the whole model.** Compiling it, which also captured it as a
  CUDA graph, consumed 11.6 GB of VRAM and roughly doubled the forward pass, because v1.1's
  recurrent layer recompiled for every distinct sequence length it saw. (v2's graphs, below,
  are captured directly from the eager forward, without the compiler.) Two small pieces are compiled instead
  (both below): v1.1's pooling-head timestep, whose shapes do not depend on the sequence
  length, and v2's residual add + LayerNorm, compiled for dynamic shapes. Each compiles once
  per process.
- **cuDNN's autotuner (`benchmark` mode) is disabled.** It searches for the fastest kernel
  per input shape, and bucketing means the shapes change constantly, so it searches
  constantly — and inflates host memory doing it.
- **The pooling head runs one fused step per timestep.** v1.1 pools each pixel's sequence
  with a GRU, a LayerNorm and an attention score. Run as written, the GRU is several small
  GPU operations per timestep. Instead `modules._gru_pool_step` does one timestep of all
  three, in the GRU's trained arithmetic, and is compiled into a single kernel; the
  per-timestep GRU output is never stored, only one score per step. PyTorch's built-in
  `nn.GRU` is not used: it applies the reset gate after the hidden-state matrix multiply,
  where the model was trained with it before, and on real pixels that changes every stored
  value ([ADR 026](../../../context_docs/decisions/026-v1-1-runs-the-gru-it-was-trained-with.md)).
  v1.1 only: v2's pooling head is a single attention layer with no recurrence.
- **Positional encoding is a per-day lookup table.** Day of year is an integer, so the
  sine/cosine encoding of all 367 days is computed once per device and dtype, by the same
  FP32 arithmetic, and each forward pass indexes into it — instead of computing sin and cos
  over every pixel and timestep into two full-size FP32 tensors. Same values on the GPU, a
  forward pass 5–8% faster.
- **v2's encoder layers join each residual add to its LayerNorm.** PyTorch runs an
  `nn.TransformerEncoderLayer` in inference as one fused operator, which the compiler cannot
  open, so compiling the layers is slower than leaving them alone. On CUDA,
  `student_v2._encoder_layer_forward` calls that operator's kernels one by one instead — one QKV
  projection, FlashAttention, matmuls with bias and ReLU in their epilogues, which together give
  the same output as the operator — and runs each residual add and LayerNorm as one compiled
  kernel, saving a pass over the activations twice per layer. That kernel normalises in a
  different order, so v2 outputs move slightly
  ([ADR 030](../../../context_docs/decisions/030-forward-pass-reorderings-ship-at-a-store-boundary.md));
  CPU and training run the modules as written. v2 only: v1.1's arithmetic is unchanged.
  Measurements: [`v2-on-blackwell.md`](../../../context_docs/inference/v2-on-blackwell.md) §3.

**On an L40S or an L4, v2 runs each sub-batch in small chunks, each replaying a captured CUDA
graph.** The chunk size is per card, in `GRAPH_CHUNK_PIXELS`: 64 pixels on an L40S, 32 on an L4.
A card not listed there runs the whole batch; the A10G is left out because no chunk size beat its
whole-batch forward. `MultimodalBTInferenceModel.forward` cuts the sub-batch into chunks,
copies each chunk into fixed input buffers, replays the graph and copies the chunk's rows out.
Small chunks keep the intermediate activations in the GPU's cache instead of streaming them
through memory; replaying a graph launches the whole forward at once, which removes the
per-operation launch cost that would otherwise make small chunks slower. The graph for a
`(T_s2, T_s1)` bucket shape is captured the first time that shape is seen — three warm-up
forwards on zero inputs, then the capture — and kept for the life of the actor. All of a
model's graphs share one memory pool, which is safe because they never replay at the same time
and each chunk's output is copied out before the next replay, so graph memory stays near one
capture's peak however many bucket shapes the actor sees. A short last
chunk replays with stale rows past its end; each pixel is embedded independently, so they never
reach the rows kept. The chunked forward moves outputs slightly, the way a different batch shape
does, so it ships at a v2 store boundary
([ADR 030](../../../context_docs/decisions/030-forward-pass-reorderings-ship-at-a-store-boundary.md),
[ADR 042](../../../context_docs/decisions/042-chunked-graph-replay-ships-above-the-two-card-yardstick.md)).
The one-per-strip profiled batch replays the same graphs, so it skips the per-layer timing logs
(a replay runs no Python) but keeps its forward time and TFLOPS lines. v1.1, the CPU, and any
forward with gradients on run the whole sub-batch at once, so v1.1's arithmetic is unchanged.
Measurements: [`v2-chunked-graph-replay.md`](../../../context_docs/inference/v2-chunked-graph-replay.md).

**What the logs report, and why it is not pixels per second.** A pixel with few
observations costs about a tenth of a densely observed one, so a pixels-per-second figure
says as much about the geography of the tile as about the machine. The periodic and
end-of-tile summaries therefore report **tokens per second** — pixels multiplied by the
number of observations each carried — and effective TFLOPS, computed from the
transformer's own layer count by `profiling.transformer_flops`. Both compare honestly
across tiles and across runs.

**Output per tile:** an `embeddings` array of `(H, W, 128)` int8, zero where a pixel was
not run, plus a per-pixel float32 `scale` factor for turning it back into real numbers.
v1.1 produces 192 dimensions and the first 128 are saved (`save_dim = min(128, repr_dim)`);
v2 Large produces 128 natively, so the same slice keeps everything.

### 8. Compressing embeddings to int8 (`quantization.py`)

Embeddings are always compressed from float32 to int8 immediately after the forward pass,
before staging, which makes the staged files and the final store about four times smaller.

**How it works.** For each pixel, the largest absolute value across its 128 channels is
found, and the pixel's values are scaled so that value lands on ±127, then rounded and
clipped. The per-pixel scale factor is stored as float32 alongside, so the original can be
reconstructed:

```
reconstructed = quantized.astype(float32) * scale[..., np.newaxis]
```

The round-trip error is bounded by **`scale / 2`** per channel — nearest-integer rounding, so
half a quantisation step. Since `scale` is the row's own `max|value| / 127`, that is
`max|value| / 254`, or under 0.4% of the row's largest channel. Non-finite values are rejected
with a `ValueError` before quantization rather than being silently encoded.

**It happens per bucket, not per tile.** Because each pixel's scale comes only from its own 128
channels, quantization is per-pixel independent, so `run_inference` compresses each bucket's
rows with `quantize_rows_torch` on the GPU itself and copies the int8 codes and scales to the
host, which is roughly a quarter of the device-to-host traffic the float32 rows would cost;
`quantize_rows` is the CPU equivalent. The narrow buffers accumulate from there. The full `(H,
W, 128)` tile is never materialised in float32. That is numerically identical to compressing the
whole array at the end, and it shrinks the resident accumulator about fourfold — from roughly 2
GB to 0.5 GB at a 2048-pixel tile — while removing an end-of-tile whole-array pass and its
multi-gigabyte temporaries.

**What comes out:**

- `embeddings` — int8, `(H, W, 128)`
- `scales` — float32, `(H, W)`
- `embedding_std` — float32, `(H, W, 128)`, unquantized. **Never written by either
  encoder**: both sample deterministically, so `InferenceConfig` forces `compute_std` to
  False.

Assembly validates that staged tiles carry these dtypes and rejects a mismatch, so a
change of dtype cannot silently corrupt a store.

---

## Assembly: how staged tiles become a store

Inference leaves each tile staged as its own set of objects. Assembly is the separate phase that
merges them into the published store — a different problem, with a different failure mode: many
writers converging on one array rather than one worker feeding one card.

### 1. Staging a finished tile (`assembly.py`)

Each actor writes its finished tile to a staging prefix on S3, at
`{staging_base}/{run_id}/{chunk_label}.zarr`, as **raw, uncompressed** zarr — compression
costs CPU, and CPU on a GPU-priced machine is the scarcest thing there is. The staged
sub-chunks are `256 × 256 × the full band axis` (`INNER_PX`, int8), which is exactly the
final store's inner-chunk geometry: a staged 2048-pixel tile *is* the 8 × 8 grid of inner
chunks it will become, and the band axis is never split (ADR-008 D2).

**The `run_id` is the only record of which encoder staged a tile.** A staged tile is
`(H, W, 128)` int8 under either encoder, so v2 runs carry a `v2-` prefix
(`config.inference.run_id_prefix`) and `run_inference` refuses a `run_id` whose prefix
contradicts `config.model_version`. An unprefixed id is read as v1.1. That is what stops a
resume from finishing one encoder's staging with the other.

**What travels with the embeddings.** Alongside `scales`, each staged tile carries the
per-pixel provenance layers, which come in **pairs — a count and a month mask per
sensor**:

| Sensor | How many (`uint16`, H×W) | Which months (12 booleans) |
|---|---|---|
| Optical | `s2_obs_count` | `s2_month_covered` |
| Radar, ascending | `s1_asc_obs_count` | `s1_asc_month_covered` |
| Radar, descending | `s1_desc_obs_count` | `s1_desc_month_covered` |

Both halves of a pair are derived from **one** validity mask per sensor, in
`data_loading.coverage_from_validity`, so the count and the spread cannot disagree about
what counted:

```
                per-timestep validity            coverage_from_validity
 optical  SCL classes            (T,H,W) ──┐
 asc      any non-zero pol       (T,H,W) ──┼──▶  .sum(axis=0)  ──▶  <sensor>_obs_count   (H,W)
 desc     any non-zero pol       (T,H,W) ──┘     any() per month ─▶  <sensor>_month_covered (12,H,W)
```

**Per sensor rather than merged**, because the sensors fail differently: optical gaps are
weather and repeat seasonally, while radar gaps are orbital — the Sentinel-1B failure left
regions with a single orbit direction for years. Or-ing them into one mask would report a
pixel as covered in a month it was seen only by the sensor a given reader cannot use.

**Which of these assembly copies is derived from the store layout, not written out by
hand.** `store_layout.REQUIRED_VARS` is what every staged tile must carry and every
destination must hold; `store_layout.CARRIED_VARS` is everything else, computed from the
layout's own array set. Assembly keeps whichever of them are present in *both* the staged
tile and the destination, so a store predating an array, or a run that stages nothing for
one, needs no special case. Adding an array to the layout is therefore enough to have it
carried — which was not true while the copy set was a hand-written tuple, and cost one
published zone-year of empty `s2_month_covered` planes. Every axis is read by name, through
`store_geometry.axis_roles`: `band` is as wide as the embedding and `month` is twelve, and a
v2 store puts `band` before the spatial axes (ADR 031), so no "four dimensions means bands
last" rule would be safe. A staged tile is reordered into its destination's axis order as it
is read (`store_geometry.reorder`).

#### Completion markers: how a resume tells finished from interrupted

A staged `.zarr` is **many objects** — group and array metadata plus one per data chunk —
written with no atomic multi-object commit. So a crash mid-upload leaves a store with valid
metadata and missing data, and zarr reads missing data back as **fill values, not an
error**. The presence of the directory therefore proves nothing, which is why completeness
is recorded as its own signal, *after* the store is fully written:

```text
  write_chunk:  _stack.json                      the run's stack: created once, read back, another refuses
                    ↓
                rm <label>.done                   retract the old marker FIRST
                    ↓
                ds.to_zarr(…, mode="w")           many objects, no atomic commit
                    ↓
                coverage = {…}                    this shard's refusal reasons and depth
                    ↓
                staged_complete = True            in-store attribute
                    ↓
                <label>.done  (zero bytes)        sibling object, written LAST

  INVARIANT:  .done  ⟹  attribute  ⟹  to_zarr returned
```

The marker is retracted *before* the rewrite, not after: `to_zarr` replaces a tile in
place, so a marker left from an earlier write would keep vouching for the tile throughout,
and a listing taken in that window would call a half-replaced tile complete.

**The gate is the listing.** A sibling `.done` object is something a prefix LIST can see, so one
listing classifies every tile in a run without opening any of them — which is what keeps
verification and resume cheap. The listing is scoped to one zone-year's `run_id`, not to the
campaign's ~361,000 live tiles. `_list_staged` derives the three-way split from that one
listing, and it is the only place the split is made, so verification and resume can never
disagree:

| state | listing shows | meaning | what happens |
|---|---|---|---|
| **complete** | `.zarr` + `.done` | the write finished | validate shape and dtype, then skip |
| **interrupted** | one of the pair only | a crash caught it part-way | re-infer (`mode="w"` overwrites; no cleanup needed) |
| **skipped** | `.skipped` | no valid pixels at all | skip, and report it as a skip rather than a success |

The resume scan checks complete tiles concurrently, a fixed number at a time, and reports
them in label order, so its verdicts, warnings and error listing are those of a one-at-a-time
check. A complete tile that is structurally wrong (a missing array, the wrong shape or dtype)
raises, naming every such path, before any of the zone-year's tiles are queued for inference.

Interrupted tiles are excluded from the resume set rather than raising. The `run_id` is
derived from the inputs, so a raise would re-fire on the same artefact on every retry and
wedge the cell until someone deleted it by hand. `verify_staged_completeness` *does* raise
if one survives all the way to assembly, and it names it as **interrupted** rather than
missing — the resume scan re-infers interrupted tiles, so one reaching assembly means
either inference never ran at all, or it crashed the same way twice, and the remedy differs
from a tile that was never attempted.

**The in-store attribute is the backstop, and it covers one case a listing cannot.** The
listing is taken once, in the driver; the tiles are read minutes or hours later, in worker
processes. A tile *rewritten* in that window is reported as the listing last saw it — and
because the `run_id` comes from the inputs, two attempts at one zone-year share a staging
prefix, so that window is genuinely reachable. Only the attribute, which does not exist
until a write finishes, describes the tile as it is now. Every reader goes through one
shared opener (`_open_staged_tile`), so this is a single place in the code rather than a
second gate to maintain.

All of this guards the *staging* layer only. The final store is Icechunk, whose
transactional commit already rolls back cleanly on a crash during assembly.

#### The coverage record rides on the tile, not only on the result

A shard's coverage record — its three refusal counts, its optical depth statistics and whether
either radar orbit saw it — fills the published registry's measurement columns. Both kinds of
shard persist it on object storage, so it outlives the process that measured it:

```text
  refused shard   ── record ──▶ <label>.skipped                 on S3, survives every resume
  embedded shard  ── record ──▶ <label>.zarr  attrs["coverage"]  on S3, survives every resume
                         └────▶ Ray result                       this leg only
```

A resumed run's finishing leg reports earlier legs' tiles as **synthetic successes** carrying no
record. `assemble_global` therefore reads the record back from the staged tile for every label
that arrived without one: `read_staged_coverage` is the embedded half of `read_skip_records` —
concurrent, fail-soft, counting unreadable objects rather than swallowing them — and a run that
staged everything itself reads nothing at all. `write_chunk` sets the attribute with
`staged_complete`, so before `.done`, and the completion marker keeps vouching for a tile whose
attributes are already set.

A record that cannot be read publishes its row null, "not measured", with a warning naming the
count. Every column is derivable from the store, so such rows are repairable:
`scripts/maintenance/rebuild_registry_measurements.py`. That script also repaired the 1,519,045
null rows of the v1.1 campaign, which ran before the embedded path persisted its record
([`registry-backfill.md`](../../../context_docs/storage/registry-backfill.md)).

#### The provenance planes ride on the tile too

When the mosaics were ingested with the `provenance` switch on, they carry a per-pixel
`source_index`, and the actor turns it into the shard's share of the provenance record. Wherever the
loader reads a sensor's validity (the whole-shard SCL mask for optical, each strip's VV and VH for
radar) it reads the index over the same window, negates it where the model's test fails, and keeps
it compressed per date. Optical reads it on every date, a fully cloudy one included, although the
model skips those. At the staging write, on the background writer, each date becomes one `int16`
plane of the granule's signed fusion order plus one: positive where the model used the
observation, negative where it rejected it, zero where no granule had data. It is staged as
`pixel_sources_<sensor>`, with the summary (each date's `sources` and valid-pixel count) as the
tile's `provenance` attribute. A holes update cuts its planes to the pixels it embedded and stages
that mask beside them, which becomes its `update_pixels`. Assembly then
publishes the record beside the cell's shard write (`provenance_publish.py`,
[`docs/provenance.md`](../../../docs/provenance.md)), and then writes any missing README
(`storage/readmes.py`): the store's at `v2/README.md`, beside the store and never inside it, and the
registry's and the record's in their own folders. Every mosaic read is pinned to the snapshot the
plan sampled, so the record describes what the model read.

Publication opens the staged tiles, writes the granule tables, then copies each tile's planes into
the run's group, one sharded object per tile per sensor, on spawned processes that each write into a
fork of one session (`run_forked`, as the shard write does), retrying a tile on its own after a
transient error. Its last write is the run's `shard_dates` table, so that table existing is what
says a record is complete (`provenance_published`).

**Provenance runs on a machine of its own and does not hold the commit.** A campaign fill given a
`provenance_deployment` starts a `publish-zone-provenance` flow run
(`orchestration/prefect/flows/publish_zone_provenance.py`) for each run that owes a record, as that
run's assembly starts, and does not wait for it: the fill's own task only writes, merges, commits
and tags. The dispatch carries the idempotency key `provenance-<staging_base>/<run_id>`, so a retried
assembly or a re-dispatched fill gets the existing flow run back, and one record is never published
by two runs at once. A failed dispatch call is made once more; if that fails too, the fill looks up a
flow run carrying the key. Every doubt resolves to "a provenance run may be live": a run found, or a
lookup that itself fails, counts as dispatched. Without a deployment (a library caller,
`fill-zone-year`, a dev run), or when a lookup that succeeded found no run, the fill publishes the
record itself after its commit, on `provenance_copy_workers` processes. The chained fill runs those publications on a
one-worker pool of their own, so two never share the task's cores and none holds up a delete on the
housekeeping pool. Either way a committed run can be without its record for a while, and what the record is
copied from has to outlive the cell:

- **The pending marker.** Before the dispatch and the write, the run writes
  `{staging_base}/{run_id}/provenance_pending.json`, which holds what a later publication and
  cleanup need without the fill, and no credentials. It is written once per run: the campaign
  health check in yield-embeddings ages each marker by when its object was written.
- **Nothing deletes under a marker.** The chained fill's mosaic delete and the campaign's
  orphan-mosaic sweep both go through `delete_mosaics_unless_pending`. The runner frees the cell's
  ingest-budget slot when the cell lands all the same, so its mosaics can outlive the slot while
  provenance runs. That is accepted: a dense cell's provenance takes less time than its inference
  ([timings](../../../context_docs/storage/provenance-at-zone-scale.md)).
- **Settling.** `_settle_run` (`runners/zone_fill.py`) is the one place a marked run's staging and
  mosaics are deleted, only once the store records the run and its record exists; its docstring
  has the cases. The fill and its provenance run each write first and then look for the other's
  write: the provenance run publishes the record, then reads the store for the commit
  (`publish_marked_run`); the fill commits, then looks for the record. Whichever ends second
  therefore sees both and settles the run; the one that ends first leaves it. When they end
  together both may see both, and the second to settle finds the marker gone and stops there. The
  fill settles on its housekeeping pool, or publishes on its publication pool, never on the
  trailing-assembly thread.

What can go wrong, and what is left behind:

- **Provenance fails:** the provenance run logs `Provenance FAILED for zone=… year=… run_id=…` at
  ERROR and ends FAILED. The fill commits and tags all the same, and the marker, staging and mosaics
  stay. Retry that flow run once the cause is fixed: a retried fill does not dispatch it again,
  because the idempotency key returns the failed run.
- **The dispatch fails:** the fill logs `Provenance dispatch FAILED for zone=… year=… run_id=…` and
  publishes the record itself after its commit. If the lookup by key failed too, it logs
  `Could not tell whether provenance flow run … exists` instead and leaves the marker for that run
  or the sweep. If that publication fails, the fill logs
  `Provenance FAILED` on its own stream and carries on; no flow run fails. Run the
  `sweep-pending-provenance` flow once the fill has ended.
- **The write fails,** before its commit or after it: the fill settles nothing. Its provenance run
  may publish the record all the same, then finds no commit and leaves the run alone. The retry
  resumes from the staging, gets the same provenance run back, finds the record after its commit
  and settles.
- **Either process dies:** the marker stays, and the sweep finishes the run.

**The sweep.** A marker that outlives its fill is finished by the `sweep-pending-provenance` flow
(`orchestration/prefect/flows/sweep_pending_provenance.py`), run by hand when the health check
alerts; nothing schedules it. It settles every marker (`settle_provenance`) of each staged
zone-year in scope (`zones`, `years`, or an `update`'s own staging). It can run while a campaign
does, because it acts on a marker only when both of these hold:

1. The store records the marker's zone-year complete. A complete zone-year is never filled again,
   so nothing will resume from that run's staging. A run that committed its shards but died before
   the zone-year was marked complete is left alone. A fill's run that is not in the complete
   zone-year's record was superseded by the run that completed it: it owes no record, so its
   marker, staging and mosaics are deleted without publishing one.
2. No fill or `publish-zone-provenance` flow run that has not ended lists the zone-year in its
   parameters, which it asks Prefect. Such a run may still be publishing that run's record, and a
   run's record must never be published twice at once. When the listing cannot be shown complete
   (a full page of runs sharing one expected start time), every zone-year counts as listed.

Every other marker is left alone and logged with its reason, and stays under the health check's
alert. The flow run ends FAILED, with `ProvenanceSweepIncompleteError` naming each marker, only
when settling one failed. It refuses to start while another sweep has not ended, and running it
again does nothing more. Timings and the sizing are in
[`context_docs/storage/provenance-at-zone-scale.md`](../../../context_docs/storage/provenance-at-zone-scale.md).

In a chained fill (`sequential_fill.py`) a cell first waits its turn on the one trailing-assembly
thread. The log lines from the end of its inference to its record, through the caller's logger so
they reach the orchestrator too unless noted. Provenance's lines are in its own flow run's log,
beside the fill's, and run on after the fill has moved to its next cell, so each names its fill zone
(a column half such as `utm48n`, not the group both halves share) and its run:

| Line | Means |
|---|---|
| `Cell <zone>-<year> queued for trailing assembly: N cell(s) pending` | a chained fill's cell finished inference; N counts the one assembling too |
| `Trailing assembly of <zone>-<year> starting: N cell(s) waiting behind it` | its turn came; N is the backlog behind it |
| `Radar coverage <zone>-<year>: …` | the radar summary, just before the provenance dispatch and the write |
| `Assembling N staged tiles …`, `Assembly progress [<group>]: …` | the shard write |
| `COMMIT …: provenance: create <group>/<year>` | the record's group exists (process log only) |
| `Publishing provenance <zone>/<year> run <id>: copying N shard(s) on K processes` | provenance starts |
| `Provenance progress [<zone>/<year> run <id>]: x/N shards written (p%), …` | every `PROGRESS_INTERVAL_S` while provenance runs |
| `COMMIT …: Run <id>: fill …`, `ASSEMBLY_SUMMARY: {…}` | the shards are committed (the COMMIT line in the process log only), whether or not provenance has finished |
| `Provenance <zone>/<year> run <id>: …` | the record is committed |
| `Provenance flow run for zone=… year=… run_id=…: <outcome>` | the provenance run's last line: `settled`, `superseded: no record owed`, `left alone: …` when the commit has not landed and the fill settles, or `failed: …`, after which the flow run ends FAILED |
| `Cleaning up staging: <staging_base>/<run_id>` | the run is committed and has its record; its marker is gone |
| `Mosaics <prefix> kept: a run under <staging_base> still owes its provenance record` | a mosaic delete skipped a marked zone-year |

### 2. Assembling the staged tiles into the store

Once the live tiles are done, `writer.assemble` writes them into the final Icechunk store
with plain zarr assignments: a pool of worker processes on the flow runner, each holding a
pickled **fork** of one icechunk session, merged and committed once by the coordinator. No
task graph is ever built over the store, so assembly cost scales with the *live* pixels
rather than with the grid.

The output geometry comes from a `StoreLayout` preset (`config/store_layout.py`) — the same
source of truth the global store's seeder uses — and never from the staged files. The
single-area and global presets describe the same geometry, built from one definition:
`(1, 256, 256, 128)` int8 inner chunks inside `(1, 2048, 2048, 128)` shards for embeddings,
and the matching 2048-pixel shards for scales, counts and standard deviations. The two
names survive because a caller picks one explicitly and the choice is recorded in the
store's creating commit.

#### Write-conflict discipline: northing bands

Two forks writing the same output object would conflict at merge, so the workers partition
the mosaic into **northing bands aligned to the output's write granularity** — the shard
height when sharded, the chunk height otherwise. Bands are disjoint and span the full
easting extent, so no two forks ever touch the same object, and because the tile size
equals the shard pitch, band boundaries fall on tile edges. Boundaries are **weighted by
work** (live tiles per granularity unit) rather than being equal height: an area's live
tiles cluster spatially, and equal-height bands would leave most workers idle while one
dragged out the whole assembly.

```text
                    easting ─────────────────────────►
            ┌tile 0───────┬tile 1───────┬tile 2──┐
  worker 0  │             │             │        │  band [0, 1000)     ── fork 0
            │ ┈┈┈┈┈┈┈┈┈┈┈ band boundary ┈┈┈┈┈┈┈┈ │  (multiple of 500)
  worker 1  │             │             │        │  band [1000, 2048+…)── fork 1
            └─────────────┴─────────────┴────────┘
             a tile straddling a boundary is read
             twice, once per band, as a y-slice —
             each worker streams ONE tile-slice at
             a time (≤ ~0.5 GB int8)

  coordinator:  session.fork() ──► workers write bands ──► merge(*forks)
                └── one data commit via commit_with_rebase ──┘

  atomic publish:  branch _assemble-wip ──► phases 1–3 commit here ──► fast-forward main
                   └── main only advances once the timestep's data is fully written ──┘
```

Within a band, interior tile boundaries in easting **do not** cut output chunks:
`enumerate_chunks` steps by `INFERENCE_CHUNK_SIZE` from zero, and the layout's shards are the
same 2048 wide, so every interior boundary lands exactly on a shard edge. Only a **ragged tile
at the array's own edge** is partial — a 5000-pixel axis gives boundaries at 0, 2048, 4096 and
then 5000. Those edge chunks are read-modify-written *sequentially inside one fork*, and
icechunk sessions read their own writes, so the merged result is exact.

#### The steps

1. Re-run `filter_chunks_by_roi_mask` to recover the live tile labels — the list is not
   marshalled through Prefect, and the area mask is the source of truth — minus the
   skip-marked ones.
2. **Phase 1, schema and time-axis placement.** Every phase runs on a private
   `_assemble-wip` branch, never on `main` directly. On a fresh store: create the layout's
   array schemas and coordinate arrays, with no chunk data, at a cost independent of
   extent. On an existing store: validate the `_manifest` and refuse a store published by the
   other encoder (`conventions.assert_encoder_matches`, which reads a store with no
   `geoemb:model` as v1.1; the pre-flight runs the same check before any GPU is
   provisioned), or one computed on another library stack (see *One library stack per store*
   below). Then either resize every time-dimensioned array by one step (an append
   *is* a resize plus a write at the new index) or, when the time value already exists,
   target that index for an in-place overwrite. That makes a resume **idempotent**: a
   crashed assembly re-run lands on the same index instead of appending a duplicate
   timestep. On an overwrite, any
   time-dimensioned array this run does *not* write — `embedding_std` when standard
   deviations are off, say, or the other radar orbit's count — is reset to fill at that
   index, so no stale slice describes the overwritten data.
3. **Phase 2, data.** Fork the session; each worker writes its band's tile slices into every
   output array; the coordinator merges the forks, sets the root attributes (run metadata,
   GeoZarr conventions, `_manifest`, merged `time_windows`, and `inference_stack`, PyTorch and
   CUDA, on the store's first write) and commits once through
   `commit_with_rebase`.
4. **Atomic publish.** Fast-forward `main` to the fully written work-branch tip, guarded by
   `from_snapshot_id` so a concurrent writer to the same store fails loudly, then drop the
   work branch. `main` never observes the half-written state: committing Phase 1 to `main`
   directly would advertise a resized array and a new time coordinate — or, on a fresh
   store, an empty schema — before any worker had written, so a crash in Phase 2 would
   leave `main` serving an all-fill timestep.
5. Delete the staged tiles, unless `cleanup_staging=False`.

#### The global-campaign variant

`writer.assemble_global` skips the banding entirely. One staged 2048-pixel tile is exactly
one output shard (ADR-008 D3), so whole tiles round-robin across workers through
`storage.shard_writer.write_year_shards`. Every shard object is emitted once and **lean**:
all-fill inner chunks are elided, so a fully masked tile costs nothing and an inner chunk
with no valid observation disappears. (Water is a valid surface class as far as the cloud
mask is concerned, so a coastal tile does embed its ocean pixels — the mask selects tiles,
not pixels.) `years_complete` and the per-year run provenance advance in a **second** commit,
after the shards: a crash between the two leaves a year written but unmarked. The zone-fill runner
([`orchestration/runners/zone_fill.py`](../orchestration/runners/zone_fill.py)) drives the
sequence: coverage mask → inference → `assemble_global` → `campaign.tag_zone_year`.

**A targeted update** ([ADR 027](../../../context_docs/decisions/027-targeted-updates.md)) runs the
same sequence over chosen shards of a year that is already filled, with three differences. A shard
whose tile staged nothing is kept, not cleared; in `holes` mode each staged tile is **merged**,
the worker reading the shard already in the store and replacing only its hole pixels, in every
array; and the second commit appends the update's record to the group's `updates` attr instead of
advancing `years_complete` and `runs`. No zone-year tag is created.

**One stack per run, one stack per store** ([ADR 025](../../../context_docs/decisions/025-library-upgrades-ship-on-measured-usability-at-a-store-boundary.md)
rule 2). A run's *stack* is what computed it: model, checkpoint stem, PyTorch and CUDA. Only the
workers know it, since the driver runs the lockfile's CPU build. Two checks hold it, and nothing
else does:

1. **Joining a run.** A run's first write creates `_stack.json` exclusively (a conditional PUT on
   S3, `O_EXCL` on a local disk), and every later write reads it back (`ZarrWriter._join_run`). A
   worker on another stack stops before staging anything and leaves nothing behind, so a run's
   tiles never mix stacks and carry no record of their own. A resume on another checkpoint or
   PyTorch is refused the same way.
2. **Writing a store.** Assembly reads the run's record (`run_stack`) and compares it with the
   store root once (`conventions.assert_stack_matches`: the root's `geoemb:model`, read as v1.1
   when absent, its `checkpoint_id` as a stem, and its `inference_stack`, PyTorch and CUDA). Every
   write passes here: the Prefect flows, a direct `runners.zone_fill` call and the plain runner's
   updates. The first write stamps `inference_stack`, for the global store in a small commit before
   any shard (`shard_writer.claim_root_stack`). A single-area assembly also refuses a record whose
   model or checkpoint differs from its caller's, the ones it labels the store with; the run id
   varies with the checkpoint, so only a reused id can disagree.

There is no override. Moving a store to another stack is a restamp after ADR 025's measurement.
Each fill and campaign also reads the store's model and checkpoint through `store_model_version`
before anything is provisioned, only to fail early.

**The campaign's land mask is not a pixel-resolution area of interest** but a per-zone
*coverage bitmap* (`tile_live_2048`), built from the delivery registry by
`ingest/land_mask.py` and the `build-land-mask-coverage` flow (ADR-010). v1.1 delivery
tiles are entirely land-flagged with roughly a one-cell sea buffer, so the registry listing
*is* the mask: a 2048-pixel tile is live if and only if a land cell's footprint intersects
it. The runner reads one small bitmap in a single GET and selects live tiles by direct
index — one tile is one shard is one coverage tile — rather than doing the per-tile
windowed reads `filter_chunks_by_roi_mask` performs for the single-area flows.

#### Write units vs read units, per layout

The write path and the read path deliberately work at different granularities: what a
writer emits in one go is much larger than what a reader has to fetch.

**The two layouts now share one geometry**, so what differs is the writer and the manifest
split, not the objects. Both use `(1, 256, 256, 128)` inner chunks — full band depth, so the
band axis is never split — inside `(1, 2048, 2048, 128)` shards. That is v1.1's geometry. A v2
store (`SINGLE_V2`, `GLOBAL_V2`) holds `embeddings` band-first, `(1, 16, 2048, 2048)` shards of
`(1, 4, 512, 512)` chunks, with every other array in 512² chunks, all in level group `0`; inference stages its tiles band-first to match, and
assembly reads every axis by name, so neither path reorders a tile
([ADR 031](../../../context_docs/decisions/031-the-v2-store-chunks-the-band-axis-at-16.md)).

```text
                  SINGLE (one area)               GLOBAL (zone group)
─────────────────────────────────────────────────────────────────────────────
S3 object       one 2048² shard, the SAME for both: 8×8 inner chunks of
                256 px at full 128-band depth, plus an index

writer emits    band worker streams tile        shard worker emits whole
                y-slices; partial edge chunks    shard objects, exactly once
                read-modify-write in-fork        (never read-modify-write)

reader fetches  the shard index (one small GET), then ranged-GETs of only
                the overlapped inner chunks — identical either way, and
                ~8.65 MB for one usable point: an 8.39 MB embeddings chunk
                plus the 0.26 MB scales chunk needed to dequantise it

commit rewrites that timestep's manifests only  that year's manifests only
                (assemble opens under            (the same time@1 split,
                 manifest_split time@1)          baked into the repo config)
```

A point read costs the same in both, and the floor is **8.65 MB across two objects**: one
full-depth `embeddings` inner chunk at 8.39 MB, plus the matching `scales` inner chunk at
0.26 MB, because the embeddings are int8 and cannot be dequantised without their scale. That
is the number to design around, not the 128 bytes a single pixel's vector occupies. Reading
raw quantised values and never dequantising them is the only case that costs 8.39 alone.

**Manifest splitting** is the last row. `assemble` opens the repo under
`manifest_split({"time": 1})` — one manifest shard per timestep, so a one-timestep write
rewrites no earlier timestep's index. Time only, because the rule is to split the axis a
single commit is *narrow* along, and an assemble writes one timestep across the full spatial
extent. The global store bakes the same split into its repository config at seeding
(`global_store_config`). On a store that predates the change, the first write under the
block re-shards the touched array in that commit — a one-time migration that leaves old
chunk data untouched — and every commit after it rewrites only what it touches. What a
manifest is, and a diagram, are in
[`docs/single-vs-global.md`](../../../docs/single-vs-global.md#how-the-store-is-laid-out).

**S3 concurrency is not capped.** The repository opens at icechunk's default of 256 and the
forks inherit it through pickling. A per-fork cap used to be divided out of a fleet-wide
budget and floored at 1 on every campaign fill — the value at which icechunk deadlocks, per
`context_docs/assembly/icechunk-max-concurrent-requests-1-deadlock.md`.

**Codecs in the final store.** The quantized int8 embeddings use the zarr default of bytes
plus zstd. The float32 `scales` and, when computed, `embedding_std` use **PCodec**, a
serializer that models the distribution of floating-point values directly and beats
general-purpose compressors on this kind of data. The tradeoff is that PCodec has no partial
decode — reading any slice of a chunk decompresses all of it — which is why the inner chunks
stay at 256 pixels. It composes with the sharding codec (verified by round-trip and fill
tests on partial shards).

#### Reading the output store

On a store at CONUS scale, open it with `chunks=None` for interactive or selective reads:

```python
ds = open_store(store_path, chunks=None)   # or xr.open_zarr(session.store, consolidated=False,
chunks=None) ds.isel(time=0).sel(northing=slice(...), easting=slice(...)).embeddings.values
```

The default chunking builds one Dask task per on-disk chunk. Inner chunks are `(1, 256, 256, 128)`
— full depth, so the band axis is a single chunk — which puts 64 of them in each 2048-pixel shard
and makes the graph `n_time × n_y × n_x` tasks over the 256-pixel grid. At CONUS extent that is
large enough that even a *lazy* `isel` or `sel` runs out of memory while manipulating the graph,
before any data is read. `chunks=None` opens the store zarr-lazy with no graph at all: slicing is
pure metadata, and chunks load only when `.values` is pulled. This is unrelated to manifest
splitting, which bounds commit cost rather than graph size.

#### Assembly telemetry

Both `assemble` and `assemble_global` emit **one machine-readable log line per assembly** —
`ASSEMBLY_SUMMARY: {json}`, the counterpart of the actors' `CHUNK_SUMMARY` — so a slow
assembly can be attributed without re-running it. Each fork worker times its loop into a
`read` phase (fetching staged tiles) and a `write` phase (the raw-zarr assignments), on two
clocks: wall time says how long the phase held the worker, process CPU time says how much of
that was computation, and the difference is time blocked on the object store.

That CPU-versus-wall split is the only honest boundary between compression and upload,
because the two are **fused inside the zarr-to-icechunk write call** — the codec encodes and
the store uploads within one assignment the worker cannot see into. So `write_cpu_s` bounds
the encode cost, `write_s − write_cpu_s` is store wait, and the record says so in-band via
`fused_compress_put`. One field needs care: `bytes` is **logical, uncompressed write
volume**, so it is neither object-store ingress nor egress. Field-by-field meanings live on
`assembly._assembly_summary_line`; keep the keys stable or update the parsers in the same
change.

A global fill also carries **`catch_ups`**, a tally of what
`storage.session_catch_up.catch_up_best_effort` did while the forks were writing — that is the
wrapper `shard_writer` actually calls, and the distinction matters when you are reading the tally:
it returns whatever the inner `catch_up_to_branch` returned **or `failed`**, an outcome the inner
function cannot produce on its own. Trace a `failed` tick to the wrapper, which is where a
catch-up that broke is turned into a lost optimisation rather than a lost fill. It is reported
because a healthy commit looks identical whether the session was kept up to date or simply got
lucky, so the tally is the only evidence the mechanism ran. Read a run of `blocked` ticks as "one
or more writers touched this zone, from the first blocked tick onward" rather than as a count of
collisions: the range checked runs from the session's base to the branch tip, and the base stops
moving once anything is blocking, so one rival commit early in a fill latches every later tick. A
fill in that state is exposed to the stall `context_docs/storage/writing-to-the-global-store.md`
describes.

**The fork phase is watched, and that is the assembly's one backstop.** A daemon thread in
`shard_writer.run_forked` watches the shard counters the workers update in shared memory; if
they stop for `FORK_STALL_TIMEOUT_S` (thirty minutes) it dumps every thread's stack with
`faulthandler`, terminates the pool, and the fill fails normally with its cell
re-dispatched. Alert on `ASSEMBLY FORK PHASE STALLED`. It cannot unwind a coordinator parked
inside icechunk, but the stack dump still fires — and where `CAP_SYS_PTRACE` is denied, that
dump is the only way to get one
(`context_docs/assembly/assembly-wedges-during-fork-phase-2026-09-04.md`).

---

## Performance

The GPU is idle about half the time in a naive pipeline, and almost none of that time is spent
computing — it is waiting for data to cross a memory hierarchy narrower than the compute it feeds.
What closes each source of that idle time, and how much it buys, is in
**[inference-performance.md](../../../docs/inference-performance.md)**.

## Fault tolerance

All fault handling lives in `scheduling.py`. `_process_chunks_work_stealing` owns
the main loop; `ActorPool` encapsulates actor state and lifecycle operations
(replacement, idle retirement, instance-ID resolution).

| Failure mode | Handling |
|---|---|
| Chunk raises exception | Re-queued up to 2 times (`max_chunk_retries`); logged as permanently failed if exhausted |
| Actor dies (OOM, instance loss) | `ActorPool.replace()` spawns a replacement; instance ID of the new node resolved lazily so the main loop isn't stalled |
| >50% of actor slots dead | `ActorPool.replace()` escalates log severity to ERROR / CRITICAL |
| Replacement actor still initialising | `dispatch_idle()` queues work to it anyway — Ray buffers the call until `__init__` completes |
| Idle actor after work drains | `ActorPool.retire_idle()` kills actors idle past `idle_grace_sec` (default 120s), freeing GPU nodes; never drops below the remaining work count, nor below the caller's `floor` |
| Idle fleet while a chained source waits | A source answering `[]` has nothing DELIVERABLE right now, so the fleet WINDS DOWN through the wait — all but one ready actor, the liveness floor — and re-grows through the batch machinery when work arrives, the session staying alive throughout. Deliverable, not merely present: a landed cell the single feeder cannot hand over while it is inside any `CellInputs` call does not hold the fleet. Only where the pool can grow back: the mid-run wind-down is skipped when actor batching is off (`actor_request_batch_size = 0`), since nothing would recreate the retired slots. See `context_docs/inference/the-fleet-and-the-work-source.md` |
| Slots still waiting on placement when work runs out | `ActorPool.retire_initializing()` cancels them after the same idle grace, so the run stops asking AWS for machines it has no work for — never below one READY actor, which is the only thing that can run arriving work |
| Several actors packed on one instance (`num_gpus < 1`) | Retirement kills the actor but terminates the INSTANCE only when no live slot is left on it, so retiring one actor cannot kill a busy sibling or the retained floor actor |
| Chunk stalls (no batch update for 5 min) | `ProgressTracker` detects per-chunk staleness; `_poll_tracker()` aborts once `ActorPool.systemic_stall_threshold` chunks stall simultaneously — a tenth of `fleet_size`, floor 3 |
| Flow cancelled in Prefect UI | `on_cancellation` hook runs `ray down` |

---

## Key configuration (`config.py`)

| Parameter | Default | Notes |
|---|---|---|
| `batch_size` | 7168 | GPU pixels per forward pass within a bucket |
| `num_obs_checkpoints` | `range(8, 257, 8)` | Bucketed sequence-length schedule; pixels binned to nearest checkpoint |
| `s1_orbit` | `"both"` | `"ascending"`, `"descending"`, or `"both"` |
| `model_version` | `"v1.1"` | `"v1.1"` or `"v2-large"`. Selects the architecture, checkpoint, band stats, resampling rule and output width |
| `norm_source` | `"aws"` (v1.1) | Which v1.1 band stats and checkpoint. `"aws"` matches Earth Search pixels, which is the only ingest path there is; `"mpc"` exists for Planetary Computer and is unexercised. Rejected under v2, which has one fixed set |
| `latent_dim` | 192 (v1.1) / 160 (v2) | Encoder base dim; the transformer width is `latent_dim * 4` (must match checkpoint) |
| `representation_dim` | 192 (v1.1) / 128 (v2) | Model output dim; the first 128 are saved to the store |
| `dim_feedforward` | 2048 (v1.1) / 2560 (v2) | Transformer FFN width |
| `max_gpu_workers` | 500 | Ray autoscaler ceiling |

**Architecture params** (`nhead`, `num_encoder_layers`, `dim_feedforward`, etc.) **must match
the checkpoint**. They are per-model defaults (each record's `arch`): selecting `"v2-large"`
replaces every field still at its v1.1 default with v2's value, and rejects a conflicting
explicit one. See `models/README.md` before touching them.

---

## Model architecture constraint

`models/` is ported from upstream Tessera and must stay in sync with the checkpoints. Do
**not** change layer dimensions, activations, or the forward pass unless you are also
retraining.

`models/builder.py` dispatches on the model's `generation`. The two architectures side by side, their
checkpoint loaders, and the porting rules are in [`models/README.md`](models/README.md); v2
Large's throughput against v1.1 is §7 of
[`inference-on-gpus.md`](../../../context_docs/inference/inference-on-gpus.md).

**Staging the v2 checkpoint.** It is published on Hugging Face as `geotessera/TESSERA-V-2.0-2B-L`
(`ckpt/student_large.pt`). The Prefect flow reads it as `v2_student_large.pt` from the model
directory the v1.1 checkpoints use, `{inputs}/models/`, so it must be staged there under that
name. The plain runner can instead take its URL as `checkpoint_url`, as the quickstart does for
v1.1. A store records the checkpoint's file name as its model identity (`checkpoint_id`), so append
to a store from the same source that built it: the staged copy and the Hugging Face file have
different names, and the append check refuses the mix.

**Which model a run uses** is decided once, from a `ModelFamily` record per model; for a global
store, it is the model the store was seeded for. See
[One record per model](models/README.md#one-record-per-model).

---

## Provenance

Several modules are ported from the original `tessera_infer` repository:

| File | Ported from | Changes |
|---|---|---|
| `sampling.py` | `tessera_infer/src/multi_tile_infer.py`; v2's `tessera_infer_v2/student/infer.py` | v1.1 bucketed deterministic sampling (replaces random repeat-averaging). `build_resample_indices_v2` ports v2's `_pad_pattern`. |
| `inference.py` | `tessera_infer` process_tile logic | v1.1 bucket loop with prefetch thread; removes repeat/averaging path. Serves both encoders unchanged. |
| `models/` | `tessera_infer/src/models/` (v1.1); `geotessera/TESSERA-V-2.0-2B-L` `model.py` (v2 Large) | See `models/README.md`. MLP `dim_reducer`, encoder-only checkpoint loading; `student_v2.py` holds the v2 student blocks. |

New code (not ported):

| File | Purpose |
|---|---|
| `config.py` | `InferenceConfig` dataclass with band statistics and architecture defaults |
| `chunk_spec.py` | Spatial chunk grid enumeration, mosaic-agnostic |
| `runner.py` | `run_inference` — the domain-pure end-to-end run: create actors, dispatch tiles, tear down |
| `read_plan.py` | The strip, crop and prefetch arithmetic on its own, with no Ray, torch or actor state |
| `data_loading.py` | Icechunk/Zarr loader with 3-phase selective S2 timestep loading |
| `dataset.py` | Valid-pixel filtering and lazy per-batch indexing |
| `quantization.py` | Int8 quantization with per-pixel scale factors and dequantization |
| `assembly.py` | Staged Zarr writes + raw-zarr fork/merge assembly into Icechunk (single-ROI + global modes) |
| `provenance.py` | The actor's half of the provenance record: source-index pieces read beside the masks, stitched per shard-date and staged |
| `provenance_publish.py` | Publishing a run's provenance record beside the registry, and its checks, beside the cell's shard write |
| `actors.py` | Ray actor wrapping the full per-chunk pipeline |
| `scheduling.py` | Work-stealing scheduler (`_process_chunks_work_stealing`) and `ActorPool` — manages dispatch, actor replacement, idle retirement, and tracker polling |
| `progress.py` | Lightweight Ray actor (`num_cpus=0`) polled by the flow runner every 60s for batch-level progress and 5-minute stall detection |

---

## Accessing the Ray dashboard

Inference runs a Ray cluster whose head node is an EC2 instance in a private subnet.
`_log_ray_dashboard_ssm_command` (in `providers/aws/ray.py`) logs a ready-to-paste command
once the head is up, with the instance ID and region already filled in:

```bash
# INSTANCE_ID is the head node — tagged ray-node-type=head
aws ssm start-session \
  --target ${INSTANCE_ID} \
  --document-name AWS-StartPortForwardingSession \
  --region <aws-region> \
  --parameters '{"portNumber":["8265"],"localPortNumber":["8265"]}'
```

Then open http://localhost:8265 in your browser.

That tunnel uses `AWS-StartPortForwardingSession`, which forwards a port on the target
itself. The `AWS-StartPortForwardingSessionToRemoteHost` variant is for hosts reachable
*from* the target (RDS, an internal load balancer); current SSM agents refuse loopback
destinations for it and fail with `Forwarding to IP address localhost is forbidden`.

It needs the [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html) (`brew install session-manager-plugin`).

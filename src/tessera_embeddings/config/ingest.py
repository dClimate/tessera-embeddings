"""Configuration for the satellite data ingestion pipeline."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator
from zarr.codecs import BloscCodec

from tessera_embeddings.config.code_identity import source_identity
from tessera_embeddings.config.providers import S2_L2A_SOURCES

#: Source whose change alters which dates and pixels a MOSAIC holds.
#:
#: Seeded with the two leg entry points; the import closure pulls in what they delegate to —
#: catalogue query, solar-day normalisation, duplicate-copy choice, OPERA granule filter,
#: validity gate — so it cannot go stale the next time one of them takes a new import.
#:
#: Deliberately NOT the whole ``ingest`` package: ``land_mask`` decides which tiles are live
#: rather than what a mosaic contains, and is fingerprinted separately as ``coverage_sha256``;
#: including it would make a mask rebuild look like an ingest code change.
_MOSAIC_CONTENT_SOURCES: tuple[str, ...] = ("ingest/s1_roi.py", "ingest/s2_roi.py")

#: The provenance record's version, stamped on a mosaic's ingest manifest when the ingest runs with
#: ``provenance`` on. Its absence means the mosaic was built without the record; the manifest
#: refuses to resume a store under the other setting (``IngestManifest.provenance_version``).
PROVENANCE_VERSION = 1

#: A provenance mosaic's per-slot granule list: one JSON array per time slot naming the day's
#: granules in fusion order, then the copies dropped before the fuse, written in the same commit as
#: the slot's pixels.
GRANULES_ARRAY = "granules"

#: A granule list entry's ``status``: fused into the slot, or dropped before the fuse as a losing
#: duplicate, as a copy that would not read and was replaced by another, or as a radar granule whose
#: catalogue entry lacks its VV or VH file.
FUSED, DUPLICATE, UNREADABLE, MISSING_BANDS = "fused", "duplicate", "unreadable", "missing_bands"

#: The status of every copy of a day the ingest skipped whole, beyond ``UNREADABLE``: too little clear
#: ground for the coverage gate, or no single offset correction fitting the day's images.
LOW_COVERAGE, PRODUCER_CONFLICT = "low_coverage", "producer_conflict"

#: A mosaic's record of the days its ingest skipped whole: the solar days, and each one's granule
#: list in the shape ``GRANULES_ARRAY`` holds for a written day. Neither is on the time axis.
SKIPPED_DAYS_ARRAY, SKIPPED_GRANULES_ARRAY = "skipped_days", "skipped_granules"

#: Item property: why the ingest dropped this copy before the fuse, its granule list entry's ``status``.
DROPPED = "tessera:dropped"

#: Item property: the asset links as the catalogue published them, stamped where an item is built,
#: before anything rewrites them for reading (S3 URIs, or signed CloudFront URLs whose query string
#: is a credential). The granule list records these, never the rewritten ones.
CATALOG_ASSETS = "tessera:catalog_assets"

#: A provenance mosaic's per-pixel source index: the fusion position plus one of the granule that
#: supplied the pixel, 0 where none had data. ``uint16`` because a day's fusion order is zone-wide.
SOURCE_INDEX_VAR = "source_index"


# jscpd:ignore-start: same shape as inference_code_identity; each fingerprints its own sources
def ingest_code_identity() -> str:
    """Fingerprint of the code that decides a mosaic's CONTENT.

    Recorded in each mosaic store's :class:`~tessera_embeddings.storage.manifest.
    IngestManifest` on its first commit and re-validated on every later batch write, which is
    what makes resuming an interrupted store safe: appending dates produced by different code —
    a different duplicate-copy preference, validity gate or query — would leave one mosaic built
    two ways under a single fingerprint.

    Checked on APPEND, not on the completion marker. In the marker it would declare every
    finished mosaic stale on any ingest change, and there are petabytes of them; on the append it
    only ever rejects work that was already incomplete.
    """
    # jscpd:ignore-end
    return source_identity(_MOSAIC_CONTENT_SOURCES, "ingcode")


# Spatial chunk size for storage (written at ingest). 4096 aligns with the embedding store's
# 2048-px shard grid: one ingest chunk is exactly 2x2 shards (and 16x16 of the 256-px inner
# chunks). Both pipelines read the same 2048-px tile (config.inference.INFERENCE_CHUNK_SIZE), so
# the chain divides evenly end to end — 4096 ingest chunk -> 2048 inference tile -> 2048 output
# shard -> 256 inner chunk, no rechunk at any hop — while still exceeding the inference read-tile
# size to keep the satellite-ingest Dask graph small. Inference reads sub-tiles via .oindex and
# imposes no alignment requirement of its own; the alignment is what makes every read
# whole-object rather than partial.
#
# Older 4000-px stores stay readable, but appending to one under this config is rejected by the
# RoiManifest chunk-size check (structural-param mismatch) — finish such a campaign on its own
# config, or re-ingest.
INGEST_CHUNK_SIZE = 4096

INGEST_CHUNKS = {"time": 1, "northing": INGEST_CHUNK_SIZE, "easting": INGEST_CHUNK_SIZE}

# How the imagery mosaics are compressed: Blosc-LZ4 with byte shuffle, in place of zarr's default zstd. Inference reads
# each mosaic chunk whole for every strip of a tile, so decode speed is what costs; on real Iowa uint16 chunks this is
# 6% smaller than zstd, decompresses 2.6x and compresses 4.8x faster, and makes a strip read through icechunk 20-30%
# faster. Lossless, so every value reads back identical. The codec is fixed per array at creation, so a store keeps
# the one it was created with; mosaics are deleted after each fill, so nothing needs migrating.
INGEST_COMPRESSORS = (BloscCodec(cname="lz4", clevel=5, shuffle="shuffle"),)

# The mosaics are sharded: each INGEST_CHUNKS block stays one stored object and the unit ingest writes (the shard),
# split inside into inner chunks of 512 rows by one 2048-px inference tile (config.inference.INFERENCE_CHUNK_SIZE).
# A reader decodes only the inner chunks it touches, so an inference strip of one tile no longer decompresses the whole
# 4096-px block of every band and date. 512 rows rather than 256: strips read as fast and with as little memory, at
# 1.1-1.6x the unsharded S3 read requests rather than 1.6-2.4x (each inner chunk is its own ranged request). Writes
# stay whole-shard because ingest writes block-aligned windows, which is what keeps sharding cheap to write: ADR 008
# measured unaligned shard writes as read-modify-write, 2.8x slower.
INGEST_INNER_CHUNKS = {"time": 1, "northing": 512, "easting": 2048}


def mosaic_chunk_layout(write_unit: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    """``(chunks, shards)`` for a ``(time, northing, easting)`` mosaic array written in *write_unit* blocks.

    The write unit becomes the shard, holding ``INGEST_INNER_CHUNKS``, when the inner chunk tiles it exactly.
    Otherwise — a grid smaller than one block, or a small test grid — the array is unsharded, chunked by the write
    unit, as before.
    """
    inner = (INGEST_INNER_CHUNKS["time"], INGEST_INNER_CHUNKS["northing"], INGEST_INNER_CHUNKS["easting"])
    if tuple(write_unit) != inner and all(w % i == 0 for w, i in zip(write_unit, inner, strict=True)):
        return inner, tuple(write_unit)
    return tuple(write_unit), None


# The load side deliberately uses the SAME block size as the store: fewer, larger read tasks cap
# a date's parallel width at blocks x bands, starving any fleet wider than that, and that width
# cost is paid on every compact ROI while the graph-size saving only binds on the densest zones
# at wide fleets. Do not reintroduce a load/store split without re-reading
# context_docs/ingest/campaign-ingest-measurements.md §3.5 and its 2026-07-27 correction.

# Manifest sharding for the campaign mosaics. Without it every commit rewrites the whole array
# manifest, so bytes rewritten grow with the number of dates already written — the shape that
# makes a zone-YEAR disproportionately worse than a month.
#
# TIME ONLY, and that is load-bearing. One commit is one DATE, and a date writes every live
# window — essentially the whole live area — so spatial shards cannot localise a commit; all they
# add is object count. A 4x4 split on a 6-degree zone rewrites ~4,000 tiny manifest objects per
# commit instead of ~14, and those PUT latencies cost far more than the bytes saved (measured: a
# 30-50% regression, context_docs/ingest/campaign-ingest-measurements.md). A time split
# rewrites only the dates sharing its shard rather than every date so far.
#
# Size trades write cost against read cost: smaller shards rewrite less per commit but a reader
# spanning a long window opens more of them. 8 caps the rewrite at eight dates' references while
# keeping a year to ~32 shards.
INGEST_MANIFEST_SPLIT = {"time": 8}

# S2 per-solar-day keep threshold for the GLOBAL CAMPAIGN ingest path, as a PERCENT of ROI pixels
# that must be valid (cloud-screened) to keep a solar day. Same percent scale as
# ingest/roi_processing.py's same-named constant, but tuned to 0.1% because a whole-zone ROI is
# mostly ocean/edge — the single-ROI default of 5% would drop nearly every date. The duplicate
# constants should eventually be unified under one name with per-path defaults.
DEFAULT_MIN_VALID_COVERAGE = 0.1

# The most dates one S2 commit holds. Sparse dates reach it; a dense date fills a batch alone. Provisional: neither it
# nor the block budget it goes with (ingest.s2_roi.BATCH_BLOCKS_PER_PROCESS) has been swept.
AUTO_BATCH_DATES = 16

# Processes that do the work of one 4-vCPU Fargate worker. Phase 0 matched 60 workers with 192 vCPUs of Graviton5 at 1.5
# processes each, and the plan gives a dense S2 leg 120 vCPUs, so 180 processes for its 60 workers. Untested at that
# reservation (context_docs/ingest/campaign-ingest-measurements.md §17).
_PROCESSES_PER_WORKER = 3
# As many as were measured to help on one 192-vCPU box; 384 was no faster.
_PROCESSES_CAP = 288


def pool_processes(workers: int) -> int:
    """The worker processes for a leg sized as ``workers`` Dask workers."""
    return min(workers * _PROCESSES_PER_WORKER, _PROCESSES_CAP)


class IngestSettings(BaseModel):
    """Shared ingest tuning knobs, grouped for Prefect flow signatures.

    One model consumed by every campaign flow that carries ingest tuning — ``ingest-zone-year``
    (which fans the values out to the base S1/S2 ingest flows), ``run-global-campaign`` and
    ``fill-zones-sequential`` — so the knobs stay one nested object in dispatch parameter dicts
    and render as one collapsible group in the Prefect UI instead of four flat copies per
    signature.

    Defaults are campaign-scale. The single-ROI path (``tessera-full-pipeline`` and the base
    ingest flows) keeps its own flat knobs: its worker bounds are ``None``-means-auto-size from
    ROI chunk count and its coverage default is 5% against the campaign's 0.1% (see
    :data:`DEFAULT_MIN_VALID_COVERAGE`), so adopting this model there first requires reconciling
    those defaults.
    """

    # Dask worker bounds for one (zone, year) ingest.
    #
    # ``max_workers`` is the S2 fleet's width and what the campaign's cost model is denominated
    # in: at 60, an S2 fleet plus both S1 orbits comes to the per-cell vCPU figure every quota ask
    # and wall-clock forecast is built from. Keep this and that figure in step — changing one
    # alone silently invalidates the other.
    #
    # ``min_workers`` defaults to None meaning **follow the derived width**, i.e. a fixed-size
    # fleet. A floor of 1 lets ``cluster.adapt`` retire workers in every inter-date gap and
    # relaunch them cold into the next write, costing a material share of the width being paid
    # for: Fargate boot latency lands inside writes, and each new worker starts with cold
    # GDAL/HTTP caches. Adaptivity buys nothing to offset that, because these fleets are busy for
    # essentially the whole run — there is no idle stretch for a lower floor to reclaim. Set a
    # floor below the derived width only for a fleet that genuinely idles. Measurements:
    # context_docs/ingest/campaign-ingest-measurements.md.
    min_workers: int | None = Field(default=None, ge=1)
    max_workers: int = Field(default=60, ge=1)
    # Each S1 orbit's fleet width as a FRACTION of the S2 fleet's, because S1's work is a fixed
    # fraction of S2's rather than a fixed size: measured at 15.5-18.1% of S2 across a 13x span of
    # zone density, so one ratio holds where an absolute count would not. An absolute count would
    # also break the chunk-scaled sizing below it — a sparse zone scales S2 down toward the floor,
    # and a fixed S1 width could then exceed S2's. Sized so S1 finishes comfortably INSIDE S2's
    # runtime; S1 must never become the cell's critical path, which would extend every cell while
    # wasting the headroom the ratio buys. Calibration and the margin behind the number are in
    # context_docs; re-derive it against runs if S1's per-date cost changes.
    s1_worker_fraction: float = Field(default=0.22, gt=0.0, le=1.0)
    # S2 per-solar-day keep threshold (PERCENT, so 0-100; see DEFAULT_MIN_VALID_COVERAGE).
    # Bounded, not just typed, and gt=0 rather than ge=0: the gate is
    # `coverage >= min_valid_coverage`, so a zero or negative threshold admits a date with NO
    # valid pixels, whose timestamp then counts toward the month-presence gate and lets an
    # entirely empty year be filled and permanently tagged complete. Zero is not "keep
    # everything" here, it is "keep things that are not there". Above 100 nothing is ever kept.
    min_valid_coverage: float = Field(default=DEFAULT_MIN_VALID_COVERAGE, gt=0.0, le=100.0)
    # S1 CMR query batch window, in days. Must be >= 1: the S1 loop advances batch_start by this
    # much, so 0 never advances (an ingest cluster billing forever) and a negative walks it back.
    batch_days: int = Field(default=30, ge=1)
    # How many times ingest-zone-year will dispatch a single LEG (optical, or one radar orbit)
    # before giving up on it; 1 disables retrying. Safe because a re-dispatch RESUMES — committed
    # dates are skipped, not rewritten — so the cost is only the work actually lost, and the
    # alternative leaves a mosaic incomplete until a human notices. Failures a re-dispatch cannot
    # fix are excluded by CLASS (``_NON_RETRYABLE_LEG_MARKERS`` in the flow), not by count. This
    # counts ATTEMPTS only; the elapsed-time bound in the same loop is ``max_leg_wall_clock_s``.
    max_leg_attempts: int = Field(default=3, ge=1)
    # Wall-clock budget, in seconds, for ONE leg's retry loop — the only ELAPSED-time bound in
    # the retry stack; every other layer counts attempts. Anchored at the leg's own first
    # dispatch, so one leg's slow retries cannot spend a sibling's budget, and checked only when
    # deciding to START another attempt, so a slow-but-succeeding leg never trips it (the loop's
    # true worst case is this deadline plus one final attempt). Failing here costs latency, not
    # work: the cell returns to the campaign work list and resumes from its committed dates,
    # Icechunk having committed each date's time slot atomically with its pixels. 6 h clears three
    # legs of a slow dense cell plus expansive backoff while still releasing a pathological cell's
    # campaign slot promptly. Calibrate against measured leg durations in
    # context_docs/ingest/source-read-failures.md.
    max_leg_wall_clock_s: int = Field(default=6 * 3600, ge=1)
    # Base delay, in seconds, before re-dispatching a failed leg. Doubles per attempt, capped at
    # four times this value. The legs retry INDEPENDENTLY, so nothing else spaces a retry.
    #
    # Deliberately SHORT. A retry resumes from the dates already committed, so it costs only the
    # work actually lost, and the campaign's throughput is bounded by legs landing — a long
    # backoff idles a GPU fleet waiting on a mosaic. All the delay buys is telling a momentary
    # source refusal from a structural one, which for a CATALOGUE query does not take minutes (for
    # object reads it does — that is `leg_refusal_backoff_s` below). A failure that is
    # deterministic in the input is excluded by CLASS (``_NON_RETRYABLE_LEG_MARKERS``) and never
    # waits at all.
    leg_retry_backoff_s: int = Field(default=30, ge=0)
    # Delay before re-dispatching a leg the SOURCE PROVIDER refused reads to, in seconds. 0 falls
    # back to `leg_retry_backoff_s`. Doubled and capped exactly as that one is.
    #
    # LONG deliberately, where that one is short deliberately, because deciding
    # structural-versus-momentary for OBJECT READS takes minutes: ASF refused radar reads for
    # about six minutes on 2026-08-24 and roughly thirteen on 2026-08-21, and both times the
    # re-dispatches walked straight back into a source still refusing and spent the whole attempt
    # budget in two minutes. A failed leg has released its Dask fleet, so waiting here costs
    # latency and nothing else, where the same patience spent inside the leg holds hundreds of
    # vCPU idle — this is the cheap place to be patient. Applies to ONE class, recognised by
    # `errors.ProviderRefusedReadsError` reaching the leg's failure detail; every other failure
    # keeps the short backoff.
    leg_refusal_backoff_s: int = Field(default=600, ge=0)
    # Seconds of extra wall clock a leg EARNS by committing dates, each time
    # `max_leg_wall_clock_s` would otherwise refuse its next attempt. 0 turns it off, restoring
    # the plain deadline exactly.
    #
    # The deadline bounds PATIENCE — wall clock a leg spends not getting anywhere — but counted
    # from the first dispatch it also charges a leg for the productive work of every prior
    # attempt, refusing a leg that committed steadily for hours then hit a transient failure the
    # attempt that would have resumed from those hours. A leg whose store has GAINED DATES is not
    # the cell the deadline was written for: it resumes from what it committed, so its next
    # attempt starts further along and the campaign slot it holds is buying something.
    #
    # Bounded by construction rather than by a second lever, and both bounds carry weight: a grant
    # costs this fixed amount, and each has to be PAID FOR by dates committed since the previous
    # grant, so a store that stops growing stops earning them. Payment limits the pay-out rate —
    # only a RUNNING leg commits, and an extension is only ever asked for after an attempt has
    # failed, so at most one grant per attempt can be paid for however often it is asked. Ceiling
    # `max_leg_wall_clock_s + (max_leg_attempts - 1) * this`; a leg that commits nothing never
    # leaves `max_leg_wall_clock_s`. Sized as a rung of patience rather than a whole extra leg:
    # a grant covers the backoff plus the START of one more attempt, since a running leg is never
    # judged against the deadline at all.
    leg_progress_extension_s: int = Field(default=3600, ge=0)
    # Width, in seconds, of the window each ingest leg spreads its FIRST dispatch over. 0 is off.
    #
    # A campaign starts every cell it has slots for at once, and each leg then spends about the
    # same time provisioning before its first catalogue request, so the fleet arrives at the
    # catalogue in phase — a burst whose instantaneous rate a source can refuse even though every
    # individual request is one it serves happily. A campaign resuming from committed dates never
    # shows this, its cells being already at random phases; a run from a clean store has no such
    # spread and has to be given one.
    #
    # The offset is DERIVED from the leg's identity rather than drawn at random, so it is
    # reproducible inside a worker and a test can assert it. Legs are staggered, not serialised,
    # and only the first attempt is offset — a retry is already spread by `leg_retry_backoff_s`
    # and by whenever the failure landed. The WINDOW is configured rather than the spacing because
    # a leg cannot know how many others are running; legs sharing it land roughly
    # `leg_stagger_window_s / n` apart. Sized for the campaign's ordinary width — widen it if the
    # fleet grows. It addresses the opening peak ONLY, not a leg that starts a new catalogue
    # window mid-run, and is paid as latency on every first dispatch, not only on a cold start:
    # context_docs/ingest/source-read-failures.md.
    leg_stagger_window_s: int = Field(default=600, ge=0)
    # Optional base URI (an fsspec target, e.g. s3://.../perf/) for capturing a Dask
    # ``distributed.performance_report`` per child ingest. None = off, so normal runs pay nothing;
    # set it only on a probe rung. ingest-zone-year composes a unique per-child filename
    # (``s2.html``, ``s1-<orbit>.html``) under it.
    perf_report_uri: str | None = None
    # Write the provenance record into every mosaic: each date's granule list and a per-pixel
    # source index, from which assembly publishes `provenance/` beside the registry. On by
    # default: these settings drive only the global store's flows, whose store is published, and a
    # default here survives a dispatch that passes other ingest settings, which a registered value
    # would not. The single-area ingest flows keep their own switch, off. A targeted update to the
    # v1.1 store passes False: v1.1 publishes no record. A mosaic records the
    # setting and refuses a resume under the other one:
    # context_docs/storage/registry-provenance-plan.md §4.
    provenance: bool = True
    # Which Sentinel-2 source each named calendar year reads, as {year: [provider, collection]}
    # (e.g. {2017: ["planetary-computer", "sentinel-2-l2a"]}). Years not named read the default
    # table, `config.providers.S2_SOURCE_BY_PERIOD`. A mosaic records the source it was built from
    # and a resume keeps it; naming a different one for a year already begun is refused (ADR 045).
    s2_sources: dict[int, tuple[str, str]] | None = None

    @model_validator(mode="after")
    def _worker_bounds_ordered(self) -> IngestSettings:
        """Reject max_workers < min_workers.

        The cropped path's fleet sizing clamps into ``[max(min_workers, floor), max_workers]``, so
        inverted bounds make the floor win and the derived cap silently EXCEEDS the configured
        maximum — the one number an operator sets to bound spend. The uncropped path just hands
        the provider a nonsense range. Cheaper to refuse the config than reconcile it downstream.
        """
        if self.min_workers is not None and self.max_workers < self.min_workers:
            raise ValueError(
                f"max_workers ({self.max_workers}) is below min_workers ({self.min_workers}); "
                "the worker bounds must be orderable."
            )
        return self

    @model_validator(mode="after")
    def _s2_sources_known(self) -> IngestSettings:
        """Refuse a source that is not Sentinel-2 L2A at run start, before any fleet is launched for it."""
        for year, (provider, collection) in (self.s2_sources or {}).items():
            if (provider, collection) not in S2_L2A_SOURCES:
                raise ValueError(f"s2_sources[{year}]: {provider!r}/{collection!r} is not a Sentinel-2 L2A source")
        return self

    def floor_for(self, derived_max: int) -> int:
        """The fleet's minimum, given the width actually derived for one leg.

        ``None`` means follow the derived width, which is what makes a fleet fixed-size. It
        resolves against the DERIVED max rather than ``max_workers`` because each leg gets its own
        width — a sparse zone's S2 fleet is clamped below the configured maximum, and each S1
        orbit is a fraction of S2 — so resolving against the configured value would ask for more
        workers than the leg was sized for and never reach its own minimum.
        """
        return derived_max if self.min_workers is None else min(self.min_workers, derived_max)

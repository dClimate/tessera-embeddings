"""Sentinel-2 L2A reflectance ingestion for ROI-based regions.

Orchestrator-unaware: no Prefect imports, no ``get_run_logger``, no ``get_client``. Callers
supply a connected :class:`dask.distributed.Client` and a logger.

1. Read ROI metadata + mask and total its pixels for the coverage denominator. Lazy and
   totalled over the live windows only — the coverage ratio is cropped on BOTH sides, giving
   identical numbers because the mask is False outside them, and neither the mask nor
   ``any_valid`` is persisted, so no full-extent array is ever materialised.
2. Query STAC for the full date range; reduce duplicate items to one copy per tile-date
   (newest reprocessing preferred — see ``ingest.duplicates``), then sort clearest-first,
   which is the order the loader's fuser keeps.
3. Group items by ``solar_day``.
4. For each day:

   * Phase 1 — load only SCL, compute coverage from the same ``solar_day`` mosaic; reject
     days below ``min_valid_coverage``.
   * Phase 2 — load all bands, mask invalid pixels via the Phase 1 ``any_valid`` mask, apply
     the ROI mask, write the date's live windows via
     :func:`tessera_embeddings.storage.zarr_store.write_day_windows` with a narrow tenacity
     retry on transient GDAL errors. Past that retry, a source object that will never read —
     corrupt, or never published — steps DOWN to the tile-date's next catalogue copy; when
     every copy has failed the date is skipped and the loss logged.

Step 4 is split into a prepare half and a write half so ``pipeline_dates`` can overlap one
date's preparation with the previous date's write, and so ``batch_dates`` can compute several
dates' writes as one graph (one commit per BATCH — see ``storage.zarr_store.write_days_windows``
for why that unit is forced). Writes stay in date order under every mode.
"""

from __future__ import annotations

import logging
import math
import operator
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import reduce
from typing import Any, cast, final

import dask.array as da
import dask.distributed
import numpy as np
import xarray as xr

from tessera_embeddings.config.ingest import (
    AUTO_BATCH_DATES,
    INGEST_CHUNK_SIZE,
    INGEST_CHUNKS,
    SOURCE_INDEX_VAR,
)
from tessera_embeddings.config.providers import PROVIDERS, S2Source
from tessera_embeddings.config.satellites import S2_SCL_INVALID_CLASSES
from tessera_embeddings.ingest._pipeline import pipelined
from tessera_embeddings.ingest.asset_locations import Harmonisation
from tessera_embeddings.ingest.duplicates import (
    copies_label,
    is_unreadable_source,
    item_tile,
    log_duplicate_selection,
    select_preferred_duplicates,
    step_down_copies,
)
from tessera_embeddings.ingest.live_windows import run_live_windows, windows_for_date
from tessera_embeddings.ingest.loader_failures import (
    collect_aborted_hrefs,
    implicated_items,
    implicated_tile_dates,
    install_capture_everywhere,
    label_objects,
)
from tessera_embeddings.ingest.provenance import SkippedDays, day_granules, mark_duplicates, mark_stepped_down
from tessera_embeddings.ingest.roi import (
    read_roi_mask,
    read_roi_metadata,
)
from tessera_embeddings.ingest.roi_processing import (
    DEFAULT_MIN_VALID_COVERAGE,
    read_failure_context,
    source_read_retrying,
)
from tessera_embeddings.ingest.solar_days import (
    normalize_to_solar_day,
    owned_items,
    resume_window_start,
    solar_grouping_longitude,
    validated_window,
    whole_window_range,
)
from tessera_embeddings.ingest.stac import (
    HeterogeneousProducerError,
    collection_harmonisation,
    extract_baselines,
    group_items_by_date,
    load_stac_items,
    query_stac_items,
    s2_source_for_window,
    selection_read_keys,
    solar_day_sort_key,
    stream_stac_months,
)
from tessera_embeddings.storage.manifest import IngestManifest
from tessera_embeddings.storage.zarr_store import (
    StorageOptions,
    get_existing_dates,
    get_root_attr,
    record_assessed_window,
    resolve_storage_options,
    store_write_retrying,
    write_day_windows,
    write_days_windows,
)

logger = logging.getLogger(__name__)

#: Assets this ingest loads beyond the collection's primary bands.
#:
#: Named in ONE place because it reaches two very different calls: the loader, which reads SCL to
#: build the cloud mask, and the STAC query, which prunes assets off each item before the loader
#: runs (``stac._loadable_assets``). The query keeps ``scl`` on its own only for collections
#: configured ``has_scl=True``; a collection without that flag drops the asset at query time and
#: the load then fails on a band that was there in the catalogue. Passing the same tuple to both
#: is what makes the two agree.
_LOADED_EXTRA_BANDS = ["scl"]


def _known_harmonisation(provider: str, collection: str) -> Harmonisation | None:
    """The producer state this driver's collection settles, for duplicate selection to rank on.

    Paired with :func:`_read_asset_keys` and load-bearing where that returns nothing: without it a
    collection whose asset keys cannot be inspected reports every copy's producer as undecidable,
    and a spare that WILL refuse its date is offered to the fallback ladder — which recovers from a
    read failure but not from a refusal, so reaching that rung aborts the ingest.
    """
    return collection_harmonisation(PROVIDERS[provider].collections[collection])


def _read_asset_keys(provider: str, collection: str) -> tuple[str, ...]:
    """The assets this driver's loads request, for duplicate selection to judge readability over.

    This driver's extra bands applied to the shared rule — see
    :func:`~tessera_embeddings.ingest.stac.selection_read_keys` for why the answer can be empty.
    """
    return selection_read_keys(PROVIDERS[provider].collections[collection], _LOADED_EXTRA_BANDS)


@final
@dataclass(frozen=True)
class IngestResult:
    """Return value from :func:`ingest_s2_roi_reflectance`.

    Task shells convert it back to a dict via ``dataclasses.asdict()`` at the Prefect boundary.

    Attributes:
        roi_path: Echo of the input ``roi_zarr_path`` for caller bookkeeping.
        status: ``"success"`` if at least one date was written, otherwise ``"skipped"``.
        dates_processed: Number of dates whose reflectance was written.
        dates_filtered_coverage: Number of dates rejected by the SCL-based coverage filter. ONLY
            that — a date lost for any other reason is counted under its own field, or the two
            become indistinguishable in the one place a caller looks.
        dates_refused_producer_conflict: Number of dates refused because no single BOA-offset
            decision fits the day. Deliberate losses, not coverage rejections, and counted
            separately because the remedy differs: no retry or fallback copy addresses one.
    """

    roi_path: str
    status: str
    dates_processed: int
    dates_filtered_coverage: int
    dates_refused_producer_conflict: int = 0


def _sum_over_windows(mask: da.Array, windows: list[tuple[int, int, int, int]]) -> da.Array:
    """Total a full-extent ROI mask over its live windows only.

    Equal to the full-extent sum because the mask is False outside every window,
    and free of double counting because row-band windows are chunk-disjoint. An
    empty window list yields 0 (an all-ocean ROI has no live pixels).
    """
    parts = [mask[y0:y1, x0:x1].sum() for y0, y1, x0, x1 in windows]
    return reduce(operator.add, parts) if parts else da.zeros((), dtype="int64")


def _coverage_from_scl(
    scl_2d: xr.DataArray,
    roi_mask: da.Array,
    roi_pixel_count: int,
    min_valid_coverage: float,
    client: dask.distributed.Client,
    windows: list[tuple[int, int, int, int]] | None = None,
) -> tuple[bool, xr.DataArray | None]:
    """Decide whether a date passes coverage, from an ALREADY-LOADED SCL slice.

    Takes the SCL array rather than loading it so the gate and the write share one
    ``odc.stac.load`` graph: SCL is one of the written bands, so loading it separately costs a
    second graph build in the driver and a second read of the same data for no information.

    Both sides of the coverage ratio must be cropped together or every percentage is skewed:
    under ``windows`` the numerator reduces over the windows only, which equals the full-extent
    count because the mask is False outside them and row bands are chunk-disjoint. The ingest
    passes ONE DATE's footprint windows, a subset of the run's, so the count further rests on no
    valid pixel lying outside that footprint (``live_windows.footprint_grid``). ``any_valid``
    stays LAZY there — materialising it would defeat the cropping, and the write pulls only
    window slices of it.

    Returns:
        ``(passes, any_valid)``; ``any_valid`` is ``None`` when the date fails.
    """
    # An ROI with no live pixel at all — an all-ocean mask yields no live window and so a zero
    # denominator (see _sum_over_windows). No date can have coverage of nothing, so fail the date
    # rather than divide: the campaign screens these out with zone_has_live_tiles, but the public
    # ROI path has no such preflight.
    if roi_pixel_count == 0:
        return (False, None)

    invalid_classes = np.array(sorted(S2_SCL_INVALID_CLASSES), dtype=scl_2d.dtype)
    # Element-wise, not `DataArray.isin`: dask builds that as a reduction over a shared constant
    # array, which blocks fusion, so this way the gate and the mask fuse to one task per chunk.
    any_valid = xr.apply_ufunc(
        np.isin,
        scl_2d,
        kwargs={"test_elements": invalid_classes, "invert": True},
        dask="parallelized",
        output_dtypes=[bool],
    )

    if windows is not None:
        masked = any_valid & roi_mask
        parts = [masked.isel(northing=slice(y0, y1), easting=slice(x0, x1)).sum() for y0, y1, x0, x1 in windows]
        # Submitted through the client explicitly rather than by a bare .compute(): the gate runs
        # off the driver thread under date pipelining, and this reduce must go to the caller's
        # scheduler, not whichever one dask's default resolution finds from the current thread.
        valid_count_val = int(client.compute(reduce(operator.add, parts)).result()) if parts else 0
    else:
        valid_count = (any_valid & roi_mask).sum()
        any_valid, valid_count = client.persist([any_valid, valid_count])
        valid_count_val = valid_count.compute().item()

    passes = float(100.0 * valid_count_val / roi_pixel_count) >= min_valid_coverage
    return (True, any_valid) if passes else (False, None)


BATCH_CHUNKS_PER_WORKER = 12
"""Storage chunks one S2 batch may write per worker in the fleet: the batch's budget.

Empirical, and deliberately conservative; no theory sets it. Batching saves each write's fixed
overhead (graph submission, drain and commit) and cannot make the write itself faster, so it pays
for sparse writes and loses where one date's write already fills the fleet. Twelve a worker sits at
or below the smallest per-worker batch size measured to gain. Tune it from production
``Batch timings`` lines, which carry ``chunks=N``. Evidence:
``context_docs/ingest/campaign-ingest-measurements.md`` §3.16 and §3.21.
"""


def _covered_chunks(windows: Iterable[tuple[int, int, int, int]]) -> int:
    """Storage chunks that ``(y0, y1, x0, x1)`` windows cover: what writing them touches.

    CEIL, not floor: windows are clamped to the ROI extent, so an edge window can be narrower or
    shorter than one chunk, and floor would count a tall narrow window as covering nothing.
    """
    return sum(
        math.ceil((y1 - y0) / INGEST_CHUNK_SIZE) * math.ceil((x1 - x0) / INGEST_CHUNK_SIZE)
        for y0, y1, x0, x1 in windows
    )


def _group_by_budget(weights: Sequence[int], cap: int, budget: int) -> list[list[int]]:
    """Split dates, in order, into batches of up to ``cap`` dates whose weights fit ``budget``.

    Decided before any date is prepared, from what each will write, so the batch a date joins never
    depends on what preparation found. A date that would push a batch past the budget starts a new
    one; a date over the budget on its own is a batch alone; a weightless date (one whose imagery
    reaches no live window, which will write nothing) rides along without taking a slot.
    """
    groups: list[list[int]] = []
    group: list[int] = []
    used = slots = 0
    for i, weight in enumerate(weights):
        if group and weight and (slots == cap or used + weight > budget):
            groups.append(group)
            group, used, slots = [], 0, 0
        group.append(i)
        used += weight
        slots += bool(weight)
    if group:
        groups.append(group)
    return groups


@dataclass
class _PreparedDate:
    """One date's write-ready state, or the reason it has none.

    ``day_ds is None`` means the date was skipped before the write (asset-incomplete
    items, coverage-gate failure, or no reachable live window); ``skip_reason`` says
    which, for the consume-side counters. Everything a retry of the write needs is
    here, so preparation never re-runs on write failure.
    """

    date: str
    day_ds: xr.Dataset | None
    windows: list[tuple[int, int, int, int]]
    build_s: float
    gate_s: float
    skip_reason: str | None = None
    items: Sequence[object] = ()
    """The day's STAC items, carried so the WRITE can name them on failure.

    The write's compute is where the reflectance bands are first read, so a source object that
    cannot be read fails there, after the coverage gate has already passed on SCL. Without the
    items the failure names no granule, and identifying the object then means correlating GDAL's
    own stderr by timestamp across every worker in the fleet.
    """
    baselines: dict[str, int] = field(default_factory=dict)
    """The processing baseline each of THESE items declares. Provenance, and nothing else.

    Derived where the items are known rather than once per query, because a query-wide map is
    built before duplicate copies are pruned and before a read failure steps down to an older
    one, so it can name the baseline of a copy the loader never opened. It reaches the store as
    the ``baselines_applied`` attribute, whose contract is the vintage of the item actually
    loaded, so a wrong entry misreports what the store holds.

    **It decides no pixel.** The reflectance offset is decided per ASSET as each source is read,
    from that source's own bucket and declared baseline
    (:func:`~tessera_embeddings.ingest.boa_offset.source_decision`), so a date whose copies
    straddle the threshold is corrected image by image while this map still names one baseline
    for the date.
    """
    granules: str | None = None
    """The provenance granule list for the slot, as written to the store; ``None`` with it off."""
    read_error: BaseException | None = None
    """Set when PREPARATION hit a source that would not read, instead of raising.

    The coverage gate is the first compute of the date, so an unreadable object fails there —
    before the write, which is where the duplicate-copy ladder lives. Raising would carry that
    failure past the ladder and out of the leg, stranding the whole zone-year on one bad object;
    returning it lets the consume side step down exactly as it does for a write failure.
    ``day_ds`` is None alongside it, so a caller that only checks for a skip must check this too
    before counting the date as filtered.
    """


def expected_s2_manifest(
    roi_zarr_path: str,
    existing: Mapping[str, Any] | None,
    window: tuple[str, str],
    requested: tuple[str | None, str | None],
    s2_sources: Mapping[int, S2Source] | None,
    **options: Any,  # noqa: ANN401 — IngestManifest.from_roi_store's keyword options
) -> IngestManifest:
    """The manifest a Sentinel-2 store must match, including the source this run reads for it.

    The one builder for it: the ingest validates its appends against this, and the zone-year
    flow validates a store it is about to mark complete against it, so the two cannot disagree
    about a store. ``existing`` is the store's ``_manifest`` (``None`` for a new store), whose
    recorded source a resume keeps (:func:`~tessera_embeddings.ingest.stac.s2_source_for_window`).
    """
    recorded = (existing or {}).get("s2_source")
    source = s2_source_for_window(*window, requested, s2_sources, recorded)
    return IngestManifest.from_roi_store(roi_zarr_path, s2_source=source, **options)


def _refuse_a_resume_under_other_inputs(
    manifest: IngestManifest, existing: Mapping[str, Any] | None, store_path: str
) -> None:
    """Validate a resumed store before any work, as well as at each write: a resume may write nothing."""
    if existing is not None:  # a new store has nothing to disagree with
        manifest.validate_against(dict(existing), store_path)


def ingest_s2_roi_reflectance(
    *,
    roi_zarr_path: str,
    start_date: str,
    end_date: str,
    store_path: str,
    client: dask.distributed.Client,
    min_valid_coverage: float = DEFAULT_MIN_VALID_COVERAGE,
    provider: str | None = None,
    collection: str | None = None,
    s2_sources: Mapping[int, S2Source] | None = None,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger] | None = None,
    storage_options: StorageOptions = None,
    stream_stac_monthly: bool = True,
    overlap_window_writes: bool = True,
    pipeline_dates: bool = False,
    batch_dates: int | None = None,
    batch_chunk_budget: int | None = None,
    allow_ingest_code_mismatch: bool = False,
    s3_region: str | None = None,
    provenance: bool = False,
) -> IngestResult:
    """Ingest S2 L2A reflectance for an ROI defined by a Zarr mask.

    Args:
        roi_zarr_path: Path to the Zarr ROI store (any fsspec-compatible URI).
        start_date: Inclusive start date (``YYYY-MM-DD``).
        end_date: Inclusive end date (``YYYY-MM-DD``).
        store_path: Base path for satellite mosaics; ``reflectance.zarr`` is created underneath.
        client: Connected :class:`dask.distributed.Client`, supplied by the flow shell or plain
            runner. We do NOT call :func:`dask.distributed.get_client` inside.
        min_valid_coverage: Minimum percentage of valid ROI pixels (from SCL) to keep a date.
        provider: STAC provider key from :data:`tessera_embeddings.config.providers.PROVIDERS`,
            given together with ``collection`` or not at all. Neither reads the source
            :func:`~tessera_embeddings.ingest.stac.s2_source_for_window` chooses for the window.
        collection: Collection alias within ``provider``.
        s2_sources: The run's ``{year: (provider, collection)}`` choice; years it does not name
            read the default table. A store being resumed keeps the source it records unless
            this names another for its year, which its manifest then refuses.
        log: Optional logger; defaults to ``logging.getLogger(__name__)``.
        storage_options: fsspec storage options for reading the ROI mask. ``None`` lets fsspec
            auto-detect from the URI.
        stream_stac_monthly: Query the catalogue one calendar month at a time, prefetching the
            next while the current one is processed. Bounds retained items to two months: a
            whole year's items do not fit in the worker this runs on. ``False`` restores the
            single up-front query and is a rollback path only — a year-long window cannot
            complete under it.
        overlap_window_writes: Submit every window of a date as one dask compute instead of one
            blocking compute per window, so the windows' critical paths overlap across the fleet
            rather than summing. Identical stores either way; falls back to the sequential write
            when the overlapped machinery is unavailable.
        pipeline_dates: Prepare the next date — load graph, coverage gate, footprint narrowing,
            masking — on a background thread while the current date is written, so preparation
            costs wall clock only when the write cannot cover it. The WRITE stays serial and in
            date order: one commit per date, one writer either way. Identical stores either way,
            which rests on preparation being side-effect-free.
        batch_dates: Write up to this many consecutive PASSING dates as one dask compute and one
            commit, so the dates' graphs pack the fleet together — one date's straggling reads
            backfill with another's work — and the per-write overhead (graph submission, drain
            tail, commit) is paid once per batch. The commit unit becomes the batch: a mid-batch
            failure commits none of its dates and the retry re-ingests exactly those (per-date
            sessions are impossible — each date's append resizes the time axis, so sibling
            sessions conflict on array metadata). Identical stores either way. COMPOSES with
            ``pipeline_dates``: batches are decided before any date is prepared, and the next
            whole batch is prepared while this one writes. ``None``
            (the default) caps it at :data:`~tessera_embeddings.config.ingest.AUTO_BATCH_DATES`;
            1 forces the one-commit-per-date path.
        batch_chunk_budget: The most storage chunks one batch may write. Batching pays for
            SPARSE writes only: it saves per-write overhead and cannot make the write itself
            faster, so where one date's write already fills the fleet a bigger batch just
            queues and crowds out the preparation running beside it. Sparsity is measured per
            date, as the chunks its footprint-narrowed windows cover, so a batch fills with
            sparse dates up to ``batch_dates`` and a date that would push it past the budget
            starts a new one; a date over the budget on its own writes alone. ``None`` derives
            it as :data:`BATCH_CHUNKS_PER_WORKER` per worker the client reports when the ingest
            starts. The S2 flow passes it from the fleet's planned width instead, because a
            Fargate fleet may still be starting.
        allow_ingest_code_mismatch: Off by default. See the field of the same name on
            :class:`~tessera_embeddings.storage.manifest.IngestManifest`.

        s3_region: S3 region for the mosaic Icechunk store. ``None`` uses the storage layer's
            default; set it when the bucket lives elsewhere, or every write below signs against
            the wrong region.
        provenance: Write the provenance record with every date: the day's granule list and a
            per-pixel ``source_index`` band (:mod:`~tessera_embeddings.ingest.provenance`). Off by
            default; the store records the setting and a resume must match it.

    Returns:
        :class:`IngestResult`. ``status="skipped"`` if zero STAC items were returned or zero
        dates passed the coverage filter.
    """
    log = log or logging.getLogger(__name__)
    #: Short identifier for this ROI, stamped on every progress line so a fleet-wide log
    #: query can attribute a commit to a cell — see the note in ``s1_roi``.
    roi_label = roi_zarr_path.rstrip("/").rsplit("/", 1)[-1].removesuffix(".zarr")
    if batch_dates is not None and batch_dates < 1:
        raise ValueError(f"batch_dates must be >= 1 or None for auto, got {batch_dates}")
    reflectance_store = f"{store_path}/reflectance.zarr"

    # Before the first read, because what it keeps is only kept AS the read happens, on
    # whichever worker hit it: the object the loader gave up on, which it names only in its own
    # log record, and the failure's cause, which is otherwise destroyed on the way out of the
    # worker. Installed on every current and future worker; never fatal.
    install_capture_everywhere(client)

    roi = read_roi_metadata(roi_zarr_path, storage_options=storage_options)

    # The coverage threshold goes in the manifest because it decides WHICH dates this store
    # holds, and an interrupted store records it nowhere else — so a resume at a different
    # threshold would skip the dates the old one admitted and append new ones under the new rule.
    # Validated on every write, so the refusal lands before the resumed run commits a date.
    existing = get_root_attr(reflectance_store, "_manifest", s3_region=s3_region)
    ingest_manifest = expected_s2_manifest(
        roi_zarr_path,
        existing,
        (start_date, end_date),
        (provider, collection),
        s2_sources,
        min_valid_coverage=min_valid_coverage,
        storage_options=resolve_storage_options(storage_options),
        allow_ingest_code_mismatch=allow_ingest_code_mismatch,
        provenance=provenance,
    )
    _refuse_a_resume_under_other_inputs(ingest_manifest, existing, reflectance_store)
    provider, collection = cast("tuple[str, str]", ingest_manifest.s2_source)
    catalogue = PROVIDERS[provider]
    #: Where every granule list says its items came from.
    source = {
        "provider": provider,
        "collection": collection,
        "catalog_url": catalogue.catalog_url,
        "collection_id": catalogue.collections[collection].collection_id,
    }

    mid_longitude = solar_grouping_longitude(roi)

    # Live windows for the cropped write path, derived once per run from the same mask this
    # ingest already reads (plain tuples: storage takes no ingest types). They describe where the
    # ROI has LAND, so they are the same on every date; each date is narrowed further to the land
    # its own imagery reaches (``windows_for_date`` below), because a satellite covers only a
    # fraction of a wide ROI per pass.
    #
    # The merge exchange rate follows how this run WRITES: overlapped windows share one graph, so
    # a boundary is cheap and the DP should stop trading ocean area for fewer windows; sequential
    # writes still pay the serial cost. Bound once because per-date narrowing re-merges on the
    # same terms, and a second differing rate there would undo this for every narrowed date.
    window_cost, run_windows, live_windows = run_live_windows(
        roi_zarr_path, overlapped=overlap_window_writes, storage_options=storage_options
    )
    log.info("Writing %d live window(s)", len(run_windows))

    if batch_dates is None:
        batch_dates = AUTO_BATCH_DATES
    if batch_chunk_budget is None:
        # At least one worker: a client that reports none (a test double) still gets a budget.
        batch_chunk_budget = BATCH_CHUNKS_PER_WORKER * max(1, len(client.scheduler_info()["workers"]))
    if batch_dates == 1:
        log.info("Writing one date per commit")
    else:
        log.info(
            "Batching up to %d dates per write while a batch writes at most %d storage chunks; "
            "a date over that writes alone",
            batch_dates,
            batch_chunk_budget,
        )

    # Load blocks match the store's chunks, so a date's read parallelism is one task
    # per (chunk, band) and the write needs no rechunk at all.
    spatial_chunks = {"northing": INGEST_CHUNKS["northing"], "easting": INGEST_CHUNKS["easting"]}

    # Leg-entry read, for the pixel total ONLY — computed immediately below, so the credential it
    # resolves cannot go stale before use. Every per-date consumer builds its own graph instead
    # (see ``date_mask``); do not reuse this one there.
    roi_mask = read_roi_mask(roi_zarr_path, spatial_chunks, storage_options=storage_options)
    # The mask stays LAZY and the total comes from the live windows only. No persist — it would
    # materialise the whole zone grid, while every consumer (the SCL reduce below, the masking
    # pass) slices to windows, so dask culls the reads and a per-date re-read beats pinning it.
    #
    # The window total equals the full-extent total because the mask is False outside every
    # window, and row bands are chunk-disjoint so nothing is counted twice. _coverage_from_scl
    # relies on that same property for the numerator: both sides of the coverage ratio must stay
    # cropped together, or every percentage is silently skewed.
    roi_pixel_count = int(_sum_over_windows(roi_mask, live_windows).compute())

    if roi_pixel_count == 0:
        # Say so ONCE, here, rather than leaving the reader to infer it from every date
        # failing coverage: an ROI with no live pixel can only ever produce a skip.
        log.warning("ROI has no live pixels — every date will fail the coverage gate")

    # Both bounds are parsed and re-emitted in CANONICAL form before anything compares them,
    # because every comparison the resume makes is a string comparison and `date.fromisoformat`
    # accepts the compact "20180101" as readily as "2018-01-01" — but "20180101" sorts ABOVE
    # "2018-12-31", so a leg spelled that way read its own window as entirely closed, skipped
    # every open date in it, and reported success. Parsing here also rejects a malformed or
    # reversed window before the resume start is computed, so a misconfigured leg can never be
    # reported as a successful skip.
    _start, _end = validated_window(start_date, end_date)
    start_date, end_date = _start.isoformat(), _end.isoformat()

    #: The newest date this store holds, and the line everything at or below is closed by. Read
    #: ONCE, before any work: it decides where this run starts, and re-reading it mid-run would
    #: move the line under decisions already made against it.
    _committed_at_start = get_existing_dates(reflectance_store, s3_region=s3_region)
    last_written_date: str | None = max(_committed_at_start, default=None)
    skipped = SkippedDays(reflectance_store, source, exists=bool(_committed_at_start), s3_region=s3_region)

    # Where the CATALOGUE is searched from. Everything at or below the newest held date is closed
    # for good, so searching back there cannot write anything — and searching is most of what a
    # resumed run does.
    #
    # `start_date` is deliberately NOT reassigned: it names the window that was REQUESTED, which
    # is what `record_assessed_window` below describes. Narrowing the record to the resumed start
    # would retract the earlier leg's assessment of every month beneath it, and the coverage gate
    # reads an unassessed absent month as an unexplained gap the zone-year can never clear. Which
    # days this run queries is a property of the run; what the store was examined over is a
    # property of the store.
    query_start_date = resume_window_start(start_date, last_written_date)

    def _settled_dates() -> set[str]:
        """Dates this leg must not offer: the ones already written.

        A date an earlier attempt gave up on is re-offered and gives up again for the same
        reason, because every accepted cause is DETERMINISTIC — unreadable bytes, a coverage
        rejection, no live window — and so recomputes to the same verdict. Re-offering costs one
        re-evaluation and cannot wedge anything.
        """
        return get_existing_dates(reflectance_store, s3_region=s3_region)

    def _closed_to_this_store(date: str) -> bool:
        """Whether the axis can no longer accept ``date``.

        Should never be true: the run starts the day AFTER the newest held date, so nothing at or
        below it is offered. Kept because the append it prevents is refused fatally and the store
        has no remedy but deletion — a cheap comparison against a failure that costs a cell.
        """
        return last_written_date is not None and date <= last_written_date

    total_processed = 0
    total_filtered = 0
    total_refused = 0
    total_seen = 0
    # When the last commit landed: a batch's `total` is the wall clock from it to the batch's own.
    last_commit_at = time.monotonic()
    #: Tile-dates whose every copy failed to read. Their pixels are absent from the mosaic,
    #: so this is the ONLY record of where the loss is; it is re-stated at the end of the run.
    unreadable_tile_dates: list[dict[str, str]] = []
    # Days refused because no single offset decision fits them. Summarised separately from
    # `unreadable_tile_dates` at the end of the run because the remedy differs, and kept out of
    # the coverage counter, whose contract is the SCL gate: a run that lost most of a year to
    # catalogue metadata was reporting it as coverage filtering.
    producer_conflict_dates: list[dict[str, str]] = []
    #: Per solar day of the current supply, the copies dropped before the fuse: losing duplicates,
    #: and copies that would not read and were replaced. Their granule list names them too.
    dropped_by_day: dict[str, list] = {}

    def _narrow(day_items: list) -> list:
        """The live windows a date's imagery reaches: pure geometry, no read."""
        return windows_for_date(
            run_windows,
            [getattr(item, "bbox", None) for item in day_items],  # ty: ignore[invalid-argument-type]
            roi.geobox,
            chunk_px=INGEST_CHUNK_SIZE,
            window_cost_in_chunks=window_cost,
        )

    def _prepare_date(day_items: list, narrowed: list | None = None) -> _PreparedDate:
        """Build one solar day's write-ready dataset, or the reason it has none.

        A closure so the streamed and single-query paths run byte-identical work; the per-date
        logic must not fork on how its items were supplied.

        The processing baselines are derived HERE, from the items actually being loaded, and
        travel back on the result — which makes it unrepresentable for the recorded provenance to
        name a copy the loader never opened.

        SIDE-EFFECT-FREE by contract: under ``pipeline_dates`` this runs on a background thread
        while the previous date is being written, so anything it mutated outside its return value
        would race the writer. Everything the write needs travels back in the
        :class:`_PreparedDate` — including a read failure, which is RETURNED rather than raised
        for the same reason (see ``read_error``).
        """
        baselines = extract_baselines(day_items)
        # THE GROUP'S SOLAR DAY, which is what this mosaic slice represents. Every item shares it
        # by construction — it is the grouping key — so any item yields it. Deliberately NOT taken
        # from the loaded dataset's own time coordinate, which odc stamps from `group[0]` and so
        # depends on whichever item the sort left first. Items are solar-day-normalised at the
        # query chokepoint, so no offset is applied here and there is no dependence on order.
        date = day_items[0].datetime.strftime("%Y-%m-%d")

        # ONE load per date, serving both the coverage gate and the write: SCL is among the
        # written bands, so a separate gate-only load would re-read it and pay a second
        # graph build in the driver. A date that then fails the gate discards a graph it built,
        # which is cheap — construction is the same order either way and nothing was computed.
        stage_started = time.monotonic()
        try:
            day_ds = load_stac_items(
                day_items,
                provider=provider,
                collection=collection,
                baselines=baselines,
                bbox=roi.bbox_wgs84,
                chunks=INGEST_CHUNKS,
                extra_bands=_LOADED_EXTRA_BANDS,
                resampling="bilinear",
                groupby="solar_day",
                geobox=roi.geobox,
                source_index=provenance,
            )
        except HeterogeneousProducerError as exc:
            # The day has no correct offset decision, so it is SKIPPED — loudly, and alone.
            #
            # Not carried back as a read failure: the duplicate-copy ladder recovers from an object
            # that will not read, and this is not that. The ladder cannot contain a refusing copy
            # by construction — `_preference_key` ranks one last and `select_preferred_duplicates`
            # withholds it from the alternates — so stepping down would burn every rung and refuse
            # identically.
            #
            # And not RAISED. A refusal is deterministic and belongs to ONE day, so propagating it
            # fails the whole leg, and every retry then reaches the same day and dies the same way.
            # Measured on zone 01N: 347 of 366 days in 2024 refused, so propagating made that cell
            # unfillable rather than merely incomplete.
            #
            # Nothing here corrects a day it cannot decide; what is narrow is the reach. The offset
            # is decided per source, so a day merely mixing producers does not refuse — a source
            # whose bucket is classified as neither harmonised nor unharmonised does, and the fix
            # is to classify that bucket in `asset_locations` or to correct the catalogue's
            # `s2:processing_baseline`. See
            # `context_docs/decisions/021-correct-the-boa-offset-per-image.md`.
            log.warning(
                "Skipping %s for roi=%s: no single offset decision fits the day. %s",
                date,
                roi_label,
                exc,
            )
            return _PreparedDate(
                date,
                None,
                [],
                time.monotonic() - stage_started,
                0.0,
                "producer-conflict",
                items=day_items,
                baselines=baselines,
            )
        except ValueError as exc:
            # Earth-search occasionally publishes asset-incomplete items (missing SCL and/or
            # reflectance bands). odc.stac.load resolves bands eagerly, so one such item raises
            # before any graph is built.
            #
            # Carried back as a read failure, NOT as a plain skip: a missing asset is a property of
            # the COPY, not of the day — a different reprocessing of the same tile-date routinely
            # publishes the full set, and the ladder that would try it is the one an unreadable
            # object uses. A bare skip here loses the whole solar day while a usable copy sits one
            # rung down.
            if "No such band/alias" not in str(exc):
                raise
            log.warning("Load failed on asset-incomplete STAC item(s): %s", exc)
            return _PreparedDate(
                date,
                None,
                [],
                time.monotonic() - stage_started,
                0.0,
                "asset-incomplete",
                items=day_items,
                baselines=baselines,
                read_error=exc,
            )

        # The gate is where the graph is first COMPUTED, so it is where a source read actually
        # fails — `load_stac_items` above only builds. Retried per date, and named with zone and
        # date on failure so the message identifies the cell.
        built_at = time.monotonic()
        # The mask graph is rebuilt PER DATE, not reused from leg entry. The reads recur per date
        # either way (nothing is persisted), but a graph built once carries whatever credential was
        # resolved then — and an IAM role credential expires in hours, which a leg outlives.
        # Rebuilding moves the resolution to the date that consumes it, and the graph itself is
        # cheap next to the pixels it reads.
        date_mask = read_roi_mask(roi_zarr_path, spatial_chunks, storage_options=storage_options)

        # Narrow this date to the land its own imagery reaches, BEFORE the gate, so the gate and
        # the write both run over it. The run's windows cover the whole ROI's land on every date,
        # but one pass images a fraction of a wide ROI, so most hold nothing today: tasks over them
        # find no data, and an all-fill chunk is never stored.
        #
        # The gate's NUMERATOR reduces over these windows; its denominator stays the constant
        # `roi_pixel_count`, so the ratio is still "how much of the ROI's land did this date see".
        # The count is unchanged because the footprint is conservative (`footprint_grid`), so no
        # valid pixel lies outside it — and it is now exactly the valid pixels the write keeps.
        # An EMPTY list is passed as-is: it counts zero and the date is skipped as "coverage".
        date_windows: list[tuple[int, int, int, int]] = live_windows
        if run_windows:
            # Passed in when batching, which narrowed every date up front to size its batches.
            narrowed = _narrow(day_items) if narrowed is None else narrowed
            date_windows = [(w.y0, w.y1, w.x0, w.x1) for w in narrowed]
        try:
            with read_failure_context(log, roi=roi_label, date=date, items=day_items, client=client):
                for attempt in source_read_retrying(log):
                    with attempt:
                        passes, any_valid = _coverage_from_scl(
                            day_ds["scl"].isel(time=0),
                            date_mask,
                            roi_pixel_count,
                            min_valid_coverage,
                            client,
                            windows=date_windows,
                        )
        except Exception as exc:
            # The gate is the FIRST compute of the date, so an SCL object that will never read
            # fails here, one stage before the write where the duplicate-copy ladder lives. Raising
            # would send it straight out of the leg and strand the whole zone-year on one bad
            # preferred copy, identically on every retry. Returned instead, it reaches the same
            # ladder the write's failures do and an older copy of the tile-date gets its turn.
            if not is_unreadable_source(exc):
                raise
            build_s, gate_s = built_at - stage_started, time.monotonic() - built_at
            return _PreparedDate(
                date, None, [], build_s, gate_s, "unreadable", items=day_items, baselines=baselines, read_error=exc
            )
        build_s, gate_s = built_at - stage_started, time.monotonic() - built_at
        if not passes:
            return _PreparedDate(date, None, [], build_s, gate_s, "coverage", items=day_items)

        # Stamp the slice with its SOLAR DAY. The axis is day-granular either way; taking the
        # value from the grouping rather than from odc's label is what makes it identify the day
        # it describes, unique per slice and monotonic across them.
        day_ds["time"] = [np.datetime64(date, "ns")]

        if narrowed is not None:
            if not narrowed:
                # No live cell is reachable today. Reached only under a zero threshold, since an
                # empty footprint counts zero above; writing no windows would commit an empty date.
                # DEBUG: per skipped date; counted in the coverage-filter summary.
                log.debug("Skipping date: its imagery reaches no live window")
                return _PreparedDate(date, None, [], build_s, gate_s, "no-live-window")
            if len(narrowed) != len(run_windows):
                # DEBUG, not INFO: this fires once per date, and Prefect ships every task log
                # line to the orchestrator API from whichever DASK WORKER ran the task
                # (logging.to_api is on by default), so a per-date INFO line scales with total
                # worker count rather than cell count. The per-date TIMING line stays at INFO as
                # the progress signal; this one is detail, and its numbers appear there too.
                log.debug(
                    "Date footprint: writing %d of %d live window(s)",
                    len(narrowed),
                    len(run_windows),
                )

        # ONE masking pass, not two. Zeroing invalid pixels and zeroing outside the
        # ROI both fill with 0, so `x.where(A, 0).where(B, 0)` is `x.where(A & B, 0)`
        # — and each `where` is a graph task per (chunk, band), which is the budget
        # that limits ingest. SCL keeps only the ROI mask: it is categorical, and
        # zeroing it by its own validity would rewrite the class codes it carries. The source
        # index keeps it too: it names the granule behind every pixel, cloudy or not, and the
        # model's own validity test decides later which of them it saw.
        roi_2d = date_mask
        keep = roi_2d if any_valid is None else (any_valid & roi_2d)
        for var in day_ds.data_vars:
            mask_for_var = roi_2d if str(var) in ("scl", SOURCE_INDEX_VAR) else keep
            day_ds[str(var)] = day_ds[str(var)].where(mask_for_var, other=0)

        # Listed now, from the positions THIS load stamped: a fallback copy re-prepares the date
        # and re-stamps, and its list must describe its own fuse.
        granules = day_granules([*day_items, *dropped_by_day.get(date, ())], **source)[date] if provenance else None
        return _PreparedDate(
            date, day_ds, date_windows, build_s, gate_s, items=day_items, baselines=baselines, granules=granules
        )

    def _write_date(prepared: _PreparedDate, stall_s: float) -> None:
        """Write one prepared date's pixels: the store's only writer.

        Runs on the driver thread, one date at a time, under both modes — icechunk
        commits are sequential on one branch and one commit per date is the contract,
        so this half is what stays serial when preparation is overlapped.
        """
        day_ds = prepared.day_ds
        assert day_ds is not None, f"date {prepared.date} was skipped ({prepared.skip_reason}); nothing to write"
        write_started = time.monotonic()

        # Retries intermittent GDAL errors under high parallelism; a failed cropped date commits
        # nothing, so the retry re-runs only the write from the graph already prepared. A second
        # writer is excluded from the retry — see store_write_retrying.
        #
        # Named on failure, exactly as the coverage gate and the radar write are: the reflectance
        # bands are first READ here, so a source object that cannot be read fails at this point
        # rather than at the gate (which only reads SCL), and a permanently unreadable object
        # exhausts the retry and kills the leg. Which object it was is the difference between a
        # one-command diagnosis and a fleet-wide log correlation.
        with read_failure_context(log, roi=roi_label, date=prepared.date, items=prepared.items, client=client):
            for attempt in store_write_retrying(log):
                with attempt:
                    write_day_windows(
                        reflectance_store,
                        day_ds,
                        prepared.windows,
                        roi=roi,
                        manifest=ingest_manifest,
                        baselines=prepared.baselines,
                        tile_id=roi_zarr_path,
                        crs=roi.native_crs,
                        chunks=INGEST_CHUNKS,
                        parallel_windows=overlap_window_writes,
                        s3_region=s3_region,
                        granules=prepared.granules,
                    )
        skipped.written()
        # One line per kept date, partitioning its wall clock into the graph build in the driver,
        # the coverage-gate compute and the write (windows + commit). Stable format: CloudWatch
        # queries and the pipeline analysis key off it. `total` is build+gate+write, the date's
        # SERIAL-EQUIVALENT cost, so it stays comparable across modes however much was hidden.
        nonlocal last_commit_at
        last_commit_at = time.monotonic()
        write_s = last_commit_at - write_started
        prepare_s = prepared.build_s + prepared.gate_s
        log.info(
            "Stage timings roi=%s date=%s: build=%.1fs gate=%.1fs write=%.1fs total=%.1fs windows=%d mode=%s",
            roi_label,
            prepared.date,
            prepared.build_s,
            prepared.gate_s,
            write_s,
            prepare_s + write_s,
            len(prepared.windows),
            "parallel" if overlap_window_writes else "sequential",
        )
        # What the overlap bought: `stall` is the preparation the write could not cover, `hidden`
        # the part it did. Emitted in BOTH modes — serially, every date stalls for its whole
        # preparation and hides none — so the two are comparable from one grep.
        log.info(
            "Pipeline date=%s: prepare=%.1fs hidden=%.1fs stall=%.1fs",
            prepared.date,
            prepare_s,
            max(prepare_s - stall_s, 0.0),
            stall_s,
        )

    def _write_batch(batch: list[_PreparedDate], stall_s: float = 0.0) -> None:
        """Write a batch of prepared dates: one dask compute, ONE commit.

        The same retry contract as ``_write_date``, at batch granularity: the
        batched write commits nothing on failure, so a retry re-runs the whole
        batch cleanly from the graphs already prepared.
        """
        write_started = time.monotonic()
        # The same evidence collection a single date's write gets. Without it a batch failure is
        # classified from the codec exception alone, so a refusal reads as unreadable data: the
        # batch burns its whole retry ladder, `_write_batch_or_isolate` recomputes every date in it
        # singly, and only the per-date context finally sees the refusal — several full-batch
        # recomputations, on every worker at once, during exactly the outage the budget exists to
        # outlast.
        #
        # `date` names the span rather than a day, and `items` is empty: a batch has no single
        # date's item list, and the objects a load aborted on are drained by the per-date ladder
        # from a SEPARATE buffer that this must not empty.
        with read_failure_context(
            log,
            roi=roi_label,
            date=f"{batch[0].date}..{batch[-1].date}",
            client=client,
        ):
            for attempt in store_write_retrying(log):
                with attempt:
                    days: list[tuple[xr.Dataset, list[tuple[int, int, int, int]]]] = []
                    for p in batch:
                        assert p.day_ds is not None, f"date {p.date} was skipped ({p.skip_reason}); not batchable"
                        days.append((p.day_ds, p.windows))
                    write_days_windows(
                        reflectance_store,
                        days,
                        roi=roi,
                        manifest=ingest_manifest,
                        baselines={d: b for p in batch for d, b in p.baselines.items()},
                        tile_id=roi_zarr_path,
                        crs=roi.native_crs,
                        chunks=INGEST_CHUNKS,
                        parallel_windows=overlap_window_writes,
                        s3_region=s3_region,
                        granules=[p.granules for p in batch if p.granules is not None] if provenance else None,
                    )
        skipped.written()
        # The batch's write is ONE compute, so a per-date write time does not exist as a
        # measurement: this line is the batched counterpart of `Stage timings` and analysis
        # divides by n. build/gate are sums of the real per-date values.
        nonlocal last_commit_at
        committed_at = time.monotonic()
        write_s, total_s, last_commit_at = committed_at - write_started, committed_at - last_commit_at, committed_at
        prepare_s = sum(p.build_s + p.gate_s for p in batch)
        log.info(
            "Batch timings roi=%s dates=%s..%s n=%d: build=%.1fs gate=%.1fs write=%.1fs windows=%d "
            "prepare=%.1fs hidden=%.1fs stall=%.1fs chunks=%d total=%.1fs",
            roi_label,
            batch[0].date,
            batch[-1].date,
            len(batch),
            sum(p.build_s for p in batch),
            sum(p.gate_s for p in batch),
            write_s,
            sum(len(p.windows) for p in batch),
            prepare_s,
            # What the look-ahead bought: `stall` is the preparation the previous batch's write
            # could not cover. Unpipelined, every batch stalls for all of its preparation and
            # hides none, so both modes read from one grep — and, as on the per-date line,
            # `hidden` is bounded by the SERIAL prepare cost, never by a pipelined `prepare`
            # figure inflated by contention.
            max(prepare_s - stall_s, 0.0),
            stall_s,
            # The batch's size in what the budget measures.
            _covered_chunks(w for p in batch for w in p.windows),
            # Wall clock since the previous commit of either kind (the first batch's includes setup).
            # Appended LAST so parsers of the fields before it are unaffected.
            total_s,
        )

    def _drive(items: list) -> None:
        """Sort one supply of items cloudiest-first, group by date, and ingest each.

        Normalises defensively on the way in: both suppliers already do it, but both are
        injectable and this is the last point before a date is derived. The operation is
        idempotent, so the guarantee costs one dict build per supply.
        """
        nonlocal total_seen
        # SCOPED TO THIS SUPPLY, not to the run. The ladder is only consulted while recovering a
        # date from THIS supply — `step_down_copies` looks up the keys of the date it is given —
        # so entries from earlier months are unreachable dead weight. Holding them keeps a whole
        # year's rejected STAC items resident and defeats the month-at-a-time memory bound the
        # streaming supplier exists to provide.
        date_alternates: dict[tuple[str, str], list] = {}
        items = normalize_to_solar_day(items, mid_longitude=mid_longitude)
        # Duplicate items for one tile-date must be reduced to ONE copy before the loader sees
        # them, because the loader FUSES a solar-day group: with both copies in it, an unreadable
        # copy fails the date and there is nothing to fall back to. Rejected copies are retained
        # as the fallback ladder the write steps down on a persistent read failure. The BASELINE
        # a date is corrected by is derived later, from the items a preparation actually loads;
        # pruning here does not by itself make the two agree.
        supplied = items
        read_keys = _read_asset_keys(provider, collection)
        known_kind = _known_harmonisation(provider, collection)
        items, alternates = select_preferred_duplicates(items, read_keys, known_kind)
        log_duplicate_selection(log, roi_label, alternates, kept=items, read_keys=read_keys, items=supplied)
        date_alternates.update(alternates)
        # Scoped to this supply like the ladder, whose preparations all finish inside it.
        dropped_by_day.clear()
        dropped_by_day.update(mark_duplicates(supplied, items))

        def _record_skip(prepared: _PreparedDate) -> None:
            """Account for a date that produced nothing, under the reason it actually had.

            A producer conflict is not a coverage rejection and must not be counted as one: the
            coverage counter's contract is the SCL gate, and a run that lost most of a year to
            catalogue metadata was reporting that as coverage filtering. It is collected for the
            end-of-run summary, which names the remedy the coverage counter cannot.
            """
            nonlocal total_filtered, total_refused
            skipped.record(
                prepared.date, [*prepared.items, *dropped_by_day.get(prepared.date, ())], prepared.skip_reason
            )
            if prepared.skip_reason != "producer-conflict":
                total_filtered += 1
                # A COVERAGE rejection, counted and not otherwise recorded, which is enough: the
                # gate is decided during preparation from the same items and the same pixels, so
                # a later attempt reaches the same verdict — and that determinism is also the only
                # way a raised threshold or a newly published copy ever recovers the date.
                return
            total_refused += 1
            entry = {
                "date": prepared.date,
                "tiles": ",".join(sorted({t for it in prepared.items if (t := item_tile(it)) is not None})),
                "tried": copies_label(prepared.items),
                "objects": "",
                "scope": "producer-conflict",
            }
            producer_conflict_dates.append(entry)

        def _record_unreadable(
            prepared: _PreparedDate,
            exc: BaseException,
            tried: list[str],
            blamed: set[tuple[str, str]] | None,
            hrefs: list[str],
        ) -> None:
            """Accept the loss for one date, as loudly as a log can manage.

            Every copy of some object in this date failed to read, so its pixels cannot be
            produced by any retry. The date is skipped rather than the leg failed — losing one
            date beats losing every later date — which makes this line the ONLY place the loss is
            visible, and the reason it names each copy it tried. The same set is re-stated in the
            end-of-run summary.

            ``scope`` says how precisely the loss is located. ``attributed`` means the named
            objects are the ones the loader actually gave up on, so the tiles listed are the tiles
            that lost pixels. ``whole-date`` means the failing object could not be identified and
            the tiles listed are every tile in the date, of which an unknown few lost pixels. The
            second cannot be acted on the way the first can.
            """
            skipped.record(prepared.date, [*prepared.items, *dropped_by_day.get(prepared.date, ())], "unreadable")
            all_tiles = sorted({t for it in prepared.items if (t := item_tile(it)) is not None})
            attributed = bool(blamed)
            tiles = sorted({tile for tile, _ in blamed}) if blamed else all_tiles
            entry = {
                "date": prepared.date,
                "tiles": ",".join(tiles),
                "tried": ",".join(tried) or copies_label(prepared.items, only=blamed),
                "objects": label_objects(hrefs),
                "scope": "attributed" if attributed else "whole-date",
            }
            unreadable_tile_dates.append(entry)
            # Logged per date as well as in the end-of-run summary: a leg killed before its
            # summary would otherwise leave the loss unrecorded anywhere.
            log.error(
                "DATA LOSS roi=%s date=%s: every catalogue copy failed to read, so this date "
                "is SKIPPED and its pixels are absent from the mosaic. objects=%s scope=%s "
                "tiles=%s copies_tried=%s last_error=%s — the objects are unreadable at the "
                "provider, so no retry of this run recovers it; re-check the catalogue for a "
                "newly reprocessed copy.",
                roi_label,
                prepared.date,
                label_objects(hrefs),
                "attributed" if attributed else "whole-date",
                ",".join(tiles) or "unknown",
                ",".join(tried) or copies_label(prepared.items, only=blamed),
                exc,
                exc_info=True,
            )

        def _consume(prepared: _PreparedDate, stall_s: float) -> None:
            """Count or write one prepared date — the ONE consume path both modes take.

            Serial and pipelined differ only in where ``prepared`` came from, so the counters and
            the write cannot drift between them.

            A persistent source-read failure steps DOWN the duplicate ladder here rather than
            failing the leg: the transient retry inside the write is already exhausted by this
            point, so what is left is an object that does not read, and a duplicated tile-date has
            another copy to try. Only when every copy has failed is the date given up, and that is
            recorded rather than swallowed.

            Which copies step down is decided by ASKING THE CLUSTER what it aborted on, the
            exception itself naming nothing. That collection is destructive and cluster-wide, so a
            date failing while a concurrent date's read aborts can drain the other's evidence; the
            other date then attributes nothing and steps its whole ladder. That is the right
            direction for the race to fail — a lost attribution costs precision, a borrowed one
            would step down a tile that read.
            """
            nonlocal total_processed, total_filtered
            if prepared.day_ds is None and prepared.read_error is None:
                _record_skip(prepared)
                return
            attempt: _PreparedDate = prepared
            tried: list[str] = []
            while True:
                # A date can arrive here ALREADY failed: the coverage gate is the first compute,
                # so an unreadable SCL object fails during preparation, one stage before the
                # write. Preparation returns that failure rather than raising it (see
                # `_PreparedDate.read_error`) precisely so it lands in this ladder instead of
                # leaving the leg; both failures want the same remedy.
                exc: BaseException | None = attempt.read_error
                try:
                    if exc is None:
                        _write_date(attempt, stall_s)
                        total_processed += 1
                        return
                except Exception as write_exc:
                    if not is_unreadable_source(write_exc):
                        raise
                    exc = write_exc

                hrefs = collect_aborted_hrefs(client)
                # An href matching nothing in THIS date belongs to another date, or is a stale
                # line from a failure already handled — the collection is cluster-wide and
                # destructive, so both happen. An empty match therefore means "could not
                # attribute", not "no copies to try": passing the empty set on would step down
                # nothing and record a recoverable date as permanently lost. `None` puts it back
                # on the whole-date ladder.
                blamed = (implicated_tile_dates(attempt.items, hrefs) or None) if hrefs else None
                # The failing ITEMS, not just their tile-dates: a tile-date can hold several
                # acquisitions, and the ladder must step the one that failed rather than the
                # one whose spare happens to rank highest (see step_down_copies).
                bad_items = implicated_items(attempt.items, hrefs) if hrefs else []
                stepped = step_down_copies(date_alternates, attempt.items, only=blamed, implicated=bad_items)
                if stepped is None:
                    _record_unreadable(attempt, exc, tried, blamed, hrefs)
                    total_filtered += 1
                    return
                stepped_items, swapped = stepped
                # Marked for the granule list: the copy that would not read, and the one standing in.
                dropped_by_day.setdefault(attempt.date, []).extend(mark_stepped_down(attempt.items, stepped_items))
                before = copies_label(attempt.items, only=swapped)
                after = copies_label(stepped_items, only=swapped)
                if not tried:
                    tried.append(before)
                tried.append(after)
                log.warning(
                    "Source read failed roi=%s date=%s on objects=%s — falling back from "
                    "copies=%s to %s (%d tile-date(s) stepped, attribution=%s). The "
                    "preferred copy is the newer reprocessing, so this trades processing "
                    "baseline for a date that reads.",
                    roi_label,
                    attempt.date,
                    label_objects(hrefs),
                    before,
                    after,
                    len(swapped),
                    "objects" if blamed else "whole-date",
                )
                attempt = _prepare_date(stepped_items)
                if attempt.day_ds is None and attempt.read_error is None:
                    # The fallback copy was prepared and skipped on its own merits (it
                    # failed coverage, or reaches no live window). That is a legitimate
                    # skip, not a read failure, and must not be recorded as data loss.
                    # A fallback that ALSO failed to read keeps its place in the ladder.
                    _record_skip(attempt)
                    return

        def _write_batch_or_isolate(batch: list[_PreparedDate], stall_s: float) -> None:
            """Write a batch, falling back to one date at a time if a source will not read.

            The duplicate ladder and the give-up-and-record path both live in :func:`_consume`,
            which the batched path never reaches — so without this a single permanently unreadable
            object anywhere in a batch fails the whole S2 leg, identically on every retry,
            stranding the zone-year. Compact ROIs auto-batch, so that is their DEFAULT path.

            Isolating is safe because the batched write commits nothing on failure (see
            :func:`_write_batch`): re-running its dates singly starts from the same clean state,
            and each then gets the per-date recovery.

            Only an unreadable SOURCE is isolated. Anything else propagates, because re-running k
            dates one by one to watch each hit the same non-data failure takes k times as long to
            reach the same answer.
            """
            nonlocal total_processed
            try:
                _write_batch(batch, stall_s)
            except Exception as exc:
                if not is_unreadable_source(exc):
                    raise
                log.warning(
                    "Batched write failed roi=%s dates=%s..%s n=%d on an unreadable source (%s) — "
                    "retrying the batch one date at a time so the duplicate-copy fallback applies "
                    "and at most the unreadable date is lost.",
                    roi_label,
                    batch[0].date,
                    batch[-1].date,
                    len(batch),
                    exc,
                )
                # Zero stall: the batch's preparation stall is already spent and cannot be
                # re-attributed per date, and the metric compares steady-state modes.
                for prepared in batch:
                    _consume(prepared, 0.0)
                return
            total_processed += len(batch)

        # `solar_day_sort_key` owns the order and the reasoning. `query_stac_items` already
        # applies it; re-applying covers an injected supply that did not come through there, and
        # `group_items_by_date` preserves the order.
        #
        # Both the sort and the grouping key off the SOLAR day, not the UTC date, because that is
        # what the loader groups by. Using UTC lets a group the loader sees as two solar days
        # arrive as two time slices against a cloud mask reduced to one — a dimension conflict,
        # and one that fires only where the solar offset crosses UTC midnight (the far-eastern
        # and far-western zones).
        items.sort(key=solar_day_sort_key)
        by_date = group_items_by_date(items)
        # Belt and braces. The run starts the day after the newest held date, so nothing here
        # should be closed — but the append this prevents is refused fatally and leaves the store
        # with no remedy but deletion, too expensive to leave to one arithmetic. Dropped rather
        # than raised: reaching here means the resume start is wrong, and killing the run over a
        # bug that is otherwise harmless would cost the cell that the bug did not.
        for closed in [d for d in by_date if _closed_to_this_store(d)]:
            del by_date[closed]
            log.error(
                "Not offering %s for roi=%s: the store's newest date is %s, so this day is closed "
                "to it. The run should have started after that date — this is a bug in the resume "
                "start, not a property of the imagery.",
                closed,
                roi_label,
                last_written_date,
            )
        total_seen += len(by_date)
        prepare = _prepare_date
        if batch_dates > 1:
            # BATCHES ARE DECIDED HERE, before any date is prepared, from what each date will
            # write: its footprint against the live windows, which is geometry and reads nothing.
            # The pipeline then prepares the next whole batch while this one writes, one batch
            # ahead, so what is held is one batch writing and one prepared, each within the
            # budget or a single dense date. A trailing partial batch is simply the month's last
            # (one streamed month per _drive call).
            nonlocal total_processed, total_filtered
            dates = list(by_date.values())
            narrowed = [_narrow(d) if run_windows else None for d in dates]
            weights = [
                _covered_chunks((w.y0, w.y1, w.x0, w.x1) for w in n) if n is not None else _covered_chunks(live_windows)
                for n in narrowed
            ]
            groups = [
                [(dates[i], narrowed[i]) for i in group]
                for group in _group_by_budget(weights, batch_dates, batch_chunk_budget)
            ]

            def prepare_group(group: list[tuple[list, list | None]]) -> list[_PreparedDate]:
                """Prepare one batch's dates, in order, with the windows they were sized by."""
                return [prepare(day_items, n) for day_items, n in group]

            supply = (
                pipelined(groups, prepare_group)
                if pipeline_dates
                # Unpipelined: prepare inline and report the whole preparation as stall,
                # so the two modes stay comparable from one log line.
                else ((lambda ps: (ps, sum(p.build_s + p.gate_s for p in ps)))(prepare_group(g)) for g in groups)
            )
            for prepared_group, stall_s in supply:
                batch: list[_PreparedDate] = []
                for prepared in prepared_group:
                    if prepared.read_error is not None:
                        # Preparation could not read a source: no dataset to batch, and the
                        # duplicate ladder lives in the per-date consume — so hand it there rather
                        # than counting it filtered, which would record a recoverable date as gone
                        # without ever trying its older copy.
                        #
                        # FLUSH FIRST. Dates are in ascending order, so everything already held is
                        # EARLIER than this one, and `_consume` commits immediately on a successful
                        # recovery. Recovering before flushing would commit a later date ahead of
                        # the held earlier ones, which the time axis refuses
                        # (`NonMonotonicDateError`), failing the leg on a date it had already read.
                        if batch:
                            _write_batch_or_isolate(batch, stall_s)
                            batch, stall_s = [], 0.0
                        _consume(prepared, 0.0)
                        continue
                    if prepared.day_ds is None:
                        _record_skip(prepared)
                        continue
                    batch.append(prepared)
                if batch:
                    _write_batch_or_isolate(batch, stall_s)
        elif pipeline_dates:
            # The pipeline drains at each month boundary, since it lives inside one
            # _drive call: one unhidden preparation per month, not worth threading
            # the buffer across the streamed months.
            for prepared, stall_s in pipelined(by_date.values(), prepare):
                _consume(prepared, stall_s)
        else:
            for day_items in by_date.values():
                prepared = prepare(day_items)
                # Serially the driver waits out the whole preparation, so ALL of it is stall and
                # none is hidden. Reporting 0.0 would print the serial baseline as a
                # perfectly-hidden pipeline and make the two modes incomparable.
                _consume(prepared, prepared.build_s + prepared.gate_s)

    if query_start_date > end_date:
        # The store already holds this window's last day, so every day in it is closed and there
        # is nothing to search for. Falls through rather than returning: the end of this function
        # repairs an assessed-window record an interrupted leg never wrote, and a resume over a
        # complete store is precisely the run that has to perform that repair.
        log.info(
            "Nothing to search for roi=%s %s..%s: the store's newest date is %s, so every day in "
            "this window is already closed to it.",
            roi_zarr_path,
            start_date,
            end_date,
            last_written_date,
        )
    elif stream_stac_monthly:
        # Stream month by month: querying the whole window up front retains every item
        # for the run's duration, which a zone-year cannot fit on this worker.
        for _mr, month_items, _month_baselines in stream_stac_months(
            provider=provider,
            collection=collection,
            tile_id=None,
            start_date=query_start_date,
            end_date=end_date,
            bbox=roi.bbox_wgs84,
            existing_dates_fn=lambda: _settled_dates(),
            # Same assets _drive will load: pruning happens in the query, so a band
            # named only at load time is already gone by then.
            extra_bands=_LOADED_EXTRA_BANDS,
            # The loader groups by solar day, so the month partition must too — see
            # stream_stac_months. Without it a solar day straddling a month boundary
            # is written twice, once per half.
            mid_longitude=mid_longitude,
            log=log,
        ):
            _drive(month_items)
    else:
        # One query for the whole window, needing the SAME own-versus-query separation the
        # streamed path uses: asking for exactly [start, end] cannot return imagery that belongs
        # to the first and last solar day but carries an adjacent UTC date, so those two days get
        # written short. The range pads the query and still owns only the window — ingest.solar_days.
        window = whole_window_range(query_start_date, end_date)
        items, _baselines = query_stac_items(
            provider=provider,
            collection=collection,
            tile_id=None,
            start_date=window.query_start,
            end_date=window.query_end,
            existing_dates=_settled_dates(),
            bbox=roi.bbox_wgs84,
            # As in the streamed branch: the query prunes, so it must be told.
            extra_bands=_LOADED_EXTRA_BANDS,
            # The committed dates are SOLAR days (that is what _drive groups and writes),
            # so the filter has to key on solar days too — see stream_stac_months, which
            # passes the same value for the same reason.
            mid_longitude=mid_longitude,
        )
        owned = owned_items(normalize_to_solar_day(items, mid_longitude=mid_longitude), window)
        if owned:
            _drive(owned)

    log.info("%d/%d dates passed coverage filter", total_processed, total_seen)

    # Record the range examined IN FULL, so a month absent from this store reads as a finding
    # rather than a gap (storage.zarr_store.record_assessed_window). Only when a store exists:
    # with nothing written there is nothing to annotate.
    #
    # `reflectance_store`, NOT `store_path`: the attr belongs on the repo the coverage gate opens,
    # while `store_path` is the mosaic parent holding all three child repos. record_assessed_window
    # only logs when the open fails, so passing the parent leaves the attr unwritten and silently
    # turns every legitimately empty month back into a gap.
    #
    # Keyed on the STORE, not on `total_processed`. That counter is what THIS invocation wrote,
    # and the case that needs the attr most writes nothing: a run interrupted after its last date
    # commit but before this line leaves every date present and the attr absent, so the resume
    # dedupes them all away, takes the zero-write path and skips the record again, on every retry
    # forever — and the gate then reads a legitimately empty month as an unexplained gap the
    # zone-year can never clear. The extra probe runs ONLY in the zero-write case.
    if total_processed or get_existing_dates(reflectance_store, s3_region=s3_region):
        record_assessed_window(
            reflectance_store,
            start_date,
            end_date,
            s3_region=s3_region,
        )

    if unreadable_tile_dates:
        # Re-stated at the END: the per-date line is thousands of lines back by now, and this is
        # the summary that says a green leg is nonetheless missing pixels, and where.
        log.error(
            "DATA LOSS SUMMARY roi=%s: %d date(s) skipped because every catalogue copy was "
            "unreadable — %s. Each is now below the store's newest date, so no re-run recovers "
            "one whatever the provider republishes.",
            roi_label,
            len(unreadable_tile_dates),
            "; ".join(f"{u['date']} objects={u['objects']} scope={u['scope']}" for u in unreadable_tile_dates),
        )

    if producer_conflict_dates:
        # Stated at the END for the same reason as the unreadable summary, and separately because
        # the remedy differs: this is not a read failure, and no retry or fallback copy addresses
        # it. It is the catalogue offering a day that cannot be corrected as a whole.
        log.error(
            "DATA LOSS SUMMARY roi=%s: %d date(s) refused because no single offset decision fits "
            "the day, scope=producer-conflict — %s. These are NOT coverage rejections and are "
            "counted separately, and no retry or fallback copy addresses one. The remedy is to "
            "classify the "
            "source's bucket in `asset_locations` as harmonised or unharmonised, or to fix the "
            "catalogue item's `s2:processing_baseline`; the exception text names which applies.",
            roi_label,
            len(producer_conflict_dates),
            "; ".join(f"{c['date']} tiles={c['tiles']}" for c in producer_conflict_dates[:20]),
        )

    if total_processed == 0:
        return IngestResult(
            roi_path=roi_zarr_path,
            status="skipped",
            dates_processed=0,
            dates_filtered_coverage=total_filtered,
            dates_refused_producer_conflict=total_refused,
        )

    return IngestResult(
        roi_path=roi_zarr_path,
        status="success",
        dates_processed=total_processed,
        dates_filtered_coverage=total_filtered,
        dates_refused_producer_conflict=total_refused,
    )

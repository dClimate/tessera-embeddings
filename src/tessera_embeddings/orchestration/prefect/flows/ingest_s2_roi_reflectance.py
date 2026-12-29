"""Sentinel-2 L2A reflectance ingestion flow for ROI-based regions.

The flow runs the ``process_roi_reflectance`` task shell in its own process, and the shell starts the
worker processes that read and store the pixels. All of it is one container on one machine, so nothing
is provisioned here and nothing is left to tear down when the run ends.
"""

from __future__ import annotations

from typing import Any

from prefect import flow, get_run_logger

from tessera_embeddings.ingest.block_pool import watch_parent
from tessera_embeddings.ingest.roi_processing import DEFAULT_MIN_VALID_COVERAGE
from tessera_embeddings.ingest.s2_roi import BATCH_BLOCKS_PER_PROCESS
from tessera_embeddings.orchestration.prefect.tasks.ingest import process_roi_reflectance


@flow(name="ingest_s2_roi_reflectance")
# jscpd:ignore-start: flow parameter docs shared with the S1 ingest flow; Prefect shows each flow's own
def ingest_s2_roi_reflectance(
    *,
    roi_zarr_path: str,
    start_date: str,
    end_date: str,
    store_path: str,
    processes: int = 4,
    min_valid_coverage: float = DEFAULT_MIN_VALID_COVERAGE,
    provider: str | None = None,
    collection: str | None = None,
    s2_sources: dict[int, tuple[str, str]] | None = None,
    storage_options: dict | None = None,
    stream_stac_monthly: bool = True,
    batch_dates: int | None = None,
    batch_blocks_per_process: int = BATCH_BLOCKS_PER_PROCESS,
    worker_env_overrides: dict[str, str] | None = None,
    allow_ingest_code_mismatch: bool = False,
    provenance: bool = False,
    s3_region: str | None = None,
) -> dict[str, Any]:
    """Ingest S2 L2A reflectance for an ROI, on worker processes in this container.

    Reads the Zarr ROI store for a WGS84 bounding box, queries STAC for intersecting tiles,
    and writes a mosaicked ``reflectance.zarr`` under ``store_path``. One process takes each
    4096-px block of each date from source read to stored object.

    Each batch of dates is planned and gated for cloud cover on a background thread while the previous
    one is written, so that costs wall clock only where the write cannot cover it.

    Args:
        roi_zarr_path: Any fsspec-compatible URI to the Zarr ROI store.
        start_date: Inclusive start date (``YYYY-MM-DD``).
        end_date: Inclusive end date (``YYYY-MM-DD``).
        store_path: Base path for satellite mosaics; ``reflectance.zarr`` is created under it.
        processes: Worker processes. State it for the machine: about 1.5 per vCPU this run may use,
            and 1 GB of memory each. A container on a shared box sees every core of the box, so it
            cannot be worked out here.
        min_valid_coverage: Minimum percentage of valid ROI pixels (from SCL) to keep a date.
        provider: STAC provider key, given together with ``collection`` or not at all. Neither
            reads the source the ingest's period table chooses for the window.
        collection: Collection alias within the provider.
        s2_sources: Which Sentinel-2 source each named calendar year reads, overriding the default
            table; see ``IngestSettings.s2_sources``.
        storage_options: fsspec storage options forwarded to the domain function.
        stream_stac_monthly: Query STAC one calendar month at a time, prefetching the next
            while the current is processed. Bounds retained items so a year-long window
            fits the worker; ``False`` is the rollback path only.
        batch_dates: The most consecutive passing dates landed as ONE commit, so one date's slow
            blocks run beside another's work. A mid-batch failure commits none of its dates, and the
            retry re-ingests exactly those. Identical stores either way. ``None`` caps it at
            ``AUTO_BATCH_DATES``.
        batch_blocks_per_process: How much a batch may write, in blocks per process. Sparse dates fill
            a batch up to ``batch_dates``; a date that would push it past the budget starts a new one.
        worker_env_overrides: Env vars merged into every worker process's environment for THIS
            run only, to A/B worker-side tuning (allocator, cache behaviour) one arm at a
            time. Not a configuration channel — anything meant to hold for every run belongs
            in ``ingest.block_pool.WORKER_ENV``.
        allow_ingest_code_mismatch: Resume a store built by different ingest code (off by default).
        provenance: Write the provenance record — each date's granule list and a per-pixel source
            index — into the mosaic (off by default; on by default in the global store's flows).

        s3_region: S3 region for the mosaic Icechunk store. ``None`` uses the storage
            layer's default (us-west-2); set it when the input bucket lives elsewhere, or
            the mosaic writes sign against the wrong region and fail after the preflight
            checks have already passed.

    Returns:
        ``IngestResult`` serialised as a dict (see
        :class:`tessera_embeddings.ingest.s2_roi.IngestResult`).
    """
    # jscpd:ignore-end
    watch_parent()  # a zone-year runs this flow in a child process, which must not outlive it
    log = get_run_logger()
    log.info("Starting ingest_s2_roi_reflectance for %s", roi_zarr_path)

    return process_roi_reflectance(
        roi_zarr_path=roi_zarr_path,
        start_date=start_date,
        end_date=end_date,
        store_path=store_path,
        min_valid_coverage=min_valid_coverage,
        provider=provider,
        collection=collection,
        s2_sources=s2_sources,
        storage_options=storage_options,
        stream_stac_monthly=stream_stac_monthly,
        batch_dates=batch_dates,
        batch_blocks_per_process=batch_blocks_per_process,
        allow_ingest_code_mismatch=allow_ingest_code_mismatch,
        provenance=provenance,
        s3_region=s3_region,
        processes=processes,
        worker_env_overrides=worker_env_overrides,
    )

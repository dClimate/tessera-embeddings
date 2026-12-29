"""Sentinel-1 OPERA RTC SAR ingestion flow for ROI-based regions.

The flow runs the ``process_roi_sar`` task shell in its own process, and the shell starts the worker
processes that read and store the pixels, all in one container on one machine.

EDL credentials enter at the **flow boundary**, as the ``EARTHDATA_USERNAME`` / ``EARTHDATA_PASSWORD``
env vars the Prefect work-pool job template injects — never inside a domain function. Hard rule #5. To
source them from a Prefect ``Secret`` block instead, read the block here in the flow body; an injected
callable cannot cross the deployment's JSON parameter boundary.
"""

# No `from __future__ import annotations`: `ingest-zone-year` runs this flow in a child process, and the
# copy it sends drops a name used only in a text annotation, so `S1Orbit` would not resolve there.

from typing import Any

from prefect import flow, get_run_logger

from tessera_embeddings.ingest.auth import get_s3_credentials
from tessera_embeddings.ingest.block_pool import watch_parent
from tessera_embeddings.ingest.s1_roi import S1Orbit
from tessera_embeddings.orchestration.prefect.tasks.ingest import process_roi_sar


@flow(name="ingest_s1_roi_sar")
def ingest_s1_roi_sar(
    *,
    roi_zarr_path: str,
    start_date: str,
    end_date: str,
    store_path: str,
    processes: int = 4,
    batch_days: int = 30,
    orbit: S1Orbit,
    use_s3_direct: bool = True,
    storage_options: dict | None = None,
    pipeline_batches: bool = True,
    narrow_windows_per_date: bool = True,
    worker_env_overrides: dict[str, str] | None = None,
    allow_ingest_code_mismatch: bool = False,
    provenance: bool = False,
    s3_region: str | None = None,
) -> dict[str, Any]:
    """Ingest OPERA RTC-S1 SAR for an ROI, on worker processes in this container.

    Args:
        roi_zarr_path: Any fsspec-compatible URI to the Zarr ROI store.
        start_date: Inclusive start date (``YYYY-MM-DD``).
        end_date: Inclusive end date (``YYYY-MM-DD``).
        store_path: Base path for satellite mosaics; creates
            ``sar_<orbit>.zarr`` underneath.
        processes: Worker processes; see the S2 flow for how to choose it.
        batch_days: Days per time batch.
        orbit: Orbit direction. Multi-orbit ingestion is a flow-level concern (call this
            flow twice).
        use_s3_direct: Use ASF in-region S3 endpoints (requires us-west-2 reachability). The OPERA
            bucket refuses the task's own role, so the flow then has the ingest fetch short-lived STS
            tokens from ASF's cumulus endpoint and renew them.
        storage_options: fsspec storage options forwarded to the domain function.
        narrow_windows_per_date: Write only the live windows a date's own imagery reaches,
            as the S2 path does. **Defaults ON**: six times fewer windows per date in both
            zones measured, worth 7-20% of per-date wall clock. Dates reaching NO live window
            are skipped unconditionally, independent of this flag.
        pipeline_batches: Prepare the NEXT batch's catalogue query while the current batch
            writes, so only the first batch pays its query on the critical path. **Defaults
            ON.** Look-ahead is one batch and not configurable: a batch's write is one long
            consume, so depth 1 covers it. Set False for a strictly serial query-then-write loop.
        worker_env_overrides: Env vars merged into every worker process's environment for THIS run
            only, to A/B worker-side tuning one arm at a time.
        allow_ingest_code_mismatch: Resume a store built by different ingest code (off by
            default).
        provenance: Write the provenance record — each date's granule list and a per-pixel source
            index — into the mosaic (off by default; on by default in the global store's flows).

        s3_region: S3 region for the mosaic Icechunk store. ``None`` uses the storage
            layer's default (us-west-2); set it when the input bucket lives elsewhere, or
            the mosaic writes sign against the wrong region and fail after the preflight
            checks have already passed.

    Returns:
        ``SarIngestResult`` serialised as a dict.
    """
    watch_parent()  # a zone-year runs this flow in a child process, which must not outlive it
    log = get_run_logger()
    log.info("Starting ingest_s1_roi_sar for %s (orbit=%s)", roi_zarr_path, orbit)

    return process_roi_sar(
        roi_zarr_path=roi_zarr_path,
        start_date=start_date,
        end_date=end_date,
        store_path=store_path,
        orbit=orbit,
        batch_days=batch_days,
        edl_credentials_fn=get_s3_credentials if use_s3_direct else None,
        use_s3_direct=use_s3_direct,
        storage_options=storage_options,
        pipeline_batches=pipeline_batches,
        narrow_windows_per_date=narrow_windows_per_date,
        allow_ingest_code_mismatch=allow_ingest_code_mismatch,
        provenance=provenance,
        s3_region=s3_region,
        processes=processes,
        worker_env_overrides=worker_env_overrides,
    )

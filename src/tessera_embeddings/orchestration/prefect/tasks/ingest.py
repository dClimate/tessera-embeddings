"""Prefect task shells for ingest domain functions.

Each shell gathers what the domain function cannot make for itself (the logger, the credentials, and
its workers), delegates to it, and converts the dataclass result to a dict at the boundary. The optical
shell runs in the flow's own process and starts a pool of worker processes beside it. The radar shell
runs on a Dask worker and takes the client from context.

This file is one of the few places in the package that imports from :mod:`prefect`. Domain
modules under ``ingest/`` never do.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict
from typing import Any

from dask.distributed import get_client  # noqa: TID251 — task shells fetch the client from context
from prefect import get_run_logger, task

from tessera_embeddings.config.ingest import INGEST_MANIFEST_SPLIT
from tessera_embeddings.ingest.block_pool import WORKER_ENV, BlockPool
from tessera_embeddings.ingest.roi_processing import DEFAULT_MIN_VALID_COVERAGE
from tessera_embeddings.ingest.s1_roi import S1Orbit, ingest_s1_roi_sar
from tessera_embeddings.ingest.s2_roi import BATCH_BLOCKS_PER_PROCESS, ingest_s2_roi_reflectance
from tessera_embeddings.storage.zarr_store import StorageOptions, credentials_provider, manifest_split


@task(name="process-roi-reflectance")
def process_roi_reflectance(
    *,
    roi_zarr_path: str,
    start_date: str,
    end_date: str,
    store_path: str,
    min_valid_coverage: float = DEFAULT_MIN_VALID_COVERAGE,
    provider: str | None = None,
    collection: str | None = None,
    s2_sources: dict[int, tuple[str, str]] | None = None,
    storage_options: StorageOptions = None,
    stream_stac_monthly: bool = True,
    pipeline_dates: bool = True,
    # ``int | None``, not ``int``: None is the value that means "the default cap"
    # (config.ingest.AUTO_BATCH_DATES), so an ``int``-annotated shell defaulting to 1 cannot
    # express it and pins any caller that omits the flag to never batching.
    batch_dates: int | None = None,
    batch_blocks_per_process: int = BATCH_BLOCKS_PER_PROCESS,
    allow_ingest_code_mismatch: bool = False,
    provenance: bool = False,
    s3_region: str | None = None,
    processes: int,
    worker_env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Prefect task: ingest S2 reflectance for one ROI, on ``processes`` worker processes it starts.

    Returns the domain dataclass as a dict (Prefect's UI displays dicts cleanly).

    Retry policy lives inside the domain function via tenacity, scoped to the
    ``write_dataset`` call. Do **not** add ``@task(retries=...)`` here — domain retries
    already cover the transient cases, and an outer retry re-runs the whole multi-day loop.
    """
    # The store writes below open the reflectance repo WITHOUT an explicit get_credentials,
    # so in a callback-only deployment they fall back to Icechunk's ambient chain and fail
    # to create or append the S3 mosaic. Gated on the store being on S3: the import pulls in
    # botocore, which lives only in the optional `aws` extra, so a local run must not need
    # it. The ROI's fsspec options default the same way, because a plain zarr read does not
    # travel on the Icechunk callback either.
    cred_provider_cm: Any = nullcontext()
    worker_env_cm: Any = nullcontext({})
    if store_path.startswith("s3://"):
        from tessera_embeddings.providers.aws.credentials import (
            iam_icechunk_credentials,
            iam_s3_storage_options,
            shared_role_credentials,
        )

        cred_provider_cm = credentials_provider(iam_icechunk_credentials)
        # Every worker resolves the role for itself, through the callables above. This process does it
        # once for all of them: the endpoint refuses hundreds of processes asking together.
        worker_env_cm = shared_role_credentials()
        if storage_options is None and roi_zarr_path.startswith("s3://"):
            # The CALLABLE, not its result: a role credential resolved once here is a
            # snapshot and an S2 leg outlives it (see the radar task's note).
            storage_options = iam_s3_storage_options

    # Shard the mosaic's manifests: the store is created and appended to entirely
    # within this call, so create and every later append see the same config.
    with cred_provider_cm, manifest_split(INGEST_MANIFEST_SPLIT), worker_env_cm as worker_env:
        env = {**WORKER_ENV, **worker_env, **(worker_env_overrides or {})}
        with BlockPool(processes, env=env) as pool:
            result = ingest_s2_roi_reflectance(
                roi_zarr_path=roi_zarr_path,
                start_date=start_date,
                end_date=end_date,
                store_path=store_path,
                pool=pool,
                min_valid_coverage=min_valid_coverage,
                provider=provider,
                collection=collection,
                s2_sources=s2_sources,
                log=get_run_logger(),
                storage_options=storage_options,
                stream_stac_monthly=stream_stac_monthly,
                pipeline_dates=pipeline_dates,
                s3_region=s3_region,
                batch_dates=batch_dates,
                batch_blocks_per_process=batch_blocks_per_process,
                allow_ingest_code_mismatch=allow_ingest_code_mismatch,
                provenance=provenance,
            )
    return asdict(result)


@task(name="process-roi-sar")
# jscpd:ignore-start: task shell signature mirroring the domain function it calls
def process_roi_sar(
    *,
    roi_zarr_path: str,
    start_date: str,
    end_date: str,
    store_path: str,
    orbit: S1Orbit,
    batch_days: int = 30,
    edl_credentials_fn: Callable[[], dict[str, str]] | None = None,
    apply_credentials_fn: Callable[[dict[str, str]], None] | None = None,
    use_s3_direct: bool = True,
    storage_options: StorageOptions = None,
    # Mirror the domain defaults: these shells forward knobs, so a default here that
    # disagrees with s1_roi.ingest_s1_roi_sar silently changes behaviour for any caller
    # that does not pass the flag explicitly.
    overlap_window_writes: bool = True,
    pipeline_batches: bool = True,
    narrow_windows_per_date: bool = True,
    allow_ingest_code_mismatch: bool = False,
    provenance: bool = False,
    s3_region: str | None = None,
) -> dict[str, Any]:
    """Prefect task: ingest S1 OPERA SAR for one ROI.

    The credential callbacks (``edl_credentials_fn``, ``apply_credentials_fn``) are forwarded
    as-is: hard rule #5 (secrets enter at flow entry only) means the *flow* builds the
    closures over Prefect Blocks / env vars and this shell never reads credentials directly.

    When ``use_s3_direct`` is set, IAM credentials are resolved in the Dask **worker**
    process where the store writes and ROI reads actually run — the worker holds the IAM
    role, and the live access key / secret / STS token stay off the orchestration boundary
    rather than crossing it as serialized parameters (hard rule #5):

    1. An IAM-resolving icechunk credential provider is registered for the duration of the
       ingest call, so store writes keep using IAM-role creds after ``set_s3_credentials``
       overwrites the ``AWS_*`` env vars with OPERA-scoped STS tokens. Scoped to a ``with``
       block so a reused Dask worker is not left pinned to it for later, unrelated opens.
    2. IAM ``storage_options`` are resolved for the ROI-mask reads, which face the same
       env-var overwrite.

    The botocore-backed helpers stay confined to providers/aws/ (imported lazily), keeping
    the storage layer cloud-agnostic per the architecture rules.
    """
    # jscpd:ignore-end
    cred_provider_cm: Any = nullcontext()
    if use_s3_direct:
        # Lazy import: providers.aws.credentials pulls in botocore, which lives only in the
        # optional `aws` extra, and a prefect-only install (e.g. Prefect on GCP) must be able
        # to import this task module without it.
        from tessera_embeddings.providers.aws.credentials import (
            iam_icechunk_credentials,
            iam_s3_storage_options,
        )

        cred_provider_cm = credentials_provider(iam_icechunk_credentials)

        if storage_options is None and roi_zarr_path.startswith("s3://"):
            # The CALLABLE, not its result. Resolved once it is a snapshot, and the role
            # credential behind it expires — an ECS task role lasts hours, which a radar leg
            # outlives, after which every mask read fails on a bucket our role can always
            # read. Passing the provider moves resolution to each read.
            storage_options = iam_s3_storage_options

    # manifest_split for the same reason as the S2 task: this mosaic is region-written once
    # per date batch, so an unsharded manifest makes each commit rewrite every ref so far.
    with cred_provider_cm, manifest_split(INGEST_MANIFEST_SPLIT):
        result = ingest_s1_roi_sar(
            roi_zarr_path=roi_zarr_path,
            start_date=start_date,
            end_date=end_date,
            store_path=store_path,
            client=get_client(),
            orbit=orbit,
            batch_days=batch_days,
            edl_credentials_fn=edl_credentials_fn,
            apply_credentials_fn=apply_credentials_fn,
            use_s3_direct=use_s3_direct,
            log=get_run_logger(),
            storage_options=storage_options,
            overlap_window_writes=overlap_window_writes,
            pipeline_batches=pipeline_batches,
            narrow_windows_per_date=narrow_windows_per_date,
            allow_ingest_code_mismatch=allow_ingest_code_mismatch,
            provenance=provenance,
            s3_region=s3_region,
        )
    return asdict(result)

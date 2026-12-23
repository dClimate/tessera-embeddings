"""Prefect task shells for ingest domain functions.

Each shell gathers what the domain function cannot make for itself (the logger, the credentials, and a
pool of worker processes), delegates to it, and converts the dataclass result to a dict at the boundary.
It runs in the flow's own process.

This file is one of the few places in the package that imports from :mod:`prefect`. Domain
modules under ``ingest/`` never do.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from typing import Any

from prefect import get_run_logger, task

from tessera_embeddings.config.ingest import INGEST_MANIFEST_SPLIT
from tessera_embeddings.ingest.block_pool import WORKER_ENV, BlockPool
from tessera_embeddings.ingest.roi_processing import DEFAULT_MIN_VALID_COVERAGE
from tessera_embeddings.ingest.s1_roi import S1Orbit, ingest_s1_roi_sar
from tessera_embeddings.ingest.s2_roi import BATCH_BLOCKS_PER_PROCESS, ingest_s2_roi_reflectance
from tessera_embeddings.storage.zarr_store import StorageOptions, credentials_provider, manifest_split


@contextmanager
def _worker_pool(processes: int, *, on_s3: bool, overrides: dict[str, str] | None) -> Generator[BlockPool]:
    """The leg's worker processes, on the pool's settings plus ``overrides``.

    ``on_s3`` says the workers will need this machine's role. Each resolves it for itself, through the
    providers it is handed, and the endpoint refuses hundreds of processes asking together, so this
    process asks once for all of them.
    """
    shared: Any = nullcontext({})
    if on_s3:
        from tessera_embeddings.providers.aws.credentials import shared_role_credentials

        shared = shared_role_credentials()
    with shared as role_env, BlockPool(processes, env={**WORKER_ENV, **role_env, **(overrides or {})}) as pool:
        yield pool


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
    on_s3 = store_path.startswith("s3://")
    if on_s3:
        from tessera_embeddings.providers.aws.credentials import (
            iam_icechunk_credentials,
            iam_s3_storage_options,
        )

        cred_provider_cm = credentials_provider(iam_icechunk_credentials)
        if storage_options is None and roi_zarr_path.startswith("s3://"):
            # The CALLABLE, not its result: a role credential resolved once here is a
            # snapshot and an S2 leg outlives it (see the radar task's note).
            storage_options = iam_s3_storage_options

    # Shard the mosaic's manifests: the store is created and appended to entirely
    # within this call, so create and every later append see the same config.
    with (
        cred_provider_cm,
        manifest_split(INGEST_MANIFEST_SPLIT),
        _worker_pool(processes, on_s3=on_s3, overrides=worker_env_overrides) as pool,
    ):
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
    use_s3_direct: bool = True,
    storage_options: StorageOptions = None,
    # Mirror the domain defaults: these shells forward knobs, so a default here that
    # disagrees with s1_roi.ingest_s1_roi_sar silently changes behaviour for any caller
    # that does not pass the flag explicitly.
    pipeline_batches: bool = True,
    narrow_windows_per_date: bool = True,
    allow_ingest_code_mismatch: bool = False,
    provenance: bool = False,
    s3_region: str | None = None,
    processes: int,
    worker_env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Prefect task: ingest S1 OPERA SAR for one ROI, on ``processes`` worker processes it starts.

    ``edl_credentials_fn`` is forwarded as-is: hard rule #5 (secrets enter at flow entry only) means
    the *flow* decides where they come from and this shell never reads them.

    What it returns reaches each worker with its blocks and lands in that worker's ``AWS_*``
    environment, which only the imagery reads use. Store writes and ROI-mask reads therefore must not
    resolve their credentials from the environment:

    1. An IAM-resolving icechunk credential provider is registered for the duration of the
       ingest call, and travels to the workers inside the session they write to.
    2. ``storage_options`` for the ROI-mask reads default to a provider that skips the environment too.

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
    on_s3 = store_path.startswith("s3://") or roi_zarr_path.startswith("s3://")
    # Nothing overwrites the environment on the signed-URL path, so keys in it are the deployment's own, and
    # the workers inherit them.
    own_keys = not use_s3_direct and "AWS_ACCESS_KEY_ID" in os.environ
    with (
        cred_provider_cm,
        manifest_split(INGEST_MANIFEST_SPLIT),
        _worker_pool(processes, on_s3=on_s3 and not own_keys, overrides=worker_env_overrides) as pool,
    ):
        result = ingest_s1_roi_sar(
            roi_zarr_path=roi_zarr_path,
            start_date=start_date,
            end_date=end_date,
            store_path=store_path,
            pool=pool,
            orbit=orbit,
            batch_days=batch_days,
            edl_credentials_fn=edl_credentials_fn,
            use_s3_direct=use_s3_direct,
            log=get_run_logger(),
            storage_options=storage_options,
            pipeline_batches=pipeline_batches,
            narrow_windows_per_date=narrow_windows_per_date,
            allow_ingest_code_mismatch=allow_ingest_code_mismatch,
            provenance=provenance,
            s3_region=s3_region,
        )
    return asdict(result)

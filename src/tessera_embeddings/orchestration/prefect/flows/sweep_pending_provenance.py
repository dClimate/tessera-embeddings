"""Finish the provenance records that fills left owing. Run by hand; nothing schedules it.

A fill publishes each run's provenance record beside its shard write and commits without waiting for
provenance, so a run can be committed with no record yet. Until the record exists the run keeps a
pending marker in its staging prefix, and its staging and mosaics, which provenance reads, are not
deleted (``orchestration/runners/zone_fill.py``). A fill normally settles its own runs before it
returns. A marker outlives its fill when provenance failed, or the fill died or stopped waiting with
provenance still running, and the campaign health check alerts on one that old. This flow is the
answer to that alert: it applies :func:`~tessera_embeddings.orchestration.runners.zone_fill.settle_provenance`
to every staged zone-year in scope.

No cluster: provenance runs on this flow's own runner, on ``copy_workers`` processes. It writes the
provenance store beside the registry and deletes staging and mosaics, so it needs the role a
campaign fill runs under, and a dense zone-year's provenance wants that fill's host size.
"""

from __future__ import annotations

from typing import Any

import fsspec
from prefect import flow, get_run_logger

from tessera_embeddings.config.paths import BucketPaths
from tessera_embeddings.orchestration.runners.zone_fill import settle_provenance
from tessera_embeddings.storage.zone_grid import canonicalize_zone


def staged_zone_years(staging_root: str, zones: list[str] | None, years: list[int] | None) -> list[str]:
    """Each ``{staging_root}/{zone}/{year}`` prefix that exists, narrowed to ``zones`` and ``years``."""
    fs, root = fsspec.url_to_fs(staging_root)
    fs.invalidate_cache()

    def children(path: str) -> list[str]:
        try:
            return [str(fs.unstrip_protocol(child)).rstrip("/") for child in fs.ls(path, detail=False)]
        except FileNotFoundError:
            return []

    zone_dirs = [f"{staging_root.rstrip('/')}/{canonicalize_zone(z)}" for z in zones] if zones else children(root)
    # A year is all digits. The campaign's root also holds ``updates/``, whose children are update names.
    return [
        base
        for zone_dir in zone_dirs
        for base in children(zone_dir)
        if (year := base.rsplit("/", 1)[-1]).isdigit() and (years is None or int(year) in years)
    ]


@flow(name="sweep-pending-provenance")
def sweep_pending_provenance(
    *,
    paths: BucketPaths,
    zones: list[str] | None = None,
    years: list[int] | None = None,
    min_age_hours: float = 12.0,
    update: str | None = None,
    store_name: str = "tessera",
    copy_workers: int | None = None,
    cleanup_staging: bool = True,
    cleanup_mosaics: bool = True,
    s3_region: str | None = None,
) -> dict[str, Any]:
    """Settle every pending provenance marker in scope that is at least ``min_age_hours`` old.

    Args:
        paths: Deployment storage contract. Markers are looked for under ``{outputs}/staging``.
        zones: Fill zones to sweep, e.g. ``["utm48n"]``; default every zone with staging.
        years: Years to sweep; default every year with staging.
        min_age_hours: Leave a marker written more recently than this alone. A fill waits for its
            own provenance for up to its trailing-assembly ceiling, so a marker younger than that may
            belong to provenance still running, and a run's provenance must never run twice at once. Lower it
            only when the fill that wrote the marker is known to have ended.
        update: Sweep this targeted update's staging instead of the campaign's.
        store_name: Global-store repo basename; only an update's staging root depends on it.
        copy_workers: Processes for each run's provenance; default the publication's own.
        cleanup_staging: Delete a settled run's staging.
        cleanup_mosaics: Delete a settled zone-year's mosaics once no run of it is marked. Turn
            off where the mosaics were not ingested by the campaign and are not its to delete.
        s3_region: Region of the stores, when it is not Icechunk's default.

    Returns:
        ``{"zone_years": n, "markers": {marker path: outcome}}``, the outcomes being
        :func:`~tessera_embeddings.orchestration.runners.zone_fill.settle_provenance`'s.
    """
    log = get_run_logger()
    # Lazy AWS import so the flow file imports on non-AWS machines (arch tests).
    from tessera_embeddings.providers.aws.credentials import iam_icechunk_credentials

    staging_root = (
        paths.update_staging(update, paths.global_store(store_name))
        if update is not None
        else f"{paths.outputs.rstrip('/')}/staging"
    )
    bases = staged_zone_years(staging_root, zones, years)
    log.info("Sweeping pending provenance under %s: %d staged zone-year(s) in scope", staging_root, len(bases))
    markers = settle_provenance(
        bases,
        log=log,
        get_credentials=iam_icechunk_credentials,
        s3_region=s3_region,
        copy_workers=copy_workers,
        cleanup_staging=cleanup_staging,
        cleanup_mosaics=cleanup_mosaics,
        min_age_hours=min_age_hours,
    )
    for path, outcome in markers.items():
        log.info("Pending provenance %s: %s", path, outcome)
    return {"zone_years": len(bases), "markers": markers}

"""Finish the provenance records that fills left owing. Run by hand; nothing schedules it.

A fill publishes each run's provenance record beside its shard write and commits without waiting for
provenance, so a run can be committed with no record yet. Until the record exists the run keeps a
pending marker in its staging prefix, and its staging and mosaics, which provenance reads, are not
deleted (``orchestration/runners/zone_fill.py``). A fill normally settles its own runs before it
returns. A marker outlives its fill when provenance failed, or the fill died or stopped waiting with
provenance still running, and the campaign health check alerts on an old one. This flow is the
answer to that alert: it applies :func:`~tessera_embeddings.orchestration.runners.zone_fill.settle_provenance`
to every staged zone-year in scope.

**It can run while a campaign does.** It acts on a marker only when both hold:

1. The store records the marker's zone-year complete. A complete zone-year is never filled again,
   so nothing will resume from that run's staging. With the marker's run in it, the run's record
   is published; a fill's run that another run superseded owes none and is only cleaned up.
2. No fill flow run that has not ended lists the zone-year in its parameters. Such a fill may still
   be running the run's provenance, which must never run twice at once.

Every other marker is left alone and logged with the reason; the campaign health check keeps
alerting on one that grows old. The flow run ends FAILED only when settling a marker failed, naming
each. It refuses to start while another sweep has not ended.

No cluster: provenance runs on this flow's own runner, on ``copy_workers`` processes. It writes the
provenance store beside the registry and deletes staging and mosaics, so it needs the role a
campaign fill runs under, and a dense zone-year's provenance wants that fill's host size.
"""

from __future__ import annotations

from typing import Any

import fsspec
from prefect import flow, get_run_logger
from prefect.client.orchestration import get_client
from prefect.client.schemas.filters import (
    FlowFilter,
    FlowFilterName,
    FlowRunFilter,
    FlowRunFilterState,
    FlowRunFilterStateType,
)
from prefect.runtime import flow_run as flow_run_ctx
from prefect.states import StateType

from tessera_embeddings.config.paths import BucketPaths
from tessera_embeddings.orchestration.runners.zone_fill import settle_provenance
from tessera_embeddings.storage.zone_grid import canonicalize_zone

SWEEP_FLOW = "sweep-pending-provenance"
#: The flows that run provenance. The campaign driver only dispatches these, each with its cells.
FILL_FLOWS = ("fill-zones-sequential", "fill-zone-year")


class ProvenanceSweepIncompleteError(RuntimeError):
    """Settling some markers failed; the message names each and why."""


def _live_runs(*flow_names: str) -> list[Any]:
    """The runs of these flows that have not reached a terminal state: a scheduled or paused one counts."""
    ended = [StateType.COMPLETED, StateType.FAILED, StateType.CRASHED, StateType.CANCELLED]
    with get_client(sync_client=True) as client:
        # shortcut: one page (the server's default, 200 runs); page if more fills could ever be live at once.
        return client.read_flow_runs(
            flow_filter=FlowFilter(name=FlowFilterName(any_=list(flow_names))),
            flow_run_filter=FlowRunFilter(state=FlowRunFilterState(type=FlowRunFilterStateType(not_any_=ended))),
        )


def _named(run: Any) -> str:  # noqa: ANN401 — Prefect FlowRun
    return f"{run.name} ({run.id}, {run.state.type.value if run.state else 'no state'})"


def live_fill_listing(zone: str, year: int) -> str | None:
    """The fill flow run that has not ended and lists this zone-year in its parameters, if any.

    A fill names every zone-year it will touch: ``cells``, or ``zone`` and ``year``. One with no
    ``cells`` (an update run by hand takes its plan's) or with parameters that do not parse is
    taken to list every zone-year, since it cannot be ruled out.
    """
    for run in _live_runs(*FILL_FLOWS):
        parameters = run.parameters or {}
        try:
            cells = [(parameters["zone"], parameters["year"])] if "zone" in parameters else parameters["cells"]
            listed = any(canonicalize_zone(z) == zone and int(y) == year for z, y in cells)
        except Exception:
            listed = True
        if listed:
            return f"fill flow run {_named(run)} has not ended and lists this zone-year"
    return None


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


@flow(name=SWEEP_FLOW)
def sweep_pending_provenance(
    *,
    paths: BucketPaths,
    zones: list[str] | None = None,
    years: list[int] | None = None,
    update: str | None = None,
    store_name: str = "tessera",
    copy_workers: int | None = None,
    cleanup_staging: bool = True,
    cleanup_mosaics: bool = True,
    s3_region: str | None = None,
) -> dict[str, Any]:
    """Settle every pending provenance marker in scope that is safe to settle; fail if settling one failed.

    Args:
        paths: Deployment storage contract. Markers are looked for under ``{outputs}/staging``.
        zones: Fill zones to sweep, e.g. ``["utm48n"]``; default every zone with staging.
        years: Years to sweep; default every year with staging.
        update: Sweep this targeted update's staging instead of the campaign's.
        store_name: Global-store repo basename; only an update's staging root depends on it.
        copy_workers: Processes for each run's provenance; default the publication's own.
        cleanup_staging: Delete a settled run's staging.
        cleanup_mosaics: Delete a settled zone-year's mosaics once no run of it is marked, where the
            marker says its fill was allowed to (it ingested them). Turn off to keep them regardless.
        s3_region: Region of the stores, when it is not Icechunk's default.

    Returns:
        ``{"zone_years": n, "markers": {marker path: outcome}}``, each outcome ``"settled"``,
        ``"superseded: no record owed"`` or ``"left alone: <why>"``.

    Raises:
        RuntimeError: Another sweep has not ended; nothing was touched.
        ProvenanceSweepIncompleteError: After settling every marker it could, if any ended some
            other way; the message names each with its outcome. A marker left alone does not raise.
    """
    log = get_run_logger()
    if others := [_named(r) for r in _live_runs(SWEEP_FLOW) if str(r.id) != str(flow_run_ctx.id)]:
        raise RuntimeError(
            f"{SWEEP_FLOW} refused to start: another sweep has not ended: {'; '.join(others)}. Nothing was touched."
        )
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
        busy=live_fill_listing,
    )
    for path, outcome in markers.items():
        log.info("Pending provenance %s: %s", path, outcome)
    fine = ("settled", "superseded:", "left alone:")
    if failed := [f"{path}: {outcome}" for path, outcome in markers.items() if not outcome.startswith(fine)]:
        raise ProvenanceSweepIncompleteError(
            f"{SWEEP_FLOW} failed on {len(failed)} of {len(markers)} pending marker(s): {'; '.join(failed)}"
        )
    return {"zone_years": len(bases), "markers": markers}

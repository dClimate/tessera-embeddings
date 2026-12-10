"""Finish the provenance records that fills left owing. Run by hand; nothing schedules it.

A run whose record is still owed keeps a pending marker, its staging and its mosaics. This flow
settles every marker in scope that is safe to settle while a campaign runs
(:func:`~tessera_embeddings.orchestration.runners.zone_fill.settle_provenance`); the two conditions,
and what happens to the rest, are in the provenance section of ``inference/README.md``. No cluster:
provenance runs on this flow's own runner, so it needs the role a campaign fill runs under.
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
    FlowRunFilterExpectedStartTime,
    FlowRunFilterState,
    FlowRunFilterStateType,
)
from prefect.client.schemas.sorting import FlowRunSort
from prefect.runtime import flow_run as flow_run_ctx
from prefect.states import StateType

from tessera_embeddings.config.paths import BucketPaths
from tessera_embeddings.inference.provenance_publish import ProvenanceAccess
from tessera_embeddings.orchestration.prefect.flows._child_runs import _PAGE
from tessera_embeddings.orchestration.runners.zone_fill import settle_provenance
from tessera_embeddings.storage.zone_grid import canonicalize_zone

SWEEP_FLOW = "sweep-pending-provenance"
#: The flows that run provenance, each naming its cells: the fills, and a fill's provenance flow run.
FILL_FLOWS = ("fill-zones-sequential", "fill-zone-year", "publish-zone-provenance")


class ProvenanceSweepIncompleteError(RuntimeError):
    """Settling some markers failed; the message names each and why."""


def _live_runs(*flow_names: str) -> list[Any]:
    """The runs of these flows that have not reached a terminal state: a scheduled or paused one counts.

    Raises:
        RuntimeError: Paging cannot prove it reached every such run.
    """
    ended = [StateType.COMPLETED, StateType.FAILED, StateType.CRASHED, StateType.CANCELLED]
    runs: dict[Any, Any] = {}
    after = None
    with get_client(sync_client=True) as client:
        # Paged by expected start time, not offset: a run that ends between pages leaves the filtered
        # list, and an offset would then skip the run behind it. Each page starts at the last one's
        # final time (inclusive), so runs already seen are dropped by id.
        while True:
            page = client.read_flow_runs(
                flow_filter=FlowFilter(name=FlowFilterName(any_=list(flow_names))),
                flow_run_filter=FlowRunFilter(
                    state=FlowRunFilterState(type=FlowRunFilterStateType(not_any_=ended)),
                    expected_start_time=FlowRunFilterExpectedStartTime(after_=after),
                ),
                sort=FlowRunSort.EXPECTED_START_TIME_ASC,
                limit=_PAGE,
            )
            new = [r for r in page if r.id not in runs]
            runs.update((r.id, r) for r in new)
            if len(page) < _PAGE:
                return list(runs.values())
            if not new:  # a full page sharing one start time: the runs behind it cannot be reached
                raise RuntimeError(f"could not list live runs completely: {_PAGE} share one expected start time")
            after = page[-1].expected_start_time


def _named(run: Any) -> str:  # noqa: ANN401 — Prefect FlowRun
    return f"{run.name} ({run.id}, {run.state.type.value if run.state else 'no state'})"


def live_fill_listing(zone: str, year: int) -> str | None:
    """The fill or provenance flow run that has not ended and lists this zone-year in its parameters, if any.

    A fill names every zone-year it will touch: ``cells``, or ``zone`` and ``year``. One with no
    ``cells`` (an update run by hand takes its plan's) or with parameters that do not parse is
    taken to list every zone-year, since it cannot be ruled out; so is every run, when they cannot
    all be listed.
    """
    try:
        live = _live_runs(*FILL_FLOWS)
    except RuntimeError as e:
        return f"{e}; treated as listed"
    for run in live:
        parameters = run.parameters or {}
        try:
            cells = [(parameters["zone"], parameters["year"])] if "zone" in parameters else parameters["cells"]
            listed = any(canonicalize_zone(z) == zone and int(y) == year for z, y in cells)
        except Exception:
            listed = True
        if listed:
            return f"flow run {_named(run)} has not ended and lists this zone-year"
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
        s3_region: Region of the stores, when it is not Icechunk's default.

    Returns:
        ``{"zone_years": n, "markers": {marker path: outcome}}``, each outcome ``"settled"``,
        ``"superseded: no record owed"`` or ``"left alone: <why>"``; a ``"failed: <why>"`` raises.

    Raises:
        RuntimeError: Another sweep has not ended; nothing was touched.
        ProvenanceSweepIncompleteError: After settling every marker it could, if settling any
            failed; the message names each with its outcome. A marker left alone does not raise.
    """
    log = get_run_logger()
    if others := [_named(r) for r in _live_runs(SWEEP_FLOW) if str(r.id) != str(flow_run_ctx.id)]:
        raise RuntimeError(
            f"{SWEEP_FLOW} refused to start: another sweep has not ended: {'; '.join(others)}. Nothing was touched."
        )
    # Lazy AWS import so the flow file imports on non-AWS machines (arch tests).
    from tessera_embeddings.providers.aws.credentials import iam_icechunk_credentials

    staging_root = paths.staging_root(paths.global_store(store_name), update)
    bases = staged_zone_years(staging_root, zones, years)
    log.info("Sweeping pending provenance under %s: %d staged zone-year(s) in scope", staging_root, len(bases))
    markers = settle_provenance(
        bases,
        access=ProvenanceAccess(iam_icechunk_credentials, s3_region=s3_region),
        log=log,
        copy_workers=copy_workers,
        busy=live_fill_listing,
    )
    for path, outcome in markers.items():
        log.info("Pending provenance %s: %s", path, outcome)
    if failed := [f"{path}: {outcome}" for path, outcome in markers.items() if outcome.status == "failed"]:
        raise ProvenanceSweepIncompleteError(
            f"{SWEEP_FLOW} failed on {len(failed)} of {len(markers)} pending marker(s): {'; '.join(failed)}"
        )
    return {"zone_years": len(bases), "markers": {path: str(outcome) for path, outcome in markers.items()}}

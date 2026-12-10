"""Publish one zone-year run's provenance record on a machine of its own, then settle the run.

A campaign fill dispatches this when a marked run's assembly starts
(:func:`provenance_dispatcher`), so the record and the shard write do not share the fill's
processors. Whichever of the two ends second settles the run; the provenance section of
``inference/README.md`` says how. No cluster: provenance runs on this flow's own runner, under the
role a campaign fill runs under.
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Any

from prefect import flow, get_run_logger
from prefect.client.orchestration import get_client
from prefect.client.schemas.filters import FlowRunFilter, FlowRunFilterIdempotencyKey
from prefect.deployments import run_deployment

from tessera_embeddings.inference.provenance_publish import ProvenanceAccess
from tessera_embeddings.orchestration.runners.zone_fill import DispatchProvenance, publish_marked_run

PUBLISH_FLOW = "publish-zone-provenance"


def provenance_dispatcher(deployment: str, s3_region: str | None) -> DispatchProvenance:
    """What a fill calls to create a run's provenance flow run, once per run id, without waiting for it.

    The idempotency key, the run's staging prefix, gives a retried assembly or a re-dispatched fill
    the run that already exists, so one record is never published by two runs at once. A run that
    FAILED is therefore not dispatched again; it is retried by hand. ``timeout=0`` returns once the
    run exists. The server may create the run and still fail the call, so a failed call is made once
    more. If that fails too, the fill publishes the record itself (this raises) only when a lookup
    by key succeeds and finds no run; a lookup that fails counts as dispatched, so the marker waits
    for that run or the sweep rather than risk two publishers.
    """

    def dispatch(zone: str, year: int, staging_base: str, run_id: str) -> None:
        parameters = {
            "zone": zone,
            "year": year,
            "staging_base": staging_base,
            "run_id": run_id,
            "s3_region": s3_region,
        }
        key = f"provenance-{staging_base}/{run_id}"
        create = partial(run_deployment, deployment, parameters=parameters, idempotency_key=key, timeout=0)
        try:
            create()
        except Exception:  # the server may have created the run before failing; the key returns that one
            try:
                create()
            except Exception:
                try:
                    found = _runs_with_key(key)
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Could not tell whether provenance flow run %s exists; its marker is left for it or the sweep",
                        key,
                    )
                    return
                if not found:
                    raise

    return dispatch


def _runs_with_key(key: str) -> list[Any]:
    with get_client(sync_client=True) as client:
        return client.read_flow_runs(
            flow_run_filter=FlowRunFilter(idempotency_key=FlowRunFilterIdempotencyKey(any_=[key])), limit=1
        )


@flow(name=PUBLISH_FLOW)
def publish_zone_provenance(
    *,
    zone: str,
    year: int,
    staging_base: str,
    run_id: str,
    s3_region: str | None = None,
    copy_workers: int | None = None,
) -> dict[str, Any]:
    """Publish the marked run's record, then settle the run if its commit has landed.

    Args:
        zone: The fill zone, e.g. ``"utm48n"``. With ``year``, what the sweep reads to leave this
            zone-year alone while this run has not ended.
        year: The run's year.
        staging_base: The zone-year's staging prefix; the marker is ``{staging_base}/{run_id}/``.
        run_id: The staging run id.
        s3_region: Region of the stores, when it is not Icechunk's default.
        copy_workers: Processes copying the record's shards; default the publication's own.

    Returns:
        ``{"outcome": ...}``: ``"settled"``, ``"superseded: no record owed"``, or ``"left alone: ..."``
        when the commit has not landed yet, which its fill then settles.

    Raises:
        RuntimeError: The record was not published, or settling failed; the marker and what it names are kept.
    """
    log = get_run_logger()
    # Lazy AWS import so the flow file imports on non-AWS machines (arch tests).
    from tessera_embeddings.providers.aws.credentials import iam_icechunk_credentials

    access = ProvenanceAccess(iam_icechunk_credentials, s3_region=s3_region)
    outcome = publish_marked_run(staging_base, run_id, access, log=log, copy_workers=copy_workers)
    log.info("Provenance flow run for zone=%s year=%d run_id=%s: %s", zone, year, run_id, outcome)
    if outcome.status == "failed":
        raise RuntimeError(
            f"{PUBLISH_FLOW} {zone}/{year} run {run_id}: {outcome}. Retry this flow run once the cause is fixed."
        )
    return {"outcome": str(outcome)}

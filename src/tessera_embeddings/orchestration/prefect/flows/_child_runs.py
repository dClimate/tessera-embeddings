"""Cancel a flow's child deployment runs when the parent is cancelled or crashes.

A flow that dispatches work with ``run_deployment``/``arun_deployment`` gets an independently
scheduled child run. Killing the parent does not touch it: the child keeps going, keeps writing,
and keeps its container or Ray fleet billing. Prefect's subflow link does not cover it either: the server
cancels a subflow only when its parent ends CANCELLED, never when the parent CRASHED, and the chained
fill dispatches each cell's validation run from a worker thread, without the link.

The mechanism is a deterministic TAG derived from the parent's flow-run id alone. Prefect runs
terminal hooks in a FRESH import of the module after killing the flow process, so nothing in
memory survives to tell the hook what it started; a tag it can re-derive from its ``flow_run``
argument is the only thing that does. The parent stamps the tag on every child it dispatches, and
the hook asks the server for live runs carrying it.

Register the hook as BOTH ``on_cancellation`` and ``on_crashed`` — a crashed parent orphans
children exactly like a cancelled one — and keep it idempotent: cancelling a parent and a child
together delivers the transition twice.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from prefect import Flow
from prefect.client.orchestration import get_client
from prefect.client.schemas.objects import FlowRun, State
from prefect.flow_engine import run_flow_in_subprocess
from prefect.states import Cancelled, Cancelling, Crashed, Pending, StateType

#: Runs fetched per page when sweeping children by tag. Prefect's server-side default is 200;
#: asking explicitly is what makes "a short page means the last page" true.
_PAGE = 200

#: How long a cancelled run is given to reach a terminal state before a caller stops waiting on it.
#: Generous: Prefect's cancellation is asynchronous — the server marks the run Cancelling and a
#: worker acts on it — and a mid-write child finishes its commit first. Waiting is cheap next to
#: the alternative, which is two writers on one prefix.
#:
#: Lives here rather than beside either caller because two layers spend it, one per level of the
#: run tree: a parent waits this long for its own children before it goes terminal, and anything
#: re-dispatching over that parent's work must allow the SAME budget again for the level below,
#: whose cancellation nothing waited for. One constant, so the two cannot disagree about how long
#: an asynchronous cancellation takes.
CANCELLATION_CONFIRM_S = 300.0


def child_run_tag(prefix: str, flow_run_id: object) -> str | None:
    """The tag a parent stamps on its children, or ``None`` outside a flow run.

    ``None`` means there is no id to derive from (a direct ``.fn`` call in tests), in which case
    children simply go untagged and the hook has nothing to sweep.
    """
    return f"{prefix}:{flow_run_id}" if flow_run_id else None


async def run_in_own_process(child: Flow, *, parameters: dict[str, Any], tags: list[str] | None) -> FlowRun:
    """Run ``child`` in a process of its own on this machine, and return its settled flow run.

    The run is recorded like a dispatched one, so its logs, state and duration read the same. No worker
    manages it, though: a process that dies without reporting is marked crashed here, and one still going
    when the caller is cancelled is killed. ``child`` must end itself if this process is killed
    (:func:`tessera_embeddings.ingest.block_pool.watch_parent`).
    """
    async with get_client() as client:
        flow_run = await client.create_flow_run(child, parameters=parameters, tags=tags, state=Pending())
    process = run_flow_in_subprocess(child, flow_run=flow_run, parameters=parameters)
    try:
        await asyncio.to_thread(process.join)
    finally:
        process.kill()
    async with get_client() as client:  # a new one: a leg outlives any idle connection
        settled = await client.read_flow_run(flow_run.id)
        if settled.state is None or not settled.state.is_final():
            crashed: State = Crashed(message=f"its process ended with exit code {process.exitcode}")
            await client.set_flow_run_state(flow_run.id, crashed, force=True)
            settled = await client.read_flow_run(flow_run.id)
    return settled


def make_child_cancel_hook(prefix: str, what: str, *, own_process: bool = False) -> Callable[..., None]:
    """A cancellation/crash hook that cancels live children tagged with ``prefix``.

    ``what`` names the children in log messages ("child ingest run", "campaign child run") — the
    operator reading a cancelled run's logs needs to know which fleet was swept.

    ``own_process`` is for children started by :func:`run_in_own_process`. They died with the parent and no
    worker would act on ``Cancelling``, so they go straight to ``Cancelled``.

    Returned as ``Callable[..., None]`` rather than a concrete three-argument type: Prefect's
    ``FlowStateHook`` is declared with ``*args, **kwargs``, and a precise signature here fails to
    match it at the registration site.

    Every failure here is logged and swallowed. This runs while the flow is already terminating,
    and a hook that raises would mask the flow's own terminal state; the log line names the tag so
    the sweep can be finished by hand.
    """

    def _hook(flow: object, flow_run: object, state: object) -> None:  # noqa: ARG001
        log = logging.getLogger(__name__)
        tag = child_run_tag(prefix, getattr(flow_run, "id", None))
        if not tag:
            log.warning("No flow-run id — cannot sweep %ss by tag. Check the Prefect UI manually.", what)
            return
        try:
            from prefect.client.schemas.filters import FlowRunFilter, FlowRunFilterTags

            with get_client(sync_client=True) as client:
                # PAGE. `limit=None` takes the server default (200), and a campaign dispatches one
                # child per (zone, year) — thousands over its life, all carrying this tag long
                # after they finish. A live child outside the first page would never be cancelled,
                # and its Ray fleet would keep billing and keep writing the mosaic a retry is
                # about to rebuild. Filtering to live states server-side would be cheaper, but the
                # state filter decides which runs a page contains, so getting the terminal-state
                # set wrong fails silently in exactly the same way — page over everything and
                # judge finality locally, where `is_final()` is the authority.
                live: list[Any] = []
                offset = 0
                while True:
                    page = client.read_flow_runs(
                        flow_run_filter=FlowRunFilter(tags=FlowRunFilterTags(all_=[tag])),
                        limit=_PAGE,
                        offset=offset,
                    )
                    live.extend(r for r in page if r.state is None or not r.state.is_final())
                    if len(page) < _PAGE:
                        break
                    offset += len(page)
                if live:
                    log.warning("Cancelling %d live %s(s) tagged %r", len(live), what, tag)
                for r in live:
                    try:
                        client.set_flow_run_state(r.id, state=Cancelled() if own_process else Cancelling())
                    except Exception:
                        log.warning("Could not cancel %s %s", what, r.id, exc_info=True)
        except Exception:
            log.warning("%s sweep failed — check the Prefect UI for tag %r", what.capitalize(), tag, exc_info=True)

    return _hook


def _check_completed(flow_run: object, stage: str) -> None:
    """Raise if a child flow run did not complete successfully."""
    state = getattr(flow_run, "state", None)
    if state is None or state.type != StateType.COMPLETED:
        state_name = state.name if state else "UNKNOWN"
        raise RuntimeError(f"{stage} did not complete successfully (state={state_name})")

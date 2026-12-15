"""Fill many zones of one campaign year through a SINGLE shared Ray cluster.

Filling one cell per run (:mod:`.fill_zone_year`) provisions a cluster per (zone, year),
re-paying ``ray up`` (~5-10 min), per-worker EC2 bringup, the model-load cold start, and a
fresh roll of the EC2 capacity dice every time. This flow amortizes all of it: ONE cluster,
ONE set of actors, zones streamed **near-sequentially** — strictly ordered, the next zone's
tiles interleaving only once the current zone's queue is exhausted, so zone tails never idle
the fleet and actors are never re-created between zones. The stream itself (interleaving, ingest look-ahead,
trailing assembly) belongs to
:mod:`tessera_embeddings.orchestration.runners.sequential_fill`; this flow supplies the
Prefect-facing pieces (deployment-backed ingest, fingerprinted run_ids, per-cell config,
the shared session) and the cluster, with ``idle_timeout_minutes`` raised so
ingest-starved gaps in the stream never shed workers.

Cheap cells never touch the cluster: complete cells are retagged and all-ocean cells
marked complete-empty *before* Ray is provisioned, and an all-ocean cell is never
ingested at all. Live cells are ordered largest-first (clamped
``min(num_actors, live tiles)`` requests) so the autoscaled fleet only ever shrinks.

Triage also preflights each live cell's OPTICAL source
(:func:`tessera_embeddings.ingest.source_coverage.preflight_optical_source`) when this flow
will ingest, refusing a doomed cell in seconds instead of after its ingest has run and the
shared fleet is up. It refuses only on a POSITIVE finding of absence — probes of the
ingest's own catalogue, over boxes jointly covering all live land, window padded per the
solar-day convention, all cleanly empty — a condition under which even the
``allow_partial_window``-relaxed gate must fail. A pass does not mean buildable (a catalogue
hit is provisional; the fill's gates remain the authority), and an inconclusive probe passes
the cell through: losing a buildable cell to a flaky check costs campaign coverage, which is
worse than the cluster time it saves. Refused cells are reported as ``no_optical`` and, outside
an update, marked complete with no data, ``runs[year].empty_reason`` saying why;
``ingest=False`` skips the preflight, since pre-built mosaics, not the catalogue, are then the
source of truth.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, CancelledError, Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, nullcontext
from functools import cache, partial
from typing import TYPE_CHECKING, Any, cast

from prefect import flow, get_run_logger
from prefect.client.orchestration import get_client
from prefect.context import FlowRunContext
from prefect.deployments import run_deployment
from prefect.runtime import flow_run as flow_run_ctx
from prefect.states import Cancelling

from tessera_embeddings.config.fault_injection import WITHHOLD_WORK, FaultInjection, hard_exit_after_flush
from tessera_embeddings.config.inference import ami_ssm_name_for_model, checkpoint_filename, run_id_prefix
from tessera_embeddings.config.ingest import IngestSettings
from tessera_embeddings.config.paths import BucketPaths
from tessera_embeddings.config.store_layout import SHARD_PX
from tessera_embeddings.config.time_windows import TimeWindow, parse_time_window
from tessera_embeddings.inference.data_loading import check_time_window_coverage, resolve_s1_orbit
from tessera_embeddings.inference.orchestration_helpers import build_inference_config
from tessera_embeddings.inference.runner import run_inference
from tessera_embeddings.inference.scheduling import WorkItem
from tessera_embeddings.ingest.source_coverage import SourceFinding, preflight_optical_source
from tessera_embeddings.orchestration.prefect.flows._cell_validation import (
    ValidationTarget,
    dispatch_cell_validation,
    validation_run_tag,
)
from tessera_embeddings.orchestration.prefect.flows._child_runs import (
    CANCELLATION_CONFIRM_S,
    _check_completed,
    child_run_tag,
    make_child_cancel_hook,
)
from tessera_embeddings.orchestration.prefect.flows._fleet_gate import FleetGate, fair_share_width, pause_signal
from tessera_embeddings.orchestration.prefect.flows._overrides import set_overrides
from tessera_embeddings.orchestration.prefect.flows._ray_lifecycle import (
    activate,
    deactivate,
    ray_cleanup_on_cancellation,
)
from tessera_embeddings.orchestration.prefect.flows.fill_zone_year import _optical_min_obs_from_store
from tessera_embeddings.orchestration.prefect.flows.publish_zone_provenance import provenance_dispatcher
from tessera_embeddings.orchestration.prefect.flows.run_global_campaign import (
    _ingest_dispatch_params,
    _resolve_ami_id,
    _resolve_code_identity,
    _resolve_env_image_uri,
    _staging_run_id,
)
from tessera_embeddings.orchestration.runners.ordered_pool import OrderedPool
from tessera_embeddings.orchestration.runners.sequential_fill import (
    PreparedCell,
    SequentialCell,
    TrailingAssemblyWedgedError,
    fill_zones_sequential,
)
from tessera_embeddings.orchestration.runners.zone_fill import (
    ZonePlan,
    assemble_zone_year,
    assert_calendar_year_window,
    delete_mosaics_unless_pending,
    fill_zone_year,
    plan_zone_inference,
    zone_live_tile_count,
    zone_year_complete,
    zone_year_on_axis,
)
from tessera_embeddings.storage.campaign import empty_mark_refusal
from tessera_embeddings.storage.global_store import open_global_repo, store_model_version
from tessera_embeddings.storage.update import (
    applied_optical_min_obs,
    check_no_tightening,
    check_radar_policy,
    finish_update,
    load_update,
    update_states,
)
from tessera_embeddings.storage.zarr_store import get_root_attr
from tessera_embeddings.storage.zone_grid import canonicalize_zone

if TYPE_CHECKING:
    import icechunk

    from tessera_embeddings.config.inference import InferenceConfig
    from tessera_embeddings.orchestration.runners.zone_fill import ZoneFillHandoff

# How often a cell-ingest worker polls its child flow run for a terminal state. Ingests run
# tens of minutes, so this granularity is noise; shutdown doesn't wait on it (pollers wake
# immediately via the _stopping event).
_INGEST_POLL_S = 15.0
# Consecutive read_flow_run errors a poller tolerates. A transient Prefect API/network blip
# must not fail the ingest wait or, worse, deregister a still-running child so shutdown can no
# longer cancel it; a PERSISTENT failure raises, leaving the id registered so shutdown's sweep
# can still reach the live child.
_INGEST_POLL_MAX_ERRORS = 10
# Lease on a held fleet-wide ingest slot, renewed in the background for the life of the
# ingest; generous so a slow renewal round-trip never drops the slot.
_INGEST_LEASE_S = 900.0


class _DeploymentCellInputs:
    """Ingest-deployment adapter satisfying the runner's ``CellInputs`` protocol.

    ``start`` submits a worker thread that creates the ingest flow run
    (``run_deployment(timeout=0)``, returning immediately with the run's id) and then POLLS
    it to a terminal state, so a cell's ``wait`` is a future join and the child run's id is
    known while it executes: ``shutdown`` can cancel every in-flight ingest instead of
    orphaning children that keep writing after the parent failed (a quick retry would then
    race the orphan on the same mosaic prefix). The flow submits every cell of a cluster at
    once into an :class:`OrderedPool`, which runs ``width()`` of them at a time in submission
    (densest-first) order, re-reading the width as it goes (on a campaign, :func:`fair_share_width`),
    and the cluster requests GPUs as soon as any one mosaic lands (``wait_first``), or after an
    optional hold for a backlog (``hold_for_backlog``). The hard ceiling is ``ingest_limit_name``,
    a Prefect global concurrency limit shared by every cluster; the clusters are separate flow
    runs, so only a server-side gate can bound them together, and only admitted cells reach it.
    ``cleanup`` deletes only mosaics THIS adapter produced (a cell never started here is someone
    else's input).

    Each ingest run is created as a subflow of the fill (``_dispatch_and_wait``), so the UI lists
    it under the fill. Cancellation does not rely on that link: a crashed fill gets no
    server-side cascade, so the tag and ``shutdown`` stay the mechanism.
    """

    def __init__(
        self,
        *,
        deployment: str,
        params_for: Callable[[str, int], dict[str, Any]],
        inputs_bucket: str,
        staging_root: str,
        cleanup_mosaics: bool,
        width: Callable[[], int],
        log: logging.Logger | logging.LoggerAdapter[logging.Logger],
        child_tag: str | None = None,
        ingest_limit_name: str | None = None,
    ) -> None:
        self._deployment = deployment
        self._params_for = params_for
        self._inputs_bucket = inputs_bucket
        self._staging_root = staging_root
        self._cleanup_mosaics = cleanup_mosaics
        self._log = log
        self._ingest_limit_name = ingest_limit_name
        # Deterministic tag stamped on every child run, derived from the PARENT flow-run id:
        # the cancellation/crash hook re-derives it in a fresh process and sweeps live children
        # by tag, since the in-process shutdown() never runs when Prefect kills the flow
        # process. Mirrors the Ray terminate-instances-by-tag pattern.
        self._child_tag = child_tag
        self._pool = OrderedPool(width, name="cell-ingest")
        self._futures: dict[tuple[str, int], Future[None]] = {}
        self._lock = threading.Lock()
        self._inflight: dict[tuple[str, int], Any] = {}  # (zone, year) → flow-run id
        self._stopping = threading.Event()
        # Captured here, on the flow's thread: worker threads inherit none of its context.
        self._parent = FlowRunContext.get()

    def _run(self, zone: str, year: int) -> None:
        """Hold a fleet-wide ingest slot for this zone, then dispatch and poll it.

        The slot is the fleet-wide ceiling: the pool admits this fill's share of its zones, and
        the gate bounds the fleet as a whole, so an admitted cell may still wait here. Held
        across the whole ingest (dispatch through terminal state), because that is the window
        in which the zone owns a Dask cluster. A Prefect GLOBAL limit rather than a local
        semaphore, because the clusters are separate flow runs on separate machines and
        nothing in-process can see across them.

        **This is also the campaign's pause lever.** Lowering the limit to zero makes every
        stream HOLD here — the cell in flight finishes, no new cell is taken up, and nothing
        fails (:class:`FleetGate`); raising it resumes. The hold is abandoned if the runner is
        already shutting down, so a pause cannot outlive the run it is pausing.
        """
        if self._ingest_limit_name is None:
            self._dispatch_and_wait(zone, year)
            return
        with FleetGate(
            self._ingest_limit_name,
            occupy=1,
            log=self._log,
            # A stream winding down must not park here waiting for a limit a human may never
            # raise; its cells are the driver's next round's work.
            should_stop=self._stopping.is_set,
            # Generous: an ingest runs tens of minutes to hours, renewed in the background.
            lease_duration=_INGEST_LEASE_S,
            # ...but a renewal blip must not kill an ingest already hours deep. The cap is a
            # cost control, not a correctness invariant, so a transient overshoot beats
            # discarding the work.
            raise_on_lease_renewal_failure=False,
        ):
            self._dispatch_and_wait(zone, year)

    def _dispatch_and_wait(self, zone: str, year: int) -> None:
        # Never CREATE a child once shutdown began — a run dispatched after the cancellation
        # sweep would be the one orphan the sweep can't see.
        if self._stopping.is_set():
            raise RuntimeError(f"ingest {zone}-{year} not dispatched: adapter shutting down")
        self._log.info("Ingest dispatch: %s-%d via %s", zone, year, self._deployment)
        # timeout=0: return as soon as the run is created so its id is in hand; a blocking
        # run_deployment() only yields the run AFTER it finishes, leaving shutdown nothing to
        # cancel. run_deployment is @sync_compatible (typed as a union with its coroutine
        # form); in these worker threads it always runs synchronously.
        # Entering a copy of the fill's run context makes the run a subflow of the fill. Only
        # that context: copying the thread's whole context would share the flow's sync client
        # across threads. Created and registered under the lock `shutdown` snapshots under, after
        # a second stop check: a run then either makes the snapshot or is never created, so a
        # thread that queued here while shutdown began cannot leave a child the sweep missed. The
        # same lock serializes the copies, which share the fill's task-key counter.
        with self._lock, self._as_subflow():
            if self._stopping.is_set():
                raise RuntimeError(f"ingest {zone}-{year} not dispatched: adapter shutting down")
            run: Any = run_deployment(
                self._deployment,
                parameters=self._params_for(zone, year),
                timeout=0,
                tags=[self._child_tag] if self._child_tag else None,
            )
            self._inflight[(zone, year)] = run.id
        run = self._poll_until_terminal(run.id, f"{zone}-{year}")
        # Deregister ONLY after a CONFIRMED terminal state. A transient poll error or a
        # shutdown-abandon raises above without reaching here, so the id stays in _inflight and
        # shutdown's sweep (and the abandon-cancel below) can still reach a live child.
        with self._lock:
            self._inflight.pop((zone, year), None)
        _check_completed(run, f"ingest {zone}-{year}")

    def _as_subflow(self) -> AbstractContextManager[object]:
        return self._parent.model_copy() if self._parent is not None else nullcontext()

    def _poll_until_terminal(self, flow_run_id: Any, label: str) -> Any:  # noqa: ANN401 — Prefect FlowRun
        errors = 0
        with get_client(sync_client=True) as client:
            while not self._stopping.is_set():
                try:
                    run = client.read_flow_run(flow_run_id)
                except Exception:
                    # Transient blip: retry rather than fail the ingest wait, and never
                    # deregister here so the id stays visible to shutdown. Give up only
                    # after a persistent run.
                    errors += 1
                    self._log.warning(
                        "Error polling ingest %s (%s), attempt %d/%d — retrying",
                        label,
                        flow_run_id,
                        errors,
                        _INGEST_POLL_MAX_ERRORS,
                        exc_info=True,
                    )
                    if errors >= _INGEST_POLL_MAX_ERRORS:
                        raise RuntimeError(
                            f"ingest {label}: gave up after {errors} consecutive poll errors "
                            f"(run {flow_run_id} may still be live — left for the shutdown sweep)"
                        ) from None
                    self._stopping.wait(_INGEST_POLL_S)
                    continue
                errors = 0
                if run.state is not None and run.state.is_final():
                    return run
                self._stopping.wait(_INGEST_POLL_S)
            # Abandoning: this child may have been created after (or registered too late for)
            # shutdown's snapshot sweep — cancel it OURSELVES with the already-open client
            # before raising, so a dispatch racing shutdown can't leave an ingest running.
            try:
                client.set_flow_run_state(flow_run_id, state=Cancelling())
                self._log.warning("Cancelled abandoned ingest %s (%s)", label, flow_run_id)
            except Exception:
                self._log.warning("Could not cancel abandoned ingest %s (%s)", label, flow_run_id, exc_info=True)
        raise RuntimeError(f"ingest {label} abandoned: adapter shutting down")

    def start(self, zone: str, year: int) -> None:
        if (zone, year) not in self._futures:
            self._futures[(zone, year)] = self._pool.submit(self._run, zone, year)

    def wait(self, zone: str, year: int, stop: threading.Event | None = None) -> None:
        self.start(zone, year)
        fut = self._futures[(zone, year)]
        while True:
            try:
                return fut.result(timeout=1.0)
            except TimeoutError:
                # Runner unwind (crashed session): return promptly instead of sitting behind
                # the full remaining ingest duration.
                if stop is not None and stop.is_set():
                    raise RuntimeError(f"wait for ingest {zone}-{year} aborted: runner stopping") from None

    def ready(self, zone: str, year: int) -> bool:
        """True if this cell's ingest has finished (or failed). Never blocks."""
        fut = self._futures.get((zone, year))
        return fut is not None and fut.done()

    def wait_first(self, cells: list[tuple[str, int]], timeout: float | None = None) -> tuple[str, int] | None:
        """Block until ANY of ``cells`` has ingested; return which, or None on timeout.

        The flow waits for a mosaic before requesting GPUs, and which one decides how long a
        fleet sits idle: waiting on a NAMED cell means waiting on the densest zone in the
        window — the slowest to ingest — while smaller ones land hours earlier. Any landed
        mosaic is enough to start.

        A FAILED ingest is not a landed mosaic and does not end the wait while a sibling is
        still running. The caller's next act is to request a GPU fleet, and a fast failure —
        bad credentials, a bad parameter — would otherwise boot one within seconds for a
        mosaic that does not exist. Whichever sibling lands first is real, and the failure
        still surfaces when the runner reaches that cell.

        Once every cell of the FIRST WAVE has failed, this RAISES rather than blocking on the
        rest or nominating one of the failures: reporting a failed cell as landed sends the
        caller straight into ``ray up``, billed GPU bringup for a mosaic that does not exist.
        Nothing is lost: the ingest error is chained as the cause, and the priming this call
        belongs to runs inside the flow's shutdown guard, so started children are cancelled.

        The first wave is what the pool had ADMITTED when the first failure settled (an
        admitted cell's future is running or settled, a queued one pending), then frozen. Not a
        width reading, which moves both ways during priming; not every admitted cell, since
        each failure frees a slot for a successor and a systemic failure would walk the whole
        list; and not a failure count, which aborts while a slow first-wave cell may still land.
        Accepted: a limit raised after the first failure does not extend the wave, so a wrong
        abort is possible there, costing one fill restart over resumable ingests.

        ``None`` therefore means one thing only: the wait timed out (or no cell of ``cells``
        was ever started).
        """
        futs = {self._futures[c]: c for c in cells if c in self._futures}
        if not futs:
            return None
        deadline = None if timeout is None else time.monotonic() + timeout
        pending = set(futs)
        failed: set[Future[None]] = set()
        wave: set[Future[None]] | None = None
        while pending:
            budget = None if deadline is None else max(0.0, deadline - time.monotonic())
            done, pending = wait(pending, timeout=budget, return_when=FIRST_COMPLETED)
            if not done:
                return None
            for fut in done:
                # .exception() cannot block — every future in `done` is settled. A CANCELLED
                # one raises instead of returning, and is not a mosaic either.
                try:
                    if fut.exception() is None:
                        return futs[fut]
                except CancelledError:
                    pass
                failed.add(fut)
            if wave is None:  # frozen at the first failure (see the docstring)
                wave = {f for f in futs if f.running() or f.done()}
            if wave <= failed:
                # EVERY failure, not this iteration's `done`: the loop drains `pending` over
                # several waits, so `done` holds only whatever settled last, and reporting that
                # makes a whole pool's failure read as one cell — hiding the extent and, when
                # they failed for one shared reason, the cause.
                self._raise_window_all_failed(futs, failed)
        return None

    @staticmethod
    def _raise_window_all_failed(futs: dict[Future[None], tuple[str, int]], failed: set[Future[None]]) -> None:
        """A pool's worth of ingests failed with none succeeding — abort the priming wait.

        ``failed`` must be every failure seen so far, not one wait's slice: the message names
        the cells an operator will go and look at, and a short list points at the wrong
        subsystem when one shared fault took the whole pool down.
        """
        cells = sorted(futs[f] for f in failed)
        cause: BaseException | None = None
        for fut in failed:
            try:
                cause = fut.exception()
            except CancelledError as exc:
                cause = exc
            if cause is not None:
                break
        listed = ", ".join(f"{z}-{y}" for z, y in cells)
        raise RuntimeError(
            f"{len(cells)} ingest(s) failed with none landing ({listed}) — there is no mosaic "
            f"to infer, so no GPU fleet is requested. The first failure is chained below."
        ) from cause

    def hold_for_backlog(self, cells: list[tuple[str, int]], minutes: float) -> None:
        """After the first mosaic lands, hold the GPU request up to ``minutes`` for more to land.

        Called straight after ``wait_first``, so the hold is measured from the first landing
        and a slow first ingest is still followed by the whole hold. It ends early once every
        one of ``cells`` has finished, landed or failed, since nothing more can arrive. It
        blocks on the ingest futures rather than sleeping, so it returns the moment the last
        one settles, and it raises nothing of its own: a failed ingest surfaces when the
        runner reaches that cell, as it would without the hold.
        """
        futs = [self._futures[c] for c in cells if c in self._futures]

        def landed() -> int:
            return sum(1 for f in futs if f.done() and not f.cancelled() and f.exception() is None)

        self._log.info(
            "Holding the GPU request up to %.1f min for a backlog: %d of %d mosaic(s) landed",
            minutes,
            landed(),
            len(futs),
        )
        t0 = time.monotonic()
        _, pending = wait(futs, timeout=minutes * 60, return_when=ALL_COMPLETED)
        self._log.info(
            "GPU hold ended after %.1f min (%s): %d of %d mosaic(s) landed — requesting GPUs",
            (time.monotonic() - t0) / 60,
            "limit reached" if pending else "every ingest finished",
            landed(),
            len(futs),
        )

    def cleanup(self, zone: str, year: int) -> None:
        """Delete the cell's mosaics, and RAISE if that did not happen.

        ``strict=True`` because the caller acts on the outcome: a mosaic that silently failed
        to delete is multi-terabyte data left behind while the runner frees the cell's budget
        slot and admits another ingest, so best-effort here lets repeated storage or permission
        failures accumulate every cluster's mosaic off-budget. The runner catches this and
        leaks the cell loudly rather than failing it — the cell has already landed — but only
        if the failure reaches it.

        A cell with a run still owing its provenance record keeps its mosaics and returns cleanly
        (``zone_fill._settle_run`` deletes them), so they can outlive the budget slot the runner
        then frees; accepted, because provenance takes less time than a cell's inference.
        """
        if (zone, year) not in self._futures or not self._cleanup_mosaics:
            return
        # Versioning is OFF on the campaign buckets, which is what makes the strict read-back
        # trustworthy: on a versioned bucket it would report a clean prefix from delete markers
        # alone and release the retention slot.
        delete_mosaics_unless_pending(
            f"{self._inputs_bucket.rstrip('/')}/mosaics/{zone}/{year}",
            f"{self._staging_root}/{zone}/{year}",
            log=self._log,
            strict=True,
        )

    def discard(self, zone: str, year: int) -> None:
        """Forget the cell's ingest future, cancelling any child still registered for it.

        Whatever the attempt committed to the mosaic stays, and the fresh ingest that follows
        resumes it rather than rebuilding.

        Ending the old child is the load-bearing part. A cell reaches here because its ingest
        FAILED, and for one failure mode the child is still alive: when polling gives up after
        a persistent run of API errors it deliberately leaves the run registered, because the
        server-side ingest may well be running fine and only the parent's view of it broke.
        Re-dispatching on top of that gives one mosaic prefix two concurrent writers — which
        the ingest path forbids, since its commits do not rebase and the second writer's
        ConflictError is not retried.

        **A cancellation is a REQUEST, not a fact.** Between the request and the run actually
        stopping the child is still writing, so the request is followed until the run reports a
        TERMINAL state and the id stays registered throughout — dropping the id early would
        also blind ``shutdown``'s sweep, the one thing that would have caught it later.

        Raises:
            RuntimeError: if the old child cannot be confirmed finished. The caller must not
                re-dispatch — better to lose a recoverable cell to a failure that names itself
                than to publish a mosaic two runs wrote at once, which nothing downstream can
                detect and no retry repairs.
        """
        self._futures.pop((zone, year), None)
        with self._lock:
            fr_id = self._inflight.get((zone, year))
        if fr_id is None:
            return
        try:
            with get_client(sync_client=True) as client:
                client.set_flow_run_state(fr_id, state=Cancelling())
                self._log.warning(
                    "Cancelling still-registered ingest %s-%d (%s) before re-dispatching it", zone, year, fr_id
                )
                deadline = time.monotonic() + CANCELLATION_CONFIRM_S
                while time.monotonic() < deadline and not self._stopping.is_set():
                    run = client.read_flow_run(fr_id)
                    if run.state is not None and run.state.is_final():
                        with self._lock:
                            self._inflight.pop((zone, year), None)
                        self._log.info("Ingest %s-%d (%s) is terminal; the retry may start", zone, year, fr_id)
                        return
                    # `_stopping` doubles as the sleep, so a shutdown wakes this at once rather
                    # than holding the unwind for the rest of the confirmation window; the loop
                    # condition then ends it, since a retry during shutdown is unwanted anyway.
                    self._stopping.wait(_INGEST_POLL_S)
        except Exception as exc:
            raise RuntimeError(
                f"could not confirm the previous ingest of {zone}-{year} ({fr_id}) has stopped: {exc}. "
                f"Refusing to start a second one over the same mosaic prefix."
            ) from exc
        raise RuntimeError(
            f"the previous ingest of {zone}-{year} ({fr_id}) did not reach a terminal state within "
            f"{CANCELLATION_CONFIRM_S:.0f}s of being cancelled. Refusing to start a second one over the same "
            f"mosaic prefix — those commits do not rebase, so the loser's failure is terminal."
        )

    def cancel_unstarted(self, cells: Iterable[tuple[str, int]] | None = None) -> int:
        """Cancel queued ingests that have not begun, and forget them. Returns how many.

        ``Future.cancel()`` succeeds only for a cell still queued in the pool, so a
        running or finished ingest is untouched — this drops work, never interrupts it.

        ``cells`` restricts it to those keys; ``None`` means every cell. Both callers exist
        because every live cell's ingest is submitted up front: the crashed-session unwind takes
        the whole queue, since nothing is left to serve, while the retained-failure cap names
        only the cells it refused and must leave a retry's queued re-ingest alone.

        Forgetting a cancelled cell restores ``start``'s meaning — the cell has no attempt in
        flight — so a later ``start`` (a retry) submits a real one rather than joining a
        cancelled future.
        """
        keys = list(self._futures) if cells is None else list(cells)
        cancelled = 0
        for key in keys:
            fut = self._futures.get(key)
            if fut is not None and fut.cancel():
                self._futures.pop(key, None)
                cancelled += 1
        if cancelled:
            self._log.info("Cancelled %d queued ingest(s) that had not started", cancelled)
        return cancelled

    def shutdown(self) -> None:
        """Stop dispatching, cancel in-flight child ingest runs, and WAIT for them to stop.

        Queued futures are cancelled outright; running ones are unblocked by ``_stopping`` at
        their next poll tick. The child flow runs themselves would otherwise keep executing
        server-side after this parent dies — request their cancellation so a prompt retry never
        races an orphaned ingest writing the same mosaic prefix.

        **Waiting is the point, for the same reason ``discard`` waits.** Cancellation is a
        REQUEST: Prefect marks the run Cancelling and a worker acts on it later, so returning
        as soon as the request is sent leaves a live writer behind. ``discard`` can at least
        refuse its own retry; teardown cannot, because the retry that races this child is a
        WHOLE NEW PARENT RUN — it derives its own child tag from its own flow-run id, so it can
        neither find this child nor be told about it. This wait is the only place the two can
        be kept apart.

        Best effort at the end of it: a child that will not confirm is logged by name and left
        to the orphan sweep, because a teardown that blocks forever is its own outage. The wait
        also gives up early on a run of read errors, on the poller's budget — an unreachable API
        makes confirmation impossible rather than merely slow, and re-asking a server that is
        not answering delays a teardown whose whole job is to stop costing money.
        """
        # Stop FIRST, then snapshot under the lock. A dispatcher creates and registers its run
        # under that lock after re-checking `_stopping`, so a creation already in progress
        # registers before the snapshot, and every dispatcher still queued on the lock sees the
        # flag and creates nothing; shutdown waits on at most that one creation. A woken poller
        # deregisters only a run it has seen finish, so no live id leaves the map un-swept.
        self._stopping.set()
        with self._lock:
            inflight = dict(self._inflight)
        self._pool.close()
        if not inflight:
            return
        try:
            with get_client(sync_client=True) as client:
                unconfirmed = dict(inflight)
                for (zone, year), fr_id in inflight.items():
                    try:
                        client.set_flow_run_state(fr_id, state=Cancelling())
                        self._log.warning("Requested cancellation of in-flight ingest %s-%d (%s)", zone, year, fr_id)
                    except Exception:
                        self._log.warning(
                            "Could not cancel in-flight ingest %s-%d (%s) — it may keep running; check the Prefect UI",
                            zone,
                            year,
                            fr_id,
                            exc_info=True,
                        )
                # Then wait for them, all together — the requests are already in, so this
                # costs one child's teardown, not the sum of them.
                deadline = time.monotonic() + CANCELLATION_CONFIRM_S
                # A run of read errors ends the wait early, on the poller's budget (see the
                # docstring): an API that is not answering makes confirmation IMPOSSIBLE.
                errors = 0
                while unconfirmed and time.monotonic() < deadline and errors < _INGEST_POLL_MAX_ERRORS:
                    for cell, fr_id in list(unconfirmed.items()):
                        try:
                            run = client.read_flow_run(fr_id)
                        except Exception:
                            errors += 1
                            continue
                        errors = 0
                        if run.state is not None and run.state.is_final():
                            del unconfirmed[cell]
                    if unconfirmed:
                        time.sleep(_INGEST_POLL_S)
                for (zone, year), fr_id in unconfirmed.items():
                    self._log.error(
                        "Ingest %s-%d (%s) did not reach a terminal state within %.0fs of being cancelled. "
                        "It may still be writing its mosaic prefix — a retry of this cell is a NEW parent run "
                        "and cannot see this child, so confirm it stopped before re-running the cell.",
                        zone,
                        year,
                        fr_id,
                        CANCELLATION_CONFIRM_S,
                    )
        except Exception:
            self._log.warning("Ingest cancellation sweep failed — check the Prefect UI for orphans", exc_info=True)


#: Tag prefix for this flow's child ingest deployments.
_INGEST_TAG_PREFIX = "chained-ingest"


#: ``EX_TEMPFAIL``: the work is retryable — the abandoned cells are unmarked and re-dispatch.
WEDGED_DRAIN_EXIT_STATUS = 75


def _end_process_after_wedged_drain(
    exc: TrailingAssemblyWedgedError, log: logging.Logger | logging.LoggerAdapter[logging.Logger]
) -> None:
    """End the process rather than report ``FAILED``, because a writer thread may still be alive.

    The README's replacement-admission rule rests on "a fill that returned or raised has, by
    then, joined the trailing assembly thread that does its committing". A drain that gave up has
    not joined it, so ``FAILED`` would make that premise false and open the outcome the campaign
    exists to prevent: two writers on one zone. Crashing is the honest state — the thread dies
    with the process, and Prefect's CRASHED is what the driver already treats conservatively.

    Called from the flow's ``finally`` AFTER the fleet is down and the ingests cancelled, so the
    exit can never orphan either.
    """
    hard_exit_after_flush(
        WEDGED_DRAIN_EXIT_STATUS,
        log=log,
        message=(
            "Ending this process: %d trailing assembly/assemblies were abandoned behind a wedged one whose "
            "thread cannot be stopped. Reporting FAILED would tell the campaign this fill has stopped "
            "writing, which is not known to be true; exiting makes it true. The run surfaces as CRASHED "
            "and its cells are re-dispatched next round from their staged tiles."
        ),
        args=(exc.abandoned,),
    )


def _ingest_child_tag(flow_run_id: object) -> str | None:
    """Deterministic tag for this run's child ingest deployments."""
    return child_run_tag(_INGEST_TAG_PREFIX, flow_run_id)


def _ingest_width(
    limit_name: str | None,
    share_of: int | None,
    share_slot: int | None,
    look_ahead: int,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
) -> Callable[[], int]:
    """The ingest pool's width: this fill's share of the live gate, or ``1 + look_ahead`` without one."""
    if share_of is not None and not (share_slot is not None and 0 <= share_slot < share_of):
        raise ValueError(f"ingest_share_slot must be in [0, {share_of}), got {share_slot}")
    if limit_name and share_of is not None and share_slot is not None:
        return fair_share_width(limit_name, (share_slot, share_of), initial=1 + look_ahead, log=log)
    return lambda: 1 + look_ahead


#: The in-process ``inputs.shutdown()`` covers normal failure paths; a cancelled or crashed
#: flow is killed before its ``finally`` runs, and its child ingests keep writing the mosaic prefix
#: a retry will race: their subflow link gets no server-side cancellation when the parent crashed.
_cancel_child_ingests_on_cancellation = make_child_cancel_hook(_INGEST_TAG_PREFIX, "child ingest run")


def _holds_data(repo: icechunk.Repository, zone: str, year: int, staging_base: str, mosaic_base: str) -> bool:
    """Whether a cell the catalogue now says has no imagery holds data an earlier run left; logs it if so."""
    if why := empty_mark_refusal(repo, zone, year, staging_base, mosaic_base):
        get_run_logger().error(
            "%s-%d %s, so it is NOT marked empty; resolve it by hand before the next run", zone, year, why
        )
    return why is not None


@flow(
    name="fill-zones-sequential",
    # Both lists hold the SAME function: a crashed run leaks exactly like a
    # cancelled one. Keep the hook IDEMPOTENT — cancelling a parent and its child
    # together delivers the transition twice and runs it twice (2026-07-25).
    on_cancellation=[ray_cleanup_on_cancellation, _cancel_child_ingests_on_cancellation],
    on_crashed=[ray_cleanup_on_cancellation, _cancel_child_ingests_on_cancellation],
)  # ty: ignore[no-matching-overload]  # Prefect's hook-list overloads reject a list of differently typed hooks
# jscpd:ignore-start: flow parameters and their docs, shared with fill_zone_year_flow; Prefect shows each flow's own
def fill_zones_sequential_flow(
    *,
    cells: list[tuple[str, int]] | None = None,
    paths: BucketPaths,
    ami_ssm_name: str,
    ami_id: str | None = None,
    env_image_uri: str | None = None,
    ami_ssm_name_by_model: dict[str, str] | None = None,
    time_window_end: str | None = None,
    store_name: str = "tessera",
    mask_name: str = "global",
    ssm_prefix: str = "/tessera/ray/",
    cloudwatch_log_group: str = "/ec2/tessera/ray",
    code_bucket: str | None = None,
    code_suffix: str = "",
    staging_code_identity: str | None = None,
    num_actors: int = 20,
    s1_orbit: str = "both",
    require_s1: bool = False,
    s3_region: str | None = None,
    cleanup_staging: bool = True,
    n_assembly_workers: int | None = None,
    provenance_copy_workers: int | None = None,
    allow_partial_window: bool = False,
    allow_s2_only: bool = False,
    allow_ingest_code_mismatch: bool = False,
    launch_pacing: bool = False,
    gpu_fallback_instance_types: list[str] | None = None,
    gpu_fallback_vcpu_budget: int | None = None,
    actor_request_headroom: int | None = None,
    actor_request_batch_size: int | None = None,
    idle_timeout_minutes: int = 10,
    ingest: bool = True,
    ingest_deployment: str = "ingest-zone-year/ingest-zone-year",
    branch: str | None = None,
    look_ahead: int = 2,
    inference_start_delay_minutes: float = 0.0,
    hold_gpus_when_ingest_starved: bool = True,
    max_retained_failures: int = 100,
    attempts_per_cell_in_cluster: int = 2,
    inference_pause_gate: str | None = None,
    ingest_limit_name: str | None = None,
    ingest_share_of: int | None = None,
    ingest_share_slot: int | None = None,
    cleanup_mosaics: bool = True,
    ingest_settings: IngestSettings = IngestSettings(),  # noqa: B008
    fault_injection: FaultInjection | None = None,
    validation_deployment: str | None = None,
    provenance_deployment: str | None = None,
    update: str | None = None,
) -> dict[str, Any]:
    """Fill many (zone, year) cells sequentially on a single shared Ray cluster.

    Args:
        cells: ``(zone, year)`` pairs for this cluster — zone as its group name, e.g.
            ``[("utm33n", 2025), ("utm15s", 2025)]``. **May span campaign years**, which is what
            lets the driver drop the year barrier: each cell carries its OWN inference window
            to the actors (``ZoneContext.time_window``, so a cell is never inferred over
            another year's months), and assemblies serialize on the runner's single trailing
            thread, so two years of one zone commit one after another rather than colliding
            on the group's attrs.
        paths: Deployment storage contract (global store, land mask, mosaics).
        ami_ssm_name: SSM parameter name for the Ray GPU AMI ID (used only when ``ami_id``
            is not given).
        ami_id: Pre-resolved AMI ID the campaign pinned, used for BOTH the shared cluster's
            image AND this flow's own staging fingerprint, so a mid-campaign re-bake can't
            split them. ``None`` (direct calls) resolves ``ami_ssm_name``.
        env_image_uri: Pre-resolved environment image URI the campaign pinned, used the same
            two ways as ``ami_id``. ``None`` (direct calls) reads the deployment's pointer.
        ami_ssm_name_by_model: Per-model overrides of ``ami_ssm_name``. The entry for the model
            the store holds replaces ``ami_ssm_name``; a model on its own worker image (v1.1) without
            one is refused (ADR 025).
        time_window_end: End month of the inference window as ``"Month Year"``; defaults to
            ``"December {year}"`` per cell (the calendar-year window). Only valid for a
            SINGLE-year ``cells`` list — one literal override cannot describe several years,
            so a multi-year list with this set is rejected rather than silently applying one
            year's window to all of them.
        store_name: Global-store repo basename (``paths.global_store``).
        mask_name: Coverage-store repo basename (``paths.land_mask_store``).
        ssm_prefix: SSM prefix for the Ray cluster resource IDs.
        cloudwatch_log_group: CloudWatch log group the Ray workers write to.
        code_bucket: S3 bucket workers pull the source tarball from (``None`` = AMI-baked
            source).
        code_suffix: Source-tarball filename suffix (lets branches coexist).
        staging_code_identity: The campaign's code component for the staging fingerprint —
            the narrowed inference-source hash, with its ``force_staging_reuse`` /
            ``force_staging_restage`` overrides already applied — passed by
            ``run_global_campaign`` so its staging levers reach every cell.
            ``None`` (a direct call) falls back to the AMI-plus-tarball artifact identity.
        num_actors: Fleet-size ceiling; each cell requests ``min(num_actors, its live tiles)``.
        s1_orbit: ``"ascending"``, ``"descending"``, or ``"both"`` (resolved per cell against
            its mosaic, post-ingest).
        require_s1: Demand radar rather than request it. ``"both"`` normally resolves to
            ``"none"`` for a cell with no SAR store, because parts of the globe are radar-free
            in principle and a global run cannot refuse them. Set this only where every cell in
            the sweep is known to be imaged.
        s3_region: Optional S3 region for the global store + mosaics.
        cleanup_staging: Delete each cell's staged tiles after it lands.
        n_assembly_workers: Override the assembly process-pool size for every cell in this run;
            ``None`` uses ``AssemblyConfig``'s sizing. Per cell, not per run — assemblies here
            run one at a time on the trailing thread, so each gets the whole pool.
        provenance_copy_workers: Processes for a cell's provenance when this fill publishes it
            itself, after the cell's commit, because no ``provenance_deployment`` was given or its
            dispatch failed; ``None`` takes the publication's default.
        allow_partial_window: Relax each cell's temporal-coverage gate to "non-empty".
        allow_s2_only: Embed S2-valid pixels with ZERO S1 observations (sub-zone SAR coverage
            gaps) via the upstream v1.1 missing-S1 convention instead of skipping them.
            PER-PIXEL only — zone-level SAR gates stay strict. Folded into each cell's staging
            run_id so a retry across a flipped flag never resumes mixed tiles. Quality is
            unvalidated — see the optional-S1 ADR. Default False.
        allow_ingest_code_mismatch: Resume a store built by different ingest code (off by default).
        launch_pacing: Pace this cluster's EC2 launch requests against the account's shared
            RunInstances quota — a budget concurrent clusters share, except it is a request RATE
            whose enforcement lives in the client rather than in a count we divide. Default
            ``False`` keeps today's launch behaviour; the campaign turns it on when it runs more
            than one cluster.
        gpu_fallback_instance_types: EC2 instance types this fill may fall back to when the
            production rung has no capacity (e.g. ``["g5.2xlarge"]``). Opens the card's rung AND
            installs the capacity-aware autoscaler scorer -- see
            ``providers.aws.ray._apply_gpu_fallback``. ``None`` keeps today's behaviour.
        gpu_fallback_vcpu_budget: Optional vCPU budget for this cluster's GPU fleet, used to
            ceiling each rung at what the G-and-VT quota affords IT rather than at a flat node
            count.
        actor_request_headroom: Hold the actor request to the actor slots this cluster has
            actually placed plus this many, rather than letting it climb toward ``num_actors``
            on a region that is not placing them
            (:func:`tessera_embeddings.inference.scheduling._batch_actors_to_request`).
            ``None`` keeps today's behaviour;
            :data:`~tessera_embeddings.inference.scheduling.ACTOR_REQUEST_HEADROOM` is the
            value to pass.
        actor_request_batch_size: Actors per batch, overriding the inference default. The quota
            batches contend for is a rate over CALLS, so this is the cheapest available relief:
            a smaller batch is fewer simultaneous launch requests per cluster. ``None`` keeps
            the default.
        idle_timeout_minutes: Autoscaler idle-down override for the shared cluster (the
            template's 2 min suits per-cell fills; the inter-zone seam here needs more slack).
        ingest: Produce each cell's mosaics via the ingest deployment, look-ahead pipelined with
            inference (default). False = mosaics exist upstream.
        ingest_deployment: ``flow-name/deployment-name`` of the ingest deployment (already
            branch-resolved by the campaign driver, if any).
        branch: Route the S1/S2 ingest grandchildren dispatched by each cell's
            ``ingest_zone_year`` to their branch-scoped deployments (see
            :func:`run_global_campaign._dpl`). ``None`` (default) = unsuffixed prod refs; the
            direct ``ingest_deployment`` above is resolved by the caller.
        inference_pause_gate: Prefect global concurrency limit READ as a pause flag for
            inference — zero means paused, any positive value means run. Read, never acquired,
            so it holds no slot and needs no lease. While it reads zero this cluster lands the
            chunks already queued and then takes on no further cell: the actors stay alive and
            the run does not end, so raising the limit resumes where it stopped. It pauses what
            enters INFERENCE; ``ingest_limit_name`` at zero pauses what enters ingest, and the
            two are independent. Neither stops the fleet being billed — only cancelling does
            that. ``None`` disables the check.
        ingest_limit_name: Prefect global concurrency limit bounding how many UTM zones ingest
            simultaneously across ALL clusters. Every zone of this cluster is submitted at once
            and each holds one slot for the duration of its ingest, so a cluster starts only as
            many as fit under the fleet-wide cap and the rest queue. ``None`` disables the gate,
            which suits a direct single-cluster run and not a campaign.
        ingest_share_of: How many fills share ``ingest_limit_name``. Given, the fill re-reads
            the limit as it runs and ingests its exact share of it (:func:`fair_share_width`), so
            moving the limit mid-campaign moves every fill. ``None`` (a hand-run fill, or one an
            older driver dispatched) keeps the fixed ``1 + look_ahead``: a fill not told its
            share must not take the whole limit. The campaign passes its cluster count.
        ingest_share_slot: This fill's index among ``ingest_share_of`` (``0 <= slot < share_of``);
            required with it. The campaign passes the cluster's index.
        attempts_per_cell_in_cluster: Attempts per cell within THIS cluster, including the
            first; 2 means one retry on the still-provisioned fleet. Distinct from the campaign
            driver's `max_dispatch_rounds`, which counts whole-dispatch rounds — see
            `sequential_fill.fill_zones_sequential`.
        look_ahead: Sizes INGEST width only: ``1 + look_ahead`` cells at a time without a share,
            and before the first limit reading with one. It does not bound in-flight mosaics
            (peak storage is a cluster's mosaics by design, ADR-011) and does not set the
            retained-failure cap — see ``max_retained_failures``.
        inference_start_delay_minutes: How much longer to hold the GPU request once the first
            mosaic has landed, so more mosaics land and the fleet boots onto a backlog. The hold
            ends early once every cell's ingest has finished, landed or failed, since nothing
            more can arrive. ``0`` (the default) requests GPUs at the first landing. Worth
            setting for a small, scattered job such as a targeted update, whose zone-years
            ingest in minutes to hours and infer in minutes: without it the first small mosaic
            boots the fleet, which then idles and regrows between landings. Has no effect with
            ``ingest=False``, where the mosaics already exist.
        hold_gpus_when_ingest_starved: Keep the whole GPU fleet while the cluster has inference
            work still to come but none ready, as when its next zone-year is still ingesting.
            ``True`` (the default) holds the fleet idle, because GPUs given back may not be
            granted again for hours. ``False`` winds it down to one actor after the idle grace
            and asks for the fleet again when work lands, which saves the idle cost when
            capacity is plentiful. Either way the fleet is released once the roster is done.
        max_retained_failures: Failed cells holding mosaics off-budget before the feeder stops
            admitting and the run logs ``FAILURE CAP EXCEEDED``. A ceiling against a SYSTEMATIC
            fault, not a tripwire for a bad hour, so set it near the roster size: a value a bad
            hour can reach turns an exogenous failure wave into a fleet-wide teardown. The run
            alerts and finishes its in-flight work; it does not restart itself, because ending a
            fill costs its GPU actors and that is a campaign-manager decision.
        cleanup_mosaics: Delete each campaign-ingested mosaic after its cell lands (transient
            input). Ignored for ``ingest=False`` mosaics.
        ingest_settings: Grouped ingest tuning knobs (worker bounds, S2 coverage threshold, S1
            batch window), forwarded verbatim to each cell's ingest — see
            :class:`tessera_embeddings.config.ingest.IngestSettings`.
        fault_injection: A supervised failure drill's request to inject one deliberate fault
            into THIS run. Absent by default, and this flow hosts only the withholding of supply
            from a fleet that is already up — anything else, and any deployment outside the
            drill allowlist, is refused before the flow does any work
            (:mod:`tessera_embeddings.config.fault_injection`). A run that carries it announces
            itself as a drill in its own logs.
        validation_deployment: ``flow-name/deployment-name`` of a deployment that validates a
            landed cell. Dispatched from the TRAILING ASSEMBLY THREAD as each cell is tagged and
            never waited on (:mod:`._cell_validation`), so cell N is validated while cell N+1 is
            still inferring. ``None`` (the default) validates nothing: the validator is a
            consumer's flow, so the library names none.
        provenance_deployment: ``flow-name/deployment-name`` of a ``publish-zone-provenance``
            deployment. Dispatched from the trailing assembly thread, once per run id, as each cell
            that owes a provenance record starts its assembly, so the record is published on a
            machine of its own while the shard write runs here; never waited on. ``None`` (the
            default) publishes the record on this fill's own runner, after the cell's commit.
        update: The NAME of a targeted update to run instead of a fill, e.g.
            ``"amazon-thin-2024"``; ``None`` (the default) fills as usual. An update re-runs chosen
            tiles of cells the campaign has already filled and writes nothing else.

            The name is not a description of the work: it names a plan written beforehand with
            ``scripts/update/plan_update.py --name <name> ... --write``, which this flow reads from
            ``{paths.inputs}/updates/<name>/plan.json``. The plan fixes everything about the run:

            - the cells and, per cell, the tiles to redo;
            - the mode: ``holes`` infers only the pixels with no embedding and merges them into
              the existing tiles, leaving every embedded pixel byte-identical; ``shards`` rewrites
              each chosen tile whole;
            - the land mask, which replaces ``mask_name`` (an explicit ``mask_name`` that differs is
              refused);
            - relaxed ingest settings, ``min_valid_coverage`` and ``allow_partial_window``, which
              replace this flow's, since an update ingests only the area around its tiles.

            ``cells`` defaults to the plan's cells and may name a subset, to split one update across
            runs. A ``holes`` update needs ``allow_s2_only=True``. Before any work, each cell is
            checked against the store: one already holding this update's record is skipped, so
            rerunning the same call resumes, and one the campaign never filled is refused.

            What the run leaves behind: each finished cell records the update in its zone's
            ``updates[year]`` attr, while ``years_complete``, ``runs`` and the zone-year tags stay as
            the fill left them; the store is tagged ``update-<name>-base`` before the first write
            and ``update-<name>-complete`` once every planned cell is recorded; and the registry
            rows of the tiles it rewrote carry ``update_name = <name>``. The full walk-through is
            ``docs/updates.md``.

    Returns:
        Summary dict: triage counts (retag / empty / live), the sequential runner's outcome
        summary, and elapsed seconds.
    """
    # jscpd:ignore-end
    log = get_run_logger()
    t0_flow = time.monotonic()

    # Validate BEFORE any side effect (triage reads, primed ingests, `ray up`): look_ahead < 0
    # sizes the ungated ingest pool (1 + look_ahead) at zero width, so no cell would
    # ever ingest — and it would only wedge AFTER priming and cluster bringup.
    if look_ahead < 0:
        raise ValueError(f"look_ahead must be >= 0, got {look_ahead}")
    ingest_width = _ingest_width(ingest_limit_name, ingest_share_of, ingest_share_slot, look_ahead, log)
    if inference_start_delay_minutes < 0:
        raise ValueError(f"inference_start_delay_minutes must be >= 0, got {inference_start_delay_minutes}")
    if attempts_per_cell_in_cluster < 1:
        raise ValueError(
            f"attempts_per_cell_in_cluster must be >= 1, got {attempts_per_cell_in_cluster} "
            "(no cell would be attempted)"
        )
    # HERE and not only in the runner: `0 >= cap` is true before any cell has failed, so a
    # non-positive value stops the feeder immediately -- but the runner is not reached until
    # every live ingest is primed and `ray_cluster` entered, so the cheap refusal would arrive
    # after the expensive part.
    if max_retained_failures < 1:
        raise ValueError(
            f"max_retained_failures must be >= 1, got {max_retained_failures} "
            "(the cap would trip before any cell failed)"
        )
    # Same rule, same reason: on a direct invocation nothing else rejects this until
    # run_inference validates `session_actors`, long after triage, priming and `ray up`.
    if num_actors < 1:
        raise ValueError(f"num_actors must be >= 1, got {num_actors} (no actor would ever run inference)")

    # BEFORE triage, before any ingest is primed and before `ray up`: a refused fault must cost
    # nothing, and an accepted one must be on the record before the run can produce the failure
    # it was armed for. `ssm_prefix` is the run's injected deployment identity — arm() resolves
    # it, so this flow cannot claim an account of its own choosing.
    fault = (
        fault_injection.arm(ssm_prefix=ssm_prefix, supports=(WITHHOLD_WORK,), log=log)
        if fault_injection is not None
        else None
    )

    # Lazily import the AWS providers so the flow file imports on machines without ray/boto
    # installed (arch tests, local inspection).
    from tessera_embeddings.providers.aws.credentials import iam_icechunk_credentials, icechunk_credentials_for
    from tessera_embeddings.providers.aws.ray import (
        cluster_name_for_flow_run,
        make_instance_terminator,
        ray_cluster,
    )

    # Canonicalize + dedupe, preserving caller order until the size sort. Dedupe on the PAIR:
    # one zone may legitimately appear for several years, and only an exact repeat is a caller
    # mistake (it would dispatch one cell twice).
    plan = load_update(paths, update, mask_name=mask_name) if update is not None else None
    if plan is None and cells is None:
        raise ValueError("cells is required unless an update supplies them")
    if plan is not None:
        check_radar_policy(plan, allow_s2_only=allow_s2_only)
        # The plan, not the parameters, decides what an update reads and how strictly.
        mask_name, allow_partial_window = plan.mask_name, plan.allow_partial_window
        ingest_settings = ingest_settings.model_copy(update={"min_valid_coverage": plan.min_valid_coverage})
        cells = plan.cell_list() if cells is None else cells
    cells = list(dict.fromkeys((canonicalize_zone(z), int(y)) for z, y in cast("list[tuple[str, int]]", cells)))
    if plan is not None and (outside := [c for c in cells if c not in set(plan.cell_list())]):
        raise ValueError(f"Cell(s) {outside} are not in update {plan.name!r}")
    store_path = paths.global_store(store_name)
    # The store decides the model, and with it the checkpoint, worker image and staging prefix: an
    # update of the v1.1 store runs v1.1 whatever any default says.
    model_version = store_model_version(
        store_path,
        get_credentials=icechunk_credentials_for(store_path, iam_icechunk_credentials),
        region=s3_region,
    )
    ami_ssm_name = ami_ssm_name_for_model(ami_ssm_name, ami_ssm_name_by_model, model_version)
    # Where this run's mosaics and staging live: the campaign's, or the update's own.
    update_root = paths.update_root(update) if update is not None else None
    mosaic_root = update_root or paths.inputs
    staging_root = paths.staging_root(store_path, update)
    cell_years = sorted({y for _, y in cells})
    if time_window_end is not None and len(cell_years) > 1:
        raise ValueError(
            f"time_window_end={time_window_end!r} was given with cells spanning years {cell_years}. "
            "One literal window cannot describe several years; drop the override (each cell then "
            "takes its own calendar year) or dispatch one year per flow run."
        )
    land_mask_path = paths.land_mask_store(mask_name)
    checkpoint_path = f"{paths.inputs.rstrip('/')}/models/{checkpoint_filename(model_version=model_version)}"

    @cache
    def _window_for(cell_year: int) -> TimeWindow:
        """The cell's calendar-year window, one per YEAR rather than one per run.

        Cached because a cluster's cells share few distinct years and each cell's `prepare`
        asks for its own; the assertion runs before any ingest dispatch or ray_cluster, so an
        offset/partial window is rejected while it is still free.
        """
        w = parse_time_window(time_window_end or f"December {cell_year}")
        assert_calendar_year_window(w, cell_year)
        return w

    # Validate EVERY year up front, so a bad `time_window_end` or an off-convention year is
    # rejected before any ingest is dispatched rather than at some later cell's prepare.
    for cell_year in cell_years:
        _window_for(cell_year)

    # The STORE is the authority on the depth rule, exactly as in the per-cell flow: it is part
    # of the root's write-once identity, so a fill that took it from a dispatch parameter could
    # write one zone under 25 and its neighbour under 30 with nothing afterwards able to tell
    # them apart. Read ONCE rather than per cell — every cell in this run writes the same store,
    # and the root cannot change under it.
    @cache
    def _store_optical_min_obs() -> int | None:
        """The rule, read once and only if a cell actually reaches inference.

        LAZY for the same reason the per-cell flow resolves it inside its preflight: a run
        whose cells all settle in triage — a retag, an empty mark, an all-ocean zone — must not
        touch the store at all, and reading at flow start makes every such path need a live repo.
        """
        store_rule = _optical_min_obs_from_store(
            store_path, get_credentials=iam_icechunk_credentials, s3_region=s3_region
        )
        # An update's plan may loosen it for the update's own cells (ADR 028).
        value = applied_optical_min_obs(store_rule, plan.optical_min_obs if plan is not None else None)
        log.info(
            "Optical depth rule for this fill: %s (the store root's: %s)",
            value if value is not None else "no rule",
            store_rule if store_rule is not None else "no rule",
        )
        return value

    @cache
    def _config_for(resolved_orbit: str, cell_year: int) -> InferenceConfig:
        return build_inference_config(
            s1_orbit=resolved_orbit,
            time_window=_window_for(cell_year),
            checkpoint_path=checkpoint_path,
            model_version=model_version,
            inputs_bucket=paths.inputs,
            output_bucket=paths.outputs,
            chunk_size=SHARD_PX,  # 1 inference tile == 1 shard (D3)
            allow_s2_only=allow_s2_only,
            optical_min_obs=_store_optical_min_obs(),
            actor_request_headroom=actor_request_headroom,
            # Omitted when unset so the inference default stands — keyed on None, not on
            # truthiness, because 0 is a documented mode here rather than an absent value.
            **set_overrides(actor_request_batch_size=actor_request_batch_size),
        )

    # ------------------------------------------------------------------
    # Triage (cheap metadata reads, all before any cluster exists): cells needing
    # only a retag or an empty mark are settled right here — and an all-ocean cell
    # is never ingested at all. An off-axis year is a
    # configuration error worth failing the whole run for.
    # ------------------------------------------------------------------
    retagged: list[dict[str, Any]] = []
    empty: list[dict[str, Any]] = []
    no_optical: list[dict[str, Any]] = []
    live: list[SequentialCell] = []
    # An update's cells that need nothing: already recorded, or never filled (refused, as the runner
    # would refuse them, but here before any ingest or cluster).
    update_done: list[tuple[str, int]] = []
    not_filled: list[tuple[str, int]] = []
    # The STORE's credential: in production the store is the partner's published bucket, which the
    # task role cannot read.
    store_credentials = icechunk_credentials_for(store_path, iam_icechunk_credentials)
    states = (
        update_states(
            open_global_repo(store_path, get_credentials=store_credentials, region=s3_region), plan.name, cells
        )
        if plan is not None
        else {}
    )
    if plan is not None:
        # Before any ingest or cluster: a line stricter than an earlier update used in a pending
        # cell would otherwise fail in the runner only once both were paid for.
        check_no_tightening(
            open_global_repo(store_path, get_credentials=store_credentials, region=s3_region),
            plan.name,
            _store_optical_min_obs(),
            [cell for cell, state in states.items() if state == "pending"],
        )

    def _finish(result: dict[str, Any]) -> dict[str, Any]:
        """Pin the update's complete tag once every planned cell holds its record, whichever run lands last."""
        if plan is not None and (
            tag := finish_update(
                open_global_repo(store_path, get_credentials=store_credentials, region=s3_region), plan
            )
        ):
            log.info("Update %s has landed in every planned cell: tagged %s", plan.name, tag)
            result["update_complete_tag"] = tag
        return result

    # Resolved ONCE here, in the flow's own thread: the trailing assembly thread carries no
    # Prefect context, so reading the runtime id inside `_validate` would yield None for every
    # cell this cluster fills, and the validations would be untraceable back to the fill.
    validation_tag = validation_run_tag(flow_run_ctx.id)
    validation_target = ValidationTarget(paths, store_name, mask_name, s3_region)

    def _validate(zone: str, year: int, summary: dict[str, Any]) -> dict[str, Any]:
        """Hand one landed cell to its validation deployment, without waiting for it.

        Called for every cell as it finishes, on whichever thread finished it — the trailing
        assembly thread for a filled cell, this flow's own thread for a retag or an empty mark.
        Returns the summary unchanged: a landed, tagged cell must not be affected by anything
        that happens to its validation (see :mod:`._cell_validation`).

        The cell's coordinates come from the CALLER rather than out of ``summary``: every caller
        has them in hand, and reading them back would make the dispatch depend on the shape of a
        dict several fill paths each build separately — a cell whose summary spelled them
        differently would raise inside the thread that has just landed it.
        """
        dispatch_cell_validation(
            validation_deployment,
            zone=zone,
            year=year,
            summary=summary,
            target=validation_target,
            log=log,
            tag=validation_tag,
        )
        return summary

    def _fill_no_cluster(zone: str, year: int, run_id: str, empty_reason: dict | None = None) -> dict[str, Any]:
        # fill_zone_year's no-Ray paths: repo metadata + coverage bitmap only. s1_orbit is
        # never resolved against a mosaic here, so the unresolved value is fine. Validated like
        # any other cell (`_validate` returns the summary unchanged); every caller reaches a
        # TAGGED cell — a retag-only recovery whose data landed under some earlier run that may
        # never have been checked, or an empty mark (all-ocean, or no optical imagery), which
        # `_validate` declines for having nothing embedded.
        return _validate(
            zone,
            year,
            fill_zone_year(
                store_path=store_path,
                zone=zone,
                year=year,
                land_mask_path=land_mask_path,
                mosaic_base=f"{paths.inputs.rstrip('/')}/mosaics/{zone}/{year}",
                staging_base=f"{paths.outputs.rstrip('/')}/staging/{zone}/{year}",
                config=_config_for(s1_orbit, year),
                num_actors=1,
                log=log,
                run_id=run_id,
                get_credentials=iam_icechunk_credentials,
                s3_region=s3_region,
                # A retagged cell's master is caught up in planning, in case its fill died before that.
                registry_root=paths.optical_registry(store_path),
                empty_reason=empty_reason,
            ),
        )

    def _update_no_cluster(zone: str, year: int) -> dict[str, Any]:
        # The runner's no-Ray update path: no shard of the update is live in its mask, so planning
        # records that and returns before any inference; or the update is already recorded, and
        # planning catches up the cell's master in case the run died before merging it.
        assert plan is not None
        return fill_zone_year(
            store_path=store_path,
            zone=zone,
            year=year,
            land_mask_path=land_mask_path,
            mosaic_base=f"{mosaic_root.rstrip('/')}/mosaics/{zone}/{year}",
            staging_base=f"{staging_root}/{zone}/{year}",
            config=_config_for(s1_orbit, year),
            num_actors=1,
            log=log,
            run_id=run_id_prefix(model_version) + f"{zone}-{year}-{plan.name}-none",
            get_credentials=iam_icechunk_credentials,
            s3_region=s3_region,
            update=plan.target(zone, year, root=cast(str, update_root)),
            registry_root=paths.optical_registry(store_path),
        )

    for zone, year in cells:
        if plan is not None and states[(zone, year)] == "done":
            _update_no_cluster(zone, year)
            update_done.append((zone, year))
            continue
        if plan is not None and states[(zone, year)] != "pending":
            not_filled.append((zone, year))
            continue
        if plan is None and zone_year_complete(
            store_path, zone, year, get_credentials=iam_icechunk_credentials, s3_region=s3_region
        ):
            retagged.append(_fill_no_cluster(zone, year, run_id_prefix(model_version) + f"{zone}-{year}-retag"))
            continue
        if not zone_year_on_axis(store_path, zone, year, get_credentials=iam_icechunk_credentials, s3_region=s3_region):
            raise ValueError(
                f"Year {year} is not on zone {zone}'s pre-allocated axis (fixed at seeding, ADR-008 D1) — "
                "reseed the store or drop the year."
            )
        n_tiles = zone_live_tile_count(
            land_mask_path,
            zone,
            get_credentials=iam_icechunk_credentials,
            s3_region=s3_region,
            # An update's work is its own shards, so the actors it asks for are too.
            tiles=plan.target(zone, year, root=cast(str, update_root)).tiles if plan is not None else None,
        )
        if n_tiles == 0 and plan is not None:
            # None of the update's shards is live in its mask. The runner records that, with no
            # cluster: an update never marks a cell empty, only itself done.
            empty.append(_update_no_cluster(zone, year))
            continue
        if n_tiles == 0:
            # No mosaic exists or is needed; run_id is provenance-only here (no staging to
            # fingerprint and no mosaic to read).
            empty.append(_fill_no_cluster(zone, year, run_id_prefix(model_version) + f"{zone}-{year}-empty"))
            continue
        # Optical preflight, only when THIS flow produces the mosaics: a cell whose source
        # confirmably publishes nothing for its live land would otherwise pay for its ingest
        # and a share of the fleet before failing its coverage gate. Only CONFIRMED_ABSENT
        # refuses (see the module docstring's guarantees), and the refused cell is marked
        # complete empty here, in its own fill, with the reason on its run record. With
        # ingest=False the mosaics already exist upstream and are the source of truth, so no
        # preflight runs.
        if ingest:
            pre = preflight_optical_source(
                zone,
                _window_for(year),
                land_mask_path=land_mask_path,
                s2_sources=ingest_settings.s2_sources,
                recorded=(
                    get_root_attr(
                        f"{mosaic_root.rstrip('/')}/mosaics/{zone}/{year}/reflectance.zarr",
                        "_manifest",
                        get_credentials=iam_icechunk_credentials,
                        s3_region=s3_region,
                    )
                    or {}
                ).get("s2_source"),
                get_credentials=iam_icechunk_credentials,
                s3_region=s3_region,
                log=log,
            )
            if pre.finding is SourceFinding.CONFIRMED_ABSENT:
                log.warning(
                    "Optical preflight refused %s-%d after %d probe(s): %s — no ingest, no fleet share; "
                    "a fill marks it complete with no data (runs[%d].empty_reason records why).",
                    zone,
                    year,
                    pre.probes,
                    pre.reason,
                    year,
                )
                no_optical.append({"zone": zone, "year": year, "reason": pre.reason})
                # An update never marks a cell empty, only itself done; nor does a fill whose cell holds data.
                empty += (
                    [
                        _fill_no_cluster(
                            zone, year, run_id_prefix(model_version) + f"{zone}-{year}-empty", pre.empty_reason
                        )
                    ]
                    if plan is None
                    and not _holds_data(
                        open_global_repo(store_path, get_credentials=store_credentials, region=s3_region),
                        zone,
                        year,
                        f"{staging_root}/{zone}/{year}",
                        f"{mosaic_root.rstrip('/')}/mosaics/{zone}/{year}",
                    )
                    else []
                )
                continue
        live.append(SequentialCell(zone=zone, year=year, num_actors=min(num_actors, n_tiles), n_tiles=n_tiles))

    # DENSEST FIRST, on the unclamped tile count. Two things depend on it: the shared fleet only
    # ever shrinks across the run (no mid-campaign worker relaunch, island zones at the natural
    # taper), and — since the cluster starts inferring as soon as its FIRST zone lands — that
    # first zone must be big enough to keep the fleet busy while the rest of the window ingests.
    # NOT `num_actors`, which is `min(num_actors, n_tiles)`: every zone bigger than the fleet
    # clamps to the same value, leaving the whole dense end of the list — precisely the part
    # this ordering is for — in arbitrary order.
    live.sort(key=lambda c: c.n_tiles, reverse=True)
    log.info(
        "Triage for year(s) %s: %d retagged, %d empty, %d refused for no optical imagery, %d live cell(s) — order: %s",
        cell_years,
        len(retagged),
        len(empty),
        len(no_optical),
        len(live),
        [f"{c.zone}-{c.year}" for c in live],
    )
    if plan is not None:
        log.info(
            "Update %s: %d cell(s) already recorded, %d never filled and refused: %s",
            plan.name,
            len(update_done),
            len(not_filled),
            [f"{z}-{y}" for z, y in not_filled],
        )

    summary: dict[str, Any] = {
        "years": cell_years,
        "cells": [[c.zone, c.year] for c in live],
        "retagged": len(retagged),
        "empty": len(empty),
        "live": len(live),
        "no_optical": [[c["zone"], c["year"]] for c in no_optical],
        **(
            {"update": plan.name, "update_done": len(update_done), "not_filled": [list(c) for c in not_filled]}
            if plan is not None
            else {}
        ),
    }
    # Only mosaics this fill ingests are its to delete.
    delete_mosaics = ingest and cleanup_mosaics
    if not live:
        log.info("No live cells — no Ray cluster needed")
        return _finish({**summary, "sequential": None})

    _ingest_params = partial(
        _ingest_dispatch_params,
        paths=paths,
        mask_name=mask_name,
        s1_orbit=s1_orbit,
        ingest_settings=ingest_settings,
        allow_partial_window=allow_partial_window,
        allow_ingest_code_mismatch=allow_ingest_code_mismatch,
        s3_region=s3_region,
        branch=branch,
        update=update,
    )

    inputs = (
        _DeploymentCellInputs(
            deployment=ingest_deployment,
            params_for=_ingest_params,
            inputs_bucket=mosaic_root,
            staging_root=staging_root,
            cleanup_mosaics=cleanup_mosaics,
            # Also the width the flow PRIMES at: at one cell the opening window's siblings queue
            # behind the head cell, so "whichever mosaic lands first" is always the slowest.
            width=ingest_width,
            log=log,
            # Parent-derived tag so the cancellation/crash hook can sweep live child ingests
            # from a fresh process (see _ingest_child_tag). None outside a Prefect run.
            child_tag=_ingest_child_tag(flow_run_ctx.id) if flow_run_ctx.id else None,
            ingest_limit_name=ingest_limit_name,
        )
        if ingest
        else None
    )

    # Resolve the immutable code artifact (AMI ID + optional tarball ETag) ONCE for the whole
    # run — a run-wide constant every cell's staging run_id folds in. NOT the mutable
    # `code_suffix` label (a re-baked AMI or overwritten tarball must start fresh staging
    # prefixes), and resolved in the Ray provisioning region (None → us-west-2), not the storage
    # `s3_region`. Placed after the no-live-cells early return so triage-only runs make no AWS
    # call. Pinning the AMI component to the id the cluster boots keeps this flow's staging
    # fingerprint and its provisioned image from disagreeing: leaving it None on a direct call
    # would read the SSM pointer twice — here and again in ray_cluster — so a re-bake landing
    # between them boots a different image than the prefix was fingerprinted against.
    ami_id = ami_id or _resolve_ami_id(ami_ssm_name, None)
    env_image_uri = env_image_uri or _resolve_env_image_uri(code_bucket, code_suffix, None)
    # The campaign's staging identity when it supplied one, and only otherwise the
    # AMI-plus-tarball artifact identity. This is the campaign's fill: recomputing the
    # artifact identity here would undo the narrowing for the path that actually runs — any AMI
    # re-bake or tarball change would abandon every staged tile, and the campaign's documented
    # `force_staging_reuse` / `force_staging_restage` parameters would do nothing here. The
    # fallback is for a direct call, which has no parent to inherit from.
    code_identity = staging_code_identity or _resolve_code_identity(
        ami_ssm_name, code_bucket, code_suffix, None, ami_id, env_image_uri
    )

    def _prepare(cell: SequentialCell) -> PreparedCell:
        # Everything here needs the cell's mosaic, so it runs only after the cell's ingest (if
        # any) has landed: orbit resolution probes the mosaic, the coverage gate reads its
        # months, and the run_id fingerprints its ingest marker (identical inputs → resume
        # staging; any change → fresh prefix).
        mosaic_base = f"{mosaic_root.rstrip('/')}/mosaics/{cell.zone}/{cell.year}"
        resolved = resolve_s1_orbit(
            mosaic_base,
            s1_orbit,
            allow_none=not require_s1,
            get_credentials=iam_icechunk_credentials,
            s3_region=s3_region,
        )
        # KEPT, not just gated on: the summary names the months and dates the mosaics actually
        # held, the mosaics are deleted once the cell lands so nothing downstream can recover
        # it, and a cell filled with ``allow_partial_window`` would otherwise publish with no
        # record of what was missing.
        coverage = check_time_window_coverage(
            mosaic_base,
            _window_for(cell.year),
            s1_orbit=resolved,
            skip_coverage_check=allow_partial_window,
            get_credentials=iam_icechunk_credentials,
            s3_region=s3_region,
        )
        return PreparedCell(
            mosaic_base=mosaic_base,
            staging_base=f"{staging_root}/{cell.zone}/{cell.year}",
            run_id=_staging_run_id(
                cell.zone,
                cell.year,
                inputs_bucket=mosaic_root,
                min_valid_coverage=ingest_settings.min_valid_coverage,
                s1_orbit=s1_orbit,
                allow_partial_window=allow_partial_window,
                allow_s2_only=allow_s2_only,
                optical_min_obs=_store_optical_min_obs(),
                code_identity=code_identity,
                model_version=model_version,
                get_credentials=iam_icechunk_credentials,
                s3_region=s3_region,
                update=update,
            ),
            config=_config_for(resolved, cell.year),
            input_coverage=coverage,
        )

    # on_actor_retire fires only from idle retirement, which the scheduler suppresses while the
    # zone stream is unexhausted — so this terminator is inert mid-stream and only drains the
    # fleet early during the true cluster tail. A dead actor's abandoned instance is reclaimed
    # by the autoscaler idle timeout instead (idle_timeout_minutes, below).
    terminator = make_instance_terminator(log=log)

    def _plan(cell: SequentialCell, prep: PreparedCell) -> ZonePlan:
        return plan_zone_inference(
            store_path=store_path,
            zone=cell.zone,
            year=cell.year,
            land_mask_path=land_mask_path,
            mosaic_base=prep.mosaic_base,
            config=prep.config,
            log=log,
            run_id=prep.run_id,
            get_credentials=iam_icechunk_credentials,
            s3_region=s3_region,
            update=plan.target(cell.zone, cell.year, root=cast(str, update_root)) if plan is not None else None,
            # A cell this session finds already landed has its master caught up here, as triage's do.
            registry_root=paths.optical_registry(store_path),
        )

    # The shared stream session: ONE set of actors for EVERY zone in the cluster, whatever orbit
    # each resolves, fed via the runner's more_work source. The placeholder path args are never
    # used — the initial chunk list is empty and every streamed item carries its own ZoneContext.
    #
    # The session orbit is only the REQUEST (default "both") and constrains nothing: the
    # resolved orbit travels on each cell's ZoneContext, exactly as its time window does, so a
    # radar-free cell resolving `none` is ordinary work rather than something to route around —
    # which matters, because radar-free zone-years are a predictable population, not an anomaly.
    # The window here is likewise only a DEFAULT, since every work item carries its own cell's
    # window. Pinning the config to live[0] — the densest live cell, NOT a leaked triage loop
    # variable — keeps it deterministic and matches the cell the session is sized for.
    session_config = _config_for(s1_orbit, live[0].year)

    # Size the shared session by the LARGEST cell's clamped request, not the raw fleet ceiling:
    # the session provisions its first actor batch before any streamed work arrives, so a small
    # cluster (e.g. a one-tile zone list) would otherwise request the full default fleet for
    # work that can never use it. live is sorted descending and each cell is already clamped to
    # min(num_actors, its live tiles), so live[0] IS the run's true ceiling.
    session_actors = live[0].num_actors

    def _session(
        more_work: Callable[[], list[WorkItem] | None],
        on_item_done: Callable[[WorkItem, dict[str, Any]], None],
    ) -> list[dict[str, Any]]:
        return run_inference(
            session_actors,
            session_config,
            [],
            "chained-session",
            "chained-session",
            # Each cell's work carries its own run id; this placeholder only meets the runner's
            # encoder check, which reads an unprefixed id as v1.1 staging and refuses a v2 store.
            run_id_prefix(model_version) + "chained-session",
            t0_flow,
            log,
            on_actor_retire=terminator,
            on_fleet_demand=publish_fleet_mix,
            get_credentials=iam_icechunk_credentials,
            s3_region=s3_region,
            retire_idle_actors=True,  # the scheduler holds off until the source is exhausted
            more_work=more_work,
            # The runner publishes its availability predicate on the source callable (see
            # `sequential_fill`), so the session contract stays two-argument. Without it a `[]`
            # poll is taken at face value and an operator pause holding real work would let the
            # fleet go. Holding through ingest starvation answers that work is always coming,
            # which keeps the fleet until the source is exhausted.
            source_has_work=((lambda: True) if hold_gpus_when_ingest_starved else getattr(more_work, "has_work", None)),
            on_item_done=on_item_done,
        )

    #: Where a landed cell's deletes go. Owned here rather than by the runner because the
    #: STAGING delete is issued from inside `assemble_zone_year`, which the runner cannot reach;
    #: the runner is handed this same pool and is what joins it at the drain. Both deletes of a
    #: cell are multi-terabyte and neither may hold the single assembly thread — that cost 91-117
    #: minutes of idle assembly slot per cluster on 2026-08-31.
    housekeeping = ThreadPoolExecutor(max_workers=4, thread_name_prefix="cell-housekeeping")
    #: A record this fill publishes itself (no provenance deployment, or its dispatch failed): one at
    #: a time, as each takes most of the task's cores for hours, and never ahead of a delete.
    publications = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cell-provenance")

    def _assemble(handoff: ZoneFillHandoff, prep: PreparedCell) -> dict[str, Any]:
        # The validation dispatch rides HERE, on the trailing assembly thread, immediately after
        # the cell's tag is created — not at the end of the flow. The runner calls this once per
        # cell while the next cell is already inferring, so cell N is validated while cell N+1
        # works; batching at the end of the zone list would instead put every cell's verdict
        # hours after the defect it would have caught.
        return _validate(
            handoff.zone,
            handoff.year,
            assemble_zone_year(
                handoff,
                store_path=store_path,
                staging_base=prep.staging_base,
                # The published registry's ROOT, derived from the STORE THIS RUN WRITES. Deriving
                # it from the default repo name instead put this flow's run files beside
                # `tessera.icechunk` while it filled `tessera-radar` (2026-08-19). Bucket
                # conventions belong to BucketPaths (§0.3); the run file's name is composed
                # downstream, where the run id is.
                registry_root=paths.optical_registry(store_path),
                # The depth rule every registry row is judged against, from the store root — the
                # same cached read `_config_for` gates inference on, so the row states the line
                # the fill actually applied. This is a SECOND entry into `assemble_zone_year`
                # (`fill_zone_year` is the other); omitting it publishes rows whose `obs_max` and
                # `median_obs_where_any` have no line to be measured from, with `None` reading as
                # "this fill applied no depth rule".
                optical_min_obs=_store_optical_min_obs(),
                input_coverage=prep.input_coverage,
                log=log,
                cleanup_staging=cleanup_staging,
                # OFF the assembly thread: measured at ~2 h per cell inline, during which the
                # next cell's assembly could not start even with its tiles fully staged.
                # Executor.submit takes *args, which ty does not match to a one-argument callable.
                defer_cleanup=housekeeping.submit,  # ty: ignore[invalid-argument-type]
                defer_provenance=publications.submit,  # ty: ignore[invalid-argument-type]
                n_assembly_workers=n_assembly_workers,
                provenance_copy_workers=provenance_copy_workers,
                dispatch_provenance=provenance_dispatcher(provenance_deployment, s3_region)
                if provenance_deployment
                else None,
                cleanup_mosaics=delete_mosaics,
                get_credentials=iam_icechunk_credentials,
                s3_region=s3_region,
            ),
        )

    # START THE INGEST WINDOW, THEN WAIT FOR THE FIRST MOSAIC TO LAND — ANY OF THEM.
    #
    # A GPU fleet is never booted speculatively: `ray up` is not requested until a real mosaic
    # exists. But waiting on a NAMED cell means waiting on `live[0]`, the densest zone and so
    # the slowest to ingest; on the real coverage counts a cluster's opening window spans 4-10 h
    # of ingest, so blocking on the head idles the fleet ~6 h with finished mosaics already on
    # disk — and the wider the fleet, the larger that is as a share of the run. So: start the
    # whole window and take whichever lands first. The feeder does the same thereafter
    # (sequential_fill._take_next), which is what keeps the saving at the next cell. The
    # densest-first ORDER still sizes the session from the largest cell and puts the island tail
    # last; it is simply no longer a barrier.
    #
    # `inference_start_delay_minutes` then holds the request a while longer, for a job too small
    # for that to pay: when every cell infers in minutes, the first landing boots a fleet that
    # finishes it and idles until the next one lands.
    #
    # INSIDE the shutdown guard, deliberately. `start` submits every cell at once, so from the
    # first submission onward there are child ingest runs only `shutdown()` can cancel. Priming
    # above the `try` let any failure in between — a raising `start`, an unexpected error in the
    # wait — return without cancelling them, leaving children writing mosaic prefixes that a
    # prompt retry of this flow would then race.
    wedged: TrailingAssemblyWedgedError | None = None
    try:
        if inputs is not None:
            # EVERY live cell, not a look-ahead window: the pool's width is what
            # bounds concurrency, and starting only a window meant a new ingest could not begin
            # until the feeder admitted a cell (which waits on an assembly) — so a cluster
            # configured for 6 concurrent ingests ran 1.
            ingest_window = live
            for cell in ingest_window:
                inputs.start(cell.zone, cell.year)

            log.info(
                "Ingesting %d cell(s), %d at a time for now; GPUs are requested %s (densest first: %s tiles)",
                len(ingest_window),
                ingest_width(),
                f"{inference_start_delay_minutes:g} min after the first mosaic lands, or once every "
                "ingest has finished if sooner"
                if inference_start_delay_minutes
                else "as soon as the first mosaic lands",
                ", ".join(f"{c.n_tiles:,}" for c in ingest_window[:6]),
            )
            t0 = time.monotonic()
            window_cells = [(c.zone, c.year) for c in ingest_window]
            first = inputs.wait_first(window_cells)
            if first is None:  # nothing was started (no adapter cells) — nothing to wait for
                log.warning("No ingest was started for this cluster; requesting GPUs without waiting")
            else:
                landed = next(c for c in ingest_window if (c.zone, c.year) == first)
                log.info(
                    "Mosaic for %s-%d (%s tiles) ready after %.1fs%s; %d zone(s) still ingesting",
                    landed.zone,
                    landed.year,
                    f"{landed.n_tiles:,}",
                    time.monotonic() - t0,
                    "" if inference_start_delay_minutes else " — requesting GPUs",
                    len(ingest_window) - 1,
                )
                if inference_start_delay_minutes:
                    inputs.hold_for_backlog(window_cells, inference_start_delay_minutes)

        # Pin a deterministic cluster name from the flow-run id so the cancellation hook can
        # re-derive it and terminate the fleet by tag even in a fresh module import (globals
        # unset) — a cancel before activate() records the name must not hit the "no cluster
        # name" path and leak the shared GPU fleet.
        with ray_cluster(
            log,
            ami_ssm_name=ami_ssm_name,
            ami_id=ami_id,
            env_image_uri=env_image_uri,
            ssm_prefix=ssm_prefix,
            cloudwatch_log_group=cloudwatch_log_group,
            code_bucket=code_bucket,
            code_suffix=code_suffix,
            idle_timeout_minutes=idle_timeout_minutes,
            cluster_name=cluster_name_for_flow_run(flow_run_ctx.id),
            launch_pacing=launch_pacing,
            gpu_fallback_instance_types=gpu_fallback_instance_types or (),
            gpu_fallback_vcpu_budget=gpu_fallback_vcpu_budget,
        ) as resolved_yaml:
            activate(resolved_yaml)
            from tessera_embeddings.providers.aws.fleet_mix import publisher_for_resolved_yaml

            # Read AFTER `ray up`, because the ceilings come from the resolved config it was
            # handed. `_session` closes over the name and is called below, so assigning here
            # reaches every session this cluster runs.
            publish_fleet_mix = publisher_for_resolved_yaml(resolved_yaml, gpu_fallback_vcpu_budget, log)
            try:
                seq = fill_zones_sequential(
                    cells=live,
                    prepare=_prepare,
                    plan=_plan,
                    session=_session,
                    assemble=_assemble,
                    housekeeping=housekeeping,
                    session_s1_orbit=s1_orbit,
                    log=log,
                    inputs=inputs,
                    look_ahead=look_ahead,
                    max_retained_failures=max_retained_failures,
                    attempts_per_cell_in_cluster=attempts_per_cell_in_cluster,
                    fault=fault,
                    # Built here rather than in the runner: the runner is Prefect-free, so "is
                    # inference paused" reaches it as a plain callable.
                    paused=(pause_signal(inference_pause_gate, log=log) if inference_pause_gate else None),
                )
            except TrailingAssemblyWedgedError as exc:
                # LATCHED AT THE POINT OF DETECTION, inside the Ray context. The crash-not-fail
                # invariant must not depend on this exception surviving the unwinding: leaving the
                # `with` runs `ray_cluster`'s teardown (`ray.shutdown`, `ray down`, tag
                # termination), and an exception THERE replaces this one, after which the outer
                # `finally` would see no wedge and report FAILED with the assembly thread alive.
                # Every layer between detection and action is a place the signal can be dropped.
                wedged = exc
                raise
    finally:
        # Joined HERE because this `finally` is the only place covering every way the runner can
        # exit — the normal return, its partial-failure RuntimeError (a normal exit path, per
        # the note below), a feeder crash, and cancellation. The runner joins it too after its
        # retry pass; `shutdown` is idempotent, and the guarantee is that no path returns while
        # multi-terabyte deletes are outstanding. INGEST DOWN FIRST, then join the deletes:
        # joining first blocked teardown for the length of a staging delete (~2 h) while ingest
        # children kept running and writing mosaics, wasting resources and able to race a manual
        # retry. Nothing about the join needs ingest alive, so the urgent stop goes first.
        if inputs is not None:
            inputs.shutdown()
        if wedged is None:
            housekeeping.shutdown(wait=True)
            publications.shutdown(wait=True)
        else:
            # ON THE WEDGED PATH THERE IS NO JOIN. This join has THREE unbounded legs — the
            # `s5cmd` subprocess, the `fsspec` recursive `rm` it falls back to, and the
            # read-back that lists objects — so waiting here is waiting forever, and the exit
            # below is the one thing that must happen. Abandoning an in-flight delete can leak
            # a storage prefix: recoverable, and it costs storage. Failing to exit leaves a
            # cluster the campaign driver may read as quiescent and dispatch a second writer
            # onto, which is the outcome the exit exists to prevent. Dying wins.
            housekeeping.shutdown(wait=False, cancel_futures=True)
            publications.shutdown(wait=False, cancel_futures=True)
        # The context manager has already torn the cluster down (or the hook will, on
        # cancellation) — clear the hook state even when the runner raises (its partial-failure
        # RuntimeError is a NORMAL exit path).
        deactivate()
        if wedged is not None:
            # LAST, after the fleet is down and the ingests are cancelled: this does not return.
            _end_process_after_wedged_drain(wedged, log)

    log.info(
        "Year %d sequential fill: %d/%d live cells landed (plus %d retagged, %d empty)",
        year,
        seq["succeeded"],
        seq["cells"],
        len(retagged),
        len(empty),
    )
    return _finish({**summary, "sequential": seq})

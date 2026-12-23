"""Shard-aligned, land-masked writer for the global store (ADR-008 D3/D6).

Fills one (zone, year) with whole shards in a single Icechunk commit. The
d3v2-verified write path: each worker reads its assigned shard *sources* and
writes each shard's region in one raw-zarr assignment - real data in land inner
chunks, fill (elided by the sharding codec) elsewhere - so every shard object is
emitted once, no dense nodata, and no read-modify-write except where a targeted
update merges into the pixels a source owns (:meth:`ShardSource.pixels`).

Cooperative fork/merge: the coordinator forks the session, workers write into
their fork, the coordinator merges and makes **one commit per (zone, year)**,
updating ``years_complete`` in the same commit (D1). Commits are UNGATED. They do
contend on the branch-tip CAS -- every zone group shares one repo -- but that
was measured at 2.2 s for 16 simultaneous committers and 15 s for 120, with zero
unresolvable conflicts at every N. See
``context_docs/storage/writing-to-the-global-store.md``.

A :class:`ShardSource` decouples the writer from *where* shard data comes from
(staged inference files in production; synthetic in tests), and must be picklable
so it can be shipped to spawned workers. :func:`run_forked` is the shared
fork → parallel-write → merge scaffolding; the single-ROI assembly engine
(:mod:`tessera_embeddings.inference.assembly`) drives it with a different
worker body.

Progress is reported at two levels, because no single scope can see both. The
coordinator (:func:`_await_forks`) knows the total and states, on a timer, how
many payloads are still outstanding — but a payload only completes near the end
of the write, so it cannot draw a curve alone. Each worker
(:func:`_write_shards_worker`) states its own within-payload progress on the
same timer, and since workers are separate spawned processes with no shared
counter, those lines are what a log reader aggregates into the write-wide curve.
Routing differs too: the coordinator logs through the caller-supplied ``log``
(a Prefect flow passes its run logger down, the only route to the Prefect API —
this module's own logger reaches only the process's log stream), while a worker
can only use the module logger of its own spawned process.
"""

from __future__ import annotations

import ctypes
import faulthandler
import logging
import multiprocessing
import threading
import time
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from typing import Any, Protocol, cast

import icechunk
import numpy as np
import zarr

from tessera_embeddings.config.environment import code_identity, configure_logging
from tessera_embeddings.config.fault_injection import ArmedFault, hard_exit_after_flush
from tessera_embeddings.config.store_geometry import axis_roles, dims_of, level0, window
from tessera_embeddings.config.store_layout import SHARD_PX
from tessera_embeddings.storage.conventions import STACK_ATTR, assert_stack_matches, library_stack
from tessera_embeddings.storage.icechunk_logging import traced_commit
from tessera_embeddings.storage.session_catch_up import (
    CATCH_UP_INTERVAL_S,
    CatchUpAbortedTheWaitError,
    catch_up_best_effort,
    ticking,
)
from tessera_embeddings.storage.time_axis import read_time_values, year_of
from tessera_embeddings.storage.zone_grid import Half, group_and_half

_log = logging.getLogger(__name__)

#: How often :func:`run_forked`'s coordinator states how many payloads are still
#: outstanding, and how often a worker states its own progress within one.
#: A forked write emits nothing between its start and its finish, so without a
#: periodic line a healthy long write and a hung one are indistinguishable in the
#: log — and the operator's only recourse is to guess. Set far enough apart to stay
#: quiet for short writes and close enough to bound how long a stall hides.
PROGRESS_INTERVAL_S = 300.0

#: No shard progress for this long and the fork phase is declared wedged. One-sided: ~6x the
#: longest gap a healthy dense write produces, and the failure it bounds sat for days, so erring
#: long costs nothing. ``context_docs/assembly/assembly-wedges-during-fork-phase-2026-09-04.md``.
FORK_STALL_TIMEOUT_S = 1800.0


class ForkPhaseStalledError(RuntimeError):
    """The fork phase made no shard progress for the watchdog's timeout and was torn down.

    Its own type, not :class:`CatchUpAbortedTheWaitError`: both end the wait, but an operator
    needs to know whether a catch-up failed or the write itself stopped. The cell is retained.
    """


class PhaseTimer:
    """Wall- and CPU-second accumulator for the phases of a fork worker.

    Two clocks per span because they answer different questions: wall time is how
    long a phase held the worker, CPU time how much of that was computation. Their
    difference is time spent *blocked* — on the object store, almost always — which
    a wall clock alone cannot distinguish from work, and exposing that distinction
    is what the caller's summary record is for. CPU time is process-wide
    (:func:`time.process_time`), so work the storage layer or a codec does on its
    own threads is still counted: the CPU figure is an upper bound on the phase's
    in-process compute, never an undercount.

    Spans with the same name accumulate. Spans must not overlap or nest: each
    moment of the worker's life belongs to at most one phase, so the per-phase
    walls plus the un-phased residue sum to the worker's total wall time — the
    invariant that lets a reader attribute every second of a slow worker.

    The cost per span is four clock reads, so per-tile spans in a hot loop are
    safe; nothing here writes a log line.
    """

    class _Span:
        """One timed entry into a phase; ``with timer.phase(name):`` scoped."""

        __slots__ = ("_cpu0", "_name", "_timer", "_wall0")

        def __init__(self, timer: PhaseTimer, name: str) -> None:
            self._timer = timer
            self._name = name

        def __enter__(self) -> PhaseTimer._Span:
            self._wall0 = time.monotonic()
            self._cpu0 = time.process_time()
            return self

        def __exit__(self, *exc: object) -> None:
            self._timer._add(self._name, time.monotonic() - self._wall0, time.process_time() - self._cpu0)

    def __init__(self) -> None:
        self._wall0 = time.monotonic()
        self._cpu0 = time.process_time()
        self._wall: dict[str, float] = {}
        self._cpu: dict[str, float] = {}

    def _add(self, name: str, wall: float, cpu: float) -> None:
        self._wall[name] = self._wall.get(name, 0.0) + wall
        self._cpu[name] = self._cpu.get(name, 0.0) + cpu

    def phase(self, name: str) -> PhaseTimer._Span:
        """A context manager timing one entry into phase ``name``."""
        return PhaseTimer._Span(self, name)

    def stats(self) -> dict[str, float]:
        """Accumulated ``{<phase>_s, <phase>_cpu_s}`` per phase, plus ``wall_s``/``cpu_s`` since construction.

        Values are rounded — these feed a single JSON log record, and
        sub-millisecond precision is noise at the durations that matter here.
        """
        out: dict[str, float] = {}
        for name, wall in self._wall.items():
            out[f"{name}_s"] = round(wall, 3)
            out[f"{name}_cpu_s"] = round(self._cpu[name], 3)
        out["wall_s"] = round(time.monotonic() - self._wall0, 3)
        out["cpu_s"] = round(time.process_time() - self._cpu0, 3)
        return out


class ShardSource(Protocol):
    """Supplies the shard data for one (zone, year) fill.

    Implementations must be picklable (a frozen dataclass) so the writer can ship
    them to spawned workers.
    """

    def live_shards(self) -> Iterable[tuple[int, int]]:
        """Return the ``(sy, sx)`` shard indices that have data to write."""
        ...

    def load(self, shard: tuple[int, int]) -> dict[str, np.ndarray]:
        """Return ``{var_name: block}`` for a shard - each block covers the whole
        (edge-clamped) shard region with ocean inner chunks at the array fill
        value, with a one-slot time axis and in the destination array's axis order.
        Return ``{}`` to skip a shard entirely.
        """
        ...

    def pixels(self, shard: tuple[int, int]) -> np.ndarray | None:
        """Return the ``(h, w)`` pixels of ``shard`` this source owns, or ``None`` for all of them.

        A mask makes the write a MERGE: the worker reads the shard already in the store and
        replaces only the masked pixels, in every variable, so a targeted update can fill a
        shard's holes without touching the pixels around them.
        """
        ...


def commit_with_rebase(
    session: icechunk.Session,
    message: str,
    *,
    tries: int = 1000,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Commit, auto-rebasing on a moved branch tip; return the snapshot id.

    Uses icechunk's built-in rebase loop with a :class:`ConflictDetector` - enough
    for our write model, where concurrent commits touch disjoint groups/regions
    and always rebase cleanly (run-1 T0/T5: zero unresolvable conflicts). A real
    chunk conflict surfaces as ``RebaseFailedError`` rather than being masked.

    Commits are UNGATED: concurrency here buys a SLOWDOWN, not a failure -- 2.2 s
    commits at 16 concurrent committers, 15 s at 120, zero unresolvable conflicts at
    every N. See ``context_docs/storage/writing-to-the-global-store.md``.

    **Timed here, and here is the only place that sees every commit.** That decision's
    reopen criterion is commit LATENCY, and the obvious detector -- ``commit_s`` in
    ``ASSEMBLY_SUMMARY`` -- cannot see the dominant source of concurrent commits: a
    terminal cell marks itself through ``mark_zone_year_empty`` and returns without ever
    reaching ``assemble_global``, and terminal cells were **72 of the first 78**
    completions. One line per commit, so the volume is one per zone-year.
    """
    started = time.monotonic()
    snapshot = traced_commit(
        session, message, rebase_with=icechunk.ConflictDetector(), rebase_tries=tries, metadata=metadata
    )
    _log.info("COMMIT %.2fs: %s", time.monotonic() - started, message)
    return snapshot


def shard_pitch(arr: zarr.Array) -> int:
    """An array's northing write granularity: shard height if sharded, else chunk height.

    Read on the first axis that is neither time nor band, by name, so a band-first array (ADR 031)
    and a staged tile with no time axis answer the same as a band-last zone array.
    """
    names = dims_of(arr) or ("time", "y")
    return (arr.shards or arr.chunks)[next(i for i, d in enumerate(names) if d not in ("time", "band"))]


#: Live shard counts, ``[done_0, total_0, ...]`` by worker index. Shared memory reaches a spawned
#: child only through the pool INITIALIZER -- it cannot be pickled into a submitted payload.
#: ``None`` off the pool path, which includes the single-payload in-process run.
_PROGRESS_SLOTS: ctypes.Array[ctypes.c_long] | None = None


def _init_fork_worker(slots: ctypes.Array[ctypes.c_long]) -> None:
    """Runs once per spawned child: configure logging (a spawned process inherits none, so the
    root WARNING default would discard its records), stash the slots it reports counts into, and
    tie its life to the coordinator's.
    """
    global _PROGRESS_SLOTS
    configure_logging()
    _PROGRESS_SLOTS = slots
    threading.Thread(target=_exit_with_coordinator, name="coordinator-watch", daemon=True).start()


def _exit_with_coordinator() -> None:
    """End this worker when its coordinator dies without terminating the pool.

    A cancelled flow is SIGKILLed, so :func:`run_forked`'s ``finally`` never runs. Its workers would
    write on, then wait for work forever, holding the output pipe that keeps the container alive.
    """
    coordinator = multiprocessing.parent_process()
    if coordinator is None:
        return
    coordinator.join()
    hard_exit_after_flush(1, log=_log, message="The coordinator process is gone; this fork worker is exiting")


def report_shard_progress(worker_index: int, done: int, total: int) -> None:
    """Publish a worker's shard counts where the COORDINATOR can read them: a worker's own log
    line never reaches the orchestrator. Unlocked on purpose -- monotone counters where a torn
    read costs one stale line, against a lock taken on every shard. No-op off the pool path.
    """
    if _PROGRESS_SLOTS is None:
        return
    _PROGRESS_SLOTS[2 * worker_index] = done
    _PROGRESS_SLOTS[2 * worker_index + 1] = total


def _await_forks(
    futures: list[Future],
    progress_interval_s: float,
    *,
    unit: str = "partitions",
    label: str | None = None,
    what: str = "Assembly",
    log: logging.Logger | logging.LoggerAdapter[logging.Logger] | None = None,
    slots: ctypes.Array[ctypes.c_long] | None = None,
    abort: threading.Event | None = None,
    stalled: threading.Event | None = None,
) -> list[Any]:
    """Collect ``futures`` in submission order, logging what is still outstanding.

    Returns results positionally rather than by completion order, because a fork's
    position is its band and :meth:`icechunk.Session.merge` is given them as the
    caller's payloads were ordered. Re-raises the first failure in that same order,
    matching what ``Executor.map`` would have done.

    ``abort``, when set, ends the wait early — it answers "is there any point still
    waiting?". The forks' own failures already stop the wait; this covers the case
    where something outside them has made the fill uncommittable, so the writes still
    running are known to be wasted.

    ``unit`` is the caller's name for one payload. What a payload holds is the
    caller's decision (northing bands for one, round-robin tile partitions for
    another), so a fixed noun would misdescribe the work for all callers but one.
    ``label`` names WHAT is being assembled — the zone group for a global fill, the
    tile for a single-area one. Campaign logs interleave cells, so a progress line
    that names no cell cannot be attributed to one. ``what`` names the work the line opens with.
    ``log`` is where the lines go: the module logger reaches only the process's own
    log stream, so a caller inside a flow passes its run logger to make the wait
    visible to the orchestrator as well.
    """
    logger = log or _log
    where = f" [{label}]" if label else ""
    started = time.monotonic()
    pending: set[Future] = set(futures)
    while pending:
        done, pending = wait(pending, timeout=progress_interval_s, return_when=FIRST_COMPLETED)
        if stalled is not None and stalled.is_set():
            # The watchdog tore the pool down: the WRITE stopped, which is a different fact from a
            # failed catch-up and must read as one in the failure.
            raise ForkPhaseStalledError(
                "the fork phase made no shard progress for the stall timeout; the worker pool was "
                "terminated and this cell is retained for resume"
            )
        if abort is not None and abort.is_set():
            # The caller will raise the real cause; this only stops the waiting. Returning
            # instead would look like success, and the fill would merge forks it must not.
            raise CatchUpAbortedTheWaitError("a periodic catch-up failed, so this fill can no longer commit safely")
        # SURFACE A FAILURE AS SOON AS IT LANDS. A fork dies on a deterministic fault — a
        # corrupt staged tile, a dtype the destination cannot hold — and every other fork is
        # going to hit the same wall or write shards that will be discarded anyway. Collecting
        # results only once `pending` empties costs the rest of a multi-hour assembly to learn
        # what the first fork already knew.
        for future in done:
            if future.exception() is not None:
                future.result()  # re-raises, with the worker's traceback attached
        if pending:
            # SHARDS, not payloads: a payload completes only when its worker returns and they all
            # return at the end, so the payload figure reads 0/N for the whole write. `slots` is
            # what the workers have actually written; withheld until ALL have reported a total.
            n = len(futures)
            shards = ""
            if slots is not None:
                totals = [slots[2 * i + 1] for i in range(n)]
                # EVERY worker's total, or none. Workers start staggered, so a denominator summed
                # over only those that have reported is short -- and a short denominator reports
                # near-completion while most of the write is still outstanding.
                if all(t > 0 for t in totals):
                    got = sum(slots[2 * i] for i in range(n))
                    want = sum(totals)
                    shards = f"{got}/{want} shards written ({100.0 * got / want:.0f}%), "
            logger.info(
                "%s progress%s: %s%d/%d %s outstanding after %.0f min",
                what,
                where,
                shards,
                len(pending),
                n,
                unit,
                (time.monotonic() - started) / 60.0,
            )
    return [future.result() for future in futures]


def _terminate_pool(ex: ProcessPoolExecutor) -> None:
    """Tear a fork pool down without waiting on it, then kill whatever is still alive.

    Never joined, even on the clean path: a worker's fork is already the parent's, so
    ``shutdown(wait=True)`` on one that will not exit is an unbounded park that would make the
    watchdog inert. Safe because an unmerged ``ForkSession`` is icechunk's own way to orphan
    chunks — a kill costs unreferenced objects, never committed data. ``_processes`` is private
    (no public terminate API) and read BEFORE ``shutdown``, which nulls it; guarded so a rename
    degrades to a wait-free shutdown.
    """
    procs = list((getattr(ex, "_processes", None) or {}).values())
    ex.shutdown(wait=False, cancel_futures=True)
    for proc in procs:
        if proc.is_alive():
            proc.terminate()


@contextmanager
def _fork_stall_watchdog(
    slots: ctypes.Array[ctypes.c_long],
    n_workers: int,
    stalled: threading.Event,
    ex: ProcessPoolExecutor,
    *,
    timeout_s: float,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger] | None = None,
) -> Generator[None]:
    """Fail a wedged fork phase instead of letting it hang forever — the assembly's one backstop.

    A daemon thread watches the shard counters the workers write into shared memory, which advance
    whether or not the coordinator thread is running. If the total stops moving for ``timeout_s``
    it sets ``stalled`` so :func:`_await_forks` raises and terminates the pool — which also frees
    a coordinator parked in the wait — and only THEN dumps every thread's stack (unobtainable
    otherwise: Fargate denies ``CAP_SYS_PTRACE``). It canNOT unwind a coordinator parked inside
    icechunk itself;
    the dump still fires. Best-effort throughout: a watchdog that could end a healthy write, or
    that dies on one failed read, is worse than none.
    """
    logger = log or _log

    def _written() -> int:
        # Best-effort read of a lock-free shared array; a torn long only misreads the total by
        # one worker's count for one tick, which cannot manufacture a 30-minute stall.
        try:
            return sum(slots[2 * i] for i in range(n_workers))
        except Exception:
            return -1

    stopped = threading.Event()

    def _watch() -> None:
        last_seen = _written()
        last_change = time.monotonic()
        # Poll well inside the timeout so a real stall is caught promptly and a brief pause is
        # not; the timeout, not this period, is what a healthy write is judged against.
        period = min(30.0, timeout_s / 10.0)
        while not stopped.wait(period):
            now = _written()
            if now != last_seen:
                last_seen, last_change = now, time.monotonic()
                continue
            if time.monotonic() - last_change < timeout_s:
                continue
            # SIGNAL AND TEAR DOWN FIRST, DIAGNOSE AFTERWARDS. `suppress` covers a diagnostic
            # that RAISES; nothing covers one that never RETURNS, and both of these block rather
            # than raise when the container's log pipe is full or a remote handler is unreachable.
            # Diagnosing first is how the one component whose purpose is to end a hang gets ended
            # by one, leaving the pool up and the fill outstanding forever.
            stalled_min = (time.monotonic() - last_change) / 60.0
            stalled.set()
            with suppress(Exception):
                _terminate_pool(ex)
            with suppress(Exception):
                logger.critical(
                    "ASSEMBLY FORK PHASE STALLED: no shard progress for %.0f min (%d shards "
                    "written across %d workers). The fill publishes nothing further; tearing the "
                    "worker pool down so it fails and its cell can be re-dispatched. Thread stacks "
                    "follow.",
                    stalled_min,
                    max(last_seen, 0),
                    n_workers,
                )
            with suppress(Exception):
                faulthandler.dump_traceback()
            return  # one shot: the pool is gone, so there is nothing left to watch

    watcher = threading.Thread(target=_watch, name="fork-stall-watchdog", daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stopped.set()


def run_forked(
    session: icechunk.Session,
    worker_fn: Callable[[dict[str, Any]], Any],
    payloads: list[dict[str, Any]],
    *,
    progress_interval_s: float = PROGRESS_INTERVAL_S,
    fork_stall_timeout_s: float = FORK_STALL_TIMEOUT_S,
    unit: str = "partitions",
    label: str | None = None,
    what: str = "Assembly",
    log: logging.Logger | logging.LoggerAdapter[logging.Logger] | None = None,
    catch_up: Callable[[], str] | None = None,
    abort: threading.Event | None = None,
) -> dict[str, Any]:
    """Fork ``session``, run ``worker_fn`` over ``payloads``, merge the forks back.

    The shared coordinator scaffolding for cooperative writes: each payload is
    shipped to ``worker_fn`` with three keys added (a pickled copy per spawned
    worker; caller dicts are not mutated) — ``"fork"``, the forked session to
    write into; ``"worker_index"``, the payload's position (also its stats and
    merge position); and ``"progress_interval_s"``, so a worker body that
    self-reports does so against the same clock as the coordinator. The worker
    writes into its fork and returns ``(fork, stats)`` — the fork for the
    coordinator to merge, and a JSON-serialisable dict of whatever the worker
    measured about its own run (``{}`` when it measured nothing). Payloads run on
    a spawned process pool, so ``worker_fn`` must be a module-level function and
    every payload picklable.

    **A worker MUST call :func:`report_shard_progress` as it works**: the stall watchdog reads
    those counters, so one that never reports is killed as stalled. A contract rather than a flag,
    which would let the next caller opt silently into no hang protection.

    Every payload gets its own process, so the pool never queues and the whole
    write is as long as its slowest band. Hence progress on a TIMER rather than
    per completion: waiting on completions alone says nothing until the first band
    lands, which on a dense zone is the bulk of the write. ``progress_interval_s``
    is the reporting period, and ``unit``, ``label`` and ``log`` are the coordinator
    lines' payload noun, subject, opening word and destination (see :func:`_await_forks`).

    Returns the write's telemetry rather than nothing, because this is the only
    scope that sees all three of the fork, the workers, and the merge:

    * ``workers`` — the per-worker stats dicts, in payload order (a stats entry's
      index IS its payload's index, matching how forks are merged).
    * ``wall_s`` — fork creation through merge completion.
    * ``merge_s`` — the merge alone.
    * ``catch_ups`` — tally of :func:`catch_up_to_branch` outcomes, when ``catch_up`` was
      given. Reported because the fix it implements is invisible in a healthy run: a commit
      that does not stall looks the same whether the session was kept current or simply got
      lucky. The tally is the only evidence that it ran.

    ``fork_stall_timeout_s`` bounds the fork phase — see :func:`_fork_stall_watchdog`.

    ``catch_up`` is called on a timer for the whole fork phase and NOT again afterwards. The
    periodic calls are the entire point: they keep each catch-up short, where a single deep one
    would walk the same distance, through the same call, that the commit would have. No final
    synchronous call, deliberately — it would sit outside the timer with nothing bounding it, and
    a hang there is silent where a hung COMMIT at least raises the stall alarm. See
    :func:`~tessera_embeddings.storage.session_catch_up.catch_up_to_branch` for why an assembly
    needs this and when it deliberately refuses.

    ``abort``, when given, is the caller's: setting it ends the fork phase early, as a failed catch-up
    does. Provenance passes the event its caller stops it with.
    """
    t0 = time.monotonic()
    fork = session.fork()
    # Copies, not mutation: callers keep their payload dicts fork-free.
    payloads = [
        {**payload, "fork": fork, "worker_index": i, "progress_interval_s": progress_interval_s}
        for i, payload in enumerate(payloads)
    ]
    catch_ups: Counter[str] = Counter()
    tally_lock = threading.Lock()

    def _tick() -> None:
        if catch_up is None:
            return
        outcome = catch_up()
        with tally_lock:  # the timer thread and this one both reach it
            catch_ups[outcome] += 1

    # ONE timer around the whole fork phase, so BOTH paths get the periodic catch-up.
    abort = abort if abort is not None else threading.Event()
    with ticking(CATCH_UP_INTERVAL_S, _tick if catch_up is not None else None, abort=abort):
        # ONE payload goes through the pool like any other: `compute_n_workers` returns 1 for a
        # small cell, so the old in-process shortcut left every shard of that cell unwatched.
        ctx = multiprocessing.get_context("spawn")
        # `initializer` runs once per spawned child before any payload. A spawned process
        # inherits no logging config, so without it the root WARNING default discards every
        # INFO record a worker produces. Set HERE rather than in each worker body so a
        # worker added later cannot omit it.
        slots = ctx.Array("l", 2 * len(payloads), lock=False)
        ex = ProcessPoolExecutor(
            max_workers=len(payloads),
            mp_context=ctx,
            initializer=_init_fork_worker,
            initargs=(slots,),
        )
        stalled = threading.Event()
        try:
            with _fork_stall_watchdog(slots, len(payloads), stalled, ex, timeout_s=fork_stall_timeout_s, log=log):
                futures = [ex.submit(worker_fn, payload) for payload in payloads]
                results = _await_forks(
                    futures,
                    progress_interval_s,
                    unit=unit,
                    label=label,
                    what=what,
                    log=log,
                    slots=slots,
                    abort=abort,
                    stalled=stalled,
                )
        finally:
            # A `finally` rather than an enumeration of exits, so a path added later cannot leak
            # the pool. See `_terminate_pool` for why the clean path terminates too.
            _terminate_pool(ex)

    # NO FINAL CATCH-UP HERE: it would sit outside `ticking` with nothing bounding it. The
    # residual is at most one CATCH_UP_INTERVAL_S of commits, which the commit's own rebase
    # closes. See `context_docs/storage/writing-to-the-global-store.md`.
    t_merge = time.monotonic()
    session.merge(*(fork_result for fork_result, _ in results))
    done = time.monotonic()
    telemetry: dict[str, Any] = {
        "workers": [stats for _, stats in results],
        "wall_s": round(done - t0, 3),
        "merge_s": round(done - t_merge, 3),
    }
    if catch_up is not None:
        telemetry["catch_ups"] = dict(catch_ups)
    return telemetry


#: The snapshot-metadata key on every shard commit a run makes: ``{"run_id", "zone", "year"}``, plus
#: ``"half"`` for a column half (ADR 038); ``zone`` is always the group. Read
#: back by :func:`~tessera_embeddings.storage.published_store.shard_writes`.
SHARD_WRITE = "shard_write"


def _group_node(store: Any, group: str) -> zarr.Group:  # noqa: ANN401 — icechunk store handle
    """Open a repo's zarr root and return the named group node (typed as Group)."""
    return cast(zarr.Group, zarr.open_group(store, mode="a")[group])


def read_years_complete(node: zarr.Group) -> list[int]:
    """A group's ``years_complete`` attr as a sorted list of ints (the one parser)."""
    raw = node.attrs.get("years_complete", [])
    return sorted(int(y) for y in raw) if isinstance(raw, list) else []


#: A ``utm_zones`` column's two fill halves (ADR 038).
HALVES: tuple[Half, ...] = ("n", "s")
#: Group attr ``{"<year>": ["n", "s"]}``: which halves of a column have landed each year.
HALVES_COMPLETE = "halves_complete"


def read_halves_complete(node: zarr.Group, year: int) -> set[str]:
    """The halves of ``node``'s column that have landed ``year`` (empty for a hemisphere group)."""
    raw = node.attrs.get(HALVES_COMPLETE) or {}
    return set(raw.get(str(year), [])) if isinstance(raw, dict) else set()


def cell_complete(node: zarr.Group, year: int, half: Half | None) -> bool:
    """Whether a fill zone has landed ``year``: its group's ``years_complete``, or the half's own mark."""
    return year in read_years_complete(node) or (half is not None and half in read_halves_complete(node, year))


def year_runs(runs: object, year: int) -> list[dict]:
    """The run records of ``year`` in a ``runs`` attr: the year's one record, or one per column half."""
    entry = runs.get(str(year)) if isinstance(runs, dict) else None
    if not isinstance(entry, dict):
        return []
    if "run_id" in entry:
        return [entry]
    return [entry[h] for h in HALVES if isinstance(entry.get(h), dict)]


def radar_backfill_refusal(node: zarr.Group, year: int, half: Half | None) -> str | None:
    """Why ``year``'s run record (``half``'s, for a column half) cannot take a backfilled ``radar_coverage``.

    ``None`` when it can: the cell is complete, and its record is neither empty nor already summarised, and
    no targeted update has changed the year.
    """
    runs = node.attrs.get("runs")
    entry = runs.get(str(year)) if isinstance(runs, dict) else None
    record = entry.get(half) if half is not None and isinstance(entry, dict) else entry
    if not cell_complete(node, year, half) or not isinstance(record, dict):
        return "is not complete or has no run record"
    # The store now holds an update's pixels, not the fill's, once an update changed this half.
    updates = cast("dict[str, list[dict]]", node.attrs.get("updates") or {})
    updated = any(r.get("half") == half for r in updates.get(str(year), []))
    return (
        "is marked empty"
        if record.get("empty")
        else "has a targeted update"
        if updated
        else ("already has radar_coverage" if "radar_coverage" in record else None)
    )


def run_provenance(
    existing: object,
    year: int,
    run_id: str,
    *,
    empty: bool = False,
    empty_reason: Mapping[str, str] | None = None,
    radar_coverage: dict | None = None,
    optical_skips: dict | None = None,
    input_coverage: dict | None = None,
    code: dict | None = None,
    commit: Mapping[str, str] | None = None,
    half: Half | None = None,
) -> dict:
    """Merge a per-year run record into a group's ``runs`` attr (the schema's one owner).

    A column's two halves each write the year (ADR 038), so for a ``half`` the year holds one
    record per half, ``runs[year] = {"n": record, "s": record}``, each with its own history;
    :func:`year_runs` reads either shape.

    ``commit`` is the run's shard commit, ``{"snapshot", "committed_at"}``, recorded as null for
    a year marked without writing shards; a record with no ``commit`` key predates the field. The
    commit itself is tagged with the run (``SHARD_WRITE``), and that tag, not this record, is the
    store's authority on who wrote a year: this record lands in a second commit, which a dying
    process can miss. **A refill keeps the runs before it** in ``previous``, as ``run_id``,
    ``assembled_at``, ``commit`` and ``empty`` alone, which is all that is known of a run from
    before tags, plus ``provenance_version`` when the run carried the provenance record: a tile the
    refill leaves untouched is still that run's, and its ``source_runs`` needs the marker.

    ``input_coverage`` answers the question the calendar-year guarantee below does NOT: not
    what window was *requested*, but **how much of it the input actually held** — per source
    store, the months present of those required and the first/last in-window date, plus
    whether the every-month rule was relaxed
    (:func:`~tessera_embeddings.inference.data_loading.check_time_window_coverage` owns the
    shape). A cell can be filled from a partial input through that relaxation and still be
    marked complete, and the source mosaics are deleted once it lands — so without this field
    "was this year built on a full year of imagery?" is answerable only until cleanup runs.
    Recorded for every fill rather than only relaxed ones, because a field that appears only
    on suspect cells cannot be used to find them.

    ``code`` is which build produced the cell
    (:func:`~tessera_embeddings.config.environment.code_identity`), resolved here when the
    caller does not pass one. **Recorded, never compared** — a mid-campaign change is a normal
    event, and a value that differs between cells is a diagnostic aid rather than a condition.

    Both fill paths use this — the shard write (:func:`write_year_shards`) and
    the no-data marking (``campaign.mark_zone_year_empty``) — so the provenance
    record shape can only change in one place. The record carries no REQUESTED window: the
    store GUARANTEES calendar-year slots (the zone-fill gate rejects any window
    that is not exactly Jan-Dec of the slot's year), and each slot's true interval
    is stated by the seeded ``time_bnds`` CF-bounds variable.

    ``radar_coverage`` records how much of the year's embedded area had no radar, or
    little of it. It belongs PER YEAR rather than per zone because radar coverage is a
    property of what was acquired, not of the terrain: one year of a zone can be
    radar-free where another is not, so a zone-level figure would be wrong for at least
    one of them. Exact per-pixel counts already live in the store's
    ``s1_asc_obs_count``/``s1_desc_obs_count`` arrays; this is the summary that makes the
    question answerable without reading a zone-sized grid.

    ``optical_skips`` records the live tiles the fill resolved to a SKIP — no pixel
    survived the validity filter, so nothing was staged and the tile published as fill.
    Fill is also what ocean reads as, so without this field a consumer of a completed
    year cannot tell "no valid optical data" from "not land". Per year for the same
    reason ``radar_coverage`` is: a skip is a property of what the year's acquisitions
    yielded, not of the terrain
    (:func:`~tessera_embeddings.inference.assembly.summarise_optical_skips` owns the
    dict's shape). A summary of ZERO skips is recorded rather than omitted — it
    affirms that every live tile staged data, a distinct fact from a caller that never
    resolved the live set, which passes ``None`` and is recorded as nothing. A year
    marked ``empty`` carries no ``optical_skips`` (normalised here, the schema owner):
    the flag already states the whole live footprint is fill, and the label list would
    restate the land mask at zone size.

    ``empty_reason`` says why a year with live land was marked ``empty``, e.g.
    ``{"reason": "no_optical_imagery", "provider": ..., "collection": ...}`` when the optical
    catalogue held nothing over that land; recorded only on an ``empty`` year. A year marked
    empty without one is one with no land under the mask.
    """
    record: dict = {"run_id": run_id, "assembled_at": datetime.now(UTC).isoformat(), "commit": _or_none(commit)}
    if empty:
        record["empty"] = True
        if empty_reason:
            record["empty_reason"] = dict(empty_reason)
    if radar_coverage:
        record["radar_coverage"] = dict(radar_coverage)
    if optical_skips and not empty:
        record["optical_skips"] = dict(optical_skips)
    if input_coverage:
        record["input_coverage"] = dict(input_coverage)
    # Resolved HERE rather than threaded from the flow: it is an ambient fact about the process,
    # not a decision any caller makes, and threading it would put an argument on five signatures
    # that have no opinion about it. Callers may pass one to pin it.
    resolved_code = code if code is not None else code_identity()
    if resolved_code:
        record["code"] = dict(resolved_code)
    runs = dict(existing) if isinstance(existing, dict) else {}
    slots = runs if half is None else dict(runs.get(str(year)) or {})
    key = str(year) if half is None else half
    prior = slots.get(key)
    if isinstance(prior, dict):
        # A re-run under the same id replaces its own entry; any other run joins the history.
        kept = {k: prior[k] for k in _HISTORY if k in prior}
        if version := (prior.get("input_coverage") or {}).get("provenance_version"):
            kept["provenance_version"] = version
        replaced = [] if prior.get("run_id") == run_id else [kept]
        previous = [p for p in [*prior.get("previous", []), *replaced] if p.get("run_id") != run_id]
        if previous:
            record["previous"] = previous
    return {**runs, str(year): record if half is None else {**slots, half: record}}


#: What ``previous`` keeps of a replaced run: enough to know it wrote the year, when, in which commit,
#: and whether, and why, it left the year empty.
_HISTORY = ("run_id", "assembled_at", "commit", "empty", "empty_reason")


def _or_none(value: Mapping[str, Any] | None) -> dict | None:
    """``value`` as a plain dict, or ``None``."""
    return dict(value) if value else None


def commit_year_attrs(
    repo: icechunk.Repository,
    zone: str,
    year_label: int,
    *,
    run_id: str | None = None,
    empty: bool = False,
    empty_reason: Mapping[str, str] | None = None,
    radar_coverage: dict | None = None,
    optical_skips: dict | None = None,
    input_coverage: dict | None = None,
    commit: Mapping[str, str] | None = None,
    tries: int = 8,
    skip_if_marked: bool = False,
    backfill_radar_coverage: dict | None = None,
) -> str:
    """Advance one fill zone's year in ``years_complete``/``runs``, in its own small commit, retrying.

    The single writer of those attrs, and the reason concurrent fills of the SAME
    zone group are safe.

    **A column half (ADR 038)** marks itself in ``halves_complete[year]`` and writes its own
    ``runs[year][half]``; the year enters ``years_complete`` only with the second half, so every
    reader of ``years_complete`` still means "the whole group has this year". Both halves'
    marks go through the same loop, and each again inserts only its own key.

    **Why a separate commit.** Chunk data for different years of one zone is strictly
    disjoint — every chunk and shard is 1 in the time dimension — so those writes always
    rebase cleanly. The only thing that ever collided was these two attrs, because
    icechunk's :class:`~icechunk.ConflictDetector` treats attributes as an opaque value
    and cannot merge them. Bundling them into the shard commit meant a collision threw
    away the whole assembly; here it throws away a sub-second commit.

    **Why re-reading and retrying is CORRECT rather than hopeful.** Both attrs are keyed
    by year and each writer only ever inserts its OWN key — ``years_complete`` is a set
    union, ``runs`` a per-year dict insert — so there is no semantic conflict to resolve:
    a loser that re-reads the winner's value and re-applies its own key produces exactly
    the state both writers intended, in either order. That makes this a plain
    optimistic-concurrency loop rather than a lossy merge. Each attempt opens a FRESH
    session, so it cannot re-apply onto a stale read. Two runs of the SAME year both survive
    too: the loser's re-applied record keeps the winner in ``previous``, and each carries its
    shard ``commit``, so the order their pixels landed in is recorded whichever marks last.

    **The two callers want different idempotency, and the difference is deliberate.**
    ``skip_if_marked=True`` returns the branch tip untouched when the year is already in
    ``years_complete``, EVEN IF a different ``run_id`` was passed — that is what
    ``mark_zone_year_empty`` needs, because a re-mark of an empty cell must not mint a new
    snapshot: :func:`~tessera_embeddings.storage.campaign.tag_zone_year` refuses to move a
    tag, so a new snapshot would leave the existing zone-year tag pointing at an ancestor
    and the original provenance is the one worth keeping. The default (``False``) records
    the new run, which is what a genuine refill through :func:`write_year_shards` means:
    shards were rewritten, so the provenance should say by which run.

    **``backfill_radar_coverage``** adds that summary to the year's existing record and changes
    nothing else, raising ``ValueError`` when :func:`radar_backfill_refusal` names a reason; it is
    here so the backfill (``scripts/maintenance/backfill_radar_coverage.py``) shares this retry loop.
    """
    group, half = group_and_half(zone)
    for attempt in range(1, tries + 1):
        session = repo.writable_session("main")
        node = _group_node(session.store, group)
        if backfill_radar_coverage is not None:
            if reason := radar_backfill_refusal(node, year_label, half):
                raise ValueError(f"{zone} {year_label} {reason}; refusing to backfill radar_coverage")
            runs = dict(cast("dict", node.attrs["runs"]))
            entry = runs[str(year_label)]
            record = {**(entry if half is None else entry[half]), "radar_coverage": dict(backfill_radar_coverage)}
            node.attrs["runs"] = {**runs, str(year_label): record if half is None else {**entry, half: record}}
            message = f"backfill {zone} year {year_label} radar_coverage"
        else:
            done = read_years_complete(node)
            if cell_complete(node, year_label, half) and (run_id is None or skip_if_marked):
                return repo.lookup_branch("main")
            landed = read_halves_complete(node, year_label) | {half} if half is not None else set(HALVES)
            if half is not None and year_label not in done:
                marks = node.attrs.get(HALVES_COMPLETE)
                marks = dict(marks) if isinstance(marks, dict) else {}
                node.attrs[HALVES_COMPLETE] = {**marks, str(year_label): sorted(landed)}
            if year_label not in done and landed >= set(HALVES):
                node.attrs["years_complete"] = sorted([*done, year_label])
            if run_id is not None:
                node.attrs["runs"] = run_provenance(
                    node.attrs.get("runs"),
                    year_label,
                    run_id,
                    empty=empty,
                    empty_reason=empty_reason,
                    radar_coverage=radar_coverage,
                    optical_skips=optical_skips,
                    input_coverage=input_coverage,
                    commit=commit,
                    half=half,
                )
            message = f"mark {zone} year {year_label} complete"
        try:
            return commit_with_rebase(session, message)
        except icechunk.RebaseFailedError:
            if attempt == tries:
                raise
            # Another year of THIS group committed between our read and our commit. Re-read
            # and re-apply; the loop is bounded so a genuine defect still surfaces.
            continue
    raise AssertionError("unreachable")  # pragma: no cover


def claim_root_stack(
    repo: icechunk.Repository,
    stack: Mapping[str, str | None],
    *,
    where: str,
    tries: int = 8,
) -> None:
    """Check a write's stack against the store root's, stamping it on the store's first write.

    Its own small commit, before any shard is written, so a write on another stack is refused
    before it touches data, and two first fills of different zones cannot collide in their shard
    commits. Write-once: a stamped stack is never replaced. Retried
    like :func:`commit_year_attrs`: a loser re-reads the winner's stamp, then matches it or is
    refused by it.
    """
    for attempt in range(1, tries + 1):
        session = repo.writable_session("main")
        root = zarr.open_group(session.store, mode="a")
        assert_stack_matches(root.attrs, stack, where=where)
        if STACK_ATTR in root.attrs:
            return
        root.attrs[STACK_ATTR] = library_stack(stack)
        try:
            commit_with_rebase(
                session, f"record the store's inference stack: {stack.get('model_version')}, torch {stack.get('torch')}"
            )
            return
        except icechunk.RebaseFailedError:
            if attempt == tries:
                raise
    raise AssertionError("unreachable")  # pragma: no cover


def _year_label(node: zarr.Group, year_index: int) -> int:
    """Read the calendar year at ``year_index`` from a zone group's time coordinate.

    Decodes via :func:`read_time_values` so a foreign store with non-TIME_ENCODING
    units errors loudly instead of yielding an epoch-adjacent bogus year.
    """
    return year_of(read_time_values(level0(node))[year_index])


def partition_round_robin(items: list, n: int) -> list[list]:
    """Round-robin partition ``items`` into up to ``n`` non-empty lists."""
    parts = [items[i::n] for i in range(n)]
    return [p for p in parts if p]


def _write_shards_worker(payload: dict[str, Any]) -> Any:  # noqa: ANN401 - returns (ForkSession, stats)
    """Write assigned shards into a forked session; return ``(fork, stats)`` for merge.

    Each shard is timed into two phases. ``read`` is ``source.load`` — in
    production an object-store fetch of a staged tile, though a source may
    instead build its blocks (a cleared position's fill block, a synthetic test
    source), in which case the "read" is that construction. ``write`` is the
    raw-zarr region assignment, inside which the codec pipeline encodes the shard
    AND the store uploads it — fused in one call this worker cannot see into, so
    the phase's CPU/wall split (:class:`PhaseTimer`) is the only honest
    decomposition: CPU seconds bound the encode cost, the remainder is time
    blocked on the store. ``bytes`` is the uncompressed block bytes handed to
    zarr — the logical write volume, not what landed on the wire.

    Progress within the assignment is this worker's own to report: the
    coordinator sees only whole payloads complete, so without these lines a
    partition is silent for its entire life. Reported on a TIMER (the payload's
    ``progress_interval_s``) rather than every N shards, because shard cost
    varies and a count-based cadence would speed up and slow down with the very
    thing an operator is trying to observe. Workers are separate spawned
    processes with no shared counter, so each line carries the worker's own
    index and done/total for a reader to aggregate. These lines reach the
    process's log stream only, never the Prefect API — a spawned worker has no
    run logger to route through; :func:`run_forked` configures logging in each
    child, without which none of them would exist.
    """
    fork = payload["fork"]
    group = payload["group"]
    year = int(payload["year_index"])
    shard_px = int(payload["shard_px"])
    source: ShardSource = payload["source"]
    worker_index = payload.get("worker_index", 0)
    progress_interval_s = float(payload.get("progress_interval_s", PROGRESS_INTERVAL_S))
    total = len(payload["shards"])

    node = level0(_group_node(fork.store, group))
    arrays: dict[str, zarr.Array] = {}
    timer = PhaseTimer()
    tiles = writes = nbytes = 0
    last_report = time.monotonic()
    # Publish the DENOMINATOR before the first shard. The coordinator sums totals across workers,
    # so until every worker has reported once its percentage is measured against a short total —
    # and a worker that finishes inside one reporting interval would never report at all.
    report_shard_progress(worker_index, 0, total)
    for sy, sx in payload["shards"]:
        if time.monotonic() - last_report >= progress_interval_s:
            _log.info("Assembly worker %d progress: %d/%d shards written (%s)", worker_index, tiles, total, group)
            report_shard_progress(worker_index, tiles, total)
            last_report = time.monotonic()
        with timer.phase("read"):
            blocks = source.load((sy, sx))
            owned = source.pixels((sy, sx))
        tiles += 1
        for var, block in blocks.items():
            arr = arrays.get(var)
            if arr is None:
                arr = arrays[var] = cast(zarr.Array, node[var])
            y0, x0 = sy * shard_px, sx * shard_px
            # The block is in the array's own axis order (ShardSource's contract). Band and month
            # axes are written whole, so one assignment covers the 3-D and 4-D arrays in either
            # band order.
            roles = axis_roles(dims_of(arr))
            h, w = block.shape[roles.index("Y")], block.shape[roles.index("X")]
            region = window(dims_of(arr), year, slice(y0, y0 + h), slice(x0, x0 + w))
            if owned is not None:
                # One variable at a time, so the extra memory is one shard of the widest array.
                # The (h, w) pixel mask is broadcast over every other axis by role.
                with timer.phase("pixel_merge"):
                    mask = owned.reshape(
                        [n if role in ("Y", "X") else 1 for role, n in zip(roles, block.shape, strict=True)]
                    )
                    merged = np.asarray(arr[region])
                    np.copyto(merged, block, where=mask)
                    block = merged
            with timer.phase("write"):
                arr[region] = block
            writes += 1
            nbytes += block.nbytes
    # And the final count, which no timed checkpoint reaches: the loop exits without one, so a
    # finished worker's slot would sit at its last checkpoint and understate the total for as long
    # as any slower worker kept the coordinator reporting.
    report_shard_progress(worker_index, tiles, total)
    return fork, {"tiles": tiles, "writes": writes, "bytes": nbytes, **timer.stats()}


def write_year_shards(
    repo: icechunk.Repository,
    zone: str,
    year_index: int,
    source: ShardSource,
    *,
    n_workers: int = 1,
    shard_px: int = SHARD_PX,
    commit_msg: str | None = None,
    run_id: str | None = None,
    radar_coverage: dict | None = None,
    optical_skips: dict | None = None,
    input_coverage: dict | None = None,
    empty: bool = False,
    telemetry: dict[str, Any] | None = None,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger] | None = None,
    fault: ArmedFault | None = None,
    commit_attrs: Callable[[icechunk.Repository, str, int, Mapping[str, str]], str] | None = None,
) -> str:
    """Fill one (zone, year) with whole shards from ``source``, then mark it complete in a second commit.

    Forks the session, writes the source's live shards across ``n_workers`` spawned processes
    (always through :func:`run_forked`'s pool, even for one), merges, commits the shards via
    :func:`commit_with_rebase`, then advances ``years_complete`` in a second commit.
    When ``run_id`` is given, per-year run provenance (:func:`run_provenance`)
    is merged into the group's ``runs`` attr in that attr commit, which
    :func:`commit_year_attrs` re-reads and retries in a fresh session, so a commit landing
    between a caller's earlier probe and this write cannot be silently clobbered.

    **Concurrency contract:** concurrent fills of different groups rebase cleanly, and so do
    concurrent fills of the SAME group in different years. Chunk data never collides —
    every chunk and shard is 1 in the time dimension, so different years of one zone write
    strictly disjoint objects — and the two group attrs that DO collide commit separately
    and retry via :func:`commit_year_attrs`, which is correct because each writer only
    inserts its own year's key.

    So this issues TWO commits: the shards, then the year's attrs. A consequence worth
    knowing: if the shard commit lands and the attr commit then exhausts its retries, the
    year holds data but is not marked complete. The work list reads the marks, so that cell
    simply looks pending and a retry re-writes the same shards (a whole-shard overwrite) and
    re-marks.

    ``empty`` records the year as holding no data, for the case where every live tile
    resolved to a skip. Such a year still writes shards — fill over the whole live
    footprint, so a previous attempt's data cannot survive under this run's completion
    mark — so it comes through here rather than through ``mark_zone_year_empty``, which
    writes the attrs alone.

    ``radar_coverage`` and ``optical_skips`` are the year's per-run coverage summaries,
    recorded on the provenance entry (see :func:`run_provenance` for what each means
    and the ``empty``-year normalisation).

    ``telemetry`` is an out-parameter: pass a dict to receive the fill's timing
    facts — the per-worker stats and ``wall_s``/``merge_s`` from
    :func:`run_forked`, its ``catch_ups`` tally, plus ``commit_s`` and
    ``attrs_commit_s`` (each measured around its commit) — and ``commit``, the shard
    commit's ``snapshot`` and ``committed_at``, which the registry run file is stamped with.
    An out-parameter rather than a changed return, so the snapshot id the callers and
    tags key on stays a plain string; the caller that wants a summary record owns emitting it.

    ``log`` is where the coordinator's progress lines go while the fill's forks
    are outstanding — the longest phase of a fill. A caller inside a flow passes
    its run logger so that phase is visible to the orchestrator; ``None`` keeps
    the lines on this module's logger, which reaches only the process's own log
    stream. Workers additionally self-report within their partitions
    (:func:`_write_shards_worker`), to their own process streams.

    ``fault`` is the supervised-drill hook for the gap between the two commits, a no-op
    unless the run was armed for exactly that fault and exactly this cell
    (:mod:`tessera_embeddings.config.fault_injection`). It exists because the gap is the
    one state above that no operator can produce deliberately — bounded by two commits of
    one function, there is nothing outside the process to aim a kill at, and a state
    documented as benign but never observed is an assumption.

    ``zone`` is the fill zone: a group, or a column half (ADR 038), whose ``source`` holds only its
    own shards of the shared group and whose attrs commit marks only that half.

    ``commit_attrs(repo, zone, year, commit)`` replaces the second commit, given the shard commit
    as ``commit_year_attrs`` is. A targeted update passes its own record writer here, so writing
    shards into a year that is already complete records the update and leaves ``years_complete``
    and ``runs`` exactly as the original fill left them.

    Returns the ATTR commit's snapshot id — a tag must point at a state where the
    year is both written and marked.
    """
    group, half = group_and_half(zone)
    session = repo.writable_session("main")
    shards = list(source.live_shards())
    if not shards:
        raise ValueError(f"source has no live shards for {group} year_index={year_index}")

    payloads: list[dict[str, Any]] = [
        {"group": group, "year_index": year_index, "shards": part, "source": source, "shard_px": shard_px}
        for part in partition_round_robin(shards, max(1, n_workers))
    ]
    # `unit` below says "tile partitions" because that is what these payloads are; "band writes"
    # would describe the OTHER caller of `run_forked`.
    fill = run_forked(
        session,
        _write_shards_worker,
        payloads,
        unit="tile partitions",
        label=group,
        log=log,
        # Keep the session current WHILE the workers write. Without this the commit below has
        # to walk every snapshot published during the write, and that walk is where seven of
        # nine assemblies stopped dead on 2026-08-29. See `catch_up_to_branch`.
        # Narrowed to this write's shards, so the other half of a column filling the same group
        # (ADR 038) does not block it; see `_diff_touches`.
        catch_up=lambda: catch_up_best_effort(
            repo, session, group, shards={(year_index, sy, sx) for sy, sx in shards}, log=log
        ),
    )

    year_label = _year_label(_group_node(session.store, group), year_index)
    t_commit = time.monotonic()
    # Tagged with the run on the commit itself, so the store's history names every run that wrote
    # this year even when the process dies before the attrs commit below records it.
    shard_snapshot = commit_with_rebase(
        session,
        commit_msg or f"fill {group} year {year_label}",
        metadata={SHARD_WRITE: {"run_id": run_id, "zone": group, "year": year_label} | ({"half": half} if half else {})}
        if run_id
        else None,
    )
    # The store's own clock for this write. Icechunk refuses a snapshot older than its parent, so
    # along `main` these stamps are commit order, which is the order a tile's pixels were written
    # in, whatever order the attrs commits below land in.
    commit = {
        "snapshot": shard_snapshot,
        "committed_at": repo.lookup_snapshot(shard_snapshot).written_at.isoformat(),
    }
    if fault is not None:
        # The drill's death lands HERE, between the two commits, and nowhere else can
        # produce this state on purpose. Inert for any other fault or any other cell.
        fault.die_between_commits(zone, year_label, log=log or _log)
    t_attrs = time.monotonic()
    # The per-year attrs go in their OWN commit (see `commit_year_attrs`), so a same-zone
    # collision costs a sub-second retry instead of this whole assembly. Return that
    # snapshot rather than the shard one: a tag must point at a state where the year is
    # both written AND marked.
    snapshot = (
        commit_attrs(repo, zone, year_label, commit)
        if commit_attrs is not None
        else commit_year_attrs(
            repo,
            zone,
            year_label,
            run_id=run_id,
            radar_coverage=radar_coverage,
            optical_skips=optical_skips,
            input_coverage=input_coverage,
            empty=empty,
            commit=commit,
        )
    )
    if telemetry is not None:
        telemetry.update(
            commit=commit,
            workers=fill["workers"],
            fill_wall_s=fill["wall_s"],
            merge_s=fill["merge_s"],
            # Carried so ASSEMBLY_SUMMARY records whether the session was kept current, and
            # how often the guard refused. A healthy commit looks identical either way, so
            # without this the fix is unobservable in production.
            catch_ups=fill.get("catch_ups", {}),
            commit_s=round(t_attrs - t_commit, 3),
            attrs_commit_s=round(time.monotonic() - t_attrs, 3),
        )
    return snapshot

"""A long-lived pool of worker processes for one ingest leg's blocks.

One process reads one block at a time, from source read to stored object, so the pool is both the
leg's parallelism and its memory bound. What a plain ``ProcessPoolExecutor`` lacks for that, and this
adds:

* **Settings for many processes on one box.** GDAL, zarr, icechunk and glibc each size a cache or a
  thread pool for a process that owns the machine (:data:`WORKER_ENV`).
* **Failures that keep their reason.** Pickling an exception drops its ``__cause__``, which is where
  a read failure says why, so a failed block sends its whole chain, with the object it gave up on and
  the refusals GDAL only logged (:mod:`~tessera_embeddings.ingest.loader_failures`).
* **An end to every wait.** A pool that finishes nothing for ``stall_timeout_s`` is killed, as is one
  that lost a process. It is rebuilt once, for the caller's retry; the second loss is final. A worker
  whose starting process was killed exits by itself.
* **Memory that stays bounded.** Workers keep the memory they free, and over hundreds of dates what they
  hold creeps up. Past ``restart_above_gib`` a process, new workers replace them, between two runs.
* **Credentials that stay current.** Hundreds of processes asking a token service at once are refused,
  so the starting process keeps the credential and each block takes the current one along
  (:meth:`BlockPool.lending`).

A line every half minute says how busy the pool is and what it holds (:meth:`BlockPool._health`).

Workers are **spawned**, never forked: forking after icechunk and zarr have started their threads
deadlocks the children.
"""

from __future__ import annotations

import itertools
import logging
import multiprocessing
import os
import pickle
import threading
import time
import traceback
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import psutil
import zarr

from tessera_embeddings.config.environment import configure_gdal_environment
from tessera_embeddings.config.fault_injection import hard_exit_after_flush
from tessera_embeddings.errors import PoolClosedError
from tessera_embeddings.ingest.loader_failures import (
    absorb_evidence,
    drain_local,
    install_capture,
    keep_causes_picklable,
    read_local_refusals,
)
from tessera_embeddings.utils import terminate_pool

logger = logging.getLogger(__name__)

#: The environment every worker starts in. Set before the process exists, because glibc, GDAL and
#: the storage library's runtime read theirs once, at or soon after start.
WORKER_ENV = {
    # MB. A block's sources are read once each, so the cache has little to hit, and the 1024 MB a
    # single large worker uses would come to 240 GB across 240 processes.
    "GDAL_CACHEMAX": "64",
    # One process is one core's work. "ALL_CPUS" would give each of them a thread per core of the box.
    "GDAL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    # Icechunk's runtime, which otherwise starts a thread per core. Two, so one blocked thread
    # cannot stop the other's I/O. Icechunk's `max_concurrent_requests` is NOT lowered to match: at 1
    # it deadlocks.
    "TOKIO_WORKER_THREADS": "2",
    # A dropped DNS query is asked again after 1 s, up to ten times. The VPC resolver drops queries past
    # 1024 packets/s from one machine, which a box's workers reach when they all start reading, and
    # glibc's default gives up after two 5 s waits.
    "RES_OPTIONS": "timeout:1 attempts:10",
    # Keep freed image buffers for the next block. By default glibc maps each one afresh and unmaps it on
    # free, and faulting in and zeroing those pages was a quarter of a dense block's CPU. A process then
    # holds its peak, about 0.9 GB, so the process count is what bounds the box's memory. One arena,
    # because only the main heap can hold a buffer this size without a mapping of its own.
    "MALLOC_MMAP_MAX_": "0",
    "MALLOC_TRIM_THRESHOLD_": str(4 << 30),
    "MALLOC_ARENA_MAX": "1",
}

#: No block finished for this long, with some in flight, and the pool is wedged. The same one-sided
#: choice as the assembly's :data:`~tessera_embeddings.storage.shard_writer.FORK_STALL_TIMEOUT_S`:
#: far past the slowest block, whose every read may be retried, because erring long costs little.
STALL_TIMEOUT_S = 1800.0

#: GiB held per worker, on average, past which the pool restarts them. With a zone-year's 288 optical
#: workers at it, and its radar workers where they level off, the three legs hold about 300 GiB: under 90%
#: of their 340 GiB container, which leaves room for the few workers that briefly need several times that.
RESTART_ABOVE_GIB = 0.78

#: How long the slowest worker may take to start and import the package.
_START_TIMEOUT_S = 300.0

#: How often a wait checks for a stall.
_POLL_S = 5.0

#: Seconds between the pool's health lines.
_HEALTH_INTERVAL_S = 30.0


class PoolLostError(RuntimeError):
    """The pool died or stalled, so every block in flight is lost and the write must be retried."""


@dataclass(frozen=True)
class _Loan:
    """What every block takes along: see :meth:`BlockPool.lending`."""

    current: Callable[[], Any]
    adopt: Callable[[Any], None]


@dataclass(frozen=True)
class _Failed:
    """A block's failure in a form that survives pickling whole."""

    chain: list[tuple[bytes, bool]]
    """Each exception, outermost first, and whether the next one is its ``__cause__`` (else ``__context__``)."""
    trace: str
    hrefs: list[str]
    refusals: list[tuple[float, str]]


def _pickled(exc: BaseException) -> bytes:
    """``exc`` alone, or a stand-in naming its type and message if it cannot make the round trip."""
    try:
        blob = pickle.dumps(exc)
        pickle.loads(blob)
        return blob
    except Exception:
        return pickle.dumps(RuntimeError(f"{type(exc).__name__}: {exc}"))


def _capture_failure(exc: BaseException) -> _Failed:
    chain: list[tuple[bytes, bool]] = []
    seen: set[int] = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        chain.append((_pickled(link), link.__cause__ is not None))
        link = link.__cause__ or link.__context__
    trace = "".join(traceback.format_exception(exc))
    return _Failed(chain, trace, drain_local(), read_local_refusals())


def _rebuild(failed: _Failed) -> BaseException:
    """The exception the worker raised, with its chain, and its evidence put where this process looks."""
    absorb_evidence(failed.hrefs, failed.refusals)
    links = [pickle.loads(blob) for blob, _ in failed.chain]
    for (_, is_cause), outer, inner in zip(failed.chain, links, links[1:], strict=False):
        if is_cause:
            outer.__cause__ = inner
        else:
            outer.__context__ = inner
    return links[0]


def _start_worker(all_started: threading.Barrier) -> None:
    """Ready one worker: logging, one zarr thread, and the rescues a failed read depends on.

    Returns only once every worker has got here, which is what makes :meth:`BlockPool._start` start
    them all.
    """
    watch_parent()
    configure_gdal_environment()
    zarr.config.set({"threading.max_workers": 1})
    install_capture()
    keep_causes_picklable()
    all_started.wait(_START_TIMEOUT_S)


def watch_parent() -> None:
    """End this process when the one that started it dies. Does nothing in a process nothing started so.

    A cancelled flow is SIGKILLed, so nothing of its own runs. The processes it started would go on, or
    wait for work for ever, holding open the output pipe that keeps the container, and its bill, alive.
    """
    threading.Thread(target=_exit_with_parent, name="parent-watch", daemon=True).start()


def _exit_with_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        hard_exit_after_flush(1, log=logger, message="The process that started this one is gone; exiting")


def _call(fn: Callable[[Any], Any], payload: Any, lent: tuple[Callable[[Any], None], Any] | None) -> Any:  # noqa: ANN401
    try:
        if lent is not None:
            adopt, value = lent
            adopt(value)
        return fn(payload)
    except Exception as exc:
        return _capture_failure(exc)


def _pid() -> int:
    return os.getpid()


@contextmanager
def _environment(env: dict[str, str]) -> Generator[None]:
    """Set ``env`` for the processes started inside, and put this process's own values back after."""
    before = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@dataclass
class BlockPool:
    """``processes`` workers that run blocks until closed. Use as a context manager.

    ``processes`` is always given, never read from the machine: a container sees every core of the
    box it shares, not its own share of them.
    """

    processes: int
    stall_timeout_s: float = STALL_TIMEOUT_S
    restart_above_gib: float = RESTART_ABOVE_GIB
    env: dict[str, str] = field(default_factory=lambda: dict(WORKER_ENV))
    _executor: ProcessPoolExecutor | None = field(default=None, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _losses: int = field(default=0, init=False)
    _last_finish: float = field(default=0.0, init=False)
    _loan: _Loan | None = field(default=None, init=False)
    _in_flight: dict[int, set[Future]] = field(default_factory=dict, init=False)
    """What each run now has submitted and not collected. Keyed, so runs on two threads can come and go."""
    _finished_blocks: int = field(default=0, init=False)
    _closed: threading.Event = field(default_factory=threading.Event, init=False)
    _reporter: threading.Thread | None = field(default=None, init=False)

    def __enter__(self) -> BlockPool:
        """Start every worker."""
        self._executor = self._start()
        self._reporter = threading.Thread(target=self._report_health, name="block-pool-health", daemon=True)
        self._reporter.start()
        return self

    def __exit__(self, *exc: object) -> None:
        """Kill the workers; any block still running is abandoned."""
        self._closed.set()
        if self._reporter is not None:
            self._reporter.join()
        with self._lock:
            executor, self._executor = self._executor, None
        if executor is not None:
            terminate_pool(executor)

    @contextmanager
    def lending(self, current: Callable[[], Any], adopt: Callable[[Any], None]) -> Generator[None]:
        """Send ``current()`` with every block run inside, for the worker to ``adopt`` before it.

        For what a read needs and a long run outlives, such as a source's token. ``current`` is called
        in this process as each block is sent, from whichever thread sends it, so it must be cheap
        while nothing changed. ``adopt`` is a module-level function. The loan is the whole pool's, so
        enter this around every run that overlaps it, not once per thread. An error from ``adopt`` fails
        its block; one from ``current`` ends the run at once, abandoning the blocks in flight.
        """
        before, self._loan = self._loan, _Loan(current, adopt)
        try:
            yield
        finally:
            self._loan = before

    def _start(self) -> ProcessPoolExecutor:
        if self.processes < 1:
            raise ValueError(f"processes must be >= 1, got {self.processes}")
        ctx = multiprocessing.get_context("spawn")
        executor = ProcessPoolExecutor(
            self.processes, mp_context=ctx, initializer=_start_worker, initargs=(ctx.Barrier(self.processes),)
        )
        with _environment(self.env):
            # The executor starts a process per submit while none is idle. None can go idle before
            # the last has started, so every process starts here, inside this environment.
            for started in [executor.submit(_pid) for _ in range(self.processes)]:
                started.result()
        self._last_finish = time.monotonic()
        return executor

    def _report_health(self) -> None:
        """Log :meth:`_health` until the pool closes."""
        since, blocks, net = time.monotonic(), self._finished_blocks, psutil.net_io_counters()
        while not self._closed.wait(_HEALTH_INTERVAL_S):
            try:
                now, done, net_now = time.monotonic(), self._finished_blocks, psutil.net_io_counters()
                line = self._health(
                    now - since, done - blocks, net_now.bytes_recv - net.bytes_recv, net_now.bytes_sent - net.bytes_sent
                )
                logger.info(line)
                since, blocks, net = now, done, net_now
            except Exception:  # a report must never cost the run it reports on
                logger.warning("Could not report the block pool's health", exc_info=True)

    def _health(self, seconds: float, blocks: int, received: int, sent: int) -> str:
        """One line on the pool now and over the last ``seconds``. A stable format: log queries parse it.

        ``busy`` counts processes with a block and ``queued`` blocks waiting for one, so a pool short of
        work shows up as itself. ``mem`` is what this process and its workers hold, libraries they share
        left out. ``rx`` and ``tx`` are the whole network interface's, which legs may share.
        """
        # Not the finished ones still waiting for their caller: no process is working on those.
        submitted = sum(not block.done() for run in tuple(self._in_flight.values()) for block in tuple(run))
        held = _private_bytes(psutil.Process()) + _held_by_workers()
        return (
            f"Block pool: busy={min(submitted, self.processes)}/{self.processes} "
            f"queued={max(submitted - self.processes, 0)} blocks/s={blocks / seconds:.2f} "
            f"mem={held / 2**30:.1f}GiB rx={received / seconds / 1e9:.2f}GB/s tx={sent / seconds / 1e9:.2f}GB/s"
        )

    def _lose(self, executor: ProcessPoolExecutor, why: str) -> PoolLostError:
        """Kill ``executor``, rebuild it if this is the first loss, and return the error to raise.

        Two callers can be waiting on one pool, and both see it die; only the first replaces it.
        """
        with self._lock:
            if self._executor is executor:
                self._losses += 1
                self._executor = None
                terminate_pool(executor)
                if self._losses == 1:
                    logger.error("Block pool lost (%s); starting a new one", why)
                    self._executor = self._start()
                else:
                    logger.error("Block pool lost again (%s); not replacing it", why)
        return PoolLostError(f"the block pool was lost: {why}")

    def _restart_if_grown(self) -> None:
        """Replace the workers if they hold too much and no run is using them. Call with the lock held.

        Not a loss: nothing was in flight. When one batch is written and the next prepared, whichever run
        comes first finds the pool idle, so waiting for such a moment costs a batch at most.
        """
        if self._executor is None or self._in_flight:
            return
        held = _held_by_workers() / 2**30
        if held <= self.restart_above_gib * self.processes:
            return
        logger.info("Block pool: restarting its %d workers, which hold %.1f GiB", self.processes, held)
        executor, self._executor = self._executor, None
        terminate_pool(executor)
        self._executor = self._start()

    def run(
        self, fn: Callable[[Any], Any], payloads: Iterable[Any], *, max_in_flight: int | None = None
    ) -> Iterator[Any]:
        """Run ``fn`` on each payload in a worker, yielding results as they finish, in no order.

        ``fn`` must be a module-level function. Payloads are drawn as slots free up, at most
        ``max_in_flight`` ahead (twice the processes by default), so a lazy iterable is never held
        whole. On a failure no more are started, and those running are waited for, so that one
        failure reports every object that would not read; then the first is raised.

        Raises:
            PoolLostError: a worker died, or none finished a block for ``stall_timeout_s``. A retry
                gets a new pool.
            PoolClosedError: there is no pool, and there will not be one.
        """
        running: set[Future] = set()
        with self._lock:
            self._restart_if_grown()
            executor = self._executor
            if executor is None:
                raise PoolClosedError("the block pool is closed, or was lost twice")
            self._in_flight[id(running)] = running
        limit = max_in_flight or 2 * self.processes
        queue = iter(payloads)
        failure: BaseException | None = None
        try:
            while True:
                if failure is None:
                    self._submit(executor, running, limit, fn, queue)
                if not running:
                    break
                for result in self._finished(executor, running, cancelled_here=failure is not None):
                    if not isinstance(result, _Failed):
                        if failure is None:
                            yield result
                        continue
                    exc = _rebuild(result)
                    logger.warning("A block failed in its worker:\n%s", result.trace)
                    if failure is None:
                        failure = exc
                        _cancel(running)
        finally:
            _cancel(running)
            self._in_flight.pop(id(running), None)
        if failure is not None:
            raise failure

    def _submit(
        self,
        executor: ProcessPoolExecutor,
        running: set[Future],
        limit: int,
        fn: Callable[[Any], Any],
        queue: Iterator[Any],
    ) -> None:
        """Start payloads until ``limit`` are in flight or none are left."""
        if not running:
            self._last_finish = time.monotonic()  # idle until now, which is not a stall
        loan = self._loan
        for payload in itertools.islice(queue, limit - len(running)):
            lent = None if loan is None else (loan.adopt, loan.current())
            try:
                running.add(executor.submit(_call, fn, payload, lent))
            except RuntimeError as exc:  # broken, or shut down by another caller that lost it
                raise self._lose(executor, "it stopped accepting blocks") from exc

    def _finished(self, executor: ProcessPoolExecutor, running: set[Future], *, cancelled_here: bool) -> list[Any]:
        """Wait briefly, take the finished blocks out of ``running``, and return what they gave.

        A cancelled block is skipped only if this caller cancelled it. Otherwise another caller found
        the pool dead or stalled, and this one's blocks went with it.
        """
        done, _ = wait(running, timeout=_POLL_S, return_when=FIRST_COMPLETED)
        running -= done
        if done:
            self._last_finish = time.monotonic()
            self._finished_blocks += len(done)  # two runs may race here, which costs a health line a block
        elif time.monotonic() - self._last_finish > self.stall_timeout_s:
            raise self._lose(executor, f"no block finished for {self.stall_timeout_s:.0f}s")
        if not cancelled_here and any(future.cancelled() for future in done):
            raise self._lose(executor, "another caller found it dead or stalled")
        try:
            return [future.result() for future in done if not future.cancelled()]
        except BrokenProcessPool as exc:
            raise self._lose(executor, "a worker process died") from exc


def _held_by_workers() -> int:
    """The memory this process's children hold, libraries they share left out."""
    return sum(map(_private_bytes, psutil.Process().children()))


def _private_bytes(process: psutil.Process) -> int:
    """The memory only this process holds, or 0 if it has just exited."""
    try:
        memory = process.memory_info()
    except psutil.Error:
        return 0
    return memory.rss - getattr(memory, "shared", 0)  # Linux only; elsewhere shared libraries count


def _cancel(running: Iterable[Future]) -> None:
    """Drop the blocks no worker has started. One already running finishes and is ignored."""
    for future in running:
        future.cancel()

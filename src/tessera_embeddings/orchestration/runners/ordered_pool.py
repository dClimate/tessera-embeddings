"""A thread pool whose width is re-read while it runs, admitting work strictly in submission order.

Orchestrator-neutral: the width is an injected callable, so a caller can pass a constant, or a
reading of whatever its scheduler uses as the concurrency control (the Prefect flows pass a share
of a global concurrency limit, :func:`..prefect.flows._fleet_gate.fair_share_width`).

Why not a ``ThreadPoolExecutor``: its width is fixed at construction, so a limit raised mid-run
cannot widen it. Queued work here holds no thread, and only admitted work occupies one, so a pool
of hundreds of queued items runs as many threads as its width.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

#: How often queued work re-reads the width when nothing finishes to prompt it — the delay before a
#: raised limit takes effect while every admitted item is still running.
WIDTH_POLL_S = 30.0


class OrderedPool:
    """Run submitted callables at most ``width()`` at a time, oldest submission first.

    ``width()`` is consulted whenever an item is submitted or finishes, and every ``poll_s`` while
    anything is queued. Lowering it admits nothing new until the running count falls below it;
    nothing running is interrupted. A queued item's future is PENDING, so ``Future.cancel()``
    drops it, exactly as for an executor's queue.
    """

    def __init__(self, width: Callable[[], int], *, poll_s: float = WIDTH_POLL_S, name: str = "ordered-pool") -> None:
        self._width = width
        self._name = name
        self._queue: deque[tuple[Future[Any], Callable[..., Any], tuple[Any, ...]]] = deque()
        self._running = 0
        self._lock = threading.Lock()
        self._closed = threading.Event()
        threading.Thread(target=self._tick, args=(poll_s,), name=f"{name}-width", daemon=True).start()

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future[Any]:  # noqa: ANN401 — mirrors Executor.submit
        """Queue ``fn(*args)``; it starts once every earlier submission has and a slot is free."""
        fut: Future[Any] = Future()
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError(f"{self._name} is closed")
            self._queue.append((fut, fn, args))
        self._admit()
        return fut

    def close(self) -> None:
        """Stop admitting and cancel everything still queued; running items finish on their own."""
        with self._lock:
            self._closed.set()
            for fut, _, _ in self._queue:
                fut.cancel()
            self._queue.clear()

    def _tick(self, poll_s: float) -> None:
        while not self._closed.wait(poll_s):
            self._admit()

    def _admit(self) -> None:
        if not self._queue:  # nothing waiting: don't spend a width read (it may be a server call)
            return
        width = self._width()  # outside the lock: a slow read must not block submit/finish
        with self._lock:
            while self._queue and self._running < width:  # close() empties the queue under this lock
                fut, fn, args = self._queue.popleft()
                if fut.set_running_or_notify_cancel():  # False: cancelled while queued
                    self._running += 1
                    # Not daemon (it would inherit the tick thread's flag): exit must wait for a
                    # running item, or a held concurrency slot is left to expire on its lease.
                    try:
                        threading.Thread(
                            target=self._work, args=(fut, fn, args), name=f"{self._name}-worker", daemon=False
                        ).start()
                    except BaseException as exc:  # e.g. the OS thread limit: fail the item, free its slot
                        self._running -= 1
                        fut.set_exception(exc)
                        break

    def _work(self, fut: Future[Any], fn: Callable[..., Any], args: tuple[Any, ...]) -> None:
        try:
            try:
                result = fn(*args)
            except BaseException as exc:
                fut.set_exception(exc)
            else:
                fut.set_result(result)
        finally:
            with self._lock:
                self._running -= 1
            self._admit()

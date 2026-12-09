"""OrderedPool: a thread pool whose width is re-read as it runs, admitting in submission order."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import pytest

from tessera_embeddings.orchestration.runners.ordered_pool import OrderedPool


def _settles(predicate: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + 5.0
    while not predicate():
        assert time.monotonic() < deadline, f"never happened: {what}"
        time.sleep(0.01)


def _blocked_pool(width: list[int], n: int):
    """``n`` items submitted to a pool of live width ``width[0]``; each blocks until released."""
    started: list[int] = []
    release = [threading.Event() for _ in range(n)]
    pool = OrderedPool(lambda: width[0], poll_s=0.01)

    def item(i: int) -> int:
        started.append(i)
        release[i].wait(5.0)
        return i

    return pool, [pool.submit(item, i) for i in range(n)], started, release


def test_the_width_follows_a_change_up_and_down_in_submission_order() -> None:
    width = [2]
    pool, futs, started, release = _blocked_pool(width, 8)
    try:
        _settles(lambda: len(started) == 2, "the first two admitted")
        width[0] = 5  # raised while nothing finishes: the poll alone must widen it
        _settles(lambda: len(started) == 5, "widened to 5")
        width[0] = 1  # lowered: nothing running is interrupted, nothing new admitted until below it
        for i in range(4):
            release[i].set()
        _settles(lambda: all(f.done() for f in futs[:4]), "four released items finished")
        time.sleep(0.1)
        assert len(started) == 5, "one item is still running at width 1, so nothing new may start"
        release[4].set()
        _settles(lambda: len(started) == 6, "the next admitted once below the width")
        assert started == list(range(6)), "admitted out of submission order"
        assert futs[0].result() == 0
    finally:
        pool.close()
        for r in release:
            r.set()


def test_close_cancels_the_queue_and_lets_running_items_finish() -> None:
    pool, futs, started, release = _blocked_pool([1], 3)
    _settles(lambda: started == [0], "the first admitted")
    pool.close()
    release[0].set()
    assert futs[0].result(timeout=5.0) == 0
    assert all(f.cancelled() for f in futs[1:])


def test_a_failing_item_frees_its_slot() -> None:
    """A leaked slot would wedge the pool after ``width`` failures."""
    pool = OrderedPool(lambda: 1, poll_s=60.0)

    def fail() -> None:
        raise RuntimeError("ingest failed")

    failed = pool.submit(fail)
    after = pool.submit(lambda: "ran")
    assert after.result(timeout=5.0) == "ran"
    assert isinstance(failed.exception(), RuntimeError)
    pool.close()


def test_a_thread_that_cannot_start_fails_its_item_and_frees_its_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Otherwise the item stays RUNNING forever and its waiter hangs."""
    pool = OrderedPool(lambda: 1, poll_s=0.01)
    start = threading.Thread.start
    refused = []

    def start_once_refused(self: threading.Thread) -> None:
        if self.name.endswith("-worker") and not refused:
            refused.append(self)
            raise RuntimeError("can't start new thread")
        start(self)

    monkeypatch.setattr(threading.Thread, "start", start_once_refused)
    first = pool.submit(lambda: "lost")
    after = pool.submit(lambda: "ran")
    assert isinstance(first.exception(timeout=5.0), RuntimeError)
    assert after.result(timeout=5.0) == "ran"
    pool.close()


def test_submit_after_close_raises() -> None:
    pool = OrderedPool(lambda: 1)
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        pool.submit(lambda: None)


def test_workers_are_not_daemon_threads() -> None:
    """Exit must wait for a running item. Admitted here by the (daemon) poll thread, whose flag a
    worker would otherwise inherit.
    """
    width = [0]
    pool = OrderedPool(lambda: width[0], poll_s=0.01)
    fut = pool.submit(lambda: threading.current_thread().daemon)
    width[0] = 1
    assert fut.result(timeout=5.0) is False
    pool.close()

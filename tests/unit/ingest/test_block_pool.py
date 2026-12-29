"""The block pool on real spawned processes: what comes back, what a failure says, and that no wait is endless."""

from __future__ import annotations

import itertools
import logging
import multiprocessing
import os
import re
import signal
import threading
import time
from pathlib import Path

import pytest

from tessera_embeddings.errors import PoolClosedError
from tessera_embeddings.ingest.block_pool import WORKER_ENV, BlockPool, PoolLostError
from tessera_embeddings.ingest.duplicates import is_provider_refusal, is_unreadable_source
from tessera_embeddings.ingest.loader_failures import clear_local_refusals, collect_aborted_hrefs, refusal_wait_out
from tessera_embeddings.ingest.roi_processing import read_failure_context
from tessera_embeddings.profiling.ingest.ingest_log_queries import QUERIES

#: The verbatim refusal of a radar read in production.
ASF_DENIED = (
    "AccessDenied: User: arn:aws:sts::510296831643:assumed-role/"
    "asf-cumulus-prod-thin-egress-app-2-DownloadRoleInRegion/arbol_global_tessera@ is not "
    "authorized to perform: s3:GetObject on resource: "
    '"arn:aws:s3:::asf-cumulus-prod-opera-products/OPERA_L2_RTC-S1/OPERA_L2_RTC-S1_T124.tif"'
)
HREF = "https://bucket.s3.us-west-2.amazonaws.com/a/T33TWN/B02.tif"


def _square(n: int) -> int:
    return n * n


def _settings(_: int) -> tuple[int, dict[str, str | None]]:
    time.sleep(0.2)  # long enough that every worker takes one
    return os.getpid(), {k: os.environ.get(k) for k in WORKER_ENV}


def _die(n: int) -> int:
    if n == 3:
        os.kill(os.getpid(), signal.SIGKILL)
    return n


def _hang(n: int) -> int:
    time.sleep(600)
    return n


def _unreadable(n: int) -> int:
    """What a read of a corrupt object does: odc names the object in its log, rasterio wraps GDAL's cause."""
    if n != 2:
        return n
    logging.getLogger("odc.loader._rio").error("Aborting load due to failure while reading: %s:1", HREF)
    _raise_read_failure("ZIPDecode:Decoding error at scanline 0")


def _raise_read_failure(reason: str) -> None:
    """Raise what a failing read raises: a rasterio wrapper over a GDAL cause."""
    from rasterio._err import CPLE_AppDefinedError
    from rasterio.errors import RasterioIOError

    try:
        raise CPLE_AppDefinedError(3, 1, reason)
    except CPLE_AppDefinedError as exc:
        raise RasterioIOError("Read failed. See previous exception for details.") from exc


def _refused(n: int) -> int:
    """As above, but GDAL logged that the service refused, and raised only the codec failure that followed."""
    logging.getLogger("rasterio._env").warning("CPLE_AppDefined in HTTP response code: 503 SlowDown")
    return _unreadable(2) if n == 2 else n


_held: list[int] = []


def _nap(seconds: float) -> float:
    time.sleep(seconds)
    return seconds


def _pid_of(_: int) -> int:
    return os.getpid()


def _hold(value: int) -> None:
    _held[:] = [value]


def _what_is_held(_: int) -> list[int]:
    return list(_held)


def _announce_pid_then_hang(folder: str) -> None:
    Path(folder, str(os.getpid())).touch()
    time.sleep(120)


def _run_hanging_pool(folder: str) -> None:
    """The process a cancelled flow is: SIGKILLed with its workers mid-block."""
    with BlockPool(2) as pool:
        list(pool.run(_announce_pid_then_hang, [folder] * 2))


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_until(condition, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)
    return condition()


@pytest.fixture(scope="module")
def _running():
    with BlockPool(2) as running:
        yield running


@pytest.fixture
def pool(_running):
    """The module's one pool, with no evidence left here from an earlier test's failure."""
    clear_local_refusals()
    collect_aborted_hrefs()
    return _running


def test_every_payload_comes_back_once(pool) -> None:
    assert sorted(pool.run(_square, range(50))) == sorted(n * n for n in range(50))


def test_payloads_are_drawn_only_as_slots_free_up(pool) -> None:
    drawn = []
    results = pool.run(_square, (drawn.append(n) or n for n in range(50)), max_in_flight=3)
    next(results)
    assert len(drawn) <= 4
    results.close()


def test_every_worker_starts_in_the_pool_settings_and_this_process_keeps_its_own() -> None:
    before = {k: os.environ.get(k) for k in WORKER_ENV}
    with BlockPool(4) as four:
        seen = dict(four.run(_settings, range(12)))
    assert len(seen) == 4
    assert all(settings == WORKER_ENV for settings in seen.values())
    assert {k: os.environ.get(k) for k in WORKER_ENV} == before != WORKER_ENV


def test_a_failed_read_arrives_with_its_cause_and_its_object(pool) -> None:
    with pytest.raises(Exception, match="Read failed") as caught:
        list(pool.run(_unreadable, range(4)))
    assert type(caught.value.__cause__).__name__ == "CPLE_AppDefinedError"
    assert is_unreadable_source(caught.value)
    assert collect_aborted_hrefs() == [f"{HREF}:1"]


@pytest.mark.parametrize(
    ("reason", "gives_up_the_date", "waits"),
    [
        ("ZIPDecode:Decoding error at scanline 0, unknown compression method", True, False),
        (ASF_DENIED, False, True),
    ],
    ids=["corrupt", "refused"],
)
def test_the_verdict_on_a_failed_read_is_the_one_its_cause_deserves(pool, reason, gives_up_the_date, waits) -> None:
    """Corrupt bytes may give a date up and a refusal never may, whichever process the read failed in."""
    with (
        pytest.raises(Exception, match="Read failed") as caught,
        read_failure_context(logging.getLogger(__name__), roi="zone_55N", date="2021-03-14"),
    ):
        list(pool.run(_raise_read_failure, [reason]))
    assert is_unreadable_source(caught.value) is gives_up_the_date
    assert is_provider_refusal(caught.value) is waits


def test_a_refusal_gdal_only_logged_is_part_of_the_verdict(pool) -> None:
    """The exception alone says the bytes are bad. The line GDAL logged in the worker says why they are."""
    with (
        pytest.raises(Exception, match="Read failed") as caught,
        read_failure_context(logging.getLogger(__name__), roi="zone_55N", date="2021-03-14"),
    ):
        list(pool.run(_refused, [2]))
    assert is_provider_refusal(caught.value) and not is_unreadable_source(caught.value)


def test_a_write_keeps_waiting_once_any_attempt_was_refused(pool) -> None:
    """An outage says so while it refuses, not on every attempt, so the patience covers the whole write."""
    waits = refusal_wait_out()
    verdicts = []
    for attempt in (_refused, _unreadable):
        with pytest.raises(Exception, match="Read failed") as caught:
            list(pool.run(attempt, [2]))
        verdicts.append(waits(caught.value))
    assert verdicts == [True, True]


def test_every_block_takes_along_what_is_current_when_it_is_sent(pool) -> None:
    versions = itertools.count(1)
    with pool.lending(lambda: next(versions), _hold):
        seen = [held for (held,) in pool.run(_what_is_held, range(6), max_in_flight=1)]
    assert seen == [1, 2, 3, 4, 5, 6]
    assert next(versions) == 7
    list(pool.run(_what_is_held, range(2)))
    assert next(versions) == 8, "a block sent after the loan ended still asked for a value"


def test_a_loan_that_cannot_be_had_fails_the_run(pool) -> None:
    def refused() -> int:
        raise ConnectionError("token service down")

    with pool.lending(refused, _hold), pytest.raises(ConnectionError, match="token service"):
        list(pool.run(_square, range(3)))
    assert list(pool.run(_square, [3])) == [9]


def test_the_health_line_says_how_busy_the_pool_is_and_the_log_query_reads_it(caplog, monkeypatch) -> None:
    """The query's pattern and the line are written apart, so the line is run through it."""
    monkeypatch.setattr("tessera_embeddings.ingest.block_pool._HEALTH_INTERVAL_S", 0.2)
    with caplog.at_level(logging.INFO, logger="tessera_embeddings.ingest.block_pool"), BlockPool(2) as pool:
        assert len(list(pool.run(_nap, [0.3] * 8))) == 8
        time.sleep(0.5)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Block pool: busy=")]
    pattern = QUERIES["pool_health"][1].split("parse @message /", 1)[1].split("/ | stats", 1)[0]
    seen = [re.search(pattern.replace("\\/", "/").replace("(?<", "(?P<"), line) for line in lines]
    assert seen and all(seen), lines
    assert {(m["busy"], m["processes"]) for m in seen} >= {("2", "2"), ("0", "2")}, lines
    assert any(int(m["queued"]) > 0 for m in seen) and any(float(m["blocks_s"]) > 0 for m in seen), lines
    assert all(float(m["mem_gib"]) > 0 for m in seen)
    time.sleep(0.5)
    assert len([r for r in caplog.records if "busy=" in r.getMessage()]) == len(lines), "it outlived the pool"


def test_workers_exit_when_the_process_that_started_them_is_killed(tmp_path) -> None:
    flow = multiprocessing.get_context("spawn").Process(target=_run_hanging_pool, args=(str(tmp_path),))
    flow.start()
    pids: list[int] = []
    try:
        assert _wait_until(lambda: len(list(tmp_path.iterdir())) == 2, 60), "the workers never started"
        pids = [int(p.name) for p in tmp_path.iterdir()]
        flow.kill()
        flow.join()
        assert _wait_until(lambda: not any(map(_alive, pids)), 15), "a worker outlived the process that started it"
    finally:
        flow.kill()
        for pid in filter(_alive, pids):
            os.kill(pid, signal.SIGKILL)


def test_a_dead_worker_loses_the_pool_once_and_the_retry_has_a_new_one() -> None:
    with BlockPool(2) as fragile:
        with pytest.raises(PoolLostError, match="died"):
            list(fragile.run(_die, range(8)))
        assert sorted(fragile.run(_square, range(4))) == [0, 1, 4, 9]
        with pytest.raises(PoolLostError):
            list(fragile.run(_die, range(8)))
        with pytest.raises(PoolClosedError, match="lost twice"):
            list(fragile.run(_square, range(4)))


def test_a_pool_that_finishes_nothing_is_killed_for_every_caller(monkeypatch) -> None:
    monkeypatch.setattr("tessera_embeddings.ingest.block_pool._POLL_S", 0.1)
    raised: list[BaseException] = []

    def wait_on(stuck: BlockPool) -> None:
        try:
            list(stuck.run(_hang, range(4)))
        except PoolLostError as exc:
            raised.append(exc)

    with BlockPool(1, stall_timeout_s=1.0) as stuck:
        callers = [threading.Thread(target=wait_on, args=(stuck,)) for _ in range(2)]
        for caller in callers:
            caller.start()
        for caller in callers:
            caller.join(timeout=30)
        assert len(raised) == 2, "a caller whose blocks were lost must be told, not handed a short result"
        stuck.stall_timeout_s = 60.0  # a new worker's first block imports this module, which takes a second
        assert list(stuck.run(_square, [3])) == [9]


def test_a_process_count_is_required_to_be_positive() -> None:
    with pytest.raises(ValueError, match="processes"), BlockPool(0):
        pass


def test_grown_workers_are_replaced_between_runs_and_never_under_one() -> None:
    with BlockPool(1, restart_above_gib=0) as pool:
        first = pool.run(_pid_of, range(3))
        workers = {next(first)}
        workers.update(pool.run(_pid_of, range(3)))  # `first` is still open
        workers.update(first)
        assert len(workers) == 1, "a pool in use was restarted"
        assert workers.isdisjoint(pool.run(_pid_of, [0]))
        pool.restart_above_gib = 1024
        with pytest.raises(PoolLostError):
            list(pool.run(_die, range(8)))
        assert list(pool.run(_square, [3])) == [9], "a restart was counted as a lost pool"

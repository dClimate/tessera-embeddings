"""The block pool on real spawned processes: what comes back, what a failure says, and that no wait is endless."""

from __future__ import annotations

import os
import signal
import threading
import time

import pytest

from tessera_embeddings.ingest.block_pool import WORKER_ENV, BlockPool, PoolLostError
from tessera_embeddings.ingest.duplicates import is_provider_refusal, is_unreadable_source
from tessera_embeddings.ingest.loader_failures import collect_aborted_hrefs, collect_logged_refusals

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
    import logging

    from rasterio._err import CPLE_AppDefinedError
    from rasterio.errors import RasterioIOError

    if n != 2:
        return n
    logging.getLogger("odc.loader._rio").error("Aborting load due to failure while reading: %s:1", HREF)
    try:
        raise CPLE_AppDefinedError(3, 1, "ZIPDecode:Decoding error at scanline 0")
    except CPLE_AppDefinedError as exc:
        raise RasterioIOError("Read failed. See previous exception for details.") from exc


def _refused(n: int) -> int:
    """As above, but GDAL logged that the service refused, and raised only the codec failure that followed."""
    import logging

    logging.getLogger("rasterio._env").warning("CPLE_AppDefined in HTTP response code: 503 SlowDown")
    return _unreadable(2) if n == 2 else n


@pytest.fixture(scope="module")
def pool():
    with BlockPool(2) as running:
        yield running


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
    collect_aborted_hrefs(None)
    with pytest.raises(Exception, match="Read failed") as caught:
        list(pool.run(_unreadable, range(4)))
    assert type(caught.value.__cause__).__name__ == "CPLE_AppDefinedError"
    assert is_unreadable_source(caught.value)
    assert collect_aborted_hrefs(None) == [f"{HREF}:1"]


def test_a_refusal_gdal_only_logged_arrives_with_the_failure(pool) -> None:
    from tessera_embeddings.ingest.loader_failures import carry_logged_refusal

    since = time.monotonic()
    with pytest.raises(Exception, match="Read failed") as caught:
        list(pool.run(_refused, [2]))
    assert collect_logged_refusals(None, since)
    carry_logged_refusal(caught.value, None, since)
    assert is_provider_refusal(caught.value)


def test_a_dead_worker_loses_the_pool_once_and_the_retry_has_a_new_one() -> None:
    with BlockPool(2) as fragile:
        with pytest.raises(PoolLostError, match="died"):
            list(fragile.run(_die, range(8)))
        assert sorted(fragile.run(_square, range(4))) == [0, 1, 4, 9]
        with pytest.raises(PoolLostError):
            list(fragile.run(_die, range(8)))
        with pytest.raises(PoolLostError, match="lost twice"):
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
        assert list(stuck.run(_square, [3])) == [9]


def test_a_process_count_is_required_to_be_positive() -> None:
    with pytest.raises(ValueError, match="processes"), BlockPool(0):
        pass

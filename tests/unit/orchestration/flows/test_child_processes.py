"""A leg runs in a child process of the zone-year flow: its outcome comes back, and it never outlives its parent."""

import asyncio
import multiprocessing
import os
import signal
import time

import psutil
import pytest
from prefect import flow
from prefect.testing.utilities import prefect_test_harness

from tessera_embeddings.ingest.block_pool import watch_parent
from tessera_embeddings.orchestration.prefect.flows._child_runs import run_in_own_process
from tessera_embeddings.orchestration.prefect.flows.ingest_zone_year import _leg_failure_detail


@flow
def leg(how: str) -> None:
    if how == "raises":
        raise ValueError("no such date")
    if how == "is-killed":
        os.kill(os.getpid(), signal.SIGKILL)


@pytest.fixture(scope="module")
def api():
    with prefect_test_harness():
        yield


@pytest.mark.parametrize(
    ("how", "expected"),
    [("succeeds", None), ("raises", "ValueError: no such date"), ("is-killed", "exit code -9")],
)
def test_a_legs_outcome_comes_back(api, how, expected):
    run = asyncio.run(run_in_own_process(leg, parameters={"how": how}, tags=["ingest-zone-year:1"]))
    detail = _leg_failure_detail(run, "leg")
    assert run.tags == ["ingest-zone-year:1"]
    assert detail is None if expected is None else expected in detail


def _child() -> None:
    watch_parent()
    time.sleep(60)


def _parent(pid) -> None:
    child = multiprocessing.get_context("spawn").Process(target=_child)
    child.start()
    pid.send(child.pid)
    time.sleep(60)


def test_a_child_ends_when_its_parent_is_killed():
    ctx = multiprocessing.get_context("spawn")
    ours, theirs = ctx.Pipe()
    parent = ctx.Process(target=_parent, args=(theirs,))
    parent.start()
    assert ours.poll(30), "the parent never started its child"
    child = psutil.Process(ours.recv())
    parent.kill()
    child.wait(timeout=30)

"""The S2 date loop under both drive modes (pure, offline).

``pipeline_dates`` moves WHEN a date is prepared, and nothing else: the same
dates must be written, in the same order, with the same counters, and a failure
must still reach the caller. Everything outside the loop is stubbed here — the
STAC query, the band load, the ROI store, the write — so what these tests
actually exercise is the loop, the gate's dask arithmetic, and the two log lines
the A/B is read from.

Every behavioural test runs under BOTH modes against the same literal
expectation rather than comparing two runs to each other, so a bug that moved
both modes the same way still fails.
"""

from __future__ import annotations

import json
import logging
import re
import time
from itertools import pairwise
from types import SimpleNamespace

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from tenacity import Retrying, stop_after_attempt

from tessera_embeddings.config.ingest import SOURCE_INDEX_VAR
from tessera_embeddings.config.satellites import S2_SCL_INVALID_CLASSES
from tessera_embeddings.ingest import live_windows as live_windows_mod
from tessera_embeddings.ingest import provenance, roi_processing, s2_roi
from tessera_embeddings.ingest.provenance import FUSION_POSITION, stamp_fusion_positions
from tessera_embeddings.ingest.stac import HeterogeneousProducerError
from tessera_embeddings.storage.zarr_store import store_write_retrying
from tests.stac_items import fake_stac_item


@pytest.fixture(autouse=True)
def _read_ladder_without_the_waiting(monkeypatch):
    """Keep the read retry's ATTEMPT count, drop its backoff.

    This file drives read failures deliberately and repeatedly, and the per-read ladder is sized to
    outlast a provider having a bad minute — about a minute of backoff per failing date. Served
    literally that is minutes per test for a delay none of them assert on.

    The attempt count is preserved rather than reduced to one, because the tests about the
    duplicate-copy ladder depend on the read being retried before the step-down is reached.
    """

    def no_wait(_log):
        return Retrying(stop=stop_after_attempt(roi_processing.SOURCE_READ_ATTEMPTS), reraise=True)

    monkeypatch.setattr(s2_roi, "source_read_retrying", no_wait)


BOTH_MODES = pytest.mark.parametrize("pipeline_dates", [False, True], ids=["serial", "pipelined"])
#: For subjects decided before the date loop starts (resume start, window validation), where the
#: loop's mode adds nothing.
SERIAL_ONLY = pytest.mark.parametrize("pipeline_dates", [False], ids=["serial"])

SIZE = 8
VALID_CLASS = next(c for c in range(12) if c not in S2_SCL_INVALID_CLASSES)
INVALID_CLASS = sorted(S2_SCL_INVALID_CLASSES)[0]
COVERAGE_THRESHOLD = 50.0

_ROI = SimpleNamespace(
    bbox_wgs84=(-105.0, 39.0, -104.9, 39.1),
    native_crs="EPSG:32613",
    geobox=None,
    height=SIZE,
    width=SIZE,
)


class _FakeClient:
    """Identity ``persist``, so the gate's reduce runs on dask's local scheduler.

    This does not stub the gate itself — its validity arithmetic really executes.
    Only the hand-off to a distributed scheduler is replaced.
    """

    @staticmethod
    def persist(obj):
        return obj

    @staticmethod
    def compute(obj):
        """The cropped gate submits its reduce explicitly; hand back a local future."""
        return SimpleNamespace(result=obj.compute)

    @staticmethod
    def scheduler_info():
        """One worker, so a run given no batch budget derives one worker's worth."""
        return {"workers": {"inproc://fake": {}}}

    @staticmethod
    def register_plugin(_plugin):
        """Accept the plugin. A worker's ``setup`` is what installs the rescues on a real
        cluster; here the in-process install has already run, which is what ``run`` reports.
        """
        return None

    @staticmethod
    def run(fn, *args, **kwargs):
        """Answer for one worker by really calling ``fn`` in this process.

        Faithful rather than convenient: the leg now refuses to start unless every worker
        confirms the rescues are installed, so a stub that ignored this would assert a fleet
        state nothing had established.
        """
        return {"inproc://fake": fn(*args, **kwargs)}


def _day_ds(date: str, *, valid: bool) -> xr.Dataset:
    """One date's toy mosaic: one reflectance band plus the SCL the gate reads."""
    scl = np.full((1, SIZE, SIZE), VALID_CLASS if valid else INVALID_CLASS, dtype="uint8")
    blue = np.arange(SIZE * SIZE, dtype="uint16").reshape(1, SIZE, SIZE)
    return xr.Dataset(
        {
            "blue": (("time", "northing", "easting"), da.from_array(blue, chunks=(1, SIZE, SIZE))),
            "scl": (("time", "northing", "easting"), da.from_array(scl, chunks=(1, SIZE, SIZE))),
        },
        coords={"time": [np.datetime64(f"{date}T10:00:00", "ns")]},
    )


class _Run:
    """What one offline ingest did: its result, and the order things happened in."""

    def __init__(self) -> None:
        self.result = None
        self.loaded: list[str] = []
        self.written: list[str] = []
        self.load_started: dict[str, float] = {}
        self.write_ended: dict[str, float] = {}
        self.attempts: list[str] = []
        #: Date -> the provenance granule list its write carried.
        self.granules: dict[str, str | None] = {}


@pytest.fixture
def run_ingest(monkeypatch):
    """Return a factory driving :func:`ingest_s2_roi_reflectance` fully offline.

    ``dates`` maps each date to whether its SCL is valid, so a False entry is a
    date the coverage gate drops. ``fail_on`` makes that date's write raise, and
    ``write_s`` slows the write so overlap is observable.
    """

    # Retries keep their COUNT (three attempts, then reraise) and their concurrent-writer
    # exclusion, and lose only the SLEEP, which would otherwise cost the suite six seconds
    # per failure case. Stubbing the policy's sleep rather than its wait strategy keeps this
    # independent of how the backoff is expressed — the strategy used to be built inline
    # here and now comes from storage.zarr_store.store_write_retrying.
    def _no_sleep(log):
        retrying = store_write_retrying(log)
        retrying.sleep = lambda _seconds: None
        return retrying

    monkeypatch.setattr(s2_roi, "store_write_retrying", _no_sleep)
    # The store is faked, so the record of skipped days is too; a test asserting on it patches it.
    monkeypatch.setattr(provenance, "record_skipped_days", lambda *_a, **_k: None)

    # Cropping is unconditional, so window derivation runs on every path and needs a mask
    # these tests do not have. One window covering the whole ROI keeps the date pipeline —
    # what this module tests — writing exactly what it used to; real window geometry is
    # covered in test_live_windows.
    #
    # Installed at FIXTURE SETUP, not inside the helper: a test that stubs these itself to
    # assert on the arguments they receive does so in its own body, which runs after the
    # fixture and before the helper, so setting them here lets that override win.
    whole_roi = SimpleNamespace(y0=0, y1=SIZE, x0=0, x1=SIZE)
    monkeypatch.setattr(live_windows_mod, "live_windows_for_mask", lambda *_a, **_k: [whole_roi])
    monkeypatch.setattr(s2_roi, "windows_for_date", lambda run_windows, *_a, **_k: run_windows)

    runs: list[_Run] = []

    def _run(
        dates: dict[str, bool],
        *,
        pipeline_dates: bool,
        fail_on: str | None = None,
        fail_with: str | None = None,
        load_raises: BaseException | None = None,
        write_s: float = 0.0,
        log: logging.Logger | None = None,
        existing_dates: set[str] | None = None,
        catalogue: list | None = None,
        **ingest_kwargs,
    ) -> _Run:
        run = _Run()
        runs.append(run)  # so a test can inspect a run whose write raised

        def load_stac_items(day_items, **kwargs):
            if load_raises is not None:
                raise load_raises
            date = day_items[0].datetime.strftime("%Y-%m-%d")
            run.load_started[date] = time.monotonic()
            run.loaded.append(date)
            ds = _day_ds(date, valid=dates[date])
            if kwargs.get("source_index"):
                # What the real loader does with the record on: stamp what it fused, add the band.
                stamp_fusion_positions(day_items, day_items)
                ds[SOURCE_INDEX_VAR] = xr.ones_like(ds["blue"])
            return ds

        def _record_write(day_ds) -> None:
            """The write stub's whole behaviour, shared by every writer it stands in for.

            Kept in one place because the pipeline tests measure WHEN a write starts and
            ends; a second copy that forgot ``write_s`` would silently stop testing the
            overlap this module exists to check.
            """
            date = str(day_ds.time.dt.date.values[0])
            run.attempts.append(date)
            if date == fail_on:
                raise RuntimeError(fail_with or f"write of {date} failed")
            time.sleep(write_s)
            run.written.append(date)
            run.write_ended[date] = time.monotonic()

        def write_day_windows(_store, day_ds, _windows, **kwargs):
            _record_write(day_ds)
            run.granules[str(day_ds.time.dt.date.values[0])] = kwargs.get("granules")

        def write_days_windows(_store, days, **kwargs):
            # The batched writer takes (day_ds, windows) pairs; each still counts as its
            # own write, which is what the one-commit-per-date accounting assumes.
            lists = kwargs.get("granules") or [None] * len(days)
            for (day_ds, _windows), granules in zip(days, lists, strict=True):
                _record_write(day_ds)
                run.granules[str(day_ds.time.dt.date.values[0])] = granules

        monkeypatch.setattr(
            s2_roi, "query_stac_items", lambda **_kwargs: (catalogue or [fake_stac_item(d) for d in dates], {})
        )
        monkeypatch.setattr(s2_roi, "load_stac_items", load_stac_items)
        # What the store already holds. Default empty — a fresh ingest — but a test can
        # populate it to stand a run up over an existing store, which is what a resume is.
        monkeypatch.setattr(s2_roi, "get_existing_dates", lambda *_a, **_k: set(existing_dates or ()))
        monkeypatch.setattr(s2_roi, "read_roi_metadata", lambda *_a, **_k: _ROI)
        monkeypatch.setattr(s2_roi, "read_roi_mask", lambda *_a, **_k: da.ones((SIZE, SIZE), dtype=bool))
        monkeypatch.setattr(
            s2_roi,
            "IngestManifest",
            SimpleNamespace(from_roi_store=lambda _p, **kw: SimpleNamespace(s2_source=kw["s2_source"])),
        )
        monkeypatch.setattr(s2_roi, "write_day_windows", write_day_windows)
        monkeypatch.setattr(s2_roi, "write_days_windows", write_days_windows)

        run.result = s2_roi.ingest_s2_roi_reflectance(
            roi_zarr_path="memory://roi.zarr",
            # Derived from the catalogue unless a test names them, which is how a deliberately
            # reversed window gets exercised.
            start_date=ingest_kwargs.pop("start_date", min(dates)),
            end_date=ingest_kwargs.pop("end_date", max(dates)),
            store_path="memory://store",
            client=_FakeClient(),
            min_valid_coverage=COVERAGE_THRESHOLD,
            log=log,
            stream_stac_monthly=False,
            pipeline_dates=pipeline_dates,
            # ONE COMMIT PER DATE. This module measures the per-date pipeline — when a
            # date's preparation overlaps the previous date's write — and the batched
            # writer reports per BATCH instead, so auto-sizing would silently stop
            # exercising what these tests assert on. Batching has its own tests.
            **{"batch_dates": 1, **ingest_kwargs},
        )
        return run

    _run.runs = runs  # type: ignore[attr-defined]
    # The gate's reduce is a few 8x8 blocks; a thread pool per compute costs more than it does.
    with dask.config.set(scheduler="synchronous"):
        yield _run


# A run of gate failures between two kept dates: the case where the pipeline is
# draining skips while a write is in flight, and the one most likely to miscount.
SKIP_CHAIN = {
    "2024-01-01": True,
    "2024-01-02": False,
    "2024-01-03": False,
    "2024-01-04": False,
    "2024-01-05": True,
}


@BOTH_MODES
def test_a_skip_chain_counts_and_writes_identically(run_ingest, pipeline_dates):
    """Three consecutive gate failures between two kept dates, counted the same way.

    The counters are the ingest's report of what a (zone, year) contains, and the
    marker makes them permanent, so a mode that dropped or double-counted a skip
    would corrupt the record rather than merely run differently.
    """
    run = run_ingest(SKIP_CHAIN, pipeline_dates=pipeline_dates)
    assert run.written == ["2024-01-01", "2024-01-05"], "the kept dates, in date order"
    assert run.loaded == sorted(SKIP_CHAIN), "every date is prepared exactly once, in order"
    assert run.result.dates_processed == 2
    assert run.result.dates_filtered_coverage == 3
    assert run.result.status == "success"


@BOTH_MODES
def test_every_date_failing_the_gate_reports_skipped(run_ingest, pipeline_dates):
    run = run_ingest(dict.fromkeys(SKIP_CHAIN, False), pipeline_dates=pipeline_dates)
    assert run.written == []
    assert run.result.status == "skipped"
    assert run.result.dates_filtered_coverage == 5


@BOTH_MODES
def test_a_write_failure_surfaces_after_its_retries(run_ingest, pipeline_dates):
    """A failed write must reach the caller in both modes, on the date that failed.

    Under pipelining the NEXT date is already being prepared when the write
    raises, so the risk is a failure that is swallowed, deferred to the wrong
    date, or reported after later dates have been committed.
    """
    with pytest.raises(RuntimeError, match="write of 2024-01-03 failed"):
        run_ingest(SKIP_CHAIN | {"2024-01-03": True}, pipeline_dates=pipeline_dates, fail_on="2024-01-03")


@BOTH_MODES
def test_a_write_failure_retries_three_times_then_stops(run_ingest, pipeline_dates):
    """Retry scope is unchanged by the split: three attempts at the WRITE, no more.

    A retry that re-ran preparation would rebuild the graph and re-run the gate,
    turning one transient GDAL error into a second cluster round trip per attempt.

    The FOLLOWING date may already have been prepared when the write fails — that
    is what depth-1 pipelining does — and its preparation is simply discarded. What
    must not happen is the failing date being prepared again per attempt.
    """
    dates = {"2024-01-01": True, "2024-01-02": True}
    with pytest.raises(RuntimeError):
        run_ingest(dates, pipeline_dates=pipeline_dates, fail_on="2024-01-01")
    run = run_ingest.runs[-1]
    assert run.attempts == ["2024-01-01"] * 3
    assert run.loaded.count("2024-01-01") == 1, "a write retry must not re-prepare its date"


def test_the_next_date_is_prepared_during_the_current_write(run_ingest):
    """The property the flag exists for, observed from a recorded timeline.

    Asserted against the serial run as its control: without one, a flag that did
    nothing at all would still pass every other test in this module.
    """
    dates = dict.fromkeys(["2024-01-01", "2024-01-02", "2024-01-03"], True)
    overlaps = {}
    for pipeline_dates in (False, True):
        run = run_ingest(dates, pipeline_dates=pipeline_dates, write_s=0.03)
        overlaps[pipeline_dates] = [
            run.load_started[later] < run.write_ended[earlier] for earlier, later in pairwise(run.written)
        ]
    assert all(overlaps[True]), "pipelined mode prepared no date during a write"
    assert not any(overlaps[False]), "serial mode overlapped a preparation with a write"


@pytest.mark.parametrize("overlapped", [False, True], ids=["sequential-writes", "overlapped-writes"])
def test_per_date_narrowing_is_priced_like_the_run(run_ingest, monkeypatch, overlapped: bool):
    """The run's window price must reach the per-date re-merge, not stop at the run.

    The two merges answer the same question — is this window boundary worth the dead
    area it saves? — so answering it differently on either side of narrowing undoes the
    calibration for every date the footprint narrows. See the same rule pinned on
    ``windows_for_date`` itself in test_live_windows.
    """
    seen: dict[str, int | None] = {}
    window = SimpleNamespace(y0=0, y1=SIZE, x0=0, x1=SIZE)

    def fake_live_windows_for_mask(*_a, window_cost_in_chunks=None, **_k):
        seen["run"] = window_cost_in_chunks
        return [window]

    def fake_windows_for_date(run_windows, *_a, window_cost_in_chunks=None, **_k):
        seen["date"] = window_cost_in_chunks
        return run_windows

    monkeypatch.setattr(live_windows_mod, "live_windows_for_mask", fake_live_windows_for_mask)
    monkeypatch.setattr(s2_roi, "windows_for_date", fake_windows_for_date)
    monkeypatch.setattr(s2_roi, "write_day_windows", lambda *_a, **_k: None)
    monkeypatch.setattr(s2_roi, "write_days_windows", lambda *_a, **_k: None)

    run_ingest(
        dict.fromkeys(["2024-01-01"], True),
        pipeline_dates=False,
        overlap_window_writes=overlapped,
    )
    expected = (
        live_windows_mod.WINDOW_COST_IN_CHUNKS_OVERLAPPED if overlapped else live_windows_mod.WINDOW_COST_IN_CHUNKS
    )
    assert seen == {"run": expected, "date": expected}


@pytest.mark.parametrize("batch_dates", [1, 2], ids=["per-date", "batched"])
@pytest.mark.parametrize("rows", [[(0, 3), (3, 6), (6, SIZE)], []], ids=["three-windows", "empty-footprint"])
def test_the_gate_counts_over_the_dates_own_windows(run_ingest, monkeypatch, batch_dates, rows):
    """The gate's numerator runs over exactly the windows the date writes, an empty list included.

    Every window must reach it, or the count falls short. An empty footprint must reach it AS an
    empty list: it counts zero, so the date is recorded as a coverage skip, where ``None`` would
    fall back to the full window set and the date's all-valid SCL would pass the gate.
    """
    narrowed = [SimpleNamespace(y0=y0, y1=y1, x0=0, x1=SIZE) for y0, y1 in rows]
    monkeypatch.setattr(s2_roi, "windows_for_date", lambda *_a, **_k: narrowed)
    gated, real = [], s2_roi._coverage_from_scl
    monkeypatch.setattr(s2_roi, "_coverage_from_scl", lambda *a, **k: gated.append(k["windows"]) or real(*a, **k))
    reasons: list[str | None] = []
    monkeypatch.setattr(s2_roi.SkippedDays, "record", lambda _self, _day, _items, reason: reasons.append(reason))
    run = run_ingest({"2024-01-01": True}, pipeline_dates=False, batch_dates=batch_dates)
    assert gated == [[(w.y0, w.y1, w.x0, w.x1) for w in narrowed]]
    assert (run.written, reasons) == ((["2024-01-01"], []) if rows else ([], ["coverage"]))


def test_the_assessed_window_lands_on_the_reflectance_repo(run_ingest, monkeypatch):
    """It must be written to the repo the coverage gate opens, not the parent directory.

    ``store_path`` holds all three child repos; the S2 mosaic is the ``reflectance.zarr``
    inside it. ``record_assessed_window`` only logs when its open fails, so aiming at the
    parent left the attribute unwritten in silence — and a month that was examined and
    found genuinely empty then reads as an unexplained gap, failing the fill.
    """
    seen: list[str] = []
    monkeypatch.setattr(s2_roi, "record_assessed_window", lambda path, *_a, **_k: seen.append(path))
    run_ingest(dict.fromkeys(["2024-01-01"], True), pipeline_dates=False)
    assert seen == ["memory://store/reflectance.zarr"]


def test_the_assessed_window_is_recorded_when_a_populated_store_gains_no_dates(run_ingest, monkeypatch):
    """The permanent-failure case: a run that wrote nothing over a store that is already full.

    Two ways in, one shape. A resume whose query filtered every date away as already
    committed writes nothing; so does a pass whose only dates all fail coverage — the case
    below, and the very case the attribute exists to explain. Keyed on what THIS invocation
    wrote, the record was skipped, and skipped again on every retry, because each one takes
    the same zero-write path. The coverage gate then reads the empty month as an
    unexplained gap and the zone-year can never complete. Keyed on the STORE, it is written.
    """
    seen: list[str] = []
    monkeypatch.setattr(s2_roi, "record_assessed_window", lambda path, *_a, **_k: seen.append(path))
    run = run_ingest(dict.fromkeys(["2024-01-01"], False), pipeline_dates=False, existing_dates={"2023-12-31"})

    assert run.written == [], "the only date fails coverage; nothing should be written"
    assert seen == ["memory://store/reflectance.zarr"]


def test_no_assessed_window_is_recorded_when_the_store_does_not_exist(run_ingest, monkeypatch):
    """The complement: nothing written and nothing present means there is no repo to annotate.

    Guards the probe added for the case above from becoming an unconditional write against
    a store that was never created — ``record_assessed_window`` opens and never creates, so
    that would be a warning on every genuinely empty run.
    """
    seen: list[str] = []
    monkeypatch.setattr(s2_roi, "record_assessed_window", lambda path, *_a, **_k: seen.append(path))

    run_ingest(dict.fromkeys(["2024-01-01"], False), pipeline_dates=False)

    assert seen == []


def test_a_batch_isolates_an_unreadable_source_instead_of_failing_the_leg(run_ingest, caplog):
    """One object that will never read must cost its date, not the whole S2 leg.

    The duplicate ladder and the give-up-and-record path both live in the per-date
    consume, which the batched write does not go through. Compact ROIs auto-batch, so
    for them that was the DEFAULT path: a single permanently unreadable COG anywhere in
    a batch failed the leg, and failed it identically on every retry, stranding the
    zone-year. The batch now re-runs one date at a time on an unreadable source, so the
    bad date is recorded as lost and its batch-mates still land.
    """
    dates = {"2024-01-01": True, "2024-01-02": True, "2024-01-03": True, "2024-01-04": True}
    with caplog.at_level(logging.WARNING):
        run = run_ingest(
            dates,
            pipeline_dates=False,
            fail_on="2024-01-02",
            fail_with="rasterio.errors.WarpOperationError: Chunk and warp failed: ZIPDecode error",
            batch_dates=2,
        )

    assert run.result.dates_processed == 3  # the batch-mate and the second batch
    assert run.result.dates_filtered_coverage == 1  # only the unreadable date is lost
    assert "retrying the batch one date at a time" in caplog.text
    assert "DATA LOSS" in caplog.text


def test_a_batch_failure_that_is_not_a_read_error_still_fails_the_leg(run_ingest):
    """Isolation is for unreadable SOURCES only.

    Re-running k dates singly to watch each hit the same non-data failure costs k times
    as long to reach the same answer, so anything unrecognised propagates as before.
    """
    dates = {"2024-01-01": True, "2024-01-02": True}
    with pytest.raises(RuntimeError, match="write of 2024-01-02 failed"):
        run_ingest(dates, pipeline_dates=False, fail_on="2024-01-02", batch_dates=2)


@pytest.mark.parametrize("chunks", [[1, 1, 1, 1, 20, 20, 20]], ids=["sparse-then-dense"])
def test_dense_dates_are_written_at_once_and_prepared_one_ahead(run_ingest, monkeypatch, chunks):
    """A date over the budget writes alone, straight away, and the look-ahead weighs dates before
    preparing them, so even after a run of sparse dates a dense run holds no more prepared dates
    than writing one date per commit: the date after next is not loaded until the first dense date
    has been written.
    """
    per_date = iter(chunks)
    one_chunk = SimpleNamespace(y0=0, y1=SIZE, x0=0, x1=SIZE)
    monkeypatch.setattr(s2_roi, "windows_for_date", lambda *_a, **_k: [one_chunk] * next(per_date))
    dates = {f"2024-01-{d:02d}": True for d in range(1, len(chunks) + 1)}
    run = run_ingest(dates, pipeline_dates=True, batch_dates=None, write_s=0.03)
    assert run.written == list(dates)
    first_dense = chunks.index(20)
    order = list(dates)
    assert run.load_started[order[first_dense + 2]] >= run.write_ended[order[first_dense]]


@pytest.mark.parametrize(
    ("chunks", "budget", "sizes"),
    [
        ([20, 1, 1], None, [1, 2]),  # no budget passed: one worker's budget, so a dense date writes alone
        ([1, 0, 1, 1, 1, 1], None, [4, 1]),  # a date reaching no live window rides along without a slot
        ([1, 1, 1, 1, 1], 10, [4, 1]),  # sparse dates fill a batch to the cap
        ([2, 2, 3, 1, 1], 5, [2, 3]),  # a date that would cross the budget closes the batch first
        ([1, 9, 1, 1], 5, [1, 1, 2]),  # a date over the budget on its own writes alone
    ],
)
def test_a_batch_holds_sparse_dates_up_to_its_chunk_budget(run_ingest, monkeypatch, caplog, chunks, budget, sizes):
    """Batching pays for sparse writes only, so a batch is sized by the chunks each date writes."""
    per_date = iter(chunks)
    one_chunk = SimpleNamespace(y0=0, y1=SIZE, x0=0, x1=SIZE)
    monkeypatch.setattr(s2_roi, "windows_for_date", lambda *_a, **_k: [one_chunk] * next(per_date))
    dates = {f"2024-01-{d:02d}": True for d in range(1, len(chunks) + 1)}
    log = logging.getLogger("s2-batch-budget-test")
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger=log.name):
        run = run_ingest(dates, pipeline_dates=True, batch_dates=None, batch_chunk_budget=budget, log=log, write_s=0.1)
    elapsed = time.monotonic() - started
    assert [int(n) for n in re.findall(r"Batch timings .* n=(\d+):", caplog.text)] == sizes
    # `total` is wall clock between commits: each covers its own write, and together they fit the run.
    timings = [
        tuple(map(float, t)) for t in re.findall(r"Batch timings .* write=([\d.]+)s .* total=([\d.]+)s", caplog.text)
    ]
    assert all(total >= write >= 0.1 for write, total in timings)
    assert max(run.write_ended.values()) - started - 0.2 <= sum(t for _, t in timings) <= elapsed + 0.2
    assert run.written == [d for d, c in zip(dates, chunks, strict=True) if c]  # a windowless date writes nothing


# ---------------------------------------------------------------------------
# The recovery ladder must cover every read, and carry its own baselines.
# ---------------------------------------------------------------------------


def test_the_baseline_map_is_derived_from_the_items_being_loaded(run_ingest, monkeypatch):
    """Sentinel-2's reflectance offset is keyed on the processing baseline, so the map
    handed to the loader decides the pixel values.

    It used to be built once per query, over the UNPRUNED catalogue, and never rebuilt
    when a read failure stepped down to an older copy — so it could name the baseline of
    a copy the loader never opened. Duplicate copies straddle the offset threshold, which
    is what makes that shift the whole date silently rather than harmlessly. Deriving it
    per preparation, from that preparation's own items, is what makes the two agree by
    construction rather than by coincidence.
    """
    calls: list[list[str]] = []
    real = s2_roi.extract_baselines

    def recording(items):
        calls.append([it.datetime.strftime("%Y-%m-%d") for it in items])
        return real(items)

    monkeypatch.setattr(s2_roi, "extract_baselines", recording)
    run_ingest({"2024-01-01": True, "2024-01-02": True}, pipeline_dates=False)

    # Once per date, over that date's items alone — never over the whole query.
    assert calls == [["2024-01-01"], ["2024-01-02"]]


def test_a_coverage_gate_read_failure_reaches_the_duplicate_ladder(run_ingest, monkeypatch, caplog):
    """The gate is the first compute of a date, so an unreadable object fails THERE —
    one stage before the write, which is where the fallback ladder lives.

    Raising out of preparation carried the failure past the ladder and out of the leg, so
    one bad preferred copy stranded the whole zone-year and did so identically on every
    retry. The date must instead be given up on its own, and recorded.
    """

    def gate_cannot_read(*_a, **_k):
        raise RuntimeError("rasterio.errors.WarpOperationError: Chunk and warp failed: ZIPDecode error")

    monkeypatch.setattr(s2_roi, "_coverage_from_scl", gate_cannot_read)
    with caplog.at_level(logging.ERROR):
        run = run_ingest({"2024-01-01": True, "2024-01-02": True}, pipeline_dates=False)

    # The leg completed rather than dying on the first date...
    assert run.result.status == "skipped"
    assert run.result.dates_filtered_coverage == 2
    # ...and the loss is recorded, not swallowed.
    assert "DATA LOSS" in caplog.text


def _missing_object_gate(*_a, **_k):
    """A coverage gate whose object is not there.

    Raises the form the Dask boundary actually delivers: a plain ``Exception`` carrying
    rasterio's repr, because tblib cannot rebuild the GDAL-backed class on the driver. A test
    raising a live rasterio error would pass against code that only handles live rasterio
    errors, which is not the code that runs.
    """
    raise Exception("RasterioIOError('ObjectNotFound: The specified key does not exist.')")


def test_a_handful_of_missing_objects_is_skipped_and_the_leg_completes(run_ingest, monkeypatch, caplog):
    """The decision this fix exists to implement: lose the date, keep the zone-year.

    An href the provider never published fails at open, so it reaches the same give-up path
    a corrupt object does. The leg must finish, record each loss durably, and accept the
    slight loss of depth. Nothing counts these skips or stops the leg over them: the condition
    is rare enough per granule that a bound would only ever fire on a fault of some other kind,
    and the store carries a durable record of every date given up either way.
    """
    monkeypatch.setattr(s2_roi, "_coverage_from_scl", _missing_object_gate)
    assessed: list[str] = []
    monkeypatch.setattr(s2_roi, "record_assessed_window", lambda path, *_a, **_k: assessed.append(path))
    dates = {"2024-01-01": True, "2024-01-02": True, "2024-01-03": True}

    with caplog.at_level(logging.ERROR):
        # Over an already-populated store, so the assessed-window record is reached: it is
        # keyed on the store holding dates, not on what this invocation wrote.
        run = run_ingest(dates, pipeline_dates=False, existing_dates={"2023-12-31"})

    assert run.result.dates_filtered_coverage == 3
    assert "DATA LOSS" in caplog.text
    # The loss is durable, so the gate downstream sees it rather than inferring a gap.
    assert assessed == ["memory://store/reflectance.zarr"]


def test_a_non_read_failure_in_preparation_still_fails_the_leg(run_ingest, monkeypatch):
    """Only an unreadable SOURCE is turned into a per-date outcome. Anything else is a
    fault in the run, and swallowing it per date would hide it behind a coverage figure.
    """

    def gate_blows_up(*_a, **_k):
        raise RuntimeError("the ROI mask is the wrong shape")

    monkeypatch.setattr(s2_roi, "_coverage_from_scl", gate_blows_up)
    with pytest.raises(RuntimeError, match="wrong shape"):
        run_ingest({"2024-01-01": True}, pipeline_dates=False)


def test_a_producer_conflict_is_isolated_to_its_own_date(run_ingest, caplog):
    """A day with no correct offset decision costs ONE day, not the whole leg.

    A refusal is deterministic and belongs to a single day, so propagating it failed the leg,
    and every retry of the leg then reached the same day and died the same way. Measured on the
    live catalogue for zone 01N: 26 of 60 days in early 2024 refuse, which made that cell
    unfillable rather than merely incomplete.
    """
    with caplog.at_level(logging.WARNING):
        run = run_ingest(
            {"2024-01-01": True},
            pipeline_dates=False,
            load_raises=HeterogeneousProducerError(
                "2024-01-01: fuses a raw item owed the offset correction with an already harmonised one"
            ),
        )

    # The leg COMPLETED — that is the change. Reaching this line at all is the assertion.
    #
    # And it is accounted under its OWN reason. The coverage counter's contract is the SCL gate, so
    # folding a metadata refusal into it reported a run that lost most of a year to the catalogue
    # as ordinary coverage filtering.
    assert run.result.dates_refused_producer_conflict == 1
    assert run.result.dates_filtered_coverage == 0, "a refusal is not a coverage rejection"
    assert "no single offset decision fits the day" in caplog.text
    assert "2024-01-01" in caplog.text
    # Announced again at the end, because the per-date warning is thousands of lines back in a real
    # leg, and named as a durable record rather than only a log line.
    assert "DATA LOSS SUMMARY" in caplog.text
    assert "scope=producer-conflict" in caplog.text
    # And it is not routed onto the duplicate-copy ladder. That ladder recovers from an object
    # that will not read; this conflict is between different TILES of the day, so no other copy
    # of any one tile resolves it and stepping down would refuse identically on every rung.
    # Matched on the ladder's OWN wording, not on "DATA LOSS" — the producer-conflict summary
    # legitimately carries that prefix too, and a substring test conflated the two.
    assert "every catalogue copy" not in caplog.text


def test_an_asset_incomplete_item_reaches_the_duplicate_ladder(run_ingest, caplog):
    """A missing band is a property of the COPY, not of the day.

    Earth Search publishes asset-incomplete items, and a different reprocessing of the
    same tile-date routinely carries the full set. Returned as a plain skip, the whole
    solar day was lost with a usable copy sitting one rung down — so it is carried back
    as a read failure instead, onto the ladder an unreadable object already uses.
    """
    with caplog.at_level(logging.WARNING):
        run = run_ingest(
            {"2024-01-01": True},
            pipeline_dates=False,
            load_raises=ValueError("No such band/alias: scl"),
        )

    # The leg completed and the date is accounted for...
    assert run.result.dates_filtered_coverage == 1
    # ...but the distinguishing part is that it went through the LADDER and was recorded
    # as a loss, rather than being dropped as an ordinary skip. A plain skip logs neither
    # of these, and leaves the date indistinguishable from one the coverage gate rejected.
    assert "DATA LOSS" in caplog.text
    assert "2024-01-01" in caplog.text


RESUME_CATALOGUE = {"2018-01-24": True, "2018-05-10": True, "2018-06-05": True}
LAST_WRITTEN = "2018-05-27"


@SERIAL_ONLY
def test_a_resume_offers_nothing_at_or_before_the_newest_held_date(run_ingest, pipeline_dates):
    """The days an old gap sits in are never reached, so the fatal append cannot happen.

    2018-05-10 is absent from the axis and below the newest held date. Offering it would build a
    dataset the store then refuses, and that refusal is fatal and unrepairable — it is what left
    real stores with no remedy but deletion. Starting the day after 2018-05-27 means it is never
    queried for, never prepared, and never offered.
    """
    run = run_ingest(RESUME_CATALOGUE, pipeline_dates=pipeline_dates, existing_dates={LAST_WRITTEN})

    assert run.written == ["2018-06-05"], "only days after the newest held one are written"
    assert "2018-05-10" not in run.loaded, "and the closed day is never even read"
    assert "2018-01-24" not in run.loaded, "nor any earlier one"


@SERIAL_ONLY
def test_a_store_already_past_the_window_is_a_no_op(run_ingest, pipeline_dates):
    """Every day asked for is already closed, so nothing is searched for.

    The whole window sits at or below the newest held date, so the resumed start passes the end
    and there is no range left to query. The leg still finishes, and still reports a skip.
    """
    run = run_ingest(
        {"2018-05-10": True},
        pipeline_dates=pipeline_dates,
        existing_dates={"2018-05-27"},
    )

    assert run.written == []
    assert run.loaded == [], "nothing was queried, let alone read"
    assert run.result.status == "skipped"


@SERIAL_ONLY
def test_a_no_op_resume_still_repairs_the_assessed_window(monkeypatch, run_ingest, pipeline_dates):
    """Writing that record is what a resume over a complete store exists to do.

    A leg interrupted between its last date commit and the assessed-window write leaves every
    date present and the attribute absent. Returning as soon as there is nothing left to ingest
    would skip the repair on that retry and on every retry after it, and the coverage gate would
    read a legitimately empty month as an unexplained gap forever.
    """
    recorded: list[tuple] = []
    monkeypatch.setattr(s2_roi, "record_assessed_window", lambda *a, **_k: recorded.append(a))

    run = run_ingest(
        {"2018-05-10": True},
        pipeline_dates=pipeline_dates,
        existing_dates={"2018-05-27"},
        start_date="2018-01-01",
        end_date="2018-05-15",
    )

    assert run.written == []
    assert run.loaded == [], "and the repair costs no query"
    assert [a[1:] for a in recorded] == [("2018-01-01", "2018-05-15")]


@SERIAL_ONLY
def test_the_assessed_window_records_the_requested_start_not_the_resumed_one(monkeypatch, run_ingest, pipeline_dates):
    """Which days this run queried is not what the store was examined over.

    ``record_assessed_window`` overwrites the attribute with the bounds it is handed, and the
    coverage gate excuses a month holding no dates only while the attribute covers it. Handing it
    the resumed start would retract the earlier leg's assessment of every month beneath the line —
    and an empty month down there would become an unexplained gap that no later run can clear,
    because no later run can write below the line either.
    """
    recorded: list[tuple] = []
    monkeypatch.setattr(s2_roi, "record_assessed_window", lambda *a, **_k: recorded.append(a))

    run = run_ingest(
        {"2018-06-05": True},
        pipeline_dates=pipeline_dates,
        existing_dates={LAST_WRITTEN},
        start_date="2018-01-01",
        end_date="2018-12-31",
    )

    assert run.written == ["2018-06-05"], "the resumed start still governs what is queried"
    assert [a[1:] for a in recorded] == [("2018-01-01", "2018-12-31")], (
        "but the record names the window that was asked for, not 2018-05-28"
    )


@SERIAL_ONLY
def test_a_window_whose_end_precedes_its_start_is_refused(run_ingest, pipeline_dates):
    """A caller error stays an error rather than becoming a successful skip.

    The resume no-op above and this share a shape, so the two are decided separately: reporting a
    misconfigured leg as complete would let it be marked done with nothing ingested.
    """
    with pytest.raises(ValueError, match="precedes start_date"):
        # The harness derives the window from the catalogue, so the bounds are passed explicitly
        # to make them reversed — which is the caller mistake this refuses.
        run_ingest(
            {"2018-06-05": True},
            pipeline_dates=pipeline_dates,
            start_date="2018-12-31",
            end_date="2018-01-01",
        )


@SERIAL_ONLY
def test_a_compact_iso_window_is_not_read_as_closed(run_ingest, pipeline_dates):
    """A window spelled `20180101` must behave exactly like one spelled `2018-01-01`.

    ``date.fromisoformat`` accepts both, but the resume compares strings, and `"20180101"` sorts
    ABOVE `"2018-12-31"` because `"0"` exceeds `"-"`. Taken as handed, the leg reads its own
    window as entirely behind its end, skips every open date in it, and reports success — the
    worst shape a bug can take here, because nothing raises and nothing is logged as lost.
    """
    run = run_ingest(
        {"2018-06-05": True},
        pipeline_dates=pipeline_dates,
        existing_dates={"2018-05-27"},
        start_date="20180101",
        end_date="2018-12-31",
    )

    assert run.written == ["2018-06-05"], "the open date is written, not skipped"
    assert run.result.status == "success"


@SERIAL_ONLY
@pytest.mark.parametrize("bad_end", ["2018-02-30", "not-a-date"])
def test_a_bound_that_is_not_a_date_is_refused(run_ingest, pipeline_dates, bad_end):
    """Every comparison a resume makes is between strings, and a string can sort without meaning.

    ``"2018-02-30"`` orders before ``"2018-05-27"``, so a store past it would take the no-op path
    and report a misconfigured leg as complete. Before this, the range builder was the only thing
    that parsed the bounds — and a leg with nothing to search for never reaches one.
    """
    with pytest.raises(ValueError):
        run_ingest(
            {"2018-06-05": True},
            pipeline_dates=pipeline_dates,
            existing_dates={"2018-05-27"},
            start_date="2018-01-01",
            end_date=bad_end,
        )


@BOTH_MODES
@pytest.mark.parametrize("batch_dates", [1, 4], ids=["per-date", "batched"])
def test_each_written_date_carries_its_own_granule_list(run_ingest, pipeline_dates, batch_dates):
    """With the record on, every write carries the list of the granules its load fused, and only its own."""
    run = run_ingest(SKIP_CHAIN, pipeline_dates=pipeline_dates, batch_dates=batch_dates, provenance=True)
    assert sorted(run.granules) == ["2024-01-01", "2024-01-05"]
    for date, granules in run.granules.items():
        assert granules is not None
        assert [g["granule_id"] for g in json.loads(granules)] == [f"S2A_T13TDE_{date.replace('-', '')}_0_L2A"]


def _copies(date: str) -> list:
    """Two copies of one image, the newer processing baseline first."""
    copies = [fake_stac_item(date, item_id=f"S2A_T13TDE_{date.replace('-', '')}_{n}_L2A") for n in (0, 1)]
    day = date.replace("-", "")
    for copy, baseline in zip(copies, ("05.11", "05.10"), strict=True):
        copy.properties |= {
            "grid:code": "MGRS-13TDE",
            "s2:processing_baseline": baseline,
            "s2:datatake_id": f"GS2A_{day}T100000_000001_N{baseline}",
            "s2:datastrip_id": f"S2A_OPER_MSI_L2A_DS_TEST_{day}T120000_S{day}T100001_N{baseline}",
        }
    return copies


@pytest.mark.parametrize("newer_unreadable", [False, True], ids=["duplicate", "unreadable"])
def test_a_dropped_copy_is_listed_with_its_reason(run_ingest, monkeypatch, newer_unreadable):
    """The losing duplicate, or the copy that would not read and was replaced, follows the fused one."""
    newer, older = _copies("2024-01-01")
    if newer_unreadable:
        real = s2_roi._coverage_from_scl

        def newer_will_not_read(*args, **kwargs):
            return _missing_object_gate() if FUSION_POSITION in newer.properties else real(*args, **kwargs)

        monkeypatch.setattr(s2_roi, "_coverage_from_scl", newer_will_not_read)
    run = run_ingest({"2024-01-01": True}, pipeline_dates=False, provenance=True, catalogue=[newer, older])
    listed = [(g["granule_id"], g["status"], g["stepped_down"]) for g in json.loads(run.granules["2024-01-01"])]
    if newer_unreadable:
        assert listed == [(older.id, "fused", True), (newer.id, "unreadable", False)]
    else:
        assert listed == [(newer.id, "fused", False), (older.id, "duplicate", False)]


@BOTH_MODES
def test_a_day_the_gate_drops_is_listed_once_the_mosaic_exists(run_ingest, monkeypatch, pipeline_dates):
    """Each gate-failed day is committed with its granules marked low coverage; none waits past the first write."""
    committed: dict[str, list] = {}
    monkeypatch.setattr(
        provenance,
        "record_skipped_days",
        lambda _store, lists, **_k: committed.update({d: json.loads(g) for d, g in lists.items()}),
    )
    run_ingest(SKIP_CHAIN, pipeline_dates=pipeline_dates, provenance=True)
    assert sorted(committed) == ["2024-01-02", "2024-01-03", "2024-01-04"]
    assert all([g["status"] for g in listed] == ["low_coverage"] for listed in committed.values())


@pytest.mark.parametrize("way", ["producer-conflict", "unreadable", "fallback-fails-coverage"])
def test_every_way_of_giving_up_a_day_lists_it(run_ingest, monkeypatch, way):
    """Each path that gives a day up commits its copies once, each under the reason it had.

    Over a store that already holds a date, so each list commits as the day is given up.
    """
    committed: list[dict] = []
    monkeypatch.setattr(
        provenance,
        "record_skipped_days",
        lambda _store, lists, **_k: committed.append({d: json.loads(g) for d, g in lists.items()}),
    )
    newer, older = _copies("2024-01-01")
    kwargs: dict = {"catalogue": [newer, older]}
    if way == "producer-conflict":
        kwargs["load_raises"] = HeterogeneousProducerError("2024-01-01: no single offset decision fits")
    else:
        # The newer copy will not read; the older, if offered, reads and fails the gate.
        def gate(*_a, **_k):
            return (
                _missing_object_gate() if way == "unreadable" or FUSION_POSITION in newer.properties else (False, None)
            )

        monkeypatch.setattr(s2_roi, "_coverage_from_scl", gate)
    run_ingest({"2024-01-01": True}, pipeline_dates=False, provenance=True, existing_dates={"2023-12-31"}, **kwargs)
    listed = [[(g["granule_id"], g["status"]) for g in day] for commit in committed for day in commit.values()]
    assert listed == [
        {
            "producer-conflict": [(newer.id, "producer_conflict"), (older.id, "duplicate")],
            "unreadable": [(newer.id, "unreadable"), (older.id, "unreadable")],
            "fallback-fails-coverage": [(newer.id, "unreadable"), (older.id, "low_coverage")],
        }[way]
    ]


def test_with_the_record_off_no_write_carries_a_list(run_ingest):
    run = run_ingest(SKIP_CHAIN, pipeline_dates=False)
    assert run.granules == {"2024-01-01": None, "2024-01-05": None}


def test_batch_dates_validation_rejects_bad_combinations(tmp_path) -> None:
    """The refusals fire before any cluster or store work."""
    kwargs = dict(
        roi_zarr_path=str(tmp_path / "roi.zarr"),
        start_date="2024-01-01",
        end_date="2024-01-02",
        store_path=str(tmp_path / "s"),
        client=None,  # never reached: validation refuses first
    )
    with pytest.raises(ValueError, match="batch_dates must be >= 1"):
        s2_roi.ingest_s2_roi_reflectance(**kwargs, batch_dates=0)

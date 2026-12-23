"""ingest_zone_year flow: ocean-skip, marker-skip, dispatch, verify-gate.

The flow body is orchestration (arun_deployment); tests call it via ``.fn`` with
every external touchpoint mocked, so no Prefect engine, Dask cluster, or S3 runs.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import zarr
from prefect.client.schemas.objects import State
from prefect.states import StateType, exception_to_failed_state
from pystac_client.exceptions import APIError
from urllib3.exceptions import ResponseError

import tessera_embeddings.orchestration.prefect.flows.ingest_zone_year as mod
from tessera_embeddings.config.paths import BucketPaths
from tessera_embeddings.errors import ConfigMismatchError, InsufficientCoverageError, NonMonotonicDateError
from tessera_embeddings.ingest import land_mask
from tessera_embeddings.ingest.catalogue_refusal import (
    CatalogueQueryError,
    CatalogueRequest,
    classify_refusal,
)
from tessera_embeddings.storage.update import UpdatePlan

_PATHS = BucketPaths(inputs="s3://in", outputs="s3://out")


@pytest.fixture(autouse=True)
def waited(monkeypatch):
    """Record the leg-retry backoff instead of serving it.

    The legs retry on their own schedule now, with a real ``asyncio.sleep`` between attempts, and
    the retry paths here are exercised heavily — served literally, this file took ten minutes.
    Autouse rather than opt-in because a test that forgets it does not fail, it just quietly costs
    minutes, which is how a suite stops being run. The recorded delays are asserted on by the tests
    about the backoff itself, so the schedule is still checked; only the waiting is skipped.

    It still YIELDS to the event loop, which is not a detail: a real backoff lets the sibling legs
    run while one is waiting, and a stub that returns without suspending serialises them instead —
    each leg would run to completion before the next started, so nothing that depends on the legs
    interleaving could be tested at all.
    """
    seen: list[float] = []
    real_sleep = mod.asyncio.sleep
    real_wait_for = mod.asyncio.wait_for

    async def fake_sleep(seconds, *args, **kwargs):
        seen.append(seconds)
        await real_sleep(0)

    async def fake_wait_for(awaitable, timeout=None, **kwargs):
        """The first-dispatch stagger waits HERE, not in ``sleep``, so intercept both.

        It races the offset against the doomed gate rather than sleeping through it, which put a
        real multi-minute wait back into every flow invocation — the exact cost this fixture's
        docstring was written about, reintroduced by a change that moved the wait to a different
        primitive. Patching only ``sleep`` also left ``seen`` empty, so the test asserting the
        stagger is on by default had nothing to assert against.

        The RACE is preserved and only the wall clock is collapsed: a cell already doomed still
        returns immediately, and a viable one still takes the timeout path.
        """
        if timeout is not None:
            seen.append(timeout)
            timeout = 0.01
        return await real_wait_for(awaitable, timeout=timeout, **kwargs)

    monkeypatch.setattr(mod.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(mod.asyncio, "wait_for", fake_wait_for)
    return seen


def _completed_run(rid: str = "r") -> SimpleNamespace:
    return SimpleNamespace(id=rid, state=SimpleNamespace(type=StateType.COMPLETED, name="Completed"))


#: Live chunks the fixture reports. Small enough that _scaled_max_workers lands on its
#: floor, so a test not about sizing gets a stable, uninteresting fleet.
_LIVE_CHUNKS = 4


@pytest.fixture()
def wired(monkeypatch):
    """Mock every external touchpoint; return a record of what the flow did."""
    rec: dict = {"arun": [], "markers_written": [], "manifests_checked": [], "roi_exported": [], "coverage_checked": []}

    monkeypatch.setattr(mod, "get_run_logger", lambda: logging.getLogger("test-ingest-zone-year"))
    # Credentials: the flow lazily imports this symbol; patch it on the source module.
    monkeypatch.setattr(
        "tessera_embeddings.providers.aws.credentials.iam_icechunk_credentials", object(), raising=False
    )

    async def fake_arun(dep, parameters=None, tags=None):
        rec["arun"].append((dep, parameters))
        rec.setdefault("tags", []).append(tags)
        return _completed_run()

    monkeypatch.setattr(mod, "arun_deployment", fake_arun)
    monkeypatch.setattr(mod, "export_zone_roi", lambda z, **kw: rec["roi_exported"].append((z, kw)))
    monkeypatch.setattr(mod, "check_time_window_coverage", lambda *a, **k: rec["coverage_checked"].append((a, k)))
    monkeypatch.setattr(mod, "_write_ingest_marker", lambda store, fp, **kw: rec["markers_written"].append(store))
    # Reads each store's existing manifest — an external touchpoint like the marker write,
    # and the one gate a zero-append resume has. A test about it overrides this itself.
    monkeypatch.setattr(
        mod, "_assert_store_manifest_matches", lambda store, **kw: rec["manifests_checked"].append(store)
    )
    # Fingerprint inputs: coverage sha + orbit resolution ("ascending" resolves to
    # itself without probing, so _resolved_stores is deterministic in tests).
    monkeypatch.setattr(mod, "_coverage_sha", lambda *a, **k: "cov-sha-1")
    monkeypatch.setattr(mod, "resolve_s1_orbit", lambda mosaic_base, orbit, **k: orbit)
    # Fleet sizing reads the zone's live chunk count on EVERY run now that cropping is
    # unconditional, so it is an external touchpoint like the rest. A test that cares about
    # the resulting worker count overrides this in its own body.
    monkeypatch.setattr(mod, "live_chunk_count", lambda zone, **kw: _LIVE_CHUNKS)
    # A leg's progress is read from its own child store, which is an external touchpoint like the
    # rest. The default is a store that never grows, so no leg earns wall-clock budget it did not
    # ask for; a test about progress supplies its own reading.
    monkeypatch.setattr(mod, "_committed_date_count", lambda store, log, **kw: 0)
    return rec


def _run(**kwargs):
    return asyncio.run(mod.ingest_zone_year.fn(zone="33N", year=2025, paths=_PATHS, **kwargs))


def test_ocean_zone_skips_everything(wired, monkeypatch):
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: False)
    result = _run()
    assert result["status"] == "skipped_ocean"
    assert wired["arun"] == [] and wired["roi_exported"] == [] and wired["markers_written"] == []


def test_matching_markers_skip_ingest(wired, monkeypatch):
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    fp = {
        "window": ["2025-01-01", "2025-12-31"],
        "min_valid_coverage": 0.1,
        "s1_orbit": "ascending",
        "allow_partial_window": False,
        "coverage_sha256": "cov-sha-1",
        "provenance": True,
    }
    # Every candidate store exists and carries the exact fingerprint.
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (True, fp))
    result = _run(s1_orbit="ascending")
    assert result["status"] == "already_ingested"
    assert result["fingerprint"] == fp
    assert wired["arun"] == [] and wired["roi_exported"] == []


def test_an_update_ingests_only_its_shards_under_its_own_prefix(wired, monkeypatch):
    """The plan decides the mask, the shards and the date threshold; the paths are the update's own."""
    plan = UpdatePlan(name="u1", mode="holes", cells={"33N/2025": ["chunk_1_1"]}, mask_name="alt")
    monkeypatch.setattr(mod, "load_update", lambda paths, name, mask_name: plan)
    seen: dict = {}

    def live(path, zone, **kw):
        seen["mask"], seen["live_tiles"] = path, kw["tiles"]
        return True

    monkeypatch.setattr(mod, "zone_has_live_tiles", live)
    monkeypatch.setattr(mod, "_coverage_sha", lambda *a, **k: seen.setdefault("sha_tiles", k["tiles"]) and "cov")
    monkeypatch.setattr(mod, "live_chunk_count", lambda zone, **kw: seen.setdefault("count_tiles", kw["tiles"]) and 1)
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))

    result = _run(s1_orbit="ascending", update="u1")

    root = _PATHS.update_root("u1")
    tiles = frozenset({"chunk_1_1"})
    assert result["status"] == "ingested"
    assert seen == {
        "mask": _PATHS.land_mask_store("alt"),
        "live_tiles": tiles,
        "sha_tiles": tiles,
        "count_tiles": tiles,
    }
    [(_, export)] = wired["roi_exported"]
    assert (export["dest_path"], export["tiles"]) == (f"{root}/rois/2025/zone_33N.zarr", tiles)
    params = [p for _, p in wired["arun"]]
    assert all(p["store_path"] == f"{root}/mosaics/33N/2025" for p in params)
    assert next(p for p in params if "min_valid_coverage" in p)["min_valid_coverage"] == plan.min_valid_coverage
    assert all(kw["skip_coverage_check"] is True for _, kw in wired["coverage_checked"])


def test_dispatches_and_marks_on_success(wired, monkeypatch):
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))  # nothing ingested yet
    result = _run(s1_orbit="ascending", ingest_settings=mod.IngestSettings(min_valid_coverage=0.2))

    assert result["status"] == "ingested"
    # ROI synthesized once, onto the campaign's ROI path for this zone.
    assert wired["roi_exported"] and wired["roi_exported"][0][0] == "33N"
    # One S1 (ascending) + one S2 dispatch, both onto the per-year mosaic base.
    assert len(wired["arun"]) == 2
    params = [p for _, p in wired["arun"]]
    assert all(p["store_path"] == "s3://in/mosaics/33N/2025" for p in params)
    assert all(p["roi_zarr_path"] == "s3://in/rois/zarrs/zone_33N.zarr" for p in params)
    assert all(p["start_date"] == "2025-01-01" and p["end_date"] == "2025-12-31" for p in params)
    s2_params = next(p for p in params if "min_valid_coverage" in p)
    assert s2_params["min_valid_coverage"] == 0.2
    s1_params = next(p for p in params if "orbit" in p)
    assert s1_params["orbit"] == "ascending"
    # Coverage verified, then a marker on each required store (reflectance + sar_asc).
    assert wired["coverage_checked"]
    assert wired["markers_written"] == [
        "s3://in/mosaics/33N/2025/reflectance.zarr",
        "s3://in/mosaics/33N/2025/sar_ascending.zarr",
    ]
    assert wired["manifests_checked"] == wired["markers_written"]  # each marked store was checked


def test_perf_report_uri_scoped_by_cell_then_child(wired, monkeypatch):
    """The base URI is scoped by (zone, year) FIRST, then per child.

    run-global-campaign hands the same IngestSettings to every cell, so a
    base-only path would have concurrent cells racing on one report and later
    cells silently overwriting earlier ones. Radar only: a report is of a Dask cluster.
    """
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
    _run(s1_orbit="ascending", ingest_settings=mod.IngestSettings(perf_report_uri="s3://in/perf/"))

    params = [p for _, p in wired["arun"]]
    s1 = next(p for p in params if "orbit" in p)
    # zone 33N / year 2025 (see _run's defaults) separates the cells.
    assert s1["perf_report_uri"] == "s3://in/perf/33N-2025/s1-ascending.html"


def test_s3_region_threaded_through_metadata_opens(wired, monkeypatch):
    """The flow's s3_region reaches its Icechunk metadata opens — the mask liveness
    probe, ROI synthesis, and the coverage gate — so a non-default-region deployment
    reads the same stores the fill will (the campaign now forwards this region).
    """
    live_kw: dict = {}
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: live_kw.update(k) or True)
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
    _run(s1_orbit="ascending", s3_region="eu-west-1")
    assert live_kw.get("s3_region") == "eu-west-1"  # mask liveness probe
    assert wired["roi_exported"][0][1].get("s3_region") == "eu-west-1"  # ROI synthesis
    assert wired["coverage_checked"][0][1].get("s3_region") == "eu-west-1"  # coverage gate
    # The children CREATE the mosaic repos, so the region has to reach them too, or a
    # non-default-region campaign passes preflight and fails hours into the S1/S2 jobs.
    dispatched = [p for _, p in wired["arun"]]
    assert dispatched and all(p["s3_region"] == "eu-west-1" for p in dispatched), dispatched


def test_a_complete_store_under_a_different_fingerprint_raises(wired, monkeypatch):
    """A campaign holds its inputs fixed, so this means a parameter changed — not a crash.

    Neither automatic answer is defensible. Resuming would append dates admitted under one
    configuration onto dates admitted under another and stamp one fingerprint over the
    mixture; clearing would destroy a complete, correct mosaic because someone mistyped a
    window. It raises and a human decides.

    This replaces a test asserting the stores were cleared. That behaviour is what made
    every interruption re-pay a whole cell.
    """
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    stale = {
        "window": ["2025-01-01", "2025-12-31"],
        "min_valid_coverage": 0.1,
        "s1_orbit": "ascending",
        "coverage_sha256": "OLD-sha",  # != current "cov-sha-1"
    }
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (True, stale))
    with pytest.raises(ConfigMismatchError, match="different"):
        _run(s1_orbit="ascending")
    assert wired["arun"] == [], "nothing may be dispatched once the mismatch is known"


def test_coverage_failure_leaves_no_marker(wired, monkeypatch):
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))

    def _raise(*a, **k):
        raise InsufficientCoverageError("reflectance store starts at 2025-03, but window requires 2025-01")

    monkeypatch.setattr(mod, "check_time_window_coverage", _raise)
    with pytest.raises(InsufficientCoverageError):
        _run(s1_orbit="ascending")
    assert wired["markers_written"] == []  # not marked complete on a coverage gap


class TestChunkScaledWorkers:
    """Cropped cells size their legs from live chunks, not zone extent: S1 in Dask workers, S2 in
    three processes for each worker it used to get.

    The 03S incident: a 4-tile zone hit the 50-worker ceiling because the fleet
    was sized for a full-extent mosaic. With writes cropped to live windows the
    chunk count IS the work measure, so max_workers scales with it — floor keeps
    a tiny cell from starving, and the settings ceiling stays the quota cap.
    """

    def _dispatch(self, wired, monkeypatch, *, tile_live, **settings_kwargs):

        monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
        monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))

        def fake_coverage(*a, **k):
            return {"tile_live_2048": np.asarray(tile_live, dtype=bool)}

        # Two patch targets, deliberately: the flow reads the coverage sha through
        # its own namespace, while the chunk count is land_mask's function reading
        # through land_mask's. Patching only one leaves the other reaching for S3.
        monkeypatch.setattr(mod, "open_store_as_zarr_group", fake_coverage)
        monkeypatch.setattr("tessera_embeddings.ingest.land_mask.open_store_as_zarr_group", fake_coverage)
        # These tests are ABOUT the chunk count, so undo the fixture's stub of it and let
        # the real function derive it from `tile_live` above.
        monkeypatch.setattr(mod, "live_chunk_count", land_mask.live_chunk_count)
        wired["arun"].clear()  # the fixture accumulates; a test may dispatch more than once
        _run(ingest_settings=mod.IngestSettings(**settings_kwargs), s1_orbit="ascending")
        s1, s2 = (p for _, p in wired["arun"])  # dispatched S1 orbits first, then S2
        return s1["max_workers"], s2["processes"]

    def test_sparse_zone_gets_the_floor_not_the_ceiling(self, wired, monkeypatch):
        # 03S in miniature: 4 live tiles in one 4096-chunk -> 1 chunk -> floor(10).
        s1, s2 = self._dispatch(wired, monkeypatch, tile_live=[[True, True], [True, True]])
        assert s2 == 30
        # S1 takes its fraction of that, which on a tiny zone is a couple of workers. A
        # fixed S1 width would have exceeded S2's own fleet here.
        assert s1 == 2

    def test_dense_zone_is_capped_by_settings(self, wired, monkeypatch):

        tiles = np.ones((40, 40), dtype=bool)  # 400 live chunks -> 200 > cap
        s1, s2 = self._dispatch(wired, monkeypatch, tile_live=tiles, max_workers=37)
        assert s2 == 37 * 3
        assert s1 == 8  # round(37 * 0.22)

    def test_mid_zone_scales_half_worker_per_chunk(self, wired, monkeypatch):

        tiles = np.zeros((20, 20), dtype=bool)
        tiles[::2, ::2] = True  # every 2x2 tile block live -> all 100 chunks live
        s1, s2 = self._dispatch(wired, monkeypatch, tile_live=tiles, max_workers=200)
        assert s2 == 150
        assert s1 == 11

    def test_no_leg_asks_for_more_processes_than_one_box_was_measured_to_use(self, wired, monkeypatch):
        tiles = np.ones((40, 40), dtype=bool)
        _, s2 = self._dispatch(wired, monkeypatch, tile_live=tiles, max_workers=200)
        assert s2 == 288

    def test_s1_is_never_wider_than_s2_nor_below_min_workers(self, wired, monkeypatch):
        """The two clamps that keep a narrow S2 fleet from being out-sized by its S1 pair.

        A cell's duration is set by S2, so an S1 orbit wider than S2 buys nothing and holds
        quota that limits how many cells run at once.
        """
        tiles = [[True, True], [True, True]]  # smallest zone: S2 lands on the floor
        s1, s2 = self._dispatch(wired, monkeypatch, tile_live=tiles, s1_worker_fraction=1.0)
        assert s1 * 3 == s2, "fraction 1.0 must give parity, never more"
        s1, s2 = self._dispatch(wired, monkeypatch, tile_live=tiles, min_workers=6, s1_worker_fraction=0.01)
        assert s1 == 6, "a tiny fraction must still respect min_workers"


class TestChildRunsAreCancellable:
    """Cancelling this flow has to stop the S1/S2 jobs it started.

    Each is an independent deployment run, so killing this one leaves them writing
    into the mosaic prefix with their Dask fleets billing — and a retry clears and
    rebuilds that same prefix, which is the one race the recovery cannot survive.
    The campaign already sweeps ITS children by tag; that reaches this flow but
    stops there, because these grandchildren carried no tag of their own.
    """

    def test_every_child_carries_the_sweep_tag(self, wired, monkeypatch):
        """Derived from the flow-run id alone, because the hook runs in a fresh import
        after the process is killed and nothing in memory survives to tell it what
        was started.
        """
        monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
        monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
        monkeypatch.setattr(mod.flow_run_ctx, "id", "RUN123", raising=False)
        _run(s1_orbit="both")
        assert wired["tags"], "no child ingests dispatched"
        assert all(t == ["ingest-zone-year:RUN123"] for t in wired["tags"]), wired["tags"]


def test_a_rootless_store_is_resumed_rather_than_wedging_every_retry(wired, monkeypatch):
    """A repo created but crashed before its root group is committed must be REBUILT.

    `resolve_s1_orbit` re-raises GroupNotFoundError deliberately — at fill time a
    rootless SAR store must never read as an absent orbit and quietly halve the radar.
    Resolving before the clear put that raise in front of the only code that repairs
    the wreckage, so the prefix stayed wedged for every retry.
    """
    import zarr

    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    # The ascending SAR store exists but is rootless; the others were never written.
    monkeypatch.setattr(
        mod,
        "_probe_marker",
        lambda store, **kw: (True, None) if store.endswith("sar_ascending.zarr") else (False, None),
    )

    def resolve_on_a_rootless_store(mosaic_base, orbit, **k):
        # Keyed on STATE, not on call ordinality: the store stays rootless until a child
        # re-seeds it, so resolution must fail until the ingesters have been dispatched.
        if not wired["arun"]:
            raise zarr.errors.GroupNotFoundError(f"{mosaic_base}/sar_ascending.zarr")
        return orbit

    monkeypatch.setattr(mod, "resolve_s1_orbit", resolve_on_a_rootless_store)
    result = _run(s1_orbit="ascending")
    # The point of the test: the run gets PAST the probe. Orbit resolution re-raises
    # GroupNotFoundError by design, and resolving before the ingesters were dispatched put
    # that raise in front of the only code that repairs the store — every retry died there
    # and the prefix stayed wedged. It is now skipped whenever a store is incomplete.
    assert result["status"] == "ingested"
    assert wired["arun"], "the rootless store must be resumed, which means children run"


# ===========================================================================
# Automatic leg retry
# ===========================================================================


class TestLegRetryClassification:
    """Which leg failures a re-dispatch is allowed to retry.

    The polarity is the point: retry by DEFAULT, and exclude only failures that are
    deterministic in the input. A re-dispatch resumes — committed dates are skipped, not
    rewritten — so a wasted retry costs one leg's remaining work, while a missed retry
    leaves a mosaic incomplete until a human notices. That is not hypothetical: on
    2026-08-04 an expired source credential and a warp error each killed a leg hours in,
    and 35N, 12N and 53N each needed manual re-dispatch.
    """

    @pytest.mark.parametrize(
        "detail",
        [
            "ingest_s1_roi_sar (ascending): PermissionError: The provided token has expired.",
            "ingest_s2_roi_reflectance: Exception: WarpOperationError('Chunk and warp failed')",
            "ingest_s2_roi_reflectance did not complete successfully (state=Crashed)",
            # Absence words with nothing tying them to the SOURCE reader: our own destination
            # bucket speaks the same S3, so unattributed they claim nothing.
            "RuntimeError: the campaign index answered HTTP response code: 404",
        ],
    )
    def test_transient_failures_are_retried(self, detail: str) -> None:
        assert mod._is_retryable_leg_failure(detail) is True

    @pytest.mark.parametrize(
        "detail",
        [
            "InsufficientCoverageError: s1_orbit='both' but no SAR stores found under s3://...",
            "ObjectNotFound: None",
            "ValidationError: 3 validation errors for IngestSettings",
            "rejected by the calendar-year gate",
            "zone has no live tiles in the campaign coverage mask",
            # The store's time axis is append-only, so a date below its maximum is refused
            # identically on every attempt and no dispatch moves the axis.
            "NonMonotonicDateError: 2018-03-05 is older than the latest date 2018-06-20",
            # A read-failure verdict that means THIS COPY is gone. It matches no marker; the
            # read-failure taxonomy turns it down, which is the point of reusing it (the taxonomy
            # itself is tested in tests/unit/ingest/test_read_failure_verdict.py).
            "RasterioIOError: HTTP response code: 404 on /vsicurl/https://x/B08.tif",
            # A prefix holding objects but no repository fails `Repository.create` identically
            # every time: on 2026-08-18 zone 47S spent its whole budget re-reading the same twenty
            # orphaned chunk objects.
            "CorruptedStoreError: Store s3://in/mosaics/47S/2021/sar_ascending.zarr holds objects "
            "but no readable repository",
        ],
    )
    def test_deterministic_failures_are_not_retried(self, detail: str) -> None:
        assert mod._is_retryable_leg_failure(detail) is False

    def test_matching_is_case_insensitive(self) -> None:
        """The marker list is matched against exception text whose casing we do not own."""
        assert mod._is_retryable_leg_failure("insufficientcoverageerror: none") is False

    def test_an_unrecognised_failure_is_retried(self) -> None:
        """The default must be to retry: a failure nobody has classified yet is far more
        likely to be a transient one than a deterministic one, and the cost of being wrong
        in this direction is one resumable leg.
        """
        assert mod._is_retryable_leg_failure("SomeNewError: nobody has seen this before") is True


class TestLegFailureDetail:
    """The detail string that classification reads."""

    def test_a_completed_leg_yields_no_detail(self) -> None:
        run = SimpleNamespace(state=SimpleNamespace(type=StateType.COMPLETED, name="Completed"))
        assert mod._leg_failure_detail(run, "s2") is None

    def test_an_exception_result_is_reported_verbatim(self) -> None:
        detail = mod._leg_failure_detail(RuntimeError("dispatch blew up"), "s2")
        assert detail is not None
        assert "dispatch blew up" in detail
        assert detail.startswith("s2:")

    def test_the_state_message_is_included_not_just_the_name(self) -> None:
        """Classification needs the exception text; the state NAME ("Failed") carries none.

        This is what lets an expired-credential failure be told apart from a coverage gate.
        """
        run = SimpleNamespace(
            state=SimpleNamespace(
                type=StateType.FAILED,
                name="Failed",
                message="PermissionError: The provided token has expired.",
            )
        )
        detail = mod._leg_failure_detail(run, "s1 (ascending)")
        assert detail is not None
        assert "token has expired" in detail
        assert mod._is_retryable_leg_failure(detail) is True


class TestTheLegStaggerDecorrelatesTheColdStart:
    """Every cell starts at once and each leg then spends about as long provisioning, so the
    fleet reaches the catalogue in phase and a source can refuse the instantaneous rate even
    though it serves each request happily on its own. The offset breaks that phase alignment.
    """

    def test_offsets_are_deterministic_spread_and_inside_the_window(self) -> None:
        """Deterministic so it is assertable at all; spread so the fleet is not still in phase.

        `random` would be neither, and randomness drawn inside a worker is not reproducible
        even in principle.
        """
        legs = [(f"{z}N", 2017, label) for z in range(10, 40) for label in ("s2", "s1-asc", "s1-desc")]
        offsets = [mod._leg_stagger_s(*leg, 600) for leg in legs]

        assert offsets == [mod._leg_stagger_s(*leg, 600) for leg in legs], "must not vary run to run"
        assert all(0 <= o < 600 for o in offsets)
        assert len(set(offsets)) > 0.95 * len(offsets), "near-collisions would leave the fleet in phase"
        # Spread over the whole window, not bunched in one part of it: a stagger that puts
        # every leg in the first minute of a ten-minute window has not staggered anything.
        assert min(offsets) < 60 and max(offsets) > 540
        assert 240 < sum(offsets) / len(offsets) < 360

    def test_a_zero_window_turns_it_off(self) -> None:
        assert mod._leg_stagger_s("33N", 2017, "s2", 0) == 0.0

    def test_it_is_on_by_default_and_only_delays_the_first_dispatch(self, wired, monkeypatch, waited) -> None:
        """A default nobody sets has never run, so it must ship enabled.

        And it must be paid ONCE per leg: a retry is already spread by the retry backoff and by
        whenever the failure landed, so staggering it again would only add latency.
        """
        from tessera_embeddings.config.ingest import IngestSettings

        assert IngestSettings().leg_stagger_window_s > 0

        monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
        monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
        _run(s1_orbit="ascending", ingest_settings=IngestSettings(leg_stagger_window_s=600))

        # One offset per leg (optical + one orbit) and nothing else: no retries happened, and
        # the retry backoff is the only other thing in this flow that sleeps.
        assert sorted(waited) == sorted(
            mod._leg_stagger_s("33N", 2025, label, 600)
            for label in ("ingest_s1_roi_sar (ascending)", "ingest_s2_roi_reflectance")
        )


def test_a_terminal_leg_failure_is_not_forgotten_when_a_sibling_retries(wired, monkeypatch):
    """A leg that can never succeed must fail the flow even if its siblings recover.

    ``errors`` is rebuilt each attempt and only retryable legs are re-dispatched, so
    retrying around a terminal failure used to erase it. For ``s1_orbit="both"`` that
    is silent data loss: the surviving orbit resolves, passes the coverage gate, and
    gets stamped with a "both" marker, after which every later run reads the marker
    and skips the cell — half its radar gone for good.
    """
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
    dispatched: list[str] = []

    async def fake_arun(dep, parameters=None, tags=None):
        orbit = parameters.get("orbit")
        dispatched.append(str(orbit))
        if orbit == "ascending":
            # Not retryable: the deployment itself is missing.
            return SimpleNamespace(
                id="r",
                state=SimpleNamespace(
                    type=StateType.FAILED, name="Failed", message="ObjectNotFound: no such deployment"
                ),
            )
        if orbit == "descending":
            return SimpleNamespace(
                id="r",
                state=SimpleNamespace(
                    type=StateType.FAILED, name="Failed", message="PermissionError: The provided token has expired."
                ),
            )
        return _completed_run()

    monkeypatch.setattr(mod, "arun_deployment", fake_arun)

    with pytest.raises(RuntimeError, match="ObjectNotFound"):
        # Stagger off, so all three legs reach their FIRST dispatch and the assertion below is
        # about retrying. With it on, the terminal failure lands while the siblings are still
        # waiting out their offsets and the `doomed` gate stops them ever dispatching — which is
        # the point of that gate, and is covered by its own test.
        _run(
            s1_orbit="both",
            ingest_settings=mod.IngestSettings(max_leg_attempts=3, leg_stagger_window_s=0),
        )

    # Aborted on the first attempt rather than retrying the recoverable legs around a
    # failure that a re-dispatch cannot fix.
    assert sorted(dispatched) == ["None", "ascending", "descending"]  # one dispatch each, no retry
    assert wired["markers_written"] == []  # and nothing was marked complete


def _refusal_detail(status: int, page: int) -> str:
    """A leg failure detail carrying a real catalogue-refusal token.

    Classified by the production classifier from urllib3's OWN cause template, so the
    token under test is the one the ingest would emit rather than one written here. Only
    the status and the page vary: the status is what the upstream said about itself, the
    page is what was asked — which is exactly the contrast these tests turn on.
    """
    cause = APIError(
        "HTTPSConnectionPool(host='earth-search.example', port=443): Max retries exceeded with url: "
        f"/v1/search (Caused by ResponseError({ResponseError.SPECIFIC_ERROR.format(status_code=status)!r}))"
    )
    request = CatalogueRequest("sentinel-2-l2a", "2025-01-01/2025-12-31", "bbox=1.0000,2.0000,3.0000,4.0000", page)
    error = CatalogueQueryError(request, classify_refusal(cause), cause)
    return f"Flow run encountered an exception: {error}"


class TestCatalogueRefusalSpendsTheBudgetDifferently:
    """A source that cannot answer must not be given the patience meant for a busy one.

    Both refusals reach the leg as ordinary failure text, and the default polarity retries
    everything not deterministic in the input. A refusal that repeats identically IS
    deterministic in the input — the same request, refused the same way, through an already
    exhausted HTTP retry ladder — so the remaining attempts can only buy another copy of
    the same answer, each at the price of a fleet. A refusal that repeats because the
    source is busy is the opposite case and must keep every attempt.
    """

    @staticmethod
    def _dispatch_counting(monkeypatch, details: list[str]) -> list[str]:
        """Fail the optical leg with ``details`` in order; complete the radar leg."""
        monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
        monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
        dispatched: list[str] = []
        remaining = list(details)

        async def fake_arun(dep, parameters=None, tags=None):
            leg = parameters.get("orbit") or "s2"
            dispatched.append(leg)
            if leg != "s2":
                return _completed_run()
            message = remaining.pop(0) if remaining else details[-1]
            return SimpleNamespace(id="r", state=SimpleNamespace(type=StateType.FAILED, name="Failed", message=message))

        monkeypatch.setattr(mod, "arun_deployment", fake_arun)
        return dispatched

    def test_a_repeated_upstream_refusal_stops_spending_attempts(self, wired, monkeypatch):
        """The identical request refused the identical way twice ends the loop.

        Two attempts, not three: the second is what earns the evidence, and every attempt
        after it is a fleet spent re-asking a question already answered.
        """
        dispatched = self._dispatch_counting(monkeypatch, [_refusal_detail(502, page=2)] * 3)

        with pytest.raises(RuntimeError, match="CATALOGUE_REFUSAL"):
            _run(s1_orbit="ascending", ingest_settings=mod.IngestSettings(max_leg_attempts=3))

        assert dispatched.count("s2") == 2, "the third attempt was spent on a request already refused twice"
        assert wired["markers_written"] == []

    def test_a_repeated_load_refusal_keeps_every_attempt(self, wired, monkeypatch):
        """A source naming itself as the constraint is what expansive retry is FOR.

        The repeat here is evidence for patience, not against it: refusing the cell would
        lose coverage the source would have served once it recovered.
        """
        dispatched = self._dispatch_counting(monkeypatch, [_refusal_detail(503, page=2)] * 3)

        with pytest.raises(RuntimeError, match="CATALOGUE_REFUSAL"):
            _run(s1_orbit="ascending", ingest_settings=mod.IngestSettings(max_leg_attempts=3))

        assert dispatched.count("s2") == 3, "a busy source must keep its whole attempt budget"

    def test_a_refusal_of_a_different_request_is_not_a_repeat(self, wired, monkeypatch):
        """Progress through the catalogue must not read as a stuck query.

        A leg that fails further into the window each attempt is making progress, and the
        request that failed is a different request — so nothing has been shown to be
        deterministic and the budget stands.
        """
        details = [_refusal_detail(502, page=2), _refusal_detail(502, page=5), _refusal_detail(502, page=9)]
        dispatched = self._dispatch_counting(monkeypatch, details)

        with pytest.raises(RuntimeError, match="CATALOGUE_REFUSAL"):
            _run(s1_orbit="ascending", ingest_settings=mod.IngestSettings(max_leg_attempts=3))

        assert dispatched.count("s2") == 3


class _ManualClock:
    """A ``monotonic()`` stand-in the test advances by hand — no sleeping in tests."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


#: A leg failure the classifier calls transient, so only the clock can stop its retries.
_TRANSIENT_DETAIL = "PermissionError: The provided token has expired."


class TestWallClockBoundsTheDecisionToStartAnotherAttempt:
    """Elapsed time gets a bound, and it binds exactly one thing: starting another attempt.

    Every layer of the retry stack counts attempts and none reads a clock, so expansive
    backoff — the right policy for a source refusing reads under load — had no limit on
    how long one cell could quietly consume. The bound must not defeat the policy it
    serves: a leg that is RUNNING is never measured against it, a leg that fails inside
    the deadline keeps its remaining attempts, and a load refusal keeps the patience the
    campaign promised it. Only the decision to re-dispatch after the deadline is refused —
    and the cell then fails back to the campaign work list, where a later dispatch resumes
    from the dates already committed, so the price is latency rather than work.
    """

    @staticmethod
    def _dispatch_with_clock(monkeypatch, *, details: list[str] | None, leg_duration: float):
        """Drive the leg loop against a hand-advanced clock.

        The optical leg 'runs' for ``leg_duration`` fake seconds per attempt — the clock
        advances while the leg is in flight, which is where real time is spent — then
        fails with the next entry of ``details``, or completes when ``details`` is None.
        The radar leg completes immediately. Returns ``(dispatched, clock)``.
        """
        monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
        monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
        clock = _ManualClock()
        monkeypatch.setattr(mod, "monotonic", clock)
        dispatched: list[str] = []
        remaining = list(details or [])

        async def fake_arun(dep, parameters=None, tags=None):
            leg = parameters.get("orbit") or "s2"
            dispatched.append(leg)
            if leg != "s2":
                return _completed_run()
            clock.now += leg_duration
            if details is None:
                return _completed_run()
            message = remaining.pop(0) if remaining else details[-1]
            return SimpleNamespace(id="r", state=SimpleNamespace(type=StateType.FAILED, name="Failed", message=message))

        monkeypatch.setattr(mod, "arun_deployment", fake_arun)
        return dispatched, clock

    def test_a_passed_deadline_refuses_the_next_attempt(self, wired, monkeypatch):
        """Once the deadline has passed, remaining attempts are refused, not spent.

        One dispatch, not three: the first attempt consumed the whole budget's worth of
        wall clock, so re-dispatching would be patience without a limit — the exact shape
        the bound exists to remove. The failure still raises, so the cell goes back to
        the campaign work list rather than quietly succeeding at nothing.
        """
        dispatched, _ = self._dispatch_with_clock(monkeypatch, details=[_TRANSIENT_DETAIL] * 3, leg_duration=1000.0)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(
                s1_orbit="ascending",
                ingest_settings=mod.IngestSettings(max_leg_attempts=3, max_leg_wall_clock_s=500),
            )

        assert dispatched.count("s2") == 1, "the deadline had passed, so no further attempt may start"
        assert wired["markers_written"] == []

    def test_a_failure_inside_the_deadline_keeps_its_remaining_attempts(self, wired, monkeypatch):
        """The bound must not make the system give up early.

        Identical failures, identical clock — only the deadline is generous — and every
        configured attempt is spent. The bound is a ceiling on patience, not a discount
        of it.
        """
        dispatched, _ = self._dispatch_with_clock(monkeypatch, details=[_TRANSIENT_DETAIL] * 3, leg_duration=1000.0)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(
                s1_orbit="ascending",
                ingest_settings=mod.IngestSettings(max_leg_attempts=3, max_leg_wall_clock_s=1_000_000),
            )

        assert dispatched.count("s2") == 3, "inside the deadline the attempt budget is untouched"

    def test_a_slow_but_succeeding_leg_is_never_interrupted(self, wired, monkeypatch):
        """The deadline gates re-dispatch decisions, not running legs.

        The leg blows straight through the deadline while in flight and then succeeds —
        and the run completes and marks, because success is read before any clock is.
        A bound that failed this cell would have turned a slow catalogue into lost
        coverage, which is the policy defeat the placement exists to prevent.
        """
        dispatched, clock = self._dispatch_with_clock(monkeypatch, details=None, leg_duration=1000.0)

        result = _run(
            s1_orbit="ascending",
            ingest_settings=mod.IngestSettings(max_leg_attempts=3, max_leg_wall_clock_s=500),
        )

        assert clock.now > 500, "the scenario requires the deadline to pass while the leg runs"
        assert result["status"] == "ingested"
        assert dispatched.count("s2") == 1
        assert wired["markers_written"], "the slow leg's work must be marked complete, not discarded"


def test_the_manifest_is_checked_before_any_marker_is_stamped(wired, monkeypatch):
    """A resume that appends NOTHING has had no manifest check at all.

    The ingest's append path validates on every batch, which is what makes resuming an
    interrupted store safe. But an attempt that wrote every date and crashed before its
    marker leaves a store the next run adopts as unmarked; the child legs then skip every
    date as already present and write nothing, so the append check never fires — and the
    marker gets stamped over a mosaic built under a different mask, threshold or ingest
    code. Every later run then reads that marker and skips the cell.
    """
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (True, None))  # unmarked = resume
    order: list[tuple[str, str]] = []
    monkeypatch.setattr(mod, "_assert_store_manifest_matches", lambda s, **kw: order.append(("check", s)))
    monkeypatch.setattr(mod, "_write_ingest_marker", lambda s, fp, **kw: order.append(("mark", s)))

    _run(s1_orbit="ascending")

    # Every store checked, and every check before every mark: a disagreement on the last
    # store must not leave the earlier ones already marked.
    assert [s for kind, s in order if kind == "check"] == [s for kind, s in order if kind == "mark"]
    assert [kind for kind, _ in order] == ["check", "check", "mark", "mark"]


def test_a_manifest_disagreement_stops_the_marker(wired, monkeypatch):
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (True, None))

    def refuse(store, **kw):
        raise ConfigMismatchError(f"{store}: coverage_sha256 changed")

    monkeypatch.setattr(mod, "_assert_store_manifest_matches", refuse)
    with pytest.raises(ConfigMismatchError, match="coverage_sha256"):
        _run(s1_orbit="ascending")
    assert wired["markers_written"] == []


class TestTheMarkerCheckExpectsWhatTheLegWrote:
    """The check before marking builds each store's expected manifest as its leg does.

    The optical store's comes from the leg's own builder, so a store this code wrote passes and a
    store recording no Sentinel-2 source is refused, as an append to it would be. The SAR legs
    apply no admission threshold and read no Sentinel-2 source, so expecting either would fail
    every radar store.
    """

    _WINDOW = ("2024-01-01", "2024-12-31")
    _SETTINGS = mod.IngestSettings(min_valid_coverage=0.25, provenance=False)

    def _check(self, tmp_path, monkeypatch, store: str, stored: dict) -> None:
        monkeypatch.setattr(
            mod, "open_store_as_zarr_group", lambda *a, **k: SimpleNamespace(attrs={"_manifest": stored})
        )
        monkeypatch.setattr(mod, "plain_zarr_storage_options", lambda *a: None)
        mod._assert_store_manifest_matches(
            store,
            roi_zarr_path=self._roi,
            window=self._WINDOW,
            ingest_settings=self._SETTINGS,
            allow_ingest_code_mismatch=False,
            get_credentials=None,
            s3_region=None,
        )

    @pytest.fixture(autouse=True)
    def _roi_store(self, tmp_path):
        self._roi = str(tmp_path / "roi.zarr")
        zarr.open_group(self._roi, mode="w")

    def _optical(self) -> dict:
        built = mod.expected_s2_manifest(self._roi, None, self._WINDOW, (None, None), None, min_valid_coverage=0.25)
        return built.to_dict()

    def test_an_optical_store_this_code_wrote_passes(self, tmp_path, monkeypatch):
        self._check(tmp_path, monkeypatch, "s3://b/m/reflectance.zarr", self._optical())

    def test_an_optical_store_recording_no_source_is_refused(self, tmp_path, monkeypatch):
        stored = {k: v for k, v in self._optical().items() if k != "s2_source"}
        with pytest.raises(ConfigMismatchError, match="s2_source"):
            self._check(tmp_path, monkeypatch, "s3://b/m/reflectance.zarr", stored)

    def test_a_radar_store_is_held_to_neither_threshold_nor_source(self, tmp_path, monkeypatch):
        stored = mod.IngestManifest.from_roi_store(self._roi).to_dict()
        self._check(tmp_path, monkeypatch, "s3://b/m/sar_ascending.zarr", stored)


class TestLegsRetryIndependently:
    """Each leg retries on its own schedule; the legs no longer wait for each other.

    This was a barrier — every leg joined, then the failed ones re-dispatched together — and its
    stated reason (a re-dispatch could clear the prefix while a sibling was still writing) had
    already been removed when clear-and-rebuild was replaced by resume. What it still cost was the
    cell's critical path: on 2026-08-18 zone 47S's descending leg failed one minute in and was not
    re-dispatched for an hour, because it waited on an optical leg that had another hour to run.

    Two properties have to hold together, and they pull in opposite directions: a leg must retry
    without waiting for its siblings, AND a leg that can never succeed must still stop the others
    spending attempts on a cell that cannot finish.
    """

    def test_a_leg_retries_without_waiting_for_a_slow_sibling(self, wired, monkeypatch):
        """The test the barrier could not pass: the slow leg only finishes AFTER the failing leg
        has used all three of its attempts, so a design that joins the legs each round deadlocks
        here and one that retries per leg completes.
        """
        monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
        monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
        radar_done = asyncio.Event()
        attempts = {"radar": 0}

        async def fake_arun(dep, parameters=None, tags=None):
            if (parameters.get("orbit") or "s2") == "s2":
                # Blocks until the radar leg has exhausted its attempts. Under the old barrier the
                # radar leg could not start attempt 2 until this returned, so nothing would move.
                await asyncio.wait_for(radar_done.wait(), timeout=5)
                return _completed_run()
            attempts["radar"] += 1
            if attempts["radar"] >= 3:
                radar_done.set()
            return SimpleNamespace(
                id="r",
                state=SimpleNamespace(type=StateType.FAILED, name="Failed", message=_TRANSIENT_DETAIL),
            )

        monkeypatch.setattr(mod, "arun_deployment", fake_arun)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(s1_orbit="ascending", ingest_settings=mod.IngestSettings(max_leg_attempts=3))

        assert attempts["radar"] == 3, "the radar leg spent its attempts without the sibling settling"

    def test_the_backoff_doubles_and_is_capped(self, wired, monkeypatch, waited):
        """Short and bounded. A retry resumes from the dates already committed, so waiting long
        buys nothing and idles a GPU fleet behind the mosaic; the cap keeps a late attempt from
        inheriting an exponential tail.
        """
        monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
        monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))

        async def fake_arun(dep, parameters=None, tags=None):
            if (parameters.get("orbit") or "s2") == "s2":
                return _completed_run()
            return SimpleNamespace(
                id="r",
                state=SimpleNamespace(type=StateType.FAILED, name="Failed", message=_TRANSIENT_DETAIL),
            )

        monkeypatch.setattr(mod, "arun_deployment", fake_arun)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(
                s1_orbit="ascending",
                # Stagger off: this test is about the retry SCHEDULE, and a first-dispatch
                # offset would sit in front of it as a delay this assertion does not describe.
                ingest_settings=mod.IngestSettings(max_leg_attempts=5, leg_retry_backoff_s=10, leg_stagger_window_s=0),
            )

        assert waited == [10, 20, 40, 40], "doubling from the base, capped at four times it"

    def test_a_refused_source_is_retryable_however_its_message_is_worded(self):
        """The marker list is matched as SUBSTRINGS of the whole detail, message included.

        So a refusal whose sentence happened to contain another class's marker would be classified
        unfixable and never re-dispatched — which for the one class whose remedy IS a re-dispatch
        is the worst possible verdict. Asserted against the message the code actually raises, so a
        reworded message or a newly added marker fails here rather than in a campaign.
        """
        raised = mod.ProviderRefusedReadsError(
            "[ascending] roi=zone_35N date=2024-01-02: the source provider refused this read for "
            "longer than one write may wait for it. No date is skipped and the time axis is "
            "unmoved, so a re-dispatch resumes from the dates already committed. Waiting is the "
            "remedy for this class: the cell re-dispatches this leg after a delay far longer than "
            "a write may spend, with no fleet held while it waits."
        )
        detail = f"radar: {raised!r}"
        assert mod._is_retryable_leg_failure(detail)
        assert mod.ProviderRefusedReadsError.__name__ in detail, "the long backoff keys on this name"

    def test_a_refused_source_gets_the_long_backoff_and_others_do_not(self, wired, monkeypatch, waited):
        """The two timescales, in one test because the pair is the point.

        Waiting inside a leg holds its Dask fleet idle; waiting here does not, because the failed
        leg has released it. So the patience belongs here — but only for the class that asks for
        it. A crash or an expired credential still gets the short backoff: for those a re-dispatch
        can succeed at once, and a long delay would be pure latency.
        """
        monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
        monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
        refused = f"{mod.ProviderRefusedReadsError.__name__}: the source provider refused this read"

        def _failing(detail):
            async def fake_arun(dep, parameters=None, tags=None):
                if (parameters.get("orbit") or "s2") == "s2":
                    return _completed_run()
                return SimpleNamespace(
                    id="r", state=SimpleNamespace(type=StateType.FAILED, name="Failed", message=detail)
                )

            return fake_arun

        settings = mod.IngestSettings(
            max_leg_attempts=3, leg_retry_backoff_s=10, leg_refusal_backoff_s=600, leg_stagger_window_s=0
        )

        monkeypatch.setattr(mod, "arun_deployment", _failing(refused))
        with pytest.raises(RuntimeError, match="refused this read"):
            _run(s1_orbit="ascending", ingest_settings=settings)
        assert waited == [600, 1200], "a refused source waits on the refusal schedule"

        waited.clear()
        monkeypatch.setattr(mod, "arun_deployment", _failing(_TRANSIENT_DETAIL))
        with pytest.raises(RuntimeError, match="token has expired"):
            _run(s1_orbit="ascending", ingest_settings=settings)
        assert waited == [10, 20], "every other failure keeps the short schedule"

    def test_a_leg_doomed_during_its_stagger_never_dispatches_and_is_not_a_success(self, wired, monkeypatch):
        """The stagger opened a window the gate did not cover.

        `doomed` was checked only where the loop decides to start ANOTHER attempt, which was
        every decision to start work while the first attempt began immediately. A leg that
        waits out an offset can wake into a cell a sibling has already doomed, and provisioning
        a Dask fleet for it delays the cell's failure report by however long that child runs.

        Its detail must not be None either: None is this function's "the leg ran", so a leg
        that never dispatched would be gathered as a success.
        """
        monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
        monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
        dispatched: list[str] = []
        cell_is_doomed = asyncio.Event()

        async def fake_arun(dep, parameters=None, tags=None):
            dispatched.append(parameters.get("orbit") or "s2")
            cell_is_doomed.set()
            # Terminal: no re-dispatch can register a missing deployment.
            return SimpleNamespace(
                id="r",
                state=SimpleNamespace(
                    type=StateType.FAILED, name="Failed", message="ObjectNotFound: no such deployment"
                ),
            )

        # Only the radar leg staggers, and its wait outlives the optical leg's terminal failure —
        # so the race this test is about happens every run rather than on a timing accident.
        monkeypatch.setattr(mod, "_leg_stagger_s", lambda z, y, label, w: 30.0 if "s1" in label else 0.0)
        monkeypatch.setattr(mod.asyncio, "sleep", lambda *a, **k: cell_is_doomed.wait())
        monkeypatch.setattr(mod, "arun_deployment", fake_arun)

        with pytest.raises(RuntimeError, match="not dispatched") as raised:
            _run(s1_orbit="ascending", ingest_settings=mod.IngestSettings(max_leg_attempts=3))

        assert dispatched == ["s2"], "the staggered leg held a fleet for a cell that cannot succeed"
        assert "another leg of this cell failed terminally" in str(raised.value)


class TestAPermanentLegFailureSkipsTheLadder:
    """A verdict that recomputes must be reported at once, not re-dispatched.

    The ladder exists for failures a later attempt can survive. A leg that offered its store a
    date below the store's append-only maximum is not one: the identical date is refused
    identically every time, and each attempt provisions and tears down a whole Dask fleet to
    reach it. So the attempts after the first buy nothing and cost a fleet each.
    """

    def _failed_state(self, exc: BaseException) -> State:
        """The state a FAILED leg is read back with — built by Prefect, not by hand.

        Hand-written messages are how a classifier comes to match a string the runtime never
        produces. This one goes through the same call the flow engine makes, so the format under
        test is the format in production.
        """
        return asyncio.run(exception_to_failed_state(exc, message="Flow run encountered an exception:"))

    def test_the_class_name_is_what_carries_the_verdict(self) -> None:
        """Matched on a STABLE identifying substring: the exception's class name.

        Asserted by removing just that name from an otherwise identical message and watching the
        verdict flip back to retry — so a test that passed on some incidental word would fail.
        """
        exc = NonMonotonicDateError("date 2018-03-05 is older than the latest date on the axis")
        detail = mod._leg_failure_detail(SimpleNamespace(state=self._failed_state(exc)), "s2")

        assert detail is not None
        assert mod._is_retryable_leg_failure(detail) is False
        without_the_name = detail.replace(type(exc).__name__, "SomeOtherError")
        assert mod._is_retryable_leg_failure(without_the_name) is True

    def test_a_non_monotonic_date_is_dispatched_once(self, wired, monkeypatch, waited) -> None:
        """The fix, at the level it is meant to act: one fleet, not three."""
        monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
        monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
        dispatched: list[str] = []
        message = self._failed_state(
            NonMonotonicDateError("date 2018-03-05 is older than the latest date 2018-06-20")
        ).message

        async def fake_arun(dep, parameters=None, tags=None):
            leg = parameters.get("orbit") or "s2"
            dispatched.append(leg)
            if leg == "s2":
                return _completed_run()
            return SimpleNamespace(id="r", state=SimpleNamespace(type=StateType.FAILED, name="Failed", message=message))

        monkeypatch.setattr(mod, "arun_deployment", fake_arun)

        with pytest.raises(RuntimeError, match="NonMonotonicDateError"):
            _run(
                s1_orbit="ascending",
                # Stagger off: it delays a FIRST dispatch, and would both add a recorded wait
                # this assertion does not describe and doom the sibling before it ever starts.
                ingest_settings=mod.IngestSettings(max_leg_attempts=3, leg_stagger_window_s=0),
            )

        assert dispatched.count("ascending") == 1, "a date the axis cannot take was re-offered to it"
        assert waited == [], "no backoff was served, because no further attempt was scheduled"

    def test_an_unrecognised_failure_still_spends_its_attempts(self, wired, monkeypatch) -> None:
        """The polarity, asserted where it costs the most to get wrong.

        Being wrong in this direction strands the cell until a human notices it, where being
        wrong in the other wastes one resumable leg's fleet. So an exception nobody has
        classified must reach the ladder unchanged, and a permanent verdict has to be positively
        identified before it may skip anything.
        """
        monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
        monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
        dispatched: list[str] = []
        message = self._failed_state(RuntimeError("nobody has ever seen this one")).message

        async def fake_arun(dep, parameters=None, tags=None):
            leg = parameters.get("orbit") or "s2"
            dispatched.append(leg)
            if leg == "s2":
                return _completed_run()
            return SimpleNamespace(id="r", state=SimpleNamespace(type=StateType.FAILED, name="Failed", message=message))

        monkeypatch.setattr(mod, "arun_deployment", fake_arun)

        with pytest.raises(RuntimeError, match="nobody has ever seen this one"):
            _run(
                s1_orbit="ascending",
                ingest_settings=mod.IngestSettings(max_leg_attempts=3, leg_stagger_window_s=0),
            )

        assert dispatched.count("ascending") == 3, "an unclassified failure was denied its retries"


def _s2_leg_failing_every_attempt(monkeypatch, clock, *, leg_duration: float) -> list[str]:
    """The optical leg fails every attempt, consuming ``leg_duration`` of the clock each time.

    The radar legs complete. Returns the legs dispatched, in order.
    """
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
    monkeypatch.setattr(mod, "monotonic", clock)
    dispatched: list[str] = []

    async def fake_arun(dep, parameters=None, tags=None):
        leg = parameters.get("orbit") or "s2"
        dispatched.append(leg)
        if leg != "s2":
            return _completed_run()
        clock.now += leg_duration
        return SimpleNamespace(
            id="r", state=SimpleNamespace(type=StateType.FAILED, name="Failed", message=_TRANSIENT_DETAIL)
        )

    monkeypatch.setattr(mod, "arun_deployment", fake_arun)
    return dispatched


#: A leg allowed three attempts and 500 s, whose store earns 2000 s per grant of progress.
_PROGRESS_SETTINGS: dict[str, int] = {
    "max_leg_attempts": 3,
    "max_leg_wall_clock_s": 500,
    "leg_progress_extension_s": 2000,
    "leg_stagger_window_s": 0,
}


#: Sized so the SECOND rung (200 s) overruns the budget while the first (100 s) fits: two attempts
#: of 120 s leave 110 s of a 350 s budget. The progress extension is off, so the ladder is the only
#: thing deciding whether another attempt happens.
_RUNG_SETTINGS: dict[str, int] = {
    "max_leg_attempts": 3,
    "leg_retry_backoff_s": 100,
    "max_leg_wall_clock_s": 350,
    "leg_stagger_window_s": 0,
    "leg_progress_extension_s": 0,
}


class TestABackoffThatDoesNotFitDescendsTheLadder:
    """A rung longer than the remaining budget is not a reason to stop retrying.

    The leg retry escalates: each attempt waits twice what the last one did, up to a cap. When the
    rung an attempt has escalated to no longer fits the wall-clock budget, the question is which of
    the two the leg should be judged on. It used to be judged on the ESCALATION — a leg with a
    quarter of an hour of budget left, refused its next attempt because the next wait was twenty
    minutes, when the rung beneath it would have fitted with room to spare. Every attempt so denied
    was a fleet provisioned from scratch by the campaign instead.

    So the ladder descends to the longest rung that fits, and only a leg with no room for even the
    base rung is refused. Two things this deliberately is NOT. It does not change the rungs: a leg
    with budget still escalates exactly as before, which matters because the escalation has never
    been shown to be wrong — it was simply unreachable. And it does not cap the wait to the
    REMAINDER, which was tried and was wrong in an instructive way: waiting exactly what is left
    makes the next dispatch land ON the deadline every time, turning a race into a guarantee of the
    thing the budget forbids. A rung is taken only if it leaves room after it.
    """

    def test_the_shorter_rung_is_taken_rather_than_the_attempt_refused(self, wired, monkeypatch, waited):
        dispatched = _s2_leg_failing_every_attempt(monkeypatch, _ManualClock(), leg_duration=120.0)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(s1_orbit="ascending", ingest_settings=mod.IngestSettings(**_RUNG_SETTINGS))

        assert dispatched.count("s2") == 3, "the leg had budget for another attempt and must have taken it"
        assert waited == [100, 100], "the second rung did not fit, so the ladder descended to the first"

    def test_a_leg_with_budget_still_escalates(self, wired, monkeypatch, waited):
        """The control, and the reason the rungs themselves are left alone.

        The longer rung had never once been observed to fire, which reads as dead tuning until you
        notice what was refusing it. Given room, it fires — so the evidence for deleting it was
        produced by the defect, not by the rung.
        """
        dispatched = _s2_leg_failing_every_attempt(monkeypatch, _ManualClock(), leg_duration=120.0)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(
                s1_orbit="ascending",
                ingest_settings=mod.IngestSettings(**{**_RUNG_SETTINGS, "max_leg_wall_clock_s": 1_000_000}),
            )

        assert dispatched.count("s2") == 3
        assert waited == [100, 200], "with room to escalate, the ladder escalates exactly as before"

    def test_no_room_for_even_the_base_rung_is_still_terminal(self, wired, monkeypatch, waited):
        """The bound. Descending the ladder must not become descending below it.

        The base rung is the policy's own statement of how long this class of failure is worth
        waiting for; there is nothing beneath it to fall back to. A leg with less budget left than
        that has no time to both wait and start, so waiting would only delay a decision already
        made.
        """
        dispatched = _s2_leg_failing_every_attempt(monkeypatch, _ManualClock(), leg_duration=280.0)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(s1_orbit="ascending", ingest_settings=mod.IngestSettings(**_RUNG_SETTINGS))

        assert dispatched.count("s2") == 1, "70 s left and the shortest rung is 100 s — nothing fits"
        assert waited == [], "a leg that cannot wait must not wait"


class TestALegStillCommittingDatesEarnsWallClock:
    """The wall-clock deadline bounds patience, and could not tell patience from work.

    Its own reasoning says it "only ever binds on a cell already behaving pathologically". It is
    counted from the leg's first dispatch, though, so it charges a leg for the productive hours of
    every attempt that came before — and a leg that committed steadily for most of a day and then
    hit a transient failure is refused the attempt that would have resumed from those hours, on
    exactly the same terms as a leg that achieved nothing.

    So a leg whose STORE HAS GAINED DATES earns more deadline. Read from the store rather than
    inferred from the failure, because the store is ground truth on every failure class and a leg
    dies naming a date that failed rather than one it committed.

    The bound is the part that needs testing, not the allowance: three things contain it. A grant
    is a FIXED size, so a leg cannot earn a deadline proportional to how long it overran. Grants
    are limited to the number of re-dispatch decisions a leg has, which is one fewer than its
    attempts. And each one has to be paid for by dates committed since the previous grant, so a
    store that stops growing stops earning them.
    """

    @staticmethod
    def _growing_store(monkeypatch) -> list[str]:
        """Every reading of a leg's store shows one more date than the last. Records what was read."""
        seen: list[str] = []
        counts: dict[str, int] = {}

        def _count(store, log, **kw):
            seen.append(store)
            counts[store] = counts.get(store, 0) + 1
            return counts[store]

        monkeypatch.setattr(mod, "_committed_date_count", _count)
        return seen

    def test_a_leg_still_committing_dates_gets_the_attempt_the_deadline_refused(self, wired, monkeypatch):
        """The whole point: the same clock, the same failure, and a store that grew."""
        dispatched = _s2_leg_failing_every_attempt(monkeypatch, _ManualClock(), leg_duration=1000.0)
        self._growing_store(monkeypatch)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(
                s1_orbit="ascending",
                ingest_settings=mod.IngestSettings(**_PROGRESS_SETTINGS),
            )

        assert dispatched.count("s2") == 3, "a leg that is still committing dates is not the stuck one"

    def test_progress_is_credited_at_the_rung_refusal_too_not_only_the_elapsed_one(self, wired, monkeypatch):
        """The deadline refuses two ways, and progress has to be worth the same at both.

        The leg fails INSIDE its budget — 480 s of 500 — so the elapsed gate never fires. What
        refuses it is the other expression of the same deadline: 20 s left and a 30 s base rung,
        no room to wait before starting. A leg whose store grew must not lose its attempt to
        which side of the deadline its failure happened to land on.
        """
        dispatched = _s2_leg_failing_every_attempt(monkeypatch, _ManualClock(), leg_duration=480.0)
        self._growing_store(monkeypatch)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(
                s1_orbit="ascending",
                ingest_settings=mod.IngestSettings(**_PROGRESS_SETTINGS, leg_retry_backoff_s=30),
            )

        assert dispatched.count("s2") == 3, "the rung refusal must credit progress like the elapsed one"

    def test_a_leg_committing_nothing_is_refused_exactly_as_before(self, wired, monkeypatch):
        """The control, and the polarity. Only progress buys anything; the default buys nothing."""
        dispatched = _s2_leg_failing_every_attempt(monkeypatch, _ManualClock(), leg_duration=1000.0)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(
                s1_orbit="ascending",
                ingest_settings=mod.IngestSettings(**_PROGRESS_SETTINGS),
            )

        assert dispatched.count("s2") == 1, "the store never grew, so the deadline stands where it was"

    def test_the_extension_can_be_turned_off(self, wired, monkeypatch):
        """0 restores the plain deadline, growing store or not — the one lever, and it reaches 0."""
        dispatched = _s2_leg_failing_every_attempt(monkeypatch, _ManualClock(), leg_duration=1000.0)
        seen = self._growing_store(monkeypatch)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(
                s1_orbit="ascending",
                ingest_settings=mod.IngestSettings(
                    max_leg_attempts=3,
                    max_leg_wall_clock_s=500,
                    leg_progress_extension_s=0,
                    leg_stagger_window_s=0,
                ),
            )

        assert dispatched.count("s2") == 1
        assert seen == [], "turning it off must cost no store reads either"

    def test_a_store_that_grows_forever_still_stops(self, wired, monkeypatch):
        """The ceiling, which is what makes "more patient" safe to ship.

        Every reading shows progress, so every decision earns a grant — and the leg still stops.
        The grants are bounded by the number of re-dispatch decisions, and the deadline they build
        to is bounded by ``max_leg_wall_clock_s`` plus that many fixed extensions. The last attempt
        must therefore have STARTED inside that ceiling, however productive the leg claims to be.
        """
        clock = _ManualClock()
        attempts, budget, extension, leg_duration = 5, 500, 600, 600.0
        dispatched = _s2_leg_failing_every_attempt(monkeypatch, clock, leg_duration=leg_duration)
        self._growing_store(monkeypatch)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(
                s1_orbit="ascending",
                ingest_settings=mod.IngestSettings(
                    max_leg_attempts=attempts,
                    max_leg_wall_clock_s=budget,
                    leg_progress_extension_s=extension,
                    leg_retry_backoff_s=0,
                    leg_stagger_window_s=0,
                ),
            )

        ceiling = budget + (attempts - 1) * extension
        assert dispatched.count("s2") == attempts, "the attempt budget is the other bound, and still holds"
        assert clock.now - leg_duration <= ceiling, "the last attempt started past the deadline's ceiling"

    def test_a_siblings_progress_buys_this_leg_nothing(self, wired, monkeypatch):
        """The control on WHOSE progress counts, and the reason it is read per store.

        The legs write separate child stores and fail independently, so a radar orbit still
        committing dates is no evidence at all that the optical leg is. Read from the cell rather
        than from the leg, this would hand the deadline to whichever leg in the cell happened to be
        healthy — which is precisely the leg not asking for it.

        Here only the radar store grows. The optical leg must be refused on exactly the terms it
        would have been if nothing in the cell had moved.
        """
        dispatched = _s2_leg_failing_every_attempt(monkeypatch, _ManualClock(), leg_duration=1000.0)
        counts: dict[str, int] = {}

        def _only_the_sibling_grows(store, log, **kw):
            if store.endswith("reflectance.zarr"):
                return 0
            counts[store] = counts.get(store, 0) + 1
            return counts[store]

        monkeypatch.setattr(mod, "_committed_date_count", _only_the_sibling_grows)

        with pytest.raises(RuntimeError, match="token has expired"):
            _run(
                s1_orbit="ascending",
                ingest_settings=mod.IngestSettings(**_PROGRESS_SETTINGS),
            )

        assert dispatched.count("s2") == 1, "the optical leg's own store never grew"


def test_provenance_is_on_by_default_and_reaches_every_leg_and_the_fingerprint(wired, monkeypatch):
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (False, None))
    result = _run(s1_orbit="ascending", ingest_settings=mod.IngestSettings())
    assert [p["provenance"] for _, p in wired["arun"]] == [True, True]
    assert result["fingerprint"]["provenance"] is True


_PC = ("planetary-computer", "sentinel-2-l2a")
_ES = ("earth-search", "sentinel-2-l2a")


@pytest.mark.parametrize(
    "s2_sources,recorded,refused",
    [
        (None, None, False),  # names nothing: the store is not read
        ({2017: _PC}, None, False),  # names another year only
        ({2025: _PC}, list(_PC), False),  # the store holds the named source
        ({2025: _PC}, list(_ES), True),  # the store holds another source
        ({2025: _PC}, None, True),  # the store records none, so cannot be shown to match
    ],
)
def test_a_complete_store_is_held_to_a_source_the_run_names(wired, monkeypatch, s2_sources, recorded, refused):
    """A marker carries no source, so a run naming one for the window's years compares it with the
    optical store's recorded source before skipping. Nothing else in the manifest is compared.
    """
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    fp = {
        "window": ["2025-01-01", "2025-12-31"],
        "min_valid_coverage": 0.1,
        "s1_orbit": "ascending",
        "allow_partial_window": False,
        "coverage_sha256": "cov-sha-1",
        "provenance": True,
    }
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (True, fp))
    manifest = {"ingest_code_identity": "ingcode-OLD", **({"s2_source": recorded} if recorded else {})}
    reads = []
    monkeypatch.setattr(
        mod,
        "open_store_as_zarr_group",
        lambda *a, **k: reads.append(a) or SimpleNamespace(attrs={"_manifest": manifest}),
    )
    settings = mod.IngestSettings(s2_sources=s2_sources)
    if refused:
        with pytest.raises(ConfigMismatchError, match="names"):
            _run(s1_orbit="ascending", ingest_settings=settings)
    else:
        assert _run(s1_orbit="ascending", ingest_settings=settings)["status"] == "already_ingested"
    assert bool(reads) == (2025 in (s2_sources or {}))  # a run naming no source for 2025 reads no store


def test_a_mosaic_marked_without_the_record_does_not_satisfy_a_run_that_wants_it(wired, monkeypatch):
    """Otherwise the campaign would embed it and publish no record for the zone-year."""
    monkeypatch.setattr(mod, "zone_has_live_tiles", lambda *a, **k: True)
    marked_off = {
        "window": ["2025-01-01", "2025-12-31"],
        "min_valid_coverage": 0.1,
        "s1_orbit": "ascending",
        "allow_partial_window": False,
        "coverage_sha256": "cov-sha-1",
    }
    monkeypatch.setattr(mod, "_probe_marker", lambda store, **kw: (True, marked_off))
    with pytest.raises(ConfigMismatchError, match="different"):
        _run(s1_orbit="ascending", ingest_settings=mod.IngestSettings())

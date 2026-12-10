"""Zone-fill runner: provenance beside the shard write, its pending marker and its sweep."""

from __future__ import annotations

import datetime
import json
import logging
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest
import zarr

from tessera_embeddings.inference.assembly import ZarrWriter
from tessera_embeddings.inference.provenance_publish import (
    ProvenanceAccess,
    ProvenanceCheckError,
    ProvenanceCopyStoppedError,
)
from tessera_embeddings.orchestration.runners import zone_fill
from tessera_embeddings.storage import global_store, shard_writer
from tessera_embeddings.storage.provenance import shard_dates_uri
from tessera_embeddings.storage.update import UpdateTarget, commit_update_record, update_record
from tests.unit.orchestration.runners.test_zone_fill import _all_skip_inference
from tests.unit.orchestration.runners.zone_fixtures import (
    ZONE,
    log,
    make_mask,
    make_mosaic,
    run_infer,
    seed_global,
    staging_inference_stub,
)


class _Cell:
    """One inferred cell whose mosaics carry the record, with a stand-in for the publication.

    The stand-in runs ``provenance`` (a test's to replace) and then writes the record's last file, which is
    all that says a record exists. ``published`` is every publication that ran.
    """

    RUN = "r1"

    def __init__(self, tmp_path, monkeypatch):
        self.tmp_path, self.monkeypatch, self.store = tmp_path, monkeypatch, seed_global(tmp_path)
        self.registry, self.staging = str(tmp_path / "registry"), tmp_path / "staging"
        self.mosaics = tmp_path / "mosaics"
        self.marker = self.staging / self.RUN / zone_fill.PROVENANCE_PENDING
        self.record = Path(shard_dates_uri(self.registry, ZONE, 2025, self.RUN))
        self.published: list = []
        self.provenance = lambda **_kwargs: None
        monkeypatch.setattr(zone_fill, "mosaics_carry_provenance", lambda *_a, **_k: True)
        monkeypatch.setattr(zone_fill, "publish_provenance", self._publish)

    def _publish(self, run, *_args, **kwargs):
        self.published.append(run)
        self.provenance(**kwargs)
        self.write_record()

    def provenance_cell(self, run_id: str = RUN, **kwargs) -> zone_fill._ProvenanceCell:
        return zone_fill._ProvenanceCell(
            self.store, str(self.staging), self.registry, ZONE, 2025, run_id, None, None, **kwargs
        )

    def mark(self, run_id: str, handoff):
        """A run's pending marker with nothing else of it: not committed, no record."""
        return zone_fill._mark_provenance_pending(
            self.provenance_cell(run_id), [], [], handoff.mosaic_snapshots, cleanup_staging=True, cleanup_mosaics=False
        )

    def write_record(self) -> None:
        """Write the record's last file, which is all that says the run's record exists."""
        self.record.parent.mkdir(parents=True, exist_ok=True)
        self.record.touch()

    def infer(self, inference=None):
        self.monkeypatch.setattr(zone_fill, "run_inference", inference or staging_inference_stub({}))
        return run_infer(
            self.tmp_path,
            self.store,
            land_mask_path=make_mask(self.tmp_path, [(0, 0), (1, 1)]),
            mosaic_base=make_mosaic(self.tmp_path),
            run_id=self.RUN,
        )

    def assemble(self, handoff, **overrides):
        kwargs = {"cleanup_mosaics": True} | overrides
        return zone_fill.assemble_zone_year(
            handoff,
            store_path=self.store,
            staging_base=str(self.staging),
            registry_root=self.registry,
            log=log,
            **kwargs,
        )

    def fail_in_its_fill(self, handoff=None, **overrides):
        """A fill whose provenance failed: committed, with its marker and no record."""
        self.provenance = lambda **_kwargs: (_ for _ in ()).throw(ProvenanceCheckError("failed in its fill"))
        self.assemble(handoff or self.infer(), **overrides)
        self.provenance = lambda **_kwargs: None
        self.published.clear()

    def sweep(self, busy=None):
        """The sweep flow's call, with no fill running unless a test says otherwise."""
        outcomes = zone_fill.settle_provenance([str(self.staging)], log=log, busy=busy)
        return {path: str(outcome) for path, outcome in outcomes.items()}

    def mark_complete(self, complete: bool) -> None:
        """Set or clear the zone-year's completeness mark in the store, as nothing but a fill's landing does."""
        session = global_store.open_global_repo(self.store).writable_session("main")
        zarr.open_group(session.store, mode="a")[ZONE].attrs["years_complete"] = [2025] if complete else []
        session.commit("test: completeness")

    def kept(self) -> tuple[bool, bool, bool]:
        """Whether the run's marker, its staging and its mosaics are still there."""
        return self.marker.exists(), (self.staging / self.RUN).exists(), self.mosaics.exists()


@pytest.fixture
def cell(tmp_path, monkeypatch) -> _Cell:
    return _Cell(tmp_path, monkeypatch)


def test_the_run_commits_and_tags_without_waiting_for_its_provenance(cell, monkeypatch):
    """Provenance is still running when the fill returns; staging and mosaics go only when it ends."""
    release, marked_at = threading.Event(), {}
    real_commit = shard_writer.commit_with_rebase

    def commit(session, message, **kwargs):
        marked_at.setdefault("commit", cell.marker.exists())
        return real_commit(session, message, **kwargs)

    def provenance(**_kwargs):
        marked_at["provenance"] = cell.marker.exists()
        assert release.wait(30), "the fill never returned while its provenance ran"

    monkeypatch.setattr(shard_writer, "commit_with_rebase", commit)
    cell.provenance = provenance
    deferred: list = []
    summary = cell.assemble(cell.infer(), defer_provenance=deferred.append)
    [(thread, _stop)] = deferred

    assert summary["tag"] and zone_fill.zone_year_complete(cell.store, ZONE, 2025)
    assert thread.name == f"provenance-{ZONE}-2025-r1", "the thread a fill abandons is logged by this name"
    [run] = cell.published
    assert (run.embedded, run.refused, run.mode) == (["chunk_0_0", "chunk_1_1"], [], "fill")
    assert sorted(Path(path).name for path in run.mosaic_snapshots) == [
        "reflectance.zarr",
        "sar_ascending.zarr",
        "sar_descending.zarr",
    ]
    assert marked_at == {"provenance": True, "commit": True}, (
        "the marker was not written before provenance and the commit"
    )
    assert thread.is_alive() and cell.kept() == (True, True, True), "something was deleted under running provenance"
    release.set()
    thread.join(30)
    assert cell.record.exists() and cell.kept() == (False, False, False)


def test_the_marker_is_the_health_checks_contract_and_is_written_once(cell):
    provenance_cell = cell.provenance_cell()
    snapshots = {str(cell.mosaics / "reflectance.zarr"): "SNAP"}
    first = zone_fill._mark_provenance_pending(
        provenance_cell, ["chunk_1_1", "chunk_0_0"], [], snapshots, cleanup_staging=False, cleanup_mosaics=True
    )
    assert json.loads(cell.marker.read_text()) == first
    assert {k: v for k, v in first.items() if k != "created_at"} == {
        "zone": ZONE,
        "year": 2025,
        "run_id": "r1",
        "mode": "fill",
        "embedded": ["chunk_0_0", "chunk_1_1"],
        "refused": [],
        "mosaic_snapshots": snapshots,
        "store_path": cell.store,
        "registry_root": cell.registry,
        "staging_base": str(cell.staging),
        "cleanup_staging": False,
        "cleanup_mosaics": True,
    }
    assert datetime.datetime.fromisoformat(first["created_at"]).utcoffset() == datetime.timedelta(0)
    # A retry must not reset the age the health check reads off the object.
    written = cell.marker.stat().st_mtime_ns
    assert zone_fill._mark_provenance_pending(provenance_cell, ["chunk_0_0"], [], snapshots) == first
    assert cell.marker.stat().st_mtime_ns == written


def test_failed_provenance_leaves_the_run_committed_and_what_it_reads_in_place(cell, caplog):
    def provenance(**_kwargs):
        raise ProvenanceCheckError("a plane disagrees with its row")

    cell.provenance = provenance
    with caplog.at_level(logging.ERROR, logger=log.name):
        summary = cell.assemble(cell.infer())
    assert summary["tag"], "the fill did not carry on past its failed provenance"
    assert cell.kept() == (True, True, True) and not cell.record.exists()
    assert f"Provenance FAILED for zone={ZONE} year=2025 run_id=r1: " in caplog.text
    assert "sweep-pending-provenance" in caplog.text
    # A sweep whose provenance fails too deletes nothing either.
    assert list(cell.sweep().values()) == ["failed: see the log; the run is kept as it was"]
    assert cell.kept() == (True, True, True) and len(cell.published) == 2


def test_provenance_that_finished_before_a_failed_write_deletes_nothing_and_is_not_repeated(cell, monkeypatch):
    """A record whose run did not commit is harmless; its staging is the retry's, which does not publish again."""
    handoff, real_assemble = cell.infer(), ZarrWriter.assemble_global

    def failing_write(*_args, **_kwargs):
        for _ in range(3000):
            if cell.record.exists():
                raise RuntimeError("the shard write failed")
            threading.Event().wait(0.01)
        raise AssertionError("provenance never finished beside the write")

    monkeypatch.setattr(ZarrWriter, "assemble_global", failing_write)
    with pytest.raises(RuntimeError, match="the shard write failed"):
        cell.assemble(handoff)
    cell.sweep()  # the run is not committed, so the sweep leaves it to its retry
    assert cell.kept() == (True, True, True) and len(cell.published) == 1

    monkeypatch.setattr(ZarrWriter, "assemble_global", real_assemble)
    assert cell.assemble(handoff)["tag"]
    assert cell.kept() == (False, False, False) and len(cell.published) == 1


def test_a_published_record_is_found_without_waiting_behind_another_runs_provenance(cell):
    """Settling a landed cell must not queue behind the next cell's provenance, which holds the lock for hours."""
    cell.write_record()
    stop = threading.Event()
    stop.set()
    with zone_fill._PROVENANCE_LOCK:
        zone_fill._publish_provenance(cell.provenance_cell(), [], [], {}, log, stop=stop)
    assert cell.published == []


def test_a_fill_settles_its_own_run_and_leaves_another_runs_marker_to_the_sweep(cell):
    """Only the sweep asks whether a fill still running may be running another run's provenance."""
    handoff = cell.infer()
    cell.mark("r0", handoff)
    cell.assemble(handoff)
    assert (cell.staging / "r0" / zone_fill.PROVENANCE_PENDING).exists()
    assert cell.kept() == (False, False, True) and len(cell.published) == 1


def test_the_sweep_leaves_a_zone_year_a_live_fill_lists_or_the_store_does_not_record_complete(cell):
    """A fill may still be running its provenance, and a re-run of an incomplete zone-year needs its staging."""
    cell.fail_in_its_fill()
    asked: list = []
    listed = cell.sweep(lambda zone, year: asked.append((zone, year)) or "a fill lists it")
    assert list(listed.values()) == ["left alone: a fill lists it"] and asked == [(ZONE, 2025)]
    cell.mark_complete(False)
    [outcome] = cell.sweep().values()
    assert outcome.startswith("left alone: the store does not record its zone-year complete")
    assert cell.kept() == (True, True, True) and cell.published == []
    cell.mark_complete(True)
    assert list(cell.sweep(lambda *_cell: None).values()) == ["settled"] and cell.kept() == (False, False, False)


@pytest.mark.parametrize(
    ("mode", "outcome", "kept"),
    [("fill", "superseded: no record owed", False), ("shards", "left alone: the store does not record", True)],
)
def test_a_fill_run_another_run_superseded_is_cleaned_up_with_no_record_and_an_updates_is_left(
    cell, mode, outcome, kept
):
    """Another run completed the zone-year, so nothing reads the fill's run or will resume it."""
    cell.fail_in_its_fill()
    session = global_store.open_global_repo(cell.store).writable_session("main")
    node = zarr.open_group(session.store, mode="a")[ZONE]
    node.attrs["runs"] = {"2025": {**node.attrs["runs"]["2025"], "run_id": "another"}}
    session.commit("test: another run completed the zone-year")
    cell.marker.write_text(json.dumps(json.loads(cell.marker.read_text()) | {"mode": mode}))

    assert list(cell.sweep(lambda *_cell: "a fill lists it").values()) == ["left alone: a fill lists it"]
    assert cell.kept() == (True, True, True)
    [swept] = cell.sweep().values()
    assert swept.startswith(outcome) and cell.kept() == (kept, kept, kept)
    assert cell.published == [] and not cell.record.exists()


def test_the_sweep_settles_each_run_with_its_callers_credentials_region_and_width(cell, monkeypatch):
    cell.fail_in_its_fill()
    seen: list = []

    def settle(run, _marker, _log, **width):
        seen.append((run.get_credentials, run.s3_region, width))
        return zone_fill.Settlement("settled")

    monkeypatch.setattr(zone_fill, "_settle_run", settle)
    access = ProvenanceAccess(credentials := lambda: None, s3_region="us-west-2")
    zone_fill.settle_provenance([str(cell.staging)], access, log=log, copy_workers=24)
    assert seen == [(credentials, "us-west-2", {"copy_workers": 24})]


def test_a_cleanup_that_fails_puts_the_marker_back_so_the_next_sweep_retries_it(cell, monkeypatch):
    """Without its marker nothing would retry the delete, and the mosaics would read as an orphan's."""
    cell.fail_in_its_fill()
    with monkeypatch.context() as broken:
        broken.setattr(zone_fill, "delete_prefix", Mock(side_effect=RuntimeError("the mosaics would not delete")))
        assert list(cell.sweep().values()) == ["failed: see the log; the run is kept as it was"]
    assert cell.marker.exists() and cell.mosaics.exists() and cell.record.exists()
    assert list(cell.sweep().values()) == ["settled"] and cell.kept() == (False, False, False)
    assert len(cell.published) == 1, "the retry published the record again"


def test_a_staging_prefix_that_cannot_be_listed_is_reported_not_passed_over(cell, monkeypatch):
    def unlistable(_base):
        raise PermissionError("AccessDenied")

    monkeypatch.setattr(zone_fill, "_pending_markers", unlistable)
    assert cell.sweep() == {str(cell.staging): "failed: its markers could not be listed"}


@pytest.mark.parametrize(
    ("flags", "kept"),
    [({"cleanup_mosaics": False}, (False, False, True)), ({"cleanup_staging": False}, (False, True, False))],
)
def test_a_run_is_settled_with_what_its_marker_says_its_fill_may_delete(cell, flags, kept):
    """A fill that did not ingest its mosaics, or was told to keep its staging, says so in the marker."""
    cell.fail_in_its_fill(**flags)
    assert list(cell.sweep().values()) == ["settled"] and cell.kept() == kept


def test_a_failed_write_stops_its_provenance_before_the_failure_surfaces(cell, monkeypatch, caplog):
    stopped: list[bool] = []

    def provenance(*, stop, **_kwargs):
        stopped.append(stop.wait(30))
        raise ProvenanceCopyStoppedError("stopped")

    def failing_write(*_args, **_kwargs):
        raise RuntimeError("the shard write failed")

    cell.provenance = provenance
    monkeypatch.setattr(ZarrWriter, "assemble_global", failing_write)
    with caplog.at_level(logging.ERROR, logger=log.name), pytest.raises(RuntimeError, match="the shard write failed"):
        cell.assemble(cell.infer())
    assert stopped == [True], "provenance outlived its write into the retry"
    assert cell.kept() == (True, True, True)
    assert "stopping its provenance" in caplog.text and "Provenance FAILED" not in caplog.text


@pytest.mark.parametrize(
    ("committed", "recorded", "publications", "kept"),
    [
        (False, False, 0, True),
        (False, True, 0, True),
        (True, True, 0, False),
        (True, False, 1, False),
        ("untagged", True, 0, False),
    ],
    ids=["uncommitted", "uncommitted-with-its-record", "committed-with-its-record", "committed-without", "untagged"],
)
def test_the_sweep_settles_only_a_committed_run_and_publishes_only_a_missing_record(
    cell, committed, recorded, publications, kept
):
    """``untagged`` is a fill that failed after its commit: it deletes nothing, as a failed assembly never has."""
    handoff = cell.infer()
    if committed == "untagged":
        cell.monkeypatch.setattr(zone_fill, "tag_zone_year", Mock(side_effect=RuntimeError("the tag failed")))
        with pytest.raises(RuntimeError, match="the tag failed"):
            cell.assemble(handoff)
        assert cell.kept() == (True, True, True)
    elif committed:
        cell.fail_in_its_fill(handoff)
    else:
        cell.mark(cell.RUN, handoff)
    if recorded:
        cell.write_record()
    cell.published.clear()

    cell.sweep()
    assert len(cell.published) == publications and cell.kept() == (kept, kept, kept)
    assert cell.record.exists() is bool(committed or recorded)
    cell.sweep()
    assert len(cell.published) == publications, "sweeping again published again"


def test_an_all_refused_cell_still_lands_its_record(cell):
    summary = cell.assemble(cell.infer(_all_skip_inference))
    assert summary["empty"] is True and cell.record.exists()
    [run] = cell.published
    assert (list(run.embedded), list(run.refused), run.fill_zone) == ([], ["chunk_0_0", "chunk_1_1"], ZONE)
    assert cell.kept() == (False, False, False)


def test_an_update_run_counts_as_committed_once_its_record_is_in_the_store(cell):
    provenance_cell = cell.provenance_cell("u-run", mode="shards")
    assert zone_fill._run_recorded(provenance_cell) == "unrecorded"
    cell.mark_complete(True)
    target = UpdateTarget("u", "shards", "keep", "global", None, "h")
    record = update_record(target, run_id="u-run", written=["chunk_0_0"], kept=[], optical_min_obs=None)
    commit_update_record(global_store.open_global_repo(cell.store), ZONE, 2025, record=record)
    assert zone_fill._run_recorded(provenance_cell) == "recorded"


def test_mosaics_are_not_deleted_while_a_run_of_the_zone_year_is_marked(cell):
    make_mosaic(cell.tmp_path)
    cell.marker.parent.mkdir(parents=True)
    cell.marker.write_text("{}")
    zone_fill.delete_mosaics_unless_pending(str(cell.mosaics), str(cell.staging), log=log)
    assert cell.mosaics.exists()
    cell.marker.unlink()
    zone_fill.delete_mosaics_unless_pending(str(cell.mosaics), str(cell.staging), log=log)
    assert not cell.mosaics.exists()

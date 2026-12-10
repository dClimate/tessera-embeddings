"""The dropped-radar provenance patch, over a small local ``pixel_sources`` store and registry.

One run group, two tiles of 4 x 4 px, three slots of ``s1_asc``. Tile ``chunk_0_0`` kept rows 0-1 of
slot 0 and dropped rows 2-3; it dropped slot 1 whole, so slot 1 has no ``shard_dates`` row.
Tile ``chunk_0_1`` staged no ``s1_asc`` record at all.
"""

from __future__ import annotations

import datetime
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pyarrow.parquet as pq
import pytest
import zarr

from tessera_embeddings.storage.provenance import (
    pixel_sources_uri,
    shard_dates_schema,
    shard_dates_uri,
    update_pixels_uri,
    write_table,
)
from tessera_embeddings.storage.zarr_store import open_or_create_repo

_SCRIPT = Path(__file__).parents[3] / "scripts" / "maintenance" / "patch_provenance_dropped_radar.py"
ZONE, YEAR, RUN, PX, SNAP = "utm37n", 2020, "fill-1", 4, "SNAPASC"
GROUP = "utm37"  # the v2 half utm37n publishes into its column's group
DAYS = [datetime.date(2020, 1, d) for d in (1, 13, 25)]


@pytest.fixture(scope="module")
def script() -> Any:
    spec = importlib.util.spec_from_file_location("patch_provenance_dropped_radar", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _before() -> np.ndarray:
    plane = np.zeros((3, PX, 2 * PX), dtype=np.int16)
    plane[0, :2, :PX] = [[2, -2, 2, 2], [2, 2, -2, 2]]  # the kept strip
    plane[2, :, :PX] = 1
    return plane


def _rows(plane: np.ndarray) -> list[dict[str, Any]]:
    tile = plane[:, :, :PX]  # plus the optical row every real run stages beside its radar rows
    return [
        {"run_id": RUN, "tile": "chunk_0_0", "sensor": "s1_asc", "snapshot_id": SNAP, "solar_day": DAYS[t],
         "valid_px": int((tile[t] > 0).sum()), "embedded_px": 16,
         "sources": sorted(int(v) - 1 for v in np.unique(np.abs(tile[t][tile[t] != 0])))}
        for t in range(3) if tile[t].any()
    ] + [{"run_id": RUN, "tile": "chunk_0_0", "sensor": "s2", "snapshot_id": "SNAPS2", "solar_day": DAYS[0],
          "valid_px": 16, "embedded_px": 16, "sources": [0]}]  # fmt: skip


def _publish(repo: Any, registry: str, run: str, mode: str = "fill") -> None:
    """Commit ``run``'s group with the planes of :func:`_before` and write its ``shard_dates``."""
    session = repo.writable_session("main")
    group = zarr.open_group(session.store, path=f"{GROUP}/{YEAR}/{run}", mode="w")
    group.attrs.update({"shard_px": PX, "snapshot_s1_asc": SNAP, "mode": mode})
    group.create_array("s1_asc", shape=(3, PX, 2 * PX), chunks=(3, PX, PX), dtype=np.int16, fill_value=0)[:] = _before()
    group.create_array("s1_asc_date", shape=(3,), dtype=np.int64)[:] = np.array(DAYS, dtype="datetime64[ns]").astype(
        "int64"
    )
    session.commit(f"publish {run}")
    uri = shard_dates_uri(registry, GROUP, YEAR, run)
    Path(uri).parent.mkdir(parents=True, exist_ok=True)
    write_table(
        uri,
        _rows(_before()),
        shard_dates_schema(),
        open_output=lambda u: Path(u).open("wb"),  # noqa: SIM115
        metadata={"k": "v"},
    )


@pytest.fixture
def cell(tmp_path: Path, request: pytest.FixtureRequest) -> tuple[Any, str]:
    """A published zone-year; ``holes`` (indirect param) makes the run a holes update embedding rows 0-2."""
    holes = getattr(request, "param", False)
    registry = str(tmp_path / "registry")
    config = icechunk.RepositoryConfig(inline_chunk_threshold_bytes=0)  # chunks as objects, as in production
    icechunk.Repository.create(icechunk.local_filesystem_storage(pixel_sources_uri(registry)), config)
    repo, _ = open_or_create_repo(pixel_sources_uri(registry))
    _publish(repo, registry, RUN, "holes" if holes else "fill")
    if holes:
        mask = np.zeros((PX, PX), dtype=bool)
        mask[:3] = True
        zarr.open_group(update_pixels_uri(registry, GROUP, YEAR, RUN), mode="w").create_array(
            "chunk_0_0", shape=mask.shape, dtype=bool
        )[:] = mask
    return repo, registry


def _capture(script: Any, index: int = 2) -> Any:
    def full() -> np.ndarray:
        return np.full((PX, PX), index, dtype=np.uint16)

    return script.Capture(
        {"s1_asc": SNAP}, {("chunk_0_0", "s1_asc"): {0: full, 1: full}, ("chunk_0_1", "s1_asc"): {0: full}}
    )


def _plane(repo: Any, run: str = RUN) -> np.ndarray:
    return np.asarray(
        zarr.open_array(repo.readonly_session("main").store, path=f"{GROUP}/{YEAR}/{run}/s1_asc", mode="r")[:]
    )


def _patch(script: Any, cell: tuple[Any, str], capture: Any = None, **kw: Any) -> dict[Any, int]:
    return script.patch_cell(*cell, ZONE, YEAR, capture or _capture(script), **kw)


def _expected() -> np.ndarray:
    plane = _before()
    plane[0, 2:, :PX] = -2
    plane[1, :, :PX] = -2
    return plane


def test_dry_run_reports_and_writes_nothing(script: Any, cell: tuple[Any, str]) -> None:
    tip = cell[0].lookup_branch("main")
    objects = sorted(Path(cell[1]).rglob("*"))
    changed = _patch(script, cell)
    assert sorted(Path(cell[1]).rglob("*")) == objects  # not even an unreferenced chunk
    assert changed == {(RUN, "chunk_0_0", "s1_asc", 0): 8, (RUN, "chunk_0_0", "s1_asc", 1): 16}
    assert cell[0].lookup_branch("main") == tip
    np.testing.assert_array_equal(_plane(cell[0]), _before())
    assert pq.read_table(shard_dates_uri(cell[1], GROUP, YEAR, RUN)).to_pylist() == _rows(_before())


def test_apply_changes_only_dropped_zeros_and_rederives_rows(script: Any, cell: tuple[Any, str]) -> None:
    repo, registry = cell
    tip = repo.lookup_branch("main")
    _patch(script, cell, apply=True)
    np.testing.assert_array_equal(_plane(repo), _expected())  # non-zero values, other tile and slot 2 untouched
    assert repo.lookup_snapshot(repo.lookup_tag(f"pre-radar-drop-patch-{ZONE}-{YEAR}")).id == tip
    table = pq.read_table(shard_dates_uri(registry, GROUP, YEAR, RUN))
    assert table.to_pylist() == _rows(_expected())
    assert table.schema.metadata[b"k"] == b"v"


def test_rerun_is_a_no_op(script: Any, cell: tuple[Any, str]) -> None:
    _patch(script, cell, apply=True)
    tip = cell[0].lookup_branch("main")
    assert _patch(script, cell, apply=True) == {}
    assert cell[0].lookup_branch("main") == tip


def test_refuses_a_capture_naming_another_granule(script: Any, cell: tuple[Any, str]) -> None:
    tip = cell[0].lookup_branch("main")
    with pytest.raises(script.CaptureMismatchError):
        _patch(script, cell, _capture(script, index=3), apply=True)
    assert cell[0].lookup_branch("main") == tip


@pytest.mark.parametrize("records", [True, False], ids=["with-records", "complete-but-empty"])
def test_refuses_a_run_that_staged_an_orbit_the_capture_lacks(
    script: Any, cell: tuple[Any, str], records: bool
) -> None:
    descending = {(tile, "s1_desc"): loaders for (tile, _), loaders in _capture(script).indices.items()}
    with pytest.raises(script.CaptureIncompleteError, match="s1_asc"):
        _patch(script, cell, script.Capture({"s1_desc": SNAP}, descending if records else {}), apply=True)


def test_skips_a_run_that_read_another_snapshot(script: Any, cell: tuple[Any, str]) -> None:
    assert _patch(script, cell, script.Capture({"s1_asc": "OTHER"}, _capture(script).indices), apply=True) == {}


@pytest.mark.parametrize("cell", [True], indirect=True)
def test_holes_run_changes_only_its_embedded_pixels(script: Any, cell: tuple[Any, str]) -> None:
    _patch(script, cell, apply=True)
    expected = _expected()
    expected[:2, 3, :PX] = _before()[:2, 3, :PX]
    np.testing.assert_array_equal(_plane(cell[0]), expected)


def test_rollback_restores_the_tagged_values(script: Any, cell: tuple[Any, str]) -> None:
    _patch(script, cell, apply=True)
    _patch(script, cell, apply=True, rollback=True)
    np.testing.assert_array_equal(_plane(cell[0]), _before())
    assert pq.read_table(shard_dates_uri(cell[1], GROUP, YEAR, RUN)).to_pylist() == _rows(_before())


def test_rollback_leaves_a_run_published_after_the_tag(script: Any, cell: tuple[Any, str]) -> None:
    _patch(script, cell, apply=True)
    _publish(*cell, "fill-2")
    _patch(script, cell, apply=True, rollback=True)
    np.testing.assert_array_equal(_plane(cell[0]), _before())
    np.testing.assert_array_equal(_plane(cell[0], "fill-2"), _before())


def _write_capture(root: Path, script: Any, parts: int = 1) -> np.ndarray:
    """One ascending orbit captured as ``capture.py`` writes it: a 2020 and a 2021 slot of ``chunk_0_0``."""
    base = root / ZONE / str(YEAR) / "ascending"
    base.mkdir(parents=True)
    days = ["2020-01-01", "2021-01-01"]
    meta = {"snapshot": SNAP, "tile_px": 2048, "shards_with_index": 1, "slot_day": days}
    (base / "meta.json").write_text(json.dumps(meta))
    (base / "part_0of2.json").write_text("{}")
    if parts == 2:
        (base / "part_1of2.json").write_text("{}")
    index = np.arange(PX * PX, dtype=np.uint16).reshape(PX, PX)
    blob = np.frombuffer(script._CODEC.encode(index), np.uint8)
    np.savez(
        base / "shard_0_0.npz",
        tile=np.array([[0, 0], [0, 0]], np.int32),
        slot=np.array([0, 1], np.int32),
        shape=np.array([[PX, PX], [PX, PX]], np.int32),
        si_off=np.array([0, len(blob), 2 * len(blob)], np.int64),
        si_blob=np.concatenate([blob, blob]),
    )
    return index


def test_read_capture_keeps_the_years_slots_and_refuses_an_incomplete_orbit(script: Any, tmp_path: Path) -> None:
    index = _write_capture(tmp_path / "complete", script, parts=2)
    capture = script.read_capture(str(tmp_path / "complete"), ZONE, YEAR)
    assert capture.snapshots == {"s1_asc": SNAP}
    assert list(capture.indices[("chunk_0_0", "s1_asc")]) == [0]
    np.testing.assert_array_equal(capture.indices[("chunk_0_0", "s1_asc")][0](), index)
    _write_capture(tmp_path / "partial", script, parts=1)
    with pytest.raises(script.CaptureIncompleteError):
        script.read_capture(str(tmp_path / "partial"), ZONE, YEAR)


def test_refuses_an_index_the_int16_plane_cannot_negate(script: Any) -> None:
    with pytest.raises(script.CaptureMismatchError, match="above 32767"):
        script._patched(np.zeros((1, 1), np.int16), np.full((1, 1), 32769, np.uint16), None, "t")

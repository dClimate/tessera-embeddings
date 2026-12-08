"""The overlapped window write leaves exactly the bytes the code it replaced did.

The reference arm rebuilds that code in the test: ``dask.optimize`` over the stored arrays, then
icechunk's own merge reduction at fan-in 8, fed by a ROI-mask reader whose block function is a
local closure. Both arms write the same multi-window, multi-date input, masked by a ROI mask, with
and without the provenance record, and must leave the same chunk keys, chunk bytes, decoded
values and attributes (the two write timestamps aside).
"""

from __future__ import annotations

import asyncio
import json
import pickle

import cloudpickle
import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr
import zarr
from affine import Affine
from dask.array.core import normalize_chunks
from icechunk.dask import session_merge_reduction
from odc.geo.geobox import GeoBox
from zarr.core.buffer import default_buffer_prototype

import tessera_embeddings.storage.zarr_store as zs
from tessera_embeddings.config.ingest import PROVENANCE_VERSION, SOURCE_INDEX_VAR
from tessera_embeddings.ingest import roi
from tessera_embeddings.ingest.roi import read_roi_mask
from tessera_embeddings.storage.manifest import IngestManifest
from tessera_embeddings.storage.zarr_store import open_repo, open_store, write_days_windows

SIZE = 40  # 20 store chunks a side at 2 px, so the merge tree has more than one level at any fan-in
CHUNKS = {"time": 1, "northing": 2, "easting": 2}
LOAD = (1, 8, 8)  # load blocks span several store chunks, as the real loader's do
WINDOWS = [(0, 20, 0, 40), (20, 40, 0, 18), (30, 40, 30, 40)]
DATES = ["2024-06-01", "2024-06-02", "2024-06-03"]


class _Roi:
    geobox = GeoBox((SIZE, SIZE), Affine(10.0, 0.0, 0.0, 0.0, -10.0, SIZE * 10.0), "EPSG:32601")
    height = SIZE
    width = SIZE


def _closure_mask(roi_path: str, chunks: dict[str, int]) -> da.Array:
    """The ROI-mask reader as it was: its block function a closure, so pickled by value."""

    def _read_block(block_info: dict) -> np.ndarray:
        (y0, y1), (x0, x1) = block_info[None]["array-location"]
        return np.asarray(zarr.open_array(roi_path, mode="r")[y0:y1, x0:x1])

    z = zarr.open_array(roi_path, mode="r")
    return da.map_blocks(
        _read_block,
        dtype=z.dtype,
        chunks=normalize_chunks((chunks["northing"], chunks["easting"]), shape=z.shape, dtype=z.dtype),
        meta=np.empty((0, 0), dtype=z.dtype),
    )


def _write(store: str, roi_path: str, provenance: bool, read_mask) -> None:
    mask = read_mask(roi_path, {"northing": LOAD[1], "easting": LOAD[2]})[None]
    days = []
    for i, date in enumerate(DATES):
        ramp = da.arange(SIZE * SIZE, dtype=np.uint16).reshape(1, SIZE, SIZE).rechunk(LOAD) * (i + 1)
        data = {"band": da.where(mask, ramp, 0), "scl": (ramp % 11).astype(np.uint8)}
        if provenance:
            data[SOURCE_INDEX_VAR] = da.where(mask, ramp % 3 + 1, 0)
        ds = xr.Dataset(
            {k: (("time", "northing", "easting"), v) for k, v in data.items()},
            coords={"time": np.array([np.datetime64(date, "ns")])},
        )
        days.append((ds, list(WINDOWS)))
    write_days_windows(
        store,
        days,
        roi=_Roi(),
        manifest=IngestManifest(roi_manifest_hash="abc", provenance_version=PROVENANCE_VERSION if provenance else None),
        baselines=dict.fromkeys(DATES, 5),
        tile_id="roi.zarr",
        crs="EPSG:32601",
        chunks=CHUNKS,
        parallel_windows=True,
        granules=[json.dumps([{"granule_id": d}]) for d in DATES] if provenance else None,
    )


def _contents(store_path: str) -> tuple[dict[str, bytes], dict]:
    """Every key's raw bytes, and the root metadata with its write timestamps dropped."""
    store = open_repo(store_path).readonly_session(branch="main").store

    async def read() -> dict[str, bytes]:
        proto = default_buffer_prototype()
        return {k: (await store.get(k, prototype=proto)).to_bytes() async for k in store.list()}

    raw = asyncio.run(read())
    root = json.loads(raw.pop("zarr.json"))
    for stamp in ("created_at", "last_appended"):
        root["attributes"].pop(stamp)
    return raw, root


@pytest.fixture
def roi_path(tmp_path) -> str:
    path = str(tmp_path / "roi.zarr")
    yy, xx = np.mgrid[:SIZE, :SIZE]
    zarr.create_array(path, data=(yy - 20) ** 2 + (xx - 25) ** 2 < 300, chunks=(8, 8))  # a disc, cut by the edge
    return path


@pytest.mark.parametrize("provenance", [False, True], ids=["plain", "provenance"])
def test_overlapped_write_is_byte_identical_to_the_code_it_replaced(tmp_path, monkeypatch, roi_path, provenance):
    new, old = str(tmp_path / "new.zarr"), str(tmp_path / "old.zarr")
    merges: list[str] = []  # each arm must take the overlapped path, not its sequential fallback
    current = zs._merge_changesets
    # Worker processes, as on the fleet: under threads every write task shares one fork session,
    # so a changeset the merge dropped would still be in it.
    monkeypatch.setitem(dask.config.config, "scheduler", "processes")
    monkeypatch.setitem(dask.config.config, "num_workers", 2)
    with monkeypatch.context() as m:
        m.setattr(zs, "_merge_changesets", lambda stored: merges.append("new") or current(stored))
        _write(new, roi_path, provenance, read_roi_mask)
    with monkeypatch.context() as m:
        m.setattr(
            zs,
            "_merge_changesets",
            lambda stored: merges.append("old") or session_merge_reduction(list(dask.optimize(*stored)), split_every=8),
        )
        _write(old, roi_path, provenance, _closure_mask)
    assert merges == ["new", "old"]

    (new_raw, new_root), (old_raw, old_root) = _contents(new), _contents(old)
    assert sorted(new_raw) == sorted(old_raw)
    assert [k for k in new_raw if new_raw[k] != old_raw[k]] == []
    assert new_root == old_root
    xr.testing.assert_identical(open_store(new).drop_attrs(), open_store(old).drop_attrs())
    assert (open_store(new)["band"].values != 0).sum() > 0, "the windows wrote nothing; the comparison is vacuous"


@pytest.mark.parametrize("fn", [roi._read_roi_mask_block, zs._extract_session, zs._merge_sessions])
def test_task_functions_pickle_by_reference(fn):
    """Pickled by value, a function's code rides in every task the scheduler dispatches."""
    assert pickle.loads(cloudpickle.dumps(fn)) is fn

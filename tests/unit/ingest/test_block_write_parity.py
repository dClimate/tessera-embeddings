"""A day written block by block leaves exactly the store the dask write does.

Both arms start from the same STAC items over real GeoTIFFs. One loads them lazily, masks them as the
drivers do and writes the windows as one dask graph; the other plans each day and writes its blocks
from a pool. They must leave the same chunk keys, chunk bytes, attributes and granule lists.
"""

from __future__ import annotations

import datetime
import json

import numpy as np
import pytest

from tessera_embeddings.config.ingest import INGEST_INNER_CHUNKS, PROVENANCE_VERSION, SOURCE_INDEX_VAR
from tessera_embeddings.ingest.block_load import SCL, Block, BlockSpec, plan_day, read_block, scl_valid
from tessera_embeddings.ingest.block_pool import BlockPool
from tessera_embeddings.ingest.roi import ROIMetadata
from tessera_embeddings.ingest.stac import load_stac_items
from tessera_embeddings.ingest.transforms import amplitude_to_db
from tessera_embeddings.storage.manifest import IngestManifest
from tessera_embeddings.storage.zarr_store import (
    BlockWrite,
    DayBlocks,
    MosaicTarget,
    open_store_as_zarr_group,
    write_days_blocks,
    write_days_windows,
)
from tests.unit.in_process_pool import InProcessPool
from tests.unit.source_rasters import CHUNK, GRID, S1, S2
from tests.unit.store_contents import contents

CHUNKS = {"time": 1, "northing": CHUNK, "easting": CHUNK}
HEIGHT, WIDTH = GRID.shape.yx
#: Two disjoint windows that leave out a corner the imagery reaches, which neither arm may write.
WINDOWS = [(0, 2 * CHUNK, CHUNK, WIDTH), (2 * CHUNK, HEIGHT, 0, WIDTH)]


def _two_days(items) -> dict[str, list]:
    """The day, and a second one from fewer of its sources, so the two dates differ in what they reach."""
    later = [item.clone() for item in items[1:]]
    for item in later:
        item.datetime += datetime.timedelta(days=1)
    return {"2024-06-15": items, "2024-06-16": later}


def _target(path: str, provenance: bool) -> MosaicTarget:
    return MosaicTarget(
        path=path,
        roi=ROIMetadata((0, 0, 1, 1), "EPSG:3035", GRID, WIDTH, HEIGHT),
        manifest=IngestManifest(roi_manifest_hash="abc", provenance_version=PROVENANCE_VERSION if provenance else None),
        tile_id="roi.zarr",
        crs="EPSG:3035",
        chunks=CHUNKS,
    )


def _granules(date: str, provenance: bool) -> str | None:
    return json.dumps([{"granule_id": date}]) if provenance else None


def _write_lazily(target: MosaicTarget, days: dict[str, list], load: dict, mask: np.ndarray) -> None:
    writes = []
    for date, items in days.items():
        ds = load_stac_items(items, **load, chunks=CHUNKS, geobox=GRID)
        keep = scl_valid(ds[SCL].isel(time=0).values) & mask if SCL in ds else mask
        for var in ds.data_vars:
            ds[var] = ds[var].where(mask if var in (SCL, SOURCE_INDEX_VAR) else keep, other=0)
        ds["time"] = [np.datetime64(date, "ns")]
        writes.append((ds, WINDOWS))
    write_days_windows(
        target.path,
        writes,
        roi=target.roi,
        manifest=target.manifest,
        baselines=dict.fromkeys(days, 510),
        tile_id=target.tile_id,
        crs=target.crs,
        chunks=target.chunks,
        parallel_windows=True,
        store_attrs={"census": 1},
        granules=[g for date in days if (g := _granules(date, load["source_index"]))] or None,
    )


def _read(source: tuple[Block, np.ndarray]):
    block, mask = source
    return read_block(block, mask)


def _write_blocks(target: MosaicTarget, days: dict[str, list], spec: BlockSpec, mask: np.ndarray, pool) -> None:
    writes = []
    for date, items in days.items():
        plan = plan_day(items, spec, GRID, WINDOWS)
        blocks = [BlockWrite(b.window, (b, mask[slice(*b.window[:2]), slice(*b.window[2:])])) for b in plan.blocks]
        record = {"baselines": {date: 510}, "granules": _granules(date, spec.source_index)}
        writes.append(DayBlocks(date=date, dtypes=plan.dtypes, blocks=blocks, **record))
    write_days_blocks(target, writes, pool, _read, store_attrs={"census": 1})


@pytest.fixture(autouse=True)
def sharded(monkeypatch):
    """Several inner chunks a block, as in a real mosaic, so an empty part of a block has to be left out too."""
    monkeypatch.setitem(INGEST_INNER_CHUNKS, "northing", CHUNK // 4)
    monkeypatch.setitem(INGEST_INNER_CHUNKS, "easting", CHUNK // 2)


@pytest.fixture
def disc() -> np.ndarray:
    """An ROI that misses some whole blocks and parts of others."""
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    return (yy - HEIGHT / 2) ** 2 + (xx - WIDTH / 2) ** 2 < (0.3 * WIDTH) ** 2


def _assert_same_store(blocks: str, lazy: str) -> None:
    (new, new_root), (old, old_root) = contents(blocks), contents(lazy)
    assert sorted(new) == sorted(old)
    assert [key for key in new if new[key] != old[key]] == []
    assert new_root == old_root


@pytest.mark.parametrize("provenance", [False, True], ids=["plain", "provenance"])
@pytest.mark.parametrize("sensor", ["optical", "radar"])
def test_blocks_leave_the_store_the_dask_write_leaves(tmp_path, request, disc, sensor, provenance) -> None:
    days = _two_days(request.getfixturevalue(f"{sensor}_day"))
    radar = sensor == "radar"
    load = {**(S1 if radar else S2), "source_index": provenance}
    lazy, blocks = _target(str(tmp_path / "lazy"), provenance), _target(str(tmp_path / "blocks"), provenance)

    _write_lazily(lazy, days, {**load, "post_load_fn": amplitude_to_db} if radar else load, disc)
    _write_blocks(blocks, days, BlockSpec(**load, to_db=radar, chunk_px=CHUNK), disc, InProcessPool())

    _assert_same_store(blocks.path, lazy.path)
    band = open_store_as_zarr_group(blocks.path)["0_VV" if radar else "blue"]
    assert band.shards == (1, CHUNK, CHUNK) and all(np.asarray(band[t]).any() for t in range(2))
    stored = [key for key in contents(blocks.path)[0] if key.startswith(f"{band.basename}/c/0/")]
    planned = plan_day(days["2024-06-15"], BlockSpec(**load, to_db=radar, chunk_px=CHUNK), GRID, WINDOWS).blocks
    assert 0 < len(stored) < len(planned), "no block fell outside the ROI, so leaving them out was not tested"


def test_real_worker_processes_leave_the_same_store(tmp_path, optical_day, disc) -> None:
    """Across real processes a changeset that did not come back would be missing, not shared by accident."""
    days = _two_days(optical_day)
    spec = BlockSpec(**S2, source_index=True, chunk_px=CHUNK)
    here, there = _target(str(tmp_path / "here"), True), _target(str(tmp_path / "there"), True)
    _write_blocks(here, days, spec, disc, InProcessPool())
    with BlockPool(2) as pool:
        _write_blocks(there, days, spec, disc, pool)
    _assert_same_store(there.path, here.path)

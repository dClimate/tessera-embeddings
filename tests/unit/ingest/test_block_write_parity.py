"""A day written block by block leaves exactly the store a dask write of the lazy load does.

Both arms start from the same STAC items over real GeoTIFFs. The reference is built here, from odc's
lazy load and icechunk's own dask writer: it loads each date, masks it, and writes its windows as region
writes in one session, keeping its own account of what the store's attributes must say. The other plans
each day and writes its blocks from a pool. They must leave the same chunk keys, chunk bytes, attributes
and granule lists.
"""

from __future__ import annotations

import datetime
import json

import numpy as np
import pytest
import xarray as xr
from icechunk.xarray import to_icechunk

from tessera_embeddings.config.ingest import GRANULES_ARRAY, INGEST_INNER_CHUNKS, PROVENANCE_VERSION, SOURCE_INDEX_VAR
from tessera_embeddings.ingest.block_load import SCL, Block, BlockSpec, plan_day, read_block, scl_valid
from tessera_embeddings.ingest.block_pool import BlockPool
from tessera_embeddings.ingest.roi import ROIMetadata
from tessera_embeddings.ingest.stac import load_stac_items
from tessera_embeddings.ingest.transforms import amplitude_to_db
from tessera_embeddings.storage.empty_store import create_empty_store
from tessera_embeddings.storage.manifest import IngestManifest
from tessera_embeddings.storage.zarr_store import (
    BlockWrite,
    DayBlocks,
    MosaicTarget,
    batched_region_writes,
    open_store_as_zarr_group,
    write_days_blocks,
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


def _masked_lazily(items: list, date: str, load: dict, mask: np.ndarray) -> xr.Dataset:
    ds = load_stac_items(items, **load, chunks=CHUNKS, geobox=GRID)
    keep = scl_valid(ds[SCL].isel(time=0).values) & mask if SCL in ds else mask
    for var in ds.data_vars:
        ds[var] = ds[var].where(mask if var in (SCL, SOURCE_INDEX_VAR) else keep, other=0)
    ds["time"] = [np.datetime64(date, "ns")]
    return ds


def _write_lazily(target: MosaicTarget, days: dict[str, list], load: dict, mask: np.ndarray) -> None:
    lazy = {date: _masked_lazily(items, date, load, mask) for date, items in days.items()}
    donor = next(iter(lazy.values()))
    create_empty_store(
        target.path,
        roi=target.roi,
        times=np.array([], dtype="datetime64[ns]"),
        var_dtypes={str(v): donor[v].dtype for v in donor.data_vars},
        tile_id=target.tile_id,
        crs=target.crs,
        chunks=target.chunks,
        manifest=target.manifest,
        granule_list=load["source_index"],
    )
    with batched_region_writes(target.path, message="reference") as batch:
        slots = {date: batch.append_time_slot(np.datetime64(date, "ns")) for date in days}
        for date, t in slots.items():
            if load["source_index"]:
                batch.group[GRANULES_ARRAY][t] = _granules(date, True)
        doy = [datetime.date.fromisoformat(date).timetuple().tm_yday for date in days]
        batch.group.attrs.update(baselines_applied=dict.fromkeys(days, 510), doy=doy, last_appended="now", census=1)
        for date, t in slots.items():
            for y0, y1, x0, x1 in WINDOWS:
                window = lazy[date].isel(northing=slice(y0, y1), easting=slice(x0, x1))
                region = {"time": slice(t, t + 1), "northing": slice(y0, y1), "easting": slice(x0, x1)}
                bare = window.drop_vars([c for c in ("time", "northing", "easting") if c in window.coords])
                to_icechunk(bare, batch.session, mode="r+", region=region, align_chunks=True)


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
def test_blocks_leave_the_store_a_dask_write_leaves(tmp_path, request, disc, sensor, provenance) -> None:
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

"""write_days_blocks: what it refuses, what a failure leaves, and the order blocks start in.

That it leaves the store a dask write would is ``ingest/test_block_write_parity.py``.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from affine import Affine
from odc.geo.geobox import GeoBox

from tessera_embeddings.errors import ConfigMismatchError
from tessera_embeddings.storage.empty_store import create_empty_store
from tessera_embeddings.storage.manifest import MIXED_CODE_IDENTITIES_ATTR, IngestManifest
from tessera_embeddings.storage.zarr_store import (
    BlockWrite,
    DayBlocks,
    MosaicTarget,
    get_existing_dates,
    open_repo,
    open_store_as_zarr_group,
    write_days_blocks,
)
from tests.unit.in_process_pool import InProcessPool

DTYPES = {"band": np.dtype("uint16"), "scl": np.dtype("uint8")}
QUADRANTS = [(0, 4, 0, 4), (0, 4, 4, 8), (4, 8, 0, 4), (4, 8, 4, 8)]


class _Roi:
    geobox = GeoBox((8, 8), Affine(10.0, 0.0, 0.0, 0.0, -10.0, 80.0), "EPSG:32601")
    height = 8
    width = 8


@pytest.fixture
def target(tmp_path) -> MosaicTarget:
    return MosaicTarget(
        path=str(tmp_path / "reflectance.zarr"),
        roi=_Roi(),
        manifest=IngestManifest(roi_manifest_hash="abc"),
        tile_id="roi.zarr",
        crs="EPSG:32601",
        chunks={"time": 1, "northing": 4, "easting": 4},
    )


def _read(value: int):
    """A block's pixels: its source is the value to fill it with, and a negative one is a read that fails."""
    for name, dtype in DTYPES.items():
        if value < 0 and name == "scl":
            raise OSError("the source would not read")
        yield name, np.full((4, 4), abs(value), dtype=dtype)


def _day(date: str, *values: int, **fields) -> DayBlocks:
    blocks = [BlockWrite(window, value) for window, value in zip(QUADRANTS, values, strict=False)]
    return DayBlocks(**{"date": date, "dtypes": DTYPES, "blocks": blocks, "baselines": {date: 5}, **fields})


def _write(target: MosaicTarget, *days: DayBlocks) -> InProcessPool:
    pool = InProcessPool()
    write_days_blocks(target, days, pool, _read)
    return pool


def _snapshots(target: MosaicTarget) -> list[str]:
    return [s.message for s in open_repo(target.path).ancestry(branch="main")]


def test_a_batch_is_one_commit_and_a_later_one_appends(target) -> None:
    _write(target, _day("2024-06-01", 7))
    assert _snapshots(target)[0] == "date 2024-06-01: 1 block(s)"
    before = len(_snapshots(target))
    _write(target, _day("2024-06-02", 8, 9), _day("2024-06-04"))

    assert len(_snapshots(target)) == before + 1
    assert _snapshots(target)[0] == "dates 2024-06-02..2024-06-04 (2 dates): 2 block(s)"
    group = open_store_as_zarr_group(target.path)
    band = np.asarray(group["band"])
    assert [int(band[t].sum()) for t in range(3)] == [7 * 16, 17 * 16, 0]
    assert dict(group.attrs)["baselines_applied"] == {"2024-06-01": 5, "2024-06-02": 5, "2024-06-04": 5}
    assert dict(group.attrs)["doy"] == [153, 154, 156]


def test_a_failed_block_commits_none_of_the_batch_and_the_retry_does(target) -> None:
    _write(target, _day("2024-06-01", 7))
    before = _snapshots(target)
    with pytest.raises(OSError, match="would not read"):
        _write(target, _day("2024-06-02", 8), _day("2024-06-03", 9, -1))
    assert _snapshots(target) == before

    _write(target, _day("2024-06-02", 8), _day("2024-06-03", 9, 1))
    assert get_existing_dates(target.path) == {"2024-06-01", "2024-06-02", "2024-06-03"}


def test_the_costliest_blocks_start_first_across_the_whole_batch(target) -> None:
    def day(date: str, *costs: float) -> DayBlocks:
        blocks = [BlockWrite(w, 1, cost) for w, cost in zip(QUADRANTS, costs, strict=False)]
        return _day(date, blocks=blocks)

    pool = _write(target, day("2024-06-01", 1, 5), day("2024-06-02", 3, 9))
    assert [job[-1].cost for job in pool.payloads] == [9, 5, 3, 1]


@pytest.mark.parametrize(
    ("days", "match"),
    [
        ([_day("2024-06-02", 1), _day("2024-06-01", 1)], "strictly increasing"),
        ([_day("2024-06-01", 1), _day("2024-06-01", 1)], "strictly increasing"),
        ([_day("2024-06-01", blocks=[BlockWrite((0, 4, 2, 6), 1)])], "not aligned"),
        ([_day("2024-06-01", 1, granules="[]"), _day("2024-06-02", 1)], "one granule list per date"),
    ],
    ids=["out-of-order", "duplicate", "misaligned", "a-date-without-its-list"],
)
def test_a_batch_that_cannot_be_right_is_refused_before_anything_is_written(target, days, match) -> None:
    with pytest.raises(ValueError, match=match):
        _write(target, *days)
    assert get_existing_dates(target.path) == set()


def test_a_date_in_another_dtype_is_refused_rather_than_cast(target) -> None:
    _write(target, _day("2024-06-01", 7))
    before = _snapshots(target)
    with pytest.raises(ValueError, match="band is int32, and the store holds it as uint16"):
        _write(target, _day("2024-06-02", 8, dtypes={**DTYPES, "band": np.dtype("int32")}))
    assert _snapshots(target) == before


def test_an_empty_batch_writes_nothing(target) -> None:
    _write(target)
    assert get_existing_dates(target.path) == set()


def test_a_crash_between_the_seed_and_the_first_date_is_retryable(target) -> None:
    """The seed commits an EMPTY axis, so no date exists before its pixels do.

    Seeded with its first date, a store that crashed there would hold an all-fill date that reads as
    ingested, and every retry would filter it out.
    """
    create_empty_store(
        target.path,
        roi=target.roi,
        times=np.array([], dtype="datetime64[ns]"),
        var_dtypes=DTYPES,
        tile_id=target.tile_id,
        crs=target.crs,
        chunks=target.chunks,
        manifest=target.manifest,
    )
    assert get_existing_dates(target.path) == set()
    _write(target, _day("2024-06-01", 7))
    assert get_existing_dates(target.path) == {"2024-06-01"}
    assert dict(open_store_as_zarr_group(target.path).attrs)["doy"] == [153]


def test_an_override_append_records_both_code_identities_on_the_store(target) -> None:
    """The safety argument for permitting the append: the store says, durably, that it happened."""

    def under(identity: str, **override) -> MosaicTarget:
        manifest = IngestManifest(roi_manifest_hash="abc", ingest_code_identity=identity, **override)
        return dataclasses.replace(target, manifest=manifest)

    _write(under("ing-A"), _day("2024-06-01", 7))
    with pytest.raises(ConfigMismatchError):
        _write(under("ing-B"), _day("2024-06-11", 9))  # off by default, refused before any write
    assert get_existing_dates(target.path) == {"2024-06-01"}, "a refused append must commit nothing"
    assert MIXED_CODE_IDENTITIES_ATTR not in dict(open_store_as_zarr_group(target.path).attrs)

    _write(under("ing-B", allow_ingest_code_mismatch=True), _day("2024-06-11", 9))
    assert get_existing_dates(target.path) == {"2024-06-01", "2024-06-11"}
    assert dict(open_store_as_zarr_group(target.path).attrs)[MIXED_CODE_IDENTITIES_ATTR] == ["ing-A", "ing-B"]

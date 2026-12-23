"""Parity: the S2 date loop's write modes must not change a single byte of the store.

Batching dates into one commit (``batch_dates``) and preparing the next batch while one writes
(``pipeline_dates``) are both performance options, so each, and the two composed, must
produce exactly the store plain per-date writing does. The unit tests pin each mode's
mechanics; this pins the artefact. It drives the real domain function over real GeoTIFFs, on real
worker processes and real Icechunk stores, with the provenance record on, and compares the
stores for exact equality. Only the catalogue query is synthetic.

One date sits in the MIDDLE that must FAIL the coverage gate: a skipped date must not occupy a
batch slot, shift its neighbours into the wrong commit, or be written while the pipeline
drains it — and the trailing partial batch must still flush. No network and no cassette, so
this is a ``parity`` test but not an ``integration`` one.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pystac
import pytest
import zarr

from tessera_embeddings.config.ingest import SKIPPED_DAYS_ARRAY, SKIPPED_GRANULES_ARRAY, SOURCE_INDEX_VAR
from tessera_embeddings.config.providers import PROVIDERS
from tessera_embeddings.config.satellites import S2_SCL_INVALID_CLASSES
from tessera_embeddings.ingest import s2_roi
from tessera_embeddings.ingest.block_pool import BlockPool
from tessera_embeddings.storage.zarr_store import get_existing_dates, open_repo, open_store
from tests.parity.helpers import assert_zarr_equivalent
from tests.unit.source_rasters import EAST, HARMONISED, NORTH, S2, SIZE, stac_item, write_raster

PROVIDER, COLLECTION = S2["provider"], S2["collection"]
BANDS = PROVIDERS[PROVIDER].collections[COLLECTION].bands
VALID_CLASS = next(c for c in range(12) if c not in S2_SCL_INVALID_CLASSES)
INVALID_CLASS = sorted(S2_SCL_INVALID_CLASSES)[0]

# At batch_dates=3 the dates batch as [01, 02, 03] and [04, 05], so the first batch holds a skip.
DATES = ("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05")
GATE_FAILS_ON = "2024-01-03"
#: The ROI, on a 10 m grid the 20 m sources overlap in part.
PIXELS = 96


@pytest.fixture(scope="module")
def pool() -> Iterator[BlockPool]:
    with BlockPool(2) as running:
        yield running


@pytest.fixture
def roi_zarr(tmp_path: Path) -> Path:
    """An ROI mask with a corner of sea and the attrs ``read_roi_metadata`` requires."""
    path = tmp_path / "roi.zarr"
    array = zarr.open(str(path), mode="w", shape=(PIXELS, PIXELS), chunks=(PIXELS, PIXELS), dtype="bool")
    mask = np.ones((PIXELS, PIXELS), dtype=bool)
    mask[:20, :30] = False
    array[:] = mask
    array.attrs["crs"] = "EPSG:32633"
    array.attrs["transform"] = [10.0, 0.0, EAST, 0.0, -10.0, NORTH]
    array.attrs["bbox_wgs84"] = [15.0, 45.1, 15.02, 45.16]
    return path


@pytest.fixture
def catalogue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[pystac.Item]:
    """One image a date, different on each, all cloud on the date that must fail the gate."""
    rng = np.random.default_rng(0)
    items = []
    for date in DATES:
        hrefs = {
            band: write_raster(
                tmp_path / f"{date}_{band}.tif", rng.integers(1, 9000, (SIZE, SIZE), dtype=np.uint16), EAST, NORTH, 0
            )
            for band in BANDS
        }
        scl = np.full((SIZE, SIZE), INVALID_CLASS if date == GATE_FAILS_ON else VALID_CLASS, dtype=np.uint8)
        scl[10:14] = INVALID_CLASS  # some cloud on every date, so the mask matters
        hrefs["scl"] = write_raster(tmp_path / f"{date}_scl.tif", scl, EAST, NORTH, 0)
        dtypes = {**dict.fromkeys(BANDS, "uint16"), "scl": "uint8"}
        props = {"datetime": f"{date}T10:00:00Z", "eo:cloud_cover": 5.0, "grid:code": "MGRS-33TWN"}
        props["s2:processing_baseline"] = "05.10"
        items.append(stac_item(f"S2A_33TWN_{date.replace('-', '')}_0_L2A", hrefs, EAST, NORTH, dtypes, **props))
    monkeypatch.setattr("tessera_embeddings.ingest.stac.asset_bucket", lambda _href: HARMONISED)
    monkeypatch.setattr(s2_roi, "query_stac_items", lambda **_kwargs: ([item.clone() for item in items], {}))
    return items


def _ingest(roi_zarr: Path, store_path: Path, pool: BlockPool, **mode):
    """Run the domain ingest. ``mode`` is the write mode under test; without one, plain per-date writing."""
    mode = {"batch_dates": 1, "pipeline_dates": False, **mode}
    log = logging.getLogger(f"parity-s2-batch-{mode['batch_dates']}-pipeline-{mode['pipeline_dates']}")
    log.setLevel(logging.INFO)
    return s2_roi.ingest_s2_roi_reflectance(
        roi_zarr_path=str(roi_zarr),
        start_date=DATES[0],
        end_date=DATES[-1],
        store_path=str(store_path),
        pool=pool,
        min_valid_coverage=50.0,
        provider=PROVIDER,
        collection=COLLECTION,
        log=log,
        stream_stac_monthly=False,
        provenance=True,
        **mode,
    )


def _snapshots(store: Path) -> int:
    return len(list(open_repo(str(store / "reflectance.zarr")).ancestry(branch="main")))


@pytest.mark.parity
@pytest.mark.parametrize(
    ("mode", "commits"),
    [
        pytest.param({"batch_dates": 3}, 2, id="batched"),
        pytest.param({"pipeline_dates": True}, 4, id="pipelined"),
        # Where a preparation on the background thread overlaps a BATCH's write: the
        # arrangement most likely to reorder or drop a date, and the one production uses.
        pytest.param({"batch_dates": 3, "pipeline_dates": True}, 2, id="batched-and-pipelined"),
    ],
)
def test_a_write_mode_produces_the_per_date_store(
    tmp_path: Path, pool: BlockPool, roi_zarr: Path, catalogue: list, mode: dict, commits: int
) -> None:
    """A write mode and plain per-date writing must agree byte for byte, in ``commits`` commits."""
    plain_store, mode_store = tmp_path / "plain", tmp_path / "mode"
    plain = _ingest(roi_zarr, plain_store, pool)
    moded = _ingest(roi_zarr, mode_store, pool, **mode)

    # Counters first: an identical store reached by writing a different set of dates would
    # mean the toy data, not the mode, was doing the agreeing.
    assert plain.status == moded.status == "success"
    assert plain.dates_processed == moded.dates_processed == len(DATES) - 1
    assert plain.dates_filtered_coverage == moded.dates_filtered_coverage == 1

    # An equality check over two EMPTY stores, or two that both wrote the skipped date,
    # passes; these are what stop either from being mistaken for parity.
    written = open_store(str(mode_store / "reflectance.zarr"))
    try:
        # The gated date is recorded off the time axis, with its granules (ingest/provenance.py).
        assert {*BANDS, "scl", SOURCE_INDEX_VAR, SKIPPED_DAYS_ARRAY, SKIPPED_GRANULES_ARRAY} <= set(written.data_vars)
        assert written.sizes["time"] == len(DATES) - 1
        blue = written["blue"].values
        assert blue.any(axis=(1, 2)).all() and not blue[:, :20, :30].any(), "every date has land pixels, and no sea"
    finally:
        written.close()
    assert get_existing_dates(str(mode_store / "reflectance.zarr")) == set(DATES) - {GATE_FAILS_ON}

    assert_zarr_equivalent(str(plain_store / "reflectance.zarr"), str(mode_store / "reflectance.zarr"))

    # The commit-granularity contract: per-date writing commits each date alone; batches of
    # three commit [01, 02] and [04, 05].
    assert _snapshots(plain_store) - _snapshots(mode_store) == (len(DATES) - 1) - commits

"""Parity: how the S1 leg cuts its window into batches must not change a byte of the store.

It drives the real domain function over real GeoTIFFs, on real worker processes and a real Icechunk
store, with the provenance record on. Only the catalogue and the burst census are synthetic. Every date
is one commit however it was batched, and two overlapping bursts supply each, so the fusion order
matters.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from tessera_embeddings.config.ingest import SOURCE_INDEX_VAR
from tessera_embeddings.config.providers import PROVIDERS
from tessera_embeddings.ingest import opera_query, s1_roi
from tessera_embeddings.ingest.opera_query import BURST_ACQUISITIONS, BURST_CENSUS_ATTR, BURST_ID
from tessera_embeddings.ingest.solar_days import normalize_to_solar_day
from tessera_embeddings.storage.zarr_store import get_existing_dates, open_store
from tests.parity.helpers import assert_zarr_equivalent, snapshots
from tests.unit.source_rasters import EAST, NORTH, S1, SIZE, stac_item, write_raster

DATES = ("2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05")
#: Acquisitions over the window: the second burst is seen more often, so it fuses first.
CENSUS = {"T001-000001-IW1": 3, "T001-000002-IW1": 7}


@pytest.fixture
def catalogue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two overlapping bursts a date, of float amplitudes with holes."""
    rng = np.random.default_rng(3)
    bands = PROVIDERS[S1["provider"]].collections[S1["collection"]].bands
    items = []
    for date in DATES:
        for i, burst in enumerate(CENSUS):
            x0, y1 = EAST + 200 * i, NORTH - 100 * i
            hrefs = {}
            for band in bands:
                amplitude = rng.gamma(2.0, 0.1, (SIZE, SIZE)).astype(np.float32)
                amplitude[rng.random(amplitude.shape) < 0.1] = np.nan
                hrefs[band] = write_raster(tmp_path / f"{date}_{i}_{band}.tif", amplitude, x0, y1, np.nan)
            props = {"datetime": f"{date}T05:00:00Z", BURST_ID: burst}
            stamp = f"{date.replace('-', '')}T050000Z"
            items.append(stac_item(f"OPERA_L2_RTC-S1_{burst}_{stamp}_X_S1A_30_v1.0", hrefs, x0, y1, **props))

    def provider(_orbit, _bbox, query_start, query_end, *, burst_census, mid_longitude, **_kwargs):
        def provide() -> list:
            found = [i.clone() for i in items if query_start <= i.datetime.date().isoformat() <= query_end]
            for item in found:
                item.properties[BURST_ACQUISITIONS] = burst_census.counts()[item.properties[BURST_ID]]
            return normalize_to_solar_day(found, mid_longitude=mid_longitude)

        return provide

    monkeypatch.setattr(s1_roi, "make_s1_item_provider", provider)
    monkeypatch.setattr(opera_query, "burst_acquisitions", lambda *_a, **_k: dict(CENSUS))


def _ingest(roi_zarr: Path, store_path: Path, pool, **mode):
    return s1_roi.ingest_s1_roi_sar(
        roi_zarr_path=str(roi_zarr),
        start_date="2024-01-01",
        end_date="2024-01-06",
        store_path=str(store_path),
        pool=pool,
        orbit="ascending",
        use_s3_direct=False,
        provenance=True,
        log=logging.getLogger("parity-s1"),
        **mode,
    )


@pytest.mark.parity
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param({"batch_days": 2}, id="cut-into-batches"),
        pytest.param({"batch_days": 2, "pipeline_batches": False}, id="cut-and-serial"),
    ],
)
def test_batching_the_window_leaves_the_one_batch_store(tmp_path: Path, pool, roi_zarr: Path, catalogue, mode) -> None:
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    results = [_ingest(roi_zarr, whole, pool), _ingest(roi_zarr, cut, pool, **mode)]
    assert [r.dates_processed for r in results] == [{"ascending": len(DATES)}] * 2

    whole, cut = whole / "sar_ascending.zarr", cut / "sar_ascending.zarr"
    assert get_existing_dates(str(cut)) == set(DATES)
    written = open_store(str(cut))
    try:
        assert written.attrs[BURST_CENSUS_ATTR]["counts"] == CENSUS
        vv = written["0_VV"].values
        assert vv.dtype == np.uint16 and vv.any(axis=(1, 2)).all() and not vv[:, :20, :30].any()
        both = written[SOURCE_INDEX_VAR].values
        assert set(np.unique(both)) == {0, 1, 2}, "both bursts must supply pixels, or the order was not tested"
    finally:
        written.close()
    assert_zarr_equivalent(whole, cut)
    assert snapshots(whole) == snapshots(cut), "one commit a date, however the window was cut"

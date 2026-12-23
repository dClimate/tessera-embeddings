"""Fixtures shared by the ingest subject's tests."""

from types import SimpleNamespace

import numpy as np
import pystac
import pytest
import zarr

from tessera_embeddings.config.providers import PROVIDERS
from tessera_embeddings.ingest import live_windows, opera_query, provenance, s1_roi
from tessera_embeddings.ingest.block_load import DayPlan
from tests.unit.source_rasters import EAST, GRID, HARMONISED, NORTH, RAW, S1, S2, SIZE, stac_item, write_raster


@pytest.fixture
def s1_leg_offline(monkeypatch):
    """Stub every read the S1 leg makes that a domain test does not assert on.

    The ROI's metadata, the run's live windows (one 1x1 window), the item provider, each day's plan
    (one block a window) and the ROI store's provenance. What a test is about (the catalogue, the writes, the
    store's existing dates) it patches itself.
    """

    def plan_day(items, spec, _geobox, windows):
        if spec.source_index:
            provenance.stamp_fusion_positions(items, items)
        blocks = tuple(SimpleNamespace(window=window, cost=1) for window in windows)
        return DayPlan(items[0].datetime.date(), blocks, {"0_VV": np.dtype("uint16")})

    monkeypatch.setattr(s1_roi, "plan_day", plan_day)
    monkeypatch.setattr(
        s1_roi,
        "read_roi_metadata",
        lambda _p, **_k: type("M", (), {"geobox": object(), "native_crs": "EPSG:32635", "bbox_wgs84": (0, 0, 1, 1)})(),
    )
    monkeypatch.setattr(
        live_windows, "live_windows_for_mask", lambda *a, **k: [type("W", (), {"y0": 0, "y1": 1, "x0": 0, "x1": 1})()]
    )
    monkeypatch.setattr(s1_roi, "make_s1_item_provider", lambda *a, **k: lambda: [])
    # The burst census: nothing recorded on the store, and the catalogue's counts answered at once.
    monkeypatch.setattr(s1_roi, "get_root_attr", lambda _store, _key, **_kw: None)
    monkeypatch.setattr(opera_query, "burst_acquisitions", lambda *_a, **_k: {"T001-000001-IW1": 2})
    # The store is faked, so the record of days given up whole is too.
    monkeypatch.setattr(provenance, "record_skipped_days", lambda *_a, **_k: None)
    monkeypatch.setattr(s1_roi.IngestManifest, "from_roi_store", classmethod(lambda _c, _p, **_k: object()))


@pytest.fixture
def mask_store(tmp_path):
    """Write a bool mask as a Zarr ROI store in 4-pixel chunks and return its path."""

    def write(mask: np.ndarray) -> str:
        path = str(tmp_path / "roi.zarr")
        z = zarr.open(path, mode="w", shape=mask.shape, chunks=(4, 4), dtype="bool")
        z[:] = mask
        return path

    return write


@pytest.fixture
def optical_day(tmp_path, monkeypatch) -> list[pystac.Item]:
    """Three overlapping tiles from two producers: one raw, owed the offset, and two harmonised.

    The last declares no reflectance dtype, as an item need not. odc takes the day's dtype from the
    first, so a block only the last one reaches must still come back as uint16.
    """
    rng = np.random.default_rng(0)
    bands = PROVIDERS[S2["provider"]].collections[S2["collection"]].bands
    items, buckets = [], {}
    for i, (dx, dy, bucket, tile) in enumerate(
        [(0, 0, RAW, "33TWN"), (600, 0, HARMONISED, "33TXN"), (0, -500, HARMONISED, "33TWM")]
    ):
        x0, y1 = EAST + dx, NORTH + dy
        hrefs = {}
        for band in bands:
            dn = rng.integers(1, 9000, (SIZE, SIZE), dtype=np.uint16)
            dn[rng.random(dn.shape) < 0.1] = 0  # holes the next source in the fuse fills
            hrefs[band] = write_raster(tmp_path / f"{i}_{band}.tif", dn, x0, y1, 0)
        scl = rng.integers(0, 12, (SIZE, SIZE), dtype=np.uint8)
        hrefs["scl"] = write_raster(tmp_path / f"{i}_scl.tif", scl, x0, y1, 0)
        buckets.update(dict.fromkeys(hrefs.values(), bucket))
        items.append(
            stac_item(
                f"S2A_{tile}_20240615_0_L2A",
                hrefs,
                x0,
                y1,
                {"scl": "uint8"} if i == 2 else {**dict.fromkeys(bands, "uint16"), "scl": "uint8"},
                **{"s2:processing_baseline": "05.10", "eo:cloud_cover": 10.0 * i, "grid:code": f"MGRS-{tile}"},
            )
        )
    # A local file addresses no bucket, so only the href-to-bucket step is stubbed.
    monkeypatch.setattr("tessera_embeddings.ingest.stac.asset_bucket", buckets.get)
    return items


@pytest.fixture
def radar_day(tmp_path) -> list[pystac.Item]:
    rng = np.random.default_rng(1)
    items = []
    for i, (dx, dy) in enumerate([(0, 0), (500, -300)]):
        hrefs = {}
        for band in PROVIDERS[S1["provider"]].collections[S1["collection"]].bands:
            amplitude = rng.gamma(2.0, 0.1, (SIZE, SIZE)).astype(np.float32)
            amplitude[rng.random(amplitude.shape) < 0.1] = np.nan
            amplitude[0, :5] = 0
            hrefs[band] = write_raster(tmp_path / f"{i}_{band}.tif", amplitude, EAST + dx, NORTH + dy, np.nan)
        items.append(stac_item(f"OPERA_L2_RTC-S1_T{i}", hrefs, EAST + dx, NORTH + dy))
    return items


@pytest.fixture
def roi_mask() -> np.ndarray:
    h, w = GRID.shape.yx
    yy, xx = np.mgrid[:h, :w]
    return (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (0.48 * w) ** 2

"""A block read on its own is the chunk the lazy load would have computed.

The reference arm is the lazy path itself: ``load_stac_items`` plus the masks the drivers apply.
Both arms read the same real GeoTIFFs, on a grid the sources are not aligned to, so every pixel is
resampled and a block that clipped or resampled against anything but the whole grid would show.
"""

from __future__ import annotations

import pathlib
import pickle

import numpy as np
import pystac
import pytest
import rasterio
from odc.geo.geobox import GeoBox
from pyproj import Transformer
from rasterio.transform import from_origin

from tessera_embeddings.config.ingest import SOURCE_INDEX_VAR
from tessera_embeddings.config.providers import PROVIDERS
from tessera_embeddings.ingest import block_load
from tessera_embeddings.ingest.block_load import SCL, BlockSpec, blocks_in, count_valid, plan_day, read_block, scl_valid
from tessera_embeddings.ingest.stac import HeterogeneousProducerError, load_stac_items
from tessera_embeddings.ingest.transforms import amplitude_to_db

UTM = "EPSG:32633"
EAST, NORTH = 500_000.0, 5_000_000.0
RES, SIZE = 20, 48  # one source tile: 960 m
CHUNK = 32
RAW, HARMONISED = "sentinel-s2-l2a", "sentinel-cogs"

S2 = {"provider": "earth-search", "collection": "sentinel-2-l2a", "extra_bands": ["scl"]}
S1 = {"provider": "cmr-asf", "collection": "opera-rtc-s1"}

#: A grid rotated against the sources' (another projection), 5 by 4 blocks with a short last row.
GRID = GeoBox.from_bbox((EAST - 100, NORTH - 1500, EAST + 1180, NORTH + 40), UTM, resolution=10).to_crs("EPSG:3035")


def _raster(path: pathlib.Path, pixels: np.ndarray, x0: float, y1: float, nodata: float) -> str:
    with rasterio.open(
        path, "w", driver="GTiff", height=SIZE, width=SIZE, count=1, dtype=pixels.dtype, crs=UTM,
        nodata=nodata, transform=from_origin(x0, y1, RES, RES),
    ) as dst:  # fmt: skip
        dst.write(pixels, 1)
    return str(path)


def _item(
    iid: str, hrefs: dict[str, str], x0: float, y1: float, dtypes: dict[str, str] | None = None, **props: object
) -> pystac.Item:
    to_wgs = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    ring = [(x0, y1), (x0 + RES * SIZE, y1), (x0 + RES * SIZE, y1 - RES * SIZE), (x0, y1 - RES * SIZE), (x0, y1)]
    lonlat = [list(to_wgs.transform(*p)) for p in ring]
    lons, lats = zip(*lonlat, strict=True)
    return pystac.Item.from_dict(
        {
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": iid,
            "geometry": {"type": "Polygon", "coordinates": [lonlat]},
            "bbox": [min(lons), min(lats), max(lons), max(lats)],
            "properties": {
                "datetime": "2024-06-15T12:00:00Z",
                "proj:epsg": 32633,
                "proj:shape": [SIZE, SIZE],
                "proj:transform": [RES, 0, x0, 0, -RES, y1, 0, 0, 1],
                **props,
            },
            "links": [],
            "assets": {
                k: {
                    "href": h,
                    "type": "image/tiff",
                    "roles": ["data"],
                    **({"raster:bands": [{"data_type": dtypes[k], "nodata": 0}]} if dtypes and k in dtypes else {}),
                }
                for k, h in hrefs.items()
            },
            "stac_extensions": [],
        }
    )  # fmt: skip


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
            hrefs[band] = _raster(tmp_path / f"{i}_{band}.tif", dn, x0, y1, 0)
        scl = rng.integers(0, 12, (SIZE, SIZE), dtype=np.uint8)
        hrefs[SCL] = _raster(tmp_path / f"{i}_scl.tif", scl, x0, y1, 0)
        buckets.update(dict.fromkeys(hrefs.values(), bucket))
        items.append(
            _item(
                f"S2A_{tile}_20240615_0_L2A",
                hrefs,
                x0,
                y1,
                {SCL: "uint8"} if i == 2 else {**dict.fromkeys(bands, "uint16"), SCL: "uint8"},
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
            hrefs[band] = _raster(tmp_path / f"{i}_{band}.tif", amplitude, EAST + dx, NORTH + dy, np.nan)
        items.append(_item(f"OPERA_L2_RTC-S1_T{i}", hrefs, EAST + dx, NORTH + dy))
    return items


@pytest.fixture
def roi_mask() -> np.ndarray:
    h, w = GRID.shape.yx
    yy, xx = np.mgrid[:h, :w]
    return (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (0.48 * w) ** 2


def _whole(shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    return [(0, shape[0], 0, shape[1])]


def _by_blocks(plan, mask: np.ndarray) -> dict[str, np.ndarray]:
    """The day assembled from its blocks, each crossing a pickle as it would on its way to a worker."""
    out = {name: np.zeros(GRID.shape.yx, dtype=dtype) for name, dtype in plan.dtypes.items()}
    for block in plan.blocks:
        y0, y1, x0, x1 = block.window
        sent = pickle.loads(pickle.dumps(block))
        for name, pixels in read_block(sent, mask[y0:y1, x0:x1]):
            assert pixels.dtype == out[name].dtype
            out[name][y0:y1, x0:x1] = pixels
    return out


def _agree(blocks: dict[str, np.ndarray], lazy) -> None:
    assert set(blocks) == {str(v) for v in lazy.data_vars}
    for name, pixels in blocks.items():
        want = lazy[name].isel(time=0).values
        assert pixels.dtype == want.dtype, name
        np.testing.assert_array_equal(pixels, want, err_msg=name)
        assert pixels.any(), f"{name} is empty, so the comparison shows nothing"


CHUNKS = {"time": 1, "northing": CHUNK, "easting": CHUNK}


@pytest.mark.parametrize("source_index", [False, True], ids=["plain", "provenance"])
def test_optical_blocks_are_the_lazy_load(optical_day, roi_mask, source_index) -> None:
    lazy = load_stac_items(optical_day, **S2, chunks=CHUNKS, geobox=GRID, source_index=source_index).compute()
    keep = scl_valid(lazy[SCL].isel(time=0).values) & roi_mask
    for var in lazy.data_vars:
        lazy[var] = lazy[var].where(roi_mask if var in (SCL, SOURCE_INDEX_VAR) else keep, other=0)

    plan = plan_day(optical_day, BlockSpec(**S2, source_index=source_index, chunk_px=CHUNK), GRID, _whole(GRID.shape))

    assert plan.dtypes["blue"] == np.uint16
    _agree(_by_blocks(plan, roi_mask), lazy)
    counted = sum(count_valid(b, roi_mask[b.window[0] : b.window[1], b.window[2] : b.window[3]]) for b in plan.blocks)
    assert counted == keep.sum()
    if source_index:
        assert set(np.unique(lazy[SOURCE_INDEX_VAR])) == {0, 1, 2, 3}, "every tile must supply pixels"


@pytest.mark.parametrize("source_index", [False, True], ids=["plain", "provenance"])
def test_radar_blocks_are_the_lazy_load(radar_day, roi_mask, source_index) -> None:
    lazy = load_stac_items(
        radar_day, **S1, chunks=CHUNKS, geobox=GRID, post_load_fn=amplitude_to_db, source_index=source_index
    ).compute()
    for var in lazy.data_vars:
        lazy[var] = lazy[var].where(roi_mask, other=0)

    spec = BlockSpec(**S1, source_index=source_index, to_db=True, chunk_px=CHUNK)
    plan = plan_day(radar_day, spec, GRID, _whole(GRID.shape))

    _agree(_by_blocks(plan, roi_mask), lazy)


def test_a_block_carries_only_the_sources_that_reach_it(optical_day) -> None:
    plan = plan_day(optical_day, BlockSpec(**S2, source_index=True, chunk_px=CHUNK), GRID, _whole(GRID.shape))
    per_block = [len(b.bands["blue"].sources) for b in plan.blocks]
    assert per_block == sorted(per_block, reverse=True), "the slowest blocks must start first"
    assert (per_block[0], per_block[-1]) == (3, 1)
    # A position is the granule's place in the DAY's fuse, whichever others reach the block.
    seen = {s.uri: s.driver_data["fusion_position"] for b in plan.blocks for s in b.bands[SCL].sources}
    assert [seen[i.assets[SCL].href] for i in optical_day] == [0, 1, 2]


def test_blocks_no_source_reaches_are_left_out(optical_day) -> None:
    far = GeoBox.from_bbox((EAST, NORTH - 960, EAST + 6400, NORTH), UTM, resolution=10)
    plan = plan_day(optical_day[:1], BlockSpec(**S2, chunk_px=CHUNK), far, _whole(far.shape))
    assert plan.blocks
    assert max(b.window[3] for b in plan.blocks) < 200


def test_only_the_windows_asked_for_are_planned(optical_day) -> None:
    plan = plan_day(optical_day, BlockSpec(**S2, chunk_px=CHUNK), GRID, [(32, 64, 32, 96)])
    assert sorted(b.window for b in plan.blocks) == [(32, 64, 32, 64), (32, 64, 64, 96)]


def test_overlapping_windows_name_a_block_once() -> None:
    assert blocks_in([(0, 64, 0, 32), (32, 70, 0, 32)], 32) == [(0, 0), (1, 0), (2, 0)]


def test_a_day_that_cannot_be_decided_refuses_while_planning(optical_day, monkeypatch) -> None:
    monkeypatch.setattr("tessera_embeddings.ingest.stac.asset_bucket", lambda _href: "a-bucket-nobody-classified")
    monkeypatch.setattr(block_load, "_fill_nd_slice", lambda *_a, **_k: pytest.fail("a pixel was read"))
    with pytest.raises(HeterogeneousProducerError):
        plan_day(optical_day, BlockSpec(**S2, chunk_px=CHUNK), GRID, _whole(GRID.shape))


def test_items_from_two_solar_days_are_refused(optical_day) -> None:
    optical_day[1].datetime = optical_day[1].datetime.replace(day=16)
    with pytest.raises(ValueError, match="one solar day"):
        plan_day(optical_day, BlockSpec(**S2, chunk_px=CHUNK), GRID, _whole(GRID.shape))

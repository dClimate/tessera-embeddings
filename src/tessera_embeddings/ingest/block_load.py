"""One date's imagery, planned once and read block by block, with no task graph.

:func:`plan_day` runs in the driver, once per date. It makes every decision that depends on the whole
day: which copy of each image is used, the fusion order and the positions stamped from it, the BOA
offset each source is owed, each band's dtype and nodata, and which sources reach which block. What it
returns for a block is a :class:`Block`, small enough to pickle, that holds only that block's sources.
:func:`read_block` runs in a worker process and turns a block into finished pixels.

**The pixels are odc's.** The plan is made with odc-stac's own parsing, grouping and binning over the
whole grid, and a block is read with the call odc's dask loader makes for the same chunk. A block is
therefore the chunk the lazy load would have computed, not a smaller load that has to be shown to
agree with it: odc takes dtype and nodata from the first item it is given, and clips and resamples
against the grid it is given, so a separate load of each block could differ in both.
"""

from __future__ import annotations

import datetime
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import xarray as xr
from odc.geo.geobox import GeoBox, GeoboxTiles
from odc.loader import RasterLoadParams, RasterSource, RioDriver, resolve_load_cfg
from odc.loader._builder import _fill_nd_slice

# Private, like the parser `stac.py` subclasses, and covered by the same upper bound on odc-stac.
# These four are what `odc.stac.load` itself calls, in this order, before it builds a graph.
from odc.stac._mdtools import parse_items
from odc.stac._stac_load import _collection, _group_items, _tyx_bins

from tessera_embeddings.config.ingest import INGEST_CHUNK_SIZE, SOURCE_INDEX_VAR
from tessera_embeddings.config.satellites import S2_SCL_INVALID_CLASSES
from tessera_embeddings.ingest.provenance import unpack
from tessera_embeddings.ingest.roi import RoiMask
from tessera_embeddings.ingest.stac import LoadSpec, bands_and_resampling, select_for_load, source_reader
from tessera_embeddings.ingest.transforms import amplitude_to_db_pixels
from tessera_embeddings.storage.zarr_store import BlockWrite

Window = tuple[int, int, int, int]

#: The Sentinel-2 scene classification band: it decides which pixels of the others are kept.
SCL = "scl"


@dataclass(frozen=True)
class BandPlan:
    """One band of one block: how to read it, and its sources in fusion order."""

    cfg: RasterLoadParams
    sources: tuple[RasterSource, ...]


@dataclass(frozen=True)
class Block:
    """Everything a worker needs to read one block of one date."""

    window: Window
    """``(y0, y1, x0, x1)`` in the full grid's pixels."""
    geobox: GeoBox
    bands: Mapping[str, BandPlan]
    env: Mapping[str, Any]
    """The GDAL settings captured in the driver, applied around every read."""
    index_asset: str | None = None
    index_native: tuple[np.dtype, float] | None = None
    to_db: bool = False
    """See :attr:`BlockSpec.to_db`."""

    @property
    def cost(self) -> int:
        """Relative time to read: the source reads the block takes."""
        return sum(len(band.sources) for band in self.bands.values())

    def hrefs(self) -> Iterator[str]:
        """Every object the block reads."""
        return (source.uri for band in self.bands.values() for source in band.sources)


@dataclass(frozen=True)
class DayPlan:
    """One solar day, ready to be read block by block."""

    date: datetime.date
    blocks: tuple[Block, ...]
    """The blocks some source reaches, among those asked for, slowest first. The rest would be all fill."""
    dtypes: Mapping[str, np.dtype]
    """Every variable the day yields and its dtype, in load order: the store's schema."""


def blocks_in(windows: Iterable[Window], chunk_px: int = INGEST_CHUNK_SIZE) -> list[tuple[int, int]]:
    """The ``(row, column)`` block indices that chunk-aligned windows cover, without repeats."""
    seen: dict[tuple[int, int], None] = {}
    for y0, y1, x0, x1 in windows:
        for iy in range(y0 // chunk_px, -(-y1 // chunk_px)):
            for ix in range(x0 // chunk_px, -(-x1 // chunk_px)):
                seen[iy, ix] = None
    return list(seen)


def split_windows(windows: Iterable[Window], chunk_px: int = INGEST_CHUNK_SIZE) -> Iterator[Window]:
    """Chunk-aligned windows cut into pieces of one block each."""
    for y0, y1, x0, x1 in windows:
        for y in range(y0, y1, chunk_px):
            for x in range(x0, x1, chunk_px):
                yield y, min(y + chunk_px, y1), x, min(x + chunk_px, x1)


@dataclass(frozen=True, kw_only=True)
class BlockSpec(LoadSpec):
    """A load read block by block."""

    to_db: bool = False
    """Radar: convert linear amplitude to scaled dB, as the lazy load's post-load transform does."""
    chunk_px: int = INGEST_CHUNK_SIZE


def plan_day(items: list[Any], spec: BlockSpec, geobox: GeoBox, windows: Sequence[Window]) -> DayPlan:
    """Plan the blocks of ``windows`` for one solar day's ``items``. Reads no imagery.

    ``items`` must already be normalised to their solar day, and all belong to one.

    Raises:
        HeterogeneousProducerError: a source's BOA offset cannot be decided.
        ValueError: the items span more than one solar day, or a band is not in the first item.
    """
    if not items:
        raise ValueError("No items to plan")
    selection = select_for_load(items, spec)
    bands, band_resampling = bands_and_resampling(selection.config, spec.extra_bands, spec.resampling)
    driver = selection.driver or RioDriver()

    parsed = list(parse_items(selection.items, md_plugin=selection.parser))
    selection.report_offsets()
    resolved = _collection(parsed).resolve_bands(bands)
    names = list(resolved)
    load_cfg = cast("dict[str, RasterLoadParams]", resolve_load_cfg(resolved, band_resampling))
    ((mid_lon, _),) = geobox.extent.centroid.to_crs("epsg:4326").points
    groups = _group_items(
        selection.items,
        parsed,
        "solar_day",
        mid_lon,
        preserve_original_order=selection.config.fusion_order is not None,
    )
    if len(groups) != 1:
        raise ValueError(f"plan_day plans one solar day; these items hold {len(groups)}")

    tiles = GeoboxTiles(geobox, (spec.chunk_px, spec.chunk_px))
    reach = {(iy, ix): found for (_, iy, ix), found in _tyx_bins(groups, parsed, tiles)}
    sources = [item.resolve_bands(names) for item in parsed]
    env, native = driver.capture_env(), selection.index_native()

    blocks = []
    for iy, ix in blocks_in(windows, spec.chunk_px):
        if not (found := reach.get((iy, ix))):
            continue
        ys, xs = tiles.roi[iy, ix]
        blocks.append(
            Block(
                window=(ys.start, ys.stop, xs.start, xs.stop),
                geobox=cast("GeoBox", tiles[iy, ix]),
                bands={
                    name: BandPlan(cfg, tuple(s for i in found if isinstance(s := sources[i].get(name), RasterSource)))
                    for name, cfg in load_cfg.items()
                },
                env=env,
                index_asset=selection.index_asset,
                index_native=native,
                to_db=spec.to_db,
            )
        )

    # Most sources first. A date is done when its slowest block is, so the slow ones must not start last.
    blocks.sort(key=lambda b: -b.cost)
    dtypes = {name: np.dtype(np.uint16 if spec.to_db else cfg.dtype) for name, cfg in load_cfg.items()}
    if native is not None:
        if not spec.to_db:
            dtypes[cast("str", selection.index_asset)] = native[0]
        dtypes[SOURCE_INDEX_VAR] = np.dtype(np.uint16)
    return DayPlan(selection.items[0].datetime.date(), tuple(blocks), dtypes)


def _read_band(block: Block, name: str) -> dict[str, np.ndarray]:
    """One band's fused pixels, and the source index with them where this band carries it."""
    plan = block.bands[name]
    pixels = np.empty(block.geobox.shape.yx, dtype=plan.cfg.dtype)
    driver = RioDriver()
    with driver.restore_env(dict(block.env), driver.new_load(block.geobox)) as ctx:
        _fill_nd_slice([source_reader(s, ctx) for s in plan.sources], block.geobox, plan.cfg, pixels)
    index = None
    if name == block.index_asset and block.index_native is not None:
        band, index = (part.values for part in unpack(xr.DataArray(pixels), *block.index_native))
        pixels = band
    if block.to_db:
        pixels = amplitude_to_db_pixels(pixels)
    return {name: pixels} if index is None else {name: pixels, SOURCE_INDEX_VAR: index}


def scl_valid(scl: np.ndarray) -> np.ndarray:
    """Which pixels the scene classification says are usable observations."""
    return np.isin(scl, np.array(sorted(S2_SCL_INVALID_CLASSES), dtype=scl.dtype), invert=True)


def count_valid(block: Block, roi_mask: np.ndarray) -> int:
    """The block's usable pixels inside the ROI: its share of the date's coverage count."""
    return int((scl_valid(_read_band(block, SCL)[SCL]) & roi_mask).sum())


def read_block(block: Block, roi_mask: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
    """Read one block, yielding each finished variable as soon as it is ready.

    One at a time, so a worker holds one band's pixels rather than the whole block's. Every variable
    is 0 outside ``roi_mask``. Where the block has a scene classification, that is read first and the
    reflectance bands are also 0 wherever it calls the pixel unusable; the classification itself and
    the source index are not, because they describe cloudy pixels too.
    """
    keep = roi_mask
    names = list(block.bands)
    if SCL in block.bands:
        names.sort(key=lambda n: n != SCL)
    for name in names:
        for var, pixels in _read_band(block, name).items():
            if var == SCL:
                keep = roi_mask & scl_valid(pixels)
            mask = roi_mask if var in (SCL, SOURCE_INDEX_VAR) else keep
            yield var, np.where(mask, pixels, pixels.dtype.type(0))


# ------------------------------------------------------------------------------ what a pool runs


@dataclass(frozen=True)
class RoiBlock:
    """A block and the ROI mask that decides which of its pixels are kept. The worker reads both."""

    mask: RoiMask
    block: Block


def blocks_to_write(plan: DayPlan, mask: RoiMask) -> list[BlockWrite]:
    """A day's blocks as the store's writer takes them, for :func:`read_in_roi` to read."""
    return [BlockWrite(block.window, RoiBlock(mask, block), block.cost) for block in plan.blocks]


def count_roi(job: tuple[RoiMask, Window]) -> int:
    """The ROI's pixels in one window."""
    mask, window = job
    return int(mask.read(window).sum())


def count_valid_in_roi(job: RoiBlock) -> int:
    """:func:`count_valid` for one block, reading its mask."""
    return count_valid(job.block, job.mask.read(job.block.window))


def read_in_roi(job: RoiBlock) -> Iterator[tuple[str, np.ndarray]]:
    """:func:`read_block` for one block, reading its mask."""
    return read_block(job.block, job.mask.read(job.block.window))

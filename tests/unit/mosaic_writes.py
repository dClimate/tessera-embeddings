"""Writing small in-memory dates into a mosaic, for tests whose subject is what the store then holds."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

import numpy as np
import xarray as xr

from tessera_embeddings.ingest.block_load import split_windows
from tessera_embeddings.storage.zarr_store import BlockWrite, DayBlocks, MosaicTarget, write_days_blocks
from tests.unit.in_process_pool import InProcessPool


def _pixels(source: dict[str, np.ndarray]) -> Iterator[tuple[str, np.ndarray]]:
    yield from source.items()


def day_blocks(
    ds: xr.Dataset,
    windows: Sequence[tuple[int, int, int, int]],
    target: MosaicTarget,
    baselines: Mapping[str, int] | None = None,
    granules: str | None = None,
) -> DayBlocks:
    """One date's dataset (``time`` size 1) as the blocks of ``windows``."""
    arrays = {str(name): np.asarray(ds[name].isel(time=0)) for name in ds.data_vars}
    blocks = [
        BlockWrite((y0, y1, x0, x1), {name: pixels[y0:y1, x0:x1] for name, pixels in arrays.items()})
        for y0, y1, x0, x1 in split_windows(windows, target.chunks["northing"])
    ]
    return DayBlocks(
        date=str(ds.time.values[0])[:10],
        dtypes={name: pixels.dtype for name, pixels in arrays.items()},
        blocks=blocks,
        baselines=baselines or {},
        granules=granules,
    )


def write_days(target: MosaicTarget, days: Sequence[DayBlocks]) -> None:
    """Write ``days`` in one commit."""
    write_days_blocks(target, days, InProcessPool(), _pixels)

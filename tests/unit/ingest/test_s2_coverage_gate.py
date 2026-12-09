"""The S2 per-date coverage gate (pure, offline).

The gate decides which solar days are ingested at all, and the ingest marker makes
that decision permanent for a (zone, year) — a wrongly-dropped date is not
retried and a wrongly-kept one pollutes the mosaic. It also has to keep BOTH sides
of its ratio cropped to the same windows: cropping only the numerator still yields
a plausible-looking percentage, which is the failure these tests exist to catch.

The numerator is the SCL validity reduce in ``_coverage_from_scl``; the denominator is the ROI
pixel total from ``_sum_over_windows``. Cropping both is sound only because the ROI mask is
False everywhere outside the derived windows, so the denominator tests pin that property
against windows produced by the real derivation.
"""

from __future__ import annotations

from types import SimpleNamespace

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.geom import box

from tessera_embeddings.config.satellites import S2_SCL_INVALID_CLASSES
from tessera_embeddings.ingest.live_windows import (
    live_windows_for_mask,
    merge_bands,
    row_band_windows,
    windows_for_date,
)
from tessera_embeddings.ingest.s2_roi import _coverage_from_scl, _sum_over_windows

CHUNK = 4
VALID_CLASS = next(c for c in range(12) if c not in S2_SCL_INVALID_CLASSES)
INVALID_CLASS = sorted(S2_SCL_INVALID_CLASSES)[0]


class _SyncClient:
    """Stands in for the distributed client: computes on the calling thread.

    The gate submits its windowed reduce through ``client.compute`` rather than a
    bare ``.compute()``, because it may run off the driver thread and must reach the
    caller's scheduler rather than whichever one dask resolves by default. These
    tests are about the gate's arithmetic, so the stub computes locally and hands
    back the future's ``.result()`` interface.
    """

    @staticmethod
    def compute(collection):
        return SimpleNamespace(result=collection.compute)


SYNC_CLIENT = _SyncClient()


def _scl(values: np.ndarray) -> xr.DataArray:
    return xr.DataArray(
        da.from_array(values.astype("uint8"), chunks=(CHUNK, CHUNK)),
        dims=("northing", "easting"),
    )


def _mask(values: np.ndarray) -> da.Array:
    return da.from_array(values.astype(bool), chunks=(CHUNK, CHUNK))


def test_passes_when_validity_clears_the_threshold():
    scl = _scl(np.full((CHUNK, CHUNK), VALID_CLASS))
    roi = _mask(np.ones((CHUNK, CHUNK)))
    passes, any_valid = _coverage_from_scl(scl, roi, CHUNK * CHUNK, 50.0, SYNC_CLIENT, windows=[(0, CHUNK, 0, CHUNK)])
    assert passes
    assert any_valid is not None


def test_fails_when_validity_is_below_the_threshold():
    scl = _scl(np.full((CHUNK, CHUNK), INVALID_CLASS))
    roi = _mask(np.ones((CHUNK, CHUNK)))
    passes, any_valid = _coverage_from_scl(scl, roi, CHUNK * CHUNK, 50.0, SYNC_CLIENT, windows=[(0, CHUNK, 0, CHUNK)])
    assert not passes
    assert any_valid is None, "a failed date must not hand back a validity mask the caller could use"


def test_only_the_declared_invalid_classes_are_excluded():
    """The gate's meaning rides entirely on this set — an off-by-one silently
    reclassifies every pixel in the campaign.
    """
    values = np.full((CHUNK, CHUNK), VALID_CLASS)
    values[0, :] = INVALID_CLASS
    scl = _scl(values)
    roi = _mask(np.ones((CHUNK, CHUNK)))
    _, any_valid = _coverage_from_scl(scl, roi, CHUNK * CHUNK, 0.0, SYNC_CLIENT, windows=[(0, CHUNK, 0, CHUNK)])
    got = np.asarray(any_valid.compute())
    assert not got[0, :].any()
    assert got[1:, :].all()


def test_cropped_count_equals_the_full_extent_count():
    """Both sides of the ratio must be cropped together.

    The ROI mask is False outside every window, so summing over the windows must
    give the same numerator as summing the whole grid. If only one side were
    cropped the percentage would still look reasonable — hence asserting the
    equality rather than the percentage.
    """
    rng = np.random.default_rng(20260725)
    values = np.where(rng.random((4 * CHUNK, 4 * CHUNK)) < 0.5, VALID_CLASS, INVALID_CLASS)
    roi_arr = np.zeros((4 * CHUNK, 4 * CHUNK), dtype=bool)
    roi_arr[0:CHUNK, 0:CHUNK] = True  # live only in one chunk...
    roi_arr[2 * CHUNK : 3 * CHUNK, CHUNK : 2 * CHUNK] = True  # ...and one other
    windows = [(0, CHUNK, 0, CHUNK), (2 * CHUNK, 3 * CHUNK, CHUNK, 2 * CHUNK)]
    total = int(roi_arr.sum())

    valid_full = int((np.isin(values, list(S2_SCL_INVALID_CLASSES), invert=True) & roi_arr).sum())
    # Threshold set just at the true percentage, so a miscounted numerator flips the verdict.
    threshold = 100.0 * valid_full / total
    passes, _ = _coverage_from_scl(_scl(values), _mask(roi_arr), total, threshold, SYNC_CLIENT, windows=windows)
    assert passes, "the windowed numerator under-counted relative to the full extent"
    passes_above, _ = _coverage_from_scl(
        _scl(values), _mask(roi_arr), total, threshold + 0.01, SYNC_CLIENT, windows=windows
    )
    assert not passes_above, "the windowed numerator over-counted relative to the full extent"


def test_any_valid_stays_lazy_under_windows():
    """Materialising the validity mask would undo the cropping it exists to enable —
    the whole grid is orders of magnitude larger than the windows.
    """
    scl = _scl(np.full((4 * CHUNK, 4 * CHUNK), VALID_CLASS))
    roi = _mask(np.ones((4 * CHUNK, 4 * CHUNK)))
    _, any_valid = _coverage_from_scl(scl, roi, 16 * CHUNK * CHUNK, 0.0, SYNC_CLIENT, windows=[(0, CHUNK, 0, CHUNK)])
    assert hasattr(any_valid.data, "dask"), "any_valid was computed rather than left lazy"


def test_all_valid_passes_at_a_100_percent_threshold():
    """The top boundary is inclusive; the 0% boundary is covered above."""
    threshold = 100.0
    scl = _scl(np.full((CHUNK, CHUNK), VALID_CLASS))
    roi = _mask(np.ones((CHUNK, CHUNK)))
    passes, _ = _coverage_from_scl(scl, roi, CHUNK * CHUNK, threshold, SYNC_CLIENT, windows=[(0, CHUNK, 0, CHUNK)])
    assert passes


def test_an_roi_with_no_live_pixel_fails_the_date_instead_of_dividing_by_zero():
    """An all-ocean ROI yields no live window, so the coverage denominator is zero.

    ``_sum_over_windows`` returns 0 for an empty window list — documented behaviour, not
    an accident — and the ratio below then raised ``ZeroDivisionError`` from inside the
    per-date gate. The campaign never sees it (``zone_has_live_tiles`` screens all-ocean
    zones out before ingest), but the public ROI ingest has no such preflight, so an ROI
    over open water crashed rather than reporting that it had nothing to ingest.
    """
    scl = _scl(np.full((CHUNK, CHUNK), VALID_CLASS))
    roi = _mask(np.zeros((CHUNK, CHUNK)))

    passes, any_valid = _coverage_from_scl(scl, roi, 0, 0.0, SYNC_CLIENT, windows=[])

    assert not passes
    assert any_valid is None


# --- the denominator: window totals equal full-extent totals ---------------------------


def _windows_for(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Derive windows from an in-memory mask, as the ingest does from the store."""
    h, w = mask.shape
    rows, cols = -(-h // CHUNK), -(-w // CHUNK)
    live = np.zeros((rows, cols), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            live[r, c] = mask[r * CHUNK : (r + 1) * CHUNK, c * CHUNK : (c + 1) * CHUNK].any()
    # Row bands THEN the cost-model merge — the same two stages
    # live_windows_for_mask runs, so this helper keeps mirroring the real
    # derivation rather than one half of it.
    wins = merge_bands(row_band_windows(live, height=h, width=w, chunk_px=CHUNK), chunk_px=CHUNK)
    return [(x.y0, x.y1, x.x0, x.x1) for x in wins]


def _sum(mask: np.ndarray, windows) -> int:
    return int(_sum_over_windows(da.from_array(mask, chunks=(CHUNK, CHUNK)), windows).compute())


def test_window_total_equals_full_extent_total():
    """The property the cropped denominator rests on, on a 03S-like mask."""
    mask = np.zeros((52, 40), dtype=bool)
    mask[1, 2] = True
    mask[49, 37] = True
    mask[49, 38] = True
    windows = _windows_for(mask)
    # The exact window count belongs to the grouping strategy; what the denominator rests on
    # is that several windows between them cover every live pixel exactly once.
    assert len(windows) >= 2
    assert _sum(mask, windows) == int(mask.sum()) == 3


def test_row_band_spanning_a_gap_does_not_double_count():
    """A band spanning several chunks is summed once, not once per live chunk."""
    mask = np.zeros((4, 16), dtype=bool)
    mask[0, 0] = True  # chunk col 0
    mask[2, 13] = True  # chunk col 3 — the band spans cols 0..3
    windows = _windows_for(mask)
    assert len(windows) == 1
    assert _sum(mask, windows) == int(mask.sum()) == 2


def test_all_ocean_mask_totals_zero():
    """No windows must yield 0, not a reduce over an empty list."""
    mask = np.zeros((8, 8), dtype=bool)
    assert _windows_for(mask) == []
    assert _sum(mask, []) == 0


def test_windows_from_the_store_match_the_in_memory_derivation(mask_store):
    """The real entry point agrees with the helper these tests use."""
    mask = np.zeros((12, 16), dtype=bool)
    mask[1, 2] = True
    mask[9, 13] = True
    path = mask_store(mask)
    from_store = [(w.y0, w.y1, w.x0, w.x1) for w in live_windows_for_mask(path, chunk_px=CHUNK)]
    assert from_store == _windows_for(mask)
    assert _sum(mask, from_store) == int(mask.sum())


# --- the numerator over ONE date's footprint windows -------------------------------------
#
# The ingest gates each date over its footprint windows (``windows_for_date``), not the run's
# full set. The count is unchanged only if no valid pixel lies outside the footprint, which holds
# when the footprint is conservative. These tests derive both window sets with the real geometry
# and compare the gate's count and verdict, at a threshold set exactly on the true percentage so
# a one-pixel difference flips the verdict.

#: 40 x 40 px of 1 km in UTM 35N: a 10 x 10 grid of 4 km cells, small enough to reason about.
GEOBOX = GeoBox((10 * CHUNK, 10 * CHUNK), Affine(1000.0, 0.0, 500_000.0, 0.0, -1000.0, 6_000_000.0), "EPSG:32635")


class _RecordingClient:
    """Computes locally, as ``_SyncClient`` does, and keeps the valid-pixel count it returned."""

    def __init__(self) -> None:
        self.counts: list[int] = []

    def compute(self, collection):
        def result():
            self.counts.append(int(collection.compute()))
            return self.counts[-1]

        return SimpleNamespace(result=result)


def _gate(scl: np.ndarray, roi: np.ndarray, windows, threshold: float) -> tuple[int, bool]:
    client = _RecordingClient()
    passes, _ = _coverage_from_scl(_scl(scl), _mask(roi), int(roi.sum()), threshold, client, windows=windows)
    return (client.counts[0] if client.counts else 0), passes


def _bbox(y0: int, y1: int, x0: int, x1: int) -> tuple[float, float, float, float]:
    """The lon/lat bbox a STAC item would publish for imagery over this pixel rectangle."""
    left, top = GEOBOX.transform * (x0, y0)
    right, bottom = GEOBOX.transform * (x1, y1)
    out = box(left, bottom, right, top, GEOBOX.crs).to_crs("EPSG:4326", resolution=10.0).boundingbox
    return (out.left, out.bottom, out.right, out.top)


def _imaged(rects) -> np.ndarray:
    """SCL for one date: valid on each imaged rectangle's EDGE pixels, nodata (0) elsewhere.

    Edges only, so the count rests entirely on the pixels a too-tight footprint would lose first.
    """
    scl = np.zeros((10 * CHUNK, 10 * CHUNK), dtype="uint8")
    for y0, y1, x0, x1 in (r for r in rects if r[1] > 0):
        scl[y0:y1, x0:x1] = VALID_CLASS
        scl[y0 + 1 : y1 - 1, x0 + 1 : x1 - 1] = INVALID_CLASS
    return scl


def _windows(roi: np.ndarray, rects) -> tuple[list, list]:
    """``(full, narrowed)``: the run's windows for ``roi`` and one date's, as the ingest derives them."""
    h, w = roi.shape
    live = roi.reshape(h // CHUNK, CHUNK, w // CHUNK, CHUNK).any(axis=(1, 3))
    run = merge_bands(
        row_band_windows(live, height=h, width=w, chunk_px=CHUNK), chunk_px=CHUNK, window_cost_in_chunks=1
    )
    narrowed = windows_for_date(run, [_bbox(*r) for r in rects], GEOBOX, chunk_px=CHUNK, window_cost_in_chunks=1)
    as_tuples = lambda ws: [(x.y0, x.y1, x.x0, x.x1) for x in ws]  # noqa: E731
    return as_tuples(run), as_tuples(narrowed)


#: Land in three separate blocks, so the run has several windows and a date can miss some.
_ROI = np.zeros((10 * CHUNK, 10 * CHUNK), dtype=bool)
_ROI[0:12, 0:40] = True
_ROI[20:24, 4:16] = True
_ROI[32:40, 8:36] = True


@pytest.mark.parametrize(
    "rects",
    [
        # Two granules, each touching land with its edge pixels, cell-unaligned on purpose.
        pytest.param([(1, 11, 21, 39), (30, 40, 9, 15)], id="multi-granule-edges"),
        # One granule whose edge rows sit on the first and last pixel of a land block.
        pytest.param([(20, 24, 4, 16)], id="edge-on-land-boundary"),
        # Imagery entirely off the grid (300 km north): the footprint is EMPTY, the count zero.
        pytest.param([(-400, -300, 0, 10)], id="empty-footprint"),
    ],
)
def test_footprint_windows_give_the_full_count_and_verdict(rects):
    full, narrowed = _windows(_ROI, rects)
    assert narrowed != full, "the case must actually narrow, or it compares a set with itself"
    assert bool(narrowed) == any(r[1] > 0 for r in rects), "off-grid imagery must narrow to nothing"
    scl = _imaged(rects)
    true_count = int((np.isin(scl, sorted(S2_SCL_INVALID_CLASSES), invert=True) & _ROI).sum())
    # The threshold-exact case (§3.4): AT the true percentage both pass, one step above both fail.
    exact = 100.0 * true_count / int(_ROI.sum())
    for threshold, expected in ((exact, True), (np.nextafter(exact, 101.0), False)):
        assert _gate(scl, _ROI, full, threshold) == (true_count, expected)
        assert _gate(scl, _ROI, narrowed, threshold) == (true_count, expected)


def test_valid_pixels_outside_the_footprint_are_not_counted():
    """What the conservative footprint protects against: an item whose published bbox is smaller
    than the imagery it delivers. The narrowed count then falls short of the full one, and a date
    can be rejected that the full window set would accept. The write keeps only the narrowed
    windows either way, so the narrowed count is the one that matches what is stored.
    """
    imaged = [(1, 11, 21, 39), (32, 40, 9, 36)]
    full, narrowed = _windows(_ROI, imaged[:1])  # the catalogue declares only the first
    scl = _imaged(imaged)
    full_count, full_passes = _gate(scl, _ROI, full, 0.0)
    narrowed_count, _ = _gate(scl, _ROI, narrowed, 0.0)
    assert narrowed_count < full_count
    exact = 100.0 * full_count / int(_ROI.sum())
    assert _gate(scl, _ROI, full, exact)[1] and not _gate(scl, _ROI, narrowed, exact)[1]


# --- the validity mask: element-wise, and equal to ``np.isin`` on every value ------------------


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(np.arange(256, dtype="uint8"), id="every-uint8"),  # nodata (0) included
        pytest.param(np.arange(65_536, dtype="uint16"), id="every-uint16"),
        # odc's dtype when an asset's metadata names none; NaN is its fill, and is not a class.
        pytest.param(np.r_[np.arange(256), np.nan, np.inf, -1.0, 0.5].astype("float32"), id="float32-nan"),
    ],
)
def test_validity_mask_equals_np_isin_on_every_value(values):
    """Every SCL value, across several chunks: same mask, same dtype, same gate count."""
    side = int(np.ceil(np.sqrt(values.size) / CHUNK)) * CHUNK
    grid = np.full(side * side, sorted(S2_SCL_INVALID_CLASSES)[0], dtype=values.dtype)
    grid[: values.size] = values
    grid = grid.reshape(side, side)
    scl = xr.DataArray(da.from_array(grid, chunks=(CHUNK, CHUNK)), dims=("northing", "easting"))
    roi = np.ones((side, side), dtype=bool)
    expected = ~np.isin(grid, sorted(S2_SCL_INVALID_CLASSES))
    client = _RecordingClient()
    _, any_valid = _coverage_from_scl(scl, _mask(roi), roi.size, 0.0, client, windows=[(0, side, 0, side)])
    got = any_valid.compute().values
    assert got.dtype == expected.dtype == np.bool_
    np.testing.assert_array_equal(got, expected)
    assert client.counts == [int(expected.sum())]

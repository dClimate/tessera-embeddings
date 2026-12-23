"""The S2 per-date coverage gate (pure, offline).

The gate decides which solar days are ingested at all, and the ingest marker makes
that decision permanent for a (zone, year) — a wrongly-dropped date is not
retried and a wrongly-kept one pollutes the mosaic. It also has to keep BOTH sides
of its ratio cropped to the same windows: cropping only the numerator still yields
a plausible-looking percentage, which is the failure these tests exist to catch.

The numerator is each block's SCL count (``block_load.count_valid``), summed by ``s2_roi._valid_pixels``;
the denominator is the ROI's pixels over the run's windows (``block_load.count_roi``). Cropping both is
sound only because the ROI mask is False everywhere outside the derived windows, so the denominator tests
pin that property against windows produced by the real derivation. Only the raster read is stubbed: the
masks are real stores, read by each block for itself.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.geom import box

from tessera_embeddings.config.satellites import S2_SCL_INVALID_CLASSES
from tessera_embeddings.ingest import block_load
from tessera_embeddings.ingest.block_load import RoiBlock, count_roi, scl_valid, split_windows
from tessera_embeddings.ingest.live_windows import (
    live_windows_for_mask,
    merge_bands,
    row_band_windows,
    windows_for_date,
)
from tessera_embeddings.ingest.roi import RoiMask
from tessera_embeddings.ingest.s2_roi import _passes_coverage, _valid_pixels
from tests.unit.in_process_pool import InProcessPool

CHUNK = 4
VALID_CLASS = next(c for c in range(12) if c not in S2_SCL_INVALID_CLASSES)
INVALID_CLASS = sorted(S2_SCL_INVALID_CLASSES)[0]


@pytest.fixture
def gate(monkeypatch, mask_store):
    """``gate(scl, roi, windows, threshold)`` -> the date's usable pixels and whether it passes."""

    def run(scl: np.ndarray, roi: np.ndarray, windows, threshold: float) -> tuple[int, bool]:
        def read_band(block, name):
            y0, y1, x0, x1 = block.window
            return {name: scl[y0:y1, x0:x1]}

        monkeypatch.setattr(block_load, "_read_band", read_band)
        mask = RoiMask(mask_store(roi.astype(bool)))
        blocks = [
            SimpleNamespace(source=RoiBlock(mask, SimpleNamespace(window=w))) for w in split_windows(windows, CHUNK)
        ]
        valid = _valid_pixels(InProcessPool(), SimpleNamespace(blocks=blocks))
        return valid, _passes_coverage(valid, int(roi.sum()), threshold)

    return run


def test_only_the_declared_invalid_classes_are_excluded(gate):
    """The gate's meaning rides entirely on this set — an off-by-one silently
    reclassifies every pixel in the campaign.
    """
    values = np.full((CHUNK, CHUNK), VALID_CLASS, dtype="uint8")
    values[0, :] = INVALID_CLASS
    whole = [(0, CHUNK, 0, CHUNK)]
    assert gate(values, np.ones_like(values), whole, 75.0) == (3 * CHUNK, True), "the threshold is inclusive"
    assert gate(values, np.ones_like(values), whole, 75.1) == (3 * CHUNK, False)


def test_cropped_count_equals_the_full_extent_count(gate):
    """Both sides of the ratio must be cropped together.

    The ROI mask is False outside every window, so summing over the windows must
    give the same numerator as summing the whole grid. If only one side were
    cropped the percentage would still look reasonable — hence asserting the
    equality rather than the percentage.
    """
    rng = np.random.default_rng(20260725)
    values = np.where(rng.random((4 * CHUNK, 4 * CHUNK)) < 0.5, VALID_CLASS, INVALID_CLASS).astype("uint8")
    roi = np.zeros((4 * CHUNK, 4 * CHUNK), dtype=bool)
    roi[0:CHUNK, 0:CHUNK] = True  # live only in one chunk...
    roi[2 * CHUNK : 3 * CHUNK, CHUNK : 2 * CHUNK] = True  # ...and one other
    windows = [(0, CHUNK, 0, CHUNK), (2 * CHUNK, 3 * CHUNK, CHUNK, 2 * CHUNK)]
    count, _ = gate(values, roi, windows, 0.0)
    assert 0 < count == int((np.isin(values, list(S2_SCL_INVALID_CLASSES), invert=True) & roi).sum())


def test_an_roi_with_no_live_pixel_fails_the_date_instead_of_dividing_by_zero():
    """An all-ocean ROI yields no live window, so the coverage denominator is zero.

    The campaign never sees it (``zone_has_live_tiles`` screens all-ocean zones out before
    ingest), but the public ROI ingest has no such preflight, so an ROI over open water must
    report that it had nothing to ingest, at any threshold.
    """
    assert not _passes_coverage(0, 0, 0.0)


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


@pytest.fixture
def roi_total(mask_store):
    """``roi_total(mask, windows)`` -> the ROI's pixels over ``windows``, as a leg counts them."""

    def total(mask: np.ndarray, windows) -> int:
        store = RoiMask(mask_store(mask))
        return sum(InProcessPool().run(count_roi, ((store, w) for w in split_windows(windows, CHUNK))))

    return total


def test_window_total_equals_full_extent_total(roi_total):
    """The property the cropped denominator rests on, on a 03S-like mask."""
    mask = np.zeros((52, 40), dtype=bool)
    mask[1, 2] = True
    mask[49, 37] = True
    mask[49, 38] = True
    windows = _windows_for(mask)
    # The exact window count belongs to the grouping strategy; what the denominator rests on
    # is that several windows between them cover every live pixel exactly once.
    assert len(windows) >= 2
    assert roi_total(mask, windows) == int(mask.sum()) == 3


def test_row_band_spanning_a_gap_does_not_double_count(roi_total):
    """A band spanning several chunks is summed once, not once per live chunk."""
    mask = np.zeros((4, 16), dtype=bool)
    mask[0, 0] = True  # chunk col 0
    mask[2, 13] = True  # chunk col 3 — the band spans cols 0..3
    windows = _windows_for(mask)
    assert len(windows) == 1
    assert roi_total(mask, windows) == int(mask.sum()) == 2


def test_all_ocean_mask_totals_zero(roi_total):
    """No windows must yield 0, not a reduce over an empty list."""
    mask = np.zeros((8, 8), dtype=bool)
    assert _windows_for(mask) == []
    assert roi_total(mask, []) == 0


def test_windows_from_the_store_match_the_in_memory_derivation(mask_store, roi_total):
    """The real entry point agrees with the helper these tests use."""
    mask = np.zeros((12, 16), dtype=bool)
    mask[1, 2] = True
    mask[9, 13] = True
    path = mask_store(mask)
    from_store = [(w.y0, w.y1, w.x0, w.x1) for w in live_windows_for_mask(path, chunk_px=CHUNK)]
    assert from_store == _windows_for(mask)
    assert roi_total(mask, from_store) == int(mask.sum())


# --- the numerator over ONE date's footprint windows -------------------------------------
#
# The ingest gates each date over its footprint windows (``windows_for_date``), not the run's
# full set. The count is unchanged only if no valid pixel lies outside the footprint, which holds
# when the footprint is conservative. These tests derive both window sets with the real geometry
# and compare the gate's count and verdict, at a threshold set exactly on the true percentage so
# a one-pixel difference flips the verdict.

#: 40 x 40 px of 1 km in UTM 35N: a 10 x 10 grid of 4 km cells, small enough to reason about.
GEOBOX = GeoBox((10 * CHUNK, 10 * CHUNK), Affine(1000.0, 0.0, 500_000.0, 0.0, -1000.0, 6_000_000.0), "EPSG:32635")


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
def test_footprint_windows_give_the_full_count_and_verdict(gate, rects):
    full, narrowed = _windows(_ROI, rects)
    assert narrowed != full, "the case must actually narrow, or it compares a set with itself"
    assert bool(narrowed) == any(r[1] > 0 for r in rects), "off-grid imagery must narrow to nothing"
    scl = _imaged(rects)
    true_count = int((np.isin(scl, sorted(S2_SCL_INVALID_CLASSES), invert=True) & _ROI).sum())
    # The threshold-exact case (§3.4): AT the true percentage both pass, one step above both fail.
    exact = 100.0 * true_count / int(_ROI.sum())
    for threshold, expected in ((exact, True), (np.nextafter(exact, 101.0), False)):
        assert gate(scl, _ROI, full, threshold) == (true_count, expected)
        assert gate(scl, _ROI, narrowed, threshold) == (true_count, expected)


def test_valid_pixels_outside_the_footprint_are_not_counted(gate):
    """What the conservative footprint protects against: an item whose published bbox is smaller
    than the imagery it delivers. The narrowed count then falls short of the full one, and a date
    can be rejected that the full window set would accept. The write keeps only the narrowed
    windows either way, so the narrowed count is the one that matches what is stored.
    """
    imaged = [(1, 11, 21, 39), (32, 40, 9, 36)]
    full, narrowed = _windows(_ROI, imaged[:1])  # the catalogue declares only the first
    scl = _imaged(imaged)
    full_count, full_passes = gate(scl, _ROI, full, 0.0)
    narrowed_count, _ = gate(scl, _ROI, narrowed, 0.0)
    assert narrowed_count < full_count
    exact = 100.0 * full_count / int(_ROI.sum())
    assert gate(scl, _ROI, full, exact)[1] and not gate(scl, _ROI, narrowed, exact)[1]


# --- the validity mask, and equal to ``np.isin`` on every value ------------------


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(np.arange(256, dtype="uint8"), id="every-uint8"),  # nodata (0) included
        pytest.param(np.arange(65_536, dtype="uint16"), id="every-uint16"),
        # odc's dtype when an asset's metadata names none; NaN is its fill, and is not a class.
        pytest.param(np.r_[np.arange(256), np.nan, np.inf, -1.0, 0.5].astype("float32"), id="float32-nan"),
    ],
)
def test_validity_equals_np_isin_on_every_value(values):
    got = scl_valid(values)
    assert got.dtype == np.bool_
    np.testing.assert_array_equal(got, ~np.isin(values, sorted(S2_SCL_INVALID_CLASSES)))

"""Tests for data_loading: band stacking, SCL masking, DOY, and load_chunk orchestration."""

from unittest.mock import patch

import icechunk
import numpy as np
import pytest
import zarr

import tessera_embeddings.inference.data_loading as _dl_mod
from tessera_embeddings.config.inference import S1_ORBIT_NONE, S2_BAND_ORDER, SCL_VALID_CLASSES
from tessera_embeddings.config.ingest import SOURCE_INDEX_VAR
from tessera_embeddings.config.store_layout import MONTHS_IN_YEAR
from tessera_embeddings.config.time_windows import parse_time_window
from tessera_embeddings.errors import InsufficientCoverageError
from tessera_embeddings.inference.chunk_spec import ChunkSpec
from tessera_embeddings.inference.data_loading import (
    _load_s2,
    _load_s2_bands,
    _load_sar_orbit,
    _load_scl_mask,
    coverage_from_validity,
    load_chunk,
    load_s2_mask_bundle,
    make_store_opener,
    resolve_s1_orbit,
)
from tessera_embeddings.inference.provenance import SourcePlanes
from tessera_embeddings.storage.zarr_store import open_store_as_zarr_group, write_dataset
from tests.unit.mosaic_stores import make_s2_group, make_sar_group, store_opener


class TestLoadS2Bands:
    """Tests for S2 band stacking."""

    def test_band_order_and_shape(self):
        n_times, h, w = 5, 10, 10
        rng = np.random.default_rng(42)

        root = zarr.open_group(zarr.storage.MemoryStore(), mode="w")
        expected = {}
        for i, band in enumerate(S2_BAND_ORDER):
            vals = rng.integers(100 * (i + 1), 100 * (i + 2), size=(n_times, h, w)).astype(np.uint16)
            arr = root.create_array(band, shape=vals.shape, dtype=vals.dtype, chunks=vals.shape)
            arr[:] = vals
            expected[band] = vals

        result = _load_s2_bands(root, time_indices=np.arange(n_times), y_slice=slice(0, h), x_slice=slice(0, w))

        assert result.shape == (n_times, h, w, 10)
        assert result.dtype == np.uint16
        for i, band in enumerate(S2_BAND_ORDER):
            np.testing.assert_array_equal(result[:, :, :, i], expected[band])

    def test_concurrent_band_read_matches_serial_on_real_icechunk(self, local_zarr_path, sample_reflectance_data):
        """The parallel band read is correct against a real icechunk store.

        The other tests use an in-memory zarr group; the concurrency concern is
        specific to icechunk's readonly session store, whose reads run through a
        different (async, Rust) backend. Build a real local store shaped like
        reflectance.zarr (time chunked at 1, sub-extent spatial chunks so the
        read spans multiple chunks) and assert the threaded ``_load_s2_bands``
        equals a per-band serial read.
        """
        dates = [f"2024-06-{d:02d}" for d in range(1, 9)]  # 8 timesteps
        data = sample_reflectance_data(dates, height=64, width=64)
        store_path = str(local_zarr_path / "conc_tile" / "reflectance.zarr")
        write_dataset(
            store_path,
            data,
            tile_id="33UUP",
            baselines=dict.fromkeys(dates, 400),
            chunks={"time": 1, "northing": 32, "easting": 32},
            crs="EPSG:32615",
        )

        root = open_store_as_zarr_group(store_path)
        ti, ys, xs = np.arange(len(dates)), slice(0, 64), slice(0, 64)

        serial = np.empty((len(dates), 64, 64, len(S2_BAND_ORDER)), dtype=np.uint16)
        for i, band in enumerate(S2_BAND_ORDER):
            serial[:, :, :, i] = root[band].oindex[ti, ys, xs]

        # Run several times so a data race (rather than a deterministic bug)
        # has a chance to surface.
        for _ in range(3):
            result = _load_s2_bands(root, time_indices=ti, y_slice=ys, x_slice=xs)
            np.testing.assert_array_equal(result, serial)


class TestLoadSclMask:
    """Tests for SCL-based validity masking."""

    @pytest.mark.parametrize(
        "scl_values,expected",
        [
            (list(SCL_VALID_CLASSES), [1] * len(SCL_VALID_CLASSES)),
            ([0, 1, 2, 3, 8, 9], [0] * 6),
            ([0, 4, 8, 5, 3, 11], [0, 1, 0, 1, 0, 1]),
        ],
        ids=["all_valid", "all_invalid", "mixed"],
    )
    def test_scl_masking(self, scl_values, expected):
        scl = np.array(scl_values, dtype=np.uint8).reshape(1, -1, 1)
        root = zarr.open_group(zarr.storage.MemoryStore(), mode="w")
        arr = root.create_array("scl", shape=scl.shape, dtype=scl.dtype, chunks=scl.shape)
        arr[:] = scl
        mask = _load_scl_mask(root, np.array([0]), slice(0, scl.shape[1]), slice(0, 1))
        np.testing.assert_array_equal(mask, np.array(expected, dtype=np.bool_).reshape(1, -1, 1))


# ---------------------------------------------------------------------------
# Synthetic mosaic stores come from tests.unit.mosaic_stores — the same three-store
# layout the strip-loop tests read, so a schema change lands in one place.
# ---------------------------------------------------------------------------

_CHUNK = ChunkSpec(row=0, col=0, y_start=0, y_stop=8, x_start=0, x_stop=10)
#: A taller chunk, so it splits into three 4-row strips.
_TALL_CHUNK = ChunkSpec(row=0, col=0, y_start=0, y_stop=12, x_start=0, x_stop=10)
_TIME_WINDOW = parse_time_window("December 2024")


def _tall_opener():
    return store_opener(_TALL_CHUNK)


class TestLoadSarOrbit:
    """Tests for the _load_sar_orbit helper."""

    def test_shapes_and_dtypes(self):
        n_t, h, w = 6, _CHUNK.height, _CHUNK.width
        root = make_sar_group(n_t, h, w)
        with patch.object(_dl_mod, "open_store_as_zarr_group", return_value=root):
            bands, doys, months, _ = _load_sar_orbit("s3://bucket/mosaic", _CHUNK, "ascending", _TIME_WINDOW)

        assert bands.shape == (n_t, h, w, 2)
        assert bands.dtype == np.uint16
        assert doys.shape == (n_t,)
        assert doys.dtype == np.int32
        # The months were always read here and thrown away; radar month coverage is derived from
        # them, so they are returned alongside the DOYs and must survive the same `kept` filter.
        assert months.shape == (n_t,)
        assert set(months.tolist()) <= set(range(1, 13))

    def test_band_values_match_source(self):
        n_t, h, w = 4, _CHUNK.height, _CHUNK.width
        root = make_sar_group(n_t, h, w)
        with patch.object(_dl_mod, "open_store_as_zarr_group", return_value=root):
            bands, _, _, _ = _load_sar_orbit("s3://bucket/mosaic", _CHUNK, "ascending", _TIME_WINDOW)

        np.testing.assert_array_equal(bands[:, :, :, 0], root["0_VV"][:])
        np.testing.assert_array_equal(bands[:, :, :, 1], root["0_VH"][:])

    def test_a_date_with_no_vv_still_records_its_granules(self):
        """A date floored to VV 0 across the strip is dropped from the input; the record keeps it, negative."""
        root = make_sar_group(4, _CHUNK.height, _CHUNK.width, source_index=True)
        root["0_VV"][1] = 0
        with patch.object(_dl_mod, "open_store_as_zarr_group", return_value=root):
            bands, _, _, pieces = _load_sar_orbit("s3://b/m", _CHUNK, "ascending", _TIME_WINDOW)
        assert len(bands) == 3
        planes = SourcePlanes(_CHUNK.height, _CHUNK.width)
        planes.add("s1_asc", pieces)
        floored = next(d for d in planes.dates("s1_asc") if d.time == 1)
        np.testing.assert_array_equal(floored.plane < 0, root[SOURCE_INDEX_VAR][1] > 0)


class TestCoverageFromValidity:
    """The count and the month mask are two views of one validity decision."""

    def test_the_count_is_the_total_and_the_mask_is_the_spread(self):
        valid = np.zeros((4, 2, 2), dtype=bool)
        valid[0] = True  # January
        valid[1] = True  # January again — same month, second observation
        valid[2] = True  # July
        months = np.asarray([1, 1, 7, 3], dtype=np.int16)
        valid[3] = False  # March timestep exists but nothing valid in it

        obs, covered = coverage_from_validity(valid, months)

        assert obs.dtype == np.uint16
        np.testing.assert_array_equal(obs, np.full((2, 2), 3))
        assert covered.shape == (MONTHS_IN_YEAR, 2, 2)
        assert [m + 1 for m in range(MONTHS_IN_YEAR) if covered[m].any()] == [1, 7]

    def test_a_month_with_timesteps_but_no_valid_pixel_is_not_covered(self):
        """Presence of a timestep is not presence of an observation — the distinction the paired
        count already makes, and the reason both come from the same mask.
        """
        valid = np.zeros((2, 1, 1), dtype=bool)
        months = np.asarray([5, 5], dtype=np.int16)
        obs, covered = coverage_from_validity(valid, months)
        assert obs.sum() == 0
        assert not covered.any()

    def test_no_timesteps_at_all_yields_zero_and_all_false(self):
        """The skipped-orbit case. An orbit a pixel was never seen by reads exactly like a pixel
        with no valid observation, which is what `_empty_sar_arrays` relies on.
        """
        obs, covered = coverage_from_validity(np.empty((0, 3, 3), dtype=bool), np.empty((0,), dtype=np.int16))
        np.testing.assert_array_equal(obs, np.zeros((3, 3)))
        assert covered.shape == (MONTHS_IN_YEAR, 3, 3)
        assert not covered.any()

    def test_a_month_label_outside_the_calendar_is_refused_rather_than_absorbed(self):
        """A 0 would index -1 — December — and mark the wrong end of the year in silence.

        The accumulation indexes a plane per timestep, so an out-of-range label is either a crash
        or a wrong answer, and negative indexing makes it the wrong answer. `_filter_times_from_zarr`
        derives months modulo 12 so this should be unreachable; the guard says so rather than
        leaving the reader to work out that it is safe.
        """
        valid = np.ones((1, 2, 2), dtype=bool)
        for bad in (0, 13):
            with pytest.raises(ValueError, match="month labels out of range"):
                coverage_from_validity(valid, np.asarray([bad], dtype=np.int16))

    def test_the_pair_cannot_disagree_about_which_pixels_were_seen(self):
        """The property the shared helper exists to guarantee: a pixel with a non-zero count has at
        least one covered month, and a pixel with a zero count has none. Two separately-derived
        arrays could satisfy every shape and dtype assertion and still break this.
        """
        rng = np.random.default_rng(20260820)
        valid = rng.random((9, 6, 6)) > 0.6
        months = rng.integers(1, 13, size=9).astype(np.int16)
        obs, covered = coverage_from_validity(valid, months)
        np.testing.assert_array_equal(obs > 0, covered.any(axis=0))


class TestLoadS2:
    """Tests for the simplified _load_s2 helper (load all non-empty S2 timesteps)."""

    def test_shapes_and_dtypes(self):
        n_t, h, w = 10, _CHUNK.height, _CHUNK.width
        root = make_s2_group(n_t, h, w)
        with patch.object(_dl_mod, "open_store_as_zarr_group", return_value=root):
            bands, masks, doys, obs_count = _load_s2("s3://b/m", _CHUNK, _TIME_WINDOW)

        t_kept = bands.shape[0]
        assert 0 < t_kept <= n_t
        assert bands.shape == (t_kept, h, w, 10)
        assert bands.dtype == np.uint16
        assert masks.shape == (t_kept, h, w)
        # Target keeps the SCL mask as bool (1 byte/elem) rather than widening to int32.
        assert masks.dtype == np.bool_
        assert doys.shape == (t_kept,)
        assert obs_count.shape == (h, w)
        assert obs_count.dtype == np.uint16


class TestLoadChunkOrchestration:
    """Tests for load_chunk delegating to helpers and respecting s1_orbit."""

    def _make_open_store_side_effect(self, n_t_s2=10, n_t_sar=5):
        return store_opener(_CHUNK, n_t_s2=n_t_s2, n_t_sar=n_t_sar)

    def _run(self, s1_orbit="ascending", n_t_s2=10, n_t_sar=5):
        se = self._make_open_store_side_effect(n_t_s2, n_t_sar)
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=se):
            return load_chunk(_CHUNK, "s3://b/m", time_window=_TIME_WINDOW, s1_orbit=s1_orbit)

    @pytest.mark.parametrize(("orbit", "skipped"), [("ascending", "desc"), ("descending", "asc")])
    def test_one_orbit_skips_the_other(self, orbit, skipped):
        se = self._make_open_store_side_effect()
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=se) as mock_raw:
            result = load_chunk(_CHUNK, "s3://b/m", time_window=_TIME_WINDOW, s1_orbit=orbit)

        paths = [c.args[0] for c in mock_raw.call_args_list]
        assert any(f"sar_{orbit}" in p for p in paths)
        other = "descending" if orbit == "ascending" else "ascending"
        assert not any(f"sar_{other}" in p for p in paths)
        assert getattr(result, f"s1_{skipped}_bands").shape[0] == 0
        assert getattr(result, f"s1_{skipped}_doys").shape[0] == 0

    def test_empty_orbit_obs_count_is_zero(self):
        result = self._run(s1_orbit="ascending")
        np.testing.assert_array_equal(
            result.s1_desc_obs_count, np.zeros((_CHUNK.height, _CHUNK.width), dtype=np.uint16)
        )

    def test_both_orbits_loads_asc_and_desc(self):
        se = self._make_open_store_side_effect()
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=se) as mock_raw:
            result = load_chunk(_CHUNK, "s3://b/m", time_window=_TIME_WINDOW, s1_orbit="both")

        paths = [c.args[0] for c in mock_raw.call_args_list]
        assert any("sar_ascending" in p for p in paths)
        assert any("sar_descending" in p for p in paths)
        assert result.s1_asc_bands.shape[0] > 0
        assert result.s1_desc_bands.shape[0] > 0

    def test_invalid_orbit_raises(self):
        with pytest.raises(ValueError, match="Invalid s1_orbit"):
            load_chunk(_CHUNK, "s3://b/m", time_window=_TIME_WINDOW, s1_orbit="sideways")


class TestStripReassembly:
    """Loading a chunk as N northing strips and concatenating reproduces the whole chunk.

    The storage layout chunks time=1, so narrowing the northing extent never
    changes which on-disk chunks are read; a strip is a self-contained read of
    the same bytes. Per-strip pruning may keep a different T_kept per strip, so
    bands/masks/doys are compared per strip against the matching rows of the
    whole-chunk load.
    """

    @staticmethod
    def _load(y_sub=None):
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=_tall_opener()):
            return load_chunk(_TALL_CHUNK, "s3://b/m", time_window=_TIME_WINDOW, s1_orbit="both", y_sub=y_sub)

    def test_strips_reassemble_to_whole_chunk(self):
        whole = self._load(y_sub=None)
        # Three strips of height 4 covering the 12-row chunk.
        slices = [slice(0, 4), slice(4, 8), slice(8, 12)]
        strips = [self._load(y_sub=s) for s in slices]

        # obs_count is per-pixel and row-independent: concatenating strips along
        # northing must equal the whole-chunk obs_count exactly.
        for var in ("s2_obs_count", "s1_asc_obs_count", "s1_desc_obs_count"):
            reassembled = np.concatenate([getattr(st, var) for st in strips], axis=0)
            np.testing.assert_array_equal(reassembled, getattr(whole, var), err_msg=var)

        # Bands/masks: each strip's kept timesteps are a self-contained slice.
        # Compare each strip's rows against the whole-chunk array's matching rows,
        # restricted to the strip's kept doys (a strip may prune differently).
        for s, st in zip(slices, strips, strict=True):
            # S2: align on doys, then compare the strip's rows of those timesteps.
            for d_idx, doy in enumerate(st.s2_doys):
                whole_t = np.where(whole.s2_doys == doy)[0]
                assert whole_t.size == 1, f"doy {doy} not uniquely in whole chunk"
                np.testing.assert_array_equal(
                    st.s2_bands[d_idx], whole.s2_bands[whole_t[0], s, :, :], err_msg=f"s2_bands doy={doy}"
                )
                np.testing.assert_array_equal(
                    st.s2_masks[d_idx], whole.s2_masks[whole_t[0], s, :], err_msg=f"s2_masks doy={doy}"
                )


class TestSharedMaskBundle:
    """A precomputed full-chunk SCL bundle, sliced per strip, matches inline loads.

    The strip loop loads SCL once for the whole chunk and slices it per strip
    instead of re-reading. The bundle path must produce the same bands, masks,
    doys, and obs counts as the inline (mask_bundle=None) path it replaces.
    """

    def test_bundle_tkept_matches_inline_prune(self):
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=_tall_opener()):
            bundle = load_s2_mask_bundle("s3://b/m", _TALL_CHUNK, _TIME_WINDOW)
            _, inline_masks, inline_doys, inline_obs = _load_s2("s3://b/m", _TALL_CHUNK, _TIME_WINDOW)
        # Same kept timesteps and same per-pixel obs count.
        np.testing.assert_array_equal(bundle.doys, inline_doys)
        np.testing.assert_array_equal(bundle.obs_count, inline_obs)
        np.testing.assert_array_equal(bundle.mask, inline_masks)

    def test_strip_via_bundle_matches_inline_strip(self):
        strip = slice(4, 8)
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=_tall_opener()):
            bundle = load_s2_mask_bundle("s3://b/m", _TALL_CHUNK, _TIME_WINDOW)
            bundled = load_chunk(
                _TALL_CHUNK, "s3://b/m", time_window=_TIME_WINDOW, s1_orbit="both", y_sub=strip, mask_bundle=bundle
            )
            inline = load_chunk(_TALL_CHUNK, "s3://b/m", time_window=_TIME_WINDOW, s1_orbit="both", y_sub=strip)
        # The bundle prunes at the chunk level while the inline strip prunes on
        # its own rows, so the bundled strip may carry extra (strip-empty)
        # timesteps. Align on doys and compare the shared timesteps' bands/masks.
        for d_idx, doy in enumerate(inline.s2_doys):
            b_idx = np.where(bundled.s2_doys == doy)[0]
            assert b_idx.size == 1, f"doy {doy} missing from bundled strip"
            np.testing.assert_array_equal(inline.s2_bands[d_idx], bundled.s2_bands[b_idx[0]], err_msg=f"doy={doy}")
            np.testing.assert_array_equal(inline.s2_masks[d_idx], bundled.s2_masks[b_idx[0]], err_msg=f"doy={doy}")
        np.testing.assert_array_equal(inline.s2_obs_count, bundled.s2_obs_count)

    def test_a_fully_rejected_date_still_records_its_granules(self):
        """The prune drops a date the model rejects everywhere; the record keeps it, every pixel negative."""
        root = make_s2_group(4, _CHUNK.height, _CHUNK.width, source_index=True)
        root["scl"][1] = 8  # cloud over the whole shard
        with patch.object(_dl_mod, "open_store_as_zarr_group", return_value=root):
            bundle = load_s2_mask_bundle("s3://b/m", _CHUNK, _TIME_WINDOW)
        assert 1 not in bundle.abs_indices
        planes = SourcePlanes(_CHUNK.height, _CHUNK.width)
        planes.add("s2", bundle.source_pieces)
        cloudy = next(d for d in planes.dates("s2") if d.time == 1)
        assert cloudy.valid_px == 0
        np.testing.assert_array_equal(cloudy.plane < 0, root[SOURCE_INDEX_VAR][1] > 0)


class TestResolveS1Orbit:
    """Tests for resolve_s1_orbit: downgrade 'both' when only one store is present."""

    @staticmethod
    def _probe(present_orbits):
        def _open_store(path, **kwargs):  # accepts get_credentials/region like the real opener
            for orbit in ("ascending", "descending"):
                if f"sar_{orbit}" in path:
                    if orbit in present_orbits:
                        return object()
                    raise FileNotFoundError(path)
            raise ValueError(f"Unexpected path: {path}")

        return _open_store

    def test_single_orbit_passthrough(self):
        assert resolve_s1_orbit("s3://b/m", "ascending") == "ascending"
        assert resolve_s1_orbit("s3://b/m", "descending") == "descending"

    def test_invalid_rejected(self):
        with pytest.raises(ValueError, match="Invalid s1_orbit"):
            resolve_s1_orbit("s3://b/m", "sideways")

    def test_both_with_both_present_stays_both(self):
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=self._probe({"ascending", "descending"})):
            assert resolve_s1_orbit("s3://b/m", "both") == "both"

    def test_both_with_only_ascending_downgrades(self):
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=self._probe({"ascending"})):
            assert resolve_s1_orbit("s3://b/m", "both") == "ascending"

    def test_both_with_neither_present_resolves_to_none(self):
        """The default is permissive: parts of the globe are radar-free in principle."""
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=self._probe(set())):
            assert resolve_s1_orbit("s3://b/m", "both") == S1_ORBIT_NONE

    def test_both_with_neither_present_raises_when_radar_is_demanded(self):
        """``require_s1`` reaches here as ``allow_none=False``: an absent store is then an error."""
        with (
            patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=self._probe(set())),
            pytest.raises(InsufficientCoverageError, match="no SAR stores found"),
        ):
            resolve_s1_orbit("s3://b/m", "both", allow_none=False)

    def test_probe_threads_credentials_and_region(self):
        """The SAR probe must use the caller's credential callback / region, not
        the default Icechunk chain — else orbit resolution fails in deployments
        that need the callback.
        """

        def _creds():
            return object()

        probe = self._probe({"ascending", "descending"})
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=probe) as m:
            resolve_s1_orbit("s3://b/m", "both", get_credentials=_creds, s3_region="us-west-2")
        assert m.call_count == 2
        for call in m.call_args_list:
            assert call.kwargs["get_credentials"] is _creds
            assert call.kwargs["region"] == "us-west-2"


class TestSharedStoreOpener:
    """A shared opener reuses one repo handle per store path across strip loads.

    Reopening per strip would re-pay the icechunk repo open + manifest load
    every strip; the strip loop builds one ``make_store_opener`` per chunk so
    each strip reuses the same store handle instead.
    """

    def test_opener_forwards_region(self):
        """A non-default region is threaded to every store open (actor read path)."""
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=_tall_opener()) as mock_open:
            opener = make_store_opener(region="eu-west-1")
            opener("s3://b/m/reflectance.zarr")
        assert mock_open.call_args.kwargs["region"] == "eu-west-1"

    def test_opener_caches_each_path(self):
        """make_store_opener opens each distinct path once and returns the same group."""
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=_tall_opener()) as mock_open:
            opener = make_store_opener()
            first = opener("s3://b/m/reflectance.zarr")
            second = opener("s3://b/m/reflectance.zarr")
            other = opener("s3://b/m/sar_ascending.zarr")

        assert first is second  # same handle reused
        assert other is not first
        # reflectance opened once despite two requests; sar once.
        assert mock_open.call_count == 2

    def test_strips_share_one_open_per_store(self):
        """Loading three strips through a shared opener opens each store once."""
        with patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=_tall_opener()) as mock_open:
            opener = make_store_opener()
            for y_sub in (slice(0, 4), slice(4, 8), slice(8, 12)):
                load_chunk(
                    _TALL_CHUNK,
                    "s3://b/m",
                    time_window=_TIME_WINDOW,
                    s1_orbit="both",
                    y_sub=y_sub,
                    store_opener=opener,
                )

        opened_paths = [call.args[0] for call in mock_open.call_args_list]
        # reflectance + sar_ascending + sar_descending, each opened once total
        # across all three strips.
        assert sorted(opened_paths) == [
            "s3://b/m/reflectance.zarr",
            "s3://b/m/sar_ascending.zarr",
            "s3://b/m/sar_descending.zarr",
        ]


class TestResolveS1OrbitErrors:
    """resolve_s1_orbit must not swallow transient/auth errors as 'orbit absent'."""

    def test_missing_repo_excludes_orbit(self):
        def _open(path, **kwargs):
            raise icechunk.IcechunkError("the repository doesn't exist")

        with (
            patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=_open),
            pytest.raises(InsufficientCoverageError, match="no SAR stores found"),
        ):
            resolve_s1_orbit("s3://b/m", "both", allow_none=False)

    def test_transient_error_reraises_not_downgrades(self):
        def _open(path, **kwargs):
            if "ascending" in path:
                return object()  # ascending opens fine
            raise icechunk.IcechunkError("connection timed out")  # descending errors transiently

        with (
            patch.object(_dl_mod, "open_store_as_zarr_group", side_effect=_open),
            pytest.raises(icechunk.IcechunkError, match="timed out"),
        ):
            resolve_s1_orbit("s3://b/m", "both")  # must NOT silently downgrade to ascending

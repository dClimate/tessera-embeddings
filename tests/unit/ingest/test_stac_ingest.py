"""Unit tests for ingest/stac.py - STAC ingestion with provider/collection config."""

import json
import threading
import time
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import odc.stac
import pytest
from pystac import Item
from pystac_client.item_search import ItemSearch

from tessera_embeddings.config import (
    PROVIDERS,
    S2_L2A_BANDS,
    CollectionConfig,
)
from tessera_embeddings.ingest import stac as stac_module
from tessera_embeddings.ingest.stac import (
    _build_stac_query,
    _extract_baseline,
    _filter_existing_dates,
    _get_collection_config,
    _get_provider_config,
    _load_from_stac,
    _loadable_assets,
    _prune_item_dict,
    _query_stac_items,
    _rekey_assets,
    correct_boa_dn,
    extract_baselines,
    ingest_tile,
    s2_source_for_window,
    solar_day_sort_key,
    split_antimeridian_bbox,
    split_query_window,
)
from tests._paths import FIXTURES

C1 = ("earth-search", "sentinel-2-c1-l2a")
LEGACY = ("earth-search", "sentinel-2-l2a")
PC = ("planetary-computer", "sentinel-2-l2a")
NONE = (None, None)


class TestBaselineCorrection:
    """Tests for `correct_boa_dn` — the offset arithmetic, and nothing else.

    The DECISION of which pixels are owed the offset is no longer here. It is made per source, at
    parse time, by `BoaOffsetParser`, and asserted against `source_decision` in
    `test_boa_offset.py`. This class is only the arithmetic that runs once that decision is yes,
    which is why it takes an array and an offset rather than a date and a baseline map.
    """

    def test_subtracts_the_offset(self):
        """A bright pixel loses exactly the offset, up to the top of the range."""
        values = np.array([[1500, 2000], [3000, 65535]], dtype=np.uint16)
        result = correct_boa_dn(values, -1000)
        np.testing.assert_array_equal(result, np.array([[500, 1000], [2000, 64535]], dtype=np.uint16))

    def test_the_input_dtype_survives(self):
        """The store's arrays are unsigned, and a signed result would be cast on the way in."""
        for dtype in (np.uint16, np.int16, np.int32):
            result = correct_boa_dn(np.array([[2000]], dtype=dtype), -1000)
            assert result.dtype == dtype, dtype

    def test_a_dark_pixel_is_corrected_rather_than_left_alone(self):
        """The offset applies to every valid DN, not only to those above it.

        ESA adds it across the whole reflectance range precisely so that negative surface
        reflectance is representable, so leaving DN 1-999 alone left them up to 999 too high.
        """
        result = correct_boa_dn(np.array([[500, 800, 999]], dtype=np.uint16), -1000)
        np.testing.assert_array_equal(result, np.array([[1, 1, 1]], dtype=np.uint16))

    def test_an_empty_array_is_a_no_op(self):
        """A zero-size array, which odc returns on a tolerated read failure, is untouched."""
        result = correct_boa_dn(np.zeros((0, 0), dtype=np.uint16), -1000)
        assert result.shape == (0, 0)
        assert result.dtype == np.uint16


class TestDateFiltering:
    """Tests for filtering STAC items by existing dates."""

    def test_filter_existing_dates_removes_already_processed_items(self, mock_stac_item):
        """Items with dates in existing_dates should be filtered out."""
        items = [
            mock_stac_item("2024-01-01"),
            mock_stac_item("2024-01-06"),
            mock_stac_item("2024-01-11"),
            mock_stac_item("2024-01-16"),
            mock_stac_item("2024-01-21"),
        ]
        existing_dates = {"2024-01-01", "2024-01-11"}

        result = _filter_existing_dates(items, existing_dates)

        assert len(result) == 3
        result_dates = {item.datetime.strftime("%Y-%m-%d") for item in result}
        assert result_dates == {"2024-01-06", "2024-01-16", "2024-01-21"}

    def test_filter_existing_dates_returns_all_when_none_exist(self, mock_stac_item):
        """When existing_dates is empty, all items should be returned."""
        items = [mock_stac_item("2024-01-01"), mock_stac_item("2024-01-06")]

        result = _filter_existing_dates(items, set())

        assert len(result) == 2


class TestBaselineExtraction:
    """Tests for parsing baseline version from STAC item properties."""

    def test_extract_baseline_returns_zero_when_missing(self, mock_stac_item):
        """Missing baseline property should return 0."""
        item = mock_stac_item("2024-01-01", baseline=None)
        # Remove the baseline property
        del item.properties["s2:processing_baseline"]
        assert _extract_baseline(item) == 0

    def test_extract_baselines_returns_dict_mapping_dates_to_baselines(self, mock_stac_item):
        """extract_baselines should return dict of date -> baseline."""
        items = [
            mock_stac_item("2024-01-01", baseline="04.00"),
            mock_stac_item("2024-01-06", baseline="05.10"),
        ]

        result = extract_baselines(items)

        assert result == {"2024-01-01": 400, "2024-01-06": 510}


class TestProviderConfiguration:
    """Tests for STAC provider and collection configuration."""

    def test_get_provider_config_raises_on_unknown_provider(self):
        """Unknown provider should raise ValueError with available options."""
        with pytest.raises(ValueError, match="Unknown provider"):
            _get_provider_config("nonexistent-provider")

    @pytest.mark.parametrize(
        "provider_name,collection_alias,expected_correction",
        [
            ("earth-search", "sentinel-2-l2a", True),
            ("earth-search", "sentinel-1-grd", False),
        ],
    )
    def test_baseline_correction_flag_set_correctly(self, provider_name, collection_alias, expected_correction):
        """requires_baseline_correction reflects whether baseline_threshold is set."""
        config = _get_collection_config(provider_name, collection_alias)

        assert config.requires_baseline_correction == expected_correction

    @pytest.mark.parametrize(
        "start,end,expected",
        [
            ("2023-01-01", "2023-12-31", C1),  # its padding day, 2022-12-31, is not tested
            ("2020-01-01", "2020-12-31", C1),
            ("2019-01-01", "2019-12-31", LEGACY),
            ("2019-06-01", "2019-06-30", LEGACY),  # whole years: a month reads what its year read
            ("2022-12-16", "2022-12-31", LEGACY),
            ("2021-06-01", "2023-06-30", LEGACY),  # spans the 2022 row
            ("20220101", "2022-12-31", LEGACY),  # compact ISO spelling
        ],
    )
    def test_s2_source_for_window_reads_one_source_per_window(self, start, end, expected):
        assert s2_source_for_window(start, end) == expected

    def test_s2_source_for_window_reads_an_explicit_source_as_given(self):
        assert s2_source_for_window("2022-06-01", "2022-06-30", C1) == C1

    @pytest.mark.parametrize(
        "window,requested,run_years,recorded,expected",
        [
            (("2017-03-01", "2017-03-31"), NONE, {2017: PC}, None, PC),  # the run's year beats the table
            (("2018-01-01", "2018-12-31"), NONE, {2017: PC}, None, LEGACY),  # a year it does not name
            (("2017-01-01", "2017-12-31"), NONE, None, C1, C1),  # a resume keeps what its store records
            (("2017-01-01", "2017-12-31"), NONE, {2017: PC}, LEGACY, PC),  # ...unless the run names the year
            (("2017-01-01", "2017-12-31"), C1, {2017: PC}, LEGACY, C1),  # an explicit source beats all
        ],
    )
    def test_s2_source_for_window_precedence(self, window, requested, run_years, recorded, expected):
        assert s2_source_for_window(*window, requested, run_years, recorded) == expected

    @pytest.mark.parametrize(
        "provider,collection,error",
        [
            ("earth-search", None, "both a provider and a collection"),
            (None, "sentinel-2-l2a", "both a provider and a collection"),
            ("planetary-computer", "landsat-c2-l2", "not a Sentinel-2 L2A source"),
        ],
    )
    def test_s2_source_for_window_refuses_half_a_source_or_another_sensor(self, provider, collection, error):
        with pytest.raises(ValueError, match=error):
            s2_source_for_window("2023-01-01", "2023-12-31", (provider, collection))

    def test_get_collection_config_raises_on_unknown_collection(self):
        """Unknown collection should raise ValueError with available options."""
        with pytest.raises(ValueError, match="Unknown collection"):
            _get_collection_config("earth-search", "nonexistent-collection")


class TestSTACQueryBuilder:
    """Tests for STAC query parameter construction."""

    @pytest.mark.parametrize(
        "provider,collection,tile_id,expected_property,expected_value",
        [
            ("earth-search", "sentinel-2-l2a", "33UUP", "grid:code", "MGRS-33UUP"),
            ("earth-search", "landsat-c2-l2", "042", "landsat:wrs_path", "042"),
            ("planetary-computer", "sentinel-2-l2a", "33UUP", "s2:mgrs_tile", "33UUP"),
        ],
    )
    def test_build_stac_query_uses_correct_tile_property(
        self, provider, collection, tile_id, expected_property, expected_value
    ):
        """Query builder produces correct tile property and prefix per provider/collection."""
        config = _get_collection_config(provider, collection)
        query = _build_stac_query(config, tile_id, "2024-01-01", "2024-01-31")

        assert query["collections"] == [config.collection_id]
        assert query["datetime"] == "2024-01-01/2024-01-31"
        assert expected_property in query["query"]
        assert query["query"][expected_property]["eq"] == expected_value


class TestIngestTile:
    """Tests for the high-level ingest_tile function."""

    def test_ingest_tile_returns_none_when_all_dates_exist(self, mock_stac_item, sample_reflectance_data, monkeypatch):
        """When all queried dates already exist, returns (None, baselines)."""
        # Mock the STAC query to return items we control
        items = [
            mock_stac_item("2024-01-01", baseline="04.00"),
            mock_stac_item("2024-01-06", baseline="04.00"),
        ]

        def mock_query(*args, **kwargs):
            return items

        monkeypatch.setattr("tessera_embeddings.ingest.stac._query_stac_items", mock_query)

        # All dates already exist
        existing_dates = {"2024-01-01", "2024-01-06"}

        result_data, result_baselines = ingest_tile(
            provider="earth-search",
            collection="sentinel-2-l2a",
            tile_id="33UUP",
            start_date="2024-01-01",
            end_date="2024-01-10",
            existing_dates=existing_dates,
            # 33UUP is UTM zone 33 (central meridian 15E). Required now: solar-day grouping
            # refuses a call carrying no geometry rather than stamping UTC dates silently.
            mid_longitude=15.0,
        )

        assert result_data is None
        assert result_baselines == {"2024-01-01": 400, "2024-01-06": 400}

    def test_ingest_tile_leaves_a_collection_owed_no_offset_alone(
        self, mock_stac_item, sample_reflectance_data, monkeypatch
    ):
        """A collection with no correction threshold gets odc's own driver, not ours.

        Sentinel-1 and Landsat carry no BOA offset, so wrapping their reads would add a decision
        where there is no question — and `requires_baseline_correction` is the gate that keeps the
        whole mechanism off those paths, including OPERA's, which shares this entry point.
        """
        items = [mock_stac_item("2024-01-01", baseline="04.00")]
        monkeypatch.setattr("tessera_embeddings.ingest.stac._query_stac_items", lambda *a, **k: items)
        captured: dict[str, object] = {}

        def mock_load(*args, **kwargs):
            captured["driver"] = kwargs.get("driver")
            return sample_reflectance_data(["2024-01-01"], height=32, width=32, seed=42)

        monkeypatch.setattr("tessera_embeddings.ingest.stac._load_from_stac", mock_load)
        ingest_tile(
            provider="earth-search",
            collection="landsat-c2-l2",
            tile_id="33UUP",
            start_date="2024-01-01",
            end_date="2024-01-10",
            existing_dates=None,
            mid_longitude=15.0,
        )
        assert captured["driver"] is None

    def test_ingest_tile_does_not_correct_extra_bands(self, mock_stac_item, sample_reflectance_data, monkeypatch):
        """Extra bands (like SCL) should NOT have baseline correction applied."""
        items = [mock_stac_item("2024-01-01", baseline="04.00")]

        def mock_query(*args, **kwargs):
            return items

        monkeypatch.setattr("tessera_embeddings.ingest.stac._query_stac_items", mock_query)

        # Create data with an extra "scl" band
        raw_data = sample_reflectance_data(["2024-01-01"], height=32, width=32, seed=42)
        raw_data["blue"].values[:] = 2000
        scl_values = np.full((1, 32, 32), 4, dtype=np.uint8)  # 4 = vegetation
        raw_data["scl"] = (["time", "northing", "easting"], scl_values)
        captured: dict[str, object] = {}

        def mock_load(*args, **kwargs):
            driver = kwargs.get("driver")
            captured["reflectance_assets"] = driver.md_parser.reflectance_assets
            return raw_data

        monkeypatch.setattr("tessera_embeddings.ingest.stac._load_from_stac", mock_load)

        result_data, _ = ingest_tile(
            provider="earth-search",
            collection="sentinel-2-l2a",
            tile_id="33UUP",
            start_date="2024-01-01",
            end_date="2024-01-10",
            existing_dates=None,
            extra_bands=["scl"],
            # 33UUP is UTM zone 33 (central meridian 15E). Required now: solar-day grouping
            # refuses a call carrying no geometry rather than stamping UTC dates silently.
            mid_longitude=15.0,
        )

        assert result_data is not None
        # `scl` is excluded STRUCTURALLY now, not by a list of band names the corrector was told to
        # skip. The offset decision is stamped onto reflectance sources only, so the scene
        # classification layer carries no decision at all and the reader has nothing to apply.
        # Asserted on the resolved asset keys, because that is the thing that could go wrong.
        assert "scl" not in captured["reflectance_assets"]
        assert set(captured["reflectance_assets"]) == set(S2_L2A_BANDS)
        assert result_data["scl"].values[0, 0, 0] == 4

    def test_ingest_tile_applies_post_load_fn(self, mock_stac_item, sample_reflectance_data, monkeypatch):
        """post_load_fn should be applied after loading and baseline correction."""
        items = [mock_stac_item("2024-01-01", baseline="02.00")]  # No baseline correction

        def mock_query(*args, **kwargs):
            return items

        monkeypatch.setattr("tessera_embeddings.ingest.stac._query_stac_items", mock_query)

        raw_data = sample_reflectance_data(["2024-01-01"], height=32, width=32, seed=42)
        raw_data["blue"].values[:] = 100

        def mock_load(*args, **kwargs):
            return raw_data

        monkeypatch.setattr("tessera_embeddings.ingest.stac._load_from_stac", mock_load)

        # Post-load function that doubles all blue values
        def double_blue(ds):
            return ds.assign(blue=ds["blue"] * 2)

        result_data, _ = ingest_tile(
            provider="earth-search",
            collection="sentinel-2-l2a",
            tile_id="33UUP",
            start_date="2024-01-01",
            end_date="2024-01-10",
            existing_dates=None,
            post_load_fn=double_blue,
            # 33UUP is UTM zone 33 (central meridian 15E). Required now: solar-day grouping
            # refuses a call carrying no geometry rather than stamping UTC dates silently.
            mid_longitude=15.0,
        )

        assert result_data is not None
        assert result_data["blue"].values[0, 0, 0] == 200


class TestTheSolarDaySortKey:
    """The one key both ingest paths sort on."""

    @staticmethod
    def _item(cloud, item_id="S2A_T13TDE_20240615_0_L2A"):
        props = {} if cloud is None else {"eo:cloud_cover": cloud}
        return SimpleNamespace(id=item_id, datetime=datetime(2024, 6, 15, 12, 0), properties=props)

    def test_a_missing_reading_sorts_after_a_measured_full_cloud(self):
        """100 is a real reading, so a missing value must not tie with it.

        On a tie the `id` term decides, which would let an unmeasured scene take ground from one
        known to be fully clouded — the opposite of the documented guarantee.
        """
        assert solar_day_sort_key(self._item(None)) > solar_day_sort_key(self._item(100))

    def test_an_equal_cloud_tie_is_settled_by_id_not_by_input_order(self):
        assert solar_day_sort_key(self._item(5.0, "AAA")) < solar_day_sort_key(self._item(5.0, "BBB"))


class TestSolarDayFusionOrdering:
    """Which of two overlapping same-day scenes wins a pixel, and it is decided by ORDER.

    `ingest_tile` loads with `preserve_original_order=True` and `groupby="solar_day"`, and odc fuses
    a group with `nodata_fuser`, which writes only where the destination is still empty. So the FIRST
    valid source of a group supplies a pixel and later ones fill its gaps — the list handed to the
    loader must therefore START with the clearest scene.

    `test_solar_day_fusion.py` pins the mechanism itself against real rasters; this pins the order
    handed to the loader.
    """

    def test_the_clearest_scene_of_a_solar_day_is_loaded_first(self, mock_stac_item, monkeypatch):
        seen: dict = {}

        def mock_query(*args, **kwargs):
            # Deliberately delivered clearest-first, which is what query_stac_items produces.
            return [
                mock_stac_item("2024-01-01T10:00:00", cloud_cover=2.0),
                mock_stac_item("2024-01-01T10:05:00", cloud_cover=55.0),
                mock_stac_item("2024-01-01T10:10:00", cloud_cover=90.0),
            ]

        monkeypatch.setattr("tessera_embeddings.ingest.stac._query_stac_items", mock_query)

        def stamp_noon(items, mid_longitude=None):
            """What the real function does to `.datetime`, without the longitude offset.

            A bare pass-through is no longer a faithful stub: every date derived downstream goes
            through `solar_day_of`, which refuses an item that has not been stamped. The offset is
            what this test is isolating away from, not the stamping.
            """
            for item in items:
                item.datetime = item.datetime.replace(hour=12, minute=0, second=0, microsecond=0)
            return items

        monkeypatch.setattr("tessera_embeddings.ingest.stac.normalize_to_solar_day", stamp_noon)

        def fake_load(items, **kwargs):
            seen["order"] = [it.properties["eo:cloud_cover"] for it in items]
            seen["preserve"] = kwargs.get("preserve_original_order")
            seen["groupby"] = kwargs.get("groupby")
            raise _StopLoadError

        import odc.stac

        monkeypatch.setattr(odc.stac, "load", fake_load)

        with pytest.raises(_StopLoadError):
            ingest_tile(
                provider="earth-search",
                collection="sentinel-2-l2a",
                tile_id="33UUP",
                start_date="2024-01-01",
                end_date="2024-01-02",
                # 33UUP is UTM zone 33 (central meridian 15E). Required now: solar-day grouping
                # refuses a call carrying no geometry rather than stamping UTC dates silently.
                mid_longitude=15.0,
            )

        assert seen["preserve"] is True, "the premise: order decides, so order must be correct"
        assert seen["groupby"] == "solar_day"
        assert seen["order"] == [2.0, 55.0, 90.0], "clearest first, because the fuser keeps the first"


class _StopLoadError(Exception):
    """Cuts `ingest_tile` off at the load call — the ordering is what this asserts."""


class TestBuildStacQueryBboxFallback:
    """Tests for _build_stac_query bbox fallback behavior."""

    def test_falls_back_to_bbox_when_no_tile_property(self):
        """Collections with tile_id_property=None should use bbox query."""
        config = CollectionConfig(
            collection_id="OPERA_L2_RTC-S1_V1_1",
            bands=["0_VV", "0_VH"],
            resolution=10,
            tile_id_property=None,
        )
        bbox = (11.0, 48.0, 12.0, 49.0)
        query = _build_stac_query(config, "33UUP", "2024-01-01", "2024-01-31", bbox=bbox)

        assert "bbox" in query
        assert query["bbox"] == bbox

    def test_raises_when_no_tile_property_and_no_bbox(self):
        """Collections with tile_id_property=None and no bbox should raise."""
        config = CollectionConfig(
            collection_id="OPERA_L2_RTC-S1_V1_1",
            bands=["0_VV", "0_VH"],
            resolution=10,
            tile_id_property=None,
        )

        with pytest.raises(ValueError, match="no tile_id_property"):
            _build_stac_query(config, "33UUP", "2024-01-01", "2024-01-31")

    def test_tile_id_none_with_bbox_uses_bbox_query(self):
        """tile_id=None with bbox should use bbox-based query, even when
        collection has a tile_id_property (ROI-based ingestion).
        """
        config = _get_collection_config("earth-search", "sentinel-2-l2a")
        bbox = (-95.0, 45.0, -94.0, 46.0)
        query = _build_stac_query(config, None, "2024-01-01", "2024-01-31", bbox=bbox)

        assert "bbox" in query
        assert query["bbox"] == bbox

    def test_tile_id_none_without_bbox_raises(self):
        """tile_id=None without bbox should raise ValueError."""
        config = _get_collection_config("earth-search", "sentinel-2-l2a")

        with pytest.raises(ValueError, match="no bbox was provided"):
            _build_stac_query(config, None, "2024-01-01", "2024-01-31")


class TestAntimeridianBboxSplit:
    """Zones 01 and 60 emit a west>east bbox; the catalog search must not see it.

    The land mask writes the GeoJSON/STAC crossing convention (west > east) for the
    UTM zones that snap just past +/-180, because plain min/max there would produce a
    box spanning nearly the globe. Sending that tuple to a catalog is a bet on the
    server reading it as a crossing; the two ways that bet loses are opposite — no
    dates at all, or an unbounded item set — so the query is split instead.
    """

    def test_ordinary_bbox_is_passed_through_untouched(self):
        bbox = (-95.0, 45.0, -94.0, 46.0)
        assert split_antimeridian_bbox(bbox) == [bbox]

    def test_absent_bbox_still_yields_one_query(self):
        # Tile-id queries carry no bbox; callers loop over the result unconditionally.
        assert split_antimeridian_bbox(None) == [None]

    def test_crossing_bbox_splits_at_the_antimeridian(self):
        assert split_antimeridian_bbox((179.5, -18.0, -179.5, -16.0)) == [
            (179.5, -18.0, 180.0, -16.0),
            (-180.0, -18.0, -179.5, -16.0),
        ]

    def test_query_runs_both_halves_and_dedupes_straddling_items(self, monkeypatch):
        """A granule crossing +/-180 is returned by BOTH searches — load it once."""
        searched: list = []

        def _raw(id_: str) -> dict:
            """A minimal valid STAC item dict.

            Dicts rather than stubs because the query pages as dicts and hydrates AFTER
            pruning, so this also covers that a pruned item is still something
            ``Item.from_dict`` accepts.
            """
            return {
                "type": "Feature",
                "stac_version": "1.0.0",
                "id": id_,
                "geometry": {"type": "Point", "coordinates": [179.9, -17.0]},
                "bbox": [179.9, -17.0, 179.9, -17.0],
                "properties": {"datetime": "2024-01-05T00:00:00Z"},
                "links": [{"rel": "self", "href": f"https://example/{id_}"}],
                "assets": {b: {"href": f"s3://b/{id_}-{b}.tif"} for b in (*S2_L2A_BANDS, "scl")},
            }

        class _Search:
            def __init__(self, ids):
                self._ids = ids

            def pages_as_dicts(self):
                # The query walks PAGES, so a failure can name the page ordinal it died
                # on. `items_as_dicts` is defined upstream as exactly this, flattened over
                # each page's "features", so the two differ only in attribution.
                yield {"features": [_raw(i) for i in self._ids]}

        class _Client:
            def search(self, **kw):
                searched.append(kw["bbox"])
                # The straddling granule "S" comes back from each half.
                return _Search(["S", "E"] if kw["bbox"][2] == 180.0 else ["S", "W"])

        monkeypatch.setattr("tessera_embeddings.ingest.stac.Client.open", lambda *a, **k: _Client())
        config = _get_collection_config("earth-search", "sentinel-2-l2a")
        provider = _get_provider_config("earth-search")
        items = _query_stac_items(
            provider, config, None, "2024-01-01", "2024-01-31", bbox=(179.5, -18.0, -179.5, -16.0)
        )

        # BOTH halves are searched, once each. Asserted as a SET, because the walk is
        # concurrent (`ThreadPoolExecutor`, `stac-window`) and the order two worker threads
        # reach `search` in is a race. This was a list comparison and it flaked in CI on
        # 3.12 while passing on 3.13 — a real race the assertion was hiding, not a fluke.
        assert sorted(searched) == sorted([(179.5, -18.0, 180.0, -16.0), (-180.0, -18.0, -179.5, -16.0)])
        assert len(searched) == 2, "each half searched exactly once"
        # The OUTPUT order is deterministic, and that is the property the concurrent walk was
        # built to preserve: the window tree is read back depth-first in the order a serial
        # walk produced, so the same request always yields the same item sequence. Straddling
        # item "S" is deduped to one copy and keeps the position its first sighting gave it.
        assert [i.id for i in items] == ["S", "E", "W"]


class TestPlanetaryComputerItems:
    """A Planetary Computer item, recorded from the live catalogue, as the query layer hands it on."""

    @staticmethod
    def _rekeyed() -> dict:
        raw = json.loads((FIXTURES / "stac_items" / "planetary_computer_s2_2017_15TVF.json").read_text())
        return _rekey_assets(raw, PROVIDERS["planetary-computer"].collections["sentinel-2-l2a"])

    def test_it_is_keyed_by_band_name_and_survives_pruning(self):
        config = PROVIDERS["planetary-computer"].collections["sentinel-2-l2a"]
        item = self._rekeyed()
        assert set(item["assets"]) == _loadable_assets(config)
        assert _prune_item_dict(item, _loadable_assets(config)) == item

    def test_the_loader_reads_integers_with_zero_as_nodata(self):
        """Without the declared pixel type the loader reads float with no nodata, so a granule's
        empty area outside its swath would overwrite its neighbour's pixels.
        """
        ds = odc.stac.load([Item.from_dict(self._rekeyed())], bands=["blue", "scl"], chunks={}, resolution=10)
        assert (ds["blue"].dtype, ds["blue"].attrs["nodata"]) == (np.uint16, 0)
        assert (ds["scl"].dtype, ds["scl"].attrs["nodata"]) == (np.uint8, 0)


class TestItemPruning:
    """Tests for _prune_item_dict / _loadable_assets.

    Retained items dominate the ingest driver's memory, and pruning them is only safe if
    it cannot drop metadata the loader needs. These tests pin the deny-list contract: kept
    assets and all other item fields survive byte-for-byte.
    """

    @staticmethod
    def _item(assets: dict | None = None) -> dict:
        return {
            "type": "Feature",
            "stac_version": "1.0.0",
            "stac_extensions": ["https://stac-extensions.github.io/projection/v1.1.0/schema.json"],
            "id": "S2A_TEST_20240603",
            "collection": "sentinel-2-l2a",
            "bbox": [24.0, 36.0, 25.0, 37.0],
            "geometry": {"type": "Polygon", "coordinates": [[[24, 36], [25, 36], [25, 37], [24, 36]]]},
            "properties": {
                "datetime": "2024-06-03T10:04:10.274000Z",
                # The CRS lives here for this collection. An allow-list built expecting
                # `proj:epsg` silently dropped it, which is why pruning is a deny-list.
                "proj:code": "EPSG:32634",
                "s2:processing_baseline": "05.10",
                "eo:cloud_cover": 4.66,
            },
            "assets": assets
            if assets is not None
            else {
                "blue": {
                    "href": "s3://b/blue.tif",
                    "proj:shape": [10980, 10980],
                    "raster:bands": [{"nodata": 0, "scale": 1}],
                },
                "scl": {"href": "s3://b/scl.tif", "proj:shape": [5490, 5490]},
                "visual": {"href": "s3://b/visual.tif"},
                "thumbnail": {"href": "s3://b/thumb.jpg"},
                "granule_metadata": {"href": "s3://b/meta.xml"},
            },
            "links": [{"rel": "self", "href": "https://example/item"}],
        }

    def test_loadable_assets_is_bands_plus_scl(self):
        cfg = CollectionConfig(collection_id="c", bands=["blue", "green"], resolution=10, has_scl=True)
        assert _loadable_assets(cfg) == frozenset({"blue", "green", "scl"})

    def test_loadable_assets_omits_scl_when_absent(self):
        cfg = CollectionConfig(collection_id="c", bands=["vv", "vh"], resolution=10, has_scl=False)
        assert _loadable_assets(cfg) == frozenset({"vv", "vh"})

    def test_drops_unread_assets_and_links(self):
        pruned = _prune_item_dict(self._item(), frozenset({"blue", "scl"}))
        assert set(pruned["assets"]) == {"blue", "scl"}
        assert pruned["links"] == []

    def test_kept_assets_and_other_fields_survive_verbatim(self):
        """The deny-list contract: nothing inside a kept asset, and no other field, changes."""
        src = self._item()
        pruned = _prune_item_dict(src, frozenset({"blue", "scl"}))
        assert pruned["assets"]["blue"] == src["assets"]["blue"]
        assert pruned["assets"]["scl"] == src["assets"]["scl"]
        for key in ("id", "collection", "type", "stac_version", "stac_extensions", "bbox", "geometry", "properties"):
            assert pruned[key] == src[key], key

    def test_a_partial_asset_match_retains_the_whole_item(self):
        """The alias case: matching SOME requested names is not enough to prune safely.

        Ask for `blue` and `scl` against an item carrying `B02` and `scl` — one name matches,
        so the old `if not kept` guard let the prune run, keeping `scl` and deleting `B02`.
        The loader then asks for `blue`, whose only source has just been removed, and the
        load fails having passed every check before it. Nothing here can see the alias table
        that maps a band name to an asset key, so an absent name and an aliased one look
        identical — and the costs are not symmetric: retaining spends memory, wrongly
        pruning loses the band.
        """
        item = self._item()
        item["assets"]["B02"] = item["assets"].pop("blue")  # native key, not the requested name

        pruned = _prune_item_dict(item, frozenset({"blue", "scl"}))

        assert pruned is item, "a partial match must leave the item untouched"
        assert "B02" in pruned["assets"], "the asset backing the requested band must survive"

    def test_does_not_mutate_the_input(self):
        src = self._item()
        _prune_item_dict(src, frozenset({"blue"}))
        assert set(src["assets"]) == {"blue", "scl", "visual", "thumbnail", "granule_metadata"}
        assert src["links"] != []

    def test_unrecognised_asset_names_leave_the_item_untouched(self):
        """A collection whose assets are named differently must keep its bands, not lose them."""
        src = self._item(assets={"B02": {"href": "s3://b/B02.tif"}})
        assert _prune_item_dict(src, frozenset({"blue", "scl"})) is src

    def test_pruned_dict_still_builds_a_pystac_item(self):
        """The pruned form is hydrated immediately, so it must remain a valid STAC Item."""
        from pystac import Item

        item = Item.from_dict(_prune_item_dict(self._item(), frozenset({"blue", "scl"})))
        assert item.id == "S2A_TEST_20240603"
        assert set(item.assets) == {"blue", "scl"}
        assert item.properties["proj:code"] == "EPSG:32634"
        assert str(item.datetime)[:10] == "2024-06-03"


def _c1_item(item_id: str, cloud: float, assets: dict) -> dict:
    """A Collection 1 item on 2021-04-24, as Earth Search serves it."""
    return {
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": item_id,
        "geometry": None,
        "bbox": None,
        "properties": {"datetime": "2021-04-24T00:03:57.327000Z", "eo:cloud_cover": cloud},
        "links": [],
        "assets": {k: {"href": f"s3://b/{item_id}/{k}", **a} for k, a in assets.items()},
    }


def _query_c1(monkeypatch, features: list[dict], extra_bands: list[str] | None = None) -> list[str]:
    page = {"features": features}
    client = SimpleNamespace(search=lambda **_: SimpleNamespace(pages_as_dicts=lambda: iter([page])))
    monkeypatch.setattr(stac_module.Client, "open", lambda *a, **k: client)
    items = _query_stac_items(
        _get_provider_config(C1[0]),
        _get_collection_config(*C1),
        None,
        "2021-04-24",
        "2021-04-24",
        bbox=(150, -27, 152, -25),
        extra_bands=extra_bands,
    )
    return [i.id for i in items]


def test_an_item_lacking_a_requested_band_is_dropped_at_query_time(monkeypatch, caplog):
    """Earth Search's real `S2A_T55JHM_20210424T000236_L2A`, trimmed to what matters.

    It carries none of the bands read, but keeps a `preview` whose `eo:bands` name `blue`, and its
    zero cloud cover sorts it FIRST in its solar day. odc takes the band table from the first item,
    so loaded first it resolved `blue` to `('preview', 3)` and raised `KeyError`, failing a leg.
    """

    def bands(*pairs: str) -> list[dict]:
        return [{"name": n, "common_name": c} for n, c in zip(pairs[::2], pairs[1::2], strict=True)]

    bad = _c1_item(
        "S2A_T55JHM_20210424T000236_L2A",
        0,
        {
            "coastal": {"roles": ["data", "reflectance"], "eo:bands": bands("B01", "coastal")},
            "nir09": {"roles": ["data", "reflectance"], "eo:bands": bands("B09", "nir09")},
            "preview": {"roles": ["overview"], "eo:bands": bands("B04", "red", "B03", "green", "B02", "blue")},
            "thumbnail": {"roles": ["thumbnail"]},
            **{k: {"roles": ["metadata"]} for k in ("granule_metadata", "tileinfo_metadata", "product_metadata")},
        },
    )
    good = _c1_item("S2A_T55JGJ_20210424T000236_L2A", 12.5, {b: {"roles": ["data"]} for b in (*S2_L2A_BANDS, "scl")})

    assert _query_c1(monkeypatch, [bad, good]) == [good["id"]]
    assert f"Dropping asset-incomplete STAC item {bad['id']}" in caplog.text


@pytest.mark.parametrize(("extra_bands", "kept"), [(None, True), (["scl"], False)])
def test_completeness_is_judged_against_the_bands_read(monkeypatch, extra_bands, kept):
    """An item lacking only `scl` is complete for a load that does not read it."""
    no_scl = _c1_item("S2A_NO_SCL", 5, {b: {"roles": ["data"]} for b in S2_L2A_BANDS})
    assert (_query_c1(monkeypatch, [no_scl], extra_bands) == [no_scl["id"]]) is kept


def test_requested_extra_bands_survive_item_pruning(monkeypatch):
    """Pruning runs at QUERY time, before odc.stac.load resolves bands.

    An asset dropped there cannot be loaded later, so a caller asking for a QA or
    visualisation band would get a missing-band error instead of the band —
    `ingest_tile` and `load_stac_items` both still document that option.
    """
    config = _get_collection_config("earth-search", "sentinel-2-l2a")
    assert "aot" not in _loadable_assets(config)
    assert "aot" in _loadable_assets(config, ["aot"])
    # The collection's own bands are never dropped by asking for an extra one.
    assert set(config.bands) <= _loadable_assets(config, ["aot"])

    # ...and the request has to REACH the pruning, which happens two calls below
    # `ingest_tile`. Keeping only the `_loadable_assets` half of this correct still
    # loses the band, because the query never hears about it.
    seen: dict = {}

    def capture(*_a, extra_bands=None, **_k):
        seen["extra_bands"] = extra_bands
        return []

    monkeypatch.setattr("tessera_embeddings.ingest.stac._query_stac_items", capture)
    ingest_tile(
        provider="earth-search",
        collection="sentinel-2-l2a",
        tile_id="33UUP",
        start_date="2024-01-01",
        end_date="2024-01-10",
        extra_bands=["aot"],
        # 33UUP is UTM zone 33 (central meridian 15E). Required now: solar-day grouping
        # refuses a call carrying no geometry rather than stamping UTC dates silently.
        mid_longitude=15.0,
    )
    assert seen["extra_bands"] == ["aot"]


def test_the_loader_refuses_a_grouping_it_cannot_honour():
    """`groupby="time"` is a lie by the time items reach the loader.

    `query_stac_items` stamps every item to noon of its solar day — the package's one
    application of the offset — so no exact acquisition timestamp survives to group on.
    Grouping by "time" would collapse a day's separate acquisitions exactly as
    "solar_day" does while reporting a different convention, which is worse than
    refusing: the caller would believe it had exact timestamps.
    """
    config = _get_collection_config("earth-search", "sentinel-2-l2a")
    with pytest.raises(ValueError, match="groupby='time' is not supported"):
        _load_from_stac([object()], config, groupby="time")


class _FakeCatalogue:
    """A catalogue that honours a date window, pages, reports its match count, and counts serves.

    Built as an ORACLE rather than a stub: the same fake, asked for one window or for
    several covering the same days, must hand back the same items. A stub replaying a
    fixed page list could not tell those two apart, so it could not fail.
    """

    def __init__(self, per_day: dict[str, list[str]], page_size: int):
        self.per_day = per_day
        self.page_size = page_size
        self.windows: list[str] = []
        self.served_by_window: dict[str, set[str]] = {}

    def raw(self, item_id: str, day: str) -> dict:
        return {
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": item_id,
            "geometry": {"type": "Point", "coordinates": [5.0, 45.0]},
            "bbox": [5.0, 45.0, 5.0, 45.0],
            "properties": {"datetime": f"{day}T10:00:00Z"},
            "links": [],
            "assets": {b: {"href": f"s3://b/{item_id}-{b}.tif"} for b in (*S2_L2A_BANDS, "scl")},
        }

    def search(self, **kw):
        start, end = kw["datetime"].split("/")
        self.windows.append(kw["datetime"])
        matched = [
            (item_id, day) for day, ids in sorted(self.per_day.items()) if start <= day <= end for item_id in ids
        ]
        return _FakeSearch(self, kw["datetime"], matched)


class _FakeSearch:
    def __init__(self, catalogue: _FakeCatalogue, window: str, matched: list[tuple[str, str]]):
        self.catalogue = catalogue
        self.window = window
        self.matched = matched

    def pages_as_dicts(self):
        size = self.catalogue.page_size
        for offset in range(0, max(len(self.matched), 1), size):
            chunk = self.matched[offset : offset + size]
            served = self.catalogue.served_by_window.setdefault(self.window, set())
            served.update(item_id for item_id, _ in chunk)
            yield {
                "numberMatched": len(self.matched),
                "features": [self.catalogue.raw(item_id, day) for item_id, day in chunk],
            }


def _catalogue_over(days: int, per_day_count: int, page_size: int):
    per_day = {f"2024-03-{day:02d}": [f"S2_{day:02d}_{n}" for n in range(per_day_count)] for day in range(1, days + 1)}
    every_id = {item_id for ids in per_day.values() for item_id in ids}
    return _FakeCatalogue(per_day, page_size), every_id


class TestADeepWindowIsQueriedAsShorterOnes:
    """A window the catalogue will not page to the end of is re-cut, not failed.

    Earth Search refuses certain individual page requests deterministically, as a function
    of the request rather than of how deep the walk has got, so retrying the same window
    cannot succeed. The only thing re-cutting may change is how many searches run — never
    which items come back, because this module is inside the mosaic content fingerprint.
    """

    @staticmethod
    def _run(catalogue, monkeypatch, ceiling, start="2024-03-01", end="2024-03-30"):
        provider = _get_provider_config("earth-search")
        collection = _get_collection_config("earth-search", "sentinel-2-l2a")
        monkeypatch.setattr(stac_module, "_MAX_QUERY_ITEMS", ceiling)
        monkeypatch.setattr(stac_module.Client, "open", lambda *a, **k: catalogue)
        return _query_stac_items(provider, collection, None, start, end, bbox=(4.0, 44.0, 6.0, 46.0))

    def test_the_item_set_is_what_an_unsliced_query_would_have_returned(self, monkeypatch):
        """The comparison that matters: sliced against unsliced, one fake catalogue."""
        page = _get_provider_config("earth-search").max_page_size
        whole, every_id = _catalogue_over(days=30, per_day_count=20, page_size=page)
        sliced, _ = _catalogue_over(days=30, per_day_count=20, page_size=page)

        unsliced_items = self._run(whole, monkeypatch, ceiling=10_000_000)
        sliced_items = self._run(sliced, monkeypatch, ceiling=250)

        assert len(whole.windows) == 1, "the control must NOT have been sliced, or it proves nothing"
        assert len(sliced.windows) > 1, "the subject must have been sliced, or it proves nothing"
        assert {i.id for i in sliced_items} == {i.id for i in unsliced_items} == every_id
        assert len(sliced_items) == len(every_id), "a re-partition must not duplicate an item"

    def test_an_item_on_a_boundary_day_shared_by_two_windows_is_returned_once(self, monkeypatch):
        """Adjacent windows share their boundary day on purpose; the dedupe keeps it single.

        The shorter windows are identified by EXCLUDING the input window, so a re-serve by
        the abandoned parent walk cannot be mistaken for the sibling overlap this is about.
        """
        page = _get_provider_config("earth-search").max_page_size
        catalogue, every_id = _catalogue_over(days=8, per_day_count=5, page_size=page)

        items = self._run(catalogue, monkeypatch, ceiling=20, start="2024-03-01", end="2024-03-08")

        shorter = [ids for w, ids in catalogue.served_by_window.items() if w != "2024-03-01/2024-03-08"]
        overlaps = [a & b for i, a in enumerate(shorter) for b in shorter[i + 1 :] if a & b]
        assert overlaps, f"no two shorter windows shared an item, so the overlap was never exercised: {shorter}"
        assert len(items) == len(every_id), "an item two windows both matched was returned twice"
        assert {i.id for i in items} == every_id


class TestSplitQueryWindow:
    """The re-partition itself: it must cover the input, and it must terminate."""

    @staticmethod
    def _sent(start: str, end: str) -> tuple[str, str]:
        """The instants the catalogue is actually asked for, per the client's own expansion.

        Read out of ``pystac_client`` rather than restated here, because the whole point of
        an instant boundary is what the client does to a bare date: expand it to
        ``T23:59:59Z`` and leave the last second of that day unasked for. A change to that
        expansion upstream must fail this, not be agreed with by a local copy of it.
        """
        expanded = ItemSearch(url="http://example.invalid/search", datetime=f"{start}/{end}")
        low, _, high = expanded.get_parameters()["datetime"].partition("/")
        return low, high

    def test_the_union_is_the_input_exactly_with_no_gap_and_no_overhang(self):
        """The property the whole re-partition rests on, checked on the wire form.

        Two failures are possible and both are silent. A GAP drops items the unsplit window
        would have returned, which reads downstream as missing data. An OVERHANG returns
        items it would not have, which changes a mosaic's content for the same request. The
        interior boundaries must therefore be shared instants, and the outer bounds must be
        the caller's own strings.
        """
        for start, end, parts in [
            ("2024-03-01", "2024-03-30", 4),
            ("2019-02-28", "2019-04-01", 6),
            ("2019-03-21", "2019-03-22", 2),
            ("2019-03-16", "2019-03-19T00:00:00Z", 2),
        ]:
            windows = split_query_window(start, end, parts)
            assert windows, (start, end, parts)
            asked = [self._sent(*w) for w in windows]
            whole_low, whole_high = self._sent(start, end)
            assert asked[0][0] == whole_low
            assert asked[-1][1] == whole_high
            # Consecutive requests must meet on the SAME instant: earlier means a gap,
            # later means the seam was covered twice by a whole day.
            assert [low for low, _ in asked[1:]] == [high for _, high in asked[:-1]]

    def test_a_single_day_cannot_be_cut(self):
        assert split_query_window("2024-03-01", "2024-03-01", 2) == []

    def test_a_window_ending_on_a_boundary_instant_can_still_be_cut(self):
        """The recursion re-cuts its OWN output, so it has to parse the instants it emits.

        A window whose end is a boundary instant is exclusive of that instant's day, so a
        one-day window in that form is at the floor and must stop rather than emit a part
        it cannot shorten again.
        """
        assert split_query_window("2019-03-16", "2019-03-19T00:00:00Z", 2) == [
            ("2019-03-16", "2019-03-17T00:00:00Z"),
            ("2019-03-17T00:00:00Z", "2019-03-19T00:00:00Z"),
        ]
        assert split_query_window("2019-03-21", "2019-03-22T00:00:00Z", 2) == []

    def test_two_days_split_into_one_day_each(self):
        """The floor of the recursion, and it must not stall there.

        Stopping here would leave a refused window with nothing to try, which is exactly
        where the live failure ended up. An instant boundary costs no length, so a two-day
        window cuts cleanly without the shared-day fallback the first fix needed.
        """
        assert split_query_window("2019-03-21", "2019-03-22", 2) == [
            ("2019-03-21", "2019-03-22T00:00:00Z"),
            ("2019-03-22T00:00:00Z", "2019-03-22"),
        ]

    def test_fewer_than_two_parts_is_no_split(self):
        assert split_query_window("2024-03-01", "2024-03-30", 1) == []


class TestTheWindowTreeIsFilledConcurrentlyAndReadBackInOrder:
    """`_fill_window_tree` runs windows at once; what it returns must not depend on that.

    The scheduler is the one piece of this query that can be wrong in a way no item count
    reveals: a different interleaving that still returns every item, in a different
    sequence. So these tests fix the tree and vary only the width and the timing, and
    assert the output is identical every time.

    Delays are derived from each node's label rather than drawn at random, so a failure
    here reproduces instead of appearing once in a hundred runs.
    """

    @staticmethod
    def _tree(depth: int, breadth: int, prefix: str = "r") -> stac_module._WindowWalk:
        """A synthetic tree whose nodes are labelled by their path from the root."""
        node = stac_module._WindowWalk(None, (prefix, prefix))
        if depth > 1:
            node.children = [
                TestTheWindowTreeIsFilledConcurrentlyAndReadBackInOrder._tree(depth - 1, breadth, f"{prefix}.{i}")
                for i in range(breadth)
            ]
        return node

    @staticmethod
    def _plan(node: stac_module._WindowWalk) -> dict[str, list[str]]:
        """The tree flattened to label -> child labels, so it can be rebuilt lazily.

        The real walk DISCOVERS children while running, so the test must too: handing
        `_fill_window_tree` a tree that already has its children would not exercise the
        part where a finished window feeds the worklist.
        """
        plan = {node.window[0]: [c.window[0] for c in node.children]}
        for child in node.children:
            plan.update(TestTheWindowTreeIsFilledConcurrentlyAndReadBackInOrder._plan(child))
        return plan

    def _run(self, plan, roots, workers, *, fail: set[str] = frozenset()):
        """Fill the tree, returning the visit order and whatever was raised."""
        walked: list[str] = []
        lock = threading.Lock()

        def walk(node):
            label = node.window[0]
            # A label-derived pause, so siblings finish out of submission order and the
            # ordering assertions are actually tested rather than trivially satisfied.
            time.sleep((hash(label) % 7) / 1000)
            with lock:
                walked.append(label)
            if label in fail:
                raise RuntimeError(f"refused {label}")
            node.children = [stac_module._WindowWalk(None, (c, c)) for c in plan[label]]

        raised = None
        try:
            stac_module._fill_window_tree(walk, roots, workers)
        except BaseException as exc:
            raised = exc
        return walked, raised

    @pytest.mark.parametrize("workers", [1, 8])
    def test_every_window_is_walked_and_read_back_depth_first(self, workers):
        """Width changes when a window runs, never the sequence the result is read in."""
        shape = self._tree(4, 3)
        plan = self._plan(shape)
        roots = [stac_module._WindowWalk(None, ("r", "r"))]

        walked, raised = self._run(plan, roots, workers)

        assert raised is None
        assert sorted(walked) == sorted(plan), "every window in the tree must be walked exactly once"
        assert len(walked) == len(plan)
        assert [n.window[0] for n in roots[0].preorder()] == [n.window[0] for n in shape.preorder()]

    @pytest.mark.parametrize("workers", [1, 8])
    def test_two_siblings_failing_at_once_raise_the_earlier_one(self, workers):
        """Which failure surfaces must be a function of the tree, never of a race.

        The attempt-budget layer above decides a refusal is deterministic by seeing the
        IDENTICAL signature again on a later attempt. If the failure raised depended on
        which task finished first, that comparison would be against a coin flip.
        """
        plan = self._plan(self._tree(3, 3))
        roots = [stac_module._WindowWalk(None, ("r", "r"))]

        walked, raised = self._run(plan, roots, workers, fail={"r.2", "r.0"})

        assert isinstance(raised, RuntimeError)
        assert str(raised) == "refused r.0", "the depth-first-earliest failure is the one raised"
        # Both failures still ran, and neither failed window contributed children.
        assert {"r.0", "r.2"} <= set(walked)
        assert [c.window[0] for c in roots[0].children] == ["r.0", "r.1", "r.2"]
        assert roots[0].children[0].children == []
        assert roots[0].children[2].children == []
        assert [c.window[0] for c in roots[0].children[1].children] == ["r.1.0", "r.1.1", "r.1.2"]

    def test_a_failure_does_not_stop_the_other_windows(self):
        """Every window is walked even after one fails, so the tree is always complete."""
        plan = self._plan(self._tree(3, 3))
        roots = [stac_module._WindowWalk(None, ("r", "r"))]

        walked, raised = self._run(plan, roots, 6, fail={"r.0"})

        assert isinstance(raised, RuntimeError)
        # 1 root + 3 children + 3x3 grandchildren, less the 3 the failed window never had.
        assert len(walked) == 1 + 3 + 3 * 3 - 3
        assert "r.1.0" in walked and "r.2.2" in walked

    def test_a_single_root_with_no_children_is_walked_once(self):
        roots = [stac_module._WindowWalk(None, ("only", "only"))]

        walked, raised = self._run({"only": []}, roots, 6)

        assert raised is None
        assert walked == ["only"]

    def test_several_roots_are_read_back_in_their_own_order(self):
        """The antimeridian split gives two roots; they must not interleave in the output."""
        plan = {"a": ["a.0"], "a.0": [], "b": ["b.0"], "b.0": []}
        roots = [stac_module._WindowWalk(None, ("a", "a")), stac_module._WindowWalk(None, ("b", "b"))]

        _, raised = self._run(plan, roots, 6)

        assert raised is None
        assert [n.window[0] for r in roots for n in r.preorder()] == ["a", "a.0", "b", "b.0"]


class TestTheSortIsTotalSoOrderCannotDependOnThePartition:
    """Items tying on solar day AND cloud cover must still land in a fixed order.

    `query_stac_items` sorts on those two keys and Python's sort is stable, so a tie used to
    keep whatever order the walk produced. That order depends on how the query was cut up: a
    solar day near the antimeridian can straddle an interior window seam, and the two halves
    then arrive in a different order than an unsplit walk gives them. Since the loader keeps
    the FIRST valid source of a group, crossing an item ceiling or hitting a refusal could
    change output pixels for the same requested range. A third key on `id` removes the tie, so
    the sequence is a function of the items alone.
    """

    @staticmethod
    def _item(item_id: str, date: str, cloud: float):
        return Item.from_dict(
            {
                "type": "Feature",
                "stac_version": "1.0.0",
                "id": item_id,
                "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
                "bbox": [0, 0, 1, 1],
                "properties": {"datetime": f"{date}T10:00:00Z", "eo:cloud_cover": cloud},
                "links": [],
                "assets": {},
            }
        )

    def _sorted_ids(self, items):
        got, _ = stac_module.query_stac_items(
            "earth-search",
            "sentinel-2-l2a",
            None,
            "2019-03-05",
            "2019-03-06",
            item_provider_fn=lambda: list(items),
            mid_longitude=0.5,
        )
        return [i.id for i in got]

    def test_the_same_items_in_any_arrival_order_come_out_the_same(self) -> None:
        """The property the re-partition needs: output is a function of the items, not the walk."""
        items = [
            self._item("S2A_ddd", "2019-03-05", 10.0),
            self._item("S2A_ccc", "2019-03-05", 10.0),
            self._item("S2A_bbb", "2019-03-05", 80.0),
            self._item("S2A_aaa", "2019-03-06", 10.0),
        ]

        forward = self._sorted_ids(items)
        backward = self._sorted_ids(list(reversed(items)))
        rotated = self._sorted_ids(items[2:] + items[:2])

        assert forward == backward == rotated
        # Clearest first within a day, because the fuser keeps the first valid source.
        assert forward[:3] == ["S2A_ccc", "S2A_ddd", "S2A_bbb"]

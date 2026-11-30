"""Dataclasses and the provider registry for querying satellite data from STAC catalogs."""

from dataclasses import dataclass, field
from functools import partial
from typing import Literal

from .satellites import (
    LANDSAT_C2_BANDS,
    S1_BASELINE_OFFSET,
    S1_BASELINE_THRESHOLD,
    S1_GRD_BANDS,
    S1_OPERA_BANDS,
    S2_BAND_MAPPING,
    S2_BASELINE_OFFSET,
    S2_BASELINE_THRESHOLD,
    S2_L1C_BANDS,
    S2_L2A_BANDS,
)


@dataclass(frozen=True)
class CollectionConfig:
    """Configuration for a specific STAC collection.

    Attributes:
        collection_id: STAC collection identifier (e.g., "sentinel-2-l2a")
        bands: List of band names to load
        resolution: Target resolution in meters
        baseline_threshold: Min baseline requiring correction (None = none)
        baseline_offset: Pixel offset for baseline correction (negative)
        tile_id_property: STAC property containing tile/grid ID
        tile_id_prefix: Prefix for tile ID in queries (e.g., "MGRS-")
        has_scl: whether this collection provides an SCL layer to use for cloudmask
        fusion_order: the sort a solar day's items get before the loader, which keeps the first
            valid source (``stac._FUSION_SORT_KEYS``); ``None`` leaves odc's ``(time, id)``
        harmonisation_varies_by_item: whether items here can disagree about whether the BOA
            offset was already subtracted, forcing a per-item decision from asset locations
        band_names_are_asset_keys: whether the names in ``bands`` are the item's asset keys
            rather than common names the loader resolves through an alias table
        asset_keys: this repository's band names mapped to the catalogue's own asset keys, for a
            catalogue serving the bands under other names; each item is re-keyed as it arrives
        source_index_band: the asset key of the band whose per-granule pixels decide the
            provenance source index, or ``None`` where this collection records none
    """

    collection_id: str
    bands: list[str]
    resolution: int
    baseline_threshold: int | None = None
    baseline_offset: int = 0
    tile_id_property: str | None = "grid:code"
    tile_id_prefix: str = ""
    has_scl: bool = False
    fusion_order: Literal["clearest_scene", "most_acquired_burst"] | None = None
    #: Off by default: a collection served by one producer has one answer. On, the producer
    #: decision reads each item's asset LOCATIONS, which requires `band_names_are_asset_keys`.
    harmonisation_varies_by_item: bool = False
    #: Earth Search keys its assets by the names in `bands`, and so does any collection re-keyed
    #: through `asset_keys`. Any check that looks an asset up BY NAME — producer classification,
    #: read-set completeness, locality — is uninformative where this is False, and reports every
    #: copy as incomplete and remote.
    band_names_are_asset_keys: bool = False
    #: The band the source index is read from: the one each sensor's validity is judged on, so the
    #: index and the mask share one definition (``ingest/provenance.py``). Needs ``fusion_order``.
    source_index_band: str | None = None
    #: Planetary Computer serves `blue` as `B02` and `scl` as `SCL`. The query layer renames each
    #: item's assets as it arrives (``stac._rekey_assets``), so nothing after it sees a
    #: difference between catalogues. Empty where the catalogue already uses these names.
    asset_keys: dict[str, str] = field(default_factory=dict)

    @property
    def requires_baseline_correction(self) -> bool:
        """Whether this collection requires baseline correction."""
        return self.baseline_threshold is not None


@dataclass(frozen=True)
class STACProvider:
    """Configuration for a STAC catalog provider.

    Attributes:
        name: Human-readable provider name
        catalog_url: STAC API endpoint URL
        collections: Mapping of collection aliases to configurations
        refuses_oversized_pages: True where an over-large response comes back as a 5xx rather
            than a smaller answer. The query layer then re-asks a DIFFERENT request (shorter
            date window, fewer items) instead of retrying in place, which buys nothing and
            costs the whole backoff. Set only where measured: elsewhere a 502 is transient and
            the retries are wanted.
        throttles_with_forbidden: True where a 403 means "not right now" rather than "never",
            so waiting is the remedy and the query layer applies its 429 backoff ladder. Set
            only for a public, unauthenticated catalogue measured to behave this way: elsewhere
            a 403 is a verdict about who is asking, which patience cannot change.
    """

    name: str
    catalog_url: str
    collections: dict[str, CollectionConfig] = field(default_factory=dict)
    #: STAC search page size (the ``limit`` per page request), used only by providers queried
    #: through ``client.search()`` (Earth Search, Planetary Computer). The OPERA ``cmr-asf`` path
    #: bypasses CMR-STAC search for the native CMR granule API
    #: (``opera_query.make_s1_item_provider``), so it does not apply there; raising it for
    #: CMR-STAC made the
    #: 500s worse — context_docs/decisions/009-native-cmr-granule-query.md.
    max_page_size: int = 250
    refuses_oversized_pages: bool = False
    throttles_with_forbidden: bool = False


# =============================================================================
# Pre-configured Providers
# =============================================================================

#: A Sentinel-2 source: a key of :data:`PROVIDERS` and a collection alias within it.
S2Source = tuple[str, str]

#: The Sentinel-2 source a window reads when no row of :data:`S2_SOURCE_BY_PERIOD` claims it.
DEFAULT_S2_SOURCE: S2Source = ("earth-search", "sentinel-2-c1-l2a")

#: Where each period of Sentinel-2 is read from by default: inclusive ``(first day, last day,
#: source)``, first matching row wins. A run overrides it per calendar year with
#: ``IngestSettings.s2_sources``. Every row is whole calendar years, so every window inside one
#: calendar year reads the same source. A window spanning two years reads one source for both, so
#: cutting a year's processing across year boundaries can still mix sources within it. Applied by
#: ``stac.s2_source_for_window``; the measurements behind each row are in ADR 044 and ADR 045.
S2_SOURCE_BY_PERIOD: tuple[tuple[str, str, S2Source], ...] = (
    # Collection 1 holds nothing before late March 2019 except about half of 2018, and little of 2022.
    ("2015-01-01", "2019-12-31", ("earth-search", "sentinel-2-l2a")),
    ("2022-01-01", "2022-12-31", ("earth-search", "sentinel-2-l2a")),
)

#: Every Sentinel-2 L2A collection read shares everything but what is set per collection.
_s2_l2a = partial(
    CollectionConfig,
    bands=S2_L2A_BANDS,
    resolution=10,
    baseline_threshold=S2_BASELINE_THRESHOLD,
    baseline_offset=S2_BASELINE_OFFSET,
    tile_id_property="grid:code",
    tile_id_prefix="MGRS-",
    has_scl=True,
    fusion_order="clearest_scene",
    band_names_are_asset_keys=True,
    source_index_band="scl",
)

# Served identically by Earth Search and Planetary Computer, which differ only in what they call
# the Sentinel-1 collection.
_LANDSAT_C2_L2 = CollectionConfig(
    collection_id="landsat-c2-l2",
    bands=LANDSAT_C2_BANDS,
    resolution=30,
    tile_id_property="landsat:wrs_path",
    tile_id_prefix="",
)


def _s1_grd(collection_id: str) -> CollectionConfig:
    """Sentinel-1 GRD under the catalogue's own collection name."""
    return CollectionConfig(
        collection_id=collection_id,
        bands=S1_GRD_BANDS,
        resolution=10,
        baseline_threshold=S1_BASELINE_THRESHOLD,
        baseline_offset=S1_BASELINE_OFFSET,
        tile_id_property="sat:relative_orbit",
        tile_id_prefix="",
    )


PROVIDERS: dict[str, STACProvider] = {
    "earth-search": STACProvider(
        name="Earth Search (Element 84)",
        catalog_url="https://earth-search.aws.element84.com/v1",
        collections={
            # Collection 1: ESA's reprocessing of the archive at baseline 05.00 or later,
            # served by one producer (Element 84's COGs) that leaves the BOA offset IN the pixels.
            # So every item is RAW and the offset is always owed. Settled for the collection
            # (`harmonisation_varies_by_item` off) and never read from the bucket, because these
            # COGs live in `e84-earth-search-sentinel-data`, which `asset_locations` lists as
            # harmonised for the legacy collection's objects there. Its `raster:bands` offset of
            # -0.1 is correct here, unlike the legacy collection's. The years it holds only part
            # of read the legacy collection instead (`S2_SOURCE_BY_PERIOD`).
            "sentinel-2-c1-l2a": _s2_l2a(collection_id="sentinel-2-c1-l2a"),
            # The legacy collection, read for the years Collection 1 holds only part of. Earth Search harmonises
            # the BOA offset (subtracts 1000 post-baseline 04.00) in its OWN COGs, but this
            # collection also indexes items pointing at ESA originals, which still carry it —
            # hence `harmonisation_varies_by_item`, which decides per ASSET from where that asset
            # lives. The raster:bands offset=-0.1 and earthsearch:boa_offset_applied metadata are
            # unreliable here (sertit/eoreader#120), so asset location is the signal. ADR 021.
            "sentinel-2-l2a": _s2_l2a(collection_id="sentinel-2-l2a", harmonisation_varies_by_item=True),
            "sentinel-2-l1c": CollectionConfig(
                collection_id="sentinel-2-l1c",
                bands=S2_L1C_BANDS,
                resolution=10,
                tile_id_property="grid:code",
                tile_id_prefix="MGRS-",
            ),
            "sentinel-1-grd": _s1_grd("sentinel-1-grd"),
            "landsat-c2-l2": _LANDSAT_C2_L2,
        },
        # BELOW the class default: this catalogue refuses a response over ~6 MB (AWS Lambda's
        # synchronous response limit) and 250 `sentinel-2-l2a` items exceeds it. Per provider,
        # since nothing implicates the other catalogues. The cap tracks RESPONSE BYTES, and item
        # size is driven by footprint shape — items tracing a twelve-detector sawtooth run to
        # 98 KB against 0.2 KB for a rectangle, confined to roughly Nov 2018 - Mar 2019. So a
        # given hundred may or may not clear 6 MB depending on which hundred the cursor and date
        # window select, which is why one page deep in a walk is refused while the rest serve;
        # `ingest/stac.py` re-cuts the date window to regroup them.
        #
        # Headroom at 100 is only ~4% — largest page SERVED was 5.73 MB against a 4.6 MB average,
        # so do not reason from the average. Lowering further is deliberately NOT the answer: it
        # taxes every query in every year for six months of a ten-year archive, and
        # `ingest/stac.py` already re-asks a refused page at half the size. Measurements:
        # context_docs/ingest/campaign-ingest-measurements.md §7c.
        max_page_size=100,
        refuses_oversized_pages=True,
        # Public and unauthenticated — we send no credential — so a 403 here cannot be about who
        # is asking; it is the aggregate request rate, i.e. a 429, and is waited out as one. Per
        # provider, because a 403 from a catalogue that DOES authorize is permanent and must keep
        # failing the leg on the first refusal.
        throttles_with_forbidden=True,
    ),
    "cmr-asf": STACProvider(
        name="NASA CMR-STAC (ASF)",
        catalog_url="https://cmr.earthdata.nasa.gov/stac/ASF",
        collections={
            "opera-rtc-s1": CollectionConfig(
                collection_id="OPERA_L2_RTC-S1_V1_1",
                bands=S1_OPERA_BANDS,
                resolution=30,
                tile_id_property=None,
                tile_id_prefix="",
                # ADR 033: where bursts of one solar day overlap, the most-acquired one wins.
                fusion_order="most_acquired_burst",
                source_index_band="0_VV",
            ),
        },
    ),
    "planetary-computer": STACProvider(
        name="Microsoft Planetary Computer",
        catalog_url="https://planetarycomputer.microsoft.com/api/stac/v1",
        collections={
            # Planetary Computer serves ESA's values with the offset left in, for every item, so
            # the answer is the collection's: `harmonisation_varies_by_item` stays off and the
            # offset is removed by baseline, item by item. 2017 and 2018 are Esri's 2021
            # processing at baseline 02.12 and owe nothing. Its native asset keys are renamed as
            # each item arrives, after which it is configured exactly as Earth Search's are.
            "sentinel-2-l2a": _s2_l2a(
                collection_id="sentinel-2-l2a",
                tile_id_property="s2:mgrs_tile",
                tile_id_prefix="",
                asset_keys={**{band: native for native, band in S2_BAND_MAPPING.items()}, "scl": "SCL"},
            ),
            "sentinel-1-grd": _s1_grd("sentinel-1-rtc"),
            "landsat-c2-l2": _LANDSAT_C2_L2,
        },
    ),
}

#: Every source a Sentinel-2 window may read: each collection with the Sentinel-2 L2A bands and SCL,
#: derived so a new one is included by configuring it. The run's ``s2_sources`` and a
#: requested source are both held to it (``IngestSettings``, ``stac.s2_source_for_window``).
S2_L2A_SOURCES: frozenset[S2Source] = frozenset(
    (provider, alias)
    for provider, catalogue in PROVIDERS.items()
    for alias, config in catalogue.collections.items()
    if config.bands == S2_L2A_BANDS and config.has_scl
)

"""GeoZarr convention attribute builders for embedding stores.

Implements the proj:, spatial:, and geoemb: Zarr conventions as purely additive
metadata on the root (or zone) group, repeats ``spatial:dimensions`` on each spatial
array, and adds CF axis attrs to the Y/X coordinate arrays. No store layout changes.

The geoembeddings (``geoemb:``) convention supersedes the earlier ``tessera:`` one
(still stripped from pre-existing stores by ``assembly``): it records encoder-model
provenance, source datasets, and a structured quantization/dequantization description,
following the convention repo's own ``tessera_example.json``.

References:
    - proj:    https://github.com/zarr-conventions/proj
    - spatial: https://github.com/zarr-conventions/spatial
    - geoemb:  https://github.com/geo-embeddings/embeddings-zarr-convention
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from pyproj import CRS

from tessera_embeddings.config.inference import ModelVersion, encoder_url, model_family, model_version_for_encoder
from tessera_embeddings.config.store_geometry import level0

if TYPE_CHECKING:
    import zarr

logger = logging.getLogger(__name__)


def _software_version() -> str:
    """Version of this package that built the store (``geoemb:build_version``)."""
    try:
        return _dist_version("tessera_embeddings")
    except PackageNotFoundError:
        return "unknown"


def _is_metre_crs(epsg_code: str | None) -> bool:
    """Whether an EPSG code's horizontal axes are metres.

    ``geoemb:gsd`` is defined in metres, so coordinate spacing may only be used as the GSD
    for a metre-based (projected) CRS: a geographic CRS (EPSG:4326, degrees) or a
    US-survey-foot one must not have its spacing mislabelled as metres.
    """
    if not epsg_code:
        return False
    try:
        crs = CRS.from_user_input(epsg_code)
    except Exception:
        return False
    units = [getattr(a, "unit_name", "").lower() for a in crs.axis_info]
    return bool(units) and all(u in ("metre", "meter") for u in units)


# Convention registration metadata (UUID + schema URLs)
#
# **Each entry is the registration object its own schema REQUIRES, field for field.** The `v0.1`
# schemas pin every field with `const` and set `additionalProperties: false`, so a registration that
# differs anywhere does not validate against the schema it advertises. Pinning `refs/tags/v1` — a
# tag neither convention has cut — additionally 404'd all four URLs, and a registration nobody can
# follow is worse than none because it reads as a version claim.
#
# **The three conventions genuinely disagree about `name`, and that is not a typo here.** The proj
# and spatial schemas require the BARE name (`"proj"`, `"spatial"`); the geoembeddings schema
# requires the key prefix WITH its colon (`"geoemb:"`). Each was read from the schema it pins.
# Anything matching these by name must therefore not assume a uniform shape — match on `uuid`,
# which is the field all three describe as permanently identifying the convention.
#
# `proj:` also moved organisation twice: `zarr-experimental/geo-proj` and `zarr-conventions/geo-proj`
# both still redirect, but the repository its own schema names is `zarr-conventions/proj`.
# Re-pin to a later tag only in a change that re-reads these schemas, since the URLs are `const`.
_PROJ_CONVENTION = {
    "schema_url": "https://raw.githubusercontent.com/zarr-conventions/proj/refs/tags/v0.1/schema.json",
    "spec_url": "https://github.com/zarr-conventions/proj/blob/v0.1/README.md",
    "uuid": "f17cb550-5864-4468-aeb7-f3180cfb622f",
    "name": "proj",
    "description": "Coordinate reference system information for geospatial data",
}

_SPATIAL_CONVENTION = {
    "schema_url": "https://raw.githubusercontent.com/zarr-conventions/spatial/refs/tags/v0.1/schema.json",
    "spec_url": "https://github.com/zarr-conventions/spatial/blob/v0.1/README.md",
    "uuid": "689b58e2-cf7b-45e0-9fff-9cfc0883d6b4",
    "name": "spatial",
    "description": "Spatial coordinate information",
}

# Registered by uuid alone, as the geoemb README's own examples do. Its schema pins the URLs to
# `refs/tags/v1`, a tag upstream has not cut, so those 404 — and the conventions spec defines
# `schema_url`/`spec_url` as URLs that resolve. A commit-SHA URL resolves but fails the schema's
# `const`. Add the `v1` URLs once the tag exists.
_GEOEMB_CONVENTION = {
    "uuid": "61c12cc5-0e28-4056-999a-480cf3fb7e4c",
    "name": "geoemb:",
    "description": "Geoembeddings convention for geospatial embedding arrays with model provenance",
}

# A zone group, or a single-area store's root, is one multiscales pyramid in one coordinate system, its levels child
# groups: `0` holds the 10 m arrays, and coarser levels go beside it once built (ADR 031 §1). Every field is the
# schema's `const`, as for proj and spatial.
_MULTISCALES_CONVENTION = {
    "schema_url": "https://raw.githubusercontent.com/zarr-conventions/multiscales/refs/tags/v0.1/schema.json",
    "spec_url": "https://github.com/zarr-conventions/multiscales/blob/v0.1/README.md",
    "uuid": "d35379db-88df-4056-af3a-620245f8e347",
    "name": "multiscales",
    "description": "Multiscale layout of zarr datasets",
}

# --- geoemb: field defaults (this pipeline's fixed provenance) --------------
#: The source datasets, as resolvable dataset references: both Earth Search Sentinel-2 L2A
#: collections — Collection 1 by default, the legacy one for the years Collection 1 holds only
#: part of (ADR 044) — and the OPERA RTC-S1 collection's DOI.
DEFAULT_SOURCE_DATA: tuple[str, ...] = (
    "https://earth-search.aws.element84.com/v1/collections/sentinel-2-c1-l2a",
    "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a",
    "https://doi.org/10.5067/SNWG/OPERA_L2_RTC-S1_V1",
)
#: Storage dtype of the quantized embeddings.
QUANTIZED_DTYPE = "int8"


def expected_model_url(model_url: str | None = None, *, model_version: ModelVersion | None) -> str:
    """The ``geoemb:model`` URL a store of *model_version* carries: *model_url* if given, else its record's.

    A seeded store records this once at its root; the fill re-derives it to check the running
    code embeds with the SAME encoder the store was seeded for. Passing *model_url* mirrors the
    seed-time override so a store seeded with a custom URL round-trips. With neither, the call is
    refused: a default here once compared a v2 fill against v1.1's URL.
    """
    if model_version is not None:
        model_family(model_version)  # a checkpoint name passed under the old meaning fails here, loudly
    if model_url:
        return model_url
    if model_version is None:
        raise ValueError("expected_model_url needs a model_version or an explicit model_url")
    return encoder_url(model_version)


def assert_encoder_matches(published: str | None, *, model_version: ModelVersion, where: str) -> None:
    """Refuse a write whose encoder disagrees with the store's published one.

    **One implementation because there are several readers.** The assembly append gate and the
    pre-flight that runs before any compute is provisioned both have to answer the same question,
    and two copies of "is this the same encoder" is how they end up disagreeing about one store —
    worse than either answer alone, because a run is then refused or admitted depending on which
    door it arrived through.

    ``published is None`` is read as v1.1, NOT waved through: ``geoemb:model`` postdates v1.1 and
    predates v2, so a store lacking it necessarily holds v1.1 embeddings. Treating absence as "no
    claim" is what let a v2 run append to a legacy store and restamp the whole thing.
    """
    if model_version_for_encoder(published) != model_version:
        actual = published or encoder_url(model_version_for_encoder(None))
        raise ValueError(
            f"Refusing to append to {where}: it was published by encoder {actual!r} and this run "
            f"uses {encoder_url(model_version)!r}. Appending would mix two model families in one store and restamp "
            "the whole thing with this run's encoder. Assemble into a store of the matching "
            "family, or a fresh path. (A store carrying no geoemb:model at all is read as v1.1 — "
            "the attr predates v2, so its absence dates the store rather than leaving it open.)"
        )


#: Store-root attr: the PyTorch and CUDA that computed the store's embeddings, ``{"torch", "cuda"}``.
#: CUDA is ``None`` on a CPU run. The root already names the model and checkpoint (``geoemb:model``,
#: ``checkpoint_id``), so this holds only what nothing else records. Not recorded, deliberately: the
#: GPU model, cuDNN and the driver, which ADR 025 measured within tolerance across the cards we run.
STACK_ATTR = "inference_stack"


def checkpoint_stem(checkpoint: str) -> str:
    """A checkpoint path or file name reduced to its stem, the form ``checkpoint_id`` compares in."""
    return checkpoint.rsplit("/", 1)[-1].removesuffix(".pt")


def library_stack(stack: Mapping[str, str | None]) -> dict[str, str | None]:
    """The part of a run's stack a store root records under :data:`STACK_ATTR`."""
    return {k: stack.get(k) for k in ("torch", "cuda")}


def assert_model_matches(
    root_attrs: Mapping[str, object], model_version: str, checkpoint_id: str, *, where: str
) -> None:
    """Refuse a write whose model or checkpoint disagrees with the store root's.

    A root without ``geoemb:model`` reads as v1.1 (:func:`assert_encoder_matches`); checkpoints
    compare as stems, because a global root records the file name and a single-area root its stem.
    """
    assert_encoder_matches(
        cast("str | None", root_attrs.get("geoemb:model")),
        model_version=cast("ModelVersion", model_version),
        where=where,
    )
    stored = root_attrs.get("checkpoint_id")
    if stored is not None and checkpoint_stem(str(stored)) != checkpoint_stem(checkpoint_id):
        raise ValueError(
            f"Refusing to write into {where}: it holds checkpoint {stored!r} and this run uses "
            f"{checkpoint_id!r}. The encoder matches but the checkpoint (norm source) differs, so the "
            "embeddings would be mixed. Write a fresh store."
        )


def assert_stack_matches(root_attrs: Mapping[str, object], stack: Mapping[str, str | None], *, where: str) -> None:
    """Refuse a write whose run stack disagrees with the store root's: the one check every write makes.

    ADR 025: another model, checkpoint, PyTorch or CUDA shifts the embeddings, and nothing downstream
    would notice the mix. A root without :data:`STACK_ATTR` takes the stack of its first write.
    Changing a store's stack is a deliberate restamp after measuring equivalence (ADR 025), never a flag.
    """
    assert_model_matches(root_attrs, str(stack["model_version"]), str(stack["checkpoint_id"]), where=where)
    # Present means compared, whatever its type: a malformed stamp is refused, never read as absent.
    if STACK_ATTR in root_attrs and (stored := root_attrs[STACK_ATTR]) != library_stack(stack):
        cuda = stack.get("cuda")
        raise ValueError(
            f"Refusing to write into {where}: it was computed on {stored!r}, and this run on PyTorch "
            f"{stack.get('torch')} with {f'CUDA {cuda}' if cuda else 'CPU'}. One store never mixes two "
            "stacks (ADR 025). Run on the store's stack: the global flows pick its worker image through "
            "ami_ssm_name_by_model, and a local run needs that PyTorch installed (docs/environment-setup.md). "
            "Moving a store to another stack is a restamp after an equivalence check (ADR 025)."
        )


def tile_id_to_epsg(tile_id: str) -> str | None:
    """Derive EPSG code from a Sentinel-2 MGRS tile ID.

    The first two characters encode the UTM zone number (01-60). The third is the latitude
    band letter: bands N-X are northern hemisphere (EPSG:326xx), bands C-M southern
    (EPSG:327xx).

    Args:
        tile_id: MGRS tile ID, e.g. ``"37PBM"``, ``"33UWP"``, ``"56HKH"``.

    Returns:
        An EPSG authority code (e.g. ``"EPSG:32637"``), or ``None`` if *tile_id* does not
        look like a valid MGRS tile ID.
    """
    if not tile_id or len(tile_id) < 3:
        return None
    try:
        zone = int(tile_id[:2])
    except ValueError:
        return None
    band = tile_id[2].upper()
    if not band.isalpha() or band in ("A", "B", "Y", "Z", "I", "O"):
        return None
    if not 1 <= zone <= 60:
        return None
    hemisphere_base = 32600 if band >= "N" else 32700
    return f"EPSG:{hemisphere_base + zone}"


def _crs_fields_from_epsg(epsg_code: str) -> dict[str, str | dict]:
    """Derive ``proj:code``, ``proj:wkt2`` and ``proj:projjson`` from an EPSG code via pyproj.

    Returns:
        Dict of ``proj:*`` keys to their values. Empty if derivation fails.
    """
    result: dict[str, str | dict] = {}
    try:
        crs = CRS.from_user_input(epsg_code)

        result["proj:code"] = epsg_code

        wkt2 = crs.to_wkt("WKT2_2019")
        if wkt2:
            result["proj:wkt2"] = wkt2

        projjson = crs.to_json_dict()
        if projjson:
            result["proj:projjson"] = projjson
    except Exception:
        logger.debug("Failed to derive CRS fields from %s", epsg_code, exc_info=True)
    return result


#: CF attributes for the projected Y and X coordinate arrays, in that order (CF Appendix A
#: standard names), so CF-reading tools identify the axes and their units without knowing the
#: ``spatial:`` convention. Keyed by axis, not name: the names are the store's own.
_CF_COORD_ATTRS: tuple[dict[str, str], dict[str, str]] = (
    {"standard_name": "projection_y_coordinate", "units": "m", "axis": "Y"},
    {"standard_name": "projection_x_coordinate", "units": "m", "axis": "X"},
)


def stamp_array_conventions(node: zarr.Group) -> None:
    """Label *node*'s arrays for readers that open one array at a time, from the group's own attrs.

    The arrays are those in *node*'s level group ``0`` when it has one (ADR 031 §1), while the
    attrs stay on *node*. Call after the group attrs are written. Both labels derive from what the group declares, so
    they cannot disagree with it however its CRS was found (a mosaic attr or the MGRS tile).

    * Every array spanning both of the group's ``spatial:dimensions`` registers ``spatial`` and
      repeats them: the spec requires ``spatial:dimensions`` on every array, while the transform,
      bbox and CRS stay on the group, which the spec lets child arrays inherit. So a variable
      opened alone (an xarray ``DataArray``) knows its spatial dims but not its georeferencing.
      Any other registration on the array is kept; ours is matched by uuid.
    * The Y and X coordinate arrays get CF ``standard_name``/``units``/``axis``, which claim the values
      are projected metres. So both halves must be declared: real coordinates (the group has
      ``spatial:dimensions``, which bare pixel indices never get) in a metre-based ``proj:code``
      (the ``geoemb:gsd`` rule). Anything else is left unlabelled rather than mislabelled.

    Writes only arrays whose attrs differ, so re-stamping an unchanged store is a no-op.
    """
    dims = cast("list[str]", node.attrs.get("spatial:dimensions") or [])
    epsg = cast("str | None", node.attrs.get("proj:code"))
    wanted: dict[str, dict[str, Any]] = (
        dict(zip(dims, _CF_COORD_ATTRS, strict=True)) if dims and _is_metre_crs(epsg) else {}
    )
    arrays = level0(node)
    for name, arr in arrays.arrays() if dims else ():
        if set(dims) <= set(getattr(arr.metadata, "dimension_names", None) or ()):
            registered = cast("list[dict[str, Any]]", arr.attrs.get("zarr_conventions") or [])
            others = [c for c in registered if c.get("uuid") != _SPATIAL_CONVENTION["uuid"]]
            wanted[name] = {"zarr_conventions": [*others, _SPATIAL_CONVENTION], "spatial:dimensions": dims}
    for name, attrs in wanted.items():
        if any(arrays[name].attrs.get(k) != v for k, v in attrs.items()):
            arrays[name].attrs.update(attrs)


def _compute_affine_transform(y_coords: np.ndarray, x_coords: np.ndarray) -> list[float]:
    """Compute a 6-element affine transform from PIXEL-CENTRE coordinate arrays.

    For axis-aligned grids the transform is::

        [scale_x, 0, origin_x, 0, scale_y, origin_y]

    **The origin is the OUTER CORNER of the first pixel, not its centre.** The ``spatial:``
    convention defines the transform over array indices where ``(0, 0)`` is the top-left
    corner of the top-left pixel and the first pixel's centre is at ``(0.5, 0.5)``, so ``c``
    is the western-most coordinate of the X axis and ``f`` the northern-most of the Y axis —
    the same rule as a GDAL geotransform or a rasterio ``Affine``. Our coordinate arrays are
    pixel CENTRES on both paths that reach here (``zone_grid`` builds them as
    ``edge + (i + 0.5) * pitch``, and ``odc`` writes centres into every mosaic), so half a
    pixel is stepped back off each axis to reach the corner the convention asks for.

    Emitting the centre instead is not a harmless convention difference: it displaces every
    pixel half a cell diagonally for any consumer that reads the transform, and it
    contradicts :func:`_compute_bbox`, which is already edge-based. The two must agree —
    ``c`` is ``bbox[0]`` and ``f`` is ``bbox[3]`` for a north-up grid — and a test pins that.

    The scale is the **median** spacing between consecutive coordinates, not
    ``coords[1] - coords[0]``: in non-UTM projections the float representation of
    geographic coordinates introduces small rounding differences along the axis.

    Spacing more than 1 % off the median logs a warning — a non-regular grid, where an
    affine transform is only an approximation.
    """
    dx = np.diff(x_coords)
    dy = np.diff(y_coords)

    res_x = float(np.median(dx))
    res_y = float(np.median(dy))

    # Warn if spacing is significantly non-uniform
    if dx.size > 1:
        dx_dev = float(np.max(np.abs(dx - res_x)))
        if dx_dev > abs(res_x) * 0.01:
            logger.warning(
                "X coordinate spacing is non-uniform (max deviation %.4f vs median %.4f). "
                "Affine transform may be approximate.",
                dx_dev,
                res_x,
            )
    if dy.size > 1:
        dy_dev = float(np.max(np.abs(dy - res_y)))
        if dy_dev > abs(res_y) * 0.01:
            logger.warning(
                "Y coordinate spacing is non-uniform (max deviation %.4f vs median %.4f). "
                "Affine transform may be approximate.",
                dy_dev,
                res_y,
            )

    # Half a pixel back from the first CENTRE, along each axis's own sign: for a north-up
    # grid res_y is negative, so this moves the Y origin UP to the northern edge and the X
    # origin LEFT to the western edge. Signed rather than `abs()`, so a south-up or
    # west-negative grid lands on its own leading edge instead of a pixel inside the grid.
    origin_x = float(x_coords[0]) - res_x / 2
    origin_y = float(y_coords[0]) - res_y / 2
    return [res_x, 0.0, origin_x, 0.0, res_y, origin_y]


def _compute_bbox(y_coords: np.ndarray, x_coords: np.ndarray) -> list[float]:
    """Compute a bounding box [xmin, ymin, xmax, ymax] for pixel-registered data.

    Per the ``spatial:`` convention's pixel registration, the bbox extends half a pixel
    beyond the outermost coordinate centres on all sides.
    """
    dx = np.diff(x_coords)
    dy = np.diff(y_coords)
    res_x = float(np.median(dx))
    res_y = float(np.median(dy))

    # Pixel registration: bbox is the outer edge of the outermost pixels.
    # The coordinates mark pixel centres, so extend by half a pixel.
    half_x = abs(res_x) / 2
    half_y = abs(res_y) / 2

    x_min = float(min(x_coords[0], x_coords[-1])) - half_x
    x_max = float(max(x_coords[0], x_coords[-1])) + half_x
    y_min = float(min(y_coords[0], y_coords[-1])) - half_y
    y_max = float(max(y_coords[0], y_coords[-1])) + half_y

    return [x_min, y_min, x_max, y_max]


def _geoemb_fields(
    *,
    embedding_dim: int,
    checkpoint_id: str | None,
    model_url: str | None,
    data_type: str,
    gsd: float | None,
    source_data: tuple[str, ...],
    model_version: ModelVersion | None,
) -> dict:
    """The ``geoemb:*`` (+ ``checkpoint_id``) attrs, shared by the single-ROI and multi-group builders.

    *gsd* arrives already resolved to a trustworthy metre value or ``None``. See
    :func:`build_convention_attrs` for the meaning of each ``geoemb:`` field.
    """
    attrs: dict = {
        "geoemb:type": "pixel",  # per-pixel embeddings (not chip)
        "geoemb:dimensions": embedding_dim,
        # The PUBLIC encoder reference, resolved from the model and never from the checkpoint's
        # filename stem, which is kept separately as `checkpoint_id` below, so a custom checkpoint
        # cannot advertise a synthetic public URL.
        "geoemb:model": expected_model_url(model_url, model_version=model_version),
        "geoemb:source_data": list(source_data),
        "geoemb:data_type": data_type,
        # build_version is the SOFTWARE build (this package) per the convention.
        "geoemb:build_version": _software_version(),
        "geoemb:quantization": {
            "method": "per_pixel_scale",  # absmax-per-pixel: value = quantized * scale
            "original_dtype": "float32",
            "quantized_dtype": data_type,
            # Per-pixel float32 dequantization factors live in the `scales` array;
            # absent/ocean pixels carry NaN there (assembly fills float vars NaN).
            "scale": {"type": "array", "array_name": "scales", "nodata": "NaN"},
        },
    }
    if checkpoint_id:
        attrs["checkpoint_id"] = checkpoint_id
    if gsd is not None:
        attrs["geoemb:gsd"] = gsd
    # The prefixes a reader may truncate to, so a reader wanting 16 dimensions knows it may read
    # only the first band shard (ADR 031 §5).
    if model_version is not None and (prefixes := model_family(model_version).prefixes):
        attrs["embedding_prefixes"] = list(prefixes)
    return attrs


def build_geoemb_root_attrs(
    *,
    embedding_dim: int,
    gsd: float | None = None,
    checkpoint_id: str | None = None,
    model_version: ModelVersion | None = None,
    model_url: str | None = None,
    data_type: str = QUANTIZED_DTYPE,
    source_data: tuple[str, ...] = DEFAULT_SOURCE_DATA,
) -> dict:
    """``geoemb:`` attrs for the ROOT of a multi-group (per-zone) store.

    The encoder/quantization provenance is stated ONCE at the root, being identical across
    zones, while ``proj:``/``spatial:`` live on each per-zone
    group whose CRS and grid differ — build those with :func:`build_convention_attrs` and
    ``include_geoemb=False``. *gsd* is explicit here because the root has no single
    coordinate grid to derive it from.
    """
    attrs = _geoemb_fields(
        embedding_dim=embedding_dim,
        checkpoint_id=checkpoint_id,
        model_version=model_version,
        model_url=model_url,
        data_type=data_type,
        gsd=gsd,
        source_data=source_data,
    )
    attrs["zarr_conventions"] = [_GEOEMB_CONVENTION]
    return attrs


def build_convention_attrs(
    *,
    tile_id: str | None = None,
    epsg_code: str | None = None,
    total_y: int,
    total_x: int,
    embedding_dim: int,
    spatial_dims: tuple[str, str],
    y_coords: np.ndarray | None = None,
    x_coords: np.ndarray | None = None,
    checkpoint_id: str | None = None,
    model_version: ModelVersion | None = None,
    model_url: str | None = None,
    data_type: str = QUANTIZED_DTYPE,
    gsd: float | None = None,
    source_data: tuple[str, ...] = DEFAULT_SOURCE_DATA,
    include_geoemb: bool = True,
    level: str | None = None,
) -> dict:
    """Build GeoZarr convention attributes for the root group.

    Returns a flat dict for the Zarr root group: the ``zarr_conventions`` registration plus
    ``proj:*``, ``spatial:*`` and ``geoemb:*`` metadata. *epsg_code* takes precedence over
    *tile_id*, so a caller that reprojects records the actual output CRS rather than the
    MGRS tile's original UTM zone; if neither resolves to a valid EPSG code the ``proj:``
    convention is omitted. *spatial_dims* names the store's Y and X dimensions, as the store
    has them: its model's on creation, its own on an append.

    The ``geoemb:`` fields record encoder-model provenance and quantization:

    * ``geoemb:model`` — the PUBLIC encoder reference URL: *model_url* when the caller
      supplies the exact public URI, else *model_version*'s (e.g. ``"v2-large"``); one of the
      two is required. Never built from the checkpoint's filename stem, which is recorded as
      a plain ``checkpoint_id`` provenance attr instead.
    * ``geoemb:build_version`` — the software/package version.
    * ``geoemb:data_type`` — the quantized storage dtype (*data_type*).
    * ``geoemb:gsd`` — metres, and emitted only when trustworthy: from a metre-based CRS's
      coordinate spacing, or an explicit *gsd* the caller vouches for. OMITTED for a
      non-metre CRS (degrees, feet) or absent coords rather than given a false value.
    * ``geoemb:source_data`` — the source-dataset URLs.

    ``geoemb:spatial_layout`` is not written here: it describes how a store divides into groups,
    which this per-group builder cannot see. The global-store seed writes ``"utm_zones"`` on the
    root of a store in that layout (ADR 037); a hemisphere-layout store and a single ROI match
    neither value the schema allows, so they omit it.

    *include_geoemb* False emits only ``proj:``/``spatial:``: the multi-group campaign store
    carries geoemb: once at the root (:func:`build_geoemb_root_attrs`) and uses this builder
    only for each zone's CRS/grid.

    *level* names the child group holding the arrays, when they sit in one: the group is then
    declared a ``multiscales`` pyramid whose only level is that group, at the group's own scale.
    Nothing builds a coarser level yet; each one, once built, adds an entry naming the level it
    was derived from (ADR 031 §1).
    """
    conventions: list[dict] = []
    attrs: dict = {}

    # --- proj: convention ---
    proj_fields: dict[str, str | dict] = {}
    effective_epsg = epsg_code
    if not effective_epsg and tile_id:
        effective_epsg = tile_id_to_epsg(tile_id)
    if effective_epsg:
        proj_fields = _crs_fields_from_epsg(effective_epsg)

    if proj_fields:
        conventions.append(_PROJ_CONVENTION)
        attrs.update(proj_fields)

    # --- spatial: convention ---
    if y_coords is not None and x_coords is not None and len(y_coords) > 1 and len(x_coords) > 1:
        conventions.append(_SPATIAL_CONVENTION)
        attrs["spatial:dimensions"] = list(spatial_dims)
        attrs["spatial:transform_type"] = "affine"
        attrs["spatial:transform"] = _compute_affine_transform(y_coords, x_coords)
        attrs["spatial:shape"] = [total_y, total_x]
        attrs["spatial:bbox"] = _compute_bbox(y_coords, x_coords)
        attrs["spatial:registration"] = "pixel"

    # --- geoemb: convention ---
    if include_geoemb:
        conventions.append(_GEOEMB_CONVENTION)
        # geoemb:gsd is OPTIONAL and in metres, so derive it only from a metre-based CRS's
        # spacing; otherwise fall back to the caller's explicit value (possibly None).
        if x_coords is not None and len(x_coords) > 1 and _is_metre_crs(effective_epsg):
            gsd_val: float | None = abs(float(np.median(np.diff(x_coords))))
        else:
            gsd_val = gsd
        attrs.update(
            _geoemb_fields(
                embedding_dim=embedding_dim,
                checkpoint_id=checkpoint_id,
                model_version=model_version,
                model_url=model_url,
                data_type=data_type,
                gsd=gsd_val,
                source_data=source_data,
            )
        )

    if level is not None:
        conventions.append(_MULTISCALES_CONVENTION)
        attrs["multiscales"] = {
            "layout": [{"asset": level, "transform": {"scale": [1.0, 1.0], "translation": [0.0, 0.0]}}]
        }

    if conventions:
        attrs["zarr_conventions"] = conventions

    return attrs


# --- STAC: a catalogue entry describing a store, kept beside it ----------------
#: The STAC extensions the collection uses: embeddings for what the store holds, storage for where.
STAC_EXTENSIONS = (
    "https://stac-extensions.github.io/embeddings/v1.0.0/schema.json",
    "https://stac-extensions.github.io/storage/v2.0.0/schema.json",
)
#: The product's extent: land between 59.45°S and 83.65°N, the land mask's own (ADR 017).
GLOBAL_BBOX = (-180.0, -59.45, 180.0, 83.65)
#: The geoemb convention's definition of a per-pixel scale array, which STAC has no field for.
_ARRAY_SCALE_SPEC = "https://github.com/geo-embeddings/embeddings-zarr-convention#array-scale"


def build_stac_collection(
    root_attrs: Mapping[str, Any],
    *,
    years: list[int],
    href: str,
    region: str,
    collection_id: str,
) -> dict:
    """A STAC Collection describing an embedding store, mapped from its root ``geoemb:`` attributes.

    The collection is written beside the store, never into it, and carries nothing that changes
    when shards are written: no snapshot id, no ``updated`` time. *years* are the years at least one
    zone has completed (none leaves the interval open), so it changes only when a year first completes or the store's
    ``geoemb:source_data`` changes. The title names the encoder, the last part of ``geoemb:model``.
    See ``context_docs/storage/conforming-to-the-zarr-conventions.md`` §7.
    """
    quantization = root_attrs["geoemb:quantization"]
    bucket = href.removeprefix("s3://").partition("/")[0]
    return {
        "type": "Collection",
        "stac_version": "1.1.0",
        "stac_extensions": list(STAC_EXTENSIONS),
        "id": collection_id,
        "title": f"{root_attrs['geoemb:model'].rstrip('/').rpartition('/')[2]} global embeddings",
        "description": (
            f"Annual {root_attrs['geoemb:dimensions']}-dimensional per-pixel embeddings of land, at "
            f"{root_attrs['geoemb:gsd']:g} m, from Sentinel-1 and Sentinel-2, in one Icechunk "
            "repository with a group per UTM zone. Each group's `years_complete` attribute lists the "
            f"years it holds. Values are {quantization['quantized_dtype']}; multiply each pixel's vector "
            f"by its value in the `{quantization['scale']['array_name']}` array to recover "
            f"{quantization['original_dtype']}."
        ),
        "license": "CC0-1.0",
        "extent": {
            "spatial": {"bbox": [list(GLOBAL_BBOX)]},
            # Open at both ends until a year completes: a newly seeded store holds no year yet.
            "temporal": {
                "interval": [[f"{min(years)}-01-01T00:00:00Z", f"{max(years) + 1}-01-01T00:00:00Z"]]
                if years
                else [[None, None]]
            },
        },
        "emb:type": root_attrs["geoemb:type"],
        "emb:dimensions": [root_attrs["geoemb:dimensions"]],
        "emb:temporal_period": "P1Y",
        "emb:quantization_method": quantization["method"],
        "emb:original_data_type": quantization["original_dtype"],
        "data_type": root_attrs["geoemb:data_type"],
        "gsd": root_attrs["geoemb:gsd"],
        "storage:schemes": {
            "s3": {
                "type": "aws-s3",
                "platform": "https://{bucket}.s3.{region}.amazonaws.com",
                "bucket": bucket,
                "region": region,
                "anonymous": True,
            }
        },
        "assets": {
            "embeddings": {
                "href": href,
                "type": "application/vnd.zarr+icechunk",
                "title": "Icechunk repository, branch main",
                "roles": ["data", "embeddings"],
                "storage:refs": ["s3"],
            }
        },
        "links": [
            {"rel": "emb:encoder_model", "href": root_attrs["geoemb:model"]},
            {"rel": "emb:quantization", "href": _ARRAY_SCALE_SPEC},
            *({"rel": "derived_from", "href": url} for url in root_attrs["geoemb:source_data"]),
        ],
    }

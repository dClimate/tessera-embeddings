"""Embedding output writers.

Staged writes (one Zarr per chunk) use raw uncompressed bytes for zero CPU overhead on GPU
actors, in inner-chunk-sized pieces (``INNER_PX`` = 256 px, full band), so a staged tile is
exactly the inner-chunk grid of the output region it becomes. The final Icechunk store's geometry
(chunks, shards, codecs) comes from a :class:`StoreLayout` preset — ``SINGLE`` for single-ROI
stores, ``GLOBAL`` for the global campaign's zone groups, or their v2 counterparts, which hold the
embeddings band-first in a level group ``0`` (ADR 031). Staged tiles are written in the order
their store holds them, and every reader takes a tile's order from its axis names.

Assembly is raw-zarr, not Dask: the coordinator forks an icechunk session, worker processes write
staged-tile pixels straight into the output arrays by plain zarr assignment, and the coordinator
merges the forks and commits once (the cooperative fork/merge model shared with
:mod:`tessera_embeddings.storage.shard_writer`). No task graph is built over the store, so cost
scales with the *live* pixels, not the grid.

One inference tile is one 2048-px output shard on both paths (ADR-008 D3), so nothing rechunks.
Two write strategies:

* **Single-ROI** (``assemble``): workers partition the mosaic into *northing bands aligned to the
  output write granularity*, so no two forks touch the same output object and each tile is read
  by exactly one band. A mosaic whose extent is not a whole number of shards has ragged edge
  tiles; their partial chunks are read-modify-written sequentially inside one fork (icechunk
  sessions are read-your-writes).
* **Global** (``assemble_global``): the zone grid is seeded to whole shards, so there are no
  ragged edges and no banding — whole tiles round-robin across workers via
  :func:`~tessera_embeddings.storage.shard_writer.write_year_shards`, and every shard object is
  emitted once, lean, with ocean inner chunks elided.

Both paths emit one machine-readable ``ASSEMBLY_SUMMARY`` log record per assembly — per-worker
read/write phase timings with a CPU/wall split, worker counts, byte and object counts — so a slow
assembly can be attributed to staged reads, compression or the object store without re-running
it. See :func:`_assembly_summary_line` for the fields and their exact claims.
"""

from __future__ import annotations

import bisect
import contextlib
import dataclasses
import datetime
import itertools
import json
import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

import fsspec
import fsspec.utils
import icechunk
import numpy as np
import xarray as xr
import zarr

from tessera_embeddings.config.environment import code_identity
from tessera_embeddings.config.fault_injection import ArmedFault
from tessera_embeddings.config.inference import (
    EMBEDDING_DIM,
    OPTICAL_MIN_OBS,
    RADAR_THIN_MAX_OBS,
    ModelVersion,
    TimeWindow,
    model_family,
)
from tessera_embeddings.config.store_geometry import (
    axis_roles,
    band_axis,
    dims_of,
    level0,
    level_of,
    reorder,
    spatial_dims_of,
    window,
)
from tessera_embeddings.config.store_layout import (
    CARRIED_VARS,
    INNER_PX,
    MONTH_COORD,
    MONTH_COVERED_VARS,
    MONTHS_IN_YEAR,
    OBS_COUNT_VARS,
    REQUIRED_VARS,
    StoreLayout,
    layout_for,
)
from tessera_embeddings.inference.chunk_spec import (
    ChunkSpec,
    chunk_label,
    filter_chunks_by_roi_mask,
    parse_chunk_label,
    read_pixel_mask,
)
from tessera_embeddings.inference.provenance import SourcePlanes, stage_planes
from tessera_embeddings.storage import zone_grid
from tessera_embeddings.storage.conventions import (
    STACK_ATTR,
    assert_model_matches,
    assert_stack_matches,
    build_convention_attrs,
    checkpoint_stem,
    library_stack,
    stamp_array_conventions,
)
from tessera_embeddings.storage.empty_store import _write_coord_arrays
from tessera_embeddings.storage.global_store import create_layout_arrays, open_global_repo
from tessera_embeddings.storage.icechunk_logging import traced_commit
from tessera_embeddings.storage.manifest import EmbeddingManifest, extract_manifest
from tessera_embeddings.storage.object_store import delete_prefix
from tessera_embeddings.storage.registry import RegistryRun, registry_rows, run_file_uri, write_run_file
from tessera_embeddings.storage.shard_writer import (
    PhaseTimer,
    claim_root_stack,
    commit_with_rebase,
    report_shard_progress,
    run_forked,
    shard_pitch,
    write_year_shards,
)
from tessera_embeddings.storage.time_axis import read_time_values, time_index_of, year_timestamp
from tessera_embeddings.storage.zarr_store import (
    manifest_split,
    open_or_create_repo,
    open_store_as_zarr_group,
    plain_zarr_storage_options,
)
from tessera_embeddings.storage.zone_grid import PIXEL_M

logger = logging.getLogger(__name__)


#: botocore retry config for staged-Zarr GETs during assembly. Staged reads fan out across every
#: worker process at once, so a momentary GET burst trips S3 into a 503 SlowDown well under the
#: per-prefix ceiling. botocore's default ``legacy`` mode has no client-side rate limiting and
#: does not recognise ``SlowDown`` as throttling, so a burst just exhausts its attempts and fails
#: the block. ``adaptive`` mode recognises ``SlowDown`` and adds a token-bucket rate limiter that
#: self-throttles when S3 pushes back — that feedback loop, not the higher attempt count, is the
#: actual fix.
STAGED_READ_CONFIG_KWARGS = {"retries": {"max_attempts": 10, "mode": "adaptive"}}
#: Concurrent metadata reads of staged tiles: the resume scan and the skip-marker and coverage reads.
_STAGED_READ_WORKERS = 32
_COVERAGE_SUFFIX = ".coverage.zarr"
#: Where a staging run records the stack that computed it (:meth:`ZarrWriter._join_run`).
_STACK_FILE = "_stack.json"
"""Suffix of the coverage-only tile a refused chunk stages.

Named once because two places must agree on it: the writer that creates such a tile, and the
listing that must NOT read it as a chunk label.
"""


def _staged_storage_options(path: str) -> dict | None:
    """Return s3fs storage options for a staged read or write, or ``None`` off S3.

    The retry config is a botocore client setting and applies only to the S3 backend; local
    staging paths (``/tmp/...``) get ``None`` and open normally.

    Deliberately carries no credentials and no region. Staging is written by an inference actor
    on an instance profile and fsspec resolves AND REFRESHES that itself; the Icechunk credential
    callback exists only because Icechunk's Rust client does not refresh, a problem staging does
    not have. A non-default-region STAGING bucket would need a region here, but the deployment
    keeps staging under ``paths.outputs`` in the store's own region, so the parameter would only
    add four call sites passing None.
    """
    if fsspec.utils.get_protocol(path) == "s3":
        return {"config_kwargs": STAGED_READ_CONFIG_KWARGS}
    return None


def _fs_for(uri: str, storage_options: dict | None = None) -> fsspec.AbstractFileSystem:
    """Return an fsspec filesystem inferred from the URI scheme.

    Args:
        uri: Any fsspec-compatible URI (``s3://``, ``gs://``, ``file://``,
            absolute local path, etc.).
        storage_options: Extra kwargs forwarded to
            :func:`fsspec.filesystem` (e.g. ``{"anon": False}``).
    """
    opts = storage_options or {}
    protocol = fsspec.utils.get_protocol(uri)
    return fsspec.filesystem(protocol, **opts)


class IncompleteStageError(RuntimeError):
    """Raised when assembly is attempted before all chunks have been staged."""


def _open_staged_tile(path: str, *, use_consolidated: bool | None = None) -> zarr.Group:
    """Open a staged tile, refusing one whose write never finished.

    The single in-store completeness check. ``write_chunk`` sets ``staged_complete`` only after
    ``to_zarr`` returns, so its absence means a crash left array metadata over missing data
    chunks — which Zarr reads back as fill values rather than as an error, the one failure that
    would otherwise reach the published store looking like legitimate data.

    The ``.done``-marker listing gate (:meth:`ZarrWriter._done_marker_path`) normally excludes
    such a tile first, and this check is free for a reader that must open the group anyway. It
    earns its place on the one case the listing cannot cover: the listing is taken once in the
    driver, while tiles are read minutes to hours later in worker processes. Two attempts at one
    zone-year share a staging prefix (the run id derives from the inputs), so a tile REWRITTEN in
    that window keeps its old ``.done`` marker throughout, and only the in-store attribute —
    absent until the rewrite finishes — reports the tile as it is now.

    Raises:
        IncompleteStageError: If the tile's write never completed.
        FileNotFoundError: If there is no tile at *path* (zarr's ``GroupNotFoundError`` is a
            subclass). Any other open error — auth, throttling, transient network — propagates
            untouched, so a bad moment on S3 never makes a valid tile look partial.

    ``use_consolidated=False`` lists the tile's arrays from storage rather than from the listing
    consolidated when its embeddings were written, which a reader of arrays added later needs.
    """
    group = zarr.open_group(
        path, mode="r", storage_options=_staged_storage_options(path), use_consolidated=use_consolidated
    )
    if not group.attrs.get("staged_complete"):
        raise IncompleteStageError(
            f"Staged tile {path} lacks the staged_complete marker — a crashed write_chunk left partial "
            "chunks, which read back as fill values. Using it would publish silent holes; re-infer the tile."
        )
    return group


class AllChunksSkippedError(RuntimeError):
    """Every chunk of a run resolved to a skip marker, so no staged tile exists.

    Distinct from ``FileNotFoundError``: the run IS real, it just has nothing to measure a chunk
    size from. Callers resuming such a run fall back to their configured chunk size; ``assemble``
    publishes an all-fill timestep.
    """

    def __init__(self, run_id: str) -> None:
        super().__init__(f"Every chunk of run '{run_id}' was skipped — no staged tile to size from.")


@dataclasses.dataclass
class SpatialCoords:
    """Projected coordinate arrays and CRS from an input store."""

    northing: np.ndarray
    easting: np.ndarray
    crs: str | None = None


# jscpd:ignore-start: same convention as actors._chunk_summary_line, kept per phase
def _assembly_summary_line(**fields: Any) -> str:  # noqa: ANN401 — heterogeneous JSON payload
    """One machine-readable per-assembly record for the profiling tools.

    The assembly-phase counterpart of ``actors._chunk_summary_line``: one
    ``ASSEMBLY_SUMMARY: {json}`` line per assembly, never per tile — at zone scale that would be
    thousands of lines and would perturb the I/O being measured. Same prefix-plus-JSON convention,
    so keep the keys stable or update the parsers in the same change.

    What the fields mean, and what they deliberately do not claim:

    * ``read_s``/``read_cpu_s`` — staged-tile fetches, summed across workers;
      ``write_s``/``write_cpu_s`` — raw-zarr region assignments, summed. Compression and upload
      are FUSED inside one assignment this code cannot see into, so there is no separate compress
      or upload timer: ``*_cpu_s`` bounds in-process compute (for writes, the compression) and
      ``*_s - *_cpu_s`` is time blocked on the object store. ``fused_compress_put`` says so
      in-band, so a reader of the record alone cannot mistake ``write_s`` for upload time.
    * ``workers`` — per-worker stats in payload order (band order for the single-ROI engine,
      round-robin partition order for the global one). ``wall_s - read_s - write_s`` per worker is
      time outside both phases (validation, partitioning, interpreter start); the slowest worker's
      ``wall_s`` bounds the fill, since every payload gets its own process.
    * ``workers_requested`` vs ``workers_used`` — what was asked for vs how many forks ran. The
      work partition can cap the count, and this pair is what exposes a fill quietly running
      below its requested width.
    * ``tiles``/``writes``/``bytes`` — tile loads, region assignments and uncompressed bytes handed
      to zarr, summed across workers, so rates derive without a store listing.
      ``tiles_staged``/``tiles_cleared`` are the caller's intent: real data vs fill-over-skip.
    * ``fill_wall_s``/``merge_s`` — the fork-to-merge span and the merge alone;
      ``commit_s``/``attrs_commit_s`` — the data and attrs commits; ``total_s`` — the whole call.
    """
    # jscpd:ignore-end
    return "ASSEMBLY_SUMMARY: " + json.dumps(fields, sort_keys=True)


#: Worker-stats keys summed into the ASSEMBLY_SUMMARY totals. ``wall_s``/``cpu_s`` are summed as
#: ``worker_wall_s``/``worker_cpu_s``: a SUM of per-worker walls measures aggregate occupancy, not
#: the fill's duration (``fill_wall_s``), the two differing by exactly the parallelism achieved.
_WORKER_SUM_KEYS: tuple[str, ...] = (
    "tiles",
    "cleared",
    "writes",
    "bytes",
    "read_s",
    "read_cpu_s",
    "write_s",
    "write_cpu_s",
    # A targeted update's read of the shard it merges into (`ShardSource.pixels`); absent otherwise.
    "pixel_merge_s",
    "pixel_merge_cpu_s",
    "wall_s",
    "cpu_s",
)


def _sum_worker_stats(workers: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Sum the per-worker stats into record-level totals (missing keys count as absent, not zero)."""
    totals: dict[str, Any] = {}
    for key in _WORKER_SUM_KEYS:
        values = [w[key] for w in workers if key in w]
        if values:
            total = sum(values)
            name = f"worker_{key}" if key in ("wall_s", "cpu_s") else key
            totals[name] = round(total, 3) if isinstance(total, float) else total
    return totals


def read_store_spatial_coords(
    store_path: str,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
) -> SpatialCoords:
    """Read projected x/y coordinates and CRS from any mosaic child store.

    Reads via the raw-zarr opener: the 1-D coord arrays and root attrs off metadata, never an
    xarray/dask graph over the store's data chunks. ``get_credentials``/``s3_region`` are threaded
    through so a store authenticating only through the campaign's credential callback, or living
    outside the default region, is readable.

    Args:
        store_path: Full path to a single mosaic store (reflectance or SAR).
        get_credentials: Optional icechunk credential callback for the store.
        s3_region: Optional S3 region override.

    Returns:
        SpatialCoords with projected northing and easting arrays.
    """
    logger.info("Reading projected coordinates from %s", store_path)
    root = open_store_as_zarr_group(store_path, get_credentials=get_credentials, region=s3_region)
    return SpatialCoords(
        northing=np.asarray(cast(zarr.Array, root["northing"])),
        easting=np.asarray(cast(zarr.Array, root["easting"])),
        crs=cast("str | None", root.attrs.get("crs")),
    )


def read_spatial_coords(
    mosaic_base: str,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
) -> SpatialCoords:
    """Read projected x/y coordinates and CRS from the reflectance store.

    Thin wrapper over :func:`read_store_spatial_coords` for the reflectance store under
    ``mosaic_base``, the fill's canonical grid reference. Runs once per zone-year fill.

    Args:
        mosaic_base: Base path for the mosaic stores (e.g., "s3://bucket/mosaics/roi").
        get_credentials: Optional icechunk credential callback for the mosaic store.
        s3_region: Optional S3 region override.

    Returns:
        SpatialCoords with projected northing and easting arrays.
    """
    return read_store_spatial_coords(
        f"{mosaic_base}/reflectance.zarr", get_credentials=get_credentials, s3_region=s3_region
    )


# =============================================================================
# Raw-zarr assembly engine (module-level so spawn workers can unpickle them)
# =============================================================================


def _partition_bands(
    total_y: int,
    granularity: int,
    n_workers: int,
    weights: Sequence[int] | None = None,
) -> list[tuple[int, int]]:
    """Split ``[0, total_y)`` into at most ``n_workers`` bands aligned to ``granularity``.

    Bands start and end on multiples of the output's northing write granularity (shard height
    when sharded, chunk height otherwise), so no two workers touch the same output chunk — the
    fork/merge write-conflict invariant.

    Without ``weights``, whole granularity units spread as evenly as possible. With ``weights``
    (live tiles overlapping each unit), boundaries balance work rather than height: an ROI mask
    clusters live tiles spatially, so equal-height bands would idle most workers while one drags
    the assembly. Either way the bands tile ``[0, total_y)`` exactly, the last absorbing the
    ragged tail.
    """
    n_units = -(-total_y // granularity)
    n_bands = max(1, min(n_workers, n_units))
    if weights is None or sum(weights) == 0:
        base, extra = divmod(n_units, n_bands)
        unit_counts = [base + (1 if i < extra else 0) for i in range(n_bands)]
        cuts = list(itertools.accumulate(unit_counts))
    else:
        prefix = list(itertools.accumulate(weights))
        cuts = []
        start = 0
        for b in range(1, n_bands):
            # First unit index whose cumulative weight reaches the band's share;
            # +1 because prefix[i] includes unit i, and the cut is exclusive.
            cut = bisect.bisect_left(prefix, prefix[-1] * b / n_bands, lo=start) + 1
            # Every band keeps at least one unit so the tiling stays exact.
            cut = min(max(cut, start + 1), n_units - (n_bands - b))
            cuts.append(cut)
            start = cut
        cuts.append(n_units)
    bands: list[tuple[int, int]] = []
    y = 0
    for cut in cuts:
        y_stop = min(total_y, cut * granularity)
        bands.append((y, y_stop))
        y = y_stop
    return bands


def _write_granularity(node: zarr.Group, variables: Iterable[str]) -> int:
    """The output's northing write granularity: shard height if sharded, else chunk height.

    All data variables must agree (both presets do); a disagreement would let two bands share an
    output object, so it raises rather than taking a max().
    """
    sizes = {var: shard_pitch(cast(zarr.Array, node[var])) for var in variables}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"Data variables disagree on northing write granularity: {sizes}")
    return next(iter(sizes.values()))


def _run_layout(layout: StoreLayout, model_version: str, root: zarr.Group, *, fresh: bool) -> StoreLayout:
    """*layout* as this run applies it: a new store takes its model's Y/X names and the layout's level
    group; an existing one keeps its own names and level group, whatever the model.
    """
    if fresh:
        return layout.with_spatial_dims(model_family(model_version).spatial_dims)
    return dataclasses.replace(layout.with_spatial_dims(spatial_dims_of(root)), level=level_of(root))


def _layout_matching_store(root: zarr.Group, layout: StoreLayout, variables: Iterable[str]) -> StoreLayout:
    """*layout*, with each missing variable's geometry taken from the store it joins.

    A variable added to an EXISTING store must adopt that store's chunk and shard geometry, not
    the current preset's. All data variables must agree on a write granularity
    (:func:`_write_granularity` raises otherwise, since disagreeing arrays would let separate
    forks share an output object), so an array created at a different pitch from its siblings
    does not merely make the store mixed — it makes it unassemblable. A store written before a
    preset changed still accepts appends, and gaining a variable must not be what breaks it.

    Geometry comes from an existing array with the same axes, by role (:func:`axis_roles`), so a
    band-first ``embeddings`` never donates to a month array of the same rank. ``embeddings`` and
    ``scales`` are mandatory, so ``embedding_std`` and the 3-D arrays always find one. Only chunks
    and shards are copied — dtype, fill value and codec are properties of the variable, not the
    store's tiling. Axes nothing in the store shares fall through to the layout unchanged.
    """
    donors: dict[tuple[str, ...], tuple[tuple[int, ...], tuple[int, ...] | None]] = {}
    for name, array in root.arrays():
        if name not in layout.arrays:
            continue  # coordinates and time_bnds tile on their own terms
        donors.setdefault(axis_roles(dims_of(array)), (array.chunks, array.shards))

    adjusted = dict(layout.arrays)
    for var in variables:
        original = layout.for_var(var)
        donor = donors.get(axis_roles(original.dims))
        if donor is None:
            continue
        chunks, shards = donor
        adjusted[var] = dataclasses.replace(original, chunks=chunks, shards=shards)
    return dataclasses.replace(layout, arrays=adjusted)


def _fill_band_worker(payload: dict[str, Any]) -> Any:  # noqa: ANN401 — returns (ForkSession, stats)
    """Write one northing band's staged-tile slices into a forked session.

    For each staged tile overlapping the band, reads the tile's overlapping y-slice — one slice
    in flight per worker, so peak RAM is bounded by one tile, ~0.5 GB int8 at 2048 px — and writes
    it into every output array by plain zarr assignment. Partial output chunks at tile
    x-boundaries are read-modify-written sequentially within this fork (icechunk sessions are
    read-your-writes), so the merged result is exact. ``payload["clear"]`` tiles — every chunk
    this run does not write, on a same-date overwrite, see :meth:`ZarrWriter.assemble` — get the
    fill value written over their footprint so no prior run's data survives under a rerun's skip
    marker or outside a changed ROI.

    Returns ``(fork, stats)``: the fork for the coordinator to merge, plus this band's phase
    timings and counts. ``read`` covers the staged opens and slice fetches, ``write`` the zarr
    assignments (encode and upload fused, see ``_assembly_summary_line``); clear-to-fill
    assignments count as writes too, since they emit output objects like any other.

    Reports progress after every tile — ``run_forked``'s contract, since the stall watchdog reads
    those counters and would kill a worker that never reports.
    """
    fork = payload["fork"]
    t = int(payload["time_index"])
    y0b, y1b = payload["band"]
    worker_index = payload.get("worker_index", 0)
    root = level0(zarr.open_group(fork.store, mode="a"))
    arrays = {var: cast(zarr.Array, root[var]) for var in payload["variables"]}
    timer = PhaseTimer()
    tiles = writes = nbytes = 0
    done = 0
    total = len(payload["clear"]) + len(payload["tiles"])
    # The denominator first: the coordinator withholds its figure until every worker has one.
    report_shard_progress(worker_index, 0, total)
    # Band and month axes are written whole (`window`), so each assignment below covers the 3-D
    # and 4-D arrays in either band order.
    for tile in payload["clear"]:
        y0, y1 = max(tile.y_start, y0b), min(tile.y_stop, y1b)
        for arr in arrays.values():
            # Scalar assignment: zarr broadcasts per chunk without materialising the selection,
            # which as a full-band float32 block would be ~2 GB.
            with timer.phase("write"):
                arr[window(dims_of(arr), t, slice(y0, y1), slice(tile.x_start, tile.x_stop))] = arr.fill_value
            writes += 1
        done += 1
        report_shard_progress(worker_index, done, total)
    for tile, path in payload["tiles"]:
        y0, y1 = max(tile.y_start, y0b), min(tile.y_stop, y1b)
        with timer.phase("read"):
            staged = _open_staged_tile(path)
        tiles += 1
        for var, arr in arrays.items():
            staged_arr = cast(zarr.Array, staged[var])
            # Validate dtype before assigning: zarr would silently CAST a float staged tile into
            # an int8 destination and still commit. Every tile, not just the probe — a corrupt
            # run can differ per tile.
            if staged_arr.dtype != arr.dtype:
                raise ValueError(
                    f"Staged tile {path} variable {var!r} has dtype {staged_arr.dtype} but the destination "
                    f"array is {arr.dtype} — a silent cast would corrupt the output."
                )
            # Shape too: a singleton spatial or band dim would broadcast over the destination
            # region and commit repeated values. Compared axis by axis by role, so a staged tile
            # in either band order is held to the destination's band or month width.
            size = dict(zip(axis_roles(dims_of(arr)), arr.shape, strict=True))
            size.update(Y=tile.y_stop - tile.y_start, X=tile.x_stop - tile.x_start)
            staged_dims = dims_of(staged_arr)
            expected_shape = tuple(size[role] for role in axis_roles(staged_dims))
            if staged_arr.shape != expected_shape:
                raise ValueError(
                    f"Staged tile {path} variable {var!r} has shape {staged_arr.shape}, expected "
                    f"{expected_shape} — a singleton/off-grid dim would broadcast and corrupt the output."
                )
            with timer.phase("read"):
                rows = window(staged_dims, t, slice(y0 - tile.y_start, y1 - tile.y_start), slice(None))
                block = reorder(np.asarray(staged_arr[rows]), staged_dims, dims_of(arr))
            with timer.phase("write"):
                arr[window(dims_of(arr), t, slice(y0, y1), slice(tile.x_start, tile.x_stop))] = block
            writes += 1
            nbytes += block.nbytes
        # Drop the group reference so its file handles / S3 connections are collectable before
        # the next tile's read.
        del staged
        done += 1
        report_shard_progress(worker_index, done, total)
    return fork, {
        "tiles": tiles,
        "cleared": len(payload["clear"]),
        "writes": writes,
        "bytes": nbytes,
        **timer.stats(),
    }


def _extend_time_axis(node: zarr.Group, time_date: np.datetime64) -> int:
    """Grow every time-dimmed array by one step and write the new timestamp.

    An append IS a resize plus a write at the new index; doing it explicitly keeps raw zarr the
    only write path. Returns the new timestep's index.
    """
    nt = cast(zarr.Array, node["time"]).shape[0]
    for name, arr in node.arrays():
        # Zarr v2 metadata has no dimension_names; every engine-written store is v3.
        dims = getattr(arr.metadata, "dimension_names", None)
        if name != "time" and dims and dims[0] == "time":
            arr.resize((nt + 1, *arr.shape[1:]))
    time_arr = cast(zarr.Array, node["time"])
    time_arr.resize((nt + 1,))
    time_arr[nt] = time_date.astype("datetime64[ns]").astype("int64")
    return nt


@dataclasses.dataclass(frozen=True)
class _AssemblyRun:
    """One single-ROI assembly: what it writes, where, and by which model.

    Built once in :meth:`ZarrWriter.assemble` and read by the phases it delegates to, so a
    phase takes the run rather than a dozen of its fields.
    """

    run_id: str
    output_path: str
    total_y: int
    total_x: int
    variables: list[str]
    time_date: np.datetime64
    spatial: SpatialCoords | None
    manifest: EmbeddingManifest | None
    stack: dict[str, str | None] | None
    model_version: ModelVersion
    checkpoint_id: str
    n_workers: int
    layout: StoreLayout


@dataclasses.dataclass(frozen=True)
class StagedListing:
    """What one LIST of a run's staging prefix says about each chunk's artifacts.

    The three states are mutually exclusive and each has exactly one remedy, which is what lets
    every caller agree on how to treat a resumed run:

    * ``complete`` — staged ``.zarr`` and ``.done`` marker both landed, so the write finished.
      **Skip it**, after :meth:`ZarrWriter._validate_staged_chunk` confirms shape and dtype.
    * ``interrupted`` — one of the pair is missing, so a crash caught the write part-way and the
      ``.zarr``'s data chunks may be absent, which Zarr reads back silently as fill values.
      **Re-infer it**; ``write_chunk``'s ``mode="w"`` overwrites, so no cleanup first.
    * ``skipped`` — a ``.skipped`` marker: a previous attempt found no valid pixels at all.
      **Skip it**, but report it as a skip rather than a success (see :class:`StagedResume`).

    Labels are sorted because ``fs.ls`` order is backend-dependent and downstream probes take
    ``complete[0]`` — the probe tile must not depend on the filesystem.
    """

    complete: list[str]
    interrupted: list[str]
    skipped: list[str]


@dataclasses.dataclass(frozen=True)
class StagedResume:
    """What a resume scan found in staging, with the two artifact kinds kept apart.

    ``done`` is every label that must NOT be re-inferred — staged tiles and skip markers
    together, which is all an inference loop needs. ``skipped`` is the subset from skip markers:
    tiles a previous attempt found had no pixels to write. Callers reporting per-tile outcomes
    need the split, because counting a restored skip as a success makes a resumed zone's tally
    disagree with the same zone's tally on a fresh run.
    """

    done: set[str]
    skipped: set[str]


def assert_on_store_grid(
    root: zarr.Group,
    spatial: SpatialCoords | None,
    *,
    total_y: int,
    total_x: int,
    embedding_dim: int,
    where: str,
) -> None:
    """Refuse mosaics whose grid is not the store's: a write into an existing store is positional.

    Shared by an append to a single-area store and an update of one, which both write staged pixels
    into the store's existing coordinate arrays. *root* is the store's root; its arrays are read from
    its level group ``0`` when it has one, and their axes by name, so either band order passes.
    """
    # The store's own grid is authoritative: on a mismatched extent a raw region write
    # would silently land in a corner, or be clamp-truncated.
    arrays = level0(root)
    y_name, x_name = spatial_dims_of(root)
    emb = cast(zarr.Array, arrays["embeddings"])
    size = dict(zip(dims_of(emb), emb.shape, strict=True))
    if (size.get(y_name), size.get(x_name), size.get("band")) != (total_y, total_x, embedding_dim):
        raise ValueError(
            f"Mosaic extent ({total_y} x {total_x} x {embedding_dim} bands) does not match "
            f"existing store {where} ({size.get(y_name)} x {size.get(x_name)} x {size.get('band')} bands) "
            "— wrong output path, ROI grid, or model width."
        )
    # Shape alone cannot catch a shifted or reversed mosaic on the same grid size (the
    # manifest omits origin), which would append under the existing coordinates and be
    # silently misgeoreferenced. So compare CRS and coordinate endpoints against the
    # stored grid, at half-pixel absolute tolerance as in the zone-fill runner.
    #
    # CRS is checked only when present: atomic publish means `main` only ever exposes a
    # COMPLETE store, so a normal re-append always sees one, and the None guard covers
    # only a legacy store left partial by a pre-atomic-publish engine. The coordinate
    # ARRAYS are the real check.
    if spatial is not None:
        stored_crs = root.attrs.get("crs")
        if stored_crs is not None and spatial.crs != stored_crs:
            raise ValueError(
                f"Mosaic CRS {spatial.crs!r} does not match existing store {where} "
                f"CRS {stored_crs!r} — appending would misgeoreference the timestep."
            )
        z_north = cast(zarr.Array, arrays[y_name])
        z_east = cast(zarr.Array, arrays[x_name])
        atol = PIXEL_M / 2
        if not (
            np.isclose(spatial.northing[0], z_north[0], rtol=0.0, atol=atol)
            and np.isclose(spatial.northing[-1], z_north[-1], rtol=0.0, atol=atol)
            and np.isclose(spatial.easting[0], z_east[0], rtol=0.0, atol=atol)
            and np.isclose(spatial.easting[-1], z_east[-1], rtol=0.0, atol=atol)
        ):
            raise ValueError(
                f"Mosaic coordinates do not lie on existing store {where}'s grid "
                "(shifted or reversed axes) — appending would silently misgeoreference the timestep."
            )
        # Extent, CRS and endpoints still do not pin an axis: a reordered or non-affine
        # interior satisfies all three, and this phase writes staged pixels POSITIONALLY
        # against the store's existing coordinate arrays, so such an append publishes real
        # pixels at the wrong coordinates with nothing to signal it. Hence the full-vector
        # comparison the zone-fill runner also makes — two 1-D reads per append. A
        # per-step spacing test cannot substitute: whatever slack it admits per step, an
        # axis that wanders and returns accumulates it while still matching the length and
        # both endpoints. Reachable on the supported hand-provided mosaic path.
        for axis, values, stored in (
            (y_name, spatial.northing, z_north),
            (x_name, spatial.easting, z_east),
        ):
            got = np.asarray(values, dtype="float64")
            want = np.asarray(stored[:], dtype="float64")
            # A float round-trip allowance, not a geometric one: coordinates round-trip
            # through float32 at ~1 m near a 9.3e6 m northing, while any real displacement
            # is a whole pixel.
            bad = ~np.isclose(got, want, rtol=0.0, atol=1.0)
            if bad.any():
                i = int(np.argmax(bad))
                raise ValueError(
                    f"Mosaic {axis} does not match existing store {where}'s axis: "
                    f"index {i} is {got[i]} where the store says {want[i]} "
                    f"({int(bad.sum())} of {got.size} coordinates differ). Extent, CRS and "
                    "endpoints all match, so this is a reordered or non-affine interior — "
                    "appending would write real pixels at the wrong coordinates."
                )


def tile_extent(shard: tuple[int, int], shard_px: int, extent: tuple[int, int] | None) -> tuple[int, int]:
    """A tile's pixel size: one whole shard, cut short only where the destination's edge cuts it.

    A zone is a whole number of shards; a single-area store is the area's size, so its last row and
    column of tiles can be narrower.
    """
    if extent is None:
        return shard_px, shard_px
    return min(shard_px, extent[0] - shard[0] * shard_px), min(shard_px, extent[1] - shard[1] * shard_px)


@dataclasses.dataclass(frozen=True)
class StagedShardSource:
    """:class:`~tessera_embeddings.storage.shard_writer.ShardSource` over staged tiles.

    The global write path's 1:1 mapping (ADR-008 D3): one staged 2048-px inference tile is
    exactly one output shard, so ``live_shards`` is the staged tile grid positions and ``load``
    returns each staged variable whole with a leading time axis, in its destination array's axis
    order (``dest_dims``), so a band-last staged tile lands in a band-first store and either order
    stages into either. Every tile is validated as it is
    read — each expected variable present, exactly one shard tall and wide, matching the probe's
    dtype — so a truncated, mixed-version or corrupt staged run fails loudly, naming the tile and
    variable, rather than silently casting or leaving fill inside a shard of a year that then
    gets tagged complete. A frozen dataclass of plain strings and tuples, so the shard writer can
    pickle it to spawned workers.
    """

    staging_base: str
    run_id: str
    shards: tuple[tuple[int, int], ...]
    variables: tuple[str, ...]
    shard_px: int
    dest_dims: tuple[tuple[str, tuple[str, ...]], ...]  # (var, the destination array's dimension names)
    dtypes: tuple[tuple[str, str], ...] = ()  # (var, dtype) expectations from the probe
    embedding_dim: int = 0  # band width for 4-D vars; 0 = skip the band check
    # Optional vars present in the DESTINATION. A tile carrying one that is NOT in `variables`
    # (the assembled set) is a heterogeneous stage whose var would be silently dropped — checked
    # per tile in load(), so EVERY tile is validated.
    optional_present: tuple[str, ...] = ()
    # Live tiles this run RESOLVED TO A SKIP (no valid pixels), so nothing was staged for them.
    # Written as fill rather than left alone — see `live_shards`.
    cleared: tuple[tuple[int, int], ...] = ()
    fill_values: tuple[tuple[str, float], ...] = ()  # (var, fill) for the cleared tiles
    # A targeted update's pixel masks, as `((row, col), uri)` pairs. A staged shard listed here is
    # MERGED into the store, replacing only the pixels its mask marks (see `pixels`).
    owned: tuple[tuple[tuple[int, int], str], ...] = ()
    # The destination's (northing, easting) size, which cuts its last tiles short; None is whole tiles.
    extent: tuple[int, int] | None = None

    def live_shards(self) -> list[tuple[int, int]]:
        """Every ``(row, col)`` this run is responsible for — staged AND skipped.

        Skipped tiles are included so the run WRITES its whole footprint, not just the part it
        has data for. A year is filled in two commits (shards, then the completion attrs), so a
        crash between them leaves shards on an unmarked year that the campaign re-dispatches. If
        the retry's live set has shrunk — a re-ingested mosaic can turn a tile with valid pixels
        into one that skips — leaving skipped tiles untouched would preserve the previous
        attempt's data under the new attempt's completion mark, mixing two inputs in one
        write-once year. Writing fill over them makes the published year exactly this run's.

        Still bounded by the land mask, so ocean tiles are never written at all, and an all-fill
        int8 shard is nearly free once zstd has seen it. The single-ROI `assemble` clears its
        non-live footprint for the same reason.
        """
        return [*self.shards, *self.cleared]

    def load(self, shard: tuple[int, int]) -> dict[str, np.ndarray]:
        """Read one staged tile whole and return ``{var: block}``, each in its destination's axis order."""
        if shard in self.cleared:
            return self._fill_block(shard)
        sy, sx = shard
        path = f"{self.staging_base}/{self.run_id}/{chunk_label(sy, sx)}.zarr"
        group = _open_staged_tile(path)
        expected_dtypes = dict(self.dtypes)
        blocks: dict[str, np.ndarray] = {}
        for var in self.variables:
            if var not in group:
                raise ValueError(
                    f"Staged tile {path} is missing variable {var!r} (present in the probed tile) — "
                    "heterogeneous staged run; re-stage or fix before assembling."
                )
            block = self._in_dest_order(var, cast(zarr.Array, group[var]))
            want = expected_dtypes.get(var)
            if want is not None and str(block.dtype) != want:
                raise ValueError(
                    f"Staged tile {path} has {var} dtype {block.dtype}, expected {want} — a raw-zarr "
                    "write would silently C-cast (wraparound); mixed-version or corrupt staged run."
                )
            size = dict(zip(axis_roles(dict(self.dest_dims)[var]), block.shape, strict=True))
            h, w = size["Y"], size["X"]
            if (h, w) != tile_extent(shard, self.shard_px, self.extent):
                raise ValueError(
                    f"Staged tile {path} has {var} extent {h} x {w} px but shards are {self.shard_px} px — "
                    "truncated or off-grid tile (ADR-008 D3 requires whole tiles)."
                )
            # The band or month axis too: a singleton one would broadcast across every destination
            # band or month and commit repeated values under a check that only looked at the extent.
            for role, width in self._widths().items():
                if width and role in size and size[role] != width:
                    raise ValueError(
                        f"Staged tile {path} has {var} {role} width {size[role]} but expected "
                        f"{width} — a singleton axis would broadcast over the output."
                    )
            blocks[var] = block
        # Heterogeneous-stage check on EVERY tile, not a first/last sample: an optional var
        # present in the destination but absent from the assembled `variables` (the probe tile
        # lacked it) would be dropped from every shard write, then the year tagged complete.
        extras = [v for v in self.optional_present if v not in self.variables and v in group]
        if extras:
            raise ValueError(
                f"Staged tile {path} carries optional var(s) {extras} absent from the assembled set "
                f"{list(self.variables)} — heterogeneous staged run; re-stage with one config before assembling."
            )
        return blocks

    def _widths(self) -> dict[str, int]:
        """Each non-spatial axis's expected width: bands as wide as the embedding (0 skips it), twelve months."""
        return {"band": self.embedding_dim, "month": MONTHS_IN_YEAR}

    def _in_dest_order(self, var: str, staged: zarr.Array) -> np.ndarray:
        """A staged array, read whole, as a block in *var*'s destination axis order."""
        return reorder(np.asarray(staged[:]), dims_of(staged), dict(self.dest_dims)[var])

    def pixels(self, shard: tuple[int, int]) -> np.ndarray | None:
        """The pixels a targeted update owns in ``shard``, or ``None`` when the run owns it whole."""
        uri = next((uri for position, uri in self.owned if position == shard), None)
        return None if uri is None else read_pixel_mask(uri)

    def _fill_block(self, shard: tuple[int, int] | None = None) -> dict[str, np.ndarray]:
        """A whole tile of fill for a position this run skipped — with any coverage it DID measure.

        Built from the DESTINATION's fill values, which the caller reads off the seeded arrays, so
        a cleared tile reads back identical to one never written — not zero for a float array whose
        fill is NaN.

        The coverage variables are then overlaid from the refused chunk's own tile where it staged
        one. A fully refused chunk measures real observation counts and month coverage before it
        fails the gate, so filling those alongside the embeddings would publish zeros for a tile
        that had been looked at, while a MIXED tile published true counts because one pixel in it
        happened to embed — provenance that depends on a neighbour, and nothing marks it.

        Absence stays ordinary and silent: an ocean position never staged coverage, and neither did
        a refused chunk from an older run. Both fill. What is NOT tolerated is a tile that exists
        and disagrees with the destination, because a raw-zarr write would C-cast it.
        """
        dtypes = dict(self.dtypes)
        fills = dict(self.fill_values)
        blocks: dict[str, np.ndarray] = {}
        size = {"time": 1, "Y": self.shard_px, "X": self.shard_px, **self._widths()}
        for var in self.variables:
            shape = tuple(size[role] for role in axis_roles(dict(self.dest_dims)[var]))
            blocks[var] = np.full(shape, fills.get(var, 0), dtype=np.dtype(dtypes.get(var, "float32")))
        if shard is None:
            return blocks
        sy, sx = shard
        path = f"{self.staging_base}/{self.run_id}/{chunk_label(sy, sx)}{_COVERAGE_SUFFIX}"
        try:
            group = _open_staged_tile(path)
        except (FileNotFoundError, IncompleteStageError):
            # ABSENT and HALF-WRITTEN are the same answer for an OPTIONAL artifact: fill, and
            # publish the year. The skip marker means no resume will ever re-stage this tile, so
            # refusing here would wedge the cell on every retry under the stable run id — over
            # provenance, not data. A crash between `to_zarr` and `staged_complete` leaves exactly
            # this state, with no handler having run.
            return blocks
        for var in self.variables:
            if var not in group:
                continue
            block = self._in_dest_order(var, cast(zarr.Array, group[var]))
            want = dtypes.get(var)
            if want is not None and str(block.dtype) != want:
                raise ValueError(
                    f"Coverage tile {path} has {var} dtype {block.dtype}, expected {want} — a raw-zarr "
                    "write would silently C-cast (wraparound); mixed-version or corrupt staged run."
                )
            if block.shape != blocks[var].shape:
                raise ValueError(
                    f"Coverage tile {path} has {var} shape {block.shape}, expected {blocks[var].shape} — "
                    "truncated or off-grid tile (ADR-008 D3 requires whole tiles)."
                )
            blocks[var] = block
        return blocks


def _tile_bboxes_wgs84(zone: str, labels: Iterable[str]) -> dict[str, tuple[float, float, float, float]]:
    """WGS84 ``(west, south, east, north)`` per tile label, for the registry's bbox columns.

    A label's ``(row, col)`` indexes the SHARD grid — the same interpretation
    ``StagedShardSource.load`` uses — so the box is that shard's footprint and no new assumption
    about chunk size enters here.

    Best-effort per label: a malformed label, or a row/col outside the zone, yields no entry rather
    than a wrong box or an exception. This runs after the cell has committed, so nothing here may
    raise, and a missing box publishes as null, reading as "not recorded" instead of pointing a
    consumer at the wrong ground.
    """
    try:
        spec = zone_grid.zone(zone)
    except Exception:
        logger.warning("Zone %s has no grid spec; registry rows will carry no bounding box", zone)
        return {}
    boxes: dict[str, tuple[float, float, float, float]] = {}
    for label in labels:
        try:
            row, col = parse_chunk_label(label)
            boxes[label] = zone_grid.tile_range_bbox_wgs84(spec, row, row + 1, col, col + 1)
        except Exception:
            logger.warning("Could not derive a bounding box for tile %s of zone %s", label, zone)
    return boxes


#: A staged tile's ``Dataset`` variables: ``(dims, data)``, or ``(dims, data, attrs)`` for a month mask.
StagedVars = dict[str, tuple[list[str], np.ndarray] | tuple[list[str], np.ndarray, dict[str, str]]]


class ZarrWriter:
    """Write embeddings to Zarr stores.

    Phase 1: each chunk is written as a standalone raw Zarr at a staging location
    (:meth:`write_chunk`, on GPU actors). Phase 2: staged chunks are assembled into the final
    Icechunk store with raw-zarr fork/merge writes — :meth:`assemble` for standalone single-ROI
    stores, :meth:`assemble_global` for a pre-allocated zone group of the global store.
    """

    def __init__(self, staging_base: str, embedding_dim: int = EMBEDDING_DIM, *, band_first: bool = False) -> None:
        """Initialize the writer.

        Embeddings are always int8-quantized with per-pixel float32 scale factors.

        Args:
            staging_base: Base path for staging chunk Zarrs
                (e.g., "s3://bucket/staging" or "/tmp/staging").
            embedding_dim: Number of embedding dimensions (default 128).
            band_first: Stage ``embeddings`` as ``(band, northing, easting)``,
                the order a v2 store holds them in (ADR 031 §3), so assembly writes them without
                reordering. Readers of a staged tile take its order from its dimension names.
        """
        self.staging_base = staging_base.rstrip("/")
        self.embedding_dim = embedding_dim
        self.band_first = band_first
        # This assembly's skip records, read from the markers by `_skip_summary` and consumed by
        # `publish_registry_run_file` afterwards. Always present rather than appearing only once a
        # summary has run, so a reader can tell "no skips" from "a previous cell's skips";
        # `assemble_global` clears it at the start of every assembly.
        self._last_skip_records: dict[str, dict] = {}

    def _staging_path(self, run_id: str, chunk: ChunkSpec) -> str:
        """Get the staging path for a chunk."""
        return f"{self.staging_base}/{run_id}/{chunk.label}.zarr"

    def _coverage_path(self, run_id: str, chunk: ChunkSpec) -> str:
        """Where a REFUSED chunk stages the coverage it measured but could not embed.

        A third artifact class beside the staged tile and the skip marker, because neither can
        carry this. A fully refused chunk still has real observation counts and month coverage —
        accumulated per strip regardless of validity — so discarding them published zero counts for
        the tile while a MIXED tile published true ones: whether a pixel's provenance survived
        depended on whether a neighbouring pixel happened to embed.

        Named ``.coverage.zarr`` and excluded explicitly from the ``.zarr`` match in
        :meth:`_list_staged`; without that it parses as a chunk label of its own, lands in
        ``staged`` with no ``.done`` beside it, and every refused chunk reads as an interrupted
        write.

        NOT vouched for by its own ``.done``: it is written BEFORE the skip marker, so the marker's
        presence already implies it finished — the same ordering trick ``.done`` plays for a staged
        tile, reusing an artifact that has to exist anyway.
        """
        return f"{self.staging_base}/{run_id}/{chunk.label}{_COVERAGE_SUFFIX}"

    def _skip_marker_path(self, run_id: str, chunk: ChunkSpec) -> str:
        """Get the skip-marker path for a chunk.

        A zero-byte object recording that the chunk was intentionally skipped during inference
        (every pixel failed the validity filter). Distinct from "no state at all", which means the
        chunk was never processed or was silently dropped by a crashing worker.
        """
        return f"{self.staging_base}/{run_id}/{chunk.label}.skipped"

    # jscpd:ignore-start: same shape as _skip_marker_path; one path per marker kind
    def _done_marker_path(self, run_id: str, chunk: ChunkSpec) -> str:
        """Get the completion-marker path for a staged chunk.

        A zero-byte object written by :meth:`write_chunk` **after** the staged Zarr is fully
        uploaded. A staged ``.zarr`` is many objects (group and array metadata plus one per data
        chunk) with no atomic multi-object commit, so a crash mid-upload leaves valid metadata over
        missing data chunks — which Zarr reads back as *fill values*, not an error.

        This marker is the LIST-visible completeness signal: every consumer that learns what a run
        staged from one prefix listing (:meth:`_list_staged`, and through it
        :meth:`verify_staged_completeness` and :meth:`scan_existing_staged_artifacts`) keys on it,
        so an interrupted write is recognised without opening anything. The in-store
        ``staged_complete`` attribute written just before it is the same fact in a form a reader
        that already has the group open can check for free — see :meth:`_validate_staged_chunk`.
        """
        # jscpd:ignore-end
        return f"{self.staging_base}/{run_id}/{chunk.label}.done"

    def _skip_summary(
        self,
        run_id: str,
        staged: list[str],
        skipped: list[str],
    ) -> dict:
        """The year's optical-skip summary, with the per-shard reasons read from their markers.

        Read HERE and not later because this is the last moment the reasons exist: the markers go
        with the staging prefix when it is cleaned up, the mosaic they came from goes when the cell
        lands, and a published cell is write-once.

        ``detail_uri`` is where the PER-TILE records are persisted, which is what makes a future
        infill campaign possible: the summary in the store's attributes is pooled over the year, so
        it can say a tile somewhere reached fourteen observations against a cutoff of fifteen but
        not WHICH tile, and ranking candidates by how close they came is the whole of that planning
        problem.

        Does NOT publish them — it keeps them on the writer for :meth:`publish_registry_run_file`,
        which the caller runs only after the cell has committed. Registry consumers are told they
        need not open the store, so a run file written before the commit advertises a cell that may
        never land.
        """
        records, unreadable = read_skip_records(self.staging_base, run_id, skipped)
        # KEPT for the caller to publish AFTER the commit — see `publish_registry_run_file`. Reading
        # here is not optional: this is the last moment the markers exist.
        self._last_skip_records = dict(records)
        summary = summarise_optical_skips(staged=staged, skipped=skipped, records=records)
        if unreadable:
            # SURFACED, because "no records" and "every read failed" are the same empty dict:
            # without it a systematic failure (expired credentials, a wrong prefix) publishes a
            # provenance entry quietly saying no reason was recorded for anything.
            summary["unreadable_markers"] = unreadable
            logger.warning(
                "Run %s: %d of %d skip marker(s) could not be read, so their refusal reasons are "
                "absent from the year's record",
                run_id,
                unreadable,
                len(skipped),
            )
        return summary

    @staticmethod
    def _stage_month_masks(
        data_vars: StagedVars,
        encoding: dict[str, dict],
        month_covered: Mapping[str, np.ndarray | None] | None,
        chunk: ChunkSpec,
        staged_chunks_2d: tuple[int, int],
    ) -> None:
        """Add every present month mask to a staged tile's ``data_vars``/``encoding``, in place.

        Shared by :meth:`write_chunk` and :meth:`write_coverage_only`, which must stage this
        identically — same transpose, same chunking, same deliberate absence of a dtype;
        ``test_coverage_only_staging`` guards the equivalence.

        Month axis LAST in the staged file, matching the destination's
        ``(northing, easting, month)`` so nothing transposes on the way in. The actor keeps it
        FIRST, because that is the axis the mask bundle slices on.

        Staged as int8 carrying ``attrs dtype="bool"``, xarray's own representation of a boolean,
        built here rather than left to ``to_zarr``: xarray up to 2026.4 converted a bool array that
        way itself, but from 2026.9 its Zarr writer stores bool natively. The destination is seeded
        int8 to match, because assembly reads staged tiles with RAW zarr and compares against what
        is on disk rather than what xarray hands back — a bool staged tile is refused on the dtype
        guard. Explicit, the staged tile is the same on either xarray.
        """
        if month_covered is None:
            return
        expected = (MONTHS_IN_YEAR, chunk.height, chunk.width)
        for var in MONTH_COVERED_VARS:
            arr = month_covered.get(var)
            if arr is None:
                continue
            if arr.shape != expected:
                raise ValueError(f"Expected {var} shape {expected}, got {arr.shape}")
            data_vars[var] = (
                ["northing", "easting", "month"],
                np.ascontiguousarray(arr.transpose(1, 2, 0), dtype=np.int8),
                {"dtype": "bool"},
            )
            encoding[var] = {"chunks": (*staged_chunks_2d, MONTHS_IN_YEAR), "compressors": None}

    def write_coverage_only(
        self,
        chunk: ChunkSpec,
        run_id: str,
        obs_counts: Mapping[str, np.ndarray | None],
        month_covered: Mapping[str, np.ndarray | None] | None,
        *,
        planes: SourcePlanes | None = None,
        pixels: np.ndarray | None = None,
    ) -> str:
        """Stage the coverage arrays of a chunk that embedded nothing. Call BEFORE the marker.

        Only the provenance variables — observation counts and the month-coverage mask — with the
        same dtypes, axis order and chunking :meth:`write_chunk` gives them, because assembly reads
        both with raw zarr and compares against what is on disk. ``test_coverage_only_staging``
        asserts that equivalence rather than trusting the two paths to stay in step.

        No embeddings and no scales, which is the point: those are what the chunk failed to
        produce, and this avoids staging a 128-band fill array per refused tile. Assembly fills
        them and copies these — see :meth:`StagedShardSource._fill_block`.

        ``planes`` are the shard's provenance planes (``inference/provenance.py``), staged here,
        with their ``shard_dates`` summary as the ``provenance`` attribute, because a refused
        shard's imagery was still seen.
        """
        path = self._coverage_path(run_id, chunk)
        staged_chunks_2d = (min(INNER_PX, chunk.height), min(INNER_PX, chunk.width))
        data_vars: StagedVars = {}
        encoding: dict[str, dict] = {}
        expected_2d = (chunk.height, chunk.width)
        for var_name in OBS_COUNT_VARS:
            arr = obs_counts.get(var_name)
            if arr is None:
                continue
            if arr.shape != expected_2d:
                raise ValueError(f"Expected {var_name} shape {expected_2d}, got {arr.shape}")
            data_vars[var_name] = (["northing", "easting"], arr)
            encoding[var_name] = {"chunks": staged_chunks_2d, "compressors": None}
        self._stage_month_masks(data_vars, encoding, month_covered, chunk, staged_chunks_2d)
        if not data_vars:
            raise ValueError(f"Chunk {chunk.label}: no coverage arrays to stage")
        ds = xr.Dataset(
            data_vars,
            coords={
                "northing": np.arange(chunk.y_start, chunk.y_stop),
                "easting": np.arange(chunk.x_start, chunk.x_stop),
            },
        )
        ds.to_zarr(path, mode="w", encoding=encoding, storage_options=_staged_storage_options(path))
        # `staged_complete`, for the same reason write_chunk sets it and read through the same
        # gate (`_open_staged_tile`). A crash between the array metadata and the chunk objects
        # leaves a tile that reads back as FILL rather than as an error, which here would publish
        # zeroed counts looking like measured ones.
        marker = zarr.open_group(path, mode="a", storage_options=_staged_storage_options(path))
        if planes:
            stage_planes(marker, planes, pixels)
        marker.attrs["staged_complete"] = True
        logger.info("Staged coverage-only tile for refused chunk %s to %s", chunk.label, path)
        return path

    def _top_up_embedded_records(
        self, run_id: str, labels: list[str], records: Mapping[str, dict] | None
    ) -> dict[str, dict]:
        """``records``, plus the coverage attribute of every staged tile it has no entry for.

        The registry's measurement columns are only as complete as this mapping, and a resumed run
        arrives here with most of it missing: a leg that staged nothing for a tile an earlier leg
        wrote reports it as a success carrying no record. The record is on the tile — the write
        persists it (:meth:`write_chunk`) exactly as a refusal persists its own into a skip marker
        — so the gap is a read rather than a re-inference.

        Fail-soft, like every other provenance read on this path: losing the records must never
        cost a cell whose inference is already paid for.
        """
        present = dict(records or {})
        missing = [label for label in labels if label not in present]
        if not missing:
            return present
        recovered, unreadable = read_staged_coverage(self.staging_base, run_id, missing)
        if recovered or unreadable:
            logger.info(
                "Run %s: recovered %d of %d missing coverage record(s) from the staged tiles, %d unreadable",
                run_id,
                len(recovered),
                len(missing),
                unreadable,
            )
        still_missing = len(missing) - len(recovered)
        if still_missing:
            # LOUD, because this is exactly the state that published half a registry saying
            # nothing, and it is invisible in every other signal a cell emits.
            logger.warning(
                "Run %s: %d embedded tile(s) will publish registry rows with NO measurements. Those "
                "rows say nothing about the ground they name; every column is derivable from the "
                "store, so they are repairable with scripts/maintenance/rebuild_registry_measurements.py",
                run_id,
                still_missing,
            )
        return present | recovered

    def publish_registry_run_file(
        self,
        registry_root: str,
        run: RegistryRun,
        get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
        s3_region: str | None = None,
    ) -> str | None:
        """Publish this cell's registry run file. Call ONLY after the cell has committed.

        The ordering is the point. The registry is a sibling of the store, not part of it, and
        nothing reconciles the two — so a run file written while assembly was still running advertises
        embedded and refused tiles for a zone-year that may never land, permanently. Publishing
        after the commit makes the run file's existence mean the cell exists.

        ``run.committed_at`` is the shard commit's own timestamp, stamped on every row as
        ``assembled_at``. The master keeps each tile's newest row, so the stamp must order runs as
        the store wrote their pixels; the clock at publication would not, when one run commits
        first and publishes last.

        Returns the URI on success, ``None`` on failure. Best-effort in this direction only: losing
        a run file costs a future infill campaign some precision, while raising would fail a cell
        that has already landed. A lost run file is recoverable anyway, since every column is derivable from
        the store the cell just wrote.
        """
        # Refused shards' records come from their markers, embedded shards' from the actors'
        # results. Merged because a row's measurements mean the same thing either way (see
        # `_coverage_record`); the marker side wins on a label in both, since a marker is written
        # at the end of a shard that refused everything.
        records = {**(run.embedded_records or {}), **self._last_skip_records}
        zone, year, run_id = run.zone, run.year, run.run_id
        uri = run_file_uri(registry_root, zone, year, run_id)
        boxes = _tile_bboxes_wgs84(zone, [*run.embedded, *run.refused])
        # The build publishing this run file IS the build that produced the cell — same process.
        # Returns None rather than raising, so a wheel install with no VCS information just leaves
        # the columns null.
        build = code_identity() or {}
        try:
            # CREDENTIALLED, like every other write: the registry sits in the store's bucket, so
            # against a partner-owned store it needs the same assumed role, and `_fs_for` with no
            # options falls back to fsspec's ambient chain (the task role, which cannot write
            # there). The failure is caught below and the cell is still tagged, so the symptom is
            # not a failed run but a campaign that looks healthy and publishes no registry at all.
            # Resolved per call, so a fill outliving its credential picks up a fresh one.
            fs = _fs_for(uri, plain_zarr_storage_options(uri, get_credentials, s3_region))
            fs.makedirs(uri.rsplit("/", 1)[0], exist_ok=True)
            written = write_run_file(
                uri,
                registry_rows(
                    run_id,
                    run.committed_at,
                    embedded=run.embedded,
                    refused=run.refused,
                    records=records,
                    optical_min_obs=run.optical_min_obs,
                    bboxes=boxes,
                    code=build,
                    update_name=run.update_name,
                ),
                open_output=lambda target: fs.open(target, "wb"),
                # The rule is in the key-value block too, so a run file read on its own, without the
                # dataset's partitioning, still states the rule its rows were judged against.
                metadata={
                    "zone": zone,
                    "year": str(year),
                    "optical_min_obs": "" if run.optical_min_obs is None else str(run.optical_min_obs),
                    "code_commit": str(build.get("commit") or ""),
                    "code_version": str(build.get("version") or ""),
                },
            )
        except Exception:
            logger.exception(
                "Run %s: registry run file for %s year %d could not be published to %s. The cell itself "
                "is committed and unaffected, and every column is derivable from it, so this is a "
                "rebuildable index rather than lost data. READ THIS AS A CONFIGURATION FAULT IF IT "
                "REPEATS: a permission or credential failure here is identical on every cell, so the "
                "campaign completes green having published NO registry — the one artifact a consumer "
                "is told to read instead of the store.",
                run_id,
                zone,
                year,
                uri,
            )
            return None
        logger.info("Published registry run file with %d tile row(s) to %s", written, uri)
        return uri

    def discard_coverage(self, chunk: ChunkSpec, run_id: str) -> None:
        """Remove a chunk's coverage-only tile, complete or partial. Never raises.

        Called when :meth:`write_coverage_only` failed partway. A tile whose ``staged_complete``
        was never set reads back as fill and is REFUSED by :func:`_open_staged_tile`, while the skip
        marker written immediately afterwards makes every resume omit the chunk — so nothing repairs
        it and, under the stable run id, the refusal wedges the cell on every retry. Best-effort
        because it runs on an already-failing path: another exception here would turn a degraded
        provenance entry into a lost chunk.
        """
        path = self._coverage_path(run_id, chunk)
        try:
            fs = _fs_for(path)
            with contextlib.suppress(FileNotFoundError):
                fs.rm(path, recursive=True)
        except Exception:
            logger.exception(
                "Chunk %s: could not remove the partial coverage tile at %s. Assembly tolerates an "
                "incomplete tile as absent, so this is untidy rather than blocking.",
                chunk.label,
                path,
            )

    def write_skip_marker(self, chunk: ChunkSpec, run_id: str, record: dict | None = None) -> str:
        """Write a skip marker for a chunk, carrying WHY it was refused.

        Called instead of ``write_chunk`` when a live (ROI-intersecting) chunk has no valid pixels.
        The marker's PRESENCE lets assembly-only runs distinguish a legitimate skip from a
        silently-failed chunk; its CONTENT is the per-shard registry.

        The content is load-bearing because a bare marker cannot tell a thin-depth refusal from no
        coverage at all. The dataset computes three refusal reasons per strip and keeps them apart —
        no optical input, too little of it, no radar — and the actor sums them over the chunk. With
        only an "optical skips" count surviving, 43 of 40S's 58 live shards were named for the wrong
        cause on 2026-08-18 (they were refused for having no RADAR), indistinguishable from land
        never imaged. A published cell is write-once and the mosaic it derives from is deleted when
        the cell lands, so a reason not recorded here is not recoverable later.

        ``record`` is written as JSON. ``None``, and an unreadable or empty marker, stays legal and
        reads back as "no reason recorded" — a marker from an older run is not an error, see
        :func:`read_skip_records`.
        """
        path = self._skip_marker_path(run_id, chunk)
        fs = _fs_for(path)
        # A run whose FIRST artifact is a skip marker has no staging dir yet on directory-backed
        # filesystems (write_chunk's to_zarr creates it as a side effect; a bare open() does not).
        # No-op on object stores.
        fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
        # Drop any staged zarr for this chunk and its completion marker first. Both can only be
        # crash or stale artifacts, since the chunk is skipping, and leaving the pair makes
        # verify_staged_completeness raise "BOTH a staged zarr and a skip marker" on every retry
        # under the stable run_id, wedging the cell until someone deletes it by hand. The .done
        # goes FIRST so an interruption here cannot leave one vouching for a .zarr already gone.
        for stale in (self._done_marker_path(run_id, chunk), self._staging_path(run_id, chunk)):
            with contextlib.suppress(FileNotFoundError):
                fs.rm(stale, recursive=True)
        # THE MARKER'S PRESENCE IS LOAD-BEARING; ITS CONTENT IS NOT. `verify_staged_completeness`
        # tells a legitimate skip from a crashed worker by this file existing, so a record that
        # cannot be serialised must cost the RECORD, never the marker: losing the reason degrades
        # provenance, while losing the marker turns a benign skip into a failed chunk and wedges
        # the cell on every retry. An un-cast numpy scalar reaching `json.dumps` is how that
        # happens.
        body = b""
        if record is not None:
            try:
                # Sorted keys and a trailing newline: read by eye during an investigation at least
                # as often as by the summariser.
                body = json.dumps(record, sort_keys=True, indent=2).encode() + b"\n"
            except (TypeError, ValueError):
                logger.exception("Chunk %s: skip record could not be serialised; writing a bare marker", chunk.label)
        with fs.open(path, "wb") as f:
            f.write(body)
        logger.info("Wrote skip marker for %s to %s", chunk.label, path)
        return path

    def write_chunk(
        self,
        chunk: ChunkSpec,
        embeddings: np.ndarray,
        run_id: str,
        scales: np.ndarray,
        obs_counts: Mapping[str, np.ndarray | None] | None = None,
        month_covered: Mapping[str, np.ndarray | None] | None = None,
        coverage: Mapping[str, Any] | None = None,
        *,
        stack: Mapping[str, str | None],
        planes: SourcePlanes | None = None,
        pixels: np.ndarray | None = None,
    ) -> str:
        """Write one chunk's embeddings to a staged intermediate (non-Icechunk) Zarr store.

        Creates an xarray Dataset with an ``embeddings`` variable, a ``scales`` variable, and
        any supplied observation counts.

        Records completion **after** the store is fully written — the ``staged_complete`` in-store
        attribute, then the ``<label>.done`` sibling marker (:meth:`_done_marker_path`) — so an
        interrupted upload leaves a tile resume re-infers, rather than one assembly trusts with
        fill-valued holes.

        Args:
            chunk: Chunk specification.
            embeddings: Array of shape (H, W, embedding_dim), float32 or int8.
            run_id: Unique run identifier.
            scales: Per-pixel float32 scale factors of shape (H, W), used to dequantize int8
                embeddings.
            month_covered: Optional dict of month-mask variable names to (12, H, W) bool arrays —
                which calendar months each pixel was seen in per sensor, month 0 = January. Keys
                from ``MONTH_COVERED_VARS``. Staged transposed to (H, W, month) so each lands in
                its destination's axis order and assembly writes it without reordering.
            obs_counts: Optional dict of obs count variable names to (H, W) uint16 arrays. Keys
                from ``OBS_COUNT_VARS``.
            coverage: This chunk's coverage record (``actors._coverage_record``), persisted as a
                tile attribute so it OUTLIVES THE PROCESS THAT MEASURED IT. A refused chunk writes
                the same record into its skip marker, which is why every wholly-refused tile in the
                published registry carries measurements while only half the embedded ones do: the
                embedded path returned its record in the actor's result and a resumed leg never
                sees it. Written with ``staged_complete`` and therefore before ``.done``, so the
                marker keeps vouching for a tile whose attributes are already set.
            stack: What computed *embeddings* (:data:`~tessera_embeddings.storage.conventions.STACK_ATTR`),
                from the process that ran the model. A run's first write records it as the run's
                (:meth:`_join_run`); a tile carries no record of its own.
            planes: The shard's provenance planes (``inference/provenance.py``), ranked and staged
                beside the embeddings, with their ``shard_dates`` summary as the ``provenance``
                attribute, written before ``staged_complete`` like ``coverage``.
            pixels: For a holes update, the pixels this run embedded: the planes are cut to them and
                they are staged as the update's ``update_pixels`` mask.

        Returns:
            Path to the staged Zarr store.
        """
        expected_shape = (chunk.height, chunk.width, self.embedding_dim)
        if embeddings.shape != expected_shape:
            msg = f"Expected shape {expected_shape}, got {embeddings.shape}"
            raise ValueError(msg)
        self._join_run(run_id, stack)

        path = self._staging_path(run_id, chunk)
        # Sub-chunk staged files at inner-chunk size, full band (ADR-008 D2: the band axis is
        # never split). A staged 2048-px tile is then exactly the 8x8 inner-chunk grid of the shard
        # it becomes, so assembly's banded y-slice reads stay aligned to whole staged pieces.
        staged_chunks_2d = (min(INNER_PX, chunk.height), min(INNER_PX, chunk.width))
        # Band-first is a transposed VIEW of the actor's (y, x, band) buffer, written on the writer
        # thread: no copy of the whole tile and no GPU time (ADR 031 §3).
        if self.band_first:
            band_dims, order = ["band", "northing", "easting"], (2, 0, 1)
            staged_chunks = (self.embedding_dim, *staged_chunks_2d)
        else:
            band_dims, order = ["northing", "easting", "band"], (0, 1, 2)
            staged_chunks = (*staged_chunks_2d, self.embedding_dim)

        data_vars: StagedVars = {
            "embeddings": (band_dims, embeddings.transpose(order)),
        }
        encoding: dict[str, dict] = {
            "embeddings": {
                "chunks": staged_chunks,
                "compressors": None,
            },
        }

        expected_scale_shape = (chunk.height, chunk.width)
        if scales.shape != expected_scale_shape:
            msg = f"Expected scale shape {expected_scale_shape}, got {scales.shape}"
            raise ValueError(msg)
        data_vars["scales"] = (["northing", "easting"], scales)
        encoding["scales"] = {
            "chunks": staged_chunks_2d,
            "compressors": None,
        }

        if obs_counts is not None:
            expected_2d = (chunk.height, chunk.width)
            for var_name in OBS_COUNT_VARS:
                arr = obs_counts.get(var_name)
                if arr is not None:
                    if arr.shape != expected_2d:
                        msg = f"Expected {var_name} shape {expected_2d}, got {arr.shape}"
                        raise ValueError(msg)
                    data_vars[var_name] = (["northing", "easting"], arr)
                    encoding[var_name] = {"chunks": staged_chunks_2d, "compressors": None}

        self._stage_month_masks(data_vars, encoding, month_covered, chunk, staged_chunks_2d)

        ds = xr.Dataset(
            data_vars,
            coords={
                "northing": np.arange(chunk.y_start, chunk.y_stop),
                "easting": np.arange(chunk.x_start, chunk.x_stop),
                "band": np.arange(self.embedding_dim),
            },
        )

        # Retract the previous attempt's completion marker BEFORE overwriting the tile: to_zarr
        # replaces the tile in place, so an older marker keeps vouching for it throughout the
        # rewrite and a listing taken in that window calls an incomplete tile complete. Retracting
        # first makes the window read as interrupted, which is the truth. No-op on a first write.
        #
        # The SKIP marker goes too, for a different reason: a chunk that skipped on an earlier
        # attempt and produces pixels on this one would carry both, and verification reads that
        # pair as an inconsistent artifact and refuses to assemble — repeating on every retry under
        # the stable, input-fingerprinted run_id until someone deletes the marker by hand.
        # `write_skip_marker` clears a stale tile in the opposite direction; whichever outcome a
        # chunk reaches, it leaves no trace of the other.
        done_path = self._done_marker_path(run_id, chunk)
        done_fs = _fs_for(done_path)
        for stale in (done_path, self._skip_marker_path(run_id, chunk)):
            with contextlib.suppress(FileNotFoundError):
                done_fs.rm(stale)
        # And the COVERAGE-ONLY tile of a previous refusal, the third artifact under this rule. It
        # carries real counts, so a stale one beside a successful write measures a footprint this
        # attempt has just replaced. Recursive — it is a directory, not a marker.
        with contextlib.suppress(FileNotFoundError):
            done_fs.rm(self._coverage_path(run_id, chunk), recursive=True)

        # The same S3 client config the staged READS use: the write is the larger and more
        # failure-prone of the two, since it uploads the tile.
        ds.to_zarr(path, mode="w", encoding=encoding, storage_options=_staged_storage_options(path))
        # --- Completion markers, written LAST, in SEPARATE ops after to_zarr returns. to_zarr can
        # create every array's metadata before all its chunk objects, so a crash mid-write leaves a
        # tile with correct vars/shape/dtype but MISSING chunks (read back as fill, not as an
        # error). Completeness is therefore its own signal, recorded twice for two consumers:
        #
        #   1. `staged_complete` in-store attribute — free for a reader that already has the group
        #      open (assembly's per-tile reads), and the only signal reflecting the tile as it is
        #      NOW rather than as the last listing saw it (see _open_staged_tile).
        #   2. `<label>.done` sibling object — visible in the staging prefix LISTING, so
        #      verification and the resume scan classify a whole run from one listing.
        #
        # ORDER MATTERS and is the invariant both checks rely on: .done last, so `.done present`
        # implies `attribute set` implies `to_zarr returned`. A crash anywhere earlier leaves a tile
        # the listing reports as interrupted, which the resume scan re-infers (mode="w" overwrites).
        marker = zarr.open_group(path, mode="a", storage_options=_staged_storage_options(path))
        if planes:
            stage_planes(marker, planes, pixels)
        if coverage is not None:
            # BEFORE `staged_complete`, so the completeness flag keeps meaning "everything this
            # tile carries is written". A reader gated on it can then take the record's absence as
            # "this fill did not measure one" rather than "it may not have landed yet".
            marker.attrs["coverage"] = dict(coverage)
        marker.attrs["staged_complete"] = True
        with done_fs.open(done_path, "wb") as f:
            f.write(b"")
        logger.info("Wrote %s to %s", chunk.label, path)
        return path

    def detect_staged_chunk_size(self, run_id: str) -> int:
        """Detect the inference chunk_size from staged Zarrs.

        Opens the first available staged chunk and returns ``max(height, width)`` from its shape,
        recovering the ``chunk_size`` used during inference so an assembly-only or resume run can
        re-enumerate the chunk grid. Uses :meth:`_list_staged_labels` rather than assuming
        ``chunk_0_0`` exists — a sparse ROI may not have staged that chunk.

        Args:
            run_id: Run identifier whose staged chunks to inspect.

        Returns:
            The chunk_size (pixels) used during inference.

        Raises:
            AllChunksSkippedError: If the run exists but every chunk skipped.
            FileNotFoundError: If the run has no staged chunks and no skip markers.
        """
        labels = self._list_staged_labels(run_id)
        if not labels:
            if skipped := self._list_skip_marker_labels(run_id):
                # A real run in which every chunk skipped. ASK THE MARKERS what grid they were
                # produced on before giving up: they record it precisely because there is no tile
                # to measure, and falling back to the CURRENT configured size re-enumerates the
                # grid under different labels — after which verification calls the valid old
                # markers unexpected and its own new labels missing, defeating the all-skipped
                # assembly path. The configured side has changed before (2000 -> 2048), so this is
                # not hypothetical for older runs.
                records, _unreadable = read_skip_records(self.staging_base, run_id, skipped)
                sides = {int(r["chunk_side_px"]) for r in records.values() if isinstance(r.get("chunk_side_px"), int)}
                if len(sides) == 1:
                    return sides.pop()
                # Either no marker records the grid, or they disagree — a heterogeneous stage no
                # single size describes. Both are "unknown", leaving the caller's configured size.
                raise AllChunksSkippedError(run_id)
            # A run_id matching nothing at all still raises, so a typo cannot become a silent re-run.
            raise FileNotFoundError(f"No staged chunks found for run '{run_id}' under {self.staging_base}")
        path = f"{self.staging_base}/{run_id}/{labels[0]}.zarr"
        try:
            group = zarr.open_group(path, mode="r", storage_options=_staged_storage_options(path))
        except Exception as exc:
            raise FileNotFoundError(f"Cannot open {path}: {exc}") from exc
        arr: zarr.Array = group["scales"]  # ty: ignore[invalid-assignment]
        h, w = arr.shape
        return max(h, w)

    def verify_staged_completeness(
        self,
        run_id: str,
        expected_chunks: list[ChunkSpec],
        log: logging.Logger | logging.LoggerAdapter[logging.Logger] | None = None,
    ) -> set[str]:
        """Verify all expected chunks have either a completed staged zarr or a skip marker.

        Returns the labels with completed staged zarrs — an empty set means every live chunk
        resolved to a skip marker — so callers need not re-LIST the staging prefix to learn what
        verification already read.

        A live (ROI-intersecting) chunk resolves two ways: inference produced embeddings (a staged
        zarr whose ``.done`` marker confirms the many-object write finished, see
        :meth:`_done_marker_path`), or every pixel failed the validity filter (skip marker). A live
        chunk with neither — including one left half-written by a crash — is a silent failure and
        must stop assembly rather than produce output indistinguishable from a legitimate skip.

        Interrupted tiles are their own category, not folded into "missing", because reaching
        assembly is what makes them anomalous: the resume scan re-infers an interrupted tile, so
        one surviving to here means inference never ran (an assembly-only run) or crashed the same
        way twice, and the remedy differs from a chunk never attempted.

        Args:
            run_id: Run identifier (locates the staging directory).
            expected_chunks: Chunks expected to resolve, i.e. ROI-intersecting ones.
                Non-intersecting chunks are filled at assembly time and must not be passed here.
            log: Optional logger.

        Raises:
            IncompleteStageError: If any live chunk has neither a completed staged zarr nor a skip
                marker, or if extra labels match no expected chunk.
        """
        _log = log or logger
        listing = self._list_staged(run_id)
        staged, skipped = set(listing.complete), set(listing.skipped)
        resolved = staged | skipped
        expected = {c.label for c in expected_chunks}

        # A skip marker resolves the chunk on its own, so a leftover half-written pair beside one
        # is inert (write_skip_marker clears both, but a crash between the removals leaves one).
        interrupted = set(listing.interrupted) - resolved
        missing = expected - resolved - interrupted
        extra = (resolved | interrupted) - expected
        both = staged & skipped

        if missing or extra or both or interrupted:
            parts = [f"Staged chunks for run '{run_id}' do not match the expected chunk grid."]
            parts.append(f"Expected {len(expected)} chunks, found {len(staged)} staged + {len(skipped)} skipped.")
            if missing:
                sample = sorted(missing)[:10]
                parts.append(
                    f"{len(missing)} missing (neither zarr nor skip marker): "
                    f"{sample}{'...' if len(missing) > 10 else ''}"
                )
            if interrupted:
                sample = sorted(interrupted)[:10]
                parts.append(
                    f"{len(interrupted)} interrupted (staged zarr and .done marker did not both land — a crash "
                    f"mid-write, whose data chunks would read as fill): "
                    f"{sample}{'...' if len(interrupted) > 10 else ''}"
                )
            if extra:
                sample = sorted(extra)[:10]
                parts.append(f"{len(extra)} unexpected: {sample}{'...' if len(extra) > 10 else ''}")
            if both:
                sample = sorted(both)[:10]
                parts.append(
                    f"{len(both)} chunks have BOTH a staged zarr and a skip marker: "
                    f"{sample}{'...' if len(both) > 10 else ''}"
                )
            raise IncompleteStageError("\n".join(parts))

        _log.info(
            "Staged completeness verified: %d staged + %d skipped = %d/%d live chunks resolved",
            len(staged),
            len(skipped),
            len(resolved),
            len(expected),
        )
        return staged

    def _list_run_names(self, run_id: str) -> list[str]:
        """One listing of the run's staging directory, as bare entry names.

        The single owner of the staging LIST — a full prefix scan, ~15k objects at zone scale, so
        callers derive everything from one pass.
        """
        staging_dir = f"{self.staging_base}/{run_id}"
        fs = _fs_for(staging_dir)
        try:
            # refresh=True forces a fresh S3 LIST rather than the cached dir listing: staged
            # artifacts are written by Ray actor processes, not the flow runner, so the runner's
            # fsspec dircache is never invalidated and would return an earlier ls()'s snapshot.
            entries = fs.ls(staging_dir, detail=False, refresh=True)
        except FileNotFoundError:
            return []
        # Sorted: fs.ls order is backend-dependent (S3 lexicographic, local filesystems
        # arbitrary) and downstream probes take labels[0].
        return sorted(entry.rstrip("/").rsplit("/", 1)[-1] for entry in entries)

    def _join_run(self, run_id: str, stack: Mapping[str, str | None]) -> None:
        """Record *stack* as the run's, refusing a run that another stack already holds.

        One run is computed by one stack, so a tile carries no record of its own. The run's first
        write creates ``_stack.json`` exclusively (a conditional PUT on S3, ``O_EXCL`` on a local
        disk) and every later write reads it back, so a worker on another stack stops before staging
        anything and leaves nothing behind.
        """
        path = f"{self.staging_base}/{run_id}/{_STACK_FILE}"
        fs = _fs_for(path)
        fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
        try:
            with fs.open(path, "xb") as f:
                f.write(json.dumps(dict(stack), sort_keys=True).encode())
            return
        except FileExistsError:
            recorded = self._read_stack(path)
        if recorded != dict(stack):
            raise ValueError(
                f"Staging run {run_id} was computed by {recorded}, and this process runs {dict(stack)}. "
                "One run is computed by one stack; run it on one."
            )

    @staticmethod
    def _read_stack(path: str) -> dict[str, str | None]:
        """Read a run's stack record, waiting out a local writer that created it but has not written it."""
        fs = _fs_for(path)
        for _ in range(50):
            with contextlib.suppress(ValueError):
                return cast("dict[str, str | None]", json.loads(fs.cat_file(path)))
            time.sleep(0.02)
        raise ValueError(f"{path} holds no stack record")

    def run_stack(self, run_id: str) -> dict[str, str | None]:
        """The one stack a staging run was computed by, refusing a run that records none."""
        path = f"{self.staging_base}/{run_id}/{_STACK_FILE}"
        try:
            return self._read_stack(path)
        except FileNotFoundError:
            raise ValueError(
                f"Staging run {run_id} records no stack, so no worker staged it: re-infer it with a "
                "fresh force_staging_restage token, or by deleting the staging prefix."
            ) from None

    def _list_staged(self, run_id: str) -> StagedListing:
        """Classify every artifact of a run from one staging LIST.

        The single place the three-way split is derived, so verification and the resume scan can
        never disagree about what a run staged. See :class:`StagedListing` for what each bucket
        means and :meth:`_done_marker_path` for why completeness is its own signal.
        """
        names = self._list_run_names(run_id)
        # The coverage-only tile of a REFUSED chunk must be excluded FIRST: it ends in ".zarr", so
        # the match below would take "<label>.coverage" for a chunk label of its own, find no
        # ".done" beside it, and report every refused chunk as an interrupted write.
        staged = {n.removesuffix(".zarr") for n in names if n.endswith(".zarr") and not n.endswith(_COVERAGE_SUFFIX)}
        done = {n.removesuffix(".done") for n in names if n.endswith(".done")}
        skipped = sorted(n.removesuffix(".skipped") for n in names if n.endswith(".skipped"))
        # Symmetric difference, not `staged - done`: a .done whose .zarr is absent is equally a
        # half-landed pair (interrupted cleanup, or a marker outliving its tile) with the same
        # remedy — re-infer, which rewrites both.
        return StagedListing(
            complete=sorted(staged & done),
            interrupted=sorted(staged ^ done),
            skipped=skipped,
        )

    def _list_staged_labels(self, run_id: str) -> list[str]:
        """List chunk labels whose staged write COMPLETED in the run directory.

        Keyed on the ``.done`` completion marker, not the ``.zarr`` directory: a ``.zarr`` without
        its marker is an interrupted write, excluded so resume re-runs it rather than assembling
        its partial, fill-valued contents. See :meth:`_done_marker_path`.

        Returns:
            List of chunk label strings (e.g. ``["chunk_0_0", "chunk_0_1"]``).
            Empty list if the staging directory doesn't exist.
        """
        return self._list_staged(run_id).complete

    def _list_skip_marker_labels(self, run_id: str) -> list[str]:
        """List chunk labels that have skip markers in the run directory."""
        return self._list_staged(run_id).skipped

    def _validate_staged_chunk(
        self,
        run_id: str,
        chunk: ChunkSpec,
        required_vars: list[str],
    ) -> tuple[str, str] | None:
        """Validate a single staged chunk Zarr.

        Returns ``None`` if the tile is complete and valid, else ``(kind, reason)``:

        - ``("incomplete", ...)`` — a crash artifact: genuinely absent (``FileNotFoundError``), or
          rejected by :func:`_open_staged_tile` because its write never finished. The caller
          RE-INFERS it (``write_chunk``'s ``mode="w"`` overwrites) rather than raising, because
          under the stable input-fingerprinted run_id a raise would wedge every retry on the same
          partial artifact. This is the one caller for which an unfinished tile is the expected
          input rather than an anomaly, hence catching what the shared opener raises.
        - ``("invalid", ...)`` — a COMPLETE tile that is structurally wrong (missing var, shape or
          dtype). The caller raises: a real anomaly such as a stale wrong-grid store, not a
          resumable crash.

        Any OTHER open error (auth, throttling, transient network, corrupt metadata) propagates —
        a transient read failure must not silently re-infer a valid completed tile.
        """
        path = self._staging_path(run_id, chunk)
        try:
            group = _open_staged_tile(path)
        except FileNotFoundError:
            # Genuinely gone (partial or removed) — self-heal by re-inference. Other open errors
            # propagate: see the docstring.
            return ("incomplete", "staged zarr not found (partial or removed) — re-infer")
        except IncompleteStageError as exc:
            return ("incomplete", str(exc))
        for var in required_vars:
            if var not in group:
                return ("invalid", f"missing variable '{var}'")
            arr: zarr.Array = group[var]  # ty: ignore[invalid-assignment]
            # scales is a 2-D per-pixel factor (H, W); embeddings carries the band dim, in
            # the order the tile's own axis names give, so either staged band order validates.
            size = {"Y": chunk.height, "X": chunk.width, "band": self.embedding_dim}
            expected_shape = tuple(size[role] for role in axis_roles(dims_of(arr)))
            if arr.shape != expected_shape:
                return ("invalid", f"'{var}' shape {arr.shape} != expected {expected_shape}")
            expected_dtype = np.int8 if var == "embeddings" else np.float32
            if arr.dtype != expected_dtype:
                return ("invalid", f"'{var}' dtype {arr.dtype} != expected {expected_dtype}")
        return None

    def scan_existing_staged_chunks(
        self,
        run_id: str,
        chunks: list[ChunkSpec],
        *,
        log: logging.Logger | logging.LoggerAdapter[logging.Logger] | None = None,
    ) -> set[str]:
        """Scan staging for already-written chunks, validate each, return valid labels.

        Args:
            run_id: Run identifier (locates the staging directory).
            chunks: Full list of chunk specs for this ROI.
            log: Optional logger.

        Returns:
            Set of ``chunk.label`` strings already staged and valid. Use
            :meth:`scan_existing_staged_artifacts` to learn WHICH of those came from skip markers.

        Raises:
            RuntimeError: If any staged Zarrs are invalid, listing every invalid path so they can
                be removed before retrying.
        """
        return self.scan_existing_staged_artifacts(run_id, chunks, log=log).done

    def scan_existing_staged_artifacts(
        self,
        run_id: str,
        chunks: list[ChunkSpec],
        *,
        log: logging.Logger | logging.LoggerAdapter[logging.Logger] | None = None,
    ) -> StagedResume:
        """:meth:`scan_existing_staged_chunks`, keeping skip markers distinguishable.

        Both artifact kinds mean "do not re-infer this tile", which is why the set-returning form
        merges them, but they are different OUTCOMES: a staged zarr produced pixels, a skip marker
        recorded that the tile had none. A resumed zone reporting its skips as successes misstates
        what the run did.
        """
        _log = log or logger
        listing = self._list_staged(run_id)
        staged_labels = listing.complete
        skip_marker_labels = set(listing.skipped)
        if not staged_labels and not skip_marker_labels and not listing.interrupted:
            _log.info("No staged chunks or skip markers found for run %s — starting fresh", run_id)
            return StagedResume(done=set(), skipped=set())

        _log.info(
            "Found %d completed staged chunk Zarrs and %d skip markers — validating",
            len(staged_labels),
            len(skip_marker_labels),
        )
        if listing.interrupted:
            # Not an error — this is what resume exists for. They are absent from `done`, so
            # run_inference re-runs them (mode="w" overwrites the partial). Logged because a tile
            # appearing here run after run means the crash is reproducible, not incidental.
            _log.warning(
                "%d staged tile(s) are interrupted (staged zarr and .done marker did not both land) — "
                "re-inferring: %s%s",
                len(listing.interrupted),
                listing.interrupted[:10],
                "..." if len(listing.interrupted) > 10 else "",
            )

        chunk_by_label = {c.label: c for c in chunks}
        # `scales` is mandatory (dequantization needs it) and staged Zarr writes are NOT atomic
        # across arrays, so a crash mid-write_chunk can leave an embeddings-only tile. Requiring
        # scales rejects that up front; otherwise the resume scan counts it valid, run_inference
        # skips it, and the fill fails permanently at assembly on every retry.
        required_vars = ["embeddings", "scales"]
        valid: set[str] = set()
        invalid_paths: list[tuple[str, str]] = []

        def check(label: str) -> tuple[str, str] | None:
            chunk = chunk_by_label.get(label)
            if chunk is None:
                return ("invalid", "no matching ChunkSpec (stale chunk from a different grid?)")
            return self._validate_staged_chunk(run_id, chunk, required_vars)

        # Each check is a few serial metadata GETs, so a dense zone-year validated one tile at a
        # time leaves the GPUs idle for minutes. `pool.map` yields in label order, so the verdicts,
        # warnings and the error listing below are exactly those of a serial loop.
        pool = ThreadPoolExecutor(max_workers=_STAGED_READ_WORKERS)
        try:
            results = list(pool.map(check, staged_labels))
        finally:  # a read error the check lets through stops the scan, as the serial loop did
            pool.shutdown(cancel_futures=True)
        for label, result in zip(staged_labels, results, strict=True):
            if result is None:
                valid.add(label)
            elif result[0] == "incomplete":
                # A crash artifact: EXCLUDE it so run_inference regenerates it (mode="w"
                # overwrites). Do NOT raise — under the stable, input-fingerprinted run_id a raise
                # re-fires on the same artifact every retry and wedges the cell.
                _log.warning("Staged tile %s is incomplete (%s) — will re-infer (overwrite)", label, result[1])
            else:  # "invalid" — a COMPLETE tile that is structurally wrong: needs attention.
                invalid_paths.append((f"{label}.zarr", result[1]))

        for label in skip_marker_labels:
            if label not in chunk_by_label:
                invalid_paths.append((f"{label}.skipped", "skip marker has no matching ChunkSpec"))
                continue
            if label in valid:
                invalid_paths.append((f"{label}.skipped", "chunk has BOTH a staged zarr and a skip marker"))
                continue
            valid.add(label)

        if invalid_paths:
            details = "\n".join(
                f"  {self.staging_base}/{run_id}/{suffix} — {reason}" for suffix, reason in invalid_paths
            )
            msg = (
                f"{len(invalid_paths)} invalid staged chunk artifact(s) found. Remove them before retrying:\n{details}"
            )
            raise RuntimeError(msg)

        _log.info(
            "Validated %d existing artifacts (%d zarrs + %d skip markers) — will skip during inference",
            len(valid),
            len(valid & set(staged_labels)),
            len(valid & skip_marker_labels),
        )
        return StagedResume(done=valid, skipped=valid & skip_marker_labels)

    def _staged_vars_present(self, run_id: str, chunks: list[ChunkSpec], var_names: tuple[str, ...]) -> set[str]:
        """Which of *var_names* exist in the staged Zarrs — checked across EVERY tile.

        A sampled probe, even first+last, can miss a tile that alone carries an obs-count
        variable and silently drop it from the whole output. So every staged chunk is opened and
        must agree on the optional-variable set; any disagreement is a hard stop. Callers must
        pass only chunks that have staged files. Costs one metadata open per tile, and the band
        fill re-opens them for data — acceptable on the single-ROI path.
        """
        present: set[str] | None = None
        first_label: str | None = None
        for chunk in chunks:
            path = self._staging_path(run_id, chunk)
            try:
                # Rejects a crash-partial tile before the schema commit — the same check the band
                # fill makes on read, but cheaper than failing part-way through a created store.
                group = _open_staged_tile(path)
            except FileNotFoundError as exc:  # GroupNotFoundError subclasses this
                # A silent empty set here would drop every obs-count variable from the output; a
                # chunk that should exist but cannot be opened is a partial stage and must be loud.
                raise IncompleteStageError(f"Cannot open staged chunk {path}: {exc}") from exc
            found = {v for v in var_names if v in group}
            if present is None:
                present, first_label = found, chunk.label
            elif found != present:
                raise IncompleteStageError(
                    f"Heterogeneous staged run {run_id}: chunk {first_label} has optional vars {sorted(present)} "
                    f"but chunk {chunk.label} has {sorted(found)} — re-stage with a single inference config."
                )
        return present or set()

    def _create_schema(
        self,
        root: zarr.Group,
        layout: StoreLayout,
        variables: Iterable[str],
        total_y: int,
        total_x: int,
        time_date: np.datetime64,
        spatial: SpatialCoords | None,
    ) -> None:
        """Create the output arrays (schema only, no chunk data) and coordinates.

        Geometry comes from the :class:`StoreLayout` preset — the single source of truth, shared
        with the global store's seeder — not from the staged files, so the on-disk output is
        identical however inference tiled the mosaic. Cost is independent of extent, since no
        pixels are written. A layout with a level group puts the arrays and coordinates in it
        (ADR 031 §1); the store's attrs stay on *root*.
        """
        variables = list(variables)
        y, x = layout.spatial_dims
        sizes = {"time": 1, y: total_y, x: total_x, "band": self.embedding_dim, "month": MONTHS_IN_YEAR}
        root = root.require_group(layout.level) if layout.level else root
        create_layout_arrays(root, layout, variables, sizes)
        coords: dict[str, np.ndarray] = {
            "time": np.asarray([time_date], dtype="datetime64[ns]"),
            y: spatial.northing if spatial else np.arange(total_y),
            x: spatial.easting if spatial else np.arange(total_x),
            "band": np.arange(self.embedding_dim),
        }
        if any(var in variables for var in MONTH_COVERED_VARS):
            # Only when an array using the axis is created: a bare `month` coordinate in a store
            # with no month dimension surprises readers. All three sensors share the axis, so it is
            # written once. 1..12, so `cov.sel(month=7)` means July rather than the eighth index,
            # mirroring the global store's seeder.
            coords["month"] = np.asarray(MONTH_COORD, dtype="int16")
        _write_coord_arrays(root, coords)

    def _prepare_time_slot(
        self,
        root: zarr.Group,
        session: icechunk.Session,
        *,
        fresh: bool,
        run: _AssemblyRun,
        _log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    ) -> tuple[int, bool]:
        """Ready the work branch's store for this run's timestep: ``(time_index, overwrite)``.

        A fresh store gets its schema. An existing one is checked against this run (manifest,
        model stack, grid), gains any variable it lacks, and either reuses the timestep's slot
        (``overwrite``, resetting variables this run does not write) or extends the time axis.
        """
        overwrite = False
        if fresh:
            self._create_schema(root, run.layout, run.variables, run.total_y, run.total_x, run.time_date, run.spatial)
            traced_commit(session, f"Run {run.run_id}: create schema ({run.layout.name})")
            time_index = 0
            _log.info("Created %s with layout %s", run.output_path, run.layout.name)
        else:
            if run.manifest:
                run.manifest.validate_against(extract_manifest(root.attrs), run.output_path)
            # A CROSS-FAMILY APPEND, refused here rather than discovered later. The manifest
            # check above cannot catch it: it compares the checkpoint filename STEM, which two
            # families can share, and is skipped ENTIRELY for a legacy store with no `_manifest`.
            # Past both, the attrs write at the end of this method restamps `geoemb:model` for the
            # WHOLE store. Shared with the pre-flight so the two doors cannot disagree.
            if run.stack is not None:
                assert_stack_matches(root.attrs, run.stack, where=run.output_path)
            else:
                assert_model_matches(root.attrs, run.model_version, run.checkpoint_id, where=run.output_path)

            assert_on_store_grid(
                root,
                run.spatial,
                total_y=run.total_y,
                total_x=run.total_x,
                embedding_dim=self.embedding_dim,
                where=run.output_path,
            )
            # Variables staged by this run but absent from the store (a store created before obs
            # counts) are created schema-only at the current time extent; prior timesteps read back as
            # the layout fill. In the store's level group, if it has one.
            arrays = level0(root)
            missing = [v for v in run.variables if v not in arrays]
            if missing:
                nt = cast(zarr.Array, arrays["time"]).shape[0]
                y, x = run.layout.spatial_dims
                sizes = {
                    "time": nt,
                    y: run.total_y,
                    x: run.total_x,
                    "band": self.embedding_dim,
                    "month": MONTHS_IN_YEAR,
                }
                create_layout_arrays(arrays, _layout_matching_store(arrays, run.layout, missing), missing, sizes)
                if any(var in missing for var in MONTH_COVERED_VARS) and "month" not in arrays:
                    # The axis this array introduces to a store that predates it; without the
                    # coordinate a reader gets a positional month axis and must know it is 0-based
                    # (see `_create_schema`).
                    _write_coord_arrays(arrays, {"month": np.asarray(MONTH_COORD, dtype="int16")})
                _log.info(
                    "Created missing variable(s) %s in %s from layout %s", missing, run.output_path, run.layout.name
                )
            time_index_found = time_index_of(arrays, run.time_date)
            if time_index_found is not None:
                time_index = time_index_found
                overwrite = True
                # A time-dependent array the store carries but THIS run does not write — a store
                # seeded with embedding_std now filled with std off, or the other S1 orbit's obs
                # count on a single-orbit fill — would keep its PRIOR values at this timestep while
                # embeddings/scales are overwritten: stale metadata describing data that no longer
                # exists. Reset those slices to fill so the timestep is internally consistent.
                untouched = [
                    name
                    for name, arr in arrays.arrays()
                    if name != "time" and name not in run.variables and dims_of(arr)[:1] == ("time",)
                ]
                for name in untouched:
                    arr = cast(zarr.Array, arrays[name])
                    arr[time_index] = arr.fill_value if arr.fill_value is not None else 0
                # Newly created vars and the untouched-reset must be committed before the Phase 2
                # fork, which opens a fresh session.
                if missing or untouched:
                    parts = ([f"add {missing}"] if missing else []) + (
                        [f"reset untouched {untouched}"] if untouched else []
                    )
                    traced_commit(session, f"Run {run.run_id}: overwrite {run.time_date} — {'; '.join(parts)}")
                _log.warning(
                    "Time %s already exists at index %d in %s — overwriting in place "
                    "(live positions rewritten, skip-marked footprints reset to fill%s)",
                    run.time_date,
                    time_index,
                    run.output_path,
                    f"; untouched vars reset to fill: {untouched}" if untouched else "",
                )
            else:
                time_index = _extend_time_axis(arrays, run.time_date)
                traced_commit(
                    session,
                    f"Run {run.run_id}: extend time axis to {run.time_date}"
                    + (f" (adding variables {missing})" if missing else ""),
                )
                _log.info("Extended %s time axis to index %d (%s)", run.output_path, time_index, run.time_date)
        return time_index, overwrite

    def _band_payloads(
        self,
        run: _AssemblyRun,
        live_chunks: list[ChunkSpec],
        clear_chunks: list[ChunkSpec],
        *,
        granularity: int,
        time_index: int,
    ) -> list[dict[str, Any]]:
        """One worker payload per row band holding work: the staged tiles to write, and the
        footprints to reset to fill when overwriting a timestep. Bands are weighted by live tiles,
        so a clustered ROI does not starve most workers.
        """
        unit_weights = [0] * (-(-run.total_y // granularity))
        for c in live_chunks:
            for unit in range(c.y_start // granularity, -(-c.y_stop // granularity)):
                unit_weights[unit] += 1
        bands = _partition_bands(run.total_y, granularity, run.n_workers, weights=unit_weights)
        payloads: list[dict[str, Any]] = []
        for band in bands:
            y0b, y1b = band
            tiles = [(c, self._staging_path(run.run_id, c)) for c in live_chunks if c.y_start < y1b and c.y_stop > y0b]
            clear = [c for c in clear_chunks if c.y_start < y1b and c.y_stop > y0b]
            if tiles or clear:
                payloads.append(
                    {
                        "band": band,
                        "time_index": time_index,
                        "variables": tuple(run.variables),
                        "tiles": tiles,
                        "clear": clear,
                    }
                )
        return payloads

    def assemble(
        self,
        chunks: list[ChunkSpec],
        total_y: int,
        total_x: int,
        run_id: str,
        output_path: str,
        *,
        roi_zarr_path: str,
        run_started_at: datetime.datetime | None = None,
        mosaic_base: str | None = None,
        log: logging.Logger | logging.LoggerAdapter[logging.Logger] | None = None,
        time_window: TimeWindow | None = None,
        tile_id: str | None = None,
        checkpoint_id: str,
        model_version: ModelVersion,
        manifest: EmbeddingManifest | None = None,
        n_workers: int,
        get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
        s3_region: str | None = None,
        layout: StoreLayout | None = None,
    ) -> str:
        """Assemble staged chunk Zarrs into a standalone Icechunk store.

        Raw-zarr fork/merge engine (no Dask): worker processes write staged-tile pixels for
        disjoint, granularity-aligned northing bands straight into the output arrays; the
        coordinator merges the forks, sets root attrs and commits once via
        :func:`~tessera_embeddings.storage.shard_writer.commit_with_rebase`. Emits one
        ``ASSEMBLY_SUMMARY`` record (:func:`_assembly_summary_line`) with the fill's per-worker
        phase timings and counts.

        Create-or-extend semantics on the time axis:

        * fresh store → schema and coords from ``layout`` (the model's preset by default) in a
          first metadata-only commit;
        * existing store, new time value → every time-dimmed array is explicitly resized by one
          step in a first commit;
        * existing store, time value already present → that index is overwritten in place, so a
          crashed assembly's re-run lands on the same index rather than appending a duplicate
          timestep. Live positions are rewritten and **every destination chunk this run does not
          rewrite as live is cleared to fill** — skip-marked footprints AND positions outside this
          run's ROI mask, so no prior run's data survives under a rerun's skip marker or is
          stranded as stale embeddings when the ROI shrinks. A same-date re-assembly with a
          different mask is therefore safe: the timestep is exactly this run's live footprint.

        The fill is always the second, single data commit, so a crash mid-fill leaves only an
        all-fill timestep that the re-run overwrites — provided the re-run lands on the same time
        value. With the default date-derived coordinate (no ``time_window``), retry the same day
        or pass the original ``run_started_at``; otherwise the crashed date's all-fill timestep
        persists as a ghost.

        Inference stages only chunks that intersect the ROI mask and had valid pixels; everything
        else is never written and reads back as the layout's fill (0 for int8, NaN for floats).

        Args:
            chunks: Full chunk grid (both live and non-live).
            total_y: Total mosaic height.
            total_x: Total mosaic width.
            run_id: Run identifier (locates staged files).
            output_path: Final output Icechunk store path.
            roi_zarr_path: Path to the ROI boolean zarr. Assembly re-enumerates live chunks from
                this rather than marshaling the list through Prefect.
            run_started_at: Flow trigger time for the time coordinate; defaults to now, and is
                ignored when *time_window* is given.
            mosaic_base: Base path for the input mosaic stores. When given, the reflectance store
                supplies projected coordinates and CRS.
            log: Optional logger (e.g. Prefect's run logger).
            time_window: When given, the window end month is the time coordinate and window
                metadata lands in dataset attributes.
            tile_id: Sentinel-2 MGRS tile ID for ``proj:`` convention attrs when the mosaic store
                carries no ``crs`` attr.
            checkpoint_id: The checkpoint's filename stem, recorded as the ``checkpoint_id``
                provenance attr (``geoemb:model`` is the public encoder URL, derived separately).
            model_version: The model that produced the staged tiles, selecting the public
                ``geoemb:model`` URL and the cross-model append check. Production callers pass
                the run config's.
            manifest: Typed manifest for append-safety validation. Written on create, validated
                before extending an existing store.
            n_workers: Worker *process* count.
            get_credentials: Optional icechunk credential callback for the output store (see
                ``zarr_store._create_storage``).
            s3_region: Optional S3 region override for the output store.
            layout: Output geometry preset, by default the model's (:func:`layout_for`): v1.1's
                ``SINGLE``, or v2's band-first ``SINGLE_V2`` in level group ``0``. Only new stores
                consult its geometry.

        Returns:
            Path to the assembled output store.
        """
        _log = log or logger
        t0 = time.monotonic()

        # Which chunks have COMPLETED staged zarrs. A chunk that intersects the ROI but skipped
        # during inference has a skip marker instead of a zarr; its footprint stays at fill.
        #
        # The gate runs here, not only in the calling flow, because this method derives its own
        # live set from the ROI mask and is called directly (assembly-only re-runs, tests).
        # Otherwise the only thing between a crash-partial tile and a published timestep of fill
        # would be the per-tile check inside the workers, which fires after the schema commit.
        roi_live_chunks = filter_chunks_by_roi_mask(
            chunks,
            roi_zarr_path,
            storage_options=plain_zarr_storage_options(roi_zarr_path, get_credentials, s3_region),
        )
        staged_labels = self.verify_staged_completeness(run_id, roi_live_chunks, log=_log)
        live_chunks = [c for c in roi_live_chunks if c.label in staged_labels]
        # What computed the run, from its one record, which must be what the caller labels the store
        # with: the run id already varies with the checkpoint, so only a reused id can disagree.
        stack = self.run_stack(run_id) if live_chunks else None
        if stack is not None and (stack["model_version"], stack["checkpoint_id"]) != (
            model_version,
            checkpoint_stem(checkpoint_id),
        ):
            raise ValueError(
                f"Staging run {run_id} was computed by {stack['model_version']} ({stack['checkpoint_id']}), "
                f"and this assembly writes {model_version} ({checkpoint_id}). Assemble it with the config "
                "that staged it."
            )
        # SKIP-MARKED CHUNKS ARE DROPPED HERE AND THEIR COVERAGE ARTIFACTS GO UNREAD — a DELIBERATE
        # asymmetry with the global path, recorded because it reads as an oversight otherwise.
        # Global assembly consumes each skipped chunk's `.coverage.zarr`, so its observation counts
        # and month coverage are real over refused footprints; this path publishes fill there, so a
        # mixed output carries zeros where the global one carries measurements and an all-skipped
        # fresh output can omit the coverage arrays entirely.
        #
        # It stays that way because the consumers differ: those arrays feed the registry a targeted
        # repair campaign ranks from, and only the global path writes that registry. Closing the gap
        # is tracked with the repair-campaign follow-ups (issue #103) — doing it properly means
        # reading the artifacts the way `StagedShardSource._fill_block` does, and this path has no
        # coverage test that would catch getting it wrong.
        if not live_chunks:
            # Every ROI-intersecting chunk skipped (no valid pixels). Publish an all-fill timestep
            # rather than aborting: a create/append writes fill, and a same-date overwrite clears
            # the prior data (skip-marked footprints are reset in Phase 2).
            _log.info(
                "Run %r: all %d ROI chunk(s) skipped — publishing an all-fill timestep to %s",
                run_id,
                len(roi_live_chunks),
                output_path,
            )
        _log.info(
            "Assembling %d chunks (%d live with staged zarr, %d skipped, %d fill) into %s",
            len(chunks),
            len(live_chunks),
            len(roi_live_chunks) - len(live_chunks),
            len(chunks) - len(roi_live_chunks),
            output_path,
        )

        # Validate that total_y/total_x match the actual chunk grid extent.
        actual_y = max(c.y_stop for c in chunks)
        actual_x = max(c.x_stop for c in chunks)
        if actual_y != total_y or actual_x != total_x:
            msg = f"total_y/total_x ({total_y}, {total_x}) doesn't match chunk grid extent ({actual_y}, {actual_x})"
            raise ValueError(msg)

        started = run_started_at or datetime.datetime.now(datetime.UTC)

        # Projected coordinates and CRS from the input reflectance store.
        spatial: SpatialCoords | None = None
        if mosaic_base:
            spatial = read_spatial_coords(mosaic_base, get_credentials=get_credentials, s3_region=s3_region)
            _log.info("Using projected coordinates from %s", mosaic_base)

        if time_window:
            time_date = np.datetime64(time_window.window_end_label, "ns")
        else:
            time_date = np.datetime64(started.date(), "ns")

        # Every carried var is included when the tiles staged it.
        staged_extra = self._staged_vars_present(run_id, live_chunks, CARRIED_VARS)
        variables = [*REQUIRED_VARS, *(v for v in CARRIED_VARS if v in staged_extra)]

        # Time-only, matching the global store (zarr_store.global_store_config) and the rule
        # documented there: split the axis along which a single commit is NARROW. An assemble
        # writes ONE timestep across the whole spatial extent, so time@1 keeps the write off every
        # prior timestep's manifests, while a spatial split would only shard the axis this commit
        # rewrites in full — more manifest objects for the same refs.
        with manifest_split({"time": 1}):
            repo, is_new = open_or_create_repo(
                output_path,
                get_credentials=get_credentials,
                region=s3_region,
                scatter_initial_credentials=True,  # see assemble_global's call site
            )
            # Persist the split on create so a later COLD writer — one opening the store outside
            # this manifest_split block — keeps splitting rather than reverting to O(store)
            # manifest rewrites. Mirrors create_global_repo; only matters for future opens, since
            # forks in THIS session inherit it via the pickled session.
            if is_new:
                repo.save_config()

        # Publish atomically: run the whole schema/extend plus data lifecycle on a private work
        # branch and fast-forward `main` only once the timestep's data has landed. Committing
        # Phase 1 to `main` would advertise a resized array and new time coordinate — or, for a
        # fresh store, an empty schema — BEFORE any worker writes, so a crash in Phase 2/3 would
        # leave `main` serving an all-fill timestep. One writer per single-ROI store (the campaign
        # uses assemble_global), so a fixed branch name is safe; a stale ref from a crashed prior
        # attempt is reset here rather than left to accumulate.
        base_snapshot = repo.lookup_branch("main")
        work_branch = "_assemble-wip"
        if work_branch in repo.list_branches():
            repo.delete_branch(work_branch)
        repo.create_branch(work_branch, base_snapshot)

        # --- Phase 1: schema (create) or time-axis placement (extend) --------
        session = repo.writable_session(work_branch)
        root = zarr.open_group(session.store, mode="a")
        # "time" absent means a created-but-never-seeded repo (a crash between repo creation and
        # the schema commit) — treat as fresh.
        fresh = is_new or "time" not in level0(root)
        layout = _run_layout(layout or layout_for(model_version, single=True), model_version, root, fresh=fresh)
        run = _AssemblyRun(
            run_id=run_id,
            output_path=output_path,
            total_y=total_y,
            total_x=total_x,
            variables=variables,
            time_date=time_date,
            spatial=spatial,
            manifest=manifest,
            stack=stack,
            model_version=model_version,
            checkpoint_id=checkpoint_id,
            n_workers=n_workers,
            layout=layout,
        )
        time_index, overwrite = self._prepare_time_slot(root, session, fresh=fresh, run=run, _log=_log)

        # --- Phase 2: banded parallel fill (fork/merge) -----------------------
        session = repo.writable_session(work_branch)
        granularity = _write_granularity(level0(zarr.open_group(session.store, mode="r")), variables)
        # On a same-date overwrite, clear EVERY destination chunk this run does not write, not
        # just the ROI-live ones it skip-marked: a prior run under a LARGER or shifted ROI may have
        # written real data outside THIS run's ROI, which would survive as stale published
        # embeddings. Clearing the full non-live footprint (scalar fill, elided for already-empty
        # ocean chunks) makes the timestep exactly this run's ROI however the ROI changed.
        clear_chunks = [c for c in chunks if c.label not in {lc.label for lc in live_chunks}] if overwrite else []
        payloads = self._band_payloads(run, live_chunks, clear_chunks, granularity=granularity, time_index=time_index)
        _log.info(
            "Filling %d band(s) (granularity %d px) across %d process(es)",
            len(payloads),
            granularity,
            min(len(payloads), n_workers),
        )
        # No payloads = an all-skipped run with nothing to write or clear; Phase 1's
        # schema/timestep already stands, and run_forked would spawn a zero-worker pool.
        fill: dict[str, Any] = {"workers": [], "wall_s": 0.0, "merge_s": 0.0}
        if payloads:
            # `_log` is the caller's logger (the flow's run logger under Prefect), so the
            # coordinator's progress lines reach the orchestrator too. No catch-up on this path,
            # so no timer and nothing that can wedge; the session comes back unchanged.
            fill = run_forked(session, _fill_band_worker, payloads, unit="band writes", label=tile_id, log=_log)

        # --- Phase 3: root attrs + one data commit ----------------------------
        node = zarr.open_group(session.store, mode="a")
        attrs: dict[str, Any] = {
            "run_id": run_id,
            "total_y": total_y,
            "total_x": total_x,
            "embedding_dim": self.embedding_dim,
            "run_started_at": started.isoformat(),
            "run_completed_at": datetime.datetime.now(datetime.UTC).isoformat(),
        }
        # No CRS without projected coordinates: a reader pairing it with pixel indices would place
        # the raster at the CRS origin.
        conv_attrs = build_convention_attrs(
            tile_id=tile_id if spatial else None,
            epsg_code=spatial.crs if spatial else None,
            total_y=total_y,
            total_x=total_x,
            embedding_dim=self.embedding_dim,
            spatial_dims=layout.spatial_dims,
            y_coords=spatial.northing if spatial else None,
            x_coords=spatial.easting if spatial else None,
            checkpoint_id=checkpoint_id,
            model_version=model_version,
            level=layout.level,
        )
        if conv_attrs:
            attrs.update(conv_attrs)
        if manifest:
            attrs["_manifest"] = manifest.to_dict()
            _log.info("Wrote _manifest to %s", output_path)
        # Write-once: a store's first write records its stack, and no later one replaces it.
        if stack is not None and STACK_ATTR not in node.attrs:
            attrs[STACK_ATTR] = library_stack(stack)
        if time_window:
            # Raw writes never clobber attrs, so prior windows are read straight off the store
            # and merged.
            windows: dict[str, Any] = dict(node.attrs.get("time_windows", {}))
            windows[time_window.window_end_label] = {
                "range": [
                    f"{time_window.window_start[0]}-{time_window.window_start[1]:02d}",
                    f"{time_window.window_end[0]}-{time_window.window_end[1]:02d}",
                ],
            }
            attrs["time_windows"] = windows
            attrs["time_convention"] = "12mo_window_end"
        # Drop retired tessera:* attrs before writing geoemb:. `update` only overwrites the keys
        # it carries, so appending to a store created before the geoemb switch would leave the old
        # keys behind and advertise both conventions. zarr_conventions is replaced wholesale.
        for stale in [k for k in node.attrs if str(k).startswith("tessera:")]:
            del node.attrs[stale]
        node.attrs.update(attrs)
        # Every assemble, not only at creation, so a store created before these attrs gains them.
        stamp_array_conventions(node)

        t_commit = time.monotonic()
        commit_with_rebase(session, f"Run {run_id}: {len(chunks)} chunks assembled")
        commit_s = round(time.monotonic() - t_commit, 3)
        # Atomic publish: fast-forward `main` to the fully-written tip. The guard fails loudly if
        # another writer advanced `main` since we branched (two processes assembling the same ROI
        # store — unsupported). Then drop the work ref; `main` retains the snapshot.
        repo.reset_branch("main", repo.lookup_branch(work_branch), from_snapshot_id=base_snapshot)
        repo.delete_branch(work_branch)
        _log.info(
            "%s",
            _assembly_summary_line(
                run=run_id,
                tiles_staged=len(live_chunks),
                tiles_cleared=len(clear_chunks),
                workers_requested=n_workers,
                workers_used=len(payloads),
                fill_wall_s=fill["wall_s"],
                merge_s=fill["merge_s"],
                commit_s=commit_s,
                total_s=round(time.monotonic() - t0, 3),
                fused_compress_put=True,
                workers=fill["workers"],
                **_sum_worker_stats(fill["workers"]),
            ),
        )
        _log.info("Assembly complete: %s", output_path)
        return output_path

    def _probe_staged_tile(
        self,
        run_id: str,
        label: str,
        node: zarr.Group,
        zone: str,
    ) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
        """Validate one staged tile against the zone: ``(variables to write, their dtypes)``.

        Required vars, dtypes, the variable set, and the exact tile pitch (a truncated half-tile
        must not pass). Every other tile is re-validated by ``StagedShardSource.load`` as it is
        read.
        """
        # `scales` is (time, Y, X) in every layout, so it gives the pitch and extent whatever the band order.
        scales = cast(zarr.Array, node["scales"])
        shard_px = shard_pitch(scales)
        extent = cast("tuple[int, int]", tuple(scales.shape[1:3]))
        probe_path = f"{self.staging_base}/{run_id}/{label}.zarr"
        staged_group = zarr.open_group(probe_path, mode="r", storage_options=_staged_storage_options(probe_path))
        missing = [v for v in REQUIRED_VARS if v not in staged_group]
        if missing:
            raise IncompleteStageError(
                f"Staged tile {probe_path} is missing required variable(s) {missing} — refusing to "
                "mark the year complete over a corrupt or partial staged run."
            )
        for var, want in (("embeddings", np.int8), ("scales", np.float32)):
            got = cast(zarr.Array, staged_group[var]).dtype
            if got != want:
                raise IncompleteStageError(
                    f"Staged tile {probe_path} has {var} dtype {got}, expected {np.dtype(want)} — "
                    "a raw-zarr write would silently C-cast (wraparound); re-stage correctly."
                )
        staged_shape = tuple(cast(zarr.Array, staged_group["scales"]).shape)
        if staged_shape != tile_extent(parse_chunk_label(label), shard_px, extent):
            raise ValueError(
                f"Staged tiles are {staged_shape[0]} x {staged_shape[1]} px but {zone} shards are "
                f"{shard_px} px — the global write path requires 1 inference tile == 1 shard (ADR-008 D3)."
            )
        variables = tuple(v for v in (*REQUIRED_VARS, *CARRIED_VARS) if v in staged_group and v in node)
        # Check every staged variable's dtype against its DESTINATION array, not just the
        # embeddings/scales asserted above: a raw-zarr shard write C-casts silently, so a
        # uniformly int64/uint32 observation count — which agrees with the probe, so
        # StagedShardSource's tile-vs-probe check passes — would be narrowed into a seeded
        # uint16 without this guard.
        for v in variables:
            if v in REQUIRED_VARS:
                continue
            staged_dt = cast(zarr.Array, staged_group[v]).dtype
            dest_dt = cast(zarr.Array, node[v]).dtype
            if staged_dt != dest_dt:
                raise IncompleteStageError(
                    f"Staged tile {probe_path} has {v} dtype {staged_dt} but {zone}/{v} is seeded "
                    f"{dest_dt} — a raw-zarr write would silently C-cast; re-stage at the seeded dtype."
                )
        probe_dtypes = tuple((v, str(cast(zarr.Array, staged_group[v]).dtype)) for v in variables)
        return variables, probe_dtypes

    def assemble_global(
        self,
        store_path: str,
        zone: str,
        *,
        year: int,
        run_id: str,
        n_workers: int = 8,
        staged_labels: Iterable[str] | None = None,
        skipped_labels: Iterable[str] | None = None,
        radar_coverage: dict | None = None,
        empty: bool = False,
        get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
        s3_region: str | None = None,
        log: logging.Logger | logging.LoggerAdapter[logging.Logger] | None = None,
        fault: ArmedFault | None = None,
        input_coverage: dict | None = None,
        # Where the PER-TILE refusal detail is persisted, from `BucketPaths.refusal_detail`. None
        # writes no sidecar and changes nothing the store commits — see `_skip_summary`.
        registry_root: str | None = None,
        optical_min_obs: int | None = None,
        embedded_records: Mapping[str, dict] | None = None,
        pixels: Mapping[str, str] | None = None,
        commit_attrs: Callable[[icechunk.Repository, str, int, Mapping[str, str]], str] | None = None,
        update_name: str | None = None,
        time_index: int | None = None,
    ) -> str:
        """Assemble a run's staged tiles into one (zone, year) of the global store.

        The global write path (ADR-008 D3/D6): every staged tile is exactly one output shard,
        written whole and lean by
        :func:`~tessera_embeddings.storage.shard_writer.write_year_shards` — fork/merge across
        ``n_workers`` processes, one commit per (zone, year), with ``years_complete`` and per-year
        run provenance updated in the same commit. The zone group must already be seeded
        (:func:`~tessera_embeddings.storage.global_store.seed_zone_groups`); nothing is created or
        resized here (D1). Emits one ``ASSEMBLY_SUMMARY`` record (:func:`_assembly_summary_line`)
        with the fill's per-worker phase timings and counts.

        The caller (the zone-fill runner) owns staged-completeness verification against the
        campaign land mask (:meth:`verify_staged_completeness`) — pass its returned label set as
        ``staged_labels`` so the verified inventory is by construction the assembled inventory and
        the staging prefix is not re-LISTed; when omitted, the prefix is listed here. The variable
        set is probed from one tile, since a staged run is homogeneous (one code version stages one
        variable set), and per-tile shape/variable validation happens as tiles are read.
        ``embedding_std`` is never staged under v1.1.

        Refill caveat: only staged tiles are written. A deliberate refill of a landed year — an
        exceptional manual operation, since the zone-year tag is write-once — whose new run skips
        or drops tiles the previous run staged leaves the prior data in those shards. A refill must
        re-stage every previously-live tile, or the operator must clear the year first.

        Args:
            store_path: URI of the global Icechunk repo (``BucketPaths.global_store()``).
            zone: The fill zone, e.g. ``"utm33s"`` (a column half, of group ``utm33``) or ``"01N"``
                (ADRs 037, 038). A half is marked complete on its own; its registry rows go to the group.
            year: Campaign calendar year to fill; must be on the group's pre-allocated time axis.
            run_id: Run identifier (locates staged files).
            registry_root: Root of the published registry dataset
                (:meth:`BucketPaths.optical_registry`). One Parquet run file per cell lands under it,
                a row per live tile, because the year's summary in the store is pooled and cannot
                say WHICH tile came closest to the depth cutoff — the question a cleanup campaign
                asks. ``None`` writes nothing and changes nothing the store commits.
            optical_min_obs: The depth rule this cell was filled under, stamped on every registry
                row. The registry's ``obs_max``/``median_obs_where_any`` are distances from this
                line and unreadable without it. The store's root is the authority, and the runner
                asserts the config matches it before any of this runs.
            embedded_records: Per-shard coverage for shards that DID embed something, keyed by
                label, as the actors reported it. Merged with the refused shards' marker records so
                a partly-refused tile reports what the depth gate removed; a label in both takes
                the marker, written at the end of a wholly refused shard.
            n_workers: Worker process count.
            staged_labels: Pre-listed staged tile labels (e.g. the return of
                :meth:`verify_staged_completeness`); ``None`` lists the prefix.
            radar_coverage: This YEAR's radar-coverage summary, from
                :func:`summarise_radar_coverage` over the run's chunk results, recorded on the
                year's ``runs`` entry. Per year rather than per zone because coverage is a property
                of what was acquired: one year of a zone can be radar-free where another is not.
            skipped_labels: Live tiles this run resolved to a SKIP, written as fill so the
                published year is exactly this run's output — see
                :meth:`StagedShardSource.live_shards` for the mixed-year hazard leaving them
                untouched creates. Also recorded with ``staged_labels`` as the year's
                ``optical_skips`` summary (:func:`summarise_optical_skips`), so it must be the
                staging prefix's resolution of the live set, never the finishing leg's own tally —
                a resumed run's markers were written by earlier legs. An empty sequence MEANS
                "resolved, none skipped" and records a zero summary; ``None`` means the caller
                resolved no live set, writes only staged tiles and records no summary, because a
                zero it did not establish would read as measured. When EVERY live tile skipped this
                is the whole footprint, ``staged_labels`` is empty, and ``empty=True`` goes with it.
            empty: Record the year as holding no data. For the all-skipped case, where the fill
                write and the completion mark must agree the year is empty — marking it without
                the write leaves a previous attempt's shards readable underneath.
            get_credentials: Optional icechunk credential callback.
            s3_region: Optional S3 region override.
            log: Optional logger.
            input_coverage: How much of the requested window the INPUT mosaics actually
                held, from the fill's preflight, recorded on the year by
                :func:`~tessera_embeddings.storage.shard_writer.run_provenance`. The
                mosaics are deleted once a cell lands, so this is the only lasting record.
            fault: Supervised-drill hook, forwarded to
                :func:`~tessera_embeddings.storage.shard_writer.write_year_shards` for
                the gap between its two commits. Inert unless the run was armed for
                that fault and this cell
                (:mod:`tessera_embeddings.config.fault_injection`).
            pixels: A targeted update's pixel masks, label to URI. A staged tile listed here is
                merged into the shard already in the store, replacing only the pixels its mask
                marks; an unlisted one is written whole.
            commit_attrs: Replaces the year-attrs commit
                (:func:`~tessera_embeddings.storage.shard_writer.write_year_shards`). A targeted
                update records itself this way and leaves ``years_complete`` and ``runs`` alone.
            update_name: The targeted update writing this cell, stamped on its registry rows.
            time_index: The time step to write, in place of ``year``'s calendar slot: an update of a
                single-area store, whose arrays sit at its root (``zone=""``) on a time axis of
                window ends.

        Returns:
            The commit snapshot id.
        """
        _log = log or logger
        t0 = time.monotonic()
        workers_requested = n_workers
        # THIS ASSEMBLY'S records only. `_skip_summary` populates them during the shard write and
        # `publish_registry_run_file` reads them afterwards, but `skipped_labels=None` is a supported
        # default that skips the summary entirely — so a reused writer would carry the PREVIOUS
        # cell's refusal measurements into these registry rows. Chunk labels are grid-local
        # (`chunk_<row>_<col>`) and repeat across every zone and year, so stale entries match by
        # name and attach one cell's refusals to another's tiles, silently and with plausible
        # numbers. Reset here rather than in the summary, because the bug is the summary NOT
        # running.
        self._last_skip_records = {}

        labels = sorted(staged_labels) if staged_labels is not None else self._list_staged_labels(run_id)
        # Zero staged tiles is legitimate in exactly one case: every live tile of the year
        # resolved to a skip and the caller is clearing the footprint before marking the year
        # empty. With no skipped tiles either there is nothing to do, and an empty staged prefix is
        # the corruption this exists to catch.
        if not labels and not skipped_labels:
            raise IncompleteStageError(f"Run {run_id!r} has no staged chunks under {self.staging_base}")
        shards = tuple(sorted(parse_chunk_label(label) for label in labels))

        # NO REQUEST CAP: icechunk's default. A cap of 1 — what the old budget arithmetic
        # produced on every assembly — deadlocks commit and rebase. See
        # `context_docs/assembly/icechunk-max-concurrent-requests-1-deadlock.md`.
        repo = open_global_repo(
            store_path,
            get_credentials=get_credentials,
            region=s3_region,
            # `write_year_shards` PICKLES this session to spawned children; without this each
            # deserialises with no credential and calls back per S3 request for the life of the
            # fork (icechunk#2077). Opt-in per call site because the pickle carries a live secret —
            # safe across a local spawn pipe, not over a network transport. True unconditionally,
            # since `_create_storage` substitutes a default provider when `get_credentials` is None
            # and omits the option when there is no provider at all.
            scatter_initial_credentials=True,
        )

        # One readonly probe of the zone group: year index, shard pitch, variables.
        group = zone_grid.group_and_half(zone)[0]
        node = level0(cast(zarr.Group, zarr.open_group(repo.readonly_session(branch="main").store, mode="r")[group]))
        year_index = time_index if time_index is not None else time_index_of(node, year_timestamp(year))
        if year_index is None:
            raise ValueError(
                f"Year {year} is not on {zone}'s pre-allocated time axis "
                f"({np.datetime_as_string(read_time_values(node), unit='D').tolist()}) — "
                "the axis is fixed at seeding (ADR-008 D1)."
            )
        # `scales` is (time, Y, X) in every layout, so it gives the pitch and extent whatever the band order.
        shard_px = shard_pitch(cast(zarr.Array, node["scales"]))
        extent = cast("tuple[int, int]", tuple(cast(zarr.Array, node["scales"]).shape[1:3]))
        # Destination band width is the authority for the staged-tile band check, NOT
        # ZarrWriter.embedding_dim, which defaults to 128 and need not match a zone seeded wider.
        embeddings = cast(zarr.Array, node["embeddings"])
        dest_band = int(embeddings.shape[cast(int, band_axis(embeddings))])

        missing_dst = [v for v in ("embeddings", "scales") if v not in node]
        if missing_dst:
            raise ValueError(
                f"Zone group {zone} lacks required array(s) {missing_dst} — a fill without them "
                "could not be dequantized; the group must be seeded with a full GLOBAL layout."
            )
        # Optional vars the destination CAN hold. StagedShardSource.load checks EVERY tile for one
        # of these that is absent from `variables` — present in only some tiles, so silently
        # dropped — rather than sampling first and last.
        dest_optional = tuple(v for v in CARRIED_VARS if v in node)

        if labels:
            variables, probe_dtypes = self._probe_staged_tile(run_id, labels[0], node, zone)
            stack: dict[str, str | None] | None = self.run_stack(run_id)
        else:
            # Nothing staged, so there is no tile to probe and the write is fill only. The
            # DESTINATION answers both questions the probe usually does: which variables to write
            # (every one the zone holds, since any could carry a previous attempt's data) and at
            # what dtype (the seeded one, which a fill cannot disagree with).
            variables = (*REQUIRED_VARS, *dest_optional)
            probe_dtypes = tuple((v, str(cast(zarr.Array, node[v]).dtype)) for v in variables)
            stack = None

        _log.info(
            "Assembling %d staged tiles into %s/%s year %d (index %d, vars %s, %d workers)",
            len(shards),
            store_path,
            zone,
            year,
            year_index,
            list(variables),
            n_workers,
        )
        # Materialised once so the clearing writes and the year's provenance summary can never
        # describe different tile sets.
        skipped = sorted(skipped_labels or ())
        # Fill values come off the SEEDED arrays, so a cleared tile reads back exactly as an
        # unwritten one does (0 for int8 embeddings, NaN for float scales).
        cleared = tuple(sorted(parse_chunk_label(label) for label in skipped))
        fill_values = tuple((v, float(cast(zarr.Array, node[v]).fill_value or 0)) for v in variables)
        if cleared:
            _log.info(
                "Clearing %d skipped tile(s) to fill: this run staged nothing for them, and an "
                "earlier unmarked attempt at this year may have.",
                len(cleared),
            )
        source = StagedShardSource(
            staging_base=self.staging_base,
            run_id=run_id,
            shards=shards,
            variables=variables,
            shard_px=shard_px,
            dest_dims=tuple((v, dims_of(node[v])) for v in variables),
            dtypes=probe_dtypes,
            embedding_dim=dest_band,
            optional_present=dest_optional,
            cleared=cleared,
            fill_values=fill_values,
            owned=tuple((parse_chunk_label(label), uri) for label, uri in sorted((pixels or {}).items())),
            extent=extent,
        )
        telemetry: dict[str, Any] = {}
        # Captured before the write, so the registry run file reports what THIS call published rather
        # than whatever a later listing happens to see.
        registry_embedded, registry_refused = list(labels), list(skipped)
        # TOP UP FROM THE STAGED TILES, before the staging prefix goes anywhere. A resumed leg's
        # `results` report earlier legs' tiles as synthetic successes with no coverage record, so
        # without this their registry rows publish null — the asymmetry that left half the
        # published registry saying nothing. Reading here rather than in the runner means every
        # caller gets it, and a run that staged everything itself, or publishes no run file, reads nothing at all.
        if registry_root:
            embedded_records = self._top_up_embedded_records(run_id, registry_embedded, embedded_records)
        # The run's one stack against the store root's, stamping it on the store's first write. Every
        # write into a store passes here, whoever called it; nothing else checks what computed a tile.
        if stack is not None:
            claim_root_stack(repo, stack, where=store_path)
        snapshot = write_year_shards(
            repo,
            zone,
            year_index,
            source,
            n_workers=n_workers,
            shard_px=shard_px,
            commit_msg=f"Run {run_id}: fill {zone} year {year}",
            run_id=run_id,
            radar_coverage=radar_coverage,
            # Derived from what THIS call publishes as fill, so record and write agree by
            # construction; run_provenance drops it on an empty year. `skipped_labels=None` is a
            # caller that resolved no live set at all, so there is nothing to summarise and no
            # ZERO to assert.
            optical_skips=(self._skip_summary(run_id, labels, skipped) if skipped_labels is not None else None),
            empty=empty,
            telemetry=telemetry,
            # Coordinator progress goes through the caller's logger: under Prefect that is the
            # flow's run logger, the only route to the Prefect API. The module logger reaches only
            # the process log stream.
            log=_log,
            fault=fault,
            input_coverage=input_coverage,
            commit_attrs=commit_attrs,
        )
        # THE CELL IS COMMITTED. Only now may the registry say so: nothing reconciles it against
        # the store, and consumers are told they need not open the store, so a run file written any
        # earlier could advertise a cell that never landed.
        if registry_root:
            self.publish_registry_run_file(
                registry_root,
                RegistryRun(
                    group,
                    year,
                    run_id,
                    telemetry["commit"]["committed_at"],
                    embedded=registry_embedded,
                    refused=registry_refused,
                    optical_min_obs=optical_min_obs,
                    embedded_records=embedded_records,
                    update_name=update_name,
                ),
                # The store's own callback: the registry is its sibling in the same bucket, so the
                # credential that opened the store is the one that can write beside it.
                get_credentials=get_credentials,
                s3_region=s3_region,
            )
        workers = telemetry.get("workers", [])
        _log.info(
            "%s",
            _assembly_summary_line(
                run=run_id,
                zone=zone,
                year=year,
                tiles_staged=len(shards),
                tiles_cleared=len(cleared),
                workers_requested=workers_requested,
                workers_used=len(workers),
                fill_wall_s=telemetry.get("fill_wall_s"),
                merge_s=telemetry.get("merge_s"),
                commit_s=telemetry.get("commit_s"),
                attrs_commit_s=telemetry.get("attrs_commit_s"),
                # The catch-up tally. This record is the ONLY place it reaches an operator, and a
                # healthy commit looks identical whether the session was kept current or merely got
                # lucky — without it the mechanism has no evidence it ran at all.
                catch_ups=telemetry.get("catch_ups"),
                total_s=round(time.monotonic() - t0, 3),
                fused_compress_put=True,
                workers=workers,
                **_sum_worker_stats(workers),
            ),
        )
        _log.info("Global assembly complete: %s/%s year %d (snapshot %s)", store_path, zone, year, snapshot)
        return snapshot

    def cleanup_staging(
        self,
        run_id: str,
        log: logging.Logger | logging.LoggerAdapter[logging.Logger] | None = None,
    ) -> None:
        """Delete the staging directory for a completed run.

        S3 paths are removed with ``s5cmd rm``, falling back to fsspec's ``rm`` if s5cmd is
        unavailable or fails. Non-S3 paths use fsspec.

        Args:
            run_id: Run identifier whose staging artifacts should be deleted.
            log: Optional logger. Falls back to the module logger.
        """
        _log = log or logger
        target = f"{self.staging_base}/{run_id}"
        _log.info("Cleaning up staging: %s", target)
        # Shared prefix delete: s5cmd with an fsspec fallback.
        #
        # all_versions=False asserts that `staging_base` is on an unversioned bucket. Every
        # bucket the flows that reach here can address was measured to have versioning never
        # enabled, and the CDK creates them that way because Icechunk carries its own history.
        # The assertion is worth making rather than defaulting safe: `--all-versions` raises the
        # required permission to `s3:DeleteObjectVersion`, which is measured to fail on
        # `global-tessera-inputs` where a plain delete succeeds.
        #
        # A deployment that points `BucketPaths` at a VERSIONED bucket must revisit this, and
        # cannot fix it by flipping the flag: `_survivors` reads back with `fs.find`, which lists
        # current keys only, so an all-versions delete that left history behind still reads as
        # verified-empty. Version-aware listing is the prerequisite. Staging cleanup is
        # best-effort — the callers log and continue — so nothing here depends on verification.
        delete_prefix(target, log=_log, all_versions=False)


#: The refusal reasons a skip record may carry, in the order a reader should weigh them: a fact
#: about the imagery, then this campaign's quality rule, then a coverage fact. An explicit tuple
#: because the summary reports each one's total, and a missing key must read as zero rather than
#: vanish from the record.
REFUSAL_REASONS: tuple[str, ...] = ("no_optical", "thin", "no_radar")


def read_skip_records(
    staging_base: str, run_id: str, labels: Iterable[str], *, workers: int = _STAGED_READ_WORKERS
) -> tuple[dict[str, dict], int]:
    """``({label: record}, n_unreadable)`` for every skip marker that carries one.

    Concurrent, because these are independent one-object GETs and a zone can refuse hundreds — 40S
    refused 43 of 58, and the largest zones hold 556 live tiles — so serial reads would add a round
    trip each to the critical path between the last chunk and the commit. The filesystem is
    resolved once rather than per label for the same reason.

    **The failure count is RETURNED, not swallowed.** A marker that is empty, unreadable or not
    JSON yields no entry, which is right for the ordinary cases (a marker predating the registry is
    zero bytes, and a resume across that change must still assemble). But "no records" and "every
    read failed" are the same empty dict and mean opposite things: a systematic failure — expired
    credentials, a wrong prefix — would otherwise publish a provenance entry quietly saying nothing
    was recorded. The caller reports the count.
    """
    labels = list(labels)
    if not labels:
        return {}, 0
    base = f"{staging_base.rstrip('/')}/{run_id}"
    try:
        fs = _fs_for(base)
    except Exception:
        # RESOLVING the filesystem can fail on its own — bad credentials, a malformed URI — and
        # unguarded that raises out of the year's provenance construction, failing a cell at
        # ASSEMBLY after all its inference is paid for. Same asymmetry as the marker itself: these
        # reasons are a diagnostic, and losing them must never cost the cell that earned them.
        # Reported as every marker unreadable, which the caller surfaces loudly, rather than as no
        # reasons recorded.
        logger.exception(
            "Run %s: could not open the staging filesystem to read %d skip marker(s); their refusal "
            "reasons will be absent from the year's record",
            run_id,
            len(labels),
        )
        return {}, len(labels)

    def one(label: str) -> tuple[str, dict | None, bool]:
        """``(label, record, unreadable)``. Absent and empty are ordinary; a read error is not."""
        try:
            with fs.open(f"{base}/{label}.skipped", "rb") as f:
                raw = f.read()
        except FileNotFoundError:
            return label, None, False
        except OSError:
            return label, None, True
        if not raw.strip():
            return label, None, False
        try:
            return label, json.loads(raw), False
        except (json.JSONDecodeError, UnicodeDecodeError):
            # UnicodeDecodeError is NOT a JSONDecodeError: a partially written or byte-corrupt
            # marker raises it from `json.loads`'s decode step, and letting it escape `pool.map`
            # aborts the whole assembly on one bad object. Provenance is fail-soft by design.
            return label, None, True

    return _gather_records(labels, one, workers)


def _gather_records(
    labels: list[str], read: Callable[[str], tuple[str, Any, bool]], workers: int
) -> tuple[dict[str, dict], int]:
    """Run ``read`` over ``labels`` concurrently: ``({label: record}, n_unreadable)``.

    ``read`` returns ``(label, record, unreadable)``. A record that is not a dict is dropped
    as absent, so a marker holding valid JSON of the wrong shape does not abort the read.
    """
    out: dict[str, dict] = {}
    unreadable = 0
    with ThreadPoolExecutor(max_workers=min(workers, len(labels))) as pool:
        for label, record, bad in pool.map(read, labels):
            if bad:
                unreadable += 1
            elif isinstance(record, dict):
                out[label] = record
    return out, unreadable


def read_staged_coverage(
    staging_base: str, run_id: str, labels: Iterable[str], *, workers: int = _STAGED_READ_WORKERS
) -> tuple[dict[str, dict], int]:
    """``({label: record}, n_unreadable)`` for every staged tile carrying a coverage attribute.

    The embedded half of :func:`read_skip_records`, and it exists for the same reason: a record
    that lives only in the process that measured it does not survive a resume. A resumed leg
    reports earlier legs' tiles as synthetic successes with no ``coverage`` in their result, and
    without this their registry rows publish null — which is how 1,519,045 of the published
    registry's 3,247,410 rows came to say nothing about the ground they name.

    Concurrent and fail-soft, like the skip-marker read: these are independent metadata GETs, and
    losing a diagnostic must never cost a cell that has already been inferred. A tile with no
    attribute is an ordinary outcome — a fill predating the attribute, which a resume across that
    change must still assemble — while a read that FAILS is counted and reported, because "no
    records" and "every read failed" are the same empty dict and mean opposite things.
    """
    labels = list(labels)
    if not labels:
        return {}, 0
    base = f"{staging_base.rstrip('/')}/{run_id}"

    def one(label: str) -> tuple[str, dict | None, bool]:
        """``(label, record, unreadable)``. Absent is ordinary; a read error is not."""
        try:
            group = _open_staged_tile(f"{base}/{label}.zarr")
        except (FileNotFoundError, IncompleteStageError):
            return label, None, False
        except Exception:
            return label, None, True
        record = group.attrs.get("coverage")
        return label, (record if isinstance(record, dict) else None), False

    return _gather_records(labels, one, workers)


def summarise_optical_skips(
    *, staged: Iterable[str], skipped: Iterable[str], records: dict[str, dict] | None = None
) -> dict:
    """One year's optical-skip summary: which live tiles published as fill, and how many.

    A skipped tile — every pixel failed the validity filter, nothing staged — is written as fill,
    which is also what ocean reads as, so without this record a consumer of a completed year cannot
    tell "no valid optical data" from "not land". The count says how much was lost, the labels say
    WHERE so a consumer can mask the area, and the live total is the denominator that makes the
    count interpretable without fetching the land mask.

    Both inputs must be the STAGING PREFIX's resolution of the run's live tiles — the two halves
    the staged-completeness scan establishes, staged zarrs and skip markers — never one leg's own
    tally. Skip markers persist across resumes, so the leg that finishes a run may have staged
    nothing for tiles an earlier leg skipped and would report them as resumed successes: a summary
    built from that leg's results records zero skips while publishing fill over them.

    The label list needs no size cap: the one case where it would span a whole zone, every live
    tile skipped, is recorded by the ``empty`` flag instead, and
    :func:`~tessera_embeddings.storage.shard_writer.run_provenance` drops this summary from an
    ``empty`` year's record.
    """
    skipped_list = sorted(skipped)
    summary = {
        "tiles_skipped": len(skipped_list),
        "tiles_live": sum(1 for _ in staged) + len(skipped_list),
        "labels": skipped_list,
    }
    if records is None:
        return summary
    # THE PER-SHARD REGISTRY, folded into the year's provenance.
    #
    # ORGANISED BY REASON rather than by shard: it answers what a reader asks ("why is this land
    # empty, and which parts") without walking a dict, it is self-describing since every key is a
    # reason name, and it is an order of magnitude smaller — a nested record per shard puts
    # ~200 bytes x hundreds of shards into a zarr ATTRIBUTE that every reader of the zone group
    # pays for on every open, and the largest zones hold 556 live tiles.
    #
    # UNITS ARE IN THE NAMES: `tiles_skipped` counts TILES, the refusal totals count PIXELS.
    per_reason: dict[str, list[str]] = {}
    refused_px = dict.fromkeys(REFUSAL_REASONS, 0)
    obs_max = 0
    obs_px_with_any = 0
    mixed = 0
    inconsistent: list[str] = []
    # Pixels inside a published tile the dataset never evaluated, because the read plan cropped the
    # chunk to the columns holding valid pixels. They are filled like refused pixels but are NOT
    # refusals, so folding them into a reason misattributes them, while omitting them makes the
    # reason totals look short of the footprint they explain.
    not_evaluated_px = 0
    # Whether the radar rule was in force, pooled over the records. Otherwise `no_radar: 0` means
    # two things at once — no tile refused for missing radar, or the rule switched off.
    # `allow_s2_only` defaults to FALSE in the library and the global campaign registers True, so
    # under campaign settings that zero is structural, not a finding about radar coverage.
    radar_rule: set[bool] = set()
    for label in skipped_list:
        record = records.get(label)
        if record is None:
            continue
        refused = {r: int((record.get("refused") or {}).get(r) or 0) for r in REFUSAL_REASONS}
        for reason, n in refused.items():
            refused_px[reason] += n
        total = sum(refused.values())
        if not total:
            # A record refusing nothing cannot explain a shard holding nothing. Named rather than
            # dropped: the producer and this summary disagree, a defect in one of them, and it must
            # not read as a shard with no reason recorded.
            inconsistent.append(label)
            continue
        # THE INVARIANT: a fully refused shard refused every pixel the dataset EVALUATED. The
        # three reasons partition those pixels by construction, so a mismatch means the strips did
        # not cover what was loaded or a count was double-added — either way the pixel totals below
        # are wrong, and saying so beats a plausible number.
        #
        # Against the EVALUATED footprint, not the tile: the read plan crops a chunk to the columns
        # holding valid pixels, so comparing cropped counts against the whole tile flags every
        # cropped shard as a defect. Those columns are counted separately below as unevaluated — a
        # third thing from refused and from embedded.
        eligible = int(record.get("eligible_px") or 0)
        if eligible and total != eligible:
            inconsistent.append(label)
        # A record predating `chunk_px` has `eligible_px` equal to the whole tile by construction,
        # so the difference is zero rather than unknown.
        not_evaluated_px += max(int(record.get("chunk_px") or eligible) - eligible, 0)
        if isinstance(record.get("radar_rule_enforced"), bool):
            radar_rule.add(bool(record["radar_rule_enforced"]))
        if sum(1 for n in refused.values() if n) > 1:
            mixed += 1
        dominant = max(refused, key=lambda r: refused[r])
        per_reason.setdefault(dominant, []).append(label)
        obs = record.get("s2_obs") or {}
        obs_max = max(obs_max, int(obs.get("max") or 0))
        obs_px_with_any += int(obs.get("px_with_any") or 0)

    summary["refused_px_by_reason"] = refused_px
    # A shard appears under the reason that refused the MOST of its pixels, so the lists partition
    # the shards and sum to the recorded total. `shards_mixed` counts those with more than one
    # reason, which a bare dominant label would hide.
    summary["shards_by_reason"] = {r: sorted(v) for r, v in sorted(per_reason.items())}
    summary["shards_mixed"] = mixed
    # HOW THIN, pooled over the refused shards: per-shard depth answers a question nobody has once
    # the mosaic is deleted, and it is what made the record large.
    summary["s2_obs_at_refused"] = {"max": obs_max, "px_with_any": obs_px_with_any}
    summary["unrecorded"] = [label for label in skipped_list if label not in records]
    # Emitted only when non-zero, so an ordinary uncropped year carries no field of zeros and the
    # field's presence is itself the signal that tiles were cropped. With the per-reason totals it
    # accounts for the whole filled footprint: refused plus never evaluated.
    if not_evaluated_px:
        summary["not_evaluated_px"] = not_evaluated_px
    # "enforced" / "disabled" / "mixed" — never a bare zero standing in for either. Absent when no
    # record says, which is honestly unknown rather than assumed.
    if radar_rule:
        summary["radar_refusal_rule"] = (
            "mixed" if len(radar_rule) > 1 else ("enforced" if next(iter(radar_rule)) else "disabled")
        )
    if inconsistent:
        summary["inconsistent"] = sorted(inconsistent)
    return summary


def summarise_radar_coverage(results: Iterable[dict]) -> dict | None:
    """Aggregate per-chunk radar counts into one year's coverage summary.

    Returns ``None`` when ANY embedded tile reported no counts, not only when none did: a resumed
    tile is a synthetic success with no counters, and dropping it from both sides of the ratio
    leaves a figure describing only the tiles this run redid — whatever the previous attempt failed
    to finish, which says nothing about the year it would be stored as. ``None`` likewise when no
    chunk reported counts, so a run from an older build records no summary rather than a wrong one
    of zeros.

    Reduces what the actors already reported: the counts are computed where the observation maps
    and the embedded mask are both in memory, so nothing here reads pixels.

    Percentages are of EMBEDDED area, not of the zone. A zone is mostly ocean and mostly
    unembedded, so a fraction of the grid would be dominated by area no radar was ever expected
    over.
    """
    embedded = free = light = s2_thin = 0
    reported = silent = fully_free = 0
    thin_below: int | None = None
    for r in results:
        if r.get("status") != "success":
            continue
        if "s1_free_pixels" not in r:
            silent += 1
            continue
        reported += 1
        embedded += int(r.get("valid_pixels", 0))
        free += int(r["s1_free_pixels"])
        light += int(r.get("s1_thin_pixels", 0))
        s2_thin += int(r.get("s2_thin_pixels", 0))
        thin_below = thin_below or r.get("s2_thin_below_obs")
        # In THIS loop: `results` is an Iterable, and a generator is exhausted by the time any
        # second pass runs, which would silently report zero fully-free tiles rather than fail.
        if r["s1_free_pixels"] and r["s1_free_pixels"] == r.get("valid_pixels"):
            fully_free += 1
    if silent:
        # A RESUMED tile is a synthetic success carrying no counters. Dropping it from both sides
        # of the ratio still yields a figure, computed over whatever this run happened to redo,
        # which would then be written on the year's provenance as the year's — wrong by an
        # unknowable margin with nothing saying so. No summary is the honest answer; the per-pixel
        # observation counts in the store remain the authority.
        logger.info(
            "No radar-coverage summary for this year: %d of %d embedded tile(s) reported no counts "
            "(a resume reuses tiles staged by an earlier attempt, which did not report them). "
            "The per-pixel s1_*_obs_count arrays in the store are unaffected.",
            silent,
            silent + reported,
        )
        return None
    if not reported or embedded == 0:
        return None
    return {
        "embedded_px": embedded,
        "s1_free_px": free,
        "s1_free_pct": round(100.0 * free / embedded, 3),
        "s1_thin_px": light,
        "s1_thin_pct": round(100.0 * light / embedded, 3),
        "s1_thin_below_obs": RADAR_THIN_MAX_OBS,
        # The optical counterpart, on the same denominator so the two are comparable. There is no
        # optical-FREE figure: a tile with no valid optical pixel is a skip and never produces a
        # result, so `optical_skips` is where that case lives.
        "s2_thin_px": s2_thin,
        "s2_thin_pct": round(100.0 * s2_thin / embedded, 3),
        # Reported by the actors, because the fill applies the STORE's rule and not the module
        # default: stamping the constant here would label the year with a threshold no pixel was
        # judged against. Captured in the loop above because `results` is consumed once.
        "s2_thin_below_obs": thin_below or OPTICAL_MIN_OBS,
        "chunks_reporting": reported,
        # Where, coarsely: an ENTIRELY radar-free tile localises the gap without a per-tile grid,
        # separating a concentrated absence (whole tiles, e.g. an ice margin) from a diffuse one (a
        # swath edge crossing many tiles). Exact locations are in the per-pixel obs-count arrays.
        "tiles_fully_s1_free": fully_free,
        "tiles_reporting": reported,
    }

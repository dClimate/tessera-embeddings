"""Zone-fill runner: one (zone, year) of the global store, end to end.

The orchestration-facing composition for the global campaign (ADR-008, implementation plan
W5): enumerate the zone's shard-aligned tile grid against the **campaign land-mask coverage
bitmap**, run Ray inference over the live tiles, assemble the staged tiles into whole shards
of the pre-seeded zone group, and tag the landed commit. The Prefect/AWS wiring (work queues,
credentials) lives downstream — this module ships the plain callable it wraps.

Contracts (all caller-owned):

- **Ray**: the caller is already inside a Ray context (``ray.init`` or an attached cluster),
  exactly as for :func:`tessera_embeddings.inference.runner.run_inference`.
- **Land mask**: ``land_mask_path`` is the coverage Icechunk repo
  (:meth:`BucketPaths.land_mask_store`); this zone's group holds the registry-derived
  ``tile_live_2048`` bitmap built by :mod:`tessera_embeddings.ingest.land_mask` (ADR-010). A
  tile is live iff a land cell's footprint intersects it; one ~1 KB GET replaces the per-tile
  windowed reads of a pixel mask. Within a live tile every observation-valid pixel is
  embedded, and water is SCL-valid — the v1.1 mask is all-1s with a ~1-cell sea buffer, so
  pixel-level masking inside tiles is moot, not merely deferred.
- **Zone group**: already seeded
  (:func:`tessera_embeddings.storage.global_store.seed_zone_groups`); the group's array shape
  and shard size are the grid authority. Nothing is created or resized here (D1).
- **Ingest mosaics**: cover the zone grid exactly; a mismatch is a loud error.
- **Concurrent fills**: fills of different zones commit to disjoint groups. Fills that share
  a group — two years of one zone, or the two halves of a ``utm_zones`` column (ADR 038),
  which address their group through :func:`~tessera_embeddings.storage.zone_grid.group_and_half`
  — write disjoint shards, and their year attrs commit separately and retry
  (:func:`~tessera_embeddings.storage.shard_writer.commit_year_attrs`). Only the same cell
  twice at once is unsafe.

An all-ocean cell (the mask selects no tiles) — or one whose live tiles all skip (zero valid
pixels) — is legitimate: it is marked complete with no data
(:func:`~tessera_embeddings.storage.campaign.mark_zone_year_empty`) and tagged, so the
campaign work list converges. An already-complete cell short-circuits, creating the tag if a
crash landed the fill untagged. Zone-year tags are permanent — icechunk forbids recreating
even a deleted tag name — so a deliberate refill keeps the old tag on the old snapshot and
must pin its new snapshot under a fresh, manually chosen name; campaign history is never
silently rewritten.

Once a cell with live tiles has committed and published its registry run file, and before it is
tagged, its run files are merged into the registry's ``master/`` file for the cell
(:func:`_merge_registry_master`), best-effort, so the registry consumers read is current as each
cell lands — including a deliberate refill, which fails at the tag step by design.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import time
import uuid
from collections.abc import Callable, Collection, Generator, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, fields
from typing import Any, Literal, NamedTuple, cast

import fsspec
import icechunk
import numpy as np
import zarr

from tessera_embeddings.config.assembly import AssemblyConfig
from tessera_embeddings.config.fault_injection import ArmedFault
from tessera_embeddings.config.inference import InferenceConfig, run_id_prefix
from tessera_embeddings.config.ingest import PROVENANCE_VERSION
from tessera_embeddings.config.paths import store_key
from tessera_embeddings.config.store_geometry import level0, spatial_dims_of
from tessera_embeddings.config.store_layout import GLOBAL, REQUIRED_VARS
from tessera_embeddings.config.time_windows import TimeWindow
from tessera_embeddings.inference.assembly import (
    SpatialCoords,
    ZarrWriter,
    read_spatial_coords,
    read_store_spatial_coords,
    summarise_radar_coverage,
)
from tessera_embeddings.inference.chunk_spec import ChunkSpec, enumerate_chunks
from tessera_embeddings.inference.data_loading import _active_orbits
from tessera_embeddings.inference.provenance_publish import (
    ProvenanceAccess,
    ProvenanceRun,
    mosaics_carry_provenance,
    provenance_published,
    provenance_retrying,
    publish_provenance,
)
from tessera_embeddings.inference.runner import run_inference
from tessera_embeddings.ingest.land_mask import narrow_tile_live
from tessera_embeddings.storage.campaign import mark_zone_year_empty, pin_tag, tag_zone_year, zone_year_tag
from tessera_embeddings.storage.global_store import check_destination_types, open_global_repo
from tessera_embeddings.storage.object_store import delete_prefix
from tessera_embeddings.storage.published_store import calendar_years, live_shards, shard_writes, store_year
from tessera_embeddings.storage.registry import RegistryRun
from tessera_embeddings.storage.registry_master import merge_cell
from tessera_embeddings.storage.registry_rebuild import as_coverage_record, rebuild_tile
from tessera_embeddings.storage.shard_writer import cell_complete, shard_pitch, year_runs
from tessera_embeddings.storage.time_axis import time_index_of, year_timestamp
from tessera_embeddings.storage.update import (
    UPDATES_ATTR,
    UpdateTarget,
    applied_optical_min_obs,
    base_tag,
    check_no_tightening,
    check_radar_policy,
    commit_update_record,
    stage_hole_masks,
    update_record,
    update_state,
)
from tessera_embeddings.storage.zarr_store import (
    is_missing_repo,
    open_repo,
    open_store_as_zarr_group,
    plain_zarr_storage_options,
)
from tessera_embeddings.storage.zone_grid import (
    PIXEL_M,
    canonicalize_zone,
    group_and_half,
    tile_row_latitudes,
)
from tessera_embeddings.storage.zone_grid import zone as zone_spec


def assert_calendar_year_window(time_window: TimeWindow, year: int) -> None:
    """Reject any window that is not exactly January-December of ``year``.

    The single enforcement point for the calendar-year guarantee. Callable BEFORE a cluster
    is provisioned as well as inside planning: the request is decidable from config alone,
    and provisioning a GPU fleet (or starting ingests) for a window planning will certainly
    reject is pure spend.

    Compares the WHOLE month set, not just "every month falls in ``year``": a same-year
    partial (e.g. Jan-Jun 2025) also has ``window_years == {year}`` but is six months, and
    would tag the slot complete with a short window while the seeded ``time_bnds`` advertise
    the full Jan-Dec.
    """
    if set(time_window.months) != {(year, m) for m in range(1, 13)}:
        window_years = sorted({y for y, _ in time_window.months})
        raise ValueError(
            f"config.time_window ({time_window.window_end_label}, months in year(s) {window_years}) "
            f"is not the exact January-December {year} window, but the global store guarantees "
            f"calendar-year slots (time_convention='calendar_year'): year={year} requires all 12 months "
            f"January-December {year}. Rolling/offset OR same-year partial windows are not writable to "
            f"the global store — use the single-ROI `12mo_window_end` path for non-calendar windows "
            f"(or the ADR-011 windowed-variant design at zone scale)."
        )


def zone_live_tile_count(
    land_mask_path: str,
    zone: str,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
    tiles: Collection[str] | None = None,
) -> int:
    """Number of 2048-px tiles the coverage bitmap marks live for ``zone``.

    The same one-GET read as :func:`zone_has_live_tiles`, kept separate because the
    multi-zone sequential fill uses the COUNT twice at preflight: ordering its zones
    largest-first (so a shared cluster's fleet only ever shrinks) and clamping per-zone actor
    requests. This reads only the liveness bitmap; :func:`fill_zone_year` re-reads and
    attr-validates the coverage group as the authority, so a wrong-zone mask still fails
    loudly there rather than being trusted here. ``tiles`` narrows the count to a targeted
    update's shards (:func:`~tessera_embeddings.ingest.land_mask.narrow_tile_live`).
    """
    cov = open_store_as_zarr_group(land_mask_path, group=zone, get_credentials=get_credentials, region=s3_region)
    return int(narrow_tile_live(np.asarray(cast("zarr.Array", cov["tile_live_2048"]), dtype=bool), tiles).sum())


#: Observations per pixel-year by 20-degree latitude band — the campaign census, from
#: `context_docs/campaign/campaign-cost-model.md`. Radar is a CMR granule census of OPERA RTC-S1
#: normalised by cos(lat); optical is a Sentinel-2 STAC census of distinct acquisition dates
#: weighted by mean clear fraction. The value is `S2 + S1`, the token count per pixel, taken to
#: be proportional to inference cost.
#:
#: **That proportionality assumes a radar token and an optical token cost the same, which is
#: unmeasured.** If they do not, this weight under-values a radar-heavy zone against a
#: radar-free one and clusters balanced on it finish unevenly in that direction.
#: `CHUNK_SUMMARY` reports per-chunk radar sequence lengths, which is what would settle it.
#:
#: The bands are wide and the absolutes carry sampling error (five points per band), but
#: cluster balancing needs only the RATIOS between bands, which are the robust part — both
#: halves were counted on the same grid. The final band runs to -80 rather than -60 because
#: there is negligible land below -60 and no reason for a zone to fall outside the table.
TOKENS_PER_PX_BY_BAND: tuple[tuple[float, float], ...] = (
    # (band's lower latitude bound, tokens per pixel-year)
    (60.0, 208.0),
    (40.0, 176.0),
    (20.0, 168.0),
    (0.0, 120.0),
    (-20.0, 104.0),
    (-40.0, 128.0),
    (-80.0, 104.0),
)


def tokens_per_px(latitudes: np.ndarray) -> np.ndarray:
    """Tokens per pixel-year for each latitude, bucketed into :data:`TOKENS_PER_PX_BY_BAND`."""
    # Ascending by lower bound, so a higher band overwrites the ones it contains and the
    # highest match wins. Iterating the table as written would let the last row (-80)
    # overwrite every band above it, so the sort is load-bearing, not incidental.
    out = np.full(latitudes.shape, TOKENS_PER_PX_BY_BAND[-1][1], dtype="float64")
    for lower, tokens in sorted(TOKENS_PER_PX_BY_BAND):
        out = np.where(latitudes >= lower, tokens, out)
    return out


def zone_work_weight(
    land_mask_path: str,
    zone: str,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
) -> float:
    """A zone's inference WORK, in tile-token units, for balancing clusters.

    The same one-GET read as :func:`zone_live_tile_count`, but weighted: each live tile row
    is multiplied by the tokens-per-pixel of its latitude band before summing. Returns
    tiles x tokens-per-px, proportional to a zone-year's GPU-hours and directly comparable
    between zones.

    **Why not just count tiles.** Inference consumes one sequence per pixel, so cost scales
    with `pixels x observations`, and observation count varies about twofold with latitude —
    a boreal tile is worth roughly twice an equatorial one. Two zones with identical tile
    counts can differ by ~2x in work, so balancing on tile counts balances AREA and leaves
    clusters finishing at materially different times.

    **Not a substitute for the tile count.** The chained fill still orders its zones by
    :func:`zone_live_tile_count` and clamps actor requests to it, because those are
    properties of AREA: a zone needs one actor per tile however deep its pixels are, and the
    ordering exists so an autoscaled fleet only ever shrinks. Tiles for capacity, this for
    scheduling.
    """
    cov = open_store_as_zarr_group(land_mask_path, group=zone, get_credentials=get_credentials, region=s3_region)
    live = np.asarray(cast("zarr.Array", cov["tile_live_2048"]), dtype=bool)
    latitudes = tile_row_latitudes(zone_spec(canonicalize_zone(zone)), live.shape[0])
    return float((live.sum(axis=1) * tokens_per_px(latitudes)).sum())


def zone_has_live_tiles(
    land_mask_path: str,
    zone: str,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
    tiles: Collection[str] | None = None,
) -> bool:
    """Whether the coverage bitmap marks ANY 2048-px tile live for ``zone``.

    A cheap one-GET preflight: an all-ocean cell can be filled empty with no GPU work, so a
    caller can skip provisioning a Ray cluster for it. See :func:`zone_live_tile_count` for
    the underlying read and its trust boundary.
    """
    return (
        zone_live_tile_count(land_mask_path, zone, get_credentials=get_credentials, s3_region=s3_region, tiles=tiles)
        > 0
    )


def zone_year_complete(
    store_path: str,
    zone: str,
    year: int,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
) -> bool:
    """Whether ``(zone, year)`` is already recorded complete in its group (a column half: its own mark).

    A cheap metadata read so a caller can skip provisioning a GPU cluster for a
    crash-recovery retry of a landed-but-untagged cell (:func:`fill_zone_year` re-checks and,
    for such a cell, only re-creates the tag — no inference). False for an unseeded zone.
    """
    _, _, node = _open_zone(store_path, zone, get_credentials=get_credentials, s3_region=s3_region)
    return node is not None and cell_complete(node, year, group_and_half(zone)[1])


def zone_year_on_axis(
    store_path: str,
    zone: str,
    year: int,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
) -> bool:
    """Whether ``year`` falls on ``zone``'s pre-allocated time axis.

    A cheap metadata read (no mask, no mosaic) so a caller can decline to provision a GPU
    cluster for an off-axis or unseeded year: :func:`fill_zone_year` rejects one up front,
    but only after the flow would have stood Ray up. False for an unseeded or off-axis year.
    """
    _, _, node = _open_zone(store_path, zone, get_credentials=get_credentials, s3_region=s3_region)
    return node is not None and time_index_of(level0(node), year_timestamp(year)) is not None


@dataclass
class ZoneFillHandoff:
    """State handed from :func:`infer_zone_year` to :func:`assemble_zone_year`.

    Plain data only (labels, counts, per-tile result dicts) — no repo handles or zarr groups
    — so the assembly phase can run on a different thread than inference (the sequential
    multi-zone runner trails a cell's assembly behind the NEXT cell's inference) and re-open
    its own store connections there.
    """

    zone: str
    year: int
    run_id: str
    t0: float
    # zone/year/run_id/tile-count fields shared by every result dict.
    summary: dict[str, Any]
    # Live tiles that went to inference — verify_staged_completeness and assembly worker
    # sizing both need the list, not just its length.
    live: list[ChunkSpec]
    results: list[dict[str, Any]]
    # Terminal result from the inference phase (already-complete cell, or all-ocean empty
    # fill). When set, assembly is a pass-through no-op.
    done: dict[str, Any] | None = None
    # The targeted update this cell runs for, or None for a campaign fill (see `_assemble_update`).
    update: UpdateTarget | None = None
    # Each mosaic store's snapshot as the plan sampled it: what the actors read, and what the
    # provenance export describes (`mosaic_snapshots`).
    mosaic_snapshots: dict[str, str] | None = None


def _open_zone(
    store_path: str,
    zone: str,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None,
    s3_region: str | None,
) -> tuple[icechunk.Repository, zarr.Group, zarr.Group | None]:
    """Open the global store read-only at ``main``: the repo, its root group and ``zone``'s group.

    ``zone`` is a group or a fill zone, so a column half opens its column's group (ADR 038). The
    group is ``None`` when it is not seeded; :func:`_require_zone` raises instead.
    """
    repo = open_global_repo(
        store_path, get_credentials=_store_credentials(store_path, get_credentials), region=s3_region
    )
    root = zarr.open_group(repo.readonly_session(branch="main").store, mode="r")
    group = zone_spec(zone).group_name
    return repo, root, (cast(zarr.Group, root[group]) if group in root else None)


def _require_zone(
    store_path: str,
    zone: str,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None,
    s3_region: str | None,
) -> tuple[icechunk.Repository, zarr.Group, zarr.Group]:
    """:func:`_open_zone` for a zone that must already be seeded."""
    repo, root, node = _open_zone(store_path, zone, get_credentials=get_credentials, s3_region=s3_region)
    if node is None:
        group = zone_spec(zone).group_name
        raise ValueError(f"Zone group {group!r} is not seeded in {store_path} — run seed_zone_groups first (D1).")
    return repo, root, node


def _store_credentials(
    store_path: str, get_credentials: Callable[[], icechunk.S3StaticCredentials] | None
) -> Callable[[], icechunk.S3StaticCredentials] | None:
    """The credential for the STORE specifically, which may not be the one for our buckets.

    One fill legitimately spans two accounts: it reads mosaics, staged tiles and the land mask
    from our buckets with the task role, and — when the global store is the partner-owned
    published one — writes embeddings to a bucket that role cannot touch at all. So the
    callback threaded through this module is correct for everything EXCEPT the store, while
    handing the store's assumed role to everything would break the land-mask read that happens
    first, on the path every cell takes.

    Resolved HERE, at each `open_global_repo(store_path, ...)`, rather than threaded as a
    second parameter through a dozen signatures: keying on the argument means the destination
    decides, and a site that opens the store cannot be missed or mislabelled by hand. Returns
    the caller's own callback unchanged for our own buckets and for local paths, so dev
    behaviour and every test double are untouched by construction.

    The import is lazy and s3-only for the same reason the ingest task's is: this module must
    import on a machine with no boto3.
    """
    if not store_path.startswith("s3://"):
        return get_credentials
    from tessera_embeddings.providers.aws.credentials import icechunk_credentials_for

    return icechunk_credentials_for(store_path, get_credentials)


def _check_assembly_workers(n: int | None) -> None:
    """Reject an assembly worker override that cannot build a pool.

    Checked at entry, not at use: the value is consumed only after the cell's whole GPU
    inference has run, and `n or default` treats 0 as "unset" while passing a negative
    through to `ProcessPoolExecutor(max_workers=<0)`. Either way the cell dies at assembly
    having already burned the expensive half of the fill.
    """
    if n is not None and n < 1:
        raise ValueError(f"n_assembly_workers must be >= 1 when set, got {n}")


def _merge_registry_master(
    registry_root: str | None,
    store_path: str,
    zone: str,
    year: int,
    run_id: str | None,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None,
    s3_region: str | None,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
) -> None:
    """Merge the run file assembly just published into the cell's ``master/`` file. Never raises.

    This is what keeps the master current: every fill merges its cell's run files into the cell's
    existing master file, tile by tile
    (:func:`~tessera_embeddings.storage.registry_master.merge_cell`), so a refill, a new year or
    an update of some tiles reaches consumers as it lands. Called before the tag, because a deliberate refill
    fails at the tag step once its data and run file have landed. Best-effort for the reason
    ``publish_registry_run_file`` is: the cell has committed, and a registry failure must not fail it
    or keep it from being tagged. A failure —
    including ``run_id``'s own run file never having published, which would otherwise rewrite the master
    from the older runs and report success — is logged loudly and leaves the cell stale.
    ``rebuild_registry_measurements.py repair --zones`` rebuilds it once the run file exists.

    A retry of a cell that already landed, or of an update already recorded, runs it again with no
    ``run_id`` (:func:`plan_zone_inference`): a process that died between the commit and this merge
    would otherwise leave the master stale for good, since the retry skips the fill or update.

    The store's live shards for the year are compared with the master's embedded tiles on the way,
    from the manifests alone, and a disagreement is logged at ERROR: no run removes a tile it did
    not write, so a shard cleared by hand would otherwise leave the master describing it. The
    store's run record is checked against the cell's run files too (``store_disagreements``), which
    refuses the update when a run that wrote the year has no run file to describe its tiles.
    """
    if not registry_root:
        return
    # The registry describes the store's groups, so a column half merges its whole column's cell.
    zone = group_and_half(zone)[0]
    try:
        credentials = _store_credentials(store_path, get_credentials)
        repo = open_global_repo(store_path, get_credentials=credentials, region=s3_region)
        session = repo.readonly_session(branch="main")
        node = cast(zarr.Group, zarr.open_group(session.store, mode="r")[zone])
        live = live_shards(session, zone).get(calendar_years(node).index(year), frozenset())
        # The registry sits beside the store, in its bucket, so the store's credential writes it.
        fs, _ = fsspec.url_to_fs(
            registry_root, **(plain_zarr_storage_options(registry_root, credentials, s3_region) or {})
        )
        disagreements = merge_cell(
            fs,
            registry_root,
            zone,
            year,
            run_id=run_id,
            live=live,
            store=lambda: store_year(repo, node, zone, year, shard_writes(repo)),
        )
    except Exception:
        log.exception(
            "Zone %s year %d: registry master NOT merged. The cell is committed, but master/ — what "
            "consumers read — still describes it as it was before this fill. Repair, once the cause "
            "above is resolved: scripts/maintenance/rebuild_registry_measurements.py repair --zones %s --write",
            zone,
            year,
            zone,
        )
        return
    for disagreement in disagreements:
        log.error("Zone %s year %d: registry master and store disagree — %s", zone, year, disagreement)
    log.info("Zone %s year %d: registry master merged", zone, year)


@dataclass(frozen=True)
class _ProvenanceCell:
    """Where one cell's provenance record goes, and how its stores are reached.

    ``zone`` is the fill zone; ``mode`` the run's, ``fill``, ``shards`` or ``holes``.
    """

    store_path: str
    staging_base: str | None
    registry_root: str | None
    zone: str
    year: int
    run_id: str
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None
    s3_region: str | None
    mode: str = "fill"


#: The cell's fields a pending marker records. Whoever settles it supplies the credentials and region afresh.
_MARKED = tuple(f.name for f in fields(_ProvenanceCell) if f.name not in ("get_credentials", "s3_region"))


class Settlement(NamedTuple):
    """What settling one pending marker came to, and why when it was not simply settled."""

    status: Literal["settled", "superseded", "left alone", "failed"]
    reason: str = ""

    def __str__(self) -> str:
        """``status``, or ``status: reason``."""
        return f"{self.status}: {self.reason}" if self.reason else self.status


#: A run's marker that its provenance record is still owed (:func:`_settle_run`). The name, its place at
#: ``{staging_base}/{run_id}/`` and ``created_at`` are a contract with yield-embeddings' campaign
#: health check, which lists these and alerts on an old one.
PROVENANCE_PENDING = "provenance_pending.json"


def _marker_path(staging_base: str, run_id: str) -> tuple[fsspec.AbstractFileSystem, str]:
    """The filesystem of a zone-year's staging and the path on it of one run's pending marker."""
    fs, run_dir = fsspec.url_to_fs(f"{staging_base.rstrip('/')}/{run_id}")
    return fs, f"{run_dir}/{PROVENANCE_PENDING}"


def _mark_provenance_pending(
    cell: _ProvenanceCell,
    embedded: Collection[str],
    refused: Collection[str],
    mosaic_snapshots: Mapping[str, str] | None,
    **cleanup: bool,
) -> dict[str, Any] | None:
    """Write the run's pending marker and return it; ``None``, and nothing written, when no record is owed.

    The marker holds what :func:`_settle_run` needs to publish the record without the fill that
    wrote it: the run, and ``cleanup``, what its fill may delete once the record exists, both of
    ``cleanup_staging`` and ``cleanup_mosaics``. Credentials
    are not in it; whoever publishes derives them afresh. Written ONCE per run: a retry finds it and
    returns it as it is, because the health check ages a marker by when its object was last
    written, and a rewrite would hide provenance that keeps failing. The first fill's ``cleanup``
    therefore stands for the run, whatever a retry is told.
    """
    if not cell.registry_root or not cell.staging_base or not mosaic_snapshots:
        return None
    fs, path = _marker_path(cell.staging_base, cell.run_id)
    fs.invalidate_cache()
    if fs.exists(path):
        with fs.open(path) as f:
            return json.load(f)
    marker = {
        **{name: getattr(cell, name) for name in _MARKED},
        "embedded": sorted(embedded),
        "refused": sorted(refused),
        "mosaic_snapshots": dict(mosaic_snapshots),
        "cleanup_staging": cleanup["cleanup_staging"],
        "cleanup_mosaics": cleanup["cleanup_mosaics"],
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
    with fs.open(path, "w") as f:
        json.dump(marker, f)
    return marker


def _pending_markers(staging_base: str) -> tuple[fsspec.AbstractFileSystem, list[str]]:
    """One zone-year's staging filesystem and the pending markers under it, one per run still owed its record."""
    fs, root = fsspec.url_to_fs(staging_base)
    fs.invalidate_cache()  # another thread, or a delete outside fsspec, may have changed it since this one listed
    try:
        runs = fs.ls(root, detail=False)
    except FileNotFoundError:
        return fs, []
    return fs, [marker for run in runs if fs.exists(marker := f"{run.rstrip('/')}/{PROVENANCE_PENDING}")]


def delete_mosaics_unless_pending(
    mosaic_base: str,
    staging_base: str,
    *,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    strict: bool = False,
) -> None:
    """Delete a landed zone-year's mosaics, unless a run under its ``staging_base`` still owes its provenance record.

    The record's granule lists are read from the mosaics, so they outlive the cell until it is
    published; :func:`_settle_run` deletes them then. ``strict`` is :func:`delete_prefix`'s.
    """
    if _pending_markers(staging_base)[1]:
        log.info("Mosaics %s kept: a run under %s still owes its provenance record", mosaic_base, staging_base)
        return
    delete_prefix(mosaic_base, log=log, strict=strict, all_versions=False)  # campaign buckets are unversioned


def _publish_provenance(
    cell: _ProvenanceCell,
    embedded: Collection[str],
    refused: Collection[str],
    mosaic_snapshots: Mapping[str, str],
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    *,
    copy_workers: int | None = None,
) -> None:
    """Publish the run's provenance record beside the registry, unless it is already there. Raises.

    Transient storage errors are retried as store writes are; a failed check is not, since it would
    fail the same way.
    """
    if _record_published(cell):
        return
    store_credentials = _store_credentials(cell.store_path, cell.get_credentials)
    group_name = group_and_half(cell.zone)[0]
    repo = open_global_repo(cell.store_path, get_credentials=store_credentials, region=cell.s3_region)
    group = cast(zarr.Group, zarr.open_group(repo.readonly_session(branch="main").store, mode="r")[group_name])
    # Scales are (time, y, x) in either band order; embeddings are band-first in v2 (ADR 031).
    scales = cast(zarr.Array, level0(group)["scales"])
    run = ProvenanceRun(
        staging_base=cast(str, cell.staging_base),
        registry_root=cast(str, cell.registry_root),
        zone=group_name,
        year=cell.year,
        run_id=cell.run_id,
        embedded=sorted(embedded),
        refused=sorted(refused),
        mosaic_snapshots=mosaic_snapshots,
        grid_shape=(int(scales.shape[1]), int(scales.shape[2])),
        shard_px=shard_pitch(scales),
        mode=cell.mode,
        fill_zone=cell.zone,
    )
    for attempt in provenance_retrying(log):
        with attempt:
            publish_provenance(run, _access(cell), log, copy_workers=copy_workers)


def _access(cell: _ProvenanceCell) -> ProvenanceAccess:
    """How provenance reaches the mosaics, with the caller's credential, and the registry, with the store's."""
    return ProvenanceAccess(
        cell.get_credentials, _store_credentials(cell.store_path, cell.get_credentials), cell.s3_region
    )


def _record_published(cell: _ProvenanceCell) -> bool:
    """Whether the run's record exists. It is published under the store group, as the registry is."""
    group_name = group_and_half(cell.zone)[0]
    return provenance_published(cast(str, cell.registry_root), group_name, cell.year, cell.run_id, _access(cell))


def _published(
    cell: _ProvenanceCell,
    marker: Mapping[str, Any],
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    **publishing: Any,  # noqa: ANN401 — `_publish_provenance`'s `copy_workers`
) -> bool:
    """Publish the marked run's record; ``False`` when that failed, which is logged."""
    try:
        _publish_provenance(cell, marker["embedded"], marker["refused"], marker["mosaic_snapshots"], log, **publishing)
    except Exception:
        log.exception(
            "Provenance FAILED for zone=%s year=%d run_id=%s: the run's marker, staging and mosaics are kept. "
            "If a publish-zone-provenance flow run logged this, retry it; otherwise run the "
            "sweep-pending-provenance flow once no live fill or provenance run lists this zone-year.",
            *(cell.zone, cell.year, cell.run_id),
        )
        return False
    return True


def _run_recorded(cell: _ProvenanceCell) -> Literal["recorded", "superseded", "unrecorded"]:
    """How the store records ``cell``'s run, for :func:`_settle_run`.

    Recorded: its zone-year is complete with the run in it, as the year's run, one a refill
    replaced, or an update. Superseded: a fill's run missing from a complete zone-year, which
    another run finished. The completeness mark and the run record land in one commit.
    """
    node = _open_zone(cell.store_path, cell.zone, get_credentials=cell.get_credentials, s3_region=cell.s3_region)[2]
    if node is None or not cell_complete(node, cell.year, group_and_half(cell.zone)[1]):
        return "unrecorded"
    heads = year_runs(node.attrs.get("runs"), cell.year)
    updates = cast(dict, node.attrs.get(UPDATES_ATTR) or {}).get(str(cell.year), [])
    replaced = [entry for head in heads for entry in head.get("previous", [])]
    if any(entry.get("run_id") == cell.run_id for entry in (*heads, *replaced, *updates)):
        return "recorded"
    return "superseded" if cell.mode == "fill" else "unrecorded"


def _settle_run(
    cell: _ProvenanceCell,
    marker: Mapping[str, Any],
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    *,
    copy_workers: int | None = None,
) -> Settlement:
    """Finish what one marked run still owes and return what happened. Never raises.

    The one place a marked run's staging and mosaics are deleted, and only on what storage says:

    - **The store does not record the zone-year complete** (:func:`_run_recorded`), or the run is
      an update's and is not in it: left alone. A re-run would resume from its staging, whether or
      not its record is already published.
    - **Superseded, a fill's run whose zone-year another run completed:** it owes no record, so
      none is published, and its marker, staging and mosaics go as a recorded run's do.
    - **Recorded, no record yet:** the record is published first (:func:`_publish_provenance`).
    - **Recorded, with its record:** the marker goes, then what the marker says its fill may
      delete: the run's staging, then the zone-year's mosaics once no run of it is marked. The
      marker goes first because mosaics are never deleted under one; if a delete then fails the
      marker is written back, so the run is still owed its cleanup and nothing reclaims its mosaics.
    - **The marker is already gone:** settled, by the other of the fill and its provenance run, which
      can both see the commit and the record when they end together.

    A failure is logged and leaves the run marked, so running this again is how it is retried.
    """
    outcome = Settlement("failed", "see the log; the run is kept as it was")
    try:
        if (recorded := _run_recorded(cell)) == "unrecorded":
            return Settlement("left alone", "the store does not record its zone-year complete with this run in it")
        if recorded == "recorded" and not _published(cell, marker, log, copy_workers=copy_workers):
            return outcome
        staging_base = cast(str, cell.staging_base)
        fs, path = _marker_path(staging_base, cell.run_id)
        fs.invalidate_cache()
        if not fs.exists(path):
            return Settlement("settled", "its marker was already gone")
        fs.rm(path)
        try:
            if marker["cleanup_staging"]:
                ZarrWriter(staging_base).cleanup_staging(cell.run_id, log)
            if marker["cleanup_mosaics"]:
                mosaic_base = next(iter(marker["mosaic_snapshots"])).rstrip("/").rsplit("/", 1)[0]
                delete_mosaics_unless_pending(mosaic_base, staging_base, log=log, strict=True)
        except Exception:
            fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
            with fs.open(path, "w") as f:
                json.dump(marker, f)
            raise
        outcome = Settlement("settled") if recorded == "recorded" else Settlement("superseded", "no record owed")
        log.info("Provenance %s for zone=%s year=%d run_id=%s", outcome, cell.zone, cell.year, cell.run_id)
    except Exception:
        log.exception(
            "Could not settle the pending provenance of zone=%s year=%d run_id=%s; what is left of its run is kept",
            *(cell.zone, cell.year, cell.run_id),
        )
    return outcome


def settle_provenance(
    staging_bases: Iterable[str],
    access: ProvenanceAccess | None = None,
    *,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    copy_workers: int | None = None,
    busy: Callable[[str, int], str | None] | None = None,
) -> dict[str, Settlement]:
    """Settle every pending marker under these staging prefixes (:func:`_settle_run`); each one's outcome, by path.

    Never raises. ``busy(zone, year)`` giving a reason leaves a marker alone; it is asked before
    the store is read, so a fill that completes the zone-year later was already seen. ``access``
    gives the buckets' credentials, as its ``mosaic_credentials``, and the region.
    """
    access, outcomes = access or ProvenanceAccess(), dict[str, Settlement]()
    for staging_base in staging_bases:
        try:
            fs, markers = _pending_markers(staging_base)
        except Exception:
            log.exception("Could not list pending provenance under %s", staging_base)
            outcomes[staging_base] = Settlement("failed", "its markers could not be listed")
            continue
        for path in markers:
            outcomes[path] = Settlement("failed", "its marker or the fills still running could not be read")
            try:
                with fs.open(path) as f:
                    marker = json.load(f)
                cell = _marked_cell(marker, access)
                if busy is not None and (reason := busy(cell.zone, cell.year)):
                    outcomes[path] = Settlement("left alone", reason)
                else:
                    outcomes[path] = _settle_run(cell, marker, log, copy_workers=copy_workers)
            except Exception:
                log.exception("Could not read the pending provenance at %s; its run is kept", path)
    return outcomes


def _marked_cell(marker: Mapping[str, Any], access: ProvenanceAccess) -> _ProvenanceCell:
    """The run a pending marker describes, reached with ``access``'s credentials and region."""
    return _ProvenanceCell(
        **{name: marker[name] for name in _MARKED},
        get_credentials=access.mosaic_credentials,
        s3_region=access.s3_region,
    )


def publish_marked_run(
    staging_base: str,
    run_id: str,
    access: ProvenanceAccess,
    *,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    copy_workers: int | None = None,
) -> Settlement:
    """Publish one marked run's record, then settle the run (:func:`_settle_run`): a provenance flow run's work.

    Publishes before it reads the store, as its fill commits before it looks for the record, so
    whichever of the two ends second sees both and settles. ``left alone`` means the commit has not
    landed yet, and the fill settles after it does. A run with no marker is already settled.
    """
    fs, path = _marker_path(staging_base, run_id)
    fs.invalidate_cache()
    if not fs.exists(path):
        return Settlement("settled", "no pending marker")
    with fs.open(path) as f:
        marker = json.load(f)
    cell = _marked_cell(marker, access)
    if not _published(cell, marker, log, copy_workers=copy_workers):
        return Settlement("failed", "the record was not published; see the log")
    return _settle_run(cell, marker, log)


#: Starts a run's provenance on its own flow run, given its ``zone``, ``year``, ``staging_base`` and ``run_id``.
DispatchProvenance = Callable[[str, int, str, str], object]


@contextmanager
def _provenance_beside_the_write(
    cell: _ProvenanceCell,
    marker: Mapping[str, Any] | None,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    *,
    dispatch: DispatchProvenance | None,
    settle: Callable[[Callable[[], object]], object],
    publish: Callable[[Callable[[], object]], object],
    copy_workers: int | None = None,
) -> Generator[bool]:
    """Start the marked run's provenance on its own flow run, then let the block write, commit and tag.

    Yields whether a record is owed: ``False`` when ``marker`` is ``None``. After a clean block the
    commit has landed, and the fill settles the run (:func:`_settle_run`, which publishes a missing
    record first) when nothing was dispatched or the dispatch raised, through ``publish``, or when the
    record already exists, through ``settle``. Otherwise the provenance run settles it when it ends
    (:func:`publish_marked_run`): each side writes before it looks for the other's write, so
    whichever ends second sees both. A failed block settles nothing.
    """
    if marker is None:
        yield False
        return
    dispatched = False
    if dispatch is not None:
        try:
            dispatch(cell.zone, cell.year, cast(str, cell.staging_base), cell.run_id)
            dispatched = True
        except Exception:
            log.exception(
                "Provenance dispatch FAILED for zone=%s year=%d run_id=%s; this fill publishes it after its commit",
                *(cell.zone, cell.year, cell.run_id),
            )
    yield True
    try:
        if dispatched and not _record_published(cell):
            return
    except Exception:
        log.exception(
            "Could not check for the provenance record of zone=%s year=%d run_id=%s; "
            "its provenance run or the sweep settles it",
            *(cell.zone, cell.year, cell.run_id),
        )
        return
    (settle if dispatched else publish)(lambda: _settle_run(cell, marker, log, copy_workers=copy_workers))


# jscpd:ignore-start: Args shared with assemble_zone_year
def fill_zone_year(
    *,
    store_path: str,
    zone: str,
    year: int,
    land_mask_path: str,
    mosaic_base: str,
    staging_base: str,
    # Root of the published registry dataset; from `BucketPaths.optical_registry`. None writes
    # no run file. Mirrors `staging_base`: a location the CALLER resolves.
    registry_root: str | None = None,
    config: InferenceConfig,
    num_actors: int,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    run_id: str | None = None,
    n_assembly_workers: int | None = None,
    cleanup_staging: bool = True,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
    on_actor_retire: Callable[[str], None] | None = None,
    on_fleet_demand: Callable[[int], None] | None = None,
    fault: ArmedFault | None = None,
    input_coverage: dict | None = None,
    update: UpdateTarget | None = None,
    empty_reason: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fill one (zone, year): mask → inference → shard assembly → tag.

    :func:`infer_zone_year` and :func:`assemble_zone_year` run back to back — the right shape
    for a standalone single-cell fill. The multi-zone sequential runner calls the two phases
    separately so a cell's assembly can trail behind the next cell's inference on a shared
    cluster.

    Args:
        store_path: URI of the global Icechunk repo (``BucketPaths.global_store()``).
        zone: Fill zone, e.g. ``"utm33s"`` (a column half) or ``"01N"`` (ADRs 037, 038).
        year: Campaign calendar year — must be on the group's pre-allocated axis.
        land_mask_path: Partner-supplied boolean zarr on the zone pixel grid.
        mosaic_base: Base path of the zone's ingest mosaic stores.
        staging_base: Base path for staged inference output.
        registry_root: Root of the published registry dataset
            (:meth:`BucketPaths.optical_registry`). One Parquet run file per cell lands under it,
            a row per live tile, because the year's summary in the store is pooled and cannot
            say which refused tile came closest to the depth cutoff. ``None`` writes no run file.
        config: Inference configuration; ``config.chunk_size`` must equal the group's shard
            size (1 tile == 1 shard, D3).
        num_actors: Ray inference actor count.
        log: Logger (e.g. Prefect's run logger downstream).
        run_id: Run identifier; a fresh one is minted when omitted. Reuse a prior run's id to
            resume it (staged tiles are skipped, the year index overwritten idempotently).
        n_assembly_workers: Assembly worker-process count; defaults to ``AssemblyConfig``
            sizing from the live-tile count.
        cleanup_staging: Delete staged tiles after a successful fill.
        get_credentials: Optional icechunk credential callback (actors + store).
        s3_region: Optional S3 region override for the global store.
        on_actor_retire: Optional callback when a misbehaving actor is retired (the AWS
            provider injects an EC2 terminator).
        on_fleet_demand: Optional callback ``(want_gpus) -> None`` letting the AWS provider
            publish a per-instance-type fleet request; see ``providers.aws.fleet_mix``.
        input_coverage: How much of the requested window the input mosaics actually held,
            measured by the fill's preflight and recorded on the year. The mosaics are
            deleted once a cell lands, so this is the only lasting record of it.
        fault: Supervised-drill hook, forwarded to the assembly phase. Inert unless the run
            was armed for a fault this path hosts and for this cell
            (:mod:`tessera_embeddings.config.fault_injection`).
        update: Run a targeted update of this already-filled cell instead of filling it
            (:func:`plan_zone_inference`, :func:`assemble_zone_year`).
        empty_reason: Mark the cell complete with no data for this reason, live land or not
            (:func:`plan_zone_inference`).

    Returns:
        Summary dict: zone, year, run_id, snapshot_id, tag, tile counts,
        inference outcome counts, ``empty`` flag, and elapsed seconds.
    """
    # jscpd:ignore-end
    _check_assembly_workers(n_assembly_workers)
    handoff = infer_zone_year(
        store_path=store_path,
        zone=zone,
        year=year,
        land_mask_path=land_mask_path,
        mosaic_base=mosaic_base,
        staging_base=staging_base,
        config=config,
        num_actors=num_actors,
        log=log,
        run_id=run_id,
        get_credentials=get_credentials,
        s3_region=s3_region,
        on_actor_retire=on_actor_retire,
        on_fleet_demand=on_fleet_demand,
        update=update,
        registry_root=registry_root,
        empty_reason=empty_reason,
    )
    return assemble_zone_year(
        handoff,
        store_path=store_path,
        staging_base=staging_base,
        registry_root=registry_root,
        optical_min_obs=config.optical_min_obs,
        log=log,
        n_assembly_workers=n_assembly_workers,
        cleanup_staging=cleanup_staging,
        get_credentials=get_credentials,
        s3_region=s3_region,
        fault=fault,
        input_coverage=input_coverage,
    )


@dataclass
class ZonePlan:
    """Everything a (zone, year) fill knows before any GPU work starts.

    Produced by :func:`plan_zone_inference`; consumed either by :func:`infer_zone_year`
    (a per-cell ``run_inference`` over ``live``) or by the chained multi-zone runner, which
    enqueues ``live`` into a shared scheduler session and reassembles a
    :class:`ZoneFillHandoff` from the streamed results.
    """

    zone: str
    year: int
    run_id: str
    t0: float
    summary: dict[str, Any]
    live: list[ChunkSpec]
    # Terminal result (already-complete cell, or all-ocean empty fill —
    # committed and tagged during planning). When set, there is nothing to
    # infer or assemble.
    done: dict[str, Any] | None = None
    # The targeted update this cell runs for, carried to assembly through the handoff.
    update: UpdateTarget | None = None
    # Each active mosaic store's snapshot, sampled once here (`mosaic_snapshots`).
    mosaic_snapshots: dict[str, str] | None = None


def mosaic_snapshots(
    mosaic_base: str,
    s1_orbit: str,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
) -> dict[str, str]:
    """Each active mosaic store's current snapshot, by store path. Sampled once per cell.

    Every actor opens its mosaics at these snapshots and the provenance export reads them, so the
    model and the record describe one version even if something commits to a mosaic mid-fill. Free
    at read time: opening a branch resolves to a snapshot anyway. An orbit with no store is absent.
    """
    pins: dict[str, str] = {}
    for store in ["reflectance", *(f"sar_{orbit}" for orbit in _active_orbits(s1_orbit))]:
        path = f"{mosaic_base}/{store}.zarr"
        try:
            pins[path] = open_repo(path, get_credentials=get_credentials, region=s3_region).lookup_branch("main")
        except icechunk.IcechunkError as exc:
            if not is_missing_repo(exc):
                raise
    return pins


def preflight_destination(
    *,
    store_path: str,
    zone: str,
    year: int,
    get_credentials: Callable[[], Any] | None = None,
    s3_region: str | None = None,
) -> None:
    """Can the seeded destination hold what a fill will write? One metadata read, no fleet.

    **The point of this function is WHERE it can be called from.** The same check runs inside
    :func:`plan_zone_inference`, already far earlier than assembly — but the single-cell
    Prefect flow provisions its GPU cluster and only then calls the fill, so a mismatch there
    is caught after the fleet is up and billing. This is callable before the cluster exists,
    needs nothing but the store, and raises the same error with the same message.

    Left in both places deliberately: a caller that forgets it still fails before inference
    rather than at assembly, and a caller that remembers pays one metadata read to fail before
    it spends anything at all.

    Raises:
        ValueError: If the zone is not seeded, if a REQUIRED array is missing from it, or if its
            arrays disagree with the layout the staging writer produces (dtype or logical attrs).
    """
    _, _, node = _require_zone(store_path, zone, get_credentials=get_credentials, s3_region=s3_region)
    # PRESENCE OF THE REQUIRED ARRAYS, which the type check deliberately does not test: it skips
    # an absent array so an older store missing an OPTIONAL carried variable still fills. That
    # tolerance is right for the optional set and wrong for `embeddings`/`scales` — a zone
    # missing one of those passed this preflight, provisioned a GPU fleet, ran a full inference,
    # and was rejected by assembly afterwards. Absent is a different fault from mistyped.
    missing = [var for var in REQUIRED_VARS if var not in level0(node)]
    if missing:
        raise ValueError(
            f"{zone} year {year}: the seeded zone group is missing required array(s) {missing} — "
            f"assembly cannot write a cell without them. Re-seed the zone group (D1) before filling."
        )
    check_destination_types(level0(node), GLOBAL, where=f"{zone} year {year}")


def _assert_on_zone_grid(node: zarr.Group, zone: str, label: str, store_path: str, coords: SpatialCoords) -> None:
    """Raise unless ``coords`` lie exactly on the seeded zone group's pixel grid."""
    arrays = level0(node)
    _, ny, nx = cast(zarr.Array, arrays["scales"]).shape
    zone_crs = node.attrs.get("crs")
    y_name, x_name = spatial_dims_of(node)  # the group's own names: v1.1 northing/easting, later y/x
    z_north = cast(zarr.Array, arrays[y_name])
    z_east = cast(zarr.Array, arrays[x_name])
    # Absolute half-pixel tolerance, NOT np.isclose's default relative one: at a ~9.3e6 m
    # northing the default rtol=1e-5 would admit ~93 m (~9 px) of drift. A real shift is
    # >=1 px (10 m); half a pixel (5 m) sits above float32 coordinate roundtrip (~1 m at this
    # magnitude) yet below one pixel.
    atol = PIXEL_M / 2

    total_y, total_x = len(coords.northing), len(coords.easting)
    if (total_y, total_x) != (ny, nx):
        raise ValueError(
            f"{label} grid ({total_y} x {total_x}) at {store_path} does not match "
            f"zone {zone}'s grid ({ny} x {nx}) — the campaign ingest must cover the zone extent exactly."
        )
    if coords.crs != zone_crs:
        raise ValueError(
            f"{label} CRS {coords.crs!r} at {store_path} does not match zone {zone}'s CRS "
            f"{zone_crs!r} — a wrong-zone mosaic would be written positionally and misgeoreferenced."
        )
    endpoints_match = (
        np.isclose(coords.northing[0], z_north[0], rtol=0.0, atol=atol)
        and np.isclose(coords.northing[-1], z_north[-1], rtol=0.0, atol=atol)
        and np.isclose(coords.easting[0], z_east[0], rtol=0.0, atol=atol)
        and np.isclose(coords.easting[-1], z_east[-1], rtol=0.0, atol=atol)
    )
    if not endpoints_match:
        raise ValueError(
            f"{label} coordinates at {store_path} (northing {coords.northing[0]}..{coords.northing[-1]}, "
            f"easting {coords.easting[0]}..{coords.easting[-1]}) do not lie on zone {zone}'s grid — "
            "shifted or reversed axes would silently misgeoreference the fill."
        )
    # Length, CRS and endpoints still do not pin an axis: a REORDERED or non-affine
    # interior satisfies all three, and inference writes positionally onto the seeded
    # grid, so such a mosaic would publish real pixels at the wrong coordinates with
    # nothing to signal it. Hence the COMPLETE coordinate vectors, element-wise against
    # the seeded axes, rather than a spacing test — a per-step tolerance must admit float
    # round-trip noise, and whatever it admits per step an adversarial axis accumulates
    # (half a pixel of slack permits a 5-to-15 m stride, and a pattern that wanders and
    # returns still matches length and both endpoints). Two 1-D reads per store, once per
    # fill. The campaign's own ingest cannot produce a bad axis (odc builds every load
    # against the zone geobox), but `ingest=False` accepts an operator-staged mosaic, and
    # that path is supported.
    for axis, values, seeded in (
        (y_name, coords.northing, z_north),
        (x_name, coords.easting, z_east),
    ):
        got = np.asarray(values, dtype="float64")
        want = np.asarray(seeded[:], dtype="float64")
        # atol is a float round-trip allowance, NOT a geometric one: coordinates round-trip
        # through float32 at ~1 m near a 9.3e6 m northing, and any real displacement is a
        # whole pixel (10 m).
        bad = ~np.isclose(got, want, rtol=0.0, atol=1.0)
        if bad.any():
            i = int(np.argmax(bad))
            raise ValueError(
                f"{label} {axis} at {store_path} does not match zone {zone}'s seeded axis: "
                f"index {i} is {got[i]} where the grid says {want[i]} "
                f"({int(bad.sum())} of {got.size} coordinates differ). Length, CRS and "
                "endpoints all match, so this is a reordered or non-affine interior — "
                "inference writes positionally and would misgeoreference those pixels silently."
            )


def _live_tile_bitmap(
    land_mask_path: str,
    zone: str,
    node: zarr.Group,
    *,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None,
    s3_region: str | None,
) -> np.ndarray:
    """The zone's ``tile_live_2048`` bitmap, after checking the coverage group matches the seeded
    zone group ``node``: its zone, CRS, pixel grid and tile grid.
    """
    scales = cast(zarr.Array, level0(node)["scales"])
    _, ny, nx = scales.shape
    shard_px, zone_crs = shard_pitch(scales), node.attrs.get("crs")
    cov = open_store_as_zarr_group(land_mask_path, group=zone, get_credentials=get_credentials, region=s3_region)
    cov_zone = cov.attrs.get("zone")
    cov_crs = cov.attrs.get("crs")
    cov_shape = list(cast("list[int]", cov.attrs.get("grid_shape", [])))
    if cov_zone != zone or cov_crs != zone_crs or cov_shape != [ny, nx]:
        raise ValueError(
            f"Coverage group for {zone} at {land_mask_path} has zone={cov_zone!r} crs={cov_crs!r} "
            f"grid_shape={cov_shape} — expected zone={zone!r} crs={zone_crs!r} grid_shape={[ny, nx]}. "
            "A wrong-zone coverage mask would be read positionally and misclassify tiles."
        )
    tile_live = np.asarray(cast("zarr.Array", cov["tile_live_2048"]), dtype=bool)
    n_tile_rows, n_tile_cols = ny // shard_px, nx // shard_px
    if tile_live.shape != (n_tile_rows, n_tile_cols):
        raise ValueError(
            f"Coverage bitmap for {zone} has tile_live shape {tile_live.shape} but the zone's tile grid is "
            f"({n_tile_rows}, {n_tile_cols}) — the coverage build is inconsistent with the seeded grid."
        )
    return tile_live


def _ensure_tagged(
    repo: icechunk.Repository,
    zone: str,
    year: int,
    tag: str,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
) -> str:
    """The snapshot of a landed cell's tag, creating the tag on ``main`` if a crash skipped it."""
    if tag in repo.list_tags():
        snapshot = repo.lookup_tag(tag)
        log.info("Zone %s year %d already complete and tagged (%s) — nothing to do", zone, year, tag)
    else:
        snapshot = repo.lookup_branch("main")
        tag_zone_year(repo, zone, year, snapshot_id=snapshot)
        log.info("Zone %s year %d landed but was untagged (crash before tag) — tagged %s", zone, year, tag)
    return snapshot


def plan_zone_inference(
    *,
    store_path: str,
    zone: str,
    year: int,
    land_mask_path: str,
    mosaic_base: str,
    config: InferenceConfig,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    run_id: str | None = None,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
    update: UpdateTarget | None = None,
    registry_root: str | None = None,
    empty_reason: Mapping[str, str] | None = None,
) -> ZonePlan:
    """Validate a (zone, year) cell and enumerate its live tiles — no GPU work.

    Everything :func:`infer_zone_year` does before ``run_inference``: seeded/axis/window
    validation, the coverage-mask read (with identity checks), the live-tile enumeration, and
    the mosaic grid asserts. Terminal cells — already complete (retagged here) or all-ocean
    (marked complete empty, committed and tagged here) — come back with ``ZonePlan.done`` set.

    A cell that already landed, or an update already recorded there, also has its registry master
    merged again (``registry_root``; :func:`_merge_registry_master`). Every retry of a landed cell is
    planned, by every runner, so this is the one place a run that died between its commit and its
    merge is caught up.

    ``update`` plans a targeted update instead (:mod:`tessera_embeddings.storage.update`). The
    cell must already be complete, and is done once the update has recorded itself there; its
    live tiles are the mask's narrowed to the update's shards; the store is pinned under the
    update's base tag before anything is written; and in ``holes`` mode each tile is given its
    hole mask, a tile with no holes dropping out as kept. Nothing is ever marked or tagged.

    ``empty_reason`` marks a cell with live land complete empty too, recording why: the campaign
    passes it when the optical preflight found the catalogue holds nothing over that land.
    """
    t0 = time.monotonic()
    run_id = run_id or run_id_prefix(config.model_version) + uuid.uuid4().hex[:12]

    # The seeded zone group is the grid authority.
    repo, root, node = _require_zone(store_path, zone, get_credentials=get_credentials, s3_region=s3_region)
    half = group_and_half(zone)[1]

    # The store's minimum-depth rule is part of its write-once root identity, so the store —
    # not this call's config — is the authority on what rule its zones are filled under. A fill
    # applies exactly that rule. An update may apply a looser one, which its flow takes from the
    # plan and checks before any ingest; the runner sees only the config. The Prefect adapter
    # substitutes the value into the config before calling; this ASSERTS it rather than trusting
    # it, so the domain API is safe to call directly. Free: `root` is already open above. A check
    # and not a substitution, deliberately: silently replacing a caller's value would let a direct
    # caller believe it had configured a line it had not, the same class of surprise as the gap it
    # closes.
    raw_rule = root.attrs.get("optical_min_obs")
    store_rule = int(cast("int", raw_rule)) if raw_rule is not None else None
    rule = store_rule if update is None else applied_optical_min_obs(store_rule, config.optical_min_obs)
    if config.optical_min_obs != rule:
        raise ValueError(
            f"This run would apply optical_min_obs={config.optical_min_obs!r} to {zone}-{year}, but "
            f"{store_path} advertises {store_rule!r}. Filling one zone under a different line than the "
            "store states is undetectable afterwards, because a refused pixel is indistinguishable from "
            "one with no optical input. Pass the store's value, or plan an update with a looser line of "
            "its own (plan_update.py --optical-min-obs)."
        )
    # Validate the year BEFORE any expensive work: assemble_global re-checks,
    # but hitting that check after hours of GPU inference would be brutal.
    if time_index_of(level0(node), year_timestamp(year)) is None:
        raise ValueError(
            f"Year {year} is not on {zone}'s pre-allocated time axis — "
            "add a year later than the store's last with seed-global-store (ADR-008 D1)."
        )
    # STRICT calendar-year gate: the window must be EXACTLY Jan-Dec of `year` (see the
    # callee for why the whole month set is compared). The global store's time points are
    # window STARTS — each slot's coordinate is Jan 1 of its year, fixed at seeding — so a
    # window that merely overlaps `year`, a rolling Feb-Jan say, would sit at a coordinate
    # outside its own real interval (violating CF §7.1 bounds containment) and be permanently
    # mislabeled under the write-once zone-year tag; and one slot per year cannot hold two
    # window phases anyway. Label accuracy is the invariant: `time_convention="calendar_year"`
    # is a GUARANTEE and the seeded `time_bnds` ([Jan 1 of y, Jan 1 of y+1) per slot) state
    # each slot's true interval. Non-calendar 12-month windows belong in a store whose time
    # points ARE the windows: today the single-ROI `12mo_window_end` path (assemble(): time =
    # window-end label, extendable axis), or at zone scale the ADR-011 windowed-variant
    # design (slots declared at other start months).
    assert_calendar_year_window(config.time_window, year)

    # Idempotent retry: a cell that already landed is done — re-running it would produce a new
    # snapshot that tag_zone_year rightly refuses to move the tag to. If the crash hit between
    # the fill commit and the tag, tag the current tip now (the fill commit is an ancestor, so
    # retention holds; see mark_zone_year_empty's attribution note) instead of re-inferring.
    # Zone-year tags are write-once forever — icechunk forbids tag-name reuse even after
    # deletion — so deliberate refills need a fresh tag name.
    if update is not None:
        check_radar_policy(update, allow_s2_only=config.allow_s2_only)
        state = update_state(node, year, update.name, half)
        if state == "not_complete":
            raise ValueError(
                f"Update {update.name!r} targets {zone}-{year}, which has not been filled. An update "
                "inserts into existing data; filling the year is the campaign's job."
            )
        if state == "done":
            log.info("Zone %s year %d: update %s already recorded — nothing to do", zone, year, update.name)
            _merge_registry_master(
                registry_root,
                store_path,
                zone,
                year,
                None,
                get_credentials=get_credentials,
                s3_region=s3_region,
                log=log,
            )
            result = {"zone": zone, "year": year, "run_id": run_id, "update": update.name, "already_recorded": True}
            return ZonePlan(zone=zone, year=year, run_id=run_id, t0=t0, summary={}, live=[], done=result, update=update)
        # Nor may a pending update tighten what an earlier, looser update embedded here. The flows
        # check this before any ingest; asserted again so a direct caller cannot skip it. After the
        # recorded branch, so rerunning an update that already landed still works.
        check_no_tightening(repo, update.name, rule, [(zone, year)])
    tag = zone_year_tag(zone, year)
    if update is None and cell_complete(node, year, half):
        snapshot = _ensure_tagged(repo, zone, year, tag, log)
        _merge_registry_master(
            registry_root, store_path, zone, year, None, get_credentials=get_credentials, s3_region=s3_region, log=log
        )
        result = {
            "zone": zone,
            "year": year,
            "run_id": run_id,
            "already_complete": True,
            "snapshot_id": snapshot,
            "tag": tag,
            "elapsed_sec": time.monotonic() - t0,
        }
        return ZonePlan(zone=zone, year=year, run_id=run_id, t0=t0, summary={}, live=[], done=result)

    scales = cast(zarr.Array, level0(node)["scales"])
    _, ny, nx = scales.shape
    shard_px = shard_pitch(scales)
    if config.chunk_size != shard_px:
        raise ValueError(
            f"config.chunk_size={config.chunk_size} but {zone} shards are {shard_px} px — "
            "the global write path requires 1 inference tile == 1 shard (ADR-008 D3)."
        )

    # CAN THIS DESTINATION HOLD WHAT WE ARE ABOUT TO WRITE? One metadata read here, rather than
    # the same answer from assembly after the fleet has run: on 2026-08-18 two fills each spent
    # their whole inference before dying on a seeded dtype the staging writer cannot produce.
    # Beside the shard-pitch check above because it is the same kind of gate.
    check_destination_types(level0(node), GLOBAL, where=f"{zone} year {year}")

    # Read the coverage mask BEFORE the mosaic: an all-ocean cell, whose ingest mosaic may
    # never have been created, must reach the empty-cell path below rather than fail on a
    # missing reflectance store. The land mask is this zone's coverage group in the mask repo
    # (ADR-010): registry-derived tile-liveness bitmaps, not a pixel mask. Its identity is
    # validated by attrs because all 60 same-hemisphere zones share one grid shape, so a
    # wrong-zone mask would be read positionally and silently misclassify tiles, permanently
    # tagging the cell empty. Guarding zone + CRS + grid_shape closes that hole.
    tile_live = _live_tile_bitmap(land_mask_path, zone, node, get_credentials=get_credentials, s3_region=s3_region)
    tile_live = narrow_tile_live(tile_live, None if update is None else update.tiles)

    # 1 inference tile == 1 shard == 1 coverage tile (ADR-008 D3), so a chunk's (row, col) ARE
    # its coverage-bitmap indices: liveness is a direct lookup, not the per-tile windowed read
    # the single-ROI pixel mask needs.
    chunks = enumerate_chunks(ny, nx, shard_px)
    live = [c for c in chunks if bool(tile_live[c.row, c.col])]
    if update is not None and update.on_skip == "clear":
        # Clearing only reaches tiles the mask calls land, so a listed dead tile would keep its old
        # data while the update recorded the cell as done.
        dead = sorted(set(update.tiles or ()) - {c.label for c in live})
        if dead:
            raise ValueError(
                f"Update {update.name!r} would clear {dead} in {zone}/{year}, but its mask has no land "
                "there, so they would never be written. Plan them under a mask where they are land, or "
                "leave them out."
            )
    log.info(
        "Zone %s year %d: %d/%d tiles are live in the campaign coverage mask (run %s)",
        zone,
        year,
        len(live),
        len(chunks),
        run_id,
    )

    summary: dict[str, Any] = {
        "zone": zone,
        "year": year,
        "run_id": run_id,
        "total_tiles": len(chunks),
        "live_tiles": len(live),
    }

    if update is not None:
        # BEFORE the first write of the whole update, which some cell's planning always precedes.
        pin_tag(repo, base_tag(update.name))
        if update.mode == "holes":
            holes = stage_hole_masks(
                node,
                year_index=cast(int, time_index_of(level0(node), year_timestamp(year))),
                chunks=live,
                # Per destination store: a mask describes one store's holes, and one plan may be run
                # against more than one store sharing the inputs bucket.
                prefix=f"{update.holes}/{store_key(store_path)}",
            )
            update = dataclasses.replace(update, kept=tuple(sorted(c.label for c in live if c.label not in holes)))
            live = [dataclasses.replace(c, pixels=holes[c.label]) for c in live if c.label in holes]
            log.info(
                "Zone %s year %d: update %s infers the holes of %d tile(s); %d have none and are kept",
                zone,
                year,
                update.name,
                len(live),
                len(update.kept),
            )
        summary |= {"update": update.name, "live_tiles": len(live)}
        if not live:
            # Nothing to infer is still an answer, and recording it is what stops the cell being
            # dispatched again. Never marked empty: the cell keeps everything it held.
            snapshot = commit_update_record(
                repo,
                zone,
                year,
                record=update_record(
                    update, run_id=run_id, written=[], kept=update.kept, optical_min_obs=config.optical_min_obs
                ),
            )
            result = {**summary, "snapshot_id": snapshot, "elapsed_sec": time.monotonic() - t0}
            return ZonePlan(zone=zone, year=year, run_id=run_id, t0=t0, summary={}, live=[], done=result, update=update)

    if not live or empty_reason:
        # A no-data cell (all-ocean, or no optical imagery over its land) still lands:
        # years_complete + provenance in one commit, then the zone-year tag. Terminal here — no
        # staging exists, so assembly has nothing to do.
        snapshot = mark_zone_year_empty(repo, zone, year, run_id=run_id, reason=empty_reason)
        tag = tag_zone_year(repo, zone, year, snapshot_id=snapshot)
        result = {**summary, "empty": True, "snapshot_id": snapshot, "tag": tag, "elapsed_sec": time.monotonic() - t0}
        why = "has no optical imagery over its land" if empty_reason else "has no land under the mask"
        log.info("Zone %s year %d %s — marked complete empty (%s)", zone, year, why, tag)
        return ZonePlan(zone=zone, year=year, run_id=run_id, t0=t0, summary={}, live=[], done=result)

    # Live tiles will be inferred, so EVERY active mosaic store must sit on the zone grid
    # EXACTLY (campaign contract), not just dimensionally: every zone in a hemisphere shares
    # the same pixel extent, so a same-shaped store for the WRONG zone (or a shifted/reversed
    # grid) would pass a shape check and be written positionally, silently misgeoreferencing
    # the fill. The SAR stores are read by positional slice (_load_sar_orbit) with no coords
    # of their own, so a stale child SAR store or a hand-provided `mosaic_base` on a different
    # grid than reflectance would otherwise slip through. Validate reflectance AND each active
    # SAR orbit against the seeded group, the grid authority. (Read only now — an all-ocean
    # cell already returned above without touching the mosaic, which may not even exist.)
    _assert_on_zone_grid(
        node,
        zone,
        "Mosaic reflectance",
        f"{mosaic_base}/reflectance.zarr",
        read_spatial_coords(mosaic_base, get_credentials=get_credentials, s3_region=s3_region),
    )
    for orbit in _active_orbits(config.s1_orbit):
        sar_path = f"{mosaic_base}/sar_{orbit}.zarr"
        _assert_on_zone_grid(
            node,
            zone,
            f"Mosaic SAR {orbit}",
            sar_path,
            read_store_spatial_coords(sar_path, get_credentials=get_credentials, s3_region=s3_region),
        )

    return ZonePlan(
        zone=zone,
        year=year,
        run_id=run_id,
        t0=t0,
        summary=summary,
        live=live,
        update=update,
        mosaic_snapshots=mosaic_snapshots(
            mosaic_base, config.s1_orbit, get_credentials=get_credentials, s3_region=s3_region
        ),
    )


# jscpd:ignore-start: explicit keyword signature and Args, mirroring fill_zone_year
def infer_zone_year(
    *,
    store_path: str,
    zone: str,
    year: int,
    land_mask_path: str,
    mosaic_base: str,
    staging_base: str,
    config: InferenceConfig,
    num_actors: int,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    run_id: str | None = None,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
    on_actor_retire: Callable[[str], None] | None = None,
    on_fleet_demand: Callable[[int], None] | None = None,
    retire_idle_actors: bool = True,
    update: UpdateTarget | None = None,
    registry_root: str | None = None,
    empty_reason: Mapping[str, str] | None = None,
) -> ZoneFillHandoff:
    """Inference phase of a (zone, year) fill: plan → run_inference.

    :func:`plan_zone_inference` composed with a per-cell ``run_inference`` over the plan's
    live tiles. Terminal cells (already complete / all-ocean) come back with
    ``ZoneFillHandoff.done`` set.

    ``retire_idle_actors=False`` keeps idle actors alive through this cell's tail — a caller
    running cells as separate sessions passes it for every cell but its last, so the shared
    cluster's instances survive to serve the next zone. (The chained runner instead streams
    every zone through ONE session; see :mod:`.sequential_fill`.)

    Raises:
        RuntimeError: If any live tile fails inference.
    """
    # jscpd:ignore-end
    plan = plan_zone_inference(
        store_path=store_path,
        zone=zone,
        year=year,
        land_mask_path=land_mask_path,
        mosaic_base=mosaic_base,
        config=config,
        log=log,
        run_id=run_id,
        get_credentials=get_credentials,
        s3_region=s3_region,
        update=update,
        registry_root=registry_root,
        empty_reason=empty_reason,
    )
    return (
        complete_zone_inference(plan, results=None)
        if plan.done is not None
        else _infer_planned(
            plan,
            mosaic_base=mosaic_base,
            staging_base=staging_base,
            config=config,
            num_actors=num_actors,
            log=log,
            on_actor_retire=on_actor_retire,
            on_fleet_demand=on_fleet_demand,
            get_credentials=get_credentials,
            s3_region=s3_region,
            retire_idle_actors=retire_idle_actors,
        )
    )


def _infer_planned(
    plan: ZonePlan,
    *,
    mosaic_base: str,
    staging_base: str,
    config: InferenceConfig,
    num_actors: int,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    on_actor_retire: Callable[[str], None] | None,
    on_fleet_demand: Callable[[int], None] | None,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None,
    s3_region: str | None,
    retire_idle_actors: bool,
) -> ZoneFillHandoff:
    """Run a per-cell inference session over a plan's live tiles."""
    results = run_inference(
        num_actors,
        config,
        plan.live,
        mosaic_base,
        staging_base,
        plan.run_id,
        plan.t0,
        log,
        on_actor_retire=on_actor_retire,
        on_fleet_demand=on_fleet_demand,
        get_credentials=get_credentials,
        s3_region=s3_region,
        retire_idle_actors=retire_idle_actors,
        cell=f"{plan.zone}-{plan.year}",
        mosaic_snapshots=plan.mosaic_snapshots,
    )
    return complete_zone_inference(plan, results=results)


def complete_zone_inference(plan: ZonePlan, *, results: list[dict] | None) -> ZoneFillHandoff:
    """Fold per-tile results back into the handoff the assembly phase consumes.

    Shared by the single-cell flow and the chained runner, which collects a zone's results from
    the streamed session instead of a dedicated ``run_inference`` call. Raises if any tile
    failed: the zone must not assemble partial output, and its cell stays pending in the
    campaign ledger.
    """
    if plan.done is not None:
        return ZoneFillHandoff(
            zone=plan.zone,
            year=plan.year,
            run_id=plan.run_id,
            t0=plan.t0,
            summary={},
            live=[],
            results=[],
            done=plan.done,
            update=plan.update,
        )
    assert results is not None
    failed = [r for r in results if r["status"] == "failed"]
    if failed:
        raise RuntimeError(
            f"{len(failed)} tiles failed during inference for zone {plan.zone} year {plan.year} (run {plan.run_id})"
        )
    return ZoneFillHandoff(
        zone=plan.zone,
        year=plan.year,
        run_id=plan.run_id,
        t0=plan.t0,
        summary=plan.summary,
        live=plan.live,
        results=results,
        update=plan.update,
        mosaic_snapshots=plan.mosaic_snapshots,
    )


def assemble_zone_year(
    handoff: ZoneFillHandoff,
    *,
    store_path: str,
    staging_base: str,
    # Root of the published registry dataset; from `BucketPaths.optical_registry`. None writes
    # no run file. Mirrors `staging_base`: a location the CALLER resolves.
    registry_root: str | None = None,
    # The depth rule this cell was filled under, stamped on every registry row. Passed rather
    # than re-read: `preflight_destination` already asserted the config matches the store's
    # write-once root value, so the caller's number IS the store's — and an all-refused cell,
    # which opens no staged tile, must still be able to state it.
    optical_min_obs: int | None = None,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    n_assembly_workers: int | None = None,
    # Processes for a record this fill publishes itself, when none was dispatched.
    provenance_copy_workers: int | None = None,
    # Starts the run's provenance on its own flow run when its assembly starts. None publishes it
    # here, after the commit (`_provenance_beside_the_write`).
    dispatch_provenance: DispatchProvenance | None = None,
    cleanup_staging: bool = True,
    # Delete the zone-year's mosaics too once its provenance record is published. For a caller whose
    # own mosaic delete skips a zone-year with a pending marker (`delete_mosaics_unless_pending`).
    cleanup_mosaics: bool = False,
    # How to run the staging delete. None runs it INLINE, which on the trailing-assembly thread
    # makes the next cell's assembly wait out a multi-terabyte delete — measured at ~2 h per
    # cell in production. A caller with a pool passes its `submit` here and gets its assembly
    # thread back the moment the cell has landed.
    defer_cleanup: Callable[[Callable[[], object]], object] | None = None,
    # How to run a record this fill publishes itself; None takes `defer_cleanup`'s route. A caller
    # passes a one-worker pool's `submit`, so publications never overlap or hold up its deletes.
    defer_provenance: Callable[[Callable[[], object]], object] | None = None,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None = None,
    s3_region: str | None = None,
    fault: ArmedFault | None = None,
    input_coverage: dict | None = None,
) -> dict[str, Any]:
    """Assembly phase of a (zone, year) fill: verify staged → assemble → tag.

    Consumes an :class:`infer_zone_year` handoff: verifies staged completeness, assembles the
    staged tiles into the zone group (or marks the cell complete-empty when every live tile
    skipped), tags the landed commit, and cleans up staging. Opens its own repo/writer
    connections so the sequential multi-zone runner can run it on a trailing thread while the
    caller's thread starts the next cell's inference. A terminal handoff (``done`` set) passes
    straight through: :func:`plan_zone_inference` already caught up a landed cell's master.

    ``fault`` is the supervised-drill hook, forwarded to the assembly call on both the data
    and the all-skipped path so the drill does not depend on which one a cell takes. Inert
    unless the run was armed for a fault this path hosts and for this cell
    (:mod:`tessera_embeddings.config.fault_injection`).

    A run whose mosaics carry the provenance record has it published by its own flow run, started
    through ``dispatch_provenance`` before the shard write, or by this fill after its commit. Its
    staging is deleted once the record exists, by whichever of the two settles the run
    (:func:`_provenance_beside_the_write`).
    """
    _check_assembly_workers(n_assembly_workers)
    if handoff.done is not None:
        return handoff.done
    zone, year, run_id, t0 = handoff.zone, handoff.year, handoff.run_id, handoff.t0
    cell = _ProvenanceCell(store_path, staging_base, registry_root, zone, year, run_id, get_credentials, s3_region)
    carried = bool(handoff.mosaic_snapshots) and mosaics_carry_provenance(
        cast("Mapping[str, str]", handoff.mosaic_snapshots), get_credentials=get_credentials, s3_region=s3_region
    )
    # Recorded with the run, so the registry can tell which runs' pixels have a provenance record.
    if carried:
        input_coverage = {**(input_coverage or {}), "provenance_version": PROVENANCE_VERSION}
    snapshots = handoff.mosaic_snapshots if carried else None

    def beside(
        cell: _ProvenanceCell, embedded: Collection[str], refused: Collection[str]
    ) -> AbstractContextManager[bool]:
        """The run's provenance, marked pending and then run around its write, commit and tag."""
        marker = _mark_provenance_pending(
            cell, embedded, refused, snapshots, cleanup_staging=cleanup_staging, cleanup_mosaics=cleanup_mosaics
        )
        return _provenance_beside_the_write(
            cell,
            marker,
            log,
            dispatch=dispatch_provenance,
            settle=_run_later,
            publish=defer_provenance or _run_later,
            copy_workers=provenance_copy_workers,
        )

    summary, live, results = handoff.summary, handoff.live, handoff.results
    writer = ZarrWriter(staging_base)

    def _cleanup() -> None:
        if cleanup_staging:
            try:
                writer.cleanup_staging(run_id, log)
            except Exception:
                log.warning("Staging cleanup failed for run %s", run_id, exc_info=True)

    # A delete goes to the caller's pool, or runs here if it has none. Only ever after the cell is
    # marked and tagged, so deferring changes when the bytes go, never whether the cell landed.
    _run_later: Callable[[Callable[[], object]], object] = defer_cleanup or (lambda job: job())

    def _run_cleanup() -> None:
        """The staging delete; never for a run marked as owing its provenance record, whose settling deletes it."""
        _run_later(_cleanup)

    if handoff.update is not None:
        return _assemble_update(
            handoff,
            writer=writer,
            store_path=store_path,
            registry_root=registry_root,
            optical_min_obs=optical_min_obs,
            log=log,
            n_assembly_workers=n_assembly_workers,
            get_credentials=get_credentials,
            s3_region=s3_region,
            fault=fault,
            input_coverage=input_coverage,
            cleanup=_run_cleanup,
            beside=beside,
        )

    staged_labels = writer.verify_staged_completeness(run_id, live, log=log)
    if not staged_labels:
        # Every live tile resolved to a skip marker (zero valid pixels under the validity
        # filters) — a legitimate no-data cell, same as all-ocean.
        #
        # It still WRITES, over the whole live footprint, for the reason the mixed path below
        # writes over its skipped tiles: a year lands in two commits, so an attempt that
        # crashed between them leaves shards on a year nothing has marked and the campaign
        # re-dispatches it. If that attempt's mosaic made tiles productive where this one skips
        # them all, marking the year empty without writing would leave its embeddings readable
        # under a completion mark and a zone-year tag that both say the cell holds nothing.
        #
        # Mark + tag FIRST, clean up after (matching the data path): a crash after cleanup but
        # before the tag would force full re-inference just to regenerate zero-byte markers.
        # A refused shard may still have staged its coverage-only record, so this path owes one too.
        with beside(cell, [], [c.label for c in live]) if live else nullcontext(False) as marked:
            if live:
                # The fill write and the completion mark land together in one call, so the year
                # can never be marked empty over shards this run did not clear.
                snapshot = writer.assemble_global(
                    store_path,
                    zone,
                    year=year,
                    run_id=run_id,
                    n_workers=n_assembly_workers or AssemblyConfig().compute_n_workers(len(live)),
                    staged_labels=(),
                    skipped_labels=sorted(c.label for c in live),
                    # THE CELL WITH THE MOST TO SAY. Every live tile refused, so this branch holds
                    # the richest refusal record a cell can produce; omitting the registry root
                    # here wrote no run file, `empty=True` also drops the pooled summary from the
                    # year's provenance, and staging cleanup then destroyed the only surviving
                    # account of which tiles were thin, unimaged or radar-free.
                    registry_root=registry_root,
                    optical_min_obs=optical_min_obs,
                    empty=True,
                    # The STORE's credential: assemble_global uses it only to open the global store and
                    # to write the registry run file beside it — both live in the store's own bucket.
                    get_credentials=_store_credentials(store_path, get_credentials),
                    s3_region=s3_region,
                    log=log,
                    fault=fault,
                    input_coverage=input_coverage,
                )
                # Before the tag, not after it: a deliberate refill FAILS at the tag step by design,
                # once its data and run file have landed, and the master must still learn of it.
                _merge_registry_master(
                    registry_root,
                    store_path,
                    zone,
                    year,
                    run_id,
                    get_credentials=get_credentials,
                    s3_region=s3_region,
                    log=log,
                )
            else:
                # No live tiles at all: nothing was ever written here, so there is nothing to
                # clear and the attrs alone are the whole job.
                snapshot = mark_zone_year_empty(
                    open_global_repo(
                        store_path, get_credentials=_store_credentials(store_path, get_credentials), region=s3_region
                    ),
                    zone,
                    year,
                    run_id=run_id,
                )
            repo = open_global_repo(
                store_path, get_credentials=_store_credentials(store_path, get_credentials), region=s3_region
            )
            tag = tag_zone_year(repo, zone, year, snapshot_id=snapshot)
        result = {
            **summary,
            "empty": True,
            "snapshot_id": snapshot,
            "tag": tag,
            "skipped": sum(r["status"] == "skipped" for r in results),
            "elapsed_sec": time.monotonic() - t0,
        }
        if not marked:  # a marked run's staging goes once its record exists
            _run_cleanup()
        log.info(
            "Zone %s year %d: all %d live tiles skipped — marked complete empty (%s)",
            zone,
            year,
            len(live),
            result["tag"],
        )
        return result

    # Live tiles that staged nothing because every pixel failed the validity filters. Passed
    # so assembly writes fill over them rather than leaving them alone: this year may already
    # hold shards from an attempt that crashed between the shard commit and the completion
    # attrs, and if THAT attempt's mosaic made a tile productive where this one skips it, its
    # data would survive under this run's completion mark. Derived from the STAGING PREFIX
    # (live minus what verify_staged_completeness resolved as staged), never from `results`:
    # a resumed run's skip markers were written by earlier legs, which the finishing leg
    # reports as resumed successes, so a results-based set would clear nothing and record zero
    # skips over real gaps. Assembly also records this set as the year's `optical_skips`.
    skipped_labels = sorted({c.label for c in live} - staged_labels)
    n_workers = n_assembly_workers or AssemblyConfig().compute_n_workers(len(live))
    # Reduced from what the actors already reported, so it costs no reads. Recorded on the
    # YEAR's provenance entry: radar coverage is a property of what was acquired, so one year
    # of a zone can be radar-free where another is not.
    radar_coverage = summarise_radar_coverage(results)
    # Per-shard coverage for the shards that DID embed something, keyed by label. A shard the
    # depth gate partly refused knows how much it lost (the actor accumulates the reasons on
    # the success path too); without this the registry describes it as embedded with no
    # refusals recorded, which reads as fully covered ground. Resumed successes are synthetic
    # and carry no record, so they are absent and publish as null rather than as zero.
    embedded_records = {
        str(r["chunk"]): r["coverage"]
        for r in results
        if r.get("status") == "success" and isinstance(r.get("coverage"), dict) and r.get("chunk")
    }
    if radar_coverage:
        log.info(
            "Radar coverage %s-%d: %.1f%% of embedded pixels have NO radar, %.1f%% have "
            "fewer than %d observations (%d tile(s) wholly radar-free)",
            zone,
            year,
            radar_coverage["s1_free_pct"],
            radar_coverage["s1_thin_pct"],
            radar_coverage["s1_thin_below_obs"],
            radar_coverage["tiles_fully_s1_free"],
        )
    with beside(cell, staged_labels, skipped_labels) as marked:
        snapshot = writer.assemble_global(
            store_path,
            zone,
            year=year,
            registry_root=registry_root,
            optical_min_obs=optical_min_obs,
            embedded_records=embedded_records,
            run_id=run_id,
            n_workers=n_workers,
            staged_labels=staged_labels,
            skipped_labels=skipped_labels,
            radar_coverage=radar_coverage,
            # The STORE's credential: assemble_global uses it only to open the global store and to
            # write the registry run file beside it — both live in the store's own bucket.
            get_credentials=_store_credentials(store_path, get_credentials),
            s3_region=s3_region,
            log=log,
            fault=fault,
            input_coverage=input_coverage,
        )
        # Before the tag, as on the all-refused branch: a deliberate refill fails at the tag step.
        _merge_registry_master(
            registry_root, store_path, zone, year, run_id, get_credentials=get_credentials, s3_region=s3_region, log=log
        )
        repo = open_global_repo(
            store_path, get_credentials=_store_credentials(store_path, get_credentials), region=s3_region
        )
        tag = tag_zone_year(repo, zone, year, snapshot_id=snapshot)
    if not marked:  # a marked run's staging goes once its record exists
        _run_cleanup()

    return {
        **summary,
        "empty": False,
        "snapshot_id": snapshot,
        "tag": tag,
        "succeeded": sum(r["status"] == "success" for r in results),
        "skipped": sum(r["status"] == "skipped" for r in results),
        "resumed": sum(bool(r.get("resumed")) for r in results),
        "elapsed_sec": time.monotonic() - t0,
    }


def _assemble_update(
    handoff: ZoneFillHandoff,
    *,
    writer: ZarrWriter,
    store_path: str,
    registry_root: str | None,
    optical_min_obs: int | None,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    n_assembly_workers: int | None,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None,
    s3_region: str | None,
    fault: ArmedFault | None,
    input_coverage: dict | None,
    cleanup: Callable[[], None],
    beside: Callable[..., Any],  # `assemble_zone_year`'s `beside`: the marker, then `_provenance_beside_the_write`
) -> dict[str, Any]:
    """The assembly phase of a targeted update: write its shards, record it, keep the rest.

    Differs from a fill in four ways, each the reason updates are safe to run over landed data:

    - **A tile this run skipped keeps what the store holds** (``on_skip="keep"``), rather than being
      cleared to fill as a fill clears it. A ``shards`` update may clear it instead.
    - **A ``holes`` tile is merged**, replacing only the pixels its mask marks, in every array.
    - **The update records itself in ``updates[year]``** in place of the fill's year attrs, so
      ``years_complete``, ``runs`` and the zone-year tag stay exactly as the fill left them.
    - **Its registry rows describe each tile as it now stands**: a merged tile's are re-derived
      from the store after the commit, since no single run's record describes a merged shard.
    """
    update = cast(UpdateTarget, handoff.update)
    zone, year, run_id, live, results = handoff.zone, handoff.year, handoff.run_id, handoff.live, handoff.results
    cell = _ProvenanceCell(
        store_path, writer.staging_base, registry_root, zone, year, run_id, get_credentials, s3_region, update.mode
    )
    group = group_and_half(zone)[0]
    staged = writer.verify_staged_completeness(run_id, live, log=log)
    skipped = sorted({c.label for c in live} - staged)
    cleared = skipped if update.on_skip == "clear" else []
    radar_coverage = summarise_radar_coverage(results)
    record = update_record(
        update,
        run_id=run_id,
        written=sorted(staged),
        kept=sorted({*update.kept, *([] if cleared else skipped)}),
        optical_min_obs=optical_min_obs,
        cleared=cleared,
        radar_coverage=radar_coverage,
        input_coverage=input_coverage,
    )
    store_credentials = _store_credentials(store_path, get_credentials)
    merged = update.mode == "holes"
    committed: dict[str, str] = {}

    def _record(repo: icechunk.Repository, zone: str, year_label: int, commit: Mapping[str, str]) -> str:
        committed.update(commit)  # the shard commit, which stamps the merged tiles' run file
        return commit_update_record(repo, zone, year_label, commit, record=record)

    marked = False
    if staged or cleared:
        # The update's own record, cut to the pixels it wrote, published beside its write as a fill's is.
        with beside(cell, staged, skipped) as marked:
            snapshot = writer.assemble_global(
                store_path,
                zone,
                year=year,
                run_id=run_id,
                n_workers=n_assembly_workers or AssemblyConfig().compute_n_workers(len(staged) + len(cleared)),
                staged_labels=staged,
                # None, not empty, when keeping: assembly then writes the staged tiles alone and clears nothing.
                skipped_labels=cleared or None,
                radar_coverage=radar_coverage,
                registry_root=None if merged else registry_root,
                optical_min_obs=optical_min_obs,
                embedded_records=None
                if merged
                else {
                    str(r["chunk"]): r["coverage"]
                    for r in results
                    if r.get("status") == "success" and isinstance(r.get("coverage"), dict) and r.get("chunk")
                },
                pixels={c.label: c.pixels for c in live if c.pixels is not None and c.label in staged} or None,
                commit_attrs=_record,
                update_name=update.name,
                get_credentials=store_credentials,
                s3_region=s3_region,
                log=log,
                fault=fault,
                input_coverage=input_coverage,
            )
            if merged and registry_root:
                _publish_merged_rows(
                    writer,
                    registry_root,
                    store_path,
                    group,
                    year,
                    run_id,
                    committed_at=committed["committed_at"],
                    labels=sorted(staged),
                    optical_min_obs=optical_min_obs,
                    update_name=update.name,
                    get_credentials=store_credentials,
                    s3_region=s3_region,
                    log=log,
                )
            _merge_registry_master(
                registry_root,
                store_path,
                zone,
                year,
                run_id,
                get_credentials=get_credentials,
                s3_region=s3_region,
                log=log,
            )
    else:
        snapshot = commit_update_record(
            open_global_repo(store_path, get_credentials=store_credentials, region=s3_region),
            zone,
            year,
            record=record,
        )
    if not marked:  # a marked run's staging goes once its record exists
        cleanup()
    log.info(
        "Zone %s year %d: update %s wrote %d tile(s), kept %d, cleared %d (snapshot %s)",
        zone,
        year,
        update.name,
        len(record["written"]),
        len(record["kept"]),
        len(cleared),
        snapshot,
    )
    return {
        **handoff.summary,
        "update": update.name,
        "snapshot_id": snapshot,
        "written": len(record["written"]),
        "kept": len(record["kept"]),
        "cleared": len(cleared),
        "elapsed_sec": time.monotonic() - handoff.t0,
    }


def _publish_merged_rows(
    writer: ZarrWriter,
    registry_root: str,
    store_path: str,
    zone: str,
    year: int,
    run_id: str,
    *,
    committed_at: str,
    labels: list[str],
    optical_min_obs: int | None,
    update_name: str,
    get_credentials: Callable[[], icechunk.S3StaticCredentials] | None,
    s3_region: str | None,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
) -> None:
    """Publish registry rows for merged tiles, re-derived from the shards as committed.

    A merged shard holds two runs' pixels, so neither run's coverage record describes it, and the
    master keeps only each tile's newest row. Re-deriving from the store is exact — the registry
    repair proved it on every published row — and costs one read of each tile's observation counts.
    The run file is stamped with the update's shard commit, as every run file is. Best-effort, like every
    registry write after a commit: the cell has landed.
    """
    records: dict[str, dict] = {}
    # A store with no depth rule refused no pixel as thin, so none may be counted below a line.
    thin_below = optical_min_obs or 0
    try:
        session = open_global_repo(store_path, get_credentials=get_credentials, region=s3_region).readonly_session(
            branch="main"
        )
        node = cast(zarr.Group, zarr.open_group(session.store, mode="r")[zone])
        year_index = calendar_years(node).index(year)
        with ThreadPoolExecutor(max_workers=16) as pool:
            rows = pool.map(
                lambda tile: as_coverage_record(
                    rebuild_tile(node, time_index=year_index, tile=tile, optical_min_obs=thin_below, with_radar=True)
                ),
                labels,
            )
            records = dict(zip(labels, rows, strict=True))
    except Exception:
        log.exception(
            "Zone %s year %d: merged tiles' registry rows could not be re-derived; publishing them unmeasured. "
            "Repair: scripts/maintenance/rebuild_registry_measurements.py repair --zones %s --write",
            zone,
            year,
            zone,
        )
    run = RegistryRun(
        zone,
        year,
        run_id,
        committed_at,
        embedded=labels,
        refused=[],
        optical_min_obs=optical_min_obs,
        embedded_records=records,
        update_name=update_name,
    )
    writer.publish_registry_run_file(registry_root, run, get_credentials=get_credentials, s3_region=s3_region)

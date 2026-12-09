"""Record radar dates the loader dropped as rejected, not absent, in tiles staged before #294.

Before #294, when every VV pixel of an inference strip was 0 on a date, the loader dropped the date
and staged nothing for it, so the published ``pixel_sources`` planes hold 0 ("no granule") where a
granule covered the pixel. #294 records minus the granule's index there instead. This script brings
the earlier record into line from a capture of the mosaics' source index taken before they were
deleted (``context_docs/storage/radar-dropped-dates-capture.md``; the plan is
``context_docs/storage/provenance-dropped-radar-patch.md``).

**What it changes.** In each run group of a zone-year, for each captured tile, orbit and slot: the
pixels whose plane value is 0 and whose captured index is above 0 become minus that index. Nothing
else. A strip the loader kept already holds a non-zero value wherever the index is above 0, so the
rule rewrites exactly the dropped strips, whatever rows the capture spans. It skips a tile and
sensor the run staged no record for, a holes run's pixels outside its ``update_pixels``, and a run
that read another mosaic snapshot than the capture's, orbit by orbit. It refuses an orbit whose
capture is incomplete or missing while a run staged it, and the zone-year outright when the
capture and a non-zero plane value name different granules. The run's ``shard_dates`` rows for the
captured slots are then re-derived from the planes, as publication derives them.

**How it commits.** One icechunk commit per zone-year on ``main``, after tagging the snapshot before
it ``pre-radar-drop-patch-<zone>-<year>``. ``--rollback`` writes the tagged values back over the same
windows, in a commit of its own. Re-running is a no-op; an interrupted run resumes, because every
decision is read from the store, not remembered. Dry run unless ``--apply``. Run from the repository
root, in us-west-2::

    uv run python scripts/maintenance/patch_provenance_dropped_radar.py --registry s3://... --capture s3://... \
        --cells utm37n/2020 utm48n/2020 [--apply | --rollback --apply]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from typing import Any, cast

import icechunk
import numcodecs
import numpy as np
import pyarrow.parquet as pq
import zarr

from tessera_embeddings.config.store_layout import SHARD_PX
from tessera_embeddings.inference.assembly import _fs_for
from tessera_embeddings.inference.chunk_spec import parse_chunk_label
from tessera_embeddings.providers.aws.credentials import icechunk_credentials_for
from tessera_embeddings.storage import zone_grid
from tessera_embeddings.storage.provenance import (
    days_of,
    pixel_sources_uri,
    shard_dates_schema,
    shard_dates_uri,
    update_pixels_uri,
    write_table,
)
from tessera_embeddings.storage.shard_writer import commit_with_rebase
from tessera_embeddings.storage.zarr_store import open_repo, plain_zarr_storage_options

TAG = "pre-radar-drop-patch-{zone}-{year}"
MESSAGE = "provenance patch #292: dropped radar dates {zone}/{year}"
#: The capture's codec for each record's index (``scripts/radar_dropped_capture/capture.py``).
_CODEC = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)


class CaptureIncompleteError(RuntimeError):
    """An orbit's capture is missing parts or shard files, so it may not name every dropped strip."""


class CaptureMismatchError(RuntimeError):
    """The capture names another granule than the published record at a pixel both cover."""


@dataclass
class Capture:
    """One zone-year's capture: each orbit's mosaic snapshot, and the index per tile, sensor and slot."""

    snapshots: dict[str, str]
    #: ``{(tile, sensor): {slot: loader of the uint16 index on the tile grid}}``, zero where the capture
    #: names nothing. Loaded one tile at a time, so a zone-year's capture never sits in memory whole.
    indices: dict[tuple[str, str], dict[int, Callable[[], np.ndarray]]] = field(default_factory=dict)


@dataclass
class _Run:
    """One run group and what the patch reads about it once."""

    run_id: str
    group: zarr.Group
    rows: list[dict[str, Any]]
    metadata: dict[bytes, bytes]
    masks: dict[str, zarr.Array]


def read_capture(capture_root: str, zone: str, year: int) -> Capture:
    """The capture of ``zone``/``year`` under ``capture_root``, laid out as ``radar-dropped-dates-capture.md`` says.

    Holds each record's index compressed and decodes it when the patch reaches its tile. Keeps only
    slots in ``year``, the window a fill reads. Refuses an orbit whose capture is incomplete, and a
    zone-year with no capture at all.
    """
    capture = Capture({})
    for orbit, sensor in (("ascending", "s1_asc"), ("descending", "s1_desc")):
        base = f"{capture_root.rstrip('/')}/{zone}/{year}/{orbit}"
        fs = _fs_for(base, _options(base, None))
        if not fs.exists(f"{base}/meta.json"):
            continue
        meta = json.loads(fs.cat(f"{base}/meta.json"))
        names = [p.rsplit("/", 1)[-1] for p in fs.ls(base, detail=False)]
        parts = [n for n in names if n.startswith("part_")]
        shards = [n for n in names if n.startswith("shard_")]
        nparts = {int(n.split("of")[1].removesuffix(".json")) for n in parts}
        if meta["tile_px"] != SHARD_PX or len(nparts) != 1 or len(parts) != nparts.pop():
            raise CaptureIncompleteError(f"{base}: tile_px {meta['tile_px']}, parts {sorted(parts)}")
        if len(shards) != meta["shards_with_index"]:
            raise CaptureIncompleteError(f"{base}: {len(shards)} shard files of {meta['shards_with_index']}")
        capture.snapshots[sensor] = meta["snapshot"]
        in_year = {i for i, day in enumerate(meta["slot_day"]) if day.startswith(f"{year}-")}
        for name in shards:
            with fs.open(f"{base}/{name}", "rb") as f:
                npz = dict(np.load(f))
            off, blob = npz["si_off"], npz["si_blob"]
            for i, ((r, c), slot, shape) in enumerate(zip(npz["tile"], npz["slot"], npz["shape"], strict=True)):
                if int(slot) in in_year:
                    data, hw = blob[off[i] : off[i + 1]].tobytes(), (int(shape[0]), int(shape[1]))
                    if max(hw) > SHARD_PX:
                        raise CaptureIncompleteError(f"{base}/{name}: a captured tile of {hw} exceeds {SHARD_PX} px")
                    capture.indices.setdefault((f"chunk_{r}_{c}", sensor), {})[int(slot)] = partial(_decode, data, hw)
    if not capture.snapshots:
        raise FileNotFoundError(f"no capture of {zone}/{year} under {capture_root}")
    return capture


def _decode(data: bytes, shape: tuple[int, int]) -> np.ndarray:
    index = np.frombuffer(_CODEC.decode(data), np.uint16).reshape(shape)
    return index


def _options(uri: str, region: str | None) -> dict | None:
    """Fsspec options for a registry file, on the credentials a fill writes it with."""
    return plain_zarr_storage_options(uri, icechunk_credentials_for(uri), region)


def _runs(session: icechunk.Session, registry: str, group: str, year: int, region: str | None) -> Iterator[_Run]:
    """Each run group of the zone-year, with its ``shard_dates`` rows and, for a holes run, its mask arrays."""
    cell = zarr.open_group(session.store, path=f"{group}/{year}", mode="r")
    for run_id, node in sorted(cell.groups()):
        uri = shard_dates_uri(registry, group, year, run_id)
        table = pq.read_table(_fs_for(uri, _options(uri, region)).open(uri, "rb"))
        masks: dict[str, zarr.Array] = {}
        if node.attrs.get("mode") == "holes":
            holes = update_pixels_uri(registry, group, year, run_id)
            store = zarr.open_group(holes, mode="r", storage_options=_options(holes, region))
            masks = dict(store.arrays())  # read one tile's mask at a time: each is 4 MiB
        yield _Run(run_id, node, table.to_pylist(), dict(table.schema.metadata or {}), masks)


def _window(tile: str, shape: tuple[int, ...], shard_px: int) -> tuple[slice, slice]:
    row, col = parse_chunk_label(tile)
    return slice(row * shard_px, row * shard_px + shape[0]), slice(col * shard_px, col * shard_px + shape[1])


def _patched(plane: np.ndarray, index: np.ndarray, mask: np.ndarray | None, where: str) -> np.ndarray:
    """``plane`` with minus ``index`` wherever it is 0 and the index is above 0, inside ``mask``."""
    named = index > 0
    if (clash := named & (plane != 0) & (np.abs(plane) != index)).any():
        raise CaptureMismatchError(f"{where}: {int(clash.sum())} pixel(s) where the capture names another granule")
    target = named & (plane == 0) & (True if mask is None else mask)
    if (index[target] > np.iinfo(np.int16).max).any():  # minus it would wrap in the int16 plane
        raise CaptureMismatchError(f"{where}: a captured index above {np.iinfo(np.int16).max}")
    return np.where(target, -index.astype(np.int16), plane)


def _rows(run: _Run, tile: str, sensor: str, block: np.ndarray, slots: list[int]) -> bool:
    """Re-derive the run's rows for ``tile``, ``sensor`` and ``slots`` from ``block``; whether any changed."""
    days = days_of(np.asarray(cast(zarr.Array, run.group[f"{sensor}_date"])[:]))
    mine = [r for r in run.rows if r["tile"] == tile and r["sensor"] == sensor]
    template = mine[0] | {"valid_px": 0, "sources": []}
    old = {r["solar_day"]: r for r in mine}
    new = dict(old)
    for slot in slots:
        plane, day = block[slot], days[slot]
        new.pop(day, None)
        if present := sorted(int(v) - 1 for v in np.unique(np.abs(plane[plane != 0]))):
            new[day] = old.get(day, template | {"solar_day": day}) | {"sources": present}
            new[day]["valid_px"] = int(np.count_nonzero(plane > 0))
    if new == old:
        return False
    run.rows = [r for r in run.rows if not (r["tile"] == tile and r["sensor"] == sensor)] + list(new.values())
    run.rows.sort(key=lambda r: (r["tile"], r["sensor"], r["solar_day"]))
    return True


def patch_cell(
    repo: icechunk.Repository,
    registry: str,
    zone: str,
    year: int,
    capture: Capture,
    *,
    apply: bool = False,
    rollback: bool = False,
    region: str | None = None,
) -> dict[tuple[str, str, str, int], int]:
    """Patch, or with ``rollback`` restore, one zone-year; returns the values changed per run, tile, sensor, slot.

    Writes nothing unless ``apply``. Raises before committing anything: :class:`CaptureMismatchError`
    when the capture and the record disagree about a granule, :class:`CaptureIncompleteError` when a
    run staged an orbit the capture lacks.
    """
    tag = TAG.format(zone=zone, year=year)
    session = repo.writable_session("main")
    before = repo.readonly_session(tag=tag) if rollback else None
    changed: dict[tuple[str, str, str, int], int] = {}
    touched_rows: list[_Run] = []
    group = zone_grid.group_and_half(zone)[0]  # a v2 half (utm37n) publishes into its column's group (utm37)
    for run in _runs(session, registry, group, year, region):
        px = int(cast(int, run.group.attrs["shard_px"]))
        staged = {(r["tile"], r["sensor"]) for r in run.rows}
        if not {t for t, _ in staged} & {t for t, _ in capture.indices}:
            continue  # the other half's run, or one the capture names nothing in
        if missing := sorted({s for _, s in staged if s in ("s1_asc", "s1_desc")} - set(capture.snapshots)):
            raise CaptureIncompleteError(f"{run.run_id} staged {missing} but the capture has no such orbit")
        snaps = capture.snapshots
        if other := [s for s in snaps if run.group.attrs.get(f"snapshot_{s}") not in (None, snaps[s])]:
            print(f"  {run.run_id}: {other} skipped, read another mosaic snapshot than the capture's")
        try:
            old_group = None if before is None else zarr.open_group(before.store, path=run.group.path, mode="r")
        except FileNotFoundError:
            continue  # a run published after the tag: the patch never touched it
        rows_moved = False
        for (tile, sensor), loaders in sorted(capture.indices.items()):
            if (tile, sensor) not in staged or sensor in other:
                continue
            slots = {slot: load() for slot, load in loaders.items()}
            arr = cast(zarr.Array, run.group[sensor])
            window = _window(tile, next(iter(slots.values())).shape, px)
            block = np.asarray(arr[(slice(None), *window)])
            if old_group is not None:
                new = np.asarray(cast(zarr.Array, old_group[sensor])[(slice(None), *window)])
            else:
                new = block.copy()
                mask = np.asarray(run.masks[tile][:]) if tile in run.masks else None
                for slot, index in slots.items():
                    new[slot] = _patched(block[slot], index, mask, f"{run.run_id} {tile} {sensor} {slot}")
            for slot in sorted(slots):
                if n := int(np.count_nonzero(new[slot] != block[slot])):
                    changed[(run.run_id, tile, sensor, slot)] = n
            if apply and (new != block).any():  # a session write uploads chunks, so a dry run makes none
                arr[(slice(None), *window)] = new
            rows_moved |= _rows(run, tile, sensor, new, sorted(slots))
        if rows_moved:
            touched_rows.append(run)
    if not apply:
        return changed
    if session.has_uncommitted_changes:
        if not rollback and tag not in repo.list_tags():
            repo.create_tag(tag, snapshot_id=session.snapshot_id)
        commit_with_rebase(session, ("rollback of " if rollback else "") + MESSAGE.format(zone=zone, year=year))
    # After the commit, and re-derived from the planes on every run, so a run interrupted here resumes.
    for run in touched_rows:
        uri = shard_dates_uri(registry, group, year, run.run_id)
        meta = {k.decode(): v.decode() for k, v in run.metadata.items()}
        write_table(
            uri,
            run.rows,
            shard_dates_schema(),
            open_output=lambda u: _fs_for(u, _options(u, region)).open(u, "wb"),
            metadata=meta,
        )
    return changed


def main(argv: list[str] | None = None) -> int:
    """Report, or apply, the patch over the given cells. 0 on success or a clean no-op."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--capture", required=True, help="the capture's root, holding <zone>/<year>/")
    parser.add_argument(
        "--cells", nargs="+", required=True, help="fill zone/year as the capture names it, e.g. utm37n/2020"
    )
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--apply", action="store_true", help="write; without it this is a dry run")
    parser.add_argument("--rollback", action="store_true", help="restore the values tagged before the patch")
    args = parser.parse_args(argv)
    uri = pixel_sources_uri(args.registry)
    repo = open_repo(uri, get_credentials=icechunk_credentials_for(uri), region=args.region)
    for cell in args.cells:
        zone, year = cell.split("/")
        capture = read_capture(args.capture, zone, int(year))
        changed = patch_cell(
            repo, args.registry, zone, int(year), capture, apply=args.apply, rollback=args.rollback, region=args.region
        )
        for (run_id, tile, sensor, slot), n in sorted(changed.items()):
            print(f"{zone}/{year} {run_id} {tile} {sensor} slot {slot}: {n} value(s)")
        print(f"{zone}/{year}: {sum(changed.values())} value(s) {'changed' if args.apply else 'would change'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

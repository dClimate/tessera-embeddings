"""Capture, from one radar mosaic, what a later job needs to rewrite pre-#294 provenance for dropped radar dates.

Usage: capture.py <zone> <year> <orbit> <part> <nparts> [out_root]

Reads ``mosaics/<zone>/<year>/sar_<orbit>.zarr`` READ-ONLY. Mosaic shards (4096 px) whose row index
is ``part`` mod ``nparts`` are this task's. For every shard, slot (time index) where the shard's
``source_index`` chunk exists, and 2048-px inference tile in the shard, it computes ``rowany``: for
each tile row, whether VV is nonzero anywhere across the full tile width. A row where VV is zero
across the width but ``source_index`` > 0 is a row a strip-level drop can cover. When a tile-slot has
one, the raw uint16 ``source_index`` is saved over the tile, zeroed outside those rows.

Output, one ``.npz`` per shard under ``<out_root>/<zone>/<year>/<orbit>/``:
  checked   (n, 3) int32   every (tile_row, tile_col, slot) examined, records or not
  tile      (k, 2) int32   tile_row, tile_col of each record
  slot      (k,)   int32
  shape     (k, 2) int32   the tile's (height, width)
  rowany    (k, 256) uint8   np.packbits of the row test, padded to 2048 rows
  si_off    (k+1,) int64   offsets into si_blob
  si_blob   uint8          Blosc zstd bitshuffle of each record's masked uint16 tile
Plus ``meta.json`` per orbit (snapshot, slot times; every part writes the same one) and
``part_<p>of<n>.json`` when a part finishes.
A shard file that exists is skipped, so a restarted task resumes. A mosaic whose ingest has not
completed, or an output prefix holding another snapshot's capture, is refused.
"""

# ruff: noqa: C408  (dict() keyword calls read better for record fields)

import asyncio
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import fsspec
import icechunk
import numcodecs
import numpy as np
import zarr

from tessera_embeddings.storage.zarr_store import open_repo

TILE = 2048
CODEC = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
OUT_ROOT = "s3://global-tessera-embeddings/_radar-dropped-capture"


def tile_records(si: np.ndarray, vv: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """``(rowany, masked index or None)`` for one tile-slot: None when no VV-empty row has an index."""
    rowany = (vv != 0).any(axis=1)
    rows = ~rowany & (si != 0).any(axis=1)
    if not rows.any():
        return rowany, None
    return rowany, np.where(rows[:, None], si, 0).astype(np.uint16)


def capture_shard(root: zarr.Group, sy: int, sx: int, slots: list[int], shard: int) -> dict:
    """The npz arrays for shard ``(sy, sx)`` over ``slots``."""
    si_a, vv_a = root["source_index"], root["0_VV"]
    y0, x0 = sy * shard, sx * shard
    y1, x1 = min(y0 + shard, si_a.shape[1]), min(x0 + shard, si_a.shape[2])
    checked, recs = [], []
    for t in slots:
        si = np.asarray(si_a[t, y0:y1, x0:x1])
        vv = np.asarray(vv_a[t, y0:y1, x0:x1]) if si.any() else None
        for ty in range(y0, y1, TILE):
            for tx in range(x0, x1, TILE):
                tr, tc = ty // TILE, tx // TILE
                checked.append((tr, tc, t))
                if vv is None:
                    continue
                win = (slice(ty - y0, min(ty + TILE, y1) - y0), slice(tx - x0, min(tx + TILE, x1) - x0))
                rowany, masked = tile_records(si[win], vv[win])
                if masked is not None:
                    recs.append(
                        (
                            tr,
                            tc,
                            t,
                            masked.shape,
                            np.packbits(np.pad(rowany, (0, TILE - len(rowany)))),
                            CODEC.encode(masked),
                        )
                    )
    blobs = [r[5] for r in recs]
    return dict(
        checked=np.array(checked, np.int32).reshape(-1, 3),
        tile=np.array([r[:2] for r in recs], np.int32).reshape(-1, 2),
        slot=np.array([r[2] for r in recs], np.int32),
        shape=np.array([r[3] for r in recs], np.int32).reshape(-1, 2),
        rowany=np.array([r[4] for r in recs], np.uint8).reshape(len(recs), TILE // 8),
        si_off=np.cumsum([0] + [len(b) for b in blobs]).astype(np.int64),
        si_blob=np.frombuffer(b"".join(blobs), np.uint8),
    )


def ingest_complete(root: zarr.Group) -> bool:
    """Whether the mosaic's ingest finished: a mid-ingest mosaic would give an incomplete capture."""
    return bool(root.attrs.get("ingest_completed_at"))


async def shard_slots(session: icechunk.Session) -> dict:
    """``{(sy, sx): [slots]}`` from the source_index chunk index, whose coordinates on a sharded array are shards."""
    out: dict = {}
    async for t, sy, sx in session.chunk_coordinates("/source_index", batch_size=10000):
        out.setdefault((sy, sx), set()).add(t)
    return {k: sorted(v) for k, v in out.items()}


def main(zone: str, year: str, orbit: str, part: int, nparts: int, out_root: str = OUT_ROOT) -> None:
    """Capture this part's shards of one radar mosaic."""
    store = f"s3://global-tessera-inputs/mosaics/{zone}/{year}/sar_{orbit}.zarr"
    repo = open_repo(store)
    snap = repo.lookup_branch("main")
    session = repo.readonly_session(snapshot_id=snap)
    root = zarr.open_group(session.store, mode="r")
    si_a = root["source_index"]
    shard = si_a.shards[1] if si_a.shards else si_a.chunks[1]
    out = f"{out_root}/{zone}/{year}/{orbit}"
    fs, _ = fsspec.url_to_fs(out)
    t0 = time.time()
    by_shard = asyncio.run(shard_slots(session))
    mine = sorted(k for k in by_shard if k[0] % nparts == part)
    print(f"{store} snapshot={snap} shards={len(by_shard)} mine={len(mine)} index {time.time() - t0:.0f}s", flush=True)
    times = root["time"][:].astype("datetime64[ns]")
    meta = dict(
        store=store,
        snapshot=snap,
        shard_px=shard,
        tile_px=TILE,
        shape=list(si_a.shape),
        slot_time=[str(t) for t in times],
        slot_day=[str(t.astype("datetime64[D]")) for t in times],
        shards_with_index=len(by_shard),
    )
    if fs.exists(f"{out}/meta.json") and json.loads(fs.cat(f"{out}/meta.json"))["snapshot"] != snap:
        raise SystemExit(f"{out} holds a capture of another snapshot; remove it before recapturing")
    if not ingest_complete(root):
        raise SystemExit(f"{store} has no ingest_completed_at; capture it after its ingest finishes")
    with fs.open(f"{out}/meta.json", "w") as f:
        json.dump(meta, f)
    done = set(fs.ls(out, detail=False)) if fs.exists(out) else set()
    lock = threading.Lock()
    stats = dict(shards=0, skipped=0, checked=0, records=0, bytes=0)

    def run(key: tuple[int, int]) -> None:
        path = f"{out}/shard_{key[0]}_{key[1]}.npz"
        if path.removeprefix("s3://") in done:
            with lock:
                stats["skipped"] += 1
            return
        for attempt in range(6):  # S3 SlowDown under campaign load: back off rather than fail the part
            try:
                res = capture_shard(root, key[0], key[1], by_shard[key], shard)
                break
            except Exception as e:
                if attempt == 5:
                    raise
                print(f"shard {key} attempt {attempt}: {e!s:.200}; retrying", flush=True)
                time.sleep(2**attempt * 5)
        with fs.open(path, "wb") as f:
            np.savez(f, **res)
        with lock:
            stats["shards"] += 1
            stats["checked"] += len(res["checked"])
            stats["records"] += len(res["slot"])
            stats["bytes"] += res["si_blob"].nbytes
        if stats["shards"] % 20 == 0:
            print(f"{stats} {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, mine))
    stats.update(snapshot=snap, part=part, nparts=nparts, seconds=round(time.time() - t0), shards_assigned=len(mine))
    with fs.open(f"{out}/part_{part}of{nparts}.json", "w") as f:
        json.dump(stats, f)
    print("DONE", stats, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]), int(a[4]), *a[5:])

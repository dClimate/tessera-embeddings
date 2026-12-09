"""Write the capture manifest: one row per zone-year and orbit, from what is on S3.

Usage: manifest.py <out.csv> [zone/year ...]
       manifest.py --gate

``--gate`` checks every zone-year with staged inference tiles (``staging/<zone>/<year>/``) and exits 1,
naming each, unless both its orbits are ``done``: the check to run before the campaign stops.

The ``tile_slots_checked``, ``records`` and ``index_bytes`` columns are summed from the part files,
which count only the shards each part wrote, so they undercount where a part was stopped and rerun.
The shard files themselves are complete.

Status, first match wins: ``pending: ingesting`` while the mosaic's ingest runs (any files already
captured are from a mid-ingest snapshot); ``stale`` when the capture is of a snapshot other than
the mosaic's tip; ``done`` when every part file of the capture's partition is present and every
indexed shard has its file (``incomplete`` when the shards fall short); ``partial`` when some part
files are; ``pending`` when none are but the mosaic exists; ``mosaics gone`` when neither exists.
Cells are those under the capture prefix plus those named, so a cell lost before capture is listed.
"""

# ruff: noqa: C408  (dict() keyword calls read better for record fields)

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import fsspec

from tessera_embeddings.storage.zarr_store import open_store_group_and_tip

CAPTURE = "s3://global-tessera-embeddings/_radar-dropped-capture"
MOSAICS = "s3://global-tessera-inputs/mosaics"
STAGING = "global-tessera-embeddings/staging"


def mosaic_state(store: str) -> tuple[bool, str | None]:
    """``(ingest complete, tip snapshot)`` of a mosaic that exists."""
    root, tip = open_store_group_and_tip(store)
    return bool(root.attrs.get("ingest_completed_at")), tip


def manifest_rows(fs: fsspec.AbstractFileSystem, cells: set[tuple[str, str]]) -> list[dict]:
    """One row per cell and orbit."""
    rows = []
    for zone, year in sorted(cells):
        for orbit in ("ascending", "descending"):
            base = f"{CAPTURE}/{zone}/{year}/{orbit}"
            parts = [json.loads(fs.cat(p)) for p in fs.glob(f"{base.removeprefix('s3://')}/part_*.json")]
            counts = Counter(p["nparts"] for p in parts)
            n = max(counts, key=lambda k: (counts[k] == k, counts[k]), default=0)
            # A shard is written once, by whichever part reached it first, so totals sum every part
            # file; completeness asks only whether the one full partition finished.
            totals = {k: sum(p[k] for p in parts) for k in ("checked", "records", "bytes")}
            parts = [p for p in parts if p["nparts"] == n]
            meta = json.loads(fs.cat(f"{base}/meta.json")) if fs.exists(f"{base}/meta.json") else {}
            shard_files = len(fs.glob(f"{base.removeprefix('s3://')}/shard_*.npz"))
            store = f"{MOSAICS}/{zone}/{year}/sar_{orbit}.zarr"
            complete, tip = mosaic_state(store) if fs.exists(store) else (True, None)
            if not complete:
                status = "pending: ingesting"  # any files here are from a mid-ingest snapshot
            elif tip and meta and meta["snapshot"] != tip:
                status = "stale"
            elif n and len(parts) == n:
                status = "done" if shard_files == meta.get("shards_with_index") else "incomplete"
            elif parts:
                status = "partial"
            else:
                status = "pending" if tip else "mosaics gone"
            rows.append(
                dict(
                    zone=zone,
                    year=year,
                    orbit=orbit,
                    status=status,
                    snapshot=meta.get("snapshot", ""),
                    shards=meta.get("shards_with_index", ""),
                    shard_files=shard_files,
                    tile_slots_checked=totals["checked"],
                    records=totals["records"],
                    index_bytes=totals["bytes"],
                    path=base,
                )
            )
    return rows


def main(out: str, *named: str) -> None:
    """Write the manifest of every captured cell, plus ``named``, to ``out``; or, with ``--gate``, check."""
    fs = fsspec.filesystem("s3", use_listings_cache=False)
    if out == "--gate":
        staged = {tuple(p.split("/")[-2:]) for p in fs.glob(f"{STAGING}/utm*/*")}
        bad = [r for r in manifest_rows(fs, staged) if r["status"] != "done"]
        for r in bad:
            print(f"NOT CAPTURED: {r['zone']} {r['year']} {r['orbit']}: {r['status']}")
        print(f"{len(staged)} staged cells; {len(bad)} cell-orbits not completely captured")
        sys.exit(1 if bad else 0)
    cells = {tuple(c.split("/")) for c in named}
    cells |= {tuple(p.split("/")[-2:]) for p in fs.glob(f"{CAPTURE.removeprefix('s3://')}/utm*/*")}
    rows = manifest_rows(fs, cells)
    with Path(out).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])

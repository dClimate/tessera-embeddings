"""Write the capture manifest: one row per zone-year and orbit, from what is on S3.

Usage: manifest.py <out.csv> [zone/year ...]

Status is ``done`` when every part file of the capture's partition is present and every indexed shard
has its file (``incomplete`` when the shards fall short), ``partial`` when some part files
are, ``pending`` when none are but the mosaic exists,
``pending: ingesting`` while its ingest runs, and ``mosaics gone`` when neither exists.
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


def pending(store: str) -> str:
    """``pending`` once the mosaic's ingest completed, ``pending: ingesting`` before."""
    root, _ = open_store_group_and_tip(store)
    return "pending" if root.attrs.get("ingest_completed_at") else "pending: ingesting"


def main(out: str, *named: str) -> None:
    """Write the manifest of every captured cell, plus ``named``, to ``out``."""
    fs = fsspec.filesystem("s3", use_listings_cache=False)
    cells = {tuple(c.split("/")) for c in named}
    cells |= {tuple(p.split("/")[-2:]) for p in fs.glob(f"{CAPTURE.removeprefix('s3://')}/utm*/*")}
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
            if n and len(parts) == n:
                status = "done" if shard_files == meta.get("shards_with_index") else "incomplete"
            elif parts:
                status = "partial"
            else:
                status = (
                    pending(f"{MOSAICS}/{zone}/{year}/sar_{orbit}.zarr")
                    if fs.exists(f"{MOSAICS}/{zone}/{year}/sar_{orbit}.zarr")
                    else "mosaics gone"
                )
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
    with Path(out).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])

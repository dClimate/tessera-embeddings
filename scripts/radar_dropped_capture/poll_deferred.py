"""Capture each deferred cell once its ingest completes: poll, then launch its capture tasks.

Usage: poll_deferred.py <cells.txt> [interval_s]   (cells.txt: one "zone year" per line)

Every ``interval_s`` (default 600) it opens each pending cell's two radar mosaics read-only. When
both carry ``ingest_completed_at``, it removes any capture of that cell from an older snapshot
(only under the capture prefix) and launches 8 parts per orbit through ``launch.sh``, one every 15 s.
It exits when every cell has been launched, or when the mosaics of a pending cell are gone, which it
reports as lost. Launched and lost cells are appended to ``poll_state.txt`` beside this script, so a
restart resumes.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import fsspec

from tessera_embeddings.storage.zarr_store import open_store_group_and_tip

HERE = Path(__file__).parent
CAPTURE = "s3://global-tessera-embeddings/_radar-dropped-capture"
ORBITS = ("ascending", "descending")


def tips(zone: str, year: str) -> dict | None:
    """``{orbit: snapshot}`` when both radar ingests are complete, else None."""
    out = {}
    for orbit in ORBITS:
        root, tip = open_store_group_and_tip(f"s3://global-tessera-inputs/mosaics/{zone}/{year}/sar_{orbit}.zarr")
        if not root.attrs.get("ingest_completed_at"):
            return None
        out[orbit] = tip
    return out


def main(cells_file: str, interval: str = "600") -> None:
    """Poll until every cell in ``cells_file`` is launched or lost."""
    fs = fsspec.filesystem("s3", use_listings_cache=False)
    state = HERE / "poll_state.txt"
    seen = {tuple(line.split()[:2]) for line in state.read_text().splitlines()} if state.exists() else set()
    pending = [tuple(line.split()) for line in Path(cells_file).read_text().splitlines() if line.strip()]
    pending = [c for c in pending if c not in seen]
    while pending:
        for zone, year in list(pending):
            if not fs.exists(f"global-tessera-inputs/mosaics/{zone}/{year}"):
                print(f"{time.ctime()} {zone} {year}: MOSAICS GONE before capture", flush=True)
                state.open("a").write(f"{zone} {year} lost {time.ctime()}\n")
                pending.remove((zone, year))
                continue
            try:
                snaps = tips(zone, year)
            except Exception as e:  # a store mid-creation: try next round
                print(f"{time.ctime()} {zone} {year}: {e!s:.120}", flush=True)
                continue
            if snaps is None:
                continue
            for orbit, snap in snaps.items():
                meta = f"{CAPTURE}/{zone}/{year}/{orbit}/meta.json"
                if fs.exists(meta) and json.loads(fs.cat(meta))["snapshot"] != snap:
                    fs.rm(f"{CAPTURE}/{zone}/{year}/{orbit}".removeprefix("s3://"), recursive=True)
                for part in range(8):
                    arn = subprocess.check_output(
                        [str(HERE / "launch.sh"), "capture.py", zone, year, orbit, str(part), "8"], text=True
                    )
                    print(f"{time.ctime()} {zone} {year} {orbit} {part} {arn.strip()}", flush=True)
                    time.sleep(15)
            state.open("a").write(f"{zone} {year} launched {time.ctime()}\n")
            pending.remove((zone, year))
        if pending:
            time.sleep(int(interval))
    print(f"{time.ctime()} all cells launched or lost", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

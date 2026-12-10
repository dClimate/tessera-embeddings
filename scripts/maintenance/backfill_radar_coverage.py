"""Backfill the ``radar_coverage`` summary that resumed fills left off their years' run records.

A fill summarises a year's radar coverage from counts its GPU actors report per tile
(``inference.assembly.summarise_radar_coverage``). A tile reused from staging on a resume reports
none, so the year's run record (``runs`` on the zone group) gets no ``radar_coverage``. This
recomputes each tile's counts from the store's ``scales`` and ``*_obs_count`` arrays
(``storage.registry_rebuild.radar_counts_from_obs``) and reduces them through the same summary.

``--apply`` adds the field through ``shard_writer.commit_year_attrs``, the one writer of ``runs``,
which retries on a conflicting commit, changes no other field, and refuses a year that is not
complete, is marked empty, or already has the field. So it is safe to run while a fill commits
other zone-years: after a campaign, or any time. ``--find`` lists the years that lack it. Dry run
unless ``--apply``. Run from the repository root::

    uv run python scripts/maintenance/backfill_radar_coverage.py --store s3://... --find
    uv run python scripts/maintenance/backfill_radar_coverage.py --store s3://... utm37n/2019 [--apply]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import cast

import icechunk
import numpy as np
import zarr

from tessera_embeddings.config.inference import OPTICAL_MIN_OBS
from tessera_embeddings.config.store_geometry import level0
from tessera_embeddings.inference.assembly import summarise_radar_coverage
from tessera_embeddings.storage.global_store import open_global_repo
from tessera_embeddings.storage.published_store import COVERAGE_VAR, calendar_years, live_shards, shard_pixel_window
from tessera_embeddings.storage.registry_rebuild import OPTICAL_OBS_VAR, RADAR_OBS_VARS, radar_counts_from_obs
from tessera_embeddings.storage.shard_writer import commit_year_attrs, radar_backfill_refusal, shard_pitch
from tessera_embeddings.storage.zone_grid import fill_zones_of, group_and_half


def find(root: zarr.Group) -> list[tuple[str, int]]:
    """Every fill zone-year whose run record can take the field: complete, not empty, and without it."""
    return [
        (zone, int(year))
        for group, node in sorted(root.groups())
        for year in sorted(cast("dict", node.attrs.get("runs") or {}))
        for zone in fill_zones_of(group)
        if radar_backfill_refusal(node, int(year), group_and_half(zone)[1]) is None
    ]


def summary(session: icechunk.Session, zone: str, year: int) -> dict | None:
    """``zone``'s ``year`` summarised from the store, as its fill would have summarised it."""
    root = zarr.open_group(session.store, mode="r")
    group = group_and_half(zone)[0]
    node = cast("zarr.Group", root[group])
    t = calendar_years(node).index(year)
    # The rule the fill applied: the store's, as the actors read it (`config.optical_min_obs or OPTICAL_MIN_OBS`).
    thin_below = int(cast("int", root.attrs.get("optical_min_obs") or OPTICAL_MIN_OBS))
    arrays = [cast("zarr.Array", level0(node)[v]) for v in (COVERAGE_VAR, *RADAR_OBS_VARS, OPTICAL_OBS_VAR)]
    pitch = shard_pitch(arrays[0])
    # A column half owns the shard rows on its side (ADR 038); its record describes those tiles only.
    shards = [s for s in live_shards(session, group).get(t, ()) if zone in fill_zones_of(group, s[0])]

    def counts(shard: tuple[int, int]) -> dict:
        y0, y1, x0, x1 = shard_pixel_window(shard, arrays[0].shape, shard_px=pitch)
        return radar_counts_from_obs(*(np.asarray(a[t, y0:y1, x0:x1]) for a in arrays), thin_below=thin_below)

    with ThreadPoolExecutor(max_workers=16) as pool:
        return summarise_radar_coverage(pool.map(counts, sorted(shards)))


def main(argv: list[str] | None = None) -> int:
    """List, report or write the backfill. 0 on success, including a year refused or with nothing to write."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", required=True, help="the global store's URI")
    parser.add_argument("cells", nargs="*", metavar="ZONE/YEAR", help="fill zone-years, e.g. utm37n/2019")
    parser.add_argument("--find", action="store_true", help="list the zone-years that lack the field")
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--apply", action="store_true", help="write; without it this is a dry run")
    args = parser.parse_args(argv)
    from tessera_embeddings.providers.aws.credentials import icechunk_credentials_for  # TID253: not at module level

    if args.find == bool(args.cells):
        parser.error("name zone-years or pass --find, not both")
    repo = open_global_repo(args.store, get_credentials=icechunk_credentials_for(args.store), region=args.region)
    session = repo.readonly_session(branch="main")
    root = zarr.open_group(session.store, mode="r")
    if args.find and not args.apply:
        print("\n".join(f"{zone}/{year}" for zone, year in find(root)))
        return 0
    for zone, year in find(root) if args.find else [(c.split("/")[0], int(c.split("/")[1])) for c in args.cells]:
        group, half = group_and_half(zone)
        if reason := radar_backfill_refusal(cast("zarr.Group", root[group]), year, half):
            print(f"{zone}/{year}: {reason}, skipped")
            continue
        found = summary(session, zone, year)
        print(f"{zone}/{year}: {json.dumps(found)}")
        if args.apply and found:
            try:  # the writer re-checks on a fresh session; a cell changed since then is skipped, not fatal
                commit_year_attrs(repo, zone, year, backfill_radar_coverage=found)
            except ValueError as exc:
                print(f"{zone}/{year}: {exc}, skipped")
                continue
            print(f"{zone}/{year}: written")
    return 0


if __name__ == "__main__":
    sys.exit(main())

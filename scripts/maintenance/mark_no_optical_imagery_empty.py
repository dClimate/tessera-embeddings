"""Mark zone-years complete with no data where the optical catalogue holds no imagery over their land.

A global fill marks such a cell itself at triage. This backfills the cells refused before it did, which
were left out of ``years_complete`` and so read as work that never landed. Each cell's optical preflight
is re-run against the catalogue the fill would read — the run's ``--s2-sources``, else the default table,
and a source an existing mosaic records wins as it does on a resume — and only its decisive verdict — every live-land block probed, none intersecting an item —
marks it, through ``campaign.mark_zone_year_empty`` with ``runs[year].empty_reason`` naming the catalogue
and collection, then tags it as any filled cell is tagged. A cell already complete, or holding staged or
published data, is refused. Safe beside a live campaign that is not filling the same cells: the mark
goes through the one writer of ``years_complete`` and ``runs``, which retries on conflict. Dry run unless ``--apply``::

    uv run python scripts/maintenance/mark_no_optical_imagery_empty.py --store s3://.../x.icechunk \
        --staging-root s3://.../staging --cells utm31s/2021 utm03s/2020 [--apply]
    uv run python scripts/maintenance/mark_no_optical_imagery_empty.py --store ... --staging-root ... \
        --find --years 2019 2020 2021 [--s2-sources '{"2019": ["planetary-computer", "sentinel-2-l2a"]}']
"""

from __future__ import annotations

import argparse
import sys
from typing import cast

import icechunk
import zarr

from tessera_embeddings.config.inference import run_id_prefix
from tessera_embeddings.config.ingest import IngestSettings
from tessera_embeddings.config.store_geometry import level0
from tessera_embeddings.config.time_windows import parse_time_window
from tessera_embeddings.ingest.source_coverage import SourceFinding, preflight_optical_source
from tessera_embeddings.orchestration.prefect.flows.sweep_pending_provenance import staged_zone_years
from tessera_embeddings.providers.aws.credentials import icechunk_credentials_for
from tessera_embeddings.storage.campaign import campaign_status, mark_zone_year_empty, tag_zone_year
from tessera_embeddings.storage.global_store import store_model_version
from tessera_embeddings.storage.published_store import live_shards
from tessera_embeddings.storage.shard_writer import cell_complete
from tessera_embeddings.storage.time_axis import time_index_of, year_timestamp
from tessera_embeddings.storage.zarr_store import get_root_attr, open_repo
from tessera_embeddings.storage.zone_grid import fill_zones_of, group_and_half

DEFAULT_LAND_MASK = "s3://global-tessera-inputs/masks/global.icechunk"


def refusal(repo: icechunk.Repository, staging_root: str, zone: str, year: int) -> str | None:
    """Why ``zone``/``year`` may not be marked empty, or ``None`` if it may."""
    group, half = group_and_half(zone)
    session = repo.readonly_session("main")
    node = cast(zarr.Group, zarr.open_group(session.store, mode="r")[group])
    if cell_complete(node, year, half):
        return "already complete"
    if staged_zone_years(staging_root, [zone], [year]):
        return "has staged tiles"
    index = time_index_of(level0(node), year_timestamp(year))
    # A column's two halves share the group's shards; only rows on this zone's side are its data.
    if any(fill_zones_of(group, row) == (zone,) for row, _ in live_shards(session, group).get(index, ())):
        return "has published shards"
    return None


def main(argv: list[str] | None = None) -> int:
    """Report, or apply, the marks. 0 on success, 1 if a named cell was refused or is not decisively empty."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", required=True, help="the global store's URI")
    parser.add_argument("--staging-root", required=True, help="where its fills stage, holding <zone>/<year>/")
    parser.add_argument("--land-mask", default=DEFAULT_LAND_MASK, help="the coverage mask the campaign fills under")
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--mosaic-root", default="s3://global-tessera-inputs", help="holds mosaics/<zone>/<year>/")
    parser.add_argument(
        "--s2-sources",
        type=lambda text: IngestSettings.model_validate_json(f'{{"s2_sources": {text}}}').s2_sources,
        help='the campaign\'s per-year Sentinel-2 sources as JSON, {"<year>": ["<provider>", "<collection>"]}',
    )
    cells = parser.add_mutually_exclusive_group(required=True)
    cells.add_argument("--cells", nargs="+", help="fill zone/year, e.g. utm31s/2021")
    cells.add_argument("--find", action="store_true", help="check every incomplete cell of --years")
    parser.add_argument("--years", nargs="+", type=int, help="the years --find checks")
    parser.add_argument("--apply", action="store_true", help="write; without it this is a dry run")
    args = parser.parse_args(argv)
    if args.find and not args.years:
        parser.error("--find needs --years")

    get_credentials = icechunk_credentials_for(args.store)
    repo = open_repo(args.store, get_credentials=get_credentials, region=args.region)
    if args.find:
        status = campaign_status(repo, years=tuple(args.years))
        todo = [(z, y) for y in args.years for z in status.campaign_zones() if not status.has(z, y)]
    else:
        todo = [(zone, int(year)) for zone, year in (cell.split("/") for cell in args.cells)]
    prefix = run_id_prefix(store_model_version(args.store, get_credentials=get_credentials, region=args.region))
    mask_credentials = icechunk_credentials_for(args.land_mask)

    failed = 0
    for zone, year in todo:
        # The catalogue first: it settles almost every cell --find checks in one probe, where the
        # refusal reads the group's whole chunk index.
        pre = preflight_optical_source(
            zone,
            parse_time_window(f"December {year}"),
            land_mask_path=args.land_mask,
            s2_sources=args.s2_sources,
            recorded=(
                get_root_attr(
                    f"{args.mosaic_root.rstrip('/')}/mosaics/{zone}/{year}/reflectance.zarr",
                    "_manifest",
                    get_credentials=icechunk_credentials_for(args.mosaic_root),
                    s3_region=args.region,
                )
                or {}
            ).get("s2_source"),
            get_credentials=mask_credentials,
            s3_region=args.region,
        )
        why = None if pre.finding is SourceFinding.CONFIRMED_ABSENT else f"preflight {pre.finding.value}: {pre.reason}"
        if why := why or refusal(repo, args.staging_root, zone, year):
            # --find reports only the cells it would mark; a cell named outright is told why it is not.
            if not args.find:
                print(f"{zone}/{year}: NOT MARKED, {why}")
                failed += 1
            continue
        print(f"{zone}/{year}: no optical imagery ({pre.reason}); {pre.empty_reason}")
        if args.apply:
            snapshot = mark_zone_year_empty(
                repo, zone, year, run_id=f"{prefix}{zone}-{year}-empty", reason=pre.empty_reason
            )
            print(
                f"{zone}/{year}: marked complete empty, tagged {tag_zone_year(repo, zone, year, snapshot_id=snapshot)}"
            )
    if not args.apply:
        print("dry run — pass --apply to mark")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

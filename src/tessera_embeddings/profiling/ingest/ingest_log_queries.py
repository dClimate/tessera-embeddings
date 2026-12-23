"""Run-scoped CloudWatch Logs Insights queries over an ingest run.

What did each date cost, and is the run waiting on its own machine or on something outside it? Each
named query is parameterized only by the run's time
window + log group (nothing hard-coded per run) and returns JSON rows, so the same pack works for
any ingest on any account.

The patterns key off real log markers in the ingest path:

- **HTTP catalog retries** — ``tessera_embeddings.ingest._http`` logs every retry as
  ``<service> retry: <method> <url> — HTTP <status>`` (service is ``CMR`` or ``STAC``);
  ``status_forcelist`` is (429, 500, 502, 503, 504), so 429 throttling and catalog 503s both
  surface here, attributable to CMR vs earth-search/element84 by service and host.
- **Store-write retries** — both sensors wrap their store write in tenacity with
  ``before_sleep_log`` (``Retrying ... as it raised ...``). The write is also where a block's sources
  are read, so this counts failed reads as well as store pressure.
- **S3 SlowDown** — 503s from the object store, keyed on the error code and excluding catalog
  retry lines (which also carry ``HTTP 503``).
- **Pool health** — each leg's ``Block pool: busy=...`` line, every 30 s.
- **Lost pools** — ``ingest/block_pool.py`` logs an error when a worker process dies or none finishes a
  block in time.

Known gap: **ASF granule downloads are not separately instrumented.** Nothing in the download path
emits a stable retry marker today, so external download throttling is not directly observable here
— it shows up indirectly as worker errors or stalled batches. Adding a marker there is a
follow-up, not something this query pack can infer.

Usage::

    export AWS_PROFILE=...              # or pass --profile on each call
    te-ingest-log-queries --log-group <group> --since 2026-07-24T18:00 --until 2026-07-24T20:30  # all -> JSON
    te-ingest-log-queries ... --query http_retries_by_service
    te-ingest-log-queries --list    # names + descriptions

Only needs CloudWatch Logs read access, resolved from the ambient AWS credential chain unless
``--profile`` names one. ``--log-group`` is the one the deployment gives its ingest containers. It is
shared across ingest runs — scope the window tightly to
the run of interest. A query that cannot be answered records ``rows: null`` and never aborts the
others.
"""

from __future__ import annotations

import argparse
import json

import boto3

from tessera_embeddings.profiling._cloudwatch import insights_query, iso, parse_ts

# name -> (description, Insights query string). The run window + log group are passed to
# start_query separately, so the query strings carry no per-run state.
QUERIES: dict[str, tuple[str, str]] = {
    "date_stage_timings": (
        "Per-date stage decomposition (build / gate / write) from the ingest's "
        "`Stage timings` lines — the workhorse table for any per-date A/B. "
        "Emitted on the one-commit-per-date path only; batched runs "
        "(batch_dates > 1) emit `Batch timings` instead, so run batch_timings "
        "alongside this on mixed runs.",
        r"fields @timestamp"
        r" | filter @message like /Stage timings/"
        r" | parse @message /date=(?<date>\S+): build=(?<build_s>[\d.]+)s"
        r" gate=(?<gate_s>[\d.]+)s write=(?<write_s>[\d.]+)s"
        r" total=(?<total_s>[\d.]+)s windows=(?<n_windows>\d+) mode=(?<mode>\S+)/"
        r" | display @timestamp, date, build_s, gate_s, write_s, total_s, n_windows, mode"
        r" | sort date asc",
    ),
    "batch_timings": (
        "Per-batch decomposition from `Batch timings` lines (batch_dates > 1). "
        "build/gate are SUMS of the batch's real per-date values; write is the "
        "one shared compute — divide by n_dates for a per-date figure, and do "
        "not look for a per-date write time: it does not exist as a measurement "
        "in this mode.",
        r"fields @timestamp"
        r" | filter @message like /Batch timings/"
        r" | parse @message /dates=(?<first_date>\S+)\.\.(?<last_date>\S+)"
        r" n=(?<n_dates>\d+): build=(?<build_s>[\d.]+)s gate=(?<gate_s>[\d.]+)s"
        r" write=(?<write_s>[\d.]+)s windows=(?<n_windows>\d+)/"
        r" | display @timestamp, first_date, last_date, n_dates, build_s, gate_s, write_s, n_windows"
        r" | sort first_date asc",
    ),
    "pipeline_stalls": (
        "How much preparation the write covered under date pipelining. The line "
        "is emitted in BOTH modes: serially stall equals prepare and hidden is "
        "zero, so pipelined-vs-serial is one query. Under pipelining, `prepare` "
        "is wall time on a background thread spanning the concurrent write, so "
        "`hidden` OVERSTATES the saving — the hideable ceiling is the serial "
        "arm's own prepare, never this field.",
        r"fields @timestamp"
        r" | filter @message like /Pipeline date=/"
        r" | parse @message /Pipeline date=(?<date>\S+): prepare=(?<prepare_s>[\d.]+)s"
        r" hidden=(?<hidden_s>[\d.]+)s stall=(?<stall_s>[\d.]+)s/"
        r" | display @timestamp, date, prepare_s, hidden_s, stall_s"
        r" | sort date asc",
    ),
    "pool_health": (
        "Each leg's worker pool per 5-minute bin, averaged: processes with a block, blocks waiting for one, "
        "blocks finished a second, memory held and network. `busy` well under the pool's size with an empty queue "
        "is a pool short of work, not a slow one. rx/tx are the interface's, which legs on one box may share.",
        r"fields @timestamp, @logStream"
        r" | filter @message like /Block pool: busy=/"
        r" | parse @message /busy=(?<busy>\d+)\/(?<processes>\d+) queued=(?<queued>\d+)"
        r" blocks\/s=(?<blocks_s>[\d.]+) mem=(?<mem_gib>[\d.]+)GiB rx=(?<rx_gbs>[\d.]+)GB\/s tx=(?<tx_gbs>[\d.]+)GB\/s/"
        r" | stats avg(busy) as busy_avg, max(processes) as size, avg(queued) as queued_avg,"
        r" avg(blocks_s) as blocks_per_s, max(mem_gib) as mem_gib_max, avg(rx_gbs) as rx_avg, avg(tx_gbs) as tx_avg"
        r" by @logStream, bin(5m) as period"
        r" | sort period asc",
    ),
    "http_retries_by_service": (
        "Catalog HTTP retry count by service (CMR vs STAC/earth-search) — the "
        "primary external-throttling discriminator.",
        r"fields @message"
        r" | filter @message like /retry:/"
        r" | parse @message /(?<service>\S+) retry:/"
        r" | stats count(*) as retries by service"
        r" | sort retries desc",
    ),
    "http_retry_status": (
        "Catalog HTTP retries broken down by service and status code (429 throttle vs 503 SlowDown vs 5xx).",
        r"fields @message"
        r" | filter @message like /retry:/ and @message like /HTTP/"
        r" | parse @message /(?<service>\S+) retry:.* HTTP (?<status>\d+)/"
        r" | stats count(*) as n by service, status"
        r" | sort n desc",
    ),
    "http_retries_over_time": (
        "Catalog retry storms: retries per 5-minute bin (rising bins = an "
        "external API pushing back harder over the run).",
        r"filter @message like /retry:/"
        r" | stats count(*) as retries by bin(5m) as period"
        r" | sort period asc",
    ),
    "store_write_retries": (
        "Mosaic store-write retries per 5-minute bin, across both sensors. A block's "
        "sources are read inside its write, so this counts failed imagery reads as well "
        "as store pressure, but NOT catalog trouble.",
        r"filter @message like /Retrying/ and @message like /as it raised/"
        r" | stats count(*) as retries by bin(5m) as period"
        r" | sort period asc",
    ),
    "s3_slowdown": (
        "S3 503 SlowDown per 5-minute bin (object-store push-back on mosaic/store "
        "writes). Keyed on the S3 error code alone, with catalog retry lines "
        "excluded: CMR/STAC retries also log 'HTTP 503', and counting those here "
        "would blame the object store when the catalog is at fault (those live in "
        "http_retry_status).",
        r"filter @message like /SlowDown/ and @message not like /retry:/"
        r" | stats count(*) as slowdowns by bin(5m) as period"
        r" | sort period asc",
    ),
    "lost_pools": (
        "Every time a leg's worker pool was lost, and why: a worker process died (often out of memory), "
        "or none finished a block in time. The first loss of either kind starts a new pool; a second fails the leg.",
        r"fields @timestamp, @logStream, @message"
        r" | filter @message like /Block pool lost/"
        r" | sort @timestamp desc"
        r" | limit 200",
    ),
    "error_rate_over_time": (
        "General error/exception rate per 5-minute bin — a catch-all so "
        "a novel failure mode still shows up as a rising error curve.",
        r"filter @message like /ERROR/ or @message like /Traceback/ or @message like /Exception/"
        r" | stats count(*) as errors by bin(5m) as period"
        r" | sort period asc",
    ),
}


def run_queries(
    session: boto3.session.Session,
    log_group: str,
    start_epoch: int,
    end_epoch: int,
    names: list[str],
) -> dict:
    """Run the named queries and return a JSON-able dict keyed by query name.

    A query that fails hard (rejected/denied/timed out) records ``rows: null``; one that simply
    matched nothing records ``rows: []`` — the caller can tell "couldn't ask" from "asked, nothing
    there". One failing query never aborts the rest: the point is to collect whatever IS available
    for the dossier, so every query is attempted and reported independently (see ``_insights``).
    ``truncated`` flags a result that hit the Insights row cap.
    """
    logs = session.client("logs")
    out: dict = {
        "log_group": log_group,
        "window": {"start": iso(start_epoch), "end": iso(end_epoch)},
        "queries": {},
    }
    for name in names:
        description, query = QUERIES[name]
        rows, truncated = insights_query(logs, log_group, query, start_epoch, end_epoch)
        out["queries"][name] = {"description": description, "rows": rows, "truncated": truncated}
    return out


def main(argv: list[str] | None = None) -> int:
    """Parse args and run the requested Insights queries (or --list)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--profile", default=None, help="AWS profile; default uses the ambient credential chain / AWS_PROFILE"
    )
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--log-group", help="the log group the deployment gives its ingest containers")
    parser.add_argument("--since", help="run start (ISO8601 UTC)")
    parser.add_argument("--until", help="run end (ISO8601 UTC)")
    parser.add_argument("--query", action="append", choices=sorted(QUERIES), help="run only this query (repeatable)")
    parser.add_argument("--list", action="store_true", help="list query names + descriptions and exit")
    args = parser.parse_args(argv)

    if args.list:
        for name, (desc, _) in QUERIES.items():
            print(f"{name}\n    {desc}")
        return 0

    if not args.since or not args.until or not args.log_group:
        parser.error("--log-group, --since and --until are required (unless --list)")

    names = args.query or list(QUERIES)
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    result = run_queries(session, args.log_group, parse_ts(args.since), parse_ts(args.until), names)
    print(json.dumps(result, indent=2))
    # Nonzero if every requested query failed hard (never mask a broken run as clean).
    if all(q["rows"] is None for q in result["queries"].values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

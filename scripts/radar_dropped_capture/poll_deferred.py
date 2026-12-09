"""Capture each cell once its ingest completes: poll the mosaics, then launch the cell's capture tasks.

Usage: poll_deferred.py [interval_s]

Runs until killed, as one small Fargate task (``launch.sh poll_deferred.py``, see the context doc) or
anywhere with the same AWS access. Every ``interval_s`` (default 600) it lists the cells under
``mosaics/`` and, for each not yet in its state, opens the two radar mosaics read-only. When both carry
``ingest_completed_at``, it removes any capture of that cell from an older snapshot (only under the
capture prefix) and launches 8 parts per orbit, one every 15 s, as ``launch.sh`` does. A cell whose
mosaics vanish first is recorded as lost.

It launches nothing in a round where the campaign's own log streams showed an S3 ``SlowDown`` in the
last 15 minutes, because the capture reads the prefixes ingest and inference read. The prod runner
role cannot read logs, so on Fargate this check reports itself unavailable and the operator's health
check has to enforce the pause, by stopping the poller task.

A cell whose two orbits already hold a complete capture of the mosaic tips is recorded and skipped,
so a poller started without state does not recapture. State is ``_poller/state.txt`` under the
capture prefix, one ``zone year launched|lost <time>`` line per cell, plus ``_poller/tasks.txt``,
the capture tasks it launched; a restart resumes from both.
"""

import json
import os
import sys
import time
from collections import Counter

import boto3
import fsspec

from tessera_embeddings.storage.zarr_store import open_store_group_and_tip

CAPTURE = "s3://global-tessera-embeddings/_radar-dropped-capture"
STATE, TASKS = f"{CAPTURE}/_poller/state.txt", f"{CAPTURE}/_poller/tasks.txt"
ORBITS = ("ascending", "descending")
CLUSTER = "global-tessera-prod"
TASK_DEF = "yield-tessera-inference-flow-runner-prod:5"
NETWORK = {
    "awsvpcConfiguration": {
        "subnets": ["subnet-00cece35830eb73e1"],
        "securityGroups": ["sg-0d56c65be63d5c017"],
        "assignPublicIp": "DISABLED",
    }
}
LOG_GROUP = "/ecs/global-tessera-prod"


def log(msg: str) -> None:
    """One timestamped line to stdout (CloudWatch when on Fargate)."""
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def tips(zone: str, year: str) -> dict | None:
    """``{orbit: snapshot}`` when both radar ingests are complete, else None."""
    out = {}
    for orbit in ORBITS:
        root, tip = open_store_group_and_tip(f"s3://global-tessera-inputs/mosaics/{zone}/{year}/sar_{orbit}.zarr")
        if not root.attrs.get("ingest_completed_at"):
            return None
        out[orbit] = tip
    return out


def captured(fs: fsspec.AbstractFileSystem, zone: str, year: str, snaps: dict) -> bool:
    """Whether both orbits already hold a complete capture of the mosaic tips ``snaps``."""
    for orbit, snap in snaps.items():
        base = f"{CAPTURE}/{zone}/{year}/{orbit}".removeprefix("s3://")
        if not fs.exists(f"{base}/meta.json"):
            return False
        meta = json.loads(fs.cat(f"{base}/meta.json"))
        nparts = Counter(int(p.rsplit("of", 1)[1].removesuffix(".json")) for p in fs.glob(f"{base}/part_*.json"))
        whole = any(count == n for n, count in nparts.items())
        if meta["snapshot"] != snap or not whole or len(fs.glob(f"{base}/shard_*.npz")) != meta["shards_with_index"]:
            return False
    return True


def campaign_slowdowns(logs: "boto3.client", mine: set[str]) -> int:
    """SlowDown lines in the last 15 minutes from log streams that are not capture tasks."""
    start, count = int((time.time() - 900) * 1000), 0
    try:
        for page in logs.get_paginator("filter_log_events").paginate(
            logGroupName=LOG_GROUP, startTime=start, filterPattern='"SlowDown"'
        ):
            count += sum(e["logStreamName"].rsplit("/", 1)[-1] not in mine for e in page["events"])
    except logs.exceptions.ClientError as e:
        # The runner role cannot read logs: the operator's health check enforces the pause instead.
        log(f"slow-down check unavailable ({e.response['Error']['Code']}); launching")
    return count


def launch(ecs: "boto3.client", zone: str, year: str, orbit: str, part: int) -> str:
    """One capture part on Fargate, exactly as ``launch.sh capture.py`` runs it."""
    argv = ["capture.py", zone, year, orbit, str(part), "8"]
    py = (
        f"import fsspec,sys; sys.argv={argv!r}; exec(compile(fsspec.open("
        f"'{CAPTURE}/_code/capture.py').open().read(),'capture.py','exec'))"
    )
    resp = ecs.run_task(
        cluster=CLUSTER,
        launchType="FARGATE",
        taskDefinition=TASK_DEF,
        startedBy="radar-capture",
        networkConfiguration=NETWORK,
        overrides={"containerOverrides": [{"name": "flow-runner", "command": ["python", "-c", py]}]},
    )
    if resp["failures"]:
        raise RuntimeError(f"run_task failed: {resp['failures']}")
    return resp["tasks"][0]["taskArn"]


def append(fs: fsspec.AbstractFileSystem, path: str, line: str) -> None:
    """Append ``line`` to an S3 text object (rewritten whole; there is one writer)."""
    old = fs.cat(path).decode() if fs.exists(path) else ""
    fs.pipe(path, (old + line + "\n").encode())


def poll_round(fs: fsspec.AbstractFileSystem, ecs: "boto3.client", logs: "boto3.client", pending: set) -> None:
    """Launch every cell whose ingest has completed; record pending cells whose mosaics vanished as lost."""
    seen = {tuple(line.split()[:2]) for line in (fs.cat(STATE).decode() if fs.exists(STATE) else "").splitlines()}
    mine = {line.split("/")[-1] for line in (fs.cat(TASKS).decode() if fs.exists(TASKS) else "").splitlines()}
    present = {tuple(p.split("/")[-2:]) for p in fs.glob("global-tessera-inputs/mosaics/utm*/*")}
    for zone, year in sorted(pending - present - seen):
        log(f"{zone} {year}: MOSAICS GONE before capture")
        append(fs, STATE, f"{zone} {year} lost {time.ctime()}")
    pending.clear()
    pending.update(present - seen)
    for zone, year in sorted(pending):
        snaps = None
        try:
            snaps = tips(zone, year)
        except Exception as e:  # a store mid-creation: try next round
            log(f"{zone} {year}: {e!s:.120}")
        if snaps is None:
            continue
        if captured(fs, zone, year, snaps):  # captured by hand, or by a poller whose state was lost
            append(fs, STATE, f"{zone} {year} launched already-captured {time.ctime()}")
            log(f"{zone} {year}: already captured at the mosaic tip")
            continue
        if n := campaign_slowdowns(logs, mine):
            log(f"campaign streams logged {n} S3 slow-downs in 15 min: launching nothing this round")
            return
        for orbit, snap in snaps.items():
            meta = f"{CAPTURE}/{zone}/{year}/{orbit}/meta.json"
            if fs.exists(meta) and json.loads(fs.cat(meta))["snapshot"] != snap:
                fs.rm(f"{CAPTURE}/{zone}/{year}/{orbit}".removeprefix("s3://"), recursive=True)
            for part in range(8):
                arn = launch(ecs, zone, year, orbit, part)
                append(fs, TASKS, arn)
                mine.add(arn.split("/")[-1])
                log(f"{zone} {year} {orbit} {part} {arn}")
                time.sleep(15)
        append(fs, STATE, f"{zone} {year} launched {time.ctime()}")


def main(interval: str = "600") -> None:
    """Poll until killed."""
    fs = fsspec.filesystem("s3", use_listings_cache=False)
    region = os.environ.get("AWS_DEFAULT_REGION", "us-west-2")
    ecs, logs = boto3.client("ecs", region_name=region), boto3.client("logs", region_name=region)
    pending: set = set()
    while True:
        try:
            poll_round(fs, ecs, logs, pending)
            log("round done")
        except Exception as e:  # expired credentials or a transient S3/ECS error: retry next round
            log(f"round failed: {e!s:.300}")
        time.sleep(int(interval))


if __name__ == "__main__":
    main(*sys.argv[1:])

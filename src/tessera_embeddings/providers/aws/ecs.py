"""Finding and stopping ECS tasks by the flow run that started them.

No flow in this package starts ECS tasks of its own: an ingest leg's worker processes live and die with
its container. These serve a deployment's sweep of tasks left behind by runs that no longer exist.
"""

from __future__ import annotations

import logging
import os
from typing import Any

#: Tag key that names the flow run an ECS task belongs to.
FLOW_RUN_TAG = "tessera-flow-run-id"


def _region_from_arn(arn: str) -> str | None:
    """The region encoded in an AWS ARN, or ``None`` if it does not look like one.

    ``arn:aws:ecs:<region>:<account>:cluster/<name>`` — field 3. ``None`` rather than a guess
    lets boto3 fall back to its own resolution for a malformed or non-standard ARN.
    """
    parts = arn.split(":")
    return parts[3] if len(parts) > 4 and parts[3] else None


def ecs_inventory_client(region: str | None = None) -> Any:  # noqa: ANN401 — botocore client, untyped
    """A boto3 ECS client configured to survive a cluster-wide task enumeration.

    **Use this for any code that paginates ``list_tasks``/``describe_tasks``**, in either
    repo. Walking a wide cluster costs ~2 calls per 100 tasks, and both land in ECS's
    *cluster service resource read* bucket, which refills at **one request per second** with
    a burst of ten — the tightest bucket ECS has. At 36 concurrent cells (~1,200 tasks) one
    walk is ~24 calls, and boto3's default of four legacy retries gives up partway with
    ``ThrottlingException: Rate exceeded``.

    ``adaptive`` mode plus a generous attempt budget, and both are needed: adaptive paces
    requests into the learned throttle rather than retrying into an empty bucket, but pacing
    alone still gives up while the bucket is starved, and attempts alone hammer it.

    **The bucket is shared**, so a caller cannot reduce contention by making fewer calls; it can
    only wait for a gap. Hence a budget sized for minutes, not seconds.

    The caller that matters is the orphan-fleet sweep: it enumerates to stop fleets a dead
    run left behind, so it runs precisely when the cluster is widest and a leak is most
    expensive. Nothing waits on a sweep, so finishing slowly beats failing. A quota raise is
    the real remedy (yield-embeddings ``docs/aws-quota-requests.md``), but this client must
    not depend on being granted one.
    """
    import boto3
    from botocore.config import Config

    return boto3.client(
        "ecs",
        region_name=region,
        config=Config(retries={"max_attempts": 30, "mode": "adaptive"}),
    )


def stop_ecs_tasks_by_tag(
    tag_key: str,
    tag_value: str,
    *,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    cluster_arn: str | None = None,
) -> int:
    """Stop every running ECS task in a cluster carrying ``tag_key=tag_value``.

    For tasks whose owning flow is gone, found from nothing but the flow-run id they were tagged
    with — the same pattern as ``ray.terminate_ray_instances_by_tag``.
    Idempotent: already-stopped tasks no longer match.

    ``cluster_arn`` defaults to the environment's ``ECS_CLUSTER_ARN``. Returns the
    number of tasks stopped; 0 with a warning when neither is given.
    """
    arn = cluster_arn or os.environ.get("ECS_CLUSTER_ARN", "")
    if not arn:
        log.warning("ECS_CLUSTER_ARN unset — cannot sweep tasks for %s=%s", tag_key, tag_value)
        return 0
    # Built in the CLUSTER's region, not the ambient one. A cluster ARN carries its region,
    # and passing one to a default-region client does not redirect the call, so a
    # cross-region sweep would list nothing and leave the tasks running and billing.
    ecs = ecs_inventory_client(_region_from_arn(arn))
    task_arns: list[str] = []
    paginator = ecs.get_paginator("list_tasks")
    for page in paginator.paginate(cluster=arn):
        task_arns.extend(page.get("taskArns", []))
    stopped = 0
    for i in range(0, len(task_arns), 100):  # describe_tasks caps at 100 per call
        desc = ecs.describe_tasks(cluster=arn, tasks=task_arns[i : i + 100], include=["TAGS"])
        for task in desc.get("tasks", []):
            if any(t.get("key") == tag_key and t.get("value") == tag_value for t in task.get("tags", [])):
                ecs.stop_task(cluster=arn, task=task["taskArn"], reason=f"tessera teardown: {tag_key}={tag_value}")
                stopped += 1
    log.warning("Stopped %d ECS task(s) tagged %s=%s", stopped, tag_key, tag_value)
    return stopped

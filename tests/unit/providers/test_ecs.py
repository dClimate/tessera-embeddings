"""Sweeping ECS tasks by the flow run they are tagged with, and the client that survives doing it."""

from __future__ import annotations

import logging

from tessera_embeddings.providers.aws import ecs


class TestStopEcsTasksByTag:
    """The sweep over a fake cluster of tagged tasks."""

    class _FakeEcs:
        def __init__(self, tagged: dict[str, dict[str, str]]) -> None:
            self.tagged = tagged  # taskArn -> tags
            self.stopped: list[str] = []

        def get_paginator(self, name):
            arns = list(self.tagged)

            class _P:
                def paginate(self, cluster):
                    # two pages, to prove pagination is honoured
                    yield {"taskArns": arns[:1]}
                    yield {"taskArns": arns[1:]}

            return _P()

        def describe_tasks(self, cluster, tasks, include):
            assert include == ["TAGS"]
            return {
                "tasks": [
                    {"taskArn": a, "tags": [{"key": k, "value": v} for k, v in self.tagged[a].items()]} for a in tasks
                ]
            }

        def stop_task(self, cluster, task, reason):
            self.stopped.append(task)

    def _sweep(self, monkeypatch, tagged, *, arn="arn:aws:ecs:eu-west-1:1:cluster/test", **kw):
        fake = self._FakeEcs(tagged)
        monkeypatch.setenv("ECS_CLUSTER_ARN", arn)
        import boto3

        self.client_kwargs: dict = {}
        monkeypatch.setattr(boto3, "client", lambda name, **ck: (self.client_kwargs.update(ck), fake)[1])
        n = ecs.stop_ecs_tasks_by_tag(ecs.FLOW_RUN_TAG, "run-A", log=logging.getLogger("t"), **kw)
        return n, fake

    def test_client_is_built_in_the_cluster_arns_region(self, monkeypatch):
        """A cluster ARN carries its region, and a default-region client does not follow
        it — a cross-region sweep would list nothing and leave the fleet billing.
        """
        self._sweep(monkeypatch, {}, arn="arn:aws:ecs:eu-west-1:1:cluster/test")
        assert self.client_kwargs["region_name"] == "eu-west-1"

    def test_stops_only_this_runs_tasks(self, monkeypatch):
        tagged = {
            "arn:task/sched-A": {"tessera-flow-run-id": "run-A"},
            "arn:task/worker-A": {"tessera-flow-run-id": "run-A", "createdBy": "dask-cloudprovider"},
            "arn:task/worker-B": {"tessera-flow-run-id": "run-B"},  # another run's cluster: untouched
            "arn:task/untagged": {},
        }
        n, fake = self._sweep(monkeypatch, tagged)
        assert n == 2
        assert sorted(fake.stopped) == ["arn:task/sched-A", "arn:task/worker-A"]

    def test_missing_cluster_arn_warns_and_returns_zero(self, monkeypatch, caplog):
        monkeypatch.delenv("ECS_CLUSTER_ARN", raising=False)
        with caplog.at_level(logging.WARNING):
            n = ecs.stop_ecs_tasks_by_tag("k", "v", log=logging.getLogger("t"))
        assert n == 0
        assert any("ECS_CLUSTER_ARN" in r.getMessage() for r in caplog.records)

    def test_the_sweep_paces_itself_into_the_ecs_read_throttle(self, monkeypatch):
        """Enumerating a wide cluster costs several calls per hundred tasks, into the
        tightest rate bucket ECS has, and boto3's default legacy retries give up partway.
        Without pacing, the orphan sweep fails under exactly the load it exists to clean
        up — a safety mechanism that is unavailable when it is most needed.

        Asserts the config reaches the client, so reverting to a bare ``boto3.client``
        fails here rather than silently at fleet width.
        """
        self._sweep(monkeypatch, {})
        retries = self.client_kwargs["config"].retries
        assert retries["mode"] == "adaptive", "adaptive PACES into the bucket; more retries alone do not"
        assert retries["max_attempts"] >= 10

    def test_botocore_actually_resolves_that_retry_mode(self):
        """``Config`` carries the request unvalidated, so a typo'd mode would satisfy the
        assertions above and configure nothing. Checked on a real client, hence no
        ``boto3.client`` monkeypatch here.
        """
        assert ecs.ecs_inventory_client("us-west-2").meta.config.retries["mode"] == "adaptive"

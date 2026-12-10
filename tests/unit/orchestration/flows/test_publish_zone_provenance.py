"""publish-zone-provenance flow: what it hands the runner, and which outcomes end it FAILED."""

from __future__ import annotations

import logging
from functools import partial

import pytest

import tessera_embeddings.orchestration.prefect.flows.publish_zone_provenance as mod
from tessera_embeddings.orchestration.runners.zone_fill import Settlement


@pytest.mark.parametrize(
    "outcome",
    [
        Settlement("settled"),
        Settlement("left alone", "the store does not record its zone-year complete with this run in it"),
        Settlement("settled", "no pending marker"),
        Settlement("failed", "the record was not published; see the log"),
    ],
    ids=str,
)
def test_the_flow_run_fails_only_when_the_record_or_its_settling_failed(monkeypatch, outcome):
    """Left alone means the commit has not landed, and its fill settles the run then."""
    seen: dict = {}
    monkeypatch.setattr(mod, "get_run_logger", lambda: logging.getLogger("test-provenance"))
    monkeypatch.setattr(mod, "publish_marked_run", lambda *a, **k: seen.update(args=a, **k) or outcome)
    run = {"zone": "utm48n", "year": 2020, "staging_base": "s3://o/staging/utm48n/2020", "run_id": "r1"}
    publish = partial(mod.publish_zone_provenance.fn, **run, s3_region="us-west-2", copy_workers=32)
    if outcome.status == "failed":
        with pytest.raises(RuntimeError, match="Retry this flow run"):
            publish()
    else:
        assert publish() == {"outcome": str(outcome)}
    staging_base, run_id, access = seen["args"]
    assert (staging_base, run_id, seen["copy_workers"]) == (run["staging_base"], "r1", 32)
    assert (access.s3_region, access.mosaic_credentials.__name__) == ("us-west-2", "iam_icechunk_credentials")


@pytest.mark.parametrize(
    ("failures", "created", "raises"),
    [(1, [], False), (2, ["run"], False), (2, [], True), (2, ConnectionError("lookup failed"), False)],
)
def test_a_failed_dispatch_is_made_once_more_then_found_by_its_key(monkeypatch, failures, created, raises):
    """The server may have created the run before failing: a second call or a lookup by key finds it.

    Only a lookup that succeeds and finds nothing lets the fill publish itself (the dispatch raises);
    a failed lookup counts as dispatched, since the run may exist and two publishers would race.
    """
    calls: list[str] = []

    def run_deployment(name, **kwargs):
        calls.append(kwargs["idempotency_key"])
        if len(calls) <= failures:
            raise TimeoutError("response lost")

    monkeypatch.setattr(mod, "run_deployment", run_deployment)

    def lookup(key):
        calls.append(f"lookup {key}")
        if isinstance(created, Exception):
            raise created
        return created

    monkeypatch.setattr(mod, "_runs_with_key", lookup)
    dispatch = partial(mod.provenance_dispatcher("publish-zone-provenance/p", None), "utm48n", 2020, "s3://o/s", "r1")
    if raises:
        with pytest.raises(TimeoutError):
            dispatch()
    else:
        dispatch()
    key = "provenance-s3://o/s/r1"
    assert calls == [key, key] + ([f"lookup {key}"] if failures == 2 else [])

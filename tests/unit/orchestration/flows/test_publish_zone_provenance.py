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


@pytest.mark.parametrize("failures", [1, 2])
def test_a_failed_dispatch_is_made_once_more_with_the_same_key(monkeypatch, failures):
    """The server may have created the run before failing; the key makes the second call return it."""
    calls: list[str] = []

    def run_deployment(name, **kwargs):
        calls.append(kwargs["idempotency_key"])
        if len(calls) <= failures:
            raise TimeoutError("response lost")

    monkeypatch.setattr(mod, "run_deployment", run_deployment)
    dispatch = mod.provenance_dispatcher("publish-zone-provenance/p", None)
    if failures == 2:
        with pytest.raises(TimeoutError):
            dispatch("utm48n", 2020, "s3://o/staging", "r1")
    else:
        dispatch("utm48n", 2020, "s3://o/staging", "r1")
    assert calls == ["provenance-r1", "provenance-r1"]

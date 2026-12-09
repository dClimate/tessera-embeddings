"""sweep-pending-provenance flow: its scope, the fills it steps around, and how its run ends."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from prefect.client.schemas.objects import State, StateType

import tessera_embeddings.orchestration.prefect.flows.sweep_pending_provenance as mod
from tessera_embeddings.config.paths import BucketPaths
from tessera_embeddings.orchestration.runners.zone_fill import Settlement


def _run(name: str, flow: str, **parameters) -> SimpleNamespace:
    """A flow run that has not ended."""
    return SimpleNamespace(
        name=name, id=f"id-{name}", flow=flow, state=State(type=StateType.RUNNING), parameters=parameters
    )


class _Client:
    """Prefect client stand-in: the flow runs that have not ended, answered by flow name."""

    def __init__(self, runs):
        self.runs, self.not_states = runs, None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read_flow_runs(self, *, flow_filter, flow_run_filter):
        self.not_states = flow_run_filter.state.type.not_any_
        return [r for r in self.runs if r.flow in flow_filter.name.any_]


@pytest.fixture
def swept(tmp_path, monkeypatch) -> dict:
    """Staging for a campaign and one update on disk, nothing else running, and what the flow passed to the sweep."""
    paths = BucketPaths(inputs=str(tmp_path / "in"), outputs=str(tmp_path / "out"))
    update_root = paths.update_staging("u1", paths.global_store("tessera"))
    for base in ("utm48n/2020", "utm48n/2021", "utm48s/2020", "01N/2020"):
        (tmp_path / "out" / "staging" / base / "run").mkdir(parents=True)
    (tmp_path / update_root.removeprefix(str(tmp_path)).lstrip("/") / "utm48n" / "2020").mkdir(parents=True)
    seen: dict = {
        "paths": paths,
        "update_root": update_root,
        "client": _Client([]),
        "outcomes": {"m": Settlement("settled")},
    }
    monkeypatch.setattr(mod, "get_run_logger", lambda: logging.getLogger("test-sweep"))
    monkeypatch.setattr(mod, "get_client", lambda sync_client: seen["client"])
    monkeypatch.setattr(mod, "settle_provenance", lambda bases, **k: seen.update(bases=bases, **k) or seen["outcomes"])
    return seen


def _cells(swept: dict, root: str) -> set[str]:
    return {base.split("://", 1)[-1].removeprefix(root).lstrip("/") for base in swept["bases"]}


@pytest.mark.parametrize(
    ("scope", "cells"),
    [
        ({}, {"utm48n/2020", "utm48n/2021", "utm48s/2020", "01N/2020"}),
        ({"zones": ["UTM48N", "1n"]}, {"utm48n/2020", "utm48n/2021", "01N/2020"}),
        ({"years": [2020]}, {"utm48n/2020", "utm48s/2020", "01N/2020"}),
        ({"zones": ["utm60n"]}, set()),
    ],
    ids=["everything staged", "zones", "years", "a zone with no staging"],
)
def test_the_sweep_covers_the_staged_zone_years_in_scope_and_never_an_updates_root(swept, tmp_path, scope, cells):
    result = mod.sweep_pending_provenance.fn(paths=swept["paths"], **scope)
    assert _cells(swept, str(tmp_path / "out" / "staging")) == cells
    assert result == {"zone_years": len(cells), "markers": {"m": "settled"}}


def test_the_sweep_takes_the_fills_credentials_and_width_and_asks_about_live_fills(swept):
    mod.sweep_pending_provenance.fn(paths=swept["paths"], zones=["utm48n"], copy_workers=24, s3_region="us-west-2")
    assert (swept["copy_workers"], swept["busy"]) == (24, mod.live_fill_listing)
    assert swept["access"].mosaic_credentials.__name__ == "iam_icechunk_credentials"
    assert swept["access"].s3_region == "us-west-2"


def test_an_updates_staging_is_swept_under_its_own_root(swept):
    mod.sweep_pending_provenance.fn(paths=swept["paths"], update="u1")
    assert _cells(swept, swept["update_root"]) == {"utm48n/2020"}


@pytest.mark.parametrize(
    ("outcome", "fails"),
    [
        (Settlement("left alone", "busy"), False),
        (Settlement("superseded", "no record owed"), False),
        (Settlement("failed", "see the log"), True),
    ],
)
def test_a_sweep_ends_failed_only_when_settling_a_marker_failed_naming_each_and_how(swept, outcome, fails):
    """A marker left alone is waiting, and the health check's age alert is what keeps it visible."""
    swept["outcomes"] = {"s3://o/staging/utm48n/2020/r1/m.json": Settlement("settled"), "s3://o/r2/m.json": outcome}
    if not fails:
        returned = mod.sweep_pending_provenance.fn(paths=swept["paths"])["markers"]
        assert returned == {path: str(o) for path, o in swept["outcomes"].items()}
        return
    failure = r"failed on 1 of 2 pending marker\(s\): s3://o/r2/m.json: failed: see the log$"
    with pytest.raises(mod.ProvenanceSweepIncompleteError, match=failure):
        mod.sweep_pending_provenance.fn(paths=swept["paths"])
    assert "bases" in swept, "it failed before sweeping anything"


def test_the_sweep_refuses_to_start_beside_another_sweep_but_not_beside_itself_or_a_fill(swept, monkeypatch):
    own, fill = _run("this-sweep", mod.SWEEP_FLOW), _run("a-fill", "fill-zones-sequential", cells=[["utm48n", 2020]])
    other = _run("brave-fox", mod.SWEEP_FLOW)
    monkeypatch.setattr(mod.flow_run_ctx, "id", own.id, raising=False)
    swept["client"] = _Client([own, fill, other])
    refusal = r"refused to start: another sweep has not ended: brave-fox \(id-brave-fox, RUNNING\)\. Nothing"
    with pytest.raises(RuntimeError, match=refusal):
        mod.sweep_pending_provenance.fn(paths=swept["paths"])
    assert "bases" not in swept, "two sweeps could run one run's provenance at once"
    assert set(swept["client"].not_states) == {s for s in StateType if State(type=s).is_final()}
    swept["client"].runs.remove(other)
    assert mod.sweep_pending_provenance.fn(paths=swept["paths"])["markers"] == {"m": "settled"}


@pytest.mark.parametrize(
    ("fill", "listed"),
    [
        (_run("chained", "fill-zones-sequential", cells=[["01N", 2020], ["UTM48N", 2020]]), True),
        (_run("single", "fill-zone-year", zone="utm48n", year=2020), True),
        (_run("other-year", "fill-zones-sequential", cells=[["utm48n", 2021], ["utm48s", 2020]]), False),
        (_run("other-cell", "fill-zone-year", zone="utm48s", year=2020), False),
        (_run("update-by-hand", "fill-zones-sequential", cells=None, update="u1"), True),
        (_run("unreadable", "fill-zones-sequential", cells=["utm48n-2020"]), True),
        (_run("campaign", "run-global-campaign", zones=["utm48n"]), False),
    ],
    ids=lambda v: v.name if isinstance(v, SimpleNamespace) else None,
)
def test_a_zone_year_is_busy_while_a_fill_that_has_not_ended_lists_it(swept, fill, listed):
    """A fill whose cells cannot be read is taken to list it; the campaign driver lists nothing itself."""
    swept["client"] = _Client([fill])
    reason = mod.live_fill_listing("utm48n", 2020)
    assert (reason is not None) is listed
    assert reason is None or f"fill flow run {fill.name} (id-{fill.name}, RUNNING)" in reason

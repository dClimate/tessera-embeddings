"""sweep-pending-provenance flow: its scope, the fills it steps around, and how its run ends."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from prefect.client.schemas.objects import State, StateType

import tessera_embeddings.orchestration.prefect.flows.sweep_pending_provenance as mod
from tessera_embeddings.config.paths import BucketPaths
from tessera_embeddings.orchestration.runners.zone_fill import Settlement


def _run(name: str, flow: str, start: int = 0, **parameters) -> SimpleNamespace:
    """A flow run that has not ended, expected to start at ``start``."""
    return SimpleNamespace(
        name=name,
        id=f"id-{name}",
        flow=flow,
        state=State(type=StateType.RUNNING),
        parameters=parameters,
        expected_start_time=datetime(2026, 12, 10, tzinfo=UTC) + timedelta(minutes=start),
    )


class _Client:
    """Prefect client stand-in: the flow runs that have not ended, answered by flow name."""

    def __init__(self, runs, ends_after_first_page=None):
        self.runs, self.not_states, self.ends = runs, None, ends_after_first_page

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read_flow_runs(self, *, flow_filter, flow_run_filter, sort, limit):
        self.not_states = flow_run_filter.state.type.not_any_
        after = flow_run_filter.expected_start_time.after_
        named = [r for r in self.runs if r.flow in flow_filter.name.any_]
        page = sorted(
            (r for r in named if after is None or r.expected_start_time >= after), key=lambda r: r.expected_start_time
        )[:limit]
        if self.ends is not None:  # a first-page run ends before the next page is read
            self.runs.remove(self.ends)
            self.ends = None
        return page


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
        ({"update": "u1"}, {"utm48n/2020"}),
    ],
    ids=["everything staged", "zones", "years", "a zone with no staging", "an update's own root"],
)
def test_the_sweep_covers_the_staged_zone_years_in_scope_under_the_campaigns_root_or_an_updates(
    swept, tmp_path, scope, cells
):
    result = mod.sweep_pending_provenance.fn(paths=swept["paths"], copy_workers=24, s3_region="us-west-2", **scope)
    root = swept["update_root"] if "update" in scope else str(tmp_path / "out" / "staging")
    assert _cells(swept, root) == cells and swept["busy"] is mod.live_fill_listing
    passed = (swept["copy_workers"], swept["access"].s3_region, swept["access"].mosaic_credentials.__name__)
    assert passed == (24, "us-west-2", "iam_icechunk_credentials")
    assert result == {"zone_years": len(cells), "markers": {"m": "settled"}}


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
        (_run("provenance", "publish-zone-provenance", zone="utm48n", year=2020), True),
        (_run("other-provenance", "publish-zone-provenance", zone="utm48n", year=2021), False),
    ],
    ids=lambda v: v.name if isinstance(v, SimpleNamespace) else None,
)
def test_a_zone_year_is_busy_while_a_fill_or_provenance_run_that_has_not_ended_lists_it(swept, fill, listed):
    """A fill whose cells cannot be read is taken to list it; the campaign driver lists nothing itself."""
    swept["client"] = _Client([fill])
    reason = mod.live_fill_listing("utm48n", 2020)
    assert (reason is not None) is listed
    assert reason is None or f"flow run {fill.name} (id-{fill.name}, RUNNING)" in reason


@pytest.mark.parametrize("a_run_ends_between_pages", [False, True])
def test_a_listing_run_past_the_first_page_still_makes_the_zone_year_busy(swept, a_run_ends_between_pages):
    """The server answers at most a page per call; a campaign can have more live runs than that."""
    others = [_run(f"p{i}", "publish-zone-provenance", i, zone="utm48s", year=2020) for i in range(mod._PAGE)]
    late = _run("late", "publish-zone-provenance", mod._PAGE, zone="utm48n", year=2020)
    swept["client"] = _Client([*others, late], others[0] if a_run_ends_between_pages else None)
    assert "late" in mod.live_fill_listing("utm48n", 2020)


def test_a_zone_year_is_busy_when_a_full_page_of_live_runs_shares_one_start_time(swept):
    """Paging by start time cannot reach past such a page, so the runs behind it are assumed to list it."""
    swept["client"] = _Client([_run(f"p{i}", "fill-zone-year", zone="utm48s", year=2020) for i in range(mod._PAGE + 1)])
    assert "could not list live runs completely" in str(mod.live_fill_listing("utm48n", 2020))

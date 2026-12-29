"""seed_global_store flow: which model and minimum-depth rule a seed stamps.

Exercised via ``.fn`` with the repo ops mocked, so no Icechunk store is created, except where
adding years is tested: what matters there is whether the store changed.
"""

from __future__ import annotations

import logging

import icechunk
import pytest
import zarr
import zarr.errors

import tessera_embeddings.orchestration.prefect.flows.seed_global_store as mod
from tessera_embeddings.config.paths import BucketPaths

_PATHS = BucketPaths(inputs="s3://in", outputs="s3://out")


def _capture_seed(monkeypatch) -> dict:
    """Force the create path and capture the model and depth rule passed to seed_zone_groups."""
    monkeypatch.setattr(mod, "get_run_logger", lambda: logging.getLogger("test-seed"))
    monkeypatch.setattr(mod, "create_global_repo", lambda *a, **k: object())

    def _raise_open(*a, **k):
        raise FileNotFoundError("no store yet")

    monkeypatch.setattr(mod, "open_global_repo", _raise_open)  # → create path, seeded=set()
    captured: dict = {}

    def _fake_seed(repo, todo, *, years, model_version, optical_min_obs, commit_msg):
        captured["model_version"] = model_version
        captured["optical_min_obs"] = optical_min_obs
        captured["groups"] = sorted(spec.group_name for spec in todo)
        return "snapshot"

    monkeypatch.setattr(mod, "seed_zone_groups", _fake_seed)
    return captured


@pytest.mark.parametrize(("model", "layout"), [("v1.1", "hemispheres"), ("v2-large", "utm_zones")])
def test_seed_stamps_the_model_and_takes_its_zone_layout(monkeypatch, model, layout):
    """The seed records the model every later fill follows, and a new store takes its layout."""
    captured = _capture_seed(monkeypatch)
    mod.seed_global_store.fn(paths=_PATHS, model_version=model)
    assert captured["model_version"] == model
    assert captured["groups"] == sorted(mod.zones(layout))


def test_an_existing_store_keeps_its_zone_layout_whatever_the_model(monkeypatch):
    """A v2 seed into a hemisphere store finishes that store's 120 groups, not 60 utm columns."""
    _seeded(monkeypatch, {"geoemb:model": "tessera-v1.1"}, cells_landed=0, seeded_zones=3)
    seen: dict = {}
    monkeypatch.setattr(mod, "seed_zone_groups", lambda repo, todo, **kw: seen.update(todo=todo) or "SNAP")
    mod.seed_global_store.fn(paths=_PATHS, model_version="v2-large")
    assert {spec.hemisphere for spec in seen["todo"]} == {"N", "S"}


def test_seed_creates_on_missing_repo_icechunk_error(monkeypatch):
    """A genuinely-missing repo (IcechunkError "doesn't exist") takes the create path."""
    captured = _capture_seed(monkeypatch)

    def _raise_missing(*a, **k):
        raise icechunk.IcechunkError("the repository doesn't exist")

    monkeypatch.setattr(mod, "open_global_repo", _raise_missing)
    mod.seed_global_store.fn(paths=_PATHS)
    assert captured["model_version"] == "v1.1"  # seed_zone_groups ran


def test_seed_reraises_transient_icechunk_error(monkeypatch):
    """A transient IcechunkError (timeout/auth) must NOT be treated as a missing repo —
    it re-raises instead of creating a fresh repo against a store that may already exist.
    """
    _capture_seed(monkeypatch)

    def _raise_transient(*a, **k):
        raise icechunk.IcechunkError("connection timed out")

    monkeypatch.setattr(mod, "open_global_repo", _raise_transient)
    created: list = []
    monkeypatch.setattr(mod, "create_global_repo", lambda *a, **k: created.append(1) or object())
    with pytest.raises(icechunk.IcechunkError, match="timed out"):
        mod.seed_global_store.fn(paths=_PATHS)
    assert created == []  # never entered the create path


def test_seed_treats_rootless_existing_repo_as_unseeded(monkeypatch):
    """Idempotency edge: a repo that OPENS fine but has no root group yet (a prior
    run created + saved config, then crashed before the first seed commit) must be
    treated as unseeded and seeded, not raise. campaign_status reads a rootless
    store and raises GroupNotFoundError; the flow swallows that → seeded=set().
    """
    captured = _capture_seed(monkeypatch)  # mocks seed_zone_groups + logger + create
    monkeypatch.setattr(mod, "open_global_repo", lambda *a, **k: object())  # repo EXISTS

    def _rootless(*a, **k):
        raise zarr.errors.GroupNotFoundError("no group found in store")

    monkeypatch.setattr(mod, "campaign_status", _rootless)
    mod.seed_global_store.fn(paths=_PATHS)
    # Reached seeding (seeded=set()) instead of propagating the read error.
    assert captured["model_version"] == "v1.1"


@pytest.mark.parametrize("rule", [None, 25])
def test_the_minimum_depth_rule_is_exactly_the_one_requested(monkeypatch, rule):
    """A seed with no explicit rule stamps NO rule, and an explicit one reaches the seeder.

    The rule decides what the product contains and can never be changed for the store
    afterwards, so a value inherited from whatever the config module happened to hold is not a
    decision anyone took — a store stamped with a rule nobody chose, permanently, and every fill
    afterwards enforcing it.
    """
    captured = _capture_seed(monkeypatch)
    kw = {} if rule is None else {"optical_min_obs": rule}  # None: the flow's own default
    mod.seed_global_store.fn(paths=_PATHS, **kw)
    assert captured["optical_min_obs"] == rule


def _seeded(monkeypatch, root_attrs: dict, *, cells_landed: int, seeded_zones: int = len(mod.zones("hemispheres"))):
    """Wire a store with ``seeded_zones`` zone groups present (all by default), a given root and
    a given amount of landed data. Fewer than all takes the INCREMENTAL path.
    """
    monkeypatch.setattr(mod, "get_run_logger", lambda: logging.getLogger("test-seed"))

    class _Root:
        def __init__(self) -> None:
            self.attrs = root_attrs

        def __getitem__(self, _name):  # the year-axis probe reads one seeded group
            return self

    monkeypatch.setattr(
        mod,
        "open_global_repo",
        lambda *a, **k: type("R", (), {"readonly_session": lambda s, branch: type("S", (), {"store": object()})()})(),
    )
    present = list(mod.zones("hemispheres"))[:seeded_zones]
    monkeypatch.setattr(
        mod,
        "campaign_status",
        lambda repo, years: type("St", (), {"zones": present, "zone_years_done": cells_landed})(),
    )
    monkeypatch.setattr(mod.zarr, "open_group", lambda *a, **k: _Root())
    # These tests are about the ROOT IDENTITY, and their `_Root` is not a zarr group — the
    # layout check needs real arrays. Covered on its own below.
    monkeypatch.setattr(mod, "_check_layout_matches", lambda *a, **k: None)
    monkeypatch.setattr(mod, "missing_seeded_arrays", lambda *a, **k: set())
    monkeypatch.setattr(mod, "spatial_dims_of", lambda grp: ("northing", "easting"))
    monkeypatch.setattr(mod, "level0", lambda grp: grp)
    monkeypatch.setattr(mod, "read_time_values", lambda grp: list(mod.CAMPAIGN_YEARS))
    monkeypatch.setattr(mod, "year_of", lambda t: t)
    monkeypatch.setattr(mod, "append_years", lambda *a, **k: ())
    monkeypatch.setattr(mod, "check_root_identity", lambda *a, **k: None)


def test_a_rerun_over_existing_groups_validates_their_layout(monkeypatch):
    """The no-work return used to check root identity and nothing else.

    `seed_zone_groups` validates the existing groups' layout, but only while it is creating
    something — and it creates nothing when all 120 already exist. So a rerun against a
    store carrying an older schema (a missing `month` or `time_bnds` array) reported
    "seeded successfully" having applied a check the helper itself would have failed, and
    the defect surfaced later at fill or read time against a store an operator was told
    was fine.

    The check's own behaviour is covered against real stores in `test_global_store.py`;
    what this pins is that the flow reaches it on the path that creates nothing.
    """
    _seeded(monkeypatch, {"geoemb:model": "tessera-v1.1"}, cells_landed=0)
    seen: dict = {}

    def _refuse(grp, gname, layout):
        seen["group"] = gname
        raise ValueError(f"Refusing to seed: existing group {gname!r} has no 'month' array")

    monkeypatch.setattr(mod, "_check_layout_matches", _refuse)

    with pytest.raises(ValueError, match="has no 'month' array"):
        mod.seed_global_store.fn(paths=_PATHS)
    assert seen["group"], "the flow must probe a seeded group, not skip the check"


def test_a_rerun_over_groups_missing_a_coordinate_is_refused(monkeypatch):
    """The layout check alone does not cover this, which is why the first fix was incomplete.

    `_check_layout_matches` iterates `layout.arrays` — the six DATA arrays — while a seed also
    writes six coordinates beside them. A store seeded by an older schema without `month` or
    `time_bnds` therefore passed the layout check and still reported a clean reseed, then
    failed at fill or read: `s2_month_covered` with no calendar labels, the time axis with no
    CF bounds. `seed_zone_groups` has always caught this, but only while creating something,
    and it creates nothing when all 120 zones exist.
    """
    _seeded(monkeypatch, {"geoemb:model": "tessera-v1.1"}, cells_landed=0)
    monkeypatch.setattr(mod, "_check_layout_matches", lambda *a, **k: None)  # the OTHER check passes
    monkeypatch.setattr(mod, "missing_seeded_arrays", lambda *a, **k: {"month", "time_bnds"})

    with pytest.raises(ValueError, match=r"missing.*month"):
        mod.seed_global_store.fn(paths=_PATHS)


def test_an_unstamped_but_empty_store_gets_its_identity_written(monkeypatch):
    """Seeding a store that predates the root identity must RECORD what was asked for.

    `seed_zone_groups` stamps as a side effect of creating groups, so a store whose 120
    groups already exist never reaches that line. The flow reported a clean seed having
    written neither the model nor the depth rule — and the fill gates pass on an
    ABSENT attr, so the store would then accept anything.
    """
    _seeded(monkeypatch, {}, cells_landed=0)
    stamped: dict = {}
    monkeypatch.setattr(
        mod,
        "stamp_root_identity",
        lambda repo, **kw: stamped.update(kw) or "SNAP1",
    )
    out = mod.seed_global_store.fn(paths=_PATHS, optical_min_obs=15)
    assert stamped["optical_min_obs"] == 15
    assert out["seeded_now"] == 0, "nothing is created — only the identity is written"


def test_an_unstamped_store_holding_data_is_refused_rather_than_stamped(monkeypatch):
    """The stamp is write-once and every later fill reads it, so it must not be a guess.

    Nothing here can know which encoder or depth rule already-landed cells were filtered
    under, and claiming one would be a false provenance record — worse than the missing
    attr it fixes. So this raises instead of stamping.
    """
    _seeded(monkeypatch, {}, cells_landed=7)
    monkeypatch.setattr(mod, "stamp_root_identity", lambda *a, **k: pytest.fail("must not stamp over existing data"))
    with pytest.raises(ValueError, match="no root identity"):
        mod.seed_global_store.fn(paths=_PATHS, optical_min_obs=15)


def test_a_partially_seeded_store_holding_data_is_not_stamped_by_the_incremental_seed(monkeypatch):
    """The same refusal, on the path that never had it.

    `seed_zone_groups` stamps the root identity whenever it is absent, as a side effect of adding
    the missing groups. Only the every-zone-exists path checked for landed cells first, so a store
    with SOME zones seeded, no root identity and cells already filled had those cells silently
    attributed to an encoder and a depth rule nobody verified — and the stamp is write-once and read
    by every later fill to decide what may write, so later fills would then mix under it.
    """
    _seeded(monkeypatch, {}, cells_landed=4, seeded_zones=3)
    monkeypatch.setattr(mod, "seed_zone_groups", lambda *a, **k: pytest.fail("must not seed, because seeding stamps"))
    with pytest.raises(ValueError, match="no root identity"):
        mod.seed_global_store.fn(paths=_PATHS, optical_min_obs=15)


def test_a_partially_seeded_store_with_no_data_still_seeds_the_remainder(monkeypatch):
    """The refusal is about attributing EXISTING cells, so an empty partial store proceeds.

    Without this the guard would break the ordinary resume-a-partial-seed path, which is the
    reason the incremental branch exists.
    """
    _seeded(monkeypatch, {}, cells_landed=0, seeded_zones=3)
    seen: dict = {}
    monkeypatch.setattr(mod, "seed_zone_groups", lambda repo, todo, **kw: seen.update(kw, n=len(todo)) or "SNAP2")
    out = mod.seed_global_store.fn(paths=_PATHS, optical_min_obs=15)
    assert seen["n"] == len(mod.zones("hemispheres")) - 3, "the remainder is seeded"
    assert seen["optical_min_obs"] == 15
    assert out["seeded_now"] == len(mod.zones("hemispheres")) - 3


def test_a_partially_seeded_store_that_is_already_stamped_seeds_the_remainder(monkeypatch):
    """A store WITH an identity is the normal partial-seed case, landed cells or not: the identity
    is already established, so adding groups attributes nothing new.
    """
    _seeded(monkeypatch, {"geoemb:model": "tessera-v1.1", "optical_min_obs": 15}, cells_landed=9, seeded_zones=3)
    seen: dict = {}
    monkeypatch.setattr(mod, "seed_zone_groups", lambda repo, todo, **kw: seen.update(n=len(todo)) or "SNAP3")
    out = mod.seed_global_store.fn(paths=_PATHS, optical_min_obs=15)
    assert seen["n"] == len(mod.zones("hemispheres")) - 3
    assert out["seeded_now"] == len(mod.zones("hemispheres")) - 3


def test_a_fully_seeded_store_still_validates_the_requested_identity(monkeypatch):
    """The every-zone-exists path returns before seed_zone_groups, which is the only place
    the write-once root identity is compared.

    So a rerun asking for a different model — or a different minimum-depth rule —
    reported a clean seed, left the old identity standing, and the campaign then followed
    the OLD rule while the operator believed they had configured a new one. Nothing raised
    and nothing logged a difference.

    The check now runs on exactly that path. A MATCHING request must still be a no-op, so
    both directions are pinned here.
    """
    _seeded(monkeypatch, {"geoemb:model": "tessera-v1.1", "optical_min_obs": 25}, cells_landed=0)
    seen: dict = {}

    def _check(root_attrs, *, layout, model_version, optical_min_obs):
        seen["optical_min_obs"] = optical_min_obs
        if optical_min_obs != root_attrs["optical_min_obs"]:
            raise ValueError("Refusing to reseed: the store root's published identity is write-once")

    monkeypatch.setattr(mod, "check_root_identity", _check)

    with pytest.raises(ValueError, match="write-once"):
        mod.seed_global_store.fn(paths=_PATHS, optical_min_obs=30)
    assert seen["optical_min_obs"] == 30, "the REQUESTED rule must reach the check, not the store's"


@pytest.mark.parametrize("land_mask", [None, "s3://bucket/v2/land-mask.txt"])
def test_the_seed_records_the_land_mask_it_is_given(monkeypatch, land_mask):
    """The cell list is read for its checksum and handed to the root; no address, nothing to record."""
    _capture_seed(monkeypatch)
    monkeypatch.setattr(mod, "read_registry", lambda uri: (["grid_0.05_0.05.tiff", "grid_0.15_0.05.tiff"], "ab" * 32))
    recorded: list = []
    monkeypatch.setattr(mod, "record_land_mask", lambda repo, mask: recorded.append(mask))
    mod.seed_global_store.fn(paths=_PATHS, model_version="v2-large", land_mask=land_mask)
    assert recorded == [{"registry": land_mask, "sha256": "ab" * 32, "cells": 2} if land_mask else None]


@pytest.fixture
def two_zone_store(tmp_path, monkeypatch):
    """Run the flow on a real local store whose layout has two zones; ``(seed, repo)``."""
    layout = {name: mod.zones("utm_zones")[name] for name in ("utm01", "utm02")}
    monkeypatch.setattr(mod, "get_run_logger", lambda: logging.getLogger("test-seed"))
    monkeypatch.setattr(mod, "zones", lambda _layout: layout)
    store = str(tmp_path / "toy.icechunk")
    paths = BucketPaths(inputs="s3://in", outputs="s3://out", global_store_uri=store)

    def seed(years, **asked):
        asked = {"model_version": "v2-large", "optical_min_obs": 1, **asked}
        return mod.seed_global_store.fn(paths=paths, years=years, **asked)

    seed((2024, 2025))
    return seed, mod.open_global_repo(store)


def test_data_from_an_unnamed_model_gains_no_year(two_zone_store):
    """The seed refuses to name a model for data already there, and must do so before adding a year."""
    seed, repo = two_zone_store
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    del root.attrs["geoemb:model"]
    root["utm01"].attrs["years_complete"] = [2025]
    before = session.commit("data from a store older than the model stamp")
    with pytest.raises(ValueError, match="Refusing to stamp"):
        seed((2024, 2025, 2026))
    assert repo.lookup_branch("main") == before


def test_a_seed_with_later_years_adds_them(two_zone_store):
    seed, repo = two_zone_store
    assert seed((2024, 2025, 2026))["years_added"] == [2026]
    tip = repo.lookup_branch("main")
    assert seed((2024, 2025, 2026))["years_added"] == []
    assert repo.lookup_branch("main") == tip


@pytest.mark.parametrize(
    ("broken", "asked", "match"),
    [
        (None, {"model_version": "v1.1"}, "Refusing to seed"),
        (None, {"optical_min_obs": 15}, "write-once"),
        ("utm01/0/month", {}, "missing.*month"),
        ("utm02", {}, "finish seeding"),
    ],
    ids=["wrong-model", "wrong-depth-rule", "missing-coordinate", "partly-seeded"],
)
def test_a_refused_store_gains_no_year(two_zone_store, broken, asked, match):
    seed, repo = two_zone_store
    if broken:
        session = repo.writable_session("main")
        del zarr.open_group(session.store, mode="r+")[broken]
        session.commit(f"drop {broken}")
    before = repo.lookup_branch("main")
    with pytest.raises(ValueError, match=match):
        seed((2024, 2025, 2026), **asked)
    assert repo.lookup_branch("main") == before

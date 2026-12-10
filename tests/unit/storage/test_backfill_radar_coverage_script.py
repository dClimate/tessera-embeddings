"""The radar-coverage backfill, over a small local store holding one column's two halves.

``utm01n`` wrote 2023 with ``radar_coverage`` and 2024 without it, as a resumed fill does; ``utm01s``
marked 2023 empty and has not landed 2024. So 2024 is complete only through ``utm01n``'s own half
mark, and is the one year the backfill may write. Shard (0, 0) embedded its top half, in three
radar bands: none, one orbit (thin), both orbits. Shard (1, 1) embedded everything with no radar.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from tessera_embeddings.config.store_layout import DIMS_3D, DIMS_4D, ArrayLayout, StoreLayout
from tessera_embeddings.storage import campaign, global_store
from tessera_embeddings.storage.shard_writer import commit_year_attrs, radar_backfill_refusal, write_year_shards
from tessera_embeddings.storage.zone_grid import ZoneSpec

_SCRIPT = Path(__file__).parents[3] / "scripts" / "maintenance" / "backfill_radar_coverage.py"
_PX = 64
_OBS = ArrayLayout(DIMS_3D, (1, 32, 32), "uint16", 0, "zstd", shards=(1, _PX, _PX))
_LAYOUT = StoreLayout(
    name="small",
    arrays={
        "embeddings": ArrayLayout(DIMS_4D, (1, 32, 32, 8), "int8", 0, "zstd", shards=(1, _PX, _PX, 8)),
        "scales": ArrayLayout(DIMS_3D, (1, 32, 32), "float32", float("nan"), "zstd", shards=(1, _PX, _PX)),
        **dict.fromkeys(("s1_asc_obs_count", "s1_desc_obs_count", "s2_obs_count"), _OBS),
    },
    bands=8,
)
_COLUMN = ZoneSpec("32601", None, 1, (0.0, 1_280.0), (-640.0, 640.0))


@pytest.fixture(scope="module")
def script() -> Any:
    spec = importlib.util.spec_from_file_location("backfill_radar_coverage", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Source:
    def live_shards(self):
        return [(0, 0), (1, 1)]

    def pixels(self, shard):
        return None

    def load(self, shard):
        scales, asc, desc = np.full((1, _PX, _PX), np.nan, "float32"), *np.zeros((2, 1, _PX, _PX), "uint16")
        if shard == (0, 0):
            scales[:, : _PX // 2] = 1.0
            asc[..., 16:], desc[..., 48:] = 8, 8
        else:
            scales[:] = 1.0
        return {"scales": scales, "s1_asc_obs_count": asc, "s1_desc_obs_count": desc, "s2_obs_count": asc * 0 + 3}


@pytest.fixture
def store(seeded_store) -> tuple[str, Any]:
    path = seeded_store((_COLUMN,), years=(2023, 2024), layout=_LAYOUT)
    repo = global_store.open_global_repo(path)
    write = {"source": _Source(), "n_workers": 1, "shard_px": _PX}
    write_year_shards(repo, "utm01n", 0, run_id="n23", radar_coverage={"embedded_px": 1}, **write)
    write_year_shards(repo, "utm01n", 1, run_id="n24", **write)
    campaign.mark_zone_year_empty(repo, "utm01s", 2023, run_id="s23")
    return path, repo


def _attrs(repo: Any) -> dict:
    return dict(zarr.open_group(repo.readonly_session("main").store, mode="r")["utm01"].attrs)


def test_find_lists_only_the_complete_non_empty_year_without_the_field(script, store, capsys) -> None:
    assert script.main(["--store", store[0], "--find"]) == 0
    assert capsys.readouterr().out.split() == ["utm01n/2024"]


def test_the_summary_is_recomputed_from_the_store_and_a_dry_run_writes_nothing(script, store) -> None:
    path, repo = store
    tip = repo.lookup_branch("main")
    found = script.summary(repo.readonly_session(branch="main"), "utm01n", 2024)
    expected = {"embedded_px": 6144, "s1_free_px": 4608, "s1_thin_px": 1024, "tiles_fully_s1_free": 1}
    assert {k: found[k] for k in expected} == expected
    assert (found["tiles_reporting"], found["s2_thin_px"]) == (2, 0)
    assert script.main(["--store", path, "utm01n/2024"]) == 0
    assert repo.lookup_branch("main") == tip


def test_apply_adds_the_field_and_changes_nothing_else(script, store) -> None:
    path, repo = store
    before = _attrs(repo)
    assert script.main(["--store", path, "utm01n/2024", "--apply"]) == 0
    after = _attrs(repo)
    record = after["runs"]["2024"]["n"].pop("radar_coverage")
    assert record["embedded_px"] == 6144
    assert after == before


def test_a_cell_the_writer_refuses_is_skipped_and_the_run_succeeds(script, store, monkeypatch, capsys) -> None:
    def refuse(*_a, **_k):
        raise ValueError("utm01n 2024 already has radar_coverage; refusing to backfill radar_coverage")

    monkeypatch.setattr(script, "commit_year_attrs", refuse)
    assert script.main(["--store", store[0], "utm01n/2024", "--apply"]) == 0
    assert "already has radar_coverage; refusing to backfill radar_coverage, skipped" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("zone", "year", "reason"),
    [("utm01s", 2023, "is marked empty"), ("utm01n", 2023, "already has"), ("utm01s", 2024, "is not complete")],
)
def test_the_writer_refuses_a_year_it_must_not_backfill(store, zone, year, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        commit_year_attrs(store[1], zone, year, backfill_radar_coverage={"embedded_px": 1})


@pytest.mark.parametrize(("updated_half", "refused"), [("n", True), ("s", False)])
def test_only_an_update_of_the_same_half_refuses_the_backfill(store, updated_half, refused) -> None:
    session = store[1].writable_session("main")
    zarr.open_group(session.store)["utm01"].attrs["updates"] = {"2024": [{"name": "u", "half": updated_half}]}
    session.commit("an update")
    group = zarr.open_group(store[1].readonly_session("main").store, mode="r")["utm01"]
    assert (radar_backfill_refusal(group, 2024, "n") == "has a targeted update") is refused

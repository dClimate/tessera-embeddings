"""sweep-pending-provenance flow: which staged zone-years it hands the sweep, and with what."""

from __future__ import annotations

import logging

import pytest

import tessera_embeddings.orchestration.prefect.flows.sweep_pending_provenance as mod
from tessera_embeddings.config.paths import BucketPaths


@pytest.fixture
def swept(tmp_path, monkeypatch) -> dict:
    """Staging for a campaign and one update on disk, and what the flow passed to the sweep."""
    paths = BucketPaths(inputs=str(tmp_path / "in"), outputs=str(tmp_path / "out"))
    update_root = paths.update_staging("u1", paths.global_store("tessera"))
    for base in ("utm48n/2020", "utm48n/2021", "utm48s/2020", "01N/2020"):
        (tmp_path / "out" / "staging" / base / "run").mkdir(parents=True)
    (tmp_path / update_root.removeprefix(str(tmp_path)).lstrip("/") / "utm48n" / "2020").mkdir(parents=True)
    seen: dict = {"paths": paths, "update_root": update_root}
    monkeypatch.setattr(mod, "get_run_logger", lambda: logging.getLogger("test-sweep"))
    monkeypatch.setattr(mod, "settle_provenance", lambda bases, **k: seen.update(bases=bases, **k) or {"m": "settled"})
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


def test_the_sweep_takes_the_alerts_age_and_the_fills_credentials_by_default(swept):
    mod.sweep_pending_provenance.fn(paths=swept["paths"], zones=["utm48n"], copy_workers=24, s3_region="us-west-2")
    assert (swept["min_age_hours"], swept["copy_workers"], swept["s3_region"]) == (12.0, 24, "us-west-2")
    assert (swept["cleanup_staging"], swept["cleanup_mosaics"]) == (True, True)
    assert swept["get_credentials"].__name__ == "iam_icechunk_credentials"


def test_an_updates_staging_is_swept_under_its_own_root(swept):
    mod.sweep_pending_provenance.fn(paths=swept["paths"], update="u1", min_age_hours=0)
    assert _cells(swept, swept["update_root"]) == {"utm48n/2020"} and swept["min_age_hours"] == 0

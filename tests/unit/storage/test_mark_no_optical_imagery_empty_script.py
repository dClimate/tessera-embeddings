"""The no-optical-imagery backfill, driven through its own ``main`` over a tiny local store.

The catalogue is scripted: ``utm01s`` has no imagery, every other zone has some. What is tested is
that a dry run writes nothing, ``--apply`` marks and tags with the reason, and a cell already
complete, or holding staged tiles or published shards, is refused.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import zarr

from tessera_embeddings.ingest.source_coverage import OpticalPreflight, SourceFinding
from tessera_embeddings.ingest.stac import s2_source_for_window
from tessera_embeddings.storage import campaign, global_store
from tessera_embeddings.storage.shard_writer import write_year_shards
from tessera_embeddings.storage.zone_grid import ZoneSpec
from tests.unit.storage.test_campaign import _SHARD, SMALL, _OneInnerChunkSource

_SCRIPT = Path(__file__).parents[3] / "scripts" / "maintenance" / "mark_no_optical_imagery_empty.py"
_COLUMN = ZoneSpec("32601", None, 1, (0.0, 5_120.0), (-10_240.0, 10_240.0))
_SOURCE = ("earth-search", "sentinel-2-c1-l2a")  # the default table's source for 2023


@pytest.fixture(scope="module")
def script() -> Any:
    """The script as an importable module, loaded from its path like an operator invokes it."""
    spec = importlib.util.spec_from_file_location("mark_no_optical_imagery_empty", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run(script, seeded_store, tmp_path, monkeypatch):
    """``run(*args)`` -> (exit code, repo) of the script over a seeded one-column store.

    The scripted verdict names the source the preflight would ask, resolved from what the script
    passes it exactly as the real preflight resolves it.
    """
    store = seeded_store((_COLUMN,), years=(2023, 2024), layout=SMALL)
    monkeypatch.setattr(script, "icechunk_credentials_for", lambda uri: None)
    absent = {"utm01s"}
    monkeypatch.setattr(
        script,
        "preflight_optical_source",
        lambda zone, window, **k: OpticalPreflight(
            zone,
            SourceFinding.CONFIRMED_ABSENT if zone in absent else SourceFinding.PRESENT,
            "scripted",
            2,
            s2_source_for_window(*window.to_date_range(), s2_sources=k["s2_sources"], recorded=k["recorded"]),
        ),
    )

    def run(*args: str) -> tuple[int, Any]:
        roots = ["--staging-root", str(tmp_path / "staging"), "--mosaic-root", str(tmp_path / "inputs")]
        code = script.main(["--store", store, *roots, *args])
        return code, global_store.open_global_repo(store)

    run.absent = absent
    run.repo = global_store.open_global_repo(store)
    return run


def _done(repo) -> bool:
    return campaign.campaign_status(repo, years=(2023,)).has("utm01s", 2023)


def test_find_dry_run_reports_the_decisive_cell_and_writes_nothing(run, capsys):
    code, repo = run("--find", "--years", "2023")
    out = capsys.readouterr().out
    assert code == 0 and "utm01s/2023: no optical imagery" in out and "utm01n" not in out
    assert not _done(repo)


def test_apply_marks_tags_and_records_why_then_refuses_a_rerun(run, capsys):
    code, repo = run("--cells", "utm01s/2023", "--apply")
    assert code == 0 and _done(repo)
    assert "zone-utm01s-2023" in repo.list_tags()
    runs = zarr.open_group(repo.readonly_session("main").store, mode="r")["utm01"].attrs["runs"]
    assert runs["2023"]["s"]["empty_reason"] == {
        "reason": "no_optical_imagery",
        "provider": _SOURCE[0],
        "collection": _SOURCE[1],
    }
    assert run("--cells", "utm01s/2023", "--apply")[0] == 1
    assert "NOT MARKED, already complete" in capsys.readouterr().out


def test_a_cell_with_staged_tiles_or_imagery_is_not_marked(run, tmp_path, capsys):
    (tmp_path / "staging" / "utm01s" / "2023").mkdir(parents=True)
    code, repo = run("--cells", "utm01s/2023", "utm01n/2023", "--apply")
    out = capsys.readouterr().out
    assert code == 1 and not _done(repo)
    assert "utm01s/2023: NOT MARKED, has staged tiles" in out
    assert "utm01n/2023: NOT MARKED, preflight present" in out


def test_a_cell_with_an_ingested_mosaic_is_not_marked(run, tmp_path, capsys):
    (tmp_path / "inputs" / "mosaics" / "utm01s" / "2023" / "reflectance.zarr").mkdir(parents=True)
    code, repo = run("--cells", "utm01s/2023", "--apply")
    assert code == 1 and not _done(repo)
    assert "utm01s/2023: NOT MARKED, has an ingested mosaic" in capsys.readouterr().out


def test_published_shards_refuse_only_their_own_half(run, capsys):
    """Shards landed without the completion mark (a fill that died between its two commits) refuse
    their half; the other half of the column is still marked. The tiny column's rows all sit on the
    north side of the real grid's split, so that is the half the shard belongs to.
    """
    run.absent.add("utm01n")
    write_year_shards(run.repo, "utm01n", 0, _OneInnerChunkSource(), shard_px=_SHARD, commit_attrs=lambda *a: "")
    code, repo = run("--cells", "utm01n/2023", "utm01s/2023", "--apply")
    assert code == 1 and _done(repo)
    assert "utm01n/2023: NOT MARKED, has published shards" in capsys.readouterr().out


def test_the_campaigns_source_override_is_the_catalogue_asked(run, capsys):
    """A year the campaign reads from another catalogue is judged, and recorded, against that one."""
    run("--cells", "utm01s/2023", "--s2-sources", '{"2023": ["planetary-computer", "sentinel-2-l2a"]}')
    assert "'provider': 'planetary-computer', 'collection': 'sentinel-2-l2a'" in capsys.readouterr().out

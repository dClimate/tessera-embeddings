"""The READMEs published beside a store: written where missing, never over one already there."""

from __future__ import annotations

import logging
from pathlib import Path

import fsspec
import pytest

from tessera_embeddings.storage import readmes
from tessera_embeddings.storage.readmes import page, publish_readmes, readme_uris

_LOG = logging.getLogger(__name__)


def test_each_readme_lands_beside_what_it_describes_and_none_inside_the_store() -> None:
    assert readme_uris("s3://bucket/v2/dclimate.registry/") == {
        "store-v2.md": "s3://bucket/v2/README.md",
        "registry.md": "s3://bucket/v2/dclimate.registry/README.md",
        "provenance.md": "s3://bucket/v2/dclimate.registry/provenance/README.md",
    }


def test_missing_readmes_are_written_once_and_a_hand_edit_survives(tmp_path: Path) -> None:
    fs, root = fsspec.filesystem("file"), str(tmp_path / "dclimate.registry")
    uris = readme_uris(root)
    Path(uris["registry.md"]).parent.mkdir(parents=True)
    Path(uris["registry.md"]).write_text("refreshed by hand")

    assert sorted(publish_readmes(lambda: fs, root, _LOG)) == sorted([uris["store-v2.md"], uris["provenance.md"]])
    assert all(Path(uris[name]).read_bytes() == page(name) for name in ("store-v2.md", "provenance.md"))
    assert Path(uris["registry.md"]).read_text() == "refreshed by hand"
    assert publish_readmes(lambda: fs, root, _LOG) == []


def test_a_refused_readme_does_not_stop_the_others(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fs, root = fsspec.filesystem("file"), str(tmp_path / "dclimate.registry")
    uris = readme_uris(root)
    real = readmes._put_if

    def refuse_the_store(fs, path, *args):
        if path == uris["store-v2.md"]:
            raise PermissionError("AccessDenied")
        return real(fs, path, *args)

    monkeypatch.setattr(readmes, "_put_if", refuse_the_store)
    assert sorted(publish_readmes(lambda: fs, root, _LOG)) == sorted([uris["registry.md"], uris["provenance.md"]])


def test_credentials_that_cannot_be_refreshed_do_not_fail_the_record(tmp_path: Path) -> None:
    def expired():
        raise PermissionError("ExpiredToken")

    assert publish_readmes(expired, str(tmp_path / "dclimate.registry"), _LOG) == []

"""The READMEs published beside a store: written where missing, never over one already there."""

from __future__ import annotations

from pathlib import Path

import fsspec

from tessera_embeddings.storage.readmes import page, publish_readmes, readme_uris


def test_each_readme_lands_beside_what_it_describes() -> None:
    assert readme_uris("s3://bucket/v2/dclimate.registry/") == {
        "store-v2.md": "s3://bucket/v2/dclimate.icechunk/README.md",
        "registry.md": "s3://bucket/v2/dclimate.registry/README.md",
        "provenance.md": "s3://bucket/v2/dclimate.registry/provenance/README.md",
    }


def test_missing_readmes_are_written_once_and_a_hand_edit_survives(tmp_path: Path) -> None:
    fs, root = fsspec.filesystem("file"), str(tmp_path / "dclimate.registry")
    registry_readme = Path(readme_uris(root)["registry.md"])
    registry_readme.parent.mkdir(parents=True)
    registry_readme.write_text("refreshed by hand")
    store = Path(readme_uris(root)["store-v2.md"]).parent
    assert publish_readmes(fs, root) == [readme_uris(root)["provenance.md"]]  # no store yet, so no store README
    store.mkdir()
    (store / "repo").write_bytes(b"")

    written = publish_readmes(fs, root)

    assert written == [readme_uris(root)["store-v2.md"]]
    assert all(Path(readme_uris(root)[name]).read_bytes() == page(name) for name in ("store-v2.md", "provenance.md"))
    assert registry_readme.read_text() == "refreshed by hand"
    assert publish_readmes(fs, root) == []

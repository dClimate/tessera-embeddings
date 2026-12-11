"""The root-metadata restamp, over a local store shaped like the published v1.1 root before its repair."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import icechunk
import zarr

from tessera_embeddings.config.inference import encoder_url
from tessera_embeddings.config.store_layout import GLOBAL
from tessera_embeddings.storage.conventions import DEFAULT_SOURCE_DATA, assert_encoder_matches, build_geoemb_root_attrs
from tessera_embeddings.storage.global_store import _root_attrs, check_root_identity

_SCRIPT = Path(__file__).parents[3] / "scripts" / "maintenance" / "restamp_root_metadata.py"
_OLD = {
    "geoemb:model": "https://geotessera.org/model/1.1",
    "geoemb:source_data": ["s3://sentinel-cogs"],
    "geoemb:spatial_layout": "utm_zones",
}


def _root(path: Path) -> dict:
    repo = icechunk.Repository.open(icechunk.local_filesystem_storage(str(path)))
    return dict(zarr.open_group(repo.readonly_session("main").store, mode="r").attrs)


def test_restamp_repairs_the_root_and_rolls_back(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("restamp_root_metadata", _SCRIPT)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path)))
    session = repo.writable_session("main")
    root = zarr.group(session.store)
    root.attrs.update({**build_geoemb_root_attrs(embedding_dim=128, model_version="v1.1"), **_OLD})
    root.create_group("01N")
    session.commit("seed")
    before = _root(tmp_path)
    assert_encoder_matches(before["geoemb:model"], model_version="v1.1", where="old root")  # the alias holds

    script.main(["--store", str(tmp_path)])
    assert _root(tmp_path) == before, "a dry run writes nothing"

    script.main(["--store", str(tmp_path), "--apply"])
    after = _root(tmp_path)
    assert after["geoemb:model"] == encoder_url("v1.1") != before["geoemb:model"]
    assert after["geoemb:source_data"] == list(DEFAULT_SOURCE_DATA)
    assert "geoemb:spatial_layout" not in after, "a hemisphere store does not claim utm_zones"
    assert {k: v for k, v in after.items() if k not in script.KEYS} == {
        k: v for k, v in before.items() if k not in script.KEYS
    }

    script.main(["--store", str(tmp_path), "--rollback", "--apply"])
    assert _root(tmp_path) == before


def test_a_root_with_the_former_url_reseeds_as_the_same_model() -> None:
    root = {**_root_attrs(GLOBAL, model_version="v1.1", optical_min_obs=None), "geoemb:model": _OLD["geoemb:model"]}
    check_root_identity(root, layout=GLOBAL, model_version="v1.1")

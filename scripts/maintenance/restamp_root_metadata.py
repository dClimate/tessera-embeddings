"""Bring a global store root's descriptive metadata up to what the code writes today, in one commit.

Touches four root attributes, none of which decides what data a fill writes:

- ``geoemb:model``: the URL the store's own model now publishes. The old URL is read as the same
  model (``former_encoder_urls``), so the fill gates see no change of model.
- ``geoemb:source_data``: the current list of source collections.
- ``zarr_conventions``: the geoemb registration as the code writes it.
- ``geoemb:spatial_layout``: kept only on a ``utm_zones`` store; a hemisphere store's is removed,
  because the hemisphere groups are not the 60 zones the value names (ADR 037).

Dry run unless ``--apply``. Applying tags the snapshot before the change as ``TAG`` once, so
``--rollback --apply`` writes the tagged values back. The published store is written through the
role ``PUBLISHED_STORE_WRITER_ROLE_ARN`` names, so run it on a production box that can assume it.
See ``context_docs/storage/conforming-to-the-zarr-conventions.md`` §6. Run from the REPOSITORY ROOT::

    uv run python scripts/maintenance/restamp_root_metadata.py --store s3://tessera-embeddings/v1.1/dclimate.icechunk
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from typing import Any

import zarr

from tessera_embeddings.config.inference import model_version_for_encoder
from tessera_embeddings.storage.conventions import build_geoemb_root_attrs
from tessera_embeddings.storage.global_store import open_global_repo
from tessera_embeddings.storage.shard_writer import commit_with_rebase
from tessera_embeddings.storage.zone_grid import zone_layout_of

TAG = "before-root-metadata-restamp"
KEYS = ("geoemb:model", "geoemb:source_data", "zarr_conventions", "geoemb:spatial_layout")


def wanted(attrs: Mapping[str, Any], group_names: Iterable[str]) -> dict[str, Any]:
    """The value each of :data:`KEYS` should hold, ``None`` meaning absent."""
    model = model_version_for_encoder(attrs.get("geoemb:model"))
    fresh = build_geoemb_root_attrs(embedding_dim=attrs["geoemb:dimensions"], model_version=model)
    return {
        **{k: fresh[k] for k in KEYS[:3]},
        "geoemb:spatial_layout": "utm_zones" if zone_layout_of(group_names) == "utm_zones" else None,
    }


def main(argv: list[str] | None = None) -> None:
    """Print the changes; with ``--apply``, tag the snapshot before them and commit them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--store", required=True, help="the global store's URI")
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--rollback", action="store_true", help=f"restore the values tagged {TAG}")
    parser.add_argument("--apply", action="store_true", help="write; without it this is a dry run")
    args = parser.parse_args(argv)

    from tessera_embeddings.providers.aws.credentials import icechunk_credentials_for  # TID253: not at module level

    repo = open_global_repo(args.store, get_credentials=icechunk_credentials_for(args.store), region=args.region)
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="a")
    if args.rollback:
        before = zarr.open_group(repo.readonly_session(tag=TAG).store, mode="r").attrs
        want = {k: before.get(k) for k in KEYS}
    else:
        want = wanted(root.attrs, root.group_keys())
    changes = {k: v for k, v in want.items() if root.attrs.get(k) != v}
    for k, v in changes.items():
        print(f"{k}:\n  was {root.attrs.get(k)!r}\n  now {v!r}")
    if not changes or not args.apply:
        print("nothing to change" if not changes else "dry run: pass --apply to commit")
        return
    if not args.rollback and TAG not in repo.list_tags():
        repo.create_tag(TAG, snapshot_id=session.snapshot_id)
    for k, v in changes.items():
        if v is None:
            del root.attrs[k]
        else:
            root.attrs[k] = v
    print(
        f"committed {commit_with_rebase(session, ('rollback of ' if args.rollback else '') + 'restamp root metadata')}"
    )


if __name__ == "__main__":
    main()

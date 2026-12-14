r"""Write the STAC Collection that describes a global store, to sit beside it.

Reads the store anonymously and read-only: its root ``geoemb:`` attributes, and the union of its
zone groups' ``years_complete``. Validates the result against the STAC Collection schema and every
extension it names, which fetches those schemas over the network, then writes a local file.
Uploading it beside the store is a separate step. Rerun when a year first completes or the store's
``geoemb:source_data`` changes; nothing else in the collection moves. Run from the REPOSITORY ROOT::

    uv run python scripts/build/build_stac_collection.py \
        --uri s3://tessera-embeddings/v1.1/dclimate.icechunk --id tessera-v1.1 \
        --title "TESSERA v1.1 global embeddings" --out collection.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pystac.validation
import zarr

from tessera_embeddings.storage.conventions import build_stac_collection
from tessera_embeddings.storage.global_store import open_global_repo


def main(argv: list[str] | None = None) -> None:
    """Build, validate and write the collection."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--uri", required=True, help="the store's s3:// address, which the collection links to")
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--id", required=True, help="the collection id, e.g. tessera-v1.1")
    parser.add_argument("--title", required=True)
    parser.add_argument("--out", type=Path, default=Path("collection.json"))
    args = parser.parse_args(argv)

    repo = open_global_repo(args.uri, region=args.region, anonymous=True)
    root = zarr.open_group(repo.readonly_session(branch="main").store, mode="r")
    years = sorted({int(y) for _, group in root.groups() for y in group.attrs.get("years_complete", [])})
    collection = build_stac_collection(
        dict(root.attrs), years=years, href=args.uri, region=args.region, collection_id=args.id, title=args.title
    )
    pystac.validation.validate_dict(collection)
    args.out.write_text(json.dumps(collection, indent=2) + "\n")
    print(
        f"wrote {args.out}: years {years or 'none yet'}, valid against {len(collection['stac_extensions'])} extensions"
    )


if __name__ == "__main__":
    main()

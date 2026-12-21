"""The READMEs published beside a store that carries a provenance record.

Three pages of ``docs/`` become ``README.md`` files where a reader browsing the bucket lands: the
store's (``store-v2.md``) at the root of ``<name>.icechunk``, the registry's (``registry.md``) at
the root of ``<name>.registry``, and the provenance record's (``provenance.md``) in its
``provenance/`` folder. The wheel carries the pages (``pyproject.toml``, ``force-include``); an
editable install reads them from the checkout.

Each is written only where none exists, so a page refreshed or replaced by hand is never
overwritten, and a deleted one comes back with the next run that publishes provenance.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from fsspec import AbstractFileSystem

from tessera_embeddings.storage.registry_master import _put_if

#: Served as text, so a browser shows the page rather than downloading it.
_CONTENT_TYPE = "text/plain; charset=utf-8"


def page(name: str) -> bytes:
    """The ``docs/`` page ``name``, from the wheel or, in an editable install, the checkout."""
    packaged = files("tessera_embeddings").joinpath("_docs", name)
    if packaged.is_file():
        return packaged.read_bytes()
    return (Path(__file__).resolve().parents[3] / "docs" / name).read_bytes()


def readme_uris(registry_root: str) -> dict[str, str]:
    """Each ``docs/`` page's README address beside the registry at ``registry_root`` (``<name>.registry``).

    The store is taken to be ``<name>.icechunk`` beside it, as every store the campaign fills is; for
    any other name the store's README is never written.
    """
    root = registry_root.rstrip("/")
    store = root.removesuffix(".registry") + ".icechunk"
    return {
        "store-v2.md": f"{store}/README.md",
        "registry.md": f"{root}/README.md",
        "provenance.md": f"{root}/provenance/README.md",
    }


def publish_readmes(fs: AbstractFileSystem, registry_root: str) -> list[str]:
    """Write each README that does not yet exist; the addresses written.

    A conditional create (:func:`~.registry_master._put_if` with no version): of two runs racing to
    write the same page, the second finds the first's and writes nothing. The store's README is
    written only once the store's repository exists.
    """
    uris = readme_uris(registry_root)
    store = uris["store-v2.md"].removesuffix("/README.md")
    if not fs.exists(f"{store}/repo"):
        # Icechunk creates a repository only in an empty prefix, so the store's README waits for the store.
        del uris["store-v2.md"]
    return [uri for name, uri in uris.items() if _put_if(fs, uri, page(name), None, _CONTENT_TYPE)]

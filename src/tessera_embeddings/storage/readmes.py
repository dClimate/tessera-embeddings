"""The READMEs published beside a store that carries a provenance record.

Three pages of ``docs/`` become ``README.md`` files where a reader browsing the bucket lands: the
store's (``store-v2.md``) in the folder holding ``<name>.icechunk`` and ``<name>.registry``, never
inside the store, whose prefix Icechunk owns (``config/paths.py``); the registry's (``registry.md``)
at the root of ``<name>.registry``; and the provenance record's (``provenance.md``) in its
``provenance/`` folder. The store's page describes the published v2 store; in a folder holding
several stores, as a test bucket may, the first to publish provenance writes it. The wheel carries
the pages (``pyproject.toml``, ``force-include``); an editable install reads them from the checkout.

Each is written only where none exists, so a page refreshed or replaced by hand is never
overwritten, and a deleted one comes back with the next run that publishes provenance.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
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
    """Each ``docs/`` page's README address for the registry at ``registry_root``."""
    root = registry_root.rstrip("/")
    return {
        "store-v2.md": f"{root.rpartition('/')[0] or '.'}/README.md",
        "registry.md": f"{root}/README.md",
        "provenance.md": f"{root}/provenance/README.md",
    }


def publish_readmes(
    open_fs: Callable[[], AbstractFileSystem],
    registry_root: str,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
) -> list[str]:
    """Write each README that does not yet exist; the addresses written.

    Each on its own, so a write refused for one, such as the store's folder lying outside a writer's
    grant, is logged and the others still land; a README already there, by hand or by an earlier run,
    is not asked for again. ``open_fs`` is called here, so credentials that cannot be refreshed are
    logged too, rather than failing the finished record. The write is a conditional create
    (:func:`~.registry_master._put_if` with no version): of two runs racing to write the same page,
    the second writes nothing.
    """
    written = []
    for name, uri in readme_uris(registry_root).items():
        try:
            fs = open_fs()
            if not fs.exists(uri) and _put_if(fs, uri, page(name), None, _CONTENT_TYPE):
                written.append(uri)
        except Exception:  # a missing README must not fail the record it describes
            log.warning("Could not publish %s; upload docs/%s there by hand", uri, name, exc_info=True)
    return written

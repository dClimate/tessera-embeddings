"""Everything an Icechunk store holds, for a test that two writers leave the same one."""

from __future__ import annotations

import asyncio
import json

from zarr.core.buffer import default_buffer_prototype

from tessera_embeddings.storage.zarr_store import open_repo


def contents(store_path: str) -> tuple[dict[str, bytes], dict]:
    """Every key's raw bytes, and the root metadata with its write timestamps dropped."""
    store = open_repo(store_path).readonly_session(branch="main").store

    async def read() -> dict[str, bytes]:
        proto = default_buffer_prototype()
        return {k: (await store.get(k, prototype=proto)).to_bytes() async for k in store.list()}

    raw = asyncio.run(read())
    root = json.loads(raw.pop("zarr.json"))
    for stamp in ("created_at", "last_appended"):
        root["attributes"].pop(stamp)
    return raw, root

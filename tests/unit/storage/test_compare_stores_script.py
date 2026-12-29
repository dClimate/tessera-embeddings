"""``ingest_block_bench.py --compare`` reports what differs besides pixels."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import zarr

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "diagnostic" / "ingest_block_bench.py"
_spec = importlib.util.spec_from_file_location("ingest_block_bench", _SCRIPT)
assert _spec is not None and _spec.loader is not None
bench = importlib.util.module_from_spec(_spec)
sys.modules["ingest_block_bench"] = bench  # its dataclasses look their module up
_spec.loader.exec_module(bench)


def _store(identity: str, granules: str) -> zarr.Group:
    root = zarr.open_group(zarr.storage.MemoryStore(), mode="w")
    root.attrs["_manifest"] = {"ingest_code": identity, "crs": "EPSG:32635"}
    root.create_array("red", shape=(1, 4, 4), chunks=(1, 4, 4), dtype="u2")
    root.create_array("granules", shape=(1,), chunks=(1,), dtype=np.dtypes.StringDType())[0] = granules
    return root


def test_each_metadata_difference_is_named_and_a_match_is_empty() -> None:
    a = _store("old", '["g1"]')
    assert bench._metadata_differences(a, _store("old", '["g1"]')) == {}
    long = "g" * 500
    a = _store("old", long + "1")
    found = bench._metadata_differences(a, _store("new", long + "2"))
    assert set(found) == {"attrs/_manifest/ingest_code", "granules/values"}
    assert found["attrs/_manifest/ingest_code"] == ['"old"', '"new"']
    assert [side[-3] for side in found["granules/values"]] == ["1", "2"], "the preview shows where they differ"

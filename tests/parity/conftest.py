"""Parity-test shared fixtures.

Fixtures here are session-scoped where possible (prefect_test_harness is
expensive to set up). Each parity test
gets isolation via per-function ``tmp_path``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import zarr
from prefect.testing.utilities import prefect_test_harness

from tessera_embeddings.ingest.block_pool import BlockPool
from tests.unit.source_rasters import EAST, NORTH

REPO_ROOT = Path(__file__).resolve().parents[2]
CASSETTE_DIR = REPO_ROOT / "tests" / "fixtures" / "stac_cassettes"


@pytest.fixture(scope="session", autouse=True)
def _isolated_prefect_runtime() -> Iterator[None]:
    """Run every parity-test flow against an in-memory Prefect server.

    Without this, Prefect uses the contributor's shell-configured
    ``PREFECT_API_URL`` (Cloud, staging, prod, …) — leaking external
    infrastructure into a test that's supposed to be hermetic.

    ``prefect_test_harness`` overrides settings with a temp SQLite
    database for the lifetime of the context manager. ``autouse=True``
    + session scope means every parity test inherits it without
    extra fixture wiring.
    """
    with prefect_test_harness():
        yield


@pytest.fixture(scope="session")
def fixture_quickstart_roi() -> Path:
    """Denver, CO GeoJSON used by the parity-test cassettes."""
    path = REPO_ROOT / "examples" / "quickstart" / "roi.geojson"
    assert path.exists(), f"Missing quickstart fixture at {path}"
    return path


#: The raster ROI, on a 10 m grid the 20 m sources of ``tests/unit/source_rasters.py`` overlap in part.
PIXELS = 96


@pytest.fixture(scope="module")
def pool() -> Iterator[BlockPool]:
    with BlockPool(2) as running:
        yield running


@pytest.fixture
def roi_zarr(tmp_path: Path) -> Path:
    """An ROI mask with a corner of sea and the attrs ``read_roi_metadata`` requires."""
    path = tmp_path / "roi.zarr"
    array = zarr.open(str(path), mode="w", shape=(PIXELS, PIXELS), chunks=(PIXELS, PIXELS), dtype="bool")
    mask = np.ones((PIXELS, PIXELS), dtype=bool)
    mask[:20, :30] = False
    array[:] = mask
    array.attrs["crs"] = "EPSG:32633"
    array.attrs["transform"] = [10.0, 0.0, EAST, 0.0, -10.0, NORTH]
    array.attrs["bbox_wgs84"] = [15.0, 45.1, 15.02, 45.16]
    return path


# ── pytest-recording configuration ────────────────────────────────


@pytest.fixture(scope="module")
def vcr_cassette_dir() -> str:
    """Tell pytest-recording where to read/write cassettes.

    Default is alongside the test file; we centralise under
    ``tests/fixtures/stac_cassettes/`` so cassettes are reviewable as
    a unit and the safety guard
    (``tests/architecture/test_cassette_safety.py``) has one place to
    look.
    """
    return str(CASSETTE_DIR)


@pytest.fixture(scope="module")
def vcr_config() -> dict:
    """Filter known credential headers + query params from cassettes.

    Belt-and-braces with the safety guard: even if a leak slips
    through here, the architecture test catches it before merge.

    ``ignore_hosts`` excludes hosts from cassette capture entirely.
    Two reasons we do this:

    * **Prefect API** — :func:`prefect_test_harness` spins up an
      ephemeral Prefect server on ``127.0.0.1:<random>``. Without
      ``ignore_localhost`` + ``ignore_hosts``, every Prefect API
      call (admin/version checks, flow-run state writes, etc.) would
      get baked into the cassette. Then on replay the random port
      doesn't match and the cassette rejects the request.
    * **Contributors with PREFECT_API_URL set** — recordings made
      with a shell-configured Prefect URL would bake that URL into
      the cassette. ``ignore_hosts`` keeps it out regardless of
      whether the harness or the env var is in effect.

    The cassette captures only the STAC HTTP we care about
    (Earth Search, CMR-STAC, CMR Granule Search). Everything else
    flows through normally.

    **Do not add ``allow_playback_repeats``.** It looks like the fix when a
    cassette runs out of recordings, and it silently breaks pagination
    instead. VCR's default matchers cover method, scheme, host, port, path
    and query but NOT the request body, so every ``POST /v1/search`` in a
    cassette is indistinguishable from every other. Replaying them once
    each, in file order, is what makes page two follow page one; allow
    repeats and every page request gets the first recording back, whose
    ``next`` link points at page two forever. Measured: 16,227 replays and
    3.9 GB of resident memory before it was killed, on a query that should
    make four requests.

    If a query ever does split into concurrent date windows here, a second
    worker thread will open its own client and ask for the catalogue root
    again — one root fetch per thread, see ``_PerThreadClient``. The answer
    then is a cassette carrying a second recorded root, not looser replay.
    A body matcher is not an alternative either: the recordings were made at
    a page size of 10 and the code now asks for more, so matching on the
    body would need the cassette re-recorded.
    """
    return {
        "filter_headers": [
            "authorization",
            "cookie",
            "set-cookie",
            "x-amz-security-token",
        ],
        "filter_query_parameters": [
            "X-Amz-Signature",
            "X-Amz-Security-Token",
            "X-Amz-Credential",
        ],
        "decode_compressed_response": True,
        "ignore_localhost": True,  # never capture 127.0.0.1 (Prefect harness, Dask)
        "ignore_hosts": [
            # Catch Prefect deployments that shell-set PREFECT_API_URL to
            # an external host so cassettes stay portable across contributors.
            "cyclops-prefect-staging.up.railway.app",
            "cyclops-prefect.up.railway.app",
            "api.prefect.cloud",
        ],
    }

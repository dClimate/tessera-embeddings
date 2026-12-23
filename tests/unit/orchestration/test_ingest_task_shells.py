"""Which AWS identity the radar shell gives its worker processes."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tessera_embeddings.ingest.s1_roi import SarIngestResult
from tessera_embeddings.orchestration.prefect.tasks import ingest as shells
from tessera_embeddings.providers.aws import credentials


@pytest.fixture
def worker_env(monkeypatch) -> dict[str, str]:
    """What the shell's pool is started with. No ingest runs."""
    env: dict[str, str] = {}

    def _pool(_processes: int, env: dict[str, str], _seen: dict[str, str] = env) -> nullcontext:
        _seen.update(env)
        return nullcontext()

    result = SarIngestResult(**dict.fromkeys(SarIngestResult.__dataclass_fields__))
    monkeypatch.setattr(shells, "BlockPool", _pool)
    monkeypatch.setattr(shells, "ingest_s1_roi_sar", lambda **_: result)
    monkeypatch.setattr(shells, "get_run_logger", lambda: logging.getLogger(__name__))
    return env


def _run(*, use_s3_direct: bool) -> None:
    shells.process_roi_sar.fn(
        roi_zarr_path="s3://ours/roi.zarr", store_path="s3://ours/mosaics", start_date="2024-01-01",
        end_date="2024-01-31", orbit="ascending", use_s3_direct=use_s3_direct, processes=2,
    )  # fmt: skip


def test_the_signed_url_path_leaves_keys_in_the_environment_to_the_workers(worker_env, monkeypatch) -> None:
    def _no_role() -> None:
        raise RuntimeError("No AWS credentials found (checked all providers except env vars).")

    monkeypatch.setattr(credentials, "_resolve_iam_credentials", _no_role)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "OURS")
    _run(use_s3_direct=False)
    assert worker_env and "AWS_CONFIG_FILE" not in worker_env


@pytest.mark.parametrize(("use_s3_direct", "key"), [(True, "OPERA"), (True, None), (False, None)])
def test_otherwise_one_process_resolves_the_role_for_the_workers(worker_env, monkeypatch, use_s3_direct, key) -> None:
    frozen = SimpleNamespace(access_key="ROLE", secret_key="x", token="x")
    role = SimpleNamespace(get_frozen_credentials=lambda: frozen)
    monkeypatch.setattr(credentials, "_resolve_iam_credentials", lambda: role)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    if key:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", key)
    _run(use_s3_direct=use_s3_direct)
    assert "AWS_CONFIG_FILE" in worker_env

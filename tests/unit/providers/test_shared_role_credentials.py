"""One process resolves the role; every child reads its copy and none asks the endpoint."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tessera_embeddings.providers.aws import credentials


class _Role:
    """A role credential that can be rotated, as the endpoint rotates the real one."""

    _expiry_time = None

    def __init__(self) -> None:
        self.key = "KEY-1"

    def get_frozen_credentials(self) -> SimpleNamespace:
        return SimpleNamespace(access_key=self.key, secret_key="secret", token="token")


@pytest.fixture
def role(monkeypatch) -> _Role:
    role = _Role()
    monkeypatch.setattr(credentials, "_resolve_iam_credentials", lambda: role)
    return role


def _child_key(env: dict[str, str], source: str) -> str:
    """The access key a fresh process ends up with, with every endpoint out of reach."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
    done = subprocess.run(
        [sys.executable, "-c", source],
        env={**clean, "AWS_EC2_METADATA_DISABLED": "true", "AWS_SHARED_CREDENTIALS_FILE": "/nonexistent", **env},
        capture_output=True, text=True, check=True, timeout=60,
    )  # fmt: skip
    return done.stdout.strip()


BOTO = "import boto3; print(boto3.Session().get_credentials().get_frozen_credentials().access_key)"
STORE = (
    "from tessera_embeddings.providers.aws.credentials import iam_icechunk_credentials as c;print(c().access_key_id)"
)


def test_a_child_gets_the_role_without_the_endpoint(role) -> None:
    with credentials.shared_role_credentials() as env:
        assert _child_key(env, BOTO) == "KEY-1"
        # The store's own path strips the env provider, so it must find the file by another route.
        assert _child_key({**env, "AWS_ACCESS_KEY_ID": "OPERA", "AWS_SECRET_ACCESS_KEY": "x"}, STORE) == "KEY-1"


def test_a_child_gets_the_role_on_a_machine_with_profiles_of_its_own(role, tmp_path) -> None:
    (tmp_path / "credentials").write_text(
        "".join(f"[{p}]\naws_access_key_id = LAPTOP\naws_secret_access_key = x\n" for p in ("default", "dev"))
    )
    laptop = {
        "AWS_PROFILE": "dev",
        "AWS_CONFIG_FILE": str(tmp_path / "none"),  # not this machine's own
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "credentials"),
    }
    assert _child_key(laptop, BOTO) == "LAPTOP"
    with credentials.shared_role_credentials() as env:
        assert _child_key({**laptop, **env}, BOTO) == "KEY-1"
        assert _child_key({**laptop, **env}, STORE) == "KEY-1"


def test_a_rotated_role_reaches_the_file_and_a_failed_renewal_keeps_the_last_copy(role, monkeypatch) -> None:
    with credentials.shared_role_credentials(rewrite_s=0.05) as env:
        file = Path(env["AWS_CONFIG_FILE"]).with_name("credential.json")
        role.key = "KEY-2"
        deadline = time.monotonic() + 5
        while json.loads(file.read_text())["AccessKeyId"] != "KEY-2" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert json.loads(file.read_text())["AccessKeyId"] == "KEY-2"

        def _throttled() -> None:
            raise RuntimeError("throttled")

        monkeypatch.setattr(credentials, "_resolve_iam_credentials", _throttled)
        time.sleep(0.3)
        assert json.loads(file.read_text())["AccessKeyId"] == "KEY-2"


def test_only_this_user_can_read_it_and_it_is_gone_afterwards(role) -> None:
    before = dict(os.environ)
    with credentials.shared_role_credentials() as env:
        file = Path(env["AWS_CONFIG_FILE"]).with_name("credential.json")
        assert file.stat().st_mode & 0o077 == 0
        assert file.parent.stat().st_mode & 0o077 == 0
        assert dict(os.environ) == before
    assert not file.parent.exists()

"""The ROI mask: its credentials, its pixels, and its reads after a credential expires.

The mask lives in our own bucket, which our role can always read — but a radar worker holds
the SOURCE's short-lived token in its environment for GDAL, so any fsspec read that
resolves credentials from the environment picks up the wrong one. The mask's storage options
are therefore a *provider*, resolved each time a block's mask is READ, by the worker that reads it.

A. **Credentials.** The provider is invoked on every call, and the callers pass the provider
   rather than its frozen result.
B. **Pixels.** A window's mask is the pixels that were written, ragged edges included, whether it is
   read here or in a worker process.
C. **Expiry.** Against a real S3 (moto behind a front door that records which access key
   signed each request and refuses a nominated one as S3 refuses an expired token), a
   credential that died between two reads must not fail the second.

Why the credential is resolved at read time is
``context_docs/decisions/022-resolve-the-roi-mask-credential-at-read-time.md``.
"""

from __future__ import annotations

import ast
import pickle
import re
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import boto3
import numpy as np
import pytest
import s3fs
import zarr
import zarr.storage

from tessera_embeddings.ingest.block_load import split_windows
from tessera_embeddings.ingest.roi import RoiMask, resolve_storage_options
from tessera_embeddings.providers.aws.credentials import _resolve_iam_credentials, iam_s3_storage_options
from tests._paths import SRC_ROOT

_SRC = SRC_ROOT


# ===========================================================================
# A. Credentials: a provider, resolved per call
# ===========================================================================


def test_a_provider_is_invoked_on_every_call_never_memoised() -> None:
    """The whole point: two reads far apart must not share one resolution.

    A provider that were called once and remembered would pass any test that only checked
    the first value, and would reproduce exactly the expiry this change exists to fix.
    """
    seen: list[int] = []

    def provider() -> dict:
        seen.append(len(seen))
        return {"key": f"cred-{len(seen)}"}

    first = resolve_storage_options(provider)
    second = resolve_storage_options(provider)
    assert first == {"key": "cred-1"}
    assert second == {"key": "cred-2"}, "the provider must be re-invoked, not memoised"
    assert len(seen) == 2


class TestTheCallersPassAProviderAndReResolve:
    """Source-level checks: the wiring is what regressed, not the helper."""

    def test_the_task_layer_passes_the_callable_not_its_result(self) -> None:
        """``iam_s3_storage_options()`` — with parentheses — is the frozen snapshot."""
        src = (_SRC / "orchestration" / "prefect" / "tasks" / "ingest.py").read_text()
        assert "storage_options = iam_s3_storage_options\n" in src, (
            "the task must pass the provider itself, so each read resolves afresh"
        )
        assert "storage_options = iam_s3_storage_options()" not in src, (
            "calling it here freezes the credential for the whole leg — the original defect"
        )

    def test_no_mask_read_omits_storage_options(self) -> None:
        """A read with no options resolves the poisoned environment and eventually fails."""
        offenders, reads = [], set()
        for module in ("s1_roi.py", "s2_roi.py"):
            tree = ast.parse((_SRC / "ingest" / module).read_text())
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "RoiMask"):
                    continue
                reads.add(module)
                given = [getattr(value, "id", None) for value in [*node.args, *(kw.value for kw in node.keywords)]]
                if "storage_options" not in given:
                    offenders.append(f"{module}:{node.lineno}")
        assert reads == {"s1_roi.py", "s2_roi.py"}, "a sensor reads its mask some other way; this checks nothing"
        assert not offenders, f"mask read(s) with no storage_options: {offenders}"


# ===========================================================================
# B. Pixels: a window of the mask is what was written there
# ===========================================================================


@pytest.mark.parametrize(
    ("shape", "chunk"),
    [
        pytest.param((37, 53), 16, id="ragged-both-axes"),
        pytest.param((10, 10), 64, id="chunk-larger-than-array"),
        pytest.param((1, 40), 16, id="single-row"),
    ],
)
def test_the_blocks_of_a_mask_are_the_array_that_was_written(tmp_path, shape, chunk) -> None:
    """An error at a ragged edge would change what gets embedded, silently, hence the awkward shapes."""
    written = np.random.default_rng(shape[0] * 1000 + shape[1]).random(shape) > 0.4
    zarr.create_array(store=str(tmp_path / "mask.zarr"), shape=shape, chunks=(chunk, chunk), dtype="bool")[:] = written
    mask, seen = RoiMask(str(tmp_path / "mask.zarr")), np.zeros(shape, dtype=bool)
    for y0, y1, x0, x1 in split_windows([(0, shape[0], 0, shape[1])], chunk):
        pixels = mask.read((y0, y1, x0, x1))
        assert pixels.dtype == np.bool_ and pixels.shape == (y1 - y0, x1 - x0)
        seen[y0:y1, x0:x1] = pixels
    np.testing.assert_array_equal(seen, written)


# ===========================================================================
# C. Expiry: a credential that died after graph build
# ===========================================================================


#: Shaped like the source's STS credentials the radar path puts in ``os.environ`` for GDAL.
SOURCE_KEY = "ASIASOURCETOKEN00000"

_CREDENTIAL = re.compile(r"Credential=([^/]+)/")
_EXPIRED_TOKEN = (
    b'<?xml version="1.0" encoding="UTF-8"?><Error><Code>ExpiredToken</Code>'
    b"<Message>The provided token has expired.</Message></Error>"
)


class _FrontDoor:
    """An S3 front door that records the signing key and can refuse chosen ones."""

    def __init__(self, upstream: str) -> None:
        self.signed_by: list[str] = []
        self.expired: set[str] = set()
        door = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: object) -> None:  # keep pytest output clean
                pass

            def _relay(self) -> None:
                match = _CREDENTIAL.search(self.headers.get("Authorization", "") or "")
                key = match.group(1) if match else "<unsigned>"
                door.signed_by.append(key)
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else None
                if key in door.expired:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/xml")
                    self.send_header("Content-Length", str(len(_EXPIRED_TOKEN)))
                    self.end_headers()
                    self.wfile.write(_EXPIRED_TOKEN)
                    return
                request = urllib.request.Request(
                    upstream + self.path,
                    data=body,
                    method=self.command,
                    headers={k: v for k, v in self.headers.items() if k.lower() != "host"},
                )
                try:
                    with urllib.request.urlopen(request) as response:
                        payload, status, headers = response.read(), response.status, response.headers
                except urllib.error.HTTPError as exc:
                    payload, status, headers = exc.read(), exc.code, exc.headers
                self.send_response(status)
                for name, value in headers.items():
                    if name.lower() not in ("transfer-encoding", "content-length", "connection"):
                        self.send_header(name, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_PUT = do_POST = do_HEAD = do_DELETE = _relay  # noqa: N815 — http.server's names

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def stop(self) -> None:
        self._server.shutdown()


@pytest.fixture
def role_only_s3(moto_server, monkeypatch, tmp_path):
    """A bucket holding an ROI mask, reachable only as the role, behind the front door.

    The role's credentials rotate and expire in seconds, so every resolution is visibly a
    different key: what a read presents says exactly when it resolved.
    """
    issuer = tmp_path / "issue_role_credential.sh"
    # UNIQUE BY CONSTRUCTION, not by a counter file: several threads may ask for a credential
    # at once, and a shared read-modify-write counter races. Seconds plus this invocation's PID
    # are unique across concurrent invocations, which is all the assertions need. A shell script,
    # not Python: botocore refreshes a credential this close to expiry on every request, and an
    # interpreter start per request made this file the suite's slowest for its size.
    issuer.write_text(
        "#!/bin/sh\n"
        "t=$(date +%s); n=$(( (t * 100000 + $$) % 1000000000000 )); e=$((t + 2))\n"
        'exp=$(date -u -d "@$e" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -r "$e" +%Y-%m-%dT%H:%M:%SZ)\n'
        'printf \'{"Version": 1, "AccessKeyId": "AKIAROLE%012d", "SecretAccessKey": "role-secret", '
        '"SessionToken": "role-token-%d", "Expiration": "%s"}\\n\' "$n" "$n" "$exp"\n'
    )
    issuer.chmod(0o755)
    config = tmp_path / "aws-config"
    config.write_text(f"[default]\ncredential_process = {issuer}\n")

    # The moto server is module-scoped, so this runs against a bucket a sibling test may
    # already have made; both steps are written to be repeatable.
    setup = boto3.client(
        "s3",
        endpoint_url=moto_server,
        aws_access_key_id="setup",
        aws_secret_access_key="setup",
        region_name="us-east-1",
    )
    if "test-bucket" not in {b["Name"] for b in setup.list_buckets()["Buckets"]}:
        setup.create_bucket(Bucket="test-bucket")
    store = zarr.storage.FsspecStore.from_url(
        "s3://test-bucket/roi.zarr",
        storage_options={"key": "setup", "secret": "setup", "client_kwargs": {"endpoint_url": moto_server}},
    )
    zarr.create_array(store=store, shape=(8, 8), chunks=(4, 4), dtype="bool", overwrite=True)[:] = True

    door = _FrontDoor(moto_server)
    # Credentials only: stripping the ``env`` provider does not hide the endpoint or region.
    monkeypatch.setenv("AWS_ENDPOINT_URL", door.url)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-such-credentials"))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", SOURCE_KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "source-secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "source-token")
    _resolve_iam_credentials.cache_clear()
    s3fs.S3FileSystem.clear_instance_cache()
    try:
        yield door
    finally:
        door.stop()
        _resolve_iam_credentials.cache_clear()
        s3fs.S3FileSystem.clear_instance_cache()


def _expire_everything_resolved_so_far(door: _FrontDoor) -> None:
    """Kill every credential presented until now, then start recording afresh."""
    assert door.signed_by, "nothing was read, so there is nothing to expire"
    door.expired.update(door.signed_by)
    door.signed_by.clear()


def test_a_block_reads_its_mask_on_a_credential_resolved_for_that_read(role_only_s3) -> None:
    """One ``RoiMask`` serves a whole leg, in processes that outlive any credential.

    The source's token is in the environment, and refused as expired, so picking it up is a failed read
    and not a silent difference.
    """
    door = role_only_s3
    door.expired.add(SOURCE_KEY)
    mask = pickle.loads(pickle.dumps(RoiMask("s3://test-bucket/roi.zarr", iam_s3_storage_options)))
    assert mask.read((0, 4, 0, 8)).all()
    for _ in range(2):
        _expire_everything_resolved_so_far(door)
        assert mask.read((4, 8, 0, 4)).shape == (4, 4)
        assert door.signed_by and not door.expired & set(door.signed_by)
        assert all(key.startswith("AKIAROLE") for key in door.signed_by), door.signed_by

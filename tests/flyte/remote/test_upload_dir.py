"""Tests for `flyte.remote.upload_dir`: the directory's structure must survive the upload."""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from flyteidl2.dataproxy import dataproxy_service_pb2

from flyte.remote._data import _remote_relative_name, upload_dir

_BUCKET_ROOT = "s3://my-bucket/uploads/test-project/development"


def _make_cfg() -> MagicMock:
    cfg = MagicMock()
    cfg.project = "test-project"
    cfg.domain = "development"
    cfg.org = "test-org"
    return cfg


def _make_recording_client(requests: list[dataproxy_service_pb2.CreateUploadLocationRequest]) -> MagicMock:
    """A data proxy that records each request and answers the way the service builds keys:
    ``<storage prefix>/<project>/<domain>/<filename_root>/<filename>``."""

    async def create_upload_location(req):
        requests.append(req)
        return dataproxy_service_pb2.CreateUploadLocationResponse(
            signed_url=f"https://signed.example/{req.filename_root}/{req.filename}?sig=x",
            native_url=f"{_BUCKET_ROOT}/{req.filename_root}/{req.filename}",
        )

    client = MagicMock()
    client.dataproxy_service.create_upload_location = AsyncMock(side_effect=create_upload_location)
    return client


async def _upload(dir_path: Path, prefix: str = "abc123") -> tuple[str, list]:
    requests: list[dataproxy_service_pb2.CreateUploadLocationRequest] = []
    with (
        patch("flyte._initialize._get_init_config", return_value=_make_cfg()),
        patch("flyte.remote._data.get_client", return_value=_make_recording_client(requests)),
        patch("flyte.remote._data._upload_with_retry", new_callable=AsyncMock) as put,
    ):
        uri = await upload_dir.aio(dir_path, prefix=prefix)
        assert put.await_count == len(requests)
    return uri, requests


@pytest.mark.asyncio
async def test_upload_dir_preserves_nested_and_hidden_subdirectories(tmp_path: Path):
    src = tmp_path / "scheme-src"
    (src / "streamlit" / ".streamlit").mkdir(parents=True)
    (src / "scheme.json").write_text("{}")
    (src / "README.md").write_text("# readme")
    (src / "streamlit" / ".streamlit" / "config.toml").write_text("[server]\n")

    uri, requests = await _upload(src)

    assert uri == f"{_BUCKET_ROOT}/abc123"
    assert {r.filename_root for r in requests} == {"abc123"}
    assert sorted(r.filename for r in requests) == [
        "README.md",
        "scheme.json",
        "streamlit/.streamlit/config.toml",
    ]


@pytest.mark.asyncio
async def test_upload_dir_same_file_name_in_different_subdirectories_does_not_collide(tmp_path: Path):
    src = tmp_path / "src"
    for sub in ("a", "b", "b/c"):
        (src / sub).mkdir(parents=True, exist_ok=True)
        (src / sub / "config.toml").write_text(sub)

    _, requests = await _upload(src)

    assert sorted(r.filename for r in requests) == ["a/config.toml", "b/c/config.toml", "b/config.toml"]


@pytest.mark.asyncio
async def test_upload_dir_flat_directory_keeps_plain_file_names(tmp_path: Path):
    """No subdirectories: the keys are exactly what they were before the fix."""
    (tmp_path / "one.txt").write_text("1")
    (tmp_path / "two.txt").write_text("2")

    _, requests = await _upload(tmp_path)

    assert sorted(r.filename for r in requests) == ["one.txt", "two.txt"]


@pytest.mark.asyncio
async def test_upload_dir_accepts_relative_dir_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "data" / "nested").mkdir(parents=True)
    (tmp_path / "data" / "nested" / "x.csv").write_text("x")
    monkeypatch.chdir(tmp_path)

    _, requests = await _upload(Path("data/"))

    assert [r.filename for r in requests] == ["nested/x.csv"]


@pytest.mark.parametrize(
    "file, root, expected",
    [
        (PurePosixPath("/tmp/src/a.txt"), PurePosixPath("/tmp/src"), "a.txt"),
        (PurePosixPath("/tmp/src/x/.hidden/a.txt"), PurePosixPath("/tmp/src"), "x/.hidden/a.txt"),
        # Object store keys use "/" even when the local path is a Windows one.
        (PureWindowsPath(r"C:\work\src\sub\dir\a.txt"), PureWindowsPath(r"C:\work\src"), "sub/dir/a.txt"),
    ],
)
def test_remote_relative_name_uses_posix_separators(file, root, expected):
    assert _remote_relative_name(file, root) == expected

from __future__ import annotations

import asyncio
import filecmp
import os
import tempfile
from pathlib import Path
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest
from mashumaro.jsonschema.models import JSONSchema

import flyte
from flyte.io._file import File, FileTransformer, guess_content_type
from flyte.io._hashing_io import HashlibAccumulator, PrecomputedValue
from flyte.storage import S3
from flyte.types import TypeEngine

TEST_CONTENT = "correct test content"
TEST_SHA256 = "88a884456e029050823d8a0474b8c96986fcc3996a2a2a018b918181633cbe56"


@pytest.mark.asyncio
async def test_file_is_schemable():
    f = File(path="s3://bucket/file.txt")

    pydantic_schema = f.model_json_schema()
    assert JSONSchema.from_dict(pydantic_schema)


@pytest.mark.asyncio
async def test_transformer_serde():
    f = File(path="s3://bucket/file.txt")
    lt = TypeEngine.to_literal_type(File)
    lv = await FileTransformer().to_literal(f, File, lt)
    assert not lv.hash
    pv = await FileTransformer().to_python_value(lv, File)
    assert pv == f


@pytest.mark.asyncio
async def test_transformer_serde_set_hash():
    f = File.from_existing_remote("s3://bucket/file.txt", file_cache_key="abc")
    lt = TypeEngine.to_literal_type(File)
    lv = await FileTransformer().to_literal(f, File, lt)
    assert lv.hash == "abc"
    pv = await FileTransformer().to_python_value(lv, File)
    assert pv == f
    assert pv.hash == "abc"
    assert pv.path == f.path


@pytest.mark.sandbox
@pytest.mark.asyncio
async def test_async_file_read(ctx_with_test_raw_data_path):
    # Create a temporary file to simulate the remote file
    temp_dir = tempfile.mkdtemp()
    file_path = os.path.join(temp_dir, "data.csv")
    with open(file_path, "w") as f:  # noqa: ASYNC230
        f.write("col1,col2\n1,2\n3,4")

    flyte.init(storage=S3.for_sandbox())
    # Simulate an async file read
    uploaded_file = await File.from_local(file_path)
    print(uploaded_file)
    lv = await FileTransformer().to_literal(uploaded_file, File, TypeEngine.to_literal_type(File))
    pv = await FileTransformer().to_python_value(lv, File)
    async with pv.open() as fh:
        content = await fh.read()
    content = str(content, "utf-8")
    assert "col1,col2" in content

    pv2 = File.from_existing_remote(uploaded_file.path)
    async with pv2.open() as fh:
        content = memoryview(await fh.read())
    content = str(content, "utf-8")
    assert "col1,col2" in content


def test_sync_file_read():
    # Create a temporary file to simulate the remote file
    temp_dir = tempfile.mkdtemp()
    file_path = os.path.join(temp_dir, "data.csv")
    with open(file_path, "w") as f:
        f.write("col1,col2\n1,2\n3,4")

    # Simulate an async file read
    csv_file = File[pd.DataFrame](path=file_path)
    with csv_file.open_sync() as f:
        content = f.read()
    content = content.decode("utf-8")
    assert "col1,col2" in content


@pytest.mark.asyncio
async def test_task_write_file_streaming(ctx_with_test_raw_data_path):
    flyte.init()

    # Simulate writing a file by streaming it directly to blob storage
    async def my_task(
        file_name: Optional[str] = None,
    ) -> File[pd.DataFrame]:
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        file = File.new_remote(file_name=file_name)
        with file.open_sync("wb") as fh:
            df.to_csv(fh, index=False)
        return file

    file_names = [None, "data.csv"]
    for file_name in file_names:
        file = await my_task(file_name=file_name)
        _, ext = os.path.splitext(os.path.basename(file.path))
        if file_name is None:
            assert len(ext) == 0
        else:
            assert len(ext) > 0

        assert file.hash is None
        async with file.open() as f:
            content = await f.read()
        content = content.decode("utf-8")
        assert "col1,col2" in content


@pytest.mark.sandbox
@pytest.mark.asyncio
async def test_task_write_file_local_then_upload(ctx_with_test_raw_data_path):
    flyte.init(storage=S3.for_sandbox())

    # Simulate writing a file locally first, then uploading it
    async def my_task() -> File[pd.DataFrame]:
        temp_dir = tempfile.mkdtemp()
        local_path = os.path.join(temp_dir, "data.csv")
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        df.to_csv(local_path, index=False)
        uploaded_file = await File.from_local(local_path, remote_destination="s3://bucket/data.csv")
        return uploaded_file

    file = await my_task()
    assert file.path == "s3://bucket/data.csv"
    pv2 = File.from_existing_remote(file.path)
    async with pv2.open() as fh:
        content = await fh.read()
    content = str(content, "utf-8")
    assert "col1,col2" in content


@pytest.mark.asyncio
async def test_from_local_with_local_files():
    flyte.init()

    with tempfile.TemporaryDirectory() as temp_dir:
        local_path = os.path.join(temp_dir, "source.txt")
        remote_path = os.path.join(temp_dir, "destination.txt")

        test_content = "correct test content"
        with open(local_path, "w") as f:  # noqa: ASYNC230
            f.write(test_content)

        result = await File.from_local(local_path, remote_path)

        assert result.path == remote_path
        async with result.open() as f:
            content = await f.read()
        content = content.decode("utf-8")
        assert content == test_content


def test_from_local_sync_with_local_files():
    flyte.init()

    with tempfile.TemporaryDirectory() as temp_dir:
        local_path = os.path.join(temp_dir, "source.txt")
        remote_path = os.path.join(temp_dir, "destination.txt")

        test_content = "correct test content"
        with open(local_path, "w") as f:
            f.write(test_content)

        result = File.from_local_sync(local_path, remote_path)

        assert result.path == remote_path
        with result.open_sync() as f:
            content = f.read()
        content = content.decode("utf-8")
        assert content == test_content


@pytest.mark.asyncio
async def test_from_local_with_file_uri_destination(tmp_path):
    flyte.init()
    local_path = tmp_path / "source.txt"
    local_path.write_text(TEST_CONTENT)
    dest = tmp_path / "destination.txt"

    result = await File.from_local(str(local_path), dest.as_uri())

    assert dest.read_text() == TEST_CONTENT
    assert os.path.samefile(result.path, dest)


def test_from_local_sync_with_file_uri_destination(tmp_path):
    flyte.init()
    local_path = tmp_path / "source.txt"
    local_path.write_text(TEST_CONTENT)
    dest = tmp_path / "destination.txt"

    result = File.from_local_sync(str(local_path), dest.as_uri())

    assert dest.read_text() == TEST_CONTENT
    assert os.path.samefile(result.path, dest)


def test_from_local_sync_with_file_uri_destination_hashed(tmp_path):
    flyte.init()
    local_path = tmp_path / "source.txt"
    local_path.write_text(TEST_CONTENT)
    dest = tmp_path / "destination.txt"

    result = File.from_local_sync(
        str(local_path), dest.as_uri(), hash_method=HashlibAccumulator.from_hash_name("sha256")
    )

    assert dest.read_text() == TEST_CONTENT
    assert result.hash == TEST_SHA256


def test_from_local_sync_with_percent_encoded_file_uri_destination(tmp_path):
    flyte.init()
    local_path = tmp_path / "source.txt"
    local_path.write_text(TEST_CONTENT)
    dest_dir = tmp_path / "my dir"
    dest_dir.mkdir()
    dest = dest_dir / "destination.txt"
    assert "%20" in dest.as_uri()

    result = File.from_local_sync(str(local_path), dest.as_uri())

    assert dest.read_text() == TEST_CONTENT
    assert os.path.samefile(result.path, dest)


@pytest.mark.sandbox
@pytest.mark.asyncio
async def test_from_local_to_s3(ctx_with_test_local_s3_stack_raw_data_path):
    flyte.init(storage=S3.for_sandbox())

    with tempfile.TemporaryDirectory() as temp_dir:
        local_path = os.path.join(temp_dir, "source.txt")

        with open(local_path, "w") as f:  # noqa: ASYNC230
            f.write(TEST_CONTENT)

        a = HashlibAccumulator.from_hash_name("sha256")
        result = await File.from_local(local_path, hash_method=a)
        assert result.path.startswith("s3://bucket/tests/default_upload/")
        assert result.hash == TEST_SHA256

        async with result.open() as f:
            content = await f.read()
        content = str(content, "utf-8")
        assert content == TEST_CONTENT


@pytest.mark.asyncio
async def test_transformer_serde_with_hash():
    """
    Test that the FileTransformer correctly serializes and deserializes File objects with hash values.
    """
    f = File.from_existing_remote("s3://bucket/file.txt", file_cache_key="abc123")
    lt = TypeEngine.to_literal_type(File)
    lv = await FileTransformer().to_literal(f, File, lt)

    # Hash should be preserved in the literal
    assert lv.hash == "abc123"

    # Convert back to Python
    pv = await FileTransformer().to_python_value(lv, File)
    assert pv.path == f.path
    assert pv.hash == "abc123"


@pytest.mark.asyncio
async def test_multiple_files_with_hashes():
    """
    Test handling multiple File objects with different hash scenarios.
    """
    # Create multiple files with different hash scenarios
    file_with_hash = File.from_existing_remote("s3://bucket/file1.txt", file_cache_key="hash1")
    file_without_hash = File.from_existing_remote("s3://bucket/file2.txt")

    files = [file_with_hash, file_without_hash]

    # Convert to literals
    transformer = FileTransformer()
    lt = TypeEngine.to_literal_type(File)

    literals = []
    for f in files:
        lv = await transformer.to_literal(f, File, lt)
        literals.append(lv)

    # First file should have hash, second should not
    assert literals[0].hash == "hash1"
    assert not literals[1].hash

    # Convert back to Python objects
    recovered_files = []
    for lv in literals:
        pv = await transformer.to_python_value(lv, File)
        recovered_files.append(pv)

    # Verify all properties are preserved
    assert recovered_files[0].path == file_with_hash.path
    assert recovered_files[0].hash == "hash1"
    assert recovered_files[1].path == file_without_hash.path
    assert recovered_files[1].hash is None


@pytest.mark.sandbox
@pytest.mark.asyncio
async def test_download_file_with_name(tmp_path, ctx_with_test_local_s3_stack_raw_data_path):
    """
    Test downloading a file from S3 to a local path with a specified file name.
    """
    await flyte.init.aio(storage=S3.for_sandbox())

    # Create a local file with random content
    local_file = tmp_path / "one_hundred_bytes"
    local_file.write_bytes(os.urandom(100))

    # Upload to S3
    uploaded_file = await File.from_local(str(local_file))
    print(f"Uploaded temp file {local_file} to {uploaded_file.path}", flush=True)

    # Download to a specific local path with a custom name
    download_target = tmp_path / "downloaded" / "my_custom_filename"
    download_target.parent.mkdir(parents=True, exist_ok=True)
    downloaded_path = await uploaded_file.download(str(download_target))

    print(f"Downloaded file to {downloaded_path}", flush=True)

    assert downloaded_path.endswith("my_custom_filename")
    assert filecmp.cmp(local_file, downloaded_path, shallow=False)
    assert downloaded_path == str(download_target)


@pytest.mark.sandbox
@pytest.mark.asyncio
async def test_download_file_with_folder_name(tmp_path, ctx_with_test_local_s3_stack_raw_data_path):
    """
    Test downloading a file to a directory path.
    When a directory path is provided (either existing directory or path ending with os.sep),
    the file should be downloaded with its original remote filename.
    """
    await flyte.init.aio(storage=S3.for_sandbox())

    # Create a local file with random content
    local_file = tmp_path / "one_hundred_bytes"
    local_file.write_bytes(os.urandom(100))

    # Upload to S3
    uploaded_file = await File.from_local(str(local_file))
    print(f"Uploaded temp file {local_file} to {uploaded_file.path}", flush=True)

    # Test 1: Download to an existing directory
    download_dir = tmp_path / "downloaded_existing"
    download_dir.mkdir(parents=True, exist_ok=True)
    downloaded_path = await uploaded_file.download(str(download_dir))

    print(f"Downloaded file to {downloaded_path}", flush=True)

    # Verify the file was downloaded into the directory with the remote filename
    remote_filename = uploaded_file.path.split("/")[-1]
    expected_path = download_dir / remote_filename
    assert downloaded_path == str(expected_path)
    assert filecmp.cmp(local_file, downloaded_path, shallow=False)

    # Test 2: Download to a non-existent path ending with os.sep
    download_dir2_str = str(tmp_path / "downloaded_new") + os.sep  # Ends with separator
    downloaded_path2 = await uploaded_file.download(download_dir2_str)

    print(f"Downloaded file to {downloaded_path2}", flush=True)

    # Verify the file was downloaded into the directory with the remote filename
    expected_path2 = tmp_path / "downloaded_new" / remote_filename
    assert downloaded_path2 == str(expected_path2)
    assert filecmp.cmp(local_file, downloaded_path2, shallow=False)


@pytest.mark.sandbox
@pytest.mark.asyncio
async def test_download_file_with_no_local_target(tmp_path, ctx_with_test_local_s3_stack_raw_data_path):
    """
    Test downloading a file from S3 without specifying a target path.
    The file should be downloaded to a temporary location.
    """
    await flyte.init.aio(storage=S3.for_sandbox())

    # Create a local file with random content
    local_file = tmp_path / "one_hundred_bytes"
    local_file.write_bytes(os.urandom(100))

    # Upload to S3
    uploaded_file = await File.from_local(str(local_file))
    print(f"Uploaded temp file {local_file} to {uploaded_file.path}", flush=True)

    # Download without specifying a target path
    downloaded_path = await uploaded_file.download()

    print(f"Downloaded file to {downloaded_path}", flush=True)

    # Verify the files match
    assert filecmp.cmp(local_file, downloaded_path, shallow=False)
    assert downloaded_path is not None
    assert os.path.isfile(downloaded_path)
    suffix = uploaded_file.path.split("/")[-1]
    assert downloaded_path.endswith(suffix)


@pytest.mark.asyncio
async def test_download_file_with_name_local(tmp_path, ctx_with_test_raw_data_path):
    """
    Test downloading a file from local storage to a local path with a specified file name.
    This test is separate because the local filesystem doesn't use obstore.
    """
    flyte.init()

    # Create a local file with random content
    local_file = tmp_path / "one_hundred_bytes"
    local_file.write_bytes(os.urandom(100))

    # Upload to "remote" (which is actually local)
    uploaded_file = await File.from_local(str(local_file))
    print(f"Uploaded temp file {local_file} to {uploaded_file.path}", flush=True)

    # Download to a specific local path with a custom name
    download_target = tmp_path / "downloaded" / "my_custom_filename"
    download_target.parent.mkdir(parents=True, exist_ok=True)
    downloaded_path = await uploaded_file.download(str(download_target))

    print(f"Downloaded file to {downloaded_path}", flush=True)

    assert downloaded_path.endswith("my_custom_filename")
    assert filecmp.cmp(local_file, downloaded_path, shallow=False)
    assert downloaded_path == str(download_target)


@pytest.mark.asyncio
async def test_download_file_with_folder_name_local(tmp_path, ctx_with_test_raw_data_path):
    """
    Test downloading a file to a directory path using local storage.
    When a directory path is provided (either existing directory or path ending with os.sep),
    the file should be downloaded with its original remote filename.
    This test is separate because the local filesystem doesn't use obstore.
    """
    flyte.init()

    # Create a local file with random content
    local_file = tmp_path / "one_hundred_bytes"
    local_file.write_bytes(os.urandom(100))

    # Upload to "remote" (which is actually local)
    uploaded_file = await File.from_local(str(local_file))
    print(f"Uploaded temp file {local_file} to {uploaded_file.path}", flush=True)

    # Test 1: Download to an existing directory
    download_dir = tmp_path / "downloaded_existing"
    download_dir.mkdir(parents=True, exist_ok=True)
    downloaded_path = await uploaded_file.download(str(download_dir))

    print(f"Downloaded file to {downloaded_path}", flush=True)

    # Verify the file was downloaded into the directory with the remote filename
    remote_filename = uploaded_file.path.split(os.sep)[-1]
    expected_path = download_dir / remote_filename
    assert downloaded_path == str(expected_path)
    assert filecmp.cmp(local_file, downloaded_path, shallow=False)

    # Test 2: Download to a non-existent path ending with os.sep
    download_dir2_str = str(tmp_path / "downloaded_new") + os.sep  # Ends with separator
    downloaded_path2 = await uploaded_file.download(download_dir2_str)

    print(f"Downloaded file to {downloaded_path2}", flush=True)

    # Verify the file was downloaded into the directory with the remote filename
    expected_path2 = tmp_path / "downloaded_new" / remote_filename
    assert downloaded_path2 == str(expected_path2)
    assert filecmp.cmp(local_file, downloaded_path2, shallow=False)


@pytest.mark.asyncio
async def test_download_file_with_no_local_target_local(tmp_path, ctx_with_test_raw_data_path):
    """
    Test downloading a file from local storage without specifying a target path.
    This test is separate because the local filesystem doesn't use obstore.
    """
    flyte.init()

    # Create a local file with random content
    local_file = tmp_path / "one_hundred_bytes"
    local_file.write_bytes(os.urandom(100))

    # Upload to "remote" (which is actually local)
    uploaded_file = await File.from_local(str(local_file))
    print(f"Uploaded temp file {local_file} to {uploaded_file.path}", flush=True)

    # Download without specifying a target path
    downloaded_path = await uploaded_file.download()

    print(f"Downloaded file to {downloaded_path}", flush=True)

    # Verify the files match
    assert filecmp.cmp(local_file, downloaded_path, shallow=False)
    assert downloaded_path is not None
    assert os.path.isfile(downloaded_path)
    suffix = uploaded_file.path.split(os.sep)[-1]
    assert downloaded_path.endswith(suffix)


@pytest.mark.asyncio
async def test_download_local_file_with_no_target_skips_copy(tmp_path):
    """A file already on the local filesystem (e.g. a volume mount) is returned as-is, not copied."""
    local_file = tmp_path / "data.bin"
    local_file.write_bytes(os.urandom(100))
    file = File(path=str(local_file))

    with patch("flyte.io._file.aiofiles.open") as mock_open:
        assert await file.download() == str(local_file)
        assert await file.download(str(local_file)) == str(local_file)
    mock_open.assert_not_called()

    with patch("flyte.io._file.shutil.copy2") as mock_copy:
        assert file.download_sync() == str(local_file)
        assert file.download_sync(local_file) == str(local_file)
    mock_copy.assert_not_called()


@pytest.mark.asyncio
async def test_download_local_file_to_other_path_still_copies(tmp_path):
    """An explicit, different target path still gets a copy of a local file."""
    local_file = tmp_path / "data.bin"
    local_file.write_bytes(os.urandom(100))
    file = File(path=str(local_file))

    async_target = tmp_path / "out" / "async.bin"
    assert await file.download(str(async_target)) == str(async_target)
    assert filecmp.cmp(local_file, async_target, shallow=False)

    sync_target = tmp_path / "out" / "sync.bin"
    assert file.download_sync(str(sync_target)) == str(sync_target)
    assert filecmp.cmp(local_file, sync_target, shallow=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_localhost", [False, True])
async def test_download_file_uri(tmp_path, use_localhost):
    """File initialized with a file:// URI (with or without localhost authority) should download correctly."""
    local_file = tmp_path / "hello.txt"
    local_file.write_text("hello file uri")
    file_uri = local_file.as_uri()
    if use_localhost:
        file_uri = file_uri.replace("file:///", "file://localhost/", 1)
    f = File(path=file_uri)

    # Without target path: should resolve to existing local path without copying
    downloaded_async = await f.download()
    assert Path(downloaded_async) == local_file
    assert os.path.exists(downloaded_async)

    downloaded_sync = f.download_sync()
    assert Path(downloaded_sync) == local_file
    assert os.path.exists(downloaded_sync)

    # With target path: should copy correctly to target
    async_target = tmp_path / "downloaded_async.txt"
    assert await f.download(str(async_target)) == str(async_target)
    assert async_target.read_text() == "hello file uri"

    sync_target = tmp_path / "downloaded_sync.txt"
    assert f.download_sync(str(sync_target)) == str(sync_target)
    assert sync_target.read_text() == "hello file uri"


# Tests for lazy_uploader functionality


@pytest.mark.parametrize(
    "name, expected",
    [
        ("report.html", "text/html"),
        ("chart.png", "image/png"),
        ("data.csv", "text/csv"),
        ("model.bin", "application/octet-stream"),
        ("weights", None),  # no extension -> let the object store decide
        ("report.html.gz", None),  # encoding: text/html would mis-serve the compressed bytes
    ],
)
def test_guess_content_type(name, expected):
    assert guess_content_type(name) == expected


def test_guess_content_type_consistent():
    """Office registers .csv as Excel in the Windows registry.
    This makes sure guess_content_type is not affected by it."""
    with patch("mimetypes.guess_type", return_value=("application/vnd.ms-excel", None)):
        assert guess_content_type("data.csv") == "text/csv"


def test_guess_content_type_falls_back_for_unknown_extension():
    """Extensions missing from Python's built-in table (e.g. `.webp` before Python 3.13)
    still get a type from the OS lookup. A made-up extension is used so the test
    takes the fallback path on every Python version."""
    with patch("mimetypes.guess_type", return_value=("application/x-flyte-test", None)):
        assert guess_content_type("file.flytetest") == "application/x-flyte-test"


@pytest.mark.asyncio
async def test_lazy_uploader_sends_content_type():
    """Without a Content-Type the object is stored as binary/octet-stream and a browser
    downloads its presigned URL instead of rendering it. That also used to clobber an
    artifact card: uploads are keyed by md5 + filename, so publishing one html file as both
    the artifact value and its card writes the same object twice, and the untyped write won."""
    flyte.init()

    with tempfile.TemporaryDirectory() as temp_dir:
        local_path = os.path.join(temp_dir, "report.html")
        with open(local_path, "w") as f:  # noqa: ASYNC230
            f.write("<h1>report</h1>")

        captured = {}

        async def fake_upload(fp, **kwargs):
            captured.update(kwargs)
            return "md5", "s3://bucket/report.html"

        file = await File.from_local(local_path)
        with (
            patch("flyte._run._get_main_run_mode", return_value="remote"),
            patch("flyte.remote.upload_file.aio", side_effect=fake_upload),
        ):
            await file.lazy_uploader()

        assert captured["content_type"] == "text/html"


@pytest.mark.asyncio
async def test_file_from_local_creates_lazy_uploader_without_raw_data_context():
    """Test that File.from_local creates a lazy_uploader when there's no raw_data context."""
    flyte.init()

    with tempfile.TemporaryDirectory() as temp_dir:
        local_path = os.path.join(temp_dir, "test_file.txt")
        with open(local_path, "w") as f:  # noqa: ASYNC230
            f.write("test content for lazy uploader")

        # When creating a File from local without raw_data context, it should have lazy_uploader
        file = await File.from_local(local_path)

        # The file should have a lazy_uploader set
        assert file.lazy_uploader is not None
        # The path should be the local path
        assert file.path == local_path


@pytest.mark.asyncio
async def test_file_from_local_sync_creates_lazy_uploader_without_raw_data_context():
    """Test that File.from_local_sync creates a lazy_uploader when there's no raw_data context."""
    flyte.init()

    with tempfile.TemporaryDirectory() as temp_dir:
        local_path = os.path.join(temp_dir, "test_file_sync.txt")
        with open(local_path, "w") as f:  # noqa: ASYNC230
            f.write("test content for lazy uploader sync")

        # When creating a File from local without raw_data context, it should have lazy_uploader
        file = File.from_local_sync(local_path)

        # The file should have a lazy_uploader set
        assert file.lazy_uploader is not None
        # The path should be the local path
        assert file.path == local_path


@pytest.mark.asyncio
async def test_lazy_uploader_returns_local_path_in_local_mode():
    """Test that lazy_uploader returns local path when in local mode."""
    from flyte._run import _run_mode_var

    flyte.init()
    _run_mode_var.set("local")

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            local_path = os.path.join(temp_dir, "test_local_mode.txt")
            with open(local_path, "w") as f:  # noqa: ASYNC230
                f.write("content for local mode test")

            file = await File.from_local(local_path)
            assert file.lazy_uploader is not None

            # When we call lazy_uploader in local mode, it should return the local path
            hash_val, uri = await file.lazy_uploader()
            assert uri == local_path
            assert hash_val is None
    finally:
        _run_mode_var.set(None)


@pytest.mark.asyncio
async def test_file_transformer_uses_lazy_uploader_in_local_mode():
    """Test that FileTransformer.to_literal uses lazy_uploader when in local mode."""
    from flyte._run import _run_mode_var

    flyte.init()
    _run_mode_var.set("local")

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            local_path = os.path.join(temp_dir, "transformer_test.txt")
            with open(local_path, "w") as f:  # noqa: ASYNC230
                f.write("content for transformer test")

            file = await File.from_local(local_path)

            lt = TypeEngine.to_literal_type(File)
            lv = await FileTransformer().to_literal(file, File, lt)

            # The literal should contain the local path
            assert lv.scalar.blob.uri == local_path
    finally:
        _run_mode_var.set(None)


@pytest.mark.asyncio
async def test_file_without_lazy_uploader_uses_existing_path():
    """Test that File without lazy_uploader uses the existing path in to_literal."""
    flyte.init()

    # Create a File pointing to a remote path (no lazy_uploader)
    remote_file = File.from_existing_remote("s3://bucket/remote_file.txt")
    assert remote_file.lazy_uploader is None

    lt = TypeEngine.to_literal_type(File)
    lv = await FileTransformer().to_literal(remote_file, File, lt)

    # The literal should contain the original remote path
    assert lv.scalar.blob.uri == "s3://bucket/remote_file.txt"


def test_download_sync_delegates_to_fs_get(tmp_path):
    """download_sync should delegate to fs.get() for remote files."""
    flyte.init()

    mock_fs = MagicMock()
    mock_fs.protocol = ("s3",)

    remote_file = File(path="s3://bucket/large_file.bin")
    local_target = str(tmp_path / "downloaded.bin")

    with patch("flyte.storage.get_underlying_filesystem", return_value=mock_fs):
        result = remote_file.download_sync(local_target)

    mock_fs.get.assert_called_once_with("s3://bucket/large_file.bin", local_target)
    assert result == local_target


@pytest.mark.parametrize("trailing_sep", [True, False])
def test_download_sync_remote_to_directory(tmp_path, trailing_sep):
    """download_sync into a directory should return the path of the file inside it, like download()."""
    flyte.init()

    mock_fs = MagicMock()
    mock_fs.protocol = ("s3",)

    remote_file = File(path="s3://bucket/large_file.bin")
    local_target = str(tmp_path) + (os.sep if trailing_sep else "")
    expected = str(tmp_path / "large_file.bin")

    with patch("flyte.storage.get_underlying_filesystem", return_value=mock_fs):
        result = remote_file.download_sync(local_target)

    mock_fs.get.assert_called_once_with("s3://bucket/large_file.bin", expected)
    assert result == expected


def test_from_local_sync_with_hash_local_files():
    """from_local_sync with hash should compute hash via chunked HashingWriter on local files."""
    flyte.init()

    with tempfile.TemporaryDirectory() as temp_dir:
        local_path = os.path.join(temp_dir, "source.txt")
        remote_path = os.path.join(temp_dir, "destination.txt")

        with open(local_path, "w") as f:
            f.write(TEST_CONTENT)

        acc = HashlibAccumulator.from_hash_name("sha256")
        result = File.from_local_sync(local_path, remote_path, hash_method=acc)

        assert result.path == remote_path
        assert result.hash == TEST_SHA256
        with result.open_sync() as fh:
            content = fh.read()
        assert content.decode("utf-8") == TEST_CONTENT


def test_from_local_sync_remote_no_hash(tmp_path):
    """from_local_sync should upload through the obstore-aware storage.put (auto-sized multipart parts)."""
    flyte.init()

    local_file = tmp_path / "source.bin"
    local_file.write_bytes(b"test data")

    mock_put = AsyncMock(return_value="s3://bucket/dest.bin")
    with patch("flyte.storage.put", mock_put):
        result = File.from_local_sync(str(local_file), "s3://bucket/dest.bin")

    assert result.path == "s3://bucket/dest.bin"
    assert result.hash is None
    mock_put.assert_awaited_once_with(str(local_file), "s3://bucket/dest.bin", chunk_size=None, max_concurrency=None)


def _capturing_put_stream(written: bytearray, captured: dict):
    """Fake storage.put_stream that drains the async iterable (so hashing runs) and records kwargs."""

    async def _put_stream(data_iterable, *, to_path, **kwargs):
        async for chunk in data_iterable:
            written.extend(chunk)
        captured.update(kwargs)
        return to_path

    return _put_stream


def test_from_local_sync_remote_with_hash(tmp_path):
    """from_local_sync should stream through storage.put_stream with a size_hint while hashing."""
    flyte.init()

    local_file = tmp_path / "source.txt"
    local_file.write_text(TEST_CONTENT)

    written_data = bytearray()
    captured: dict = {}
    acc = HashlibAccumulator.from_hash_name("sha256")

    with patch("flyte.storage.put_stream", _capturing_put_stream(written_data, captured)):
        result = File.from_local_sync(str(local_file), "s3://bucket/dest.txt", hash_method=acc)

    assert result.path == "s3://bucket/dest.txt"
    assert result.hash == TEST_SHA256
    assert bytes(written_data).decode("utf-8") == TEST_CONTENT
    assert captured["size_hint"] == local_file.stat().st_size


def test_from_local_sync_remote_with_precomputed_hash(tmp_path):
    """from_local_sync with PrecomputedValue should skip hash computation and use storage.put."""
    flyte.init()

    local_file = tmp_path / "source.bin"
    local_file.write_bytes(b"some data")

    precomputed = PrecomputedValue("my-precomputed-hash")

    mock_put = AsyncMock(return_value="s3://bucket/dest.bin")
    with patch("flyte.storage.put", mock_put):
        result = File.from_local_sync(str(local_file), "s3://bucket/dest.bin", hash_method=precomputed)

    assert result.path == "s3://bucket/dest.bin"
    assert result.hash == "my-precomputed-hash"
    mock_put.assert_awaited_once_with(str(local_file), "s3://bucket/dest.bin", chunk_size=None, max_concurrency=None)


@pytest.mark.asyncio
async def test_from_local_remote_with_hash_passes_size_hint(tmp_path):
    """Async from_local with a HashMethod should stream via put_stream with the file size as size_hint."""
    flyte.init()

    local_file = tmp_path / "source.txt"
    local_file.write_text(TEST_CONTENT)

    written_data = bytearray()
    captured: dict = {}
    acc = HashlibAccumulator.from_hash_name("sha256")

    with patch("flyte.storage.put_stream", _capturing_put_stream(written_data, captured)):
        result = await File.from_local(str(local_file), "s3://bucket/dest.txt", hash_method=acc)

    assert result.path == "s3://bucket/dest.txt"
    assert result.hash == TEST_SHA256
    assert bytes(written_data).decode("utf-8") == TEST_CONTENT
    assert captured["size_hint"] == local_file.stat().st_size


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
async def test_from_local_forwards_chunk_size_and_concurrency(tmp_path, sync):
    """from_local / from_local_sync pass the multipart knobs to storage.put (unhashed uploads)."""
    await flyte.init.aio()

    local_file = tmp_path / "source.bin"
    local_file.write_bytes(b"test data")

    mock_put = AsyncMock(return_value="s3://bucket/dest.bin")
    with patch("flyte.storage.put", mock_put):
        if sync:
            await asyncio.to_thread(
                File.from_local_sync,
                str(local_file),
                "s3://bucket/dest.bin",
                chunk_size=64 * 2**20,
                max_concurrency=4,
            )
        else:
            await File.from_local(str(local_file), "s3://bucket/dest.bin", chunk_size=64 * 2**20, max_concurrency=4)

    mock_put.assert_awaited_once_with(str(local_file), "s3://bucket/dest.bin", chunk_size=64 * 2**20, max_concurrency=4)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
async def test_from_local_with_hash_forwards_chunk_size_and_concurrency(tmp_path, sync):
    """from_local / from_local_sync pass the multipart knobs to storage.put_stream (hashed uploads)."""
    await flyte.init.aio()

    local_file = tmp_path / "source.txt"
    local_file.write_text(TEST_CONTENT)

    captured: dict = {}
    acc = HashlibAccumulator.from_hash_name("sha256")

    with patch("flyte.storage.put_stream", _capturing_put_stream(bytearray(), captured)):
        if sync:
            result = await asyncio.to_thread(
                File.from_local_sync,
                str(local_file),
                "s3://bucket/dest.txt",
                hash_method=acc,
                chunk_size=64 * 2**20,
                max_concurrency=4,
            )
        else:
            result = await File.from_local(
                str(local_file), "s3://bucket/dest.txt", hash_method=acc, chunk_size=64 * 2**20, max_concurrency=4
            )

    assert result.hash == TEST_SHA256
    assert captured["chunk_size"] == 64 * 2**20
    assert captured["max_concurrency"] == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("use_localhost", [False, True])
async def test_download_file_uri_with_spaces_to_dir(tmp_path, use_localhost):
    """File initialized with a file:// URI containing percent-encoded spaces should preserve
    unescaped filename when downloaded to a directory.
    """
    local_file = tmp_path / "hello world.txt"
    local_file.write_text("hello spaces")
    file_uri = local_file.as_uri()
    assert "%20" in file_uri
    if use_localhost:
        file_uri = file_uri.replace("file:///", "file://localhost/", 1)
    f = File(path=file_uri)

    async_dir = tmp_path / "async_dir"
    async_dir.mkdir()
    downloaded_async = await f.download(str(async_dir))
    assert Path(downloaded_async) == async_dir / "hello world.txt"
    assert Path(downloaded_async).read_text() == "hello spaces"

    sync_dir = tmp_path / "sync_dir"
    sync_dir.mkdir()
    downloaded_sync = f.download_sync(str(sync_dir))
    assert Path(downloaded_sync) == sync_dir / "hello world.txt"
    assert Path(downloaded_sync).read_text() == "hello spaces"

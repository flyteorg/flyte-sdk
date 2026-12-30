"""
Task checkpointing against Flyte checkpoint object-store prefixes (v2 SDK).

`flyte.Checkpoint` uses `flyte.io.File` for single-object **reads and writes** (download / download_sync,
open / open_sync in `"wb"` mode) so explicit `file://` checkpoint URIs work without calling
`flyte.init` (unlike `flyte.io.File.from_local` / `from_local_sync`, which require initialization).

- **Async tasks:** `await checkpoint.load()`, `await checkpoint.save(...)`.
- **Sync tasks:** `checkpoint.load_sync()`, `checkpoint.save_sync(...)` (same semantics as
  `flyte.io.File.download_sync` / sync uploads — no `flyte.syncify`).

`flyte.models` exposes `flyte.models.CheckpointPaths`, a small value type with the platform
`checkpoint_path` and `prev_checkpoint_path` strings. `flyte.Checkpoint` is the runtime helper
that downloads the newest **blob** into a temp workspace and uploads a new blob to the
task output prefix (including tarball encoding when you save a directory). Load tries this attempt's own
`checkpoint_path` first (left by an earlier run of the same attempt, such as a JobSet restart or a Kueue
readmission) and falls back to `prev_checkpoint_path` (the previous attempt's).

Remote checkpoint URIs are a **single object** (e.g. `.../_flytecheckpoints`). `flyte.Checkpoint.save`
uploads a **file** as-is; a **directory** is stored as a gzip-compressed tar. `flyte.Checkpoint.load`
downloads that object, extracts a tar into `flyte.Checkpoint.path`, or moves a single downloaded file to
`path / "payload"`. `flyte.Checkpoint.load` returns `path / "payload"` when that file exists, else
`flyte.Checkpoint.path` (restored directory tree). For a **single raw blob**, `flyte.Checkpoint.save`
accepts `bytes`; after `flyte.Checkpoint.load`, that blob is available at `checkpoint.path / "payload"`.
"""

from __future__ import annotations

import os
import pathlib
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any, Optional

from flyte._logging import logger

# ``flyte.io``/``flyte.storage`` are imported lazily inside the helpers below.
# Eager top-level imports would drag the DataFrame type transformer (pydantic +
# mashumaro.jsonschema + markdown_it, ~1s cold start) and fsspec/obstore into
# every ``import flyte`` — even for tasks that never touch checkpoints.
# ``shutil``/``tarfile``/``tempfile``/``aiofiles`` are imported lazily for the
# same reason (tarfile in particular drags bz2/lzma/zlib).

CHECKPOINT_CACHE_KEY = "__flyte_sync_checkpoint__"

# Chunk size for streaming a local file into `File.open("wb")` (matches `flyte.io._file`).
_IO_CHUNK = 8 * 1024 * 1024

# Basename under `Checkpoint.path` when the remote checkpoint is a single file (not a tarball).
_PAYLOAD_BASENAME = "payload"


def latest_checkpoint(
    root: pathlib.Path,
    glob_pattern: str = "**/last.ckpt",
    *,
    key: Callable[[pathlib.Path], Any] | None = None,
) -> pathlib.Path | None:
    """
    Return the file under *root* matching *glob_pattern* with the largest `key(path)`, or `None`.

    By default *key* is `lambda p: p.stat().st_mtime` (newest modification time wins). Pass *key* to
    rank matches another way (e.g. parse a step from the filename).

    For example, the Lightning framework would use `**/last.ckpt` under the tree restored by
    `flyte.Checkpoint.load_sync` / `flyte.Checkpoint.load`. Pass a different *glob_pattern* for other
    layouts (e.g. `"**/*.ckpt"`).
    """
    root = pathlib.Path(root)
    if glob_pattern.startswith("**/"):
        matches = list(root.rglob(glob_pattern[3:]))
    else:
        matches = list(root.glob(glob_pattern))
    if not matches:
        return None
    sort_key = key if key is not None else (lambda p: p.stat().st_mtime)
    matches.sort(key=sort_key, reverse=True)
    return matches[0]


def _is_recoverable_checkpoint_load_error(exc: BaseException) -> bool:
    """
    True for missing/empty checkpoint data. Obstore parallel download raises
    `flyte.storage._parallel_reader.DownloadQueueEmpty` inside `asyncio.TaskGroup`,
    which surfaces as `builtins.BaseExceptionGroup` — a plain `except DownloadQueueEmpty`
    does not catch that.
    """
    from flyte.storage._parallel_reader import DownloadQueueEmpty

    if isinstance(exc, (AssertionError, FileNotFoundError, OSError, DownloadQueueEmpty)):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return all(_is_recoverable_checkpoint_load_error(e) for e in exc.exceptions)
    return False


def _clear_directory_contents(directory: pathlib.Path) -> None:
    import shutil

    if not directory.exists():
        return
    for child in directory.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _tar_directory_to_file(source_dir: pathlib.Path, tar_path: pathlib.Path) -> None:
    """Write a gzip-compressed tar of *immediate* children of `source_dir` to `tar_path`."""
    import tarfile

    with tarfile.open(tar_path, "w:gz") as tar:
        for child in sorted(source_dir.iterdir()):
            tar.add(child, arcname=child.name, recursive=True)


def _is_checkpoint_tarball(archive: pathlib.Path) -> bool:
    """
    True if *archive* is a tar to extract rather than a raw payload.

    `tarfile.is_tarfile` reports any data starting with a block of zeros as an empty uncompressed
    archive, so raw bytes such as zero-initialised weights would be "extracted" to nothing. Saved
    directories are gzip tars and a non-empty plain tar starts with a member header, so neither begins
    with a zero block: such data is a raw payload.
    """
    import tarfile

    with open(archive, "rb") as f:
        first_block = f.read(tarfile.BLOCKSIZE)
    if not first_block.strip(b"\x00"):
        return False
    return tarfile.is_tarfile(archive)


def _extract_tarball_or_move(archive: pathlib.Path, dest: pathlib.Path) -> bool:
    """
    Tar archive: extract into `dest`. Single file: rename into `dest / payload` (no extra copy on same FS).
    Returns True if the archive was a tarball, False if it was a single file.
    """
    import shutil
    import tarfile

    if _is_checkpoint_tarball(archive):
        with tarfile.open(archive, "r:*") as tar:
            tar.extractall(path=dest)
        return True
    dest.mkdir(parents=True, exist_ok=True)
    shutil.move(archive, dest / _PAYLOAD_BASENAME)
    return False


def _new_checkpoint_download_temp_path() -> pathlib.Path:
    import tempfile

    fd, tmp_name = tempfile.mkstemp(prefix="flyte-cpdl-", suffix=".bin")
    os.close(fd)
    return pathlib.Path(tmp_name)


def _uri_for_file_io(uri: str) -> str:
    """Strip `file://` so `flyte.io.File` local I/O uses paths the filesystem stack accepts."""
    from flyte.storage._storage import strip_file_header

    return strip_file_header(uri) if uri.startswith("file:") else uri


def _ensure_local_checkpoint_parent(path: str) -> None:
    """Create parent dir when the checkpoint URI is on the local filesystem."""
    from flyte.storage._storage import get_underlying_filesystem

    fs = get_underlying_filesystem(path=path)
    if "file" in fs.protocol:
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)


async def _upload_checkpoint_bytes(data: bytes, dest_uri: str) -> None:
    from flyte.io import File

    path = _uri_for_file_io(dest_uri)
    _ensure_local_checkpoint_parent(path)
    async with File(path=path).open("wb") as fh:
        await fh.write(data)  # type: ignore[union-attr]


def _upload_checkpoint_bytes_sync(data: bytes, dest_uri: str) -> None:
    from flyte.io import File

    path = _uri_for_file_io(dest_uri)
    _ensure_local_checkpoint_parent(path)
    with File(path=path).open_sync("wb") as fh:
        fh.write(data)


async def _upload_checkpoint_file(from_local: str, dest_uri: str) -> None:
    import aiofiles

    from flyte.io import File
    from flyte.storage._storage import strip_file_header

    local = strip_file_header(from_local)
    path = _uri_for_file_io(dest_uri)
    _ensure_local_checkpoint_parent(path)
    async with File(path=path).open("wb") as out:
        async with aiofiles.open(local, "rb") as inp:
            while True:
                chunk = await inp.read(_IO_CHUNK)
                if not chunk:
                    break
                await out.write(chunk)  # type: ignore[union-attr]


def _upload_checkpoint_file_sync(from_local: str, dest_uri: str) -> None:
    import shutil

    from flyte.io import File
    from flyte.storage._storage import strip_file_header

    local = strip_file_header(from_local)
    path = _uri_for_file_io(dest_uri)
    _ensure_local_checkpoint_parent(path)
    with File(path=path).open_sync("wb") as out:
        with open(local, "rb") as inp:
            shutil.copyfileobj(inp, out)


class BaseCheckpoint(ABC):
    """
    Base type for task checkpoint helpers. Subclasses load prior checkpoint data (this attempt's own
    `checkpoint_path` if an earlier run of the attempt saved one, else `prev_checkpoint`) into a local
    workspace and upload new state to `checkpoint_path`.
    """

    @property
    @abstractmethod
    def path(self) -> pathlib.Path:
        """Local directory for reading and writing checkpoint files (your format)."""

    @abstractmethod
    def prev_exists(self) -> bool:
        """Whether the runtime provided a previous-checkpoint prefix (retry / resume)."""

    @abstractmethod
    async def load(self) -> Optional[pathlib.Path]:
        """Load checkpoint data from the remote source (async)."""

    @abstractmethod
    async def save(self, data: pathlib.Path | str | bytes) -> None:
        """Save checkpoint data to the remote destination (async)."""

    @abstractmethod
    def load_sync(self) -> Optional[pathlib.Path]:
        """Load checkpoint data from the remote source (sync task code)."""

    @abstractmethod
    def save_sync(self, data: pathlib.Path | str | bytes) -> None:
        """Save checkpoint data to the remote destination (sync task code)."""


class Checkpoint(BaseCheckpoint):
    """
    Checkpoint helper using `flyte.io.File` for all checkpoint blob I/O (load/save, async and sync).
    Remote paths are a **single object**.

    In async tasks use `flyte.Checkpoint.load` and `flyte.Checkpoint.save`. In ordinary `def` tasks use
    `flyte.Checkpoint.load_sync` and `flyte.Checkpoint.save_sync`.

    Saving a **directory** uploads a gzip tar of its top-level entries; saving a **file** or **bytes** uploads
    that payload directly. After `flyte.Checkpoint.load` / `flyte.Checkpoint.load_sync`, a non-tar remote object
    appears as `path / "payload"` and those methods return that path. Tarball checkpoints unpack under
    `flyte.Checkpoint.path`;
    they return `flyte.Checkpoint.path` so callers can scan the restored tree (e.g. `pathlib.Path.rglob`).
    """

    def __init__(self, checkpoint_dest: str, checkpoint_src: str | None = None):
        import tempfile

        self._checkpoint_dest = checkpoint_dest
        self._checkpoint_src: str | None = None
        if checkpoint_src is not None and (src := checkpoint_src.strip().strip('"')) != "":
            self._checkpoint_src = src
        # Temp workspace: extracted checkpoint tree and single-file `payload` live under this directory.
        self._td = tempfile.TemporaryDirectory(prefix="flyte-cp-")
        self._restored = False
        self._is_tarball = False
        self._had_remote_prev = False

    def __del__(self) -> None:
        td = getattr(self, "_td", None)
        if td is not None:
            td.cleanup()

    @property
    def remote_destination(self) -> str:
        """Object-store prefix where `flyte.Checkpoint.save` writes."""
        return self._checkpoint_dest

    @property
    def remote_source(self) -> Optional[str]:
        """Object-store prefix for the previous attempt's checkpoint, if any.

        `flyte.Checkpoint.load` reads it only when `flyte.Checkpoint.remote_destination` holds no checkpoint.
        """
        return self._checkpoint_src

    @property
    def path(self) -> pathlib.Path:
        """
        Local directory for reading checkpoint files.
        """
        p = pathlib.Path(self._td.name)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def _payload_path(self) -> pathlib.Path:
        return self.path / _PAYLOAD_BASENAME

    def prev_exists(self) -> bool:
        return self._checkpoint_src is not None

    def _load_return_path(self, is_tarball: bool = False) -> Optional[pathlib.Path]:
        """Value returned from `flyte.Checkpoint.load` after a successful download (see class docstring)."""
        if not self._had_remote_prev:
            return None
        # Directory archives unpack under path; only single-file checkpoints use path / "payload".
        if is_tarball:
            return self.path
        return self._payload_path

    async def _with_prev_download(
        self,
        prev_uri: str,
        fetch: Callable[[pathlib.Path], Awaitable[None]],
    ) -> bool:
        """Clear workspace, run async *fetch* into a temp file, ingest tarball or payload. Returns is_tarball."""
        download_path = _new_checkpoint_download_temp_path()
        is_tarball = False
        try:
            _clear_directory_contents(self.path)
            self.path.mkdir(parents=True, exist_ok=True)
            await fetch(download_path)
            if download_path.stat().st_size == 0:
                self._had_remote_prev = False
            else:
                is_tarball = _extract_tarball_or_move(download_path, self.path)
                self._had_remote_prev = True
        except BaseException as e:
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            if not _is_recoverable_checkpoint_load_error(e):
                raise
            logger.debug("Checkpoint load skipped or failed for %s: %s", prev_uri, e)
            self._had_remote_prev = False
        finally:
            download_path.unlink(missing_ok=True)
        return is_tarball

    def _with_prev_download_sync(self, prev_uri: str, fetch: Callable[[pathlib.Path], None]) -> bool:
        """Sync variant of `Checkpoint._with_prev_download`."""
        download_path = _new_checkpoint_download_temp_path()
        is_tarball = False
        try:
            _clear_directory_contents(self.path)
            self.path.mkdir(parents=True, exist_ok=True)
            fetch(download_path)
            if download_path.stat().st_size == 0:
                self._had_remote_prev = False
            else:
                is_tarball = _extract_tarball_or_move(download_path, self.path)
                self._had_remote_prev = True
        except BaseException as e:
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            if not _is_recoverable_checkpoint_load_error(e):
                raise
            logger.debug("Checkpoint load skipped or failed for %s: %s", prev_uri, e)
            self._had_remote_prev = False
        finally:
            download_path.unlink(missing_ok=True)
        return is_tarball

    def _load_sources(self) -> list[str]:
        """Remote URIs to load from, newest first: this attempt's own checkpoint, then the previous attempt's.

        The own checkpoint prefix is scoped to the attempt, so it is empty on a fresh attempt and only holds data
        when the same attempt runs again: a JobSet whole-set restart, or a gang Kueue preempted and readmitted
        (which leaves `JOBSET_RESTART_ATTEMPT` unchanged). That data is then the newest state.
        """
        dest = str(self._checkpoint_dest)
        sources = [dest]
        if self._checkpoint_src is not None and self._checkpoint_src != dest:
            sources.append(self._checkpoint_src)
        return sources

    def _log_loaded(self, uri: str) -> None:
        if uri == str(self._checkpoint_dest):
            logger.info("Resumed from this attempt's checkpoint %s", uri)
        else:
            logger.info("Resumed from the previous attempt's checkpoint %s", uri)

    async def load(self) -> Optional[pathlib.Path]:
        if self._restored:
            return self._load_return_path(is_tarball=self._is_tarball)

        from flyte.io import File

        is_tarball = False
        for uri in self._load_sources():

            async def _fetch(dp: pathlib.Path, uri: str = uri) -> None:
                await File(path=_uri_for_file_io(uri)).download(dp)

            is_tarball = await self._with_prev_download(uri, _fetch)
            if self._had_remote_prev:
                self._log_loaded(uri)
                break
        self._restored = True
        self._is_tarball = is_tarball
        return self._load_return_path(is_tarball=is_tarball)

    def load_sync(self) -> Optional[pathlib.Path]:
        if self._restored:
            return self._load_return_path(is_tarball=self._is_tarball)

        from flyte.io import File

        is_tarball = False
        for uri in self._load_sources():

            def _fetch(dp: pathlib.Path, uri: str = uri) -> None:
                File(path=_uri_for_file_io(uri)).download_sync(dp)

            is_tarball = self._with_prev_download_sync(uri, _fetch)
            if self._had_remote_prev:
                self._log_loaded(uri)
                break
        self._restored = True
        self._is_tarball = is_tarball
        return self._load_return_path(is_tarball=is_tarball)

    async def _save_directory_as_tarball(self, src: pathlib.Path) -> None:
        import tempfile

        fd, tmp_name = tempfile.mkstemp(prefix="flyte-cptar-", suffix=".tar.gz")
        os.close(fd)
        tar_path = pathlib.Path(tmp_name)
        try:
            _tar_directory_to_file(src, tar_path)
            await _upload_checkpoint_file(str(tar_path), self._checkpoint_dest)
        finally:
            tar_path.unlink(missing_ok=True)

    def _save_directory_as_tarball_sync(self, src: pathlib.Path) -> None:
        import tempfile

        fd, tmp_name = tempfile.mkstemp(prefix="flyte-cptar-", suffix=".tar.gz")
        os.close(fd)
        tar_path = pathlib.Path(tmp_name)
        try:
            _tar_directory_to_file(src, tar_path)
            _upload_checkpoint_file_sync(str(tar_path), self._checkpoint_dest)
        finally:
            tar_path.unlink(missing_ok=True)

    async def _save_local_path(self, src: pathlib.Path) -> None:
        if src.is_dir():
            await self._save_directory_as_tarball(src)
        else:
            await _upload_checkpoint_file(str(src), self._checkpoint_dest)

    def _save_local_path_sync(self, src: pathlib.Path) -> None:
        if src.is_dir():
            self._save_directory_as_tarball_sync(src)
        else:
            _upload_checkpoint_file_sync(str(src), self._checkpoint_dest)

    async def save(self, data: pathlib.Path | str | bytes) -> None:
        if isinstance(data, bytes):
            await _upload_checkpoint_bytes(data, self._checkpoint_dest)
            return

        src = pathlib.Path(data) if isinstance(data, str) else data
        if not src.exists():
            raise FileNotFoundError(f"Checkpoint source path does not exist: {src}")
        await self._save_local_path(src)

    def save_sync(self, data: pathlib.Path | str | bytes) -> None:
        if isinstance(data, bytes):
            _upload_checkpoint_bytes_sync(data, self._checkpoint_dest)
            return

        src = pathlib.Path(data) if isinstance(data, str) else data
        if not src.exists():
            raise FileNotFoundError(f"Checkpoint source path does not exist: {src}")
        self._save_local_path_sync(src)

"""
fsspec filesystem backed by Redis, for `redis://` paths.

This lets flyte store run metadata (inputs.pb / outputs.pb / error.pb) in Redis instead of an
object store, purely path-based: any flyte.storage operation on a `redis://host:port/some/key`
path is routed here by fsspec. Registration happens lazily through the `fsspec.specs` entry
point declared in this plugin's pyproject.toml, so nothing is imported (and redis is not required)
until a `redis://` path is actually used.

Path model
----------
`redis://[user:password@]host[:port]/key/path`

The netloc identifies the Redis server (db 0); everything after it is the key, verbatim
(e.g. `flyte/runs/r1/a0/0/inputs.pb`). Each "file" is a single Redis string value.
Directories are emulated as key prefixes — they exist iff at least one key lives under them.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from typing import Any
from urllib.parse import urlparse

from fsspec.asyn import AbstractAsyncStreamedFile, AsyncFileSystem
from fsspec.utils import stringify_path

__all__ = ["RedisFileSystem", "RedisStreamedFile"]

DEFAULT_MAX_CONNECTIONS = 16
"""Connections a filesystem opens to one Redis server from one event loop, unless configured."""

DEFAULT_POOL_TIMEOUT = 60.0
"""Seconds a read or write waits for a free connection before it fails, unless configured."""

MAX_CONNECTIONS_ENV = "FLYTE_REDIS_MAX_CONNECTIONS"
POOL_TIMEOUT_ENV = "FLYTE_REDIS_POOL_TIMEOUT"

SCAN_COUNT = 1000
"""Keys Redis examines per SCAN step. SCAN walks the whole keyspace to find a prefix, so a larger
step means fewer round trips when a path has no keys under it (e.g. an exists() check that misses)."""


def _from_env(name: str, default: float, cast) -> Any:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        parsed = cast(value)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return parsed


def _write_local_file(lpath, data: bytes) -> None:
    parent = os.path.dirname(lpath)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(lpath, "wb") as f:
        f.write(data)


def _read_local_file(lpath) -> bytes | None:
    if os.path.isdir(lpath):
        return None
    with open(lpath, "rb") as f:
        return f.read()


class RedisFileSystem(AsyncFileSystem):
    """
    Maps fsspec file semantics onto Redis string keys. Values are bound by Redis's 512 MiB string
    limit, which is far beyond any flyte metadata document; raw data should stay in an object store.
    """

    protocol = "redis"

    def __init__(
        self,
        client_factory=None,
        max_connections: int | None = None,
        pool_timeout: float | None = None,
        **storage_options,
    ):
        """Create the filesystem, optionally with a custom Redis client factory.

        Each Redis server gets a blocking connection pool: when all `max_connections` connections
        are busy, a read or write waits for one to be released (up to `pool_timeout` seconds)
        instead of failing. A process that runs many tasks at once, such as a reusable environment
        with high concurrency, therefore shares a bounded number of connections.

        Args:
            client_factory: Optional callable `(netloc: str) -> redis.asyncio.Redis`,
                primarily for testing (e.g. fakeredis). When given, the pool settings are not used.
            max_connections: Connections opened to one server per event loop. Defaults to the
                `FLYTE_REDIS_MAX_CONNECTIONS` environment variable, else 16.
            pool_timeout: Seconds to wait for a free connection before raising
                `redis.exceptions.ConnectionError`. Defaults to the `FLYTE_REDIS_POOL_TIMEOUT`
                environment variable, else 60.
        """
        super().__init__(**storage_options)
        self._client_factory = client_factory
        self._max_connections = (
            max_connections
            if max_connections is not None
            else _from_env(MAX_CONNECTIONS_ENV, DEFAULT_MAX_CONNECTIONS, int)
        )
        self._pool_timeout = (
            pool_timeout if pool_timeout is not None else _from_env(POOL_TIMEOUT_ENV, DEFAULT_POOL_TIMEOUT, float)
        )
        # Redis asyncio clients bind connections to the event loop they are first used on. fsspec
        # may drive this filesystem both from the caller's loop (await fs._info(...)) and from its
        # own dedicated IO-loop thread (sync mirrors), so cache one client per (loop, netloc).
        # Keyed by the loop object, not id(loop): a new loop can reuse a closed loop's id.
        self._clients: dict[asyncio.AbstractEventLoop, dict[str, Any]] = {}
        # Per loop, a suspended async generator that closes the loop's clients when the loop shuts
        # down (asyncio.run finalizes async generators while the loop still runs).
        self._closers: dict[asyncio.AbstractEventLoop, Any] = {}

    # Paths stay fully qualified (like HTTPFileSystem) because fsspec constructs this filesystem
    # without the path, so the server address must travel inside each path.
    @classmethod
    def _strip_protocol(cls, path):
        return stringify_path(path).rstrip("/")

    def unstrip_protocol(self, name: str) -> str:
        return name

    @staticmethod
    def _split_url(path: str) -> tuple[str, str]:
        """Split a redis URL into (netloc, key)."""
        parsed = urlparse(stringify_path(path))
        if parsed.scheme and parsed.scheme != "redis":
            raise ValueError(f"Not a redis path: {path}")
        return parsed.netloc, parsed.path.lstrip("/")

    def _make_client(self, netloc: str):
        if self._client_factory is not None:
            return self._client_factory(netloc)
        import redis.asyncio as aioredis

        # A blocking pool makes callers wait for a free connection. The default pool would instead
        # raise MaxConnectionsError once it is full, and redis-py 8 caps it at 100 connections.
        pool = aioredis.BlockingConnectionPool.from_url(
            f"redis://{netloc}",
            max_connections=self._max_connections,
            timeout=self._pool_timeout,
        )
        return aioredis.Redis(connection_pool=pool)

    def _client(self, netloc: str):
        loop = asyncio.get_running_loop()
        clients = self._clients.get(loop)
        if clients is None:
            self._drop_closed_loops()
            clients = self._clients[loop] = {}
            self._close_at_loop_shutdown(loop, clients)
        client = clients.get(netloc)
        if client is None:
            client = clients[netloc] = self._make_client(netloc)
        return client

    def _drop_closed_loops(self):
        """Forget clients of loops that closed without asyncio.run's shutdown steps.

        Their connections can't be closed on a closed loop, but once nothing holds the clients the
        garbage collector closes the sockets.
        """
        # list() copies the keys at once; fsspec's IO-loop thread can add a loop at the same time.
        for loop in [loop for loop in list(self._clients) if loop.is_closed()]:
            self._clients.pop(loop, None)
            self._closers.pop(loop, None)

    def _close_at_loop_shutdown(self, loop, clients: dict):
        async def closer():
            try:
                yield
            finally:
                for client in list(clients.values()):
                    with contextlib.suppress(Exception):
                        await client.aclose()
                    with contextlib.suppress(Exception):
                        await client.connection_pool.disconnect()
                clients.clear()
                if self._clients.get(loop) is clients:
                    self._clients.pop(loop, None)
                self._closers.pop(loop, None)

        if sys.get_asyncgen_hooks().finalizer is None:
            # Not an asyncio loop that finalizes async generators: nothing would run the closer, so
            # rely on _drop_closed_loops instead.
            return

        agen = closer()
        # Starting the generator on the running loop registers it with the loop, whose
        # shutdown_asyncgens() (run by asyncio.run before it closes the loop) then runs `finally`.
        # It yields at once, so one synchronous step starts it.
        step = agen.asend(None)
        try:
            step.send(None)
        except StopIteration:
            pass
        self._closers[loop] = agen

    def _resolve(self, path: str):
        """Return (client, key) for a redis path."""
        netloc, key = self._split_url(path)
        return self._client(netloc), key

    async def _pipe_file(self, path, value, **kwargs):
        client, key = self._resolve(path)
        await client.set(key, bytes(value))

    async def _cat_file(self, path, start=None, end=None, **kwargs):
        client, key = self._resolve(path)
        if start is None and end is None:
            data = await client.get(key)
            if data is None:
                raise FileNotFoundError(path)
            return data

        exists, size = await self._exists_and_size(client, key)
        if not exists:
            raise FileNotFoundError(path)
        start = 0 if start is None else (start + size if start < 0 else start)
        end = size if end is None else (end + size if end < 0 else min(end, size))
        if end <= start:
            return b""
        # GETRANGE is end-inclusive, fsspec ranges are end-exclusive
        return await client.getrange(key, start, end - 1)

    @staticmethod
    async def _exists_and_size(client, key) -> tuple[bool, int]:
        """EXISTS and STRLEN in one round trip (STRLEN alone can't tell a missing key from b"")."""
        pipe = client.pipeline(transaction=True)
        pipe.exists(key)
        pipe.strlen(key)
        exists, size = await pipe.execute()
        return bool(exists), size

    async def _info(self, path, **kwargs):
        client, key = self._resolve(path)
        path = self._strip_protocol(path)
        if key:
            exists, size = await self._exists_and_size(client, key)
            if exists:
                return {"name": path, "size": size, "type": "file"}
        pattern = f"{key}/*" if key else "*"
        async for _ in client.scan_iter(match=pattern, count=SCAN_COUNT):
            return {"name": path, "size": 0, "type": "directory"}
        raise FileNotFoundError(path)

    async def _ls(self, path, detail=True, **kwargs):
        client, key = self._resolve(path)
        netloc, _ = self._split_url(path)
        prefix = f"{key}/" if key else ""
        base = f"redis://{netloc}/"
        infos: dict[str, dict] = {}

        if key and await client.exists(key):
            name = base + key
            infos[name] = {"name": name, "size": await client.strlen(key), "type": "file"}

        async for raw in client.scan_iter(match=f"{prefix}*", count=SCAN_COUNT):
            child_key = raw.decode() if isinstance(raw, bytes) else raw
            remainder = child_key[len(prefix) :]
            child = remainder.split("/", 1)[0]
            name = base + prefix + child
            if "/" in remainder:
                infos.setdefault(name, {"name": name, "size": 0, "type": "directory"})
            else:
                infos[name] = {"name": name, "size": await client.strlen(child_key), "type": "file"}

        if not infos:
            raise FileNotFoundError(path)
        out = sorted(infos.values(), key=lambda i: i["name"])
        return out if detail else [i["name"] for i in out]

    async def _rm_file(self, path, **kwargs):
        client, key = self._resolve(path)
        if not await client.delete(key):
            raise FileNotFoundError(path)

    async def _get_file(self, rpath, lpath, **kwargs):
        client, key = self._resolve(rpath)
        data = await client.get(key)
        if data is None:
            if await self._isdir(rpath):
                await asyncio.to_thread(os.makedirs, lpath, exist_ok=True)
                return
            raise FileNotFoundError(rpath)
        await asyncio.to_thread(_write_local_file, lpath, data)

    async def _put_file(self, lpath, rpath, **kwargs):
        data = await asyncio.to_thread(_read_local_file, lpath)
        if data is None:  # directory placeholder; nothing to store
            return
        await self._pipe_file(rpath, data)

    async def open_async(self, path, mode="rb", **kwargs):
        if "b" not in mode:
            raise ValueError("Only binary modes are supported")
        if mode == "rb":
            # One round trip reads the first block, so a small value (all flyte metadata) needs no
            # further call. Larger values stream the rest with GETRANGE.
            block_size = kwargs.get("block_size")
            head_size = block_size if isinstance(block_size, int) and block_size > 0 else self.blocksize
            client, key = self._resolve(path)
            pipe = client.pipeline(transaction=True)
            pipe.exists(key)
            pipe.getrange(key, 0, head_size - 1)
            exists, head = await pipe.execute()
            if not exists:
                if await self._isdir(path):
                    raise IsADirectoryError(path)
                raise FileNotFoundError(path)
            size = len(head) if len(head) < head_size else await client.strlen(key)
            f = RedisStreamedFile(self, path, mode, size=size, **kwargs)
            f._head = head
            return f
        if mode in ("wb", "ab"):
            return RedisStreamedFile(self, path, mode, **kwargs)
        raise NotImplementedError(f"Unsupported mode: {mode}")


class RedisStreamedFile(AbstractAsyncStreamedFile):
    """
    Reads serve the first block fetched by `open_async` and stream the rest with GETRANGE. Writes
    send the first chunk with SET (one command, which replaces any old value at once) and later
    chunks with APPEND, so a value larger than one flush buffer is never held in memory at once.
    """

    _head: bytes = b""

    async def _fetch_range(self, start, end):
        end = min(end, self.size)
        if start >= end:
            return b""
        if end <= len(self._head):
            return self._head[start:end]
        client, key = self.fs._resolve(self.path)
        # GETRANGE is end-inclusive, fsspec ranges are end-exclusive
        return await client.getrange(key, start, end - 1)

    async def _upload_chunk(self, final=False):
        client, key = self.fs._resolve(self.path)
        data = self.buffer.getvalue()
        if self.mode == "wb" and self.offset == 0:
            # First chunk; with final=True also the only one. b"" still creates the key, e.g. for
            # an empty serialized LiteralMap.
            await client.set(key, data)
        elif data or self.offset == 0:
            # APPEND creates a missing key, also with b"" (an empty file opened with "ab"), and
            # leaves an existing value as it is.
            await client.append(key, data)
        return True

"""Round trips and commands per operation, and the lifetime of the per-loop clients.

Each round trip to Redis costs a network wait (about 0.5 ms from a task pod in-cluster), and the
commands in one task run one after the other, so these tests pin how many round trips the common
flyte metadata paths make.
"""

import asyncio
import gc
import typing

import fakeredis
import flyte.storage as storage
import fsspec
import pytest
import redis.asyncio.client

from flyteplugins.redis.fs import RedisFileSystem

BASE = "redis://localhost:6379"


class Recorder:
    """Records each round trip: a single command name, or a tuple of a pipeline's command names."""

    def __init__(self):
        self.trips: list = []

    def clear(self):
        self.trips.clear()

    @property
    def commands(self) -> list[str]:
        out = []
        for trip in self.trips:
            out.extend(trip if isinstance(trip, tuple) else [trip])
        return out


@pytest.fixture
def rec(monkeypatch):
    server = fakeredis.FakeServer()
    recorder = Recorder()

    original_execute_command = fakeredis.FakeAsyncRedis.execute_command
    original_pipeline_execute = redis.asyncio.client.Pipeline.execute

    async def execute_command(self, *args, **options):
        recorder.trips.append(str(args[0]).upper())
        return await original_execute_command(self, *args, **options)

    async def pipeline_execute(self, *args, **kwargs):
        recorder.trips.append(tuple(str(c[0][0]).upper() for c in self.command_stack))
        return await original_pipeline_execute(self, *args, **kwargs)

    monkeypatch.setattr(fakeredis.FakeAsyncRedis, "execute_command", execute_command)
    monkeypatch.setattr(redis.asyncio.client.Pipeline, "execute", pipeline_execute)
    monkeypatch.setattr(RedisFileSystem, "_make_client", lambda self, netloc: fakeredis.FakeAsyncRedis(server=server))
    fsspec.register_implementation("redis", RedisFileSystem, clobber=True)
    RedisFileSystem.clear_instance_cache()
    yield recorder
    RedisFileSystem.clear_instance_cache()


@pytest.mark.asyncio
async def test_small_read_is_one_round_trip(rec):
    path = f"{BASE}/runs/r1/a0/inputs.pb"
    await storage.put_stream(b"inputs", to_path=path)
    rec.clear()

    data = b"".join([chunk async for chunk in storage.get_stream(path=path)])

    assert data == b"inputs"
    assert len(rec.trips) == 1, rec.trips


@pytest.mark.asyncio
async def test_large_read_streams_in_ranges(rec):
    path = f"{BASE}/big.bin"
    payload = bytes(range(256)) * 4  # 1,024 bytes
    await storage.put_stream(payload, to_path=path)

    chunks = [chunk async for chunk in storage.get_stream(path=path, chunk_size=100)]

    assert b"".join(chunks) == payload


@pytest.mark.asyncio
async def test_read_of_value_exactly_one_block(rec):
    path = f"{BASE}/exact.bin"
    await storage.put_stream(b"x" * 64, to_path=path)
    assert b"".join([c async for c in storage.get_stream(path=path, chunk_size=64)]) == b"x" * 64


@pytest.mark.asyncio
async def test_read_missing_and_directory(rec):
    fs = fsspec.filesystem("redis")
    await fs._pipe_file(f"{BASE}/dir/child.pb", b"1")
    with pytest.raises(FileNotFoundError):
        await fs.open_async(f"{BASE}/nope.pb", "rb")
    with pytest.raises(IsADirectoryError):
        await fs.open_async(f"{BASE}/dir", "rb")


@pytest.mark.asyncio
async def test_small_write_is_one_set(rec):
    await storage.put_stream(b"outputs", to_path=f"{BASE}/runs/r1/a0/0/outputs.pb")

    assert rec.commands == ["SET"]


@pytest.mark.asyncio
async def test_write_replaces_a_longer_old_value_without_delete(rec):
    fs = fsspec.filesystem("redis")
    path = f"{BASE}/w.bin"
    await fs._pipe_file(path, b"an old value that is longer")
    rec.clear()

    f = await fs.open_async(path, "wb", block_size=4)
    await f.write(b"new!")
    await f.write(b"data")
    await f.close()

    assert await fs._cat_file(path) == b"new!data"
    assert "DEL" not in rec.commands
    assert rec.commands[0] == "SET"


@pytest.mark.asyncio
async def test_empty_write_creates_empty_value(rec):
    fs = fsspec.filesystem("redis")
    path = f"{BASE}/empty.pb"
    await fs._pipe_file(path, b"old")
    await storage.put_stream(b"", to_path=path)
    assert await fs._cat_file(path) == b""


@pytest.mark.asyncio
async def test_empty_append_keeps_existing_value(rec):
    fs = fsspec.filesystem("redis")
    path = f"{BASE}/log.txt"
    await fs._pipe_file(path, b"keep me")

    f = await fs.open_async(path, "ab")
    await f.close()

    assert await fs._cat_file(path) == b"keep me"


@pytest.mark.asyncio
async def test_append_adds_to_existing_value(rec):
    fs = fsspec.filesystem("redis")
    path = f"{BASE}/log2.txt"
    await fs._pipe_file(path, b"one,")
    f = await fs.open_async(path, "ab")
    await f.write(b"two")
    await f.close()
    assert await fs._cat_file(path) == b"one,two"


@pytest.mark.asyncio
async def test_missing_file_check_scans_in_large_steps(rec):
    fs = fsspec.filesystem("redis")
    client, _ = fs._resolve(f"{BASE}/x")
    await client.mset({f"runs/r{i}/inputs.pb": b"1" for i in range(5000)})
    rec.clear()

    assert not await storage.exists(f"{BASE}/runs/r1/a0/0/error.pb")

    scans = [c for c in rec.commands if c == "SCAN"]
    assert 0 < len(scans) <= 6, len(scans)


@pytest.mark.asyncio
async def test_file_info_is_one_round_trip(rec):
    fs = fsspec.filesystem("redis")
    await fs._pipe_file(f"{BASE}/i.pb", b"abc")
    rec.clear()

    info = await fs._info(f"{BASE}/i.pb")

    assert info["size"] == 3 and info["type"] == "file"
    assert len(rec.trips) == 1, rec.trips


class _ClosableClient:
    """Wraps a fakeredis client and records whether it was closed, and on which loop."""

    closed: typing.ClassVar[list] = []

    def __init__(self, server):
        self._inner = fakeredis.FakeAsyncRedis(server=server)
        self.connection_pool = self._inner.connection_pool

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def aclose(self, *args, **kwargs):
        _ClosableClient.closed.append(asyncio.get_running_loop().is_running())
        await self._inner.aclose()


def test_clients_are_closed_when_asyncio_run_ends():
    server = fakeredis.FakeServer()
    _ClosableClient.closed = []
    fs = RedisFileSystem(client_factory=lambda netloc: _ClosableClient(server), skip_instance_cache=True)

    async def use():
        await fs._pipe_file(f"{BASE}/k", b"v")
        assert await fs._cat_file(f"{BASE}/k") == b"v"

    for _ in range(3):
        asyncio.run(use())

    assert _ClosableClient.closed == [True, True, True]
    assert fs._clients == {}


def test_clients_of_a_closed_loop_are_dropped():
    server = fakeredis.FakeServer()
    fs = RedisFileSystem(
        client_factory=lambda netloc: fakeredis.FakeAsyncRedis(server=server), skip_instance_cache=True
    )

    async def use():
        await fs._pipe_file(f"{BASE}/k", b"v")

    # A loop closed without asyncio.run's shutdown steps never runs the shutdown hook.
    loop = asyncio.new_event_loop()
    loop.run_until_complete(use())
    loop.close()
    assert loop in fs._clients

    asyncio.run(use())

    assert loop not in fs._clients
    del loop
    gc.collect()


def test_each_loop_gets_its_own_client():
    server = fakeredis.FakeServer()
    made = []

    def factory(netloc):
        made.append(netloc)
        return fakeredis.FakeAsyncRedis(server=server)

    fs = RedisFileSystem(client_factory=factory, skip_instance_cache=True)

    async def use():
        await fs._pipe_file(f"{BASE}/k", b"v")
        await fs._cat_file(f"{BASE}/k")

    asyncio.run(use())
    asyncio.run(use())

    assert made == ["localhost:6379", "localhost:6379"]

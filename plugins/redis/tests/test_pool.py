"""
Connection-pool behaviour of the client the filesystem builds itself (no `client_factory`).

These tests keep redis-py's own connection pool and swap only the connection class for fakeredis's,
so the pool's limits apply exactly as they would against a real server. Each reply is delayed a
little, as a network round trip would be, so concurrent operations really do hold connections at the
same time.
"""

import asyncio

import fakeredis
import pytest
import redis.asyncio.connection as redis_connection
from fakeredis.aioredis import FakeAsyncRedisConnection

from flyteplugins.redis.fs import DEFAULT_MAX_CONNECTIONS, RedisFileSystem

NETLOC = "localhost:6379"
BASE = f"redis://{NETLOC}"


class _SlowConnection(FakeAsyncRedisConnection):
    """A fakeredis connection whose replies take a round trip to arrive."""

    opened = 0

    async def connect(self, *args, **kwargs):
        if not self.is_connected:
            type(self).opened += 1
        return await super().connect(*args, **kwargs)

    async def read_response(self, *args, **kwargs):
        await asyncio.sleep(0.01)
        return await super().read_response(*args, **kwargs)


@pytest.fixture
def server(monkeypatch):
    """Make every pool built from a redis:// URL open fakeredis connections to one in-memory server."""
    server = fakeredis.FakeServer()
    parse_url = redis_connection.parse_url

    def fake_parse_url(url):
        options = parse_url(url)
        options["connection_class"] = _SlowConnection
        options["server"] = server
        return options

    monkeypatch.setattr(redis_connection, "parse_url", fake_parse_url)
    monkeypatch.setattr(_SlowConnection, "opened", 0)
    return server


async def _round_trips(fs: RedisFileSystem, n: int) -> None:
    async def one(i: int) -> None:
        path = f"{BASE}/runs/r1/a{i}/outputs.pb"
        await fs._pipe_file(path, f"value-{i}".encode())
        assert await fs._cat_file(path) == f"value-{i}".encode()

    await asyncio.gather(*(one(i) for i in range(n)))


@pytest.mark.asyncio
async def test_more_concurrent_operations_than_connections_wait(server):
    # More concurrent reads and writes than the pool has connections: callers must wait for a free
    # connection, not fail. With redis-py 8's default pool (100 connections) this raised
    # MaxConnectionsError. The plugin now defaults to 16 and makes callers wait.
    fs = RedisFileSystem(skip_instance_cache=True)
    await _round_trips(fs, 300)

    pool = fs._client(NETLOC).connection_pool
    assert isinstance(pool, redis_connection.BlockingConnectionPool)
    assert pool.max_connections == DEFAULT_MAX_CONNECTIONS == 16


@pytest.mark.asyncio
async def test_pool_never_exceeds_max_connections(server):
    fs = RedisFileSystem(max_connections=5, skip_instance_cache=True)
    await _round_trips(fs, 50)

    assert 0 < _SlowConnection.opened <= 5


@pytest.mark.asyncio
async def test_pool_settings_from_environment(server, monkeypatch):
    monkeypatch.setenv("FLYTE_REDIS_MAX_CONNECTIONS", "7")
    monkeypatch.setenv("FLYTE_REDIS_POOL_TIMEOUT", "2.5")
    fs = RedisFileSystem(skip_instance_cache=True)
    await fs._pipe_file(f"{BASE}/k", b"v")

    pool = fs._client(NETLOC).connection_pool
    assert pool.max_connections == 7
    assert pool.timeout == 2.5


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_invalid_pool_setting_from_environment(monkeypatch, value):
    monkeypatch.setenv("FLYTE_REDIS_MAX_CONNECTIONS", value)
    with pytest.raises(ValueError, match="FLYTE_REDIS_MAX_CONNECTIONS"):
        RedisFileSystem(skip_instance_cache=True)


@pytest.mark.asyncio
async def test_credentials_in_the_url_reach_the_pool(server):
    fs = RedisFileSystem(skip_instance_cache=True)
    fs._client("user:s3cret@localhost:6379")
    pool = fs._clients[("user:s3cret@localhost:6379", id(asyncio.get_running_loop()))].connection_pool
    assert pool.connection_kwargs["username"] == "user"
    assert pool.connection_kwargs["password"] == "s3cret"

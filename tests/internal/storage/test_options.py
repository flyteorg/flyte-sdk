"""flyte.storage.get_storage_options: Flyte's settings, for libraries with a client of their own."""

import datetime
import os

import pytest
from obstore.store import from_url

import flyte.storage as storage
from flyte.storage import _options

HOUR = datetime.timedelta(hours=1)


@pytest.fixture(autouse=True)
def _no_settings(monkeypatch):
    """Neither this machine's settings nor those another test gave flyte.init."""
    for name in list(os.environ):
        if name.startswith(("AWS_", "FLYTE_AWS_", "AZURE_", "FLYTE_AZURE_", "FLYTE_STORAGE_")):
            monkeypatch.delenv(name)
    monkeypatch.setattr("flyte.storage._storage.get_storage", lambda: None)


def _configured(monkeypatch, config):
    monkeypatch.setattr("flyte.storage._storage.get_storage", lambda: config)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/tmp/a", "a/b", "file:///tmp/a", "https://example.com/a"])
async def test_nothing_for_a_path_without_a_store(path):
    assert await storage.get_storage_options(path) == storage.StorageOptions({}, None)


@pytest.mark.asyncio
async def test_s3_from_init(monkeypatch):
    config = storage.S3(
        endpoint="http://minio:9000",
        access_key_id="id",
        secret_access_key="secret",
        region="eu-west-1",
        addressing_style="virtual",
    )
    _configured(monkeypatch, config)
    found = await storage.get_storage_options("s3://bucket/key")
    assert found.options == {
        "endpoint": "http://minio:9000",
        "access_key_id": "id",
        "secret_access_key": "secret",
        "region": "eu-west-1",
        "virtual_hosted_style_request": "true",
        "allow_http": "true",
    }
    assert found.expires_at is None
    assert "secret" not in repr(found)


@pytest.mark.asyncio
async def test_s3_from_the_environment(monkeypatch):
    monkeypatch.setenv("FLYTE_AWS_ACCESS_KEY_ID", "id")
    monkeypatch.setenv("FLYTE_AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("FLYTE_AWS_SESSION_TOKEN", "token")
    monkeypatch.setenv("FLYTE_AWS_S3_ADDRESSING_STYLE", "path")
    found = await storage.get_storage_options("s3://bucket/key")
    assert found.options == {
        "access_key_id": "id",
        "secret_access_key": "secret",
        "session_token": "token",
        "virtual_hosted_style_request": "false",
        "allow_http": "true",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [None, "token"])
async def test_an_aws_profile(monkeypatch, token):
    """Its key expires only if it is a temporary one, whatever the provider says about looking again."""
    until = datetime.datetime.now(datetime.timezone.utc) + HOUR

    class Provider:
        def __init__(self):
            self.config = {"region": "us-west-2"}

        def __call__(self):
            return {"access_key_id": "id", "secret_access_key": "secret", "token": token, "expires_at": until}

    monkeypatch.setenv("AWS_PROFILE", "dev")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/tmp/config")
    monkeypatch.setattr(storage.S3, "_build_s3_credential_provider_from_config_file", lambda *_, **__: Provider())
    found = await storage.get_storage_options("s3://bucket/key")
    expected = {"access_key_id": "id", "secret_access_key": "secret", "region": "us-west-2", "allow_http": "true"}
    assert found.options == expected | ({"session_token": token} if token else {})
    assert found.expires_at == (until if token else None)


@pytest.mark.asyncio
async def test_a_federated_store(monkeypatch):
    until = datetime.datetime.now(datetime.timezone.utc) + HOUR

    async def s3():
        return {"access_key_id": "id", "secret_access_key": "secret", "token": "token", "expires_at": until}

    async def gcs():
        return {"token": "token", "expires_at": until}

    providers = {"s3": s3, "gs": gcs}
    monkeypatch.setattr(
        _options, "get_configured_fsspec_kwargs", lambda protocol: {"credential_provider": providers[protocol]}
    )
    found = await storage.get_storage_options("s3://bucket/key")
    assert (found.options["session_token"], found.expires_at) == ("token", until)
    with pytest.raises(ValueError, match="access token"):
        await storage.get_storage_options("gs://bucket/key")


@pytest.mark.asyncio
async def test_gcs():
    assert (await storage.get_storage_options("gs://bucket/key")).options == {"allow_http": "true"}


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["abfs", "abfss"])
async def test_an_azure_account_gets_its_own_key_only(monkeypatch, protocol):
    _configured(monkeypatch, storage.ABFS(account_name="mine", account_key="a2V5", client_id="client"))
    own = await storage.get_storage_options(f"{protocol}://c@mine.dfs.core.windows.net/key")
    assert own.options == {
        "account_name": "mine",
        "account_key": "a2V5",
        "client_id": "client",
        "allow_http": "true",
    }
    unnamed = await storage.get_storage_options(f"{protocol}://c/key")
    assert unnamed.options == own.options
    other = await storage.get_storage_options(f"{protocol}://c@other.dfs.core.windows.net/key")
    assert other.options == {"client_id": "client", "allow_http": "true"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url, config",
    [
        (
            "s3://bucket",
            storage.S3(endpoint="http://s3:1", access_key_id="a", secret_access_key="b", session_token="c"),
        ),
        ("s3://bucket", storage.S3(region="eu-west-1", addressing_style="virtual")),
        (
            "abfs://c@mine.dfs.core.windows.net",
            storage.ABFS(account_name="mine", account_key="a2V5", tenant_id="t", client_id="c", client_secret="s"),
        ),
    ],
)
async def test_object_store_takes_them(monkeypatch, url, config):
    """Every name is one that the object_store crate knows: it refuses others."""
    _configured(monkeypatch, config)
    options = dict((await storage.get_storage_options(url)).options)
    assert len(options) > 1
    client = {"allow_http": options.pop("allow_http") == "true"}
    from_url(url, config=options, client_options=client)

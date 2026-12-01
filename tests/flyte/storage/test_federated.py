import datetime
import types

import pytest

from flyte.storage import _config, _federated
from flyte.storage._federated import (
    FederatedCredentials,
    FederatedGCSCredentialProvider,
    FederatedS3CredentialProvider,
    _RunAction,
)

KINDS = {1: "CREDENTIAL_KIND_AWS_SIGV4", 2: "CREDENTIAL_KIND_GCP_ACCESS_TOKEN"}


@pytest.fixture
def fake_pb2(monkeypatch):
    """The GetCloudCredentials messages (flyteidl2 with flyte#8187), as plain records."""
    pb2 = types.SimpleNamespace(
        GetCloudCredentialsRequest=lambda **kw: kw,
        MetadataStore=lambda **kw: kw,
        CREDENTIAL_ACCESS_READ_WRITE=2,
        CredentialKind=types.SimpleNamespace(Name=lambda v: KINDS.get(v, "CREDENTIAL_KIND_AZURE_SAS")),
    )
    monkeypatch.setattr(_federated, "_dataproxy_pb2", lambda: pb2)
    return pb2


class _Response:
    def __init__(self, kind=1, expires_in=datetime.timedelta(hours=1), key="AKIA", token="tok"):
        self.kind = kind
        self.access_key_id = key
        self.secret_access_key = "secret"
        self.session_token = token
        at = datetime.datetime.now(datetime.timezone.utc) + expires_in
        self.expiration = types.SimpleNamespace(ToDatetime=lambda tzinfo=None: at)

    def HasField(self, name):
        return name == "expiration"


RUN = _RunAction(org="acme", project="p", domain="development", run="r1", action="a0")


def _fetcher(*responses):
    calls = []
    it = iter(responses)

    async def fetch(request):
        calls.append(request)
        return next(it)

    return fetch, calls


@pytest.mark.asyncio
async def test_asks_for_its_own_run_and_action_and_maps_aws_credentials(fake_pb2):
    fetch, calls = _fetcher(_Response())
    provider = FederatedS3CredentialProvider(FederatedCredentials(fetch=fetch, run=RUN))
    cred = await provider()
    assert cred["access_key_id"] == "AKIA"
    assert cred["secret_access_key"] == "secret"
    assert cred["token"] == "tok"
    assert cred["expires_at"].tzinfo is not None
    request = calls[0]
    assert request["metadata_store"] == {"run_name": "r1", "action_name": "a0"}
    assert request["access"] == 2
    assert (request["scope"].organization, request["scope"].name, request["scope"].domain) == (
        "acme",
        "p",
        "development",
    )


@pytest.mark.asyncio
async def test_reuses_credentials_until_they_are_about_to_expire(fake_pb2):
    fetch, calls = _fetcher(
        _Response(key="first", expires_in=datetime.timedelta(minutes=1)), _Response(key="second"), _Response()
    )
    provider = FederatedS3CredentialProvider(FederatedCredentials(fetch=fetch, run=RUN))
    assert (await provider())["access_key_id"] == "first"
    # Within the refresh margin: fetched again.
    assert (await provider())["access_key_id"] == "second"
    # Fresh: reused.
    assert (await provider())["access_key_id"] == "second"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_refuses_credentials_of_another_cloud(fake_pb2):
    fetch, _ = _fetcher(_Response(kind=2))
    with pytest.raises(RuntimeError, match="not AWS ones"):
        await FederatedS3CredentialProvider(FederatedCredentials(fetch=fetch, run=RUN))()


@pytest.mark.asyncio
async def test_maps_a_gcp_token(fake_pb2):
    fetch, _ = _fetcher(_Response(kind=2, token="ya29"))
    cred = await FederatedGCSCredentialProvider(FederatedCredentials(fetch=fetch, run=RUN))()
    assert cred["token"] == "ya29"


@pytest.mark.asyncio
async def test_needs_an_expiration(fake_pb2):
    response = _Response()
    response.HasField = lambda name: False

    async def fetch(request):
        return response

    with pytest.raises(RuntimeError, match="no expiration"):
        await FederatedCredentials(fetch=fetch, run=RUN).get()


def test_run_comes_from_the_task_environment(monkeypatch):
    for name, value in {
        "_U_ORG_NAME": "acme",
        "FLYTE_INTERNAL_EXECUTION_PROJECT": "p",
        "FLYTE_INTERNAL_EXECUTION_DOMAIN": "development",
        "RUN_NAME": "r1",
        "ACTION_NAME": "a0",
    }.items():
        monkeypatch.setenv(name, value)
    assert _RunAction.from_env() == RUN
    monkeypatch.delenv("ACTION_NAME")
    with pytest.raises(RuntimeError, match="ACTION_NAME"):
        _RunAction.from_env()


def test_s3_uses_the_federated_provider_only_when_the_store_is_federated(monkeypatch):
    monkeypatch.delenv("UNION_STORE_CREDENTIALS", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    assert "credential_provider" not in _config.S3().get_fsspec_kwargs()

    monkeypatch.setenv("UNION_STORE_CREDENTIALS", "federated")
    kwargs = _config.S3().get_fsspec_kwargs()
    assert isinstance(kwargs["credential_provider"], FederatedS3CredentialProvider)
    # Static credentials still win, and anonymous access stays anonymous.
    assert "credential_provider" not in _config.S3(access_key_id="k", secret_access_key="s").get_fsspec_kwargs()
    assert "credential_provider" not in _config.S3().get_fsspec_kwargs(anonymous=True)


def test_gcs_uses_the_federated_provider_only_when_the_store_is_federated(monkeypatch):
    monkeypatch.delenv("UNION_STORE_CREDENTIALS", raising=False)
    assert "credential_provider" not in _config.GCS().get_fsspec_kwargs()
    monkeypatch.setenv("UNION_STORE_CREDENTIALS", "federated")
    assert isinstance(_config.GCS().get_fsspec_kwargs()["credential_provider"], FederatedGCSCredentialProvider)


def test_builds_the_real_request_when_flyteidl2_has_it():
    try:
        pb2 = _federated._dataproxy_pb2()
    except RuntimeError:
        pytest.skip("flyteidl2 does not have GetCloudCredentials yet (flyte#8187)")
    request = FederatedCredentials(run=RUN)._request()
    assert request.metadata_store.run_name == "r1"
    assert request.access == pb2.CREDENTIAL_ACCESS_READ_WRITE

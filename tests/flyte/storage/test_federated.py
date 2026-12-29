import datetime

import pytest
from flyteidl2.dataproxy import dataproxy_service_pb2 as pb2
from google.protobuf import timestamp_pb2

from flyte.storage import _config, _federated
from flyte.storage._federated import (
    FederatedCredentials,
    FederatedGCSCredentialProvider,
    FederatedS3CredentialProvider,
    _RunAction,
)

RUN = _RunAction(org="acme", project="p", domain="development", run="r1", action="a0")


def _expires(delta=datetime.timedelta(hours=1)) -> timestamp_pb2.Timestamp:
    ts = timestamp_pb2.Timestamp()
    ts.FromDatetime(datetime.datetime.now(datetime.timezone.utc) + delta)
    return ts


def _aws(key="AKIA", token="tok", expires_in=datetime.timedelta(hours=1), enforced=True) -> pb2.StorageGrant:
    return pb2.StorageGrant(
        bucket_uri="s3://b",
        prefixes=["metadata/r1/"],
        access=pb2.CREDENTIAL_ACCESS_READ_WRITE,
        expiration=_expires(expires_in),
        store_enforced=enforced,
        aws=pb2.AwsCredentials(access_key_id=key, secret_access_key="secret", session_token=token),
    )


def _gcp(token="ya29") -> pb2.StorageGrant:
    return pb2.StorageGrant(
        bucket_uri="gs://b", expiration=_expires(), store_enforced=True, gcp=pb2.GcpAccessToken(token=token)
    )


def _fetcher(*responses):
    calls = []
    it = iter(responses)

    async def fetch(request):
        calls.append(request)
        return next(it)

    return fetch, calls


@pytest.mark.asyncio
async def test_asks_for_its_own_run_and_action_and_maps_aws_credentials():
    fetch, calls = _fetcher(pb2.GetStorageCredentialsResponse(grants=[_aws()]))
    cred = await FederatedS3CredentialProvider(FederatedCredentials(fetch=fetch, run=RUN))()
    assert cred["access_key_id"] == "AKIA"
    assert cred["secret_access_key"] == "secret"
    assert cred["token"] == "tok"
    assert cred["expires_at"].tzinfo is not None
    request = calls[0]
    assert isinstance(request, pb2.GetStorageCredentialsRequest)
    assert (request.metadata_store.run_name, request.metadata_store.action_name) == ("r1", "a0")
    assert request.access == pb2.CREDENTIAL_ACCESS_READ_WRITE
    assert (request.scope.organization, request.scope.name, request.scope.domain) == ("acme", "p", "development")


@pytest.mark.asyncio
async def test_reuses_credentials_until_they_are_about_to_expire():
    fetch, calls = _fetcher(
        pb2.GetStorageCredentialsResponse(grants=[_aws(key="first", expires_in=datetime.timedelta(minutes=1))]),
        pb2.GetStorageCredentialsResponse(grants=[_aws(key="second")]),
    )
    provider = FederatedS3CredentialProvider(FederatedCredentials(fetch=fetch, run=RUN))
    assert (await provider())["access_key_id"] == "first"
    # Within the refresh margin: fetched again.
    assert (await provider())["access_key_id"] == "second"
    # Fresh: reused.
    assert (await provider())["access_key_id"] == "second"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_refreshes_with_the_first_grant_to_expire():
    soon, later = _aws(key="a", expires_in=datetime.timedelta(minutes=30)), _aws(key="b")
    fetch, _ = _fetcher(pb2.GetStorageCredentialsResponse(grants=[later, soon]))
    _, expires_at = await FederatedCredentials(fetch=fetch, run=RUN).get()
    assert expires_at == soon.expiration.ToDatetime(tzinfo=datetime.timezone.utc)


@pytest.mark.asyncio
async def test_refuses_credentials_of_another_cloud():
    fetch, _ = _fetcher(pb2.GetStorageCredentialsResponse(grants=[_gcp()]))
    with pytest.raises(RuntimeError, match="not aws ones"):
        await FederatedS3CredentialProvider(FederatedCredentials(fetch=fetch, run=RUN))()


@pytest.mark.asyncio
async def test_maps_a_gcp_token():
    fetch, _ = _fetcher(pb2.GetStorageCredentialsResponse(grants=[_gcp(token="ya29")]))
    cred = await FederatedGCSCredentialProvider(FederatedCredentials(fetch=fetch, run=RUN))()
    assert cred["token"] == "ya29"


@pytest.mark.asyncio
async def test_warns_when_the_store_does_not_enforce_the_grant(monkeypatch):
    warnings = []
    monkeypatch.setattr(_federated.logger, "warning", lambda msg, *a: warnings.append(msg))
    fetch, _ = _fetcher(pb2.GetStorageCredentialsResponse(grants=[_aws(token="", enforced=False)]))
    cred = await FederatedS3CredentialProvider(FederatedCredentials(fetch=fetch, run=RUN))()
    assert cred["token"] is None
    assert any("does not limit these credentials" in w for w in warnings)


@pytest.mark.asyncio
async def test_needs_grants_with_expirations():
    fetch, _ = _fetcher(pb2.GetStorageCredentialsResponse())
    with pytest.raises(RuntimeError, match="no grants"):
        await FederatedCredentials(fetch=fetch, run=RUN).get()

    grant = _aws()
    grant.ClearField("expiration")
    fetch, _ = _fetcher(pb2.GetStorageCredentialsResponse(grants=[grant]))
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
    monkeypatch.delenv("FLYTE_STORAGE_CREDENTIALS", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    assert "credential_provider" not in _config.S3().get_fsspec_kwargs()

    monkeypatch.setenv("FLYTE_STORAGE_CREDENTIALS", "federated")
    kwargs = _config.S3().get_fsspec_kwargs()
    assert isinstance(kwargs["credential_provider"], FederatedS3CredentialProvider)
    # Static credentials still win, and anonymous access stays anonymous.
    assert "credential_provider" not in _config.S3(access_key_id="k", secret_access_key="s").get_fsspec_kwargs()
    assert "credential_provider" not in _config.S3().get_fsspec_kwargs(anonymous=True)


def test_gcs_uses_the_federated_provider_only_when_the_store_is_federated(monkeypatch):
    monkeypatch.delenv("FLYTE_STORAGE_CREDENTIALS", raising=False)
    assert "credential_provider" not in _config.GCS().get_fsspec_kwargs()
    monkeypatch.setenv("FLYTE_STORAGE_CREDENTIALS", "federated")
    assert isinstance(_config.GCS().get_fsspec_kwargs()["credential_provider"], FederatedGCSCredentialProvider)

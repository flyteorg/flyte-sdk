"""
Credentials for an organization's federated store.

On a shared queue, an organization can bring a store Union reaches by federation (OIDC) instead of
a key. A task there is given no credential: its environment sets ``UNION_STORE_CREDENTIALS`` to
``federated``, and the SDK asks the control plane (``DataProxyService.GetCloudCredentials``) for
short-lived credentials to its own run's data, which it refreshes before they expire.
"""

from __future__ import annotations

import datetime
import functools
import os
import typing
from dataclasses import dataclass

from flyte._logging import logger

if typing.TYPE_CHECKING:
    from obstore.store import GCSCredential, S3Credential

FEDERATED_STORE_ENV = "UNION_STORE_CREDENTIALS"
"""Set to ``federated`` in a task whose organization's store is federated."""

_ORG_ENV = "_U_ORG_NAME"
_PROJECT_ENV = "FLYTE_INTERNAL_EXECUTION_PROJECT"
_DOMAIN_ENV = "FLYTE_INTERNAL_EXECUTION_DOMAIN"
_RUN_ENV = "RUN_NAME"
_ACTION_ENV = "ACTION_NAME"

# Credentials are refreshed this long before they expire, so a request never starts with
# credentials that lapse mid-flight.
_REFRESH_MARGIN = datetime.timedelta(minutes=2)


def is_federated_store() -> bool:
    """Whether this process runs a task whose organization's store is federated."""
    return os.getenv(FEDERATED_STORE_ENV, "").strip().lower() == "federated"


@dataclass(frozen=True)
class _RunAction:
    org: str
    project: str
    domain: str
    run: str
    action: str

    @classmethod
    def from_env(cls) -> _RunAction:
        values = {name: os.getenv(name, "") for name in (_ORG_ENV, _PROJECT_ENV, _DOMAIN_ENV, _RUN_ENV, _ACTION_ENV)}
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise RuntimeError(
                f"{FEDERATED_STORE_ENV}=federated, but this process does not know its run: {', '.join(missing)} unset"
            )
        return cls(
            org=values[_ORG_ENV],
            project=values[_PROJECT_ENV],
            domain=values[_DOMAIN_ENV],
            run=values[_RUN_ENV],
            action=values[_ACTION_ENV],
        )


def _dataproxy_pb2() -> typing.Any:
    """The data proxy messages, which must include GetCloudCredentials (flyteidl2 with flyte#8187)."""
    from flyteidl2.dataproxy import dataproxy_service_pb2

    if not hasattr(dataproxy_service_pb2, "GetCloudCredentialsRequest"):
        raise RuntimeError(
            f"{FEDERATED_STORE_ENV}=federated needs a flyteidl2 with DataProxyService.GetCloudCredentials; "
            "upgrade flyteidl2"
        )
    return dataproxy_service_pb2


async def _default_fetch(request: typing.Any) -> typing.Any:
    from flyte._initialize import get_client

    # Present with a flyteidl2 that has GetCloudCredentials (checked with the messages, in _request).
    get_cloud_credentials = getattr(get_client().dataproxy_service, "get_cloud_credentials", None)
    if get_cloud_credentials is None:
        raise RuntimeError(
            f"{FEDERATED_STORE_ENV}=federated needs a client with GetCloudCredentials; upgrade flyteidl2"
        )
    return await get_cloud_credentials(request)


Fetch = typing.Callable[[typing.Any], typing.Awaitable[typing.Any]]


class FederatedCredentials:
    """
    The current task's credentials to its run's data, from GetCloudCredentials, shared by every
    store in the process and refreshed before they expire.

    One request covers the run: the server grants reading the whole run's data and writing this
    action's own.
    """

    def __init__(self, fetch: Fetch | None = None, run: _RunAction | None = None) -> None:
        self._fetch = fetch or _default_fetch
        self._run = run
        self._response: typing.Any = None
        self._expires_at: datetime.datetime | None = None

    def _request(self) -> typing.Any:
        from flyteidl2.common import identifier_pb2

        pb2 = _dataproxy_pb2()
        run = self._run or _RunAction.from_env()
        return pb2.GetCloudCredentialsRequest(
            scope=identifier_pb2.ProjectIdentifier(organization=run.org, name=run.project, domain=run.domain),
            metadata_store=pb2.MetadataStore(run_name=run.run, action_name=run.action),
            access=pb2.CREDENTIAL_ACCESS_READ_WRITE,
        )

    def _fresh(self) -> bool:
        if self._response is None or self._expires_at is None:
            return False
        return datetime.datetime.now(datetime.timezone.utc) < self._expires_at - _REFRESH_MARGIN

    async def get(self) -> tuple[typing.Any, datetime.datetime]:
        """The current response and when it expires, fetching a new one when it is about to."""
        # No lock: obstore may call providers from different event loops, and two refreshes that
        # race only fetch twice.
        if not self._fresh():
            response = await self._fetch(self._request())
            if not response.HasField("expiration"):
                raise RuntimeError("GetCloudCredentials returned credentials with no expiration")
            self._response = response
            self._expires_at = response.expiration.ToDatetime(tzinfo=datetime.timezone.utc)
            logger.debug("Fetched federated store credentials, expiring at %s", self._expires_at)
        assert self._expires_at is not None
        return self._response, self._expires_at


def _kind_name(response: typing.Any) -> str:
    pb2 = _dataproxy_pb2()
    return pb2.CredentialKind.Name(response.kind)


class FederatedS3CredentialProvider:
    """An obstore S3 credential provider backed by the task's federated store credentials."""

    def __init__(self, credentials: FederatedCredentials) -> None:
        self._credentials = credentials

    async def __call__(self) -> S3Credential:
        response, expires_at = await self._credentials.get()
        if _kind_name(response) != "CREDENTIAL_KIND_AWS_SIGV4":
            raise RuntimeError(
                f"the organization's federated store returned {_kind_name(response)} credentials, not AWS ones"
            )
        return {
            "access_key_id": response.access_key_id,
            "secret_access_key": response.secret_access_key,
            "token": response.session_token or None,
            "expires_at": expires_at,
        }


class FederatedGCSCredentialProvider:
    """An obstore GCS credential provider backed by the task's federated store credentials."""

    def __init__(self, credentials: FederatedCredentials) -> None:
        self._credentials = credentials

    async def __call__(self) -> GCSCredential:
        response, expires_at = await self._credentials.get()
        if _kind_name(response) != "CREDENTIAL_KIND_GCP_ACCESS_TOKEN":
            raise RuntimeError(
                f"the organization's federated store returned {_kind_name(response)} credentials, not GCP ones"
            )
        return {"token": response.session_token, "expires_at": expires_at}


@functools.cache
def shared_credentials() -> FederatedCredentials:
    """The process's federated store credentials, created on first use."""
    return FederatedCredentials()

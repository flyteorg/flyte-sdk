"""Refresh token handling when the server does or doesn't rotate it (RFC 6749 section 6)."""

import httpx
import pytest

from flyte.remote._client.auth._authenticators.device_code import DeviceCodeAuthenticator
from flyte.remote._client.auth._authenticators.pkce import AuthorizationClient
from flyte.remote._client.auth._client_config import ClientConfig, StaticClientConfigStore
from flyte.remote._client.auth._keyring import Credentials

ROTATION = [
    pytest.param({}, "old-refresh", id="not-rotated"),
    pytest.param({"refresh_token": "new-refresh"}, "new-refresh", id="rotated"),
]


def _session(refresh_response: dict) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"access_token": "new-access", "expires_in": 3600, **refresh_response})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _old_credentials() -> Credentials:
    return Credentials(access_token="old-access", refresh_token="old-refresh", for_endpoint="example.com")


@pytest.mark.parametrize(("refresh_response", "expected"), ROTATION)
@pytest.mark.asyncio
async def test_pkce_refresh(refresh_response, expected):
    client = AuthorizationClient(
        endpoint="dns:///example.com",
        auth_endpoint="https://login.example.com/authorize",
        token_endpoint="https://login.example.com/token",
        http_session=_session(refresh_response),
        client_id="client",
        redirect_uri="http://localhost:12345/callback",
    )

    creds = await client.refresh_access_token(_old_credentials())

    assert creds.access_token == "new-access"
    assert creds.refresh_token == expected


@pytest.mark.parametrize(("refresh_response", "expected"), ROTATION)
@pytest.mark.asyncio
async def test_device_code_refresh(refresh_response, expected):
    authenticator = DeviceCodeAuthenticator(
        endpoint="https://example.com",
        cfg_store=StaticClientConfigStore(
            ClientConfig(
                token_endpoint="https://login.example.com/token",
                authorization_endpoint="https://login.example.com/authorize",
                redirect_uri="http://localhost:12345/callback",
                client_id="client",
                device_authorization_endpoint="https://login.example.com/device",
            )
        ),
        http_session=_session(refresh_response),
        credentials=_old_credentials(),
        disable_keyring=True,
    )

    creds = await authenticator._do_refresh_credentials()

    assert creds.access_token == "new-access"
    assert creds.refresh_token == expected

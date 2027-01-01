"""A proxy token command alongside a token command for the control plane."""

from flyte.remote._client.auth._authenticators.factory import get_async_proxy_authenticator


def test_proxy_authenticator_ignores_the_control_planes_token_command():
    """With `FLYTE_AUTH_TYPE=ExternalCommand`, the session's auth settings carry the control plane's
    token command as `command`. Building the proxy authenticator from them once failed with
    "got multiple values for keyword argument 'command'", before any controller was created."""
    authenticator = get_async_proxy_authenticator(
        endpoint="https://acme.union.ai",
        proxy_command=["mint-proxy-token"],
        auth_type="ExternalCommand",
        command=["mint-token"],
    )

    assert authenticator._cmd == ["mint-proxy-token"]

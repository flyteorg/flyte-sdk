"""How each kind of task pod authenticates to the control plane, for each way a deployment can hand it
credentials.

A deployment picks one of three: the injected api key, a token command (`FLYTE_AUTH_TYPE=ExternalCommand`,
for short-lived tokens with no api key issued), or workload identity. A pod reaches the control plane
through one of three code paths: an ordinary task pod with the default controller, a reusable-container
worker, or a task pod opted into the Rust controller. Every combination must either produce a controller
that carries the pod's credentials and the platform's endpoint.

Each path was covered for the api key and for workload identity. The token command was covered only for
the ordinary task pod, and the other two paths broke in the field without a test noticing.
"""

from __future__ import annotations

import asyncio
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from flyte._initialize import init_in_cluster

PLATFORM_ENDPOINT = "dns:///acme.union.ai:443"
# What the reusable-container executor passes when it holds no api key.
EXECUTOR_DEFAULT_ENDPOINT = "dns:///host.docker.internal:8090"
TOKEN_COMMAND = ["mint-token", "--audience", "flyte"]

AUTH_ENV_VARS = (
    "UCTL_CONFIG",
    "FLYTECTL_CONFIG",
    "FLYTE_AUTH_TYPE",
    "FLYTE_AUTH_COMMAND",
    "FLYTE_AUTH_PROXY_COMMAND",
    "FLYTE_AUTH_PRECEDENCE",
    "FLYTE_ADMIN_AUTHTYPE",
    "FLYTE_ADMIN_COMMAND",
    "FLYTE_ADMIN_PROXYCOMMAND",
    "FLYTE_ADMIN_ENDPOINT",
    "EAGER_API_KEY",
    "_UNION_EAGER_API_KEY",
    "_U_WORKLOAD",
    "_U_WORKLOAD_TOKEN_FILE",
    "_U_INSECURE",
)


@pytest.fixture
def pod(monkeypatch):
    """A task pod on the platform: the control plane endpoint injected, and no credentials yet."""
    for var in AUTH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("_U_EP_OVERRIDE", PLATFORM_ENDPOINT)
    return monkeypatch


@pytest.fixture
def token_command(pod):
    """Short-lived tokens: the deployment sets a token command on every pod and issues no api key."""
    pod.setenv("FLYTE_AUTH_TYPE", "ExternalCommand")
    pod.setenv("FLYTE_AUTH_COMMAND", " ".join(TOKEN_COMMAND))
    return pod


@pytest.fixture
def fake_rust(monkeypatch):
    """Stands in for the Rust controller, which needs a native wheel the unit tests do not build."""
    from flyte._internal.controllers import _ControllerState

    module = types.ModuleType("flyte._internal.controllers.remote._r_controller")
    module.RemoteController = MagicMock(name="RemoteController")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(_ControllerState, "controller", None)
    return module.RemoteController


async def _task_pod_controller_kwargs() -> dict:
    """What an ordinary task pod's runtime spreads into `create_controller`."""
    with patch("flyte._initialize.init", new_callable=AsyncMock):
        return await init_in_cluster.aio()


def _reusable_worker_controller_kwargs(monkeypatch, **executor_args) -> dict:
    """What a reusable-container worker hands the controller, given what its executor passed."""
    from flyte._internal.runtime import rusty

    seen: dict = {}
    monkeypatch.setattr(rusty, "_create_controller", lambda ct, **kw: seen.update(kw, ct=ct) or object())
    with patch("flyte._initialize.init", new_callable=AsyncMock):
        asyncio.run(rusty.create_controller(**executor_args))
    return seen


class TestTokenCommand:
    """`FLYTE_AUTH_TYPE=ExternalCommand` with no api key on the pod."""

    @pytest.mark.asyncio
    async def test_task_pod(self, token_command):
        kwargs = await _task_pod_controller_kwargs()
        assert kwargs["auth_type"] == "ExternalCommand"
        assert kwargs["command"] == TOKEN_COMMAND
        assert kwargs["endpoint"] == PLATFORM_ENDPOINT
        assert "api_key" not in kwargs

    def test_reusable_worker(self, token_command):
        """The worker must reach the platform's endpoint and run the token command. It once dialled the
        executor's `host.docker.internal:8090` default whenever it had no api key."""
        kwargs = _reusable_worker_controller_kwargs(
            token_command, endpoint=EXECUTOR_DEFAULT_ENDPOINT, insecure=True, api_key=None
        )
        assert kwargs["ct"] == "remote"
        assert kwargs["endpoint"] == PLATFORM_ENDPOINT
        assert kwargs["insecure"] is False
        assert kwargs["auth_type"] == "ExternalCommand"
        assert kwargs["command"] == TOKEN_COMMAND
        assert "api_key" not in kwargs

    def test_reusable_worker_with_no_executor_arguments(self, token_command):
        kwargs = _reusable_worker_controller_kwargs(token_command)
        assert kwargs["endpoint"] == PLATFORM_ENDPOINT
        assert kwargs["auth_type"] == "ExternalCommand"
        assert kwargs["command"] == TOKEN_COMMAND

    def test_reusable_worker_whose_pod_still_has_the_injected_key(self, token_command):
        """A deployment moving to short-lived tokens may still inject the key. The executor relays it
        to the worker, which once took that as an explicit choice and used the key, while an ordinary
        task pod on the same cluster ran the token command."""
        token_command.setenv("_UNION_EAGER_API_KEY", "composite-key")
        kwargs = _reusable_worker_controller_kwargs(
            token_command, endpoint=EXECUTOR_DEFAULT_ENDPOINT, insecure=True, api_key="composite-key"
        )
        assert kwargs["auth_type"] == "ExternalCommand"
        assert kwargs["command"] == TOKEN_COMMAND
        assert kwargs["endpoint"] == PLATFORM_ENDPOINT
        assert "api_key" not in kwargs

    def test_reusable_worker_given_another_key_uses_it(self, token_command):
        """A key that is not the injected one is the caller's choice, and still wins."""
        token_command.setenv("_UNION_EAGER_API_KEY", "composite-key")
        kwargs = _reusable_worker_controller_kwargs(token_command, api_key="callers-own-key")
        assert kwargs["api_key"] == "callers-own-key"
        assert "auth_type" not in kwargs

    def test_reusable_worker_prefers_the_relayed_key_when_precedence_says_so(self, token_command):
        token_command.setenv("_UNION_EAGER_API_KEY", "composite-key")
        token_command.setenv("FLYTE_AUTH_PRECEDENCE", "api-key")
        kwargs = _reusable_worker_controller_kwargs(token_command, api_key="composite-key")
        assert kwargs["api_key"] == "composite-key"
        assert "auth_type" not in kwargs

    @pytest.mark.asyncio
    async def test_rust_controller(self, token_command, fake_rust):
        """The Rust controller is given the token command and the platform's endpoint over TLS. It was
        once built with no credentials and a malformed endpoint (`http://dns:///...`)."""
        from flyte._internal.controllers import create_controller

        create_controller("rust", **await _task_pod_controller_kwargs())

        kwargs = fake_rust.call_args.kwargs
        assert kwargs["auth_command"] == TOKEN_COMMAND
        assert kwargs["endpoint"] == "https://acme.union.ai:443"
        assert not kwargs["workload_token"]
        assert kwargs["ca_cert_pem"] is None

    @pytest.mark.asyncio
    async def test_rust_controller_on_a_plaintext_platform(self, token_command, fake_rust):
        from flyte._internal.controllers import create_controller

        token_command.setenv("_U_INSECURE", "true")
        create_controller("rust", **await _task_pod_controller_kwargs())

        assert fake_rust.call_args.kwargs["endpoint"] == "http://acme.union.ai:443"

    @pytest.mark.asyncio
    async def test_rust_controller_with_the_platform_named_as_a_bare_host(self, token_command, fake_rust):
        """A self-hosted control plane names itself without `dns:///`. It is still reached over TLS:
        over plaintext its ingress answers every call with a redirect."""
        from flyte._internal.controllers import create_controller

        token_command.setenv("_U_EP_OVERRIDE", "controlplane-nginx-controller.controlplane.svc.cluster.local")
        create_controller("rust", **await _task_pod_controller_kwargs())

        assert (
            fake_rust.call_args.kwargs["endpoint"]
            == "https://controlplane-nginx-controller.controlplane.svc.cluster.local"
        )

    @pytest.mark.asyncio
    async def test_rust_controller_told_not_to_verify_trusts_the_chain_the_control_plane_presents(
        self, token_command, fake_rust
    ):
        """As the Python client does. The Rust controller once trusted the system roots only, and
        failed against a self-hosted control plane (`InvalidCertificate(UnknownIssuer)`)."""
        from flyte._internal.controllers import create_controller

        token_command.setenv("_U_INSECURE_SKIP_VERIFY", "true")
        kwargs = await _task_pod_controller_kwargs()
        with patch(
            "flyte.remote._client.auth._session._bootstrap_ssl_from_server", return_value=b"presented chain"
        ) as fetch_chain:
            create_controller("rust", **kwargs)

        fetch_chain.assert_called_once_with("https://acme.union.ai:443")
        assert fake_rust.call_args.kwargs["ca_cert_pem"] == b"presented chain"
        assert fake_rust.call_args.kwargs["auth_command"] == TOKEN_COMMAND

    @pytest.mark.asyncio
    async def test_rust_controller_on_a_plaintext_platform_is_given_no_certificates(self, token_command, fake_rust):
        from flyte._internal.controllers import create_controller

        token_command.setenv("_U_INSECURE", "true")
        token_command.setenv("_U_INSECURE_SKIP_VERIFY", "true")
        create_controller("rust", **await _task_pod_controller_kwargs())

        assert fake_rust.call_args.kwargs["ca_cert_pem"] is None

    def test_rust_controller_trusts_a_ca_file(self, tmp_path):
        from flyte._internal.controllers import _rust_controller_trusted_certs

        ca = tmp_path / "ca.pem"
        ca.write_bytes(b"private ca")
        assert _rust_controller_trusted_certs({"ca_cert_file_path": str(ca)}, "https://acme.union.ai") == b"private ca"
        assert _rust_controller_trusted_certs({}, "https://acme.union.ai") is None

    @pytest.mark.asyncio
    async def test_rust_controller_too_old_for_custom_certificates_falls_back(self, token_command, fake_rust):
        """A flyte_controller_base that predates custom certificates rejects the argument. The pod
        then runs the default controller, which is told not to verify."""
        from flyte._internal.controllers import create_controller

        token_command.setenv("_U_INSECURE_SKIP_VERIFY", "true")
        fake_rust.side_effect = TypeError("BaseController.__new__() got an unexpected keyword argument 'ca_cert_pem'")
        kwargs = await _task_pod_controller_kwargs()
        with (
            patch("flyte.remote._client.auth._session._bootstrap_ssl_from_server", return_value=b"presented chain"),
            patch("flyte._internal.controllers.remote.create_remote_controller") as create_default,
        ):
            controller = create_controller("rust", **kwargs)

        assert controller is create_default.return_value
        assert create_default.call_args.kwargs["insecure_skip_verify"] is True

    @pytest.mark.asyncio
    async def test_rust_controller_too_old_for_a_token_command_falls_back(self, token_command, fake_rust):
        """A flyte_controller_base that predates token commands rejects the argument. The pod then runs
        the default controller, which gets the token command."""
        from flyte._internal.controllers import create_controller

        def older_base(**kwargs):
            if kwargs.get("auth_command"):
                raise TypeError("BaseController.__new__() got an unexpected keyword argument 'auth_command'")
            return MagicMock()

        fake_rust.side_effect = older_base
        kwargs = await _task_pod_controller_kwargs()
        with patch("flyte._internal.controllers.remote.create_remote_controller") as create_default:
            controller = create_controller("rust", **kwargs)

        assert controller is create_default.return_value
        assert create_default.call_args.kwargs["auth_type"] == "ExternalCommand"
        assert create_default.call_args.kwargs["command"] == TOKEN_COMMAND
        assert create_default.call_args.kwargs["endpoint"] == PLATFORM_ENDPOINT

    @pytest.mark.asyncio
    async def test_rust_controller_with_a_proxy_token_command_falls_back(self, token_command, fake_rust):
        """The Rust controller cannot authenticate to a proxy in front of the control plane."""
        from flyte._internal.controllers import create_controller

        token_command.setenv("FLYTE_AUTH_PROXY_COMMAND", "mint-proxy-token")
        kwargs = await _task_pod_controller_kwargs()
        with patch("flyte._internal.controllers.remote.create_remote_controller") as create_default:
            controller = create_controller("rust", **kwargs)

        fake_rust.assert_not_called()
        assert controller is create_default.return_value


class TestOtherAuthTypes:
    """An auth type the Rust controller has no implementation of."""

    def test_rust_controller_falls_back_to_the_default_controller(self, pod, fake_rust):
        from flyte._internal.controllers import create_controller

        with patch("flyte._internal.controllers.remote.create_remote_controller") as create_default:
            controller = create_controller("rust", endpoint=PLATFORM_ENDPOINT, auth_type="ClientSecret")

        fake_rust.assert_not_called()
        assert controller is create_default.return_value
        assert create_default.call_args.kwargs["auth_type"] == "ClientSecret"


class TestApiKey:
    """The injected api key, which carries its own endpoint."""

    @pytest.mark.asyncio
    async def test_task_pod(self, pod):
        pod.setenv("_UNION_EAGER_API_KEY", "composite-key")
        kwargs = await _task_pod_controller_kwargs()
        assert kwargs["api_key"] == "composite-key"
        assert "auth_type" not in kwargs

    def test_reusable_worker(self, pod):
        """The executor relays the injected key and its own arguments; with no other credential source
        on the pod they reach the controller untouched."""
        pod.setenv("_UNION_EAGER_API_KEY", "composite-key")
        kwargs = _reusable_worker_controller_kwargs(pod, insecure=True, api_key="composite-key")
        assert kwargs["api_key"] == "composite-key"
        assert kwargs["insecure"] is True
        assert "auth_type" not in kwargs
        assert "endpoint" not in kwargs

    @pytest.mark.asyncio
    async def test_rust_controller(self, pod, fake_rust):
        from flyte._internal.controllers import create_controller

        pod.setenv("_UNION_EAGER_API_KEY", "composite-key")
        create_controller("rust", **await _task_pod_controller_kwargs())
        # The Rust controller reads the key from the environment itself.
        assert fake_rust.call_args.kwargs["workload_token"] is False
        assert fake_rust.call_args.kwargs["endpoint"] is None

    @pytest.mark.asyncio
    async def test_rust_controller_told_not_to_verify_trusts_the_chain_at_the_keys_endpoint(self, pod, fake_rust):
        """With an api key the Rust controller connects to the endpoint inside the key, so that is
        where the chain it trusts is read from."""
        import base64

        from flyte._internal.controllers import create_controller

        key = base64.b64encode(b"in-cluster.svc:client:secret:acme").decode()
        pod.setenv("_UNION_EAGER_API_KEY", key)
        pod.setenv("_U_INSECURE_SKIP_VERIFY", "true")
        kwargs = await _task_pod_controller_kwargs()
        with patch(
            "flyte.remote._client.auth._session._bootstrap_ssl_from_server", return_value=b"presented chain"
        ) as fetch_chain:
            create_controller("rust", **kwargs)

        fetch_chain.assert_called_once_with("in-cluster.svc")
        assert fake_rust.call_args.kwargs["endpoint"] is None
        assert fake_rust.call_args.kwargs["ca_cert_pem"] == b"presented chain"


class TestWorkloadIdentity:
    """The pod's own projected service-account token."""

    @pytest.fixture
    def workload_identity(self, pod, tmp_path):
        token = tmp_path / "token"
        token.write_text("projected-sa-token")
        pod.setenv("_U_WORKLOAD", "acme/p/development/r1/a0/1")
        pod.setenv("_U_WORKLOAD_TOKEN_FILE", str(token))
        return pod

    @pytest.mark.asyncio
    async def test_task_pod(self, workload_identity):
        kwargs = await _task_pod_controller_kwargs()
        assert kwargs["auth_type"] == "WorkloadToken"
        assert kwargs["endpoint"] == PLATFORM_ENDPOINT
        assert "api_key" not in kwargs

    def test_reusable_worker(self, workload_identity):
        kwargs = _reusable_worker_controller_kwargs(
            workload_identity, endpoint=EXECUTOR_DEFAULT_ENDPOINT, insecure=True, api_key=None
        )
        assert kwargs["endpoint"] == PLATFORM_ENDPOINT
        assert kwargs["auth_type"] == "WorkloadToken"

    @pytest.mark.asyncio
    async def test_rust_controller(self, workload_identity, fake_rust):
        from flyte._internal.controllers import create_controller

        create_controller("rust", **await _task_pod_controller_kwargs())
        assert fake_rust.call_args.kwargs["workload_token"] is True
        assert fake_rust.call_args.kwargs["endpoint"] == "https://acme.union.ai:443"

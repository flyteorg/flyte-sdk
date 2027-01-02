import asyncio
import contextlib
import datetime
import json
import sys
import threading
from collections.abc import Container, Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

import pyqwest
import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from flyteidl2.auth import auth_service_pb2, identity_pb2

from flyte.remote._client.auth._authenticators import base as auth_base
from flyte.remote._client.auth._authenticators.external_command import AsyncCommandAuthenticator
from flyte.remote._client.auth._interceptors.auth import AuthUnaryInterceptor
from flyte.remote._client.auth._session import (
    SessionConfig,
    _bootstrap_ssl_from_server,
    _build_pyqwest_client,
    _resolve_tls_ca_cert,
    _supports_system_certs,
    create_session_config,
)
from flyte.remote._client.auth.errors import AuthenticationError
from flyte.remote._client.controlplane import ClientSet


def _make_valid_cert_pem() -> bytes:
    """Generate a valid self-signed PEM certificate for testing."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.timezone.utc))
        .not_valid_after(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=365))
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM)


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
async def test_insecure_skips_auth_interceptors(mock_get_session, mock_proxy, mock_auth):
    mock_get_session.return_value = MagicMock()
    result = await create_session_config("localhost:8080", insecure=True)
    assert isinstance(result, SessionConfig)
    mock_auth.assert_not_called()
    assert result.endpoint == "http://localhost:8080"


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=["auth1"])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
async def test_secure_creates_auth_interceptors(mock_get_session, mock_proxy, mock_auth):
    mock_get_session.return_value = MagicMock()
    result = await create_session_config("example.com:443", insecure=False)
    mock_auth.assert_called_once()
    assert "auth1" in result.interceptors
    assert result.endpoint == "https://example.com:443"


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
async def test_rpc_retries_creates_retry_interceptors(mock_get_session, mock_proxy, mock_auth):
    mock_get_session.return_value = MagicMock()
    result = await create_session_config("example.com:443", insecure=True, rpc_retries=3)
    from flyte.remote._client.auth._interceptors.retry import RetryServerStreamInterceptor, RetryUnaryInterceptor

    retry_unary = [i for i in result.interceptors if isinstance(i, RetryUnaryInterceptor)]
    retry_stream = [i for i in result.interceptors if isinstance(i, RetryServerStreamInterceptor)]
    assert len(retry_unary) == 1
    assert len(retry_stream) == 1
    assert retry_unary[0]._max_attempts == 4  # rpc_retries + 1


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
async def test_returns_session_config(mock_get_session, mock_proxy, mock_auth):
    mock_get_session.return_value = MagicMock()
    result = await create_session_config("dns:///example.com:8089", insecure=False)
    assert isinstance(result, SessionConfig)
    assert result.endpoint == "https://example.com:8089"
    assert isinstance(result.http_client, pyqwest.Client)
    assert len(result.interceptors) >= 1  # At least DefaultMetadataInterceptor


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
@patch("flyte.remote._client.auth._session._resolve_tls_ca_cert")
@patch("flyte.remote._client.auth._session._build_pyqwest_client")
async def test_custom_tls_creates_pyqwest_client(mock_build, mock_tls, mock_get_session, mock_proxy, mock_auth):
    mock_tls.return_value = b"cert-bytes"
    mock_client = MagicMock(spec=pyqwest.Client)
    mock_build.return_value = mock_client
    mock_get_session.return_value = MagicMock()
    result = await create_session_config("example.com:443", insecure=False, ca_cert_file_path="/tmp/ca.pem")
    mock_build.assert_called_once_with(b"cert-bytes")
    assert result.http_client is mock_client


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
async def test_insecure_no_tls_resolution(mock_get_session, mock_proxy, mock_auth):
    mock_get_session.return_value = MagicMock()
    result = await create_session_config("localhost:8080", insecure=True)
    assert isinstance(result.http_client, pyqwest.Client)


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
@patch("flyte.remote._client.auth._session._resolve_tls_ca_cert", return_value=None)
async def test_auth_kwargs_are_captured_for_rebuild(mock_tls, mock_get_session, mock_proxy, mock_auth):
    """``SessionConfig.auth_kwargs`` must snapshot auth-relevant inputs.

    This snapshot is what ``ClusterAwareDataProxy._select_and_build`` /
    ``ClusterAwareSecretService._select_and_build`` splat back into
    ``create_session_config`` when building per-cluster sessions. Without it
    cluster-routed clients silently downgrade to the default ``auth_type="Pkce"``.
    """
    mock_get_session.return_value = MagicMock()
    result = await create_session_config(
        "example.com:443",
        insecure=False,
        ca_cert_file_path="/etc/ssl/ca.pem",
        rpc_retries=3,
        auth_type="Passthrough",
        client_id="demo-uctl",
    )
    assert result.auth_kwargs["auth_type"] == "Passthrough"
    assert result.auth_kwargs["client_id"] == "demo-uctl"
    assert result.auth_kwargs["ca_cert_file_path"] == "/etc/ssl/ca.pem"
    assert result.auth_kwargs["rpc_retries"] == 3


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
async def test_auth_kwargs_default_to_empty_mapping(mock_get_session, mock_proxy, mock_auth):
    mock_get_session.return_value = MagicMock()
    result = await create_session_config("example.com:443", insecure=False)
    assert dict(result.auth_kwargs) == {}


class TestResolveTlsCaCert:
    @pytest.mark.asyncio
    async def test_insecure_returns_none(self):
        result = await _resolve_tls_ca_cert(
            "http://localhost:8080", insecure=True, insecure_skip_verify=False, ca_cert_file_path=None
        )
        assert result is None

    @pytest.mark.asyncio
    @patch("flyte.remote._client.auth._session._bootstrap_ssl_from_server", return_value=b"PEM-CERT")
    async def test_insecure_skip_verify_fetches_from_server(self, mock_bootstrap):
        result = await _resolve_tls_ca_cert(
            "https://example.com:443", insecure=False, insecure_skip_verify=True, ca_cert_file_path=None
        )
        assert result == b"PEM-CERT"
        mock_bootstrap.assert_called_once_with("https://example.com:443")

    @pytest.mark.asyncio
    async def test_ca_cert_file_reads_bytes(self, tmp_path):
        cert_content = b"-----BEGIN CERTIFICATE-----\ntest\n-----END CERTIFICATE-----\n"
        cert_file = tmp_path / "ca.pem"
        cert_file.write_bytes(cert_content)
        result = await _resolve_tls_ca_cert(
            "https://example.com:443", insecure=False, insecure_skip_verify=False, ca_cert_file_path=str(cert_file)
        )
        assert result == cert_content

    @pytest.mark.asyncio
    async def test_no_tls_config_returns_none(self):
        result = await _resolve_tls_ca_cert(
            "https://example.com:443", insecure=False, insecure_skip_verify=False, ca_cert_file_path=None
        )
        assert result is None

    @pytest.mark.asyncio
    @patch("flyte.remote._client.auth._session._bootstrap_ssl_from_server", return_value=b"PEM-CERT")
    async def test_insecure_skip_verify_takes_precedence_over_ca_cert(self, mock_bootstrap):
        """When both insecure_skip_verify and ca_cert_file_path are set, skip_verify wins."""
        result = await _resolve_tls_ca_cert(
            "https://example.com:443",
            insecure=False,
            insecure_skip_verify=True,
            ca_cert_file_path="/tmp/ca.pem",
        )
        assert result == b"PEM-CERT"
        mock_bootstrap.assert_called_once()


class TestBuildPyqwestClient:
    def test_no_cert_returns_client_with_defaults(self):
        client = _build_pyqwest_client(None)
        assert isinstance(client, pyqwest.Client)

    def test_with_valid_cert_returns_pyqwest_client(self):
        cert_pem = _make_valid_cert_pem()
        client = _build_pyqwest_client(cert_pem)
        assert isinstance(client, pyqwest.Client)

    @patch("flyte.remote._client.auth._session.pyqwest.Client")
    @patch("flyte.remote._client.auth._session.pyqwest.HTTPTransport")
    def test_uses_system_dns_by_default(self, mock_transport, mock_client, monkeypatch):
        monkeypatch.delenv("_FLYTE_USE_PYQWEST_DNS_RESOLVER", raising=False)

        _build_pyqwest_client(None)

        mock_transport.assert_called_once()
        assert mock_transport.call_args.kwargs["use_system_dns"] is True
        mock_client.assert_called_once_with(transport=mock_transport.return_value)

    @pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
    @patch("flyte.remote._client.auth._session.pyqwest.Client")
    @patch("flyte.remote._client.auth._session.pyqwest.HTTPTransport")
    def test_can_opt_into_pyqwest_dns_resolver(self, mock_transport, mock_client, monkeypatch, value):
        monkeypatch.setenv("_FLYTE_USE_PYQWEST_DNS_RESOLVER", value)

        _build_pyqwest_client(None)

        assert mock_transport.call_args.kwargs["use_system_dns"] is False

    @patch("flyte.remote._client.auth._session.pyqwest.Client")
    @patch("flyte.remote._client.auth._session.pyqwest.HTTPTransport")
    def test_ignores_falsey_pyqwest_dns_resolver_env(self, mock_transport, mock_client, monkeypatch):
        monkeypatch.setenv("_FLYTE_USE_PYQWEST_DNS_RESOLVER", "false")

        _build_pyqwest_client(None)

        assert mock_transport.call_args.kwargs["use_system_dns"] is True

    def test_detects_system_cert_support_from_signature(self):
        import inspect

        expected = "tls_include_system_certs" in inspect.signature(pyqwest.HTTPTransport).parameters
        assert _supports_system_certs() is expected

    @patch("flyte.remote._client.auth._session._supports_system_certs", return_value=True)
    @patch("flyte.remote._client.auth._session.pyqwest.Client")
    @patch("flyte.remote._client.auth._session.pyqwest.HTTPTransport")
    def test_requests_system_certs_when_no_ca_supplied(self, mock_transport, mock_client, _mock_supported):
        _build_pyqwest_client(None)

        assert mock_transport.call_args.kwargs["tls_include_system_certs"] is True

    @patch("flyte.remote._client.auth._session._supports_system_certs", return_value=True)
    @patch("flyte.remote._client.auth._session.pyqwest.Client")
    @patch("flyte.remote._client.auth._session.pyqwest.HTTPTransport")
    def test_does_not_widen_trust_when_ca_supplied(self, mock_transport, mock_client, _mock_supported):
        # A supplied bundle means "trust exactly this", so the system store must stay out.
        _build_pyqwest_client(_make_valid_cert_pem())

        assert "tls_include_system_certs" not in mock_transport.call_args.kwargs

    @patch("flyte.remote._client.auth._session._supports_system_certs", return_value=False)
    @patch("flyte.remote._client.auth._session.pyqwest.Client")
    @patch("flyte.remote._client.auth._session.pyqwest.HTTPTransport")
    def test_omits_flag_on_older_pyqwest(self, mock_transport, mock_client, _mock_supported):
        # Versions before 0.7.0 have no such parameter and would raise TypeError.
        _build_pyqwest_client(None)

        assert "tls_include_system_certs" not in mock_transport.call_args.kwargs


_SESSION_MOD = "flyte.remote._client.auth._session"


class TestBootstrapSslFromServer:
    def test_fetches_full_chain_and_encodes(self):
        """Should retrieve the full certificate chain via pyOpenSSL."""
        fake_cert_1 = MagicMock()
        fake_cert_2 = MagicMock()

        mock_conn = MagicMock()
        mock_conn.get_peer_cert_chain.return_value = [fake_cert_1, fake_cert_2]

        with (
            patch("OpenSSL.SSL") as mock_ssl,
            patch("OpenSSL.crypto") as mock_crypto,
            patch(f"{_SESSION_MOD}.socket") as mock_socket,
        ):
            mock_ssl.Connection.return_value = mock_conn
            mock_crypto.dump_certificate.side_effect = lambda fmt, cert: (
                b"-----BEGIN CERTIFICATE-----\nfake\n-----END CERTIFICATE-----\n"
            )
            result = _bootstrap_ssl_from_server("https://example.com:8089")

        mock_socket.create_connection.assert_called_once_with(("example.com", 8089), timeout=10)
        mock_conn.do_handshake.assert_called_once()
        assert b"-----BEGIN CERTIFICATE-----" in result
        # Should contain both certs
        assert result.count(b"-----BEGIN CERTIFICATE-----") == 2

    def test_defaults_to_port_443(self):
        mock_conn = MagicMock()
        mock_conn.get_peer_cert_chain.return_value = [MagicMock()]

        with (
            patch("OpenSSL.SSL") as mock_ssl,
            patch("OpenSSL.crypto") as mock_crypto,
            patch(f"{_SESSION_MOD}.socket") as mock_socket,
        ):
            mock_ssl.Connection.return_value = mock_conn
            mock_crypto.dump_certificate.return_value = (
                b"-----BEGIN CERTIFICATE-----\nfake\n-----END CERTIFICATE-----\n"
            )
            _bootstrap_ssl_from_server("https://example.com")

        mock_socket.create_connection.assert_called_once_with(("example.com", 443), timeout=10)

    def test_raises_on_empty_cert_chain(self):
        """RuntimeError when server returns no certificates."""
        mock_conn = MagicMock()
        mock_conn.get_peer_cert_chain.return_value = []

        with (
            patch("OpenSSL.SSL") as mock_ssl,
            patch("OpenSSL.crypto"),
            patch(f"{_SESSION_MOD}.socket"),
        ):
            mock_ssl.Connection.return_value = mock_conn
            with pytest.raises(RuntimeError, match="returned no certificates"):
                _bootstrap_ssl_from_server("https://example.com:443")

        mock_conn.close.assert_called_once()

    def test_closes_conn_on_success(self):
        """conn.close() is called after successful chain retrieval."""
        mock_conn = MagicMock()
        mock_conn.get_peer_cert_chain.return_value = [MagicMock()]
        mock_sock = MagicMock()

        with (
            patch("OpenSSL.SSL") as mock_ssl,
            patch("OpenSSL.crypto") as mock_crypto,
            patch(f"{_SESSION_MOD}.socket") as mock_socket,
        ):
            mock_socket.create_connection.return_value = mock_sock
            mock_ssl.Connection.return_value = mock_conn
            mock_crypto.dump_certificate.return_value = (
                b"-----BEGIN CERTIFICATE-----\nfake\n-----END CERTIFICATE-----\n"
            )
            _bootstrap_ssl_from_server("https://example.com:443")

        mock_sock.settimeout.assert_called_once_with(None)
        mock_conn.close.assert_called_once()

    def test_dns_failure_raises_initialization_error(self):
        """FLYTE-SDK-6Z: a bare socket.gaierror escaped `flyte deploy` naming
        neither the endpoint nor the cause."""
        import socket as real_socket

        from flyte.errors import InitializationError

        with (
            patch("OpenSSL.SSL"),
            patch("OpenSSL.crypto"),
            patch(f"{_SESSION_MOD}.socket") as mock_socket,
        ):
            mock_socket.create_connection.side_effect = real_socket.gaierror(
                8, "nodename nor servname provided, or not known"
            )
            with pytest.raises(InitializationError, match=r"Could not reach endpoint \[example.com:443\]"):
                _bootstrap_ssl_from_server("https://example.com:443")

    def test_connect_failure_preserves_cause(self):
        """The original OSError stays on __cause__ so Sentry's chain walk sees it."""
        from flyte.errors import InitializationError

        original = ConnectionRefusedError(111, "Connection refused")
        with (
            patch("OpenSSL.SSL"),
            patch("OpenSSL.crypto"),
            patch(f"{_SESSION_MOD}.socket") as mock_socket,
        ):
            mock_socket.create_connection.side_effect = original
            with pytest.raises(InitializationError) as exc_info:
                _bootstrap_ssl_from_server("https://example.com:443")

        assert exc_info.value.__cause__ is original
        assert exc_info.value.kind == "user"

    def test_closes_socket_if_connection_setup_fails(self):
        """Socket is closed if SSL.Connection() raises before conn is set."""
        mock_sock = MagicMock()

        with (
            patch("OpenSSL.SSL") as mock_ssl,
            patch("OpenSSL.crypto"),
            patch(f"{_SESSION_MOD}.socket") as mock_socket,
        ):
            mock_socket.create_connection.return_value = mock_sock
            mock_ssl.Connection.side_effect = RuntimeError("SSL init failed")
            with pytest.raises(RuntimeError, match="SSL init failed"):
                _bootstrap_ssl_from_server("https://example.com:443")

        mock_sock.close.assert_called_once()


class TestPyOpenSSLImportFailure:
    """A pyOpenSSL/cryptography version mismatch must not take down unrelated commands.

    pyOpenSSL binds names out of the cryptography C bindings at class-body time, so an
    incompatible pair fails during import with `AttributeError: module 'lib' has no
    attribute 'GEN_EMAIL'` (FLYTE-SDK-7T) instead of a clean ImportError.
    """

    _BOOM_MESSAGE = "module 'lib' has no attribute 'GEN_EMAIL'"

    @contextlib.contextmanager
    def _broken_pyopenssl(self):
        """Make `import OpenSSL` raise the way a mismatched pyOpenSSL/cryptography pair does."""
        import builtins

        boom = AttributeError(self._BOOM_MESSAGE)
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "OpenSSL":
                raise boom
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", fake_import):
            yield boom

    def test_module_does_not_import_pyopenssl(self):
        """Importing the session module is what `flyte deploy` does; it must not touch pyOpenSSL."""
        import subprocess
        import sys

        code = f"import sys, {_SESSION_MOD}; assert 'OpenSSL' not in sys.modules"
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_bootstrap_reports_broken_pyopenssl_as_user_error(self):
        from flyte.errors import InitializationError

        with self._broken_pyopenssl() as boom, patch(f"{_SESSION_MOD}.socket") as mock_socket:
            with pytest.raises(InitializationError) as exc_info:
                _bootstrap_ssl_from_server("https://example.com:443")

        # Raised before any connection is attempted -- nothing to clean up.
        mock_socket.create_connection.assert_not_called()

        err = exc_info.value
        assert err.kind == "user"
        assert err.__cause__ is boom
        message = str(err)
        assert "pyOpenSSL" in message
        assert "cryptography" in message
        assert self._BOOM_MESSAGE in message

    def test_broken_pyopenssl_error_is_not_reported_to_sentry(self):
        """The point of the conversion: a broken install is the environment, not a bug."""
        from unittest import mock as _mock

        from flyte import _sentry
        from flyte.errors import InitializationError

        with self._broken_pyopenssl(), pytest.raises(InitializationError) as exc_info:
            _bootstrap_ssl_from_server("https://example.com:443")

        with _mock.patch.object(_sentry, "init") as init_mock:
            _sentry.capture_exception(exc_info.value)
        init_mock.assert_not_called()


class TestClientSetSessionConfig:
    def test_exposes_session_config(self):
        from flyte.remote._client.controlplane import ClientSet

        cs = ClientSet(
            SessionConfig(
                endpoint="https://example.com",
                insecure=False,
                insecure_skip_verify=False,
                interceptors=("a",),
                http_client="fake",
            )
        )
        cfg = cs.session_config
        assert isinstance(cfg, SessionConfig)
        assert cfg.endpoint == "https://example.com"
        assert cfg.interceptors == ("a",)
        assert cfg.http_client == "fake"


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=["auth1"])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
async def test_retry_interceptors_wrap_auth_interceptors(mock_get_session, mock_proxy, mock_auth):
    """Retry must be outside auth so a transient failure while refreshing credentials is retried."""
    from flyte.remote._client.auth._interceptors.retry import RetryServerStreamInterceptor, RetryUnaryInterceptor

    mock_get_session.return_value = MagicMock()
    result = await create_session_config("example.com:443", insecure=False, rpc_retries=3)
    interceptors = list(result.interceptors)

    auth_idx = interceptors.index("auth1")
    retry_idx = [
        i for i, x in enumerate(interceptors) if isinstance(x, (RetryUnaryInterceptor, RetryServerStreamInterceptor))
    ]
    assert len(retry_idx) == 2
    assert all(i < auth_idx for i in retry_idx)


class _FakeKeyring:
    def __init__(self) -> None:
        self.entries: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, key: str) -> str | None:
        return self.entries.get((service, key))

    def set_password(self, service: str, key: str, value: str) -> None:
        self.entries[(service, key)] = value

    def delete_password(self, service: str, key: str) -> None:
        self.entries.pop((service, key), None)


def _proxy_command(fail_marker: Path) -> list[str]:
    """A proxy command that prints proxy-token, and fails once fail_marker exists."""
    return [
        sys.executable,
        "-c",
        "from pathlib import Path; import sys; sys.exit(1) if Path(sys.argv[1]).exists() else print('proxy-token')",
        str(fail_marker),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("expire_login", [False, True], ids=["cold-proxy", "warm-proxy"])
async def test_proxy_and_login_challenges_use_their_own_credentials(tmp_path: Path, expire_login: bool) -> None:
    fail_proxy = tmp_path / "fail-proxy-command"
    expected_login = "Bearer login-token"

    class ProxyHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("content-length", "0")))
            login = self.headers.get("authorization", "")
            if self.headers.get("proxy-authorization") != "Bearer proxy-token":
                status = HTTPStatus.FORBIDDEN if expire_login else HTTPStatus.UNAUTHORIZED
                content_type = "application/json"
                code = "permission_denied" if expire_login else "unauthenticated"
                body = f'{{"code":"{code}","message":"proxy auth required"}}'.encode()
            elif login != expected_login:
                status = HTTPStatus.UNAUTHORIZED
                content_type = "application/json"
                body = b'{"code":"unauthenticated","message":"login expired"}'
            else:
                status = HTTPStatus.OK
                content_type = "application/proto"
                body = identity_pb2.UserInfoResponse(subject=login).SerializeToString()
            self.send_response(status)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    fake_keyring = _FakeKeyring()
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler) as server,
        patch.dict(
            auth_base.KeyringStore.store.__globals__,
            {"_get_keyring_backend": lambda: fake_keyring},
        ),
    ):
        endpoint = f"http://127.0.0.1:{server.server_address[1]}"
        auth_base.KeyringStore.store(
            auth_base.Credentials(for_endpoint=endpoint, access_token="login-token", refresh_token="login-refresh")
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            client = await ClientSet.for_endpoint(
                endpoint=endpoint,
                insecure=False,
                auth_type="ExternalCommand" if expire_login else "Pkce",
                command=["echo", "refreshed-login-token"] if expire_login else None,
                proxy_command=_proxy_command(fail_proxy),
            )
            response = await asyncio.wait_for(
                client.identity_service.user_info(identity_pb2.UserInfoRequest()), timeout=5
            )
            assert response.subject == expected_login
            if expire_login:
                expected_login = "Bearer refreshed-login-token"
                fail_proxy.touch()
                response = await asyncio.wait_for(
                    client.identity_service.user_info(identity_pb2.UserInfoRequest()), timeout=5
                )
                assert response.subject == expected_login
        finally:
            server.shutdown()
            thread.join()
        cached = auth_base.KeyringStore.retrieve(endpoint)
        assert cached is not None
        if expire_login:
            assert cached.access_token == "refreshed-login-token"
        else:
            assert (cached.access_token, cached.refresh_token) == ("login-token", "login-refresh")


@pytest.mark.asyncio
async def test_proxy_command_sends_proxy_authorization_header():
    mock_backend = MagicMock()
    # test_keyring_store.py reimports _keyring into a fresh module, leaving auth_base.KeyringStore
    # bound to the original module's globals, so patch that dict directly.
    with patch.dict(
        getattr(auth_base.KeyringStore.store, "__globals__"),
        {"_get_keyring_backend": mock_backend},
    ):
        cfg = await create_session_config(
            "dns:///localhost:8090",
            insecure=True,
            ca_cert_file_path="/tmp/ca.pem",
            proxy_command=["echo", "proxy-token"],
            command=None,
        )
        interceptor = next(i for i in cfg.interceptors if isinstance(i, AuthUnaryInterceptor))
        ctx = MagicMock(request_headers={})
        sent: list[dict[str, str]] = []

        async def call_next(request: object, ctx: MagicMock) -> str:
            sent.append(dict(ctx.request_headers))
            if ctx.request_headers.get("proxy-authorization") != "Bearer proxy-token":
                raise ConnectError(Code.UNAUTHENTICATED, "proxy auth required")
            return "ok"

        assert await interceptor.intercept_unary(call_next, object(), ctx) == "ok"
        assert "authorization" not in sent[-1]
        mock_backend.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("header_kwargs", "expected_header"),
    [
        ({"default_header_key": "x-auth"}, "x-auth"),
        ({"default_header_key": "x-auth", "header_key": "proxy-authorization"}, "proxy-authorization"),
    ],
    ids=["default_header_key", "header_key-wins"],
)
async def test_command_authenticator_header(header_kwargs: dict[str, str], expected_header: str) -> None:
    authenticator = AsyncCommandAuthenticator(
        command=["echo", "token"], endpoint="https://example.com", disable_keyring=True, **header_kwargs
    )

    await authenticator.refresh_credentials()
    auth_headers = await authenticator.get_auth_headers()

    assert auth_headers is not None
    assert auth_headers.headers == {expected_header: "Bearer token"}


@pytest.mark.asyncio
async def test_proxy_command_preserves_login_keyring_entry():
    fake_keyring = _FakeKeyring()
    endpoint = "https://example.com:443"

    with patch.dict(
        getattr(auth_base.KeyringStore.store, "__globals__"),
        {"_get_keyring_backend": MagicMock(return_value=fake_keyring)},
    ):
        auth_base.KeyringStore.store(
            auth_base.Credentials(for_endpoint=endpoint, access_token="login-token", refresh_token="login-refresh")
        )
        cfg = await create_session_config(
            "dns:///example.com:443",
            insecure=False,
            auth_type="Pkce",
            proxy_command=["echo", "proxy-token"],
        )
        proxy_interceptor, login_interceptor = [i for i in cfg.interceptors if isinstance(i, AuthUnaryInterceptor)]

        proxy_ctx = MagicMock(request_headers={})
        sent: list[dict[str, str]] = []

        async def call_next(request: object, ctx: MagicMock) -> str:
            sent.append(dict(ctx.request_headers))
            if ctx.request_headers.get("proxy-authorization") != "Bearer proxy-token":
                raise ConnectError(Code.UNAUTHENTICATED, "proxy auth required")
            return "ok"

        assert await proxy_interceptor.intercept_unary(call_next, object(), proxy_ctx) == "ok"
        assert "proxy-authorization" not in sent[0]
        assert sent[-1]["proxy-authorization"] == "Bearer proxy-token"

        cached = auth_base.KeyringStore.retrieve(endpoint)
        assert cached is not None
        assert cached.access_token == "login-token"
        assert cached.refresh_token == "login-refresh"

        login_ctx = MagicMock(request_headers={})

        async def capture_login(request: object, ctx: MagicMock) -> dict[str, str]:
            return dict(ctx.request_headers)

        login_headers = await login_interceptor.intercept_unary(capture_login, object(), login_ctx)
        assert login_headers == {"authorization": "Bearer login-token"}

        failing_cfg = await create_session_config(
            "dns:///example.com:443",
            insecure=False,
            auth_type="Pkce",
            proxy_command=[sys.executable, "-c", "raise SystemExit(1)"],
        )
        failing_proxy = next(i for i in failing_cfg.interceptors if isinstance(i, AuthUnaryInterceptor))
        with pytest.raises(AuthenticationError):
            await failing_proxy.authenticator.refresh_credentials()

        cached_after_failure = auth_base.KeyringStore.retrieve(endpoint)
        assert cached_after_failure is not None
        assert cached_after_failure.access_token == "login-token"
        assert cached_after_failure.refresh_token == "login-refresh"


def _reply(
    handler: BaseHTTPRequestHandler, status: HTTPStatus, body: bytes, content_type: str = "application/json"
) -> None:
    handler.send_response(status)
    handler.send_header("content-type", content_type)
    handler.send_header("content-length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


@contextlib.contextmanager
def _serve(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}"
        finally:
            server.shutdown()
            thread.join()


def _flyte_behind_proxy(
    *, logins: Container[str] = ("login-token",), token_endpoint: str = "", device_endpoint: str = ""
) -> type[BaseHTTPRequestHandler]:
    """Flyte behind a proxy that wants the proxy token. UserInfo also needs a login, and discovery is open.

    Without a token_endpoint, Flyte serves its own behind the proxy and hands out refreshed-login-token.
    """

    class FlyteBehindProxy(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("content-length", "0")))
            method = self.path.rsplit("/", 1)[-1]
            login = self.headers.get("authorization", "").removeprefix("Bearer ")
            if method == "GetOAuth2Metadata":
                metadata = auth_service_pb2.GetOAuth2MetadataResponse(
                    token_endpoint=token_endpoint or f"http://{self.headers['Host']}/token",
                    device_authorization_endpoint=device_endpoint,
                )
                _reply(self, HTTPStatus.OK, metadata.SerializeToString(), "application/proto")
            elif method == "GetPublicClientConfig":
                config = auth_service_pb2.GetPublicClientConfigResponse(
                    client_id="flytectl", authorization_metadata_key="authorization"
                )
                _reply(self, HTTPStatus.OK, config.SerializeToString(), "application/proto")
            elif self.headers.get("proxy-authorization") != "Bearer proxy-token":
                _reply(self, HTTPStatus.UNAUTHORIZED, b'{"code":"unauthenticated","message":"proxy auth required"}')
            elif method == "token":
                _reply(self, HTTPStatus.OK, b'{"access_token":"refreshed-login-token","expires_in":3600}')
            elif login not in logins:
                _reply(self, HTTPStatus.UNAUTHORIZED, b'{"code":"unauthenticated","message":"login expired"}')
            else:
                user = identity_pb2.UserInfoResponse(subject=login)
                _reply(self, HTTPStatus.OK, user.SerializeToString(), "application/proto")

    return FlyteBehindProxy


def _identity_provider(proxy_headers: list[str | None]) -> type[BaseHTTPRequestHandler]:
    """An identity provider on another origin that records the proxy token it is sent, if any."""

    class IdentityProvider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("content-length", "0")))
            proxy_headers.append(self.headers.get("proxy-authorization"))
            if self.path == "/device":
                grant = {"device_code": "dc", "user_code": "UC", "verification_uri": "https://idp", "expires_in": 60}
            else:
                grant = {"access_token": "login-token", "refresh_token": "login-refresh", "expires_in": 3600}
            _reply(self, HTTPStatus.OK, json.dumps(grant).encode())

    return IdentityProvider


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth_type", "refresh_token"), [("Pkce", "login-refresh"), ("DeviceFlow", None)], ids=["pkce", "device-flow"]
)
async def test_proxy_token_stays_off_an_external_identity_provider(auth_type: str, refresh_token: str | None) -> None:
    idp_proxy_headers: list[str | None] = []
    fake_keyring = _FakeKeyring()
    with (
        patch.dict(auth_base.KeyringStore.store.__globals__, {"_get_keyring_backend": lambda: fake_keyring}),
        _serve(_identity_provider(idp_proxy_headers)) as idp,
        _serve(_flyte_behind_proxy(token_endpoint=f"{idp}/token", device_endpoint=f"{idp}/device")) as endpoint,
    ):
        # PKCE refreshes the expired login at the token endpoint. Device flow has no refresh token, so it also
        # calls the device endpoint.
        auth_base.KeyringStore.store(
            auth_base.Credentials(for_endpoint=endpoint, access_token="expired-login", refresh_token=refresh_token)
        )
        client = await ClientSet.for_endpoint(
            endpoint, insecure=False, auth_type=auth_type, proxy_command=["echo", "proxy-token"]
        )
        response = await asyncio.wait_for(client.identity_service.user_info(identity_pb2.UserInfoRequest()), timeout=5)

    assert response.subject == "login-token"
    assert set(idp_proxy_headers) == {None}


@pytest.mark.asyncio
async def test_login_refresh_reuses_the_proxy_token_rpcs_fetched(tmp_path: Path) -> None:
    fail_proxy = tmp_path / "fail-proxy-command"
    logins = {"login-token"}
    fake_keyring = _FakeKeyring()
    with (
        patch.dict(auth_base.KeyringStore.store.__globals__, {"_get_keyring_backend": lambda: fake_keyring}),
        _serve(_flyte_behind_proxy(logins=logins)) as endpoint,
    ):
        auth_base.KeyringStore.store(
            auth_base.Credentials(for_endpoint=endpoint, access_token="login-token", refresh_token="login-refresh")
        )
        client = await ClientSet.for_endpoint(
            endpoint, insecure=False, auth_type="Pkce", proxy_command=_proxy_command(fail_proxy)
        )
        first = await asyncio.wait_for(client.identity_service.user_info(identity_pb2.UserInfoRequest()), timeout=5)
        # The login expires and the proxy command stops working, so the refresh must reuse the RPCs' proxy token.
        logins.remove("login-token")
        logins.add("refreshed-login-token")
        fail_proxy.touch()
        second = await asyncio.wait_for(client.identity_service.user_info(identity_pb2.UserInfoRequest()), timeout=5)
        cached = auth_base.KeyringStore.retrieve(endpoint)

    assert (first.subject, second.subject) == ("login-token", "refreshed-login-token")
    assert cached is not None
    assert (cached.access_token, cached.refresh_token) == ("refreshed-login-token", "login-refresh")


def _make_api_key(endpoint: str, client_id: str = "example-app", client_secret: str = "not-a-real-secret") -> str:
    """Encode a made-up API key in the layout `decode_api_key` reads: endpoint:client_id:client_secret:org.

    `decode_api_key` splits on the first three colons, so the endpoint is a bare host.
    """
    import base64

    return base64.b64encode(f"{endpoint}:{client_id}:{client_secret}:example-org".encode()).decode()


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
async def test_explicit_endpoint_wins_over_api_key_endpoint(mock_get_session, mock_proxy, mock_auth):
    mock_get_session.return_value = MagicMock()
    api_key = _make_api_key("cp.example.com")

    result = await create_session_config("dns:///dp.example.com:443", api_key, insecure=False)

    assert result.endpoint == "https://dp.example.com:443"
    assert result.api_key == api_key
    assert result.auth_kwargs["auth_type"] == "ClientSecret"
    assert result.auth_kwargs["client_id"] == "example-app"
    assert result.auth_kwargs["client_secret"] == "not-a-real-secret"
    assert result.auth_kwargs["client_credentials_secret"] == "not-a-real-secret"
    # The key's credentials are issued by the key's endpoint, so auth goes there.
    mock_auth.assert_called_once()
    assert mock_auth.call_args.kwargs["endpoint"] == "https://cp.example.com"
    assert mock_auth.call_args.kwargs["auth_type"] == "ClientSecret"


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
async def test_explicit_auth_endpoint_wins_over_api_key_endpoint(mock_get_session, mock_proxy, mock_auth):
    mock_get_session.return_value = MagicMock()
    api_key = _make_api_key("cp.example.com")

    result = await create_session_config(
        "dns:///dp.example.com:443", api_key, insecure=False, auth_endpoint="https://auth.example.com"
    )

    assert result.endpoint == "https://dp.example.com:443"
    assert mock_auth.call_args.kwargs["endpoint"] == "https://auth.example.com"


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
async def test_api_key_alone_supplies_endpoint(mock_get_session, mock_proxy, mock_auth):
    mock_get_session.return_value = MagicMock()
    api_key = _make_api_key("cp.example.com")

    result = await create_session_config(None, api_key, insecure=False)

    assert result.endpoint == "https://cp.example.com"
    assert result.auth_kwargs["auth_type"] == "ClientSecret"
    assert result.auth_kwargs["client_id"] == "example-app"
    mock_auth.assert_called_once()
    assert mock_auth.call_args.kwargs["endpoint"] == "https://cp.example.com"


@pytest.mark.asyncio
@patch("flyte.remote._client.auth._session.create_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.create_proxy_auth_interceptors", return_value=[])
@patch("flyte.remote._client.auth._session.get_async_session")
async def test_auth_endpoint_defaults_to_endpoint_without_api_key(mock_get_session, mock_proxy, mock_auth):
    mock_get_session.return_value = MagicMock()

    await create_session_config("dns:///dp.example.com:443", insecure=False)

    assert mock_auth.call_args.kwargs["endpoint"] == "https://dp.example.com:443"

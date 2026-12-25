import asyncio
import functools
import inspect
import os
import socket
import typing
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import pyqwest

from flyte._logging import logger
from flyte._utils.org_discovery import hostname_from_url
from flyte.remote._client._connect_compat import codec_kwargs

from ._authenticators.base import get_async_session
from ._authenticators.factory import (
    PROXY_AUTHORIZATION_HEADER,
    create_auth_interceptors,
    create_proxy_auth_interceptors,
    get_async_proxy_authenticator,
)


def _load_pyopenssl():
    """Import pyOpenSSL and return its `SSL` and `crypto` modules.

    pyOpenSSL is a hard dependency but it is only *used* on the insecure_skip_verify path, so it
    is imported here rather than at module scope: it pulls in the `cryptography` x509 bindings,
    which every command and every task container would otherwise pay for at startup.

    Its import is also unusually fragile: it binds names out of the `cryptography` C bindings at
    class-body time, so a mismatched pyOpenSSL/cryptography pair fails during import with an
    `AttributeError` such as `module 'lib' has no attribute 'GEN_EMAIL'` rather than a clean
    `ImportError`. Importing it unguarded at module scope meant that mismatch took down every
    command that builds a client -- `flyte deploy` died at `_initialize_client` with a bare
    AttributeError naming a module the user never imported (FLYTE-SDK-7T). A broken install is
    the user's environment, not an SDK bug, so report it as such from the one path that needs it.
    """
    try:
        from OpenSSL import SSL, crypto
    except (ImportError, AttributeError) as e:
        from flyte.errors import InitializationError

        raise InitializationError(
            "PyOpenSSLUnavailable",
            "user",
            f"Could not import pyOpenSSL, which is needed to retrieve the server's TLS "
            f"certificate chain when insecure_skip_verify is enabled: "
            f"{e}. This usually means the installed pyOpenSSL and "
            f"cryptography versions are incompatible - reinstall them together with "
            f"`pip install --upgrade pyOpenSSL cryptography`.",
        ) from e
    return SSL, crypto


_USE_PYQWEST_DNS_RESOLVER_ENV = "_FLYTE_USE_PYQWEST_DNS_RESOLVER"
_TRUE_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class SessionConfig:
    endpoint: str
    insecure: bool
    insecure_skip_verify: bool
    interceptors: tuple
    http_client: Any
    api_key: typing.Optional[str] = None
    # Capture the auth-related inputs to forward to `create_session_config`.
    # This is used to rebuild a `SessionConfig` for a per-cluster endpoint
    # without losing the configured auth mode.
    auth_kwargs: typing.Mapping[str, Any] = field(default_factory=dict)
    # CA bundle `http_client` was built with; kept so `new_http_client` can build an identical client.
    tls_ca_cert: typing.Optional[bytes] = None

    def connect_kwargs(self) -> dict[str, Any]:
        return {
            "address": self.endpoint,
            "interceptors": self.interceptors,
            "http_client": self.http_client,
            **codec_kwargs(),
        }

    def new_http_client(self) -> Any:
        """Build a fresh HTTP client identical to `http_client`, with its own connection pool."""
        return _build_pyqwest_client(self.tls_ca_cert)


def normalize_rpc_endpoint(endpoint: str, *, insecure: bool = False) -> str:
    """Translate gRPC-style endpoint to http(s) URL for ConnectRPC."""
    scheme = "http" if insecure else "https"
    parsed = urlparse(endpoint)

    if parsed.scheme in ("http", "https"):
        return endpoint

    if parsed.scheme == "dns":
        host = parsed.path.lstrip("/")
        return f"{scheme}://{host}"

    # urlparse("example.com:8089") mis-parses "example.com" as the scheme and
    # leaves netloc empty.  A genuine URL like "ftp://example.com" will have a
    # non-empty netloc.  Use that to tell the two cases apart.
    if parsed.netloc:
        # A real URL with an unrecognised scheme (e.g. ftp://).
        raise ValueError(
            f"Unknown scheme '{parsed.scheme}' in endpoint '{endpoint}'. "
            "Use http://, https://, dns:///, or bare host:port."
        )

    # Bare host:port (no scheme at all, or urlparse mis-detected one).
    return f"{scheme}://{endpoint}"


def _bootstrap_ssl_from_server(endpoint: str) -> bytes:
    """Fetch the server's TLS certificate chain and return it as PEM bytes.

    Used when insecure_skip_verify is enabled — trusts whatever cert
    the server presents (e.g. self-signed or corporate CA certs).

    Uses pyOpenSSL to connect with verification disabled and retrieve the
    full peer certificate chain (leaf + intermediates + root).  This works
    on all supported Python versions (>= 3.11).

    This is a blocking call.  Callers should run it via asyncio.to_thread().
    """
    from flyte.errors import InitializationError

    SSL, crypto = _load_pyopenssl()

    hostname = hostname_from_url(endpoint)
    parts = hostname.rsplit(":", 1)
    if len(parts) == 2 and parts[1].isdigit():
        server_address = (parts[0], int(parts[1]))
    else:
        logger.warning(f"Unrecognized port in endpoint [{hostname}], defaulting to 443.")
        server_address = (hostname, 443)

    logger.debug(f"Retrieving SSL certificate chain from {server_address}")

    ctx = SSL.Context(SSL.TLS_CLIENT_METHOD)
    ctx.set_verify(SSL.VERIFY_NONE, lambda *args: True)

    try:
        sock = socket.create_connection(server_address, timeout=10)
    except OSError as e:
        # Reaching the configured endpoint is the user's environment, not an SDK
        # bug: a typo'd or stale endpoint, a VPN that isn't up, or a resolver that
        # can't answer all land here. Without this, a bare
        # ``socket.gaierror: [Errno 8] nodename nor servname provided`` escapes all
        # the way out of `flyte deploy` naming neither the endpoint nor the cause
        # (FLYTE-SDK-6Z).
        host, port = server_address
        raise InitializationError(
            "EndpointUnreachable",
            "user",
            f"Could not reach endpoint [{host}:{port}] to retrieve its TLS certificate chain: {e}. "
            f"Check that the endpoint is correct and reachable from this machine "
            f"(DNS, VPN, firewall).",
        ) from e
    # create_connection with a timeout sets O_NONBLOCK on the fd. pyOpenSSL's
    # do_handshake() operates directly on the fd and raises WantReadError /
    # WantWriteError when it sees EAGAIN. settimeout(None) restores blocking
    # mode to avoid this. A positive timeout (e.g. settimeout(30)) won't help
    # because CPython still sets O_NONBLOCK for any timeout > 0.
    #
    # This means the TLS handshake has no deadline, but that is acceptable:
    # the 10s TCP connect timeout above already proves the peer is reachable,
    # this is a one-time bootstrap path (not a hot path), and it runs inside
    # asyncio.to_thread() so a stall won't block the event loop.
    sock.settimeout(None)
    conn = None
    try:
        conn = SSL.Connection(ctx, sock)
        conn.set_tlsext_host_name(server_address[0].encode())
        conn.set_connect_state()
        conn.do_handshake()

        chain = conn.get_peer_cert_chain()
        if not chain:
            # Also environment-shaped: whatever answered on that port isn't the
            # control plane. InitializationError still derives from RuntimeError.
            raise InitializationError(
                "EndpointUnreachable",
                "user",
                f"Server at {server_address} returned no certificates. "
                f"Check that the endpoint points at the Flyte control plane.",
            )

        pem_certs = [crypto.dump_certificate(crypto.FILETYPE_PEM, cert) for cert in chain]
        logger.debug(f"Retrieved certificate chain ({len(pem_certs)} certs) from {server_address}")
        return b"\n".join(pem_certs)
    finally:
        if conn is not None:
            conn.close()
        else:
            sock.close()


async def _resolve_tls_ca_cert(
    endpoint: str,
    *,
    insecure: bool,
    insecure_skip_verify: bool,
    ca_cert_file_path: str | None,
) -> bytes | None:
    """Determine TLS CA certificate bytes for the pyqwest transport.

    Returns PEM-encoded bytes, or None to use system defaults.
    """
    if insecure:
        return None

    if insecure_skip_verify:
        return await asyncio.to_thread(_bootstrap_ssl_from_server, endpoint)

    if ca_cert_file_path:
        import aiofiles

        async with aiofiles.open(ca_cert_file_path, "rb") as f:
            return await f.read()

    return None


def _use_system_dns() -> bool:
    return os.environ.get(_USE_PYQWEST_DNS_RESOLVER_ENV, "").lower() not in _TRUE_ENV_VALUES


@functools.lru_cache(maxsize=1)
def _supports_system_certs() -> bool:
    """Whether this pyqwest exposes the opt-in flag for the system trust store.

    pyqwest 0.7.0 added tls_include_system_certs and defaults it to False, so an
    explicitly constructed HTTPTransport no longer loads any root certificates.
    Earlier versions have no such flag and always use the system trust store when
    no CA bundle is supplied. pyqwest does not expose __version__, so detect the
    parameter rather than comparing versions.
    """
    try:
        return "tls_include_system_certs" in inspect.signature(pyqwest.HTTPTransport).parameters
    except (TypeError, ValueError):  # pragma: no cover - signature unavailable
        return False


def _build_pyqwest_client(tls_ca_cert: bytes | None = None) -> pyqwest.Client:
    """Build a pyqwest Client with sensible transport defaults."""
    use_system_dns = _use_system_dns()
    kwargs: dict[str, Any] = {
        "tls_ca_cert": tls_ca_cert,
        "timeout": None,
        "connect_timeout": 30.0,
        "read_timeout": None,
        "pool_idle_timeout": 90.0,
        "tcp_keepalive_interval": 30.0,  # was grpc.keepalive_time_ms = 30000
        # Use the OS resolver by default so Flyte matches curl/browser behavior
        # on VPNs, split-DNS setups, captive portals, and broken IPv6 networks.
        # Server deployments can set _FLYTE_USE_PYQWEST_DNS_RESOLVER=true to opt
        # back into pyqwest's bundled resolver for app-owned DNS behavior.
        "use_system_dns": use_system_dns,
    }
    # Ask for the system trust store only when no CA bundle was supplied, which is
    # the "use system defaults" case described in _resolve_tls_ca_cert. A supplied
    # bundle keeps meaning "trust exactly this and nothing else" on every pyqwest
    # version, so requesting system certs alongside it would widen trust for
    # private-CA and insecure_skip_verify users.
    if tls_ca_cert is None and _supports_system_certs():
        kwargs["tls_include_system_certs"] = True
    transport = pyqwest.HTTPTransport(**kwargs)
    return pyqwest.Client(transport=transport)


async def create_session_config(
    endpoint: str | None,
    api_key: str | None = None,
    /,
    insecure: typing.Optional[bool] = None,
    insecure_skip_verify: typing.Optional[bool] = False,
    ca_cert_file_path: typing.Optional[str] = None,
    proxy_command: typing.List[str] | None = None,
    rpc_retries: typing.Optional[int] = None,
    auth_endpoint: typing.Optional[str] = None,
    **kwargs,
) -> SessionConfig:
    """
    Creates a SessionConfig with endpoint, interceptors, and HTTP client for ConnectRPC.

    This returns a SessionConfig namedtuple that can be used to construct
    ConnectRPC service clients.

    Args:
        endpoint: The endpoint URL for the service. When set, it is used even if `api_key` is
            also given.
        api_key: API key for authentication. When provided, it supplies the ClientSecret
            credentials, and supplies the endpoint only when `endpoint` is not set.
        insecure: Whether to use plain HTTP (no TLS)
        insecure_skip_verify: Whether to skip SSL certificate verification
        ca_cert_file_path: Path to CA certificate file for SSL verification
        proxy_command: List of strings for proxy command configuration
        rpc_retries: Number of times to retry RPCs. None means do not install the retry interceptor.
        auth_endpoint: Endpoint for auth/OAuth discovery. When not set, it defaults to the
            endpoint decoded from `api_key` if one is given, since that is where the key's
            credentials are issued, and to `endpoint` otherwise. When creating sessions for
            per-cluster DataProxy clients, pass the control-plane endpoint so auth tokens are
            obtained from the right server.
        kwargs: Additional arguments passed to authenticator factories

    Returns:
        SessionConfig with endpoint, interceptors, and http_client
    """
    assert endpoint or api_key, "Either endpoint or api_key must be specified"

    if api_key:
        from flyte.remote._client.auth._auth_utils import decode_api_key

        key_endpoint, client_id, client_secret, _org = decode_api_key(api_key)
        # An explicit endpoint wins, so a per-cluster session built from an API-key
        # session is addressed at the cluster rather than the key's endpoint. The
        # key's credentials are issued by the key's endpoint, so auth goes there
        # unless the caller names another auth endpoint.
        endpoint = endpoint or key_endpoint
        auth_endpoint = auth_endpoint or normalize_rpc_endpoint(key_endpoint, insecure=insecure or False)
        kwargs["auth_type"] = "ClientSecret"
        kwargs["client_id"] = client_id
        kwargs["client_secret"] = client_secret
        kwargs["client_credentials_secret"] = client_secret

    # Snapshot the auth-relevant inputs after api_key normalization so that the
    # resulting SessionConfig carries everything ClusterAwareDataProxy and
    # ClusterAwareSecretService need to rebuild a SessionConfig for a per-cluster
    # endpoint without losing the configured auth mode.
    captured_auth_kwargs: typing.Dict[str, Any] = dict(kwargs)
    if ca_cert_file_path is not None:
        captured_auth_kwargs["ca_cert_file_path"] = ca_cert_file_path
    if proxy_command is not None:
        captured_auth_kwargs["proxy_command"] = proxy_command
    if rpc_retries is not None:
        captured_auth_kwargs["rpc_retries"] = rpc_retries

    assert endpoint, "Endpoint must be specified by this point"

    # Normalize to HTTP(S) URL
    endpoint = normalize_rpc_endpoint(endpoint, insecure=insecure or False)

    # Resolve TLS certificate for pyqwest transport (D5/D6)
    tls_ca_cert = await _resolve_tls_ca_cert(
        endpoint,
        insecure=insecure or False,
        insecure_skip_verify=insecure_skip_verify or False,
        ca_cert_file_path=ca_cert_file_path,
    )
    http_client = _build_pyqwest_client(tls_ca_cert)

    # Build interceptors list
    from ._interceptors.default_metadata import DefaultMetadataInterceptor

    interceptors: list = [DefaultMetadataInterceptor()]

    # Retry interceptors go before (i.e. outside) the auth interceptors. connectrpc wraps interceptors in list
    # order, so the first entry is outermost. Placing retry outside auth means a transient failure *during*
    # credential refresh -- e.g. a 504 from GetPublicClientConfig or the token endpoint while a control-plane
    # pod is draining -- re-runs the whole authenticated call instead of failing it. With retry inside auth,
    # only the final RPC was retried and the refresh path had no retry at all.
    if rpc_retries is not None and rpc_retries > 0:
        from ._interceptors.retry import RetryServerStreamInterceptor, RetryUnaryInterceptor

        interceptors.append(RetryUnaryInterceptor(max_attempts=rpc_retries + 1))
        interceptors.append(RetryServerStreamInterceptor(max_attempts=rpc_retries + 1))

    # Create httpx session for auth flows (OAuth token exchange, PKCE, etc.)
    # This is separate from the pyqwest client used for ConnectRPC transport.
    if proxy_command:
        proxy_authenticator = get_async_proxy_authenticator(endpoint=endpoint, proxy_command=proxy_command, **kwargs)
        auth_http_session = get_async_session(
            ca_cert_file_path=ca_cert_file_path,
            proxy_authenticator=proxy_authenticator,
            # The proxy fronts the Flyte endpoints, so token and device endpoints on another origin never get its token.
            proxy_origins=(endpoint, auth_endpoint or endpoint),
            **kwargs,
        )
        # One proxy authenticator serves RPCs and the auth session, so a login refresh reuses the RPCs' proxy token.
        interceptors.extend(create_proxy_auth_interceptors(proxy_authenticator))
    else:
        auth_http_session = get_async_session(ca_cert_file_path=ca_cert_file_path, **kwargs)

    # Add auth interceptors — skip when insecure=True.
    # NOTE: insecure means "no TLS" (plain HTTP), not "no auth". However, in
    # practice a plaintext endpoint implies no auth server is available (e.g.
    # local dev). This matches the old gRPC create_channel() behavior.
    if not insecure:
        auth_interceptors = create_auth_interceptors(
            endpoint=auth_endpoint or endpoint,
            http_client=http_client,
            insecure=insecure,
            insecure_skip_verify=insecure_skip_verify,
            ca_cert_file_path=ca_cert_file_path,
            http_session=auth_http_session,
            proxy_auth_header=kwargs.get("header_key", PROXY_AUTHORIZATION_HEADER) if proxy_command else None,
            **kwargs,
        )
        interceptors.extend(auth_interceptors)

    return SessionConfig(
        endpoint=endpoint,
        insecure=insecure or False,
        insecure_skip_verify=insecure_skip_verify or False,
        interceptors=tuple(interceptors),
        http_client=http_client,
        api_key=api_key,
        auth_kwargs=captured_auth_kwargs,
        tls_ca_cert=tls_ca_cert,
    )

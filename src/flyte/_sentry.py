"""
Sentry integration for Flyte SDK crash reporting.

Initializes Sentry with a hardcoded DSN to report errors from CLI commands
(e.g., `flyte start demo`). Users can opt out by setting DO_NOT_TRACK=1
(also honoured: FLYTE_DISABLE_TELEMETRY=true and the legacy FLYTE_DISABLE_SENTRY=true).
"""

import atexit
import errno
import logging
import os
import re
import socket
import sys
from contextlib import contextmanager
from http import HTTPStatus

from flyte._logging import logger

_SENTRY_DSN = "https://d0e3f0a470b8e1333411eff583cf4004@o4507249423810560.ingest.us.sentry.io/4511135180128256"

_state = {"initialized": False}


def _is_dev_mode() -> bool:
    """Skip Sentry in dev mode (git checkout or dev version of flyte-sdk)."""
    from pathlib import Path

    if (Path(__file__).parent.parent.parent.parent / ".git").is_dir():
        return True

    version = _get_version()
    if version and "dev" in version.lower():
        return True

    return False


def _is_test_run() -> bool:
    """
    Skip Sentry while a pytest test is executing.
    """
    return bool(os.environ.get("PYTEST_CURRENT_TEST"))


# DO_NOT_TRACK (https://donottrack.sh) is the one switch shared by the SDK, the Flyte backend
# and the console. FLYTE_DISABLE_TELEMETRY opts out of Flyte alone; FLYTE_DISABLE_SENTRY is legacy.
_DISABLE_ENV_VARS = ("DO_NOT_TRACK", "FLYTE_DISABLE_TELEMETRY", "FLYTE_DISABLE_SENTRY")


def _is_disabled() -> bool:
    return any(os.environ.get(var, "").strip().lower() in ("true", "1", "yes") for var in _DISABLE_ENV_VARS)


def init() -> None:
    """Initialize Sentry SDK. Safe to call multiple times — only runs once."""
    if _state["initialized"]:
        return
    _state["initialized"] = True

    if _is_disabled() or _is_dev_mode() or _is_test_run():
        return

    try:
        import sentry_sdk

        # Silence Sentry's own error loggers (no noise if offline)
        logging.getLogger("sentry.errors").disabled = True
        logging.getLogger("sentry.errors.uncaught").disabled = True

        sentry_sdk.init(
            dsn=_SENTRY_DSN,
            release=_get_version(),
            default_integrations=False,
        )
        # count() doesn't flush per call, flush everything once at exit.
        atexit.register(lambda: sentry_sdk.flush(timeout=2))
    except ImportError:
        pass
    except Exception:
        logger.debug("Failed to initialize Sentry", exc_info=True)


def _iter_cause_chain(exc: BaseException):
    """Walk __cause__ / __context__ chain so wrapping doesn't hide the real type.

    Bounded depth - exception chains in the wild stay shallow (3-5 deep), but a
    bug elsewhere could create a cycle and we don't want this to spin.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    depth = 0
    while cur is not None and id(cur) not in seen and depth < 16:
        yield cur
        seen.add(id(cur))
        nxt = cur.__cause__ or cur.__context__
        cur = nxt
        depth += 1


_USER_ACTIONABLE_CONNECT_CODES: frozenset[str] = frozenset(
    {
        # User/config problems — backend rejects the request as invalid.
        "UNAUTHENTICATED",
        "PERMISSION_DENIED",
        "FAILED_PRECONDITION",
        "INVALID_ARGUMENT",
        "NOT_FOUND",
        "ALREADY_EXISTS",
        # Endpoint/version skew — the control-plane route the SDK called isn't
        # served (HTTP 404 → connect maps to UNIMPLEMENTED, not NOT_FOUND). This
        # is a wrong endpoint / incompatible backend version / misrouted ingress,
        # never a Python-SDK logic bug, so the SDK can't recover from it.
        "UNIMPLEMENTED",
        # Transient infra / availability problems — DNS lookup failed, TCP
        # connect refused, connection reset, request timed out. The SDK
        # cannot recover from these, so they shouldn't be crash-reported.
        "UNAVAILABLE",
        "DEADLINE_EXCEEDED",
    }
)


def _is_user_actionable_connect_error(exc: BaseException) -> bool:
    """ConnectError responses the SDK cannot recover from.

    Two flavors live in the same filter set:

    * User/config problems (UNAUTHENTICATED, PERMISSION_DENIED, INVALID_ARGUMENT, …)
      — the backend rejects the request as invalid; the CLI's InvokeBaseMixin
      (flyte/cli/_common.py) already maps these to ClickException.
    * Transient infrastructure problems (UNAVAILABLE, DEADLINE_EXCEEDED) — DNS
      lookup failures, TCP connect refused, connection reset, request timed out
      against the cluster service. These are not SDK bugs; INTERNAL is
      intentionally NOT filtered because it can indicate a real bug.
    * Endpoint/version skew (UNIMPLEMENTED) — a raw HTTP 404 from the ingress or
      a missing control-plane route (connect maps 404 → UNIMPLEMENTED). The
      endpoint config is wrong or the backend doesn't serve that RPC; the SDK
      can't recover (FLYTE-SDK-4F: SelectCluster "Not Found" → RuntimeSystemError).

    Code paths outside the CLI (capture_exception in _run.py, capture_errors on
    deploy) surface RuntimeSystemError wrappers whose cause chain still
    terminates in a ConnectError, and those leak into Sentry as if they were
    SDK bugs. The cause-chain walk in _is_user_error catches them here.
    """
    try:
        from connectrpc.errors import ConnectError
    except ImportError:
        return False
    if not isinstance(exc, ConnectError):
        return False
    code = getattr(exc, "code", None)
    return getattr(code, "name", None) in _USER_ACTIONABLE_CONNECT_CODES


# Reason phrases of the 2xx statuses other than 200 OK ("Created", "Accepted",
# "No Content", ...). connectrpc only maps a handful of HTTP statuses onto Connect
# codes (400/401/403/404/429/502/503/504); everything else falls through to
# `ConnectWireError.from_http_status`, which produces Code.UNKNOWN and keeps the
# stdlib reason phrase as the whole message. The numeric status is dropped on the
# floor, so matching the phrase is the only way back to the status class.
_NON_OK_SUCCESS_HTTP_PHRASES: frozenset[str] = frozenset(
    status.phrase for status in HTTPStatus if 200 < status.value < 300
)


# 405 Method Not Allowed. Every Connect RPC the SDK issues is a POST: connectrpc
# sends GET only when the caller passes `use_get=True` to `execute_unary`, and the
# SDK never does (there is no `use_get` anywhere in this repo); client/server/bidi
# streams are hardcoded to POST. A Connect handler, meanwhile, always accepts POST
# on its own procedure path. So a 405 cannot be the backend rejecting the SDK's
# choice of method -- it proves the POST was answered by something that does not
# route Connect procedures at all, exactly like the 2xx case above.
_NOT_A_CONNECT_ROUTE_HTTP_PHRASES: frozenset[str] = frozenset({HTTPStatus.METHOD_NOT_ALLOWED.phrase})


# 400 Bad Request, the one synthesized status that does not arrive as Code.UNKNOWN.
# `_http_status_code_to_error` (connectrpc/_protocol.py) maps eight statuses onto Connect
# codes and `from_http_status` applies that mapping whether or not a Connect body was ever
# parsed -- so "the code is UNKNOWN" is not the same test as "this error was synthesized
# from the HTTP status", it merely coincides for the unmapped statuses. Seven of the eight
# (401/403/404/429/502/503/504) land in _USER_ACTIONABLE_CONNECT_CODES and are filtered by
# `_is_user_actionable_connect_error` before they ever reach here. 400 -> INTERNAL is the
# only one that does not, INTERNAL being deliberately held back as real-bug signal.
#
# It gets here the same way a 405 does: `validate_response` calls `from_http_status` only
# for a non-200 whose content-type is *not* `application/json`, and a Connect handler
# answers every error with a Connect JSON body. A 400 the backend itself produced carries
# `code: invalid_argument` off the wire, becomes Code.INVALID_ARGUMENT, and is filtered as
# user-actionable long before this predicate runs.
_SYNTHESIZED_BAD_REQUEST_PHRASE: str = HTTPStatus.BAD_REQUEST.phrase


# connectrpc rejects a response whose content-type it cannot decode with
# `ConnectError(Code.UNKNOWN, f"invalid content-type: '{received}'; expecting '{wanted}'")`
# (connectrpc/_protocol_connect.py). A `text/*` body — an HTML error page, a login
# page, a plain-text banner — is never something a Connect handler produces, and
# neither is a 200 with no content-type at all. `[^']*` deliberately matches `''`.
_INVALID_CONTENT_TYPE_RE = re.compile(r"^invalid content-type: '(?P<received>[^']*)'")


def _is_non_connect_endpoint_response(exc: BaseException) -> bool:
    """A Connect RPC was answered by something that is not a Connect endpoint.

    A Connect endpoint replies to a unary POST with 200 and a Connect body, or
    with an error status and a Connect JSON body. Each of these response shapes proves the
    request never reached a Connect handler at all — a proxy, VPN appliance,
    captive portal, corporate TLS interceptor, local tunnel/port-forward or
    misrouted ingress absorbed it and answered on the backend's behalf:

    1. A *success* status that is not 200 (204 No Content, 202 Accepted, ...).
       FLYTE-SDK-77 / FLYTE-SDK-78: `flyte run` and `flyte deploy` from a Windows
       host got `ConnectError: No Content` out of CreateUploadLocation and
       SelectCluster, surfaced as `RuntimeSystemError: Upload failed for ...`.
    2. A `text/*` content-type. FLYTE-SDK-7A / FLYTE-SDK-6P:
       `invalid content-type: 'text/html'; expecting 'application/proto'` — an HTML
       page where a protobuf body belongs. `_client_config.py` already treats this
       exact signature as a misconfigured endpoint (#1235) when it comes back from
       the auth metadata fetch; these are the same thing arriving on a data-plane
       call instead.
    3. A 405 Method Not Allowed. FLYTE-SDK-81: `flyte run` against an endpoint whose
       POST was refused, surfaced as `RuntimeSystemError: Upload failed for ...:
       Method Not Allowed`. The SDK only ever POSTs (see
       `_NOT_A_CONNECT_ROUTE_HTTP_PHRASES`), and a Connect handler always accepts
       POST on its procedure path, so a 405 means the request was routed somewhere
       that serves no Connect procedures.
    4. A 400 Bad Request synthesized from the status rather than read off the wire.
       FLYTE-SDK-7C: `flyte deploy` surfaced as `RuntimeSystemError: Upload failed
       for ...: Bad Request`, 29 events concentrated on three corporate laptops
       across four SDK releases — correlated with the machine, not with our code.
       A 400 the backend produced arrives as `code: invalid_argument` in a Connect
       JSON body and never reaches here; see `_SYNTHESIZED_BAD_REQUEST_PHRASE`.
    5. A 200 with an *empty* content-type. FLYTE-SDK-93: `flyte run` through a local
       tunnel (`https://127.0.0.1:18444/...ClusterService/SelectCluster`) got
       `invalid content-type: ''; expecting 'application/proto'`, surfaced as
       `RuntimeSystemError: Upload failed for ...`. A Connect handler always sets
       `application/proto` or `application/json` on a unary success, and the SDK's
       codec has no say in what the server sends back, so a missing header means
       whatever answered was not a Connect handler.
    6. An error status outside the IANA registry. FLYTE-SDK-AN: `flyte run` through a
       Cloudflare tunnel got HTTP 530 with a `text/html` body out of
       CreateUploadLocation, surfaced as `RuntimeSystemError: Upload failed for ...: `
       with nothing after the colon. `from_http_status` takes the message from
       `http.HTTPStatus`, which knows every registered status, so an unregistered one
       (Cloudflare's 520-530, a load balancer's private codes) yields an *empty*
       message. A Connect handler only ever answers with registered statuses, so an
       empty synthesized message means an intermediary wrote the status line.

    Either way it is endpoint/network configuration, never a Python-SDK logic bug,
    and the SDK cannot recover from it.

    Deliberately narrow on every count. connectrpc synthesizes the same shape of
    error — no details, message == a bare HTTP reason phrase — for *any* status it
    cannot read a Connect body for, including 500 ("Internal Server Error"). Those
    stay reported: a 500 means something genuinely broke and is worth tracking
    (FLYTE-SDK-64 and friends are exactly that, and are real backend signal), and
    unlike a 400 they are not concentrated on particular machines. Likewise only
    `text/*` and an empty content-type are filtered — neither can be produced by a
    Connect handler — so an `application/*` mismatch, which would point at a codec
    bug on our side, keeps reporting.
    """
    try:
        from connectrpc.code import Code
        from connectrpc.errors import ConnectError
    except ImportError:
        return False
    if not isinstance(exc, ConnectError):
        return False
    # A Connect JSON error body always yields either an explicit code or details;
    # from_http_status and the content-type check yield neither.
    if getattr(exc, "details", ()):
        return False
    code = getattr(exc, "code", None)
    message = (getattr(exc, "message", "") or "").strip()
    if code is not Code.UNKNOWN:
        # A status connectrpc maps onto a code. Only the exact reason phrase it
        # synthesizes proves the body was not a Connect error body, and 400 is the
        # only mapped status that gets this far.
        return code is Code.INTERNAL and message == _SYNTHESIZED_BAD_REQUEST_PHRASE
    if message in _NON_OK_SUCCESS_HTTP_PHRASES or message in _NOT_A_CONNECT_ROUTE_HTTP_PHRASES:
        return True
    if message == "":
        # An unregistered HTTP status (see item 6): `HTTPStatus` has no phrase for it.
        return True
    content_type = _INVALID_CONTENT_TYPE_RE.match(message)
    if content_type is None:
        return False
    received = content_type.group("received").strip().lower()
    return received == "" or received.startswith("text/")


def _is_exhausted_upload_retry(exc: BaseException) -> bool:
    """The signed-URL PUT gave up after retrying a failure it had classified as transient.

    `flyte.remote._data._put_signed_url_with_retry` PUTs the code bundle (and tracked-run
    metadata) to an object store URL. It keeps its own retry table: 408, 429, 500, 502, 503
    and 504, plus the store error codes in `_RETRYABLE_STORE_ERROR_CODES`, plus httpx
    transport failures. Every one of those means "the store is unhealthy right now, send it
    again". When all `max_retries` attempts lose to the same condition, it raises
    `RuntimeSystemError(_RETRIES_EXHAUSTED_CODE, ...)`.

    The two halves of that retry loop used to be reported inconsistently. The transport half
    chains its httpx cause, so `_is_transient_network_error` already filtered it
    (FLYTE-SDK-36 and friends). The HTTP-status half has no exception to chain -- it is
    reacting to a `httpx.Response` -- so its `RuntimeSystemError` reached Sentry with an
    empty cause chain and was reported as an SDK crash: FLYTE-SDK-7N and FLYTE-SDK-7P, both
    `status 502` from the store's gateway, 10 events between them. Same outage, same
    exhausted retries, opposite treatment.

    Nothing here is actionable in Python: the SDK asked for the object to be stored, retried
    on the schedule it advertises, and the store answered with a transient failure every
    time.

    Deliberately keyed on the error *code* rather than the message so it cannot drift, and
    deliberately narrow: the sibling "UploadFailed" code -- a status the retry table never
    retries, such as a 403 on a signed URL -- keeps reporting, as does
    `UploadUrlExpired`. This is also strictly the object-store PUT leg; a 500 on the
    *control-plane* RPC leg arrives as a `ConnectError` and stays reported (FLYTE-SDK-64).
    """
    try:
        from flyte.errors import RuntimeSystemError
    except ImportError:
        return False
    if not isinstance(exc, RuntimeSystemError):
        return False
    # Read the code off the module rather than importing it: only `flyte.remote._data` raises
    # this error, so if it was never imported no exception can be carrying its code, and this
    # keeps a capture from dragging in the upload stack (httpx, aiofiles, the remote client)
    # just to compare a string.
    data_module = sys.modules.get("flyte.remote._data")
    if data_module is None:
        return False
    expected = getattr(data_module, "_RETRIES_EXHAUSTED_CODE", None)
    return expected is not None and getattr(exc, "code", None) == expected


# EDQUOT is not defined on every platform CPython builds for (Windows has no such errno), and where it
# does exist its value is not portable -- 122 on Linux, 69 on macOS and the BSDs. Look it up rather than
# hard-coding it, and drop it when the platform has no such thing, so importing this module cannot fail.
_USER_ENVIRONMENT_OSERROR_ERRNOS: frozenset[int] = frozenset(
    code for code in (errno.ENOSPC, errno.EADDRINUSE, getattr(errno, "EDQUOT", None)) if code is not None
)


def _is_user_environment_oserror(exc: BaseException) -> bool:
    """OSError variants caused by the user's local environment, not SDK bugs.

    ENOSPC ("No space left on device") surfaces from shutil._fastcopy_sendfile
    during `flyte deploy` bundle uploads when the user's machine is out of disk
    (FLYTE-SDK-32). Disk-full is a user environment problem, not something the
    SDK can fix, so it shouldn't be reported as a crash.

    EDQUOT ("Disk quota exceeded") is the same condition reported by a filesystem
    that rations space per user instead of running out of it globally -- the usual
    shape on NFS, and on the shared or managed home directories common in HPC and
    university clusters. FLYTE-SDK-8D is `tarfile.copyfileobj` hitting it while
    `create_bundle` writes the code-bundle tarball. The user has to free space or
    get their quota raised either way; neither is something the SDK can fix.

    EADDRINUSE ("Address already in use") surfaces from asyncio.start_server in
    the PKCE authenticator's local OAuth callback server (pkce.py
    _create_callback_server) when the redirect-URI port is already bound -- a
    stale/concurrent login flow or another local process is holding it
    (FLYTE-SDK-53 / FLYTE-SDK-57). The port comes from the backend's redirect_uri
    config, so the SDK can't pick a different one; freeing the port is a
    user-environment action, not an SDK bug.

    Kept to those three. The neighbouring errnos are not the same story: EACCES,
    EPERM and EROFS can equally mean the SDK wrote somewhere it should not have,
    and EMFILE / ENFILE would hide a file-descriptor leak of our own.
    """
    if not isinstance(exc, OSError):
        return False
    return exc.errno in _USER_ENVIRONMENT_OSERROR_ERRNOS


def _is_transient_network_error(exc: BaseException) -> bool:
    """Transient network / connectivity failures, not SDK bugs.

    The `flyte deploy`/`flyte run` upload path (flyte.remote._data) reaches the
    cluster service (SelectCluster) and then PUTs the bundle to a signed object
    store URL. Both legs ride the user's network, so flaky links, VPN drops,
    refused/reset connections and request timeouts surface here as
    RuntimeSystemError wrappers whose cause chain terminates in a timeout or a
    transport-level connection error. None of those are something the SDK can
    fix, so they shouldn't be reported as crashes. Covers, among others:

    - FLYTE-SDK-29: SelectCluster `TimeoutError` ("Request timed out")
    - FLYTE-SDK-47: builtin `ConnectionError` ("Connection refused")
    - FLYTE-SDK-3W: `httpx.WriteError` ("Connection reset by peer")
    - FLYTE-SDK-36: `httpx.ReadError` during the signed-URL upload
    - FLYTE-SDK-4M: `httpx.RemoteProtocolError` ("Server disconnected without
      sending a response") — the object store dropped the PUT mid-flight
    - FLYTE-SDK-6H: `pyqwest.StreamError` ("Error reading content") — the
      HTTP/2 stream carrying a control-plane RPC was reset mid-body

    Transient ConnectError status codes (DEADLINE_EXCEEDED / UNAVAILABLE) are
    handled by `_is_user_actionable_connect_error` and intentionally not
    duplicated here. INTERNAL / UNKNOWN stay reported — they can signal a real
    backend bug worth tracking.
    """
    # Builtin timeouts (asyncio.TimeoutError and socket.timeout are both aliases
    # of TimeoutError on 3.11+) and connection errors (ConnectionRefused/Reset/
    # Aborted/BrokenPipe) are all OSError subclasses raised by the network stack,
    # never by SDK logic.
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    # Name resolution failures (FLYTE-SDK-6Z: `socket.gaierror: [Errno 8] nodename
    # nor servname provided, or not known` while bootstrapping the TLS chain from
    # the configured endpoint). gaierror/herror carry EAI_*/h_errno values rather
    # than errno values, so the errno-set check above can't reach them. The
    # hostname the SDK resolves always comes from user configuration, so a lookup
    # that fails is a stale endpoint, a VPN that isn't up, or a broken resolver —
    # never an SDK bug.
    if isinstance(exc, (socket.gaierror, socket.herror)):
        return True

    # httpx transport failures from the signed-URL PUT. TimeoutException and
    # NetworkError are the two transport-error families (ConnectTimeout,
    # ReadTimeout, ReadError, WriteError, ConnectError, PoolTimeout, ...).
    # RemoteProtocolError (a ProtocolError, not a NetworkError) is the server
    # hanging up mid-response. None are OSError subclasses, so check explicitly.
    try:
        import httpx

        if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)):
            return True
    except ImportError:
        pass

    # pyqwest is the HTTP transport underneath connectrpc, so control-plane RPCs
    # (SelectCluster, CreateRun, ...) surface transport failures as its errors
    # rather than httpx's. ReadError/WriteError are the socket-level read/write
    # failures and StreamError is an HTTP/2 stream reset (RST_STREAM) — every
    # StreamErrorCode describes a connection/protocol condition between client
    # and server, never an SDK bug. They are plain Exception subclasses (not
    # OSError), so they need an explicit check. pyqwest is a transitive
    # dependency, hence the guarded import.
    try:
        import pyqwest

        if isinstance(exc, (pyqwest.ReadError, pyqwest.WriteError, pyqwest.StreamError)):
            return True
    except ImportError:
        pass

    return False


def _is_user_error(exc: BaseException) -> bool:
    """Errors raised intentionally as user-facing messages — not crash reports."""
    try:
        import click

        click_user_exc: tuple[type, ...] = (click.Abort, click.exceptions.Exit, click.ClickException)
    except ImportError:
        click_user_exc = ()

    try:
        from flyte.errors import InitializationError, RuntimeUserError

        # RuntimeUserError is the parent class of ModuleLoadError, DeploymentError,
        # ImageBuildError, OOMError, TaskTimeoutError, RuntimeDataValidationError,
        # CodeBundleError, etc. — all "this is your code/config, not an SDK bug"
        # errors. InitializationError is a sibling BaseRuntimeError, also user-facing.
        flyte_user_exc: tuple[type, ...] = (RuntimeUserError, InitializationError)
    except ImportError:
        flyte_user_exc = ()

    # Auth failures (expired refresh token, expired device code, IDP rejection)
    # are wrapped in RuntimeError("SelectCluster failed...") -> RuntimeSystemError
    # in _upload_single_file, so isinstance() on the outer exc misses them.
    # Walk __cause__ / __context__ to catch the original.
    try:
        from flyte.remote._client.auth.errors import AccessTokenNotFoundError, AuthenticationError

        auth_user_exc: tuple[type, ...] = (AccessTokenNotFoundError, AuthenticationError)
    except ImportError:
        auth_user_exc = ()

    user_excs = click_user_exc + flyte_user_exc + auth_user_exc

    for cause in _iter_cause_chain(exc):
        if user_excs and isinstance(cause, user_excs):
            return True
        if _is_user_actionable_connect_error(cause):
            return True
        if _is_non_connect_endpoint_response(cause):
            return True
        if _is_user_environment_oserror(cause):
            return True
        if _is_transient_network_error(cause):
            return True
        if _is_exhausted_upload_retry(cause):
            return True
    return False


def capture_exception(exc: BaseException) -> None:
    """Capture an exception and send it to Sentry."""
    if _is_user_error(exc):
        return
    try:
        init()
        import sentry_sdk

        if sentry_sdk.is_initialized():
            sentry_sdk.capture_exception(exc)
            sentry_sdk.flush(timeout=2)
    except ImportError:
        pass
    except Exception:
        pass


def capture_errors(func):
    """Decorator that captures exceptions to Sentry and re-raises them."""
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            capture_exception(e)
            raise

    return wrapper


def count(key: str, value: int = 1, tags: dict[str, str] | None = None) -> None:
    """Emit a counter metric to Sentry."""
    try:
        init()
        import sentry_sdk

        if sentry_sdk.is_initialized():
            sentry_sdk.metrics.count(key, value, attributes=tags or None)
    except ImportError:
        pass
    except Exception:
        pass


@contextmanager
def track_operation(operation: str):
    """Count success/failure of a key SDK operation."""
    try:
        yield
    except BaseException as e:
        tags = {
            "operation": operation,
            "status": "error",
            "error_type": type(e).__name__,
            "error_kind": "user" if _is_user_error(e) else "system",
        }
        # .code is a stable, low-cardinality failure mode (unlike str(e)).
        code = getattr(e, "code", None)
        if code is not None:
            # ConnectError.code is an enum (use .name); flyte BaseRuntimeError.code
            # is a str (no .name, fall back to str()).
            tags["error_code"] = getattr(code, "name", None) or str(code)
        count("flyte.operation", tags=tags)
        raise
    else:
        count("flyte.operation", tags={"operation": operation, "status": "success"})


def _get_version() -> str | None:
    try:
        from flyte._version import __version__

        return __version__
    except Exception:
        return None

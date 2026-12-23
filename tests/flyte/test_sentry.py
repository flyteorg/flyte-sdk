import errno
from unittest import mock

import click
import pytest

from flyte import _sentry


@pytest.mark.parametrize(
    "exc",
    [
        click.Abort(),
        click.exceptions.Exit(1),
        click.ClickException("docker daemon not running"),
    ],
)
def test_capture_exception_skips_user_errors(exc):
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(exc)
    init_mock.assert_not_called()


def test_capture_exception_reports_real_errors():
    with (
        mock.patch.object(_sentry, "init"),
        mock.patch("sentry_sdk.is_initialized", return_value=True),
        mock.patch("sentry_sdk.capture_exception") as capture_mock,
        mock.patch("sentry_sdk.flush"),
    ):
        err = RuntimeError("boom")
        _sentry.capture_exception(err)
    capture_mock.assert_called_once_with(err)


def test_capture_errors_decorator_filters_click_abort():
    @_sentry.capture_errors
    def fn():
        raise click.Abort

    with mock.patch.object(_sentry, "init") as init_mock:
        with pytest.raises(click.Abort):
            fn()
    init_mock.assert_not_called()


def test_capture_exception_skips_deployment_error():
    from flyte.errors import DeploymentError

    err = DeploymentError("bad trigger config")
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_image_build_error():
    from flyte.errors import ImageBuildError

    err = ImageBuildError("build failed")
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_initialization_error():
    from flyte.errors import InitializationError

    err = InitializationError("NotInitialized", "user", "Client has not been initialized.")
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def _build_wrapped_auth_error():
    """Reproduces the FLYTE-SDK-2A/2P chain shape: auth error wrapped twice."""
    from flyte.errors import RuntimeSystemError
    from flyte.remote._client.auth.errors import AuthenticationError

    try:
        try:
            try:
                raise AuthenticationError("Status Code (400) received from IDP: device code has expired.")
            except AuthenticationError as auth_err:
                raise RuntimeError(f"SelectCluster failed for operation=1: {auth_err}") from auth_err
        except RuntimeError:
            raise RuntimeSystemError("RuntimeError", "Failed to get signed url for /tmp/x.tar.gz.")
    except RuntimeSystemError as e:
        return e


def test_capture_exception_skips_wrapped_auth_error():
    err = _build_wrapped_auth_error()
    # Sanity-check we built the chain we expected (RuntimeSystemError -> RuntimeError -> AuthenticationError).
    from flyte.remote._client.auth.errors import AuthenticationError

    chain = list(_sentry._iter_cause_chain(err))
    assert any(isinstance(c, AuthenticationError) for c in chain)

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_wrapped_access_token_not_found_error():
    from flyte.errors import RuntimeSystemError
    from flyte.remote._client.auth.errors import AccessTokenNotFoundError

    try:
        try:
            try:
                raise AccessTokenNotFoundError("refresh token expired")
            except AccessTokenNotFoundError as auth_err:
                raise RuntimeError(f"SelectCluster failed: {auth_err}") from auth_err
        except RuntimeError:
            raise RuntimeSystemError("RuntimeError", "Failed to get signed url for /tmp/x.tar.gz.")
    except RuntimeSystemError as e:
        err = e

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_wrapped_deployment_error_via_cause_chain():
    """Even when a DeploymentError is wrapped in a plain RuntimeError, we filter."""
    from flyte.errors import DeploymentError

    try:
        try:
            raise DeploymentError("bad trigger config")
        except DeploymentError as dep_err:
            raise RuntimeError("outer wrapper") from dep_err
    except RuntimeError as e:
        err = e

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_still_reports_unrelated_runtime_errors():
    """An unrelated RuntimeError (no auth/user cause) should still go to Sentry."""
    err = RuntimeError("genuine SDK crash")
    with (
        mock.patch.object(_sentry, "init"),
        mock.patch("sentry_sdk.is_initialized", return_value=True),
        mock.patch("sentry_sdk.capture_exception") as capture_mock,
        mock.patch("sentry_sdk.flush"),
    ):
        _sentry.capture_exception(err)
    capture_mock.assert_called_once_with(err)


def test_iter_cause_chain_is_cycle_safe():
    a = RuntimeError("a")
    b = RuntimeError("b")
    a.__cause__ = b
    b.__cause__ = a  # cycle
    walked = list(_sentry._iter_cause_chain(a))
    assert walked == [a, b]


def test_capture_exception_skips_module_load_error():
    """ModuleLoadError inherits from RuntimeUserError and should be filtered.

    Reproduces FLYTE-SDK-3T/3K/3R/3Q/3P/3M/3N/3J/3H/3E: bare ModuleNotFoundError
    raised from user workflow imports is now wrapped as ModuleLoadError before
    reaching the Sentry boundary.
    """
    from flyte.errors import ModuleLoadError

    err = ModuleLoadError("Failed to load workflow.py: ModuleNotFoundError: No module named 'requests'")
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_runtime_user_error_subclass():
    """Any RuntimeUserError subclass is a user-side error, not an SDK crash."""
    from flyte.errors import OOMError

    err = OOMError("OOM", "user", "out of memory")
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_wrapped_module_load_error_via_cause_chain():
    """ModuleLoadError wrapped inside another exception (e.g. when re-raised
    deeper in the deploy path) is still filtered via __cause__ walking."""
    from flyte.errors import ModuleLoadError

    try:
        try:
            raise ModuleLoadError("Failed to load workflow.py: ModuleNotFoundError: No module named 'boto3'")
        except ModuleLoadError as e:
            raise RuntimeError("deploy failed") from e
    except RuntimeError as outer:
        err = outer

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_connect_error_unauthenticated():
    """FLYTE-SDK-33: ConnectError(Unauthenticated) from auth interceptor is a user
    credentials issue (expired token, IDP policy denial), not an SDK crash."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    err = ConnectError(
        Code.UNAUTHENTICATED,
        'transport: per-RPC creds failed due to error: failed to get new token: oauth2: "access_denied"',
    )
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_connect_error_permission_denied_wrapped_as_system_error():
    """FLYTE-SDK-40: cross-org call rejected with PermissionDenied is wrapped as
    RuntimeError("SelectCluster failed...") -> RuntimeSystemError("Failed to get signed url").
    The outer types are SDK errors, but the cause chain reveals a user config mistake."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    from flyte.errors import RuntimeSystemError

    try:
        try:
            try:
                raise ConnectError(
                    Code.PERMISSION_DENIED,
                    "cross org calls are not allowed for organization [demo] on behalf of [default]",
                )
            except ConnectError as ce:
                raise RuntimeError(f"SelectCluster failed for operation=1: {ce}") from ce
        except RuntimeError:
            raise RuntimeSystemError("RuntimeError", "Failed to get signed url for /tmp/x.tar.gz.")
    except RuntimeSystemError as e:
        err = e

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_connect_error_failed_precondition_wrapped_as_system_error():
    """FLYTE-SDK-3S: backend returns FailedPrecondition ('no enabled clusters for org X')
    which surfaces as RuntimeSystemError('Failed to create run: ...'). Org config problem,
    not an SDK bug."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    from flyte.errors import RuntimeSystemError

    try:
        try:
            raise ConnectError(Code.FAILED_PRECONDITION, "no enabled clusters found for org union-nav")
        except ConnectError:
            raise RuntimeSystemError(
                "RuntimeError", "Failed to create run: no enabled clusters found for org union-nav"
            )
    except RuntimeSystemError as e:
        err = e

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_still_reports_connect_error_internal():
    """ConnectError(INTERNAL/UNKNOWN) can indicate a real backend or SDK bug
    and should still be reported. UNAVAILABLE / DEADLINE_EXCEEDED are filtered
    separately (transient infra)."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    err = ConnectError(Code.INTERNAL, "backend panicked")
    with (
        mock.patch.object(_sentry, "init"),
        mock.patch("sentry_sdk.is_initialized", return_value=True),
        mock.patch("sentry_sdk.capture_exception") as capture_mock,
        mock.patch("sentry_sdk.flush"),
    ):
        _sentry.capture_exception(err)
    capture_mock.assert_called_once_with(err)


def test_capture_exception_skips_oserror_no_space_left():
    """FLYTE-SDK-32: OSError(ENOSPC) from shutil._fastcopy_sendfile during
    `flyte deploy` bundle upload is a user environment problem (disk full),
    not an SDK bug."""
    err = OSError(errno.ENOSPC, "No space left on device", "/some/path")
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_oserror_disk_quota_exceeded():
    """FLYTE-SDK-8D: OSError(EDQUOT) from tarfile.copyfileobj while `create_bundle`
    writes the code-bundle tarball. A per-user quota is the same user environment
    problem as a globally full disk, just reported by a filesystem that rations
    space instead of running out of it."""
    err = OSError(errno.EDQUOT, "Disk quota exceeded", "/home/user/.cache/flyte-tmp/bundle.tar.gz")
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_disk_quota_via_cause_chain():
    """The quota failure is reachable when the bundle writer wraps it."""
    from flyte.errors import RuntimeSystemError

    try:
        raise OSError(errno.EDQUOT, "Disk quota exceeded", "/home/user/bundle.tar.gz")
    except OSError as e:
        err = RuntimeSystemError("Unknown", "Failed to build code bundle")
        err.__cause__ = e

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_user_environment_errno_set_survives_a_platform_without_edquot():
    """Windows has no EDQUOT. The set is built with a guarded lookup so importing
    `flyte._sentry` cannot fail there, and ENOSPC must still be covered."""
    assert errno.ENOSPC in _sentry._USER_ENVIRONMENT_OSERROR_ERRNOS
    assert all(isinstance(code, int) for code in _sentry._USER_ENVIRONMENT_OSERROR_ERRNOS)
    # Neighbouring errnos stay reportable: they can equally mean an SDK bug.
    for code in (errno.EACCES, errno.EPERM, errno.EMFILE):
        assert code not in _sentry._USER_ENVIRONMENT_OSERROR_ERRNOS


def test_capture_exception_skips_gaierror():
    """FLYTE-SDK-6Z: `socket.gaierror` while resolving the configured endpoint is a
    stale endpoint / VPN / resolver problem, not an SDK bug."""
    import socket

    err = socket.gaierror(8, "nodename nor servname provided, or not known")
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_gaierror_via_cause_chain():
    """The DNS failure is reachable even when wrapped by an outer error."""
    import socket

    from flyte.errors import RuntimeSystemError

    try:
        raise socket.gaierror(8, "nodename nor servname provided, or not known")
    except socket.gaierror as e:
        err = RuntimeSystemError("Unknown", "Failed to initialize client")
        err.__cause__ = e

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_oserror_address_in_use():
    """FLYTE-SDK-53/57: OSError(EADDRINUSE) from asyncio.start_server in the PKCE
    authenticator's local OAuth callback server (the redirect-URI port is already
    bound by a stale/concurrent login or another local process) is a user
    environment problem, not an SDK bug. It can surface bare or wrapped through
    RuntimeSystemError('Failed to get signed url...')."""
    bare = OSError(
        errno.EADDRINUSE,
        "error while attempting to bind on address ('127.0.0.1', 53593): address already in use",
    )
    wrapped = _wrap_as_upload_system_error(OSError(errno.EADDRINUSE, "address already in use", "127.0.0.1"))
    for err in (bare, wrapped):
        with mock.patch.object(_sentry, "init") as init_mock:
            _sentry.capture_exception(err)
        init_mock.assert_not_called()


def test_capture_exception_still_reports_other_oserror():
    """OSError with errnos other than the user-environment set (ENOSPC/EADDRINUSE)
    may legitimately indicate SDK bugs and should still be reported to Sentry."""
    err = PermissionError(errno.EACCES, "Permission denied", "/some/path")
    with (
        mock.patch.object(_sentry, "init"),
        mock.patch("sentry_sdk.is_initialized", return_value=True),
        mock.patch("sentry_sdk.capture_exception") as capture_mock,
        mock.patch("sentry_sdk.flush"),
    ):
        _sentry.capture_exception(err)
    capture_mock.assert_called_once_with(err)


def test_capture_exception_skips_connect_error_unavailable_wrapped_as_system_error():
    """FLYTE-SDK-47/48/3W: SelectCluster transient network failures (Connection
    refused / reset / DNS lookup failed) surface as ConnectError(UNAVAILABLE)
    wrapped through RuntimeError -> RuntimeSystemError. These are infra
    problems, not SDK bugs."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    from flyte.errors import RuntimeSystemError

    try:
        try:
            try:
                raise ConnectError(
                    Code.UNAVAILABLE,
                    "Request failed: error sending request for url (...): client error (Connect): "
                    "tcp connect error: Connection refused",
                )
            except ConnectError as ce:
                raise RuntimeError(f"SelectCluster failed for operation=1: {ce}") from ce
        except RuntimeError:
            raise RuntimeSystemError(
                "RuntimeError", "Failed to get signed url for /tmp/x.tar.gz: SelectCluster failed..."
            )
    except RuntimeSystemError as e:
        err = e

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_connect_error_deadline_exceeded_wrapped_as_system_error():
    """FLYTE-SDK-29: SelectCluster Request timed out surfaces as
    ConnectError(DEADLINE_EXCEEDED) wrapped through RuntimeError ->
    RuntimeSystemError. Transient infra, not an SDK bug."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    from flyte.errors import RuntimeSystemError

    try:
        try:
            try:
                raise ConnectError(Code.DEADLINE_EXCEEDED, "Request timed out")
            except ConnectError as ce:
                raise RuntimeError(f"SelectCluster failed for operation=1: {ce}") from ce
        except RuntimeError:
            raise RuntimeSystemError("RuntimeError", "Failed to get signed url for /tmp/x.pb: SelectCluster failed...")
    except RuntimeSystemError as e:
        err = e

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_connect_error_unimplemented_wrapped_as_system_error():
    """FLYTE-SDK-4F: a raw HTTP 404 from the control-plane ingress surfaces as
    ConnectError(UNIMPLEMENTED, "Not Found") (connect maps 404 → UNIMPLEMENTED,
    not NOT_FOUND) wrapped through RuntimeError("SelectCluster failed...") ->
    RuntimeSystemError("Upload failed..."). The endpoint is wrong or the backend
    doesn't serve that RPC — not an SDK bug, so it shouldn't be crash-reported."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    from flyte.errors import RuntimeSystemError

    try:
        try:
            try:
                raise ConnectError(Code.UNIMPLEMENTED, "Not Found")
            except ConnectError as ce:
                raise RuntimeError(f"SelectCluster failed for operation=1: {ce}") from ce
        except RuntimeError:
            raise RuntimeSystemError("RuntimeError", "Upload failed for /tmp/x/spec.pb (org='apple', ...): Not Found")
    except RuntimeSystemError as e:
        err = e

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def _wrap_as_upload_system_error(inner: BaseException):
    """Reproduce the flyte.remote._data shape: the real network failure is wrapped
    in RuntimeError('SelectCluster failed...') -> RuntimeSystemError('Failed to
    get signed url...'), so isinstance() on the outer exc misses the cause."""
    from flyte.errors import RuntimeSystemError

    try:
        try:
            try:
                raise inner
            except BaseException as net_err:
                raise RuntimeError(f"SelectCluster failed for operation=1: {net_err}") from net_err
        except RuntimeError:
            raise RuntimeSystemError("RuntimeError", "Failed to get signed url for /tmp/x.tar.gz.")
    except RuntimeSystemError as e:
        return e


def test_capture_exception_skips_timeout_error():
    """FLYTE-SDK-29: SelectCluster request times out (``TimeoutError``) on the way
    to the cluster service. A network/backend timeout is not an SDK crash."""
    err = _wrap_as_upload_system_error(TimeoutError("Request timed out"))
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_connection_error():
    """FLYTE-SDK-47: builtin ``ConnectionError`` (connection refused) reaching the
    cluster service is a local network problem, not an SDK bug."""
    err = _wrap_as_upload_system_error(ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused"))
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


@pytest.mark.parametrize(
    "httpx_exc_name", ["WriteError", "ReadError", "ConnectError", "ConnectTimeout", "RemoteProtocolError"]
)
def test_capture_exception_skips_httpx_transport_errors(httpx_exc_name):
    """FLYTE-SDK-3W / FLYTE-SDK-36 / FLYTE-SDK-4M: the signed-URL PUT fails at the
    transport layer (connection reset, read/write error, connect timeout) or the
    server hangs up mid-response (RemoteProtocolError). Transient network."""
    import httpx

    err = _wrap_as_upload_system_error(getattr(httpx, httpx_exc_name)("boom"))
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


@pytest.mark.parametrize("pyqwest_exc_name", ["ReadError", "WriteError"])
def test_capture_exception_skips_pyqwest_transport_errors(pyqwest_exc_name):
    """pyqwest is the HTTP transport under connectrpc, so control-plane RPCs report
    socket-level read/write failures as its own errors rather than httpx's."""
    import pyqwest

    err = _wrap_as_upload_system_error(getattr(pyqwest, pyqwest_exc_name)("boom"))
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_pyqwest_stream_error():
    """FLYTE-SDK-6H: the HTTP/2 stream carrying a control-plane RPC is reset mid-body
    ('Error reading content'), surfacing as ConnectError <- pyqwest.StreamError.
    A stream reset is a transport condition, not an SDK bug."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError
    from pyqwest import StreamError, StreamErrorCode

    try:
        try:
            raise StreamError("Error reading content", StreamErrorCode.INTERNAL_ERROR)
        except StreamError as stream_err:
            raise ConnectError(Code.UNKNOWN, "Error reading content") from stream_err
    except ConnectError as e:
        err = _wrap_as_upload_system_error(e)

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_still_reports_connect_error_internal_in_upload_chain():
    """ConnectError(INTERNAL) — a backend 500 (FLYTE-SDK-43) — is intentionally NOT
    treated as transient: it can be a real backend bug, so it still reaches Sentry."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    err = _wrap_as_upload_system_error(ConnectError(Code.INTERNAL, "Internal Server Error"))
    with (
        mock.patch.object(_sentry, "init"),
        mock.patch("sentry_sdk.is_initialized", return_value=True),
        mock.patch("sentry_sdk.capture_exception") as capture_mock,
        mock.patch("sentry_sdk.flush"),
    ):
        _sentry.capture_exception(err)
    capture_mock.assert_called_once_with(err)


def test_capture_exception_skips_wrapped_invalid_endpoint_error():
    """FLYTE-SDK-5N: the auth-config endpoint returns HTML instead of protobuf, surfaced by
    connectrpc as ConnectError(UNKNOWN, 'invalid content-type ...'). RemoteClientConfigStore
    re-raises it as a user-facing InitializationError, which then gets wrapped as
    RuntimeSystemError('Upload failed ...') during a run. The cause chain reveals the user
    misconfiguration, so it must not be reported to Sentry."""
    from flyte.errors import InitializationError, RuntimeSystemError

    try:
        try:
            raise InitializationError(
                "InvalidEndpoint",
                "user",
                "The configured endpoint returned a non-protobuf (HTML) response ...",
            )
        except InitializationError:
            raise RuntimeSystemError("RuntimeError", "Upload failed for /tmp/spec.pb (org='x', ...).")
    except RuntimeSystemError as e:
        err = e

    chain = list(_sentry._iter_cause_chain(err))
    assert any(isinstance(c, InitializationError) for c in chain)


def test_capture_exception_skips_invalid_auth_mode_wrapped_as_system_error():
    """FLYTE-SDK-50: an unrecognized auth mode (creds misconfig) raised from the
    authenticator factory is wrapped through RuntimeError('SelectCluster failed...')
    -> RuntimeSystemError('Failed to get signed url...'). It's a user-config mistake,
    so it must be filtered out of Sentry."""
    from flyte.errors import InitializationError

    inner = InitializationError(
        "InvalidAuthMode",
        "user",
        "Invalid auth mode [None] specified. Please update the creds config to use a valid value",
    )
    err = _wrap_as_upload_system_error(inner)
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_track_operation_counts_success():
    with mock.patch.object(_sentry, "count") as count_mock:
        with _sentry.track_operation("create_run"):
            pass
    count_mock.assert_called_once_with("flyte.operation", tags={"operation": "create_run", "status": "success"})


def test_track_operation_counts_system_error_and_reraises():
    with mock.patch.object(_sentry, "count") as count_mock:
        with pytest.raises(RuntimeError):
            with _sentry.track_operation("deploy_task"):
                raise RuntimeError("boom")
    count_mock.assert_called_once_with(
        "flyte.operation",
        tags={
            "operation": "deploy_task",
            "status": "error",
            "error_type": "RuntimeError",
            "error_kind": "system",
        },
    )


def test_track_operation_tags_user_errors():
    from flyte.errors import DeploymentError

    with mock.patch.object(_sentry, "count") as count_mock:
        with pytest.raises(DeploymentError):
            with _sentry.track_operation("deploy_app"):
                raise DeploymentError("bad config")
    assert count_mock.call_args.kwargs["tags"]["error_kind"] == "user"


def test_track_operation_tags_error_code_when_present():
    from flyte.errors import RuntimeSystemError

    with mock.patch.object(_sentry, "count") as count_mock:
        with pytest.raises(RuntimeSystemError):
            with _sentry.track_operation("create_run"):
                raise RuntimeSystemError("RunCreationError", "Failed to create run")
    assert count_mock.call_args.kwargs["tags"]["error_code"] == "RunCreationError"


def test_is_test_run_detects_pytest():
    assert _sentry._is_test_run()


def test_is_test_run_false_without_pytest_env(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert not _sentry._is_test_run()


def test_init_skips_while_running_under_pytest():
    """A source copy with no .git and a release version must still not report."""
    with (
        mock.patch.dict(_sentry._state, {"initialized": False}),
        mock.patch.object(_sentry, "_is_dev_mode", return_value=False),
        mock.patch.object(_sentry, "_is_disabled", return_value=False),
        mock.patch("sentry_sdk.init") as sdk_init,
    ):
        _sentry.init()
    sdk_init.assert_not_called()


def test_init_still_reports_outside_a_test_run(monkeypatch):
    """Guard: the skip is scoped to test execution, not a blanket disable."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    with (
        mock.patch.dict(_sentry._state, {"initialized": False}),
        mock.patch.object(_sentry, "_is_dev_mode", return_value=False),
        mock.patch.object(_sentry, "_is_disabled", return_value=False),
        mock.patch("sentry_sdk.init") as sdk_init,
    ):
        _sentry.init()
    sdk_init.assert_called_once()


# --- FLYTE-SDK-77 / FLYTE-SDK-78: an intermediary answered instead of the backend ---


def _wire_error_for_status(status: int):
    """Build the ConnectError connectrpc raises for a response it can't parse as Connect."""
    from connectrpc._protocol import ConnectWireError

    return ConnectWireError.from_http_status(status).to_exception()


@pytest.mark.parametrize("status", [201, 202, 203, 204, 205, 206])
def test_capture_exception_skips_non_200_success_from_proxy(status):
    """A 2xx that isn't 200 means the request never reached a Connect handler."""
    err = _wire_error_for_status(status)
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_no_content_wrapped_in_runtime_system_error():
    """The real FLYTE-SDK-78 shape: ConnectError(204) wrapped as RuntimeSystemError."""
    from flyte.errors import RuntimeSystemError

    try:
        raise _wire_error_for_status(204)
    except Exception as inner:
        err = RuntimeSystemError("UploadError", "Upload failed for C:\\Temp\\fast.tar.gz")
        err.__cause__ = inner

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_still_reports_bare_http_500():
    """500 produces the same UNKNOWN/bare-phrase shape but is real signal (FLYTE-SDK-64)."""
    err = _wire_error_for_status(500)
    with (
        mock.patch.object(_sentry, "init"),
        mock.patch("sentry_sdk.is_initialized", return_value=True),
        mock.patch("sentry_sdk.capture_exception") as capture_mock,
        mock.patch("sentry_sdk.flush"),
    ):
        _sentry.capture_exception(err)
    capture_mock.assert_called_once_with(err)


def test_capture_exception_still_reports_backend_unknown_with_message():
    """The backend collapsing a code into UNKNOWN must keep reaching Sentry."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    err = ConnectError(
        Code.UNKNOWN,
        "failed to get data proxy client. Error: rpc error: code = Unavailable desc = no healthy cluster",
    )
    with (
        mock.patch.object(_sentry, "init"),
        mock.patch("sentry_sdk.is_initialized", return_value=True),
        mock.patch("sentry_sdk.capture_exception") as capture_mock,
        mock.patch("sentry_sdk.flush"),
    ):
        _sentry.capture_exception(err)
    capture_mock.assert_called_once_with(err)


def test_non_connect_endpoint_response_ignores_200_and_redirects():
    """Only the 2xx-not-200 class is filtered; 200 and 3xx keep their existing handling."""
    assert not _sentry._is_non_connect_endpoint_response(_wire_error_for_status(200))
    assert not _sentry._is_non_connect_endpoint_response(_wire_error_for_status(302))


def _error_detail():
    """A ConnectError detail in the form the installed connectrpc carries."""
    import connectrpc.errors

    if hasattr(connectrpc.errors, "ErrorDetail"):
        # connectrpc 0.11 carries details as protobuf-py messages.
        from protobuf.wkt import Any

        return Any(type_url="type.googleapis.com/flyteidl2.common.Identity", value=b"")
    from flyteidl2.common import identity_pb2

    return identity_pb2.Identity()


def test_non_connect_endpoint_response_ignores_errors_carrying_details():
    """A Connect JSON error body yields details; from_http_status never does."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    err = ConnectError(Code.UNKNOWN, "No Content", details=[_error_detail()])
    assert not _sentry._is_non_connect_endpoint_response(err)


# --- FLYTE-SDK-7A / FLYTE-SDK-6P: an HTML page where a protobuf body belongs ---


def _content_type_error(received: str, wanted: str = "application/proto"):
    """The ConnectError connectrpc raises for an undecodable content-type."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    return ConnectError(Code.UNKNOWN, f"invalid content-type: '{received}'; expecting '{wanted}'")


@pytest.mark.parametrize("received", ["text/html", "text/html; charset=utf-8", "text/plain", "TEXT/HTML"])
def test_capture_exception_skips_text_content_type(received):
    """A text/* body means a proxy/login page answered, not a Connect handler."""
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(_content_type_error(received))
    init_mock.assert_not_called()


def test_capture_exception_skips_html_wrapped_in_runtime_system_error():
    """The real FLYTE-SDK-7A shape: the ConnectError arrives as the __cause__ chain of an upload failure."""
    from flyte.errors import RuntimeSystemError

    try:
        raise _content_type_error("text/html")
    except Exception as inner:
        err = RuntimeSystemError("UploadError", "Upload failed for /tmp/fast.tar.gz")
        err.__cause__ = inner

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


@pytest.mark.parametrize("received", ["application/json", "application/grpc", "application/octet-stream"])
def test_non_connect_endpoint_response_still_reports_application_content_types(received):
    """An application/* mismatch would point at a codec bug on our side -- keep reporting it."""
    assert not _sentry._is_non_connect_endpoint_response(_content_type_error(received))


# --- FLYTE-SDK-93: a 200 with no content-type at all ---


@pytest.mark.parametrize("received", ["", " ", "\t"])
def test_capture_exception_skips_empty_content_type(received):
    """A Connect handler always sets application/proto|json on a unary 200; none means it was not one."""
    assert _sentry._is_non_connect_endpoint_response(_content_type_error(received))
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(_content_type_error(received))
    init_mock.assert_not_called()


def test_capture_exception_skips_empty_content_type_wrapped_in_runtime_system_error():
    """The real FLYTE-SDK-93 shape: SelectCluster through a local tunnel, chained under an upload failure."""
    from flyte.errors import RuntimeSystemError

    err = None
    try:
        try:
            raise _content_type_error("")
        except Exception as inner:
            raise RuntimeSystemError(
                "UploadError",
                "Upload failed for /tmp/tmpabc/fast0123.tar.gz (org='orga', project='g1', domain='development'): "
                "invalid content-type: ''; expecting 'application/proto'",
            ) from inner
    except RuntimeSystemError as e:
        err = e

    assert err is not None
    assert _sentry._is_user_error(err)
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_empty_content_type_filter_keeps_application_mismatch_and_text_behaviour():
    """Adding the empty case must not widen the filter to application/* nor drop text/*."""
    assert not _sentry._is_non_connect_endpoint_response(_content_type_error("application/json"))
    assert _sentry._is_non_connect_endpoint_response(_content_type_error("text/html"))


def test_non_connect_endpoint_response_ignores_message_merely_mentioning_html():
    """The filter matches connectrpc's own message shape, not any mention of a content type.

    FLYTE-SDK-3A and FLYTE-SDK-4K carry an nginx HTML page inside a *backend* error
    message; those are real signal and must keep reporting.
    """
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    err = ConnectError(
        Code.UNKNOWN,
        "rpc error: code = Internal desc = request failed with status code 502. "
        "Body: <html>\r\n<head><title>502 Bad Gateway</title></head>\r\n",
    )
    assert not _sentry._is_non_connect_endpoint_response(err)


# --- FLYTE-SDK-81: a 405 on a POST the SDK always sends as a POST ---


def test_capture_exception_skips_method_not_allowed():
    """405 means the POST was routed somewhere that serves no Connect procedures."""
    err = _wire_error_for_status(405)
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_method_not_allowed_wrapped_in_runtime_system_error():
    """The real FLYTE-SDK-81 shape: the 405 arrives as the __cause__ of an upload failure."""
    from flyte.errors import RuntimeSystemError

    try:
        raise _wire_error_for_status(405)
    except Exception as inner:
        err = RuntimeSystemError(
            "UploadError",
            "Upload failed for /var/folders/j8/T/tmpzar713fu/fastc34306b3.tar.gz "
            "(org='flyte', project='flytesnacks', domain='development'): Method Not Allowed",
        )
        err.__cause__ = inner

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


@pytest.mark.parametrize("status", [406, 409, 410, 500, 501])
def test_non_connect_endpoint_response_ignores_other_4xx_and_5xx(status):
    """Every unmapped status other than the 2xx class and 405 stays real signal.

    500 is FLYTE-SDK-64, the largest genuine backend signal in the corpus, and it
    must keep reaching Sentry. 400 used to be listed here on the belief that it
    produced "the identical UNKNOWN/bare-phrase shape" as a 500; it does not --
    connectrpc maps it to Code.INTERNAL -- and it is handled by the 7C cases below.
    """
    assert not _sentry._is_non_connect_endpoint_response(_wire_error_for_status(status))


# --- FLYTE-SDK-AN: an error status outside the IANA registry ---


@pytest.mark.parametrize("status", [520, 521, 522, 523, 524, 525, 526, 527, 530, 598])
def test_non_connect_endpoint_response_skips_unregistered_status(status):
    """Cloudflare/load-balancer private statuses have no `HTTPStatus` phrase, so the message is empty."""
    err = _wire_error_for_status(status)
    assert err.message == ""
    assert _sentry._is_non_connect_endpoint_response(err)


def test_capture_exception_skips_unregistered_status_wrapped_in_runtime_system_error():
    """FLYTE-SDK-AN: a 530 from a Cloudflare tunnel, surfaced by `_upload_single_file`."""
    from flyte.errors import RuntimeSystemError

    try:
        try:
            raise _wire_error_for_status(530)
        except Exception as inner:
            raise RuntimeSystemError("UploadFailed", "Upload failed for /tmp/fast.tar.gz: ") from inner
    except RuntimeSystemError as outer:
        err = outer
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_unregistered_status_filter_keeps_registered_5xx_reported():
    """The empty-message case must not swallow a registered 5xx such as FLYTE-SDK-64's 500."""
    for status in (500, 501, 505, 507, 511):
        err = _wire_error_for_status(status)
        assert err.message != ""
        assert not _sentry._is_non_connect_endpoint_response(err)


# --- FLYTE-SDK-7C: a 400 whose body was never a Connect error body ---


def test_synthesized_bad_request_is_code_internal_not_unknown():
    """Pins the premise of the 7C filter, which the previous 400 test got wrong.

    `_http_status_code_to_error` maps 400 -> INTERNAL, so `from_http_status(400)`
    does *not* produce the Code.UNKNOWN shape the other synthesized statuses do.
    If connectrpc ever remaps it, the filter below silently stops matching and this
    test is what says so.
    """
    from connectrpc.code import Code

    err = _wire_error_for_status(400)
    assert err.code is Code.INTERNAL
    assert err.message == "Bad Request"
    assert not err.details


def test_capture_exception_skips_synthesized_bad_request():
    """A 400 that is not `application/json` cannot have come from a Connect handler."""
    err = _wire_error_for_status(400)
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_capture_exception_skips_bad_request_wrapped_in_runtime_system_error():
    """The real FLYTE-SDK-7C shape: the 400 arrives as the __cause__ of a deploy upload."""
    from flyte.errors import RuntimeSystemError

    try:
        raise _wire_error_for_status(400)
    except Exception as inner:
        err = RuntimeSystemError(
            "UploadError",
            "Upload failed for /var/folders/wb/T/tmp36_mgv0c/fastb2e71ed5.tar.gz "
            "(org='flyte-jobs-aimldev', project='flytesnacks', domain='development'): Bad Request",
        )
        err.__cause__ = inner

    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


def test_backend_internal_error_with_a_real_message_still_reports():
    """INTERNAL is held back as real-bug signal; only the bare reason phrase is filtered."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    err = ConnectError(Code.INTERNAL, "failed to write inputs: Failed to write data [171b] to path")
    assert not _sentry._is_non_connect_endpoint_response(err)


def test_bad_request_carrying_details_still_reports():
    """A real Connect JSON error body yields details; from_http_status never does."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    err = ConnectError(Code.INTERNAL, "Bad Request", details=[_error_detail()])
    assert not _sentry._is_non_connect_endpoint_response(err)


def test_bad_request_under_another_code_still_reports():
    """Only the code connectrpc synthesizes for a 400 counts as proof of a non-Connect body."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    assert not _sentry._is_non_connect_endpoint_response(ConnectError(Code.DATA_LOSS, "Bad Request"))


def test_invalid_argument_from_the_backend_is_still_user_actionable():
    """The path a genuine backend 400 takes: a Connect JSON body carrying invalid_argument.

    It is filtered by `_is_user_actionable_connect_error`, not by this predicate, which
    is why widening this one to 400 cannot swallow a real backend rejection.
    """
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    err = ConnectError(Code.INVALID_ARGUMENT, "project not found")
    assert not _sentry._is_non_connect_endpoint_response(err)
    assert _sentry._is_user_actionable_connect_error(err)


def test_method_not_allowed_carrying_details_still_reports():
    """A real Connect JSON error body yields details; from_http_status never does."""
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    err = ConnectError(Code.UNKNOWN, "Method Not Allowed", details=[_error_detail()])
    assert not _sentry._is_non_connect_endpoint_response(err)


def test_sdk_never_sends_a_connect_get():
    """Pins the premise of the 405 filter: no `use_get=True` call site exists in the SDK.

    connectrpc's `execute_unary` sends GET only when the caller opts in with
    `use_get=True`. If that ever changes, a 405 could become the backend legitimately
    rejecting our method, and this filter would start hiding a real SDK bug.
    """
    import ast
    import pathlib

    src = pathlib.Path(_sentry.__file__).parent
    offenders = []
    for path in sorted(src.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:  # pragma: no cover - vendored/generated sources
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and any(kw.arg == "use_get" for kw in node.keywords):
                offenders.append(f"{path.relative_to(src)}:{node.lineno}")
    assert offenders == [], f"SDK now issues Connect GETs at {offenders}; revisit the 405 filter"


# ---------------------------------------------------------------------------
# FLYTE-SDK-7N / FLYTE-SDK-7P: the signed-URL PUT exhausting its retry budget
# against a transient object-store failure is infrastructure, not an SDK bug.
# ---------------------------------------------------------------------------


async def _upload_until_it_gives_up(upload_file, *, response=None, side_effect=None):
    """Drive the real retry loop to exhaustion and hand back the error it raised."""
    from flyte.errors import RuntimeSystemError
    from flyte.remote._data import _upload_with_retry

    with mock.patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = mock.AsyncMock()
        if side_effect is not None:
            client.put.side_effect = side_effect
        else:
            client.put.return_value = response
        ctx = mock.AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError) as exc_info:
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=1, min_backoff_sec=0.0
            )
    return exc_info.value


@pytest.fixture
def bundle(tmp_path):
    f = tmp_path / "bundle.tar.gz"
    f.write_bytes(b"fake bundle content")
    return f


@pytest.mark.asyncio
async def test_capture_exception_skips_upload_that_exhausted_its_retries(bundle):
    """A 502 from the store on every attempt is an outage, and must not be reported.

    This is the exact shape of FLYTE-SDK-7N and FLYTE-SDK-7P: `RuntimeSystemError` with an
    empty cause chain, because the retry loop is reacting to an `httpx.Response` rather than
    to an exception it could chain.
    """
    import httpx

    err = await _upload_until_it_gives_up(
        bundle, response=httpx.Response(502, text="<html><title>502 Bad Gateway</title></html>")
    )
    assert err.__cause__ is None  # nothing for the cause-chain filters to catch
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


@pytest.mark.asyncio
async def test_capture_exception_skips_upload_that_exhausted_its_retries_on_transport(bundle):
    """The transport half of the same loop stays filtered too — the two must not diverge."""
    import httpx

    err = await _upload_until_it_gives_up(bundle, side_effect=httpx.ReadError("Connection reset by peer"))
    with mock.patch.object(_sentry, "init") as init_mock:
        _sentry.capture_exception(err)
    init_mock.assert_not_called()


@pytest.mark.asyncio
async def test_capture_exception_still_reports_a_non_retryable_upload_failure(bundle):
    """A 403 is never retried, so it is a different condition and keeps reporting."""
    import httpx

    err = await _upload_until_it_gives_up(bundle, response=httpx.Response(403, text="forbidden"))
    with (
        mock.patch.object(_sentry, "init"),
        mock.patch("sentry_sdk.is_initialized", return_value=True),
        mock.patch("sentry_sdk.capture_exception") as capture_mock,
        mock.patch("sentry_sdk.flush"),
    ):
        _sentry.capture_exception(err)
    capture_mock.assert_called_once_with(err)


def test_exhausted_upload_filter_ignores_other_system_errors():
    """The filter is keyed on one code; every other RuntimeSystemError still reports.

    Guards the FLYTE-SDK-64 class in particular — a 500 on the *control-plane* RPC leg, which
    arrives as a wrapped `ConnectError` and is real backend signal.
    """
    from flyte.errors import RuntimeSystemError

    assert not _sentry._is_exhausted_upload_retry(
        RuntimeSystemError("Unknown", "SelectCluster failed for operation=1: Internal Server Error")
    )
    assert not _sentry._is_exhausted_upload_retry(RuntimeSystemError("UploadFailed", "Failed to upload x, status 403"))
    assert not _sentry._is_exhausted_upload_retry(RuntimeSystemError("UploadUrlExpired", "the pre-signed URL expired"))


def test_exhausted_upload_filter_tracks_the_code_data_actually_raises():
    """Pin the premise: `_sentry` reads the code out of `flyte.remote._data`, so a rename there
    must not silently turn this filter off."""
    from flyte.errors import RuntimeSystemError
    from flyte.remote._data import _RETRIES_EXHAUSTED_CODE

    assert _sentry._is_exhausted_upload_retry(RuntimeSystemError(_RETRIES_EXHAUSTED_CODE, "after 3 retries"))


_TELEMETRY_VARS = ("DO_NOT_TRACK", "FLYTE_DISABLE_TELEMETRY", "FLYTE_DISABLE_SENTRY")


@pytest.mark.parametrize("var", _TELEMETRY_VARS)
@pytest.mark.parametrize("value", ["true", "1", "yes", "TRUE", " true "])
def test_is_disabled_honours_every_opt_out(monkeypatch, var, value):
    for v in _TELEMETRY_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv(var, value)
    assert _sentry._is_disabled()


@pytest.mark.parametrize("value", ["", "false", "0", "no"])
def test_is_disabled_off_by_default(monkeypatch, value):
    for v in _TELEMETRY_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("DO_NOT_TRACK", value)
    assert not _sentry._is_disabled()


@pytest.mark.parametrize("disabled", [True, False])
def test_init_respects_do_not_track(monkeypatch, disabled):
    for v in _TELEMETRY_VARS:
        monkeypatch.delenv(v, raising=False)
    if disabled:
        monkeypatch.setenv("DO_NOT_TRACK", "1")
    monkeypatch.setattr(_sentry, "_is_dev_mode", lambda: False)
    monkeypatch.setattr(_sentry, "_is_test_run", lambda: False)
    monkeypatch.setitem(_sentry._state, "initialized", False)
    with mock.patch("sentry_sdk.init") as init_mock, mock.patch("atexit.register"):
        _sentry.init()
    assert init_mock.called is not disabled

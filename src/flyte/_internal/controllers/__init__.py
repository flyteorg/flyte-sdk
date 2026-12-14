import concurrent.futures
import threading
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Protocol, Tuple, TypeVar

from flyte._task import TaskTemplate
from flyte.models import ActionID, NativeInterface

if TYPE_CHECKING:
    from flyte.remote._task import TaskDetails

from ._trace import TraceInfo

__all__ = ["Controller", "ControllerType", "TraceInfo", "create_controller", "get_controller"]


if TYPE_CHECKING:
    import concurrent.futures

ControllerType = Literal["local", "remote", "rust"]

R = TypeVar("R")


class Controller(Protocol):
    """
    Controller interface, that is used to execute tasks. The implementation of this interface,
    can execute tasks in different ways, such as locally, remotely etc.
    """

    async def submit(self, _task: TaskTemplate, *args, **kwargs) -> Any:
        """
        Submit a node to the controller asynchronously and wait for the result. This is async and will block
        the current coroutine until the result is available.
        """
        ...

    def submit_sync(self, _task: TaskTemplate, *args, **kwargs) -> concurrent.futures.Future:
        """
        This should call the async submit method above, but return a concurrent Future object that can be
        used in a blocking wait or wrapped in an async future. This is called when
          a) a synchronous task is kicked off locally,
          b) a running task (of either kind) kicks off a downstream synchronous task.
        """
        ...

    async def submit_task_ref(self, _task: "TaskDetails", *args, **kwargs) -> Any:
        """
        Submit a task reference to the controller asynchronously and wait for the result. This is async and will block
        the current coroutine until the result is available.
        """
        ...

    async def finalize_parent_action(self, action_id: ActionID):
        """
        Finalize the parent action. This can be called to cleanup the action and should be called after the parent
        task completes

        Args:
            action_id: Action ID
        """
        ...

    async def watch_for_errors(self): ...

    async def get_action_outputs(
        self, _interface: NativeInterface, _func: Callable, *args, **kwargs
    ) -> Tuple[TraceInfo, bool]:
        """
        This method returns the outputs of the action, if it is available.

        Args:
            _interface: NativeInterface
            _func: Function name
            args: Arguments
            kwargs: Keyword arguments

        Returns:
            TraceInfo object and a boolean indicating if the action was found.
        if boolean is False, it means the action is not found and the TraceInfo object will have only min info
        """

    async def record_trace(self, info: TraceInfo):
        """
        Record a trace action. This is used to record the trace of the action and should be called when the action
        is completed.

        Args:
            info: Trace information
        """
        ...

    async def register_action(self, spec: Any):
        """
        Register a child action whose result arrives inline on its updates: a condition (`_Condition`) or a session
        (`_Session`). Returns once it is enqueued.

        Args:
            spec: The condition or session to register
        """
        ...

    async def wait_for_registered_action(self, spec: Any) -> Any:
        """
        Wait for a registered action's result: a condition's signalled payload, or a session's address.

        Args:
            spec: A condition or session passed to `register_action`
        """
        ...

    async def abort_registered_action(self, spec: Any, reason: str = ""):
        """
        Abort a registered action and stop tracking it. Safe to call more than once.

        Args:
            spec: A condition or session passed to `register_action`
            reason: Why it is aborted
        """
        ...

    async def stop(self):
        """
        Stops the engine and should be called when the engine is no longer needed.
        """
        ...


# Internal state holder
class _ControllerState:
    controller: Optional[Controller] = None
    lock = threading.Lock()


def get_controller() -> Controller:
    """
    Get the controller instance. Raise an error if it has not been created.
    """
    if _ControllerState.controller is not None:
        return _ControllerState.controller
    raise RuntimeError("Controller is not initialized. Please call create_controller() first.")


def _rust_controller_can_authenticate(kwargs: dict[str, Any]) -> bool:
    """Whether the Rust controller supports the pod's way of authenticating, warning when it does not.

    It supports the injected api key, a workload token and a token command (`ExternalCommand`). With
    anything else it would have no credentials and a malformed endpoint, so the caller uses the
    default controller, which supports them all.
    """
    from flyte._logging import logger

    auth_type = kwargs.get("auth_type")
    if auth_type not in (None, "WorkloadToken", "ExternalCommand"):
        logger.warning(
            f"The Rust controller does not support auth type '{auth_type}'; using the default controller instead."
        )
        return False
    if kwargs.get("proxy_command"):
        logger.warning(
            "The Rust controller does not support a proxy token command (FLYTE_AUTH_PROXY_COMMAND); "
            "using the default controller instead."
        )
        return False
    return True


def _rust_controller_trusted_certs(kwargs: dict[str, Any], endpoint: str | None) -> bytes | None:
    """The PEM certificates the Rust controller trusts in place of the system roots, or None for those.

    Resolved as the Python client resolves them (`_resolve_tls_ca_cert`), so the two controllers
    connect to the control plane the same way: told not to verify, the pod trusts the certificate
    chain the control plane presents; given a CA file, it trusts that.
    """
    if kwargs.get("insecure"):
        return None
    if kwargs.get("insecure_skip_verify"):
        from flyte.remote._client.auth._session import _bootstrap_ssl_from_server

        if endpoint is None:
            # With an api key the Rust controller connects to the endpoint inside the key.
            from flyte.remote._client.auth._auth_utils import decode_api_key

            endpoint = decode_api_key(kwargs["api_key"])[0]
        return _bootstrap_ssl_from_server(endpoint)
    if ca_cert_file_path := kwargs.get("ca_cert_file_path"):
        with open(ca_cert_file_path, "rb") as f:
            return f.read()
    return None


def create_controller(
    ct: ControllerType,
    **kwargs,
) -> Controller:
    """
    Create a new instance of the controller, based on the kind and the given configuration.
    """
    controller: Controller
    if ct == "rust" and not _rust_controller_can_authenticate(kwargs):
        ct = "remote"
    match ct:
        case "local":
            from ._local_controller import LocalController

            controller = LocalController()
        case "remote":
            from flyte._internal.controllers.remote import create_remote_controller

            controller = create_remote_controller(**kwargs)
            # from flyte._internal.controllers.remote._r_controller import RemoteController

            # controller = RemoteController(endpoint="http://host.docker.internal:8090", workers=10,
            # max_system_retries=5)
            # controller = RemoteController(workers=10, max_system_retries=5)
        case "hybrid":
            from flyte._internal.controllers.remote._r_controller import RemoteController

            controller = RemoteController(endpoint="http://host.docker.internal:8090", workers=10, max_system_retries=5)
            # controller = RemoteController(workers=10, max_system_retries=5)
        case "rust":
            # Rust controller - works for both local (endpoint-based) and remote (API key from env)
            from flyte._internal.controllers.remote._r_controller import RemoteController

            # Extract endpoint if provided, otherwise Rust controller will use API key from env var
            endpoint = kwargs.get("endpoint")
            # Task pods with workload identity authenticate with their own service-account token.
            workload_token = kwargs.get("auth_type") == "WorkloadToken"
            # Task pods given a token command (short-lived tokens, no api key) run it for a token.
            auth_command = kwargs.get("command") if kwargs.get("auth_type") == "ExternalCommand" else None
            if not (kwargs.get("api_key") or workload_token or auth_command) and kwargs.get("insecure") is False:
                # A task pod told its control plane is not plaintext, with no api key, no token command
                # and no workload identity, has nothing to authenticate with. The controller would only
                # find out at its first launch, with an error that does not say so.
                from flyte.errors import RuntimeUserError

                raise RuntimeUserError(
                    "NoCredentials",
                    "The Rust controller has no credentials: this pod has no injected API key, no token "
                    "command (FLYTE_AUTH_TYPE=ExternalCommand with FLYTE_AUTH_COMMAND) and no workload "
                    "identity. Give the task environment one of them.",
                )
            # Rust requires scheme prefix (http:// or https://)
            if endpoint and not endpoint.startswith(("http://", "https://")):
                # A task pod is always told whether its control plane is plaintext (`insecure`, from
                # `init_in_cluster`). A caller that says nothing keeps the older rule below.
                told_tls = kwargs.get("insecure") is False
                if (workload_token or auth_command) and (endpoint.startswith("dns:///") or told_tls):
                    # The platform names the control plane as dns:///<host> or as a bare host: TLS
                    # unless the pod was told it is insecure, as the Python client decides.
                    scheme = "http" if kwargs.get("insecure") else "https"
                    endpoint = f"{scheme}://{endpoint.removeprefix('dns:///')}"
                else:
                    # Default to http:// for local endpoints (a bare host:port).
                    endpoint = f"http://{endpoint}"
            # Trust what the Python client would: the control plane's own chain when told not to
            # verify it, or the given CA file.
            ca_cert_pem = _rust_controller_trusted_certs(kwargs, endpoint)
            try:
                controller = RemoteController(
                    endpoint=endpoint,
                    workers=10,
                    max_system_retries=5,
                    workload_token=workload_token,
                    auth_command=auth_command,
                    ca_cert_pem=ca_cert_pem,
                )
            except TypeError:
                if not (auth_command or ca_cert_pem):
                    raise
                # An installed flyte_controller_base that predates token commands or custom
                # certificates rejects the argument, before it connects to anything.
                from flyte._internal.controllers.remote import create_remote_controller
                from flyte._logging import logger

                unsupported = " and ".join(
                    name
                    for name, used in (
                        ("a token command (auth type 'ExternalCommand')", auth_command),
                        ("custom certificates (_U_INSECURE_SKIP_VERIFY, ca_cert_file_path)", ca_cert_pem),
                    )
                    if used
                )
                logger.warning(
                    f"The installed flyte_controller_base does not support {unsupported}; "
                    "using the default controller instead."
                )
                controller = create_remote_controller(**kwargs)
        case _:
            raise ValueError(f"{ct} is not a valid controller type.")

    with _ControllerState.lock:
        _ControllerState.controller = controller
        return controller

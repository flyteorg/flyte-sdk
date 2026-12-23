"""
Exceptions raised by Union.

These errors are raised when the underlying task execution fails, either because of a user error, system error or an
unknown error.
"""

from dataclasses import dataclass
from typing import Literal

ErrorKind = Literal["system", "unknown", "user"]


def silence_polling_error(loop, context):
    """
    Suppress specific polling errors in the event loop.
    """
    exc = context.get("exception")
    if isinstance(exc, BlockingIOError):
        return  # suppress
    loop.default_exception_handler(context)


class BaseRuntimeError(RuntimeError):
    """
    Base class for all Union runtime errors. These errors are raised when the underlying task execution fails, either
    because of a user error, system error or an unknown error.
    """

    def __init__(self, code: str, kind: ErrorKind, root_cause_message: str, worker: str | None = None):
        super().__init__(root_cause_message)
        self.code = code
        self.kind = kind
        self.worker = worker

    def _reraise(self, *_args):
        """Re-raise this error when user code mistakenly treats it as a value.

        When `flyte.map` is called with `return_exceptions=True`, exceptions are
        returned as values. If user code then performs arithmetic on them (e.g.
        `sum(results)`), this surfaces the *real* subtask error instead of a
        confusing `TypeError`.
        """
        raise self

    __add__ = _reraise
    __radd__ = _reraise
    __sub__ = _reraise
    __rsub__ = _reraise
    __mul__ = _reraise
    __rmul__ = _reraise
    __truediv__ = _reraise
    __rtruediv__ = _reraise
    __floordiv__ = _reraise
    __rfloordiv__ = _reraise


class InitializationError(BaseRuntimeError):
    """
    This error is raised when the Union system is tried to access without being initialized.
    """


class RuntimeSystemError(BaseRuntimeError):
    """
    This error is raised when the underlying task execution fails because of a system error. This could be a bug in the
    Union system or a bug in the user's code.
    """

    def __init__(self, code: str, message: str, worker: str | None = None):
        super().__init__(code, "system", message, worker)


class UnionRpcError(RuntimeSystemError):
    """
    This error is raised when communication with the Union server fails.
    """


class RuntimeUserError(BaseRuntimeError):
    """
    This error is raised when the underlying task execution fails because of an error in the user's code.
    """

    def __init__(self, code: str, message: str, worker: str | None = None):
        super().__init__(code, "user", message, worker)


class RuntimeUnknownError(BaseRuntimeError):
    """
    This error is raised when the underlying task execution fails because of an unknown error.
    """

    def __init__(self, code: str, message: str, worker: str | None = None):
        super().__init__(code, "unknown", message, worker)


class OOMError(RuntimeUserError):
    """
    This error is raised when the underlying task execution fails because of an out-of-memory error.
    """


class EphemeralStorageLimitExceededError(RuntimeUserError):
    """
    This error is raised when the underlying task execution fails because the task wrote more to local disk than
    an ephemeral storage limit allows, so its pod was evicted. The error message says which limit was exceeded:

    - The limit of the pod or of a container, which is the `disk` value of the task's `flyte.Resources`. Raise
      `disk`, for example with `task.override(resources=flyte.Resources(disk=...))`.
    - The size limit of an `emptyDir` volume, which is set on the volume, for example in the task's pod template,
      and does not follow `disk`. Raise that volume's size limit.

    Running the task again unchanged fails the same way. Change the limit that was exceeded, or write less to
    local disk.
    """


class NodePressureEvictionError(RuntimeUserError):
    """
    This error is raised when the underlying task execution fails because its pod was evicted from a node that ran
    low on memory or disk while the task was using more of that resource than it requested.

    A task that stays within its requests is not charged for the pressure on its node: that eviction is retried by
    the platform as a system failure. To avoid this error, request what the task actually uses, by raising `memory`
    or `disk` in the task's `flyte.Resources`.
    """


GPU_FAULT_CODES: tuple[str, ...] = (
    "GpuXidError",
    "GpuFallenOffBus",
    "GpuEccUncorrectable",
    "GpuRowRemapPending",
    "GpuNvlinkError",
    "GpuGspError",
)
"""
The error codes the backend puts on a failure it attributed to a GPU or NVSwitch fault. GpuXidError is the catch-all
for a fault with no more specific code, the rest name a class of trouble a user or an operator can act on. Any of them
converts to a GPU fault error in the SDK.
"""


class GPUFaultError(BaseRuntimeError):
    """
    This error is raised when the backend attributed the task failure to a GPU or NVSwitch fault that the GPU health
    daemon observed on the node, such as an Xid 31 (a GPU memory page fault) or an Xid 79 (the GPU fell off the bus).

    Catch this class to handle every GPU fault. It is the base of both concrete errors, GPUFaultUserError for a fault
    the workload caused and GPUFaultSystemError for a hardware fault, so one except clause covers both, and the code,
    severity and xid attributes are there to branch on afterwards.

    The two do not reach user code on the same terms. A user severity Xid (13, 31, 43, 45) is the workload's own
    doing, it will fault again if it is replayed unchanged, so the backend charges it to the task's own retry budget
    and this error surfaces as soon as that budget is spent. A critical hardware fault is not the workload's doing, so
    the platform retries it without charging the user's budget, which means user code sees a critical fault only after
    platform policy has given up on it. Those retries can land on the same node or GPU. Neither one is a signal to
    retry in place: a user fault has already exhausted its own retries by the time it is raised, and a critical fault
    has already been retried by the platform.

    This exception and its fields appear when the platform classified the fault and supplied the typed fault data with
    the failure. On a platform or a version that did not, the same failure arrives as a generic runtime error with no
    fault attributes on it, so user code must not depend on this exception firing. Write the handler for the case where
    it does, and keep whatever handles an ordinary task failure for the case where it does not.

    The fault attributes are read from the typed fault and are absent when the failure carried none, so any of them can
    be None and they should be read defensively. The message still leads with the driver's own sentence either way.
    """

    def __init__(
        self,
        code: str,
        kind: ErrorKind,
        message: str,
        worker: str | None = None,
        *,
        fault_kind: str | None = None,
        fault_code: int | None = None,
        fault_name: str | None = None,
        severity: str | None = None,
        gpu_uuid: str | None = None,
        gpu_index: int | None = None,
        node: str | None = None,
        pci_bus_id: str | None = None,
        process: str | None = None,
    ):
        # Named explicitly rather than through super(): the concrete errors below mix this class with RuntimeUserError
        # and RuntimeSystemError, whose own initializers fix the kind and take one argument fewer.
        BaseRuntimeError.__init__(self, code, kind, message, worker)
        self.fault_kind = fault_kind
        self.fault_code = fault_code
        self.fault_name = fault_name
        self.severity = severity
        self.gpu_uuid = gpu_uuid
        self.gpu_index = gpu_index
        self.node = node
        self.pci_bus_id = pci_bus_id
        self.process = process

    @property
    def xid(self) -> int | None:
        """
        The NVIDIA Xid number of the fault, or None when the fault was an NVSwitch SXid or when the number could not
        be determined. Xid and SXid numbers share a numbering space but not a meaning, so a number alone never
        identifies a fault, read fault_kind together with fault_code to tell them apart.
        """
        return self.fault_code if self.fault_kind == "xid" else None

    @property
    def sxid(self) -> int | None:
        """
        The NVSwitch SXid number of the fault, or None when the fault was a GPU Xid or when the number could not be
        determined.
        """
        return self.fault_code if self.fault_kind == "sxid" else None


class GPUFaultUserError(GPUFaultError, RuntimeUserError):
    """
    This error is raised when the GPU fault the backend attributed the failure to was the workload's own doing, for
    example an out-of-bounds access that the driver reported as an Xid 31. The GPU itself is fine once the process is
    gone, so the failure was charged to the task's own retry budget.
    """

    def __init__(self, code: str, message: str, worker: str | None = None, **fault):
        GPUFaultError.__init__(self, code, "user", message, worker, **fault)


class GPUFaultSystemError(GPUFaultError, RuntimeSystemError):
    """
    This error is raised when the GPU fault the backend attributed the failure to condemned the device or the node,
    for example an uncorrectable ECC error or a GPU that fell off the bus. The workload did not cause it, so the
    platform retried the task on its own budget before this error reached user code.
    """

    def __init__(self, code: str, message: str, worker: str | None = None, **fault):
        GPUFaultError.__init__(self, code, "system", message, worker, **fault)


class TaskInterruptedError(RuntimeUserError):
    """
    This error is raised when the underlying task execution is interrupted.
    """


class PrimaryContainerNotFoundError(RuntimeUserError):
    """
    This error is raised when the primary container is not found.
    """


class TaskTimeoutError(RuntimeUserError):
    """
    This error is raised when a task exceeds one of its `flyte.Timeout` bounds. The subclasses
    below say which bound fired; this base class is raised when the server does not report it.
    """

    def __init__(self, message: str, code: str = "TaskTimeoutError"):
        super().__init__(code, message, "user")


class MaxQueuedTimeExceededError(TaskTimeoutError):
    """
    This error is raised when a task waits longer than `flyte.Timeout.max_queued_time` before it
    starts running, e.g. because no node can satisfy its resource request.
    """

    def __init__(self, message: str):
        super().__init__(message, code="MaxQueuedTimeExceededError")


class MaxRuntimeExceededError(TaskTimeoutError):
    """
    This error is raised when a task runs for longer than `flyte.Timeout.max_runtime`.
    """

    def __init__(self, message: str):
        super().__init__(message, code="MaxRuntimeExceededError")


class DeadlineExceededError(TaskTimeoutError):
    """
    This error is raised when a task does not finish within `flyte.Timeout.deadline`, across all attempts.
    """

    def __init__(self, message: str):
        super().__init__(message, code="DeadlineExceededError")


class ConditionTimedoutError(RuntimeUserError):
    """
    This error is raised when a condition is not signaled within its specified timeout.
    """

    def __init__(self, message: str):
        super().__init__("ConditionTimedoutError", message, "user")


class RetriesExhaustedError(RuntimeUserError):
    """
    This error is raised when the underlying task execution fails after all retries have been exhausted.
    """


class InvalidImageNameError(RuntimeUserError):
    """
    This error is raised when the image name is invalid.
    """


class ImagePullBackOffError(RuntimeUserError):
    """
    This error is raised when the image cannot be pulled.
    """


class CustomError(RuntimeUserError):
    """
    This error is raised when the user raises a custom error.
    """

    def __init__(self, code: str, message: str):
        super().__init__(code, message, "user")

    @classmethod
    def from_exception(cls, e: Exception):
        """
        Create a CustomError from an exception. The exception's class name is used as the error code, and the error
        message includes the error kind and details.
        """
        name = e.__class__.__name__
        message = str(e)
        new_exc = cls(name, f"{name}: {message}" if message else name)
        new_exc.__cause__ = e
        return new_exc


class NotInTaskContextError(RuntimeUserError):
    """
    This error is raised when the user tries to access the task context outside of a task.
    """


class ActionNotFoundError(RuntimeError):
    """
    This error is raised when the user tries to access an action that does not exist.
    """


class RemoteTaskNotFoundError(RuntimeUserError):
    """
    This error is raised when the user tries to access a task that does not exist.
    """

    CODE = "RemoteTaskNotFoundError"

    def __init__(self, message: str):
        super().__init__(self.CODE, message, "user")


class RemoteTaskUsageError(RuntimeUserError):
    """
    This error is raised when the user tries to access a task that does not exist.
    """

    CODE = "RemoteTaskUsageError"

    def __init__(self, message: str):
        super().__init__(self.CODE, message, "user")


class LogsNotYetAvailableError(BaseRuntimeError):
    """
    This error is raised when the logs are not yet available for a task.
    """

    def __init__(self, message: str):
        super().__init__("LogsNotYetAvailable", "system", message, None)


class RuntimeDataValidationError(RuntimeUserError):
    """
    This error is raised when the user tries to access a resource that does not exist or is invalid.
    """

    def __init__(self, var: str, e: Exception | str, task_name: str = ""):
        super().__init__(
            "DataValidationError", f"In task {task_name} variable {var}, failed to serialize/deserialize because of {e}"
        )


class DeploymentError(RuntimeUserError):
    """
    This error is raised when the deployment of a task fails, or some preconditions for deployment are not met.
    """

    def __init__(self, message: str):
        super().__init__("DeploymentError", message, "user")


class ImageBuildError(RuntimeUserError):
    """
    This error is raised when the image build fails.
    """

    def __init__(self, message: str):
        super().__init__("ImageBuildError", message, "user")


class ModuleLoadError(RuntimeUserError):
    """
    This error is raised when the module cannot be loaded, either because it does not exist or because of a
     syntax error.
    """

    def __init__(self, message: str):
        super().__init__("ModuleLoadError", message, "user")


class InlineIOMaxBytesBreached(RuntimeUserError):
    """
    This error is raised when the inline IO max bytes limit is breached.
    This can be adjusted per task by setting max_inline_io_bytes in the task definition.
    """

    def __init__(self, message: str):
        super().__init__("InlineIOMaxBytesBreached", message, "user")


class ActionAbortedError(RuntimeUserError):
    """
    This error is raised when an action was aborted, externally. The parent action will raise this error.
    """

    def __init__(self, message: str):
        super().__init__("ActionAbortedError", message, "user")


@dataclass(frozen=True)
class OrgLimit:
    """
    The org limit a request was refused at, as the server reported it.

    Attributes:
        limit: The limit's name, e.g. `max_concurrent_runs`.
        ceiling: The org's current value for the limit.
        current: The org's usage before the request.
        requested: How much the request would have added.
        tier_default: The limit's default for the org's tier; None when the server didn't say or the org's plan has
            no tier defaults. It differs from `ceiling` when the org's limit was raised (or lowered) for it.
        upgrade_url: Where to ask for the limit to be raised; empty when the server didn't say.
        tier: The tier `tier_default` belongs to, e.g. `Teams` or `Enterprise`; empty when the server didn't say.
    """

    limit: str
    ceiling: int
    current: int
    requested: int
    tier_default: int | None = None
    upgrade_url: str = ""
    tier: str = ""


class OrgLimitExceededError(RuntimeUserError):
    """
    This error is raised when the server refuses a request because the organization is at one of its limits, for
    example `max_actions_per_run` or `max_clusters`. Retrying does not help: the limit has to be raised. `org_limit`
    holds the limit's name and numbers, when the server sent them.
    """

    def __init__(self, message: str, org_limit: OrgLimit | None = None):
        super().__init__("OrgLimitExceeded", message, "user")
        self.org_limit = org_limit


class OrgEntitlementRequiredError(RuntimeUserError):
    """
    This error is raised when the server refuses a request because the organization isn't entitled to a capability,
    for example a private control plane endpoint. Retrying does not help: the org's plan has to include it.

    Attributes:
        entitlement: The entitlement's name, e.g. `private_control_plane_endpoint`.
        values: For a list entitlement (e.g. `allowed_clouds`), the requested values the org isn't entitled to.
        upgrade_url: Where to ask for the entitlement; empty when the server didn't say.
    """

    def __init__(self, message: str, entitlement: str = "", values: list[str] | None = None, upgrade_url: str = ""):
        super().__init__("OrgEntitlementRequired", message, "user")
        self.entitlement = entitlement
        self.values = list(values or [])
        self.upgrade_url = upgrade_url


class SlowDownError(RuntimeUserError):
    """
    This error is raised when the user tries to access a resource that does not exist or is invalid.
    """

    def __init__(self, message: str):
        super().__init__("SlowDownError", message, "user")


class ResourceExhaustedError(SlowDownError):
    """
    This error is raised when the server refuses a request for now, for example because the organization is at its
    `max_concurrent_runs` or `max_queue_depth`: it succeeds once running work finishes. `org_limit` holds the limit's
    name and numbers, when the server sent them.
    """

    def __init__(self, message: str, org_limit: OrgLimit | None = None):
        super().__init__(message)
        self.org_limit = org_limit


class OnlyAsyncIOSupportedError(RuntimeUserError):
    """
    This error is raised when the user tries to use sync IO in an async task.
    """

    def __init__(self, message: str):
        super().__init__("OnlyAsyncIOSupportedError", message, "user")


class ParameterMaterializationError(RuntimeUserError):
    """
    This error is raised when the user tries to use a Parameter in an App, that has delayed Materialization,
    but the materialization fails.
    """

    def __init__(self, message: str):
        super().__init__("ParameterMaterializationError", message, "user")


class RestrictedTypeError(RuntimeUserError):
    """
    This error is raised when the user uses a restricted type, for example current a Tuple is not supported for one
     value.
    """

    def __init__(self, message: str):
        super().__init__("RestrictedTypeUsage", message, "user")


class CodeBundleError(RuntimeUserError):
    """
    This error is raised when the code bundle cannot be created, for example when no files are found to bundle.
    """

    def __init__(self, message: str):
        super().__init__("CodeBundleError", message, "user")


class SyncTaskCallInAsyncContextError(RuntimeUserError):
    """
    This error is raised when a sync task is invoked in a blocking way (`task(...)`) from inside an async
    task. That call would block the event loop that drives the parent task — the same loop the runtime uses
    to watch the controller for failures — so a controller/informer outage would leave the process stuck
    forever. Use `await task.aio(...)` instead.
    """

    def __init__(self, message: str):
        super().__init__("SyncTaskCallInAsyncContextError", message, "user")


class TraceDoesNotAllowNestedTasksError(RuntimeUserError):
    """
    This error is raised when the user tries to use a task from within a trace. Tasks can be nested under tasks
    not traces.
    """

    def __init__(self, message: str):
        super().__init__("TraceDoesNotAllowNestedTasksError", message)


class InvalidPackageError(RuntimeUserError):
    """Raised when an invalid system package is detected during image build."""

    def __init__(self, package_name: str, original_error: str):
        self.package_name = package_name
        self.original_error = original_error
        super().__init__(
            "InvalidPackageError",
            f"Invalid system package detected: '{package_name}'. "
            f"This package does not exist in apt repositories. "
            f"Error: {original_error}",
        )


class NonRecoverableError(RuntimeUserError):
    """
    Raised when an error is encountered that is not recoverable. Retries are irrelevant.
    """

    def __init__(self, message: str, code: str = "NonRecoverableError"):
        super().__init__(code, message)


class ConditionAlreadyExistsError(RuntimeUserError):
    """
    This error is raised when the user tries to create a condition that already exists within the action.
    """

    def __init__(self, message: str):
        super().__init__("ConditionAlreadyExistsError", message, "user")


class ConditionFailedError(RuntimeUserError):
    """
    This error is raised when a condition fails during execution.

    This can happen when the backend encounters an error while processing the condition,
    or when the condition is explicitly marked as failed by the system.
    """

    def __init__(self, message: str):
        super().__init__("ConditionFailedError", message, "user")


class ConditionNotFoundError(RuntimeUserError):
    """
    This error is raised when the user tries to access a condition that does not exist.
    """

    def __init__(self, message: str):
        super().__init__("ConditionNotFoundError", message, "user")


class AppleSiliconError(RuntimeUserError):
    """
    Base class for errors of the devbox-local Apple Silicon accelerator, requested with
    `flyte.Resources(gpu="AppleSilicon")`. Each subclass carries one of the named codes in
    `APPLE_SILICON_ERRORS_BY_CODE`, so a workload that cannot get the Mac's Metal GPU fails with the reason rather than
    falling back to the CPU. `recoverable` says whether retrying the workload can help.
    """

    code_name = "APPLE_SILICON_ERROR"
    recoverable = True

    def __init__(self, message: str, worker: str | None = None):
        super().__init__(self.code_name, message, worker)


class AppleSiliconNotAvailableError(AppleSiliconError):
    """
    Raised when `gpu="AppleSilicon"` is requested anywhere but a devbox on an Apple Silicon Mac: another OS or
    architecture, a devbox started without `--apple-silicon`, or a remote cluster.
    """

    code_name = "APPLE_SILICON_NOT_AVAILABLE"
    recoverable = False


class AppleSiliconHostExecFailedError(AppleSiliconError):
    """
    Raised when an Apple Silicon workload could not run on the Mac: its environment could not be built (e.g. `uv` is
    missing, or a package has no macOS wheel), its entrypoint could not start, or the bridge refused it.
    """

    code_name = "APPLE_SILICON_HOST_EXEC_FAILED"
    recoverable = False


class AppleSiliconDaemonStartFailedError(AppleSiliconError):
    """
    Raised when the host-side MLX daemon serving an Apple Silicon workload in container mode fails to start.
    """

    code_name = "APPLE_SILICON_DAEMON_START_FAILED"
    recoverable = False


class AppleSiliconDaemonOOMError(AppleSiliconError):
    """
    Raised when the host process of an Apple Silicon workload (its code, or its MLX daemon) is killed for running out
    of memory.
    """

    code_name = "APPLE_SILICON_DAEMON_OOM"


class AppleSiliconModelNotFoundError(AppleSiliconError):
    """
    Raised when the model an Apple Silicon workload asks the MLX daemon to serve cannot be found or loaded.
    """

    code_name = "APPLE_SILICON_MODEL_NOT_FOUND"
    recoverable = False


class AppleSiliconBridgeUnreachableError(AppleSiliconError):
    """
    Raised when a container cannot reach the devbox's host-side Apple Silicon bridge, or the bridge lost track of the
    workload's host process.
    """

    code_name = "APPLE_SILICON_BRIDGE_UNREACHABLE"


APPLE_SILICON_ERRORS_BY_CODE: dict[str, type[AppleSiliconError]] = {
    cls.code_name: cls
    for cls in (
        AppleSiliconNotAvailableError,
        AppleSiliconHostExecFailedError,
        AppleSiliconDaemonStartFailedError,
        AppleSiliconDaemonOOMError,
        AppleSiliconModelNotFoundError,
        AppleSiliconBridgeUnreachableError,
    )
}
"""
The named error codes of the Apple Silicon accelerator, each mapped to the error raised for it.
"""

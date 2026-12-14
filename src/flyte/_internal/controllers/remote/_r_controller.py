from __future__ import annotations

import asyncio
import concurrent.futures
import os
import threading
import uuid
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from types import FunctionType
from typing import TYPE_CHECKING, Any, DefaultDict, Tuple, TypeVar, cast

from flyte_controller_base import Action, BaseController
from flyteidl2.common import identifier_pb2, phase_pb2

import flyte
import flyte.errors
import flyte.storage as storage
from flyte._code_bundle import build_pkl_bundle
from flyte._context import internal_ctx
from flyte._internal.controllers import TraceInfo
from flyte._internal.controllers.remote._action import TERMINAL_PHASES
from flyte._internal.controllers.remote._controller import child_overrides
from flyte._internal.controllers.remote._org_limits import rust_client_error
from flyte._internal.controllers.remote._service_protocol import use_actions_service
from flyte._internal.runtime import convert, io
from flyte._internal.runtime.task_serde import translate_task_to_wire
from flyte._internal.runtime.types_serde import transform_native_to_typed_interface
from flyte._logging import logger
from flyte._task import TaskTemplate
from flyte._utils.helpers import _selector_policy
from flyte.models import MAX_INLINE_IO_BYTES, ActionID, NativeInterface, SerializationContext, TaskContext
from flyte.remote._task import TaskDetails

if TYPE_CHECKING:
    from flyte._internal.controllers.remote._input_overrides import ChildOverrides

R = TypeVar("R")

MAX_TRACE_BYTES = MAX_INLINE_IO_BYTES


async def upload_inputs_with_retry(serialized_inputs: bytes, inputs_uri: str, max_bytes: int) -> None:
    """
    Upload inputs to the specified URI with error handling.

    Args:
        serialized_inputs: The serialized inputs to upload
        inputs_uri: The destination URI
        max_bytes: Maximum number of bytes to read from the input stream

    Raises:
        RuntimeSystemError: If the upload fails
    """
    if len(serialized_inputs) > max_bytes:
        raise flyte.errors.InlineIOMaxBytesBreached(
            f"Inputs exceed max_bytes limit of {max_bytes / 1024 / 1024} MB,"
            f" actual size: {len(serialized_inputs) / 1024 / 1024} MB"
        )
    try:
        # TODO Add retry decorator to this
        await storage.put_stream(serialized_inputs, to_path=inputs_uri)
    except Exception as e:
        logger.exception("Failed to upload inputs")
        raise flyte.errors.RuntimeSystemError(type(e).__name__, str(e)) from e


async def handle_action_failure(action: Action, task_name: str) -> Exception:
    """
    Handle action failure by loading error details or raising a RuntimeSystemError.

    Args:
        action: The updated action
        task_name: The name of the task

    Raises:
        Exception: The converted native exception or RuntimeSystemError
    """
    # Deserialize err from bytes if present
    from flyteidl2.core import execution_pb2

    err = None
    if action.err_bytes:
        err_pb = execution_pb2.ExecutionError()
        err_pb.ParseFromString(action.err_bytes)
        err = err_pb

    err = err or action.client_err
    # `client_err` from the Rust controller is a string representation of the underlying
    # tonic Status, not an ExecutionError or Exception. Wrap it so downstream conversion
    # sees something with `.code` (or short-circuits via `isinstance(Exception)`).
    if isinstance(err, str):
        err = rust_client_error(err)
    if not err and action.phase_value == phase_pb2.ACTION_PHASE_FAILED:
        logger.error(f"Server reported failure for action {action.name}, checking error file.")
        try:
            # Deserialize action_id to get the name
            action_id_pb = identifier_pb2.ActionIdentifier()
            action_id_pb.ParseFromString(action.action_id_bytes)
            error_path = io.error_path(f"{action.run_output_base}/{action_id_pb.name}/1")
            err = await io.load_error(error_path)
        except Exception as e:
            logger.exception("Failed to load error file", e)
            err = flyte.errors.RuntimeSystemError(type(e).__name__, f"Failed to load error file: {e}")
    else:
        # Deserialize action_id to get the name for logging
        action_id_pb = identifier_pb2.ActionIdentifier()
        action_id_pb.ParseFromString(action.action_id_bytes)
        logger.error(f"Server reported failure for action {action_id_pb.name}, error: {err}")

    exc = convert.convert_error_to_native(err)
    if not exc:
        return flyte.errors.RuntimeSystemError("UnableToConvertError", f"Error in task {task_name}: {err}")
    return exc


async def load_and_convert_outputs(iface: NativeInterface, realized_outputs_uri: str, max_bytes: int) -> Any:
    """
    Load outputs from the given URI and convert them to native format.

    Args:
        iface: The Native interface
        realized_outputs_uri: The URI where outputs are stored
        max_bytes: Maximum number of bytes to read from the output file

    Returns:
        The converted native outputs
    """
    outputs_file_path = io.outputs_path(realized_outputs_uri)
    outputs = await io.load_outputs(outputs_file_path, max_bytes=max_bytes)
    return await convert.convert_outputs_to_native(iface, outputs)


def _reject_applied_overrides(overrides: ChildOverrides | None, action_name: str) -> None:
    """Fail an override this controller cannot record.

    It enqueues through the queue service, whose EnqueueActionRequest has no override_applied
    field, so the fork would run the override without recording it on the action. Ancestors of
    an overridden action only need the skipped cache key, which it does apply.
    """
    if overrides and overrides.applied:
        raise flyte.errors.RuntimeSystemError(
            "ActionOverrideUnsupportedError",
            f"Action {action_name} has an input or code override, but the Rust controller enqueues through the "
            f"queue service, which cannot record it. Fork this run with the Python controller.",
        )


def unique_action_name(action_id: ActionID) -> str:
    return f"{action_id.name}_{action_id.run_name}"


def _running_task(tctx):
    """
    The action of the task running in this pod. Inside a @trace, `tctx.action` is the trace's pseudo-action;
    sub-actions, trace records and lookups nest under the real task (`task_action`), as the Python controller does. A
    reusable pod's workload credential names this action, so naming the trace would fail authentication.
    """
    return tctx.task_action or tctx.action


class RemoteController(BaseController):
    """
    This a specialized controller that wraps the core controller and performs IO, serialization and deserialization
    """

    def __new__(
        cls,
        endpoint: str | None = None,
        workers: int = 20,
        max_system_retries: int = 10,  # TODO: pass in Rust controller (hard-coded MAX_RETRIES = 5 in core.rs)
        workload_token: bool = False,
        auth_command: list[str] | None = None,
        ca_cert_pem: bytes | None = None,
    ):
        # No endpoint means must have the api key env var. With workload_token, the endpoint is authenticated
        # with the pod's own service-account token (_U_WORKLOAD, _U_WORKLOAD_TOKEN_FILE). With auth_command,
        # it is authenticated with the token that command prints (FLYTE_AUTH_TYPE=ExternalCommand).
        # With ca_cert_pem, exactly those certificates are trusted in place of the system roots.
        # Each is passed only when set, so an older flyte_controller_base without the argument keeps working.
        optional: dict[str, Any] = {}
        if workload_token:
            optional["workload_token"] = True
        elif auth_command:
            optional["auth_command"] = list(auth_command)
        if ca_cert_pem:
            optional["ca_cert_pem"] = ca_cert_pem
        return super().__new__(cls, endpoint=endpoint, workers=workers, **optional)

    def __init__(
        self,
        endpoint: str | None = None,
        workers: int = 20,
        max_system_retries: int = 10,  # TODO: pass in Rust controller (hard-coded MAX_RETRIES = 5 in core.rs)
        workload_token: bool = False,
        auth_command: list[str] | None = None,
        ca_cert_pem: bytes | None = None,
    ):
        default_parent_concurrency = int(os.getenv("_F_P_CNC", "1000"))
        self._default_parent_concurrency = default_parent_concurrency
        self._parent_action_semaphore: DefaultDict[str, asyncio.Semaphore] = defaultdict(
            lambda: asyncio.Semaphore(default_parent_concurrency)
        )
        self._submit_loop: asyncio.AbstractEventLoop | None = None
        self._submit_thread: threading.Thread | None = None
        # Running sessions, by action name.
        self._sessions: dict[str, Action] = {}

    def generate_task_call_sequence(self, call_key: str, tctx: TaskContext, group: str | None = None) -> int:
        """
        Generate a task call sequence for the given call identity (task identity + inputs hash)
        and the current task context. This is used to track the number of times an identical call is made
        within an action; keying by inputs keeps sequence assignment independent of async
        scheduling order across calls with different inputs. The group is folded into the
        call key because it is folded into the action name: identical calls made from
        different groups must not share a counter, or which group gets which sequence
        number would depend on scheduling order and the names would flip run-to-run.
        """
        if group:
            call_key = f"{call_key}:{group}"
        seq = tctx._call_counter.next(call_key)
        logger.info(f"For action {tctx.action.name}, task call sequence is {seq}")
        return seq

    async def _submit(self, _task: TaskTemplate, *args, **kwargs) -> Any:
        ctx = internal_ctx()
        tctx = ctx.data.task_context
        if tctx is None:
            raise flyte.errors.RuntimeSystemError("BadContext", "Task context not initialized")
        current_action_id = tctx.action

        # In the case of a regular code bundle, we will just pass it down as it is to the downstream tasks
        # It is not allowed to change the code bundle (for regular code bundles) in the middle of a run.
        code_bundle = tctx.code_bundle

        if tctx.interactive_mode or (code_bundle and code_bundle.pkl):
            logger.debug(f"Building new pkl bundle for task {_task.name}")
            code_bundle = await build_pkl_bundle(
                _task,
                upload_to_controlplane=False,
                upload_from_dataplane_base_path=tctx.run_base_dir,
            )

        inputs = await convert.convert_from_native_to_inputs(_task.native_interface, *args, **kwargs)

        root_dir = Path(code_bundle.destination).absolute() if code_bundle else Path.cwd()
        # Don't set output path in sec context because node executor will set it
        new_serialization_context = SerializationContext(
            project=current_action_id.project,
            domain=current_action_id.domain,
            org=current_action_id.org,
            code_bundle=code_bundle,
            version=tctx.version,
            # supplied version.
            # input_path=inputs_uri,
            image_cache=tctx.compiled_image_cache,
            root_dir=root_dir,
        )

        task_spec = translate_task_to_wire(_task, new_serialization_context, task_context=tctx)
        inputs_hash = convert.generate_inputs_hash_from_proto(inputs.proto_inputs)

        md = task_spec.task_template.metadata
        ignored_input_vars = []
        if len(md.cache_ignore_input_vars) > 0:
            ignored_input_vars = list(md.cache_ignore_input_vars)
        # The action name folds in only position, inputs, and per-task code identity (not the
        # full spec), so names stay stable across code-bundle changes and recovery can match
        # completed actions from a previous run.
        task_identity = convert.generate_task_identity_hash(task_spec.task_template)
        name_inputs_hash = (
            convert.generate_filtered_inputs_hash(inputs.proto_inputs, ignored_input_vars)
            if ignored_input_vars
            else inputs_hash
        )
        task_call_seq = self.generate_task_call_sequence(
            f"{task_identity}:{name_inputs_hash}",
            tctx,
            tctx.group_data.name if tctx.group_data else None,
        )
        sub_action_id, sub_action_output_path = convert.generate_sub_action_id_and_output_path(
            tctx, task_identity, name_inputs_hash, task_call_seq
        )
        logger.info(f"Sub action {sub_action_id} output path {sub_action_output_path}")

        overrides = await child_overrides(
            tctx, sub_action_id.name, _task.name, inputs.proto_inputs, _task.native_interface.inputs, code_bundle
        )
        _reject_applied_overrides(overrides, sub_action_id.name)

        serialized_inputs = inputs.proto_inputs.SerializeToString(deterministic=True)
        inputs_uri = io.inputs_path(sub_action_output_path)
        await upload_inputs_with_retry(serialized_inputs, inputs_uri, max_bytes=_task.max_inline_io_bytes)

        cache_key = None
        if (
            not (overrides and overrides.skip_cache)
            and task_spec.task_template.metadata
            and task_spec.task_template.metadata.discoverable
        ):
            discovery_version = task_spec.task_template.metadata.discovery_version
            cache_key = convert.generate_cache_key_hash(
                _task.name,
                inputs_hash,
                task_spec.task_template.interface,
                discovery_version,
                ignored_input_vars,
                inputs.proto_inputs,
            )

        # Clear to free memory
        serialized_inputs = None  # type: ignore
        inputs_hash = None  # type: ignore

        # Serialize protobuf objects to bytes for Rust interop
        sub_action_id_pb = identifier_pb2.ActionIdentifier(
            name=sub_action_id.name,
            run=identifier_pb2.RunIdentifier(
                name=current_action_id.run_name,
                project=current_action_id.project,
                domain=current_action_id.domain,
                org=current_action_id.org,
            ),
        )

        action = Action.from_task(
            sub_action_id_bytes=sub_action_id_pb.SerializeToString(),
            parent_action_name=_running_task(tctx).name,
            group_data=tctx.group_data.name if tctx.group_data else None,
            task_spec_bytes=task_spec.SerializeToString(),
            inputs_uri=inputs_uri,
            run_output_base=tctx.run_base_dir,
            cache_key=cache_key,
            queue=_task.queue,
        )

        try:
            logger.info(
                f"Submitting action Run:[{action.run_name}, Parent:[{action.parent_action_name}], "
                f"task:[{_task.name}], action:[{action.name}]"
            )
            n = await self.submit_action(action)
            logger.info(f"Action for task [{_task.name}] action id: {action.name}, completed!")
        except asyncio.CancelledError:
            # If the action is cancelled, we need to cancel the action on the server as well
            action_id_pb = identifier_pb2.ActionIdentifier()
            action_id_pb.ParseFromString(action.action_id_bytes)
            logger.info(f"Action {action_id_pb.name} cancelled, cancelling on server")
            await self.cancel_action(action)
            raise

        # If the action is aborted, we should abort the controller as well
        if n.phase_value == phase_pb2.ACTION_PHASE_ABORTED:
            n_action_id_pb = identifier_pb2.ActionIdentifier()
            n_action_id_pb.ParseFromString(n.action_id_bytes)
            logger.warning(
                f"Action {n_action_id_pb.name} was aborted, aborting current Action {current_action_id.name}"
            )
            raise flyte.errors.ActionAbortedError(
                f"Action {n_action_id_pb.name} was aborted, aborting current Action {current_action_id.name}"
            )

        if n.phase_value == phase_pb2.ACTION_PHASE_TIMED_OUT:
            n_action_id_pb = identifier_pb2.ActionIdentifier()
            n_action_id_pb.ParseFromString(n.action_id_bytes)
            logger.warning(
                f"Action {n_action_id_pb.name} timed out, raising timeout exception Action {current_action_id.name}"
            )
            err_pb = None
            if n.err_bytes:
                from flyteidl2.core import execution_pb2

                err_pb = execution_pb2.ExecutionError()
                err_pb.ParseFromString(n.err_bytes)
            raise convert.convert_timeout_error(err_pb, n_action_id_pb.name, current_action_id.name)

        if n.has_error() or n.phase_value == phase_pb2.ACTION_PHASE_FAILED:
            exc = await handle_action_failure(n, _task.name)
            raise exc

        if _task.native_interface.outputs:
            if not n.realized_outputs_uri:
                n_action_id_pb = identifier_pb2.ActionIdentifier()
                n_action_id_pb.ParseFromString(n.action_id_bytes)
                raise flyte.errors.RuntimeSystemError(
                    "RuntimeError",
                    f"Task {n_action_id_pb.name} did not return an output path, but the task has outputs defined.",
                )
            return await load_and_convert_outputs(
                _task.native_interface, n.realized_outputs_uri, max_bytes=_task.max_inline_io_bytes
            )
        return None

    async def submit(self, _task: TaskTemplate, *args, **kwargs) -> Any:
        """
        Submit a task to the remote controller.This creates a new action on the queue service.
        """
        ctx = internal_ctx()
        tctx = ctx.data.task_context
        if tctx is None:
            raise flyte.errors.RuntimeSystemError("BadContext", "Task context not initialized")
        current_action_id = tctx.action
        # The call sequence is generated inside _submit (keyed on the call identity) once the
        # inputs hash is known, keeping sub-action names deterministic regardless of async
        # scheduling order.
        async with self._parent_action_semaphore[unique_action_name(current_action_id)]:
            return await self._submit(_task, *args, **kwargs)

    def _sync_thread_loop_runner(self) -> None:
        """This method runs the event loop and should be invoked in a separate thread."""

        loop = self._submit_loop
        assert loop is not None
        try:
            loop.run_forever()
        finally:
            loop.close()

    def submit_sync(self, _task: TaskTemplate, *args, **kwargs) -> concurrent.futures.Future:
        """
        # todo-pr: unclear if this will work. this calls submit on another thread, which then calls submit_action
        This function creates a cached thread and loop for the purpose of calling the submit method synchronously,
        returning a concurrent Future that can be awaited. There's no need for a lock because this function itself is
        single threaded and non-async. This pattern here is basically the trivial/degenerate case of the thread pool
        in the LocalController.
        Please see additional comments in protocol.

        Args:
            _task:
            args:
            kwargs:
        """
        if self._submit_thread is None:
            # Please see LocalController for the general implementation of this pattern.
            def exc_handler(loop, context):
                logger.error(f"Remote controller submit sync loop caught exception in {loop}: {context}")

            with _selector_policy():
                self._submit_loop = asyncio.new_event_loop()
                self._submit_loop.set_exception_handler(exc_handler)

            self._submit_thread = threading.Thread(
                name=f"remote-controller-{os.getpid()}-submitter",
                daemon=True,
                target=self._sync_thread_loop_runner,
            )
            self._submit_thread.start()

        coro = self.submit(_task, *args, **kwargs)
        assert self._submit_loop is not None, "Submit loop should always have been initialized by now"
        fut = asyncio.run_coroutine_threadsafe(coro, self._submit_loop)
        return fut

    async def watch_for_errors(self):
        """This pattern works better with utils.run_coros"""
        await super().watch_for_errors()

    async def stop(self):
        """
        Stop the controller. Incomplete, needs to gracefully shut down the rust controller as well.
        """
        if self._submit_loop is not None:
            self._submit_loop.call_soon_threadsafe(self._submit_loop.stop)
            if self._submit_thread is not None:
                self._submit_thread.join()
            self._submit_loop = None
            self._submit_thread = None
        logger.info("RemoteController stopped.")

    async def finalize_parent_action(self, action_id: ActionID):
        """
        This method is invoked when the parent action is finished. It will finalize the run and upload the outputs
        to the control plane.
        """
        # translate the ActionID python object to something handleable in pyo3
        # will need to do this after we have multiple informers.
        run_id = identifier_pb2.RunIdentifier(
            name=action_id.run_name,
            project=action_id.project,
            domain=action_id.domain,
            org=action_id.org,
        )
        await super().finalize_parent_action(run_id_bytes=run_id.SerializeToString(), parent_action_name=action_id.name)
        self._parent_action_semaphore.pop(unique_action_name(action_id), None)

    async def get_action_outputs(
        self, _interface: NativeInterface, _func: Callable, *args, **kwargs
    ) -> Tuple[TraceInfo, bool]:
        """
        This method returns the outputs of the action, if it is available.
        If not available it raises a NotFoundError.

        Args:
            _interface: NativeInterface
            _func: Function name
            args: Arguments
            kwargs: Keyword arguments
        """
        ctx = internal_ctx()
        tctx = ctx.data.task_context
        if tctx is None:
            raise flyte.errors.RuntimeSystemError("BadContext", "Task context not initialized")
        current_action_id = tctx.action

        func_name = cast(FunctionType, _func).__name__
        # Trace identity folds in the function body hash so an edited trace function re-executes
        # on recovery instead of replaying a stale recorded result.
        trace_identity = convert.generate_trace_action_identity(_func)
        inputs = await convert.convert_from_native_to_inputs(_interface, *args, **kwargs)
        serialized_inputs = inputs.proto_inputs.SerializeToString(deterministic=True)
        inputs_hash = convert.generate_inputs_hash_from_proto(inputs.proto_inputs)
        invoke_seq_num = self.generate_task_call_sequence(
            f"{trace_identity}:{inputs_hash}",
            tctx,
            tctx.group_data.name if tctx.group_data else None,
        )

        sub_action_id, sub_action_output_path = convert.generate_sub_action_id_and_output_path(
            tctx, trace_identity, inputs_hash, invoke_seq_num
        )

        inputs_uri = io.inputs_path(sub_action_output_path)
        await upload_inputs_with_retry(serialized_inputs, inputs_uri, max_bytes=MAX_TRACE_BYTES)
        # Clear to free memory
        serialized_inputs = None  # type: ignore

        sub_action_id_pb = identifier_pb2.ActionIdentifier(
            name=sub_action_id.name,
            run=identifier_pb2.RunIdentifier(
                name=current_action_id.run_name,
                project=current_action_id.project,
                domain=current_action_id.domain,
                org=current_action_id.org,
            ),
        )

        prev_action = await self.get_action(
            sub_action_id_pb.SerializeToString(),
            _running_task(tctx).name,
        )

        if prev_action is None:
            return TraceInfo(func_name, sub_action_id, _interface, inputs_uri), False

        if prev_action.phase_value == phase_pb2.ACTION_PHASE_FAILED:
            if prev_action.has_error():
                # Deserialize err from bytes
                from flyteidl2.core import execution_pb2

                err_pb = execution_pb2.ExecutionError()
                err_pb.ParseFromString(prev_action.err_bytes)
                # Replay only non-recoverable failures; recoverable ones (a 429, a network
                # blip, a worker crash mid-turn) must RE-RUN so the task can self-heal instead
                # of replaying a stale error on every retry. Recoverability defaults to
                # NON_RECOVERABLE, so an error without it set is replayed as before.
                if err_pb.recoverability == execution_pb2.ContainerError.RECOVERABLE:
                    logger.info("Trace recorded a recoverable error; re-running instead of replaying.")
                    return TraceInfo(func_name, sub_action_id, _interface, inputs_uri), False
                exc = convert.convert_error_to_native(err_pb)
                return (
                    TraceInfo(func_name, sub_action_id, _interface, inputs_uri, error=exc),
                    True,
                )
            else:
                # Deserialize action_id for logging
                prev_action_id_pb = identifier_pb2.ActionIdentifier()
                prev_action_id_pb.ParseFromString(prev_action.action_id_bytes)
                logger.warning(f"Action {prev_action_id_pb.name} failed, but no error was found, re-running trace!")
        elif prev_action.realized_outputs_uri:
            o = await io.load_outputs(prev_action.realized_outputs_uri, max_bytes=MAX_TRACE_BYTES)
            outputs = await convert.convert_outputs_to_native(_interface, o)
            return TraceInfo(func_name, sub_action_id, _interface, inputs_uri, output=outputs), True

        return TraceInfo(func_name, sub_action_id, _interface, inputs_uri), False

    async def record_trace(self, info: TraceInfo):
        """
        Record a trace action. This is used to record the trace of the action and should be called when the action

        Args:
            info:
        """
        ctx = internal_ctx()
        tctx = ctx.data.task_context
        if tctx is None:
            raise flyte.errors.RuntimeSystemError("BadContext", "Task context not initialized")

        current_action_id = tctx.action
        sub_run_output_path = storage.join(tctx.run_base_dir, info.action.name)
        outputs_file_path: str = ""

        if info.interface.has_outputs():
            if info.error:
                err = convert.convert_from_native_to_error(info.error)
                # Carry recoverability into error.pb so a replay can tell a transient failure
                # (RECOVERABLE -> re-run) from a deterministic one (NON_RECOVERABLE -> replay).
                await io.upload_error(err.err, sub_run_output_path, recoverable=err.recoverable)
            else:
                outputs = await convert.convert_from_native_to_outputs(info.output, info.interface)
                outputs_file_path = io.outputs_path(sub_run_output_path)
                await io.upload_outputs(outputs, sub_run_output_path, max_bytes=MAX_TRACE_BYTES)

        typed_interface = transform_native_to_typed_interface(info.interface)

        # Serialize protobuf objects to bytes for Rust interop
        action_id_pb = identifier_pb2.ActionIdentifier(
            name=info.action.name,
            run=identifier_pb2.RunIdentifier(
                name=current_action_id.run_name,
                project=current_action_id.project,
                domain=current_action_id.domain,
                org=current_action_id.org,
            ),
        )

        trace_action = Action.from_trace(
            parent_action_name=_running_task(tctx).name,
            action_id_bytes=action_id_pb.SerializeToString(),
            inputs_uri=info.inputs_path,
            outputs_uri=outputs_file_path,
            friendly_name=info.name,
            group_data=tctx.group_data.name if tctx.group_data else None,
            run_output_base=tctx.run_base_dir,
            start_time=info.start_time,
            end_time=info.end_time,
            report_uri=None,
            typed_interface_bytes=typed_interface.SerializeToString() if typed_interface else None,
        )

        async with self._parent_action_semaphore[unique_action_name(current_action_id)]:
            # todo: remove the noop try catch
            try:
                logger.info(
                    f"Submitting Trace action Run:[{trace_action.run_name},"
                    f" Parent:[{trace_action.parent_action_name}],"
                    f" Trace fn:[{info.name}], action:[{info.action.name}]"
                )
                await self.submit_action(trace_action)
                logger.info(f"Trace Action for [{info.name}] action id: {info.action.name}, completed!")
            except asyncio.CancelledError:
                # If the action is cancelled, we need to cancel the action on the server as well
                raise

    async def _submit_task_ref(self, _task: TaskDetails, *args, **kwargs) -> Any:
        ctx = internal_ctx()
        tctx = ctx.data.task_context
        if tctx is None:
            raise flyte.errors.RuntimeSystemError("BadContext", "Task context not initialized")
        current_action_id = tctx.action
        task_name = _task.name

        native_interface = _task.interface
        pb_interface = _task.pb2.spec.task_template.interface

        inputs = await convert.convert_from_native_to_inputs(native_interface, *args, **kwargs)
        inputs_hash = convert.generate_inputs_hash_from_proto(inputs.proto_inputs)

        md = _task.pb2.spec.task_template.metadata
        ignored_input_vars = []
        if len(md.cache_ignore_input_vars) > 0:
            ignored_input_vars = list(md.cache_ignore_input_vars)
        task_identity = convert.generate_task_identity_hash(_task.pb2.spec.task_template)
        name_inputs_hash = (
            convert.generate_filtered_inputs_hash(inputs.proto_inputs, ignored_input_vars)
            if ignored_input_vars
            else inputs_hash
        )
        invoke_seq_num = self.generate_task_call_sequence(
            f"{task_identity}:{name_inputs_hash}",
            tctx,
            tctx.group_data.name if tctx.group_data else None,
        )
        sub_action_id, sub_action_output_path = convert.generate_sub_action_id_and_output_path(
            tctx, task_identity, name_inputs_hash, invoke_seq_num
        )

        overrides = await child_overrides(
            tctx, sub_action_id.name, task_name, inputs.proto_inputs, native_interface.inputs, task_ref=True
        )
        _reject_applied_overrides(overrides, sub_action_id.name)

        serialized_inputs = inputs.proto_inputs.SerializeToString(deterministic=True)
        inputs_uri = io.inputs_path(sub_action_output_path)
        await upload_inputs_with_retry(serialized_inputs, inputs_uri, _task.max_inline_io_bytes)
        # cache key - task name, task signature, inputs, cache version
        cache_key = None
        if md and md.discoverable and not (overrides and overrides.skip_cache):
            discovery_version = md.discovery_version
            cache_key = convert.generate_cache_key_hash(
                task_name,
                inputs_hash,
                pb_interface,
                discovery_version,
                ignored_input_vars,
                inputs.proto_inputs,
            )

        # Clear to free memory
        serialized_inputs = None  # type: ignore
        inputs_hash = None  # type: ignore

        # Serialize protobuf objects to bytes for Rust interop
        sub_action_id_pb = identifier_pb2.ActionIdentifier(
            name=sub_action_id.name,
            run=identifier_pb2.RunIdentifier(
                name=current_action_id.run_name,
                project=current_action_id.project,
                domain=current_action_id.domain,
                org=current_action_id.org,
            ),
        )

        action = Action.from_task(
            sub_action_id_bytes=sub_action_id_pb.SerializeToString(),
            parent_action_name=_running_task(tctx).name,
            group_data=tctx.group_data.name if tctx.group_data else None,
            task_spec_bytes=_task.pb2.spec.SerializeToString(),
            inputs_uri=inputs_uri,
            run_output_base=tctx.run_base_dir,
            cache_key=cache_key,
            queue=None,
        )

        try:
            logger.info(
                f"Submitting action Run:[{action.run_name}, Parent:[{action.parent_action_name}], "
                f"task:[{task_name}], action:[{action.name}]"
            )
            n = await self.submit_action(action)
            logger.info(f"Action for task [{task_name}] action id: {action.name}, completed!")
        except asyncio.CancelledError:
            # If the action is cancelled, we need to cancel the action on the server as well
            action_id_pb = identifier_pb2.ActionIdentifier()
            action_id_pb.ParseFromString(action.action_id_bytes)
            logger.info(f"Action {action_id_pb.name} cancelled, cancelling on server")
            await self.cancel_action(action)
            raise

        if n.has_error() or n.phase_value == phase_pb2.ACTION_PHASE_FAILED:
            exc = await handle_action_failure(n, task_name)
            raise exc

        if native_interface.outputs:
            if not n.realized_outputs_uri:
                n_action_id_pb = identifier_pb2.ActionIdentifier()
                n_action_id_pb.ParseFromString(n.action_id_bytes)
                raise flyte.errors.RuntimeSystemError(
                    "RuntimeError",
                    f"Task {n_action_id_pb.name} did not return an output path, but the task has outputs defined.",
                )
            return await load_and_convert_outputs(native_interface, n.realized_outputs_uri, _task.max_inline_io_bytes)
        return None

    async def submit_task_ref(self, _task: TaskDetails, *args, **kwargs) -> Any:
        ctx = internal_ctx()
        tctx = ctx.data.task_context
        if tctx is None:
            raise flyte.errors.RuntimeSystemError("BadContext", "Task context not initialized")
        current_action_id = tctx.action
        async with self._parent_action_semaphore[unique_action_name(current_action_id)]:
            return await self._submit_task_ref(_task, *args, **kwargs)

    async def register_action(self, spec: Any):
        """
        Start a session as a child action of the running task. Returns once it is enqueued.

        Conditions are not supported by this controller yet.

        Args:
            spec: A `_Session`
        """
        from flyte._session import _Session, _session_task_spec

        if not isinstance(spec, _Session):
            raise NotImplementedError(f"The Rust controller does not support {type(spec).__name__} yet.")
        if not use_actions_service():
            raise flyte.errors.RuntimeSystemError(
                "SessionsUnsupported", "Sessions need the actions service, which this controller is not using."
            )

        ctx = internal_ctx()
        tctx = ctx.data.task_context
        if tctx is None:
            raise flyte.errors.RuntimeSystemError("BadContext", "Task context not initialized")
        if tctx.task_action is None:
            raise flyte.errors.RuntimeSystemError("BadContext", "Task action not initialized")

        current_action_id = tctx.action
        # Sessions nest under the real running task, even when started inside a @trace.
        task_action = tctx.task_action
        invoke_seq = self.generate_task_call_sequence(
            spec.name, tctx, tctx.group_data.name if tctx.group_data else None
        )
        # A random inputs hash makes the name unique per session, so a retried parent starts new sessions instead
        # of reattaching to the previous attempt's, which are gone.
        sub_action_id, sub_action_output_path = convert.generate_sub_action_id_and_output_path(
            tctx, spec.name, uuid.uuid4().hex, invoke_seq
        )
        sub_action_id_pb = identifier_pb2.ActionIdentifier(
            name=sub_action_id.name,
            run=identifier_pb2.RunIdentifier(
                name=current_action_id.run_name,
                project=current_action_id.project,
                domain=current_action_id.domain,
                org=current_action_id.org,
            ),
        )
        task_spec = _session_task_spec(spec.task, tctx)

        action = Action.from_task(
            sub_action_id_bytes=sub_action_id_pb.SerializeToString(),
            parent_action_name=task_action.name,
            group_data=tctx.group_data.name if tctx.group_data else None,
            task_spec_bytes=task_spec.SerializeToString(),
            inputs_uri=io.inputs_path(sub_action_output_path),
            run_output_base=tctx.run_base_dir,
            cache_key=None,
            queue=spec.queue,
        )
        logger.info(
            f"Starting session '{spec.name}' as action [{action.name}] "
            f"Run:[{action.run_name}], Parent:[{action.parent_action_name}]"
        )
        spec.action_name = action.name
        self._sessions[action.name] = action
        await self.start_action(action)

    async def wait_for_registered_action(self, spec: Any) -> Any:
        """
        Wait for a session's address.

        Args:
            spec: A `_Session` passed to `register_action`

        Raises:
            flyte.errors.ActionAbortedError: The session was aborted before it was ready.
            flyte.errors.RuntimeSystemError: The session ended before it was ready, or was not ready in time (it is
                aborted first).
        """
        from flyteidl2.common import address_pb2

        from flyte._session import _Session

        if not isinstance(spec, _Session):
            raise NotImplementedError(f"The Rust controller does not support {type(spec).__name__} yet.")
        action = self._sessions.get(spec.action_name or "")
        if action is None:
            raise RuntimeError(f"Session '{spec.name}' was not started, or was aborted. Call register_action first.")

        try:
            n = await asyncio.wait_for(self.wait_for_action_ready(action), timeout=spec.ready_timeout)
        except asyncio.TimeoutError:
            await self.abort_registered_action(spec, f"not ready within {spec.ready_timeout}s")
            raise flyte.errors.RuntimeSystemError(
                "SessionNotReady", f"Session '{spec.name}' ({action.name}) was not ready within {spec.ready_timeout}s."
            ) from None

        terminal = n.phase_value in TERMINAL_PHASES
        if n.address_bytes and not terminal:
            address = address_pb2.ActionAddress()
            address.ParseFromString(n.address_bytes)
            return address

        # Ended, or was dropped, before it was ever addressable.
        self._sessions.pop(action.name, None)
        if n.phase_value == phase_pb2.ACTION_PHASE_ABORTED:
            raise flyte.errors.ActionAbortedError(
                f"Session '{spec.name}' ({action.name}) was aborted before it was ready."
            )
        if n.has_error() or n.phase_value in (phase_pb2.ACTION_PHASE_FAILED, phase_pb2.ACTION_PHASE_TIMED_OUT):
            raise await handle_action_failure(n, spec.name)
        raise flyte.errors.RuntimeSystemError(
            "SessionNotReady", f"Session '{spec.name}' ({action.name}) ended before it was ready."
        )

    async def abort_registered_action(self, spec: Any, reason: str = ""):
        """
        Abort a session and stop tracking it. Safe to call more than once.

        Args:
            spec: A `_Session` passed to `register_action`
            reason: Why it is aborted
        """
        from flyte._session import _Session

        if not isinstance(spec, _Session):
            return
        action = self._sessions.pop(spec.action_name or "", None)
        if action is None:
            return
        logger.info(f"Aborting session '{spec.name}' ({action.name}): {reason}")
        current = await self.get_action(action.action_id_bytes, action.parent_action_name)
        await self.cancel_action(current or action)

import asyncio
import atexit
import concurrent.futures
import os
import pathlib
import shutil
import threading
from contextlib import nullcontext
from types import FunctionType
from typing import Any, Callable, Protocol, Tuple, TypeVar, cast

from flyteidl2.core import interface_pb2
from flyteidl2.task import task_definition_pb2

import flyte.errors
from flyte._cache.cache import VersionParameters, cache_from_request
from flyte._context import internal_ctx
from flyte._internal.controllers import TraceInfo
from flyte._internal.runtime import convert
from flyte._internal.runtime.entrypoints import direct_dispatch
from flyte._internal.runtime.types_serde import transform_native_to_typed_interface
from flyte._logging import log, logger
from flyte._persistence._recorder import RunRecorder
from flyte._persistence._task_cache import LocalTaskCache
from flyte._task import AsyncFunctionTaskTemplate, TaskTemplate
from flyte._utils.helpers import _selector_policy
from flyte.models import ActionID, CheckpointPaths, NativeInterface
from flyte.remote._task import TaskDetails
from flyte.storage._storage import strip_file_header

R = TypeVar("R")

# Fallback backoff used when the task's RetryStrategy has no Backoff set.
# When `RetryStrategy.backoff` is supplied, the local controller honors it
# directly so behavior matches the platform's leasor.
# `RetryStrategy.on_resource_error` and `RetryStrategy.on_system_error` are not consulted:
# a local run has no kubelet to OOM kill or evict a task and no platform retries, so every
# failure is a user failure retried against `RetryStrategy.count`.
_MIN_BACKOFF_ON_ERR_SEC = 0.5
_BACKOFF_MULTIPLIER = 2.0


def _stage_prev_checkpoint_for_local_retry(checkpoint_paths: CheckpointPaths | None) -> None:
    """
    Before a local retry, copy the last attempt's checkpoint object into `prev_checkpoint` so
    `flyte.Checkpoint` can load it (mirrors remote behavior where the platform stages prior output).
    """
    if checkpoint_paths is None:
        return
    dest = checkpoint_paths.checkpoint_path
    prev = checkpoint_paths.prev_checkpoint_path
    if not dest or not prev:
        return
    src = pathlib.Path(strip_file_header(str(dest)))
    dst = pathlib.Path(strip_file_header(str(prev)))
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


class ControllerProtocol(Protocol):
    async def submit(self, _task: "TaskTemplate", *args, **kwargs) -> Any: ...
    def submit_sync(self, _task: "TaskTemplate", *args, **kwargs) -> concurrent.futures.Future: ...
    async def finalize_parent_action(self, action_id: "ActionID"): ...
    async def get_action_outputs(
        self, _interface: "NativeInterface", _func: Callable, *args, **kwargs
    ) -> Tuple["TraceInfo", bool]: ...
    async def record_trace(self, info: "TraceInfo"): ...
    async def submit_task_ref(self, _task: "task_definition_pb2.TaskDetails", *args, **kwargs) -> Any: ...


class _TaskRunner:
    """A task runner that runs an asyncio event loop on a background thread."""

    def __init__(self) -> None:
        self.__loop: asyncio.AbstractEventLoop | None = None
        self.__runner_thread: threading.Thread | None = None
        self.__lock = threading.Lock()
        atexit.register(self._close)

    def _close(self) -> None:
        if self.__loop:
            self.__loop.stop()

    def _execute(self) -> None:
        loop = self.__loop
        assert loop is not None
        try:
            loop.run_forever()
        finally:
            loop.close()

    def get_exc_handler(self):
        def exc_handler(loop, context):
            logger.error(
                f"Taskrunner for {self.__runner_thread.name if self.__runner_thread else 'no thread'} caught"
                f" exception in {loop}: {context}"
            )

        return exc_handler

    def get_run_future(self, coro: Any) -> concurrent.futures.Future:
        """Synchronously run a coroutine on a background thread."""
        name = f"{threading.current_thread().name} : loop-runner"
        with self.__lock:
            if self.__loop is None:
                with _selector_policy():
                    self.__loop = asyncio.new_event_loop()

                exc_handler = self.get_exc_handler()
                self.__loop.set_exception_handler(exc_handler)
                self.__runner_thread = threading.Thread(target=self._execute, daemon=True, name=name)
                self.__runner_thread.start()
        fut = asyncio.run_coroutine_threadsafe(coro, self.__loop)
        return fut


class LocalController(ControllerProtocol):
    def __init__(self):
        logger.debug("LocalController init")
        self._runner_map: dict[str, _TaskRunner] = {}
        self._recorder = RunRecorder()
        self._registered_conditions: dict[str, Any] = {}

    def set_recorder(self, recorder: RunRecorder) -> None:
        self._recorder = recorder

    @log
    async def submit(self, _task: TaskTemplate, *args, **kwargs) -> Any:
        """
        Main entrypoint for submitting a task to the local controller.
        """
        ctx = internal_ctx()
        tctx = ctx.data.task_context
        if not tctx:
            raise flyte.errors.RuntimeSystemError("BadContext", "Task context not initialized")

        _ctx = ctx.new_in_driver_literal_conversion(True) if ctx.is_task_context() else nullcontext()
        with _ctx:
            inputs = await convert.convert_from_native_to_inputs(_task.native_interface, *args, **kwargs)
        inputs_hash = convert.generate_inputs_hash_from_proto(inputs.proto_inputs)
        task_interface = cast(interface_pb2.TypedInterface, transform_native_to_typed_interface(_task.interface))

        group = tctx.group_data.name if tctx.group_data else ""
        task_call_seq = tctx._call_counter.next(f"{_task.name}:{inputs_hash}:{group}")
        sub_action_id, sub_action_output_path = convert.generate_sub_action_id_and_output_path(
            tctx, _task.name, inputs_hash, task_call_seq
        )
        sub_action_raw_data_path = tctx.raw_data_path
        # Make sure the output path exists
        pathlib.Path(sub_action_output_path).mkdir(parents=True, exist_ok=True)
        pathlib.Path(sub_action_raw_data_path.path).mkdir(parents=True, exist_ok=True)

        task_cache = cache_from_request(_task.cache)
        cache_enabled = task_cache.is_enabled()
        if isinstance(_task, AsyncFunctionTaskTemplate):
            version_parameters = VersionParameters(func=cast(Callable, _task.func), image=_task.image)
        else:
            version_parameters = VersionParameters(func=None, image=_task.image)
        cache_version = task_cache.get_version(version_parameters)
        cache_key = convert.generate_cache_key_hash(
            _task.name,
            inputs_hash,
            task_interface,
            cache_version,
            list(task_cache.get_ignored_inputs()),
            inputs.proto_inputs,
        )

        out = None
        cache_hit = False
        # We only get output from cache if the cache behavior is set to auto
        # and run cache is not disabled
        if task_cache.behavior == "auto" and not tctx.disable_run_cache:
            out = await LocalTaskCache.get(cache_key)
            if out is not None:
                cache_hit = True
                logger.info(
                    f"Cache hit for task '{_task.name}' (version: {cache_version}), getting result from cache..."
                )

        # Build common metadata for the recorder (tracker + persistence).
        native_inputs: dict[str, Any] | None = None
        parent_id: str | None = None
        rendered_links: list[tuple[str, str]] | None = None

        if self._recorder.is_active:
            param_names = list(_task.native_interface.inputs.keys())
            native_inputs = {}
            for i, arg in enumerate(args):
                if i < len(param_names):
                    native_inputs[param_names[i]] = arg
            native_inputs.update(kwargs)

            # Nest under the real running task (task_action), not the @trace pseudo-action that @trace
            # may have swapped into `action`; identical for a regular task. Mirrors the remote controller.
            task_action = tctx.task_action or tctx.action
            # If the parent action isn't tracked yet, this is the top-level call
            parent_id = task_action.name if self._recorder.get_action(task_action.name) else None

            # Render log links for this action, replacing template placeholders
            # with concrete local values (see task_serde.py for remote equivalents).
            if _task.links:
                rendered_links = []
                action = task_action
                for link in _task.links:
                    uri = link.get_link(
                        run_name=action.run_name or "",
                        project=action.project or "",
                        domain=action.domain or "",
                        context=tctx.custom_context or {},
                        parent_action_name=action.name or "",
                        action_name=sub_action_id.name,
                        pod_name="localhost",
                    )
                    rendered_links.append((link.name, uri))

        # When run cache is disabled, never report cache hit to the TUI
        effective_cache_hit = cache_hit if not tctx.disable_run_cache else False

        self._recorder.record_start(
            action_id=sub_action_id.name,
            task_name=_task.name,
            short_name=_task.short_name if _task.short_name != _task.name else None,
            parent_id=parent_id,
            inputs=native_inputs,
            proto_inputs=inputs.proto_inputs,
            task=_task,
            output_path=sub_action_output_path,
            has_report=_task.report,
            cache_enabled=cache_enabled,
            cache_hit=effective_cache_hit,
            disable_run_cache=tctx.disable_run_cache,
            context=tctx.custom_context or None,
            group=tctx.group_data.name if tctx.group_data else None,
            log_links=rendered_links,
        )

        if out is None:
            retries = cast(int, _task.retries.count) if hasattr(_task.retries, "count") else int(_task.retries)
            max_attempts = retries + 1
            err = None
            for attempt_num in range(1, max_attempts + 1):
                if attempt_num > 1:
                    _stage_prev_checkpoint_for_local_retry(tctx.checkpoint_paths)
                self._recorder.record_attempt_start(
                    action_id=sub_action_id.name,
                    attempt_num=attempt_num,
                )
                out, err = await direct_dispatch(
                    task=_task,
                    controller=self,
                    action=sub_action_id,
                    raw_data_path=sub_action_raw_data_path,
                    inputs=inputs,
                    version=cache_version,
                    checkpoint_paths=tctx.checkpoint_paths,
                    code_bundle=tctx.code_bundle,
                    output_path=sub_action_output_path,
                    run_base_dir=tctx.run_base_dir,
                    run_start_time=tctx.run_start_time,
                )
                if not err:
                    self._recorder.record_attempt_complete(
                        action_id=sub_action_id.name,
                        attempt_num=attempt_num,
                        outputs=out,
                    )
                    break
                self._recorder.record_attempt_failure(
                    action_id=sub_action_id.name,
                    attempt_num=attempt_num,
                    error=str(err),
                )
                if not err.recoverable:
                    logger.warning(
                        f"Task '{_task.name}' raised a non-recoverable error on attempt "
                        f"{attempt_num}/{max_attempts}, skipping remaining retries."
                    )
                    break
                if attempt_num < max_attempts:
                    user_backoff = getattr(_task.retries, "backoff", None)
                    if user_backoff is not None:
                        backoff = user_backoff.compute_delay(attempt_num - 1).total_seconds()
                    else:
                        backoff = _MIN_BACKOFF_ON_ERR_SEC * (_BACKOFF_MULTIPLIER ** (attempt_num - 1))
                    logger.warning(
                        f"Task '{_task.name}' action '{sub_action_id.name}' failed on attempt "
                        f"{attempt_num}/{max_attempts}; retrying in {backoff:.2f}s..."
                    )
                    await asyncio.sleep(backoff)

            if err:
                self._recorder.record_failure(action_id=sub_action_id.name, error=str(err))
                exc = convert.convert_error_to_native(err)
                if exc:
                    raise exc
                else:
                    raise flyte.errors.RuntimeSystemError("BadError", "Unknown error")

            # store into cache (skip when run cache is disabled)
            if cache_enabled and out is not None and not tctx.disable_run_cache:
                await LocalTaskCache.set(cache_key, out)

        self._recorder.record_complete(action_id=sub_action_id.name, outputs=out)

        if _task.native_interface.outputs:
            if out is None:
                raise flyte.errors.RuntimeSystemError("BadOutput", "Task output not captured.")
            result = await convert.convert_outputs_to_native(_task.native_interface, out)
            return result
        return None

    def submit_sync(self, _task: TaskTemplate, *args, **kwargs) -> concurrent.futures.Future:
        name = threading.current_thread().name + f"PID:{os.getpid()}"
        coro = self.submit(_task, *args, **kwargs)
        if name not in self._runner_map:
            if len(self._runner_map) > 100:
                logger.warning(
                    "More than 100 event loop runners created!!! This could be a case of runaway recursion..."
                )
            self._runner_map[name] = _TaskRunner()

        return self._runner_map[name].get_run_future(coro)

    async def finalize_parent_action(self, action_id: ActionID):
        pass

    async def stop(self):
        await LocalTaskCache.close()

    async def watch_for_errors(self):
        try:
            await asyncio.Event().wait()  # Wait indefinitely until cancelled
        except asyncio.CancelledError:
            return  # Return with no errors when cancelled

    async def get_action_outputs(
        self, _interface: NativeInterface, _func: Callable, *args, **kwargs
    ) -> Tuple[TraceInfo, bool]:
        """
        This method returns the outputs of the action, if it is available.
        If not available it raises a  flyte.errors.ActionNotFoundError.
        """
        ctx = internal_ctx()
        tctx = ctx.data.task_context
        if not tctx:
            raise flyte.errors.NotInTaskContextError("BadContext", "Task context not initialized")

        converted_inputs = convert.Inputs.empty()
        if _interface.inputs:
            _ctx = ctx.new_in_driver_literal_conversion(True) if ctx.is_task_context() else nullcontext()
            with _ctx:
                converted_inputs = await convert.convert_from_native_to_inputs(_interface, *args, **kwargs)
            assert converted_inputs

        func_name = cast(FunctionType, _func).__name__
        inputs_hash = convert.generate_inputs_hash_from_proto(converted_inputs.proto_inputs)
        group = tctx.group_data.name if tctx.group_data else ""
        invoke_seq_num = tctx._call_counter.next(f"{func_name}:{inputs_hash}:{group}")
        action_id, action_output_path = convert.generate_sub_action_id_and_output_path(
            tctx,
            func_name,
            inputs_hash,
            invoke_seq_num,
        )
        assert action_output_path

        if self._recorder.is_active:
            native_inputs: dict[str, Any] = {}
            param_names = list(_interface.inputs.keys())
            for i, arg in enumerate(args):
                if i < len(param_names):
                    native_inputs[param_names[i]] = arg
            native_inputs.update(kwargs)
            # Trace records nest under the real running task (task_action), not the outer @trace
            # pseudo-action — the local analogue of the remote record_trace fix.
            task_action = tctx.task_action or tctx.action
            self._recorder.record_start(
                action_id=action_id.name,
                task_name=func_name,
                parent_id=task_action.name,
                inputs=native_inputs,
                proto_inputs=converted_inputs.proto_inputs,
                trace_interface=_interface,
                output_path=action_output_path,
            )

        return (
            TraceInfo(
                name=func_name,
                action=action_id,
                interface=_interface,
                inputs_path=action_output_path,
            ),
            True,
        )

    async def record_trace(self, info: TraceInfo):
        """
        This method records the trace of the action.

        Args:
            info: Trace information
        """
        ctx = internal_ctx()
        tctx = ctx.data.task_context
        if not tctx:
            raise flyte.errors.NotInTaskContextError("BadContext", "Task context not initialized")

        if info.error:
            # If there is an error, convert it to a native error
            converted_error = convert.convert_from_native_to_error(info.error)
            assert converted_error
            self._recorder.record_failure(action_id=info.action.name, error=str(info.error))
        else:
            converted_outputs = None
            # Presence, not truthiness: falsy results (0, "", [], False) are real outputs.
            if info.interface.outputs and info.output is not None:
                _ctx = ctx.new_in_driver_literal_conversion(True) if ctx.is_task_context() else nullcontext()
                with _ctx:
                    converted_outputs = await convert.convert_from_native_to_outputs(
                        info.output, info.interface, info.name
                    )
                assert converted_outputs
            self._recorder.record_complete(action_id=info.action.name, outputs=converted_outputs)
        assert info.action
        assert info.start_time
        assert info.end_time

    async def submit_task_ref(self, _task: TaskDetails, max_inline_io_bytes: int, *args, **kwargs) -> Any:
        raise flyte.errors.RemoteTaskUsageError(
            f"Remote tasks cannot be executed locally, only remotely. Found remote task {_task.name}"
        )

    async def _register_condition(self, condition: Any):
        """
        Register a condition that can be awaited. Stores the condition for later retrieval.
        If the condition has a webhook configured, fires it asynchronously.

        Args:
            condition: Condition object to register
        """
        from flyte._condition import _Condition

        if not isinstance(condition, _Condition):
            raise TypeError(f"Expected _Condition, got {type(condition)}")

        logger.debug(f"Registering condition: {condition.name}")
        self._registered_conditions[condition.name] = condition

        if condition.webhook is not None:
            await self._fire_condition_webhook(condition)

    async def _fire_condition_webhook(self, condition: Any):
        """Fire the webhook associated with a condition.

        Substitutes `{callback_uri}` in all string values of the payload, then
        POSTs the JSON body to the webhook URL.
        """
        import httpx

        webhook = condition.webhook
        callback_uri = f"local://conditions/{condition.name}/signal"

        payload = webhook.payload
        if payload is not None:
            payload = _substitute_callback_uri(payload, callback_uri)

        logger.debug(f"Firing webhook for condition '{condition.name}' to {webhook.url}")
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    webhook.url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
                logger.debug(f"Webhook response for condition '{condition.name}': {resp.status_code}")
        except Exception:
            logger.exception(f"Failed to fire webhook for condition '{condition.name}'")

    async def _wait_for_condition(self, condition: Any) -> Any:
        """
        Wait for a condition to be signaled.

        Each condition is recorded as a *sub-action* of the waiting task: the prompt is its
        input and the signaled value becomes its output, so resolved conditions stay visible
        in the TUI tree (and the persisted run) after they are signaled.

        In TUI mode, records a pending condition so the TUI can render an input panel and
        blocks until the user submits a value. Without TUI, falls back to rich console prompts.

        Args:
            condition: Condition object to wait for

        Returns:
            The payload associated with the condition when it is signaled
        """
        from flyte._condition import _Condition

        if not isinstance(condition, _Condition):
            raise TypeError(f"Expected _Condition, got {type(condition)}")

        logger.info(f"Waiting for condition: {condition.name}")

        tctx = internal_ctx().data.task_context
        if tctx is None:
            raise flyte.errors.RuntimeSystemError("BadContext", "Task context not initialized")
        # Nest under the real running task (task_action), not a @trace pseudo-action. The sequence is
        # counted per `action` scope, so the id is built from `action` to stay unique inside a trace.
        parent_action_id = (tctx.task_action or tctx.action).name
        condition_seq = tctx._call_counter.next(condition.name)
        condition_action_id = f"{tctx.action.name}-cond-{condition.name}-{condition_seq}"

        # Record the condition as a sub-action of the waiting task. Only set the parent
        # when it is tracked (mirrors `submit`), so a top-level condition becomes a root.
        parent_id = parent_action_id if self._recorder.get_action(parent_action_id) is not None else None
        self._recorder.record_start(
            action_id=condition_action_id,
            task_name=condition.name,
            parent_id=parent_id,
            inputs={"prompt": condition.prompt},
        )

        pending = self._recorder.record_condition_waiting(
            action_id=condition_action_id,
            condition_name=condition.name,
            prompt=condition.prompt,
            prompt_type=condition.prompt_type,
            data_type=condition.data_type,
            description=condition.description,
        )

        timeout_seconds = condition._timeout_seconds

        if pending is not None:
            # TUI mode: block until the TUI resolves the condition
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, pending.wait_for_result, timeout_seconds)
            if pending.timed_out:
                msg = f"Condition '{condition.name}' was not signaled within {timeout_seconds} seconds."
                self._recorder.record_failure(action_id=condition_action_id, error=msg)
                raise flyte.errors.ConditionTimedoutError(msg)
            if result is None:
                self._recorder.record_failure(
                    action_id=condition_action_id, error=f"Condition '{condition.name}' was cancelled (TUI quit)."
                )
                raise RuntimeError(f"Condition '{condition.name}' was cancelled (TUI quit).")
            self._recorder.record_complete(action_id=condition_action_id, outputs=result)
            return result

        # Non-TUI mode: fall back to rich console prompts
        if timeout_seconds is not None:
            loop = asyncio.get_event_loop()
            try:
                result = await asyncio.wait_for(
                    loop.run_in_executor(None, self._prompt_condition_console, condition),
                    timeout=timeout_seconds,
                )
            except asyncio.TimeoutError:
                msg = f"Condition '{condition.name}' was not signaled within {timeout_seconds} seconds."
                self._recorder.record_failure(action_id=condition_action_id, error=msg)
                raise flyte.errors.ConditionTimedoutError(msg)
        else:
            result = self._prompt_condition_console(condition)
        self._recorder.record_complete(action_id=condition_action_id, outputs=result)
        return result

    async def register_action(self, spec: Any):
        from flyte._condition import _Condition

        if isinstance(spec, _Condition):
            return await self._register_condition(spec)
        from flyte._session import _Session

        if isinstance(spec, _Session):
            raise NotImplementedError("Sessions need a remote run; they cannot run locally.")
        raise TypeError(f"Expected _Condition or _Session, got {type(spec)}")

    async def wait_for_registered_action(self, spec: Any) -> Any:
        from flyte._condition import _Condition

        if isinstance(spec, _Condition):
            return await self._wait_for_condition(spec)
        from flyte._session import _Session

        if isinstance(spec, _Session):
            raise NotImplementedError("Sessions need a remote run; they cannot run locally.")
        raise TypeError(f"Expected _Condition or _Session, got {type(spec)}")

    async def abort_registered_action(self, spec: Any, reason: str = ""):
        # Nothing registered locally outlives its wait.
        return None

    @staticmethod
    def _prompt_condition_console(condition: Any) -> Any:
        from rich.console import Console
        from rich.prompt import Confirm, Prompt

        console = Console()
        console.print(f"\n[bold cyan]Condition:[/bold cyan] {condition.name}")
        if condition.description:
            console.print(f"[dim]{condition.description}[/dim]")

        if condition.data_type is bool:
            result = Confirm.ask(condition.prompt, console=console)
        elif condition.data_type in (int, float, str):
            while True:
                try:
                    value = Prompt.ask(condition.prompt, console=console)
                    result = condition.data_type(value)
                    break
                except ValueError:
                    type_name = condition.data_type.__name__
                    console.print(f"[red]Please enter a valid {type_name}[/red]")
        else:
            raise ValueError(f"Unsupported data type {condition.data_type}")

        logger.debug(f"Condition {condition.name} received value: {result}")
        return result


def _substitute_callback_uri(obj: Any, callback_uri: str) -> Any:
    """Recursively replace `{callback_uri}` in all string values."""
    if isinstance(obj, str):
        return obj.replace("{callback_uri}", callback_uri)
    if isinstance(obj, dict):
        return {k: _substitute_callback_uri(v, callback_uri) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute_callback_uri(item, callback_uri) for item in obj]
    return obj

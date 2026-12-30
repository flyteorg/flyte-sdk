from __future__ import annotations

import asyncio
import os
import threading
import time
from asyncio import Event
from typing import Awaitable, Coroutine, Optional, cast

import httpx
from aiolimiter import AsyncLimiter
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from flyteidl2.actions import actions_service_pb2
from flyteidl2.common import identifier_pb2
from flyteidl2.task import task_definition_pb2
from flyteidl2.workflow import queue_service_pb2, run_definition_pb2
from google.protobuf.wrappers_pb2 import StringValue

import flyte.errors
from flyte._logging import log, logger
from flyte._utils.helpers import jittered

from ._action import Action
from ._informer import InformerCache
from ._service_protocol import (
    ACTIONS_SERVICE_CHECK_ENV_VAR,
    ActionsService,
    ClientSet,
    QueueService,
    StateService,
)

# A request that dies at its client-side deadline may be riding a dead pooled connection
# (a severed NAT/conntrack flow drops packets without RST, so the transport keeps reusing
# the connection and every request on it hangs). After this many launch timeouts in a row,
# the controller replaces the HTTP client so the next attempt opens a fresh connection.
_LAUNCH_TIMEOUTS_BEFORE_NEW_CONNECTION = 3


def _trace_record_unconfirmed(reason: str) -> dict[str, str]:
    """Log fields that count a trace the server has not confirmed, in the form `flyte._metrics` emits."""
    return {"metric_type": "counter", "metric_name": "trace_record_unconfirmed", "reason": reason}


def _actions_metadata(action: Action) -> dict[str, str]:
    """Build request headers for Actions service calls."""
    run = action.action_id.run
    return {
        "x-actions-project": run.project,
        "x-actions-domain": run.domain,
        "x-actions-run": run.name,
        "x-actions-parent-action": action.parent_action_name,
    }


class Controller:
    """
    Generic controller with high-level submit API running in a dedicated thread with its own event loop.
    All methods that begin with _bg_ are run in the controller's event loop, and will need to use
    _run_coroutine_in_controller_thread to run them in the controller's event loop.
    """

    def __init__(
        self,
        client_coro: Awaitable[ClientSet],
        workers: int = 20,
        max_system_retries: int = 100,
        resource_log_interval_sec: float = 10.0,
        min_backoff_on_err_sec: float = 0.5,
        thread_wait_timeout_sec: float = 5.0,
        enqueue_timeout_sec: float = 5.0,
    ):
        """
        Create a new controller instance.

        Args:
            workers: Number of worker threads.
            max_system_retries: Maximum number of retries for retryable (system) failures. With backoff capped
                at _F_MAX_BFF_ON_ERR (10s), this bounds how long a transient outage the controller rides out
                (~100 retries is roughly 20-25 minutes). It must comfortably exceed control-plane rollouts and the
                kernel's ~15 minute abandonment of a black-holed TCP connection, since a parent that has run for
                hours should not be failed by a minutes-long blip.
            resource_log_interval_sec: Interval for logging resource stats.
            min_backoff_on_err_sec: Minimum backoff time on error.
            thread_wait_timeout_sec: Timeout for waiting for the controller thread to start.
        """
        self._informers = InformerCache()
        self._shared_queue: asyncio.Queue[Action] = asyncio.Queue(maxsize=10000)
        self._running = False
        self._resource_log_task = None
        self._workers = int(os.getenv("_F_CTRL_WORKERS", str(workers)))
        self._max_retries = int(os.getenv("_F_MAX_RETRIES", max_system_retries))
        self._resource_log_interval = resource_log_interval_sec
        self._min_backoff_on_err = min_backoff_on_err_sec
        self._max_backoff_on_err = float(os.getenv("_F_MAX_BFF_ON_ERR", "10.0"))
        self._thread_wait_timeout = thread_wait_timeout_sec
        self._client_coro = client_coro
        self._failure_event: Event | None = None
        self._enqueue_timeout = enqueue_timeout_sec
        self._consecutive_launch_timeouts = 0
        # How long to wait for an informer's first sync; a lookup made after it expires reads an unsynced cache.
        self._informer_start_wait_timeout = float(os.getenv("_F_INFORMER_SYNC_TIMEOUT", thread_wait_timeout_sec))
        max_qps = int(os.getenv("_F_MAX_QPS", "100"))
        self._rate_limiter = AsyncLimiter(max_qps, 1.0)

        # Thread management
        self._thread = None
        self._loop = None
        self._thread_ready = threading.Event()
        self._thread_exception: Optional[BaseException] = None
        self._thread_com_lock = threading.Lock()
        self._start()

    # ---------------- Public sync methods, we can add more sync methods if needed
    @log
    def submit_action_sync(self, action: Action) -> Action:
        """Synchronous version of submit that runs in the controller's event loop"""
        fut = self._run_coroutine_in_controller_thread(self._bg_submit_and_wait_for_action(action))
        return fut.result()

    # --------------- Public async methods
    @log
    async def submit_and_wait_for_action(self, action: Action) -> Action:
        """Public API to submit a resource and wait for completion"""
        return await self._run_coroutine_in_controller_thread(self._bg_submit_and_wait_for_action(action))

    @log
    async def submit_action(self, action: Action) -> Action:
        """Public API to submit a resource and wait for completion (alias for submit_and_wait_for_action)"""
        return await self.submit_and_wait_for_action(action)

    @log
    async def start_action(self, action: Action) -> None:
        """Submit a resource without waiting for completion. Returns immediately after enqueue."""
        await self._run_coroutine_in_controller_thread(self._bg_submit_action(action))

    @log
    async def wait_for_action_ready(self, action: Action) -> Action:
        """Wait until a started action has an address, or goes terminal first. Unlike wait_for_action, the action
        stays in the informer cache, because it is still running."""
        return await self._run_coroutine_in_controller_thread(self._bg_wait_for_action_ready(action))

    @log
    async def wait_for_action(self, action: Action) -> Action:
        """Wait for a previously submitted action to complete. Returns the final action state."""
        return await self._run_coroutine_in_controller_thread(self._bg_wait_for_action(action))

    async def get_action(self, action_id: identifier_pb2.ActionIdentifier, parent_action_name: str) -> Optional[Action]:
        """Get the action from the informer"""
        return await self._run_coroutine_in_controller_thread(self._bg_get_action(action_id, parent_action_name))

    @log
    async def cancel_action(self, action: Action):
        return await self._run_coroutine_in_controller_thread(self._bg_cancel_action(action))

    async def _finalize_parent_action(
        self,
        run_id: identifier_pb2.RunIdentifier,
        parent_action_name: str,
        timeout: Optional[float] = None,
    ):
        """Finalize the parent run"""
        await self._run_coroutine_in_controller_thread(
            self._bg_finalize_informer(run_id=run_id, parent_action_name=parent_action_name, timeout=timeout)
        )

    def _bg_handle_informer_error(self, task: asyncio.Task):
        """Handle errors in the informer task"""
        try:
            exc = task.exception()
            if exc:
                logger.error("Informer task failed with exception", exc_info=exc)
                self._set_exception(exc)
                if self._failure_event is None:
                    raise RuntimeError("Failure event not initialized")
                self._failure_event.set()
        except asyncio.CancelledError:
            raise

    async def _bg_watch_for_errors(self):
        if self._failure_event is None:
            raise RuntimeError("Failure event not initialized")
        await self._failure_event.wait()
        logger.warning(f"Failure event received: {self._failure_event}, cleaning up informers and exiting.")
        self._running = False

    async def watch_for_errors(self):
        """Watch for errors in the background thread"""
        await self._run_coroutine_in_controller_thread(self._bg_watch_for_errors())
        raise flyte.errors.RuntimeSystemError(
            code="InformerWatchFailure",
            message=f"Controller thread failed with exception: {self._get_exception()}",
        )

    @log
    async def stop(self):
        """Stop the controller"""
        return await self._run_coroutine_in_controller_thread(self._bg_stop())

    # ------------- Background thread management methods
    def _set_exception(self, exc: Optional[BaseException]):
        """Set exception in the thread lock"""
        with self._thread_com_lock:
            self._thread_exception = exc

    def _get_exception(self) -> Optional[BaseException]:
        """Get exception in the thread lock"""
        with self._thread_com_lock:
            return self._thread_exception

    def _start(self):
        """Start the controller in a separate thread"""
        if self._thread and self._thread.is_alive():
            logger.warning("Controller thread is already running")
            return

        self._thread_ready.clear()
        self._set_exception(None)
        self._thread = threading.Thread(target=self._bg_thread_target, daemon=True, name="ControllerThread")
        self._thread.start()

        # Wait for the thread to be ready
        if not self._thread_ready.wait(timeout=self._thread_wait_timeout):
            logger.warning("Controller thread did not finish within timeout")
            raise TimeoutError("Controller thread failed to start in time")

        if self._get_exception():
            raise flyte.errors.RuntimeSystemError(
                type(self._get_exception()).__name__,
                f"Controller thread startup failed: {self._get_exception()}",
            )

        logger.info(f"Controller started in thread: {self._thread.name}")

    def _run_coroutine_in_controller_thread(self, coro: Coroutine) -> asyncio.Future:
        """Run a coroutine in the controller's event loop and return the result"""
        with self._thread_com_lock:
            loop = self._loop
            if not loop or not self._thread or not self._thread.is_alive():
                raise RuntimeError("Controller thread is not running")

        assert self._thread.name != threading.current_thread().name, "Cannot run coroutine in the same thread"

        future = asyncio.run_coroutine_threadsafe(coro, loop)
        return asyncio.wrap_future(future)

    # ------------- Private methods that run on the background thread
    async def _bg_worker_pool(self):
        logger.debug("Starting controller worker pool")
        self._running = True
        logger.debug("Waiting for Service Client to be ready")
        client_set = await self._client_coro
        self._client_set: ClientSet = client_set
        self._state_service: StateService = client_set.state_service
        self._queue_service: QueueService = client_set.queue_service
        self._actions_service: ActionsService | None = client_set.actions_service
        self._resource_log_task = asyncio.create_task(self._bg_log_stats())
        # We will wait for this to signal that the thread is ready
        # Signal the main thread that we're ready
        logger.debug("Background thread initialization complete")
        async with asyncio.TaskGroup() as tg:
            for i in range(self._workers):
                tg.create_task(self._bg_run(f"worker-{i}"))
            self._thread_ready.set()

    def _bg_thread_target(self):
        """Target function for the controller thread that creates and manages its own event loop"""
        try:
            # Create a new event loop for this thread
            with self._thread_com_lock:
                self._loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self._loop)
                self._loop.set_exception_handler(flyte.errors.silence_polling_error)
            logger.debug(f"Controller thread started with new event loop: {threading.current_thread().name}")

            # Create an event to signal the errors were observed in the thread's loop
            self._failure_event = Event()

            self._loop.run_until_complete(self._bg_worker_pool())
        except Exception as e:
            logger.error(f"Controller thread encountered an exception: {e}")
            self._set_exception(e)
            cast(Event, self._failure_event).set()
        finally:
            if self._loop and self._loop.is_running():
                self._loop.close()
            logger.debug(f"Controller thread exiting: {threading.current_thread().name}")

    async def _bg_get_action(
        self, action_id: identifier_pb2.ActionIdentifier, parent_action_name: str
    ) -> Optional[Action]:
        """Get the action from the informer"""
        # Ensure the informer is created and wait for it to be ready
        informer = await self._informers.get_or_create(
            action_id.run,
            parent_action_name,
            self._shared_queue,
            self._state_service,
            fn=self._bg_handle_informer_error,
            timeout=self._informer_start_wait_timeout,
            actions_service=self._actions_service,
        )
        if informer:
            return await informer.get(action_id.name)
        return None

    async def _bg_finalize_informer(
        self,
        run_id: identifier_pb2.RunIdentifier,
        parent_action_name: str,
        timeout: Optional[float] = None,
    ):
        informer = await self._informers.remove(run_name=run_id.name, parent_action_name=parent_action_name)
        if informer:
            await informer.stop()

    async def _bg_submit_action(self, action: Action) -> None:
        """Submit a resource to the informer. Returns immediately after enqueue."""
        logger.debug(f"{threading.current_thread().name} Submitting action {action.name}")
        informer = await self._informers.get_or_create(
            action.action_id.run,
            action.parent_action_name,
            self._shared_queue,
            self._state_service,
            fn=self._bg_handle_informer_error,
            timeout=self._informer_start_wait_timeout,
            actions_service=self._actions_service,
        )
        await informer.submit(action)

    async def _bg_wait_for_action(self, action: Action) -> Action:
        """Wait for an action to complete and return its final state."""
        informer = await self._informers.get_or_create(
            action.action_id.run,
            action.parent_action_name,
            self._shared_queue,
            self._state_service,
            fn=self._bg_handle_informer_error,
            timeout=self._informer_start_wait_timeout,
            actions_service=self._actions_service,
        )
        logger.debug(f"{threading.current_thread().name} Waiting for completion of {action.name}")
        # Wait for completion.  For trace actions apply a timeout so a
        # transient watch failure (e.g. gRPC deserialization returning None)
        # doesn't block the caller indefinitely.  Task actions may legitimately
        # run for hours, so they wait without a timeout.
        if action.type == "trace":
            _trace_timeout = float(os.getenv("_F_TRACE_COMPLETION_TIMEOUT", "60"))
            # An unlaunched trace is waited for as long as the launch's own retries can take. Retries on
            # ResourceExhausted have no cap of their own, so the wait needs one.
            _launch_deadline = time.monotonic() + self._max_retries * self._max_backoff_on_err
            while True:
                try:
                    await asyncio.wait_for(informer.wait_for_action_completion(action.name), timeout=_trace_timeout)
                    break
                except asyncio.TimeoutError:
                    current = await informer.get(action.name)
                    if current is not None and current.is_started():
                        # The server has it, and the worker is about to mark it done.
                        break
                    unlaunched = current is not None and not current.is_started()
                    if unlaunched and time.monotonic() < _launch_deadline:
                        # Not launched yet, so the server has no record and a task that exits now loses
                        # it. The launch is still being retried: count it and keep waiting.
                        logger.warning(
                            f"{threading.current_thread().name} Trace {action.name} not launched after "
                            f"{_trace_timeout}s, still retrying",
                            extra=_trace_record_unconfirmed("launch_pending"),
                        )
                        continue
                    logger.warning(
                        f"{threading.current_thread().name} Trace completion wait timed out after {_trace_timeout}s "
                        f"for {action.name}, continuing anyway",
                        extra=_trace_record_unconfirmed("launch_pending") if unlaunched else None,
                    )
                    await informer.fire_completion_event(action.name)
                    break
        else:
            await informer.wait_for_action_completion(action.name)
        logger.info(f"{threading.current_thread().name} Action {action.name} completed")

        # Get final resource state and clean up
        final_resource = await informer.get(action.name)
        if final_resource is None:
            logger.warning(f"Action {action.name} not found in cache after completion, returning action stub")
            return action
        logger.debug(f"{threading.current_thread().name} Removed completion event for action {action.name}")
        await informer.remove(action.name)  # TODO we should not remove maybe, we should keep a record of completed?
        logger.debug(f"{threading.current_thread().name} Removed action {action.name}")
        return final_resource

    async def _bg_wait_for_action_ready(self, action: Action) -> Action:
        """Wait for an action to have an address (or go terminal) and return its current state."""
        informer = await self._informers.get_or_create(
            action.action_id.run,
            action.parent_action_name,
            self._shared_queue,
            self._state_service,
            fn=self._bg_handle_informer_error,
            timeout=self._informer_start_wait_timeout,
            actions_service=self._actions_service,
        )
        await informer.wait_for_action_ready(action.name)
        current = await informer.get(action.name)
        return current if current is not None else action

    async def _bg_submit_and_wait_for_action(self, action: Action) -> Action:
        """Submit a resource and await its completion, returning the final state."""
        await self._bg_submit_action(action)
        return await self._bg_wait_for_action(action)

    async def _bg_cancel_action(self, action: Action):
        """
        Cancel an action.
        """
        if action.is_terminal():
            logger.info(f"Action {action.name} is already terminal, no need to cancel.")
            return

        started = action.is_started()
        action.mark_cancelled()
        if started:
            async with self._rate_limiter:
                logger.info(f"Cancelling action: {action.name}")
                try:
                    if self._actions_service:
                        await self._actions_service.abort(
                            actions_service_pb2.AbortRequest(action_id=action.action_id),
                            headers=_actions_metadata(action),
                        )
                    else:
                        await self._queue_service.abort_queued_action(
                            queue_service_pb2.AbortQueuedActionRequest(action_id=action.action_id),
                        )
                    logger.info(f"Successfully cancelled action: {action.name}")
                except ConnectError as e:
                    if e.code in [
                        Code.NOT_FOUND,
                        Code.FAILED_PRECONDITION,
                    ]:
                        logger.info(f"Action {action.name} not found, assumed completed or cancelled.")
                        return
        else:
            # If the action is not started, we have to ensure it does not get launched
            logger.info(f"Action {action.name} is not started, no need to cancel.")

        informer = await self._informers.get(run_name=action.run_name, parent_action_name=action.parent_action_name)
        if informer:
            await informer.fire_completion_event(action.name)

    async def _bg_launch(self, action: Action):
        """
        Attempt to launch an action.
        """
        if not action.is_started():
            async with self._rate_limiter:
                task: run_definition_pb2.TaskAction | None = None
                trace: run_definition_pb2.TraceAction | None = None
                condition: run_definition_pb2.ConditionAction | None = None
                if action.type == "task":
                    if action.task is None:
                        raise flyte.errors.RuntimeSystemError(
                            "NoTaskSpec", "Task Spec not found, cannot launch Task Action."
                        )
                    cache_key = None
                    logger.info(f"Action {action.name} has cache version {action.cache_key}")
                    if action.cache_key:
                        cache_key = StringValue(value=action.cache_key)

                    task = run_definition_pb2.TaskAction(
                        id=task_definition_pb2.TaskIdentifier(
                            version=action.task.task_template.id.version,
                            org=action.task.task_template.id.org,
                            project=action.task.task_template.id.project,
                            domain=action.task.task_template.id.domain,
                            name=action.task.task_template.id.name,
                        ),
                        spec=action.task,
                        cache_key=cache_key,
                        queue=action.queue,
                    )
                elif action.type == "trace":
                    trace = action.trace
                elif action.type == "condition":
                    condition = action.condition

                logger.debug(f"Attempting to launch action: {action.name}, actions? {bool(self._actions_service)}")
                try:
                    if self._actions_service:
                        from ._org_limits import CAPABILITIES_HEADER, CAPABILITY_ORG_LIMIT_EXCEEDED

                        await self._actions_service.enqueue(
                            actions_service_pb2.EnqueueRequest(
                                action=actions_service_pb2.Action(
                                    action_id=action.action_id,
                                    parent_action_name=action.parent_action_name,
                                    task=task,
                                    trace=trace,
                                    condition=condition,
                                    input_uri=action.inputs_uri,
                                    run_output_base=action.run_output_base,
                                    group=action.group.name if action.group else None,
                                    override_applied=action.override_applied,
                                ),
                            ),
                            timeout_ms=int(self._enqueue_timeout * 1000),
                            headers={
                                **_actions_metadata(action),
                                CAPABILITIES_HEADER: CAPABILITY_ORG_LIMIT_EXCEEDED,
                            },
                        )
                    else:
                        if action.override_applied:
                            # EnqueueActionRequest has no field for the flag, so the fork would run
                            # the override without recording it on the action; fail with the reason.
                            raise flyte.errors.RuntimeSystemError(
                                "ActionOverrideUnsupportedError",
                                f"Action {action.name} has an input or code override, but this controller "
                                f"enqueues through the queue service, which cannot carry it. Overrides need the "
                                f"actions service ({ACTIONS_SERVICE_CHECK_ENV_VAR}=1).",
                            )
                        await self._queue_service.enqueue_action(
                            queue_service_pb2.EnqueueActionRequest(
                                action_id=action.action_id,
                                parent_action_name=action.parent_action_name,
                                task=task,
                                trace=trace,
                                input_uri=action.inputs_uri,
                                run_output_base=action.run_output_base,
                                group=action.group.name if action.group else None,
                            ),
                            timeout_ms=int(self._enqueue_timeout * 1000),
                        )
                    logger.info(f"Successfully launched action: {action.name}")
                    self._consecutive_launch_timeouts = 0
                    action.mark_started()
                except httpx.TransportError as e:
                    # Transport-level failure (e.g. ConnectTimeout reaching the IDP during auth refresh,
                    # ReadTimeout, DNS failure). These never produced an HTTP response, so they bypass
                    # the ConnectError classification below. Treat as transient and retry with backoff.
                    logger.warning(
                        f"Transient transport error launching action {action.name} "
                        f"({type(e).__name__}: {e}); will back off and retry."
                    )
                    raise flyte.errors.SlowDownError(f"Transient transport error ({type(e).__name__}): {e}") from e
                except ConnectError as e:
                    if e.code == Code.DEADLINE_EXCEEDED:
                        self._consecutive_launch_timeouts += 1
                        if self._consecutive_launch_timeouts >= _LAUNCH_TIMEOUTS_BEFORE_NEW_CONNECTION:
                            logger.warning(
                                f"{self._consecutive_launch_timeouts} consecutive launch timeouts; "
                                "replacing the HTTP connection pool in case the pooled connection is dead."
                            )
                            self._consecutive_launch_timeouts = 0
                            try:
                                self._client_set.replace_http_client()
                            except Exception:
                                # Never let a failed replacement escape: it would bypass the
                                # SlowDownError retry path and fail the action immediately.
                                logger.exception("Failed to replace the HTTP client; keeping the existing one")
                    else:
                        # The server responded, so the connection is alive.
                        self._consecutive_launch_timeouts = 0
                    if e.code == Code.ALREADY_EXISTS:
                        logger.info(f"Action {action.name} already exists, continuing to monitor.")
                        action.mark_started()
                        return
                    from ._org_limits import org_entitlement_required, org_limit_exceeded, resource_exhausted

                    if (org_limit := org_limit_exceeded(e)) is not None:
                        # The org is at a limit (e.g. max_actions_per_run): no retry can clear it.
                        raise org_limit from e
                    if (entitlement := org_entitlement_required(e)) is not None:
                        # The org isn't entitled to what the action needs: no retry can clear that either.
                        raise entitlement from e
                    if (exhausted := resource_exhausted(e)) is not None:
                        raise exhausted from e
                    if e.code == Code.ABORTED:
                        # The run was aborted; engine will auto-abort other in-flight actions.
                        # Surface as a system error — outer handler in _bg_run wraps and exits.
                        raise flyte.errors.RuntimeSystemError(e.code.name, f"Run aborted: {e.message}") from e
                    if e.code in [
                        Code.INVALID_ARGUMENT,
                        Code.NOT_FOUND,
                    ]:
                        # Not retryable; surface as a per-action system error.
                        raise flyte.errors.RuntimeSystemError(
                            e.code.name, f"Action launch failed ({e.code.name}): {e.message}"
                        ) from e
                    # FAILED_PRECONDITION indicates the shard is wrong or we've hit a limit — retry with backoff.
                    # For all other errors, we will also retry with backoff.
                    logger.error(
                        f"Failed to launch action: {action.name}, Code: {e.code}, Details {e.message} backing off..."
                    )
                    logger.debug(f"Action details: {action}")
                    raise flyte.errors.SlowDownError(f"Failed to launch action: {e.message}") from e

    async def _bg_process(self, action: Action):
        """Process resource updates"""
        logger.debug(f"Processing action: name={action.name}, started={action.is_started()}")

        if not action.is_started():
            await self._bg_launch(action)
            # A trace has already run, so it's done once the server accepts it. Don't wait for the watch to echo
            # it back: when another actions replica took the launch, the echo never comes.
            if action.type == "trace" and action.is_started():
                informer = await self._informers.get(
                    run_name=action.run_name, parent_action_name=action.parent_action_name
                )
                if informer:
                    await informer.fire_completion_event(action.name)
        elif action.is_terminal():
            informer = await self._informers.get(run_name=action.run_name, parent_action_name=action.parent_action_name)
            if informer:
                await informer.fire_completion_event(action.name)
        elif action.address is not None:
            informer = await self._informers.get(run_name=action.run_name, parent_action_name=action.parent_action_name)
            if informer:
                await informer.fire_ready_event(action.name)
        else:
            logger.debug(f"Resource {action.name} still in progress...")

    async def _bg_log_stats(self):
        """Periodically log resource stats if debug is enabled"""
        while self._running:
            async for (
                started,
                pending,
                terminal,
            ) in self._informers.count_started_pending_terminal_actions():
                logger.info(f"Resource stats: Started={started}, Pending={pending}, Terminal={terminal}")
            await asyncio.sleep(self._resource_log_interval)

    async def _bg_run(self, worker_id: str):
        """Run loop with resource status logging"""
        logger.info(f"Worker {worker_id} started")
        while self._running:
            logger.debug(f"{threading.current_thread().name} Waiting for resource")
            action = await self._shared_queue.get()
            logger.debug(f"{threading.current_thread().name} Got resource {action.name}")
            try:
                try:
                    await self._bg_process(action)
                except flyte.errors.ResourceExhaustedError as e:
                    action.resource_exhausted_retries += 1
                    backoff = jittered(
                        min(
                            self._min_backoff_on_err * (2 ** min(action.resource_exhausted_retries - 1, 20)),
                            self._max_backoff_on_err,
                        )
                    )
                    logger.warning(
                        "Resource exhausted for action %s; retrying in %.1fs (attempt %d): %s",
                        action.name,
                        backoff,
                        action.resource_exhausted_retries,
                        e,
                    )
                    await asyncio.sleep(backoff)
                    if self._running and not action.is_terminal():
                        await self._shared_queue.put(action)
                except flyte.errors.SlowDownError as e:
                    action.retries += 1
                    if action.retries > self._max_retries:
                        raise
                    backoff = jittered(
                        min(self._min_backoff_on_err * (2 ** min(action.retries - 1, 20)), self._max_backoff_on_err)
                    )
                    logger.warning(
                        f"[{worker_id}] Backing off for {backoff:.2f}s [retry {action.retries}/{self._max_retries}] "
                        f"on action {action.name} due to error: {e}"
                    )
                    await asyncio.sleep(backoff)
                    logger.warning(f"[{worker_id}] Retrying action {action.name} after backoff")
                    await self._shared_queue.put(action)
            except Exception as e:
                org_refusal = isinstance(
                    e, (flyte.errors.OrgLimitExceededError, flyte.errors.OrgEntitlementRequiredError)
                )
                if org_refusal:
                    # Expected when a run fans out past its org's limit or entitlements: one per refused child, so not
                    # an error.
                    logger.warning(f"[{worker_id}] Action {action.name} refused for the org: {e}")
                else:
                    logger.error(f"[{worker_id}] Error in controller loop for {action.name}: {e}")
                if org_refusal:
                    # A user error the parent can catch, not a controller failure: wrapping it as a system error
                    # would make the platform retry the whole parent.
                    err: Exception = e
                else:
                    if isinstance(e, flyte.errors.SlowDownError):
                        reason = f"retries {action.retries} / {self._max_retries} exhausted"
                    else:
                        reason = f"non-retryable {type(e).__name__}"
                    err = flyte.errors.RuntimeSystemError(
                        code=type(e).__name__,
                        message=f"Controller failed for action {action.name} ({reason}): {e}",
                        worker=worker_id,
                    )
                    err.__cause__ = e
                action.set_client_error(err)
                informer = await self._informers.get(
                    run_name=action.run_name,
                    parent_action_name=action.parent_action_name,
                )
                if informer:
                    await informer.fire_completion_event(action.name)
            finally:
                self._shared_queue.task_done()

    @log
    async def _bg_stop(self):
        """Stop the controller"""
        self._running = False
        cast("asyncio.Task", self._resource_log_task).cancel()
        await self._informers.remove_and_stop_all()

from __future__ import annotations

import asyncio
from typing import AsyncIterator, Dict, List, Optional, Tuple

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from flyteidl2.actions import actions_service_pb2
from flyteidl2.common import identifier_pb2, phase_pb2
from flyteidl2.core import execution_pb2
from flyteidl2.task import task_definition_pb2
from flyteidl2.workflow import (
    queue_service_pb2,
    state_service_pb2,
)

import flyte.errors
from flyte._internal.controllers.remote._action import Action
from flyte._internal.controllers.remote._controller import Controller
from flyte._internal.controllers.remote._service_protocol import (
    ActionsService,
    ClientSet,
    QueueService,
    StateService,
)
from flyte._logging import logger
from flyte._utils import run_coros


class DummyService(QueueService, StateService, ClientSet):
    """
    Dummy service that implements the QueueService and StateService interfaces. This is used for testing
    purposes only.
    This service stores the queue and state in memory.
    The StateService waits for a few seconds and then calls a callback, which is a coroutine, allowing
    mutation of the state (phase) of the task. This is then returned in the watch API. When the watch API
    is invoked the first time, it returns all known tasks as runUpdate.
    """

    def __init__(
        self,
        phases: Dict[
            str,
            List[
                Tuple[
                    phase_pb2.ActionPhase,
                    Optional[execution_pb2.ExecutionError],
                    Optional[str],
                ]
            ],
        ],
        queue: Dict[str, queue_service_pb2.EnqueueActionRequest] | None = None,
    ):
        """
        Initialize the DummyService with a dictionary of phases for each run_id.name.
        :param phases: A dictionary mapping run_id.name to a list of phases.
        """
        self._queue: Dict[str, queue_service_pb2.EnqueueActionRequest] = queue or {}
        self._phases: Dict[
            str,
            List[
                Tuple[
                    phase_pb2.ActionPhase,
                    Optional[execution_pb2.ExecutionError],
                    Optional[str],
                ]
            ],
        ] = phases
        self._lock = asyncio.Lock()

    @classmethod
    async def create(
        cls,
        phases: Dict[
            str,
            List[
                Tuple[
                    phase_pb2.ActionPhase,
                    Optional[execution_pb2.ExecutionError],
                    Optional[str],
                ]
            ],
        ],
        queue: Dict[str, queue_service_pb2.EnqueueActionRequest] | None = None,
    ) -> DummyService:
        return cls(phases, queue)

    @property
    def queue_service(self) -> QueueService:
        return self

    @property
    def state_service(self) -> StateService:
        return self

    @property
    def actions_service(self) -> ActionsService | None:
        return None

    async def watch(
        self, req: state_service_pb2.WatchRequest, **kwargs
    ) -> AsyncIterator[state_service_pb2.WatchResponse]:
        """Simulate watching for state updates."""
        sentinel = False
        while True:
            async with self._lock:
                queue = self._queue.copy()

            for run_name, queue_req in queue.items():
                if self._phases.get(run_name):
                    # Update the phase sequentially
                    phase, error, outputs_uri = self._phases[run_name].pop(0)
                    yield state_service_pb2.WatchResponse(
                        action_update=state_service_pb2.ActionUpdate(
                            action_id=queue_req.action_id,
                            phase=phase,
                            # task_id=queue[run_name].task_id,  # TODO: do we removed task_id from proto?
                            error=error,
                            output_uri=outputs_uri,
                        )
                    )
            # We mimic sentinel
            if not sentinel:
                logger.info("DummyService: Sending sentinel update...")
                yield state_service_pb2.WatchResponse(
                    control_message=state_service_pb2.ControlMessage(
                        sentinel=True,
                    )
                )
            sentinel = True
            await asyncio.sleep(0.1)

    async def enqueue_action(
        self,
        req: queue_service_pb2.EnqueueActionRequest,
        **kwargs,
    ) -> queue_service_pb2.EnqueueActionResponse:
        """Enqueue a task."""
        print(f"Dummy service enqueuing task: {req.action_id.name}")
        if req.action_id.name in self._queue:
            pytest.fail("Task already in queue")
        self._queue[req.action_id.name] = req
        print("Enqueueing task:", req.action_id.name)
        return queue_service_pb2.EnqueueActionResponse()

    async def abort_queued_action(
        self,
        req: queue_service_pb2.AbortQueuedActionRequest,
        **kwargs,
    ) -> queue_service_pb2.AbortQueuedActionResponse:
        """Abort a queued task."""
        print(f"Dummy service aborting task: {req.action_id.name}")
        if req.action_id.name in self._queue:
            del self._queue[req.action_id.name]
        return queue_service_pb2.AbortQueuedActionResponse()

    # --- ActionsService methods (unified service) ---

    async def enqueue(
        self,
        req: actions_service_pb2.EnqueueRequest,
        **kwargs,
    ) -> actions_service_pb2.EnqueueResponse:
        """Enqueue via the unified actions service."""
        action = req.action
        name = action.action_id.name
        print(f"Dummy actions service enqueuing task: {name}")
        if name in self._queue:
            pytest.fail("Task already in queue")
        # Store as EnqueueActionRequest to reuse Watch/WatchForUpdates logic
        self._queue[name] = queue_service_pb2.EnqueueActionRequest(
            action_id=action.action_id,
        )
        print("Enqueueing task:", name)
        return actions_service_pb2.EnqueueResponse()

    async def watch_for_updates(
        self,
        req: actions_service_pb2.WatchForUpdatesRequest,
        **kwargs,
    ) -> AsyncIterator[actions_service_pb2.WatchForUpdatesResponse]:
        """Simulate watching for state updates via the unified actions service."""
        sentinel = False
        while True:
            async with self._lock:
                queue = self._queue.copy()

            for run_name, queue_req in queue.items():
                if self._phases.get(run_name):
                    phase, error, outputs_uri = self._phases[run_name].pop(0)
                    yield actions_service_pb2.WatchForUpdatesResponse(
                        action_update=state_service_pb2.ActionUpdate(
                            action_id=queue_req.action_id,
                            phase=phase,
                            error=error,
                            output_uri=outputs_uri,
                        )
                    )
            if not sentinel:
                logger.info("DummyService: Sending sentinel update (actions)...")
                yield actions_service_pb2.WatchForUpdatesResponse(
                    control_message=state_service_pb2.ControlMessage(
                        sentinel=True,
                    )
                )
            sentinel = True
            await asyncio.sleep(0.1)

    async def abort(
        self,
        req: actions_service_pb2.AbortRequest,
        **kwargs,
    ) -> actions_service_pb2.AbortResponse:
        """Abort via the unified actions service."""
        print(f"Dummy actions service aborting task: {req.action_id.name}")
        if req.action_id.name in self._queue:
            del self._queue[req.action_id.name]
        return actions_service_pb2.AbortResponse()


class DummyActionsService(DummyService):
    """
    DummyService variant that exposes itself as the unified ActionsService,
    exercising the new code path (Enqueue/WatchForUpdates/Abort).
    """

    @property
    def actions_service(self) -> ActionsService | None:
        return self


@pytest.mark.asyncio
async def test_basic_end_to_end_one_task():
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    service = DummyService.create(
        phases={
            "subrun-1": [
                (phase_pb2.ACTION_PHASE_RUNNING, None, None),
                (phase_pb2.ACTION_PHASE_RUNNING, None, None),
                (phase_pb2.ACTION_PHASE_RUNNING, None, None),
                (phase_pb2.ACTION_PHASE_RUNNING, None, None),
                (phase_pb2.ACTION_PHASE_RUNNING, None, None),
                (phase_pb2.ACTION_PHASE_RUNNING, None, None),
                (phase_pb2.ACTION_PHASE_RUNNING, None, None),
                (
                    phase_pb2.ACTION_PHASE_SUCCEEDED,
                    None,
                    "s3://bucket/run-id/sub-action/1",
                ),
            ],
        }
    )
    input_node = Action(
        action_id=identifier_pb2.ActionIdentifier(
            name="subrun-1",
            run=run_id,
        ),
        parent_action_name=parent_action_name,
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="output_uri",
    )
    c = Controller(client_coro=service, workers=2, max_system_retries=2)

    async def _run():
        final_node = await c.submit_action(input_node)
        assert final_node.started
        assert final_node.phase == phase_pb2.ACTION_PHASE_SUCCEEDED, (
            f"Expected phase to be PHASE_SUCCEEDED, found {phase_pb2.ActionPhase.Name(final_node.phase)},"
            f" for {final_node.action_id.name}"
        )
        assert final_node.realized_outputs_uri == "s3://bucket/run-id/sub-action/1"
        await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
        await c.stop()

    await run_coros(_run(), c.watch_for_errors())


@pytest.mark.asyncio
async def test_basic_three_tasks():
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action1/1",
            ),
        ],
        "subrun-2": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action2/1",
            ),
        ],
        "subrun-3": [
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/subrun-3/4",
            ),
        ],
    }
    service = DummyService.create(phases=phases)

    nodes = []
    for k, v in phases.items():
        nodes.append(
            Action(
                action_id=identifier_pb2.ActionIdentifier(
                    name=k,
                    run=run_id,
                ),
                parent_action_name=parent_action_name,
                task=task_definition_pb2.TaskSpec(),
                inputs_uri="input_uri",
                run_output_base="my_run_base",
            )
        )
    c = Controller(client_coro=service, workers=2, max_system_retries=2)
    futs = [c.submit_action(n) for n in nodes]
    final_nodes = await asyncio.gather(*futs)
    for final_node in final_nodes:
        assert final_node.started
        assert final_node.phase == phase_pb2.ACTION_PHASE_SUCCEEDED
        assert final_node.realized_outputs_uri

    await c._finalize_parent_action(run_id, parent_action_name)
    await c.stop()


@pytest.mark.asyncio
async def test_recover():
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action1/1",
            ),
        ],
        "subrun-2": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action2/5",
            ),
        ],
        "subrun-3": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action3/1",
            ),
        ],
    }
    service = DummyService.create(
        phases=phases,
        queue={
            "subrun-1": queue_service_pb2.EnqueueActionRequest(
                action_id=identifier_pb2.ActionIdentifier(
                    name="subrun-1",
                    run=run_id,
                ),
            ),
            "subrun-2": queue_service_pb2.EnqueueActionRequest(
                action_id=identifier_pb2.ActionIdentifier(
                    name="subrun-2",
                    run=run_id,
                ),
            ),
            "subrun-3": queue_service_pb2.EnqueueActionRequest(
                action_id=identifier_pb2.ActionIdentifier(
                    name="subrun-3",
                    run=run_id,
                ),
            ),
        },
    )

    nodes = []
    for k, v in phases.items():
        nodes.append(
            Action(
                action_id=identifier_pb2.ActionIdentifier(
                    name=k,
                    run=run_id,
                ),
                parent_action_name=parent_action_name,
                task=task_definition_pb2.TaskSpec(),
                inputs_uri="input_uri",
                run_output_base="run-base",
            )
        )
    c = Controller(client_coro=service, workers=2, max_system_retries=2)
    futs = [c.submit_action(n) for n in nodes]
    final_nodes = await asyncio.gather(*futs)
    for final_node in final_nodes:
        assert final_node.started
        assert final_node.phase == phase_pb2.ACTION_PHASE_SUCCEEDED
        assert final_node.realized_outputs_uri

    await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
    await c.stop()


@pytest.mark.asyncio
async def test_multiple_submits_sequential():
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action1/1",
            ),
        ],
        "subrun-2": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action2/1",
            ),
        ],
    }
    service = DummyService.create(phases=phases)

    c = Controller(client_coro=service, workers=2, max_system_retries=2)

    # Submit first node
    node1 = Action(
        action_id=identifier_pb2.ActionIdentifier(
            name="subrun-1",
            run=run_id,
        ),
        parent_action_name=parent_action_name,
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="run-base",
    )
    final_node1 = await c.submit_action(node1)
    assert final_node1.started
    assert final_node1.phase == phase_pb2.ACTION_PHASE_SUCCEEDED

    # Submit second node
    node2 = Action(
        action_id=identifier_pb2.ActionIdentifier(
            name="subrun-2",
            run=run_id,
        ),
        parent_action_name=parent_action_name,
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="run-base",
    )
    final_node2 = await c.submit_action(node2)
    assert final_node2.started
    assert final_node2.phase == phase_pb2.ACTION_PHASE_SUCCEEDED
    assert final_node2.realized_outputs_uri

    await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
    await c.stop()


@pytest.mark.asyncio
async def test_submit_with_failure_phase():
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_FAILED,
                execution_pb2.ExecutionError(message="Task failed due to timeout"),
                None,
            ),
        ],
        "subrun-2": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action2/1",
            ),
        ],
    }
    service = DummyService.create(phases=phases)

    c = Controller(client_coro=service, workers=2, max_system_retries=2)

    # Submit first node (expected to fail)
    node1 = Action(
        action_id=identifier_pb2.ActionIdentifier(
            name="subrun-1",
            run=run_id,
        ),
        parent_action_name=parent_action_name,
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="run-base",
    )
    final_node1 = await c.submit_action(node1)
    assert final_node1.started
    assert final_node1.phase == phase_pb2.ACTION_PHASE_FAILED
    assert final_node1.err.message == "Task failed due to timeout"

    # Submit second node (expected to succeed)
    node2 = Action(
        action_id=identifier_pb2.ActionIdentifier(
            name="subrun-2",
            run=run_id,
        ),
        parent_action_name=parent_action_name,
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="run-base",
    )
    final_node2 = await c.submit_action(node2)
    assert final_node2.started
    assert final_node2.phase == phase_pb2.ACTION_PHASE_SUCCEEDED

    await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
    await c.stop()


@pytest.mark.asyncio
async def test_multiple_submits_with_mixed_phases():
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action1/1",
            ),
        ],
        "subrun-2": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_FAILED,
                execution_pb2.ExecutionError(message="Task failed due to error"),
                None,
            ),
        ],
        "subrun-3": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action3/1",
            ),
        ],
    }
    service = DummyService.create(phases=phases)

    nodes = []
    for k, v in phases.items():
        nodes.append(
            Action(
                action_id=identifier_pb2.ActionIdentifier(
                    name=k,
                    run=run_id,
                ),
                parent_action_name=parent_action_name,
                task=task_definition_pb2.TaskSpec(),
                inputs_uri="input_uri",
                run_output_base="output-base",
            )
        )

    c = Controller(client_coro=service, workers=2, max_system_retries=2)

    # Submit all nodes
    futs = [c.submit_action(n) for n in nodes]
    final_nodes = await asyncio.gather(*futs)

    # Validate results
    assert final_nodes[0].started
    assert final_nodes[0].phase == phase_pb2.ACTION_PHASE_SUCCEEDED

    assert final_nodes[1].started
    assert final_nodes[1].phase == phase_pb2.ACTION_PHASE_FAILED
    assert final_nodes[1].err.message == "Task failed due to error"

    assert final_nodes[2].started
    assert final_nodes[2].phase == phase_pb2.ACTION_PHASE_SUCCEEDED

    await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
    await c.stop()


@pytest.mark.asyncio
async def test_submit_with_failure_phase_no_err():
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_FAILED, None, None),
        ],
    }
    service = DummyService.create(phases=phases)

    c = Controller(client_coro=service, workers=2, max_system_retries=2)

    # Submit first node (expected to fail)
    node1 = Action(
        action_id=identifier_pb2.ActionIdentifier(
            name="subrun-1",
            run=run_id,
        ),
        parent_action_name=parent_action_name,
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="run-base",
    )
    final_node1 = await c.submit_action(node1)
    assert final_node1.started
    assert final_node1.phase == phase_pb2.ACTION_PHASE_FAILED
    assert final_node1.err is None

    await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
    await c.stop()


@pytest.mark.asyncio
async def test_cancel_queued_action():
    """Test that cancelling a queued action properly invokes AbortQueuedAction"""
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
        ],
    }

    # Create service and track calls to AbortQueuedAction
    abort_called = False

    class TrackingService(DummyService):
        async def abort_queued_action(self, req, **kwargs):
            nonlocal abort_called
            abort_called = True
            return await super().abort_queued_action(req, **kwargs)

    async def create_tracking_service():
        return TrackingService(phases=phases)

    c = Controller(client_coro=create_tracking_service(), workers=2, max_system_retries=2)

    # Create and enqueue an action
    action = Action(
        action_id=identifier_pb2.ActionIdentifier(
            name="subrun-1",
            run=run_id,
        ),
        parent_action_name=parent_action_name,
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="run-base",
    )

    # Start submitting the action but don't wait for completion
    submit_task = asyncio.create_task(c.submit_action(action))

    # Give it time to enqueue and start
    await asyncio.sleep(0.3)

    # Mark the action as started (simulating that it has been enqueued)
    action.mark_started()

    # Cancel the action
    await c.cancel_action(action)

    # Verify that AbortQueuedAction was called
    assert abort_called, "AbortQueuedAction should have been called"

    # Clean up
    submit_task.cancel()
    try:
        await submit_task
    except asyncio.CancelledError:
        pass

    await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
    await c.stop()


# ---- Tests exercising the unified ActionsService code path ----


@pytest.mark.asyncio
async def test_actions_service_end_to_end():
    """Test basic end-to-end flow using the unified ActionsService (Enqueue/WatchForUpdates/Abort)."""
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    service = DummyActionsService.create(
        phases={
            "subrun-1": [
                (phase_pb2.ACTION_PHASE_RUNNING, None, None),
                (phase_pb2.ACTION_PHASE_RUNNING, None, None),
                (phase_pb2.ACTION_PHASE_RUNNING, None, None),
                (
                    phase_pb2.ACTION_PHASE_SUCCEEDED,
                    None,
                    "s3://bucket/run-id/sub-action/1",
                ),
            ],
        }
    )
    input_node = Action(
        action_id=identifier_pb2.ActionIdentifier(
            name="subrun-1",
            run=run_id,
        ),
        parent_action_name=parent_action_name,
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="output_uri",
    )
    c = Controller(client_coro=service, workers=2, max_system_retries=2)

    async def _run():
        final_node = await c.submit_action(input_node)
        assert final_node.started
        assert final_node.phase == phase_pb2.ACTION_PHASE_SUCCEEDED, (
            f"Expected phase to be PHASE_SUCCEEDED, found {phase_pb2.ActionPhase.Name(final_node.phase)},"
            f" for {final_node.action_id.name}"
        )
        assert final_node.realized_outputs_uri == "s3://bucket/run-id/sub-action/1"
        await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
        await c.stop()

    await run_coros(_run(), c.watch_for_errors())


@pytest.mark.asyncio
async def test_actions_service_three_tasks():
    """Test multiple concurrent tasks using the unified ActionsService."""
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action1/1",
            ),
        ],
        "subrun-2": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action2/1",
            ),
        ],
        "subrun-3": [
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/subrun-3/4",
            ),
        ],
    }
    service = DummyActionsService.create(phases=phases)

    nodes = []
    for k, v in phases.items():
        nodes.append(
            Action(
                action_id=identifier_pb2.ActionIdentifier(
                    name=k,
                    run=run_id,
                ),
                parent_action_name=parent_action_name,
                task=task_definition_pb2.TaskSpec(),
                inputs_uri="input_uri",
                run_output_base="my_run_base",
            )
        )
    c = Controller(client_coro=service, workers=2, max_system_retries=2)
    futs = [c.submit_action(n) for n in nodes]
    final_nodes = await asyncio.gather(*futs)
    for final_node in final_nodes:
        assert final_node.started
        assert final_node.phase == phase_pb2.ACTION_PHASE_SUCCEEDED
        assert final_node.realized_outputs_uri

    await c._finalize_parent_action(run_id, parent_action_name)
    await c.stop()


@pytest.mark.asyncio
async def test_actions_service_failure():
    """Test failure handling using the unified ActionsService."""
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_FAILED,
                execution_pb2.ExecutionError(message="Task failed"),
                None,
            ),
        ],
    }
    service = DummyActionsService.create(phases=phases)

    c = Controller(client_coro=service, workers=2, max_system_retries=2)

    node = Action(
        action_id=identifier_pb2.ActionIdentifier(
            name="subrun-1",
            run=run_id,
        ),
        parent_action_name=parent_action_name,
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="run-base",
    )
    final_node = await c.submit_action(node)
    assert final_node.started
    assert final_node.phase == phase_pb2.ACTION_PHASE_FAILED
    assert final_node.err.message == "Task failed"

    await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
    await c.stop()


@pytest.mark.asyncio
async def test_actions_service_cancel():
    """Test that cancelling uses Abort when ActionsService is available."""
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
        ],
    }

    abort_called = False

    class TrackingActionsService(DummyActionsService):
        async def abort(self, req, **kwargs):
            nonlocal abort_called
            abort_called = True
            return await super().abort(req, **kwargs)

    async def create_tracking_service():
        return TrackingActionsService(phases=phases)

    c = Controller(client_coro=create_tracking_service(), workers=2, max_system_retries=2)

    action = Action(
        action_id=identifier_pb2.ActionIdentifier(
            name="subrun-1",
            run=run_id,
        ),
        parent_action_name=parent_action_name,
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="run-base",
    )

    submit_task = asyncio.create_task(c.submit_action(action))
    await asyncio.sleep(0.3)
    action.mark_started()
    await c.cancel_action(action)

    assert abort_called, "Abort should have been called (not AbortQueuedAction)"

    submit_task.cancel()
    try:
        await submit_task
    except asyncio.CancelledError:
        pass

    await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
    await c.stop()


@pytest.mark.asyncio
async def test_actions_service_recover():
    """Test recovery (pre-populated queue) using the unified ActionsService."""
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(
        name="root_run",
    )
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action1/1",
            ),
        ],
        "subrun-2": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (
                phase_pb2.ACTION_PHASE_SUCCEEDED,
                None,
                "s3://bucket/run-id/sub-action2/1",
            ),
        ],
    }
    service = DummyActionsService.create(
        phases=phases,
        queue={
            "subrun-1": queue_service_pb2.EnqueueActionRequest(
                action_id=identifier_pb2.ActionIdentifier(
                    name="subrun-1",
                    run=run_id,
                ),
            ),
            "subrun-2": queue_service_pb2.EnqueueActionRequest(
                action_id=identifier_pb2.ActionIdentifier(
                    name="subrun-2",
                    run=run_id,
                ),
            ),
        },
    )

    nodes = []
    for k in phases:
        nodes.append(
            Action(
                action_id=identifier_pb2.ActionIdentifier(
                    name=k,
                    run=run_id,
                ),
                parent_action_name=parent_action_name,
                task=task_definition_pb2.TaskSpec(),
                inputs_uri="input_uri",
                run_output_base="run-base",
            )
        )
    c = Controller(client_coro=service, workers=2, max_system_retries=2)
    futs = [c.submit_action(n) for n in nodes]
    final_nodes = await asyncio.gather(*futs)
    for final_node in final_nodes:
        assert final_node.started
        assert final_node.phase == phase_pb2.ACTION_PHASE_SUCCEEDED
        assert final_node.realized_outputs_uri

    await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
    await c.stop()


# ── ConnectError handling tests ──────────────────────────────────────────────


def _ce_make_run_id():
    return identifier_pb2.RunIdentifier(name="root_run")


def _ce_make_action(name="subrun-1", run_id=None):
    if run_id is None:
        run_id = _ce_make_run_id()
    return Action(
        action_id=identifier_pb2.ActionIdentifier(name=name, run=run_id),
        parent_action_name="parent_action",
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="run-base",
    )


@pytest.mark.asyncio
async def test_enqueue_already_exists_continues_monitoring():
    """When enqueue raises ALREADY_EXISTS, the controller continues to monitor.

    Simulates the real scenario: the action already exists on the server (pre-populated
    in the watch queue) so the watch stream delivers updates even though enqueue fails.
    """
    run_id = _ce_make_run_id()
    action_id = identifier_pb2.ActionIdentifier(name="subrun-1", run=run_id)
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_SUCCEEDED, None, "s3://out/1"),
        ],
    }

    # Pre-populate the queue so watch delivers updates for this action
    pre_queue = {
        "subrun-1": queue_service_pb2.EnqueueActionRequest(action_id=action_id),
    }

    class AlreadyExistsService(DummyService):
        async def enqueue_action(self, req, **kwargs):
            raise ConnectError(Code.ALREADY_EXISTS, "action already exists")

    service = AlreadyExistsService(phases=phases, queue=pre_queue)

    async def create_service():
        return service

    action = _ce_make_action("subrun-1", run_id)
    c = Controller(client_coro=create_service(), workers=2, max_system_retries=2)

    async def _run():
        final_node = await c.submit_action(action)
        assert final_node.started
        assert final_node.phase == phase_pb2.ACTION_PHASE_SUCCEEDED
        await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
        await c.stop()

    await run_coros(_run(), c.watch_for_errors())


@pytest.mark.asyncio
async def test_enqueue_failed_precondition_retries_then_fails():
    """FAILED_PRECONDITION signals 'wrong shard / hit limit' — controller retries with backoff
    until max_system_retries is exhausted, then surfaces a RuntimeSystemError on client_err."""
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_SUCCEEDED, None, None),
        ],
    }

    class FailedPreconditionService(DummyService):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.enqueue_calls = 0

        async def enqueue_action(self, req, **kwargs):
            self.enqueue_calls += 1
            raise ConnectError(Code.FAILED_PRECONDITION, "bad state")

    service = FailedPreconditionService(phases=phases)

    async def create_service():
        return service

    run_id = _ce_make_run_id()
    action = _ce_make_action("subrun-1", run_id)
    c = Controller(
        client_coro=create_service(),
        workers=2,
        max_system_retries=2,
        min_backoff_on_err_sec=0.01,
    )

    async def _run():
        final_node = await c.submit_action(action)
        assert final_node.client_err is not None
        assert isinstance(final_node.client_err, flyte.errors.RuntimeSystemError)
        # Retried before giving up: 1 initial attempt + max_system_retries.
        assert service.enqueue_calls >= 3, f"expected retries; got {service.enqueue_calls} attempts"
        await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
        await c.stop()

    await run_coros(_run(), c.watch_for_errors())


@pytest.mark.asyncio
async def test_enqueue_failed_precondition_retries_then_succeeds():
    """FAILED_PRECONDITION followed by success: controller retries and the action completes."""
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_SUCCEEDED, None, "s3://out/1"),
        ],
    }

    class TransientFailedPreconditionService(DummyService):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.enqueue_calls = 0

        async def enqueue_action(self, req, **kwargs):
            self.enqueue_calls += 1
            if self.enqueue_calls == 1:
                raise ConnectError(Code.FAILED_PRECONDITION, "wrong shard")
            return await super().enqueue_action(req, **kwargs)

    service = TransientFailedPreconditionService(phases=phases)

    async def create_service():
        return service

    run_id = _ce_make_run_id()
    action = _ce_make_action("subrun-1", run_id)
    c = Controller(
        client_coro=create_service(),
        workers=2,
        max_system_retries=3,
        min_backoff_on_err_sec=0.01,
    )

    async def _run():
        final_node = await c.submit_action(action)
        assert final_node.started
        assert final_node.phase == phase_pb2.ACTION_PHASE_SUCCEEDED
        assert final_node.client_err is None
        assert service.enqueue_calls == 2
        await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
        await c.stop()

    await run_coros(_run(), c.watch_for_errors())


@pytest.mark.asyncio
async def test_enqueue_aborted_raises_system_error_without_retry():
    """ABORTED indicates the run was aborted — engine auto-aborts other in-flight actions.
    The action surfaces a system error with no retry; the outer worker handler wraps it."""
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_SUCCEEDED, None, None),
        ],
    }

    class AbortedService(DummyService):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.enqueue_calls = 0

        async def enqueue_action(self, req, **kwargs):
            self.enqueue_calls += 1
            raise ConnectError(Code.ABORTED, "run aborted")

    service = AbortedService(phases=phases)

    async def create_service():
        return service

    run_id = _ce_make_run_id()
    action = _ce_make_action("subrun-1", run_id)
    c = Controller(
        client_coro=create_service(),
        workers=2,
        max_system_retries=5,
        min_backoff_on_err_sec=0.01,
    )

    final_node = await c.submit_action(action)
    assert final_node.client_err is not None
    assert isinstance(final_node.client_err, flyte.errors.RuntimeSystemError)
    # No retry — exactly one launch attempt, action.retries untouched.
    assert service.enqueue_calls == 1, f"expected no retry, got {service.enqueue_calls} attempts"
    assert action.retries == 0
    # Underlying cause carries the ABORTED code with the "Run aborted" message.
    cause = final_node.client_err.__cause__
    assert isinstance(cause, flyte.errors.RuntimeSystemError)
    assert cause.code == Code.ABORTED.name
    assert "Run aborted" in str(cause)
    await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
    await c.stop()


@pytest.mark.asyncio
async def test_queue_service_rejects_overridden_action_without_enqueuing():
    """EnqueueActionRequest cannot carry override_applied, so the controller fails the
    action with the reason instead of enqueuing it without the flag."""
    phases = {"subrun-1": [(phase_pb2.ACTION_PHASE_SUCCEEDED, None, None)]}

    class CountingService(DummyService):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.enqueue_calls = 0

        async def enqueue_action(self, req, **kwargs):
            self.enqueue_calls += 1
            return await super().enqueue_action(req, **kwargs)

    service = CountingService(phases=phases)

    async def create_service():
        return service

    run_id = _ce_make_run_id()
    action = _ce_make_action("subrun-1", run_id)
    action.override_applied = True
    c = Controller(client_coro=create_service(), workers=2, max_system_retries=2, min_backoff_on_err_sec=0.01)

    final_node = await c.submit_action(action)
    assert service.enqueue_calls == 0
    assert isinstance(final_node.client_err, flyte.errors.RuntimeSystemError)
    assert "actions service" in str(final_node.client_err.__cause__ or final_node.client_err)
    await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
    await c.stop()


@pytest.mark.asyncio
async def test_enqueue_invalid_argument_raises_system_error_without_retry():
    """INVALID_ARGUMENT is non-retryable — surfaced immediately."""
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_SUCCEEDED, None, None),
        ],
    }

    class InvalidArgumentService(DummyService):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.enqueue_calls = 0

        async def enqueue_action(self, req, **kwargs):
            self.enqueue_calls += 1
            raise ConnectError(Code.INVALID_ARGUMENT, "bad argument")

    service = InvalidArgumentService(phases=phases)

    async def create_service():
        return service

    run_id = _ce_make_run_id()
    action = _ce_make_action("subrun-1", run_id)
    c = Controller(
        client_coro=create_service(),
        workers=2,
        max_system_retries=5,
        min_backoff_on_err_sec=0.01,
    )

    async def _run():
        final_node = await c.submit_action(action)
        assert final_node.client_err is not None
        assert isinstance(final_node.client_err, flyte.errors.RuntimeSystemError)
        assert service.enqueue_calls == 1
        cause = final_node.client_err.__cause__
        assert isinstance(cause, flyte.errors.RuntimeSystemError)
        assert cause.code == Code.INVALID_ARGUMENT.name
        await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
        await c.stop()

    await run_coros(_run(), c.watch_for_errors())


@pytest.mark.asyncio
async def test_enqueue_not_found_raises_system_error_without_retry():
    """NOT_FOUND on enqueue is non-retryable — surfaced immediately."""
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_SUCCEEDED, None, None),
        ],
    }

    class NotFoundService(DummyService):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.enqueue_calls = 0

        async def enqueue_action(self, req, **kwargs):
            self.enqueue_calls += 1
            raise ConnectError(Code.NOT_FOUND, "not found")

    service = NotFoundService(phases=phases)

    async def create_service():
        return service

    run_id = _ce_make_run_id()
    action = _ce_make_action("subrun-1", run_id)
    c = Controller(
        client_coro=create_service(),
        workers=2,
        max_system_retries=5,
        min_backoff_on_err_sec=0.01,
    )

    async def _run():
        final_node = await c.submit_action(action)
        assert final_node.client_err is not None
        assert isinstance(final_node.client_err, flyte.errors.RuntimeSystemError)
        assert service.enqueue_calls == 1
        cause = final_node.client_err.__cause__
        assert isinstance(cause, flyte.errors.RuntimeSystemError)
        assert cause.code == Code.NOT_FOUND.name
        await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
        await c.stop()

    await run_coros(_run(), c.watch_for_errors())


@pytest.mark.asyncio
async def test_enqueue_unavailable_retries_then_succeeds():
    """When enqueue raises UNAVAILABLE, the controller retries with backoff."""
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_SUCCEEDED, None, "s3://out/1"),
        ],
    }

    class UnavailableOnceService(DummyService):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._enqueue_count = 0

        async def enqueue_action(self, req, **kwargs):
            self._enqueue_count += 1
            if self._enqueue_count == 1:
                raise ConnectError(Code.UNAVAILABLE, "temporarily down")
            return await super().enqueue_action(req, **kwargs)

    service = UnavailableOnceService(phases=phases)

    async def create_service():
        return service

    run_id = _ce_make_run_id()
    action = _ce_make_action("subrun-1", run_id)
    c = Controller(client_coro=create_service(), workers=2, max_system_retries=2)

    async def _run():
        final_node = await c.submit_action(action)
        assert final_node.started
        assert final_node.phase == phase_pb2.ACTION_PHASE_SUCCEEDED
        assert service._enqueue_count == 2
        await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
        await c.stop()

    await run_coros(_run(), c.watch_for_errors())


@pytest.mark.asyncio
async def test_cancel_not_found_is_silent():
    """When abort raises NOT_FOUND during cancel, controller treats it as already terminated."""
    phases = {
        "subrun-1": [
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
            (phase_pb2.ACTION_PHASE_RUNNING, None, None),
        ],
    }

    abort_called = False

    class NotFoundAbortService(DummyService):
        async def abort_queued_action(self, req, **kwargs):
            nonlocal abort_called
            abort_called = True
            raise ConnectError(Code.NOT_FOUND, "action gone")

    async def create_service():
        return NotFoundAbortService(phases=phases)

    run_id = _ce_make_run_id()
    action = _ce_make_action("subrun-1", run_id)
    c = Controller(client_coro=create_service(), workers=2, max_system_retries=2)

    submit_task = asyncio.create_task(c.submit_action(action))
    await asyncio.sleep(0.3)
    action.mark_started()

    # Cancel should not raise despite NOT_FOUND from abort
    await c.cancel_action(action)
    assert abort_called

    submit_task.cancel()
    try:
        await submit_task
    except asyncio.CancelledError:
        pass

    await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
    await c.stop()


@pytest.mark.asyncio
async def test_cancel_after_launch_sends_abort_without_watch_update():
    """A launched action must be aborted on cancel even if the watch has not reported a phase yet.

    The actions-service watch only streams terminal phases, so nothing else marks the action started
    while it runs. Before the fix, cancel took the "not started" branch and the child kept running.
    """
    parent_action_name = "parent_action"
    run_id = identifier_pb2.RunIdentifier(name="root_run")

    abort_called = False

    class TrackingActionsService(DummyActionsService):
        async def abort(self, req, **kwargs):
            nonlocal abort_called
            abort_called = True
            return await super().abort(req, **kwargs)

    service = TrackingActionsService(phases={"subrun-1": []})

    async def create_service():
        return service

    c = Controller(client_coro=create_service(), workers=2, max_system_retries=2)

    action = Action(
        action_id=identifier_pb2.ActionIdentifier(name="subrun-1", run=run_id),
        parent_action_name=parent_action_name,
        task=task_definition_pb2.TaskSpec(),
        inputs_uri="input_uri",
        run_output_base="run-base",
    )

    submit_task = asyncio.create_task(c.submit_action(action))
    for _ in range(50):
        await asyncio.sleep(0.05)
        if "subrun-1" in service._queue:
            break
    assert "subrun-1" in service._queue, "action was never enqueued"

    await c.cancel_action(action)

    assert abort_called, "Abort should have been called for a launched action"
    assert "subrun-1" not in service._queue

    submit_task.cancel()
    try:
        await submit_task
    except asyncio.CancelledError:
        pass

    await c._finalize_parent_action(run_id=run_id, parent_action_name=parent_action_name)
    await c.stop()


class NeverEchoesService(DummyActionsService):
    """Refuses the first enqueues as a control plane under load does, and never echoes the action on the watch."""

    def __init__(self, refusals: int):
        super().__init__(phases={})
        self._refusals = refusals
        self.attempts = 0

    async def enqueue(self, req, **kwargs):
        self.attempts += 1
        if self.attempts <= self._refusals:
            raise ConnectError(Code.UNAVAILABLE, "Request timed out")
        return actions_service_pb2.EnqueueResponse()

    async def watch_for_updates(self, req, **kwargs):
        yield actions_service_pb2.WatchForUpdatesResponse(
            control_message=state_service_pb2.ControlMessage(sentinel=True),
        )
        await asyncio.Event().wait()


async def _trace_timeout_warnings(refusals: int) -> tuple[list, int]:
    """Submits a trace whose watch never echoes it. Returns the `extra` of each trace warning, in order,
    and how many times the launch was attempted by the time the wait returned."""
    from unittest.mock import patch

    from flyte._internal.controllers.remote import _core

    run_id = _ce_make_run_id()
    service = NeverEchoesService(refusals=refusals)

    async def create_service():
        return service

    action = Action(
        action_id=identifier_pb2.ActionIdentifier(name="trace-1", run=run_id),
        parent_action_name="parent_action",
        type="trace",
        inputs_uri="input_uri",
        run_output_base="run-base",
    )
    c = Controller(client_coro=create_service(), workers=2, max_system_retries=10, min_backoff_on_err_sec=0.2)
    attempts = []

    async def _run():
        await c.submit_action(action)
        attempts.append(service.attempts)
        await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
        await c.stop()

    with patch.object(_core.logger, "warning", wraps=_core.logger.warning) as warning:
        await run_coros(_run(), c.watch_for_errors())
    extras = [call.kwargs.get("extra") for call in warning.call_args_list if "Trace " in call.args[0]]
    return extras, attempts[0]


@pytest.mark.asyncio
async def test_a_trace_waits_for_its_launch_and_counts_the_wait(monkeypatch):
    """Before: a trace whose launch was still retrying at the completion timeout was taken as recorded, so a
    task that exited then lost it. Now the wait continues until the launch is accepted, and each timeout
    spent waiting is counted."""
    monkeypatch.setenv("_F_TRACE_COMPLETION_TIMEOUT", "0.1")
    extras, attempts = await _trace_timeout_warnings(refusals=3)
    pending = {"metric_type": "counter", "metric_name": "trace_record_unconfirmed", "reason": "launch_pending"}
    assert attempts == 4
    assert pending in extras
    # Once launched, the trace is done without its watch echo.
    assert all(extra == pending for extra in extras)


@pytest.mark.asyncio
async def test_a_launched_trace_does_not_wait_for_its_echo(monkeypatch):
    """Before: a launched trace waited out the completion timeout when its watch echo never came, as when
    another actions replica took the launch. Now the launch completes it."""
    monkeypatch.setenv("_F_TRACE_COMPLETION_TIMEOUT", "30")
    extras, attempts = await asyncio.wait_for(_trace_timeout_warnings(refusals=0), timeout=5)
    assert attempts == 1
    assert extras == []


class AlwaysExhaustedService(NeverEchoesService):
    """Refuses every enqueue as resource exhausted, which the controller retries without a cap."""

    async def enqueue(self, req, **kwargs):
        self.attempts += 1
        raise ConnectError(Code.RESOURCE_EXHAUSTED, "rate limited")


@pytest.mark.asyncio
async def test_the_wait_for_an_unlaunched_trace_is_capped(monkeypatch):
    """Launch retries on resource exhaustion never run out, so the wait for an unlaunched trace has its own
    cap: the longest the ordinary launch retries can take. Past it the trace is counted and the task continues."""
    from unittest.mock import patch

    from flyte._internal.controllers.remote import _core

    monkeypatch.setenv("_F_TRACE_COMPLETION_TIMEOUT", "0.1")
    monkeypatch.setenv("_F_MAX_BFF_ON_ERR", "0.2")
    run_id = _ce_make_run_id()
    service = AlwaysExhaustedService(refusals=0)

    async def create_service():
        return service

    action = Action(
        action_id=identifier_pb2.ActionIdentifier(name="trace-1", run=run_id),
        parent_action_name="parent_action",
        type="trace",
        inputs_uri="input_uri",
        run_output_base="run-base",
    )
    # The cap is max_system_retries * _F_MAX_BFF_ON_ERR = 0.4s.
    c = Controller(client_coro=create_service(), workers=2, max_system_retries=2, min_backoff_on_err_sec=0.05)

    async def _run():
        await asyncio.wait_for(c.submit_action(action), timeout=5)
        await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
        await c.stop()

    with patch.object(_core.logger, "warning", wraps=_core.logger.warning) as warning:
        await run_coros(_run(), c.watch_for_errors())

    pending = {"metric_type": "counter", "metric_name": "trace_record_unconfirmed", "reason": "launch_pending"}
    gave_up = [call for call in warning.call_args_list if "continuing anyway" in call.args[0]]
    assert len(gave_up) == 1
    assert gave_up[0].kwargs.get("extra") == pending


class SlowToSyncService(DummyActionsService):
    """A watch whose first snapshot arrives late: a child recorded by an earlier attempt, then the sentinel."""

    def __init__(self, sync_delay: float):
        super().__init__(phases={})
        self._sync_delay = sync_delay

    async def watch_for_updates(self, req, **kwargs):
        await asyncio.sleep(self._sync_delay)
        yield actions_service_pb2.WatchForUpdatesResponse(
            action_update=state_service_pb2.ActionUpdate(
                action_id=identifier_pb2.ActionIdentifier(name="recorded", run=req.parent_action_id.run),
                phase=phase_pb2.ACTION_PHASE_SUCCEEDED,
                output_uri="s3://out/recorded",
            )
        )
        yield actions_service_pb2.WatchForUpdatesResponse(
            control_message=state_service_pb2.ControlMessage(sentinel=True),
        )
        await asyncio.Event().wait()


async def _lookup_recorded_action(sync_delay: float):
    run_id = _ce_make_run_id()
    service = SlowToSyncService(sync_delay=sync_delay)

    async def create_service():
        return service

    c = Controller(client_coro=create_service(), workers=2, max_system_retries=2, thread_wait_timeout_sec=0.05)
    found = []

    async def _run():
        found.append(await c.get_action(identifier_pb2.ActionIdentifier(name="recorded", run=run_id), "parent_action"))
        await c._finalize_parent_action(run_id=run_id, parent_action_name="parent_action")
        await c.stop()

    await run_coros(_run(), c.watch_for_errors())
    return found[0]


@pytest.mark.asyncio
async def test_informer_sync_timeout_is_configurable(monkeypatch):
    """_F_INFORMER_SYNC_TIMEOUT lets a lookup wait out a first sync slower than the default."""
    monkeypatch.setenv("_F_INFORMER_SYNC_TIMEOUT", "5")
    found = await _lookup_recorded_action(sync_delay=0.5)
    assert found is not None
    assert found.phase == phase_pb2.ACTION_PHASE_SUCCEEDED


@pytest.mark.asyncio
async def test_informer_sync_timeout_default_is_unchanged(monkeypatch):
    """Without the setting the wait is the controller's existing timeout, and the lookup misses as before."""
    monkeypatch.delenv("_F_INFORMER_SYNC_TIMEOUT", raising=False)
    assert await _lookup_recorded_action(sync_delay=0.5) is None

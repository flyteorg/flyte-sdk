"""Regression tests for limit enforcement and pagination in Trigger.listall and Task.listall."""

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from flyteidl2.task import task_definition_pb2, task_service_pb2
from flyteidl2.trigger import trigger_definition_pb2, trigger_service_pb2

from flyte.remote._common import effective_batch_size
from flyte.remote._task import Task
from flyte.remote._trigger import Trigger


def _make_trigger_pb2(name: str, task_name: str = "my_task") -> trigger_definition_pb2.Trigger:
    pb2 = trigger_definition_pb2.Trigger(active=True)
    pb2.id.name.name = name
    pb2.id.name.task_name = task_name
    return pb2


def _make_task_pb2(name: str, version: str = "v1") -> task_definition_pb2.Task:
    return task_definition_pb2.Task(
        task_id=task_definition_pb2.TaskIdentifier(
            org="o",
            project="p",
            domain="d",
            name=name,
            version=version,
        )
    )


@contextmanager
def _mock_trigger_client(client: MagicMock, *, batch_size: int | None = 1000):
    cfg = MagicMock(org="o", project="p", domain="d")
    if batch_size is not None:
        cfg.batch_size = batch_size
    with (
        patch("flyte.remote._trigger.ensure_client"),
        patch("flyte.remote._trigger.get_init_config", return_value=cfg),
        patch("flyte.remote._trigger.get_client", return_value=client),
    ):
        yield


@contextmanager
def _mock_task_client(client: MagicMock, *, batch_size: int | None = 1000):
    cfg = MagicMock(org="o", project="p", domain="d")
    if batch_size is not None:
        cfg.batch_size = batch_size
    with (
        patch("flyte.remote._task.ensure_client"),
        patch("flyte.remote._task.get_init_config", return_value=cfg),
        patch("flyte.remote._task.get_client", return_value=client),
    ):
        yield


class TestEffectiveBatchSize:
    @pytest.mark.parametrize("raw", [None, 0, -5, True, False, "100"])
    def test_falls_back_to_default_on_invalid_values(self, raw):
        cfg = MagicMock(batch_size=raw)
        assert effective_batch_size(cfg) == 1000

    def test_returns_positive_int(self):
        cfg = MagicMock(batch_size=250)
        assert effective_batch_size(cfg) == 250


class TestTriggerListallLimit:
    @pytest.mark.asyncio
    async def test_stops_at_limit_across_multiple_pages(self):
        page1 = trigger_service_pb2.ListTriggersResponse(
            triggers=[_make_trigger_pb2("t1"), _make_trigger_pb2("t2")],
            token="p2",
        )
        page2 = trigger_service_pb2.ListTriggersResponse(
            triggers=[_make_trigger_pb2("t3"), _make_trigger_pb2("t4")],
            token="p3",
        )
        client = MagicMock()
        client.trigger_service.list_triggers = AsyncMock(
            side_effect=[page1, page2, TimeoutError("unnecessary third page")]
        )

        with _mock_trigger_client(client, batch_size=2):
            results = [t async for t in Trigger.listall.aio(limit=3)]

        assert [t.name for t in results] == ["t1", "t2", "t3"]
        assert client.trigger_service.list_triggers.await_count == 2
        req_limits = [
            call.kwargs["request"].request.limit for call in client.trigger_service.list_triggers.await_args_list
        ]
        req_tokens = [
            call.kwargs["request"].request.token for call in client.trigger_service.list_triggers.await_args_list
        ]
        assert req_limits == [2, 1]
        assert req_tokens == ["", "p2"]

    @pytest.mark.asyncio
    async def test_stops_when_token_exhausted_before_limit(self):
        page1 = trigger_service_pb2.ListTriggersResponse(triggers=[_make_trigger_pb2("t1")], token="")
        client = MagicMock()
        client.trigger_service.list_triggers = AsyncMock(side_effect=[page1, TimeoutError("unexpected second page")])

        with _mock_trigger_client(client, batch_size=10):
            results = [t async for t in Trigger.listall.aio(limit=5)]

        assert [t.name for t in results] == ["t1"]
        client.trigger_service.list_triggers.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_stops_at_page_boundary_without_extra_rpc(self):
        page1 = trigger_service_pb2.ListTriggersResponse(
            triggers=[_make_trigger_pb2("t1"), _make_trigger_pb2("t2")],
            token="p2",
        )
        client = MagicMock()
        client.trigger_service.list_triggers = AsyncMock(side_effect=[page1, TimeoutError("unnecessary second page")])

        with _mock_trigger_client(client, batch_size=2):
            results = [t async for t in Trigger.listall.aio(limit=2)]

        assert [t.name for t in results] == ["t1", "t2"]
        client.trigger_service.list_triggers.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_truncates_oversized_page_to_limit(self):
        page1 = trigger_service_pb2.ListTriggersResponse(
            triggers=[_make_trigger_pb2("t1"), _make_trigger_pb2("t2"), _make_trigger_pb2("t3")],
            token="p2",
        )
        client = MagicMock()
        client.trigger_service.list_triggers = AsyncMock(side_effect=[page1, TimeoutError("unnecessary second page")])

        with _mock_trigger_client(client):
            results = [t async for t in Trigger.listall.aio(limit=2)]

        assert [t.name for t in results] == ["t1", "t2"]
        client.trigger_service.list_triggers.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("limit", [0, -1])
    async def test_non_positive_limit_yields_nothing_without_rpc(self, limit: int):
        client = MagicMock()
        client.trigger_service.list_triggers = AsyncMock(side_effect=AssertionError("unexpected RPC call"))

        with _mock_trigger_client(client):
            results = [t async for t in Trigger.listall.aio(limit=limit)]

        assert results == []
        client.trigger_service.list_triggers.assert_not_awaited()

    def test_sync_listall_respects_limit_with_mock_cfg_without_batch_size(self):
        page1 = trigger_service_pb2.ListTriggersResponse(
            triggers=[_make_trigger_pb2("t1"), _make_trigger_pb2("t2")],
            token="p2",
        )
        page2 = trigger_service_pb2.ListTriggersResponse(
            triggers=[_make_trigger_pb2("t3")],
            token="p3",
        )
        client = MagicMock()
        client.trigger_service.list_triggers = AsyncMock(
            side_effect=[page1, page2, TimeoutError("unnecessary third page")]
        )

        with _mock_trigger_client(client, batch_size=None):
            results = list(Trigger.listall(limit=3))

        assert [t.name for t in results] == ["t1", "t2", "t3"]
        assert client.trigger_service.list_triggers.await_count == 2


class TestTaskListallLimit:
    @pytest.mark.asyncio
    async def test_stops_at_limit_when_limit_exceeds_batch_size(self):
        page1 = task_service_pb2.ListTasksResponse(
            tasks=[_make_task_pb2("task1"), _make_task_pb2("task2")],
            token="p2",
        )
        page2 = task_service_pb2.ListTasksResponse(
            tasks=[_make_task_pb2("task3"), _make_task_pb2("task4")],
            token="p3",
        )
        client = MagicMock()
        client.task_service.list_tasks = AsyncMock(side_effect=[page1, page2, TimeoutError("unnecessary third page")])

        with _mock_task_client(client, batch_size=2):
            results = [t async for t in Task.listall.aio(limit=3)]

        assert [t.name for t in results] == ["task1", "task2", "task3"]
        assert client.task_service.list_tasks.await_count == 2
        req_limits = [call.args[0].request.limit for call in client.task_service.list_tasks.await_args_list]
        req_tokens = [call.args[0].request.token for call in client.task_service.list_tasks.await_args_list]
        assert req_limits == [2, 1]
        assert req_tokens == ["", "p2"]

    @pytest.mark.asyncio
    async def test_stops_when_token_exhausted_before_limit(self):
        page1 = task_service_pb2.ListTasksResponse(tasks=[_make_task_pb2("task1")], token="")
        client = MagicMock()
        client.task_service.list_tasks = AsyncMock(side_effect=[page1, TimeoutError("unexpected second page")])

        with _mock_task_client(client, batch_size=10):
            results = [t async for t in Task.listall.aio(limit=5)]

        assert [t.name for t in results] == ["task1"]
        client.task_service.list_tasks.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_stops_at_page_boundary_without_extra_rpc(self):
        page1 = task_service_pb2.ListTasksResponse(
            tasks=[_make_task_pb2("task1"), _make_task_pb2("task2")],
            token="p2",
        )
        client = MagicMock()
        client.task_service.list_tasks = AsyncMock(side_effect=[page1, TimeoutError("unnecessary second page")])

        with _mock_task_client(client, batch_size=2):
            results = [t async for t in Task.listall.aio(limit=2)]

        assert [t.name for t in results] == ["task1", "task2"]
        client.task_service.list_tasks.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_truncates_oversized_page_to_limit(self):
        page1 = task_service_pb2.ListTasksResponse(
            tasks=[_make_task_pb2("task1"), _make_task_pb2("task2"), _make_task_pb2("task3")],
            token="p2",
        )
        client = MagicMock()
        client.task_service.list_tasks = AsyncMock(side_effect=[page1, TimeoutError("unnecessary second page")])

        with _mock_task_client(client, batch_size=10):
            results = [t async for t in Task.listall.aio(limit=2)]

        assert [t.name for t in results] == ["task1", "task2"]
        client.task_service.list_tasks.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("limit", [0, -1])
    async def test_non_positive_limit_yields_nothing_without_rpc(self, limit: int):
        client = MagicMock()
        client.task_service.list_tasks = AsyncMock(side_effect=AssertionError("unexpected RPC call"))

        with _mock_task_client(client):
            results = [t async for t in Task.listall.aio(limit=limit)]

        assert results == []
        client.task_service.list_tasks.assert_not_awaited()

    def test_sync_listall_respects_limit(self):
        page1 = task_service_pb2.ListTasksResponse(
            tasks=[_make_task_pb2("task1"), _make_task_pb2("task2")],
            token="p2",
        )
        page2 = task_service_pb2.ListTasksResponse(
            tasks=[_make_task_pb2("task3"), _make_task_pb2("task4")],
            token="p3",
        )
        client = MagicMock()
        client.task_service.list_tasks = AsyncMock(side_effect=[page1, page2, TimeoutError("unnecessary third page")])

        with _mock_task_client(client, batch_size=2):
            results = list(Task.listall(limit=3))

        assert [t.name for t in results] == ["task1", "task2", "task3"]

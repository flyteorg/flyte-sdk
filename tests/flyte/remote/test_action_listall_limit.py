"""Tests for the optional result limit on Action.listall and `flyte get action --limit`."""

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner
from flyteidl2.common import identifier_pb2, list_pb2, phase_pb2
from flyteidl2.workflow import run_definition_pb2

from flyte.cli.main import main
from flyte.models import ActionPhase
from flyte.remote._action import Action

_main_module = sys.modules["flyte.cli.main"]


def _make_action_pb2(name: str) -> run_definition_pb2.Action:
    return run_definition_pb2.Action(
        id=identifier_pb2.ActionIdentifier(
            run=identifier_pb2.RunIdentifier(
                org="test-org", project="test-project", domain="development", name="run-1"
            ),
            name=name,
        )
    )


class _FakeRunService:
    """Fake ListActions service that serves pre-canned pages and records every request."""

    def __init__(self, pages):
        self._pages = list(pages)
        self.requests = []
        self.list_actions = AsyncMock(side_effect=self._handle)

    async def _handle(self, req):
        self.requests.append(req)
        if not self._pages:
            raise AssertionError(f"Unexpected list_actions call: {len(self.requests)} requests made")
        names, token = self._pages.pop(0)
        resp = MagicMock()
        resp.actions = [_make_action_pb2(n) for n in names]
        resp.token = token
        return resp


def _list_actions(service: _FakeRunService, **kwargs):
    cfg = MagicMock()
    cfg.org = "test-org"
    cfg.project = "test-project"
    cfg.domain = "development"
    client = MagicMock()
    client.run_service = service
    with (
        patch("flyte.remote._action.ensure_client"),
        patch("flyte.remote._action.get_client", return_value=client),
        patch("flyte.remote._action.get_init_config", return_value=cfg),
    ):
        return [a.name for a in Action.listall(for_run_name="run-1", **kwargs)]


class TestActionListallLimit:
    def test_omitted_limit_preserves_full_listing(self):
        service = _FakeRunService([(["a0", "a1"], "page-2"), (["a2"], "")])

        assert _list_actions(service) == ["a0", "a1", "a2"]
        assert [r.request.limit for r in service.requests] == [100, 100]
        assert [r.request.token for r in service.requests] == ["", "page-2"]

    def test_limit_of_10_makes_one_request_of_10(self):
        names = [f"a{i}" for i in range(10)]
        service = _FakeRunService([(names, "more-pages-exist")])

        assert _list_actions(service, limit=10) == names
        service.list_actions.assert_awaited_once()
        assert service.requests[0].request.limit == 10
        assert service.requests[0].request.token == ""

    def test_limit_of_100_makes_one_request_of_100(self):
        names = [f"a{i}" for i in range(100)]
        service = _FakeRunService([(names, "more-pages-exist")])

        assert _list_actions(service, limit=100) == names
        service.list_actions.assert_awaited_once()
        assert service.requests[0].request.limit == 100

    def test_limit_of_101_requests_100_then_1(self):
        first_page = [f"a{i}" for i in range(100)]
        service = _FakeRunService([(first_page, "page-2"), (["a100"], "page-3")])

        assert _list_actions(service, limit=101) == [*first_page, "a100"]
        assert [r.request.limit for r in service.requests] == [100, 1]
        assert [r.request.token for r in service.requests] == ["", "page-2"]
        assert service.list_actions.await_count == 2

    def test_empty_results(self):
        service = _FakeRunService([([], "")])

        assert _list_actions(service, limit=10) == []
        service.list_actions.assert_awaited_once()
        assert service.requests[0].request.limit == 10

    def test_empty_results_without_limit(self):
        service = _FakeRunService([([], "")])

        assert _list_actions(service) == []
        service.list_actions.assert_awaited_once()

    def test_short_page_requests_only_the_remaining_rows(self):
        names = [f"a{i}" for i in range(10)]
        service = _FakeRunService(
            [
                (names[:3], "page-2"),
                (names[3:5], "page-3"),
                (names[5:], ""),
            ]
        )

        assert _list_actions(service, limit=10) == names
        assert [r.request.limit for r in service.requests] == [10, 7, 5]
        assert [r.request.token for r in service.requests] == ["", "page-2", "page-3"]

    def test_limit_stops_mid_page_when_server_returns_extra_rows(self):
        service = _FakeRunService([(["a0", "a1", "a2", "a3"], "more")])

        assert _list_actions(service, limit=2) == ["a0", "a1"]
        service.list_actions.assert_awaited_once()

    def test_limit_combines_with_phase_filter_and_sort_order(self):
        service = _FakeRunService([(["a1", "a2"], "more")])

        assert _list_actions(service, limit=2, in_phase=("failed",)) == ["a1", "a2"]
        req = service.requests[0].request
        assert req.limit == 2
        assert req.sort_by.key == "created_at"
        assert req.sort_by.direction == list_pb2.Sort.ASCENDING
        phase_filters = [f for f in req.filters if f.field == "phase"]
        assert len(phase_filters) == 1
        assert list(phase_filters[0].values) == [str(phase_pb2.ActionPhase.Value("ACTION_PHASE_FAILED"))]

    def test_limit_combines_with_parent_name_filter(self):
        service = _FakeRunService([(["a1"], "")])

        assert _list_actions(service, limit=1, parent_name="a0") == ["a1"]
        filters = service.requests[0].request.filters
        parent = next(f for f in filters if f.field == "parent_name")
        assert list(parent.values) == ["a0"]

    @pytest.mark.parametrize("bad_limit", [0, -1, -100, 1.5, "10", True])
    def test_invalid_limits_raise_before_any_request(self, bad_limit):
        service = _FakeRunService([([], "")])

        with pytest.raises(ValueError, match="limit must be a positive integer or None"):
            _list_actions(service, limit=bad_limit)
        service.list_actions.assert_not_awaited()


@patch("flyte.cli._get.common.format", return_value="")
@patch("flyte.cli._get.remote.Action.listall", return_value=iter([]))
@patch.object(_main_module, "CLIConfig", return_value=MagicMock())
def test_get_action_passes_limit_to_sdk(mock_cli_config, mock_listall, mock_format):
    result = CliRunner().invoke(main, ["get", "action", "my_run", "--limit", "10"])

    assert result.exit_code == 0, result.output
    mock_listall.assert_called_once_with(for_run_name="my_run", in_phase=None, limit=10)


@patch("flyte.cli._get.common.format", return_value="")
@patch("flyte.cli._get.remote.Action.listall", return_value=iter([]))
@patch.object(_main_module, "CLIConfig", return_value=MagicMock())
def test_get_action_without_limit_passes_none(mock_cli_config, mock_listall, mock_format):
    result = CliRunner().invoke(main, ["get", "action", "my_run"])

    assert result.exit_code == 0, result.output
    mock_listall.assert_called_once_with(for_run_name="my_run", in_phase=None, limit=None)


@patch("flyte.cli._get.common.format", return_value="")
@patch("flyte.cli._get.remote.Action.listall", return_value=iter([]))
@patch.object(_main_module, "CLIConfig", return_value=MagicMock())
def test_get_action_with_phase_still_passes_limit(mock_cli_config, mock_listall, mock_format):
    result = CliRunner().invoke(main, ["get", "action", "my_run", "--in-phase", "failed", "--limit", "5"])

    assert result.exit_code == 0, result.output
    mock_listall.assert_called_once_with(for_run_name="my_run", in_phase=(ActionPhase.FAILED,), limit=5)


def test_get_action_help_documents_limit():
    result = CliRunner().invoke(main, ["get", "action", "--help"])

    assert result.exit_code == 0, result.output
    output = " ".join(result.output.replace("│", " ").split())
    assert "--limit" in output
    assert "Limit the number of actions to fetch when listing." in output


def test_get_action_rejects_invalid_limit():
    result = CliRunner().invoke(main, ["get", "action", "my_run", "--limit", "0"])

    assert result.exit_code == 2
    assert "Invalid value for '--limit'" in result.output

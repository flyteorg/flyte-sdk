import pytest

import flyte
import flyte.report
from flyte._context import internal_ctx
from flyte.ai import llm_gateway_headers
from flyte.models import ActionID, RawDataPath, TaskContext

env = flyte.TaskEnvironment(name="llm_gateway_headers")


@env.task
async def headers_in_task() -> dict[str, str]:
    return llm_gateway_headers()


def _context(action: ActionID):
    return internal_ctx().replace_task_context(
        TaskContext(
            action=action,
            version="v1",
            raw_data_path=RawDataPath(path=""),
            output_path="",
            run_base_dir="",
            report=flyte.report.Report(name=action.name),
        )
    )


@pytest.mark.parametrize(
    "action, expected",
    [
        pytest.param(
            ActionID(name="a1", run_name="r1", project="p1", domain="development", org="o1"),
            {
                "X-Union-Project": "p1",
                "X-Union-Domain": "development",
                "X-Union-Run": "r1",
                "X-Union-Action": "a1",
            },
            id="full",
        ),
        pytest.param(
            ActionID(name="a1", run_name="r1"),
            {"X-Union-Run": "r1", "X-Union-Action": "a1"},
            id="no-project-or-domain",
        ),
        pytest.param(
            ActionID(name="a1", run_name="r1\nr2", project="proyecto-ñ", domain="development"),
            {"X-Union-Domain": "development", "X-Union-Action": "a1"},
            id="not-printable-ascii",
        ),
    ],
)
def test_headers_name_the_current_action(action, expected):
    with _context(action):
        assert llm_gateway_headers() == expected


def test_no_headers_outside_a_task():
    assert llm_gateway_headers() == {}


def test_headers_in_a_local_run():
    flyte.init()
    run = flyte.with_runcontext(mode="local", name="r1").run(headers_in_task)
    headers = run.outputs()[0]
    assert headers["X-Union-Run"] == "r1"
    assert headers["X-Union-Action"]
    assert "X-Union-Project" not in headers

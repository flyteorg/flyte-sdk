import io

import pytest
from flyteidl2.common import phase_pb2
from flyteidl2.workflow import run_definition_pb2
from rich.console import Console

from flyte.remote._action import Action, ActionDetails


@pytest.mark.parametrize(
    "message",
    [
        "KeyError: \"None of [Index(['b'], dtype='object')] are in the [columns]\"",
        "FileNotFoundError: input [/data/in.csv] is missing",
    ],
)
def test_report_done_rich_prints_error_message_verbatim(message):
    pb = run_definition_pb2.ActionDetails()
    pb.id.run.name = "r1"
    pb.id.name = "a0"
    pb.status.phase = phase_pb2.ACTION_PHASE_FAILED
    pb.error_info.message = message
    action = Action(pb2=run_definition_pb2.Action(id=pb.id))
    buf = io.StringIO()

    action._report_done_rich(ActionDetails(pb2=pb), Console(file=buf, width=300))

    assert message in buf.getvalue()

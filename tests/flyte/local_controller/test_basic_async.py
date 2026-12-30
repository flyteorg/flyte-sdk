import asyncio
from typing import Any, List, NamedTuple

import pytest

import flyte

env = flyte.TaskEnvironment(name="hello_world")


@env.task
async def say_hello(data: str, lt: List[int]) -> str:
    return f"Hello {data} {lt}"


@env.task
async def square(i: int = 3) -> int:
    return i * i


@env.task
async def say_hello_nested(data: str = "default string") -> str:
    coros = []
    for i in range(3):
        coros.append(square(i=i))

    vals = await asyncio.gather(*coros)
    return await say_hello(data=data, lt=vals)


def test_run_local_controller():
    flyte.init_from_config(None)

    result = flyte.with_runcontext(mode="local").run(say_hello_nested, data="hello world")
    assert result.outputs()[0] == "Hello hello world [0, 1, 4]"


def test_run_pure_function():
    result = asyncio.run(say_hello_nested(data="hello world"))
    assert result == "Hello hello world [0, 1, 4]"


@env.task
async def pair_as_tuple() -> tuple:
    return (1, 2)


@env.task
async def singleton_as_tuple() -> tuple:
    return (1,)


@env.task
async def pair_as_any() -> Any:
    return ("a", "b")


class Wrapped(NamedTuple):
    value: int


@env.task
async def single_field_named_tuple() -> Wrapped:
    return Wrapped(value=7)


@env.task
async def nested_tuple_caller() -> tuple:
    return await pair_as_tuple()


@pytest.mark.parametrize(
    "task, expected",
    [
        (pair_as_tuple, (1, 2)),
        (singleton_as_tuple, (1,)),
        (pair_as_any, ("a", "b")),
        (nested_tuple_caller, (1, 2)),
    ],
)
def test_run_local_single_tuple_output_kept_whole(task, expected):
    flyte.init_from_config(None)

    result = flyte.with_runcontext(mode="local").run(task)
    assert tuple(result.outputs()) == (expected,)
    assert result.outputs().o0 == expected


def test_run_local_single_field_named_tuple_output():
    flyte.init_from_config(None)

    result = flyte.with_runcontext(mode="local").run(single_field_named_tuple)
    assert tuple(result.outputs()) == (7,)

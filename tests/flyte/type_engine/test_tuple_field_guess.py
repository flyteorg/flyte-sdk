"""Fixed-length tuple fields of dataclasses and Pydantic models, rebuilt by ``guess_python_type``.

A ``tuple[int, str]`` field is described in the JSON schema by ``prefixItems`` with no ``items``.
Rebuilding it used to default the missing ``items`` to ``str``, so the field came back as
``List[str]``: a dataclass decoded ``(1, 2.5)`` as ``['1', '2.5']`` and a Pydantic model failed
validation.
"""

import dataclasses
import typing

import pytest
from pydantic import BaseModel

from flyte.types import TypeEngine


@dataclasses.dataclass
class DC:
    pair: tuple[int, float]
    opt: typing.Optional[tuple[int, str]] = None
    pairs: typing.List[tuple[int, bool]] = dataclasses.field(default_factory=list)


class PM(BaseModel):
    pair: tuple[int, float]
    opt: typing.Optional[tuple[int, str]] = None
    pairs: list[tuple[int, bool]] = []


def test_guess_python_type_rebuilds_tuple_fields_as_tuples():
    guessed = TypeEngine.guess_python_type(TypeEngine.to_literal_type(DC))
    fields = {f.name: f.type for f in dataclasses.fields(guessed)}

    assert fields["pair"] == typing.Tuple[int, float]
    assert fields["opt"] == typing.Optional[typing.Tuple[int, str]]
    assert fields["pairs"] == typing.List[typing.Tuple[int, bool]]


@pytest.mark.asyncio
async def test_dataclass_tuple_fields_roundtrip_through_guessed_type():
    original = DC(pair=(1, 2.5), opt=(4, "b"), pairs=[(5, True)])
    lt = TypeEngine.to_literal_type(DC)
    lv = await TypeEngine.to_literal(original, DC, lt)

    decoded = await TypeEngine.to_python_value(lv, TypeEngine.guess_python_type(lt))

    assert decoded.pair == (1, 2.5)
    assert decoded.opt == (4, "b")
    assert decoded.pairs == [(5, True)]


@pytest.mark.asyncio
async def test_pydantic_tuple_fields_roundtrip_through_guessed_type():
    original = PM(pair=(1, 2.5), opt=(3, "a"), pairs=[(4, True)])
    lt = TypeEngine.to_literal_type(PM)
    lv = await TypeEngine.to_literal(original, PM, lt)

    decoded = await TypeEngine.to_python_value(lv, TypeEngine.guess_python_type(lt))

    assert decoded.model_dump() == original.model_dump()

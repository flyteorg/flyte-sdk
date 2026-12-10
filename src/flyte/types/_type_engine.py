from __future__ import annotations

import asyncio
import collections
import collections.abc
import copy
import dataclasses
import datetime
import enum
import inspect
import json
import os
import sys
import textwrap
import threading
import types
import typing
from abc import ABC, abstractmethod
from collections import OrderedDict
from functools import lru_cache
from types import GenericAlias, NoneType
from typing import Any, Dict, Optional, Type, cast

import msgpack
from flyteidl2.core import interface_pb2, literals_pb2, types_pb2
from flyteidl2.core.literals_pb2 import Binary, Literal, LiteralCollection, LiteralMap, Primitive, Scalar, Union, Void
from flyteidl2.core.types_pb2 import LiteralType, SimpleType, TypeAnnotation, TypeStructure, UnionType
from fsspec.asyn import _run_coros_in_chunks  # pylint: disable=W0212
from google.protobuf import json_format as _json_format
from google.protobuf.json_format import MessageToDict as _MessageToDict
from google.protobuf.json_format import ParseDict as _ParseDict
from google.protobuf.message import Message
from google.protobuf.struct_pb2 import ListValue as _ListValue
from google.protobuf.struct_pb2 import Struct as _Struct
from mashumaro.codecs.json import JSONDecoder, JSONEncoder
from mashumaro.codecs.msgpack import MessagePackDecoder, MessagePackEncoder
from mashumaro.mixins.json import DataClassJSONMixin
from pydantic import BaseModel, RootModel
from pydantic.json_schema import GenerateJsonSchema
from typing_extensions import Annotated, get_args, get_origin

import flyte.artifacts._wrapper
import flyte.storage as storage
from flyte._logging import logger
from flyte._utils.helpers import load_proto_from_file
from flyte.errors import RestrictedTypeError
from flyte.models import NativeInterface

from .._interface import LITERAL_ENUM
from ._utils import literal_types_match

T = typing.TypeVar("T")

MESSAGEPACK = "msgpack"
CACHE_KEY_METADATA = "cache-key-metadata"
SERIALIZATION_FORMAT = "serialization-format"

DEFINITIONS = "definitions"
TITLE = "title"

_TYPE_ENGINE_COROS_BATCH_SIZE = int(os.environ.get("_F_TE_MAX_COROS", "10"))


# In Mashumaro, the default encoder uses strict_map_key=False, while the default decoder uses strict_map_key=True.
# This is relevant for cases like Dict[int, str]. If strict_map_key=False is not used,
# the decoder will raise an error when trying to decode keys that are not strictly typed.
def _default_msgpack_decoder(data: bytes) -> Any:
    return msgpack.unpackb(data, strict_map_key=False)


async def _invoke_lazy_uploaders(obj: typing.Any) -> None:
    """
    Recursively find and invoke lazy uploaders on Flyte IO types (DataFrame, File, Dir)
    nested within a Pydantic model or dataclass. This must be done BEFORE serialization
    to ensure uploads happen in the correct async context (syncify loop) where gRPC works.

    The lazy uploaders set the URI/path on the objects, so subsequent serialization
    can just return the existing values without invoking async operations.

    Args:
        obj: The object to process (can be a Pydantic model, dataclass, or collection)
    """
    if obj is None:
        logger.debug("Object is None, skipping lazy uploaders.")
        return

    from flyte._context import internal_ctx
    from flyte._run import _get_main_run_mode
    from flyte.io import DataFrame, Dir, File

    ctx = internal_ctx()
    is_remote_ctx = ctx.has_raw_data
    is_local_ctx_local_run_mode = not ctx.has_raw_data and _get_main_run_mode() == "local"

    if is_remote_ctx:
        # skip invoking the lazy uploader when in a remote context
        logger.debug("Remote context detected, skipping lazy uploaders.")
        return

    if is_local_ctx_local_run_mode:
        # skip invoking the lazy uploader when in a local context running in local run mode
        logger.debug("Local context running in local run mode detected, skipping lazy uploaders.")
        return

    # Handle Flyte IO types with lazy uploaders
    if isinstance(obj, DataFrame) and obj.lazy_uploader:
        uploaded = await obj.lazy_uploader()
        # Copy the uploaded URI and metadata back to the original object
        obj.uri = uploaded.uri
        obj.format = uploaded.format
        obj._lazy_uploader = None  # Clear to avoid re-uploading
        return

    if isinstance(obj, (File, Dir)) and obj.lazy_uploader:
        hash_val, uri = await obj.lazy_uploader()
        obj.path = uri
        if hash_val:
            obj.hash = hash_val
        obj._lazy_uploader = None  # Clear to avoid re-uploading
        return

    # Recursively process Pydantic models
    if isinstance(obj, BaseModel):
        for field_name in obj.__class__.model_fields:
            field_value = getattr(obj, field_name, None)
            await _invoke_lazy_uploaders(field_value)
        return

    # Recursively process dataclasses
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            field_value = getattr(obj, field.name, None)
            await _invoke_lazy_uploaders(field_value)
        return

    # Handle collections
    if isinstance(obj, dict):
        for value in obj.values():
            await _invoke_lazy_uploaders(value)
        return

    if isinstance(obj, (list, tuple)):
        for item in obj:
            await _invoke_lazy_uploaders(item)
        return


def modify_literal_uris(lit: Literal):
    """
    Modifies the literal object recursively to replace the URIs with the native paths in case they are of
    type "flyte://"
    """
    from flyte.storage._remote_fs import RemoteFSPathResolver

    if lit.HasField("collection"):
        for literal in lit.collection.literals:
            modify_literal_uris(literal)
    elif lit.HasField("map"):
        for k, v in lit.map.literals.items():
            modify_literal_uris(v)
    elif lit.HasField("scalar"):
        if (
            lit.scalar.HasField("blob")
            and lit.scalar.blob.uri
            and lit.scalar.blob.uri.startswith(RemoteFSPathResolver.protocol)
        ):
            lit.scalar.blob.uri = cast(str, RemoteFSPathResolver.resolve_remote_path(lit.scalar.blob.uri))
        elif lit.scalar.HasField("union"):
            modify_literal_uris(lit.scalar.union.value)
        elif (
            lit.scalar.HasField("structured_dataset")
            and lit.scalar.structured_dataset.uri
            and lit.scalar.structured_dataset.uri.startswith(RemoteFSPathResolver.protocol)
        ):
            lit.scalar.structured_dataset.uri = cast(
                str, RemoteFSPathResolver.resolve_remote_path(lit.scalar.structured_dataset.uri)
            )


class TypeTransformerFailedError(TypeError, AssertionError, ValueError): ...


class TypeTransformer(typing.Generic[T]):
    """
    Base transformer type that should be implemented for every Python native type that Flyte can handle.
    """

    def __init__(self, name: str, t: Type[T], enable_type_assertions: bool = True):
        self._t = t
        self._name = name
        self._type_assertions_enabled = enable_type_assertions
        self._msgpack_encoder: Dict[Type, MessagePackEncoder] = {}
        self._msgpack_decoder: Dict[Type, MessagePackDecoder] = {}

    @property
    def name(self):
        return self._name

    @property
    def python_type(self) -> Type[T]:
        """
        This returns the python type
        """
        return self._t

    @property
    def type_assertions_enabled(self) -> bool:
        """
        Indicates if the transformer wants type assertions to be enabled at the core type engine layer
        """
        return self._type_assertions_enabled

    def isinstance_generic(self, obj, generic_alias):
        origin = get_origin(generic_alias)  # list from list[int])

        if not isinstance(obj, origin):
            raise TypeTransformerFailedError(f"Value '{obj}' is not of container type {origin}")

    def assert_type(self, t: Type[T], v: T):
        import types

        if isinstance(t, types.GenericAlias):
            return self.isinstance_generic(v, t)

        if not hasattr(t, "__origin__") and not isinstance(v, t):
            raise TypeTransformerFailedError(f"Expected value of type {t} but got '{v}' of type {type(v)}")

    @abstractmethod
    def get_literal_type(self, t: Type[T]) -> LiteralType:
        """
        Converts the python type to a Flyte LiteralType
        """
        raise NotImplementedError("Conversion to LiteralType should be implemented")

    def guess_python_type(self, literal_type: LiteralType) -> Type[T]:
        """
        Converts the Flyte LiteralType to a python object type.
        """
        raise ValueError("By default, transformers do not translate from Flyte types back to Python types")

    @abstractmethod
    async def to_literal(self, python_val: T, python_type: Type[T], expected: LiteralType) -> Literal:
        """
        Converts a given python_val to a Flyte Literal, assuming the given python_val matches the declared python_type.
        Implementers should refrain from using type(python_val) instead rely on the passed in python_type. If these
        do not match (or are not allowed) the Transformer implementer should raise an AssertionError, clearly stating
        what was the mismatch

        Args:
            python_val: The actual value to be transformed
            python_type: The assumed type of the value (this matches the declared type on the function)
            expected: Expected Literal Type
        """
        raise NotImplementedError(f"Conversion to Literal for python type {python_type} not implemented")

    @abstractmethod
    async def to_python_value(self, lv: Literal, expected_python_type: Type[T]) -> Optional[T]:
        """
        Converts the given Literal to a Python Type. If the conversion cannot be done an AssertionError should be raised

        Args:
            lv: The received literal Value
            expected_python_type: Expected native python type that should be returned
        """
        raise NotImplementedError(
            f"Conversion to python value expected type {expected_python_type} from literal not implemented"
        )

    def schema_match(self, schema: dict) -> bool:
        """Check if a JSON schema fragment matches this transformer's python_type.

        For BaseModel subclasses, automatically compares the schema's title, type, and
        required fields against the type's own JSON schema. For other types, returns
        False by default — override if needed.
        """
        if not isinstance(schema, dict):
            return False
        try:
            if hasattr(self.python_type, "model_json_schema") and self.python_type is not BaseModel:
                this_schema = cast(Type[BaseModel], self.python_type).model_json_schema()
                return (
                    schema.get("title") == this_schema.get("title")
                    and schema.get("type") == this_schema.get("type")
                    and set(schema.get("required", [])) == set(this_schema.get("required", []))
                )
        except Exception:
            pass
        return False

    def from_binary_idl(self, binary_idl_object: Binary, expected_python_type: Type[T]) -> Optional[T]:
        """
        This function primarily handles deserialization for untyped dicts, dataclasses, Pydantic BaseModels, and
         attribute access.

        For untyped dict, dataclass, and pydantic basemodel:
        Life Cycle (Untyped Dict as example):
            python val -> msgpack bytes -> binary literal scalar -> msgpack bytes -> python val
                          (to_literal)                             (from_binary_idl)

        For attribute access:
        Life Cycle:
            python val -> msgpack bytes -> binary literal scalar -> resolved golang value -> binary literal scalar
             -> msgpack bytes -> python val
                          (to_literal)      (propeller attribute access)     (from_binary_idl)
        """
        if binary_idl_object.tag == MESSAGEPACK:
            try:
                decoder = self._msgpack_decoder[expected_python_type]
            except KeyError:
                decoder = MessagePackDecoder(expected_python_type, pre_decoder_func=_default_msgpack_decoder)
                self._msgpack_decoder[expected_python_type] = decoder
            python_val = decoder.decode(binary_idl_object.value)

            return python_val
        else:
            raise TypeTransformerFailedError(f"Unsupported binary format `{binary_idl_object.tag}`")

    def to_html(self, python_val: T, expected_python_type: Type[T]) -> str:
        """
        Converts any python val (dataframe, int, float) to a html string, and it will be wrapped in the HTML div
        """
        return str(python_val)

    def __repr__(self):
        return f"{self._name} Transforms ({self._t}) to Flyte native"

    def __str__(self):
        return str(self.__repr__())


class SimpleTransformer(TypeTransformer[T]):
    """
    A Simple implementation of a type transformer that uses simple lambdas to transform and reduces boilerplate
    """

    def __init__(
        self,
        name: str,
        t: Type[T],
        lt: types_pb2.LiteralType,
        to_literal_transformer: typing.Callable[[T], Literal],
        from_literal_transformer: typing.Callable[[Literal], Optional[T]],
    ):
        super().__init__(name, t)
        self._type = t
        self._lt = lt
        self._to_literal_transformer = to_literal_transformer
        self._from_literal_transformer = from_literal_transformer

    @property
    def base_type(self) -> Type:
        return self._type

    def get_literal_type(self, t: Optional[Type[T]] = None) -> types_pb2.LiteralType:
        return self._lt

    async def to_literal(self, python_val: T, python_type: Type[T], expected: Optional[LiteralType] = None) -> Literal:
        if not isinstance(python_val, self._type):
            raise TypeTransformerFailedError(
                f"Expected value of type {self._type} but got '{python_val}' of type {type(python_val)}"
            )
        return self._to_literal_transformer(python_val)

    def from_binary_idl(self, binary_idl_object: Binary, expected_python_type: Type[T]) -> Optional[T]:
        if binary_idl_object.tag == MESSAGEPACK:
            if expected_python_type in [datetime.date, datetime.datetime, datetime.timedelta]:
                """
                MessagePack doesn't support datetime, date, and timedelta.
                However, mashumaro's MessagePackEncoder and MessagePackDecoder can convert them to str and vice versa.
                That's why we need to use mashumaro's MessagePackDecoder here.
                """
                try:
                    decoder = self._msgpack_decoder[expected_python_type]
                except KeyError:
                    decoder = MessagePackDecoder(expected_python_type, pre_decoder_func=_default_msgpack_decoder)
                    self._msgpack_decoder[expected_python_type] = decoder
                python_val = decoder.decode(binary_idl_object.value)
            else:
                python_val = msgpack.loads(binary_idl_object.value)
                r"""
                In the case below, when using Union Transformer + Simple Transformer, then `a`
                can be converted to int, bool, str and float if we use MessagePackDecoder[expected_python_type].

                Life Cycle:
                1 -> msgpack bytes -> (1, true, "1", 1.0)

                Example Code:
                @dataclass
                class DC:
                    a: Union[int, bool, str, float]
                    b: Union[int, bool, str, float]

                @task(container_image=custom_image)
                def add(a: Union[int, bool, str, float],
                    b: Union[int, bool, str, float]) -> Union[int, bool, str, float]:
                    return a + b

                @workflow
                def wf(dc: DC) -> Union[int, bool, str, float]:
                    return add(dc.a, dc.b)

                wf(DC(1, 1))
                """
                assert isinstance(python_val, expected_python_type)

            return python_val
        else:
            raise TypeTransformerFailedError(f"Unsupported binary format `{binary_idl_object.tag}`")

    async def to_python_value(self, lv: Literal, expected_python_type: Type[T]) -> T:
        expected_python_type = get_underlying_type(expected_python_type)

        if expected_python_type is not self._type:
            if expected_python_type is None and issubclass(self._type, NoneType):
                # If the expected type is NoneType, we can return None
                return None  # type: ignore[return-value]
            raise TypeTransformerFailedError(
                f"Cannot convert to type {expected_python_type}, only {self._type} is supported"
            )

        if lv.HasField("scalar") and lv.scalar.HasField("binary"):
            return self.from_binary_idl(lv.scalar.binary, expected_python_type)  # type: ignore

        try:
            res = self._from_literal_transformer(lv)
            if type(res) is not self._type:
                raise TypeTransformerFailedError(f"Cannot convert literal {lv} to {self._type}")
            return cast(T, res)
        except AttributeError:
            # Assume that this is because a property on `lv` was None
            raise TypeTransformerFailedError(f"Cannot convert literal {lv} to {self._type}")

    def guess_python_type(self, literal_type: types_pb2.LiteralType) -> Type[T]:
        if literal_type.HasField("simple") and literal_type.simple == self._lt.simple:
            return self.python_type
        raise ValueError(f"Transformer {self} cannot reverse {literal_type}")


class RestrictedTypeTransformer(TypeTransformer[T], ABC):
    """
    Types registered with the RestrictedTypeTransformer are not allowed to be converted to and from literals.
     In other words,
    Restricted types are not allowed to be used as inputs or outputs of tasks and workflows.
    """

    def __init__(self, name: str, t: Type[T]):
        super().__init__(name, t)

    def get_literal_type(self, t: Optional[Type[T]] = None) -> LiteralType:
        raise RestrictedTypeError(f"Transformer for type {self.python_type} is restricted currently")

    async def to_literal(self, python_val: T, python_type: Type[T], expected: LiteralType) -> Literal:
        raise RestrictedTypeError(f"Transformer for type {self.python_type} is restricted currently")

    async def to_python_value(self, lv: Literal, expected_python_type: Type[T]) -> T:
        raise RestrictedTypeError(f"Transformer for type {self.python_type} is restricted currently")


def _unwrap_optional(tp: type) -> type:
    """Unwrap Optional[X] to X. Returns tp unchanged if not Optional."""
    origin = get_origin(tp)
    args = get_args(tp)
    if origin is typing.Union:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return tp


def _convert_enum_field(value: typing.Any, field_type: type, *, to_names: bool) -> typing.Any:
    """Convert a value based on field type, handling enums, nested BaseModels, lists, and dicts.

    When to_names=True (serialization): converts enum value strings to name strings.
    When to_names=False (deserialization): converts enum name strings to enum instances.
    """
    resolved = _unwrap_optional(field_type)

    if value is None:
        return None

    # Direct enum field
    if isinstance(resolved, type) and issubclass(resolved, enum.Enum):
        if to_names:
            # Serialization: value string → name string (e.g., "red" → "RED")
            if isinstance(value, (str, int, float)):
                try:
                    return resolved(value).name
                except (ValueError, KeyError):
                    return value
        else:
            # Deserialization: name string → enum instance, with value fallback
            if isinstance(value, str):
                try:
                    return resolved[value]  # Try name lookup first
                except KeyError:
                    try:
                        return resolved(value)  # Fall back to value lookup
                    except (ValueError, KeyError):
                        return value
        return value

    # Nested BaseModel
    if isinstance(resolved, type) and issubclass(resolved, BaseModel):
        if isinstance(value, dict):
            return _walk_enum_fields(value, resolved, to_names=to_names)
        return value

    origin = get_origin(resolved)
    args = get_args(resolved)

    # list[X]
    if origin is list and args and isinstance(value, list):
        return [_convert_enum_field(item, args[0], to_names=to_names) for item in value]

    # dict[K, V]
    if origin is dict and len(args) == 2 and isinstance(value, dict):
        key_type, val_type = args
        return {
            _convert_enum_field(k, key_type, to_names=to_names): _convert_enum_field(v, val_type, to_names=to_names)
            for k, v in value.items()
        }

    return value


def _walk_enum_fields(data: dict, model_type: Type[BaseModel], *, to_names: bool) -> dict:
    """Walk a dict and convert enum fields guided by the model's type hints.

    When to_names=True: converts enum value strings to name strings (for serialization).
    When to_names=False: converts enum name strings to enum instances (for deserialization).
    """
    try:
        hints = typing.get_type_hints(model_type)
    except Exception:
        return data

    result = {}
    for key, value in data.items():
        field_type = hints.get(key)
        if field_type is None:
            result[key] = value
            continue
        result[key] = _convert_enum_field(value, field_type, to_names=to_names)
    return result


def _strip_computed_fields(tp: typing.Any, data: typing.Any) -> typing.Any:
    """Drop `@computed_field` values from serialized data before it is validated as `tp`.

    `model_dump_json()` includes computed fields, so they are kept in stored outputs and shown in the UI. Pydantic
    treats them as extra inputs when it reads the model back, which fails for models with `extra="forbid"`, and
    computes them again anyway. Stripping them on read also handles outputs that are already stored.

    Ported from flytekit's helper of the same name so both SDKs read the same payloads the same way. A key that is
    a real field or field alias is never dropped, and values are never changed.
    """
    origin = get_origin(tp)
    if origin is typing.Annotated:
        return _strip_computed_fields(get_args(tp)[0], data)
    if origin is typing.Union or origin is types.UnionType:
        candidates = [arg for arg in get_args(tp) if arg is not type(None)]
        # With several candidate types it isn't known which one the data is for, so leave it as it is.
        return _strip_computed_fields(candidates[0], data) if len(candidates) == 1 else data

    if isinstance(tp, type) and issubclass(tp, BaseModel):
        if issubclass(tp, RootModel):
            return _strip_computed_fields(tp.model_fields["root"].annotation, data)
        if not isinstance(data, dict):
            return data
        field_types = {}
        for name, info in tp.model_fields.items():
            for key in (name, info.alias, info.validation_alias):
                if isinstance(key, str):
                    field_types[key] = info.annotation
        computed_keys: set[str] = set()
        for name, computed_info in tp.model_computed_fields.items():
            computed_keys.update(key for key in (name, computed_info.alias) if isinstance(key, str))
        return {
            key: _strip_computed_fields(field_types[key], value) if key in field_types else value
            for key, value in data.items()
            if key in field_types or key not in computed_keys
        }

    args = get_args(tp)
    if not args:
        return data
    # Lists come from JSON or msgpack; tuples from model_dump() in python mode (see PydanticWrappingTransformer).
    if isinstance(data, (list, tuple)):
        if origin is tuple:
            if len(args) == 2 and args[1] is Ellipsis:
                return [_strip_computed_fields(args[0], item) for item in data]
            # Leave a wrong-length value untouched: zip would truncate it and hide the length error from validation.
            if len(args) != len(data):
                return data
            return [_strip_computed_fields(arg, item) for arg, item in zip(args, data)]
        if isinstance(origin, type) and issubclass(origin, collections.abc.Iterable):
            return [_strip_computed_fields(args[0], item) for item in data]
    if isinstance(data, dict) and isinstance(origin, type) and issubclass(origin, collections.abc.Mapping):
        if len(args) == 2:
            return {key: _strip_computed_fields(args[1], value) for key, value in data.items()}
    return data


class CustomPydanticJsonSchemaGenerator(GenerateJsonSchema):
    """Custom JSON schema generator that uses enum member names instead of values.

    This ensures consistency with EnumTransformer.get_literal_type(), which uses
    enum names (e.name) for standalone enum types.
    """

    def enum_schema(self, schema):
        result = super().enum_schema(schema)
        enum_cls = schema.get("cls")
        if enum_cls and issubclass(enum_cls, enum.Enum) and "enum" in result:
            result["enum"] = [e.name for e in enum_cls]
        return result


class PydanticTransformer(TypeTransformer[BaseModel]):
    def __init__(self):
        super().__init__("Pydantic Transformer", BaseModel, enable_type_assertions=False)

    def get_literal_type(self, t: Type[BaseModel]) -> LiteralType:
        schema = t.model_json_schema(schema_generator=CustomPydanticJsonSchemaGenerator)

        meta_struct = _Struct()
        meta_struct.update(
            {
                CACHE_KEY_METADATA: {
                    SERIALIZATION_FORMAT: MESSAGEPACK,
                }
            }
        )

        return LiteralType(
            simple=SimpleType.STRUCT,
            metadata=schema,
            annotation=TypeAnnotation(annotations=meta_struct),
            structure=TypeStructure(tag=self.name),
        )

    async def to_literal(
        self,
        python_val: BaseModel,
        python_type: Type[BaseModel],
        expected: LiteralType,
    ) -> Literal:
        # Auto-coerce a plain dict into the target BaseModel so callers (e.g. flyte.run as an
        # API-service entrypoint) can pass JSON-like inputs without constructing the model. Missing
        # fields are filled from the model's defaults; only missing required fields error. This
        # mirrors the CLI param-parsing path (cli/_params.py) and keeps the Union/Optional path
        # working since UnionTransformer delegates here and catches TypeTransformerFailedError.
        if isinstance(python_val, dict):
            try:
                python_val = python_type.model_validate(
                    _strip_computed_fields(python_type, python_val), strict=False, context={"deserialize": True}
                )
            except Exception as e:
                raise TypeTransformerFailedError(f"Failed to coerce dict into {python_type}: {e}") from e

        # Pre-process the model to invoke any lazy uploaders on nested Flyte IO types.
        # This ensures uploads happen in the syncify context where gRPC clients work correctly,
        # and prevents deadlocks when @model_serializer tries to run async code via loop_manager.
        await _invoke_lazy_uploaders(python_val)

        # Keep computed fields in the output so they stay in stored results and the UI; they are
        # stripped again on the read side before validation (see _strip_computed_fields).
        json_str = python_val.model_dump_json()
        dict_obj = json.loads(json_str)
        dict_obj = _walk_enum_fields(dict_obj, type(python_val), to_names=True)
        msgpack_bytes = msgpack.dumps(dict_obj)
        return Literal(scalar=Scalar(binary=Binary(value=msgpack_bytes, tag=MESSAGEPACK)))

    def from_binary_idl(self, binary_idl_object: Binary, expected_python_type: Type[BaseModel]) -> BaseModel:
        if binary_idl_object.tag == MESSAGEPACK:
            dict_obj = msgpack.loads(binary_idl_object.value, strict_map_key=False)
            dict_obj = _walk_enum_fields(dict_obj, expected_python_type, to_names=False)
            dict_obj = _strip_computed_fields(expected_python_type, dict_obj)
            python_val = expected_python_type.model_validate(dict_obj, strict=False, context={"deserialize": True})
            return python_val
        else:
            raise TypeTransformerFailedError(f"Unsupported binary format: `{binary_idl_object.tag}`")

    async def to_python_value(self, lv: Literal, expected_python_type: Type[BaseModel]) -> BaseModel:
        """
        There are two kinds of literal values to handle:
        1. Protobuf Structs (from the UI)
        2. Binary scalars (from other sources)
        We need to account for both cases accordingly.
        """
        if lv and lv.HasField("scalar") and lv.scalar.HasField("binary"):
            return self.from_binary_idl(lv.scalar.binary, expected_python_type)  # type: ignore

        json_str = _json_format.MessageToJson(lv.scalar.generic)
        dict_obj = json.loads(json_str)
        dict_obj = _walk_enum_fields(dict_obj, expected_python_type, to_names=False)
        dict_obj = _strip_computed_fields(expected_python_type, dict_obj)
        python_val = expected_python_type.model_validate(dict_obj, strict=False, context={"deserialize": True})
        return python_val

    def guess_python_type(self, literal_type: LiteralType) -> Type[BaseModel]:
        """
        Guess the Python type from a Flyte LiteralType that was produced by the PydanticTransformer.

        This is used when the original Pydantic model class is not available.
        We create a dynamic Pydantic BaseModel from the JSON schema metadata so that:
        1. TypeEngine.get_transformer returns PydanticTransformer (tag matches "Pydantic Transformer")
        2. from_binary_idl / to_python_value can deserialize via model_validate
        """
        if literal_type.simple == SimpleType.STRUCT and literal_type.HasField("metadata"):
            # Only claim types that have the Pydantic Transformer structure tag.
            # This tag is set by UnionTransformer when wrapping Pydantic models in a union,
            # and distinguishes them from dataclass types which share the same LiteralType shape.
            if literal_type.HasField("structure") and literal_type.structure.tag == self.name:
                metadata = _resolve_root_ref(_MessageToDict(literal_type.metadata))
                if TITLE in metadata:
                    return _create_pydantic_model_from_schema(metadata)
        raise ValueError(f"PydanticTransformer cannot reverse {literal_type}")


# The `$defs` entries on the current resolution path, keyed by `(id(defs), name)`. Only the current path is held, so
# repeated sibling references to one definition still resolve; only a definition that refers back to itself stops.
_RefPath = typing.FrozenSet[typing.Tuple[int, str]]


def _resolve_root_ref(schema: typing.Dict[str, typing.Any]) -> typing.Dict[str, typing.Any]:
    """Inline the root `$ref` of a recursive model's schema.

    A self-referencing model's schema has no `title` at the root, only `{"$ref": "#/$defs/Node", "$defs": {...}}`.
    This returns the referenced definition (carrying the shared `$defs`) so it can be rebuilt like any other model.
    Any other schema is returned unchanged.
    """
    if TITLE in schema or not isinstance(schema.get("$ref"), str):
        return schema
    defs = schema.get("$defs", schema.get("definitions", {}))
    name = schema["$ref"].split("/")[-1]
    if not isinstance(defs.get(name), dict) or _is_non_object_def(defs[name]):
        return schema
    resolved = {TITLE: name, **defs[name]}
    resolved.setdefault("$defs", defs)
    return resolved


def _enter_model_def(schema: typing.Dict[str, typing.Any], name: str, seen: _RefPath) -> typing.Optional[_RefPath]:
    """Add the model definition being rebuilt to the resolution path.

    Returns `None` if the definition is already on the path, i.e. a model refers back to itself
    (`next: Optional["Node"]`). The caller then stops recursing; otherwise rebuilding never terminates.
    """
    defs = schema.get("$defs", schema.get("definitions"))
    if not defs or name not in defs:
        return seen
    key = (id(defs), name)
    if key in seen:
        return None
    return seen | {key}


def _is_non_object_def(ref_schema: typing.Dict[str, typing.Any]) -> bool:
    """A `$defs` entry with no `properties`, such as a named type alias (PEP 695 `type Uri = str`)."""
    return "properties" not in ref_schema


def _resolve_non_object_ref(
    name: str,
    defs: typing.Dict[str, typing.Any],
    resolve: typing.Callable[[typing.Dict[str, typing.Any], _RefPath], Type],
    seen: _RefPath = frozenset(),
) -> Type:
    """Resolve a `$ref` to a non-object definition to the definition's own type.

    A definition already on the current resolution path resolves to `typing.Any`, so a self-referring alias
    (`type NDArray = list[NDArray] | float`) or an alias -> model -> alias cycle terminates instead of recursing
    forever.
    """
    key = (id(defs), name)
    if key in seen:
        return typing.Any  # type: ignore
    return resolve(defs[name], seen | {key})


def _get_pydantic_element_type(
    element_property: typing.Union[typing.Dict[str, typing.Any], bool],
    schema: typing.Optional[typing.Dict[str, typing.Any]] = None,
    seen: _RefPath = frozenset(),
) -> Type:
    """Resolve a JSON-schema fragment to a Python type for dynamic Pydantic models.

    Like `_get_element_type`, but nested objects and `$ref` targets become
    dynamic Pydantic models instead of mashumaro dataclasses so `model_validate`
    and msgpack field ordering stay consistent with `PydanticTransformer`.
    """
    if not isinstance(element_property, dict):
        return _get_element_type(element_property, schema, seen)

    if (matched_type := _match_registered_type_from_schema(element_property)) is not None:
        return matched_type

    if element_property.get("$ref") and schema is not None:
        ref_name = element_property["$ref"].split("/")[-1]
        defs = schema.get("$defs", schema.get("definitions", {}))
        if ref_name in defs:
            ref_schema = defs[ref_name].copy()
            if ref_schema.get("enum"):
                return str
            if (matched_type := _match_registered_type_from_schema(ref_schema)) is not None:
                return matched_type
            # A $ref to a non-object definition (no "properties", e.g. a named type alias)
            # resolves to the definition's own type, not an empty dynamic model.
            if _is_non_object_def(ref_schema):
                return _resolve_non_object_ref(
                    ref_name, defs, lambda d, s: _get_pydantic_element_type(d, schema, s), seen
                )
            if "$defs" not in ref_schema and defs:
                ref_schema["$defs"] = defs
            return _create_pydantic_model_from_schema(ref_schema, seen)
        return str

    if element_property.get("anyOf"):
        variants = element_property["anyOf"]
        non_null = [v for v in variants if v.get("type") != "null"]
        has_null = len(non_null) < len(variants)
        if non_null:
            # Keep every variant: a rebuilt union that drops some rejects values matching them on read-back.
            variant_types = tuple(_get_pydantic_element_type(v, schema, seen) for v in non_null)
            inner_type = variant_types[0] if len(variant_types) == 1 else typing.Union[variant_types]  # type: ignore
            return typing.Optional[inner_type] if has_null else inner_type  # type: ignore
        return type(None)

    # Discriminated unions in Pydantic v2 produce oneOf rather than anyOf
    if element_property.get("oneOf"):
        variants = element_property["oneOf"]
        non_null = [v for v in variants if v.get("type") != "null"]
        has_null = len(non_null) < len(variants)
        if non_null:
            variant_types = tuple(_get_pydantic_element_type(v, schema, seen) for v in non_null)
            inner_type = variant_types[0] if len(variant_types) == 1 else typing.Union[variant_types]  # type: ignore
            return typing.Optional[inner_type] if has_null else inner_type  # type: ignore
        return type(None)

    element_type = element_property.get("type")
    if element_type == "object":
        if element_property.get("additionalProperties"):
            return _get_element_type(element_property, schema, seen)
        if element_property.get("anyOf"):
            return _get_element_type(element_property, schema, seen)
        if element_property.get("title"):
            matched_type = _match_registered_type_from_schema(element_property)
            if matched_type is not None:
                return matched_type
            return _create_pydantic_model_from_schema(element_property, seen)

    return _get_element_type(element_property, schema, seen)


def _is_noarg_constructible_model(tp: typing.Any) -> bool:
    """Return True if `tp` is a Pydantic model class instantiable with no arguments.

    The Pydantic-path analogue of `_is_noarg_constructible_dataclass`: used to decide whether a
    non-required nested-model field (a `default_factory=SomeModel` field, which omits `default`
    from the JSON schema) can rebuild its default by constructing the reconstructed nested model.
    """
    from pydantic import BaseModel

    if isinstance(tp, type) and issubclass(tp, BaseModel):
        return all(not f.is_required() for f in tp.model_fields.values())
    return False


def _pydantic_not_required_field(field_type: typing.Any) -> typing.Tuple[typing.Any, typing.Any]:
    """`create_model` field spec for a non-required field that has no explicit schema default.

    Pydantic omits `default` from the JSON schema for `default_factory` fields, so they land here.
    Mirrors `_append_schema_field` (the untagged dataclass path) so a model reconstructs the
    same way whichever path it takes: list/dict `default_factory` fields rebuild empty collections,
    a no-arg-constructible nested model rebuilds an instance, and anything else (scalars, unions,
    non-constructible models) becomes `Optional[...] = None`. Returning a required
    `(field_type, ...)` here would wrongly reject partial inputs that omit the
    defaulted field.
    """
    from pydantic import Field

    field_origin = typing.get_origin(field_type)
    if field_type is list or field_origin is list:
        return (field_type, Field(default_factory=list))
    if field_type is dict or field_origin is dict:
        return (field_type, Field(default_factory=dict))
    if _is_noarg_constructible_model(field_type):
        return (field_type, Field(default_factory=field_type))
    return (typing.Optional[field_type], None)


def _create_pydantic_model_from_schema(schema: dict, seen: _RefPath = frozenset()) -> Type[BaseModel]:
    """Create a dynamic Pydantic BaseModel from a JSON schema dict."""
    from pydantic import ConfigDict, create_model

    title = schema.get(TITLE, "DynamicModel")
    path = _enter_model_def(schema, title, seen)
    if path is None:
        # A back-reference to a model still being built: its value is kept as a plain dict.
        return typing.cast(Type[BaseModel], dict)
    seen = path
    properties = schema.get("properties", {})
    # Reconstruct every field, not just the required ones. ``required`` is an ordered list that
    # preserves field-definition order (the ``properties`` map can lose ordering after the schema
    # round-trips through a protobuf Struct), so we keep it first for byte/cache-key consistency,
    # then append the remaining fields. Those remaining fields are exactly the ones with defaults;
    # previously they were dropped entirely, which broke the decoupled flyte.run case (client
    # without the original class) — defaulted fields would vanish and couldn't be filled from
    # their defaults.
    required_order = [name for name in (schema.get("required") or ()) if name in properties]
    remaining = [name for name in properties if name not in set(required_order)]
    property_order = required_order + remaining

    fields: dict[str, typing.Any] = {}
    required_set = set(schema.get("required") or ())
    for name in property_order:
        if name not in properties:
            continue
        prop = properties[name]
        field_type = _get_pydantic_element_type(prop, schema, seen)
        if "default" in prop:
            fields[name] = (field_type, prop["default"])
        elif name in required_set:
            # Genuinely required (in the schema's ``required`` list, no default).
            fields[name] = (field_type, ...)
        else:
            # Not required and no explicit default -- e.g. a ``default_factory`` field, which Pydantic
            # leaves out of both ``default`` and ``required``. Treat it as optional with a faithful
            # default so partial inputs can omit it (rather than ``(field_type, ...)`` -> required).
            fields[name] = _pydantic_not_required_field(field_type)

    return create_model(title, __config__=ConfigDict(extra="allow"), **fields)


def _dataclass_class(t: Any) -> Any:
    """The class behind a possibly-parameterized dataclass annotation.

    `Choice[Intent]` is a generic alias, not a class: `dataclasses.fields()` and
    `dataclasses.is_dataclass()` both reject it, while mashumaro needs the alias
    itself in order to bind the type variable. So structural checks resolve to the
    origin, and encoding keeps whatever it was given.

    Anything that is not a parameterized dataclass is returned unchanged, so
    `List[int]`, `Dict[str, str]` and `Optional[Foo]` are unaffected, as are
    non-types (`None`, a string) that some callers pass through here.

    Note that recognising a parameterized dataclass also removes an accident: such a
    type used to fall through to pickle, so a generic dataclass holding a payload
    mashumaro cannot encode used to "work" via pickle and now fails the same way its
    non-generic equivalent always has.
    """
    bare = get_underlying_type(t)  # Annotated[Box[X], ...] -> Box[X]
    origin = get_origin(bare)
    if origin is not None and dataclasses.is_dataclass(origin):
        return origin
    return bare


@lru_cache(maxsize=None)
def _dataclass_json_schema(t: typing.Hashable) -> Optional[Dict[str, Any]]:
    try:
        # This produce JSON SCHEMA draft 2020-12
        from mashumaro.jsonschema import build_json_schema

        from ._pydantic_schema_plugin import PydanticSchemaPlugin

        return build_json_schema(t, plugins=[PydanticSchemaPlugin()]).to_dict()
    except Exception as e:
        logger.error(
            f"Failed to extract schema for object {t}, error: {e}\n"
            f"Possibly remove `DataClassJsonMixin` and `dataclass_json` decorator from dataclass declaration"
        )
        return None


class DataclassTransformer(TypeTransformer[object]):
    """
    The Dataclass Transformer provides a type transformer for dataclasses.

    The dataclass is converted to and from MessagePack Bytes by the mashumaro library
    and is transported between tasks using the Binary IDL representation.
    Also, the type declaration will try to extract the JSON Schema for the
    object, if possible, and pass it with the definition.

    The lifecycle of the dataclass in the Flyte type system is as follows:

    1. Serialization: The dataclass transformer converts the dataclass to MessagePack Bytes.
        (1) Handle dataclass attributes to make them serializable with mashumaro.
        (2) Use the mashumaro API to serialize the dataclass to MessagePack Bytes.
        (3) Use MessagePack Bytes to create a Flyte Literal.
        (4) Serialize the Flyte Literal to a Binary IDL Object.

    2. Deserialization: The dataclass transformer converts the MessagePack Bytes back to a dataclass.
        (1) Convert MessagePack Bytes to a dataclass using mashumaro.
        (2) Handle dataclass attributes to ensure they are of the correct types.
    """

    def __init__(self) -> None:
        super().__init__("Object-Dataclass-Transformer", object)
        self._json_encoder: Dict[Type, JSONEncoder] = {}
        self._json_decoder: Dict[Type, JSONDecoder] = {}

    def assert_type(self, t: Type, v: T):
        # Skip iterating all attributes in the dataclass if the type of v already matches the expected_type
        expected_type = _dataclass_class(get_underlying_type(t))
        if type(v) is expected_type or issubclass(type(v), expected_type):
            return

        # @dataclass
        # class Foo:
        #     a: int = 0
        #
        # @task
        # def t1(a: Foo):
        #     ...
        #
        # In above example, the type of v may not equal to the expected_type in some cases
        # For example,
        # 1. The input of t1 is another dataclass (bar), then we should raise an error
        # 2. when using flyte remote to execute the above task, the expected_type is guess_python_type (FooSchema)
        #   by default.
        # However, FooSchema is created by flytekit and it's not equal to the user-defined dataclass (Foo).
        # Therefore, we should iterate all attributes in the dataclass and check the type of value in dataclass
        #   matches the expected_type.
        expected_fields_dict = {}

        for f in dataclasses.fields(expected_type):
            expected_fields_dict[f.name] = cast(type, f.type)

        if isinstance(v, dict):
            original_dict = cast(Dict[str, Any], v)

            # Find the Optional keys in expected_fields_dict
            optional_keys = {k for k, t in expected_fields_dict.items() if UnionTransformer.is_optional_type(t)}

            # Fields with a default (or default_factory) may also be omitted from the dict and filled
            # in during decoding, so they should not count as "missing".
            defaulted_keys = {
                f.name
                for f in dataclasses.fields(expected_type)
                if f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
            }

            # Remove the Optional keys from the keys of original_dict
            original_key = set(original_dict.keys()) - optional_keys
            expected_key = set(expected_fields_dict.keys()) - optional_keys

            # Check if original_key is missing any keys from expected_key (defaulted fields excepted)
            missing_keys = (expected_key - original_key) - defaulted_keys
            if missing_keys:
                raise TypeTransformerFailedError(
                    f"The original fields are missing the following keys from the dataclass fields: "
                    f"{list(missing_keys)}"
                )

            # Check if original_key has any extra keys that are not in expected_key
            extra_keys = original_key - expected_key
            if extra_keys:
                raise TypeTransformerFailedError(
                    f"The original fields have the following extra keys that are not in dataclass fields:"
                    f" {list(extra_keys)}"
                )

            for k, v in original_dict.items():
                if k in expected_fields_dict:
                    expected_type = expected_fields_dict[k]
                    if UnionTransformer.is_optional_type(expected_type):
                        expected_type = UnionTransformer.get_sub_type_in_optional(expected_type)
                    if isinstance(v, dict):
                        # Only recurse for nested dataclasses. A plain dict-typed field
                        # (e.g. Dict[str, str]) is a subscripted generic that can't be passed to
                        # issubclass()/dataclasses.fields(); its contents are validated at decode time.
                        if dataclasses.is_dataclass(expected_type):
                            self.assert_type(cast(type, expected_type), v)
                    else:
                        original_type = type(v)
                        # Only enforce when the field annotation resolved to a concrete type.
                        # With `from __future__ import annotations`, dataclasses.fields(...).type
                        # is the *string* annotation (e.g. "str"); likewise subscripted generics
                        # (List[int]) are not plain types. In those cases skip the early check and
                        # let the decode step in to_literal do the real validation.
                        if isinstance(expected_type, type) and original_type is not expected_type:
                            raise TypeTransformerFailedError(
                                f"Type of Val '{original_type}' is not an instance of {expected_type}"
                            )

        else:
            for f in dataclasses.fields(type(v)):  # type: ignore
                original_type = cast(type, f.type)
                if f.name not in expected_fields_dict:
                    raise TypeTransformerFailedError(
                        f"Field '{f.name}' is not present in the expected dataclass fields {expected_type.__name__}"
                    )
                expected_type = expected_fields_dict[f.name]

                if UnionTransformer.is_optional_type(original_type):
                    original_type = UnionTransformer.get_sub_type_in_optional(original_type)
                if UnionTransformer.is_optional_type(expected_type):
                    expected_type = UnionTransformer.get_sub_type_in_optional(expected_type)

                val = v.__getattribute__(f.name)
                if dataclasses.is_dataclass(val):
                    self.assert_type(expected_type, val)
                elif original_type != expected_type:
                    raise TypeTransformerFailedError(
                        f"Type of Val '{original_type}' is not an instance of {expected_type}"
                    )

    def get_literal_type(self, t: Type[T]) -> LiteralType:
        """
        Extracts the Literal type definition for a Dataclass and returns a type Struct.
        If possible also extracts the JSONSchema for the dataclass.
        """

        if is_annotated(t):
            args = get_args(t)
            logger.info(f"These annotations will be skipped for dataclasses = {args[1:]}")
            # Drop all annotations and handle only the dataclass type passed in.
            t = args[0]

        meta_struct = _Struct()
        meta_struct.update(
            {
                CACHE_KEY_METADATA: {
                    SERIALIZATION_FORMAT: MESSAGEPACK,
                }
            }
        )

        return types_pb2.LiteralType(
            simple=types_pb2.SimpleType.STRUCT,
            metadata=_dataclass_json_schema(cast(typing.Hashable, self._get_origin_type_in_annotation(t))),
            annotation=TypeAnnotation(annotations=meta_struct),
            structure=TypeStructure(tag=self.name),
        )

    async def to_literal(self, python_val: T, python_type: Type[T], expected: LiteralType) -> Literal:
        if isinstance(python_val, dict):
            # Auto-coerce a plain dict into the target dataclass so callers (e.g. flyte.run) can pass
            # JSON-like inputs without constructing the dataclass. Decoding (rather than a raw
            # msgpack dump of the dict) applies field validation and fills omitted fields from their
            # defaults; only missing required fields error. This mirrors the CLI param-parsing path.
            decode_type = get_underlying_type(python_type)
            try:
                decoder = self._json_decoder[decode_type]
            except KeyError:
                decoder = JSONDecoder(decode_type)
                self._json_decoder[decode_type] = decoder
            try:
                python_val = cast(T, decoder.decode(json.dumps(python_val)))
            except Exception as e:
                raise TypeTransformerFailedError(f"Failed to coerce dict into {python_type}: {e}") from e

        if not dataclasses.is_dataclass(python_val):
            raise TypeTransformerFailedError(
                f"{type(python_val)} is not of type @dataclass, only Dataclasses are supported for "
                f"user defined datatypes in Flyte"
            )

        # Pre-process the dataclass to invoke any lazy uploaders on nested Flyte IO types.
        # This ensures uploads happen in the syncify context where gRPC clients work correctly,
        # and prevents issues when _serialize tries to run async code via loop_manager.
        await _invoke_lazy_uploaders(python_val)

        # The function looks up or creates a MessagePackEncoder specifically designed for the object's type.
        # This encoder is then used to convert a data class into MessagePack Bytes.
        try:
            encoder = self._msgpack_encoder[python_type]
        except KeyError:
            encoder = MessagePackEncoder(python_type)
            self._msgpack_encoder[python_type] = encoder

        try:
            msgpack_bytes = encoder.encode(python_val)
        except NotImplementedError:
            # you can refer FlyteFile, FlyteDirectory and StructuredDataset to see how flyte types can be implemented.
            raise NotImplementedError(
                f"{python_type} should inherit from mashumaro.types.SerializableType"
                f" and implement _serialize and _deserialize methods."
            )

        return Literal(scalar=Scalar(binary=Binary(value=msgpack_bytes, tag=MESSAGEPACK)))

    def _get_origin_type_in_annotation(self, python_type: Type[T]) -> Type[T]:
        # dataclass will try to hash a python type when calling dataclass.schema(), but some types in the annotation are
        # not hashable, such as Annotated[StructuredDataset, kwtypes(...)]. Therefore, we should just extract the origin
        # type from annotated.
        if get_origin(python_type) is list:
            return typing.List[self._get_origin_type_in_annotation(get_args(python_type)[0])]  # type: ignore
        elif get_origin(python_type) is dict:
            key_type = self._get_origin_type_in_annotation(get_args(python_type)[0])
            value_type = self._get_origin_type_in_annotation(get_args(python_type)[1])
            return typing.Dict[key_type, value_type]  # type: ignore
        elif is_annotated(python_type):
            return get_args(python_type)[0]
        elif dataclasses.is_dataclass(python_type):
            for field in dataclasses.fields(copy.deepcopy(python_type)):
                field.type = self._get_origin_type_in_annotation(cast(type, field.type))
        return python_type

    def from_binary_idl(self, binary_idl_object: Binary, expected_python_type: Type[T]) -> T:
        if binary_idl_object.tag == MESSAGEPACK:
            # issubclass() needs a class; a parameterized dataclass is an alias, and a
            # caller may hand us something that is neither. The decoder below keeps the
            # original type, which is what binds its type variables.
            resolved = _dataclass_class(expected_python_type)
            if isinstance(resolved, type) and issubclass(resolved, DataClassJSONMixin):
                dict_obj = msgpack.loads(binary_idl_object.value, strict_map_key=False)
                json_str = json.dumps(dict_obj)
                dc = expected_python_type.from_json(json_str)  # type: ignore
            else:
                try:
                    decoder = self._msgpack_decoder[expected_python_type]
                except KeyError:
                    decoder = MessagePackDecoder(expected_python_type, pre_decoder_func=_default_msgpack_decoder)
                    self._msgpack_decoder[expected_python_type] = decoder
                dc = decoder.decode(binary_idl_object.value)

            return cast(T, dc)
        else:
            raise TypeTransformerFailedError(f"Unsupported binary format: `{binary_idl_object.tag}`")

    async def to_python_value(self, lv: Literal, expected_python_type: Type[T]) -> T:
        if not dataclasses.is_dataclass(_dataclass_class(expected_python_type)):
            raise TypeTransformerFailedError(
                f"{expected_python_type} is not of type @dataclass, only Dataclasses are supported for "
                "user defined datatypes in Flyte"
            )

        if lv.HasField("scalar") and lv.scalar.HasField("binary"):
            return self.from_binary_idl(lv.scalar.binary, expected_python_type)  # type: ignore

        # todo: revisit this, it should always be a binary in v2.
        json_str = _json_format.MessageToJson(lv.scalar.generic)

        # The `from_json` function is provided from mashumaro's `DataClassJSONMixin`.
        # It deserializes a JSON string into a data class, and supports additional functionality over JSONDecoder
        # We can't use hasattr(expected_python_type, "from_json") here because we rely on mashumaro's API to
        # customize the deserialization behavior for Flyte types.
        if issubclass(expected_python_type, DataClassJSONMixin):
            dc = expected_python_type.from_json(json_str)  # type: ignore
        else:
            # The function looks up or creates a JSONDecoder specifically designed for the object's type.
            # This decoder is then used to convert a JSON string into a data class.
            try:
                decoder = self._json_decoder[expected_python_type]
            except KeyError:
                decoder = JSONDecoder(expected_python_type)
                self._json_decoder[expected_python_type] = decoder

            dc = decoder.decode(json_str)

        return cast(T, dc)

    # This ensures that calls with the same literal type returns the same dataclass. For example, `pyflyte run``
    # command needs to call guess_python_type to get the TypeEngine-derived dataclass. Without caching here, separate
    # calls to guess_python_type would result in a logically equivalent (but new) dataclass, which
    # TypeEngine.assert_type would not be happy about.
    def guess_python_type(self, literal_type: LiteralType) -> Type[T]:  # type: ignore
        if literal_type.simple == SimpleType.STRUCT:
            if literal_type.HasField("metadata"):
                from google.protobuf import json_format

                metadata = _resolve_root_ref(json_format.MessageToDict(literal_type.metadata))
                if TITLE in metadata:
                    # Tagged literals are owned by this transformer; untagged legacy structs are
                    # still claimed for backward compatibility with tasks deployed before tagging.
                    if literal_type.HasField("structure") and literal_type.structure.tag != self.name:
                        raise ValueError(f"Dataclass transformer cannot reverse {literal_type}")
                    schema_name = metadata[TITLE]
                    return convert_mashumaro_json_schema_to_python_class(metadata, schema_name)
        raise ValueError(f"Dataclass transformer cannot reverse {literal_type}")


class ProtobufTransformer(TypeTransformer[Message]):
    PB_FIELD_KEY = "pb_type"

    def __init__(self):
        super().__init__("Protobuf-Transformer", Message)

    @staticmethod
    def tag(expected_python_type: Type[T]) -> str:
        return f"{expected_python_type.__module__}.{expected_python_type.__name__}"

    def get_literal_type(self, t: Type[T]) -> LiteralType:
        return LiteralType(simple=SimpleType.STRUCT, metadata={ProtobufTransformer.PB_FIELD_KEY: self.tag(t)})

    async def to_literal(self, python_val: T, python_type: Type[T], expected: LiteralType) -> Literal:
        """
        Convert the protobuf struct to literal.

        This conversion supports two types of python_val:
        1. google.protobuf.struct_pb2.Struct: A dictionary-like message
        2. google.protobuf.struct_pb2.ListValue: An ordered collection of values

        For details, please refer to the following issue:
        https://github.com/flyteorg/flyte/issues/5959

        Because the remote handling works without errors, we implement conversion with the logic as below:
        https://github.com/flyteorg/flyte/blob/a87585ab7cbb6a047c76d994b3f127c4210070fd/flytepropeller/pkg/controller/nodes/attr_path_resolver.go#L72-L106
        """
        try:
            if type(python_val) is _ListValue:
                literals = []
                for v in cast(typing.Iterable[typing.Any], python_val):
                    literal_type = TypeEngine.to_literal_type(type(v))
                    # Recursively convert python native values to literals
                    literal = await TypeEngine.to_literal(v, type(v), literal_type)
                    literals.append(literal)
                return Literal(collection=LiteralCollection(literals=literals))
            else:
                struct = _Struct()
                struct.update(_MessageToDict(cast(Message, python_val)))
                return Literal(scalar=Scalar(generic=struct))
        except Exception:
            raise TypeTransformerFailedError("Failed to convert to generic protobuf struct")

    async def to_python_value(self, lv: Literal, expected_python_type: Type[T]) -> T:
        if not (lv and lv.HasField("scalar") and lv.scalar.HasField("generic")):
            raise TypeTransformerFailedError("Can only convert a generic literal to a Protobuf")

        pb_obj = expected_python_type()
        dictionary = _MessageToDict(lv.scalar.generic)
        pb_obj = _ParseDict(dictionary, pb_obj)  # type: ignore
        return pb_obj

    def guess_python_type(self, literal_type: LiteralType) -> Type[T]:
        # avoid loading
        raise ValueError(f"Transformer {self} cannot reverse {literal_type}")


def _assert_transportable_enum(t: Type, sample_value: Any) -> None:
    """Reject enums whose members cannot survive a round trip by name.

    The wire format for an enum is always the member *name* — `to_literal` writes
    `python_val.name` and `to_python_value` does `expected_python_type[name]` —
    so the member values need not be strings. What a member does need is a name
    that addresses it again: `Flag`/`IntFlag` composites like `READ|WRITE` have a
    `.name`, but `Perm["READ|WRITE"]` raises `KeyError`, so they cannot come back.
    """
    if not isinstance(t, type):
        raise TypeTransformerFailedError(f"{t} is not an enum type")
    if issubclass(t, enum.Flag):
        raise TypeTransformerFailedError(
            f"{t.__name__} is a Flag enum. A composite member such as 'READ|WRITE' cannot be looked up "
            f"by name, so Flag and IntFlag cannot cross a task boundary. Use an IntEnum, or pass the "
            f"combined value as an int."
        )
    if not issubclass(t, enum.IntEnum):
        raise TypeTransformerFailedError(
            f"Only string-valued enums and IntEnum are supported, got {t.__name__} with "
            f"{type(sample_value).__name__} values."
        )


def _enum_members(t: Any) -> list:
    """An enum's canonical members as (name, value) pairs, aliases left out."""
    return [(m.name, m.value) for m in t]


class EnumTransformer(TypeTransformer[enum.Enum]):
    """
    Enables converting a python type enum.Enum to LiteralType.EnumType
    """

    def __init__(self):
        super().__init__(name="DefaultEnumTransformer", t=enum.Enum)

    def get_literal_type(self, t: Type[T]) -> LiteralType:
        t = get_underlying_type(t)

        values = [v.value for v in t]  # type: ignore
        if not values:
            raise TypeTransformerFailedError(
                f"{getattr(t, '__name__', t)} has no members, so there is nothing to put on the wire."
            )
        if not isinstance(values[0], str):
            # Non-string values are fine as long as the member is addressable by name,
            # which is what actually goes on the wire.
            _assert_transportable_enum(t, values[0])
        if hasattr(t, "__name__") and t.__name__ == LITERAL_ENUM:
            # Use enum values directly when use Literal. e.g., Literal["low", "medium", "high"]
            return LiteralType(enum_type=types_pb2.EnumType(values=values))
        names = [v.name for v in t]  # type: ignore
        return LiteralType(enum_type=types_pb2.EnumType(values=names))

    async def to_literal(self, python_val: enum.Enum, python_type: Type[T], expected: LiteralType) -> Literal:
        if isinstance(python_val, str):
            # this is the case when python Literals are used as enums
            if hasattr(python_val, "name"):
                if python_val.name not in expected.enum_type.values:
                    raise TypeTransformerFailedError(
                        f"Value {python_val.name} is not valid value, expected - {expected.enum_type.values}"
                    )
                return Literal(scalar=Scalar(primitive=Primitive(string_value=python_val.name)))  # type: ignore
            elif python_val not in expected.enum_type.values:
                raise TypeTransformerFailedError(
                    f"Value {python_val} is not valid value, expected - {expected.enum_type.values}"
                )
            return Literal(scalar=Scalar(primitive=Primitive(string_value=python_val)))  # type: ignore
        if type(python_val).__class__ != enum.EnumMeta:
            raise TypeTransformerFailedError("Expected an enum")
        if type(python_val.value) is not str:
            _assert_transportable_enum(type(python_val), python_val.value)
        # The member goes on the wire by name, so the name must be one the
        # literal type declares, and a member of another class must come from a
        # structurally identical enum (assert_type's rule). Union conversion
        # calls this for each branch without assert_type, so without the check
        # a member matched every branch ("Ambiguous choice of variant").
        target = get_underlying_type(python_type)
        if (
            isinstance(target, enum.EnumMeta)
            and not isinstance(python_val, target)
            and _enum_members(type(python_val)) != _enum_members(target)
        ):
            raise TypeTransformerFailedError(f"Value {python_val} is not in Enum {target}")
        if expected is not None and expected.HasField("enum_type") and python_val.name not in expected.enum_type.values:
            raise TypeTransformerFailedError(
                f"Value {python_val.name} is not valid value, expected - {expected.enum_type.values}"
            )

        return Literal(scalar=Scalar(primitive=Primitive(string_value=python_val.name)))  # type: ignore

    async def to_python_value(self, lv: Literal, expected_python_type: Type[T]) -> T:
        expected_python_type = get_underlying_type(expected_python_type)
        if lv.HasField("scalar") and lv.scalar.HasField("binary"):
            return self.from_binary_idl(lv.scalar.binary, expected_python_type)  # type: ignore
        from flyte._interface import LITERAL_ENUM

        if expected_python_type.__name__ is LITERAL_ENUM:
            # This is the case when python Literal types are used as enums. The class name is always LiteralEnum an
            # hardcoded in flyte.models
            return cast(T, lv.scalar.primitive.string_value)
        return expected_python_type[lv.scalar.primitive.string_value]  # type: ignore

    def guess_python_type(self, literal_type: LiteralType) -> Type[enum.Enum]:
        if literal_type.HasField("enum_type"):
            return enum.Enum("DynamicEnum", {f"{i}": i for i in literal_type.enum_type.values})  # type: ignore
        raise ValueError(f"Enum transformer cannot reverse {literal_type}")

    def assert_type(self, t: Type[enum.Enum], v: T):
        t = get_underlying_type(t)
        if isinstance(v, enum.Enum):
            # A member of a structurally identical enum passes too: a remote
            # task's enum is guessed afresh each time (guess_python_type), so the
            # CLI's parameter and the conversion hold two classes with the same
            # members, and isinstance alone refused a valid value ("Value
            # DynamicEnum.branch is not in Enum <enum 'DynamicEnum'>"). Same
            # canonical (name, value) pairs only: aliases and look-alikes are
            # still refused.
            if not isinstance(v, t) and _enum_members(type(v)) != _enum_members(t):
                raise TypeTransformerFailedError(f"Value {v} is not in Enum {t}")
            return
        # For string inputs (e.g. from the CLI), accept enum names since the transformer
        # serializes regular enums by name (get_literal_type returns names, not values).
        if v not in [t_item.name for t_item in t] and v not in [t_item.value for t_item in t]:
            raise TypeTransformerFailedError(f"Value {v} is not in Enum {t}")


# Import transformers from _tuple_dict module (imported here to avoid circular imports)
from ._tuple_dict import (  # noqa: E402
    NamedTupleTransformer,
    TupleTransformer,
    TypedDictTransformer,
    _is_named_tuple,
    _is_typed_dict,
    _is_typed_tuple,
)


def _match_registered_type_from_schema(schema: dict) -> typing.Optional[type]:
    """Check if a JSON schema fragment matches any registered TypeTransformer."""
    for transformer in TypeEngine._REGISTRY.values():
        if transformer.schema_match(schema):
            return transformer.python_type
    return None


@dataclasses.dataclass(frozen=True)
class _DiscriminatedUnion:
    """Descriptor for a Pydantic v2 discriminated union field.

    Captures the discriminator property name and a mapping of discriminator
    values to the resolved Python classes so dict-to-object conversion in the
    generated dataclass's `__init__` can pick the right variant.
    """

    discriminator_property: typing.Optional[str]
    mapping: typing.Mapping[typing.Any, type]
    variants: typing.Tuple[type, ...]


def _normalize_discriminator_value(value: typing.Any) -> typing.Any:
    """Normalize a discriminator value for mapping lookup.

    Pydantic v2 emits the schema-level `discriminator.mapping` keys as JSON
    primitives (strings/ints/bools), but at runtime the corresponding model
    field value can be an `Enum` member (e.g. when the discriminator field
    is typed as a non-`str` `Enum`). Unwrap such values to their underlying
    primitive so the lookup keys match.
    """
    if isinstance(value, enum.Enum):
        return value.value
    return value


def _select_unambiguous_variant(variants: typing.Sequence[type], value: dict[str, Any]) -> type | None:
    """Return the single variant whose dataclass fields accept `value` keys.

    Used as a safe fallback when a `oneOf` schema lacks a usable discriminator.
    Returns `None` if zero or more than one variant matches so the caller can
    raise a clear ambiguity error instead of silently picking the first match.
    """
    value_keys = set(value.keys())
    matches: list[type] = []
    for variant_cls in variants:
        try:
            variant_fields = {f.name for f in dataclasses.fields(variant_cls)}
        except TypeError:
            continue
        if value_keys.issubset(variant_fields):
            matches.append(variant_cls)
    return matches[0] if len(matches) == 1 else None


def _mutable_schema_default_factory(
    default: list[Any] | dict[Any, Any],
) -> typing.Callable[[], list[Any] | dict[Any, Any]]:
    """Return a no-arg factory for dataclass fields with mutable JSON-schema defaults."""
    snapshot = copy.deepcopy(default)

    def factory() -> list[typing.Any] | dict[typing.Any, typing.Any]:
        return copy.deepcopy(snapshot)

    return factory


def _is_noarg_constructible_dataclass(tp: Any) -> bool:
    """Return True if `tp` is a dataclass class instantiable with no arguments.

    Used to decide whether a non-required nested-model field -- a Pydantic
    `default_factory=SomeModel` field, which omits `default` from the JSON schema -- can rebuild
    its default by constructing the reconstructed nested class. A model used as a `default_factory`
    is no-arg constructible by definition, and the reconstructed nested class is built before this
    runs, so every one of its fields already carries a default.
    """
    if not (isinstance(tp, type) and dataclasses.is_dataclass(tp)):
        return False

    return all(
        f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
        for f in dataclasses.fields(tp)
    )


def _append_schema_field(
    attribute_list: list[tuple[Any, ...]],
    property_key: str,
    field_type: Any,
    property_val: dict[str, Any],
    schema: dict[str, Any],
) -> None:
    """Append a dataclass field tuple, honoring JSON-schema `default` and `required`."""
    required_set = set(schema.get("required") or ())
    if "default" in property_val:
        default = property_val["default"]
        if isinstance(default, (list, dict)):
            default_copy = copy.deepcopy(default)
            attribute_list.append(
                (
                    property_key,
                    field_type,
                    dataclasses.field(default_factory=_mutable_schema_default_factory(default_copy)),
                )
            )
        else:
            attribute_list.append((property_key, field_type, default))
        return

    if property_key in required_set:
        # Genuinely required (no schema default). Emitted without a default; the caller orders
        # required fields first, so this can never trail a defaulted field in make_dataclass.
        attribute_list.append((property_key, field_type))
        return

    # Not required and no explicit ``default``. Pydantic omits ``default`` from the JSON schema for
    # ``default_factory`` fields, so they land here. They must still carry a dataclass default.
    field_origin = typing.get_origin(field_type)
    if field_type is list or field_origin is list:
        attribute_list.append((property_key, field_type, dataclasses.field(default_factory=list)))
    elif field_type is dict or field_origin is dict:
        attribute_list.append((property_key, field_type, dataclasses.field(default_factory=dict)))
    elif _is_noarg_constructible_dataclass(field_type):
        attribute_list.append((property_key, field_type, dataclasses.field(default_factory=field_type)))
    else:
        attribute_list.append((property_key, typing.Optional[field_type], None))


def _resolve_oneof_variants(
    variants: typing.Sequence[typing.Dict[str, typing.Any]],
    schema: typing.Dict[str, typing.Any],
    seen: _RefPath = frozenset(),
) -> typing.Tuple[typing.List[Any], typing.List[type], typing.Dict[str, type]]:
    """Resolve the `oneOf` variants of a JSON schema property to Python types.

    Returns a tuple of:
      - `variant_types`: list of resolved Python types (for building Union)
      - `variant_classes`: list of dynamically generated classes (for dict->object conversion)
      - `ref_name_to_class`: mapping from `$ref` name to the generated class
        (used to wire up the discriminator's `mapping` to runtime classes)
    """
    variant_types: typing.List[Any] = []
    variant_classes: typing.List[type] = []
    ref_name_to_class: typing.Dict[str, type] = {}
    defs = schema.get("$defs", schema.get("definitions", {}))

    for variant in variants:
        if not isinstance(variant, dict):
            variant_types.append(_get_element_type(variant, schema, seen))
            continue
        if variant.get("$ref"):
            ref_name = variant["$ref"].split("/")[-1]
            if ref_name in defs:
                ref_schema = defs[ref_name].copy()
                if ref_schema.get("enum"):
                    variant_types.append(str)
                    continue
                matched = _match_registered_type_from_schema(ref_schema)
                if matched is not None:
                    variant_types.append(matched)
                    continue
                # A non-object variant (a named alias) is not a class to dispatch a dict to.
                if _is_non_object_def(ref_schema):
                    variant_types.append(
                        _resolve_non_object_ref(ref_name, defs, lambda d, s: _get_element_type(d, schema, s), seen)
                    )
                    continue
                if "$defs" not in ref_schema and defs:
                    ref_schema["$defs"] = defs
                nested_class: type = convert_mashumaro_json_schema_to_python_class(ref_schema, ref_name, seen)
                variant_types.append(nested_class)
                if nested_class is dict:
                    # A back-reference to a model being built has no class to dispatch a dict to.
                    continue
                variant_classes.append(nested_class)
                ref_name_to_class[ref_name] = nested_class
                continue
        variant_types.append(_get_element_type(variant, schema, seen))

    return variant_types, variant_classes, ref_name_to_class


def _resolve_ref_property(
    property_val: typing.Dict[str, typing.Any],
    schema: typing.Dict[str, typing.Any],
    seen: _RefPath = frozenset(),
) -> typing.Optional[typing.Tuple[Any, typing.Optional[type]]]:
    """Resolve a `$ref`-typed property to a `(field_type, nested_class)` pair.

    `nested_class` is the dynamically generated dataclass for the referenced model,
    or `None` for simple refs (enums, registered custom types, named aliases). Returns
    `None` if the `$ref` name has no entry in the schema's `$defs`/`definitions`.
    """
    ref_name = property_val["$ref"].split("/")[-1]
    defs = schema.get("$defs", schema.get("definitions", {}))
    if ref_name not in defs:
        return None
    ref_schema = defs[ref_name].copy()
    # Enum definition (no properties) -> expose as a string.
    if ref_schema.get("enum"):
        return str, None
    # A schema matching a registered custom type (e.g. flyte File/Directory).
    matched_type = _match_registered_type_from_schema(ref_schema)
    if matched_type is not None:
        return typing.cast(GenericAlias, matched_type), None
    # A named alias (no "properties") resolves to its own type, not to a class built from it.
    if _is_non_object_def(ref_schema):
        alias_type = _resolve_non_object_ref(ref_name, defs, lambda d, s: _get_element_type(d, schema, s), seen)
        return typing.cast(GenericAlias, alias_type), None
    # Nested model: rebuild its class, plumbing $defs so its own $refs resolve.
    if "$defs" not in ref_schema and defs:
        ref_schema["$defs"] = defs
    nested_class: type = convert_mashumaro_json_schema_to_python_class(ref_schema, ref_name, seen)
    return typing.cast(GenericAlias, nested_class), nested_class


def _build_discriminator_mapping(
    property_val: typing.Dict[str, typing.Any],
    schema: typing.Dict[str, typing.Any],
    ref_name_to_class: typing.Dict[str, type],
) -> typing.Tuple[typing.Optional[str], typing.Dict[typing.Any, type]]:
    """Build the (discriminator_property, value -> variant class mapping) for a oneOf field.

    Uses the schema's explicit `discriminator.mapping` when present, then fills in any
    missing entries from the variants' own schemas by reading the discriminator field's
    `const` / single-element `enum` value. Returns `(None, {})` when the field has
    no discriminator, letting callers fall back to unambiguous-variant dispatch.
    """
    discriminator = property_val.get("discriminator") or {}
    discriminator_property = discriminator.get("propertyName")
    mapping_from_schema = discriminator.get("mapping") or {}
    discriminator_mapping: typing.Dict[typing.Any, type] = {}
    for disc_value, ref_path in mapping_from_schema.items():
        ref_name = ref_path.split("/")[-1] if isinstance(ref_path, str) else None
        if ref_name is not None and ref_name in ref_name_to_class:
            discriminator_mapping[disc_value] = ref_name_to_class[ref_name]
    # If the schema didn't supply an explicit mapping (it's optional per the JSON
    # Schema/OpenAPI specs), or it's incomplete, derive entries from the variants' own
    # schemas by looking at the discriminator field's ``const`` / single-element ``enum``
    # value. This is also what makes enum-typed discriminator fields work without any
    # explicit mapping.
    if discriminator_property is not None:
        defs = schema.get("$defs", schema.get("definitions", {}))
        mapped_classes = set(discriminator_mapping.values())
        for ref_name, variant_cls in ref_name_to_class.items():
            if variant_cls in mapped_classes:
                continue
            variant_schema = defs.get(ref_name, {})
            disc_field = (variant_schema.get("properties") or {}).get(discriminator_property)
            if not isinstance(disc_field, dict):
                continue
            const_val: typing.Any = disc_field.get("const")
            if const_val is None:
                enum_vals = disc_field.get("enum")
                if isinstance(enum_vals, list) and len(enum_vals) == 1:
                    const_val = enum_vals[0]
            if const_val is not None:
                discriminator_mapping[const_val] = variant_cls
    return discriminator_property, discriminator_mapping


def generate_attribute_list_from_dataclass_json_mixin(
    schema: dict, schema_name: typing.Any, seen: _RefPath = frozenset()
):

    attribute_list: typing.List[typing.Tuple[Any, Any]] = []
    # Tracks nested model types for dict-to-object conversion. Values are either a single class
    # (for $ref / anyOf single-variant fields) or a _DiscriminatedUnion (for oneOf fields).
    nested_types: typing.Dict[str, typing.Any] = {}

    # Use 'required' field to preserve property order, as protobuf Struct doesn't preserve dict order.
    # ``required`` lists only the no-default fields though, so we keep it first (for ordering) and
    # then append the remaining (defaulted) fields, which were previously dropped entirely. Dropping
    # them broke the decoupled flyte.run case (client without the original class): defaulted fields
    # would vanish and couldn't be filled in from their defaults.
    properties = schema["properties"]
    required_order = [name for name in (schema.get("required") or ()) if name in properties]
    property_order = required_order + [name for name in properties if name not in set(required_order)]

    for property_key in property_order:
        property_val = properties[property_key]

        # Ensure property_val is a dictionary
        if not isinstance(property_val, dict):
            _append_schema_field(
                attribute_list, property_key, _get_element_type(property_val, schema, seen), property_val, schema
            )
            continue

        # Handle oneOf -- Pydantic v2 emits this for discriminated unions, but a oneOf may
        # also appear without a discriminator (other schema producers). Either way we resolve
        # the variants to a Union; the discriminator is only used to build the runtime
        # dict-to-object dispatch below.
        if "oneOf" in property_val:
            variants = property_val["oneOf"]
            non_null_variants = [v for v in variants if not (isinstance(v, dict) and v.get("type") == "null")]
            has_null = len(non_null_variants) < len(variants)

            variant_types, variant_classes, ref_name_to_class = _resolve_oneof_variants(non_null_variants, schema, seen)

            if not variant_types:
                field_type: Any = type(None)
            elif len(variant_types) == 1:
                field_type = variant_types[0]
            else:
                field_type = typing.Union[tuple(variant_types)]  # type: ignore

            if has_null:
                field_type = typing.Optional[field_type]  # type: ignore

            _append_schema_field(
                attribute_list, property_key, typing.cast(GenericAlias, field_type), property_val, schema
            )

            if variant_classes:
                discriminator_property, discriminator_mapping = _build_discriminator_mapping(
                    property_val, schema, ref_name_to_class
                )
                nested_types[property_key] = _DiscriminatedUnion(
                    discriminator_property=discriminator_property,
                    mapping=discriminator_mapping,
                    variants=tuple(variant_classes),
                )
            continue

        # Handle $ref for nested Pydantic models (delegated to _resolve_ref_property).
        if property_val.get("$ref"):
            # May be un-resolvable when the $ref name is absent from $defs; in that case we
            # keep the original behavior of moving on to the next property.
            ref_resolved = _resolve_ref_property(property_val, schema, seen)
            if ref_resolved is not None:
                field_type, nested_class = ref_resolved
                _append_schema_field(attribute_list, property_key, field_type, property_val, schema)
                # Track this as a nested type that needs dict-to-object conversion.
                if nested_class is not None:
                    nested_types[property_key] = nested_class
            continue

        if property_val.get("anyOf"):
            # Resolve the first variant's "type" carefully -- anyOf variants may be
            # $refs (e.g. Optional[Dataclass]) and not have a top-level "type" key.
            anyof_variants = property_val["anyOf"]
            non_null_anyof = [v for v in anyof_variants if not (isinstance(v, dict) and v.get("type") == "null")]
            first_variant = non_null_anyof[0] if non_null_anyof else (anyof_variants[0] if anyof_variants else {})
            if len(non_null_anyof) > 1:
                # A real union (e.g. `int | str`): the type of its first variant alone would drop the others.
                _append_schema_field(
                    attribute_list, property_key, _get_element_type(property_val, schema, seen), property_val, schema
                )
                continue
            if isinstance(first_variant, dict) and "type" in first_variant:
                property_type = first_variant["type"]
            elif isinstance(first_variant, dict) and "$ref" in first_variant:
                # Treat $ref variant as a nested object (existing object branch handles it)
                property_type = "object"
            else:
                # Fall through to general element resolution
                _append_schema_field(
                    attribute_list, property_key, _get_element_type(property_val, schema, seen), property_val, schema
                )
                continue
        elif property_val.get("enum"):
            property_type = "enum"
        elif "type" in property_val:
            property_type = property_val["type"]
        else:
            # Unknown/exotic schema shape -- fall back to best-effort element type resolution
            _append_schema_field(
                attribute_list, property_key, _get_element_type(property_val, schema, seen), property_val, schema
            )
            continue
        # Handle list
        if property_type == "array":
            if "items" not in property_val:
                # Optional[list[...]]: "array" came from an anyOf variant, so the "items" live on
                # that variant rather than on property_val. _get_element_type resolves the anyOf
                # wrapper (including the Optional) itself.
                _append_schema_field(
                    attribute_list, property_key, _get_element_type(property_val, schema, seen), property_val, schema
                )
                continue
            _append_schema_field(
                attribute_list,
                property_key,
                typing.List[_get_element_type(property_val["items"], schema, seen)],  # type: ignore
                property_val,
                schema,
            )
        # Handle dataclass and dict
        elif property_type == "object":
            if property_val.get("anyOf"):
                # For optional with dataclass / dict. Use the non-null variant (e.g. X | None -> X).
                anyof_variants = property_val["anyOf"]
                non_null_variants = [v for v in anyof_variants if not (isinstance(v, dict) and v.get("type") == "null")]
                sub_schemea = non_null_variants[0] if non_null_variants else anyof_variants[0]
                # X | None must reconstruct as Optional[X]: the rebuilt dataclass is validated by
                # pydantic when nested inside a dynamic model, and a bare X annotation rejects None.
                has_null = len(non_null_variants) < len(anyof_variants)
                # The non-null variant may be a bare {"$ref": "#/$defs/Model"} with no "properties"
                # of its own (e.g. Optional[NestedModel] inside a list element). Resolve it against
                # $defs before recursing -- mirroring the plain-$ref branch above -- otherwise the
                # recursive convert_mashumaro_json_schema_to_python_class call sees a schema with no
                # "properties" key and raises KeyError: 'properties'.
                if isinstance(sub_schemea, dict) and sub_schemea.get("$ref"):
                    ref_name = sub_schemea["$ref"].split("/")[-1]
                    defs = schema.get("$defs", schema.get("definitions", {}))
                    if ref_name in defs:
                        resolved = defs[ref_name].copy()
                        # An enum definition has no "properties" either; treat it as str like the
                        # plain-$ref branch does.
                        if resolved.get("enum"):
                            _append_schema_field(
                                attribute_list,
                                property_key,
                                typing.Optional[str] if has_null else str,
                                property_val,
                                schema,
                            )
                            continue
                        # A named alias (e.g. `Uri | None` with `type Uri = str`) resolves to its own
                        # type; building a class from it is what raised KeyError: 'properties'.
                        if _is_non_object_def(resolved) and _match_registered_type_from_schema(resolved) is None:
                            alias_type = _resolve_non_object_ref(
                                ref_name, defs, lambda d, s: _get_element_type(d, schema, s), seen
                            )
                            if has_null:
                                alias_type = typing.Optional[alias_type]  # type: ignore
                            _append_schema_field(
                                attribute_list,
                                property_key,
                                typing.cast(GenericAlias, alias_type),
                                property_val,
                                schema,
                            )
                            continue
                        # Include $defs so the referenced model can resolve its own $refs.
                        if "$defs" not in resolved and defs:
                            resolved["$defs"] = defs
                        sub_schemea = resolved
                # A dict-shaped variant (e.g. dict[str, str] | None) has additionalProperties and no
                # "title"; handle it as a typing.Dict, not a nested dataclass. Reading ["title"]
                # blindly here is what caused the original KeyError on dict[str, str] | None.
                if isinstance(sub_schemea, dict) and sub_schemea.get("additionalProperties"):
                    elem_type = _get_element_type(sub_schemea["additionalProperties"], schema, seen)
                    dict_type = typing.Dict[str, elem_type]  # type: ignore
                    _append_schema_field(
                        attribute_list,
                        property_key,
                        typing.Optional[dict_type] if has_null else dict_type,
                        property_val,
                        schema,
                    )
                    continue
                matched_type = _match_registered_type_from_schema(property_val) or _match_registered_type_from_schema(
                    sub_schemea
                )
                if matched_type is not None:
                    matched_field_type = typing.Optional[matched_type] if has_null else matched_type  # type: ignore
                    _append_schema_field(
                        attribute_list,
                        property_key,
                        typing.cast(GenericAlias, matched_field_type),
                        property_val,
                        schema,
                    )
                    continue
                sub_schemea_name = sub_schemea.get("title", property_key)
                nested_class = convert_mashumaro_json_schema_to_python_class(sub_schemea, sub_schemea_name, seen)
                nested_field_type = typing.Optional[nested_class] if has_null else nested_class  # type: ignore
                _append_schema_field(
                    attribute_list,
                    property_key,
                    typing.cast(GenericAlias, nested_field_type),
                    property_val,
                    schema,
                )
                nested_types[property_key] = nested_class
            elif property_val.get("additionalProperties"):
                # For typing.Dict type
                elem_type = _get_element_type(property_val["additionalProperties"], schema, seen)
                _append_schema_field(attribute_list, property_key, typing.Dict[str, elem_type], property_val, schema)  # type: ignore
            elif property_val.get("title"):
                # For nested dataclass
                sub_schemea_name = property_val["title"]
                matched_type = _match_registered_type_from_schema(property_val)
                if matched_type is not None:
                    _append_schema_field(
                        attribute_list, property_key, typing.cast(GenericAlias, matched_type), property_val, schema
                    )
                    continue
                nested_class = convert_mashumaro_json_schema_to_python_class(property_val, sub_schemea_name, seen)
                _append_schema_field(
                    attribute_list, property_key, typing.cast(GenericAlias, nested_class), property_val, schema
                )
                nested_types[property_key] = nested_class
            else:
                # For untyped dict
                _append_schema_field(attribute_list, property_key, dict, property_val, schema)  # type: ignore
        elif property_type == "enum":
            _append_schema_field(attribute_list, property_key, str, property_val, schema)
        # Handle int, float, bool or str
        else:
            _append_schema_field(
                attribute_list, property_key, _get_element_type(property_val, schema, seen), property_val, schema
            )
    return attribute_list, nested_types


class TypeEngine(typing.Generic[T]):
    """
    Core extensible type engine of Flyte. Use it to extend the capabilities of Flyte's type system.
    Users can implement their own `TypeTransformer` subclasses and register them with the `TypeEngine`. This allows
    special handling of user objects.
    """

    _REGISTRY: typing.ClassVar[typing.Dict[type, TypeTransformer]] = {}
    _RESTRICTED_TYPES: typing.ClassVar[typing.List[type]] = []
    _DATACLASS_TRANSFORMER: typing.ClassVar[TypeTransformer] = DataclassTransformer()
    _ENUM_TRANSFORMER: typing.ClassVar[TypeTransformer] = EnumTransformer()
    _TUPLE_TRANSFORMER: typing.ClassVar[TypeTransformer] = TupleTransformer()
    _NAMEDTUPLE_TRANSFORMER: typing.ClassVar[TypeTransformer] = NamedTupleTransformer()
    _TYPEDDICT_TRANSFORMER: typing.ClassVar[TypeTransformer] = TypedDictTransformer()
    lazy_import_lock: typing.ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def register(
        cls,
        transformer: TypeTransformer,
        additional_types: Optional[typing.List[Type]] = None,
    ):
        """
        This should be used for all types that respond with the right type annotation when you use type(...) function
        """
        types = [transformer.python_type, *(additional_types or [])]
        for t in types:
            if t in cls._REGISTRY:
                existing = cls._REGISTRY[t]
                raise ValueError(
                    f"Transformer {existing.name} for type {t} is already registered."
                    f" Cannot override with {transformer.name}"
                )
            cls._REGISTRY[t] = transformer

    @classmethod
    def register_restricted_type(
        cls,
        name: str,
        type: Type[T],
    ):
        cls._RESTRICTED_TYPES.append(type)
        cls.register(RestrictedTypeTransformer(name, type))  # type: ignore

    @classmethod
    def register_additional_type(cls, transformer: TypeTransformer[T], additional_type: Type[T], override=False):
        if additional_type not in cls._REGISTRY or override:
            cls._REGISTRY[additional_type] = transformer

    @classmethod
    def _get_transformer(cls, python_type: Type) -> Optional[TypeTransformer[T]]:
        cls.lazy_import_transformers()
        if is_annotated(python_type):
            args = get_args(python_type)
            for annotation in args:
                if isinstance(annotation, TypeTransformer):
                    return annotation
            return cls.get_transformer(args[0])

        if inspect.isclass(python_type) and issubclass(python_type, enum.Enum):
            # Special case: prevent that for a type `FooEnum(str, Enum)`, the str transformer is used.
            return cls._ENUM_TRANSFORMER

        # Special handling for NamedTuple types (isinstance checks don't work for NamedTuple)
        if _is_named_tuple(python_type):
            return cls._NAMEDTUPLE_TRANSFORMER

        # Special handling for typed tuple types like tuple[int, str]
        if _is_typed_tuple(python_type):
            return cls._TUPLE_TRANSFORMER

        # Special handling for TypedDict types
        if _is_typed_dict(python_type):
            return cls._TYPEDDICT_TRANSFORMER

        if hasattr(python_type, "__origin__"):
            # If the type is a generic type, we should check the origin type. But consider the case like Iterator[JSON]
            # or List[int] has been specifically registered; we should check for the entire type.
            # The challenge is for StructuredDataset, example List[StructuredDataset] the column names is an OrderedDict
            # are not hashable, thus looking up this type is not possible.
            # In such as case, we will have to skip the "type" lookup and use the origin type only
            try:
                if python_type in cls._REGISTRY:
                    return cls._REGISTRY[python_type]
            except TypeError:
                pass
            if python_type.__origin__ in cls._REGISTRY:
                return cls._REGISTRY[cast(type, python_type.__origin__)]

        if python_type is list:
            # Generic list, defaults to pickle
            return None

        # Handling UnionType specially - PEP 604
        import types

        if isinstance(python_type, types.UnionType):
            return cls._REGISTRY[types.UnionType]

        if python_type in cls._REGISTRY:
            return cls._REGISTRY[python_type]

        return None

    @classmethod
    def get_transformer(cls, python_type: Type) -> TypeTransformer:
        """
        Implements a recursive search for the transformer.
        """
        v = cls._get_transformer(python_type)
        if v is not None:
            return v

        if hasattr(python_type, "__mro__"):
            class_tree = inspect.getmro(python_type)
            for t in class_tree:
                v = cls._get_transformer(t)
                if v is not None:
                    return v

        # dataclass type transformer is left for last to give users a chance to register a type transformer
        # to handle dataclass-like objects as part of the mro evaluation.
        #
        # NB: keep in mind that there are no compatibility guarantees between these user-defined dataclass transformers
        # and the flytekit one. This incompatibility is *not* a new behavior introduced by the recent type engine
        # refactor (https://github.com/flyteorg/flytekit/pull/2815), but it is worth calling out explicitly as a known
        # limitation nonetheless.
        # A parameterized dataclass (Choice[Intent]) is a generic alias rather than a
        # class, so it reaches here having failed every check above. Without this it
        # would fall through to pickle, silently, for a type Flyte can carry properly.
        if dataclasses.is_dataclass(_dataclass_class(python_type)):
            return cls._DATACLASS_TRANSFORMER

        display_pickle_warning(str(python_type))
        from flyte.types._pickle import FlytePickleTransformer

        return FlytePickleTransformer()

    @classmethod
    def lazy_import_transformers(cls):
        """
        Only load the transformers if needed.
        """
        with cls.lazy_import_lock:
            # Avoid a race condition where concurrent threads may exit lazy_import_transformers before the transformers
            # have been imported. This could be implemented without a lock if you assume python assignments are atomic
            # and re-registering transformers is acceptable, but I decided to play it safe.
            # The dataframe engine is only needed if something dataframe-shaped can
            # appear: its module was imported (any DataFrame annotation does that,
            # which also registers it), or a library it has built-in handlers for
            # was. Plugin-provided dataframe types (polars, spark, snowflake,
            # bigquery…) need no check here: registering a handler imports
            # DataFrameTransformerEngine, and the plugins' "flyte.plugins.types"
            # entry points are loaded just below. Otherwise skip the engine's
            # ~0.2s import on the task-start path.
            from flyte._utils.lazy_module import is_imported

            if is_imported("flyte.io._dataframe") or is_imported("pandas") or is_imported("pyarrow"):
                from flyte.io._dataframe import lazy_import_dataframe_handler

                # todo: bring in extras transformers (pytorch, etc.)
                lazy_import_dataframe_handler()

            # Load type-transformer plugins registered under "flyte.plugins.types" before any transformer lookup.
            # Task modules are often imported (decorators run) before flyte.initialize() / init_in_cluster(), so
            # relying on init alone yields incorrect FlytePickle fallback + warnings for plugin types.
            from flyte.types import _load_custom_type_transformers

            _load_custom_type_transformers()

    @classmethod
    def to_literal_type(cls, python_type: Type[T]) -> LiteralType:
        """
        Converts a python type into a flyte specific `LiteralType`
        """
        transformer = cls.get_transformer(python_type)
        res = transformer.get_literal_type(python_type)
        if is_annotated(python_type):
            res = _apply_pydantic_field_schema(res, python_type)
        return res

    @classmethod
    def to_literal_checks(cls, python_val: typing.Any, python_type: Type[T], expected: LiteralType):
        # Check for untyped tuples - typed tuples and NamedTuples are now supported
        if isinstance(python_val, tuple):
            # Allow typed tuples and NamedTuples
            if not (_is_typed_tuple(python_type) or _is_named_tuple(python_type)):
                raise AssertionError(
                    "Untyped tuples are not a supported type for individual values in Flyte - got a tuple -"
                    f" {python_val}. Use a typed tuple like tuple[int, str] or a NamedTuple instead."
                    " If using named tuple in an inner task, please de-reference the"
                    " actual attribute that you want to use. For example, in NamedTuple('OP', x=int) then"
                    " return v.x, instead of v, even if this has a single element"
                )
        if (
            (python_val is None and python_type is not type(None))
            and expected
            and expected.union_type is None
            and python_type is not Any
        ):
            raise TypeTransformerFailedError(f"Python value cannot be None, expected {python_type}/{expected}")

    @classmethod
    async def to_literal(
        cls, python_val: typing.Any, python_type: Type[T], expected: types_pb2.LiteralType
    ) -> literals_pb2.Literal:
        if isinstance(python_val, flyte.artifacts._wrapper.ArtifactWrapper):
            python_val = python_val._obj
        transformer = cls.get_transformer(python_type)

        if transformer.type_assertions_enabled:
            transformer.assert_type(python_type, python_val)

        lv = await transformer.to_literal(python_val, python_type, expected)

        modify_literal_uris(lv)
        return lv

    @classmethod
    async def unwrap_offloaded_literal(cls, lv: literals_pb2.Literal) -> literals_pb2.Literal:
        if not lv.HasField("offloaded_metadata"):
            return lv

        literal_local_file = storage.get_random_local_path()
        assert lv.offloaded_metadata.uri, "missing offloaded uri"
        await storage.get(lv.offloaded_metadata.uri, str(literal_local_file))
        input_proto = load_proto_from_file(literals_pb2.Literal, literal_local_file)
        return input_proto

    @classmethod
    async def to_python_value(cls, lv: Literal, expected_python_type: Type) -> typing.Any:
        """
        Converts a Literal value with an expected python type into a python value.
        """
        # Initiate the process of loading the offloaded literal if offloaded_metadata is set
        if lv.HasField("offloaded_metadata"):
            lv = await cls.unwrap_offloaded_literal(lv)

        transformer = cls.get_transformer(expected_python_type)
        res = await transformer.to_python_value(lv, expected_python_type)
        return res

    @classmethod
    def to_html(cls, python_val: typing.Any, expected_python_type: Type[typing.Any]) -> str:
        transformer = cls.get_transformer(expected_python_type)
        if is_annotated(expected_python_type):
            expected_python_type, *annotate_args = get_args(expected_python_type)
            from flyte.types._renderer import Renderable

            for arg in annotate_args:
                if isinstance(arg, Renderable):
                    return arg.to_html(python_val)
        return transformer.to_html(python_val, expected_python_type)

    @classmethod
    def named_tuple_to_variable_map(cls, t: typing.NamedTuple) -> interface_pb2.VariableMap:
        """
        Converts a python-native `NamedTuple` to a flyte-specific VariableMap of named literals.
        """
        variables = []
        for idx, (var_name, var_type) in enumerate(t.__annotations__.items()):
            literal_type = cls.to_literal_type(var_type)
            variables.append(
                interface_pb2.VariableEntry(
                    key=var_name, value=interface_pb2.Variable(type=literal_type, description=f"{idx}")
                )
            )
        return interface_pb2.VariableMap(variables=variables)

    @classmethod
    async def literal_map_to_kwargs(
        cls,
        lm: LiteralMap,
        python_types: typing.Optional[typing.Dict[str, type]] = None,
        literal_types: typing.Optional[typing.Dict[str, interface_pb2.Variable]] = None,
    ) -> typing.Dict[str, typing.Any]:
        """
        Given a `LiteralMap` (usually an input into a task - intermediate), convert to kwargs for the task
        """
        if python_types is None and literal_types is None:
            raise ValueError("At least one of python_types or literal_types must be provided")

        if literal_types:
            python_interface_inputs: dict[str, Type[T]] = {
                name: TypeEngine.guess_python_type(lt.type) for name, lt in literal_types.items()
            }
        else:
            python_interface_inputs = python_types  # type: ignore

        if not python_interface_inputs or len(python_interface_inputs) == 0:
            return {}

        if len(lm.literals) > len(python_interface_inputs):
            raise ValueError(
                f"Received more input values {len(lm.literals)}"
                f" than allowed by the input spec {len(python_interface_inputs)}"
            )
        # Create tasks for converting each kwarg
        tasks = {}
        for k in lm.literals:
            tasks[k] = asyncio.create_task(TypeEngine.to_python_value(lm.literals[k], python_interface_inputs[k]))

        # Gather all tasks, returning exceptions instead of raising them
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)

        # Check for exceptions and raise with specific kwarg name
        kwargs = {}
        for (key, task), result in zip(tasks.items(), results):
            if isinstance(result, Exception):
                raise TypeTransformerFailedError(
                    f"Error converting input '{key}':\n"
                    f"Literal value: {lm.literals[key]}\n"
                    f"Expected Python type: {python_interface_inputs[key]}\n"
                    f"Exception: {result}"
                ) from result
            kwargs[key] = result

        return kwargs

    @classmethod
    async def dict_to_literal_map(
        cls,
        d: typing.Dict[str, typing.Any],
        type_hints: Optional[typing.Dict[str, type]] = None,
    ) -> LiteralMap:
        """
        Given a dictionary mapping string keys to python values and a dictionary containing guessed types for such
        string keys,
        convert to a LiteralMap.
        """
        type_hints = type_hints or {}
        literal_map = {}
        for k, v in d.items():
            # The guessed type takes precedence over the type returned by the python runtime. This is needed
            # to account for the type erasure that happens in the case of built-in collection containers, such as
            # `list` and `dict`.
            python_type = type_hints.get(k, type(v))
            literal_map[k] = asyncio.create_task(
                TypeEngine.to_literal(
                    python_val=v,
                    python_type=python_type,
                    expected=TypeEngine.to_literal_type(python_type),
                )
            )
        await asyncio.gather(*literal_map.values(), return_exceptions=True)
        for idx, (k, v) in enumerate(literal_map.items()):
            if literal_map[k].exception() is not None:
                python_type = type_hints.get(k, type(d[k]))
                e: BaseException = literal_map[k].exception()  # type: ignore
                if isinstance(e, TypeError):
                    raise TypeError(
                        f"Type conversion failed for variable '{k}'.\n"
                        f"Expected type: {python_type}\n"
                        f"Actual type: {type(d[k])}\n"
                        f"Value received: {d[k]!r}\n"
                        f"Reason: {e}"
                    ) from e
                else:
                    raise e
            literal_map[k] = v.result()

        return LiteralMap(literals=literal_map)

    @classmethod
    def get_available_transformers(cls) -> typing.KeysView[Type]:
        """
        Returns all python types for which transformers are available
        """
        return cls._REGISTRY.keys()

    @classmethod
    def guess_python_types(
        cls, flyte_variable_list: typing.Sequence[interface_pb2.VariableEntry]
    ) -> typing.Dict[str, Type[Any]]:
        """
        Transforms a list of flyte-specific `VariableEntry` objects to a dictionary of regular python values.
        """
        python_types = {}
        for entry in flyte_variable_list:
            python_types[entry.key] = cls.guess_python_type(entry.value.type)
        return python_types

    @staticmethod
    def _ensure_io_transformers(flyte_type: LiteralType) -> None:
        """
        Registers the `flyte.io` transformers that `flyte_type` needs.

        They register on import, and a process that only fetches a deployed task may never have imported them.
        """
        kind = flyte_type.WhichOneof("type")
        if kind == "blob":
            import flyte.io
        elif kind == "structured_dataset_type":
            import flyte.io._dataframe  # noqa: F401

    @classmethod
    def guess_python_type(cls, flyte_type: LiteralType) -> Type[T]:
        """
        Transforms a flyte-specific `LiteralType` to a regular python value.
        """
        cls._ensure_io_transformers(flyte_type)

        # A structure tag names the transformer that produced this literal type. Try that transformer first so a
        # broader one registered earlier (e.g. File accepts any single blob) can't claim it; if it isn't registered
        # in this process, fall through to the loop below.
        tag = flyte_type.structure.tag if flyte_type.HasField("structure") else ""
        if tag:
            for transformer in cls._REGISTRY.values():
                if transformer.name == tag:
                    try:
                        return transformer.guess_python_type(flyte_type)
                    except ValueError:
                        break

        for _, transformer in cls._REGISTRY.items():
            try:
                return transformer.guess_python_type(flyte_type)
            except ValueError:
                # Skipping transformer
                continue

        # Try TupleTransformer before DataclassTransformer since tuples are serialized
        # as Pydantic models with "TupleWrapper_" prefix in the schema title
        if cls._TUPLE_TRANSFORMER is not None:
            try:
                return cls._TUPLE_TRANSFORMER.guess_python_type(flyte_type)
            except ValueError:
                logger.debug(f"Skipping transformer {cls._TUPLE_TRANSFORMER.name} for {flyte_type}")

        # Try NamedTupleTransformer before DataclassTransformer since NamedTuples are serialized
        # as Pydantic models with "NamedTupleWrapper_" prefix in the schema title
        if cls._NAMEDTUPLE_TRANSFORMER is not None:
            try:
                return cls._NAMEDTUPLE_TRANSFORMER.guess_python_type(flyte_type)
            except ValueError:
                logger.debug(f"Skipping transformer {cls._NAMEDTUPLE_TRANSFORMER.name} for {flyte_type}")

        # Try TypedDictTransformer before DataclassTransformer since TypedDicts are serialized
        # as Pydantic models with "TypedDictWrapper_" prefix in the schema title
        if cls._TYPEDDICT_TRANSFORMER is not None:
            try:
                return cls._TYPEDDICT_TRANSFORMER.guess_python_type(flyte_type)
            except ValueError:
                logger.debug(f"Skipping transformer {cls._TYPEDDICT_TRANSFORMER.name} for {flyte_type}")

        # Because the dataclass transformer is handled explicitly in the get_transformer code, we have to handle it
        # separately here too.
        try:
            return cls._DATACLASS_TRANSFORMER.guess_python_type(literal_type=flyte_type)
        except ValueError:
            logger.debug(f"Skipping transformer {cls._DATACLASS_TRANSFORMER.name} for {flyte_type}")
        raise ValueError(f"No transformers could reverse Flyte literal type {flyte_type}")


class ListTransformer(TypeTransformer[T]):
    """
    Transformer that handles a univariate typing.List[T]
    """

    def __init__(self):
        super().__init__("Typed List", list)

    @staticmethod
    def get_sub_type(t: Type[T]) -> Type[T]:
        """
        Return the generic Type T of the List
        """
        if (sub_type := ListTransformer.get_sub_type_or_none(t)) is not None:
            return sub_type

        raise ValueError("Only generic univariate typing.List[T] type is supported.")

    @staticmethod
    def get_sub_type_or_none(t: Type[T]) -> Optional[Type[T]]:
        """
        Return the generic Type T of the List, or None if the generic type cannot be inferred
        """
        if hasattr(t, "__origin__"):
            # Handle annotation on list generic, eg:
            # Annotated[typing.List[int], 'foo']
            if is_annotated(t):
                return ListTransformer.get_sub_type(get_args(t)[0])

            if getattr(t, "__origin__") is list and hasattr(t, "__args__"):
                return getattr(t, "__args__")[0]

        return None

    def get_literal_type(self, t: Type[T]) -> types_pb2.LiteralType:
        """
        Only univariate Lists are supported in Flyte
        """
        try:
            sub_type = TypeEngine.to_literal_type(self.get_sub_type(t))
            return types_pb2.LiteralType(collection_type=sub_type)
        except Exception as e:
            raise ValueError(f"Type of Generic List type is not supported, {e}")

    async def to_literal(self, python_val: T, python_type: Type[T], expected: LiteralType) -> Literal:
        if not isinstance(python_val, list):
            raise TypeTransformerFailedError("Expected a list")

        t = self.get_sub_type(python_type)
        lit_list = [TypeEngine.to_literal(x, t, expected.collection_type) for x in python_val]

        lit_list = await _run_coros_in_chunks(lit_list, batch_size=_TYPE_ENGINE_COROS_BATCH_SIZE)

        return Literal(collection=LiteralCollection(literals=lit_list))

    async def to_python_value(  # type: ignore
        self, lv: Literal, expected_python_type: Type[T]
    ) -> typing.Optional[typing.List[T]]:
        if lv and lv.HasField("scalar") and lv.scalar.HasField("binary"):
            return self.from_binary_idl(lv.scalar.binary, expected_python_type)  # type: ignore

        # Note: this must be an explicit HasField check. Accessing `lv.collection` on a
        # non-collection Literal returns a default-empty sub-message rather than raising,
        # so a scalar literal would otherwise decode to [] instead of failing.
        if not lv.HasField("collection"):
            raise TypeTransformerFailedError(
                (
                    f"The expected python type is '{expected_python_type}' but the received Flyte literal value "
                    f"is not a collection (Flyte's representation of Python lists)."
                )
            )

        lits = lv.collection.literals

        st = self.get_sub_type(expected_python_type)
        result = [TypeEngine.to_python_value(x, st) for x in lits]
        result = await _run_coros_in_chunks(result, batch_size=_TYPE_ENGINE_COROS_BATCH_SIZE)
        return result  # type: ignore  # should be a list, thinks its a tuple

    def guess_python_type(self, literal_type: types_pb2.LiteralType) -> list:  # type: ignore
        if literal_type.HasField("collection_type"):
            ct: Type = TypeEngine.guess_python_type(literal_type.collection_type)
            return typing.List[ct]  # type: ignore
        raise ValueError(f"List transformer cannot reverse {literal_type}")


@lru_cache
def display_pickle_warning(python_type: str):
    # This is a warning that is only displayed once per python type
    logger.warning(
        f"Unsupported Type {python_type} found, Flyte will default to use PickleFile as the transport. "
        f"Pickle can only be used to send objects between the exact same version of Python, "
        f"and we strongly recommend to use python type that flyte support."
    )


def _add_tag_to_type(x: types_pb2.LiteralType, tag: str) -> types_pb2.LiteralType:
    replica = types_pb2.LiteralType()
    replica.CopyFrom(x)
    replica.structure.CopyFrom(TypeStructure(tag=tag))
    return replica


def _type_essence(x: types_pb2.LiteralType) -> types_pb2.LiteralType:
    if x.HasField("metadata") or x.HasField("structure") or x.HasField("annotation"):
        x2 = types_pb2.LiteralType()
        x2.CopyFrom(x)
        x2.ClearField("metadata")
        x2.ClearField("structure")
        x2.ClearField("annotation")
        return x2
    return x


def _are_types_castable(upstream: types_pb2.LiteralType, downstream: types_pb2.LiteralType) -> bool:
    if upstream.union_type is not None:
        # for each upstream variant, there must be a compatible type downstream
        for v in upstream.union_type.variants:
            if not _are_types_castable(v, downstream):
                return False
        return True

    if downstream.union_type is not None:
        # there must be a compatible downstream type
        for v in downstream.union_type.variants:
            if _are_types_castable(upstream, v):
                return True

    if upstream.HasField("collection_type"):
        if not downstream.HasField("collection_type"):
            return False

        return _are_types_castable(upstream.collection_type, downstream.collection_type)

    if upstream.HasField("map_value_type"):
        if not downstream.HasField("map_value_type"):
            return False

        return _are_types_castable(upstream.map_value_type, downstream.map_value_type)

    # TODO: Structured dataset type matching requires that downstream structured datasets
    # are a strict sub-set of the upstream structured dataset.
    if upstream.HasField("structured_dataset_type"):
        if not downstream.HasField("structured_dataset_type"):
            return False

        usdt = upstream.structured_dataset_type
        dsdt = downstream.structured_dataset_type

        if usdt.format != dsdt.format:
            return False

        if usdt.external_schema_type != dsdt.external_schema_type:
            return False

        if usdt.external_schema_bytes != dsdt.external_schema_bytes:
            return False

        ucols = usdt.columns
        dcols = dsdt.columns

        if len(ucols) != len(dcols):
            return False

        for u, d in zip(ucols, dcols):
            if u.name != d.name:
                return False

            if not _are_types_castable(u.literal_type, d.literal_type):
                return False

        return True

    if upstream.HasField("union_type") and upstream.union_type is not None:
        # for each upstream variant, there must be a compatible type downstream
        for v in upstream.union_type.variants:
            if not _are_types_castable(v, downstream):
                return False
        return True

    if downstream.HasField("union_type"):
        # there must be a compatible downstream type
        for v in downstream.union_type.variants:
            if _are_types_castable(upstream, v):
                return True

    if upstream.HasField("enum_type"):
        # enums are castable to string
        if downstream.simple == SimpleType.STRING:
            return True

    if _type_essence(upstream) == _type_essence(downstream):
        return True

    return False


def _is_union_type(t):
    """Returns True if t is a Union type."""
    import types

    return t is typing.Union or get_origin(t) is typing.Union or isinstance(t, types.UnionType)


class UnionTransformer(TypeTransformer[T]):
    """
    Transformer that handles a typing.Union[T1, T2, ...]
    """

    def __init__(self):
        super().__init__("Typed Union", cast(Type[T], typing.Union))

    @staticmethod
    def is_optional_type(t: Type[Any]) -> bool:
        return _is_union_type(t) and type(None) in get_args(t)

    @staticmethod
    def get_sub_type_in_optional(t: Type[T]) -> Type[T]:
        """
        Return the generic Type T of the Optional type
        """
        return get_args(t)[0]

    def assert_type(self, t: Type[T], v: T):
        python_type = get_underlying_type(t)
        if _is_union_type(python_type):
            for sub_type in get_args(python_type):
                if sub_type == typing.Any:
                    # this is an edge case
                    return
                try:
                    sub_trans: TypeTransformer = TypeEngine.get_transformer(sub_type)
                    if sub_trans.type_assertions_enabled:
                        sub_trans.assert_type(sub_type, v)
                        return
                    else:
                        return
                except TypeTransformerFailedError:
                    continue
                except TypeError:
                    continue
            raise TypeTransformerFailedError(f"Value {v} is not of type {t}")

    def get_literal_type(self, t: Type[T]) -> types_pb2.LiteralType:
        t = get_underlying_type(t)

        try:
            trans: typing.List[typing.Tuple[TypeTransformer, typing.Any]] = [
                (TypeEngine.get_transformer(x), x) for x in get_args(t)
            ]
            # must go through TypeEngine.to_literal_type instead of trans.get_literal_type
            # to handle Annotated
            variants = [_add_tag_to_type(TypeEngine.to_literal_type(x), t.name) for (t, x) in trans]
            return types_pb2.LiteralType(union_type=UnionType(variants=variants))
        except Exception as e:
            raise ValueError(f"Type of Generic Union type is not supported, {e}")

    async def to_literal(
        self, python_val: T, python_type: Type[T], expected: types_pb2.LiteralType
    ) -> literals_pb2.Literal:
        python_type = get_underlying_type(python_type)
        inferred_type = type(python_val)
        subtypes = get_args(python_type)

        if inferred_type in subtypes:
            # If the Python value's type matches one of the types in the Union,
            # always use the transformer associated with that specific type.
            transformer = TypeEngine.get_transformer(inferred_type)
            res = await transformer.to_literal(
                python_val, inferred_type, expected.union_type.variants[subtypes.index(inferred_type)]
            )
            res_type = _add_tag_to_type(transformer.get_literal_type(inferred_type), transformer.name)
            return Literal(scalar=Scalar(union=Union(value=res, type=res_type)))

        potential_types = []
        found_res = False
        is_ambiguous = False
        res = None
        res_type = None
        t = None
        for i in range(len(subtypes)):
            try:
                t = subtypes[i]
                trans: TypeTransformer[T] = TypeEngine.get_transformer(t)
                attempt = trans.to_literal(python_val, t, expected.union_type.variants[i])
                res = await attempt
                if found_res:
                    logger.debug(f"Current type {subtypes[i]} old res {res_type}")
                    is_ambiguous = True
                res_type = _add_tag_to_type(trans.get_literal_type(t), trans.name)
                found_res = True
                potential_types.append(t)
            except Exception as e:
                logger.debug(
                    f"UnionTransformer failed attempt to convert from {python_val} to {t} error: {e}",
                )
                continue

        if is_ambiguous:
            raise TypeError(
                f"Ambiguous choice of variant for union type.\n"
                f"Potential types: {potential_types}\n"
                "These types are structurally the same, because it's attributes have the same names and associated"
                " types."
            )

        if found_res:
            return Literal(scalar=Scalar(union=Union(value=res, type=res_type)))

        raise TypeTransformerFailedError(f"Cannot convert from {python_val} to {python_type}")

    async def to_python_value(self, lv: Literal, expected_python_type: Type[T]) -> Optional[typing.Any]:
        expected_python_type = get_underlying_type(expected_python_type)

        union_tag = None
        union_type = None
        if lv.HasField("scalar") and lv.scalar.HasField("union"):
            union_type = lv.scalar.union.type
            if union_type.HasField("structure"):
                union_tag = union_type.structure.tag

        found_res = False
        is_ambiguous = False
        cur_transformer = ""
        res = None
        res_tag = None
        # This is serial, not actually async, but should be okay since it's more reasonable for Unions.
        for v in get_args(expected_python_type):
            try:
                trans: TypeTransformer[T] = TypeEngine.get_transformer(v)
                if union_tag is not None:
                    if trans.name != union_tag:
                        continue

                    expected_literal_type = TypeEngine.to_literal_type(v)
                    if not _are_types_castable(cast(types_pb2.LiteralType, union_type), expected_literal_type):
                        continue

                    assert lv.scalar.HasField("union"), f"Literal {lv} is not a union"  # type checker

                    if lv.scalar.HasField("binary"):
                        res = await trans.to_python_value(lv, v)
                    else:
                        res = await trans.to_python_value(lv.scalar.union.value, v)

                    if found_res:
                        is_ambiguous = True
                        cur_transformer = trans.name
                        break
                else:
                    res = await trans.to_python_value(lv, v)
                    if found_res:
                        is_ambiguous = True
                        cur_transformer = trans.name
                        break
                res_tag = trans.name
                found_res = True
            except Exception as e:
                logger.debug(f"Failed to convert from {lv} to {v} with error: {e}")

        if is_ambiguous:
            raise TypeError(
                f"Ambiguous choice of variant for union type. Both {res_tag} and {cur_transformer} transformers match"
            )

        if found_res:
            return res

        raise TypeError(f"Cannot convert from {lv} to {expected_python_type} (using tag {union_tag})")

    def guess_python_type(self, literal_type: LiteralType) -> Type[T]:
        if literal_type.HasField("union_type"):
            return typing.Union[tuple(TypeEngine.guess_python_type(v) for v in literal_type.union_type.variants)]  # type: ignore

        raise ValueError(f"Union transformer cannot reverse {literal_type}")


class DictTransformer(TypeTransformer[dict]):
    """
    Transformer that transforms an univariate dictionary Dict[str, T] to a Literal Map or
    transforms an untyped dictionary to a Binary Scalar Literal with a Struct Literal Type.
    """

    def __init__(self):
        super().__init__("Typed Dict", dict)

    @staticmethod
    def extract_types(t: Optional[Type[dict]]) -> typing.Tuple:
        if t is None:
            return None, None

        # Get the origin and type arguments.
        _origin = get_origin(t)
        _args = get_args(t)

        # If not annotated or dict, return None, None.
        if _origin is None:
            return None, None

        # If this is something like Annotated[dict[int, str], FlyteAnnotation("abc")],
        # we need to check if there's a FlyteAnnotation in the metadata.
        if _origin is Annotated:
            # This case should never happen since Python's typing system requires at least two arguments
            # for Annotated[...] - a type and an annotation. Including this check for completeness.
            if not _args:
                return None, None

            first_arg = _args[0]
            # Recursively process the first argument if it's Annotated (or dict).
            return DictTransformer.extract_types(first_arg)

        # If the origin is dict, return the type arguments if they exist.
        if _origin is dict:
            # _args can be ().
            if _args is not None:
                return _args  # type: ignore

        # Otherwise, we do not support this type in extract_types.
        raise ValueError(f"Trying to extract dictionary type information from a non-dict type {t}")

    @staticmethod
    async def dict_to_binary_literal(v: dict, python_type: Type[dict], allow_pickle: bool) -> Literal:
        """
        Converts a Python dictionary to a Flyte-specific `Literal` using MessagePack encoding.
        Falls back to Pickle if encoding fails and `allow_pickle` is True.
        """
        from flyte.types._pickle import FlytePickle

        try:
            # Handle dictionaries with non-string keys (e.g., Dict[int, Type])
            encoder = MessagePackEncoder(python_type)
            msgpack_bytes = encoder.encode(v)
            return Literal(scalar=Scalar(binary=Binary(value=msgpack_bytes, tag=MESSAGEPACK)))
        except TypeError as e:
            if allow_pickle:
                remote_path = await FlytePickle.to_pickle(v)
                return Literal(
                    scalar=Scalar(generic=_json_format.Parse(json.dumps({"pickle_file": remote_path}), _Struct())),
                    metadata={"format": "pickle"},
                )
            raise TypeTransformerFailedError(f"Cannot convert `{v}` to Flyte Literal.\nError Message: {e}")

    @staticmethod
    def is_pickle(python_type: Type[dict]) -> bool:
        _origin = get_origin(python_type)
        metadata: typing.Tuple = ()
        if _origin is Annotated:
            metadata = get_args(python_type)[1:]

        for each_metadata in metadata:
            if isinstance(each_metadata, OrderedDict):
                allow_pickle = each_metadata.get("allow_pickle", False)
                return allow_pickle

        return False

    def get_literal_type(self, t: Type[dict]) -> LiteralType:
        """
        Transforms a native python dictionary to a flyte-specific `LiteralType`
        """
        tp = DictTransformer.extract_types(t)

        if tp:
            if tp[0] is str:
                try:
                    sub_type = TypeEngine.to_literal_type(cast(type, tp[1]))
                    return types_pb2.LiteralType(map_value_type=sub_type)
                except Exception as e:
                    raise ValueError(f"Type of Generic List type is not supported, {e}")
        return types_pb2.LiteralType(
            simple=types_pb2.SimpleType.STRUCT,
            annotation=TypeAnnotation(annotations={CACHE_KEY_METADATA: {SERIALIZATION_FORMAT: MESSAGEPACK}}),
        )

    async def to_literal(self, python_val: typing.Any, python_type: Type[dict], expected: LiteralType) -> Literal:
        if type(python_val) is not dict:
            raise TypeTransformerFailedError("Expected a dict")

        allow_pickle = False

        if get_origin(python_type) is Annotated:
            allow_pickle = DictTransformer.is_pickle(python_type)

        if expected and expected.HasField("simple") and expected.simple == SimpleType.STRUCT:
            return await self.dict_to_binary_literal(python_val, python_type, allow_pickle)

        lit_map: Dict[str, Any] = {}
        for k, v in python_val.items():
            if type(k) is not str:
                raise ValueError("Flyte MapType expects all keys to be strings")

            _, v_type = self.extract_types(python_type)
            lit_map[k] = TypeEngine.to_literal(v, cast(type, v_type), expected.map_value_type)
        vals = await _run_coros_in_chunks(list(lit_map.values()), batch_size=_TYPE_ENGINE_COROS_BATCH_SIZE)
        for idx, k in zip(range(len(vals)), lit_map.keys()):
            lit_map[k] = vals[idx]

        return Literal(map=LiteralMap(literals=lit_map))

    async def to_python_value(self, lv: Literal, expected_python_type: Type[dict]) -> dict:
        if lv and lv.HasField("scalar") and lv.scalar.HasField("binary"):
            return self.from_binary_idl(lv.scalar.binary, expected_python_type)  # type: ignore

        if lv and lv.HasField("map"):
            tp = DictTransformer.extract_types(expected_python_type)

            if tp is None or len(tp) == 0 or tp[0] is None:
                raise TypeError(
                    "TypeMismatch: Cannot convert to python dictionary from Flyte Literal Dictionary as the given "
                    "dictionary does not have sub-type hints or they do not match with the originating dictionary "
                    "source. Flyte does not currently support implicit conversions"
                )
            if tp[0] is not str:
                raise TypeError("TypeMismatch. Destination dictionary does not accept 'str' key")
            py_map = {}
            for k, v in lv.map.literals.items():
                py_map[k] = TypeEngine.to_python_value(v, cast(Type, tp[1]))

            vals = await _run_coros_in_chunks(list(py_map.values()), batch_size=_TYPE_ENGINE_COROS_BATCH_SIZE)
            for idx, k in zip(range(len(vals)), py_map.keys()):
                py_map[k] = vals[idx]

            return py_map

        # for empty generic we have to explicitly test for lv.scalar.generic is not None as empty dict
        # evaluates to false
        # pr: han-ru is this part still necessary?
        if lv and lv.HasField("scalar") and lv.scalar.HasField("generic"):
            if lv.metadata and lv.metadata.get("format", None) == "pickle":
                from flyte.types._pickle import FlytePickle

                uri = json.loads(_json_format.MessageToJson(lv.scalar.generic)).get("pickle_file")
                return await FlytePickle.from_pickle(uri)

            try:
                """
                Handles the case where Flyte Console provides input as a protobuf struct.
                When resolving an attribute like 'dc.dict_int_ff', FlytePropeller retrieves a dictionary.
                Mashumaro's decoder can convert this dictionary to the expected Python object if the correct type
                 is provided.
                Since Flyte Types handle their own deserialization, the dictionary is automatically converted to
                 the expected Python object.

                Example Code:
                @dataclass
                class DC:
                    dict_int_ff: Dict[int, FlyteFile]

                @workflow
                def wf(dc: DC):
                    t_ff(dc.dict_int_ff)

                Life Cycle:
                json str            -> protobuf struct         -> resolved protobuf struct   -> dictionary
                             -> expected Python object
                (console user input)   (console output)           (propeller)
                                  (flytekit dict transformer)  (mashumaro decoder)

                Related PR:
                - Title: Override Dataclass Serialization/Deserialization Behavior for FlyteTypes via Mashumaro
                - Link: https://github.com/flyteorg/flytekit/pull/2554
                - Title: Binary IDL With MessagePack
                - Link: https://github.com/flyteorg/flytekit/pull/2760
                """

                dict_obj = json.loads(_json_format.MessageToJson(lv.scalar.generic))
                msgpack_bytes = msgpack.dumps(dict_obj)

                try:
                    decoder = self._msgpack_decoder[expected_python_type]
                except KeyError:
                    decoder = MessagePackDecoder(expected_python_type, pre_decoder_func=_default_msgpack_decoder)
                    self._msgpack_decoder[expected_python_type] = decoder

                return decoder.decode(msgpack_bytes)
            except TypeError:
                raise TypeTransformerFailedError(f"Cannot convert from {lv} to {expected_python_type}")

        raise TypeTransformerFailedError(f"Cannot convert from {lv} to {expected_python_type}")

    def guess_python_type(self, literal_type: LiteralType) -> Union[Type[dict], typing.Dict[Type, Type]]:
        if literal_type.HasField("map_value_type"):
            mt: typing.Type = TypeEngine.guess_python_type(literal_type.map_value_type)
            return typing.Dict[str, mt]  # type: ignore

        if literal_type.simple == SimpleType.STRUCT:
            if not literal_type.HasField("metadata"):
                return dict  # type: ignore

        raise ValueError(f"Dictionary transformer cannot reverse {literal_type}")


def convert_mashumaro_json_schema_to_python_class(
    schema: dict, schema_name: typing.Any, seen: _RefPath = frozenset()
) -> Type[T]:
    """
    Generate a model class based on the provided JSON Schema

    Args:
        schema: dict representing valid JSON schema
        schema_name: dataclass name of return type
        seen: the `$defs` entries on the current resolution path; a model met again there is kept as a plain dict
    """

    path = _enter_model_def(schema, schema_name, seen)
    if path is None:
        # A back-reference to a model still being built: its value is kept as a plain dict.
        return cast(Type[T], dict)
    attribute_list, nested_types = generate_attribute_list_from_dataclass_json_mixin(schema, schema_name, path)
    cls = dataclasses.make_dataclass(schema_name, attribute_list)

    # Wrap __init__ to convert dict inputs to nested types
    if nested_types:
        # Store the original __init__ from the class's __dict__ to avoid mypy error
        original_init = cls.__dict__["__init__"]

        def __init__(self, *args, **kwargs):  # type: ignore[misc]
            # Convert dict values to nested types before calling original __init__
            for field_name, descriptor in nested_types.items():
                if field_name not in kwargs:
                    continue
                value = kwargs[field_name]
                if not isinstance(value, dict):
                    continue
                if isinstance(descriptor, _DiscriminatedUnion):
                    disc_property = descriptor.discriminator_property
                    # Preferred path: dispatch using the schema-declared discriminator.
                    # This is unambiguous even when two variants share fields.
                    if disc_property is not None and descriptor.mapping:
                        if disc_property not in value:
                            raise ValueError(
                                f"Cannot construct field {field_name!r} from discriminated union: "
                                f"input is missing the discriminator property {disc_property!r}. "
                                f"Expected one of {sorted(descriptor.mapping.keys())!r}."
                            )
                        raw_disc_value = value[disc_property]
                        lookup_value = _normalize_discriminator_value(raw_disc_value)
                        target_cls = descriptor.mapping.get(lookup_value)
                        if target_cls is None:
                            raise ValueError(
                                f"Cannot construct field {field_name!r} from discriminated union: "
                                f"discriminator value {raw_disc_value!r} for property {disc_property!r} "
                                f"does not match any known variant. Expected one of "
                                f"{sorted(descriptor.mapping.keys())!r}."
                            )
                        kwargs[field_name] = target_cls(**value)
                    else:
                        # No usable discriminator: only dispatch when exactly one variant's
                        # fields accept the input dict, so we never silently pick the wrong
                        # variant for two models that share fields.
                        matched_cls = _select_unambiguous_variant(descriptor.variants, value)
                        if matched_cls is None:
                            variant_names = [c.__name__ for c in descriptor.variants]
                            raise ValueError(
                                f"Cannot construct field {field_name!r} from union: input dict is "
                                f"ambiguous (or matches no variant) across {variant_names!r} and no "
                                f"discriminator is available. Provide a discriminator field or pass "
                                f"the variant instance directly."
                            )
                        kwargs[field_name] = matched_cls(**value)
                else:
                    kwargs[field_name] = descriptor(**value)
            original_init(self, *args, **kwargs)

        cls.__init__ = __init__  # type: ignore[method-assign, misc]  # ty: ignore[invalid-assignment]

    return cast(Type[T], cls)


# The value in a JSON schema doesn't always have to be a string, they can be dicts e.g. items, additionalProperties,
# anyOf, lists or bool. The old type hint was inaccurate.
# New parameter added for schema. `_get_element_type` needs to look up $defs when resolving $ref paths. Default
# - None, backward compatible.
def _get_element_type(
    element_property: typing.Union[typing.Dict[str, typing.Any], bool],
    schema: typing.Optional[typing.Dict[str, typing.Any]] = None,
    seen: _RefPath = frozenset(),
) -> Type:
    # Handle additionalProperties: true (means Dict[str, Any])
    if element_property is True:
        return typing.Any

    if not isinstance(element_property, dict):
        return typing.Any

    if (matched_type := _match_registered_type_from_schema(element_property)) is not None:
        return matched_type

    # Handle $ref for nested models and enums

    # Ensure that the element is actually a $ref and we have the entire schema to look up
    if element_property.get("$ref") and schema is not None:
        ref_name = element_property["$ref"].split("/")[-1]
        defs = schema.get("$defs", schema.get("definitions", {}))
        # Look up for ref_name in the defs defined in the schema
        if ref_name in defs:
            # Don't mutate the original schema
            ref_schema = defs[ref_name].copy()
            # Guard the nested enum elements inside containers
            if ref_schema.get("enum"):
                return str
            # Check if the $ref matches a registered custom type
            if (matched_type := _match_registered_type_from_schema(ref_schema)) is not None:
                return matched_type
            # A $ref to a non-object definition (no "properties", e.g. a named type alias
            # such as PEP 695 `type Uri = ...`) resolves to the definition's own type, not a model.
            if _is_non_object_def(ref_schema):
                return _resolve_non_object_ref(ref_name, defs, lambda d, s: _get_element_type(d, schema, s), seen)
            # if defs not in the schema, they need to be propagated into the resolved schema
            if "$defs" not in ref_schema and defs:
                ref_schema["$defs"] = defs
            # build a dataclass from the resolved schema
            return convert_mashumaro_json_schema_to_python_class(ref_schema, ref_name, seen)
        # default to str on failure. Shouldn't happen with valid pydantic schemas
        return str

    # Handle anyOf (e.g. Optional[int], Optional[Inner])
    # Early return block replacing the previous list comprehension which would fail when an anyOf reference was a $ref
    # (meaning no $type key).
    if element_property.get("anyOf"):
        # Separate non null variants. Note a $ref variant would have type None NOT null. A {"type": "null"} variant is
        # filtered out.
        variants = element_property["anyOf"]
        non_null = [v for v in variants if v.get("type") != "null"]
        # Detect if this is an Optional pattern here
        has_null = len(non_null) < len(variants)
        # This recurses on each non-null variant which would handle the $ref, nested_arrays, nested_objects...
        # anything. Several variants make a Union, as dropping any would reject values matching them on read-back.
        # Wrap it in Optional if has_null.
        if non_null:
            variant_types = tuple(_get_element_type(v, schema, seen) for v in non_null)
            inner_type = variant_types[0] if len(variant_types) == 1 else typing.Union[variant_types]  # type: ignore
            return typing.Optional[inner_type] if has_null else inner_type  # type: ignore
        # return None if all types are None
        return type(None)

    # Handle oneOf (Pydantic v2 emits this for discriminated unions,
    # e.g. Annotated[Union[A, B], Field(discriminator=...)])
    if element_property.get("oneOf"):
        variants = element_property["oneOf"]
        non_null = [v for v in variants if v.get("type") != "null"]
        has_null = len(non_null) < len(variants)
        if non_null:
            variant_types = tuple(_get_element_type(v, schema, seen) for v in non_null)
            inner_type = variant_types[0] if len(variant_types) == 1 else typing.Union[variant_types]  # type: ignore
            return typing.Optional[inner_type] if has_null else inner_type  # type: ignore
        return type(None)

    element_type = element_property.get("type", "string")
    element_format = element_property.get("format")

    if element_type == "string":
        return str
    elif element_type == "integer":
        return int
    elif element_type == "boolean":
        return bool
    elif element_type == "number":
        if element_format == "integer":
            return int
        else:
            return float
    # Recursively discover the types when an array or object element type is discovered
    elif element_type == "array":
        # A fixed-length tuple (e.g. tuple[int, str]) has per-position types in prefixItems and no items.
        if prefix_items := element_property.get("prefixItems"):
            return typing.Tuple[tuple(_get_element_type(item, schema, seen) for item in prefix_items)]  # type: ignore
        return typing.List[_get_element_type(element_property.get("items", {}), schema, seen)]  # type: ignore
    elif element_type == "object":
        if element_property.get("additionalProperties"):
            return typing.Dict[str, _get_element_type(element_property["additionalProperties"], schema, seen)]  # type: ignore
        return dict
    # Corner case - practically useless but List[None] is a legal Python type
    elif element_type == "null":
        return type(None)
    return str


def dataclass_from_dict(cls: type, src: typing.Dict[str, typing.Any]) -> typing.Any:
    """
    Utility function to construct a dataclass object from dict
    """
    field_types_lookup = {field.name: field.type for field in dataclasses.fields(cls)}

    constructor_inputs = {}
    for field_name, value in src.items():
        if dataclasses.is_dataclass(field_types_lookup[field_name]):
            constructor_inputs[field_name] = dataclass_from_dict(cast(type, field_types_lookup[field_name]), value)
        else:
            constructor_inputs[field_name] = value

    return cls(**constructor_inputs)


def strict_type_hint_matching(input_val: typing.Any, target_literal_type: LiteralType) -> typing.Type:
    """
    Try to be smarter about guessing the type of the input (and hence the transformer).
    If the literal type from the transformer for type(v), matches the literal type of the interface, then we
    can use type(). Otherwise, fall back to guess python type from the literal type.
    Raises ValueError, like in case of [1,2,3] type() will just give `list`, which won't work.
    Raises ValueError also if the transformer found for the raw type doesn't have a literal type match.
    """
    native_type = type(input_val)
    transformer: TypeTransformer = TypeEngine.get_transformer(native_type)
    inferred_literal_type = transformer.get_literal_type(native_type)
    # note: if no good match, transformer will be the pickle transformer, but type will not match unless it's the
    # pickle type so will fall back to normal guessing
    if literal_types_match(inferred_literal_type, target_literal_type):
        return type(input_val)

    raise ValueError(
        f"Transformer for {native_type} returned literal type {inferred_literal_type} "
        f"which doesn't match {target_literal_type}"
    )


def _check_and_covert_float(lv: literals_pb2.Literal) -> float:
    if lv.scalar.primitive.HasField("float_value"):
        return lv.scalar.primitive.float_value
    elif lv.scalar.primitive.HasField("integer"):
        return float(lv.scalar.primitive.integer)
    raise TypeTransformerFailedError(f"Cannot convert literal {lv} to float")


def _handle_flyte_console_float_input_to_int(lv: Literal) -> int:
    """
    Flyte Console is written by JavaScript and JavaScript has only one number type which is Number.
    Sometimes it keeps track of trailing 0s and sometimes it doesn't.
    We have to convert float to int back in the following example.

    Example Code:
    @dataclass
    class DC:
        a: int

    @workflow
    def wf(dc: DC):
        t_int(a=dc.a)

    Life Cycle:
    json str            -> protobuf struct         -> resolved float    -> float
    -> int
    (console user input)   (console output)           (propeller)          (flytekit simple transformer)
      (_handle_flyte_console_float_input_to_int)
    """
    if lv.scalar.primitive.HasField("integer"):
        return lv.scalar.primitive.integer

    if lv.scalar.primitive.HasField("float_value"):
        logger.info(f"Converting literal float {lv.scalar.primitive.float_value} to int, might have precision loss.")
        return int(lv.scalar.primitive.float_value)

    raise TypeTransformerFailedError(f"Cannot convert literal {lv} to int")


def _check_and_convert_void(lv: Literal) -> None:
    if not lv.scalar.HasField("none_type"):
        raise TypeTransformerFailedError(f"Cannot convert literal '{lv}' to None")
    return None


IntTransformer = SimpleTransformer(
    "int",
    int,
    types_pb2.LiteralType(simple=types_pb2.SimpleType.INTEGER),
    lambda x: Literal(scalar=Scalar(primitive=Primitive(integer=x))),
    _handle_flyte_console_float_input_to_int,
)


class _FloatTransformer(SimpleTransformer[float]):
    """Float transformer that also accepts an `int` and coerces it to `float`.

    A JSON/LLM integer such as `42` is a valid `float` argument, and Python itself
    treats `int` as usable wherever a `float` is expected. Coercing here — instead of
    rejecting — means a call like `issue_refund(amount_usd=42)` for a `float`-typed
    parameter is converted and the action is created, rather than failing invisibly during
    input conversion before any action node exists. This mirrors the read side
    (`_check_and_covert_float`), which already accepts an integer literal for a float.

    `bool` is excluded (it subclasses `int`) so `True` is not silently turned into
    `1.0`.
    """

    async def to_literal(
        self,
        python_val: float,
        python_type: Type[float],
        expected: Optional[LiteralType] = None,
    ) -> Literal:
        if isinstance(python_val, int) and not isinstance(python_val, bool):
            python_val = float(python_val)
        return await super().to_literal(python_val, python_type, expected)


FloatTransformer = _FloatTransformer(
    "float",
    float,
    types_pb2.LiteralType(simple=types_pb2.SimpleType.FLOAT),
    lambda x: Literal(scalar=Scalar(primitive=Primitive(float_value=x))),
    _check_and_covert_float,
)

BoolTransformer = SimpleTransformer(
    "bool",
    bool,
    types_pb2.LiteralType(simple=types_pb2.SimpleType.BOOLEAN),
    lambda x: Literal(scalar=Scalar(primitive=Primitive(boolean=x))),
    lambda x: x.scalar.primitive.boolean,
)

StrTransformer = SimpleTransformer(
    "str",
    str,
    types_pb2.LiteralType(simple=types_pb2.SimpleType.STRING),
    lambda x: Literal(scalar=Scalar(primitive=Primitive(string_value=x))),
    lambda x: x.scalar.primitive.string_value if x.scalar.primitive.HasField("string_value") else None,
)

DatetimeTransformer = SimpleTransformer(
    "datetime",
    datetime.datetime,
    types_pb2.LiteralType(simple=types_pb2.SimpleType.DATETIME),
    lambda x: Literal(scalar=Scalar(primitive=Primitive(datetime=x))),
    lambda x: (
        x.scalar.primitive.datetime.ToDatetime().replace(tzinfo=datetime.timezone.utc)
        if x.scalar.primitive.HasField("datetime")
        else None
    ),
)

TimedeltaTransformer = SimpleTransformer(
    "timedelta",
    datetime.timedelta,
    types_pb2.LiteralType(simple=types_pb2.SimpleType.DURATION),
    lambda x: Literal(scalar=Scalar(primitive=Primitive(duration=x))),
    lambda x: x.scalar.primitive.duration.ToTimedelta() if x.scalar.primitive.HasField("duration") else None,
)

DateTransformer = SimpleTransformer(
    "date",
    datetime.date,
    types_pb2.LiteralType(simple=types_pb2.SimpleType.DATETIME),
    lambda x: Literal(
        scalar=Scalar(primitive=Primitive(datetime=datetime.datetime.combine(x, datetime.time.min)))
    ),  # convert datetime to date
    lambda x: (
        x.scalar.primitive.datetime.ToDatetime().replace(tzinfo=datetime.timezone.utc).date()
        if x.scalar.primitive.HasField("datetime")
        else None
    ),
)

NoneTransformer = SimpleTransformer(
    "none",
    type(None),
    types_pb2.LiteralType(simple=types_pb2.SimpleType.NONE),
    lambda x: Literal(scalar=Scalar(none_type=Void())),
    _check_and_convert_void,
)


def _register_default_type_transformers():
    from types import UnionType

    TypeEngine.register(IntTransformer)
    TypeEngine.register(FloatTransformer)
    TypeEngine.register(StrTransformer)
    TypeEngine.register(DatetimeTransformer)
    TypeEngine.register(DateTransformer)
    TypeEngine.register(TimedeltaTransformer)
    TypeEngine.register(BoolTransformer)
    TypeEngine.register(NoneTransformer, [cast(Type, None)])
    TypeEngine.register(ListTransformer())

    if sys.version_info < (3, 14):
        TypeEngine.register(UnionTransformer(), [UnionType])
    else:
        # In Python 3.14+, types.UnionType and typing.Union are the same object.
        # UnionTransformer's python_type is already typing.Union, so only add UnionType
        # as an additional type if it's different from typing.Union.
        union_transformer = UnionTransformer()
        additional_union_types = [] if UnionType is union_transformer.python_type else [UnionType]
        TypeEngine.register(union_transformer, additional_union_types)
    TypeEngine.register(DictTransformer())
    TypeEngine.register(EnumTransformer())
    TypeEngine.register(ProtobufTransformer())
    TypeEngine.register(PydanticTransformer())


class LiteralsResolver(collections.UserDict):
    """
    LiteralsResolver is a helper class meant primarily for use with the FlyteRemote experience or any other situation
    where you might be working with LiteralMaps. This object allows the caller to specify the Python type that should
    correspond to an element of the map.
    """

    def __init__(
        self,
        literals: typing.Dict[str, Literal],
        variable_map: Optional[Dict[str, interface_pb2.Variable]] = None,
    ):
        """Wrap a map of Flyte Literals, resolving each to a Python value on access.

        Args:
            literals: A Python map of strings to Flyte Literal models.
            variable_map: This map should be basically one side (either input or output) of the Flyte
                TypedInterface model and is used to guess the Python type through the TypeEngine if a Python type is not
                specified by the user. TypeEngine guessing is flaky though, so calls to get() should specify the as_type
                parameter when possible.
        """
        super().__init__(literals)
        if literals is None:
            raise ValueError("Cannot instantiate LiteralsResolver without a map of Literals.")
        self._literals = literals
        self._variable_map = variable_map
        self._native_values: Dict[str, type] = {}
        self._type_hints: Dict[str, type] = {}

    def __str__(self) -> str:
        if self.literals:
            if len(self.literals) == len(self.native_values):
                return str(self.native_values)
            if self.native_values:
                header = "Partially converted to native values, call get(key, <type_hint>) to convert rest...\n"
                strs = []
                for key, literal in self._literals.items():
                    if key in self._native_values:
                        strs.append(f"{key}: " + str(self._native_values[key]) + "\n")
                    else:
                        lit_txt = str(self._literals[key])
                        lit_txt = textwrap.indent(lit_txt, " " * (len(key) + 2))
                        strs.append(f"{key}: \n" + lit_txt)

                return header + "{\n" + textwrap.indent("".join(strs), " " * 2) + "\n}"
            else:
                return str(self.literals)
        return "{}"

    def __repr__(self):
        return self.__str__()

    @property
    def native_values(self) -> typing.Dict[str, typing.Any]:
        return self._native_values

    @property
    def variable_map(self) -> Optional[Dict[str, interface_pb2.Variable]]:
        return self._variable_map

    @property
    def literals(self):
        return self._literals

    def update_type_hints(self, type_hints: typing.Dict[str, typing.Type]):
        self._type_hints.update(type_hints)

    def get_literal(self, key: str) -> Literal:
        if key not in self._literals:
            raise ValueError(f"Key {key} is not in the literal map")

        return self._literals[key]

    def as_python_native(self, python_interface: NativeInterface) -> typing.Any:
        """
        This should return the native Python representation, compatible with unpacking.
        This function relies on Python interface outputs being ordered correctly.

        Args:
            python_interface: Only outputs are used but easier to pass the whole interface.
        """
        if len(self.literals) == 0:
            return None

        if self.variable_map is None:
            raise AssertionError(f"Variable map is empty in literals resolver with {self.literals}")

        # Trigger get() on everything to make sure native values are present using the python interface as type hint
        for lit_key, lit in self.literals.items():
            asyncio.run(self.get(lit_key, as_type=python_interface.outputs.get(lit_key)))

        # if 1 item, then return 1 item
        if len(self.native_values) == 1:
            return next(iter(self.native_values.values()))

        # if more than 1 item, then return a tuple - can ignore naming the tuple unless it becomes a problem
        # This relies on python_interface.outputs being ordered correctly.
        res = cast(typing.Tuple[typing.Any, ...], ())
        for var_name, _ in python_interface.outputs.items():
            if var_name not in self.native_values:
                raise ValueError(f"Key {var_name} is not in the native values")

            res += (self.native_values[var_name],)

        return res

    def __getitem__(self, key: str):
        # First check to see if it's even in the literal map.
        if key not in self._literals:
            raise ValueError(f"Key {key} is not in the literal map")

        # Return the cached value if it's cached
        if key in self._native_values:
            return self._native_values[key]

        return self.get(key)

    async def get(self, attr: str, as_type: Optional[typing.Type] = None) -> typing.Any:  # type: ignore
        """
        This will get the `attr` value from the Literal map, and invoke the TypeEngine to convert it into a Python
        native value. A Python type can optionally be supplied. If successful, the native value will be cached and
        future calls will return the cached value instead.

        Args:
            attr:
            as_type:

        Returns:
            Python native value from the LiteralMap
        """
        if attr not in self._literals:
            raise AttributeError(f"Attribute {attr} not found")
        if attr in self.native_values:
            return self.native_values[attr]

        if as_type is None:
            if attr in self._type_hints:
                as_type = self._type_hints[attr]
            else:
                if self.variable_map and attr in self.variable_map:
                    try:
                        as_type = TypeEngine.guess_python_type(self.variable_map[attr].type)
                    except ValueError as e:
                        logger.error(f"Could not guess a type for Variable {self.variable_map[attr]}")
                        raise e
                else:
                    raise ValueError("as_type argument not supplied and Variable map not specified in LiteralsResolver")
        val = await TypeEngine.to_python_value(self._literals[attr], cast(Type, as_type))
        self._native_values[attr] = val
        return val


_register_default_type_transformers()


def is_annotated(t: Type) -> bool:
    return get_origin(t) is Annotated


def get_underlying_type(t: Type[T]) -> Type[T]:
    """Return the underlying type for annotated types or the type itself"""
    if is_annotated(t):
        return get_args(t)[0]
    return t


# JSON-schema keys that describe a type's *structure*. A LiteralType already fixes the structure, so pydantic
# field metadata (`Annotated[str, Field(pattern=...)]`) only ever contributes constraints and documentation on
# top of it. `default` is excluded too: whether a task input is required comes from the function signature.
_STRUCTURAL_JSON_SCHEMA_KEYS = frozenset(
    {
        "type",
        "anyOf",
        "oneOf",
        "allOf",
        "$defs",
        "$ref",
        "items",
        "prefixItems",
        "properties",
        "additionalProperties",
        "required",
        "discriminator",
        "default",
    }
)


def _is_pydantic_field_metadata(obj: typing.Any) -> bool:
    """True for the kinds of `Annotated` metadata pydantic turns into JSON-schema constraints.

    Covers `pydantic.Field(...)`, the `annotated_types` constraints (`Gt`, `MinLen`, ...), grouped
    constraints such as `pydantic.StringConstraints` and `pydantic.WithJsonSchema`.
    """
    import annotated_types
    from pydantic.fields import FieldInfo
    from pydantic.json_schema import WithJsonSchema

    return isinstance(obj, (FieldInfo, annotated_types.BaseMetadata, annotated_types.GroupedMetadata, WithJsonSchema))


def split_pydantic_field_metadata(python_type: typing.Any) -> typing.Tuple[typing.Any, typing.List[typing.Any]]:
    """Split `Annotated[X, ...]` into `X` and the pydantic field metadata attached to it.

    Non-pydantic annotations (renderers, type transformers, plain strings...) are dropped. A type that is not
    `Annotated` is returned unchanged with an empty list.
    """
    if not is_annotated(python_type):
        return python_type, []
    bare, *extras = get_args(python_type)
    return bare, [a for a in extras if _is_pydantic_field_metadata(a)]


def pydantic_field_json_schema(python_type: typing.Any) -> Dict[str, typing.Any]:
    """Return the JSON-schema keys that pydantic field metadata on `Annotated[X, ...]` adds over bare `X`.

    `Annotated[str, Field(pattern=r"^s3://", description="bucket path")]` yields
    `{"pattern": "^s3://", "description": "bucket path"}`. Pydantic itself decides how each constraint maps to
    JSON schema (`MinLen` becomes `minLength` for strings but `minItems` for lists). Structural keys and
    `default` are left out, see `_STRUCTURAL_JSON_SCHEMA_KEYS`. Types pydantic cannot build a schema for
    yield an empty dict.
    """
    bare, meta = split_pydantic_field_metadata(python_type)
    if not meta:
        return {}

    from pydantic import TypeAdapter

    try:
        bare_schema = TypeAdapter(bare).json_schema()
        annotated_schema = TypeAdapter(Annotated[(bare, *meta)]).json_schema()
    except Exception as e:  # pydantic cannot describe this type (e.g. a pandas DataFrame); nothing to add
        logger.debug(f"Skipping pydantic field metadata for {python_type}: {e}")
        return {}

    missing = object()
    return {
        k: v
        for k, v in annotated_schema.items()
        if k not in _STRUCTURAL_JSON_SCHEMA_KEYS and bare_schema.get(k, missing) != v
    }


def _apply_pydantic_field_schema(lt: LiteralType, python_type: typing.Any) -> LiteralType:
    """Record pydantic field metadata from `Annotated[X, Field(...)]` in `lt.metadata`.

    Returns a copy; transformers may hand out shared LiteralType instances. For unions the metadata is also
    applied to each non-None variant, mirroring pydantic, which attaches the constraints of
    `Annotated[Optional[str], Field(pattern=...)]` to the `str` branch.
    """
    bare, meta = split_pydantic_field_metadata(python_type)
    if not meta:
        return lt

    res = LiteralType()
    res.CopyFrom(lt)

    extra = pydantic_field_json_schema(python_type)
    if extra:
        res.metadata.update(extra)

    if res.HasField("union_type"):
        variant_types = get_args(bare)
        if len(variant_types) == len(res.union_type.variants):
            for variant_type, variant in zip(variant_types, res.union_type.variants):
                if variant_type is NoneType:
                    continue
                variant.CopyFrom(_apply_pydantic_field_schema(variant, Annotated[(variant_type, *meta)]))
                # keys already recorded on the union itself (title, description...) need not repeat per variant
                for key in extra:
                    if key in variant.metadata:
                        del variant.metadata[key]

    return res

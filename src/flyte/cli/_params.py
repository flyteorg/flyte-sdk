import dataclasses
import datetime
import enum
import importlib
import importlib.util
import json
import os
import pathlib
import re
import sys
import typing
import typing as t
from functools import lru_cache
from typing import TYPE_CHECKING, Any, get_args

import rich_click as click
from click import Context, Parameter

from flyte._logging import logger

if TYPE_CHECKING:
    from flyteidl2.core.interface_pb2 import Variable
    from flyteidl2.core.literals_pb2 import Literal
    from flyteidl2.core.types_pb2 import LiteralType

# ---------------------------------------------------


def key_value_callback(_: typing.Any, param: str, values: typing.List[str]) -> typing.Optional[typing.Dict[str, str]]:
    """
    Callback for click to parse key-value pairs.
    """
    if not values:
        return None
    result = {}
    for v in values:
        if "=" not in v:
            raise click.BadParameter(f"Expected key-value pair of the form key=value, got {v}")
        k, val = v.split("=", 1)
        result[k.strip()] = val.strip()
    return result


def labels_callback(_: typing.Any, param: str, values: typing.List[str]) -> typing.Optional[typing.Dict[str, str]]:
    """
    Callback for click to parse labels.
    """
    if not values:
        return None
    result = {}
    for v in values:
        if "=" not in v:
            result[v.strip()] = ""
        else:
            k, val = v.split("=", 1)
            result[k.strip()] = val.strip()
    return result


class DirParamType(click.ParamType):
    name = "directory path"

    def get_metavar(self, param: Parameter, ctx: Context) -> str | None:
        return "Remote Dir Path"

    def convert(
        self, value: typing.Any, param: typing.Optional[click.Parameter], ctx: typing.Optional[click.Context]
    ) -> typing.Any:
        import flyte.remote as remote
        from flyte.io import Dir
        from flyte.storage import is_remote

        # Check if we're in local mode (when run_args is available and local=True)
        run_args = getattr(ctx.obj, "run_args", None) if ctx and ctx.obj else None
        if run_args is not None and run_args.local:
            return Dir(path=value)

        if not is_remote(value):
            p = pathlib.Path(value)
            if not p.exists() or not p.is_dir():
                raise click.BadParameter(f"parameter should be a valid flytedirectory path, {value}")
            uri = remote.upload_dir(p)
            return Dir.from_existing_remote(remote_path=uri)
        return Dir.from_existing_remote(remote_path=value)


class StructuredDatasetParamType(click.ParamType):
    """
    TODO handle column types
    """

    name = "dataframe path (dir/file) (with parquet or csv)"

    def get_metavar(self, param: Parameter, ctx: Context) -> str | None:
        return "Remote or Local parquet or csv File path"

    def convert(
        self, value: typing.Any, param: typing.Optional[click.Parameter], ctx: typing.Optional[click.Context]
    ) -> typing.Any:
        import flyte.io as io
        import flyte.remote as remote
        import flyte.storage as storage

        # Check if we're in local mode (when run_args is available and local=True)
        run_args = getattr(ctx.obj, "run_args", None) if ctx and ctx.obj else None
        if run_args is not None and run_args.local:
            if storage.is_remote(value):
                format = "parquet"
                if value.endswith(".csv"):
                    format = "csv"
                return io.DataFrame.from_existing_remote(remote_path=value, format=format)
            # In local mode, create DataFrame from the file path (not upload)
            path = pathlib.Path(value)
            if not path.exists():
                raise click.BadParameter(f"Dataframe input path does not exist: {value}")
            format = "parquet"
            if path.suffix == ".csv":
                format = "csv"
            return io.DataFrame.from_existing_remote(remote_path=str(path), format=format)

        if isinstance(value, str):
            if storage.is_remote(value):
                return io.DataFrame.from_existing_remote(remote_path=value)
            path = pathlib.Path(value)
            if not path.exists():
                raise click.BadParameter(f"Dataframe input path does not exist: {value}")
            if path.is_file():
                fname = None
                format = "parquet"
                if path.suffix == ".csv":
                    format = "csv"
                    fname = "data.csv"
                _, uri = remote.upload_file(path, fname=fname)
                return io.DataFrame.from_existing_remote(remote_path=uri, format=format)
            uri = remote.upload_dir(path)
            return io.DataFrame.from_existing_remote(remote_path=uri)
        else:
            raise click.BadParameter(f"Only files / directory paths are supported for dataframe inputs, got {value}.")


class FileParamType(click.ParamType):
    name = "file path"

    def get_metavar(self, param: Parameter, ctx: Context) -> str | None:
        return "Remote File Path"

    def convert(
        self, value: typing.Any, param: typing.Optional[click.Parameter], ctx: typing.Optional[click.Context]
    ) -> typing.Any:
        import flyte.remote as remote
        from flyte.io import File
        from flyte.storage import is_remote

        # Check if we're in local mode (when run_args is available and local=True)
        run_args = getattr(ctx.obj, "run_args", None) if ctx and ctx.obj else None
        if run_args is not None and run_args.local:
            return File(path=value)

        if not is_remote(value):
            p = pathlib.Path(value)
            if not p.exists() or not p.is_file():
                raise click.BadParameter(f"parameter should be a valid file path, {value}")
            md5, uri = remote.upload_file(p)
            return File.from_existing_remote(uri, md5)
        return File.from_existing_remote(value)


class PickleParamType(click.ParamType):
    name = "pickle"

    def get_metavar(self, param: "Parameter", ctx) -> t.Optional[str]:
        return "Python Object Instance <Module>:<Object>"

    def convert(
        self, value: typing.Any, param: typing.Optional[click.Parameter], ctx: typing.Optional[click.Context]
    ) -> typing.Any:
        if not isinstance(value, str):
            return value
        parts = value.split(":")
        if len(parts) != 2:
            if ctx and ctx.obj and ctx.obj.log_level >= 10:  # DEBUG level
                click.echo(f"Did not receive a string in the expected format <MODULE>:<VAR>, falling back to: {value}")
            return value
        try:
            sys.path.insert(0, os.getcwd())
            m = importlib.import_module(parts[0])
            return m.__getattribute__(parts[1])
        except ModuleNotFoundError as e:
            raise click.BadParameter(f"Failed to import module {parts[0]}, error: {e}")
        except AttributeError as e:
            raise click.BadParameter(f"Failed to find attribute {parts[1]} in module {parts[0]}, error: {e}")


class JSONIteratorParamType(click.ParamType):
    name = "json iterator"

    def get_metavar(self, param: Parameter, ctx: Context) -> str | None:
        return "JSON Value"

    def convert(
        self, value: typing.Any, param: typing.Optional[click.Parameter], ctx: typing.Optional[click.Context]
    ) -> typing.Any:
        return value


_ISO8601_DURATION_PATTERN = re.compile(
    r"^(?P<sign>[-+])?P"
    r"(?:(?P<weeks>\d+(?:\.\d+)?)W)?"
    r"(?:(?P<days>\d+(?:\.\d+)?)D)?"
    r"(?:T"
    r"(?:(?P<hours>\d+(?:\.\d+)?)H)?"
    r"(?:(?P<minutes>\d+(?:\.\d+)?)M)?"
    r"(?:(?P<seconds>\d+(?:\.\d+)?)S)?"
    r")?$"
)


def parse_iso8601_duration(iso_duration: str) -> datetime.timedelta:
    match = _ISO8601_DURATION_PATTERN.match(iso_duration)
    if not match:
        raise ValueError(f"Invalid ISO 8601 duration format: {iso_duration}")

    groups = match.groupdict()
    has_components = any(v for k, v in groups.items() if k != "sign")
    if not has_components or iso_duration.endswith("T"):
        raise ValueError(f"Invalid ISO 8601 duration format: {iso_duration}")

    weeks = float(groups["weeks"]) if groups["weeks"] else 0.0
    days = float(groups["days"]) if groups["days"] else 0.0
    hours = float(groups["hours"]) if groups["hours"] else 0.0
    minutes = float(groups["minutes"]) if groups["minutes"] else 0.0
    seconds = float(groups["seconds"]) if groups["seconds"] else 0.0

    delta = datetime.timedelta(days=days + weeks * 7, hours=hours, minutes=minutes, seconds=seconds)
    if groups.get("sign") == "-":
        delta = -delta
    return delta


def parse_human_durations(text: str) -> list[datetime.timedelta]:
    raw_parts = text.strip("[]").split("|")
    durations = []

    for part in raw_parts:
        new_part = part.strip().lower()

        # Match 1:24 or :45
        m_colon = re.match(r"^(?:(\d+):)?(\d+)$", new_part)
        if m_colon:
            minutes = int(m_colon.group(1)) if m_colon.group(1) else 0
            seconds = int(m_colon.group(2))
            durations.append(datetime.timedelta(minutes=minutes, seconds=seconds))
            continue

        # Match "10 days", "1 minute", etc.
        m_units = re.match(r"^(\d+)\s*(day|hour|minute|second)s?$", new_part)
        if m_units:
            value = int(m_units.group(1))
            unit = m_units.group(2)
            durations.append(datetime.timedelta(**{unit + "s": value}))
            continue

        raise ValueError(f"Could not parse duration part: '{part.strip()}'")

    return durations


def parse_duration(s: str) -> datetime.timedelta:
    try:
        return parse_iso8601_duration(s)
    except ValueError:
        parts = parse_human_durations(s)
        if not parts:
            raise ValueError(f"Could not parse duration: {s}")
        return sum(parts, datetime.timedelta())


class DateTimeType(click.DateTime):
    _NOW_FMT = "now"
    _TODAY_FMT = "today"
    _FIXED_FORMATS: typing.ClassVar[typing.List[str]] = [_NOW_FMT, _TODAY_FMT]
    _FLOATING_FORMATS: typing.ClassVar[typing.List[str]] = ["<FORMAT> - <ISO8601 duration>"]
    _ADDITONAL_FORMATS: typing.ClassVar[typing.List[str]] = [*_FIXED_FORMATS, *_FLOATING_FORMATS]
    _FLOATING_FORMAT_PATTERN = r"(.+)\s+([-+])\s+(.+)"

    def __init__(self):
        super().__init__()
        # click declares `formats` as a Sequence[str]; at runtime it is a list.
        typing.cast(typing.List[str], self.formats).extend(self._ADDITONAL_FORMATS)

    def _datetime_from_format(
        self,
        value: typing.Union[str, datetime.datetime],
        param: typing.Optional[click.Parameter],
        ctx: typing.Optional[click.Context],
    ) -> datetime.datetime:
        if value in self._FIXED_FORMATS:
            if value == self._NOW_FMT:
                return datetime.datetime.now()
            if value == self._TODAY_FMT:
                n = datetime.datetime.now()
                return datetime.datetime(n.year, n.month, n.day)
        try:
            return super().convert(value, param, ctx)
        except click.BadParameter:
            # The strptime formats miss common ISO 8601 forms such as "Z"/"+05:00" offsets,
            # fractional seconds and "HH:MM" times.
            if isinstance(value, str):
                try:
                    return datetime.datetime.fromisoformat(value.strip())
                except ValueError:
                    pass
            raise

    def convert(
        self, value: typing.Any, param: typing.Optional[click.Parameter], ctx: typing.Optional[click.Context]
    ) -> typing.Any:
        if isinstance(value, str) and " " in value:
            import re

            m = re.match(self._FLOATING_FORMAT_PATTERN, value)
            if m:
                parts = m.groups()
                if len(parts) != 3:
                    raise click.BadParameter(f"Expected format <FORMAT> - <ISO8601 duration>, got {value}")
                dt = self._datetime_from_format(parts[0], param, ctx)
                try:
                    delta = parse_duration(parts[2])
                except Exception as e:
                    raise click.BadParameter(
                        f"Matched format {self._FLOATING_FORMATS}, but failed to parse duration {parts[2]}, error: {e}"
                    )
                if parts[1] == "-":
                    return dt - delta
                return dt + delta

        return self._datetime_from_format(value, param, ctx)


class DurationParamType(click.ParamType):
    name = "[1:24 | :22 | 1 minute | 10 days | ...]"

    def get_metavar(self, param: Parameter, ctx: Context) -> str | None:
        return "ISO8601 duration"

    def convert(
        self, value: typing.Any, param: typing.Optional[click.Parameter], ctx: typing.Optional[click.Context]
    ) -> typing.Any:
        if value is None:
            raise click.BadParameter("None value cannot be converted to a Duration type.")
        if isinstance(value, datetime.timedelta):
            return value
        try:
            return parse_duration(value)
        except (ValueError, OverflowError) as e:
            raise click.BadParameter(str(e)) from e


class EnumParamType(click.Choice):
    def __init__(self, enum_type: typing.Type[enum.Enum]):
        super().__init__([e.name for e in enum_type])
        self._enum_type = enum_type

    def convert(
        self, value: typing.Any, param: typing.Optional[click.Parameter], ctx: typing.Optional[click.Context]
    ) -> enum.Enum:
        if isinstance(value, self._enum_type):
            return value
        return self._enum_type[super().convert(value, param, ctx)]


class UnionParamType(click.ParamType):
    """
    A composite type that allows for multiple types to be specified. This is used for union types.
    """

    def __init__(self, types: typing.List[click.ParamType | None]):
        super().__init__()
        self._types = self._sort_precedence(types)
        self.name = "|".join([t.name for t in self._types if t is not None])
        self.optional = False
        if None in types:
            self.name = f"Optional[{self.name}]"
            self.optional = True

    def get_metavar(self, param: Parameter, ctx: typing.Optional[click.Context]) -> str | None:
        return self.name

    @staticmethod
    def _sort_precedence(tp: typing.List[click.ParamType | None]) -> typing.List[click.ParamType]:
        unprocessed = []
        str_types = []
        others = []
        for p in tp:
            if isinstance(p, type(click.UNPROCESSED)):
                unprocessed.append(p)
            elif isinstance(p, type(click.STRING)):
                str_types.append(p)
            else:
                others.append(p)
        return others + str_types + unprocessed  # type: ignore

    def convert(
        self, value: typing.Any, param: typing.Optional[click.Parameter], ctx: typing.Optional[click.Context]
    ) -> typing.Any:
        """
        Important to implement NoneType / Optional.
        Also could we just determine the click types from the python types
        """
        for p in self._types:
            try:
                if p is None and value is None:
                    return None
                return p.convert(value, param, ctx)
            except Exception as e:
                logger.debug(f"Ignoring conversion error for type {p} trying other variants in Union. Error: {e}")
        raise click.BadParameter(f"Failed to convert {value} to any of the types {self._types}")


class JsonParamType(click.ParamType):
    name = "json object OR json/yaml file path"

    def __init__(self, python_type: typing.Type, default_value: typing.Any = None):
        super().__init__()
        self._python_type = python_type
        self._default_value = default_value

    def _default_dict(self) -> typing.Optional[typing.Dict[str, typing.Any]]:
        """Best-effort dict view of the click option default for shallow merge on partial JSON."""
        dv = self._default_value
        if dv is None:
            return None
        if isinstance(dv, dict):
            return dv
        if isinstance(dv, str):
            try:
                parsed = json.loads(dv)
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
        if hasattr(dv, "model_dump"):
            return dv.model_dump()
        if dataclasses.is_dataclass(dv) and not isinstance(dv, type):
            return dataclasses.asdict(dv)
        return None

    def _parse(self, value: typing.Any, param: typing.Optional[click.Parameter]):
        if isinstance(value, (dict, list)):
            return value
        try:
            return json.loads(value)
        except Exception:
            try:
                # We failed to load the json, so we'll try to load it as a file
                if os.path.exists(value):
                    # if the value is a yaml file, we'll try to load it as yaml
                    if value.endswith((".yaml", "yml")):
                        with open(value, "r") as f:
                            import yaml

                            return yaml.safe_load(f)
                    with open(value, "r") as f:
                        return json.load(f)
                raise
            except json.JSONDecodeError as e:
                raise click.BadParameter(f"parameter {param} should be a valid json object, {value}, error: {e}")

    def _blob_param_converter_for_type(self, field_type: typing.Type) -> typing.Optional[click.ParamType]:
        from flyte.types._json_coercion import unwrap_optional_type
        from flyte.types._type_engine import TypeEngine

        field_type = unwrap_optional_type(field_type)
        try:
            lt = TypeEngine.to_literal_type(field_type)
            converter = literal_type_to_click_type(lt, field_type)
            if isinstance(converter, (FileParamType, DirParamType, StructuredDatasetParamType)):
                return converter
        except Exception:
            pass
        return None

    def _make_string_blob_converter(
        self,
        param: typing.Optional[click.Parameter],
        ctx: typing.Optional[click.Context],
    ) -> typing.Callable[[str, typing.Type], typing.Any]:
        def convert_string_path(s: str, py_type: typing.Type) -> typing.Any:
            converter = self._blob_param_converter_for_type(py_type)
            if converter is None:
                return s
            return converter.convert(s, param, ctx)

        return convert_string_path

    def _coerce_parsed_json(
        self,
        parsed_value: typing.Any,
        param: typing.Optional[click.Parameter],
        ctx: typing.Optional[click.Context],
    ) -> typing.Any:
        from flyte.types._json_coercion import coerce_json_value_sync

        return coerce_json_value_sync(
            parsed_value,
            self._python_type,
            string_blob_converter=self._make_string_blob_converter(param, ctx),
        )

    def convert(
        self, value: typing.Any, param: typing.Optional[click.Parameter], ctx: typing.Optional[click.Context]
    ) -> typing.Any:
        if value is None:
            raise click.BadParameter("None value cannot be converted to a Json type.")

        parsed_value = self._parse(value, param)

        if isinstance(parsed_value, dict):
            base = self._default_dict()
            if base is not None:
                parsed_value = {**base, **parsed_value}

        # We compare the origin type because the json parsed value for list or dict is always a list or dict without
        # the covariant type information.
        if type(parsed_value) is typing.get_origin(self._python_type) or type(parsed_value) is self._python_type:
            # Indexing the return value of get_args will raise an error for native dict and list types.
            # We don't support native list/dict types with nested dataclasses.
            if get_args(self._python_type) == ():
                return parsed_value
            elif isinstance(parsed_value, (list, dict)):
                return self._coerce_parsed_json(parsed_value, param, ctx)

            return parsed_value

        from pydantic import BaseModel

        from flyte.types._type_engine import _is_named_tuple, _is_typed_dict, _is_typed_tuple

        # Handle tuple types - convert JSON to tuple using the wrapper model
        if _is_typed_tuple(self._python_type):
            return self._convert_to_tuple(parsed_value, self._python_type)

        # Handle NamedTuple types - convert JSON to NamedTuple
        if _is_named_tuple(self._python_type):
            return self._convert_to_namedtuple(parsed_value, self._python_type)

        # Handle TypedDict types - convert JSON to TypedDict
        if _is_typed_dict(self._python_type):
            return self._convert_to_typeddict(parsed_value, self._python_type)

        # Only call issubclass if the type is a class (not a generic type)
        if isinstance(self._python_type, type) and issubclass(self._python_type, BaseModel):
            from flyte.types._type_engine import _strip_computed_fields

            # JSON copied from a previous output still has the computed fields in it.
            parsed_value = _strip_computed_fields(self._python_type, parsed_value)
            return typing.cast(BaseModel, self._python_type).model_validate_json(
                json.dumps(parsed_value), strict=False, context={"deserialize": True}
            )
        elif dataclasses.is_dataclass(self._python_type):
            if isinstance(parsed_value, dict):
                return self._coerce_parsed_json(parsed_value, param, ctx)

            from mashumaro.codecs.json import JSONDecoder

            decoder = JSONDecoder(self._python_type)
            payload = json.dumps(parsed_value) if isinstance(parsed_value, (dict, list)) else value
            return decoder.decode(payload)

        return parsed_value

    def _convert_to_tuple(self, parsed_value: typing.Any, tuple_type: typing.Type) -> tuple:
        """Convert a parsed JSON value to a typed tuple."""
        from flyte.types._type_engine import _is_named_tuple, _is_typed_tuple

        args = typing.get_args(tuple_type)
        if not args:
            raise click.BadParameter(f"Tuple type must have type arguments: {tuple_type}")

        # Handle as a dict with item_0, item_1, etc. keys
        if isinstance(parsed_value, dict):
            result = []
            for i, arg in enumerate(args):
                field_name = f"item_{i}"
                if field_name not in parsed_value:
                    raise click.BadParameter(f"Missing field '{field_name}' in tuple input")
                field_value = parsed_value[field_name]

                # Recursively convert nested tuples and namedtuples
                if _is_typed_tuple(arg):
                    field_value = self._convert_to_tuple(field_value, arg)
                elif _is_named_tuple(arg):
                    field_value = self._convert_to_namedtuple(field_value, arg)
                elif dataclasses.is_dataclass(arg):
                    from mashumaro.codecs.json import JSONDecoder

                    decoder: JSONDecoder[Any] = JSONDecoder(arg)
                    field_value = decoder.decode(json.dumps(field_value))

                result.append(field_value)
            return tuple(result)

        # Handle as a list/tuple (direct values)
        elif isinstance(parsed_value, (list, tuple)):
            if len(parsed_value) != len(args):
                raise click.BadParameter(f"Expected {len(args)} elements for tuple, got {len(parsed_value)}")
            result = []
            for arg, val in zip(args, parsed_value):
                if _is_typed_tuple(arg):
                    _val = self._convert_to_tuple(val, arg)
                elif _is_named_tuple(arg):
                    _val = self._convert_to_namedtuple(val, arg)
                elif dataclasses.is_dataclass(arg):
                    from mashumaro.codecs.json import JSONDecoder

                    decoder = JSONDecoder(arg)
                    _val = decoder.decode(json.dumps(val))
                else:
                    _val = val
                result.append(_val)
            return tuple(result)
        else:
            raise click.BadParameter(f"Expected dict or list for tuple type, got {type(parsed_value)}")

    def _convert_to_namedtuple(self, parsed_value: typing.Any, namedtuple_type: typing.Type) -> tuple:
        """Convert a parsed JSON value to a NamedTuple."""
        from pydantic import create_model

        from flyte.types._type_engine import _strip_computed_fields

        # Get field names and types from the NamedTuple
        annotations = getattr(namedtuple_type, "__annotations__", {})
        field_definitions: typing.Dict[str, typing.Any] = {}

        for field_name, field_type in annotations.items():
            default = getattr(namedtuple_type, field_name, ...)
            field_definitions[field_name] = (field_type, default)

        # Create a Pydantic model to validate and convert the data
        model_class = create_model(f"NamedTupleWrapper_{namedtuple_type.__name__}", **field_definitions)
        model_instance = model_class.model_validate(
            _strip_computed_fields(model_class, parsed_value), strict=False, context={"deserialize": True}
        )

        # Convert back to NamedTuple
        field_names = typing.cast(Any, namedtuple_type)._fields
        return namedtuple_type(*(getattr(model_instance, name) for name in field_names))

    def _convert_to_typeddict(self, parsed_value: typing.Any, typeddict_type: typing.Type) -> dict:
        """Convert a parsed JSON value to a TypedDict."""
        from pydantic import create_model
        from typing_extensions import NotRequired, Required, get_args, get_origin

        from flyte.types._type_engine import _strip_computed_fields

        if not isinstance(parsed_value, dict):
            raise click.BadParameter(f"Expected dict for TypedDict type, got {type(parsed_value)}")

        # Get field names and types from the TypedDict
        annotations = getattr(typeddict_type, "__annotations__", {})
        required_keys = getattr(typeddict_type, "__required_keys__", frozenset(annotations.keys()))
        field_definitions: typing.Dict[str, typing.Any] = {}

        for field_name, field_type in annotations.items():
            # Unwrap NotRequired[T] and Required[T] type hints before passing to Pydantic
            # These are TypedDict-specific markers that Pydantic doesn't understand
            origin = get_origin(field_type)
            if origin is NotRequired or origin is Required:
                args = get_args(field_type)
                inner_type = args[0] if args else field_type
            else:
                inner_type = field_type

            if field_name in required_keys:
                field_definitions[field_name] = (inner_type, ...)
            else:
                # Optional fields get a default of None
                field_definitions[field_name] = (typing.Optional[inner_type], None)

        # Create a Pydantic model to validate and convert the data
        model_class = create_model(f"TypedDictWrapper_{typeddict_type.__name__}", **field_definitions)
        model_instance = model_class.model_validate(
            _strip_computed_fields(model_class, parsed_value), strict=False, context={"deserialize": True}
        )

        # Convert back to dict (TypedDict is just a dict with type hints)
        result = {}
        for field_name in annotations.keys():
            if hasattr(model_instance, field_name):
                value = getattr(model_instance, field_name)
                # Skip NotRequired fields when value is None
                # This ensures optional fields not provided in input are absent from output
                if field_name not in required_keys and value is None:
                    continue
                # Recursively convert nested TypedDicts back to dicts
                result[field_name] = self._convert_model_to_dict(value, annotations.get(field_name))
        return result

    def _convert_model_to_dict(
        self, value: typing.Any, expected_type: typing.Optional[typing.Type] = None
    ) -> typing.Any:
        """Recursively convert Pydantic model instances back to dicts for TypedDict compatibility."""
        from pydantic import BaseModel
        from typing_extensions import NotRequired, Required, get_args, get_origin

        from flyte.types._type_engine import _is_typed_dict

        # Unwrap NotRequired/Required type hints
        if expected_type is not None:
            origin = get_origin(expected_type)
            if origin is NotRequired or origin is Required:
                args = get_args(expected_type)
                expected_type = args[0] if args else expected_type

        if isinstance(value, BaseModel):
            # Convert Pydantic model to dict
            return {k: self._convert_model_to_dict(v) for k, v in value.model_dump().items()}
        elif isinstance(value, dict):
            # Handle nested TypedDicts
            if expected_type is not None and _is_typed_dict(expected_type):
                annotations = getattr(expected_type, "__annotations__", {})
                return {k: self._convert_model_to_dict(v, annotations.get(k)) for k, v in value.items()}
            return {k: self._convert_model_to_dict(v) for k, v in value.items()}
        elif isinstance(value, list):
            # Get the element type if expected_type is a List[T]
            element_type = None
            if expected_type is not None:
                origin = get_origin(expected_type)
                if origin is list:
                    args = get_args(expected_type)
                    if args:
                        element_type = args[0]
            return [self._convert_model_to_dict(v, element_type) for v in value]
        return value


@lru_cache(maxsize=1)
def _simple_type_converter() -> typing.Dict[int, click.ParamType]:
    from flyteidl2.core.types_pb2 import SimpleType

    return {
        SimpleType.FLOAT: click.FLOAT,
        SimpleType.INTEGER: click.INT,
        SimpleType.STRING: click.STRING,
        SimpleType.BOOLEAN: click.BOOL,
        SimpleType.DURATION: DurationParamType(),
        SimpleType.DATETIME: DateTimeType(),
    }


def literal_type_to_click_type(
    lt: "LiteralType", python_type: typing.Type, default_value: typing.Any = None
) -> click.ParamType:
    """
    Converts a Flyte LiteralType given a python_type to a click.ParamType
    """
    from flyteidl2.core.types_pb2 import BlobType, SimpleType

    from flyte.types._pickle import FlytePickleTransformer

    if lt.HasField("simple"):
        if lt.simple == SimpleType.STRUCT:
            ct = JsonParamType(python_type, default_value=default_value)
            ct.name = f"JSON object {python_type.__name__}"
            return ct
        simple_converters = _simple_type_converter()
        if lt.simple in simple_converters:
            return simple_converters[lt.simple]
        raise NotImplementedError(f"Type {lt.simple} is not supported in `flyte run`")

    if lt.HasField("structured_dataset_type"):
        return StructuredDatasetParamType()

    if lt.HasField("collection_type") or lt.HasField("map_value_type"):
        ct = JsonParamType(python_type, default_value=default_value)
        if lt.HasField("collection_type"):
            ct.name = "json list"
        else:
            ct.name = "json dictionary"
        return ct

    if lt.HasField("blob"):
        if lt.blob.dimensionality == BlobType.BlobDimensionality.SINGLE:
            if lt.blob.format == FlytePickleTransformer.PYTHON_PICKLE_FORMAT:
                return PickleParamType()
            # TODO: Add JSONIteratorTransformer
            # elif lt.blob.format == JSONIteratorTransformer.JSON_ITERATOR_FORMAT:
            #     return JSONIteratorParamType()
            return FileParamType()
        return DirParamType()

    if lt.HasField("union_type"):
        python_args = typing.get_args(python_type)
        if len(python_args) == 0:
            return PickleParamType()
        cts: list[click.ParamType | None] = []
        for i in range(len(lt.union_type.variants)):
            variant = lt.union_type.variants[i]
            variant_python_type = python_args[i]
            if variant_python_type is type(None):
                cts.append(None)
            else:
                cts.append(literal_type_to_click_type(variant, variant_python_type))
        return UnionParamType(cts)

    if lt.HasField("enum_type"):
        return EnumParamType(python_type)  # type: ignore

    return click.UNPROCESSED


class FlyteLiteralConverter(object):
    name = "literal_type"

    def __init__(
        self,
        literal_type: "LiteralType",
        python_type: typing.Type,
        default_value: typing.Any = None,
    ):
        self._literal_type = literal_type
        self._python_type = python_type
        self._click_type = literal_type_to_click_type(literal_type, python_type, default_value=default_value)

    @property
    def click_type(self) -> click.ParamType:
        return self._click_type

    def is_bool(self) -> bool:
        return self.click_type == click.BOOL

    def is_optional(self) -> bool:
        return isinstance(self.click_type, UnionParamType) and self.click_type.optional

    def convert(
        self, ctx: click.Context, param: typing.Optional[click.Parameter], value: typing.Any
    ) -> typing.Union["Literal", typing.Any]:
        """
        Convert the value to a python native type. This is used by click to convert the input.
        """
        try:
            # If the expected Python type is datetime.date, adjust the value to date
            if self._python_type is datetime.date:
                if value is None:
                    return None
                # Click produces datetime, so converting to date to avoid type mismatch error
                value = value.date()

            return value
        except click.BadParameter:
            raise
        except Exception as e:
            raise click.BadParameter(
                f"Failed to convert param: {param or 'NA'}, value: {value} to type: {self._python_type}. Reason {e}"
            ) from e


def to_click_option(
    input_name: str,
    literal_var: "Variable",
    python_type: typing.Type,
    default_val: typing.Any,
) -> click.Option:
    """
    This handles converting workflow input types to supported click parameters with callbacks to initialize
    the input values to their expected types.
    """
    from flyteidl2.core.types_pb2 import SimpleType
    from google.protobuf.json_format import MessageToDict

    from flyte.models import NativeInterface

    if input_name != input_name.lower():
        # Click does not support uppercase option names: https://github.com/pallets/click/issues/837
        raise ValueError(f"Workflow input name must be lowercase: {input_name!r}")

    # Guard against the `_has_default` sentinel class ever reaching click. Click treats callable
    # defaults as factories and will silently instantiate `_has_default()`, then string-format the
    # resulting instance — producing a corrupted default that surfaces both in `--help` and as a
    # real input value sent to the remote pod. Callers are expected to resolve the sentinel into
    # the real default via `NativeInterface._remote_defaults` before getting here; this is a
    # defense-in-depth fallback that drops the bogus default rather than poisoning the option.
    if default_val is NativeInterface.has_default or isinstance(default_val, NativeInterface.has_default):
        default_val = None

    literal_converter = FlyteLiteralConverter(
        literal_type=literal_var.type,
        python_type=python_type,
        default_value=default_val,
    )

    if literal_converter.is_bool() and not default_val:
        default_val = False

    description_extra = ""
    if literal_var.type.simple == SimpleType.STRUCT:
        if default_val:
            # pydantic v2
            if hasattr(default_val, "model_dump_json"):
                default_val = default_val.model_dump_json()
            else:
                from mashumaro.codecs.json import JSONEncoder

                encoder = JSONEncoder(python_type)
                default_val = encoder.encode(default_val)
        if literal_var.type.metadata:
            description_extra = f": {MessageToDict(literal_var.type.metadata)}"

    required = False if default_val is not None else True
    is_flag: typing.Optional[bool] = None
    param_decls = [f"--{input_name}"]
    if literal_converter.is_bool():
        required = False
        is_flag = True
        if default_val is True:
            param_decls = [f"--{input_name}/--no-{input_name}"]
    if literal_converter.is_optional():
        required = False

    return click.Option(
        param_decls=param_decls,
        type=literal_converter.click_type,
        is_flag=is_flag,
        default=default_val,
        show_default=True,
        required=required,
        help=literal_var.description + description_extra,
        callback=literal_converter.convert,
    )

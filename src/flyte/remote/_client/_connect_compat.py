"""The parts of connectrpc that differ between the versions the SDK supports, so it runs on any of them.

connectrpc 0.11 switched its default Protobuf implementation from google.protobuf to protobuf-py and
turned the `RequestContext` accessors into properties. flyteidl2's messages are google.protobuf ones.
connectrpc 0.13 added a required `stream_type` to `MethodInfo`, which flyteidl2's generated clients don't pass.
"""

from __future__ import annotations

import functools
from typing import Any

from connectrpc import method as connect_method


def _fill_in_stream_type() -> None:
    """Let code generated for connectrpc before 0.13 create a `MethodInfo`.

    flyteidl2's clients create one on every call. The type is looked up in the Protobuf descriptor of the
    service. Code that passes `stream_type` is not affected.
    """
    method_info: Any = connect_method.MethodInfo
    if "stream_type" not in method_info.__dataclass_fields__:
        return
    stream_types: Any = getattr(connect_method, "StreamType")
    original_init = method_info.__init__

    @functools.wraps(original_init)
    def __init__(self: Any, **kwargs: Any) -> None:
        descriptor = getattr(kwargs.get("input"), "DESCRIPTOR", None)
        if "stream_type" not in kwargs and descriptor is not None:
            service = descriptor.file.pool.FindServiceByName(kwargs["service_name"])
            method = service.methods_by_name[kwargs["name"]]
            kwargs["stream_type"] = {
                (False, False): stream_types.UNARY,
                (True, False): stream_types.CLIENT_STREAM,
                (False, True): stream_types.SERVER_STREAM,
                (True, True): stream_types.BIDI_STREAM,
            }[method.client_streaming, method.server_streaming]
        original_init(self, **kwargs)

    method_info.__init__ = __init__


_fill_in_stream_type()


def codec_kwargs() -> dict[str, Any]:
    """Client constructor arguments that make it marshal google.protobuf messages."""
    try:
        from connectrpc.compat import google_protobuf_binary_codec
    except ImportError:
        # Before 0.11 google.protobuf is the default codec, and connectrpc.compat does not exist.
        return {}
    return {"codec": google_protobuf_binary_codec()}


def request_headers(ctx: Any) -> Any:
    """The mutable request headers of a `RequestContext`: a method before 0.11, a property since."""
    headers = ctx.request_headers
    return headers() if callable(headers) else headers


def detail_type_name(detail: Any) -> str:
    """The fully-qualified message name of a `ConnectError` detail: an `Any` before 0.11, an `ErrorDetail` since."""
    # `ErrorDetail.type_name` strips only the type.googleapis.com/ prefix, so any other one is still on it.
    type_name = getattr(detail, "type_name", None)
    if type_name is None:
        type_name = detail.type_url
    return type_name.rsplit("/", 1)[-1]


def detail_bytes(detail: Any) -> bytes:
    """The serialized message of a `ConnectError` detail: an `Any`'s value before 0.11, `message_bytes` since."""
    data = getattr(detail, "message_bytes", None)
    if data is None:
        data = detail.value
    return bytes(data)

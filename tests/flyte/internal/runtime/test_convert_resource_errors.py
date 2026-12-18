from __future__ import annotations

import pytest
from flyteidl2.core import execution_pb2

import flyte.errors
from flyte._internal.runtime.convert import Error, convert_error_to_native

EVICTION_MESSAGE = "Pod ephemeral local storage usage exceeds the total limit of containers 1Gi."

RESOURCE_ERRORS = [
    ("EphemeralStorageLimitExceeded", flyte.errors.EphemeralStorageLimitExceededError),
    ("NodePressureEviction", flyte.errors.NodePressureEvictionError),
]


def _err(code: str, kind, category=execution_pb2.ExecutionError.CATEGORY_UNSPECIFIED) -> execution_pb2.ExecutionError:
    return execution_pb2.ExecutionError(
        code=code, kind=kind, message=EVICTION_MESSAGE, worker="worker-0", category=category
    )


@pytest.mark.parametrize("code, expected", RESOURCE_ERRORS)
def test_user_kind_resource_code_selects_its_error(code, expected):
    exc = convert_error_to_native(
        _err(code, execution_pb2.ExecutionError.USER, execution_pb2.ExecutionError.CATEGORY_COMPUTE_RESOURCE)
    )

    assert type(exc) is expected
    assert isinstance(exc, flyte.errors.RuntimeUserError)
    assert exc.code == code
    assert exc.kind == "user"
    assert exc.worker == "worker-0"
    assert str(exc) == EVICTION_MESSAGE


@pytest.mark.parametrize("code, expected", RESOURCE_ERRORS)
def test_resource_code_is_selected_without_the_category(code, expected):
    """The code alone picks the error, so a backend that does not set `category` gets the same result."""
    exc = convert_error_to_native(_err(code, execution_pb2.ExecutionError.USER))

    assert type(exc) is expected


@pytest.mark.parametrize("prefix", ["RetriesExhausted", "RetriesExhaustedError"])
@pytest.mark.parametrize("code, expected", RESOURCE_ERRORS)
def test_server_injected_code_still_selects_the_resource_error(prefix, code, expected):
    exc = convert_error_to_native(_err(f"{prefix}|{code}", execution_pb2.ExecutionError.USER))

    assert type(exc) is expected
    assert exc.code == code


@pytest.mark.parametrize("code", ["EphemeralStorageLimitExceeded", "NodePressureEviction", "NodePressureRejected"])
@pytest.mark.parametrize("prefix", ["", "RetriesExhausted|"])
def test_system_kind_stays_a_system_error(prefix, code):
    """An eviction the platform attributes to itself, such as a pod within its requests, is a system error."""
    exc = convert_error_to_native(_err(prefix + code, execution_pb2.ExecutionError.SYSTEM))

    assert type(exc) is flyte.errors.RuntimeSystemError
    assert exc.code == code
    assert exc.kind == "system"


def test_user_kind_node_pressure_rejected_is_a_plain_user_error():
    exc = convert_error_to_native(_err("NodePressureRejected", execution_pb2.ExecutionError.USER))

    assert type(exc) is flyte.errors.RuntimeUserError


def test_oom_is_still_an_oom_error():
    for code in ("OOMKilled", "RetriesExhausted|OOMKilled"):
        exc = convert_error_to_native(
            _err(code, execution_pb2.ExecutionError.USER, execution_pb2.ExecutionError.CATEGORY_COMPUTE_RESOURCE)
        )
        assert type(exc) is flyte.errors.OOMError


def test_error_wrapper_is_unwrapped():
    exc = convert_error_to_native(Error(err=_err("EphemeralStorageLimitExceeded", execution_pb2.ExecutionError.USER)))

    assert isinstance(exc, flyte.errors.EphemeralStorageLimitExceededError)


@pytest.mark.parametrize(
    "cls", [flyte.errors.EphemeralStorageLimitExceededError, flyte.errors.NodePressureEvictionError]
)
def test_resource_errors_are_constructed_like_oom_error(cls):
    exc = cls(code="SomeCode", message="boom", worker="w")

    assert (exc.code, exc.kind, exc.worker, str(exc)) == ("SomeCode", "user", "w", "boom")

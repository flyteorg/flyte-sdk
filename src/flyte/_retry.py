"""
Retry policy for Flyte tasks.

A retry is a fresh attempt at executing a failed action. How a failure is
retried depends on its class, and `RetryStrategy` has one setting per class:

- *User* failures: an exception raised by user code, or a timeout.
  `RetryStrategy.count` is the number of user retries.
- *Resource* failures: the task did not fit the resources it asked for. It was
  OOM killed, exceeded its ephemeral storage (`disk`) limit, or was evicted
  from a node that ran low on a resource the task was using more of than it
  requested. `RetryStrategy.on_resource_error` gives these their own budget;
  when it is unset they are retried like user failures.
- *System* failures: the ones the platform attributes to itself, such as a
  lost node, a spot preemption or an infrastructure error. The platform
  retries these on its own, up to its own limit.
  `RetryStrategy.on_system_error` can lower that limit for a task.

User retries can be paced by an optional `flyte.Backoff` policy. Without a
backoff, retries fire back-to-back. With a backoff, the n-th retry (0-indexed)
is delayed by `min(base * factor**n, cap)`.

Retries are *not* triggered when user code raises
`flyte.errors.NonRecoverableError` — that exception is the explicit
opt-out: "this failure is terminal, do not retry, even if attempts remain."
"""

import math
from dataclasses import dataclass
from datetime import timedelta
from typing import Optional, Union

# The most resource retries a task may ask for. The backend enforces the same bound.
_MAX_RESOURCE_RETRIES = 10


@dataclass(frozen=True)
class Backoff:
    """
    Exponential backoff policy applied between user retries.

    The delay before the n-th retry (0-indexed) is:

    ```python
    min(base * factor**n, cap)
    ```

    Args:
        base: Initial delay before the first retry. Must be >= 0.
        factor: Per-retry multiplier. `1.0` yields constant delay
            (`base` for every retry); `2.0` doubles each time. Must
            be >= 1.0.
        cap: Upper bound on the computed delay. Required when `factor > 1`
            to prevent unbounded growth. Must be >= 0 when set.
    """

    base: timedelta
    factor: float = 1.0
    cap: Optional[timedelta] = None

    def __post_init__(self):
        if self.base < timedelta(0):
            raise ValueError(f"Backoff.base must be >= 0, got {self.base}")
        if not isinstance(self.factor, (int, float)) or math.isnan(self.factor) or math.isinf(self.factor):
            raise ValueError(f"Backoff.factor must be a finite number, got {self.factor!r}")
        if self.factor < 1.0:
            raise ValueError(f"Backoff.factor must be >= 1.0, got {self.factor}")
        if self.cap is not None and self.cap < timedelta(0):
            raise ValueError(f"Backoff.cap must be >= 0, got {self.cap}")
        if self.factor > 1.0 and self.cap is None:
            raise ValueError("Backoff.cap is required when factor > 1.0 to prevent unbounded growth")

    def compute_delay(self, n: int) -> timedelta:
        """
        Returns the delay for the n-th retry (0-indexed).

        Used by the local controller to pace local retries; the remote leasor
        applies the same formula.
        """
        if n < 0:
            raise ValueError(f"Retry index n must be >= 0, got {n}")
        try:
            delay = self.base * (self.factor**n)
        except OverflowError:
            # `base * factor**n` leaves the float/timedelta range long before the retry
            # index does: n=43 already overflows for base=10s, factor=2.0. Overflowing
            # means the uncapped delay is far past the cap, so the cap is the answer.
            # __post_init__ requires a cap whenever factor > 1.0, and factor == 1.0
            # cannot overflow, so a cap is always present here.
            if self.cap is None:
                raise
            return self.cap
        if self.cap is not None and delay > self.cap:
            return self.cap
        return delay


@dataclass
class RetryStrategy:
    """
    Retry strategy for a task.

    Args:
        count: Number of user retries. `count=0` disables retries.
        backoff: Optional `flyte.Backoff` policy applied between retries.
            When unset, retries fire immediately back-to-back.
        on_resource_error: How to retry a resource failure: the task was OOM killed, exceeded
            its ephemeral storage (`disk`) limit, or was evicted from a node that ran low on a
            resource the task was using more of than it requested. Such a failure repeats until
            the task's `resources` change, so it rarely pays to retry it many times. An `int`
            is the number of retries, between 0 and 10; a `RetryStrategy` adds a `backoff`
            between them. When unset, a resource failure counts against `count` and is paced by
            `backoff`, like a user failure. When set, resource failures have their own budget
            and do not use up `count`; `0` means a resource failure is never retried.
        on_system_error: Upper bound on how many times the platform retries a failure it
            attributes to itself rather than to the task: a lost node, a spot preemption, an
            infrastructure error. An `int` is the bound; a `RetryStrategy` adds a `backoff`
            between the retries. It can only lower the platform's own limit, down to `0` for no
            system retries, never raise it. When unset, the platform default applies.

            The final attempt of an `interruptible` task never runs on spot capacity, so a low
            bound moves the task to on-demand capacity sooner, and `on_system_error=0` together
            with `count=0` means the task never runs on spot.

    Examples:

    ```python
    # Plain count, no pacing.
    @env.task(retries=5)
    async def call_api(): ...

    # Exponential backoff: 10s, 20s, 40s, 80s, capped at 5m.
    @env.task(
        retries=flyte.RetryStrategy(
            count=5,
            backoff=flyte.Backoff(
                base=timedelta(seconds=10),
                factor=2.0,
                cap=timedelta(minutes=5),
            ),
        ),
    )
    async def call_api_with_backoff(): ...

    # Retry user-code failures 3 times, never retry an OOM kill or an eviction for exceeding
    # `disk`, and let the platform retry its own failures at most twice.
    @env.task(
        resources=flyte.Resources(memory="8Gi", disk="24Gi"),
        retries=flyte.RetryStrategy(count=3, on_resource_error=0, on_system_error=2),
    )
    async def process(): ...

    # Retry a resource failure once, a minute later.
    @env.task(
        retries=flyte.RetryStrategy(
            count=3,
            on_resource_error=flyte.RetryStrategy(count=1, backoff=flyte.Backoff(base=timedelta(minutes=1))),
        ),
    )
    async def process_with_resource_backoff(): ...
    ```
    """

    count: int
    backoff: Optional[Backoff] = None
    on_resource_error: Union[int, "RetryStrategy", None] = None
    on_system_error: Union[int, "RetryStrategy", None] = None

    def __post_init__(self):
        # `count` is handed straight to protobuf's uint32 `RetryStrategy.retries`, so a non-int
        # survives construction and dies at serialization as `TypeError: 'float' object cannot be
        # interpreted as an integer` -- SDK frames naming neither the field that was wrong nor the
        # task it came from. A negative count reaches protobuf as an equally anonymous
        # `ValueError: Value out of range: -2`. `Timeout` and `ReusePolicy` validate their own
        # int/duration fields the same way.
        if not isinstance(self.count, int):
            raise ValueError(f"RetryStrategy.count must be an int (a retry count), got {self.count!r}")
        if self.count < 0:
            raise ValueError(f"RetryStrategy.count must be greater than or equal to 0, got {self.count}")

        self.on_resource_error = _normalize_class_policy("on_resource_error", self.on_resource_error)
        if self.on_resource_error is not None and self.on_resource_error.count > _MAX_RESOURCE_RETRIES:
            raise ValueError(
                f"RetryStrategy.on_resource_error allows at most {_MAX_RESOURCE_RETRIES} retries, "
                f"got {self.on_resource_error.count}"
            )
        self.on_system_error = _normalize_class_policy("on_system_error", self.on_system_error)


def _normalize_class_policy(field: str, value: Union[int, RetryStrategy, None]) -> Optional[RetryStrategy]:
    """
    Validates `RetryStrategy.on_resource_error` or `RetryStrategy.on_system_error` and returns it as a
    `RetryStrategy`, or `None` when the field is unset.

    Args:
        field: Name of the field, for error messages.
        value: The field as the user wrote it.
    """
    if value is None:
        return None
    if isinstance(value, RetryStrategy):
        # A class policy is a count and a backoff. A policy inside a policy has no meaning and no place
        # on the wire.
        for nested in ("on_resource_error", "on_system_error"):
            if getattr(value, nested) is not None:
                raise ValueError(
                    f"RetryStrategy.{field} must not set {nested} itself; "
                    f"only count and backoff apply to a nested RetryStrategy"
                )
        return value
    if not isinstance(value, int):
        raise ValueError(
            f"RetryStrategy.{field} must be an int (a retry count) or a flyte.RetryStrategy, got {value!r}"
        )
    if value < 0:
        raise ValueError(f"RetryStrategy.{field} must be greater than or equal to 0, got {value}")
    return RetryStrategy(count=value)

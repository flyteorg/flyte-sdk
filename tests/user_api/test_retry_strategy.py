import math
from datetime import timedelta

import pytest

import flyte
from flyte._retry import Backoff, RetryStrategy


def test_retry_strategy_basic():
    r = RetryStrategy(count=3)
    assert r.count == 3
    assert r.backoff is None


def test_retry_strategy_zero():
    r = RetryStrategy(count=0)
    assert r.count == 0


def test_retry_strategy_high_count():
    r = RetryStrategy(count=100)
    assert r.count == 100


def test_retry_strategy_with_backoff():
    b = Backoff(base=timedelta(seconds=10), factor=2.0, cap=timedelta(minutes=5))
    r = RetryStrategy(count=5, backoff=b)
    assert r.count == 5
    assert r.backoff is b


def test_retry_strategy_importable():
    assert flyte.RetryStrategy is RetryStrategy


def test_backoff_importable():
    assert flyte.Backoff is Backoff


def test_backoff_constant_factor_one():
    b = Backoff(base=timedelta(seconds=2))
    assert b.factor == 1.0
    assert b.cap is None
    assert b.compute_delay(0) == timedelta(seconds=2)
    assert b.compute_delay(5) == timedelta(seconds=2)


def test_backoff_with_factor_and_cap():
    b = Backoff(base=timedelta(seconds=10), factor=2.0, cap=timedelta(minutes=5))
    assert b.compute_delay(0) == timedelta(seconds=10)
    assert b.compute_delay(1) == timedelta(seconds=20)
    assert b.compute_delay(2) == timedelta(seconds=40)
    assert b.compute_delay(3) == timedelta(seconds=80)
    assert b.compute_delay(4) == timedelta(seconds=160)
    # 10 * 2**5 = 320s, but cap is 300s.
    assert b.compute_delay(5) == timedelta(minutes=5)
    assert b.compute_delay(20) == timedelta(minutes=5)


def test_backoff_large_n_stays_capped():
    # `base * factor**n` overflows the timedelta range around n=43 for this policy.
    # The cap exists to bound growth, so every n past it must still return the cap
    # rather than raising OverflowError.
    b = Backoff(base=timedelta(seconds=10), factor=2.0, cap=timedelta(minutes=5))
    for n in (43, 50, 100, 1_000, 100_000):
        assert b.compute_delay(n) == timedelta(minutes=5)


def test_backoff_capped_across_full_retry_count():
    # RetryStrategy(count=100) is a supported configuration, and the local controller
    # calls compute_delay(attempt_num - 1) for every attempt, so the whole range has
    # to be computable.
    b = Backoff(base=timedelta(seconds=1), factor=2.0, cap=timedelta(minutes=1))
    delays = [b.compute_delay(n) for n in range(100)]
    assert delays[0] == timedelta(seconds=1)
    assert all(d <= timedelta(minutes=1) for d in delays)
    assert delays[-1] == timedelta(minutes=1)


def test_backoff_constant_factor_large_n():
    # factor == 1.0 needs no cap and must not overflow either.
    b = Backoff(base=timedelta(seconds=2))
    assert b.compute_delay(1_000_000) == timedelta(seconds=2)


def test_backoff_zero_base():
    b = Backoff(base=timedelta(0))
    assert b.compute_delay(0) == timedelta(0)
    assert b.compute_delay(5) == timedelta(0)


def test_backoff_negative_base_rejected():
    with pytest.raises(ValueError, match="base must be >= 0"):
        Backoff(base=timedelta(seconds=-1))


def test_backoff_factor_below_one_rejected():
    with pytest.raises(ValueError, match=r"factor must be >= 1.0"):
        Backoff(base=timedelta(seconds=1), factor=0.5)


def test_backoff_negative_cap_rejected():
    with pytest.raises(ValueError, match="cap must be >= 0"):
        Backoff(base=timedelta(seconds=1), cap=timedelta(seconds=-1))


def test_backoff_factor_gt_one_requires_cap():
    with pytest.raises(ValueError, match=r"cap is required when factor > 1.0"):
        Backoff(base=timedelta(seconds=1), factor=2.0)


def test_backoff_nan_factor_rejected():
    with pytest.raises(ValueError, match="finite number"):
        Backoff(base=timedelta(seconds=1), factor=math.nan, cap=timedelta(seconds=1))


def test_backoff_inf_factor_rejected():
    with pytest.raises(ValueError, match="finite number"):
        Backoff(base=timedelta(seconds=1), factor=math.inf, cap=timedelta(seconds=1))


def test_backoff_compute_delay_negative_n_rejected():
    b = Backoff(base=timedelta(seconds=1))
    with pytest.raises(ValueError, match="n must be >= 0"):
        b.compute_delay(-1)


def test_backoff_is_hashable():
    # Frozen dataclass: usable in sets / as dict keys.
    b1 = Backoff(base=timedelta(seconds=1))
    b2 = Backoff(base=timedelta(seconds=1))
    assert hash(b1) == hash(b2)
    assert {b1, b2} == {b1}


# `count` is handed straight to protobuf's uint32 `RetryStrategy.retries`. A non-int used to survive
# construction and die at serialization as `TypeError: 'float' object cannot be interpreted as an
# integer`, and a negative count as `ValueError: Value out of range: -2` -- SDK frames naming neither
# the field nor the task. The mistake is now rejected where it was made.


@pytest.mark.parametrize("bad", [1.5, "3", "three", [3], None, object()])
def test_retry_strategy_rejects_non_int_count(bad):
    with pytest.raises(ValueError, match=r"RetryStrategy\.count must be an int"):
        RetryStrategy(count=bad)


@pytest.mark.parametrize("bad", [-1, -2, -100])
def test_retry_strategy_rejects_negative_count(bad):
    with pytest.raises(ValueError, match=r"RetryStrategy\.count must be greater than or equal to 0"):
        RetryStrategy(count=bad)


def test_retry_strategy_count_message_names_the_field():
    """The message must identify the field, which neither the old TypeError nor ValueError did."""
    with pytest.raises(ValueError, match=r"RetryStrategy\.count must be an int \(a retry count\), got 1\.5"):
        RetryStrategy(count=1.5)


@pytest.mark.parametrize("good", [0, 1, 3, 100, True])  # bool is an int; not narrowed by the guard
def test_retry_strategy_accepts_valid_counts(good):
    assert RetryStrategy(count=good).count == good


# The same bad value has a second spelling: `@env.task(retries=...)` takes a bare int *or* a
# RetryStrategy. Anything else used to slip through `_task.py`'s `isinstance(self.retries, int)`
# normalization untouched and die in `get_proto_retry_strategy` on `retries.count` -- and for
# `retries="3"` that attribute access *succeeds* (`str.count` is a real method), producing
# `TypeError: 'builtin_function_or_method' object cannot be interpreted as an integer`.


@pytest.mark.parametrize("bad", [1.5, "3", [3], object()])
def test_task_rejects_bare_retries_that_is_not_int_or_strategy(bad):
    env = flyte.TaskEnvironment(name="retries_env")
    with pytest.raises(ValueError, match=r"retries must be an int \(a retry count\) or a flyte\.RetryStrategy"):

        @env.task(retries=bad)
        async def t(): ...


@pytest.mark.parametrize("good", [0, 5, RetryStrategy(count=5)])
def test_task_accepts_valid_bare_retries(good):
    env = flyte.TaskEnvironment(name="retries_env_ok")

    @env.task(retries=good)
    async def t(): ...

    assert isinstance(t.retries, RetryStrategy)


# ---------------- on_resource_error / on_system_error ----------------

_CLASS_POLICY_FIELDS = ["on_resource_error", "on_system_error"]


def test_retry_strategy_class_policies_default_to_unset():
    r = RetryStrategy(count=3)
    assert r.on_resource_error is None
    assert r.on_system_error is None


@pytest.mark.parametrize("field", _CLASS_POLICY_FIELDS)
@pytest.mark.parametrize("n", [0, 1, 10])
def test_retry_strategy_class_policy_int_is_normalized(field, n):
    r = RetryStrategy(count=3, **{field: n})
    policy = getattr(r, field)
    assert isinstance(policy, RetryStrategy)
    assert policy.count == n
    assert policy.backoff is None


@pytest.mark.parametrize("field", _CLASS_POLICY_FIELDS)
def test_retry_strategy_class_policy_zero_is_not_unset(field):
    assert getattr(RetryStrategy(count=3, **{field: 0}), field) == RetryStrategy(count=0)


@pytest.mark.parametrize("field", _CLASS_POLICY_FIELDS)
def test_retry_strategy_class_policy_accepts_strategy_with_backoff(field):
    nested = RetryStrategy(count=2, backoff=Backoff(base=timedelta(seconds=30)))
    r = RetryStrategy(count=3, **{field: nested})
    assert getattr(r, field) is nested


@pytest.mark.parametrize("field", _CLASS_POLICY_FIELDS)
@pytest.mark.parametrize("bad", [1.5, "3", [3], object()])
def test_retry_strategy_class_policy_rejects_other_types(field, bad):
    with pytest.raises(
        ValueError, match=rf"RetryStrategy\.{field} must be an int \(a retry count\) or a flyte\.RetryStrategy"
    ):
        RetryStrategy(count=3, **{field: bad})


@pytest.mark.parametrize("field", _CLASS_POLICY_FIELDS)
def test_retry_strategy_class_policy_rejects_negative(field):
    with pytest.raises(ValueError, match=rf"RetryStrategy\.{field} must be greater than or equal to 0, got -1"):
        RetryStrategy(count=3, **{field: -1})


@pytest.mark.parametrize("field", _CLASS_POLICY_FIELDS)
@pytest.mark.parametrize("nested_field", _CLASS_POLICY_FIELDS)
def test_retry_strategy_class_policy_rejects_nested_class_policy(field, nested_field):
    nested = RetryStrategy(count=1, **{nested_field: 0})
    with pytest.raises(ValueError, match=rf"RetryStrategy\.{field} must not set {nested_field} itself"):
        RetryStrategy(count=3, **{field: nested})


@pytest.mark.parametrize("too_many", [11, RetryStrategy(count=11)])
def test_retry_strategy_on_resource_error_is_bounded(too_many):
    with pytest.raises(ValueError, match=r"RetryStrategy\.on_resource_error allows at most 10 retries, got 11"):
        RetryStrategy(count=3, on_resource_error=too_many)


def test_retry_strategy_on_system_error_is_not_bounded_by_the_sdk():
    # The platform limit is not known to the SDK; a value above it is capped by the backend.
    assert RetryStrategy(count=0, on_system_error=100).on_system_error.count == 100


def test_task_keeps_class_policies():
    env = flyte.TaskEnvironment(name="retries_env_class_policies")

    @env.task(retries=RetryStrategy(count=3, on_resource_error=0, on_system_error=2))
    async def t(): ...

    assert t.retries.count == 3
    assert t.retries.on_resource_error == RetryStrategy(count=0)
    assert t.retries.on_system_error == RetryStrategy(count=2)

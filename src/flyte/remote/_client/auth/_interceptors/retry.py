from __future__ import annotations

import asyncio
import random

from connectrpc.code import Code
from connectrpc.errors import ConnectError

from flyte._logging import logger

RETRYABLE_CODES = frozenset({Code.UNAVAILABLE, Code.INTERNAL})


def _is_org_rps_refusal(e: ConnectError) -> bool:
    """Whether e is the gateway refusing a call because the org is over a per-second request-rate limit
    (inventory_rps, create_run_rps, runtime_rps). The token bucket refills within about a second, so retrying works.
    RESOURCE_EXHAUSTED for any other limit (max_concurrent_runs, ...) means "wait for runs to drain" and must surface.

    With the interceptors' defaults (4 attempts, waits of about 0.5s, 1s and 2s, each jittered by +/-50%) a refused
    caller keeps trying for about 3.5s, a few refills of the bucket; the jitter spreads concurrent callers out.
    """
    if e.code != Code.RESOURCE_EXHAUSTED:
        return False
    from flyte._internal.controllers.remote._org_limits import _org_limit

    limit = _org_limit(e)
    return limit is not None and limit.limit.endswith("_rps")


def _is_retryable(e: Exception) -> bool:
    """Whether an error raised through the interceptor chain is transient and worth retrying.

    Besides transient RPC codes, this covers AuthenticationTransientError: the token endpoint answered 5xx/429
    while the auth interceptor (which sits inside this one) was refreshing credentials.
    """
    from ..errors import AuthenticationTransientError

    if isinstance(e, ConnectError):
        return e.code in RETRYABLE_CODES or _is_org_rps_refusal(e)
    return isinstance(e, AuthenticationTransientError)


def _log_retry(ctx, e: Exception, delay: float, attempt: int, max_attempts: int) -> None:
    method = getattr(getattr(ctx, "method", None), "name", "rpc")
    code = e.code if isinstance(e, ConnectError) else type(e).__name__
    message = e.message if isinstance(e, ConnectError) else str(e)
    logger.debug(
        "%s failed (code=%s): %s; retrying in %.1fs (attempt %d/%d)",
        method,
        code,
        message,
        delay,
        attempt + 1,
        max_attempts,
    )


class RetryUnaryInterceptor:
    """ConnectRPC unary interceptor that retries transient failures with exponential backoff."""

    def __init__(
        self,
        max_attempts: int = 4,
        initial_backoff: float = 0.5,
        max_backoff: float = 10.0,
        multiplier: float = 2.0,
    ):
        self._max_attempts = max_attempts
        self._initial_backoff = initial_backoff
        self._max_backoff = max_backoff
        self._multiplier = multiplier

    async def intercept_unary(self, call_next, request, ctx):
        backoff = self._initial_backoff
        for attempt in range(self._max_attempts):
            try:
                return await call_next(request, ctx)
            except Exception as e:
                if not _is_retryable(e) or attempt == self._max_attempts - 1:
                    raise
                delay = backoff * (0.5 + random.random())
                _log_retry(ctx, e, delay, attempt, self._max_attempts)
                await asyncio.sleep(delay)
                backoff = min(backoff * self._multiplier, self._max_backoff)


class RetryServerStreamInterceptor:
    """ConnectRPC server-stream interceptor that retries transient failures with exponential backoff."""

    def __init__(
        self,
        max_attempts: int = 4,
        initial_backoff: float = 0.5,
        max_backoff: float = 10.0,
        multiplier: float = 2.0,
    ):
        self._max_attempts = max_attempts
        self._initial_backoff = initial_backoff
        self._max_backoff = max_backoff
        self._multiplier = multiplier

    async def intercept_server_stream(self, call_next, request, ctx):
        backoff = self._initial_backoff
        for attempt in range(self._max_attempts):
            try:
                async for response in call_next(request, ctx):
                    yield response
                return  # Stream completed successfully
            except Exception as e:
                if not _is_retryable(e) or attempt == self._max_attempts - 1:
                    raise
                delay = backoff * (0.5 + random.random())
                _log_retry(ctx, e, delay, attempt, self._max_attempts)
                await asyncio.sleep(delay)
                backoff = min(backoff * self._multiplier, self._max_backoff)

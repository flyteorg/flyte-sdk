"""
Retries of resource and system failures.

- A task that did not fit its resources fails with a user failure: it was OOM killed, exceeded its
  `disk` limit, or was evicted from a node that ran low on a resource the task was using more of
  than it requested. It is retried `RetryStrategy.count` times, paced by `RetryStrategy.backoff`,
  like a task whose code raised an exception.
- `on_system_error` is an upper bound on the retries the platform makes for failures it attributes
  to itself, such as a lost node or a spot preemption.

The tasks here write more to local disk than their `disk` resource allows, so the kubelet evicts
their pods for exceeding the ephemeral storage limit. That needs a real cluster:

    flyte run examples/retries_timeout/resource_retries.py fail_fast
    flyte run examples/retries_timeout/resource_retries.py retry_with_backoff
    flyte run examples/retries_timeout/resource_retries.py catch_and_resize
    flyte run examples/retries_timeout/resource_retries.py capped_system_retries
"""

import asyncio
import os
from datetime import timedelta

import flyte
import flyte.errors

env = flyte.TaskEnvironment(
    name="resource_retries",
    resources=flyte.Resources(cpu=1, memory="500Mi", disk="1Gi"),
)

CHUNK = b"\0" * (64 * 1024 * 1024)


def write_file(path: str, size_bytes: int) -> int:
    written = 0
    with open(path, "wb") as f:
        while written < size_bytes:
            f.write(CHUNK)
            f.flush()
            os.fsync(f.fileno())
            written += len(CHUNK)
            print(f"wrote {written / 1024**3:.2f} GiB", flush=True)
    return written


async def fill_disk(size_gb: int, hold_seconds: int) -> int:
    """
    Writes `size_gb` GiB to the container's writable layer, then waits.

    The kubelet checks pod disk usage periodically rather than on every write, so the file is held
    for `hold_seconds` to be still there when the check fires.
    """
    path = "/tmp/resource_retries.bin"
    written = write_file(path, size_gb * 1024**3)
    print(f"holding {written / 1024**3:.2f} GiB for {hold_seconds}s", flush=True)
    await asyncio.sleep(hold_seconds)
    os.remove(path)
    return written


# No retries: the task fails on its first eviction with `EphemeralStorageLimitExceededError`.
@env.task
async def fail_fast(size_gb: int = 2, hold_seconds: int = 120) -> int:
    return await fill_disk(size_gb, hold_seconds)


# An eviction uses up the task's retries like a failure of user code. This task is retried twice,
# 30 seconds apart. Every attempt fills the disk and is evicted again, so it fails after 3 attempts:
# a failure to fit `resources` repeats until they change.
@env.task(retries=flyte.RetryStrategy(count=2, backoff=flyte.Backoff(base=timedelta(seconds=30))))
async def retry_with_backoff(size_gb: int = 2, hold_seconds: int = 120) -> int:
    return await fill_disk(size_gb, hold_seconds)


# A parent sees the eviction as its own error type and can react to it, here by running the task
# again with enough disk.
@env.task
async def catch_and_resize(size_gb: int = 2, hold_seconds: int = 120) -> int:
    try:
        return await fail_fast(size_gb=size_gb, hold_seconds=hold_seconds)
    except flyte.errors.EphemeralStorageLimitExceededError as e:
        print(f"fail_fast exceeded its disk limit: code={e.code} message={e}", flush=True)
        bigger = flyte.Resources(cpu=1, memory="500Mi", disk=f"{size_gb + 2}Gi")
        return await fail_fast.override(resources=bigger)(size_gb=size_gb, hold_seconds=hold_seconds)


# Let the platform retry its own failures (a lost node, a spot preemption) at most twice instead of
# up to its default limit. The final attempt of an interruptible task never runs on spot capacity,
# so this task makes at most two attempts on spot before it moves to on-demand capacity.
# `on_system_error=0` together with `count=0` would keep it off spot altogether.
@env.task(
    interruptible=True,
    retries=flyte.RetryStrategy(count=0, on_system_error=2),
)
async def capped_system_retries(seconds: int = 60) -> str:
    await asyncio.sleep(seconds)
    return "done"


if __name__ == "__main__":
    flyte.init_from_config()

    run = flyte.run(catch_and_resize)
    print(run.url)
    run.wait()

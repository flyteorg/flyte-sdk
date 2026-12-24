"""Sandbox utilities for running isolated code inside Flyte tasks.

Warning: Experimental feature: alpha — APIs may change without notice.

`flyte.sandbox` provides two distinct sandboxing approaches:

---

**1. Orchestration sandbox** — powered by Monty
Runs pure Python *orchestration logic* (control flow, routing, aggregation)
with negligible overhead. The Monty runtime enforces strong restrictions:
no filesystem, network or OS access and only a small pure-Python subset of
the standard library.  Used via
`@env.sandbox.orchestrator` or `flyte.sandbox.orchestrator_from_str()`.

Sandboxed orchestrators are:

- **Side-effect free**: No filesystem, network, or OS access
- **Near-instant startup**: No container spin-up — code runs on a pooled
  Monty worker subprocess that is spawned once and reused
- **Multiplexable**: Many orchestrators run safely on the same Python process

Example:

```python
env = flyte.TaskEnvironment(name="my-env")

@env.sandbox.orchestrator
def route(x: int, y: int) -> int:
    return add(x, y)   # calls a worker task

pipeline = flyte.sandbox.orchestrator_from_str(
    "add(x, y) * 2",
    inputs={"x": int, "y": int},
    output=int,
    tasks=[add],
)
```

---

**2. Code sandbox** — arbitrary code in an isolated container
Runs arbitrary Python scripts or shell commands inside an ephemeral Docker
container. The image is built on demand from declared `packages` and
`system_packages`, executed once, then discarded. Used via `flyte.sandbox.create()`.

Three execution modes are supported:

- Code mode — provide Python source that runs with automatic input/output wiring.
- Verbatim mode — run a script that manages its own I/O via /var/inputs and /var/outputs.
- Command mode — execute an arbitrary command or entrypoint.

Examples:

**Code mode.** Provide Python code that uses inputs as variables and assigns
outputs as Python values.

```python
_stats_code = \"""
import numpy as np
nums = np.array([float(v) for v in values.split(",")])
mean = float(np.mean(nums))
std  = float(np.std(nums))

window_end = dt + delta
\"""

stats_sandbox = flyte.sandbox.create(
    name="numpy-stats",
    code=_stats_code,
    inputs={
        "values": str,
        "dt": datetime.datetime,
        "delta": datetime.timedelta,
    },
    outputs={
        "mean": float,
        "std": float,
        "window_end": datetime.datetime,
    },
    packages=["numpy"],
)

mean, std, window_end = await stats_sandbox.run.aio(
    values="1,2,3,4,5",
    dt=datetime.datetime(2024, 1, 1),
    delta=datetime.timedelta(days=1),
)
```

**Verbatim mode.** Run a script that explicitly reads inputs from /var/inputs and
writes outputs to /var/outputs.

```python
_etl_script = \"\"\"\
import json, pathlib

payload = json.loads(
    pathlib.Path("/var/inputs/payload").read_text()
)
total = sum(payload["values"])

pathlib.Path("/var/outputs/total").write_text(str(total))
\"\"\"

etl_sandbox = flyte.sandbox.create(
    name="etl-script",
    code=_etl_script,
    inputs={"payload": File},
    outputs={"total": int},
    auto_io=False,
)
```

**Command mode.** Execute an arbitrary command inside the sandbox environment.

```python
sandbox = flyte.sandbox.create(
    name="test-runner",
    command=["/bin/bash", "-c", "pytest /var/inputs/tests.py -q"],
    inputs={"tests.py": File},
    outputs={"exit_code": str},
)
```

Notes:
- Inputs are materialized under /var/inputs.
- Outputs must be written to /var/outputs.
- In code mode, inputs are available as Python variables and
  scalar outputs are captured automatically.
- Additional Python dependencies can be specified via the
  `packages` argument.
"""

from typing import TYPE_CHECKING, Any

from ._api import orchestrate_local, orchestrator_from_str
from ._code_task import CodeTaskTemplate
from ._config import SandboxedConfig
from ._task import SandboxedTaskTemplate

ORCHESTRATOR_SYNTAX_PROMPT = """\
CRITICAL — Sandbox syntax restrictions (Monty runtime):
- The sandbox runs a Python subset. All available functions are provided directly; call them \
synchronously (no `await`).
- Imports: only a small pure-Python subset of the standard library is available \
(math, json, re, datetime, collections, itertools, functools). No third-party packages, \
and no os/time/random/statistics.
- No clock: `datetime.now()` and `date.today()` raise. Take dates as inputs; date arithmetic \
and parsing work.
- No `yield` / `yield from` (generator functions). Generator expressions are fine inside \
sum()/any()/all()/list(), but do NOT call next() on one — use a for loop with break.
- No `del` statements.
- No filesystem, network or OS access.
- The last expression in your code is the return value.

Type restrictions:
- Allowed primitive types: int, float, str, bool, bytes, None.
- Allowed collection types: list, dict, tuple (including generic forms like list[int], dict[str, float]).
- Opaque IO handle types (pass-through only, cannot be inspected): File, Dir, DataFrame.
- Optional[T] and Union of allowed types are permitted.
- Custom classes, dataclasses, Pydantic models, and any other user-defined types are NOT allowed.
- set and frozenset are allowed as function parameter/return types.

Built-in functions:
- `flyte_map(task_name, *iterables, concurrency=0, group_name=None, return_exceptions=True, name_fn=None)` \
— Run a task over one or more iterables in parallel. The first argument is the task name as a \
string (e.g. `"double"`). Returns a list of results. Mirrors `flyte.map` semantics including \
concurrency limits and exception handling. Example: `flyte_map("double", items)` or \
`flyte_map("add", xs, ys, concurrency=4)`."""

if TYPE_CHECKING:
    from ._code_sandbox import ImageConfig, create, sandbox_environment

# The code sandbox defines the `sandbox-runtime` TaskEnvironment at module level, and every
# TaskEnvironment registers itself on creation. Importing it eagerly here meant that anything
# importing `flyte.sandbox` (including `flyte.orchestrator`) registered `sandbox-runtime`, so
# `flyte deploy --all` tried to build its image even when the code sandbox was never used.
# Load it only when one of its names is accessed.
_CODE_SANDBOX_EXPORTS = frozenset({"ImageConfig", "create", "sandbox_environment"})


def __getattr__(name: str) -> Any:
    if name in _CODE_SANDBOX_EXPORTS:
        from . import _code_sandbox

        return getattr(_code_sandbox, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ORCHESTRATOR_SYNTAX_PROMPT",
    "CodeTaskTemplate",
    "ImageConfig",
    "SandboxedConfig",
    "SandboxedTaskTemplate",
    "create",
    "orchestrate_local",
    "orchestrator_from_str",
    "sandbox_environment",
]

"""MCP tool implementations for `flyte.ai.mcp.FlyteMCPAppEnvironment`.

The tools live here rather than in `_flyte_mcp_app.py` purely for size: the environment
module owns configuration, the tool registry and registration, this one owns the bodies.
Every tool closes over the environment (`env`) for its allowlists, search paths and the
per-call project/domain scoping, so they are built by `build_tool_functions` rather
than defined at module level.

Each function's docstring is what the MCP client shows the model, so they are written for an
agent audience: when to reach for the tool, and what it hands back.
"""

from __future__ import annotations

import asyncio
import logging
import pathlib
import time
from collections import deque
from dataclasses import dataclass
from datetime import timedelta, timezone
from typing import TYPE_CHECKING, Any, Callable, cast

from connectrpc.errors import ConnectError

import flyte
import flyte.remote

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from flyte.ai.mcp._flyte_mcp_app import FlyteMCPAppEnvironment

#: Hard ceiling on ``get_logs(max_lines=...)`` so a chatty action cannot blow the context window.
MAX_LOG_LINES = 2000

#: Default budget for collecting log lines before returning what we have. Callers can pass their
#: own `timeout_s`, clamped to [`MIN_LOG_COLLECT_TIMEOUT_S`, the server's
#: `log_read_timeout_ceiling_s`].
LOG_COLLECT_TIMEOUT_S = 30.0
MIN_LOG_COLLECT_TIMEOUT_S = 1.0

#: Default for `FlyteMCPAppEnvironment.log_read_timeout_ceiling_s`, the most a caller's
#: `timeout_s` can buy.
LOG_READ_TIMEOUT_CEILING_S = 120.0

#: Default for `FlyteMCPAppEnvironment.log_idle_timeout_s`. Once lines are flowing, a gap this long
#: is taken as the end of the stream. The log plane keeps the stream open after a pod exits, so
#: without this every read would run the full budget.
LOG_IDLE_TIMEOUT_S = 5.0

#: How many condition-details requests `list_conditions` keeps in flight at once.
CONDITION_DETAILS_CONCURRENCY = 8

#: Ceiling on the characters of log text in one `get_logs` response; the oldest lines go first.
MAX_LOG_CHARS = 100_000

#: How many server-side entries the ``list_*`` tools scan when an allowlist is configured.
#: The allowlist is applied client-side, so passing the caller's ``limit`` straight through would
#: let the server truncate before filtering and hide allowed entries that sit past the first page.
ALLOWLIST_SCAN_LIMIT = 1000

#: Wall-clock budget for one ``search_*`` call. The pattern is caller-supplied, so a
#: catastrophically backtracking regex must not run unbounded.
SEARCH_TIMEOUT_S = 10.0

#: Longest accepted search pattern. Bounds both compile cost and the space of pathological
#: expressions a caller can express.
MAX_SEARCH_PATTERN_LEN = 200

#: Per-line matching budget. Caps how long one backtracking match can hold the GIL, which is
#: what keeps a hostile pattern from stalling other tenants' requests.
PER_LINE_MATCH_TIMEOUT_S = 0.05

#: How many searches may occupy worker threads at once. Slow searches then queue instead of
#: exhausting the default thread pool and starving every other tool.
MAX_CONCURRENT_SEARCHES = 4

#: Constructed at import: since 3.10 a Semaphore binds to the running loop on first use, not
#: at construction, so this is safe at module scope.
_SEARCH_SLOTS = asyncio.Semaphore(MAX_CONCURRENT_SEARCHES)


# NOTE: This module uses `from __future__ import annotations`, which means annotations on the
# tool functions are stored as strings. FastMCP evaluates those strings against this module's
# globals, so the context type has to be importable here.
try:  # pragma: no cover
    from mcp.server.fastmcp import Context as MCPContext
except ModuleNotFoundError:  # pragma: no cover

    class MCPContext:  # type: ignore[no-redef]
        pass


try:  # pragma: no cover
    from mcp.server.fastmcp.exceptions import ToolError
except ModuleNotFoundError:  # pragma: no cover

    class ToolError(Exception):  # type: ignore[no-redef]
        pass


# ------------------------------
# Allowlist helpers
# ------------------------------


def _is_task_allowed(allowlist: list[str] | None, domain: str, project: str, name: str) -> bool:
    if allowlist is None:
        return True

    full_path = f"{domain}/{project}/{name}"
    for allowed in allowlist:
        if allowed == full_path:
            return True
        if "/" not in allowed and allowed == name:
            return True
        if allowed.count("/") == 1 and allowed == f"{project}/{name}":
            return True
    return False


def _is_app_allowed(allowlist: list[str] | None, name: str) -> bool:
    if allowlist is None:
        return True
    return name in allowlist


def _is_trigger_allowed(allowlist: list[str] | None, task_name: str, trigger_name: str) -> bool:
    if allowlist is None:
        return True

    full_path = f"{task_name}/{trigger_name}"
    for allowed in allowlist:
        if allowed == full_path:
            return True
        if "/" not in allowed and allowed == trigger_name:
            return True
    return False


# ------------------------------
# Serialization helpers
# ------------------------------


def _phase_str(phase: Any) -> str | None:
    """Render an `ActionPhase` (a `str` enum) as a plain JSON-able string."""
    if phase is None:
        return None
    return getattr(phase, "value", None) or str(phase)


def _ts(message: Any, field_name: str) -> str | None:
    """ISO-8601 rendering of a protobuf `Timestamp` field, or None when unset."""
    try:
        if not message.HasField(field_name):
            return None
    except ValueError:  # pragma: no cover - field not present in this proto build
        return None
    return getattr(message, field_name).ToDatetime().replace(tzinfo=timezone.utc).isoformat()


def _seconds(delta: timedelta | None) -> float | None:
    return None if delta is None else round(delta.total_seconds(), 3)


def _type_name(tpe: Any) -> str:
    """Render a Python type the way a caller would write it, for the `get_task` interface map."""
    if isinstance(tpe, str):
        return tpe
    if isinstance(tpe, type) and not hasattr(tpe, "__origin__"):
        return tpe.__name__
    return repr(tpe)


def _pb_to_dict(message: Any) -> dict | None:
    """Convert a protobuf message to a plain dict; `None` passes through."""
    if message is None:
        return None
    from google.protobuf.json_format import MessageToDict

    return MessageToDict(message, preserving_proto_field_name=True)


def _condition_dict(c: Any) -> dict:
    """Serialize a `flyte.remote.Condition`; the detail fields are null until `fetch_details` has run."""
    expected = c.expected_type
    return {
        "name": c.name,
        "action_name": c.action_name,
        "run_name": c.run_name,
        "phase": c.phase,
        "expected_type": expected.__name__ if expected is not None else None,
        "prompt": c.prompt,
        "prompt_type": c.prompt_type,
        "description": c.description,
        "timeout_s": _seconds(c.timeout),
    }


# ------------------------------
# Search helper
# ------------------------------


def _line_matcher(pattern: str) -> tuple[Callable[[str], bool], str]:
    """Return a per-line predicate for `pattern` plus a note about how it will match.

    Patterns are regexes, but they come from the caller, and `re` cannot bound backtracking:
    `(a|a)+b` against a 40-character line is a single C call that pins the GIL for minutes, so
    it would stall every other tenant's request, not just this one. Matching therefore goes
    through `regex`, which accepts a per-match timeout. Without that package installed the
    predicate degrades to a literal substring search, which cannot backtrack at all.

    An invalid regex is not something the caller can act on mid-conversation, so it also
    degrades to a substring search. Either fallback is reported in the search output.
    """
    try:
        import regex
    except ModuleNotFoundError:
        return (lambda line: pattern in line), "matched as a literal substring (install flyte[mcp] for regex search)"

    try:
        rx = regex.compile(pattern)
    except regex.error:
        return (lambda line: pattern in line), "pattern is not a valid regex; matched as a literal substring"

    def matches(line: str) -> bool:
        try:
            return rx.search(line, timeout=PER_LINE_MATCH_TIMEOUT_S) is not None
        except TimeoutError:
            # This line out-ran its budget; treat it as a non-match rather than failing the
            # whole search, and let the overall deadline stop the scan if it keeps happening.
            return False

    return matches, ""


async def _search_files(
    pattern: str,
    path: str,
    *,
    top_n: int = 3,
    before_context_lines: int = 5,
    after_context_lines: int = 5,
) -> str:
    """Search files for the regex `pattern` and return Markdown with excerpt blocks.

    Recursively scans up to 5000 files under `path` (or reads `path` if it is
    a file). Files are ranked by match count; the top `top_n` files get merged
    context windows around each hit. The first line reports how many files matched
    versus how many are shown, so a near-miss is never silent.

    The scan itself is CPU-bound and the pattern comes from the caller, so it runs in a worker
    thread under a deadline and a concurrency cap: a catastrophically backtracking regex
    (`(a|a)+b`) then costs one slow request instead of freezing the whole server for every
    other tenant.
    """
    if len(pattern) > MAX_SEARCH_PATTERN_LEN:
        return f"Error: pattern is too long (max {MAX_SEARCH_PATTERN_LEN} characters)."

    # A worker thread cannot be cancelled, so the slot is held until the thread itself finishes
    # rather than until this coroutine stops waiting. Releasing on timeout would let a stream of
    # pathological patterns pile up threads without bound.
    await _SEARCH_SLOTS.acquire()
    task = asyncio.ensure_future(
        asyncio.to_thread(
            _search_files_blocking,
            pattern,
            path,
            top_n=top_n,
            before_context_lines=before_context_lines,
            after_context_lines=after_context_lines,
        )
    )
    task.add_done_callback(lambda _: _SEARCH_SLOTS.release())

    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout=SEARCH_TIMEOUT_S)
    except asyncio.TimeoutError:
        return (
            f"Error: search timed out after {SEARCH_TIMEOUT_S:.0f}s. Simplify the pattern — "
            "nested quantifiers such as `(a|a)+b` can backtrack exponentially."
        )


def _search_files_blocking(
    pattern: str,
    path: str,
    *,
    top_n: int = 3,
    before_context_lines: int = 5,
    after_context_lines: int = 5,
) -> str:
    """Synchronous body of `_search_files`; always called in a worker thread."""
    deadline = time.monotonic() + SEARCH_TIMEOUT_S
    try:
        p = pathlib.Path(path)
        if not p.exists():
            return f"Error: path does not exist: {path}"

        matches_line, match_note = _line_matcher(pattern)

        files: list[pathlib.Path] = []
        if p.is_file():
            files = [p]
        else:
            # avoid pathological scans
            for fp in p.rglob("*"):
                if fp.is_file():
                    files.append(fp)
                if len(files) >= 5000:
                    break

        ranked: list[tuple[int, pathlib.Path, list[str], list[int]]] = []
        timed_out = False
        for fp in files:
            # The awaiting coroutine gives up at the same deadline; checking here too means the
            # thread stops burning CPU instead of running on unnoticed.
            if time.monotonic() > deadline:
                timed_out = True
                break

            try:
                text = fp.read_text(errors="ignore")
            except Exception:
                continue

            if not text:
                continue
            lines = text.splitlines()
            match_idxs = [i for i, line in enumerate(lines) if matches_line(line)]
            if not match_idxs:
                continue

            ranked.append((len(match_idxs), fp, lines, match_idxs))

        if not ranked:
            if timed_out:
                return "Search timed out before any match was found; simplify the pattern."
            return "No matches found"

        ranked.sort(key=lambda t: t[0], reverse=True)
        shown = min(len(ranked), max(1, top_n))
        header = f"{len(ranked)} files matched; showing top {shown}"
        if match_note:
            header += f" ({match_note})"
        if timed_out:
            header += " (search stopped early at the time limit; results may be incomplete)"

        blocks: list[str] = [header, ""]
        for count, fp, lines, match_idxs in ranked[:shown]:
            # collect context windows around each match (merge overlapping)
            windows: list[tuple[int, int]] = []
            for i in match_idxs:
                start = max(0, i - before_context_lines)
                end = min(len(lines), i + after_context_lines + 1)
                windows.append((start, end))
            windows.sort()
            merged: list[tuple[int, int]] = []
            for s, e in windows:
                if not merged or s > merged[-1][1]:
                    merged.append((s, e))
                else:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))

            excerpt_lines: list[str] = []
            for s, e in merged[:20]:
                excerpt_lines.extend(lines[s:e])
                excerpt_lines.append("...")  # separator between windows

            excerpt = "\n".join(excerpt_lines).rstrip()
            blocks.append(f"### {fp.name} ({count} matches)\n\n```text\n{excerpt}\n```\n")

        return "\n".join(blocks).rstrip()
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


# ------------------------------
# Log collection helper
# ------------------------------


@dataclass
class _LogWindow:
    """A contiguous run of log lines, addressed by their position in the stream (0 = oldest)."""

    lines: list[str]
    first_line: int
    #: Why reading stopped: "end_of_stream", "idle", "time_limit" or "before_line".
    stopped: str
    size_capped: bool = False

    @property
    def end_line(self) -> int:
        return self.first_line + len(self.lines)


async def _read_log_window(
    source: Any,
    max_lines: int,
    before_line: int | None,
    timeout_s: float,
    idle_s: float,
) -> _LogWindow:
    """Read the last `max_lines` lines of an async log iterator that precede `before_line`.

    With `before_line=None` that is the newest lines: the log service streams from the start
    and has no offset or tail request, so the whole stream has to be read to find its end.
    Memory stays bounded because only a `max_lines` ring buffer is kept, never the stream. With
    a `before_line` the read stops as soon as it gets there.

    The log plane holds the stream open after a pod exits, and a running action never closes it,
    so "the end" is decided by time: once lines have started arriving, a gap of `idle_s` ends
    the read, and `timeout_s` bounds the whole call. Lines collected so far survive either.
    """
    window: deque[str] = deque(maxlen=max_lines)
    seen = 0
    stream = source.__aiter__()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    try:
        while True:
            if before_line is not None and seen >= before_line:
                stopped = "before_line"
                break
            remaining = deadline - loop.time()
            if remaining <= 0:
                stopped = "time_limit"
                break
            # Before the first line the stream may still be connecting (the SDK retries a missing
            # stream for several seconds), so only the overall budget applies until something arrives.
            wait_s = remaining if seen == 0 else min(idle_s, remaining)
            try:
                line = await asyncio.wait_for(stream.__anext__(), timeout=wait_s)
            except StopAsyncIteration:
                stopped = "end_of_stream"
                break
            except asyncio.TimeoutError:
                stopped = "idle" if seen > 0 and wait_s < remaining else "time_limit"
                break
            window.append(line)
            seen += 1
    finally:
        # Stopping early leaves the generator suspended with its log stream still open until
        # garbage collection; close it now.
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            await aclose()
    return _LogWindow(lines=list(window), first_line=seen - len(window), stopped=stopped)


def _cap_log_window(window: _LogWindow, max_chars: int) -> _LogWindow:
    """Drop the oldest lines until the joined text fits in `max_chars`.

    Cutting from the old end keeps the paging cursor exact: the dropped lines are simply the
    next page back. A single line longer than the cap is cut to its last `max_chars` characters,
    since there is no smaller unit to page by.
    """
    kept: list[str] = []
    total = 0
    capped = False
    for line in reversed(window.lines):
        cost = len(line) + (1 if kept else 0)  # +1 for the joining newline
        if total + cost > max_chars:
            if not kept:
                kept.append(line[-max_chars:])
            capped = True
            break
        kept.append(line)
        total += cost
    if not capped:
        return window
    kept.reverse()
    return _LogWindow(
        lines=kept,
        first_line=window.end_line - len(kept),
        stopped=window.stopped,
        size_capped=True,
    )


# ------------------------------
# Tool definitions
# ------------------------------


def build_tool_functions(env: FlyteMCPAppEnvironment) -> dict[str, Any]:
    """Build every MCP tool bound to `env`, keyed by tool name.

    Returns *all* tools regardless of which ones are enabled; the caller decides what to
    register (see `FlyteMCPAppEnvironment._create_mcp_server`). Building them all keeps the
    "declared in TOOL_REGISTRY but never implemented" check meaningful.
    """
    # The sibling modules take ToolError, MCPContext and friends from this one, so they can only be
    # imported once this module is fully loaded.
    from flyte.ai.mcp import _diagnose, _operate_tools, _secret_tools

    # `run_task` and `rerun_run` have a parameter called `env` (the new run's environment
    # variables), which hides the server environment closed over here; keep a second name for it.
    tool_env = env

    # ------------------------------
    # task
    # ------------------------------

    async def run_task(
        domain: str,
        project: str,
        name: str,
        inputs: dict,
        version: str | None = None,
        run_name: str | None = None,
        labels: dict[str, str] | None = None,
        env: dict[str, str] | None = None,
        queue: str | None = None,
        service_account: str | None = None,
        max_action_concurrency: int | None = None,
        raw_data_path: str | None = None,
        custom_context: dict[str, str] | None = None,
        run_project: str | None = None,
        run_domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Launch a registered task and return immediately with the new run's name and URL.

        Use this to start work; poll `get_run` or block with `wait_for_run` to see the
        outcome. `inputs` is a dict of the task's input names to values. Omit `version` to
        use the latest registered version.

        Optional run settings, each applied only when given (otherwise the task's and the
        platform's defaults apply): `run_name` names the run (random if omitted); `labels`
        attaches key/value labels; `env` sets environment variables for the run's actions;
        `queue` picks the execution queue; `service_account` the Kubernetes service account;
        `max_action_concurrency` caps how many of the run's actions execute at once (0 is the
        platform default, otherwise at least 2); `raw_data_path` is the storage prefix for
        offloaded data, e.g. "s3://bucket/"; `custom_context` is key/value metadata every
        task in the run can read. `project` and `domain` say where the *task* is registered;
        set `run_project` / `run_domain` to create the run in a different project or domain.
        """
        if not _is_task_allowed(tool_env.task_allowlist, domain, project, name):
            raise ToolError(f"Task {domain}/{project}/{name} is not allowlisted.")

        runner = _operate_tools.run_context(
            run_name,
            labels,
            env,
            queue,
            service_account,
            max_action_concurrency,
            raw_data_path,
            custom_context,
            run_project,
            run_domain,
        )

        with tool_env._scoped(project, domain):
            tk = flyte.remote.Task.get(
                project=project,
                domain=domain,
                name=name,
                version=version,
                auto_version="latest" if version is None else None,
            )  # type: ignore[arg-type]
            if runner is None:
                r = await flyte.run.aio(tk, **inputs)
            else:
                r = await runner.run.aio(tk, **inputs)
            return {"url": r.url, "name": r.name}

    async def get_task(
        domain: str, project: str, name: str, version: str | None = None, ctx: MCPContext | None = None
    ) -> dict:
        """Describe a registered task: its interface, cache settings and secrets.

        Call this before `run_task` to learn which inputs are required and which have
        defaults. Omit `version` to describe the latest registered version.
        """
        if not _is_task_allowed(env.task_allowlist, domain, project, name):
            raise ToolError(f"Task {domain}/{project}/{name} is not allowlisted.")
        with env._scoped(project, domain):
            lazy = flyte.remote.Task.get(
                project=project,
                domain=domain,
                name=name,
                version=version,
                auto_version="latest" if version is None else None,
            )  # type: ignore[arg-type]
            td = await lazy.fetch.aio()
            iface = td.interface
            return {
                "name": td.name,
                "version": td.version,
                "task_type": td.task_type,
                # `signature` is the human-readable form; `inputs`/`outputs` are what you build
                # a `run_task(inputs=...)` payload from.
                "interface": {
                    "signature": str(iface),
                    "inputs": {k: _type_name(t) for k, (t, _) in iface.inputs.items()},
                    "outputs": {k: _type_name(t) for k, t in iface.outputs.items()},
                },
                "required_args": td.required_args,
                "default_input_args": td.default_input_args,
                "cache": {
                    "behavior": td.cache.behavior,
                    "version_override": td.cache.version_override,
                    "serialize": td.cache.serialize,
                },
                "secrets": td.secrets,
            }

    async def list_tasks(
        project: str | None = None,
        domain: str | None = None,
        limit: int = 100,
        entrypoint: bool | None = None,
        name: str | None = None,
        ctx: MCPContext | None = None,
    ) -> list[dict]:
        """List the tasks registered in a project/domain.

        Use this to discover what can be run. Set `entrypoint=True` to see only top-level
        tasks (the ones normally launched directly) rather than every sub-task. Pass `name`
        to list every registered version of that one task, newest first, e.g. to pick a
        `version` for `run_task` or to see what a rollback target is. Only allowlisted
        tasks are listed, so this matches what `run_task` will accept.
        """
        allowlist = env.task_allowlist
        # The allowlist is applied here, not by the server, so ask for more than `limit` when one
        # is configured -- otherwise the server truncates first and allowed tasks disappear.
        scan_limit = limit if allowlist is None else max(limit, ALLOWLIST_SCAN_LIMIT)
        # Only passed when set, so an unfiltered call reaches the SDK as it always did.
        by_name: dict[str, Any] = {"by_task_name": name} if name else {}
        with env._scoped(project, domain) as (resolved_project, resolved_domain):
            tasks = cast(Any, flyte.remote.Task.listall).aio(
                project=resolved_project,
                domain=resolved_domain,
                sort_by=("created_at", "desc"),
                limit=scan_limit,
                entrypoint=entrypoint,
                **by_name,
            )
            out: list[dict] = []
            async for t in tasks:
                task_name = getattr(t, "name", None)
                if not _is_task_allowed(allowlist, resolved_domain, resolved_project, task_name or ""):
                    continue
                if hasattr(t, "to_dict"):
                    out.append(t.to_dict())
                else:
                    out.append({"name": task_name, "version": getattr(t, "version", None)})
                if len(out) >= limit:
                    break
            return out

    # ------------------------------
    # run
    # ------------------------------

    async def get_run(
        name: str, project: str | None = None, domain: str | None = None, ctx: MCPContext | None = None
    ) -> dict:
        """Get a run's current phase plus its console URL.

        This is the cheap status check — it does not fetch inputs, outputs or logs. Use
        `get_run_io` for data and `get_logs` for output. It also reports the root task's
        `task_name`, `started_at`/`ended_at`, `duration_s` (elapsed so far while running),
        the run's `labels`, and for a failed run `error` (`kind`, `message` cut at 2000
        characters) — usually enough to say why it failed without a second call. For the
        failing step inside a multi-step run, use `list_actions` with `in_phase=["failed"]`.
        """
        with env._scoped(project, domain):
            run = await flyte.remote.Run.get.aio(name=name)
            result: dict[str, Any] = {
                "name": run.name,
                "phase": _phase_str(run.phase),
                "url": run.url,
                "done": run.done(),
            }
            await _diagnose.add_run_details(run, result)
            return result

    async def wait_for_run(
        name: str,
        timeout_s: float | None = None,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Block until a run reaches a terminal phase, then report it.

        Prefer this over polling `get_run` in a loop. Always pass `timeout_s` for runs that
        might be long — without it this waits indefinitely. On timeout this does *not* error:
        it returns the run's current, non-terminal status with `timed_out: true`, so you can
        decide whether to wait again or `abort_run`.
        """
        with env._scoped(project, domain):
            run = await flyte.remote.Run.get.aio(name=name)
            timed_out = False
            try:
                await asyncio.wait_for(run.wait.aio(quiet=True), timeout=timeout_s)
            except asyncio.TimeoutError:
                timed_out = True
                # `wait` was cancelled mid-stream, so the local copy is stale; re-fetch the run
                # to report the phase it is actually in rather than the one we started from.
                run = await flyte.remote.Run.get.aio(name=name)

            result: dict[str, Any] = {
                "name": run.name,
                "phase": _phase_str(run.phase),
                "url": run.url,
                "done": run.done(),
            }
            if timed_out:
                result["timed_out"] = True
                result["message"] = (
                    f"Run '{name}' was still {_phase_str(run.phase)} after {timeout_s:g}s and is "
                    f"still going. Call wait_for_run again to keep waiting, or abort_run to stop it."
                )
            return result

    async def get_run_io(
        name: str,
        action_name: str | None = None,
        inputs_only: bool = False,
        outputs_only: bool = False,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Get a run's inputs, and its outputs once it has finished.

        `outputs` is null while the run is still going. If the outputs exist but cannot be
        decoded (an unreconstructable output type, for example), `outputs_error` explains
        why instead of the outputs silently coming back null.

        Pass `action_name` (from `list_actions`) for a nested action's data instead of the
        root's — a failure is usually in a child, and its inputs are what you need to
        reproduce it. Set `inputs_only` or `outputs_only` (not both) to leave the other
        out of the response when it is large.
        """
        _diagnose.check_io_selection(inputs_only, outputs_only)
        with env._scoped(project, domain):
            target, run_name = await _diagnose.io_target(name, action_name)
            inputs: Any = None if outputs_only else await target.inputs.aio()
            outputs = None
            outputs_error: str | None = None
            if not inputs_only and target.done():
                try:
                    outputs = await target.outputs.aio()
                except Exception as e:
                    outputs_error = f"{type(e).__name__}: {e}"
            inputs_dict = (
                dict(inputs)
                if inputs is not None and hasattr(inputs, "keys")
                else (inputs.to_dict() if hasattr(inputs, "to_dict") else inputs)
            )
            outputs_dict: Any = None
            if outputs is not None:
                outputs_dict = (
                    outputs.named_outputs
                    if hasattr(outputs, "named_outputs")
                    else (outputs.to_dict() if hasattr(outputs, "to_dict") else list(outputs))
                )
            result = _diagnose.io_result(run_name, action_name, inputs_only, outputs_only, inputs_dict, outputs_dict)
            if outputs_error is not None:
                result["outputs_error"] = outputs_error
            return result

    async def abort_run(
        name: str,
        reason: str | None = None,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Terminate a run and every action under it. Work already done is not rolled back.

        Aborting an already-finished run is a no-op, so this is safe to retry.
        """
        with env._scoped(project, domain):
            run = await flyte.remote.Run.get.aio(name=name)
            if reason:
                await run.abort.aio(reason=reason)
            else:
                await run.abort.aio()
            return {"name": run.name, "aborted": True}

    async def list_runs(
        task_name: str | None = None,
        limit: int = 100,
        in_phase: list[str] | None = None,
        only_mine: bool = False,
        paused_only: bool = False,
        task_version: str | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        updated_after: str | None = None,
        updated_before: str | None = None,
        with_labels: dict[str, str] | None = None,
        with_label_keys: list[str] | None = None,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> list[dict]:
        """List recent runs in a project/domain, newest first.

        Pass `task_name` to see only the runs of one task — useful for "did my last run of
        X succeed?" questions. To answer "what failed in the last hour?" narrow server-side
        instead of scanning: `in_phase` (e.g. ["failed", "timed_out"]), `created_after` /
        `created_before` / `updated_after` / `updated_before` (ISO-8601, e.g.
        "2025-01-31T12:00:00Z"; no zone means UTC), and `task_version`. `only_mine` keeps
        runs started by the identity this server acts as (see `whoami`). `paused_only` keeps
        runs waiting on a condition — follow up with `list_conditions`. `with_labels` needs
        every key=value pair to match; `with_label_keys` needs every key to be present.
        Each entry also carries `task_name`, `started_at` and `ended_at` when known.
        """
        filters = _diagnose.run_filters(
            in_phase,
            paused_only,
            task_version,
            created_after,
            created_before,
            updated_after,
            updated_before,
            with_labels,
            with_label_keys,
        )
        with env._scoped(project, domain) as (resolved_project, resolved_domain):
            if only_mine:
                await _diagnose.filter_to_caller(filters)
            runs = cast(Any, flyte.remote.Run.listall).aio(
                task_name=task_name,
                sort_by=("created_at", "desc"),
                limit=limit,
                project=resolved_project,
                domain=resolved_domain,
                **filters,
            )
            out: list[dict] = []
            async for r in runs:
                out.append(_diagnose.run_entry(r))
                if len(out) >= limit:
                    break
            return out

    async def rerun_run(
        run_name: str,
        recover: bool = False,
        action_name: str | None = None,
        force_rerun_actions: list[str] | None = None,
        allow_missing_outputs: bool = False,
        name: str | None = None,
        labels: dict[str, str] | None = None,
        env: dict[str, str] | None = None,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Re-run a previous run's root action with exactly the same inputs and code.

        Use this to retry a failed run without knowing its inputs or having the source
        locally. Returns the *new* run's name and URL; the original is untouched. The task
        behind the run must be allowlisted, exactly as it would be for `run_task`.

        Options, for after you have diagnosed a failure: `recover=true` reuses the actions
        that already succeeded and re-executes only what failed or never ran (the usual
        way to resume a failed pipeline); `force_rerun_actions` (needs `recover`) names
        succeeded actions to re-execute anyway, children included. `action_name` re-runs
        just that one action as a new run with the inputs it received (cannot be combined
        with `recover`). `allow_missing_outputs` proceeds when the source run's outputs
        were cleaned up; the new run fails if its inputs are gone too. `name`, `labels` and
        `env` set the new run's name, labels and environment variables. Per-input overrides
        are not supported; the inputs are always the original run's.
        """
        new_labels, env_vars = _diagnose.check_rerun_args(recover, action_name, force_rerun_actions, labels, env)
        with tool_env._scoped(project, domain) as (resolved_project, resolved_domain):
            await _diagnose.check_rerun_allowed(tool_env, run_name, action_name, resolved_domain, resolved_project)
            r = await _diagnose.rerun(
                run_name, recover, action_name, force_rerun_actions, allow_missing_outputs, name, new_labels, env_vars
            )
            return {"url": r.url, "name": r.name}

    # ------------------------------
    # action
    # ------------------------------

    async def list_actions(
        run_name: str,
        limit: int = 100,
        in_phase: list[str] | None = None,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> list[dict]:
        """List the actions (individual task executions) inside a run.

        This is how you find which step of a multi-step run failed: scan the phases, then
        call `get_action` or `get_logs` on the interesting one. Pass `in_phase` (e.g.
        ["failed", "timed_out"]) to have the server return only those, which is much
        shorter for a run with hundreds of actions.
        """
        phases = _diagnose.parse_phases(in_phase)
        with env._scoped(project, domain):
            out: list[dict] = []
            filters = {"in_phase": phases} if phases else {}
            async for a in cast(Any, flyte.remote.Action.listall).aio(for_run_name=run_name, **filters):
                started_at = _ts(a.pb2.status, "start_time")
                ended_at = _ts(a.pb2.status, "end_time")
                out.append(
                    {
                        "name": a.name,
                        "task_name": a.task_name,
                        "phase": _phase_str(a.phase),
                        "started_at": started_at,
                        "ended_at": ended_at,
                    }
                )
                if len(out) >= limit:
                    break
            return out

    async def get_action(
        run_name: str,
        action_name: str,
        attempt: int | None = None,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Get one action's phase, attempts, failure details and per-phase timing.

        Use this to answer "why did this step fail?" (`error_info`/`abort_info`) and "where
        did the time go?" (`timing`: seconds queued, initializing, running, total).
        `logs_available` tells you whether `get_logs` will return anything yet. Pass
        `attempt` (1-indexed) to describe a specific retry instead of the latest one — both
        the timing and `logs_available` then refer to that attempt.
        """
        with env._scoped(project, domain):
            details = await flyte.remote.ActionDetails.get.aio(run_name=run_name, name=action_name)
            from flyte.models import ActionPhase

            if attempt is None:
                durations = details.phase_durations
                total_s = _seconds(details.runtime)
            else:
                # `phase_durations` is the latest attempt only, so an explicit attempt has to go
                # through the transitions directly or the timing would describe a different retry.
                transitions = details.get_phase_transitions(attempt)
                durations = {t.phase: t.duration for t in transitions}
                total_s = _seconds(sum((t.duration for t in transitions), timedelta())) if transitions else None

            url = None
            try:
                from flyte._initialize import get_client

                action_id = details.action_id
                url = get_client().console.run_url(
                    project=action_id.run.project,
                    domain=action_id.run.domain,
                    run_name=action_id.run.name,
                )
            except Exception:  # pragma: no cover - console URL is best-effort metadata
                url = None

            return {
                "name": details.name,
                "run_name": details.run_name,
                "task_name": details.task_name,
                "phase": _phase_str(details.phase),
                "attempts": details.attempts,
                "error_info": _pb_to_dict(details.error_info),
                "abort_info": _pb_to_dict(details.abort_info),
                "timing": {
                    "attempt": attempt if attempt is not None else details.attempts,
                    "queued_s": _seconds(durations.get(ActionPhase.QUEUED)),
                    "initializing_s": _seconds(durations.get(ActionPhase.INITIALIZING)),
                    "running_s": _seconds(durations.get(ActionPhase.RUNNING)),
                    "total_s": total_s,
                },
                "logs_available": details.logs_available(attempt),
                "url": url,
            }

    async def abort_action(
        run_name: str,
        action_name: str,
        reason: str | None = None,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Terminate a single action within a run, leaving its siblings running.

        Use `abort_run` to stop the whole run instead. Aborting a finished action is a
        no-op, so this is safe to retry.
        """
        with env._scoped(project, domain):
            action = await flyte.remote.Action.get.aio(run_name=run_name, name=action_name)
            if reason:
                await action.abort.aio(reason=reason)
            else:
                await action.abort.aio()
            return {"run_name": run_name, "name": action_name, "aborted": True}

    # ------------------------------
    # logs
    # ------------------------------

    async def get_logs(
        run_name: str,
        action_name: str | None = None,
        attempt: int | None = None,
        max_lines: int = 200,
        before_line: int | None = None,
        timeout_s: float = LOG_COLLECT_TIMEOUT_S,
        filter_system: bool = True,
        show_ts: bool = False,
        wait_for_logs: bool = False,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Read the newest lines of an action's logs. Omit `action_name` for the run's root action.

        Returns the last `max_lines` lines, oldest first, (hard cap 2000, and at most ~100k characters, cut
        from the oldest end). Lines are numbered from 0 at the start of the log; `first_line`
        and `end_line` give the returned range. To step back, call again with
        `before_line=next_before_line` while `has_more_before` is true, keeping `attempt` and
        `filter_system` the same so the numbering does not shift. `before_line=max_lines`
        reads the log from the start.

        Reading stops when the stream goes quiet or after `timeout_s` seconds (default 30,
        clamped to at least 1 and at most the server's ceiling, 120 unless configured otherwise);
        `stopped` says which, and `timeout_s` in the response is the budget actually used. The
        log service has no tail request, so finding the newest lines means reading the whole
        log: on a large log a larger `timeout_s` gets closer to the true newest lines. When
        `stopped` is "time_limit", newer lines may exist; retry with more time. Many MCP
        clients cancel a tool call at around 60s, so stay under that unless yours allows more.
        If the logs are not up yet this returns `available: false` right away rather than blocking;
        pass `wait_for_logs=True` only when you actually want to wait for a queued action to
        start. Set `show_ts=true` to prefix each line with its timestamp, for working out what
        happened when or how long a step took.
        """
        bounded_lines = max(1, min(int(max_lines), MAX_LOG_LINES))
        budget_s = float(max(MIN_LOG_COLLECT_TIMEOUT_S, min(float(timeout_s), env.log_read_timeout_ceiling_s)))
        with env._scoped(project, domain):
            if action_name is None:
                target: Any = await flyte.remote.Run.get.aio(name=run_name)
                details = await target.action.details.aio()
                label = f"run '{run_name}'"
            else:
                target = await flyte.remote.Action.get.aio(run_name=run_name, name=action_name)
                details = await target.details.aio()
                label = f"action '{action_name}' in run '{run_name}'"

            # Pinning the attempt in the response lets a client keep paging the same log after a
            # retry starts and "latest" moves on.
            resolved_attempt = attempt if attempt is not None else details.attempts
            response: dict = {
                "run_name": run_name,
                "action_name": action_name,
                "attempt": resolved_attempt,
                "timeout_s": budget_s,
            }

            if not wait_for_logs and not details.logs_available(attempt):
                response.update(
                    available=False,
                    logs="",
                    message=(
                        f"Logs are not available yet for {label} (phase {_phase_str(details.phase)}). "
                        f"Call get_logs again once it is running, or pass wait_for_logs=true to block."
                    ),
                )
                return response

            # Only passed when set, so the default call to the SDK is unchanged.
            ts_args = {"show_ts": True} if show_ts else {}
            source = cast(Any, target.get_logs).aio(attempt=attempt, filter_system=filter_system, **ts_args)
            window = await _read_log_window(
                source,
                bounded_lines,
                None if before_line is None else max(0, int(before_line)),
                budget_s,
                env.log_idle_timeout_s,
            )
            window = _cap_log_window(window, MAX_LOG_CHARS)

            has_more_before = window.first_line > 0
            if not window.lines:
                message = (
                    f"No log lines arrived within {budget_s:g}s."
                    if window.stopped == "time_limit"
                    else "No log lines were returned."
                )
            else:
                message = f"Lines {window.first_line}-{window.end_line - 1}."
                if window.stopped == "time_limit":
                    message += (
                        f" Reading stopped after {budget_s:g}s while lines were still arriving,"
                        " so newer lines may exist."
                    )
                if window.size_capped:
                    message += f" Older lines were dropped to stay under {MAX_LOG_CHARS} characters."
                if has_more_before:
                    message += (
                        f" Older lines exist: call get_logs with before_line={window.first_line}"
                        f" and attempt={resolved_attempt}."
                    )

            response.update(
                available=True,
                logs="\n".join(window.lines),
                first_line=window.first_line,
                end_line=window.end_line,
                lines_returned=len(window.lines),
                has_more_before=has_more_before,
                next_before_line=window.first_line if has_more_before else None,
                size_capped=window.size_capped,
                stopped=window.stopped,
                message=message,
            )
            return response

    # ------------------------------
    # app
    # ------------------------------

    async def get_app(
        name: str, project: str | None = None, domain: str | None = None, ctx: MCPContext | None = None
    ) -> dict:
        """Get a deployed app's status, public endpoint and console URL."""
        if not _is_app_allowed(env.app_allowlist, name):
            raise ToolError(f"App {name} is not allowlisted.")
        with env._scoped(project, domain) as (resolved_project, resolved_domain):
            app = await flyte.remote.App.get.aio(name=name, project=resolved_project, domain=resolved_domain)
            return (
                app.to_dict()
                if hasattr(app, "to_dict")
                else {"name": getattr(app, "name", None), "endpoint": getattr(app, "endpoint", None)}
            )

    async def list_apps(
        limit: int = 100,
        only_mine: bool = False,
        status: list[str] | None = None,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> list[dict]:
        """List deployed apps with their deployment status and public endpoints.

        Use this to find an app's name before calling `get_app`, `activate_app`,
        `deactivate_app` or `delete_app`. `only_mine` keeps apps created by the identity this
        server acts as (see `whoami`). `status` keeps apps in any of the given deployment
        statuses (case-insensitive, e.g. ["active", "failed"]); an unknown status is an
        error that lists the valid ones.
        """
        from flyteidl2.app import app_definition_pb2

        statuses = _operate_tools.check_app_statuses(status)
        # Only the filters actually set are passed, so an unfiltered call reaches the SDK as it always did.
        filters: dict[str, Any] = {"in_status": statuses} if statuses else {}

        allowlist = env.app_allowlist
        # See list_tasks: the server truncates before the allowlist is applied, so scan wider.
        scan_limit = limit if allowlist is None else max(limit, ALLOWLIST_SCAN_LIMIT)
        with env._scoped(project, domain):
            if only_mine:
                await _diagnose.filter_to_caller(filters)
            out: list[dict] = []
            async for app in cast(Any, flyte.remote.App.listall).aio(
                sort_by=("created_at", "desc"), limit=scan_limit, **filters
            ):
                if not _is_app_allowed(allowlist, app.name):
                    continue
                deployment_status = app_definition_pb2.Status.DeploymentStatus.Name(app.deployment_status)
                url = None
                try:
                    url = app.url
                except Exception:  # pragma: no cover - console URL is best-effort metadata
                    url = None
                out.append(
                    {
                        "name": app.name,
                        "status": deployment_status.removeprefix("DEPLOYMENT_STATUS_"),
                        "endpoint": app.endpoint,
                        "url": url,
                    }
                )
                if len(out) >= limit:
                    break
            return out

    async def activate_app(
        name: str, project: str | None = None, domain: str | None = None, ctx: MCPContext | None = None
    ) -> dict:
        """Start a deployed app and wait for it to become active. Already-active apps are unchanged."""
        if not _is_app_allowed(env.app_allowlist, name):
            raise ToolError(f"App {name} is not allowlisted.")
        with env._scoped(project, domain) as (resolved_project, resolved_domain):
            app = await flyte.remote.App.get.aio(name=name, project=resolved_project, domain=resolved_domain)
            activated = await app.activate.aio(wait=True)
            return (
                activated.to_dict()
                if hasattr(activated, "to_dict")
                else {"name": getattr(activated, "name", None), "activated": True}
            )

    async def deactivate_app(
        name: str, project: str | None = None, domain: str | None = None, ctx: MCPContext | None = None
    ) -> dict:
        """Stop a deployed app and wait for it to shut down. Its public endpoint stops serving."""
        if not _is_app_allowed(env.app_allowlist, name):
            raise ToolError(f"App {name} is not allowlisted.")
        with env._scoped(project, domain) as (resolved_project, resolved_domain):
            app = await flyte.remote.App.get.aio(name=name, project=resolved_project, domain=resolved_domain)
            deactivated = await app.deactivate.aio(wait=True)
            return (
                deactivated.to_dict()
                if hasattr(deactivated, "to_dict")
                else {"name": getattr(deactivated, "name", None), "deactivated": True}
            )

    # ------------------------------
    # trigger
    # ------------------------------

    async def list_triggers(
        task_name: str | None = None,
        limit: int = 100,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> list[dict]:
        """List triggers (schedules) with their task, automation spec and active state.

        Pass `task_name` to narrow to one task's triggers. Use this to answer "what is
        scheduled?" and to find the exact trigger name for activate/deactivate.
        """
        from flyte.remote._trigger import _describe_automation

        allowlist = env.trigger_allowlist
        # See list_tasks: the server truncates before the allowlist is applied, so scan wider.
        scan_limit = limit if allowlist is None else max(limit, ALLOWLIST_SCAN_LIMIT)
        with env._scoped(project, domain):
            out: list[dict] = []
            async for t in cast(Any, flyte.remote.Trigger.listall).aio(task_name=task_name, limit=scan_limit):
                if not _is_trigger_allowed(allowlist, t.task_name, t.name):
                    continue
                url = None
                try:
                    url = t.url
                except Exception:  # pragma: no cover - console URL is best-effort metadata
                    url = None
                out.append(
                    {
                        "name": t.name,
                        "task_name": t.task_name,
                        "is_active": t.is_active,
                        "automation": _describe_automation(t.automation_spec),
                        "url": url,
                    }
                )
                if len(out) >= limit:
                    break
            return out

    async def get_trigger(
        trigger_name: str,
        task_name: str,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Get one trigger: whether it is active, what fires it, and its console URL."""
        if not _is_trigger_allowed(env.trigger_allowlist, task_name, trigger_name):
            raise ToolError(f"Trigger {task_name}/{trigger_name} is not allowlisted.")
        from flyte.remote._trigger import _describe_automation

        with env._scoped(project, domain):
            details = await flyte.remote.Trigger.get.aio(name=trigger_name, task_name=task_name)
            url = None
            try:
                from flyte._initialize import get_client

                trigger_name_pb = details.id.name
                url = get_client().console.trigger_url(
                    project=trigger_name_pb.project,
                    domain=trigger_name_pb.domain,
                    task_name=trigger_name_pb.task_name,
                    trigger_name=trigger_name_pb.name,
                )
            except Exception:  # pragma: no cover - console URL is best-effort metadata
                url = None
            return {
                "name": details.name,
                "task_name": details.task_name,
                "is_active": details.is_active,
                "automation": _describe_automation(details.automation_spec),
                "url": url,
            }

    async def activate_trigger(
        task_name: str,
        trigger_name: str,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Activate a trigger so its schedule starts firing runs again.

        Activating an already-active trigger is a no-op, so this is safe to retry.
        """
        if not _is_trigger_allowed(env.trigger_allowlist, task_name, trigger_name):
            raise ToolError(f"Trigger {task_name}/{trigger_name} is not allowlisted.")
        with env._scoped(project, domain):
            await cast(Any, flyte.remote.Trigger.update).aio(name=trigger_name, task_name=task_name, active=True)
            return {"task_name": task_name, "name": trigger_name, "activated": True}

    async def deactivate_trigger(
        task_name: str,
        trigger_name: str,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Pause a trigger so its schedule stops firing new runs. Runs in flight are unaffected."""
        if not _is_trigger_allowed(env.trigger_allowlist, task_name, trigger_name):
            raise ToolError(f"Trigger {task_name}/{trigger_name} is not allowlisted.")
        with env._scoped(project, domain):
            await cast(Any, flyte.remote.Trigger.update).aio(name=trigger_name, task_name=task_name, active=False)
            return {"task_name": task_name, "name": trigger_name, "deactivated": True}

    # ------------------------------
    # project
    # ------------------------------

    async def list_projects(limit: int = 100, ctx: MCPContext | None = None) -> list[dict]:
        """List the active projects on this control plane.

        Start here when you do not know which project to work in; the `id` values are what
        other tools take as their `project` argument.
        """
        from flyteidl2.project import project_service_pb2

        out: list[dict] = []
        async for p in cast(Any, flyte.remote.Project.listall).aio():
            out.append(
                {
                    "id": p.pb2.id,
                    "name": p.pb2.name,
                    "description": p.pb2.description,
                    "state": project_service_pb2.ProjectState.Name(p.pb2.state),
                }
            )
            if len(out) >= limit:
                break
        return out

    async def get_project(name: str, ctx: MCPContext | None = None) -> dict:
        """Get one project's metadata, including its configured domains."""
        from flyteidl2.project import project_service_pb2

        p = await flyte.remote.Project.get.aio(name=name)
        return {
            "id": p.pb2.id,
            "name": p.pb2.name,
            "description": p.pb2.description,
            "state": project_service_pb2.ProjectState.Name(p.pb2.state),
            "domains": [d.id for d in p.pb2.domains],
            "labels": dict(p.pb2.labels.values) if p.pb2.HasField("labels") else {},
        }

    # ------------------------------
    # secret
    # ------------------------------

    async def list_secrets(
        limit: int = 100,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> list[dict]:
        """List the names and types of secrets in a project/domain.

        Secret *values* are never returned by any tool. Use this to check whether a secret a
        task needs already exists.
        """
        with env._scoped(project, domain):
            out: list[dict] = []
            async for s in cast(Any, flyte.remote.Secret.listall).aio(limit=min(100, max(1, limit))):
                out.append({"name": s.name, "type": s.type})
                if len(out) >= limit:
                    break
            return out

    async def delete_secret(
        name: str,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Delete a secret from a project/domain. Tasks still referencing it will fail to start.

        The deletion can take up to ~30 s to show in `get_secret` and `list_secrets`; until then
        they may still report the secret, and creating it again is refused.
        """
        with env._scoped(project, domain):
            await cast(Any, flyte.remote.Secret.delete).aio(name)
            return {"name": name, "deleted": True}

    # ------------------------------
    # condition
    # ------------------------------

    async def list_conditions(
        run_name: str,
        limit: int = 50,
        action_name: str | None = None,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> list[dict]:
        """List the conditions of a run — the points where it is paused for external input.

        Each entry carries what the condition is asking: `prompt` (render as markdown when
        `prompt_type` is "markdown"), `description`, `timeout_s` (null when it waits forever)
        and `expected_type`, the payload type `signal_condition` will coerce to. A run stuck
        in a paused phase usually has an unsignalled condition here. Pass `action_name` to list
        only the conditions under one action.

        Those details are loaded per condition. When loading one fails, its entry still comes
        back with the listing fields, null `prompt`/`prompt_type`/`description`/`timeout_s`, and
        `details_error` saying why; `details_error` is null on every other entry. Call
        `get_condition` to retry that one.
        """
        with env._scoped(project, domain):
            conditions: list[Any] = []
            scope = {"action_name": action_name} if action_name is not None else {}
            async for c in cast(Any, flyte.remote.Condition.listall).aio(run_name=run_name, limit=limit, **scope):
                conditions.append(c)
                if len(conditions) >= limit:
                    break

            # The prompt and timeout are only on the action-details RPC, one call per condition.
            # Bounded so a large `limit` does not open that many requests at once.
            slots = asyncio.Semaphore(CONDITION_DETAILS_CONCURRENCY)

            async def _with_details(c: Any) -> dict:
                # One failed lookup must not cost the caller the whole list, so the entry keeps
                # what the listing already had and says why the rest is missing.
                try:
                    async with slots:
                        detailed = await c.fetch_details.aio()
                except Exception as e:
                    logger.exception("Could not load condition details.")
                    error = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                    return {**_condition_dict(c), "details_error": error}
                return {**_condition_dict(detailed), "details_error": None}

            return list(await asyncio.gather(*(_with_details(c) for c in conditions)))

    async def get_condition(
        name: str,
        run_name: str,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Get one condition of a run by name: what it asks, its payload type and its timeout.

        Same fields as a `list_conditions` entry except `details_error`: a failure to load the
        details is raised as an error here. Use it before `signal_condition` to read the
        prompt the signal is answering.
        """
        with env._scoped(project, domain):
            condition = await cast(Any, flyte.remote.Condition.get).aio(name, run_name=run_name)
            if condition is None:
                raise ToolError(f"Condition '{name}' was not found in run '{run_name}'.")
            try:
                detailed = await condition.fetch_details.aio()
            except (ConnectError, RuntimeError) as e:
                raise ToolError(f"Could not load the details of condition '{name}' in run '{run_name}': {e}") from e
            return _condition_dict(detailed)

    async def signal_condition(
        name: str,
        run_name: str,
        value: bool | int | float | str,
        project: str | None = None,
        domain: str | None = None,
        ctx: MCPContext | None = None,
    ) -> dict:
        """Resolve a waiting condition with a value, unblocking the run.

        `value` is coerced to the condition's declared type (see `list_conditions`), so the
        string "true" is accepted for a bool condition. This is a one-shot decision: signal
        the wrong value and the run proceeds down the wrong branch.
        """
        from flyte.remote._condition import coerce_condition_payload, resolve_condition_expected_type

        with env._scoped(project, domain):
            condition = await cast(Any, flyte.remote.Condition.get).aio(name, run_name=run_name)
            if condition is None:
                raise ToolError(f"Condition '{name}' was not found in run '{run_name}'.")
            expected = resolve_condition_expected_type(condition.pb2)
            if expected is None:
                # Backends that leave `metadata.condition.type` unset still carry it in the details.
                try:
                    condition = await condition.fetch_details.aio()
                except (ConnectError, RuntimeError) as e:
                    raise ToolError(f"Could not load the details of condition '{name}' in run '{run_name}': {e}") from e
                expected = condition.expected_type
            payload = coerce_condition_payload(value, expected) if expected is not None else value
            await condition.signal.aio(payload)
            return {
                "name": condition.name,
                "run_name": run_name,
                "signaled": True,
                "value": payload,
            }

    # ------------------------------
    # identity
    # ------------------------------

    async def whoami(ctx: MCPContext | None = None) -> dict:
        """Report which identity, org and control plane this server is acting as.

        Use this first when a call fails with a permission or "not found" error — it tells
        you whether you are pointed at the tenant you think you are. `config_file` is the
        Flyte config file the server was started with, or null when it was not started
        from one.
        """
        from flyte._initialize import _get_init_config

        user = await flyte.remote.User.get.aio()
        cfg = _get_init_config()
        endpoint = None
        if cfg is not None and cfg.client is not None:
            endpoint = getattr(cfg.client, "endpoint", None)
        return {
            "subject": user.subject(),
            "name": user.name(),
            "org": cfg.org if cfg is not None else None,
            "endpoint": endpoint,
            "project": cfg.project if cfg is not None else None,
            "domain": cfg.domain if cfg is not None else None,
            "config_file": env.config_file,
        }

    # ------------------------------
    # search
    # ------------------------------

    async def search_flyte_sdk_examples(
        pattern: str, ctx: MCPContext | None = None, before_context_lines: int = 5, after_context_lines: int = 5
    ) -> str:
        """Search the bundled Flyte SDK examples for a regex pattern.

        Use this to find working code for an SDK API before writing a task. Returns the
        match count per file plus context excerpts from the top 3 files.
        """
        if env.sdk_examples_path is None:
            raise ToolError("sdk_examples_path is not configured for this MCP environment.")
        return await _search_files(
            pattern,
            env.sdk_examples_path,
            top_n=3,
            before_context_lines=before_context_lines,
            after_context_lines=after_context_lines,
        )

    async def search_flyte_docs_examples(
        pattern: str, ctx: MCPContext | None = None, before_context_lines: int = 5, after_context_lines: int = 5
    ) -> str:
        """Search the bundled Union docs examples for a regex pattern.

        Complements `search_flyte_sdk_examples` with the longer-form, documented examples.
        """
        if env.docs_examples_path is None:
            raise ToolError("docs_examples_path is not configured for this MCP environment.")
        return await _search_files(
            pattern,
            env.docs_examples_path,
            top_n=3,
            before_context_lines=before_context_lines,
            after_context_lines=after_context_lines,
        )

    async def search_full_docs(
        pattern: str, ctx: MCPContext | None = None, before_context_lines: int = 20, after_context_lines: int = 20
    ) -> str:
        """Search the full Flyte/Union documentation text for a regex pattern.

        Use this for conceptual questions ("how does caching work?") where the answer is
        prose rather than code.
        """
        if env.full_docs_path is None:
            raise ToolError("full_docs_path is not configured for this MCP environment.")
        return await _search_files(
            pattern,
            env.full_docs_path,
            top_n=3,
            before_context_lines=before_context_lines,
            after_context_lines=after_context_lines,
        )

    # The registration table: tool name -> handler. Paired with ``TOOL_REGISTRY`` (group +
    # annotations) in ``_flyte_mcp_app.py``, which is what decides what actually gets registered.
    operate_tools = _operate_tools.build_operate_tools(env)
    tool_functions: dict[str, Any] = {
        "run_task": run_task,
        "get_task": get_task,
        "list_tasks": list_tasks,
        "get_run": get_run,
        "get_run_io": get_run_io,
        "abort_run": abort_run,
        "list_runs": list_runs,
        "wait_for_run": wait_for_run,
        "rerun_run": rerun_run,
        "list_actions": list_actions,
        "get_action": get_action,
        "abort_action": abort_action,
        "get_logs": get_logs,
        "get_app": get_app,
        "list_apps": list_apps,
        "activate_app": activate_app,
        "deactivate_app": deactivate_app,
        "delete_app": operate_tools["delete_app"],
        "list_triggers": list_triggers,
        "get_trigger": get_trigger,
        "activate_trigger": activate_trigger,
        "deactivate_trigger": deactivate_trigger,
        "create_trigger": operate_tools["create_trigger"],
        "delete_trigger": operate_tools["delete_trigger"],
        "list_projects": list_projects,
        "get_project": get_project,
        "list_secrets": list_secrets,
        **_secret_tools.build_secret_tools(env),
        "delete_secret": delete_secret,
        "list_conditions": list_conditions,
        "get_condition": get_condition,
        "signal_condition": signal_condition,
        "whoami": whoami,
        "search_flyte_sdk_examples": search_flyte_sdk_examples,
        "search_flyte_docs_examples": search_flyte_docs_examples,
        "search_full_docs": search_full_docs,
    }

    return tool_functions

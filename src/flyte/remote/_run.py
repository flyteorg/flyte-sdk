from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, AsyncIterator, Callable, Dict, Literal, Tuple

import rich.repr
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from flyteidl2.common import identifier_pb2, list_pb2, phase_pb2
from flyteidl2.core import literals_pb2
from flyteidl2.workflow import run_definition_pb2, run_service_pb2

import flyte.errors
from flyte._initialize import ensure_client, get_client, get_init_config
from flyte._logging import logger
from flyte.models import ActionPhase, CodeBundle
from flyte.syncify import syncify, syncify_compat

from . import Action, ActionDetails, ActionInputs, ActionOutputs
from ._action import _action_details_rich_repr, _action_rich_repr
from ._common import TimeFilter, ToJSONMixin, filtering, sorting, time_filtering


@dataclass
class Run(ToJSONMixin):
    """
    A class representing a run of a task. It is used to manage the run of a task and its state on the remote
    Union API.
    """

    pb2: run_definition_pb2.Run
    action: Action = field(init=False)
    _details: RunDetails | None = None
    _preserve_original_types: bool = False

    def __post_init__(self):
        """
        Initialize the Run object with the given run definition.
        """
        if not self.pb2.HasField("action"):
            raise RuntimeError("Run does not have an action")
        self.action = Action(self.pb2.action)
        self._debug_url = None

    @syncify
    @classmethod
    async def listall(
        cls,
        in_phase: Tuple[ActionPhase | str, ...] | None = None,
        task_name: str | None = None,
        task_version: str | None = None,
        created_by_subject: str | None = None,
        sort_by: Tuple[str, Literal["asc", "desc"]] | None = None,
        limit: int = 100,
        project: str | None = None,
        domain: str | None = None,
        created_at: TimeFilter | None = None,
        updated_at: TimeFilter | None = None,
        with_labels: dict[str, str] | None = None,
        with_label_keys: list[str] | None = None,
        paused_actions_only: bool = False,
    ) -> AsyncIterator[Run]:
        """
        Get all runs for the current project and domain.

        Args:
            in_phase: Filter runs by one or more phases.
            task_name: Filter runs by task name.
            task_version: Filter runs by task version.
            created_by_subject: Filter runs by the subject that created them. (this is not username, but the subject)
            sort_by: The sorting criteria for the Run list, in the format (field, order).
            limit: The maximum number of runs to return.
            project: The project to list runs for. Defaults to the globally configured project.
            domain: The domain to list runs for. Defaults to the globally configured domain.
            created_at: Filter runs by creation time range.
            updated_at: Filter runs by last-update time range.
            with_labels: Filter runs whose labels include all of these key=value pairs (AND semantics).
            with_label_keys: Filter runs that have all of these label keys present (existence check).
            paused_actions_only: If True, only return runs that have at least one paused action
                (i.e. runs waiting on a human in the loop).

        Returns:
            An iterator of runs.
        """
        ensure_client()
        token = None
        sort_pb2 = sorting(sort_by)
        filters = []
        if in_phase:
            phases = [
                str(p.to_protobuf_value())
                if isinstance(p, ActionPhase)
                else str(phase_pb2.ActionPhase.Value(f"ACTION_PHASE_{p.upper()}"))
                for p in in_phase
            ]
            logger.debug(f"Fetching run phases: {phases}")
            if len(phases) > 1:
                filters.append(
                    list_pb2.Filter(
                        function=list_pb2.Filter.Function.VALUE_IN,
                        field="phase",
                        values=phases,
                    ),
                )
            else:
                filters.append(
                    list_pb2.Filter(
                        function=list_pb2.Filter.Function.EQUAL,
                        field="phase",
                        values=[phases[0]],
                    ),
                )

        if task_name:
            filters.append(
                list_pb2.Filter(
                    function=list_pb2.Filter.Function.EQUAL,
                    field="task_name",
                    values=[task_name],
                ),
            )
        if task_version:
            filters.append(
                list_pb2.Filter(
                    function=list_pb2.Filter.Function.EQUAL,
                    field="task_version",
                    values=[task_version],
                ),
            )

        filters = filtering(created_by_subject, *filters)

        if created_at:
            filters.extend(time_filtering("created_at", created_at))
        if updated_at:
            filters.extend(time_filtering("updated_at", updated_at))

        # Label filters are expressed through the generic filter mechanism using a ``labels.<key>``
        # field convention: ``--with-label k=v`` becomes an EQUAL match, ``--with-label-key k`` an
        # EXISTS match. Multiple label filters are ANDed together with the other filters.
        if with_labels:
            for k, v in with_labels.items():
                filters.append(
                    list_pb2.Filter(
                        function=list_pb2.Filter.Function.EQUAL,
                        field=f"labels.{k}",
                        values=[v],
                    ),
                )
        if with_label_keys:
            for k in with_label_keys:
                filters.append(
                    list_pb2.Filter(
                        function=list_pb2.Filter.Function.EXISTS,
                        field=f"labels.{k}",
                    ),
                )

        cfg = get_init_config()
        i = 0
        while True:
            req = list_pb2.ListRequest(
                limit=min(100, limit),
                token=token,
                sort_by=sort_pb2,
                filters=filters,
            )
            resp = await get_client().run_service.list_runs(
                run_service_pb2.ListRunsRequest(
                    request=req,
                    org=cfg.org,
                    project_id=identifier_pb2.ProjectIdentifier(
                        organization=cfg.org,
                        domain=domain or cfg.domain,
                        name=project or cfg.project,
                    ),
                    paused_actions_only=paused_actions_only,
                )
            )
            token = resp.token
            for r in resp.runs:
                i += 1
                if i > limit:
                    return
                yield cls(r)
            if not token:
                break

    @syncify
    @classmethod
    async def get(cls, name: str) -> Run:
        """
        Get the current run.

        Returns:
            The current run.
        """
        ensure_client()
        run_details: RunDetails = await RunDetails.get.aio(name=name)
        run = run_definition_pb2.Run(
            action=run_definition_pb2.Action(
                id=run_details.action_id,
                metadata=run_details.action_details.pb2.metadata,
                status=run_details.action_details.pb2.status,
            ),
        )
        return cls(pb2=run, _details=run_details)

    @property
    def name(self) -> str:
        """
        Get the name of the run.
        """
        return self.pb2.action.id.run.name

    @property
    def phase(self) -> str:
        """
        Get the phase of the run.
        """
        return self.action.phase

    @property
    def raw_phase(self) -> phase_pb2.ActionPhase:
        """
        Get the raw phase of the run.
        """
        return self.action.raw_phase

    @syncify
    async def wait(self, quiet: bool = False, wait_for: Literal["terminal", "running"] = "terminal") -> None:
        """
        Wait for the run to complete, displaying a rich progress panel with status transitions,
        time elapsed, and error details in case of failure.

        This method updates the Run's internal state, ensuring that properties like
        `run.action.phase` reflect the final state after waiting completes.
        """
        await self.action.wait.aio(quiet=quiet, wait_for=wait_for)
        # Update the Run's pb2.action to keep it in sync after waiting
        self.pb2.action.CopyFrom(self.action.pb2)

    async def watch(self, cache_data_on_done: bool = False) -> AsyncGenerator[ActionDetails, None]:
        """
        Watch the run for updates, updating the internal Run state with latest details.

        This method updates the Run's action state, ensuring that properties like
        `run.action.phase` reflect the current state after watching.
        """
        async for ad in self.action.watch(cache_data_on_done=cache_data_on_done):
            # The action's pb2 is already updated by Action.watch()
            # Update the Run's pb2.action to keep it in sync
            self.pb2.action.CopyFrom(self.action.pb2)
            yield ad

    @syncify
    async def show_logs(
        self,
        attempt: int | None = None,
        max_lines: int = 100,
        show_ts: bool = False,
        raw: bool = False,
        filter_system: bool = False,
    ):
        await self.action.show_logs.aio(attempt, max_lines, show_ts, raw, filter_system=filter_system)

    @syncify
    async def get_logs(
        self,
        attempt: int | None = None,
        filter_system: bool = False,
        show_ts: bool = False,
    ) -> AsyncGenerator[str, None]:
        """
        Get logs for the run as an iterator of strings.

        Can be called synchronously (returns `Iterator[str]`) or asynchronously
        via `.aio()` (returns `AsyncIterator[str]`).

        Args:
            attempt: The attempt number to retrieve logs for (defaults to latest attempt).
            filter_system: If True, filter out system-generated log lines.
            show_ts: If True, prefix each line with an ISO-8601 timestamp.
        """
        async for line in self.action.get_logs.aio(attempt, filter_system=filter_system, show_ts=show_ts):
            yield line

    @syncify
    async def get_report(self, attempt: int | None = None) -> str:
        """
        Get the HTML report associated with this run's root action.

        This first requests a signed download link from the data proxy for the report artifact,
        then downloads the report from that URL and returns its contents as an HTML string.

        To fetch the report for a specific action nested inside the run (rather than the root
        action), use `Action.get_report` on that action, e.g. via `Action.get` or by
        iterating `Action.listall`.

        Args:
            attempt: The attempt number to fetch the report for. Defaults to the latest attempt.

        Returns:
            The report contents as an HTML string.
        """
        return await self.action.get_report.aio(attempt=attempt)

    @syncify
    async def code_bundle(self) -> CodeBundle | None:
        """
        The code bundle this run executed, or None when it ran from code baked into its image.

        Metadata only — where the bundle lives, which version it is, and whether it is a tarball
        or a pickle. Use `Run.download_code` to fetch the source itself.
        """
        details = await self.details.aio()
        return details.action_details.code_bundle

    @syncify
    async def download_code(
        self,
        dest: str | pathlib.Path | None = None,
        extract: bool = True,
        attempt: int | None = None,
    ) -> pathlib.Path:
        """
        Download the code this run executed — the source shown in the console's "Code" tab.

        The code is whatever `flyte run` / `flyte deploy` packaged and uploaded for this run: a
        tarball of the source tree, or a cloudpickle of the task when it was launched from a
        notebook or REPL. Runs whose task ran from code baked into its image carry no bundle,
        and raise.

        ```python
        run = flyte.remote.Run.get("my-run")
        src = run.download_code()
        print((src / "workflows" / "main.py").read_text())
        ```

        This fetches the bundle of the run's root action. A nested action can be packaged
        differently (a task from another environment, deployed separately) — use
        `Action.download_code` on that action to fetch its own code.

        Args:
            dest: Directory to download into, created if missing. Defaults to a directory named
                after the run, under the current working directory.
            extract: Unpack the tarball into `dest`. Set False to keep the archive as-is.
                Pickled bundles are never unpacked.
            attempt: Attempt to fetch the bundle for. Defaults to the latest attempt.

        Returns:
            The directory the source was extracted into, or the path of the downloaded archive
            when `extract` is False or the bundle is a pickle.
        """
        return await self.action.download_code.aio(dest=dest, extract=extract, attempt=attempt)

    @syncify
    async def details(self) -> RunDetails:
        """
        Get the details of the run. This is a placeholder for getting the run details.
        """
        if self._details is None or not self._details.done():
            self._details = await RunDetails.get_details.aio(self.pb2.action.id.run)
        self._details._preserve_original_types = self._preserve_original_types
        self._details.action_details._preserve_original_types = self._preserve_original_types
        return self._details

    @syncify
    async def first_failure(self) -> ActionDetails | None:
        """
        Details of the first action that failed in this run, or None when no action failed.

        Failed actions are considered in creation order, and a failed sub-action (a step inside
        the run) is preferred over the failed root action — the root's error usually just
        repeats the sub-action's. The root's details are returned only when it is the only
        failure recorded. Together with `ActionDetails.task_name` and
        `ActionDetails.error_message`, this answers "which step broke, and why" — the
        observation an automated repair loop (or a human) needs before patching code and
        rerunning or forking the run:

        ```python
        run = flyte.run(my_pipeline, x=1)
        run.wait()
        if failure := run.first_failure():
            print(f"{failure.task_name} failed: {failure.error_message}")
        ```
        """
        fallback: ActionDetails | None = None
        async for action in Action.listall.aio(for_run_name=self.name, in_phase=(ActionPhase.FAILED,)):
            details = await action.details.aio()
            if action.parent_name:
                return details
            if fallback is None:
                fallback = details
        return fallback

    @syncify
    async def raise_for_status(self) -> None:
        """
        Raise the run's failure as the exception a parent task would have raised for it, like
        `requests.Response.raise_for_status`. Does nothing when the run succeeded.

        The exception matches what awaiting the same task inside a parent task raises: a timeout
        raises the `flyte.errors.TaskTimeoutError` subclass for the bound that fired (for example
        `MaxQueuedTimeExceededError`), an abort raises `ActionAbortedError`, and any other failure
        raises the error converted from the run's error code. This makes a run launched with
        `flyte.run` from inside a task composable like a sub-action:

        ```python
        run = await flyte.run.aio(train, epochs=3)
        await run.wait.aio(quiet=True)
        try:
            await run.raise_for_status.aio()
        except flyte.errors.MaxQueuedTimeExceededError:
            ...  # no capacity, fall back to a smaller GPU
        ```

        Raises:
            flyte.errors.RuntimeUserError: `RunNotDoneError` when the run is not yet in a
                terminal phase; call `wait()` first.
        """
        from flyte._internal.runtime import convert

        if not self.done():
            raise flyte.errors.RuntimeUserError(
                "RunNotDoneError", f"Run {self.name} is {self.phase}, call wait() before raise_for_status()."
            )
        if self.raw_phase == phase_pb2.ACTION_PHASE_SUCCEEDED:
            return
        # GetRunDetails omits the root action's error_info, so read it from the action's own details.
        details = await ActionDetails.get_details.aio(self.pb2.action.id)
        if self.raw_phase == phase_pb2.ACTION_PHASE_ABORTED:
            reason = details.abort_info.reason if details.abort_info else ""
            raise flyte.errors.ActionAbortedError(f"Run {self.name} was aborted" + (f": {reason}" if reason else ""))
        info = details.error_info
        if self.raw_phase == phase_pb2.ACTION_PHASE_TIMED_OUT:
            message = f"Run {self.name} timed out" + (f": {info.message}" if info else "")
            raise convert.timeout_error(info.code if info else None, message)
        exc = convert.convert_error_info_to_native(info) if info else None
        raise exc or flyte.errors.RuntimeSystemError(
            "UnknownRunFailure", f"Run {self.name} ended {self.phase} without error details."
        )

    @syncify
    async def inputs(self) -> ActionInputs:
        """
        Get the inputs of the run. This is a placeholder for getting the run inputs.
        """
        details = await self.details.aio()
        return await details.inputs.aio()

    @syncify
    async def outputs(self) -> ActionOutputs:
        """
        Get the outputs of the run. This is a placeholder for getting the run outputs.
        """
        details = await self.details.aio()
        return await details.outputs.aio()

    @syncify
    async def output_literals(self) -> Dict[str, literals_pb2.Literal]:
        """Raw output literals of the run's action, without reconstructing types.

        See `ActionDetails.output_literals`.
        """
        details = await self.details.aio()
        return await details.output_literals.aio()

    @syncify
    async def input_literals(self) -> Dict[str, literals_pb2.Literal]:
        """Raw input literals of the run's action, without reconstructing types.

        See `ActionDetails.input_literals`.
        """
        details = await self.details.aio()
        return await details.input_literals.aio()

    @syncify
    async def typed_outputs(
        self,
        types: Dict[str, type],
        deserializers: Dict[type, Callable[[Any], Any]] | None = None,
    ) -> Dict[str, Any]:
        """Re-hydrate the run's requested outputs into caller-supplied types.

        See `ActionDetails.typed_outputs`.
        """
        details = await self.details.aio()
        return await details.typed_outputs.aio(types, deserializers)

    @syncify
    async def typed_inputs(
        self,
        types: Dict[str, type],
        deserializers: Dict[type, Callable[[Any], Any]] | None = None,
    ) -> Dict[str, Any]:
        """Re-hydrate the run's requested inputs into caller-supplied types.

        See `ActionDetails.typed_inputs`.
        """
        details = await self.details.aio()
        return await details.typed_inputs.aio(types, deserializers)

    @property
    def url(self) -> str:
        """
        Get the URL of the run.
        """
        client = get_client()
        return client.console.run_url(
            project=self.pb2.action.id.run.project,
            domain=self.pb2.action.id.run.domain,
            run_name=self.name,
        )

    @syncify
    async def get_debug_url(self) -> str | None:
        """
        Get the debug URL of the run. Returns `None` if the VS Code
        Debugger log entry is not yet available in the action details.
        """
        if self._debug_url is not None:
            return self._debug_url
        from flyte._debug.client import watch_for_vscode_url

        self._debug_url = await watch_for_vscode_url(self)
        return self._debug_url

    @syncify
    async def abort(self, reason: str = "Manually aborted from the SDK api."):
        """
        Aborts / Terminates the run.
        """
        try:
            await get_client().run_service.abort_run(
                run_service_pb2.AbortRunRequest(
                    run_id=self.pb2.action.id.run,
                    reason=reason,
                )
            )
        except ConnectError as e:
            if e.code == Code.NOT_FOUND:
                return
            raise

    def done(self) -> bool:
        """
        Check if the run is done.
        """
        return self.action.done()

    def sync(self) -> Run:
        """
        Sync the run with the remote server. This is a placeholder for syncing the run.
        """
        return self

    # TODO add add_done_callback, maybe implement sync apis etc

    def __rich_repr__(self) -> rich.repr.Result:
        """
        Rich representation of the Run object.
        """
        yield "url", f"[blue bold][link={self.url}]link[/link][/blue bold]"
        yield "labels", dict(self.pb2.labels) if self.pb2.labels else {}
        yield from _action_rich_repr(self.pb2.action)

    def __repr__(self) -> str:
        """
        String representation of the Action object.
        """
        import rich.pretty

        return rich.pretty.pretty_repr(self)


@dataclass
class RunDetails(ToJSONMixin):
    """
    A class representing a run of a task. It is used to manage the run of a task and its state on the remote
    Union API.
    """

    pb2: run_definition_pb2.RunDetails
    action_details: ActionDetails = field(init=False)
    _preserve_original_types: bool = False

    def __post_init__(self):
        """
        Initialize the RunDetails object with the given run definition.
        """
        self.action_details = ActionDetails(self.pb2.action, _preserve_original_types=self._preserve_original_types)

    @syncify
    @classmethod
    async def get_details(cls, run_id: identifier_pb2.RunIdentifier) -> RunDetails:
        """
        Get the details of the run. This is a placeholder for getting the run details.
        """
        ensure_client()
        resp = await get_client().run_service.get_run_details(
            run_service_pb2.GetRunDetailsRequest(
                run_id=run_id,
            )
        )
        return cls(resp.details)

    @syncify
    @classmethod
    async def get(cls, name: str | None = None) -> RunDetails:
        """
        Get a run by its ID or name. If both are provided, the ID will take precedence.

        Args:
            uri: The URI of the run.
            name: The name of the run.
        """
        ensure_client()
        cfg = get_init_config()
        return await RunDetails.get_details.aio(
            run_id=identifier_pb2.RunIdentifier(
                org=cfg.org,
                project=cfg.project,
                domain=cfg.domain,
                name=name,
            ),
        )

    @property
    def name(self) -> str:
        """
        Get the name of the action.
        """
        return self.action_details.run_name

    @property
    def task_name(self) -> str | None:
        """
        Get the name of the task.
        """
        return self.action_details.task_name

    @property
    def action_id(self) -> identifier_pb2.ActionIdentifier:
        """
        Get the action ID.
        """
        return self.action_details.action_id

    def done(self) -> bool:
        """
        Check if the run is in a terminal state (completed or failed). This is a placeholder for checking the
        run state.
        """
        return self.action_details.done()

    @syncify_compat
    async def inputs(self) -> ActionInputs:
        """
        Placeholder for inputs. This can be extended to handle inputs from the run context.

        Call it directly in sync code, or use `await run_details.inputs.aio()` in async code.
        """
        return await self.action_details.inputs.aio()

    @syncify_compat
    async def outputs(self) -> ActionOutputs:
        """
        Placeholder for outputs. This can be extended to handle outputs from the run context.

        Call it directly in sync code, or use `await run_details.outputs.aio()` in async code.
        """
        return await self.action_details.outputs.aio()

    @syncify_compat
    async def output_literals(self) -> Dict[str, literals_pb2.Literal]:
        """
        Raw output literals without reconstructing types. See `ActionDetails.output_literals`.

        Call it directly in sync code, or use `await run_details.output_literals.aio()` in async code.
        """
        return await self.action_details.output_literals.aio()

    @syncify_compat
    async def input_literals(self) -> Dict[str, literals_pb2.Literal]:
        """
        Raw input literals without reconstructing types. See `ActionDetails.input_literals`.

        Call it directly in sync code, or use `await run_details.input_literals.aio()` in async code.
        """
        return await self.action_details.input_literals.aio()

    @syncify_compat
    async def typed_outputs(
        self,
        types: Dict[str, type],
        deserializers: Dict[type, Callable[[Any], Any]] | None = None,
    ) -> Dict[str, Any]:
        """
        Re-hydrate requested outputs into caller-supplied types. See `ActionDetails.typed_outputs`.

        Call it directly in sync code, or use `await run_details.typed_outputs.aio(...)` in async code.
        """
        return await self.action_details.typed_outputs.aio(types, deserializers)

    @syncify_compat
    async def typed_inputs(
        self,
        types: Dict[str, type],
        deserializers: Dict[type, Callable[[Any], Any]] | None = None,
    ) -> Dict[str, Any]:
        """
        Re-hydrate requested inputs into caller-supplied types. See `ActionDetails.typed_inputs`.

        Call it directly in sync code, or use `await run_details.typed_inputs.aio(...)` in async code.
        """
        return await self.action_details.typed_inputs.aio(types, deserializers)

    def __rich_repr__(self) -> rich.repr.Result:
        """
        Rich representation of the Run object.
        """
        yield "labels", str(self.pb2.run_spec.labels)
        yield "annotations", str(self.pb2.run_spec.annotations)
        yield "env-vars", str(self.pb2.run_spec.envs)
        yield "is-interruptible", str(self.pb2.run_spec.interruptible)
        yield "cache-overwrite", self.pb2.run_spec.overwrite_cache
        yield from _action_details_rich_repr(self.pb2.action)

    def __repr__(self) -> str:
        """
        String representation of the Action object.
        """
        import rich.pretty

        return rich.pretty.pretty_repr(self)

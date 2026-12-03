from __future__ import annotations

import asyncio
import inspect
import sys
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Dict, List, cast

import rich_click as click
from typing_extensions import get_args

from .._code_bundle._utils import HOME_DIRECTORY_WARNING, CopyFiles, is_home_directory
from .._sentry import capture_exception, count
from .._task import TaskTemplate
from ..errors import RuntimeSystemError
from ..models import NativeInterface
from ..syncify import syncify
from . import _common as common
from ._params import to_click_option

if TYPE_CHECKING:
    from ..remote import Run

RUN_REMOTE_CMD = "deployed-task"
RUN_PYTHON_SCRIPT_CMD = "python-script"
HELLO_CMD = common.HELLO_CMD
initialize_config = common.initialize_config


@syncify
async def _render_debug_url(console, result: Run, config: common.CLIConfig) -> None:
    """Poll the run for the VS Code Debugger URL and print it."""
    from flyte._debug.client import watch_for_vscode_url
    from flyte._status import status

    status.step("Waiting for VS Code Debugger URL...")
    vscode_url = await watch_for_vscode_url(result)
    if vscode_url:
        if config.output_format in ("json", "table-simple"):
            debug_info = f"VS Code Debugger URL: {vscode_url}"
        else:
            debug_info = (
                f"[yellow bold]Debug mode enabled.[/yellow bold]\n"
                f"VS Code Debugger: [blue bold][link={vscode_url}]Open VS Code Debugger[/link][/blue bold]"
            )
        console.print(common.get_panel("Debug", debug_info, config.output_format))
    else:
        if config.output_format in ("json", "table-simple"):
            debug_info = "Debug mode enabled but VS Code Debugger URL was not found. Check the task logs."
        else:
            debug_info = (
                "[yellow bold]Debug mode enabled.[/yellow bold]\n"
                "VS Code Debugger URL was not found. Check the task logs."
            )
        console.print(common.get_panel("Debug", debug_info, config.output_format))


@lru_cache()
def _list_tasks(
    ctx: click.Context,
    project: str,
    domain: str,
    by_task_name: str | None = None,
    by_task_env: str | None = None,
) -> list[str]:
    import flyte.remote

    common.initialize_config(ctx, project, domain)
    return [task.name for task in flyte.remote.Task.listall(by_task_name=by_task_name, by_task_env=by_task_env)]


def _resolve_default_val(interface: NativeInterface, name: str, default_marker: Any, python_type: Any) -> Any:
    """
    Resolve the click default for an input on a (possibly remote) task interface.

    Local task interfaces (built via `NativeInterface.from_callable`) carry the real Python default
    directly in `default_marker`. Remote/deployed task interfaces are reconstructed by
    `flyte.types.guess_interface`, which uses `NativeInterface.has_default` as a sentinel marker
    while stashing the actual literal default in `interface._remote_defaults`. In the remote case
    we materialize the literal back into a Python value so click can render it in `--help` and use
    it as the option default — instead of leaking the `_has_default` class itself, which click would
    silently instantiate and string-format into a corrupted default value.
    """
    if default_marker is inspect.Parameter.empty:
        return None
    if default_marker is not NativeInterface.has_default:
        return default_marker

    remote_defaults = interface._remote_defaults or {}
    literal = remote_defaults.get(name)
    if literal is None:
        return None
    try:
        from ..types import TypeEngine

        return asyncio.run(TypeEngine.to_python_value(literal, python_type))
    except Exception:
        # Fall back to no default rather than poisoning the option; the runtime path
        # will still fill the missing kwarg from `_remote_defaults`.
        return None


@dataclass
class RunArguments:
    project: str = field(
        default=cast(str, common.PROJECT_OPTION.default), metadata={"click.option": common.PROJECT_OPTION}
    )
    domain: str = field(
        default=cast(str, common.DOMAIN_OPTION.default), metadata={"click.option": common.DOMAIN_OPTION}
    )
    local: bool = field(
        default=False,
        metadata={
            "click.option": click.Option(
                ["--local"],
                is_flag=True,
                help="Run the task locally",
            )
        },
    )
    copy_style: CopyFiles = field(
        default="loaded_modules",
        metadata={
            "click.option": click.Option(
                ["--copy-style"],
                type=click.Choice(get_args(CopyFiles)),
                default="loaded_modules",
                help="Copy style to use when running the task",
            )
        },
    )
    version: str | None = field(
        default=None,
        metadata={
            "click.option": click.Option(
                ["--version"],
                type=str,
                default=None,
                help="Version to use for the run. If not provided, it is computed from the code bundle. "
                "Required with `--copy-style none`. Not used with `deployed-task`: use `env.task:version` there.",
            )
        },
    )
    root_dir: str | None = field(
        default=None,
        metadata={
            "click.option": click.Option(
                ["--root-dir"],
                type=str,
                help="Override the root source directory, helpful when working with monorepos.",
            )
        },
    )
    raw_data_path: str | None = field(
        default=None,
        metadata={
            "click.option": click.Option(
                ["--raw-data-path"],
                type=str,
                help="Override the output prefix used to store offloaded data types. e.g. s3://bucket/",
            )
        },
    )
    service_account: str | None = field(
        default=None,
        metadata={
            "click.option": click.Option(
                ["--service-account"],
                type=str,
                help="Kubernetes service account. If not provided, the configured default will be used",
            )
        },
    )
    name: str | None = field(
        default=None,
        metadata={
            "click.option": click.Option(
                ["--name"],
                type=str,
                help="Name of the run. If not provided, a random name will be generated.",
            )
        },
    )
    follow: bool = field(
        default=False,
        metadata={
            "click.option": click.Option(
                ["--follow", "-f"],
                is_flag=True,
                default=False,
                help="Wait and watch logs for the parent action. If not provided, the CLI will exit after "
                "successfully launching a remote execution with a link to the UI.",
            )
        },
    )
    tui: bool = field(
        default=False,
        metadata={
            "click.option": click.Option(
                ["--tui"],
                is_flag=True,
                default=False,
                help="Show interactive TUI for local execution (requires flyte[tui]).",
            )
        },
    )
    tracked: bool = field(
        default=False,
        metadata={
            "click.option": click.Option(
                ["--tracked"],
                is_flag=True,
                default=False,
                help="Run the task locally (implies `--local`) while reporting run state to the Flyte "
                "control plane so the run shows up in the console. Requires a configured endpoint, "
                "project and domain.",
            )
        },
    )
    tracked_strict: bool = field(
        default=False,
        metadata={
            "click.option": click.Option(
                ["--tracked-strict"],
                is_flag=True,
                default=False,
                help="Strict tracked-run reporting for debugging (only valid with `--tracked`): "
                "any reporting failure fails the run loudly instead of being logged and swallowed.",
            )
        },
    )
    image: List[str] = field(
        default_factory=list,
        metadata={
            "click.option": click.Option(
                ["--image"],
                type=str,
                multiple=True,
                help="Image to be used in the run. Format: imagename=imageuri. Can be specified multiple times.",
            )
        },
    )
    no_sync_local_sys_paths: bool = field(
        default=True,
        metadata={
            "click.option": click.Option(
                ["--no-sync-local-sys-paths"],
                is_flag=True,
                flag_value=True,
                default=False,
                help="Disable synchronization of local sys.path entries under the root directory "
                "to the remote container.",
            )
        },
    )
    run_project: str | None = field(
        default=None,
        metadata={
            "click.option": click.Option(
                param_decls=["--run-project"],
                required=False,
                type=str,
                default=None,
                help="Run the remote task in this project, only applicable when using `deployed-task` subcommand.",
                show_default=True,
            )
        },
    )
    run_domain: str | None = field(
        default=None,
        metadata={
            "click.option": click.Option(
                ["--run-domain"],
                required=False,
                type=str,
                default=None,
                help="Run the remote task in this domain, only applicable when using `deployed-task` subcommand.",
                show_default=True,
            )
        },
    )
    debug: bool = field(
        default=False,
        metadata={
            "click.option": click.Option(
                ["--debug"],
                is_flag=True,
                default=False,
                help="Run the task as a VSCode debug task. Starts a code-server in the container "
                "so you can connect via the UI to interactively debug/run the task.",
            )
        },
    )
    env: List[str] = field(
        default_factory=list,
        metadata={
            "click.option": click.Option(
                ["--env", "-e"],
                type=str,
                multiple=True,
                help="Environment variable to set on the run context. Format: KEY=VALUE. "
                "Can be specified multiple times, e.g. `-e LOG_LEVEL=debug -e FOO=bar`.",
            )
        },
    )
    max_action_concurrency: int | None = field(
        default=None,
        metadata={
            "click.option": click.Option(
                ["--max-action-concurrency"],
                type=click.IntRange(min=0),
                default=None,
                help="Maximum number of actions that can run concurrently within the run. "
                "If not provided, the platform default (run.max_action_concurrency setting) applies.",
            )
        },
    )
    label: List[str] = field(
        default_factory=list,
        metadata={
            "click.option": click.Option(
                ["--label"],
                type=str,
                multiple=True,
                help="User-defined label to attach to the run. Format: KEY=VALUE. "
                "Can be specified multiple times, e.g. `--label team=ml --label env=prod`.",
            )
        },
    )
    queue: str | None = field(
        default=None,
        metadata={
            "click.option": click.Option(
                ["--queue"],
                type=str,
                default=None,
                help="Queue for the run and its remote image builds. Overrides any queue set on the task.",
            )
        },
    )
    custom_context: List[str] = field(
        default_factory=list,
        metadata={
            "click.option": click.Option(
                ["--custom-context"],
                type=str,
                multiple=True,
                help="Custom context to propagate to every action in the run, readable in tasks via "
                "`flyte.get_custom_context()`. Format: KEY=VALUE. Can be specified multiple times, "
                "e.g. `--custom-context experiment=calibration`. Takes precedence over "
                "`--custom-context-from-env` for the same key.",
            )
        },
    )
    custom_context_from_env: List[str] = field(
        default_factory=list,
        metadata={
            "click.option": click.Option(
                ["--custom-context-from-env"],
                type=str,
                multiple=True,
                help="Add a local environment variable to the run's custom context. Format: VAR (key is VAR) "
                "or KEY=VAR. Fails if VAR is not set. Can be specified multiple times. Custom context is "
                "stored as run metadata, so do not use it for secrets.",
            )
        },
    )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> RunArguments:
        modified = {k: v for k, v in d.items() if k in {f.name for f in fields(cls)}}
        return cls(**modified)

    def parsed_env_vars(self) -> Dict[str, str] | None:
        """Parse `--env KEY=VALUE` entries into a dict (returns None if none provided)."""
        if not self.env:
            return None
        parsed: Dict[str, str] = {}
        for item in self.env:
            if "=" not in item:
                raise click.BadParameter(f"Invalid --env value {item!r}: expected KEY=VALUE.")
            key, value = item.split("=", 1)
            if not key:
                raise click.BadParameter(f"Invalid --env value {item!r}: key must not be empty.")
            parsed[key] = value
        return parsed

    def parsed_labels(self) -> Dict[str, str] | None:
        """Parse `--label KEY=VALUE` entries into a dict (returns None if none provided)."""
        if not self.label:
            return None
        parsed: Dict[str, str] = {}
        for item in self.label:
            if "=" not in item:
                raise click.BadParameter(f"Invalid --label value {item!r}: expected KEY=VALUE.")
            key, value = item.split("=", 1)
            if not key:
                raise click.BadParameter(f"Invalid --label value {item!r}: key must not be empty.")
            parsed[key] = value
        return parsed

    def parsed_custom_context(self) -> Dict[str, str] | None:
        """
        Merge `--custom-context-from-env` and `--custom-context` entries into a dict
        (returns None if neither is provided). `--custom-context` wins on key conflicts.
        """
        import os

        from .._internal.runtime.convert import HIDDEN_CONTEXT_KEYS

        if not self.custom_context and not self.custom_context_from_env:
            return None
        parsed: Dict[str, str] = {}
        for item in self.custom_context_from_env:
            key, _, var = item.partition("=")
            if not var:
                var = key
            if not key or not var:
                raise click.BadParameter(f"Invalid --custom-context-from-env value {item!r}: expected VAR or KEY=VAR.")
            if var not in os.environ:
                raise click.BadParameter(
                    f"Invalid --custom-context-from-env value {item!r}: environment variable {var!r} is not set."
                )
            parsed[key] = os.environ[var]
        for item in self.custom_context:
            if "=" not in item:
                raise click.BadParameter(f"Invalid --custom-context value {item!r}: expected KEY=VALUE.")
            key, value = item.split("=", 1)
            if not key:
                raise click.BadParameter(f"Invalid --custom-context value {item!r}: key must not be empty.")
            parsed[key] = value
        reserved = sorted(set(parsed) & HIDDEN_CONTEXT_KEYS)
        if reserved:
            raise click.BadParameter(f"Custom context key(s) {reserved} are reserved by Flyte.")
        return parsed

    @classmethod
    def options(cls) -> List[click.Option]:
        """
        Return the set of base parameters added to run subcommand.
        """
        return [common.get_option_from_metadata(f.metadata) for f in fields(cls) if f.metadata]


def _parse_in_upload_queue(parse, ctx: click.Context, args: List[str], queue: str | None) -> List[str]:
    """Parse with `queue` as the upload queue. No queue parses as before, without importing it."""
    if not queue:
        return parse(ctx, args)

    from flyte._upload_queue import upload_queue

    with upload_queue(queue):
        return parse(ctx, args)


class RunTaskCommand(common.BoolFlagValueHintMixin, click.RichCommand):
    def __init__(self, obj_name: str, obj: Any, run_args: RunArguments, *args, **kwargs):
        self.obj_name = obj_name
        self.obj = cast(TaskTemplate, obj)
        self.run_args = run_args
        kwargs.pop("name", None)
        super().__init__(obj_name, *args, **kwargs)

    def _validate_required_params(self, ctx: click.Context) -> None:
        """
        Validate that all required parameters are provided.
        """
        missing_params = []
        missing_options = []
        for param in self.params:
            if isinstance(param, click.Option) and param.required:
                param_name = param.name
                if param_name not in ctx.params or ctx.params[param_name] is None:
                    missing_params.append(
                        (param_name, param.type.get_metavar(param, ctx) or param.type.name.upper() or param.type)
                    )

        task_cfg = getattr(getattr(ctx.obj, "config", None), "task", None)

        if not self.run_args.local:
            if not self.run_args.project and not getattr(task_cfg, "project", None):
                missing_options.append(("project", "TEXT"))

            if not self.run_args.domain and not getattr(task_cfg, "domain", None):
                missing_options.append(("domain", "TEXT"))

        if missing_options and missing_params:
            raise click.UsageError(
                f"""
Missing required Options(s): {", ".join(f"--{p[0]} (type: {p[1]})" for p in missing_options)}
Missing required parameter(s): {", ".join(f"--{p[0]} (type: {p[1]})" for p in missing_params)}"""
            )

        if missing_options:
            raise click.UsageError(
                f"Missing required Options(s): {', '.join(f'--{p[0]} (type: {p[1]})' for p in missing_options)}"
            )

        if missing_params:
            raise click.UsageError(
                f"Missing required parameter(s): {', '.join(f'--{p[0]} (type: {p[1]})' for p in missing_params)}"
            )

    async def _execute_and_render(self, ctx: click.Context, config: common.CLIConfig):
        """Separate execution logic from the Click entry point for better testability."""
        import flyte
        from flyte._status import status

        console = common.get_console()

        # 2. Execute — status messages are emitted by the subsystems (image builder, deployer, etc.)
        try:
            status.step(f"Launching {'local' if self.run_args.local else 'remote'} execution...")
            execution_context = flyte.with_runcontext(
                copy_style=self.run_args.copy_style,
                version=self.run_args.version,
                mode="local" if self.run_args.local else "remote",
                name=self.run_args.name,
                raw_data_path=self.run_args.raw_data_path,
                service_account=self.run_args.service_account,
                log_format=config.log_format,
                reset_root_logger=config.reset_root_logger,
                debug=self.run_args.debug,
                env_vars=self.run_args.parsed_env_vars(),
                max_action_concurrency=self.run_args.max_action_concurrency,
                labels=self.run_args.parsed_labels(),
                custom_context=self.run_args.parsed_custom_context(),
                queue=self.run_args.queue,
                tracked=self.run_args.tracked,
                tracked_strict=self.run_args.tracked_strict,
            )
            result = await execution_context.run.aio(self.obj, **ctx.params)
        except Exception as e:
            if isinstance(e, RuntimeSystemError):
                capture_exception(e)
                count("flyte.run.error", tags={"error_kind": "system", "error_code": e.code})
            console.print(common.get_panel("Exception", f"[red]✕ Execution failed:[/red] {e}", config.output_format))
            exit(1)

        # 3. UI Branching
        if self.run_args.local:
            self._render_local_success(console, result, config)
        else:
            await self._render_remote_success(console, result, config)

    def _render_local_success(self, console, result, config):
        if config.output_format in ("json", "table-simple"):
            content = f"Completed Local Run\nPath: {result.url}\nOutputs: {result.outputs()}"
        else:
            content = f"[green]Completed Local Run[/green]\nPath: {result.url}\n➡️  Outputs: {result.outputs()}"
        console.print(common.get_panel("Local Success", content, config.output_format))

    async def _render_remote_success(self, console, result, config):
        from ..remote import Run

        if not (isinstance(result, Run) and result.action):
            return

        if config.output_format in ("json", "table-simple"):
            run_info = f"Created Run: {result.name}"
        else:
            run_info = f"[green bold]Created Run: {result.name}[/green bold]"
        console.print(common.get_panel("Remote Run", run_info, config.output_format))
        common.print_url(console, result.url, prefix="URL: ", of=config.output_format)

        if self.run_args.debug:
            await _render_debug_url.aio(console, result, config)

        if self.run_args.follow:
            from flyte._status import status

            status.step("Waiting for log stream...")
            await result.show_logs.aio(max_lines=30, show_ts=True, raw=False)

    def _run_with_tui(self, ctx: click.Context, config: common.CLIConfig) -> None:
        from ._tui import launch_tui
        from ._tui._tracker import ActionTracker

        tracker = ActionTracker()

        async def execute_fn():
            import flyte

            execution_context = flyte.with_runcontext(
                copy_style=self.run_args.copy_style,
                version=self.run_args.version,
                mode="local",
                name=self.run_args.name,
                raw_data_path=self.run_args.raw_data_path,
                service_account=self.run_args.service_account,
                log_format=config.log_format,
                reset_root_logger=config.reset_root_logger,
                debug=self.run_args.debug,
                env_vars=self.run_args.parsed_env_vars(),
                labels=self.run_args.parsed_labels(),
                custom_context=self.run_args.parsed_custom_context(),
                queue=self.run_args.queue,
                tracked=self.run_args.tracked,
                tracked_strict=self.run_args.tracked_strict,
                _tracker=tracker,
            )
            return await execution_context.run.aio(self.obj, **ctx.params)

        launch_tui(tracker, execute_fn)

    def invoke(self, ctx: click.Context):
        config: common.CLIConfig = common.initialize_config(
            ctx,
            self.run_args.project,
            self.run_args.domain,
            self.run_args.root_dir,
            tuple(self.run_args.image) or None,
            not self.run_args.no_sync_local_sys_paths,
        )
        if self.run_args.tracked:
            # --tracked is --local plus control-plane reporting; normalize so every
            # downstream local/remote branch sees a plain local run.
            self.run_args.local = True
        if self.run_args.tracked_strict and not self.run_args.tracked:
            raise click.UsageError("--tracked-strict requires --tracked")
        if not self.run_args.local and self.run_args.copy_style == "all":
            effective_root_dir = Path(self.run_args.root_dir).resolve() if self.run_args.root_dir else Path.cwd()
            if is_home_directory(effective_root_dir):
                warning = HOME_DIRECTORY_WARNING.format(path=effective_root_dir)
                common.get_console().print(f"[yellow]Warning: {warning}[/yellow]")
        self._validate_required_params(ctx)
        if self.run_args.tui:
            if not self.run_args.local:
                raise click.UsageError("--tui can only be used with --local")
            self._run_with_tui(ctx, config)
            return
        # Main entry point remains very thin
        asyncio.run(self._execute_and_render(ctx, config))

    def parse_args(self, ctx: click.Context, args: List[str]) -> List[str]:
        # Local File/Dir/DataFrame inputs are uploaded while click converts them, before the run is
        # submitted: upload them to the storage of the queue the run lands on (`--queue`, else the
        # task's), as the run does with the code bundle, not to the project/domain default.
        return _parse_in_upload_queue(
            super().parse_args, ctx, args, self.run_args.queue or getattr(self.obj, "queue", None)
        )

    def get_params(self, ctx: click.Context) -> List[click.Parameter]:
        # Note this function may be called multiple times by click.
        task = self.obj
        from .._internal.runtime.types_serde import transform_native_to_typed_interface

        interface = transform_native_to_typed_interface(task.native_interface)
        if interface is None:
            return super().get_params(ctx)
        inputs_interface = task.native_interface.inputs

        params: List[click.Parameter] = []
        for entry in interface.inputs.variables:
            name, var = entry.key, entry.value
            python_type, default_marker = inputs_interface[name]
            default_val = _resolve_default_val(task.native_interface, name, default_marker, python_type)
            params.append(to_click_option(name, var, python_type, default_val))

        self.params = params
        return super().get_params(ctx)


class TaskPerFileGroup(common.ObjectsPerFileGroup):
    """
    Group that creates a command for each task in the current directory that is not __init__.py.
    """

    def __init__(self, filename: Path, run_args: RunArguments, *args, **kwargs):
        if filename.is_absolute():
            filename = filename.relative_to(Path.cwd())
        super().__init__(*(filename, *args), **kwargs)
        self.run_args = run_args

    def _filter_objects(self, module: ModuleType) -> Dict[str, Any]:
        return {k: v for k, v in module.__dict__.items() if isinstance(v, TaskTemplate)}

    def list_commands(self, ctx):
        common.initialize_config(
            ctx,
            self.run_args.project,
            self.run_args.domain,
            self.run_args.root_dir,
            sync_local_sys_paths=not self.run_args.no_sync_local_sys_paths,
        )
        return super().list_commands(ctx)

    def get_command(self, ctx, obj_name):
        common.initialize_config(
            ctx,
            self.run_args.project,
            self.run_args.domain,
            self.run_args.root_dir,
            sync_local_sys_paths=not self.run_args.no_sync_local_sys_paths,
        )
        return super().get_command(ctx, obj_name)

    def _get_command_for_obj(self, ctx: click.Context, obj_name: str, obj: Any) -> click.Command:
        obj = cast(TaskTemplate, obj)
        return RunTaskCommand(
            obj_name=obj_name,
            obj=obj,
            help=obj.docs.__help__str__() if obj.docs else None,
            run_args=self.run_args,
        )


class RunRemoteTaskCommand(common.BoolFlagValueHintMixin, click.RichCommand):
    def __init__(self, task_name: str, run_args: RunArguments, version: str | None, *args, **kwargs):
        self.task_name = task_name
        self.run_args = run_args
        self.version = version
        self._task_details: Any = None

        super().__init__(*args, **kwargs)

    def _fetch_task_details(self, ctx: click.Context) -> Any:
        """The deployed task at the pinned version, as the execution path runs it; fetched once."""
        if self._task_details is None:
            import flyte.remote

            common.initialize_config(
                ctx,
                self.run_args.project,
                self.run_args.domain,
                sync_local_sys_paths=not self.run_args.no_sync_local_sys_paths,
            )
            task = flyte.remote.Task.get(self.task_name, version=self.version, auto_version="latest")
            self._task_details = task.fetch()
        return self._task_details

    def _validate_required_params(self, ctx: click.Context) -> None:
        """
        Validate that all required parameters are provided.
        """
        missing_params = []
        missing_options = []
        for param in self.params:
            if isinstance(param, click.Option) and param.required:
                param_name = param.name
                if param_name not in ctx.params or ctx.params[param_name] is None:
                    missing_params.append(
                        (param_name, param.type.get_metavar(param, ctx) or param.type.name.upper() or param.type)
                    )

        task_cfg = getattr(getattr(ctx.obj, "config", None), "task", None)

        if not self.run_args.run_project and not getattr(task_cfg, "project", None):
            missing_options.append(("run-project", "TEXT"))

        if not self.run_args.run_domain and not getattr(task_cfg, "domain", None):
            missing_options.append(("run-domain", "TEXT"))

        if missing_options and missing_params:
            raise click.UsageError(
                f"""
Missing required Options(s): {", ".join(f"--{p[0]} (type: {p[1]})" for p in missing_options)}
Missing required parameter(s): {", ".join(f"--{p[0]} (type: {p[1]})" for p in missing_params)}"""
            )

        if missing_options:
            raise click.UsageError(
                f"Missing required Options(s): {', '.join(f'--{p[0]} (type: {p[1]})' for p in missing_options)}"
            )

        if missing_params:
            raise click.UsageError(
                f"Missing required parameter(s): {', '.join(f'--{p[0]} (type: {p[1]})' for p in missing_params)}"
            )

    async def _execute_and_render(self, ctx: click.Context, config: common.CLIConfig):
        """Separate execution logic from the Click entry point for better testability."""
        import flyte.remote
        from flyte._status import status

        task = flyte.remote.Task.get(self.task_name, version=self.version, auto_version="latest")
        console = common.get_console()
        if self.run_args.run_project or self.run_args.run_domain:
            status.info(
                f"Separate Run project/domain set, using {self.run_args.run_project} and {self.run_args.run_domain}"
            )

        # 2. Execute — status messages are emitted by the subsystems (image builder, deployer, etc.)
        try:
            status.step(f"Launching {'local' if self.run_args.local else 'remote'} execution...")
            execution_context = flyte.with_runcontext(
                copy_style=self.run_args.copy_style,
                mode="local" if self.run_args.local else "remote",
                name=self.run_args.name,
                project=self.run_args.run_project,
                domain=self.run_args.run_domain,
                debug=self.run_args.debug,
                env_vars=self.run_args.parsed_env_vars(),
                max_action_concurrency=self.run_args.max_action_concurrency,
                labels=self.run_args.parsed_labels(),
                custom_context=self.run_args.parsed_custom_context(),
                queue=self.run_args.queue,
            )
            result = await execution_context.run.aio(task, **ctx.params)
        except Exception as e:
            console.print(common.get_panel("Exception", f"[red]✕ Execution failed:[/red] {e}", config.output_format))
            sys.exit(1)

        # 3. UI Branching
        if self.run_args.local:
            self._render_local_success(console, result, config)
        else:
            await self._render_remote_success(console, result, config)

    def _render_local_success(self, console, result, config):
        if config.output_format in ("json", "table-simple"):
            content = f"Completed Local Run\nPath: {result.url}\nOutputs: {result.outputs()}"
        else:
            content = f"[green]Completed Local Run[/green]\nPath: {result.url}\n➡️  Outputs: {result.outputs()}"
        console.print(common.get_panel("Local Success", content, config.output_format))

    async def _render_remote_success(self, console, result, config):
        from ..remote import Run

        if not (isinstance(result, Run) and result.action):
            return

        if config.output_format in ("json", "table-simple"):
            run_info = (
                f"Created Run: {result.name}\n"
                f"(Project: {result.action.action_id.run.project}, Domain: {result.action.action_id.run.domain})"
            )
        else:
            run_info = (
                f"[green bold]Created Run: {result.name}[/green bold]\n"
                f"(Project: {result.action.action_id.run.project}, Domain: {result.action.action_id.run.domain})"
            )
        console.print(common.get_panel("Remote Run", run_info, config.output_format))
        common.print_url(console, result.url, of=config.output_format)

        if self.run_args.debug:
            await _render_debug_url.aio(console, result, config)

        if self.run_args.follow:
            from flyte._status import status

            status.step("Waiting for log stream...")
            await result.show_logs.aio(max_lines=30, show_ts=True, raw=False)

    def invoke(self, ctx: click.Context):
        config: common.CLIConfig = common.initialize_config(
            ctx,
            project=self.run_args.project,
            domain=self.run_args.domain,
            root_dir=self.run_args.root_dir,
            images=tuple(self.run_args.image) or None,
            sync_local_sys_paths=not self.run_args.no_sync_local_sys_paths,
        )
        if self.run_args.tracked or self.run_args.tracked_strict:
            raise click.UsageError("--tracked/--report-strict are not supported for deployed tasks")
        self._validate_required_params(ctx)
        # Main entry point remains very thin
        asyncio.run(self._execute_and_render(ctx, config))

    def parse_args(self, ctx: click.Context, args: List[str]) -> List[str]:
        # As RunTaskCommand.parse_args: local File/Dir/DataFrame inputs go to the storage of the
        # queue the run is sent to: `--queue`, else the queue the task was deployed for.
        queue = self.run_args.queue or self._fetch_task_details(ctx).queue
        return _parse_in_upload_queue(super().parse_args, ctx, args, queue)

    def get_params(self, ctx: click.Context) -> List[click.Parameter]:
        # Note this function may be called multiple times by click.
        from flyte._internal.runtime.types_serde import transform_native_to_typed_interface

        # Build the input form from the pinned version, exactly like the execution path.
        task_details = self._fetch_task_details(ctx)

        interface = transform_native_to_typed_interface(task_details.interface)
        if interface is None:
            return super().get_params(ctx)
        inputs_interface = task_details.interface.inputs

        params: List[click.Parameter] = []
        for entry in interface.inputs.variables:
            name, var = entry.key, entry.value
            python_type, default_marker = inputs_interface[name]
            default_val = _resolve_default_val(task_details.interface, name, default_marker, python_type)
            params.append(to_click_option(name, var, python_type, default_val))

        self.params = params
        return super().get_params(ctx)


class RemoteEnvGroup(common.GroupBase):
    def __init__(self, name: str, *args, run_args, env: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = name
        self.env = env
        self.run_args = run_args

    def list_commands(self, ctx):
        return _list_tasks(ctx, self.run_args.project, self.run_args.domain, by_task_env=self.env)

    def get_command(self, ctx, cmd_name):
        return RunRemoteTaskCommand(
            task_name=cmd_name,
            run_args=self.run_args,
            name=cmd_name,
            version=None,
            help=f"Run deployed task '{cmd_name}' from the Flyte backend",
        )


class RemoteTaskGroup(common.GroupBase):
    """
    Group that creates a command for each remote task in the current directory that is not __init__.py.
    """

    def __init__(self, name: str, *args, run_args, tasks: list[str] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = name
        self.run_args = run_args

    def list_commands(self, ctx):
        # list envs of all remote tasks
        envs = []
        for task in _list_tasks(ctx, self.run_args.project, self.run_args.domain):
            env = task.split(".")[0]
            if env not in envs:
                envs.append(env)
        return envs

    @staticmethod
    def _parse_task_name(task_name: str) -> tuple[str, str | None, str | None]:
        import re

        pattern = r"^([^.:]+)(?:\.([^:]+))?(?::(.+))?$"
        match = re.match(pattern, task_name)
        if not match:
            raise click.BadParameter(f"Invalid task name format: {task_name}")
        return match.group(1), match.group(2), match.group(3)

    def _env_is_task(self, ctx: click.Context, env: str) -> bool:
        # check if the env name is the full task name, since sometimes task
        # names don't have an environment prefix
        tasks = [*_list_tasks(ctx, self.run_args.project, self.run_args.domain, by_task_name=env)]
        return len(tasks) > 0

    def get_command(self, ctx, cmd_name):
        env, task, version = self._parse_task_name(cmd_name)
        match env, task, version:
            case env, None, None:
                if self._env_is_task(ctx, env):
                    # this handles cases where task names do not have a environment prefix
                    task_name = env
                    return RunRemoteTaskCommand(
                        task_name=task_name,
                        run_args=self.run_args,
                        name=task_name,
                        version=None,
                        help=f"Run remote task `{task_name}` from the Flyte backend",
                    )
                else:
                    return RemoteEnvGroup(
                        name=cmd_name,
                        run_args=self.run_args,
                        env=env,
                        help=f"Run remote tasks in the `{env}` environment from the Flyte backend",
                    )
            case env, task, None:
                task_name = f"{env}.{task}"
                return RunRemoteTaskCommand(
                    task_name=task_name,
                    run_args=self.run_args,
                    name=task_name,
                    version=None,
                    help=f"Run remote task '{task_name}' from the Flyte backend",
                )
            case env, task, version:
                task_name = f"{env}.{task}"
                return RunRemoteTaskCommand(
                    task_name=task_name,
                    run_args=self.run_args,
                    version=version,
                    name=f"{task_name}:{version}",
                    help=f"Run remote task '{task_name}' from the Flyte backend",
                )
            case _:
                raise click.BadParameter(f"Invalid task name format: {task_name}")


class TaskFiles(common.FileGroup):
    """
    Group that creates a command for each file in the current directory that is not __init__.py.
    """

    common_options_enabled = False

    def __init__(
        self,
        *args,
        directory: Path | None = None,
        **kwargs,
    ):
        if "params" not in kwargs:
            kwargs["params"] = []
        kwargs["params"].extend(RunArguments.options())
        super().__init__(*args, directory=directory, **kwargs)

    def list_commands(self, ctx):
        v = [
            HELLO_CMD,
            RUN_REMOTE_CMD,
            RUN_PYTHON_SCRIPT_CMD,
            *super().list_commands(ctx),
        ]
        return v

    def get_command(self, ctx, cmd_name):  # ty: ignore[invalid-method-override]
        run_args = RunArguments.from_dict(ctx.params)
        # Store run_args on ctx.obj so parameter converters can access run context
        if ctx.obj is not None and hasattr(ctx.obj, "replace"):
            ctx.obj = ctx.obj.replace(run_args=run_args)
        else:
            # When run command is invoked directly (not through main), ctx.obj may be None.
            # Create a CLIConfig object to hold run_args for parameter converters.
            import flyte.config

            ctx.obj = common.CLIConfig(config=flyte.config.auto(), ctx=ctx, run_args=run_args)
        if cmd_name == HELLO_CMD:
            from ._hello import get_hello_run_command

            return get_hello_run_command(ctx, run_args)

        if cmd_name == RUN_PYTHON_SCRIPT_CMD:
            from ._run_python_script import python_script

            return python_script

        if cmd_name == RUN_REMOTE_CMD:
            # Checked here, before anything loads config or fetches the task: a deployed task's version
            # comes from env.task:version, and --version would otherwise be silently ignored.
            if run_args.version:
                raise click.UsageError(
                    "--version sets the version of code run from a file. To run a specific version of a "
                    "deployed task, use the env.task:version syntax."
                )
            return RemoteTaskGroup(
                name=cmd_name,
                run_args=run_args,
                help="Run remote task from the Flyte backend",
            )

        fp = Path(cmd_name)
        if not fp.exists():
            raise click.BadParameter(f"File {cmd_name} does not exist")
        if fp.is_dir():
            return TaskFiles(
                directory=fp,
                help=f"Run `*.py` file inside the {fp} directory",
            )
        return TaskPerFileGroup(
            filename=fp,
            run_args=run_args,
            name=cmd_name,
            help=f"Run functions decorated with `env.task` in {cmd_name}",
        )


run = TaskFiles(
    name="run",
    help=f"""
Run a task from a python file or deployed task.

If you have never run a Flyte workflow before, start with the built-in example. It needs no files
of your own, and prints the path to its source so you can copy it into a project:

```bash
flyte run {HELLO_CMD}
```

Example usage:

```bash
flyte run hello.py my_task --arg1 value1 --arg2 value2
```

Arguments to the run command are provided right after the `run` command and before the file name.
Arguments for the task itself are provided after the task name.

To run a task locally, use the `--local` flag. This will run the task in the local environment instead of the remote
Flyte environment:

```bash
flyte run --local hello.py my_task --arg1 value1 --arg2 value2
```

You can provide image mappings with `--image` flag. This allows you to specify
the image URI for the task environment during CLI execution without changing
the code. Any images defined with `Image.from_ref_name("name")` will resolve to the
corresponding URIs you specify here.

```bash
flyte run --image my_image=ghcr.io/myorg/my-image:v1.0 hello.py my_task
```

If the image name is not provided, it is regarded as a default image and will
be used when no image is specified in TaskEnvironment:

```bash
flyte run --image ghcr.io/myorg/default-image:latest hello.py my_task
```

You can specify multiple image arguments:

```bash
flyte run --image ghcr.io/org/default:latest --image gpu=ghcr.io/org/gpu:v2.0 hello.py my_task
```

To run tasks that you've already deployed to Flyte, use the {RUN_REMOTE_CMD} command:

```bash
flyte run {RUN_REMOTE_CMD} my_env.my_task --arg1 value1 --arg2 value2
```

To run a specific version of a deployed task, use the `env.task:version` syntax:

```bash
flyte run {RUN_REMOTE_CMD} my_env.my_task:xyz123 --arg1 value1 --arg2 value2
```

You can specify the `--config` flag to point to a specific Flyte cluster:

```bash
flyte run --config my-config.yaml {RUN_REMOTE_CMD} ...
```

You can override the default configured project and domain:

```bash
flyte run --project my-project --domain development hello.py my_task
```

You can discover what deployed tasks are available by running:

```bash
flyte run {RUN_REMOTE_CMD}
```

To run an arbitrary Python script on a remote cluster (without defining a task), use `{RUN_PYTHON_SCRIPT_CMD}`:

```bash
flyte run {RUN_PYTHON_SCRIPT_CMD} script.py --gpu 1 --gpu-type A100 --memory 64Gi
```

You can also install extra packages and wait for completion:

```bash
flyte run --follow {RUN_PYTHON_SCRIPT_CMD} train.py --packages torch,transformers
```

Other arguments to the run command are listed below.

Arguments for the task itself are provided after the task name and can be retrieved using `--help`. For example:

```bash
flyte run hello.py my_task --help
```
""",
)

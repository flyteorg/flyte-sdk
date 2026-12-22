from __future__ import annotations

import asyncio
import copy
import hashlib
import os
import pathlib
import sys
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, cast

import cloudpickle
import rich.repr

from flyte.models import ActionID, CodeBundle, NativeInterface, RawDataPath, SerializationContext, TaskContext
from flyte.syncify import syncify

from ._environment import Environment
from ._image import Image, _detect_python_version
from ._initialize import ensure_client, get_client, get_init_config, requires_initialization
from ._logging import logger
from ._sentry import count, track_operation
from ._status import status
from ._task import TaskTemplate
from ._task_environment import TaskEnvironment

if TYPE_CHECKING:
    from types import CodeType

    from flyteidl2.core import interface_pb2
    from flyteidl2.task import task_definition_pb2

    from ._code_bundle import CopyFiles
    from ._deployer import DeployedEnvironment, DeploymentContext
    from ._internal.image_cache import ImageCache, RunIdentifierData
    from .orchestrator._task import OrchestratorTaskTemplate


@rich.repr.auto
@dataclass
class DeploymentPlan:
    envs: Dict[str, Environment]
    version: Optional[str] = None


@rich.repr.auto
@dataclass
class DeployedTask:
    deployed_task: task_definition_pb2.TaskSpec
    deployed_triggers: List[task_definition_pb2.TaskTrigger]

    def get_name(self) -> str:
        """
        Returns the name of the deployed environment."""
        return self.deployed_task.task_template.id.name

    def summary_repr(self) -> str:
        """
        Returns a summary representation of the deployed task.
        """
        return (
            f"DeployedTask(name={self.deployed_task.task_template.id.name}, "
            f"version={self.deployed_task.task_template.id.version})"
        )

    def table_repr(self) -> List[Tuple[str, ...]]:
        """
        Returns a table representation of the deployed task.
        """
        from flyte._initialize import get_client

        client = get_client()
        task_id = self.deployed_task.task_template.id
        task_url = client.console.task_url(
            project=task_id.project,
            domain=task_id.domain,
            task_name=task_id.name,
        )
        triggers = []
        for t in self.deployed_triggers:
            trigger_url = client.console.trigger_url(
                project=task_id.project,
                domain=task_id.domain,
                task_name=task_id.name,
                trigger_name=t.name,
            )
            triggers.append(f"[link={trigger_url}]{t.name}[/link]")

        return [
            ("type", "task"),
            ("name", f"[link={task_url}]{task_id.name}[/link]"),
            ("version", task_id.version),
            ("triggers", ",".join(triggers)),
        ]


@rich.repr.auto
@dataclass
class DeployedTaskEnvironment:
    env: TaskEnvironment
    deployed_entities: List[DeployedTask]

    def get_name(self) -> str:
        """
        Returns the name of the deployed environment.
        """
        return self.env.name

    def summary_repr(self) -> str:
        """
        Returns a summary representation of the deployment.
        """
        entities = ", ".join(f"{e.summary_repr()}" for e in self.deployed_entities or [])
        return f"Deployment(env=[{self.env.name}], entities=[{entities}])"

    def table_repr(self) -> List[List[Tuple[str, ...]]]:
        """
        Returns a detailed representation of the deployed tasks.
        """
        tuples = []
        if self.deployed_entities:
            for e in self.deployed_entities:
                tuples.append(e.table_repr())
        return tuples

    def env_repr(self) -> List[Tuple[str, ...]]:
        """
        Returns a detailed representation of the deployed environments.
        """
        env = self.env
        return [
            ("environment", env.name),
            ("image", env.image.uri if isinstance(env.image, Image) else env.image or ""),
        ]


@rich.repr.auto
@dataclass
class DeployedOrchestrators:
    """Standalone orchestrator tasks (`@flyte.orchestrator.task`) deployed together. They belong
    to no environment, so they are reported under a pseudo environment of their own."""

    deployed_entities: List[DeployedTask]

    def get_name(self) -> str:
        return ORCHESTRATORS_DEPLOYMENT_NAME

    def summary_repr(self) -> str:
        entities = ", ".join(e.summary_repr() for e in self.deployed_entities)
        return f"Deployment(env=[{ORCHESTRATORS_DEPLOYMENT_NAME}], entities=[{entities}])"

    def table_repr(self) -> List[List[Tuple[str, ...]]]:
        return [e.table_repr() for e in self.deployed_entities]

    def env_repr(self) -> List[Tuple[str, ...]]:
        return [("environment", ORCHESTRATORS_DEPLOYMENT_NAME), ("image", "")]


ORCHESTRATORS_DEPLOYMENT_NAME = "flyte.orchestrator"


@rich.repr.auto
@dataclass(frozen=True)
class Deployment:
    envs: Dict[str, DeployedEnvironment]

    def summary_repr(self) -> str:
        """
        Returns a summary representation of the deployment.
        """
        envs = ", ".join(f"{e.summary_repr()}" for e in self.envs.values() or [])
        return f"Deployment(envs=[{envs}])"

    def table_repr(self) -> List[List[Tuple[str, ...]]]:
        """
        Returns a detailed representation of the deployed tasks.
        """
        tuples = []
        for d in self.envs.values():
            tuples.extend(d.table_repr())
        return tuples

    def env_repr(self) -> List[List[Tuple[str, ...]]]:
        """
        Returns a detailed representation of the deployed environments.
        """
        tuples = []
        for d in self.envs.values():
            tuples.append(d.env_repr())
        return tuples


def _with_local_sys_paths(task: TaskTemplate, root_dir: pathlib.Path) -> TaskTemplate:
    """Return a task copy whose runtime env mirrors local imports under `root_dir`."""
    if not get_init_config().sync_local_sys_paths:
        return task

    from ._utils import local_sys_paths_env

    env_vars = dict(task.env_vars or {})
    env_vars.update(local_sys_paths_env(root_dir))
    task_copy = copy.copy(task)
    task_copy.env_vars = env_vars
    return task_copy


async def _deploy_task(
    task: TaskTemplate,
    serialization_context: SerializationContext,
    dryrun: bool = False,
    queue: Optional[str] = None,
) -> DeployedTask:
    """
    Deploy the given task.

    `serialization_context` must carry the code bundle uploaded for the queue the task's runs will be
    placed on (see `apply`). `queue` is the deploy-wide override: when set, every trigger of the task
    is pinned to it; otherwise a trigger runs on its own queue, else the task's.
    """
    ensure_client()
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError
    from flyteidl2.task import task_definition_pb2, task_service_pb2

    import flyte.errors
    import flyte.report

    from ._internal.runtime.convert import convert_upload_default_inputs
    from ._internal.runtime.task_serde import lookup_image_in_cache, translate_task_to_wire
    from ._internal.runtime.trigger_serde import offload_trigger_inputs, to_task_trigger

    assert serialization_context.root_dir is not None
    image_uri: str | None
    if not task.runs_in_container:
        # A standalone orchestrator: no image, no code bundle, no environment. Its source and
        # the ids of the tasks it calls travel in the template (see `_deploy_orchestrators`).
        image_uri = None
    else:
        task = _with_local_sys_paths(task, serialization_context.root_dir)
        assert task.parent_env_name is not None
        if isinstance(task.image, Image):
            image_uri = lookup_image_in_cache(serialization_context, task.parent_env_name, task.image)
        else:
            image_uri = task.image

    try:
        if dryrun:
            return DeployedTask(translate_task_to_wire(task, serialization_context), [])

        default_inputs = await convert_upload_default_inputs(task.interface)
        # Create a TaskContext for the task translation to serialize log links properly.
        # Callee should not use raw_data_path or run_base_dir, so we set them to empty strings.
        action = ActionID(
            name="{{.actionName}}",
            run_name="{{.runName}}",
            project="{{.executionProject}}",
            domain="{{.executionDomain}}",
            org="{{.executionOrg}}",
        )
        tctx = TaskContext(
            action=action,
            output_path=serialization_context.output_path,
            version=serialization_context.version,
            raw_data_path=RawDataPath(path=""),
            compiled_image_cache=serialization_context.image_cache,
            run_base_dir="",
            report=flyte.report.Report(name=action.name),
            custom_context={},
        )
        spec = translate_task_to_wire(task, serialization_context, default_inputs=default_inputs, task_context=tctx)
        # Insert ENV description into spec
        env = task.parent_env() if task.parent_env else None
        if env and env.description:
            spec.environment.description = env.description

        # Insert documentation entity into task spec
        documentation_entity = _get_documentation_entity(task)
        spec.documentation.CopyFrom(documentation_entity)

        # Update inputs and outputs descriptions from docstring
        # This is done at deploy time to avoid runtime overhead
        updated_interface = _update_interface_inputs_and_outputs_docstring(
            spec.task_template.interface, task.native_interface
        )
        spec.task_template.interface.CopyFrom(updated_interface)
        msg = f"Deploying task {task.name}, with image {image_uri} version {serialization_context.version}"
        if spec.task_template.HasField("container") and len(spec.task_template.container.args) >= 3:
            msg += f" from {spec.task_template.container.args[-3]}.{spec.task_template.container.args[-1]}"
        status.step(msg)
        task_id = task_definition_pb2.TaskIdentifier(
            org=spec.task_template.id.org,
            project=spec.task_template.id.project,
            domain=spec.task_template.id.domain,
            version=spec.task_template.id.version,
            name=spec.task_template.id.name,
        )

        deployable_triggers = []
        for t in task.triggers:
            inputs = spec.task_template.interface.inputs
            default_inputs = spec.default_inputs
            pinned_version = t.task_version if t.task_version and t.task_version != task_id.version else None
            if pinned_version:
                # A trigger pinned to another version launches that version, whose interface and
                # defaults may differ from the one being deployed, so build its inputs from the pin.
                from connectrpc.code import Code
                from connectrpc.errors import ConnectError

                pinned_id = task_definition_pb2.TaskIdentifier()
                pinned_id.CopyFrom(task_id)
                pinned_id.version = pinned_version
                try:
                    pinned = await get_client().task_service.get_task_details(
                        task_service_pb2.GetTaskDetailsRequest(task_id=pinned_id)
                    )
                except ConnectError as e:
                    if e.code == Code.NOT_FOUND:
                        # Same wording the backend uses when it rejects the pin.
                        raise ValueError(
                            f'trigger {t.name} pins task version "{t.task_version}", which is not deployed '
                            f"for task {task_id.name}; deploy that version first or remove the pin"
                        ) from e
                    raise
                inputs = pinned.details.spec.task_template.interface.inputs
                default_inputs = pinned.details.spec.default_inputs
            task_trigger = await to_task_trigger(
                t=t, task_name=task.name, task_inputs=inputs, task_default_inputs=list(default_inputs)
            )
            # The fired run must execute in the pool holding this task's code bundle and the
            # trigger's inputs: the override wins, else the trigger's own queue, else the task's.
            # Record it on the trigger's RunSpec so a scheduled fire lands there too.
            trigger_queue = queue or task_trigger.spec.run_spec.queue or task.queue or None
            if trigger_queue:
                task_trigger.spec.run_spec.queue = trigger_queue
            # Offload the trigger inputs out-of-band, same as remote.Trigger.create. The task is being
            # registered in this very request and so is not yet resolvable by id, so we reference it by
            # task_spec (resolved server-side without a lookup). Setting offloaded_input_data on the
            # input_wrapper oneof clears the inline inputs we just read.
            offloaded_input_data = None
            if task_trigger.spec.inputs.literals:
                if pinned_version:
                    # Offload against the already-registered pinned version, referenced by id.
                    offloaded_input_data = await offload_trigger_inputs(
                        task_trigger.spec.inputs,
                        org=task_id.org,
                        project=task_id.project,
                        domain=task_id.domain,
                        task_version=pinned_version,
                        task_name=task_id.name,
                        queue=trigger_queue,
                    )
                else:
                    offloaded_input_data = await offload_trigger_inputs(
                        task_trigger.spec.inputs,
                        org=task_id.org,
                        project=task_id.project,
                        domain=task_id.domain,
                        task_version=task_id.version,
                        task_spec=spec,
                        queue=trigger_queue,
                    )
            if offloaded_input_data is not None:
                task_trigger.spec.offloaded_input_data.CopyFrom(offloaded_input_data)
            # else: no data to offload, or zero trust off — keep the inline inputs to_task_trigger set.
            deployable_triggers.append(task_trigger)

        with track_operation("deploy_task"):
            try:
                await get_client().task_service.deploy_task(
                    task_service_pb2.DeployTaskRequest(
                        task_id=task_id,
                        spec=spec,
                        triggers=deployable_triggers,
                    )
                )
                status.success(f"Deployed task {task.name} (version {task_id.version})")
                if deployable_triggers:
                    count(
                        "flyte.operation",
                        len(deployable_triggers),
                        tags={"operation": "deploy_trigger", "status": "success"},
                    )
            except ConnectError as e:
                if e.code == Code.ALREADY_EXISTS:
                    status.info(f"Task {task.name} already exists, skipping")
                    return DeployedTask(spec, deployable_triggers)
                raise

        return DeployedTask(spec, deployable_triggers)
    except Exception as e:
        logger.error(f"Failed to deploy task {task.name} with image {image_uri}: {e}")
        raise flyte.errors.DeploymentError(
            f"Failed to deploy task {task.name} file{task.source_file} with image {image_uri}, Error: {e!s}"
        ) from e


def _get_documentation_entity(task_template: TaskTemplate) -> task_definition_pb2.DocumentationEntity:
    """
    Create a DocumentationEntity with descriptions and source code url.
    Short descriptions are truncated to 255 chars, long descriptions to 2048 chars.

    Args:
        task_template: TaskTemplate containing the interface docstring.

    Returns:
        DocumentationEntity with short description, long description, and source code url link.
    """
    from flyteidl2.task import task_definition_pb2

    from flyte._utils.description_parser import parse_description
    from flyte.git import GitStatus

    docstring = task_template.interface.docstring
    short_desc = None
    long_desc = None
    source_code = None
    if docstring and docstring.short_description:
        short_desc = parse_description(docstring.short_description, 255)
    if docstring and docstring.long_description:
        long_desc = parse_description(docstring.long_description, 2048)
    if hasattr(task_template, "func") and hasattr(task_template.func, "__code__") and task_template.func.__code__:
        func_code = cast("CodeType", task_template.func.__code__)
        # The function definition line number is located at the line after @env.task decorator
        line_number = func_code.co_firstlineno + 1
        file_path = func_code.co_filename
        git_status = GitStatus.from_current_repo()
        if git_status.is_valid:
            # Build git host url
            git_host_url = git_status.build_url(file_path, line_number)
            if git_host_url:
                source_code = task_definition_pb2.SourceCode(link=git_host_url)

    return task_definition_pb2.DocumentationEntity(
        short_description=short_desc,
        long_description=long_desc,
        source_code=source_code,
    )


def _update_interface_inputs_and_outputs_docstring(
    typed_interface: interface_pb2.TypedInterface, native_interface: NativeInterface
) -> interface_pb2.TypedInterface:
    """
    Create a new TypedInterface with updated descriptions from the NativeInterface docstring.
    This is done during deployment to avoid runtime overhead of parsing docstrings during task execution.

    Args:
        typed_interface: The protobuf TypedInterface to copy.
        native_interface: The NativeInterface containing the docstring.

    Returns:
        New TypedInterface with descriptions from docstring if docstring exists.
    """
    from flyteidl2.core import interface_pb2

    # Create a copy of the typed_interface to avoid mutating the input
    updated_interface = interface_pb2.TypedInterface()
    updated_interface.CopyFrom(typed_interface)

    if not native_interface.docstring:
        return updated_interface

    # Extract descriptions from the parsed docstring
    input_descriptions = {k: v for k, v in native_interface.docstring.input_descriptions.items() if v is not None}
    output_descriptions = {k: v for k, v in native_interface.docstring.output_descriptions.items() if v is not None}

    # Update input variable descriptions
    if updated_interface.inputs and updated_interface.inputs.variables:
        for var_entry in updated_interface.inputs.variables:
            if var_entry.key in input_descriptions:
                var_entry.value.description = input_descriptions[var_entry.key]

    # Update output variable descriptions
    if updated_interface.outputs and updated_interface.outputs.variables:
        for var_entry in updated_interface.outputs.variables:
            if var_entry.key in output_descriptions:
                var_entry.value.description = output_descriptions[var_entry.key]

    return updated_interface


async def _build_image_bg(
    env_name: str, image: Image, queue: str | None = None
) -> Tuple[str, str, Optional[RunIdentifierData]]:
    """
    Build the image in the background and return the environment name, the built image URI,
    and the identifier of the run that built the image (set for remote builds and cache
    hits, None for local builds).
    """
    from ._build import build

    status.step(f"Building image {image.name} for environment {env_name}")
    result = await build.aio(image, queue=queue)
    assert result.uri is not None, "Image build result URI is None, make sure to wait for the build to complete"
    return env_name, result.uri, result.build_run


async def _build_images(
    deployment: DeploymentPlan,
    image_refs: Dict[str, str] | None = None,
    copy_style: "CopyFiles" = "loaded_modules",
    seed_cache: ImageCache | None = None,
    queue: str | None = None,
) -> ImageCache:
    """
    Build the images for the given deployment plan and update the environment with the built image.

    Resolves any `CodeBundleLayer` layers first so callers (apply, build_images, serve,
    connectors, run) don't each need to duplicate that step.

    Args:
        queue: Queue the images are for (a deploy-wide override). Each environment's image is
            otherwise built for the queue its tasks run on (see `_image_queue`), else the current
            run's: a remote build is looked up, uploaded, run and cached for that queue's cluster
            pool, whose registry may differ from the project default's.
        seed_cache: Optional ImageCache of environments already built by a prior deploy
            (e.g. the parent run that launched the current task pod, transported in via the task
            context). Environments found in the seed reuse the recorded URI directly — skipping
            hashing, existence checks, and builds. This matters in-cluster, where the resolved
            URI can differ from the locally-predicted one (the remote builder may push to a
            backend-assigned system registry) and where there may be no builder available at all.
    """
    from flyte._image import _DEFAULT_IMAGE_REF_NAME, resolve_code_bundle_layer
    from flyte.errors import InvalidImageNameError

    from ._internal.image_cache import ImageCache

    if image_refs is None:
        image_refs = {}

    cfg = get_init_config()
    for env_name, env in deployment.envs.items():
        if isinstance(env.image, Image):
            env.image = resolve_code_bundle_layer(env.image, copy_style, pathlib.Path(cfg.root_dir))

    images = []
    image_identifier_map: Dict[str, str] = {}
    build_run_ids: Dict[str, Any] = {}
    for env_name, env in deployment.envs.items():
        if seed_cache and env_name in seed_cache.image_lookup:
            # Already built by a prior deploy — reuse the resolved URI (see docstring),
            # and keep its build-run link so nested runs don't lose it.
            image_identifier_map[env_name] = seed_cache.image_lookup[env_name]
            if env_name in seed_cache.build_run_ids:
                build_run_ids[env_name] = seed_cache.build_run_ids[env_name]
            continue
        if env.image and not isinstance(env.image, str):
            if env.image._ref_name is not None:
                if env.image._ref_name in image_refs:
                    # If the image is set in the config, set it as the base_image
                    image_uri = image_refs[env.image._ref_name]
                    env.image = env.image.clone(base_image=image_uri)
                else:
                    # The user referenced an image name that isn't declared in their
                    # config — a user-config mistake, not an SDK crash. Raise a typed
                    # RuntimeUserError so the Sentry filter (flyte/_sentry.py) skips it
                    # and the user gets a clear, actionable message (FLYTE-SDK-4C).
                    raise InvalidImageNameError(
                        "InvalidImageName",
                        f"Image name '{env.image._ref_name}' not found in config. Available: {list(image_refs.keys())}",
                    )
                if not env.image._layers:
                    # No additional layers, use the base_image directly without building
                    image_identifier_map[env_name] = image_uri
                    continue
            logger.debug(f"Building Image for environment {env_name}, image: {env.image}")
            images.append(_build_image_bg(env_name, env.image, queue=_image_queue(env, queue)))

        elif env.image == "auto" and "auto" not in image_identifier_map:
            if _DEFAULT_IMAGE_REF_NAME in image_refs:
                # If the default image is set through CLI, use it instead
                image_uri = image_refs[_DEFAULT_IMAGE_REF_NAME]
                image_identifier_map[env_name] = image_uri
                continue
            auto_image = Image.from_debian_base(python_version=_detect_python_version())
            images.append(_build_image_bg(env_name, auto_image, queue=_image_queue(env, queue)))

    if images:
        with status.group(f"Building {len(images)} image{'s' if len(images) > 1 else ''}..."):
            final_images = await asyncio.gather(*images)
        for env_name, image_uri, run_id_data in final_images:
            status.success(f"Built image for environment {env_name}: {image_uri}")
            image_identifier_map[env_name] = image_uri
            if run_id_data is not None:
                build_run_ids[env_name] = run_id_data
    else:
        final_images = []

    return ImageCache(image_lookup=image_identifier_map, build_run_ids=build_run_ids)


async def _deploy_task_env(context: DeploymentContext) -> DeployedTaskEnvironment:
    """
    Deploy the given task environment.
    """
    ensure_client()
    env = context.environment
    if not isinstance(env, TaskEnvironment):
        raise ValueError(f"Expected TaskEnvironment, got {type(env)}")

    task_coros = []
    for task in env.tasks.values():
        # Serialize against the bundle uploaded for the queue the task's runs land on (see `apply`):
        # the deploy-wide override, else the task's own queue (which defaults to the environment's).
        task_queue = context.queue or task.queue or None
        sc = context.serialization_contexts.get(task_queue, context.serialization_context)
        task_coros.append(_deploy_task(task, sc, dryrun=context.dryrun, queue=context.queue))
    deployed_task_vals = await asyncio.gather(*task_coros)
    deployed_tasks = []
    for t in deployed_task_vals:
        deployed_tasks.append(t)
    return DeployedTaskEnvironment(env=env, deployed_entities=deployed_tasks)


def _image_queue(env: Environment, queue: Optional[str]) -> Optional[str]:
    """The queue an environment's image is built for: the deploy-wide override, else the queue all of
    its tasks run on. An environment whose tasks run on different queues gets no queue (the build's
    default, as before): its one image cannot be in each of those pools' registries, and the image
    cache holds one image per environment."""
    if queue:
        return queue
    env_queue = getattr(env, "queue", None) or None
    if isinstance(env, TaskEnvironment) and any((t.queue or None) != env_queue for t in env.tasks.values()):
        return None
    return env_queue


def _effective_queues(deployment_plan: DeploymentPlan, queue: Optional[str]) -> List[Optional[str]]:
    """Distinct queues the plan's entities will run on, first-seen order; None is the default queue.

    `queue` (the deploy-wide override) collapses everything to one. Otherwise each environment
    contributes its own queue and, for task environments, each task's (a task may override its
    environment's queue).
    """
    if queue:
        return [queue]
    seen: Dict[Optional[str], None] = {}
    for env in deployment_plan.envs.values():
        seen.setdefault(getattr(env, "queue", None) or None, None)
        if isinstance(env, TaskEnvironment):
            for task in env.tasks.values():
                seen.setdefault(task.queue or None, None)
    return list(seen) or [None]


@requires_initialization
async def apply(
    deployment_plan: DeploymentPlan,
    copy_style: CopyFiles,
    dryrun: bool = False,
    image_cache: ImageCache | None = None,
    queue: Optional[str] = None,
) -> Deployment:
    """
    Args:
        image_cache: Pre-built image cache to serialize into this plan's tasks. `deploy` passes a
            cache merged across *all* plans in the same invocation so that a task calling into a
            sibling environment can still resolve that environment's image at runtime (see
            `_build_images_for_plans`). When None, images are built for this plan alone.
        queue: Deploy every entity in the plan to this queue, overriding each environment's /
            task's / trigger's own. When None each entity keeps its configured queue.
    """
    import flyte.errors

    from ._code_bundle import build_code_bundle
    from ._code_bundle._includes import collect_env_include_files
    from ._deployer import DeploymentContext, get_deployer

    cfg = get_init_config()

    if image_cache is None:
        image_cache = await _build_images(deployment_plan, cfg.images, copy_style, queue=queue)

    # Collect all `Environment.include` files across envs in the plan. They are
    # resolved to absolute paths anchored at each env's declaring file and
    # unioned into a single bundle below.
    include_files = collect_env_include_files(deployment_plan.envs.values())

    # One code bundle upload per effective queue. A bundle is written to the bucket of the queue's
    # cluster pool, and a task pod can only read the bucket of the pool it runs in, so every entity
    # is serialized against the bundle uploaded for *its* queue. Entities sharing a queue share
    # one upload; the content (and so the computed version) is identical across queues.
    queues = _effective_queues(deployment_plan, queue)
    code_bundles: Dict[Optional[str], Optional[CodeBundle]]
    if copy_style == "none" and not deployment_plan.version and not include_files:
        raise flyte.errors.DeploymentError("Version must be set when copy_style is none")
    elif copy_style == "none" and not include_files:
        code_bundles = dict.fromkeys(queues)
        # safe because we would've caught None's above
        assert deployment_plan.version is not None
        version = deployment_plan.version
    else:
        from ._upload_queue import upload_queue

        code_bundles = {}
        for q in queues:
            # Uploads inside the block go to q's cluster storage; the bundle cache is keyed by it too.
            with upload_queue(q):
                code_bundles[q] = await build_code_bundle(
                    from_dir=cfg.root_dir,
                    dryrun=dryrun,
                    copy_style=copy_style,
                    additional_files=include_files,
                )
        code_bundle = next(iter(code_bundles.values()))
        assert code_bundle is not None
        if deployment_plan.version:
            version = deployment_plan.version
        else:
            import pickle as _pickle

            import click

            from ._utils import original_std_streams

            h = hashlib.md5()
            try:
                # Pickle with the original std streams in place: a UI spinner (rich Live)
                # may have swapped sys.stdout/sys.stderr for proxies, which breaks
                # cloudpickle's identity-based handling of stream references held by
                # module globals (e.g. loguru's default sink).
                with original_std_streams():
                    h.update(cloudpickle.dumps(deployment_plan.envs))
                    h.update(code_bundle.computed_version.encode("utf-8"))
                    h.update(cloudpickle.dumps(image_cache))
            except (_pickle.PicklingError, TypeError) as e:
                raise click.ClickException(
                    "Failed to compute deployment version: the deployment captures an "
                    f"unpicklable object ({type(e).__name__}: {e}). This is usually caused by a "
                    "reference to `sys.stdin` / `sys.stdout` / `sys.stderr`, an open file handle, "
                    "a thread, or a lock reachable from module-level code — either in your task "
                    "module or in a third-party library it imports. If the value is yours, move it "
                    "inside the task function; otherwise pass an explicit `version=...` to "
                    "`flyte.deploy(...)` to skip version derivation."
                ) from e
            version = h.hexdigest()

    serialization_contexts = {
        q: SerializationContext(
            project=cfg.project,
            domain=cfg.domain,
            org=cfg.org,
            code_bundle=bundle,
            version=version,
            image_cache=image_cache,
            root_dir=cfg.root_dir,
        )
        for q, bundle in code_bundles.items()
    }

    deployment_coros = []
    for env_name, env in deployment_plan.envs.items():
        status.step(f"Deploying environment {env_name}")
        deployer = get_deployer(type(env))
        env_queue = queue or getattr(env, "queue", None) or None
        context = DeploymentContext(
            environment=env,
            serialization_context=serialization_contexts[env_queue],
            dryrun=dryrun,
            queue=queue,
            serialization_contexts=serialization_contexts,
        )
        deployment_coros.append(deployer(context))
    deployed_envs = await asyncio.gather(*deployment_coros)
    envs = {}
    for d in deployed_envs:
        envs[d.get_name()] = d

    return Deployment(envs)


def _find_env_module(env: Environment):
    """Scan sys.modules to find the (sys.modules key, module) that contains this env as a top-level variable.

    Iterates `sys.modules.items()` rather than `.values()` so callers can show the *import
    name* (the sys.modules key, e.g. `examples.basics.multi_status`) in error messages. When the
    same file is loaded twice under different names, the two module objects may share the same
    `__name__` attribute (because both were created via `importlib.util.spec_from_file_location`
    with the file stem), but their sys.modules keys differ — that's what the user actually needs to
    see to fix their layout. Returns `(None, None)` if nothing matches.
    """
    for key, module in list(sys.modules.items()):
        if module is None:
            continue
        try:
            # search for at least one value inside this module that is the same object as env and return it
            if any(v is env for v in vars(module).values()):
                return key, module
        except TypeError:
            continue
    return None, None


def _check_duplicate_env(existing_env: Environment, env: Environment) -> None:
    """Raise an appropriate error when the same environment name is encountered twice."""
    existing_key, existing_module = _find_env_module(existing_env)
    new_key, new_module = _find_env_module(env)
    existing_file = getattr(existing_module, "__file__", None)
    new_file = getattr(new_module, "__file__", None)

    if existing_file and new_file and os.path.samefile(existing_file, new_file):
        # Same file, different module names — classic dual-import caused by
        # the module being loaded twice under different names (e.g.
        # `my_module.envs` and `src.my_module.envs`).
        raise ValueError(
            f"Environment '{env.name}' is defined in '{existing_file}' but was imported "
            f"twice under different module names ('{existing_key}' and "
            f"'{new_key}'). This is usually caused by running `flyte deploy` "
            f"from the project root of a src/ layout project without --root-dir. "
            f"Try adding --root-dir src (or your source root directory)."
        )
    else:
        raise ValueError(
            f"Duplicate environment name '{env.name}' found. Each TaskEnvironment must have a unique name."
        )


def _recursive_discover(planned_envs: Dict[str, Environment], env: Environment) -> Dict[str, Environment]:
    """
    Recursively deploy the environment and its dependencies, if not already deployed (present in env_tasks) and
    return the updated env_tasks.
    """
    if env.name in planned_envs:
        if planned_envs[env.name] is not env:
            _check_duplicate_env(planned_envs[env.name], env)
    # Add the environment to the existing envs
    planned_envs[env.name] = env

    # Recursively discover dependent environments
    for dependent_env in env.depends_on:
        _recursive_discover(planned_envs, dependent_env)
    return planned_envs


def plan_deploy(*envs: Environment, version: Optional[str] = None) -> List[DeploymentPlan]:
    if envs is None:
        return [DeploymentPlan({})]
    deployment_plans = []
    visited_envs: Dict[str, Environment] = {}
    for env in envs:
        if env.name in visited_envs:
            if visited_envs[env.name] is not env:
                _check_duplicate_env(visited_envs[env.name], env)
            continue  # already included via depends_on of a prior env
        planned_envs = _recursive_discover({}, env)
        deployment_plans.append(DeploymentPlan(planned_envs, version=version))
        visited_envs.update(planned_envs)
    return deployment_plans


def _split_orchestrators(
    entities: Tuple[Any, ...],
) -> Tuple[List[Environment], List[OrchestratorTaskTemplate]]:
    """Split what `deploy` was given into environments and standalone orchestrators, and add the
    environment of every local task an orchestrator calls: a deployed orchestrator pins those
    tasks by id, so they have to be deployed with it."""
    from flyte.orchestrator._task import OrchestratorTaskTemplate

    envs: List[Environment] = []
    orchestrators: List[OrchestratorTaskTemplate] = []
    for e in entities:
        if isinstance(e, OrchestratorTaskTemplate):
            if not any(o is e for o in orchestrators):
                orchestrators.append(e)
        elif isinstance(e, Environment):
            if not any(x is e for x in envs):
                envs.append(e)
        else:
            raise TypeError(f"Expected an Environment or a flyte.orchestrator.task, got {type(e)}")
    for o in orchestrators:
        for ref in o._external_refs["task_refs"].values():
            parent = ref.parent_env() if isinstance(ref, TaskTemplate) and ref.parent_env else None
            if parent is None:
                continue  # a remote reference, resolved to the version it points at
            if not any(x is parent for x in envs):
                envs.append(parent)
    return envs, orchestrators


async def _deploy_orchestrators(
    orchestrators: List[OrchestratorTaskTemplate],
    deployments: List[Deployment],
    *,
    dryrun: bool,
    version: Optional[str],
    queue: Optional[str],
) -> Deployment:
    """Deploy standalone orchestrators after the environments of the tasks they call.

    Each local task the orchestrator calls is pinned to the id it was just deployed with, so the
    deployed template carries no task specs: the sandbox worker looks them up, as it does for a
    remote reference. The orchestrator's own version is `version` when given, else derived from
    its source and the versions of the tasks it calls (`OrchestratorTaskTemplate.source_version`).
    """
    import flyte.errors

    deployed_specs: Dict[str, task_definition_pb2.TaskSpec] = {}
    for d in deployments:
        for denv in d.envs.values():
            for entity in getattr(denv, "deployed_entities", []):
                deployed_specs[entity.deployed_task.task_template.id.name] = entity.deployed_task

    cfg = get_init_config()

    async def deployed_spec(task: TaskTemplate) -> task_definition_pb2.TaskSpec:
        spec = deployed_specs.get(task.name)
        if spec is None:
            raise flyte.errors.DeploymentError(f"Task {task.name} called by an orchestrator was not deployed")
        return spec

    async def deploy_one(o: OrchestratorTaskTemplate) -> DeployedTask:
        await o.resolve_tasks(deployed_spec, inline_local_specs=False)
        sctx = SerializationContext(
            project=cfg.project,
            domain=cfg.domain,
            org=cfg.org,
            version=version or o.source_version,
            root_dir=cfg.root_dir,
        )
        status.step(f"Deploying orchestrator {o.name}")
        return await _deploy_task(o, sctx, dryrun=dryrun, queue=queue)

    deployed = await asyncio.gather(*(deploy_one(o) for o in orchestrators))
    return Deployment({ORCHESTRATORS_DEPLOYMENT_NAME: DeployedOrchestrators(list(deployed))})


@syncify
async def deploy(
    *envs: Environment | OrchestratorTaskTemplate,
    dry_run: bool = False,
    version: str | None = None,
    interactive_mode: bool | None = None,
    copy_style: CopyFiles = "loaded_modules",
    dryrun: bool | None = None,
    queue: str | None = None,
) -> List[Deployment]:
    """
    Deploy the given environment or list of environments.

    Args:
        envs: Environment or list of environments to deploy. Standalone orchestrator tasks
            (`@flyte.orchestrator.task`) can be passed too: the environments of the local tasks
            they call are deployed with them, and each orchestrator is deployed pinned to the
            versions just deployed, so it can later be fetched with `flyte.remote.Task.get` and
            launched without its source.
        dry_run: dry run mode, if True, the deployment will not be applied to the control plane.
        version: version of the deployment, if None, the version will be computed from the code bundle.
            TODO: Support for interactive_mode
        interactive_mode: Optional, can be forced to True or False.
            If not provided, it will be set based on the current environment. For example Jupyter notebooks are
              considered interactive mode, while scripts are not. This is used to determine how the code bundle is
              created.
        copy_style: Copy style to use when running the task
        dryrun: Deprecated alias for `dry_run`, kept for backwards compatibility. Use `dry_run` instead.
        queue: Deploy every environment (and its tasks and triggers) to this queue, overriding the
            `queue` configured in code. The code bundle and trigger inputs are uploaded to that
            queue's cluster pool. When None, each environment keeps its own queue.

    Returns:
        Deployment object containing the deployed environments and tasks.
    """
    if dryrun is not None:
        # FutureWarning rather than DeprecationWarning: this body runs on the syncify background thread, so the
        # warning cannot be attributed to the caller's module and a DeprecationWarning would be filtered out.
        warnings.warn(
            "flyte.deploy(dryrun=...) is deprecated, use flyte.deploy(dry_run=...) instead.",
            FutureWarning,
            stacklevel=2,
        )
        # If the two disagree, err on the side of not deploying.
        dry_run = dry_run or dryrun
    if interactive_mode:
        raise NotImplementedError("Interactive mode not yet implemented for deployment")
    env_list, orchestrators = _split_orchestrators(envs)
    deployment_plans = plan_deploy(*env_list, version=version) if env_list else []
    cfg = get_init_config()
    # Build every plan's images up front and share one merged cache across all of them. Independent
    # environments land in separate plans, but a task in one environment can call a task in another,
    # and that child's image is resolved at runtime from the cache transported in the *parent's*
    # container args. A per-plan cache leaves the sibling env missing from that lookup, which
    # silently falls back to the default image (flyteorg/flyte:...) instead of the env's real image
    # -- notably dropping a `flyte deploy --image <uri>` override on every env but the first.
    deployments: List[Deployment] = []
    if deployment_plans:
        image_cache = await _build_images_for_plans(deployment_plans, cfg.images, copy_style, queue=queue)
        deployments = list(
            await asyncio.gather(
                *(
                    apply(deployment_plan, copy_style=copy_style, dryrun=dry_run, image_cache=image_cache, queue=queue)
                    for deployment_plan in deployment_plans
                )
            )
        )
    if orchestrators:
        deployments.append(
            await _deploy_orchestrators(orchestrators, deployments, dryrun=dry_run, version=version, queue=queue)
        )
    return deployments


@syncify
async def build_images(
    *envs: Environment,
    copy_style: "CopyFiles" = "loaded_modules",
    seed_cache: ImageCache | None = None,
    queue: str | None = None,
) -> ImageCache:
    """
    Build the images for the given environment(s).

    Args:
        envs: One or more environments to build images for. When multiple environments are
            passed they are planned together in a single pass (mirroring `deploy`), and the
            resulting image caches are merged into one.
        copy_style: Copy style that the eventual deploy will use. Must match the deploy's
            `--copy-style` so the image content hashes — and therefore the registry tags — line
            up, letting deploy reuse the pre-built image.
        queue: Queue the images are for (see `_build_images`); None builds each environment's for
            its own queue.
        seed_cache: Optional ImageCache of environments already built by a prior deploy.
            Seeded environments reuse the recorded URI and skip the build pipeline entirely; see
            `_build_images` for details.

    Returns:
        ImageCache containing the built images.
    """
    cfg = get_init_config()
    images = cfg.images if cfg else {}
    return await _build_images_for_plans(plan_deploy(*envs), images, copy_style, seed_cache=seed_cache, queue=queue)


async def _build_images_for_plans(
    deployment_plans: List[DeploymentPlan],
    image_refs: Dict[str, str] | None = None,
    copy_style: "CopyFiles" = "loaded_modules",
    seed_cache: ImageCache | None = None,
    queue: str | None = None,
) -> ImageCache:
    """
    Build images for several deployment plans and merge the results into a single ImageCache.

    The merged cache is what makes cross-environment task calls work: every environment deployed in
    the same invocation is resolvable from any task's serialization context, whether or not the
    environments are linked by `depends_on` (independent environments are planned separately).
    """
    from ._internal.image_cache import ImageCache

    # Plans hold disjoint environments, so build them concurrently -- `deploy` used to get this
    # parallelism for free by gathering over per-plan `apply` calls.
    caches = await asyncio.gather(
        *(_build_images(plan, image_refs, copy_style, seed_cache=seed_cache, queue=queue) for plan in deployment_plans)
    )
    if len(caches) == 1:
        return caches[0]

    merged_lookup: Dict[str, str] = {}
    merged_build_run_ids: Dict[str, Any] = {}
    for cache in caches:
        merged_lookup.update(cache.image_lookup)
        merged_build_run_ids.update(cache.build_run_ids)
    return ImageCache(image_lookup=merged_lookup, build_run_ids=merged_build_run_ids)

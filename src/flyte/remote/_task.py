from __future__ import annotations

import asyncio
import functools
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Coroutine, Dict, Iterator, Literal, Optional, Tuple, Union, cast

import rich.repr
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from flyteidl2.common import identifier_pb2, list_pb2
from flyteidl2.core import literals_pb2
from flyteidl2.task import task_definition_pb2, task_service_pb2

import flyte
import flyte.errors
from flyte._cache.cache import CacheBehavior
from flyte._context import internal_ctx
from flyte._initialize import ensure_client, get_client, get_init_config
from flyte._internal.runtime.resources_serde import get_proto_extended_resources, get_proto_resources
from flyte._internal.runtime.task_serde import (
    _sanitize_resource_name,
    _to_duration,
    get_proto_max_runtime,
    get_proto_retry_strategy,
    get_proto_timeout_strategy,
    get_security_context,
)
from flyte._logging import logger
from flyte.models import NativeInterface
from flyte.syncify import syncify

from ._common import ToJSONMixin, effective_batch_size


def _apply_overrides_to_primary_container(
    template: Any,
    resources: Optional[flyte.Resources] = None,
    env_vars: Optional[Dict[str, str]] = None,
) -> None:
    """Apply container-level overrides to the primary container of a `k8s_pod` task.

    Pod-template tasks store the primary container's resources and env inside
    the `k8s_pod.pod_spec` Struct rather than in `template.container`.
    Mirror the build path (`task_serde._get_k8s_pod`): convert the resource
    override to k8s resource maps (`cpu` / `memory` / `gpu` /
    `ephemeral-storage`) and replace the primary container's `resources`;
    replace its `env` with the override entries. Both are full replacements,
    matching the `template.container` override semantics.
    """
    from google.protobuf import json_format

    # Lazy import: flyte._pod pulls in kubernetes, which we keep off the
    # module-load path for `flyte.remote`.
    from flyte._pod import _PRIMARY_CONTAINER_NAME_FIELD

    primary_name = template.config.get(_PRIMARY_CONTAINER_NAME_FIELD)
    spec = json_format.MessageToDict(template.k8s_pod.pod_spec)
    containers = spec.get("containers", [])
    # Fall back to a single-container pod's only container if the primary name
    # isn't recorded in config for some reason.
    target = None
    for c in containers:
        if c.get("name") == primary_name:
            target = c
            break
    if target is None and len(containers) == 1:
        target = containers[0]
    if target is None:
        return

    if resources:
        proto_res = get_proto_resources(resources)
        if proto_res is not None:
            requests = {_sanitize_resource_name(e): e.value for e in proto_res.requests}
            limits = {_sanitize_resource_name(e): e.value for e in proto_res.limits}
            existing = target.get("resources") or {}
            rr: Dict[str, Any] = {}
            if requests:
                rr["requests"] = requests
            if limits:
                rr["limits"] = limits
            if existing.get("claims"):
                rr["claims"] = existing["claims"]
            target["resources"] = rr

    if env_vars:
        target["env"] = [{"name": k, "value": v} for k, v in env_vars.items()]

    new_spec = json_format.ParseDict(spec, type(template.k8s_pod.pod_spec)())
    template.k8s_pod.pod_spec.CopyFrom(new_spec)


def _apple_silicon_env_after_override(
    old_env: Dict[str, str],
    env_vars: Optional[Dict[str, str]],
    resources: Optional[flyte.Resources],
    task_name: str,
) -> Dict[str, str]:
    """The `_F_APPLE_SILICON_*` settings a remote task should carry after an override of its env or resources."""
    carried = {k: v for k, v in old_env.items() if k.startswith("_F_APPLE_SILICON_")}
    if resources is not None:
        device = resources.get_device()
        if device is None or device.device_class != "APPLE_SILICON":
            return {}
        if not carried and (env_vars or {}).get("FLYTE_APPLE_SILICON_EXECUTION") != "container":
            raise flyte.errors.RemoteTaskUsageError(
                f"RemoteTask [{task_name}] can't be moved onto gpu='AppleSilicon' by an override: its environment on "
                "the Mac is built from the image's packages, which a deployed task doesn't record. Deploy it with "
                "gpu='AppleSilicon' instead."
            )
    if (env_vars or old_env).get("FLYTE_APPLE_SILICON_EXECUTION") == "container":
        return {}
    return carried


def _repr_task_metadata(metadata: task_definition_pb2.TaskMetadata) -> rich.repr.Result:
    """
    Rich representation of the task metadata.
    """
    if metadata.deployed_by:
        if metadata.deployed_by.user:
            yield "deployed_by", f"User: {metadata.deployed_by.user.spec.email}"
        else:
            yield "deployed_by", f"App: {metadata.deployed_by.application.spec.name}"
    yield "short_name", metadata.short_name
    yield "deployed_at", metadata.deployed_at.ToDatetime()
    yield "environment_name", metadata.environment_name


class LazyEntity:
    """
    Fetches the entity when the entity is called or when the entity is retrieved.
    The entity is derived from RemoteEntity so that it behaves exactly like the mimicked entity.
    """

    def __init__(self, name: str, getter: Callable[..., Coroutine[Any, Any, TaskDetails]], *args, **kwargs):
        self._task: Optional[TaskDetails] = None
        self._getter = getter
        self._name = name
        self._mutex = asyncio.Lock()

    @property
    def name(self) -> str:
        """
        Get the name of the task.
        """
        return self._name

    @syncify
    async def fetch(self) -> TaskDetails:
        """
        Forwards all other attributes to task, causing the task to be fetched!
        """
        async with self._mutex:
            if self._task is None:
                self._task = await self._getter()
                if self._task is None:
                    raise RuntimeError(f"Error downloading the task {self._name}, (check original exception...)")
            return self._task

    @syncify
    async def override(
        self,
        **kwargs: Any,
    ) -> LazyEntity:
        task_details = cast(TaskDetails, await self.fetch.aio())
        new_task_details = task_details.override(**kwargs)
        new_entity = LazyEntity(self._name, self._getter)
        new_entity._task = new_task_details
        return new_entity

    async def __call__(self, *args, **kwargs):
        """
        Forwards the call to the underlying task. The entity will be fetched if not already present
        """
        tk = await self.fetch.aio()
        return await tk(*args, **kwargs)

    def __repr__(self) -> str:
        return str(self)

    def __str__(self) -> str:
        return f"Future for task with name {self._name}"


AutoVersioning = Literal["latest", "current"]


def _apply_reusable_override(
    template: Any, reusable: Union[flyte.ReusePolicy, Literal["off"]], task_name: str, task_version: str
) -> None:
    """Switch a remote task's template to (or off) a reusable warm pool, in place."""
    from flyteidl2.core import tasks_pb2

    from flyte._internal.runtime.reuse import add_reusable, reuse_policy_to_pb

    is_actor = template.type == "actor"
    if not is_actor and template.type != "python":
        raise flyte.errors.RemoteTaskUsageError(
            f"Task [{task_name}] of type '{template.type}' does not support a reusable override."
        )
    custom = template.custom if is_actor and template.HasField("custom") else {}
    env_name = custom["name"] if "name" in custom else None
    # Key the new pool on the deployed pool's identity, which already covers the code bundle; the task version is
    # the fallback when the task was deployed without one.
    code_version = (
        (template.reuse_policy.version if template.HasField("reuse_policy") else "")
        or (custom["version"] if "version" in custom else "")
        or task_version
    )
    if is_actor:
        template.ClearField("custom")
        template.type = "python"
    # A plain python task runs on a pod of its own; add_reusable marks the task again when it moves to a pool.
    template.worker_kind = tasks_pb2.WORKER_KIND_UNSPECIFIED
    if reusable == "off":
        template.ClearField("reuse_policy")
        return
    template.reuse_policy.CopyFrom(reuse_policy_to_pb(reusable))
    add_reusable(template, reusable, code_bundle=None, parent_env_name=env_name, code_version=code_version)


@dataclass(frozen=True)
class TaskDetails(ToJSONMixin):
    pb2: task_definition_pb2.TaskDetails
    max_inline_io_bytes: int = 10 * 1024 * 1024  # 10 MB
    overriden_queue: Optional[str] = None
    overridden: bool = False  # Flag if the TaskDetails was overridden

    @classmethod
    def get(
        cls,
        name: str,
        project: str | None,
        domain: str | None,
        version: str | None = None,
        auto_version: AutoVersioning | None = None,
    ) -> LazyEntity:
        """
        Get a task by its ID or name. If both are provided, the ID will take precedence.

        Either version or auto_version are required parameters.

        Args:
            name: The name of the task.
            project: The project of the task.
            domain: The domain of the task.
            version: The version of the task.
            auto_version: If set to "latest", the latest-by-time ordered from now, version of the task will be used.
                If set to "current", the version will be derived from the callee tasks context. This is useful if you
                are
                deploying all environments with the same version. If auto_version is current, you can only access the
                task from
                within a task context.
        """

        if version is None and auto_version is None:
            raise ValueError("Either version or auto_version must be provided.")

        if version is None and auto_version not in ["latest", "current"]:
            raise ValueError("auto_version must be either 'latest' or 'current'.")

        async def deferred_get(_version: str | None, _auto_version: AutoVersioning | None) -> TaskDetails:
            if _version is None:
                if _auto_version == "latest":
                    tasks = []
                    async for x in Task.listall.aio(
                        by_task_name=name,
                        project=project,
                        domain=domain,
                        sort_by=("created_at", "desc"),
                        limit=1,
                    ):
                        tasks.append(x)
                    if not tasks:
                        raise flyte.errors.RemoteTaskNotFoundError(
                            f"No versions found for Task {name} in project {project}, domain {domain}."
                        )
                    _version = tasks[0].version
                elif _auto_version == "current":
                    ctx = flyte.ctx()
                    if not ctx:
                        raise ValueError("auto_version=current can only be used within a task context.")
                    _version = ctx.version
            cfg = get_init_config()
            task_id = task_definition_pb2.TaskIdentifier(
                org=cfg.org,
                project=project or cfg.project,
                domain=domain or cfg.domain,
                name=name,
                version=_version,
            )
            try:
                resp = await get_client().task_service.get_task_details(
                    task_service_pb2.GetTaskDetailsRequest(
                        task_id=task_id,
                    )
                )
                return cls(resp.details)
            except ConnectError as err:
                if err.code == Code.NOT_FOUND:
                    raise flyte.errors.RemoteTaskNotFoundError(
                        f"Task {name}, version {_version} not found in {project} {domain}."
                    )
                raise

        return LazyEntity(
            name=name, getter=functools.partial(deferred_get, _version=version, _auto_version=auto_version)
        )

    @classmethod
    async def fetch(
        cls,
        name: str,
        project: str | None = None,
        domain: str | None = None,
        version: str | None = None,
        auto_version: AutoVersioning | None = None,
    ) -> TaskDetails:
        lazy = TaskDetails.get(name, project=project, domain=domain, version=version, auto_version=auto_version)
        return await lazy.fetch.aio()

    @property
    def name(self) -> str:
        """
        The name of the task.
        """
        return self.pb2.task_id.name

    @property
    def version(self) -> str:
        """
        The version of the task.
        """
        return self.pb2.task_id.version

    @property
    def task_type(self) -> str:
        """
        The type of the task.
        """
        return self.pb2.spec.task_template.type

    @property
    def default_input_args(self) -> Tuple[str, ...]:
        """
        The default input arguments of the task.
        """
        return tuple(x.name for x in self.pb2.spec.default_inputs)

    @property
    def required_args(self) -> Tuple[str, ...]:
        """
        The required input arguments of the task.
        """
        return tuple(x for x, _ in self.interface.inputs.items() if x not in self.default_input_args)

    @property
    def input_names(self) -> Optional[Tuple[str, ...]]:
        """
        The task's inputs in the order its signature declares them, or None if the task was
        deployed before the order was recorded, in which case it takes keyword arguments only.
        """
        from flyte._internal.runtime.types_serde import declared_input_order

        order = declared_input_order(self.pb2.spec.task_template.config)
        return None if order is None else tuple(order)

    def _bind_positional(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Dict[str, Any]:
        names = self.input_names
        if names is None:
            raise flyte.errors.RemoteTaskUsageError(
                f"Remote task {self.name} was deployed without its input order, so it takes keyword "
                f"arguments only. Redeploy it to call it with positional arguments."
            )
        if len(args) > len(names):
            raise TypeError(f"{self.name}() takes {len(names)} positional arguments but {len(args)} were given")
        bound = dict(zip(names, args))
        for name in bound:
            if name in kwargs:
                raise TypeError(f"{self.name}() got multiple values for argument '{name}'")
        return {**bound, **kwargs}

    @functools.cached_property
    def interface(self) -> NativeInterface:
        """
        The interface of the task.
        """
        import flyte.types as types

        return types.guess_interface(self.pb2.spec.task_template.interface, default_inputs=self.pb2.spec.default_inputs)

    @property
    def cache(self) -> flyte.Cache:
        """
        The cache policy of the task.
        """
        metadata = self.pb2.spec.task_template.metadata
        behavior: CacheBehavior
        if not metadata.discoverable:
            behavior = "disable"
        elif metadata.discovery_version:
            behavior = "override"
        else:
            behavior = "auto"

        return flyte.Cache(
            behavior=behavior,
            version_override=metadata.discovery_version or None,
            serialize=metadata.cache_serializable,
            ignored_inputs=tuple(metadata.cache_ignore_input_vars),
            max_age=metadata.cache_max_age.ToTimedelta() if metadata.HasField("cache_max_age") else None,
        )

    @property
    def secrets(self):
        """
        Get the list of secret keys required by the task.
        """
        return [s.key for s in self.pb2.spec.task_template.security_context.secrets]

    @property
    def resources(self):
        """
        Get the resource requests and limits for the task as a tuple (requests, limits).
        """
        if self.pb2.spec.task_template.container is None:
            return ()
        return (
            self.pb2.spec.task_template.container.resources.requests,
            self.pb2.spec.task_template.container.resources.limits,
        )

    async def __call__(self, *args, **kwargs):
        """
        Forwards the call to the underlying task. The entity will be fetched if not already present
        """
        if len(args) > 0:
            kwargs = self._bind_positional(args, kwargs)
            args = ()

        ctx = internal_ctx()
        if ctx.is_task_context():
            # If we are in a task context, that implies we are executing a Run.
            # In this scenario, we should submit the task to the controller.
            # We will also check if we are not initialized, It is not expected to be not initialized
            from flyte._internal.controllers import get_controller

            controller = get_controller()
            if len(self.required_args) > 0:
                if len(args) + len(kwargs) < len(self.required_args):
                    raise ValueError(
                        f"Task {self.name} requires at least {self.required_args} arguments, "
                        f"but only received args:{args}  kwargs{kwargs}."
                    )
            if controller:
                return await controller.submit_task_ref(self, *args, **kwargs)
        raise flyte.errors.RemoteTaskUsageError(
            f"Remote tasks [{self.name}] cannot be executed locally, only remotely."
        )

    @property
    def queue(self) -> Optional[str]:
        """
        Get the queue name to use for task execution, if overridden.
        """
        return self.overriden_queue

    def override(
        self,
        *,
        short_name: Optional[str] = None,
        resources: Optional[flyte.Resources] = None,
        retries: Union[int, flyte.RetryStrategy] = 0,
        timeout: Optional[flyte.TimeoutType] = None,
        env_vars: Optional[Dict[str, str]] = None,
        secrets: Optional[flyte.SecretRequest] = None,
        service_account: Optional[str] = None,
        max_inline_io_bytes: Optional[int] = None,
        cache: Optional[flyte.Cache] = None,
        queue: Optional[str] = None,
        produces_artifacts: Optional[bool] = None,
        reusable: Union[flyte.ReusePolicy, Literal["off"], None] = None,
        **kwargs: Any,
    ) -> TaskDetails:
        """
        Create a new TaskDetails with overridden properties.

        Args:
            short_name: Optional short name for the task.
            resources: Optional resource requirements.
            retries: Number of retries or retry strategy.
            timeout: Execution timeout.
            env_vars: Environment variables to set.
            secrets: Secret requests for the task.
            service_account: Kubernetes service account to run task pods as.
            max_inline_io_bytes: Maximum inline I/O size in bytes.
            cache: Cache configuration.
            queue: Queue name for task execution.
            produces_artifacts: Whether the platform publishes this call's declared outputs as artifacts
                (see `flyte.artifacts.produces`).
            reusable: Run this call on a reusable (warm) pool with the given `flyte.ReusePolicy`, or `"off"` to run
                it as a one-off pod. The overridden call lands on its own warm pool, separate from the deployed one
                and keyed by the policy, the deployed pool's version (else the task version) and the pod spec, so
                combine it with `resources=` to get a warm pool of bigger pods. Every call with the same overrides
                shares that pool.

        Returns:
            A new TaskDetails instance with the overrides applied.
        """
        if len(kwargs) > 0:
            raise flyte.errors.RemoteTaskUsageError(
                f"RemoteTasks [{self.name}] do not support overriding with kwargs: {kwargs}, "
                f"Check the parameters for override method."
            )
        pb2 = task_definition_pb2.TaskDetails()
        pb2.CopyFrom(self.pb2)

        if short_name:
            pb2.spec.short_name = short_name

        template = pb2.spec.task_template
        if secrets:
            existing_service_account = (
                template.security_context.run_as.k8s_service_account
                if template.HasField("security_context") and template.security_context.HasField("run_as")
                else None
            )
            template.security_context.CopyFrom(
                get_security_context(secrets, service_account or existing_service_account)
            )
        elif service_account:
            template.security_context.run_as.k8s_service_account = service_account

        if template.HasField("container"):
            old_env = {kv.key: kv.value for kv in template.container.env}
            apple_silicon = _apple_silicon_env_after_override(old_env, env_vars, resources, self.name)
            if env_vars or apple_silicon != {k: v for k, v in old_env.items() if k.startswith("_F_APPLE_SILICON_")}:
                # The override replaces the env, but the settings that send a gpu="AppleSilicon" task to the Mac are
                # the task's, not the user's: carry them (or drop them if the override moved it off Apple Silicon).
                new_env = {k: v for k, v in (env_vars or old_env).items() if not k.startswith("_F_APPLE_SILICON_")}
                new_env.update(apple_silicon)
                template.container.env.clear()
                template.container.env.extend([literals_pb2.KeyValuePair(key=k, value=v) for k, v in new_env.items()])
            if resources:
                template.container.resources.CopyFrom(get_proto_resources(resources))
        elif template.HasField("k8s_pod") and (resources or env_vars):
            # Pod-template tasks (e.g. multi-container / sandbox envs) carry the
            # primary container's resources and env inside the k8s_pod pod_spec
            # Struct, not in template.container. Apply the override there too —
            # otherwise the container resource requests (including the GPU
            # *count*, nvidia.com/gpu) and env vars are dropped, and the pod
            # schedules without a GPU even though the accelerator type is set
            # below.
            _apply_overrides_to_primary_container(template, resources=resources, env_vars=env_vars)

        if resources:
            # Resource overrides must also carry the extended resources — the
            # GPU/accelerator (device type -> nodeSelector/toleration) and
            # shared memory — not just the container CPU/memory/GPU-count
            # entries. Without this an override that requests a GPU (e.g.
            # Resources(gpu="L40s:1")) drops the accelerator entirely, so the
            # pod never schedules on a GPU node. Mirrors the build path
            # (task_serde.get_proto_extended_resources). `resources` is a full
            # replacement, so clear the field when the override has no extended
            # resources rather than leaving a stale accelerator behind.
            ext = get_proto_extended_resources(resources)
            if ext is not None:
                template.extended_resources.CopyFrom(ext)
            else:
                template.ClearField("extended_resources")

        md = template.metadata
        if produces_artifacts is not None:
            md.produces_artifacts = produces_artifacts

        if retries:
            md.retries.CopyFrom(get_proto_retry_strategy(retries))

        if timeout:
            mr = get_proto_max_runtime(timeout)
            if mr is not None:
                md.timeout.CopyFrom(mr)
            ts = get_proto_timeout_strategy(timeout)
            if ts is not None:
                md.timeouts.CopyFrom(ts)
            else:
                md.ClearField("timeouts")

        if cache:
            if cache.behavior == "disable":
                md.discoverable = False
                md.discovery_version = ""
            elif cache.behavior == "override":
                md.discoverable = True
                if not cache.version_override:
                    raise ValueError("cache.version_override must be set when cache.behavior is 'override'")
                md.discovery_version = cache.version_override
            else:
                if cache.behavior == "auto":
                    raise ValueError("cache.behavior must be 'disable' or 'override' for remote tasks")
                raise ValueError(f"Invalid cache behavior: {cache.behavior}.")
            md.cache_serializable = cache.serialize
            md.cache_ignore_input_vars[:] = list(cache.ignored_inputs or ())
            if cache.max_age is None:
                md.ClearField("cache_max_age")
            else:
                md.cache_max_age.CopyFrom(_to_duration(cache.max_age))

        if reusable is not None:
            # Last: the warm-pool key hashes the final container / security context / metadata.
            _apply_reusable_override(template, reusable, self.name, self.version)

        return TaskDetails(
            pb2,
            max_inline_io_bytes=max_inline_io_bytes or self.max_inline_io_bytes,
            overriden_queue=queue,
            overridden=True,
        )

    def __rich_repr__(self) -> rich.repr.Result:
        """
        Rich representation of the task.
        """
        yield "short_name", self.pb2.spec.short_name
        yield "environment", self.pb2.spec.environment
        yield "default_inputs_keys", self.default_input_args
        yield "required_args", self.required_args
        yield "raw_default_inputs", [str(x) for x in self.pb2.spec.default_inputs]
        yield "project", self.pb2.task_id.project
        yield "domain", self.pb2.task_id.domain
        yield "name", self.name
        yield "version", self.version
        yield "task_type", self.task_type
        yield "cache", self.cache
        yield "interface", self.name + str(self.interface)
        yield "secrets", self.secrets
        yield "resources", self.resources


@dataclass
class Task(ToJSONMixin):
    pb2: task_definition_pb2.Task

    def __init__(self, pb2: task_definition_pb2.Task):
        """
        Initialize a Task object.

        Args:
            pb2: The task protobuf definition.
        """
        self.pb2 = pb2

    @property
    def name(self) -> str:
        """
        The name of the task.
        """
        return self.pb2.task_id.name

    @property
    def version(self) -> str:
        """
        The version of the task.
        """
        return self.pb2.task_id.version

    @property
    def entrypoint(self) -> bool:
        """
        Whether this task is marked as an entrypoint. Not populated in listing responses;
        fetch `TaskDetails` to read the authoritative value from the task template.
        """
        return False

    @property
    def url(self) -> str:
        """
        Get the console URL for viewing the task.
        """
        client = get_client()
        return client.console.task_url(
            project=self.pb2.task_id.project,
            domain=self.pb2.task_id.domain,
            task_name=self.pb2.task_id.name,
        )

    @classmethod
    def get(
        cls,
        name: str,
        project: str | None = None,
        domain: str | None = None,
        version: str | None = None,
        auto_version: AutoVersioning | None = None,
    ) -> LazyEntity:
        """
        Get a task by its ID or name. If both are provided, the ID will take precedence.

        Either version or auto_version are required parameters.

        Args:
            name: The name of the task.
            project: The project of the task.
            domain: The domain of the task.
            version: The version of the task.
            auto_version: If set to "latest", the latest-by-time ordered from now, version of the task will be used.
                If set to "current", the version will be derived from the callee tasks context. This is useful if you
                are
                deploying all environments with the same version. If auto_version is current, you can only access the
                task from
                within a task context.
        """
        return TaskDetails.get(name, project=project, domain=domain, version=version, auto_version=auto_version)

    @syncify
    @classmethod
    async def listall(
        cls,
        by_task_name: str | None = None,
        by_task_env: str | None = None,
        project: str | None = None,
        domain: str | None = None,
        sort_by: Tuple[str, Literal["asc", "desc"]] | None = None,
        limit: int = 100,
        entrypoint: bool | None = None,
    ) -> Union[AsyncIterator[Task], Iterator[Task]]:
        """
        Get all tasks for the current project and domain.

        Args:
            by_task_name: If provided, only tasks with this name will be returned.
            by_task_env: If provided, only tasks with this environment prefix will be returned.
            project: The project to filter tasks by. If None, the current project will be used.
            domain: The domain to filter tasks by. If None, the current domain will be used.
            sort_by: The sorting criteria for the project list, in the format (field, order).
            limit: The maximum number of tasks to return.
            entrypoint: If True, only entrypoint tasks will be returned.

        Returns:
            An iterator of tasks.
        """
        ensure_client()
        if limit <= 0:
            return
        token = None
        sort_by = sort_by or ("created_at", "asc")
        sort_pb2 = list_pb2.Sort(
            key=sort_by[0], direction=list_pb2.Sort.ASCENDING if sort_by[1] == "asc" else list_pb2.Sort.DESCENDING
        )
        cfg = get_init_config()
        filters = []
        if by_task_name:
            filters.append(
                list_pb2.Filter(
                    function=list_pb2.Filter.Function.EQUAL,
                    field="name",
                    values=[by_task_name],
                )
            )
        if by_task_env:
            # ideally we should have a STARTS_WITH filter, but it is not supported yet
            filters.append(
                list_pb2.Filter(
                    function=list_pb2.Filter.Function.CONTAINS,
                    field="name",
                    values=[f"{by_task_env}."],
                )
            )
        known_filters = []
        if entrypoint is not None:
            known_filters.append(task_service_pb2.ListTasksRequest.KnownFilter(is_entrypoint=entrypoint))
        batch_size = effective_batch_size(cfg)
        remaining = limit
        retrieved = 0
        while remaining > 0:
            resp = await get_client().task_service.list_tasks(
                task_service_pb2.ListTasksRequest(
                    org=cfg.org,
                    project_id=identifier_pb2.ProjectIdentifier(
                        organization=cfg.org,
                        domain=domain or cfg.domain,
                        name=project or cfg.project,
                    ),
                    request=list_pb2.ListRequest(
                        sort_by=sort_pb2,
                        filters=filters,
                        limit=min(batch_size, remaining),
                        token=token,
                    ),
                    known_filters=known_filters,
                )
            )
            token = resp.token
            for t in resp.tasks:
                yield cls(t)
                retrieved += 1
                remaining -= 1
                if remaining == 0:
                    logger.debug(f"Retrieved {retrieved} tasks, stopping iteration.")
                    return
            if not token:
                logger.debug(f"Retrieved {retrieved} tasks, stopping iteration.")
                break

    def __rich_repr__(self) -> rich.repr.Result:
        """
        Rich representation of the task.
        """
        yield "project", self.pb2.task_id.project
        yield "domain", self.pb2.task_id.domain
        yield "name", self.pb2.task_id.name
        yield "version", self.pb2.task_id.version
        yield "short_name", self.pb2.metadata.short_name
        for t in _repr_task_metadata(self.pb2.metadata):
            yield t


if __name__ == "__main__":
    tk = Task.get(name="example_task")

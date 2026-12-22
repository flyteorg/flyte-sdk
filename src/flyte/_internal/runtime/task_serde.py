"""
This module provides functionality to serialize and deserialize tasks to and from the wire format.
It includes a Resolver interface for loading tasks, and functions to load classes and tasks.
"""

import copy
import typing
from datetime import timedelta
from typing import Optional, cast

from flyteidl2.common import identifier_pb2 as common_identifier_pb2
from flyteidl2.core import identifier_pb2, literals_pb2, security_pb2, tasks_pb2
from flyteidl2.core.execution_pb2 import TaskLog
from flyteidl2.task import common_pb2, environment_pb2, task_definition_pb2
from google.protobuf.duration_pb2 import Duration
from google.protobuf.wrappers_pb2 import BoolValue

import flyte.errors
from flyte._cache.cache import VersionParameters, cache_from_request
from flyte._logging import logger
from flyte._pod import _PRIMARY_CONTAINER_NAME_FIELD, PodTemplate, _clone_with_primary
from flyte._secret import SecretRequest, secrets_from_request
from flyte._task import AsyncFunctionTaskTemplate, TaskTemplate
from flyte.models import CodeBundle, SerializationContext, TaskContext

from ... import ReusePolicy
from ..._retry import Backoff, RetryStrategy
from ..._timeout import Timeout, TimeoutType, timeout_from_request
from .resources_serde import get_apple_silicon_execution_env, get_proto_extended_resources, get_proto_resources
from .reuse import add_reusable, reuse_policy_to_pb
from .types_serde import INPUT_ORDER_CONFIG_KEY, transform_native_to_typed_interface

_MAX_ENV_NAME_LENGTH = 63  # Maximum length for environment names
_MAX_TASK_SHORT_NAME_LENGTH = 63  # Maximum length for task short names

# Mirrors flyte._code_bundle.bundle._pickled_file_extension; duplicated to keep this module
# import-light (task_serde is on the task-startup path).
_PICKLED_FILE_EXTENSION = ".pkl.gz"


def translate_task_to_wire(
    task: TaskTemplate,
    serialization_context: SerializationContext,
    default_inputs: Optional[typing.List[common_pb2.NamedParameter]] = None,
    task_context: Optional[TaskContext] = None,
) -> task_definition_pb2.TaskSpec:
    """
    Translate a task to a wire format. This is a placeholder function.

    Args:
        task: The task to translate.
        serialization_context: The serialization context to use for the translation.
        default_inputs: Optional list of default inputs for the task.
        task_context: Optional task context.

    Returns:
        The translated task.
    """
    tt = get_proto_task(task, serialization_context, task_context)
    env: environment_pb2.Environment | None = None

    if task.parent_env and task.parent_env():
        _env = task.parent_env()
        if _env:
            env = environment_pb2.Environment(name=_env.name[:_MAX_ENV_NAME_LENGTH])
    return task_definition_pb2.TaskSpec(
        task_template=tt,
        default_inputs=default_inputs,
        short_name=task.short_name[:_MAX_TASK_SHORT_NAME_LENGTH],
        environment=env,
    )


def get_security_context(
    secrets: Optional[SecretRequest],
    service_account: Optional[str] = None,
) -> Optional[security_pb2.SecurityContext]:
    """
    Get the security context from a list of secrets. This is a placeholder function.

    Args:
        secrets: The list of secrets to use for the security context.

    Returns:
        The security context.
    """
    if secrets is None and not service_account:
        return None

    secret_list = secrets_from_request(secrets) if secrets is not None else []
    return security_pb2.SecurityContext(
        run_as=security_pb2.Identity(k8s_service_account=service_account) if service_account else None,
        secrets=[
            security_pb2.Secret(
                group=secret.group,
                key=secret.key,
                mount_requirement=(
                    security_pb2.Secret.MountType.ENV_VAR if secret.as_env_var else security_pb2.Secret.MountType.FILE
                ),
                env_var=secret.as_env_var,
            )
            for secret in secret_list
        ],
    )


def _to_duration(value: timedelta | int | None) -> Optional[Duration]:
    """timedelta/int (seconds) -> google.protobuf.Duration; None passes through."""
    if value is None:
        return None
    if isinstance(value, int):
        value = timedelta(seconds=value)
    total = value.total_seconds()
    seconds = int(total)
    nanos = round((total - seconds) * 1_000_000_000)
    return Duration(seconds=seconds, nanos=nanos)


def _to_timeout_duration(value: timedelta | int | None) -> Optional[Duration]:
    """Like `_to_duration`, but for timeout/deadline fields where `0`
    means "unlimited" (same as `None`) and is omitted on the wire."""
    if value is None:
        return None
    if isinstance(value, int):
        value = timedelta(seconds=value)
    if value.total_seconds() == 0:
        return None
    return _to_duration(value)


def _backoff_to_proto(backoff: Backoff) -> literals_pb2.Backoff:
    proto = literals_pb2.Backoff(base=_to_duration(backoff.base), factor=backoff.factor)
    if backoff.cap is not None:
        proto.cap.CopyFrom(_to_duration(backoff.cap))
    return proto


def _retry_policy_to_proto(policy: RetryStrategy | int) -> literals_pb2.RetryPolicy:
    # `RetryStrategy` normalizes an int to a `RetryStrategy` at construction, but it is a mutable
    # dataclass, so a field assigned afterwards can still hold a bare count.
    if isinstance(policy, int):
        return literals_pb2.RetryPolicy(retries=policy)
    proto = literals_pb2.RetryPolicy(retries=policy.count)
    if policy.backoff is not None:
        proto.backoff.CopyFrom(_backoff_to_proto(policy.backoff))
    return proto


def get_proto_retry_strategy(
    retries: RetryStrategy | int | None,
) -> Optional[literals_pb2.RetryStrategy]:
    if retries is None:
        return None

    if isinstance(retries, int):
        raise AssertionError("Retries should be an instance of RetryStrategy, not int")

    proto = literals_pb2.RetryStrategy(retries=retries.count)
    if retries.backoff is not None:
        proto.backoff.CopyFrom(_backoff_to_proto(retries.backoff))
    # The system policy is written only when the task sets one: an unset field and a policy of 0
    # retries mean different things to the backend.
    if retries.on_system_error is not None:
        proto.on_system_error.CopyFrom(_retry_policy_to_proto(retries.on_system_error))
    return proto


def get_proto_max_runtime(timeout: TimeoutType | None) -> Optional[Duration]:
    """Serialize `Timeout.max_runtime` for `TaskMetadata.timeout`. Returns
    `None` (omits the wire field) when the bound is unset or zero — both
    mean unlimited."""
    if timeout is None:
        return None
    return _to_timeout_duration(timeout_from_request(timeout).max_runtime)


def get_proto_timeout_strategy(timeout: TimeoutType | None) -> Optional[literals_pb2.TimeoutStrategy]:
    """
    Serialize the queued-timeout and deadline fields into
    `TaskMetadata.timeouts`. Returns `None` if neither bound is set, so
    the caller can leave the wire field unset (= unlimited). A bound is
    considered unset when it is `None` or zero.

    SDK `Timeout.max_queued_time` maps to proto `TimeoutStrategy.queued_timeout`.
    """
    if timeout is None:
        return None
    t: Timeout = timeout_from_request(timeout)
    queued = _to_timeout_duration(t.max_queued_time)
    deadline = _to_timeout_duration(t.deadline)
    if queued is None and deadline is None:
        return None
    proto = literals_pb2.TimeoutStrategy()
    if queued is not None:
        proto.queued_timeout.CopyFrom(queued)
    if deadline is not None:
        proto.deadline.CopyFrom(deadline)
    return proto


def get_proto_task(
    task: TaskTemplate, serialize_context: SerializationContext, task_context: Optional[TaskContext] = None
) -> tasks_pb2.TaskTemplate:
    task_id = identifier_pb2.Identifier(
        resource_type=identifier_pb2.ResourceType.TASK,
        project=serialize_context.project,
        domain=serialize_context.domain,
        org=serialize_context.org,
        name=task.name,
        version=serialize_context.version,
    )

    extra_config: typing.Dict[str, str] = {INPUT_ORDER_CONFIG_KEY: ",".join(task.native_interface.inputs)}
    pod = None
    container = None
    sql = task.sql(serialize_context)

    if task.pod_template and not isinstance(task.pod_template, str):
        pod = _get_k8s_pod(_get_urun_container(serialize_context, task), task.pod_template)
        extra_config[_PRIMARY_CONTAINER_NAME_FIELD] = task.pod_template.primary_container_name
    elif sql is None and task.runs_in_container:
        container = _get_urun_container(serialize_context, task)
    log_links = []
    if task.links and task_context:
        action = task_context.action
        for link in task.links:
            uri = link.get_link(
                run_name=action.run_name or "",
                project=action.project or "",
                domain=action.domain or "",
                context=task_context.custom_context or {},
                parent_action_name=action.name or "",
                action_name="{{.actionName}}",
                pod_name="{{.podName}}",
            )
            task_log = TaskLog(name=link.name, uri=uri, icon_uri=link.icon_uri)
            log_links.append(task_log)

    custom = task.custom_config(serialize_context)

    # -------------- CACHE HANDLING ----------------------
    task_cache = cache_from_request(task.cache)
    cache_enabled = task_cache.is_enabled()

    # The version is computed even when caching is disabled (falling back to the auto policy):
    # it feeds metadata.discovery_version, which identifies the task's code in deterministic
    # action names so recovery can tell "same task code" apart from "changed code"
    # (see convert.generate_task_identity_hash).
    if serialize_context.code_bundle and serialize_context.code_bundle.pkl:
        logger.debug(f"Detected pkl bundle for task {task.name}, using computed version as cache version")
        cache_version = serialize_context.code_bundle.computed_version
    else:
        if isinstance(task, AsyncFunctionTaskTemplate):
            version_parameters = VersionParameters(func=cast(typing.Callable, task.func), image=task.image)
        else:
            version_parameters = VersionParameters(func=None, image=task.image)
        version_cache = task_cache if cache_enabled else cache_from_request("auto")
        cache_version = version_cache.get_version(version_parameters)
        logger.debug(
            f"Cache {'enabled' if cache_enabled else 'disabled'} for task {task.name}, version {cache_version}"
        )

    image_build_run = None
    if serialize_context.image_cache and task.parent_env_name in serialize_context.image_cache.build_run_ids:
        run_id_data = serialize_context.image_cache.build_run_ids[task.parent_env_name]
        image_build_run = common_identifier_pb2.RunIdentifier(
            org=run_id_data.org,
            project=run_id_data.project,
            domain=run_id_data.domain,
            name=run_id_data.name,
        )

    task_template = tasks_pb2.TaskTemplate(
        id=task_id,
        type=task.task_type,
        metadata=tasks_pb2.TaskMetadata(
            discoverable=cache_enabled,
            discovery_version=cache_version,
            cache_serializable=task_cache.serialize,
            cache_ignore_input_vars=(task_cache.get_ignored_inputs() if cache_enabled else None),
            cache_max_age=_to_duration(task_cache.max_age),
            runtime=tasks_pb2.RuntimeMetadata(
                version=flyte.version(),
                type=tasks_pb2.RuntimeMetadata.RuntimeType.FLYTE_SDK,
                flavor="python",
            ),
            retries=get_proto_retry_strategy(task.retries),
            timeout=get_proto_max_runtime(task.timeout),
            timeouts=get_proto_timeout_strategy(task.timeout),
            pod_template_name=(task.pod_template if task.pod_template and isinstance(task.pod_template, str) else None),
            interruptible=task.interruptible,
            generates_deck=BoolValue(value=task.report),
            debuggable=task.debuggable if task.reusable is None else False,
            is_entrypoint=task.entrypoint,
            produces_artifacts=task.produces_artifacts,
            log_links=log_links,
            image_build_run=image_build_run,
            code_bundle_uri=serialize_context.code_bundle.tgz if serialize_context.code_bundle else None,
        ),
        interface=transform_native_to_typed_interface(task.native_interface),
        custom=custom if len(custom) > 0 else None,
        container=container,
        task_type_version=task.task_type_version,
        worker_kind=tasks_pb2.WorkerKind.Value(f"WORKER_KIND_{(task.worker_kind or 'unspecified').upper()}"),
        security_context=get_security_context(task.secrets, task.service_account),
        config=extra_config,
        k8s_pod=pod,
        sql=cast(Optional[tasks_pb2.Sql], sql),
        extended_resources=get_proto_extended_resources(task.resources),
    )

    if task.reusable is not None:
        if not isinstance(task.reusable, ReusePolicy):
            raise flyte.errors.RuntimeUserError(
                "BadConfig", f"Expected ReusePolicy, got {type(task.reusable)} for task {task.name}"
            )
        env_name = None
        if task.parent_env is not None:
            env = task.parent_env()
            if env is not None:
                env_name = env.name
        # Carry the reuse policy as a first-class field on the task template.
        task_template.reuse_policy.CopyFrom(reuse_policy_to_pb(task.reusable))
        if task.task_type == TaskTemplate.task_type:
            # actor: keep the "actor" spec in `custom` for backward compatibility with readers
            # that predate the reuse_policy field.
            return add_reusable(task_template, task.reusable, serialize_context.code_bundle, env_name)

    return task_template


def lookup_image_in_cache(serialize_context: SerializationContext, env_name: str, image: flyte.Image) -> str:
    # Check cache first - this handles resolved ref_name images where base_image
    # was set on the environment but not propagated to the task's image reference
    if serialize_context.image_cache and env_name in serialize_context.image_cache.image_lookup:
        return serialize_context.image_cache.image_lookup[env_name]

    if image._ref_name is None and (not serialize_context.image_cache or len(image._layers) == 0):
        # This computes the image uri, computing hashes as necessary so can fail if done remotely.
        return image.uri

    # Has cache and layers but env not found in cache
    raise flyte.errors.RuntimeUserError(
        "MissingEnvironment",
        f"Environment '{env_name}' not found in image cache.\n\n"
        "💡 To fix this:\n"
        "  1. If your parent environment calls a task in another environment,"
        " declare that dependency using 'depends_on=[...]'.\n"
        "     Example:\n"
        "         env1 = flyte.TaskEnvironment(\n"
        "             name='outer',\n"
        "             image=flyte.Image.from_debian_base().with_pip_packages('requests'),\n"
        "             depends_on=[env2, env3],\n"
        "         )\n"
        "  2. If you're using os.getenv() to set the environment name,"
        " make sure the runtime environment has the same environment variable defined.\n"
        "     Example:\n"
        "         env = flyte.TaskEnvironment(\n"
        '             name=os.getenv("my-name"),\n'
        '             env_vars={"my-name": os.getenv("my-name")},\n'
        "         )\n",
    )


def _get_urun_container(serialize_context: SerializationContext, task_template: TaskTemplate) -> tasks_pb2.Container:
    img = task_template.image
    explicit_uri: str | None = None
    if isinstance(img, str):
        # `TaskTemplate.__post_init__` turns a string image into an `Image`, but `image` is a plain dataclass field
        # declared to accept a URI, so one assigned after construction (`my_task.image = "repo/img@sha256:..."`)
        # arrives here as a string. Resolve it the same way construction does, as `app_serde` does for apps.
        from flyte._image import Image, _detect_python_version

        if img == "auto":
            img = Image.from_debian_base(python_version=_detect_python_version())
        else:
            # The image cache is keyed by environment, so looking this up there would silently swap the URI
            # the user picked for this task for its environment's image.
            explicit_uri = img
            img = Image.from_base(img)

    env_vars = {
        **(task_template.env_vars or {}),
        **get_apple_silicon_execution_env(task_template.resources, img, task_template.env_vars),
    }
    env = [literals_pb2.KeyValuePair(key=k, value=v) for k, v in env_vars.items()] if env_vars else None
    resources = get_proto_resources(task_template.resources)

    env_name = task_template.parent_env_name
    if env_name is None:
        raise flyte.errors.RuntimeSystemError("BadConfig", f"Task {task_template.name} has no parent environment name")

    img_uri = explicit_uri or (lookup_image_in_cache(serialize_context, env_name, img) if img else None)

    config_dict = task_template.config(serialize_context)
    config = [literals_pb2.KeyValuePair(key=k, value=v) for k, v in config_dict.items()] if config_dict else None

    return tasks_pb2.Container(
        image=img_uri,
        command=[],
        args=task_template.container_args(serialize_context),
        resources=resources,
        env=env,
        data_config=task_template.data_loading_config(serialize_context),
        config=config,
    )


def _sanitize_resource_name(resource: tasks_pb2.Resources.ResourceEntry) -> str:
    return tasks_pb2.Resources.ResourceName.Name(resource.name).lower().replace("_", "-")


def _get_k8s_pod(primary_container: tasks_pb2.Container, pod_template: PodTemplate) -> Optional[tasks_pb2.K8sPod]:
    """
    Get the K8sPod representation of the task template.

    Args:
        task: The task to convert.

    Returns:
        The K8sPod representation of the task template.
    """
    from kubernetes.client import ApiClient, V1PodSpec
    from kubernetes.client.models import V1EnvVar, V1ResourceRequirements

    if pod_template.pod_spec is None or not pod_template.pod_spec.containers:
        # A template that only sets labels/annotations (e.g. to pick a scheduling queue) gets the primary container.
        pod_template = _clone_with_primary(pod_template)
    else:
        pod_template = copy.deepcopy(pod_template)
    containers = cast(V1PodSpec, pod_template.pod_spec).containers
    primary_exists = False

    for container in containers:
        if container.name == pod_template.primary_container_name:
            primary_exists = True
            break

    if not primary_exists:
        raise ValueError(
            "No primary container defined in the pod spec."
            f" You must define a primary container with the name '{pod_template.primary_container_name}'."
        )
    final_containers = []

    for container in containers:
        # We overwrite the primary container attributes with the values given to ContainerTask.
        # The attributes include: image, command, args, resource, and env (env is unioned)

        if container.name == pod_template.primary_container_name:
            if container.image is None:
                # Copy the image from primary_container only if the image is not specified in the pod spec.
                container.image = primary_container.image

            container.command = list(primary_container.command)
            container.args = list(primary_container.args)

            limits, requests = {}, {}
            for resource in primary_container.resources.limits:
                limits[_sanitize_resource_name(resource)] = resource.value
            for resource in primary_container.resources.requests:
                requests[_sanitize_resource_name(resource)] = resource.value

            if len(limits) > 0 or len(requests) > 0:
                # Merge the task-declared resources (cpu/mem/gpu from Resources(...))
                # into whatever the pod template's primary container already set,
                # instead of replacing it. This preserves extended-resource requests
                # (e.g. device-plugin resources like "smarter-devices/fuse") that can
                # only be expressed through the pod template — replacing would silently
                # drop them. Task-declared keys win on conflict. Mirrors the backend's
                # flytek8s MergeResources behavior.
                existing = container.resources or V1ResourceRequirements()
                merged_limits = {**(existing.limits or {}), **limits}
                merged_requests = {**(existing.requests or {}), **requests}
                container.resources = V1ResourceRequirements(
                    limits=merged_limits,
                    requests=merged_requests,
                    claims=existing.claims,
                )

            if primary_container.env is not None:
                container.env = [V1EnvVar(name=e.key, value=e.value) for e in primary_container.env] + (
                    container.env or []
                )

        final_containers.append(container)

    cast(V1PodSpec, pod_template.pod_spec).containers = final_containers
    pod_spec = ApiClient().sanitize_for_serialization(pod_template.pod_spec)

    metadata = tasks_pb2.K8sObjectMetadata(labels=pod_template.labels, annotations=pod_template.annotations)
    # A task with a pod template has no `Container` on the wire, so this is where the backend finds `data_config`.
    data_config = primary_container.data_config if primary_container.HasField("data_config") else None
    return tasks_pb2.K8sPod(pod_spec=pod_spec, metadata=metadata, data_config=data_config)


def _bundle_from_args(args: typing.Sequence[str]) -> Optional[CodeBundle]:
    """Parse the entrypoint arguments a task was launched with into a CodeBundle."""
    pkl_path = None
    tgz_path = None
    dest_path: str = "."
    version = ""
    for i, v in enumerate(args):
        if v == "--pkl":
            # Extract the code bundle path from the argument
            pkl_path = args[i + 1] if i + 1 < len(args) else None
        elif v == "--tgz":
            # Extract the code bundle path from the argument
            tgz_path = args[i + 1] if i + 1 < len(args) else None
        elif v == "--dest":
            # Extract the destination path from the argument
            dest_path = args[i + 1] if i + 1 < len(args) else "."
        elif v == "--version":
            # Extract the version from the argument
            version = args[i + 1] if i + 1 < len(args) else ""
    if pkl_path or tgz_path:
        return CodeBundle(
            destination=dest_path,
            tgz=tgz_path,
            pkl=pkl_path,
            computed_version=version,
        )
    return None


def _primary_container_args(k8s_pod: tasks_pb2.K8sPod, config: typing.Mapping[str, str] | None) -> typing.List[str]:
    """
    Args of the primary container of a K8sPod task target.

    The primary container is named by `K8sPod.primary_container_name`, falling back to the task
    config's `primary_container_name` key and finally to the first container in the spec — the
    same resolution order the backend uses when it looks for a code bundle in a pod-template task.
    """
    from google.protobuf.json_format import MessageToDict

    if not k8s_pod.HasField("pod_spec"):
        return []
    pod_spec = MessageToDict(k8s_pod.pod_spec)
    containers = pod_spec.get("containers") or []
    if not containers:
        return []

    name = k8s_pod.primary_container_name or (config or {}).get(_PRIMARY_CONTAINER_NAME_FIELD)
    if name:
        for c in containers:
            if c.get("name") == name:
                return list(c.get("args") or [])
    return list(containers[0].get("args") or [])


def extract_code_bundle(
    task_spec: task_definition_pb2.TaskSpec,
) -> Optional[CodeBundle]:
    """
    Extract the code bundle from the task spec.

    The bundle is recovered from the arguments the task's entrypoint was launched with
    (`--tgz` / `--pkl` / `--dest` / `--version`), for either a container or a K8sPod task target.
    When those are absent — an image that bakes the code in, or a target this function cannot
    introspect — the task template's `metadata.code_bundle_uri` is used as a last resort; it
    carries the bundle's location but not its destination or version.

    Args:
        task_spec: The task spec to extract the code bundle from.

    Returns:
        The extracted code bundle or None if not present.
    """
    template = task_spec.task_template

    container = template.container
    if container and container.args:
        bundle = _bundle_from_args(container.args)
        if bundle:
            return bundle

    if template.HasField("k8s_pod"):
        bundle = _bundle_from_args(_primary_container_args(template.k8s_pod, template.config))
        if bundle:
            return bundle

    uri = template.metadata.code_bundle_uri
    if uri:
        is_pkl = uri.split("?", 1)[0].split("#", 1)[0].lower().endswith(_PICKLED_FILE_EXTENSION)
        return CodeBundle(
            destination=".",
            tgz=None if is_pkl else uri,
            pkl=uri if is_pkl else None,
            computed_version="",
        )

    return None

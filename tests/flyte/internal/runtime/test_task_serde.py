from __future__ import annotations

import pathlib
from datetime import timedelta

import pytest
from flyteidl2.core import identifier_pb2, interface_pb2, literals_pb2, tasks_pb2, types_pb2
from flyteidl2.core.security_pb2 import Secret as ProtoSecret
from flyteidl2.core.security_pb2 import SecurityContext
from flyteidl2.task import common_pb2, environment_pb2
from google.protobuf.duration_pb2 import Duration
from kubernetes.client import (
    CoreV1ResourceClaim,
    V1Container,
    V1EnvVar,
    V1LocalObjectReference,
    V1PodResourceClaim,
    V1PodSecurityContext,
    V1PodSpec,
    V1ResourceRequirements,
)

import flyte
from flyte import PodTemplate
from flyte._internal.runtime.task_serde import (
    _get_k8s_pod,
    _get_urun_container,
    get_proto_max_runtime,
    get_proto_retry_strategy,
    get_proto_task,
    get_proto_timeout_strategy,
    get_security_context,
    lookup_image_in_cache,
    translate_task_to_wire,
)
from flyte._retry import Backoff, RetryStrategy
from flyte._secret import Secret
from flyte._timeout import Timeout
from flyte.extras import ContainerTask
from flyte.models import SerializationContext


def test_get_security_context():
    # Case 1: No secrets provided
    assert get_security_context(None) is None

    # Case 2: Single secret with environment variable
    secrets = Secret(group="group1", key="key1", as_env_var="ENV_VAR1")
    security_context = get_security_context(secrets)
    assert isinstance(security_context, SecurityContext)
    assert len(security_context.secrets) == 1
    assert security_context.secrets[0].group == "group1"
    assert security_context.secrets[0].key == "key1"
    assert security_context.secrets[0].mount_requirement == ProtoSecret.MountType.ENV_VAR
    assert security_context.secrets[0].env_var == "ENV_VAR1"

    # Case 3: Single secret with file mount
    secrets = Secret(group="group2", key="key2", as_env_var=None)
    security_context = get_security_context(secrets)
    assert isinstance(security_context, SecurityContext)
    assert len(security_context.secrets) == 1
    assert security_context.secrets[0].group == "group2"
    assert security_context.secrets[0].key == "key2"
    assert security_context.secrets[0].mount_requirement == ProtoSecret.MountType.ENV_VAR
    assert security_context.secrets[0].env_var == "GROUP2_KEY2"

    # Case 4: Multiple secrets
    secrets = [
        Secret(group="group1", key="key1", as_env_var="ENV_VAR1"),
        Secret(group="group2", key="key2", as_env_var=None),
    ]
    security_context = get_security_context(secrets)
    assert isinstance(security_context, SecurityContext)
    assert len(security_context.secrets) == 2
    assert security_context.secrets[0].group == "group1"
    assert security_context.secrets[0].key == "key1"
    assert security_context.secrets[0].mount_requirement == ProtoSecret.MountType.ENV_VAR
    assert security_context.secrets[0].env_var == "ENV_VAR1"
    assert security_context.secrets[1].group == "group2"
    assert security_context.secrets[1].key == "key2"
    assert security_context.secrets[1].mount_requirement == ProtoSecret.MountType.ENV_VAR
    assert security_context.secrets[1].env_var == "GROUP2_KEY2"

    # Case 5: Invalid secret input (not a Secret or list of Secrets)
    with pytest.raises(AttributeError):
        get_security_context(["invalid_secret", 1])


def test_get_security_context_with_service_account():
    security_context = get_security_context(None, service_account="ml-sa")
    assert isinstance(security_context, SecurityContext)
    assert security_context.run_as.k8s_service_account == "ml-sa"
    assert len(security_context.secrets) == 0


def test_get_security_context_with_secrets_and_service_account():
    secrets = Secret(group="group1", key="key1", as_env_var="ENV_VAR1")
    security_context = get_security_context(secrets, service_account="ml-sa")

    assert security_context.run_as.k8s_service_account == "ml-sa"
    assert len(security_context.secrets) == 1
    assert security_context.secrets[0].group == "group1"
    assert security_context.secrets[0].key == "key1"


def test_get_proto_container_task():
    # Create a real task environment
    env = flyte.TaskEnvironment(
        name="test_env",
        image="python:3.10",
        resources=flyte.Resources(cpu="1", memory="2Gi"),
        env_vars={"ENV1": "val1", "ENV2": "val2"},
    )

    # Create a task using the environment
    @env.task(
        short_name="real_test_task",
        cache=flyte.Cache(behavior="auto"),
        retries=3,
        timeout=60,
    )
    async def t1(a: int, b: str) -> str:
        """Test function docstring"""
        return f"{a} {b}"

    # Get the task template from the decorated function
    task_template = t1

    # Create serialization context
    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    # Generate proto task
    proto_task = get_proto_task(task_template, context)

    # Verify the proto task properties
    assert isinstance(proto_task, tasks_pb2.TaskTemplate)

    # Check identifier
    assert proto_task.id.resource_type == identifier_pb2.ResourceType.TASK
    assert proto_task.id.project == "test-project"
    assert proto_task.id.domain == "test-domain"
    assert proto_task.id.name == "test_env.t1"
    assert proto_task.id.version == "test-version"
    assert proto_task.id.org == "test-org"

    # Check basic properties
    assert proto_task.type == "python"
    assert proto_task.task_type_version == 0

    # Check metadata
    assert proto_task.metadata.discoverable is True  # Cache is enabled
    assert not proto_task.metadata.HasField("cache_max_age")
    assert proto_task.metadata.retries.retries == 3
    assert proto_task.metadata.timeout.seconds == 60

    # Check interface
    inputs_dict = {entry.key: entry.value for entry in proto_task.interface.inputs.variables}
    outputs_dict = {entry.key: entry.value for entry in proto_task.interface.outputs.variables}
    assert inputs_dict["a"].type.simple == types_pb2.INTEGER  # Integer
    assert inputs_dict["b"].type.simple == types_pb2.STRING  # String
    assert outputs_dict["o0"].type.simple == types_pb2.STRING  # String

    # Check container
    assert proto_task.container.image.startswith("python:3.10")
    assert "a0" in " ".join(proto_task.container.args)
    assert len(proto_task.container.env) >= 2

    # Environment variables should be present
    env_vars = {env_var.key: env_var.value for env_var in proto_task.container.env}
    assert "ENV1" in env_vars
    assert env_vars["ENV1"] == "val1"
    assert "ENV2" in env_vars
    assert env_vars["ENV2"] == "val2"


@pytest.mark.parametrize(
    "max_age,seconds,nanos",
    [
        (0, 0, 0),
        (timedelta(days=2, microseconds=500_000), 172800, 500_000_000),
    ],
)
def test_get_proto_task_cache_max_age(max_age, seconds, nanos):
    env = flyte.TaskEnvironment(name="cache_max_age", image="python:3.10")

    @env.task(cache=flyte.Cache(behavior="auto", max_age=max_age))
    async def cached_task(value: int) -> int:
        return value

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    metadata = get_proto_task(cached_task, context).metadata
    assert metadata.HasField("cache_max_age")
    assert metadata.cache_max_age.seconds == seconds
    assert metadata.cache_max_age.nanos == nanos


def test_get_proto_task_ignored_cache_inputs():
    # Create a real task environment
    env = flyte.TaskEnvironment(
        name="test_env_cache",
        image="python:3.10",
        resources=flyte.Resources(cpu="1", memory="2Gi"),
        env_vars={"ENV1": "val1", "ENV2": "val2"},
    )

    # Create a task using the environment
    @env.task(
        short_name="real_test_task",
        cache=flyte.Cache(behavior="auto", ignored_inputs="my_ignored_input"),
        retries=3,
        timeout=60,
    )
    async def test_function(a: int, my_ignored_input: str) -> str:
        """Test function docstring"""
        return f"{a} {my_ignored_input}"

    # Get the task template from the decorated function
    task_template = test_function

    # Create serialization context
    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    # Generate proto task
    proto_task = get_proto_task(task_template, context)

    # Verify the proto task properties
    assert isinstance(proto_task, tasks_pb2.TaskTemplate)
    assert proto_task.metadata.cache_ignore_input_vars == ["my_ignored_input"]


def _container_task(**kwargs) -> ContainerTask:
    task = ContainerTask(
        name="pod_template_container_task",
        image="python:3.10",
        command=["/bin/sh", "-c", "cat /var/inputs/a > /var/outputs/b"],
        inputs={"a": str},
        outputs={"b": str},
        **kwargs,
    )
    flyte.TaskEnvironment.from_task("pod_template_container_env", task)
    return task


def _context() -> SerializationContext:
    return SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )


def test_get_proto_k8s_pod_task_keeps_the_container_tasks_data_config():
    """Copilot stages a raw container's inputs and outputs only when the backend finds `data_config`,
    which for a task with a pod template it reads from `K8sPod`, not from a `Container`."""
    pod_template = PodTemplate(
        pod_spec=V1PodSpec(
            containers=[V1Container(name="primary")],
            security_context=V1PodSecurityContext(fs_group=7000),
        ),
    )

    proto_task = get_proto_task(_container_task(pod_template=pod_template), _context())

    assert proto_task.WhichOneof("target") == "k8s_pod"
    assert proto_task.k8s_pod.pod_spec["securityContext"]["fsGroup"] == 7000
    data_config = proto_task.k8s_pod.data_config
    assert data_config.enabled
    assert data_config.input_path == "/var/inputs"
    assert data_config.output_path == "/var/outputs"


def test_get_proto_k8s_pod_task_data_config_matches_the_plain_container():
    pod_template = PodTemplate(pod_spec=V1PodSpec(containers=[V1Container(name="primary")]))

    with_pod = get_proto_task(_container_task(pod_template=pod_template), _context())
    without_pod = get_proto_task(_container_task(), _context())

    assert with_pod.k8s_pod.data_config == without_pod.container.data_config


def test_get_proto_k8s_pod_task_without_data_config_leaves_it_unset():
    """A Python task has nothing for copilot to do: the field stays absent, not enabled-and-empty."""
    pod_template = PodTemplate(pod_spec=V1PodSpec(containers=[V1Container(name="primary")]))
    env = flyte.TaskEnvironment(name="no_data_config_env", image="python:3.10", pod_template=pod_template)

    @env.task
    async def t1(a: int) -> int:
        return a

    assert not get_proto_task(t1, _context()).k8s_pod.HasField("data_config")


def test_get_proto_k8s_pod_task():
    pod_template1 = PodTemplate(
        pod_spec=V1PodSpec(
            containers=[V1Container(name="primary", env=[V1EnvVar(name="hello", value="world")])],
            image_pull_secrets=[V1LocalObjectReference(name="regcred-test")],
        ),
        labels={"foo": "bar"},
        annotations={"baz": "qux"},
    )

    env = flyte.TaskEnvironment(
        name="test_env",
        image="python:3.10",
        resources=flyte.Resources(cpu="1", memory="2Gi"),
        env_vars={"ENV1": "val1", "ENV2": "val2"},
        pod_template=pod_template1,
    )

    @env.task(
        short_name="real_test_task",
    )
    async def t1(a: int, b: str) -> str:
        """Test function docstring"""
        return f"{a} {b}"

    # Get the task template from the decorated function
    task_template = t1

    # Create serialization context
    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    # Generate proto task
    proto_task = get_proto_task(task_template, context)

    # Verify the proto task properties
    assert isinstance(proto_task, tasks_pb2.TaskTemplate)

    # Check k8s_pod
    k8s_pod = _get_k8s_pod(_get_urun_container(context, t1), pod_template1)
    assert proto_task.k8s_pod == k8s_pod
    assert proto_task.k8s_pod.metadata.labels == {"foo": "bar"}
    assert proto_task.k8s_pod.metadata.annotations == {"baz": "qux"}

    pod_template2 = PodTemplate(
        pod_spec=V1PodSpec(
            containers=[V1Container(name="foo", env=[V1EnvVar(name="hello", value="world")])],
            image_pull_secrets=[V1LocalObjectReference(name="regcred-test")],
        )
    )

    env = flyte.TaskEnvironment(
        name="test_env",
        pod_template=pod_template2,
    )

    @env.task(
        short_name="real_test_task",
    )
    async def t2(a: int, b: str) -> str:
        """Test function docstring"""
        return f"{a} {b}"

    with pytest.raises(ValueError):
        get_proto_task(t2, context)


def test_get_k8s_pod_preserves_dra_claims_with_task_resources():
    """A DRA resource claim on the pod template's primary container must survive
    even when the task also declares cpu/memory via Resources(...)."""
    pod_template = PodTemplate(
        pod_spec=V1PodSpec(
            resource_claims=[V1PodResourceClaim(name="gpu", resource_claim_template_name="flyte-task-gpu-x2")],
            containers=[
                V1Container(
                    name="primary",
                    resources=V1ResourceRequirements(claims=[CoreV1ResourceClaim(name="gpu")]),
                )
            ],
        ),
    )

    env = flyte.TaskEnvironment(
        name="test_env",
        image="python:3.10",
        # Declaring cpu/memory is exactly what used to strip the .claims link.
        resources=flyte.Resources(cpu="24", memory="490Gi"),
        pod_template=pod_template,
    )

    @env.task(short_name="dra_task")
    async def t1(a: int) -> int:
        return a

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    from google.protobuf import json_format

    k8s_pod = _get_k8s_pod(_get_urun_container(context, t1), pod_template)
    pod_spec = json_format.MessageToDict(k8s_pod.pod_spec)
    primary = next(c for c in pod_spec["containers"] if c["name"] == "primary")
    resources = primary["resources"]

    # The DRA claim link is preserved...
    assert resources["claims"] == [{"name": "gpu"}]
    # ...alongside the task-declared cpu/memory.
    assert resources["requests"]["cpu"] == "24"
    assert resources["requests"]["memory"] == "490Gi"


def test_get_proto_task_labels_only_pod_template():
    """A pod template with labels and no pod spec serialises with the labels and a primary container."""
    env = flyte.TaskEnvironment(
        name="test_env",
        image="python:3.10",
        resources=flyte.Resources(cpu="1", memory="2Gi"),
        pod_template=PodTemplate(labels={"kueue.x-k8s.io/queue-name": "team-a"}),
    )

    @env.task(short_name="labels_only")
    async def t1(a: int) -> int:
        return a

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    proto_task = get_proto_task(t1, context)

    assert proto_task.k8s_pod.metadata.labels == {"kueue.x-k8s.io/queue-name": "team-a"}
    containers = proto_task.k8s_pod.pod_spec["containers"]
    assert [c["name"] for c in containers] == ["primary"]
    assert containers[0]["image"] == "python:3.10"
    assert containers[0]["resources"]["requests"]["cpu"] == "1"
    # The user's template is not mutated.
    assert env.pod_template.pod_spec is None


@pytest.fixture(scope="module")
def env_task_ctx():
    # Create a real task environment
    env = flyte.TaskEnvironment(
        name="test_env",
        image="python:3.10",
        resources=flyte.Resources(cpu="1", memory="2Gi"),
        env_vars={"ENV1": "val1", "ENV2": "val2"},
    )

    # Create a task using the environment
    @env.task(
        short_name="real_test_task",
        cache=flyte.Cache(behavior="auto"),
        retries=3,
        timeout=60,
    )
    async def t1(a: int, b: str) -> str:
        """Test function docstring"""
        return f"{a} {b}"

    # Get the task template from the decorated function
    task_template = t1

    # Create serialization context
    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )
    return env, task_template, context


def test_translate_task_to_wire(env_task_ctx):
    _env, task_template, context = env_task_ctx
    # Generate proto task
    proto_task = translate_task_to_wire(task_template, context)

    assert proto_task.task_template.id.project == "test-project"
    assert proto_task.task_template.id.domain == "test-domain"
    assert proto_task.task_template.id.name == "test_env.t1"
    assert proto_task.task_template.id.version == "test-version"
    assert proto_task.short_name == "real_test_task"
    assert proto_task.environment == environment_pb2.Environment(name="test_env")
    assert proto_task.default_inputs == []


def test_translate_task_to_wire_with_default_inputs(env_task_ctx):
    _env, task_template, context = env_task_ctx

    default_inputs = [
        common_pb2.NamedParameter(
            name="a",
            parameter=interface_pb2.Parameter(
                var=interface_pb2.Variable(
                    type=types_pb2.LiteralType(simple=types_pb2.INTEGER),
                ),
                default=literals_pb2.Literal(
                    scalar=literals_pb2.Scalar(
                        primitive=literals_pb2.Primitive(integer=10),
                    ),
                ),
            ),
        ),
        common_pb2.NamedParameter(
            name="b",
            parameter=interface_pb2.Parameter(
                var=interface_pb2.Variable(
                    type=types_pb2.LiteralType(simple=types_pb2.STRING),
                ),
                default=literals_pb2.Literal(
                    scalar=literals_pb2.Scalar(
                        primitive=literals_pb2.Primitive(string_value="default"),
                    ),
                ),
            ),
        ),
    ]
    # Generate proto task
    proto_task = translate_task_to_wire(task_template, context, default_inputs=default_inputs)

    assert proto_task.default_inputs == default_inputs


def test_translate_task_to_wire_with_env_service_account():
    env = flyte.TaskEnvironment(name="test_env", image="python:3.10", service_account="env-sa")

    @env.task
    async def t1() -> None:
        return None

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        root_dir=pathlib.Path.cwd(),
    )

    proto_task = translate_task_to_wire(t1, context)

    assert proto_task.task_template.security_context.run_as.k8s_service_account == "env-sa"


def test_translate_task_to_wire_with_task_service_account_override():
    env = flyte.TaskEnvironment(name="test_env", image="python:3.10", service_account="env-sa")

    @env.task(service_account="task-sa")
    async def t1() -> None:
        return None

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        root_dir=pathlib.Path.cwd(),
    )

    proto_task = translate_task_to_wire(t1, context)

    assert proto_task.task_template.security_context.run_as.k8s_service_account == "task-sa"


def test_lookup_image_in_cache_with_cache():
    """Test lookup_image_in_cache when image is found in cache"""
    from flyte._internal.imagebuild.image_builder import ImageCache

    # Create an image with no ref_name
    image = flyte.Image.from_base("python:3.10")

    # Create a cache with the environment
    image_cache = ImageCache(image_lookup={"test_env": "cached-image:v1"})

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=image_cache,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    result = lookup_image_in_cache(context, "test_env", image)
    assert result == "cached-image:v1"


def test_lookup_image_in_cache_no_ref_name_no_cache():
    """Test lookup_image_in_cache when ref_name is None and no cache exists"""
    # Create an image with no ref_name and no layers
    image = flyte.Image.from_base("python:3.10-slim")

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    # Should return image.uri since ref_name is None and no cache
    result = lookup_image_in_cache(context, "test_env", image)
    assert result == "python:3.10-slim"


def test_lookup_image_in_cache_no_ref_name_no_layers():
    """Test lookup_image_in_cache when ref_name is None and image has no layers"""
    from flyte._internal.imagebuild.image_builder import ImageCache

    # Create an image with no ref_name and no layers
    image = flyte.Image.from_base("python:3.10-slim")

    # Create empty cache
    image_cache = ImageCache(image_lookup={})

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=image_cache,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    # Should return image.uri since ref_name is None and no layers
    result = lookup_image_in_cache(context, "test_env", image)
    assert result == "python:3.10-slim"


def test_get_proto_task_sets_image_build_url():
    """image_build_run is set in TaskMetadata when a build run identifier exists in the cache."""
    from flyte._internal.imagebuild.image_builder import ImageCache, RunIdentifierData

    env = flyte.TaskEnvironment(name="test_env_build_url", image="python:3.10")

    @env.task()
    async def task_with_build_url(x: int) -> int:
        return x

    cache = ImageCache(
        image_lookup={"test_env_build_url": "registry/my-image:sha256abc"},
        build_run_ids={
            "test_env_build_url": RunIdentifierData(
                org="my-org", project="my-project", domain="development", name="abc123"
            )
        },
    )
    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        image_cache=cache,
        root_dir=pathlib.Path.cwd(),
    )

    proto_task = get_proto_task(task_with_build_url, context)

    assert proto_task.metadata.image_build_run.org == "my-org"
    assert proto_task.metadata.image_build_run.project == "my-project"
    assert proto_task.metadata.image_build_run.domain == "development"
    assert proto_task.metadata.image_build_run.name == "abc123"


def test_get_proto_task_no_image_build_url_without_cache():
    """image_build_run is not set in TaskMetadata when no image cache is present."""
    env = flyte.TaskEnvironment(name="test_env_no_build_url", image="python:3.10")

    @env.task()
    async def task_without_build_url(x: int) -> int:
        return x

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        image_cache=None,
        root_dir=pathlib.Path.cwd(),
    )

    proto_task = get_proto_task(task_without_build_url, context)

    assert not proto_task.metadata.HasField("image_build_run")


def test_get_proto_task_no_image_build_url_when_env_not_in_build_run_urls():
    """image_build_run is not set when the task's env is not in build_run_ids."""
    from flyte._internal.imagebuild.image_builder import ImageCache

    env = flyte.TaskEnvironment(name="test_env_missing_url", image="python:3.10")

    @env.task()
    async def task_env_not_in_urls(x: int) -> int:
        return x

    cache = ImageCache(
        image_lookup={"test_env_missing_url": "registry/my-image:sha256abc"},
        build_run_ids={},
    )
    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        image_cache=cache,
        root_dir=pathlib.Path.cwd(),
    )

    proto_task = get_proto_task(task_env_not_in_urls, context)

    assert not proto_task.metadata.HasField("image_build_run")


def test_reusable_task_disables_debuggable():
    """When a task has reusable set, debuggable should be forced to False."""
    env = flyte.TaskEnvironment(
        name="test_env_reusable",
        image="python:3.10",
        resources=flyte.Resources(cpu="1", memory="2Gi"),
        reusable=flyte.ReusePolicy(replicas=1, idle_ttl=300, concurrency=5),
    )

    @env.task()
    async def reusable_task(x: int) -> int:
        return x

    # AsyncFunctionTaskTemplate defaults debuggable=True
    assert reusable_task.debuggable is True

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    proto_task = get_proto_task(reusable_task, context)
    assert proto_task.metadata.debuggable is False


def test_non_reusable_task_preserves_debuggable():
    """When a task is not reusable, debuggable should remain as set on the task."""
    env = flyte.TaskEnvironment(
        name="test_env_non_reusable",
        image="python:3.10",
    )

    @env.task()
    async def debuggable_task(x: int) -> int:
        return x

    assert debuggable_task.debuggable is True

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    proto_task = get_proto_task(debuggable_task, context)
    assert proto_task.metadata.debuggable is True


def test_lookup_image_in_cache_with_ref_name_not_in_cache():
    """Test lookup_image_in_cache when image has ref_name but not found in cache"""
    from flyte._internal.imagebuild.image_builder import ImageCache

    # Create an image with a ref_name
    image = flyte.Image.from_ref_name("my-ref")

    # Create cache without the environment
    image_cache = ImageCache(image_lookup={})

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=image_cache,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    # Should raise RuntimeUserError because ref_name is not None
    # and environment is not found in cache
    with pytest.raises(flyte.errors.RuntimeUserError, match="Environment 'test_env' not found in image cache"):
        lookup_image_in_cache(context, "test_env", image)


def test_entrypoint_flag_on_task_template():
    """Verify entrypoint flag is set on the template and serde doesn't crash."""
    env = flyte.TaskEnvironment(name="test_env_entrypoint", image="python:3.10")

    @env.task(entrypoint=True)
    async def entrypoint_task(x: int) -> int:
        return x

    assert entrypoint_task.entrypoint is True

    context = SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    proto_task = get_proto_task(entrypoint_task, context)
    assert proto_task is not None
    assert proto_task.metadata.is_entrypoint is True


# ---------------- Retry / Backoff serde ----------------


def test_get_proto_retry_strategy_none():
    assert get_proto_retry_strategy(None) is None


def test_get_proto_retry_strategy_int_rejected():
    with pytest.raises(AssertionError):
        get_proto_retry_strategy(3)


def test_get_proto_retry_strategy_count_only():
    proto = get_proto_retry_strategy(RetryStrategy(count=5))
    assert proto.retries == 5
    # backoff field should be unset (default-constructed, empty).
    assert not proto.HasField("backoff")


def test_get_proto_retry_strategy_with_backoff():
    backoff = Backoff(
        base=timedelta(seconds=10),
        factor=2.0,
        cap=timedelta(minutes=5),
    )
    proto = get_proto_retry_strategy(RetryStrategy(count=5, backoff=backoff))
    assert proto.retries == 5
    assert proto.HasField("backoff")
    assert proto.backoff.base.seconds == 10
    assert proto.backoff.factor == 2.0
    assert proto.backoff.cap.seconds == 300


def test_get_proto_retry_strategy_backoff_constant_no_cap():
    backoff = Backoff(base=timedelta(seconds=2))  # factor defaults to 1.0, cap unset
    proto = get_proto_retry_strategy(RetryStrategy(count=2, backoff=backoff))
    assert proto.backoff.base.seconds == 2
    assert proto.backoff.factor == 1.0
    assert not proto.backoff.HasField("cap")


def test_get_proto_retry_strategy_on_system_error_unset():
    proto = get_proto_retry_strategy(RetryStrategy(count=5))
    assert not proto.HasField("on_system_error")


def test_get_proto_retry_strategy_on_system_error_zero_is_written():
    # 0 retries is a policy of its own, distinct from the field being unset.
    proto = get_proto_retry_strategy(RetryStrategy(count=5, on_system_error=0))
    assert proto.retries == 5
    assert proto.HasField("on_system_error")
    assert proto.on_system_error.retries == 0
    assert not proto.on_system_error.HasField("backoff")


def test_get_proto_retry_strategy_on_system_error_with_backoff():
    proto = get_proto_retry_strategy(
        RetryStrategy(
            count=3,
            backoff=Backoff(base=timedelta(seconds=10), factor=2.0, cap=timedelta(minutes=5)),
            on_system_error=RetryStrategy(
                count=4, backoff=Backoff(base=timedelta(seconds=1), factor=3.0, cap=timedelta(seconds=60))
            ),
        )
    )
    assert proto == literals_pb2.RetryStrategy(
        retries=3,
        backoff=literals_pb2.Backoff(base=Duration(seconds=10), factor=2.0, cap=Duration(seconds=300)),
        on_system_error=literals_pb2.RetryPolicy(
            retries=4, backoff=literals_pb2.Backoff(base=Duration(seconds=1), factor=3.0, cap=Duration(seconds=60))
        ),
    )


def test_get_proto_retry_strategy_on_system_error_survives_the_wire():
    proto = get_proto_retry_strategy(RetryStrategy(count=1, on_system_error=0))
    parsed = literals_pb2.RetryStrategy.FromString(proto.SerializeToString())
    assert parsed.HasField("on_system_error")
    assert parsed.on_system_error.retries == 0


def test_get_proto_retry_strategy_on_system_error_assigned_as_int():
    # RetryStrategy is mutable, so a field assigned after construction skips normalization.
    retries = RetryStrategy(count=1)
    retries.on_system_error = 4
    assert get_proto_retry_strategy(retries).on_system_error.retries == 4


def test_get_proto_task_writes_on_system_error():
    env = flyte.TaskEnvironment(name="on_system_error_env", image="python:3.10")

    @env.task(retries=flyte.RetryStrategy(count=3, on_system_error=2))
    async def t(): ...

    md = get_proto_task(t, _context()).metadata
    assert md.retries.retries == 3
    assert md.retries.on_system_error.retries == 2


# ---------------- Timeout serde ----------------


def test_get_proto_max_runtime_none():
    assert get_proto_max_runtime(None) is None


def test_get_proto_max_runtime_int():
    proto = get_proto_max_runtime(60)
    assert proto.seconds == 60


def test_get_proto_max_runtime_timedelta():
    proto = get_proto_max_runtime(timedelta(minutes=5))
    assert proto.seconds == 300


def test_get_proto_max_runtime_preserves_days():
    # Regression: the old impl read .seconds (which drops days) and lost the
    # day component for any timedelta >= 1 day.
    proto = get_proto_max_runtime(Timeout(max_runtime=timedelta(days=2)))
    assert proto.seconds == 2 * 24 * 3600


def test_get_proto_timeout_strategy_none_when_only_max_runtime():
    # Bare timedelta interpreted as max_runtime; no queued/deadline -> no strategy.
    assert get_proto_timeout_strategy(timedelta(seconds=30)) is None
    assert get_proto_timeout_strategy(Timeout(max_runtime=timedelta(seconds=30))) is None


def test_get_proto_timeout_strategy_queued_only():
    proto = get_proto_timeout_strategy(Timeout(max_queued_time=timedelta(minutes=15)))
    assert proto is not None
    assert proto.HasField("queued_timeout")
    assert proto.queued_timeout.seconds == 15 * 60
    assert not proto.HasField("deadline")


def test_get_proto_timeout_strategy_deadline_only():
    proto = get_proto_timeout_strategy(Timeout(deadline=timedelta(hours=2)))
    assert proto is not None
    assert not proto.HasField("queued_timeout")
    assert proto.HasField("deadline")
    assert proto.deadline.seconds == 2 * 3600


def test_get_proto_timeout_strategy_both():
    proto = get_proto_timeout_strategy(
        Timeout(
            max_runtime=timedelta(minutes=10),  # ignored by this helper
            max_queued_time=timedelta(minutes=15),
            deadline=timedelta(hours=2),
        )
    )
    assert proto.queued_timeout.seconds == 15 * 60
    assert proto.deadline.seconds == 2 * 3600


def test_get_proto_task_writes_full_timeout_and_retry():
    # End-to-end: a task with retries+backoff and all three timeout bounds
    # produces TaskMetadata.timeout, TaskMetadata.timeouts, and
    # TaskMetadata.retries with backoff populated.
    env = flyte.TaskEnvironment(
        name="rt_env",
        image="python:3.10",
        resources=flyte.Resources(cpu="1", memory="2Gi"),
    )

    @env.task(
        short_name="rt_task",
        retries=flyte.RetryStrategy(
            count=5,
            backoff=flyte.Backoff(
                base=timedelta(seconds=10),
                factor=2.0,
                cap=timedelta(minutes=5),
            ),
        ),
        timeout=flyte.Timeout(
            max_runtime=timedelta(minutes=30),
            max_queued_time=timedelta(minutes=15),
            deadline=timedelta(hours=2),
        ),
    )
    async def t(a: int) -> int:
        return a

    context = SerializationContext(
        project="p",
        domain="d",
        version="v",
        org="o",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )

    proto_task = get_proto_task(t, context)
    md = proto_task.metadata

    # max_runtime -> TaskMetadata.timeout
    assert md.timeout.seconds == 30 * 60

    # queued_timeout / deadline -> TaskMetadata.timeouts
    assert md.HasField("timeouts")
    assert md.timeouts.queued_timeout.seconds == 15 * 60
    assert md.timeouts.deadline.seconds == 2 * 3600

    # retries + backoff
    assert md.retries.retries == 5
    assert md.retries.backoff.base.seconds == 10
    assert md.retries.backoff.factor == 2.0
    assert md.retries.backoff.cap.seconds == 300


def test_get_proto_task_no_timeout_strategy_when_only_max_runtime():
    env = flyte.TaskEnvironment(name="rt_env_only_mr", image="python:3.10")

    @env.task(short_name="t", timeout=60)
    async def t() -> int:
        return 1

    context = SerializationContext(
        project="p",
        domain="d",
        version="v",
        org="o",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=None,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )
    proto_task = get_proto_task(t, context)
    assert proto_task.metadata.timeout.seconds == 60
    assert not proto_task.metadata.HasField("timeouts")


def _plain_serialization_context(image_cache=None) -> SerializationContext:
    return SerializationContext(
        project="test-project",
        domain="test-domain",
        version="test-version",
        org="test-org",
        input_path="/tmp/inputs",
        output_path="/tmp/outputs",
        image_cache=image_cache,
        code_bundle=None,
        root_dir=pathlib.Path.cwd(),
    )


def test_urun_container_resolves_an_image_uri_assigned_after_construction():
    """FLYTE-SDK-AZ: `image` is a plain field declared to take a URI, so `task.image = "<uri>"` after the
    decorator ran left a string that serialization rejected as "Image is not a valid image"."""
    env = flyte.TaskEnvironment(name="az_env", image="python:3.11")

    @env.task
    async def t1(a: int) -> int:
        return a

    uri = "registry.example.com/team/query-understanding@sha256:" + "a" * 64
    t1.image = uri

    container = _get_urun_container(_plain_serialization_context(), t1)

    assert container.image == uri


def test_urun_container_resolves_auto_assigned_after_construction():
    env = flyte.TaskEnvironment(name="az_auto_env", image="python:3.11")

    @env.task
    async def t1(a: int) -> int:
        return a

    t1.image = "auto"

    container = _get_urun_container(_plain_serialization_context(), t1)

    assert container.image == flyte.Image.from_debian_base().uri


def test_urun_container_prefers_an_assigned_image_uri_over_the_environment_image_in_the_cache():
    """A deploy always caches the environment's image; it must not silently replace the URI set on the task."""
    from flyte._internal.imagebuild.image_builder import ImageCache

    env = flyte.TaskEnvironment(name="az_cached_env", image="python:3.11")

    @env.task
    async def t1(a: int) -> int:
        return a

    @env.task
    async def t2(a: int) -> int:
        return a

    env_uri = "registry.example.com/team/env@sha256:" + "b" * 64
    task_uri = "registry.example.com/team/task@sha256:" + "a" * 64
    context = _plain_serialization_context(ImageCache(image_lookup={env.name: env_uri}))
    t1.image = task_uri

    assert _get_urun_container(context, t1).image == task_uri
    # A task left alone still gets the image built for its environment.
    assert _get_urun_container(context, t2).image == env_uri

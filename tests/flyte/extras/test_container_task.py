import inspect
import pathlib

import pytest
from kubernetes.client import V1Container, V1PodSpec

import flyte
from flyte._internal.runtime.convert import convert_upload_default_inputs
from flyte.extras import ContainerTask
from flyte.io import File


@pytest.mark.asyncio
async def test_inputs_are_required_and_not_serialized_as_none_defaults():
    task = ContainerTask(
        name="required-inputs",
        image="alpine:latest",
        command=["true"],
        inputs={"spec": str, "context": str, "target_image": str},
    )

    assert task.interface.inputs == {
        "spec": (str, inspect.Parameter.empty),
        "context": (str, inspect.Parameter.empty),
        "target_image": (str, inspect.Parameter.empty),
    }
    assert task.interface.required_inputs() == ["spec", "context", "target_image"]
    assert await convert_upload_default_inputs(task.interface) == []


def test_bad_incorrect_type_in_command():
    run_name = "test_run"
    job_name = "test_job"
    # {"test_hyperparams": {"param1": 1, "param2": 2}}
    hyperparams_str = "eyJ0ZXN0X2h5cGFyYW1zIjogeyJwYXJhbTEiOiAxLCAicGFyYW0yIjogMn19"
    i = 10  # Incorrect type, should be str

    with pytest.raises(ValueError):
        ContainerTask(
            name="run_training",
            image="ghcr.io/dansola/test-image:python37-entrypoint",
            command=[
                "--run-name",
                run_name,
                "--job-name",
                job_name,
                "--file-suffix",
                i,
                "--hyperparams-base64",
                hyperparams_str,
            ],
        )


def test_bad_incorrect_type_in_args():
    run_name = "test_run"
    job_name = "test_job"
    # {"test_hyperparams": {"param1": 1, "param2": 2}}
    hyperparams_str = "eyJ0ZXN0X2h5cGFyYW1zIjogeyJwYXJhbTEiOiAxLCAicGFyYW0yIjogMn19"
    i = 10  # Incorrect type, should be str
    f = 0.1  # Incorrect type, should be str

    with pytest.raises(ValueError):
        ContainerTask(
            name="run_training",
            image="ghcr.io/dansola/test-image:python37-entrypoint",
            command=["python", "train.py"],
            arguments=[
                "--run-name",
                run_name,
                "--job-name",
                job_name,
                "--file-suffix",
                i,
                "--dropout",
                f,
                "--hyperparams-base64",
                hyperparams_str,
            ],
        )


def _staged_dir(volume_bindings, bind):
    """Return the host directory bound to `bind` from a volume-bindings map."""
    return pathlib.Path(next(host for host, b in volume_bindings.items() if b["bind"] == bind))


def test_local_execute_materializes_list_of_files(tmp_path):
    flyte.init()
    src_a = tmp_path / "a.txt"
    src_b = tmp_path / "b.txt"
    src_a.write_text("alpha\n")
    src_b.write_text("beta\n")
    parts = [File.from_local_sync(str(src_a)), File.from_local_sync(str(src_b))]

    task = ContainerTask(
        name="test_list_mount",
        image="alpine:latest",
        command=["sh", "-c", "true"],
        inputs={"parts": list[File]},
        outputs={},
    )

    _, volume_bindings = task._prepare_execution_volumes(tmp_path / "outputs", parts=parts)

    # Under the default DIRECT layout, list[File] elements stage at bare indices
    # (0, 1, ...), mirroring how CoPilot stages them remotely.
    staged = _staged_dir(volume_bindings, "/var/inputs/parts")
    assert (staged / "0").read_text() == "alpha\n"
    assert (staged / "1").read_text() == "beta\n"


def test_local_execute_preserves_list_file_names_and_extensions(tmp_path):
    flyte.init()
    src = tmp_path / "reads_1.fastq.gz"
    src.write_text("@r\nACGT\n+\nFFFF\n")
    parts = [File.from_local_sync(str(src))]

    task = ContainerTask(
        name="test_ext",
        image="alpine:latest",
        command=["sh", "-c", "true"],
        inputs={"reads": list[File]},
        outputs={},
        file_input_layout="NAMED_DIR",
    )

    _, volume_bindings = task._prepare_execution_volumes(tmp_path / "outputs", reads=parts)

    staged = _staged_dir(volume_bindings, "/var/inputs/reads")
    # Under NAMED_DIR the original name+extension is preserved so a tool that
    # sniffs format by extension (salmon, etc.) accepts the staged file.
    assert (staged / "reads_1.fastq.gz").exists()


def test_local_execute_dedupes_list_file_name_collisions(tmp_path):
    flyte.init()
    a = tmp_path / "d1" / "reads.fastq.gz"
    b = tmp_path / "d2" / "reads.fastq.gz"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_text("a\n")
    b.write_text("b\n")
    parts = [File.from_local_sync(str(a)), File.from_local_sync(str(b))]

    task = ContainerTask(
        name="test_collision",
        image="alpine:latest",
        command=["sh", "-c", "true"],
        inputs={"reads": list[File]},
        outputs={},
        file_input_layout="NAMED_DIR",
    )

    _, volume_bindings = task._prepare_execution_volumes(tmp_path / "outputs", reads=parts)

    staged = _staged_dir(volume_bindings, "/var/inputs/reads")
    names = sorted(p.name for p in staged.iterdir())
    # Both kept (deduped by index prefix), and both end in the real extension.
    assert names == ["1_reads.fastq.gz", "reads.fastq.gz"]
    assert all(n.endswith(".fastq.gz") for n in names)


def test_local_execute_dedupes_when_prefixed_name_collides(tmp_path):
    # A disambiguated name can coincide with another input's real basename:
    # file.txt, 1_file.txt, file.txt. The second file.txt must not clobber the
    # real 1_file.txt; every input has to land under a distinct name.
    flyte.init()
    paths = []
    for i, base in enumerate(("file.txt", "1_file.txt", "file.txt")):
        p = tmp_path / f"d{i}" / base
        p.parent.mkdir()
        p.write_text(f"{i}\n")
        paths.append(p)
    parts = [File.from_local_sync(str(p)) for p in paths]

    task = ContainerTask(
        name="test_prefixed_collision",
        image="alpine:latest",
        command=["sh", "-c", "true"],
        inputs={"reads": list[File]},
        outputs={},
        file_input_layout="NAMED_DIR",
    )

    _, volume_bindings = task._prepare_execution_volumes(tmp_path / "outputs", reads=parts)

    staged = _staged_dir(volume_bindings, "/var/inputs/reads")
    names = sorted(p.name for p in staged.iterdir())
    # Nothing overwritten: all three inputs survive under distinct names.
    assert len(names) == 3
    assert names == ["1_file.txt", "2_file.txt", "file.txt"]


def test_shell_single_file_staged_into_dir_with_original_name(tmp_path):
    from flyte.extras import shell

    flyte.init()
    src = tmp_path / "genome.fasta"
    src.write_text(">x\nACGT\n")
    fasta = File.from_local_sync(str(src))

    task = shell.create(
        name="s",
        image="alpine:latest",
        inputs={"fasta": File},
        outputs={},
        script="cat {inputs.fasta}\n",
    ).as_task()

    commands, volume_bindings = task._prepare_execution_volumes(tmp_path / "outputs", fasta=fasta)

    # A single File is staged into a per-input directory under its original
    # name (so its extension survives), and the command globs that directory.
    staged = _staged_dir(volume_bindings, "/var/inputs/fasta")
    assert (staged / "genome.fasta").read_text() == ">x\nACGT\n"
    assert "/var/inputs/fasta/*" in commands[2]


def test_data_loading_config_direct_leaves_layout_unset():
    from flyteidl2.core import tasks_pb2

    task = ContainerTask(
        name="direct",
        image="alpine:latest",
        command=["true"],
        inputs={"a": File},
        outputs={},
    )
    cfg = task.data_loading_config(None)
    # DIRECT is the proto default (0); the field stays unset so existing tasks
    # serialize identically on older flyteidl2.
    assert cfg.file_input_layout == tasks_pb2.DataLoadingConfig.DIRECT


def test_data_loading_config_shell_emits_named_dir():
    from flyteidl2.core import tasks_pb2

    from flyte.extras import shell

    if not hasattr(tasks_pb2.DataLoadingConfig, "NAMED_DIR"):
        pytest.skip("installed flyteidl2 lacks DataLoadingConfig.file_input_layout")

    task = shell.create(
        name="s",
        image="alpine:latest",
        inputs={"fasta": File},
        outputs={},
        script="cat {inputs.fasta}\n",
    ).as_task()
    cfg = task.data_loading_config(None)
    assert cfg.file_input_layout == tasks_pb2.DataLoadingConfig.NAMED_DIR


def test_render_command_lowercases_bool_template_inputs():
    task = ContainerTask(
        name="test_bool_render",
        image="alpine:latest",
        command=["echo", "{{.inputs.verbose}}", "{{.inputs.quiet}}"],
        inputs={"verbose": bool, "quiet": bool},
        outputs={},
    )

    commands, _ = task._prepare_command_and_volumes(
        ["{{.inputs.verbose}}", "{{.inputs.quiet}}"], verbose=True, quiet=False
    )

    assert commands == ["true", "false"]


@pytest.mark.asyncio
async def test_get_output_trims_trailing_newline_from_scalar_outputs(tmp_path):
    # `echo value > /var/outputs/x` leaves a trailing newline; CoPilot trims it remotely.
    task = ContainerTask(
        name="test_scalar_outputs",
        image="alpine:latest",
        command=["true"],
        outputs={"ok": bool, "name": str, "count": int},
    )
    (tmp_path / "ok").write_text("false\n")
    (tmp_path / "name").write_text("hello\n")
    (tmp_path / "count").write_text("3\n")

    assert await task._get_output(tmp_path) == (False, "hello", 3)


def _discovery_version(task) -> str:
    from flyte._internal.runtime.task_serde import get_proto_task
    from flyte.models import SerializationContext

    flyte.TaskEnvironment.from_task(f"env_{id(task)}", task)
    return get_proto_task(task, SerializationContext(version="v1")).metadata.discovery_version


def _container(command=("echo", "hello"), arguments=None, image="alpine:3.19", cache="auto", **kwargs):
    return ContainerTask(
        name="cache_version_task",
        image=image,
        command=list(command),
        arguments=arguments,
        inputs={"x": str},
        cache=cache,
        **kwargs,
    )


def test_auto_cache_version_is_stable_for_identical_container_tasks():
    assert _discovery_version(_container()) == _discovery_version(_container())


def test_auto_cache_version_ignores_function_body_policy_empty_hash():
    # FunctionBodyPolicy has no function to hash and would yield sha256("") for every container task.
    import hashlib

    assert _discovery_version(_container()) != hashlib.sha256(b"").hexdigest()


@pytest.mark.parametrize(
    "changed",
    [
        {"command": ("echo", "goodbye")},
        {"arguments": ["--flag"]},
        {"image": "ubuntu:24.04"},
        {"input_data_dir": "/var/in"},
        {"output_data_dir": "/var/out"},
        {"metadata_format": "YAML"},
        {"file_input_layout": "NAMED_DIR"},
        {"data_loading": False},
    ],
)
def test_auto_cache_version_changes_with_what_the_container_runs(changed):
    assert _discovery_version(_container()) != _discovery_version(_container(**changed))


def test_override_cache_version_is_respected():
    task = _container(cache=flyte.Cache(behavior="override", version_override="pinned"))
    assert _discovery_version(task) == "pinned"


def test_disabled_cache_is_left_disabled():
    task = _container(cache="disable")
    assert not task.cache.is_enabled()


def test_custom_cache_policies_are_kept():
    class SaltPolicy:
        def get_version(self, salt, params):
            return "custom"

    task = _container(cache=flyte.Cache(behavior="auto", policies=[SaltPolicy()]))
    assert [type(p).__name__ for p in task.cache.policies] == ["ContainerBodyPolicy", "SaltPolicy"]


def test_auto_image_versions_by_the_resolved_base_image(monkeypatch):
    # The version must follow the base image that image="auto" resolves to, not the literal "auto".
    from flyte import Image

    first = _discovery_version(_container(image="auto"))
    assert first == _discovery_version(_container(image="auto"))
    monkeypatch.setattr(Image, "from_debian_base", classmethod(lambda cls, **kw: Image.from_base("debian:other")))
    assert _discovery_version(_container(image="auto")) != first


def test_cache_policy_does_not_reference_the_task():
    # A Cache copied onto another task must not stay bound to this one.
    task = _container()
    policy = task.cache.policies[0]
    assert all(value is not task for value in vars(policy).values())


def _overridable(**kwargs) -> ContainerTask:
    return ContainerTask(
        name="overridable",
        image="alpine:latest",
        command=["/bin/sh", "-c", "true"],
        arguments=["--flag"],
        inputs={"a": str},
        outputs={"b": str},
        input_data_dir="/in",
        output_data_dir="/out",
        metadata_format="YAML",
        **kwargs,
    )


def test_override_changes_only_what_it_names():
    task = _overridable(retries=1)
    resources = flyte.Resources(cpu="2", memory="4Gi")

    overridden = task.override(resources=resources)

    assert isinstance(overridden, ContainerTask)
    assert overridden is not task
    assert overridden.resources == resources
    assert task.resources is None
    assert overridden.retries == task.retries
    assert overridden.interface == task.interface
    assert overridden.image == task.image


def test_override_keeps_what_the_container_runs():
    overridden = _overridable().override(env_vars={"A": "1"})

    assert overridden.env_vars == {"A": "1"}
    assert overridden.container_args(None) == ["/bin/sh", "-c", "true", "--flag"]
    assert overridden._input_data_dir == pathlib.Path("/in")
    assert overridden._output_data_dir == pathlib.Path("/out")
    assert overridden._metadata_format == "YAML"


def test_override_takes_a_pod_template():
    pod_template = flyte.PodTemplate(pod_spec=V1PodSpec(containers=[V1Container(name="primary")]))

    assert _overridable().override(pod_template=pod_template).pod_template is pod_template


def test_override_normalizes_as_the_constructor_does():
    assert _overridable().override(retries=3).retries == flyte.RetryStrategy(count=3)


def test_override_keeps_the_parent_environment():
    task = _overridable()
    env = flyte.TaskEnvironment.from_task("override-env", task)

    overridden = task.override(short_name="renamed")

    assert overridden.short_name == "renamed"
    assert overridden.parent_env() is env
    assert overridden.parent_env_name == "override-env"


def test_override_keeps_the_cache_version():
    task = _overridable(cache="auto")

    overridden = task.override(env_vars={"A": "1"})

    assert _discovery_version(overridden) == _discovery_version(task)
    assert [type(p).__name__ for p in overridden.cache.policies] == ["ContainerBodyPolicy"]


def test_override_to_auto_cache_versions_by_what_the_container_runs():
    """The default "auto" policy hashes a Python function body, which a container task doesn't have."""
    overridden = _overridable().override(cache="auto")

    assert _discovery_version(overridden) == _discovery_version(_overridable(cache="auto"))


def test_override_rejects_a_field_that_does_not_exist():
    with pytest.raises(TypeError, match="not_a_field"):
        _overridable().override(not_a_field=1)


def test_data_loading_disabled_emits_no_data_config():
    task = ContainerTask(name="nodl", image="alpine:latest", command=["true"], outputs={"x": str}, data_loading=False)
    assert task.data_loading_config(None) is None


@pytest.mark.parametrize("data_loading", [True, False])
def test_data_loading_reaches_the_k8s_pod_of_a_pod_template_task(data_loading):
    from kubernetes.client import V1Container, V1PodSpec

    from flyte._internal.runtime.task_serde import translate_task_to_wire
    from flyte.models import SerializationContext

    task = ContainerTask(
        name="pod_template_task",
        image="alpine:latest",
        command=["true"],
        outputs={"x": str},
        data_loading=data_loading,
        pod_template=flyte.PodTemplate(
            primary_container_name="main", pod_spec=V1PodSpec(containers=[V1Container(name="main")])
        ),
    )
    flyte.TaskEnvironment.from_task(f"data_loading_{str(data_loading).lower()}", task)
    sctx = SerializationContext(version="v", project="p", domain="d", org="o", code_bundle=None)
    template = translate_task_to_wire(task, sctx).task_template
    assert not template.HasField("container")
    assert template.k8s_pod.HasField("data_config") is data_loading
    if data_loading:
        assert template.k8s_pod.data_config.enabled

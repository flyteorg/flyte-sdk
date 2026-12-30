from __future__ import annotations

import inspect
import pathlib
import sys
import types
import warnings
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, patch

import pytest

import flyte
from flyte._build import ImageBuild
from flyte._deploy import (
    DeploymentPlan,
    _build_image_bg,
    _build_images,
    _check_duplicate_env,
    _deploy_task,
    _get_documentation_entity,
    _recursive_discover,
    _update_interface_inputs_and_outputs_docstring,
    build_images,
    plan_deploy,
)
from flyte._docstring import Docstring
from flyte._image import CodeBundleLayer, resolve_code_bundle_layer
from flyte._internal.imagebuild.image_builder import ImageCache
from flyte._internal.runtime.types_serde import transform_native_to_typed_interface
from flyte.extras import ContainerTask
from flyte.models import NativeInterface, SerializationContext


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_local_sys_paths", [True, False])
async def test_deploy_task_syncs_local_sys_paths(sync_local_sys_paths, monkeypatch):
    root_dir = pathlib.Path(__file__).parents[2].resolve()
    monkeypatch.setattr(sys, "path", [str(root_dir / "src"), *sys.path])

    env = flyte.TaskEnvironment(name="test_env", image="python:3.10")

    @env.task()
    async def task() -> None:
        pass

    context = SerializationContext(version="v1", root_dir=root_dir)
    config = Mock(sync_local_sys_paths=sync_local_sys_paths)
    with patch("flyte._deploy.ensure_client"), patch("flyte._deploy.get_init_config", return_value=config):
        deployed = await _deploy_task(task, context, dryrun=True)

    runtime_env = {item.key: item.value for item in deployed.deployed_task.task_template.container.env}
    if sync_local_sys_paths:
        assert "./src" in runtime_env["_F_SYS_PATH"].split(":")
    else:
        assert "_F_SYS_PATH" not in runtime_env
    assert task.env_vars is None
    # The sys-path copy must not sever the task from its environment: TaskSpec.environment is read
    # through the parent_env weakref, and copy.copy used to drop it via the pickle hooks.
    assert deployed.deployed_task.environment.name == "test_env"


def test_get_description_entity_both_descriptions_truncated():
    # Create descriptions that exceed both limits
    env_desc = "a" * 300
    short_desc = "c" * 300
    long_desc = "d" * 3000
    env = flyte.TaskEnvironment(name="test_env", image="python:3.10", description=env_desc)

    @env.task()
    async def task_both_exceed(x: int) -> int:
        return x * 2

    # Create a mock docstring with both descriptions exceeding limits
    mock_parsed_docstring = Mock()
    mock_parsed_docstring.short_description = short_desc
    mock_parsed_docstring.long_description = long_desc

    docstring = Docstring()
    docstring._parsed_docstring = mock_parsed_docstring
    # Use replace since NativeInterface is frozen
    task_both_exceed.interface = replace(task_both_exceed.interface, docstring=docstring)

    result = _get_documentation_entity(task_both_exceed)

    # Verify truncation with ...(tr.) suffix
    assert env.description == "a" * 247 + "...(tr.)"
    assert len(env.description) == 255
    assert result.short_description == "c" * 247 + "...(tr.)"
    assert len(result.short_description) == 255
    assert result.long_description == "d" * 2040 + "...(tr.)"
    assert len(result.long_description) == 2048


def test_get_description_entity_none_values():
    env = flyte.TaskEnvironment(name="test_env", image="python:3.10")

    @env.task()
    async def task_no_docstring(x: int) -> int:
        return x * 2

    # Create a mock docstring with None descriptions
    mock_parsed_docstring = Mock()
    mock_parsed_docstring.short_description = None
    mock_parsed_docstring.long_description = None

    docstring = Docstring()
    docstring._parsed_docstring = mock_parsed_docstring
    # Use replace since NativeInterface is frozen
    task_no_docstring.interface = replace(task_no_docstring.interface, docstring=docstring)

    result = _get_documentation_entity(task_no_docstring)

    # Verify None values are handled correctly
    # Note: protobuf converts None to empty string for string fields
    assert env.description is None
    assert result.short_description == ""
    assert result.long_description == ""


def test_update_interface_with_docstring():
    docstring_text = """
    A test function.

    Args:
        x: The input value
        y: Another input

    Returns:
        The result
    """

    interface = NativeInterface(
        inputs={"x": (int, inspect.Parameter.empty), "y": (str, inspect.Parameter.empty)},
        outputs={"o0": int},
        docstring=Docstring(docstring=docstring_text),
    )

    typed_interface = transform_native_to_typed_interface(interface)

    # Before update, descriptions should be empty
    inputs_dict = {entry.key: entry.value for entry in typed_interface.inputs.variables}
    assert inputs_dict["x"].description == ""
    assert inputs_dict["y"].description == ""

    # Update descriptions
    result = _update_interface_inputs_and_outputs_docstring(typed_interface, interface)

    # After update, descriptions should be set
    result_inputs = {entry.key: entry.value for entry in result.inputs.variables}
    assert result_inputs["x"].description == "The input value"
    assert result_inputs["y"].description == "Another input"


def test_update_interface_no_docstring():
    interface = NativeInterface(
        inputs={"x": (int, inspect.Parameter.empty)},
        outputs={"o0": int},
        docstring=None,
    )

    typed_interface = transform_native_to_typed_interface(interface)
    result = _update_interface_inputs_and_outputs_docstring(typed_interface, interface)

    # Descriptions should remain empty
    result_inputs = {entry.key: entry.value for entry in result.inputs.variables}
    result_outputs = {entry.key: entry.value for entry in result.outputs.variables}
    assert result_inputs["x"].description == ""
    assert result_outputs["o0"].description == ""


def test_update_interface_empty_interface():
    interface = NativeInterface(
        inputs={},
        outputs={},
        docstring=None,
    )

    typed_interface = transform_native_to_typed_interface(interface)
    result = _update_interface_inputs_and_outputs_docstring(typed_interface, interface)

    # Should not raise any errors
    assert len(result.inputs.variables) == 0
    assert len(result.outputs.variables) == 0


def test_update_interface_partial_descriptions():
    docstring_text = """
    A test function.

    Args:
        x: The input value
    """

    interface = NativeInterface(
        inputs={"x": (int, inspect.Parameter.empty), "y": (str, inspect.Parameter.empty)},
        outputs={"o0": int},
        docstring=Docstring(docstring=docstring_text),
    )

    typed_interface = transform_native_to_typed_interface(interface)
    result = _update_interface_inputs_and_outputs_docstring(typed_interface, interface)

    # Only x should have description
    result_inputs = {entry.key: entry.value for entry in result.inputs.variables}
    assert result_inputs["x"].description == "The input value"
    assert result_inputs["y"].description == ""


def test_update_interface_mismatched_names():
    docstring_text = """
    A test function.

    Args:
        name: The user's name
        age: The user's age
    """

    # Interface has different parameter names
    interface = NativeInterface(
        inputs={"x": (int, inspect.Parameter.empty), "y": (str, inspect.Parameter.empty)},
        outputs={"o0": int},
        docstring=Docstring(docstring=docstring_text),
    )

    typed_interface = transform_native_to_typed_interface(interface)
    result = _update_interface_inputs_and_outputs_docstring(typed_interface, interface)

    # Descriptions should not be set (names don't match)
    result_inputs = {entry.key: entry.value for entry in result.inputs.variables}
    assert result_inputs["x"].description == ""
    assert result_inputs["y"].description == ""


# ---------------------------------------------------------------------------
# _check_duplicate_env / plan_deploy — duplicate detection tests
# ---------------------------------------------------------------------------


def _make_module(name: str, file: str, env: flyte.TaskEnvironment) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__file__ = file
    mod.env = env
    return mod


@pytest.fixture()
def dual_import_envs():
    """Two distinct env objects with the same name, each registered to a module
    that points at the same physical file (the classic src/ dual-import scenario)."""
    env1 = flyte.TaskEnvironment(name="my_env", image="python:3.10")
    env2 = flyte.TaskEnvironment(name="my_env", image="python:3.10")
    mod1 = _make_module("my_module.envs", "/project/src/my_module/envs.py", env1)
    mod2 = _make_module("src.my_module.envs", "/project/src/my_module/envs.py", env2)
    modules = {"my_module.envs": mod1, "src.my_module.envs": mod2}
    return env1, env2, modules


def test_check_duplicate_env_dual_import(dual_import_envs):
    """Same physical file imported under two module names → dual-import hint."""
    env1, env2, modules = dual_import_envs
    with (
        patch.dict(sys.modules, modules),
        patch("flyte._deploy.os.path.samefile", return_value=True),
        pytest.raises(ValueError, match="imported twice under different module names"),
    ):
        _check_duplicate_env(env1, env2)


def test_check_duplicate_env_true_duplicate():
    """Two envs with the same name from genuinely different files → plain duplicate error."""
    env1 = flyte.TaskEnvironment(name="my_env", image="python:3.10")
    env2 = flyte.TaskEnvironment(name="my_env", image="python:3.10")
    mod1 = _make_module("module_a.envs", "/project/module_a/envs.py", env1)
    mod2 = _make_module("module_b.envs", "/project/module_b/envs.py", env2)
    with (
        patch.dict(sys.modules, {"module_a.envs": mod1, "module_b.envs": mod2}),
        patch("flyte._deploy.os.path.samefile", return_value=False),
        pytest.raises(ValueError, match="Duplicate environment name 'my_env'"),
    ):
        _check_duplicate_env(env1, env2)


def test_plan_deploy_dual_import_raises(dual_import_envs):
    """plan_deploy surfaces the dual-import error when the same env name appears twice."""
    env1, env2, modules = dual_import_envs
    with (
        patch.dict(sys.modules, modules),
        patch("flyte._deploy.os.path.samefile", return_value=True),
        pytest.raises(ValueError, match="imported twice under different module names"),
    ):
        plan_deploy(env1, env2)


def test_plan_deploy_explicit_dep_no_false_positive():
    """flyte.deploy(env_a, env_b) where env_a.depends_on=[env_b] must not raise."""
    env_b = flyte.TaskEnvironment(name="b", image="python:3.10")
    env_a = flyte.TaskEnvironment(name="a", image="python:3.10", depends_on=[env_b])
    plans = plan_deploy(env_a, env_b)  # must not raise
    assert len(plans) == 1  # env_b already covered, no second plan


def test_plan_deploy_mutually_dependent_envs():
    """Environments that call each other's tasks depend on each other; planning must not recurse forever."""
    env_a = flyte.TaskEnvironment(name="cycle_a", image="python:3.10")
    env_b = flyte.TaskEnvironment(name="cycle_b", image="python:3.10", depends_on=[env_a])
    env_a.add_dependency(env_b)
    plans = plan_deploy(env_a)
    assert len(plans) == 1
    assert set(plans[0].envs) == {"cycle_a", "cycle_b"}


def test_recursive_discover_dual_import_raises(dual_import_envs):
    """_recursive_discover surfaces the dual-import error via the identity guard."""
    env1, env2, modules = dual_import_envs
    with (
        patch.dict(sys.modules, modules),
        patch("flyte._deploy.os.path.samefile", return_value=True),
        pytest.raises(ValueError, match="imported twice under different module names"),
    ):
        _recursive_discover({"my_env": env1}, env2)


def test_check_duplicate_env_dual_import_shows_distinct_sys_modules_keys():
    """When both module objects share the same ``__name__`` (e.g. both were created via
    ``importlib.util.spec_from_file_location`` with the file stem), the error message must still
    show the *sys.modules keys*, which are the distinguishing import paths the user can act on.

    Reproduces FLYTE-SDK-2S: the error message showed
    ``imported twice under different module names ('multi_status' and 'multi_status')`` —
    identical names — because the code was reading ``module.__name__`` instead of the
    sys.modules dict key.
    """
    env1 = flyte.TaskEnvironment(name="multi_status_demo", image="python:3.10")
    env2 = flyte.TaskEnvironment(name="multi_status_demo", image="python:3.10")

    # Both module objects intentionally have ``__name__ == "multi_status"`` (the file stem).
    # Their sys.modules keys are different — that's what the error should show.
    mod1 = _make_module("multi_status", "/project/examples/basics/multi_status.py", env1)
    mod2 = _make_module("multi_status", "/project/examples/basics/multi_status.py", env2)

    modules = {
        "multi_status": mod1,
        "examples.basics.multi_status": mod2,
    }

    with (
        patch.dict(sys.modules, modules),
        patch("flyte._deploy.os.path.samefile", return_value=True),
        pytest.raises(ValueError) as excinfo,
    ):
        _check_duplicate_env(env1, env2)

    msg = str(excinfo.value)
    assert "'multi_status'" in msg
    assert "'examples.basics.multi_status'" in msg
    # Guardrail against the regression: the two displayed import names must differ.
    assert "('multi_status' and 'multi_status')" not in msg


# ---------------------------------------------------------------------------
# _build_image_bg and _build_images tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_build_image_bg_returns_build_run_for_remote_build():
    """build_run is passed through as-is; the live remote_run handle is never inspected."""
    from flyte._internal.imagebuild.image_builder import RunIdentifierData

    image = flyte.Image.from_base("python:3.10")
    build_run = RunIdentifierData(org="my-org", project="my-project", domain="development", name="abc123")
    mock_result = ImageBuild(uri="registry/my-image:sha256abc", remote_run=Mock(), build_run=build_run)

    with patch("flyte._build.build") as mock_build:
        mock_build.aio = AsyncMock(return_value=mock_result)
        env_name, uri, run_id_data = await _build_image_bg("my-env", image)

    assert env_name == "my-env"
    assert uri == "registry/my-image:sha256abc"
    assert run_id_data == build_run


@pytest.mark.asyncio
async def test_build_image_bg_no_url_for_local_build():
    """Build URL is None when using the local builder (remote_run is None)."""
    image = flyte.Image.from_base("python:3.10")
    mock_result = ImageBuild(uri="registry/my-image:sha256abc", remote_run=None)

    with patch("flyte._build.build") as mock_build:
        mock_build.aio = AsyncMock(return_value=mock_result)
        _env_name, _uri, build_url = await _build_image_bg("my-env", image)

    assert build_url is None


@pytest.mark.asyncio
async def test_build_images_stores_build_run_urls_in_cache():
    """build_run_ids in ImageCache is populated when remote builder provides a run identifier."""
    from flyte._internal.imagebuild.image_builder import RunIdentifierData

    flyte.init()
    image = flyte.Image.from_base("python:3.10")
    env = flyte.TaskEnvironment(name="my-env", image=image)
    plan = DeploymentPlan(envs={"my-env": env})

    build_run = RunIdentifierData(org="my-org", project="my-project", domain="development", name="abc123")
    mock_result = ImageBuild(uri="registry/my-image:sha256abc", remote_run=Mock(), build_run=build_run)

    with patch("flyte._build.build") as mock_build:
        mock_build.aio = AsyncMock(return_value=mock_result)
        cache: ImageCache = await _build_images(plan)

    assert cache.image_lookup["my-env"] == "registry/my-image:sha256abc"
    assert cache.build_run_ids["my-env"] == RunIdentifierData(
        org="my-org", project="my-project", domain="development", name="abc123"
    )


@pytest.mark.asyncio
async def test_build_images_no_build_run_urls_for_local_build():
    """build_run_ids in ImageCache is empty when local builder is used."""
    flyte.init()
    image = flyte.Image.from_base("python:3.10")
    env = flyte.TaskEnvironment(name="my-env", image=image)
    plan = DeploymentPlan(envs={"my-env": env})

    mock_result = ImageBuild(uri="registry/my-image:sha256abc", remote_run=None)

    with patch("flyte._build.build") as mock_build:
        mock_build.aio = AsyncMock(return_value=mock_result)
        cache: ImageCache = await _build_images(plan)

    assert cache.image_lookup["my-env"] == "registry/my-image:sha256abc"
    assert cache.build_run_ids == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("override", "expected"), [(None, {"gpu": "shared-gpu", "cpu": None}), ("q", {"gpu": "q", "cpu": "q"})]
)
async def test_build_images_builds_each_env_for_its_queue(override, expected):
    """A deployed environment's image is built for the queue its tasks run on (its own, unless the
    deploy overrides every queue), so a pool with its own registry finds and builds it there."""
    flyte.init()
    gpu_image = flyte.Image.from_debian_base().with_pip_packages("a")
    cpu_image = flyte.Image.from_debian_base().with_pip_packages("b")
    plan = DeploymentPlan(
        envs={
            "gpu": flyte.TaskEnvironment(name="gpu", image=gpu_image, queue="shared-gpu"),
            "cpu": flyte.TaskEnvironment(name="cpu", image=cpu_image),
        }
    )
    with patch("flyte._build.build") as mock_build:
        mock_build.aio = AsyncMock(return_value=ImageBuild(uri="registry/my-image:sha256abc", remote_run=None))
        await _build_images(plan, queue=override)

    by_image = {c.args[0]: c.kwargs["queue"] for c in mock_build.aio.call_args_list}
    assert by_image[gpu_image] == expected["gpu"]
    assert by_image[cpu_image] == expected["cpu"]


def test_image_queue_of_an_env_whose_tasks_run_elsewhere():
    """An environment with a task on another queue keeps the default: its one image cannot be in both
    pools' registries."""
    from flyte._deploy import _image_queue

    env = flyte.TaskEnvironment(name="mixed", queue="a")

    @env.task
    async def on_a() -> None: ...

    assert _image_queue(env, None) == "a"

    @env.task(queue="b")
    async def on_b() -> None: ...

    assert _image_queue(env, None) is None
    assert _image_queue(env, "override") == "override"


@pytest.mark.asyncio
async def test_build_image_bg_uses_build_run_on_cache_hit():
    """On a cache hit (no remote_run), the build run learned by the existence check is used."""
    from flyte._internal.imagebuild.image_builder import RunIdentifierData

    image = flyte.Image.from_base("python:3.10")
    cached_run = RunIdentifierData(org="my-org", project="my-project", domain="development", name="cached123")
    mock_result = ImageBuild(uri="registry/my-image:sha256abc", remote_run=None, build_run=cached_run)

    with patch("flyte._build.build") as mock_build:
        mock_build.aio = AsyncMock(return_value=mock_result)
        _env_name, _uri, run_id_data = await _build_image_bg("my-env", image)

    assert run_id_data == cached_run


@pytest.mark.asyncio
async def test_build_images_seed_cache_propagates_build_run_ids():
    """Seeded environments keep the seed's build-run link instead of dropping it."""
    from flyte._internal.imagebuild.image_builder import RunIdentifierData

    flyte.init()
    image = flyte.Image.from_base("python:3.10")
    env = flyte.TaskEnvironment(name="my-env", image=image)
    plan = DeploymentPlan(envs={"my-env": env})

    seed_run = RunIdentifierData(org="my-org", project="my-project", domain="development", name="seed123")
    seed = ImageCache(
        image_lookup={"my-env": "registry/my-image:sha256abc"},
        build_run_ids={"my-env": seed_run},
    )

    with patch("flyte._build.build") as mock_build:
        mock_build.aio = AsyncMock()
        cache: ImageCache = await _build_images(plan, seed_cache=seed)

    mock_build.aio.assert_not_called()
    assert cache.image_lookup["my-env"] == "registry/my-image:sha256abc"
    assert cache.build_run_ids["my-env"] == seed_run
    # A fresh cache is returned; the seed's serialized_form must not leak into it,
    # or to_transport would replay the seed instead of the merged content.
    assert cache.serialized_form is None


# ---------------------------------------------------------------------------
# resolve_code_bundle_layer across depends_on environments
# ---------------------------------------------------------------------------


def test_resolve_covers_depends_on_envs():
    """plan_deploy + resolve_code_bundle_layer must strip CodeBundleLayer from
    depends_on environments, not just the parent env.

    Regression test: _run_remote and _run_hybrid previously only resolved
    parent_env.image, leaving depends_on images with root_dir=None, which
    caused 'root_dir not set for CodeBundleLayer' when computing image hashes.
    """
    from pathlib import Path

    dep_image = flyte.Image.from_base("python:3.10").clone(registry="r", name="dep", extendable=True).with_code_bundle()
    parent_image = (
        flyte.Image.from_base("python:3.10").clone(registry="r", name="parent", extendable=True).with_code_bundle()
    )

    env_dep = flyte.TaskEnvironment(name="dep", image=dep_image)
    env_parent = flyte.TaskEnvironment(name="parent", image=parent_image, depends_on=[env_dep])

    # Simulate exactly what the fixed _run_remote / _run_hybrid does.
    for _env in plan_deploy(env_parent)[0].envs.values():
        from flyte._image import Image

        if isinstance(_env.image, Image):
            _env.image = resolve_code_bundle_layer(_env.image, "loaded_modules", Path("/tmp"))

    # Both images must have their CodeBundleLayer stripped.
    assert not any(isinstance(layer, CodeBundleLayer) for layer in env_parent.image._layers), (
        "parent env still has CodeBundleLayer after resolution"
    )
    assert not any(isinstance(layer, CodeBundleLayer) for layer in env_dep.image._layers), (
        "depends_on env still has CodeBundleLayer after resolution — regression"
    )


# ---------------------------------------------------------------------------
# build_images resolves CodeBundleLayer (regression for flyte build CLI)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_build_images_resolves_code_bundle_layer_default_copy_style():
    """`flyte build` would previously raise 'root_dir not set for CodeBundleLayer'
    on any image that used `.with_code_bundle()`, because build_images did not
    run resolve_code_bundle_layer the way apply() does. With the default
    copy_style='loaded_modules', the bundle layer must be stripped before build.
    """
    flyte.init()

    image = flyte.Image.from_base("python:3.10").clone(registry="r", name="img", extendable=True).with_code_bundle()
    env = flyte.TaskEnvironment(name="e", image=image)

    with patch("flyte._build.build") as mock_build:
        mock_build.aio = AsyncMock(return_value=ImageBuild(uri="registry/img:abc", remote_run=None))
        await build_images.aio(env)

    assert not any(isinstance(layer, CodeBundleLayer) for layer in env.image._layers), (
        "CodeBundleLayer not stripped at copy_style='loaded_modules'"
    )


@pytest.mark.asyncio
async def test_build_images_resolves_code_bundle_layer_copy_style_none():
    """At copy_style='none', CodeBundleLayer is resolved in place (not stripped)
    so the source gets baked into the image via a COPY instruction.
    """
    flyte.init()

    image = flyte.Image.from_base("python:3.10").clone(registry="r", name="img", extendable=True).with_code_bundle()
    env = flyte.TaskEnvironment(name="e", image=image)

    with patch("flyte._build.build") as mock_build:
        mock_build.aio = AsyncMock(return_value=ImageBuild(uri="registry/img:abc", remote_run=None))
        await build_images.aio(env, copy_style="none")

    # Layer should still be present (resolved, with root_dir populated), not stripped.
    bundle_layers = [layer for layer in env.image._layers if isinstance(layer, CodeBundleLayer)]
    assert len(bundle_layers) == 1, "CodeBundleLayer should remain (resolved) at copy_style='none'"
    assert bundle_layers[0].root_dir is not None, "resolved CodeBundleLayer must have root_dir set"


@pytest.mark.asyncio
async def test_apply_unpicklable_env_raises_click_exception():
    """If the user's envs cannot be serialized, apply() should surface a friendly ClickException."""
    import pathlib

    import click

    from flyte._deploy import apply

    class _Unserializable:
        def __reduce__(self):
            raise TypeError("Cannot serialize objects that map to tty handles")

    plan = DeploymentPlan(envs={"e": _Unserializable()}, version=None)  # type: ignore[dict-item]

    fake_bundle = Mock()
    fake_bundle.computed_version = "test-bundle-version"

    fake_cfg = Mock()
    fake_cfg.root_dir = pathlib.Path("/tmp")
    fake_cfg.images = {}
    fake_cfg.project = "p"
    fake_cfg.domain = "d"
    fake_cfg.org = "o"

    with (
        patch("flyte._initialize.is_initialized", return_value=True),
        patch("flyte._deploy.get_init_config", return_value=fake_cfg),
        patch("flyte._deploy._build_images", new=AsyncMock(return_value={})),
        patch("flyte._code_bundle._includes.collect_env_include_files", return_value=[]),
        patch("flyte._code_bundle.build_code_bundle", new=AsyncMock(return_value=fake_bundle)),
    ):
        with pytest.raises(click.ClickException) as excinfo:
            await apply(plan, copy_style="loaded_modules", dryrun=True)
    assert "unpicklable" in excinfo.value.message
    assert "version=" in excinfo.value.message


@pytest.mark.asyncio
async def test_apply_version_derivation_under_redirected_std_streams():
    """Regression test for https://github.com/flyteorg/flyte/issues/7660.

    The CLI runs apply() inside a rich status spinner, which rebinds sys.stdout/sys.stderr
    to FileProxy objects. cloudpickle only pickles streams by reference via an identity
    check against the *current* sys.stdout/sys.stderr, so an env graph holding the real
    stderr (like loguru's default sink does) raised PicklingError. Version derivation must
    restore the original streams around cloudpickle.dumps.
    """
    import io
    import pathlib

    from flyte._deploy import apply

    class _StderrSink:
        """Mimics loguru's default handler: captures the real stderr at import time."""

        def __init__(self):
            self._stream = sys.__stderr__

    plan = DeploymentPlan(envs={"e": _StderrSink()}, version=None)  # type: ignore[dict-item]

    fake_bundle = Mock()
    fake_bundle.computed_version = "test-bundle-version"

    fake_cfg = Mock()
    fake_cfg.root_dir = pathlib.Path("/tmp")
    fake_cfg.images = {}
    fake_cfg.project = "p"
    fake_cfg.domain = "d"
    fake_cfg.org = "o"

    deployed_env = Mock()
    deployed_env.get_name.return_value = "e"

    with (
        patch("flyte._initialize.is_initialized", return_value=True),
        patch("flyte._deploy.get_init_config", return_value=fake_cfg),
        patch("flyte._deploy._build_images", new=AsyncMock(return_value={})),
        patch("flyte._code_bundle._includes.collect_env_include_files", return_value=[]),
        patch("flyte._code_bundle.build_code_bundle", new=AsyncMock(return_value=fake_bundle)),
        patch("flyte._deployer.get_deployer", return_value=AsyncMock(return_value=deployed_env)),
        # Simulate rich's Live display swapping the std streams for proxies.
        patch.object(sys, "stdout", io.StringIO()),
        patch.object(sys, "stderr", io.StringIO()),
    ):
        deployment = await apply(plan, copy_style="loaded_modules", dryrun=True)

    assert "e" in deployment.envs


@pytest.mark.asyncio
async def test_deploy_task_counts_deployed_triggers(monkeypatch):
    """Triggers ship inside DeployTaskRequest, so deploy_task is the only place they can be counted."""
    from flyteidl2.task import task_definition_pb2

    root_dir = pathlib.Path(__file__).parents[2].resolve()
    monkeypatch.setattr(sys, "path", [str(root_dir / "src"), *sys.path])

    env = flyte.TaskEnvironment(name="test_env", image="python:3.10")

    @env.task()
    async def task() -> None:
        pass

    task = replace(task, triggers=(Mock(task_version=None), Mock(task_version=None)))
    context = SerializationContext(version="v1", root_dir=root_dir)
    config = Mock(sync_local_sys_paths=False)

    with (
        patch("flyte._deploy.ensure_client"),
        patch("flyte._deploy.get_init_config", return_value=config),
        patch("flyte._deploy.get_client", return_value=Mock(task_service=Mock(deploy_task=AsyncMock()))),
        patch("flyte._internal.runtime.convert.convert_upload_default_inputs", AsyncMock(return_value=[])),
        patch(
            "flyte._internal.runtime.trigger_serde.to_task_trigger",
            AsyncMock(return_value=task_definition_pb2.TaskTrigger(name="t")),
        ),
        patch("flyte._deploy.count") as count_mock,
    ):
        await _deploy_task(task, context, dryrun=False)

    count_mock.assert_called_once_with("flyte.operation", 2, tags={"operation": "deploy_trigger", "status": "success"})


@pytest.mark.asyncio
async def test_deploy_task_without_triggers_emits_no_trigger_count(monkeypatch):
    root_dir = pathlib.Path(__file__).parents[2].resolve()
    monkeypatch.setattr(sys, "path", [str(root_dir / "src"), *sys.path])

    env = flyte.TaskEnvironment(name="test_env", image="python:3.10")

    @env.task()
    async def task() -> None:
        pass

    context = SerializationContext(version="v1", root_dir=root_dir)
    config = Mock(sync_local_sys_paths=False)

    with (
        patch("flyte._deploy.ensure_client"),
        patch("flyte._deploy.get_init_config", return_value=config),
        patch("flyte._deploy.get_client", return_value=Mock(task_service=Mock(deploy_task=AsyncMock()))),
        patch("flyte._internal.runtime.convert.convert_upload_default_inputs", AsyncMock(return_value=[])),
        patch("flyte._deploy.count") as count_mock,
    ):
        await _deploy_task(task, context, dryrun=False)

    count_mock.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [[], ["-c"], ["-c", "print('Hello World')"]])
async def test_deploy_raw_container_task_with_short_arguments(monkeypatch, arguments):
    root_dir = pathlib.Path(__file__).parents[2].resolve()
    monkeypatch.setattr(sys, "path", [str(root_dir / "src"), *sys.path])
    task = ContainerTask(name="raw-container-task", image="python:3.12", command=[], arguments=arguments)
    flyte.TaskEnvironment.from_task("raw-container-task-env", task)
    context = SerializationContext(version="v1", root_dir=root_dir)

    with (
        patch("flyte._deploy.ensure_client"),
        patch("flyte._deploy.get_init_config", return_value=Mock(sync_local_sys_paths=False)),
        patch("flyte._deploy.get_client", return_value=Mock(task_service=Mock(deploy_task=AsyncMock()))),
        patch("flyte._internal.runtime.convert.convert_upload_default_inputs", AsyncMock(return_value=[])),
        patch("flyte._deploy.status.step") as step,
    ):
        deployed = await _deploy_task(task, context)

    assert list(deployed.deployed_task.task_template.container.args) == arguments
    assert step.call_args.args[0] == "Deploying task raw-container-task, with image python:3.12 version v1"


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, False),
        ({"dry_run": False}, False),
        ({"dry_run": True}, True),
    ],
)
def test_deploy_dry_run_is_forwarded(kwargs, expected):
    """`flyte.deploy` takes `dry_run`, matching `flyte.with_runcontext`, `flyte.with_servecontext` and `flyte.build`."""
    env = flyte.TaskEnvironment(name="dry_run_env")
    apply_mock = AsyncMock(return_value=Mock())

    with (
        patch("flyte._deploy.plan_deploy", return_value=[Mock()]),
        patch("flyte._deploy.get_init_config", return_value=Mock(images={})),
        patch("flyte._deploy._build_images_for_plans", new=AsyncMock(return_value=ImageCache(image_lookup={}))),
        patch("flyte._deploy.apply", new=apply_mock),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error", FutureWarning)
        flyte.deploy(env, **kwargs)

    assert apply_mock.call_args.kwargs["dryrun"] is expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"dryrun": True}, True),
        ({"dryrun": False}, False),
        ({"dry_run": True, "dryrun": False}, True),
        ({"dry_run": False, "dryrun": True}, True),
    ],
)
def test_deploy_dryrun_alias_is_deprecated(kwargs, expected):
    """The old `dryrun` spelling still works but warns; if both are given, either one requests a dry run."""
    env = flyte.TaskEnvironment(name="dryrun_alias_env")
    apply_mock = AsyncMock(return_value=Mock())

    with (
        patch("flyte._deploy.plan_deploy", return_value=[Mock()]),
        patch("flyte._deploy.get_init_config", return_value=Mock(images={})),
        patch("flyte._deploy._build_images_for_plans", new=AsyncMock(return_value=ImageCache(image_lookup={}))),
        patch("flyte._deploy.apply", new=apply_mock),
        pytest.warns(FutureWarning, match=r"use flyte\.deploy\(dry_run=\.\.\.\)"),
    ):
        flyte.deploy(env, **kwargs)

    assert apply_mock.call_args.kwargs["dryrun"] is expected


# --- One code bundle per effective queue (RUN-70) ---------------------------------------------
#
# A bundle is uploaded into the bucket of its queue's cluster pool, and a task pod can only read
# the bucket of the pool it runs in, so `apply` uploads the bundle once per distinct effective
# queue and serializes each entity against the bundle for its own queue.


def _queue_plan() -> DeploymentPlan:
    gpu_a = flyte.TaskEnvironment(name="gpu_a", image="python:3.10", queue="gpu")
    gpu_b = flyte.TaskEnvironment(name="gpu_b", image="python:3.10", queue="gpu")
    default = flyte.TaskEnvironment(name="default", image="python:3.10")

    @default.task()
    async def light() -> None:
        pass

    # A task may override its environment's queue; it needs the bundle for *its* queue.
    @default.task(queue="cpu-big")
    async def heavy() -> None:
        pass

    return DeploymentPlan(envs={"gpu_a": gpu_a, "gpu_b": gpu_b, "default": default}, version="v1")


async def _apply_with_fakes(plan: DeploymentPlan, **apply_kwargs):
    """Run `apply` with the bundle upload and the per-env deployer faked out.

    Returns `(bundles by queue, DeploymentContext by env name)`.
    """
    from flyte._deploy import apply

    bundles: dict = {}
    contexts: list = []

    async def _build(**kwargs):
        from flyte._upload_queue import current_upload_queue

        # apply() routes each bundle upload by wrapping it in upload_queue(q).
        bundle = Mock()
        bundle.computed_version = "cv"
        bundles[current_upload_queue()] = bundle
        return bundle

    async def _deployer(context):
        contexts.append(context)
        return Mock(get_name=lambda: context.environment.name)

    fake_cfg = Mock(root_dir=pathlib.Path("/tmp"), images={}, project="p", domain="d", org="o")
    with (
        patch("flyte._initialize.is_initialized", return_value=True),
        patch("flyte._deploy.get_init_config", return_value=fake_cfg),
        patch("flyte._deploy._build_images", new=AsyncMock(return_value={})),
        patch("flyte._code_bundle._includes.collect_env_include_files", return_value=()),
        patch("flyte._code_bundle.build_code_bundle", new=AsyncMock(side_effect=_build)) as build,
        patch("flyte._deployer.get_deployer", return_value=_deployer),
    ):
        await apply(plan, copy_style="loaded_modules", dryrun=True, **apply_kwargs)

    assert build.await_count == len(bundles)
    return bundles, {c.environment.name: c for c in contexts}


@pytest.mark.asyncio
async def test_apply_uploads_one_code_bundle_per_effective_queue():
    bundles, by_env = await _apply_with_fakes(_queue_plan())

    assert set(bundles) == {None, "gpu", "cpu-big"}
    # Environments sharing a queue share one upload; the default env uses the default-pool bundle.
    assert by_env["gpu_a"].serialization_context.code_bundle is bundles["gpu"]
    assert by_env["gpu_b"].serialization_context.code_bundle is bundles["gpu"]
    assert by_env["default"].serialization_context.code_bundle is bundles[None]
    # Every context can reach the bundle for a task that overrides its environment's queue.
    assert by_env["default"].serialization_contexts["cpu-big"].code_bundle is bundles["cpu-big"]
    assert all(c.queue is None for c in by_env.values())


@pytest.mark.asyncio
async def test_apply_queue_override_uploads_a_single_bundle_for_every_environment():
    bundles, by_env = await _apply_with_fakes(_queue_plan(), queue="forced")

    assert set(bundles) == {"forced"}
    assert all(c.serialization_context.code_bundle is bundles["forced"] for c in by_env.values())
    assert all(c.queue == "forced" for c in by_env.values())


@pytest.mark.asyncio
async def test_deploy_task_env_serializes_each_task_against_its_queue_bundle():
    from flyte._deploy import _deploy_task_env
    from flyte._deployer import DeploymentContext

    plan = _queue_plan()
    env = plan.envs["default"]
    scs = {q: SerializationContext(version="v1", code_bundle=Mock(name=f"bundle-{q}")) for q in (None, "cpu-big")}
    context = DeploymentContext(
        environment=env, serialization_context=scs[None], dryrun=True, serialization_contexts=scs
    )

    with patch("flyte._deploy.ensure_client"), patch("flyte._deploy._deploy_task", new=AsyncMock()) as deploy_task:
        await _deploy_task_env(context)

    # Task names are environment-qualified ("default.light"); key on the short name.
    by_task = {c.args[0].name.rsplit(".", 1)[-1]: c for c in deploy_task.await_args_list}
    assert by_task["light"].args[1] is scs[None]
    assert by_task["heavy"].args[1] is scs["cpu-big"]
    assert all(c.kwargs["queue"] is None for c in by_task.values())

    context.queue = "forced"
    deploy_task.reset_mock()
    with patch("flyte._deploy.ensure_client"), patch("flyte._deploy._deploy_task", new=AsyncMock()) as deploy_task:
        await _deploy_task_env(context)
    # No bundle was uploaded for "forced" in this (synthetic) context: fall back to the env's own.
    assert all(c.args[1] is scs[None] and c.kwargs["queue"] == "forced" for c in deploy_task.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("override", "expected_queues"),
    [
        # No override: a trigger runs on its own queue, else the task's (here the env's "gpu").
        (None, ["gpu", "own"]),
        # The deploy-wide override pins every trigger.
        ("forced", ["forced", "forced"]),
    ],
)
async def test_deploy_task_offloads_trigger_inputs_via_the_trigger_queue(monkeypatch, override, expected_queues):
    """Trigger inputs are uploaded to the pool of the queue the fired run lands on, and that queue
    is recorded on the trigger's RunSpec so a scheduled fire executes where its artifacts live."""
    from flyteidl2.task import task_definition_pb2

    root_dir = pathlib.Path(__file__).parents[2].resolve()
    monkeypatch.setattr(sys, "path", [str(root_dir / "src"), *sys.path])

    env = flyte.TaskEnvironment(name="test_env", image="python:3.10", queue="gpu")

    @env.task()
    async def task(x: int) -> None:
        pass

    task = replace(task, triggers=(Mock(task_version=None), Mock(task_version=None)))
    context = SerializationContext(version="v1", root_dir=root_dir)
    config = Mock(sync_local_sys_paths=False)

    def _task_triggers():
        inherits = task_definition_pb2.TaskTrigger(name="inherits")
        inherits.spec.inputs.literals.add(name="x")
        own = task_definition_pb2.TaskTrigger(name="own")
        own.spec.inputs.literals.add(name="x")
        own.spec.run_spec.queue = "own"
        return [inherits, own]

    offload = AsyncMock(return_value=None)
    with (
        patch("flyte._deploy.ensure_client"),
        patch("flyte._deploy.get_init_config", return_value=config),
        patch("flyte._deploy.get_client", return_value=Mock(task_service=Mock(deploy_task=AsyncMock()))),
        patch("flyte._internal.runtime.convert.convert_upload_default_inputs", AsyncMock(return_value=[])),
        patch("flyte._internal.runtime.trigger_serde.to_task_trigger", AsyncMock(side_effect=_task_triggers())),
        patch("flyte._internal.runtime.trigger_serde.offload_trigger_inputs", offload),
    ):
        deployed = await _deploy_task(task, context, dryrun=False, queue=override)

    assert [c.kwargs["queue"] for c in offload.await_args_list] == expected_queues
    assert [t.spec.run_spec.queue for t in deployed.deployed_triggers] == expected_queues


def _pinned_deploy_setup(monkeypatch, root_dir):
    monkeypatch.setattr(sys, "path", [str(root_dir / "src"), *sys.path])
    env = flyte.TaskEnvironment(name="test_env", image="python:3.10")

    @env.task()
    async def task(x: int, y: str = "new") -> None:
        pass

    return replace(task, triggers=(Mock(task_version="v1"),))


@pytest.mark.asyncio
async def test_deploy_task_builds_pinned_trigger_inputs_from_the_pinned_version(monkeypatch):
    """A trigger pinned to an older version launches that version, so its inputs are built from the
    pinned version's interface and defaults, not the ones being deployed, and offloaded against it."""
    from flyteidl2.core import interface_pb2
    from flyteidl2.task import task_definition_pb2, task_service_pb2

    root_dir = pathlib.Path(__file__).parents[2].resolve()
    task = _pinned_deploy_setup(monkeypatch, root_dir)
    context = SerializationContext(version="v2", root_dir=root_dir)

    pinned_spec = task_definition_pb2.TaskSpec()
    pinned_spec.task_template.interface.inputs.variables.add(key="x")
    pinned_spec.default_inputs.add(name="z")
    get_details = AsyncMock(
        return_value=task_service_pb2.GetTaskDetailsResponse(details=task_definition_pb2.TaskDetails(spec=pinned_spec))
    )
    trigger = task_definition_pb2.TaskTrigger(name="daily")
    trigger.spec.inputs.literals.add(name="x")
    to_trigger = AsyncMock(return_value=trigger)
    offload = AsyncMock(return_value=None)
    client = Mock(task_service=Mock(deploy_task=AsyncMock(), get_task_details=get_details))
    with (
        patch("flyte._deploy.ensure_client"),
        patch("flyte._deploy.get_init_config", return_value=Mock(sync_local_sys_paths=False)),
        patch("flyte._deploy.get_client", return_value=client),
        patch("flyte._internal.runtime.convert.convert_upload_default_inputs", AsyncMock(return_value=[])),
        patch("flyte._internal.runtime.trigger_serde.to_task_trigger", to_trigger),
        patch("flyte._internal.runtime.trigger_serde.offload_trigger_inputs", offload),
    ):
        await _deploy_task(task, context, dryrun=False)

    assert get_details.await_args.args[0].task_id.version == "v1"
    kwargs = to_trigger.await_args.kwargs
    assert isinstance(kwargs["task_inputs"], interface_pb2.VariableMap)
    assert [v.key for v in kwargs["task_inputs"].variables] == ["x"]
    assert [p.name for p in kwargs["task_default_inputs"]] == ["z"]
    assert offload.await_args.kwargs["task_version"] == "v1"
    assert offload.await_args.kwargs["task_name"] is not None
    assert "task_spec" not in offload.await_args.kwargs


@pytest.mark.asyncio
async def test_deploy_task_rejects_a_pin_to_an_undeployed_version(monkeypatch):
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    root_dir = pathlib.Path(__file__).parents[2].resolve()
    task = _pinned_deploy_setup(monkeypatch, root_dir)
    context = SerializationContext(version="v2", root_dir=root_dir)
    deploy = AsyncMock()
    client = Mock(
        task_service=Mock(
            deploy_task=deploy, get_task_details=AsyncMock(side_effect=ConnectError(Code.NOT_FOUND, "missing"))
        )
    )
    with (
        patch("flyte._deploy.ensure_client"),
        patch("flyte._deploy.get_init_config", return_value=Mock(sync_local_sys_paths=False)),
        patch("flyte._deploy.get_client", return_value=client),
        patch("flyte._internal.runtime.convert.convert_upload_default_inputs", AsyncMock(return_value=[])),
        pytest.raises(flyte.errors.DeploymentError, match='pins task version "v1", which is not deployed'),
    ):
        await _deploy_task(task, context, dryrun=False)
    deploy.assert_not_awaited()


@pytest.mark.asyncio
async def test_build_images_forwards_queue_to_remote_builder():
    from flyte._internal.imagebuild.image_builder import ImageBuildEngine
    from flyte._internal.imagebuild.remote_builder import RemoteImageBuilder

    flyte.init(image_builder="remote")
    image = flyte.Image.from_debian_base().with_pip_packages("requests")
    env = flyte.TaskEnvironment(name="queued-build", image=image)
    builder = RemoteImageBuilder()
    ImageBuildEngine._build.cache_clear()
    with (
        patch.object(ImageBuildEngine, "_get_builder", return_value=builder),
        patch.object(ImageBuildEngine, "image_exists", new=AsyncMock(return_value=None)),
        patch.object(
            builder, "build_image", new=AsyncMock(return_value=ImageBuild(uri="registry/image:tag", remote_run=None))
        ) as build,
        patch("flyte._internal.imagebuild.image_builder._write_image_cache"),
    ):
        await build_images.aio(env, queue="union-serverless")
        assert build.await_args.kwargs["queue"] == "union-serverless"
    ImageBuildEngine._build.cache_clear()

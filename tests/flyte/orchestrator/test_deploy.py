"""Deploying standalone orchestrators (`@flyte.orchestrator.task`) with `flyte.deploy` / `flyte deploy`."""

import pathlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from flyteidl2.core import tasks_pb2
from flyteidl2.task import task_definition_pb2
from google.protobuf.json_format import MessageToDict

import flyte
import flyte.orchestrator
from flyte._deploy import (
    ORCHESTRATORS_DEPLOYMENT_NAME,
    DeployedTask,
    DeployedTaskEnvironment,
    Deployment,
    _deploy_orchestrators,
    _split_orchestrators,
    deploy,
)
from flyte.orchestrator._task import list_loaded_orchestrators
from flyte.remote._task import LazyEntity

worker = flyte.TaskEnvironment(name="deploy-worker", image="python:3.12")
other = flyte.TaskEnvironment(name="deploy-other", image="python:3.12")


@worker.task
async def square(x: int) -> int:
    return x * x


@other.task
async def unrelated(x: int) -> int:
    return x


def _remote(name: str, version: str) -> LazyEntity:
    async def getter():
        task_id = task_definition_pb2.TaskIdentifier(project="p", domain="d", name=name, version=version)
        return SimpleNamespace(pb2=SimpleNamespace(task_id=task_id), input_names=("x",))

    return LazyEntity(name, getter)


remote_add = _remote("math.add", "v9")


@flyte.orchestrator.task(name="deploy_main")
def main(n: int = 3) -> int:
    return remote_add(square(n))


def _deployed_env(env, version="env-v1"):
    """What `apply` returns for an environment deployed at *version*."""
    entities = []
    for t in env.tasks.values():
        spec = task_definition_pb2.TaskSpec()
        spec.task_template.id.project = "p"
        spec.task_template.id.domain = "d"
        spec.task_template.id.name = t.name
        spec.task_template.id.version = version
        entities.append(DeployedTask(spec, []))
    return Deployment({env.name: DeployedTaskEnvironment(env=env, deployed_entities=entities)})


_cfg = SimpleNamespace(project="p", domain="d", org="o", root_dir=pathlib.Path("/tmp"), images={})


def test_orchestrators_are_registered_and_are_entrypoints():
    assert any(o is main for o in list_loaded_orchestrators())
    assert main.entrypoint


def test_split_adds_the_env_of_each_local_task_called():
    envs, orchestrators = _split_orchestrators((main, main, other))
    assert orchestrators == [main]
    assert envs == [other, worker]


def test_split_rejects_other_objects():
    with pytest.raises(TypeError, match=r"flyte\.orchestrator\.task"):
        _split_orchestrators((square,))


@pytest.mark.asyncio
async def test_deployed_orchestrator_pins_local_tasks_by_id_without_specs():
    with patch("flyte._deploy.get_init_config", return_value=_cfg), patch("flyte._deploy.ensure_client"):
        deployment = await _deploy_orchestrators([main], [_deployed_env(worker)], dryrun=True, version=None, queue=None)

    (deployed,) = deployment.envs[ORCHESTRATORS_DEPLOYMENT_NAME].deployed_entities
    template = deployed.deployed_task.task_template
    assert template.id.name == "deploy_main"
    assert template.id.project == "p" and template.id.domain == "d"
    # Its version follows its source and the versions of the tasks it calls.
    assert template.id.version == main.source_version
    assert template.type == "orchestrator-task"
    assert template.worker_kind == tasks_pb2.WorkerKind.WORKER_KIND_SANDBOX
    assert not template.HasField("container")
    assert template.metadata.is_entrypoint

    tasks = MessageToDict(template.custom)["tasks"]
    assert tasks["square"] == {
        "project": "p",
        "domain": "d",
        "name": "deploy-worker.square",
        "version": "env-v1",
        "input_names": ["x"],
    }
    assert tasks["remote_add"]["version"] == "v9"


@pytest.mark.asyncio
async def test_explicit_version_applies_to_the_orchestrator():
    with patch("flyte._deploy.get_init_config", return_value=_cfg), patch("flyte._deploy.ensure_client"):
        deployment = await _deploy_orchestrators(
            [main], [_deployed_env(worker)], dryrun=True, version="release-1", queue=None
        )
    (deployed,) = deployment.envs[ORCHESTRATORS_DEPLOYMENT_NAME].deployed_entities
    assert deployed.deployed_task.task_template.id.version == "release-1"


@pytest.mark.asyncio
async def test_orchestrator_fails_when_a_called_task_was_not_deployed():
    with patch("flyte._deploy.get_init_config", return_value=_cfg), patch("flyte._deploy.ensure_client"):
        with pytest.raises(flyte.errors.DeploymentError, match=r"deploy-worker\.square"):
            await _deploy_orchestrators([main], [], dryrun=True, version=None, queue=None)


@pytest.mark.asyncio
async def test_run_still_inlines_local_specs_after_a_deploy():
    """A deploy pins local tasks by id; a later `flyte.run` of the same object ships their specs again."""
    with patch("flyte._deploy.get_init_config", return_value=_cfg), patch("flyte._deploy.ensure_client"):
        await _deploy_orchestrators([main], [_deployed_env(worker)], dryrun=True, version=None, queue=None)

    async def serialize_local(task):
        spec = task_definition_pb2.TaskSpec()
        spec.task_template.id.name = task.name
        spec.task_template.id.version = "run-v2"
        return spec

    await main.resolve_tasks(serialize_local)
    assert "spec" in main._resolved_tasks["square"]
    assert main._resolved_tasks["square"]["version"] == "run-v2"


@pytest.mark.asyncio
async def test_deploy_deploys_called_envs_before_the_orchestrator():
    applied = []

    async def fake_apply(plan, **kwargs):
        applied.append(sorted(plan.envs))
        return _deployed_env(worker)

    with (
        patch("flyte._deploy.get_init_config", return_value=_cfg),
        patch("flyte._deploy.ensure_client"),
        patch("flyte._deploy._build_images_for_plans", new=AsyncMock(return_value=Mock())),
        patch("flyte._deploy.apply", new=fake_apply),
    ):
        deployments = await deploy.aio(main, dry_run=True)

    assert applied == [["deploy-worker"]]
    assert [list(d.envs) for d in deployments] == [["deploy-worker"], [ORCHESTRATORS_DEPLOYMENT_NAME]]


@pytest.mark.asyncio
async def test_deploy_of_environments_alone_is_unchanged():
    with (
        patch("flyte._deploy.get_init_config", return_value=_cfg),
        patch("flyte._deploy._build_images_for_plans", new=AsyncMock(return_value=Mock())),
        patch("flyte._deploy.apply", new=AsyncMock(return_value=_deployed_env(other))) as apply,
    ):
        deployments = await deploy.aio(other, dry_run=True)
    assert apply.await_count == 1
    assert [list(d.envs) for d in deployments] == [["deploy-other"]]

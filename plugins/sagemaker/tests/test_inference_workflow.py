from unittest.mock import AsyncMock

import pytest

from flyteplugins.sagemaker import (
    create_sagemaker_deployment,
    delete_sagemaker_deployment,
)


def test_sagemaker_deployment_workflow():
    deployment = create_sagemaker_deployment(
        "demo",
        {"PrimaryContainer": {"Image": "{images.primary}"}},
        {"ProductionVariants": [{}]},
        {},
        images={"primary": "repo/image"},
        region="us-west-2",
    )
    model = deployment.model_task.custom_config(None)
    endpoint_config = deployment.endpoint_config_task.custom_config(None)
    endpoint = deployment.endpoint_task.custom_config(None)
    assert model["config"]["ModelName"] == "demo-{idempotence_token}"
    assert endpoint_config["config"]["ProductionVariants"][0]["ModelName"] == "demo-{inputs.idempotence_token}"
    assert endpoint["config"]["EndpointConfigName"] == "demo-{inputs.idempotence_token}"


def test_sagemaker_deployment_workflow_with_region_at_runtime():
    deployment = create_sagemaker_deployment("demo", {}, {}, {}, region_at_runtime=True)
    assert "region" in deployment.model_task.interface.inputs
    assert "region" in deployment.endpoint_config_task.interface.inputs
    assert "region" in deployment.endpoint_task.interface.inputs


@pytest.mark.parametrize("factory", [create_sagemaker_deployment, delete_sagemaker_deployment])
def test_deployment_requires_region(factory):
    with pytest.raises(ValueError, match="Region parameter is required"):
        if factory is create_sagemaker_deployment:
            factory("demo", {}, {}, {})
        else:
            factory("demo")


def test_sagemaker_deployment_deletion_workflow():
    deletion = delete_sagemaker_deployment("demo", region="us-west-2")
    assert deletion.endpoint_task.custom_config(None)["method"] == "delete_endpoint"
    assert deletion.endpoint_config_task.custom_config(None)["method"] == "delete_endpoint_config"
    assert deletion.model_task.custom_config(None)["method"] == "delete_model"


def test_deployment_does_not_mutate_configs():
    model = {}
    endpoint_config = {"ProductionVariants": [{}]}
    endpoint = {}
    create_sagemaker_deployment(
        "demo",
        model,
        endpoint_config,
        endpoint,
        region="us-west-2",
    )
    assert model == {}
    assert endpoint_config == {"ProductionVariants": [{}]}
    assert endpoint == {}


@pytest.mark.asyncio
async def test_deployment_routes_only_declared_inputs_to_each_step(monkeypatch):
    deployment = create_sagemaker_deployment(
        "demo",
        {"ModelName": "{inputs.model_name}"},
        {
            "EndpointConfigName": "{inputs.endpoint_config_name}",
            "ProductionVariants": [{}],
        },
        {"EndpointName": "{inputs.endpoint_name}"},
        model_input_types={"model_name": str},
        endpoint_config_input_types={"endpoint_config_name": str},
        endpoint_input_types={"endpoint_name": str},
        region_at_runtime=True,
    )
    model = AsyncMock(return_value=({"ModelArn": "arn:model"}, "model-token"))
    endpoint_config = AsyncMock(return_value=({"EndpointConfigArn": "arn:config"}, "config-token"))
    endpoint = AsyncMock(return_value={"EndpointArn": "arn:endpoint"})
    monkeypatch.setattr(deployment.model_task, "aio", model)
    monkeypatch.setattr(deployment.endpoint_config_task, "aio", endpoint_config)
    monkeypatch.setattr(deployment.endpoint_task, "aio", endpoint)

    result = await deployment(
        model_name="model",
        endpoint_config_name="config",
        endpoint_name="endpoint",
        region="us-west-2",
    )

    model.assert_awaited_once_with(model_name="model", region="us-west-2")
    endpoint_config.assert_awaited_once_with(
        endpoint_config_name="config",
        idempotence_token="model-token",
        region="us-west-2",
    )
    endpoint.assert_awaited_once_with(
        endpoint_name="endpoint",
        idempotence_token="config-token",
        region="us-west-2",
    )
    assert result == [
        {"ModelArn": "arn:model"},
        {"EndpointConfigArn": "arn:config"},
        {"EndpointArn": "arn:endpoint"},
    ]


@pytest.mark.asyncio
async def test_deployment_rejects_inputs_not_declared_by_any_step():
    deployment = create_sagemaker_deployment("demo", {}, {}, {}, region="us-west-2")
    with pytest.raises(ValueError, match=r"Unexpected deployment inputs.*typo"):
        await deployment(typo="value")

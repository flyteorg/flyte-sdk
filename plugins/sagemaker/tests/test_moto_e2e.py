from typing import Any

import boto3
import pytest
from botocore.exceptions import ClientError
from conftest import template
from moto import mock_aws

from flyteplugins.sagemaker import (
    create_sagemaker_deployment,
    delete_sagemaker_deployment,
)
from flyteplugins.sagemaker.connectors import (
    BotoConnector,
    SageMakerEndpointConnector,
)
from flyteplugins.sagemaker.task import BOTO_TASK_TYPE, ENDPOINT_TASK_TYPE


async def _run_boto_task(task: Any, **inputs: Any) -> tuple[dict[str, Any], str]:
    connector = BotoConnector()
    resource_meta = await connector.create(
        template(
            BOTO_TASK_TYPE,
            task.custom_config(None),
            outputs=("result", "idempotence_token"),
        ),
        "s3://bucket/outputs",
        inputs=inputs,
    )
    resource = await connector.get(resource_meta)
    assert resource.outputs is not None
    return resource.outputs["result"], resource.outputs["idempotence_token"]


async def _run_endpoint_task(task: Any, **inputs: Any) -> dict[str, Any]:
    connector = SageMakerEndpointConnector()
    resource_meta = await connector.create(
        template(ENDPOINT_TASK_TYPE, task.custom_config(None)),
        "s3://bucket/outputs",
        inputs=inputs,
    )
    resource = await connector.get(resource_meta)
    assert resource.outputs is not None
    return resource.outputs["result"]


@pytest.mark.asyncio
async def test_moto_deployment_composition_creates_and_deletes_every_resource(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with mock_aws():
        deployment = create_sagemaker_deployment(
            "moto-demo",
            {
                "ExecutionRoleArn": "arn:aws:iam::123456789012:role/sagemaker",
                "PrimaryContainer": {
                    "Image": "123456789012.dkr.ecr.us-west-2.amazonaws.com/model:latest",
                    "ModelDataUrl": "{inputs.model_data_url}",
                },
            },
            {
                "ProductionVariants": [
                    {
                        "VariantName": "AllTraffic",
                        "InitialInstanceCount": 1,
                        "InstanceType": "{inputs.instance_type}",
                    }
                ]
            },
            {"Tags": [{"Key": "source", "Value": "{inputs.endpoint_tag}"}]},
            model_input_types={"model_data_url": str},
            endpoint_config_input_types={"instance_type": str},
            endpoint_input_types={"endpoint_tag": str},
            region="us-west-2",
        )
        monkeypatch.setattr(
            deployment.model_task,
            "aio",
            lambda **inputs: _run_boto_task(deployment.model_task, **inputs),
        )
        monkeypatch.setattr(
            deployment.endpoint_config_task,
            "aio",
            lambda **inputs: _run_boto_task(deployment.endpoint_config_task, **inputs),
        )
        monkeypatch.setattr(
            deployment.endpoint_task,
            "aio",
            lambda **inputs: _run_endpoint_task(deployment.endpoint_task, **inputs),
        )

        await deployment(
            model_data_url="s3://bucket/model.tar.gz",
            instance_type="ml.m5.large",
            endpoint_tag="moto",
        )

        client = boto3.client("sagemaker", region_name="us-west-2")
        model_name = client.list_models()["Models"][0]["ModelName"]
        config_name = client.list_endpoint_configs()["EndpointConfigs"][0]["EndpointConfigName"]
        endpoint_name = client.list_endpoints()["Endpoints"][0]["EndpointName"]
        assert client.describe_endpoint(EndpointName=endpoint_name)["EndpointStatus"] == "InService"

        deletion = delete_sagemaker_deployment("moto-demo", region="us-west-2")
        for task in (
            deletion.endpoint_task,
            deletion.endpoint_config_task,
            deletion.model_task,
        ):
            monkeypatch.setattr(task, "aio", lambda _task=task, **inputs: _run_boto_task(_task, **inputs))
        await deletion(
            endpoint_name=endpoint_name,
            endpoint_config_name=config_name,
            model_name=model_name,
        )

        with pytest.raises(ClientError):
            client.describe_endpoint(EndpointName=endpoint_name)
        with pytest.raises(ClientError):
            client.describe_endpoint_config(EndpointConfigName=config_name)
        with pytest.raises(ClientError):
            client.describe_model(ModelName=model_name)

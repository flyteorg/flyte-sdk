import re

import pytest

from flyteplugins.sagemaker._utils import default_sagemaker_name


@pytest.mark.parametrize(
    ("name_key", "limit"),
    [
        ("TrainingJobName", 63),
        ("ProcessingJobName", 63),
        ("TransformJobName", 63),
        ("HyperParameterTuningJobName", 32),
        ("JobName", 64),
        ("EndpointName", 63),
    ],
)
def test_default_sagemaker_name_is_valid_stable_and_bounded(name_key: str, limit: int) -> None:
    task_name = "training.invalid_task." + ("segment_" * 20)
    template = default_sagemaker_name(task_name, name_key)
    rendered = template.replace("{idempotence_token}", "0123456789abcdef")

    assert len(rendered) <= limit
    assert re.fullmatch(r"[A-Za-z0-9](?:-*[A-Za-z0-9])*", rendered)
    assert template == default_sagemaker_name(task_name, name_key)
    assert template != default_sagemaker_name(task_name + "other", name_key)

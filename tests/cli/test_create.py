import re
from unittest.mock import Mock, patch

import pytest
import yaml
from click.testing import CliRunner

from flyte.cli.main import main


@pytest.fixture(scope="function")
def runner():
    return CliRunner()


def test_create_secret_no_value(runner: CliRunner):
    result = runner.invoke(main, ["create", "secret", "my_secret"])
    assert result.exit_code == 1
    assert result.stdout.startswith("Enter secret value: ")


@patch("flyte.remote.Secret.create")
@patch("flyte.cli._common.CLIConfig", return_value=Mock())
def test_create_secret_value(mock_cli_config, mock_secret_create, runner: CliRunner):
    mock_secret_create.return_value = None

    secret_value = "my_value"

    result = runner.invoke(main, ["create", "secret", "my_secret", "--value", secret_value])
    assert result.exit_code == 0, result.stderr
    mock_secret_create.assert_called_once_with(name="my_secret", value=b"my_value", type="regular", cluster_pool=None)


@patch("flyte.remote.Secret.create")
@patch("flyte.cli._common.CLIConfig", return_value=Mock())
def test_create_secret_from_file(mock_cli_config, mock_secret_create, runner: CliRunner, tmp_path):
    mock_secret_create.return_value = None

    secret_value = "my_value"
    with open(tmp_path / "secret.txt", "w") as f:
        f.write(secret_value)

    result = runner.invoke(main, ["create", "secret", "my_secret", "--from-file", str(tmp_path / "secret.txt")])
    assert result.exit_code == 0, result.stderr
    mock_secret_create.assert_called_once_with(name="my_secret", value=b"my_value", type="regular", cluster_pool=None)


@patch("flyte.remote.Secret.create")
@patch("flyte.cli._common.CLIConfig", return_value=Mock())
def test_create_secret_with_cluster_pool(mock_cli_config, mock_secret_create, runner: CliRunner):
    mock_secret_create.return_value = None

    result = runner.invoke(main, ["create", "secret", "my_secret", "--value", "my_value", "--cluster-pool", "pool-a"])
    assert result.exit_code == 0, result.stderr
    mock_secret_create.assert_called_once_with(
        name="my_secret", value=b"my_value", type="regular", cluster_pool="pool-a"
    )


def test_create_secret_cluster_pool_rejects_project(runner: CliRunner):
    result = runner.invoke(
        main,
        ["create", "secret", "my_secret", "--value", "v", "--cluster-pool", "pool-a", "--project", "p"],
    )
    assert result.exit_code == 2
    assert "Illegal usage" in result.stderr
    assert "cluster_pool" in result.stderr
    assert "project" in result.stderr


def test_create_secret_cluster_pool_rejects_domain(runner: CliRunner):
    result = runner.invoke(
        main,
        ["create", "secret", "my_secret", "--value", "v", "--cluster-pool", "pool-a", "--domain", "d"],
    )
    assert result.exit_code == 2
    assert "Illegal usage" in result.stderr
    assert "cluster_pool" in result.stderr
    assert "domain" in result.stderr


def test_create_secret_invalid_combination(runner: CliRunner):
    result = runner.invoke(main, ["create", "secret", "my_secret", "--value", "my_value", "--from-file", "my_file"])
    assert result.exit_code == 2
    # The error message includes all mutually exclusive options
    assert "Illegal usage" in result.stderr
    assert "are mutually exclusive" in result.stderr


@patch("flyte.remote.Secret.create")
@patch("flyte.cli._common.CLIConfig", return_value=Mock())
def test_create_image_pull_secret_interactive(mock_cli_config, mock_secret_create, runner: CliRunner):
    """Test creating image pull secret with interactive prompts."""
    mock_secret_create.return_value = None

    result = runner.invoke(
        main,
        ["create", "secret", "my_secret", "--type", "image_pull"],
        input="ghcr.io\nmyuser\nmytoken\n",
    )

    assert result.exit_code == 0, result.stderr
    assert mock_secret_create.called
    call_args = mock_secret_create.call_args
    assert call_args[1]["name"] == "my_secret"
    assert call_args[1]["type"] == "image_pull"

    # Verify the value is valid dockerconfigjson
    import json

    value = call_args[1]["value"]
    config = json.loads(value)
    assert "auths" in config
    assert "ghcr.io" in config["auths"]


@patch("flyte.remote.Secret.create")
@patch("flyte.cli._common.CLIConfig", return_value=Mock())
def test_create_image_pull_secret_explicit_credentials(mock_cli_config, mock_secret_create, runner: CliRunner):
    """Test creating image pull secret with explicit credentials."""
    mock_secret_create.return_value = None

    result = runner.invoke(
        main,
        [
            "create",
            "secret",
            "my_secret",
            "--type",
            "image_pull",
            "--registry",
            "docker.io",
            "--username",
            "testuser",
            "--password",
            "testpass",
        ],
    )

    assert result.exit_code == 0, result.stderr
    assert mock_secret_create.called
    call_args = mock_secret_create.call_args
    assert call_args[1]["name"] == "my_secret"
    assert call_args[1]["type"] == "image_pull"

    # Verify the value is valid dockerconfigjson
    import base64
    import json

    value = call_args[1]["value"]
    config = json.loads(value)
    assert "auths" in config
    assert "docker.io" in config["auths"]

    # Verify credentials
    auth_token = config["auths"]["docker.io"]["auth"]
    decoded = base64.b64decode(auth_token).decode()
    assert decoded == "testuser:testpass"


@patch("flyte.remote.Secret.create")
@patch("flyte.cli._common.CLIConfig", return_value=Mock())
def test_create_image_pull_secret_explicit_credentials_prompt_password(
    mock_cli_config, mock_secret_create, runner: CliRunner
):
    """Test creating image pull secret with registry and username, prompting for password."""
    mock_secret_create.return_value = None

    result = runner.invoke(
        main,
        [
            "create",
            "secret",
            "my_secret",
            "--type",
            "image_pull",
            "--registry",
            "ghcr.io",
            "--username",
            "user",
        ],
        input="mypassword\n",
    )

    assert result.exit_code == 0, result.stderr
    assert mock_secret_create.called


@patch("flyte.remote.Secret.create")
@patch("flyte.cli._common.CLIConfig", return_value=Mock())
def test_create_image_pull_secret_from_docker_config(mock_cli_config, mock_secret_create, runner: CliRunner, tmp_path):
    """Test creating image pull secret from Docker config file."""
    mock_secret_create.return_value = None

    # Create a test Docker config
    import json

    config_file = tmp_path / "config.json"
    test_config = {
        "auths": {
            "docker.io": {"auth": "dGVzdDp0ZXN0"},
            "ghcr.io": {"auth": "dXNlcjpwYXNz"},
        }
    }

    with open(config_file, "w") as f:
        json.dump(test_config, f)

    result = runner.invoke(
        main,
        [
            "create",
            "secret",
            "my_secret",
            "--type",
            "image_pull",
            "--from-docker-config",
            "--docker-config-path",
            str(config_file),
            "--registries",
            "ghcr.io",
        ],
    )

    assert result.exit_code == 0, result.stderr
    assert mock_secret_create.called
    call_args = mock_secret_create.call_args
    assert call_args[1]["name"] == "my_secret"
    assert call_args[1]["type"] == "image_pull"

    # Verify the value contains only the specified registry
    value = call_args[1]["value"]
    config = json.loads(value)
    assert "auths" in config
    assert "ghcr.io" in config["auths"]
    assert "docker.io" not in config["auths"]


@patch("flyte.remote.Secret.create")
@patch("flyte.cli._common.CLIConfig", return_value=Mock())
def test_create_image_pull_secret_from_docker_config_all_registries(
    mock_cli_config, mock_secret_create, runner: CliRunner, tmp_path
):
    """Test creating image pull secret from Docker config with all registries."""
    mock_secret_create.return_value = None

    import json

    config_file = tmp_path / "config.json"
    test_config = {
        "auths": {
            "docker.io": {"auth": "dGVzdDp0ZXN0"},
            "ghcr.io": {"auth": "dXNlcjpwYXNz"},
        }
    }

    with open(config_file, "w") as f:
        json.dump(test_config, f)

    result = runner.invoke(
        main,
        [
            "create",
            "secret",
            "my_secret",
            "--type",
            "image_pull",
            "--from-docker-config",
            "--docker-config-path",
            str(config_file),
        ],
    )

    assert result.exit_code == 0, result.stderr
    call_args = mock_secret_create.call_args
    value = call_args[1]["value"]
    config = json.loads(value)
    assert "docker.io" in config["auths"]
    assert "ghcr.io" in config["auths"]


@patch("flyte.remote.Secret.create")
@patch("flyte.cli._common.CLIConfig", return_value=Mock())
def test_create_image_pull_secret_from_file(mock_cli_config, mock_secret_create, runner: CliRunner, tmp_path):
    """Test that --from-file stores a Docker config (e.g. a credHelpers-only one) as-is, without prompting."""
    mock_secret_create.return_value = None

    import json

    config_file = tmp_path / "config.json"
    test_config = {"auths": {}, "credHelpers": {"123456789012.dkr.ecr.us-east-1.amazonaws.com": "ecr-login"}}
    config_bytes = json.dumps(test_config).encode()
    config_file.write_bytes(config_bytes)

    result = runner.invoke(
        main,
        ["create", "secret", "my_secret", "--type", "image_pull", "--from-file", str(config_file)],
    )

    assert result.exit_code == 0, result.stderr
    mock_secret_create.assert_called_once_with(
        name="my_secret", value=config_bytes, type="image_pull", cluster_pool=None
    )


@patch("flyte.remote.Secret.create")
@patch("flyte.cli._common.CLIConfig", return_value=Mock())
def test_create_image_pull_secret_from_file_invalid_json(
    mock_cli_config, mock_secret_create, runner: CliRunner, tmp_path
):
    """Test that --from-file rejects a file that isn't JSON."""
    config_file = tmp_path / "config.json"
    config_file.write_text("not json")

    result = runner.invoke(
        main,
        ["create", "secret", "my_secret", "--type", "image_pull", "--from-file", str(config_file)],
    )

    assert result.exit_code != 0
    # rich wraps the error in a box; collapse the borders and line breaks before matching
    assert "not a valid Docker config JSON file" in re.sub(r"[\s│]+", " ", result.stderr)
    mock_secret_create.assert_not_called()


def test_create_image_pull_secret_invalid_combination_registry_and_from_docker_config(runner: CliRunner):
    """Test that --registry and --from-docker-config are mutually exclusive."""
    result = runner.invoke(
        main,
        [
            "create",
            "secret",
            "my_secret",
            "--type",
            "image_pull",
            "--registry",
            "ghcr.io",
            "--from-docker-config",
        ],
    )
    assert result.exit_code == 2
    error_msg = "are mutually exclusive"
    assert error_msg in result.stderr


def test_config_with_params_preserves_local():
    """Verify Config.with_params() doesn't drop LocalConfig."""
    from flyte.config._config import Config, LocalConfig, PlatformConfig, TaskConfig

    cfg = Config(local=LocalConfig(persistence=True), source=None)
    updated = cfg.with_params(PlatformConfig(), TaskConfig())
    assert updated.local.persistence is True


def test_create_config_local_persistence_only(runner: CliRunner, tmp_path):
    """Test that --local-persistence alone (no endpoint/org) succeeds."""
    outpath = str(tmp_path / "config.yaml")
    result = runner.invoke(
        main,
        ["create", "config", "--local-persistence", "-o", outpath, "--force"],
    )
    assert result.exit_code == 0, result.output
    with open(outpath) as f:
        d = yaml.safe_load(f)
    assert d["local"]["persistence"] is True
    assert "admin" not in d
    assert "task" not in d


def test_create_config_no_flags_fails(runner: CliRunner, tmp_path):
    """Test that no flags at all still raises an error."""
    outpath = str(tmp_path / "config.yaml")
    result = runner.invoke(
        main,
        ["create", "config", "-o", outpath, "--force"],
    )
    assert result.exit_code != 0
    assert "--local-persistence" in result.output


def test_create_config_with_local_persistence(runner: CliRunner, tmp_path):
    """Test that --local-persistence writes the local.persistence field to the config YAML."""
    outpath = str(tmp_path / "config.yaml")
    result = runner.invoke(
        main,
        ["create", "config", "--endpoint", "dns:///test.example.com", "--local-persistence", "-o", outpath, "--force"],
    )
    assert result.exit_code == 0, result.output
    with open(outpath) as f:
        d = yaml.safe_load(f)
    assert "local" in d
    assert d["local"]["persistence"] is True


def test_create_config_without_local_persistence(runner: CliRunner, tmp_path):
    """Test that without --local-persistence the local section is omitted."""
    outpath = str(tmp_path / "config.yaml")
    result = runner.invoke(
        main,
        ["create", "config", "--endpoint", "dns:///test.example.com", "-o", outpath, "--force"],
    )
    assert result.exit_code == 0, result.output
    with open(outpath) as f:
        d = yaml.safe_load(f)
    assert d.get("local") is None


def test_create_config_infers_registry_on_confirm(runner: CliRunner, tmp_path):
    """With no --registry, a Docker login is inferred and, on confirmation, written to image.registry."""
    outpath = str(tmp_path / "config.yaml")
    with (
        patch("flyte.cli._create._is_interactive", return_value=True),
        patch(
            "flyte._utils.docker_credentials.infer_registry_from_docker_config",
            return_value="docker.io/chris",
        ) as mock_infer,
    ):
        result = runner.invoke(
            main,
            ["create", "config", "--endpoint", "dns:///test.example.com", "-o", outpath, "--force"],
            input="y\n",
        )
    assert result.exit_code == 0, result.output
    mock_infer.assert_called_once()
    with open(outpath) as f:
        d = yaml.safe_load(f)
    assert d["image"]["registry"] == "docker.io/chris"


def test_create_config_inference_declined(runner: CliRunner, tmp_path):
    """Declining the inferred registry leaves image.registry unset."""
    outpath = str(tmp_path / "config.yaml")
    with (
        patch("flyte.cli._create._is_interactive", return_value=True),
        patch(
            "flyte._utils.docker_credentials.infer_registry_from_docker_config",
            return_value="docker.io/chris",
        ),
    ):
        result = runner.invoke(
            main,
            ["create", "config", "--endpoint", "dns:///test.example.com", "-o", outpath, "--force"],
            input="n\n",
        )
    assert result.exit_code == 0, result.output
    with open(outpath) as f:
        d = yaml.safe_load(f)
    assert "registry" not in d.get("image", {})


def test_create_config_remote_builder_skips_inference(runner: CliRunner, tmp_path):
    """The remote builder resolves the registry server-side — never infer/prompt for one."""
    outpath = str(tmp_path / "config.yaml")
    with (
        patch("flyte.cli._create._is_interactive", return_value=True),
        patch(
            "flyte._utils.docker_credentials.infer_registry_from_docker_config",
            return_value="docker.io/chris",
        ) as mock_infer,
    ):
        result = runner.invoke(
            main,
            [
                "create",
                "config",
                "--endpoint",
                "dns:///test.example.com",
                "--builder",
                "remote",
                "-o",
                outpath,
                "--force",
            ],
        )
    assert result.exit_code == 0, result.output
    mock_infer.assert_not_called()
    assert "Use it as your image registry" not in result.output
    with open(outpath) as f:
        d = yaml.safe_load(f)
    assert "registry" not in d.get("image", {})


def test_create_config_explicit_registry_skips_inference(runner: CliRunner, tmp_path):
    """An explicit --registry is written durably and short-circuits inference."""
    outpath = str(tmp_path / "config.yaml")
    with (
        patch("flyte.cli._create._is_interactive", return_value=True),
        patch(
            "flyte._utils.docker_credentials.infer_registry_from_docker_config",
            return_value="docker.io/chris",
        ) as mock_infer,
    ):
        result = runner.invoke(
            main,
            [
                "create",
                "config",
                "--endpoint",
                "dns:///test.example.com",
                "--registry",
                "ghcr.io/me",
                "-o",
                outpath,
                "--force",
            ],
        )
    assert result.exit_code == 0, result.output
    mock_infer.assert_not_called()
    with open(outpath) as f:
        d = yaml.safe_load(f)
    assert d["image"]["registry"] == "ghcr.io/me"


def test_create_config_non_interactive_skips_inference(runner: CliRunner, tmp_path):
    """In a non-interactive context (no TTY), inference must be skipped so the command never
    blocks on a confirmation prompt — even when a Docker login exists."""
    outpath = str(tmp_path / "config.yaml")
    with (
        patch("flyte.cli._create._is_interactive", return_value=False),
        patch(
            "flyte._utils.docker_credentials.infer_registry_from_docker_config",
            return_value="docker.io/chris",
        ) as mock_infer,
    ):
        result = runner.invoke(
            main,
            ["create", "config", "--endpoint", "dns:///test.example.com", "-o", outpath, "--force"],
        )
    assert result.exit_code == 0, result.output
    mock_infer.assert_not_called()
    with open(outpath) as f:
        d = yaml.safe_load(f)
    assert "registry" not in d.get("image", {})


def test_create_config_with_local_tracked(runner: CliRunner, tmp_path):
    """Test that --local-tracked writes the local.tracked field to the config YAML."""
    outpath = str(tmp_path / "config.yaml")
    result = runner.invoke(
        main,
        [
            "create",
            "config",
            "--endpoint",
            "dns:///test.example.com",
            "--local-tracked",
            "-o",
            outpath,
            "--force",
        ],
    )
    assert result.exit_code == 0, result.output
    with open(outpath) as f:
        d = yaml.safe_load(f)
    assert d["local"]["tracked"] is True


def test_create_config_devbox(runner: CliRunner, tmp_path):
    """Test that --devbox writes the full devbox config (endpoint, insecure, project, domain, builder)."""
    outpath = str(tmp_path / "config.yaml")
    result = runner.invoke(main, ["create", "config", "--devbox", "-o", outpath, "--force"])
    assert result.exit_code == 0, result.output
    with open(outpath) as f:
        d = yaml.safe_load(f)
    assert d["admin"]["endpoint"] == "dns:///localhost:30080"
    assert d["admin"]["insecure"] is True
    assert d["task"]["project"] == "flytesnacks"
    assert d["task"]["domain"] == "development"
    assert d["image"]["builder"] == "local"
    # The devbox resolves its own push registry; no registry should be written or prompted for.
    assert "registry" not in d["image"]


def test_create_config_devbox_explicit_flags_override(runner: CliRunner, tmp_path):
    """Test that explicit flags override the --devbox defaults."""
    outpath = str(tmp_path / "config.yaml")
    result = runner.invoke(
        main,
        [
            "create",
            "config",
            "--devbox",
            "--project",
            "my_project",
            "--domain",
            "staging",
            "-o",
            outpath,
            "--force",
        ],
    )
    assert result.exit_code == 0, result.output
    with open(outpath) as f:
        d = yaml.safe_load(f)
    assert d["admin"]["endpoint"] == "dns:///localhost:30080"
    assert d["admin"]["insecure"] is True
    assert d["task"]["project"] == "my_project"
    assert d["task"]["domain"] == "staging"


def test_create_config_devbox_rejects_explicit_endpoint(runner: CliRunner, tmp_path):
    """Test that --devbox and --endpoint are mutually exclusive."""
    outpath = str(tmp_path / "config.yaml")
    result = runner.invoke(
        main,
        ["create", "config", "--devbox", "--endpoint", "example.com", "-o", outpath, "--force"],
    )
    assert result.exit_code != 0
    # rich_click wraps and colorizes the error panel; strip ANSI codes and newlines before matching.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output).replace("\n", " ")
    assert "--devbox already implies --endpoint" in re.sub(r"\s+", " ", plain)


def test_click_choices_match_the_literal_types():
    """_create.py repeats these Literal values so that loading it does not import their modules."""
    from typing import get_args

    from flyte.artifacts import CardFormat, CardType
    from flyte.cli import _create
    from flyte.remote import SecretTypes

    assert _create.CARD_FORMATS == get_args(CardFormat)
    assert _create.CARD_TYPES == get_args(CardType)
    assert _create.SECRET_TYPES == get_args(SecretTypes)


@pytest.mark.parametrize("args, expected", [([], True), (["--auto-activate"], True), (["--no-auto-activate"], False)])
@patch("flyte.remote.Trigger.create")
@patch("flyte.cli._common.CLIConfig.init")
def test_create_trigger_auto_activate(mock_init, mock_trigger_create, runner: CliRunner, args, expected):
    result = runner.invoke(main, ["create", "trigger", "my_task", "my_trigger", *args])
    assert result.exit_code == 0, result.output
    assert mock_trigger_create.call_args.args[0].auto_activate is expected

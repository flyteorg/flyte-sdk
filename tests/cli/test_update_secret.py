import sys
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner
from connectrpc.code import Code
from connectrpc.errors import ConnectError

from flyte.cli.main import main

_main_module = sys.modules["flyte.cli.main"]


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def cli_config():
    with patch.object(_main_module, "CLIConfig", return_value=Mock(log_level=None)) as m:
        yield m.return_value


@pytest.fixture
def secret_get():
    with patch("flyte.remote.Secret.get", return_value=Mock(type="regular")) as m:
        yield m


@pytest.fixture
def secret_update():
    with patch("flyte.remote.Secret.update") as m:
        yield m


@pytest.mark.parametrize(
    ("args", "project", "domain", "secret_type"),
    [
        ([], "", "", "regular"),
        (["-p", "proj", "-d", "development"], "proj", "development", "regular"),
        (["--type", "regular"], "", "", "regular"),
        (["--type", "image_pull"], "", "", "image_pull"),
    ],
    ids=["org-scope", "specific-scope", "default-secret-type", "image-pull-type"],
)
def test_update_secret_value(runner, cli_config, secret_get, secret_update, args, project, domain, secret_type):
    secret_get.return_value = Mock(type=secret_type)
    result = runner.invoke(main, ["update", "secret", *args, "my_secret", "--value", '{"auths": {}}'])
    assert result.exit_code == 0, result.stderr
    cli_config.init.assert_called_once_with(project, domain)
    secret_get.assert_called_once_with("my_secret")
    secret_update.assert_called_once_with(name="my_secret", value=b'{"auths": {}}', type=secret_type)
    assert "Successfully updated secret my_secret" in result.output


def test_update_secret_from_file(runner, cli_config, secret_get, secret_update, tmp_path):
    path = tmp_path / "secret.txt"
    path.write_bytes(b"blank-secret")
    result = runner.invoke(main, ["update", "secret", "my_secret", "--from-file", str(path)])
    assert result.exit_code == 0, result.stderr
    secret_update.assert_called_once_with(name="my_secret", value=b"blank-secret", type="regular")


def test_update_secret_prompts_without_echo(runner, cli_config, secret_get, secret_update):
    result = runner.invoke(main, ["update", "secret", "my_secret"], input="typed-value\n")
    assert result.exit_code == 0, result.stderr
    secret_update.assert_called_once_with(name="my_secret", value=b"typed-value", type="regular")
    assert "typed-value" not in result.output


def test_update_secret_value_and_file_are_exclusive(runner, cli_config, secret_get, secret_update, tmp_path):
    path = tmp_path / "secret.txt"
    path.write_bytes(b"blank-secret")
    result = runner.invoke(main, ["update", "secret", "my_secret", "--value", "v", "--from-file", str(path)])
    assert result.exit_code == 2
    assert "Illegal usage" in result.stderr
    secret_update.assert_not_called()


@pytest.mark.parametrize(
    ("code", "exit_code", "message"),
    [
        (Code.NOT_FOUND, 2, "Secret not found"),
        (Code.PERMISSION_DENIED, 1, "Permission denied"),
    ],
    ids=["missing", "permission-denied"],
)
def test_update_secret_lookup_error_changes_nothing(
    runner, cli_config, secret_get, secret_update, code, exit_code, message
):
    secret_get.side_effect = ConnectError(code, "lookup failed")
    result = runner.invoke(main, ["update", "secret", "my_secret"])
    assert result.exit_code == exit_code
    assert message in result.stderr
    assert "Enter secret value" not in result.output
    secret_update.assert_not_called()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--value", "not-json"], "Docker config JSON"),
        (["-d", "development", "--value", "{}"], "Project and domain must not be set"),
    ],
    ids=["invalid-json", "scoped"],
)
def test_update_image_pull_secret_is_refused(runner, cli_config, secret_get, secret_update, args, message):
    secret_get.return_value = Mock(type="image_pull")
    result = runner.invoke(main, ["update", "secret", "my_secret", *args])
    assert result.exit_code == 2
    assert message in result.stderr
    secret_update.assert_not_called()

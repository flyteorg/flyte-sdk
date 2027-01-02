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
    ("args", "project", "domain"),
    [
        ([], "", ""),
        (["-p", "proj", "-d", "development"], "proj", "development"),
    ],
    ids=["org-scope", "specific-scope"],
)
def test_update_secret_value(runner, cli_config, secret_get, secret_update, args, project, domain):
    result = runner.invoke(main, ["update", "secret", *args, "my_secret", "--value", "new"])
    assert result.exit_code == 0, result.stderr
    cli_config.init.assert_called_once_with(project, domain)
    secret_get.assert_called_once_with("my_secret")
    secret_update.assert_called_once_with(name="my_secret", value=b"new")
    assert "Successfully updated secret my_secret" in result.output


def test_update_secret_from_file(runner, cli_config, secret_get, secret_update, tmp_path):
    path = tmp_path / "secret.txt"
    path.write_bytes(b"blank-secret")
    result = runner.invoke(main, ["update", "secret", "my_secret", "--from-file", str(path)])
    assert result.exit_code == 0, result.stderr
    secret_update.assert_called_once_with(name="my_secret", value=b"blank-secret")


def test_update_secret_prompts_without_echo(runner, cli_config, secret_get, secret_update):
    result = runner.invoke(main, ["update", "secret", "my_secret"], input="typed-value\n")
    assert result.exit_code == 0, result.stderr
    secret_update.assert_called_once_with(name="my_secret", value=b"typed-value")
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


@pytest.mark.parametrize("args", [[], ["--value", "new"]], ids=["prompt", "value"])
def test_update_secret_rejects_non_regular_type(runner, cli_config, secret_get, secret_update, args):
    secret_get.return_value.type = "image_pull"
    result = runner.invoke(main, ["update", "secret", "my_secret", *args])
    assert result.exit_code == 2
    assert "is of type 'image_pull'" in result.stderr
    assert "Enter secret value" not in result.output
    secret_update.assert_not_called()

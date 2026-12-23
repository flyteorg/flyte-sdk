"""Importing the orchestrator must not register the code sandbox's `sandbox-runtime` environment.

`flyte deploy --all` deploys every loaded environment, so registering it as an import side
effect made deploys build an image for an environment the user never used. Each check runs in
a fresh interpreter because the environment registry is process-global.
"""

import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path


def _loaded_env_names_after(code: str) -> list[str]:
    script = textwrap.dedent(code) + textwrap.dedent(
        """
        from flyte._environment import list_loaded_environments

        print(",".join(e.name for e in list_loaded_environments()))
        """
    )
    # Orchestrator decorators read the function source, so run from a real file, not `-c`.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "script.py"
        path.write_text(script)
        out = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, check=True)
    last_line = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
    return [n for n in last_line.split(",") if n]


def test_orchestrator_import_does_not_register_sandbox_runtime():
    assert "sandbox-runtime" not in _loaded_env_names_after("import flyte.orchestrator")


def test_orchestrator_task_does_not_register_sandbox_runtime():
    names = _loaded_env_names_after(
        """
        import flyte
        import flyte.orchestrator

        env = flyte.TaskEnvironment(name="worker")

        @env.task
        def square(x: int) -> int:
            return x * x

        @flyte.orchestrator.task
        def main(x: int) -> int:
            return square(x)

        @env.orchestrator.task
        def main_in_env(x: int) -> int:
            return square(x)
        """
    )
    assert names == ["worker"]


def test_sandbox_package_import_does_not_register_sandbox_runtime():
    assert "sandbox-runtime" not in _loaded_env_names_after("import flyte.sandbox")


def test_sandbox_environment_still_importable_and_registered_on_use():
    names = _loaded_env_names_after(
        """
        from flyte.sandbox import sandbox_environment

        assert sandbox_environment.name == "sandbox-runtime"
        """
    )
    assert "sandbox-runtime" in names


def test_code_sandbox_exports_resolve_lazily():
    import flyte.sandbox
    from flyte.sandbox import _code_sandbox

    assert flyte.sandbox.create is _code_sandbox.create
    assert flyte.sandbox.ImageConfig is _code_sandbox.ImageConfig
    assert flyte.sandbox.sandbox_environment is _code_sandbox.sandbox_environment

import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path, PurePath
from unittest.mock import patch

import pytest
import pytest_asyncio

from flyte import Secret
from flyte._image import (
    AptPackages,
    Commands,
    Image,
    PipPackages,
    PixiProject,
    PoetryProject,
    PythonWheels,
    Requirements,
    UVProject,
)
from flyte._internal.imagebuild.docker_builder import (
    DOCKER_FILE_UV_BASE_TEMPLATE,
    PIXI_VERSION,
    CopyConfig,
    CopyConfigHandler,
    DockerImageBuilder,
    PipAndRequirementsHandler,
    PixiProjectHandler,
    PoetryProjectHandler,
    PythonWheelHandler,
    UVProjectHandler,
    _get_secret_commands,
)
from flyte._internal.imagebuild.remote_builder import _get_build_secrets_from_image
from flyte._internal.imagebuild.utils import pixi_activation_command


@pytest.mark.integration
@pytest.mark.asyncio
async def test_basic_image():
    img = Image.from_debian_base(registry="localhost:30000", name="test_image", install_flyte=False).with_pip_packages(
        "requests"
    )

    builder = DockerImageBuilder()

    await builder.build_image(img, dry_run=False)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_image_folders_commands():
    img = (
        Image.from_debian_base(registry="localhost:30000", name="img_with_more", install_flyte=False)
        .with_pip_packages("requests")
        .with_source_folder(Path("."), "/root/data/stuff")
        .with_commands(["echo hello world", "echo hello world again"])
    )

    builder = DockerImageBuilder()
    await builder.build_image(img, dry_run=False)


@pytest.mark.skip("TemporaryDirectory.__init__() got an unexpected keyword argument 'delete")
@pytest.mark.asyncio
async def test_doesnt_work_yet():
    default_image = Image.from_debian_base()
    builder = DockerImageBuilder()
    await builder.build_image(default_image, dry_run=False)


@pytest.mark.asyncio
async def test_build_from_dockerfile_wraps_calledprocesserror_as_image_build_error(tmp_path):
    """
    Regression: when `docker buildx build -f Dockerfile` fails (non-zero exit), the raw
    `subprocess.CalledProcessError` previously bubbled out of `_build_from_dockerfile`
    and surfaced in Sentry as an unhandled SDK crash (FLYTE-SDK-34). Wrap as
    `ImageBuildError` so the error is filtered out of Sentry and presented as
    user-facing image-build feedback.
    """
    from flyte.errors import ImageBuildError

    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM scratch\n")

    img = Image.from_dockerfile(file=dockerfile, registry="localhost:30000", name="bad_dockerfile")
    builder = DockerImageBuilder()

    def _raise_called_process(*args, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=args[0] if args else ["docker"])

    with patch.object(DockerImageBuilder, "_resolve_builder_name", return_value="flytex"):
        with patch("flyte._internal.imagebuild.docker_builder.subprocess.run", side_effect=_raise_called_process):
            with pytest.raises(ImageBuildError, match="Failed to build image from"):
                await builder._build_from_dockerfile(img, push=False, wait=True)


@pytest.mark.asyncio
async def test_build_image_wraps_calledprocesserror_as_image_build_error(monkeypatch, tmp_path):
    """
    Regression: when the generated buildx command fails, `_build_image` previously
    wrapped the error as a plain `RuntimeError` (FLYTE-SDK-2R). `RuntimeError` is
    not in the Sentry user-error filter set, so the crash leaked into Sentry as an
    SDK bug. Wrap as `ImageBuildError` so it is filtered.
    """
    from flyte.errors import ImageBuildError

    img = Image.from_debian_base(registry="localhost:30000", name="img_build_fails")
    builder = DockerImageBuilder()

    def _raise_called_process(*args, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=args[0] if args else ["docker"])

    # Patch the subprocess.run used inside _build_image's try-block. _ensure_buildx_builder
    # is also called via _resolve_builder_name, so stub it out so we don't trip its own
    # subprocess.run patching with a CalledProcessError.
    with patch.object(DockerImageBuilder, "_resolve_builder_name", return_value="flytex"):
        with patch("flyte._internal.imagebuild.docker_builder.subprocess.run", side_effect=_raise_called_process):
            with pytest.raises(ImageBuildError, match="Failed to build image"):
                await builder._build_image(img, push=False, wait=True)


@pytest.mark.asyncio
async def test_ensure_buildx_builder_raises_image_build_error_when_docker_missing(monkeypatch):
    """
    Regression: when docker is not installed/in PATH, `subprocess.run(["docker", ...])`
    raises `FileNotFoundError`, which previously bubbled up to Sentry as an unhandled
    SDK crash. The user should instead get an actionable `ImageBuildError` telling
    them docker isn't installed and pointing at the remote builder fallback.
    """
    from flyte.errors import ImageBuildError

    def _raise_filenotfound(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "docker")

    with patch("flyte._internal.imagebuild.docker_builder.subprocess.run", side_effect=_raise_filenotfound):
        with pytest.raises(ImageBuildError, match="Docker is not installed"):
            await DockerImageBuilder._ensure_buildx_builder()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_image_with_secrets(monkeypatch):
    monkeypatch.setenv("FLYTE", "test-value")
    monkeypatch.setenv("GROUP_KEY", "test-value")

    img = (
        Image.from_debian_base(registry="localhost:30000", name="img_with_secrets")
        .with_apt_packages("vim", secret_mounts="flyte")
        .with_pip_packages("requests", secret_mounts=[Secret(group="group", key="key")])
        .with_commands(["echo foobar"], secret_mounts=[Secret(group="group", key="key")])
    )

    builder = DockerImageBuilder()
    await builder.build_image(img)


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("secret_mounts", [["flyte"], [Secret(group="group", key="key")]])
async def test_image_with_secrets_fails_if_secret_missing(secret_mounts):
    base = Image.from_debian_base(registry="localhost:30000", name="img_with_missing_secrets")
    builder = DockerImageBuilder()

    for func in [
        lambda img: img.with_apt_packages("vim", secret_mounts=secret_mounts),
        lambda img: img.with_pip_packages("requests", secret_mounts=secret_mounts),
        lambda img: img.with_commands(["echo foobar"], secret_mounts=secret_mounts),
    ]:
        layered = func(base)
        with pytest.raises(FileNotFoundError, match="Secret not found"):
            await builder.build_image(layered)


@pytest.mark.asyncio
async def test_pip_package_handling(monkeypatch):
    secret_mounts = (Secret("my-secret"), Secret("my-secret2"))
    monkeypatch.setenv("MY_SECRET", "test-value")

    # Create a temporary directory to simulate the context
    with tempfile.TemporaryDirectory() as tmpdir:
        context_path = Path(tmpdir)

        # raw pip packages
        pip_packages = PipPackages(packages=("pkg_a", "pkg_b"), secret_mounts=secret_mounts)
        docker_update = await PipAndRequirementsHandler.handle(
            layer=pip_packages, context_path=context_path, dockerfile=""
        )
        assert "--mount=type=secret" in docker_update
        assert "uv pip install --python $UV_PYTHON pkg_a pkg_b" in docker_update


@pytest.mark.asyncio
async def test_python_wheel_handler_forces_local_wheel_last():
    """The local wheel must be force-installed (--no-index --reinstall) *after* the dependency
    resolution step. If the order is reversed, a full resolve can discard the local wheel in favor
    of a stable PyPI release (e.g. when one of the wheel's deps can't be satisfied, uv backtracks to
    the published version), silently undoing the local install."""
    with tempfile.TemporaryDirectory() as wheel_dir, tempfile.TemporaryDirectory() as tmp_context:
        # The handler copies wheel_dir into the build context, so it needs at least one file.
        (Path(wheel_dir) / "flyte-2.5.2.dev1-py3-none-any.whl").write_text("")
        context_path = Path(tmp_context)

        layer = PythonWheels(wheel_dir=Path(wheel_dir), package_name="flyte")
        docker_update = await PythonWheelHandler.handle(layer=layer, context_path=context_path, dockerfile="")

        # Both install steps target the local wheel via --find-links /dist, and the force step names
        # the package -- never the individual wheel files, which would break the build whenever the
        # dir holds a wheel for another architecture or two versions of the same distribution.
        dep_step = "uv pip install --python $UV_PYTHON --find-links /dist flyte"
        force_step = "uv pip install --python $UV_PYTHON --find-links /dist --no-deps --no-index --reinstall flyte"
        assert dep_step in docker_update
        assert ".whl" not in docker_update
        assert force_step in docker_update

        # The force-install step must come last so nothing re-resolves the package afterwards.
        assert docker_update.index(force_step) > docker_update.index(dep_step)


@pytest.mark.asyncio
async def test_pip_package_handling_with_version_constraints():
    """Package specs containing shell metacharacters (<, >) must be quoted in the generated Dockerfile
    so that the shell does not interpret them as redirection operators."""
    with tempfile.TemporaryDirectory() as tmpdir:
        context_path = Path(tmpdir)

        pip_packages = PipPackages(packages=("apache-airflow<=3.0.0", "requests>=2.0,<3"))
        docker_update = await PipAndRequirementsHandler.handle(
            layer=pip_packages, context_path=context_path, dockerfile=""
        )
        # Each spec with a shell metacharacter must be single-quoted
        assert "'apache-airflow<=3.0.0'" in docker_update
        assert "'requests>=2.0,<3'" in docker_update


@pytest.mark.asyncio
async def test_requirements_handler(monkeypatch):
    secret_mounts = (Secret("my-secret"), Secret("my-secret2"))
    monkeypatch.setenv("MY_SECRET", "test-value")

    # Create a temporary directory to simulate the context
    with tempfile.TemporaryDirectory() as tmp_context:
        context_path = Path(tmp_context)

        with tempfile.TemporaryDirectory() as tmp_user_folder:
            user_folder = Path(tmp_user_folder)
            # create a dummy requirements.txt file
            requirements_file = user_folder / "requirements.txt"
            requirements_file.write_text("pkg_a\npkg_b\n")

            requirements = Requirements(file=requirements_file.absolute(), secret_mounts=secret_mounts)
            docker_update = await PipAndRequirementsHandler.handle(
                layer=requirements, context_path=context_path, dockerfile=""
            )
            assert "--mount=type=secret" in docker_update
            assert "_flyte_abs_context" + str(requirements_file.absolute()) in docker_update


@pytest.mark.asyncio
async def test_copy_config_handler():
    """Test handle method happy path - file exists and gets copied successfully"""
    # Create a temporary directory for context
    with tempfile.TemporaryDirectory() as tmp_context:
        context_path = Path(tmp_context)

        # Create a temporary file that will be copied
        with tempfile.TemporaryDirectory() as tmp_src_dir:
            src_dir = Path(tmp_src_dir)
            test_file = src_dir / "main.py"
            test_file.write_text("print('hello')")

            # Create CopyConfig for the file
            copy_config = CopyConfig(
                src=test_file,
                dst="/app/main.py",
                path_type=0,  # file
            )

            # Test the handle method
            result = await CopyConfigHandler.handle(
                layer=copy_config,
                context_path=context_path,
                dockerfile="FROM python:3.9\n",
                docker_ignore_patterns=[],
            )

            # Should contain COPY command when file is copied
            assert "COPY" in result
            assert "main.py" in result
            assert "/app/main.py" in result
            # Should return dockerfile with COPY command added
            assert result != "FROM python:3.9\n"

            # Verify that the file was actually copied to the correct destination path
            src_absolute = test_file.absolute()
            rel_path = PurePath(*src_absolute.parts[1:])
            expected_dst_path = context_path / "_flyte_abs_context" / rel_path

            # Verify that the file was actually copied to the expected destination
            assert expected_dst_path.exists(), f"File should be copied to {expected_dst_path}"
            assert expected_dst_path.read_text() == "print('hello')", "File content should match"


@pytest.mark.asyncio
async def test_copy_config_handler_skips_dockerignore():
    """Test that handle method skips copying file when it matches various dockerignore patterns"""
    # Create a temporary directory for context
    with tempfile.TemporaryDirectory() as tmp_context:
        context_path = Path(tmp_context)

        # Create a temporary directory structure with both file and folder patterns
        with tempfile.TemporaryDirectory() as src_tmpdir:
            from flyte._internal.imagebuild.docker_builder import CopyConfig

            src_dir = Path(src_tmpdir)

            # Create nested directory structure: src_dir/src/utils/
            cache_dir = src_dir / ".cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / "temp.txt"
            cache_file.write_text("temp")

            # Create files in different locations
            root_file = src_dir / "main.py"
            root_file.write_text("print('hello from root')")
            exclude_file = src_dir / "memo.txt"
            exclude_file.write_text("memo")

            # Mock _get_init_config().root_dir to return src_dir
            with patch("flyte._initialize._get_init_config") as mock_get_config:
                mock_config = mock_get_config.return_value
                mock_config.root_dir = src_dir

                # Test copying the entire directory (path_type=1)
                copy_config = CopyConfig(
                    src=src_dir,
                    dst=".",
                    path_type=1,  # directory
                )

                result = await CopyConfigHandler.handle(
                    layer=copy_config,
                    context_path=context_path,
                    dockerfile="FROM python:3.9\n",
                    docker_ignore_patterns=["*.txt", ".cache"],
                )

                # Should contain COPY command for the directory
                assert "COPY" in result

                # Calculate the expected destination path using the same logic as handle method
                src_absolute = src_dir.absolute()
                rel_path = PurePath(*src_absolute.parts[1:])
                expected_dst_path = context_path / "_flyte_abs_context" / rel_path

                # Verify that the directory was copied and ignored files are excluded
                assert expected_dst_path.exists(), f"Directory should be copied to {expected_dst_path}"
                assert expected_dst_path.is_dir(), "Should be a directory"
                assert (expected_dst_path / "main.py").exists(), "main.py should be included"
                assert not (expected_dst_path / "memo.txt").exists(), "memo.txt should be excluded"
                assert not (expected_dst_path / ".cache").exists(), ".cache directory should be excluded"


@pytest.mark.asyncio
async def test_copy_config_handler_with_dockerignore_layer():
    """Test CopyConfigHandler.handle respects DockerIgnore layer patterns"""
    # Create separate temporary directories for source and context
    with tempfile.TemporaryDirectory() as src_tmpdir:
        with tempfile.TemporaryDirectory() as context_tmpdir:
            src_dir = Path(src_tmpdir)
            context_path = Path(context_tmpdir)

            # Create test directory structure
            cache_dir = src_dir / ".cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / "temp.txt"
            cache_file.write_text("temp")

            root_file = src_dir / "main.py"
            root_file.write_text("print('hello from root')")
            exclude_file = src_dir / "memo.txt"
            exclude_file.write_text("memo")

            # Mock _get_init_config().root_dir to return src_dir
            with patch("flyte._initialize._get_init_config") as mock_get_config:
                mock_config = mock_get_config.return_value
                mock_config.root_dir = src_dir

                # Create CopyConfig with DockerIgnore layer
                copy_config = CopyConfig(
                    src=src_dir,
                    dst=".",
                    path_type=1,  # directory
                )

                result = await CopyConfigHandler.handle(
                    layer=copy_config,
                    context_path=context_path,
                    dockerfile="FROM python:3.9\n",
                    docker_ignore_patterns=["*.txt", ".cache"],
                )

                # Verify COPY command exists
                assert "COPY" in result

                # Calculate expected destination path
                src_absolute = src_dir.absolute()
                rel_path = PurePath(*src_absolute.parts[1:])
                expected_dst_path = context_path / "_flyte_abs_context" / rel_path

                # Verify directory copy results and file exclusions
                assert expected_dst_path.exists(), f"Directory should be copied to {expected_dst_path}"
                assert expected_dst_path.is_dir(), "Should be a directory"
                assert (expected_dst_path / "main.py").exists(), "main.py should be included"
                assert not (expected_dst_path / "memo.txt").exists(), "memo.txt should be excluded"
                assert not (expected_dst_path / ".cache").exists(), ".cache directory should be excluded"


@pytest.mark.asyncio
async def test_poetry_handler_without_project_install():
    with tempfile.TemporaryDirectory() as tmp_context:
        context_path = Path(tmp_context)

        with tempfile.TemporaryDirectory() as tmp_user_folder:
            user_folder = Path(tmp_user_folder)
            pyproject_file = user_folder / "pyproject.toml"
            pyproject_file.write_text("[tool.poetry]\nname = 'test-project'")

            poetry_lock_file = user_folder / "poetry.lock"
            poetry_lock_file.write_text("[[package]]\nname = 'requests'\nversion = '2.28.0'")

            poetry_project = PoetryProject(
                pyproject=pyproject_file.absolute(),
                poetry_lock=poetry_lock_file.absolute(),
                extra_args="--no-root",
                secret_mounts=None,
            )

            initial_dockerfile = "FROM python:3.9\n"
            result = await PoetryProjectHandler.handle(
                layer=poetry_project,
                context_path=context_path,
                dockerfile=initial_dockerfile,
                docker_ignore_patterns=[],
            )

            assert "RUN --mount=type=cache,sharing=locked,mode=0777,target=/root/.cache/uv,id=uv" in result
            assert "RUN --mount=type=cache,sharing=locked,mode=0777,target=/tmp/poetry_cache,id=poetry" in result
            assert "--mount=type=bind,target=poetry.lock,src=" in result
            assert "--mount=type=bind,target=pyproject.toml,src=" in result
            assert "uv pip install poetry" in result
            assert "ENV POETRY_CACHE_DIR=/tmp/poetry_cache" in result
            assert "POETRY_VIRTUALENVS_IN_PROJECT=true" in result
            assert "poetry install --no-root" in result


@pytest.mark.asyncio
async def test_poetry_handler_with_project_install():
    with tempfile.TemporaryDirectory() as tmp_context:
        context_path = Path(tmp_context)

        with tempfile.TemporaryDirectory() as tmp_user_folder:
            user_folder = Path(tmp_user_folder)
            pyproject_file = user_folder / "pyproject.toml"
            pyproject_file.write_text("[tool.poetry]\nname = 'test-project'")
            poetry_lock_file = user_folder / "poetry.lock"
            poetry_lock_file.write_text("[[package]]\nname = 'requests'\nversion = '2.28.0'")

            # Create PoetryProject without --no-root flag
            poetry_project = PoetryProject(pyproject=pyproject_file.absolute(), poetry_lock=poetry_lock_file)

            cache_dir = user_folder / ".cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / "temp.txt"
            cache_file.write_text("temp")
            exclude_file = user_folder / "memo.txt"
            exclude_file.write_text("memo")
            # Create a file that should be included
            (user_folder / "main.py").write_text("print('hello')")

            initial_dockerfile = "FROM python:3.9\n"
            result = await PoetryProjectHandler.handle(
                layer=poetry_project,
                context_path=context_path,
                dockerfile=initial_dockerfile,
                docker_ignore_patterns=["*.txt", ".cache", "pyproject.toml", "*.toml", "poetry.lock", "*.lock"],
            )

            assert result.startswith(initial_dockerfile)

            assert "RUN --mount=type=cache,sharing=locked,mode=0777,target=/root/.cache/uv,id=uv" in result
            assert "RUN --mount=type=cache,sharing=locked,mode=0777,target=/tmp/poetry_cache,id=poetry" in result
            assert "uv pip install poetry" in result
            assert "ENV POETRY_CACHE_DIR=/tmp/poetry_cache" in result
            assert "POETRY_VIRTUALENVS_IN_PROJECT=true" in result

            # Calculate expected destination path
            src_absolute = user_folder.absolute()
            rel_path = PurePath(*src_absolute.parts[1:])
            expected_dst_path = context_path / "_flyte_abs_context" / rel_path

            # Verify directory copy results and file exclusions
            assert expected_dst_path.exists(), f"Directory should be copied to {expected_dst_path}"
            assert expected_dst_path.is_dir(), "Should be a directory"
            assert (expected_dst_path / "pyproject.toml").exists(), "pyproject.toml should be included"
            assert (expected_dst_path / "poetry.lock").exists(), "poetry.lock should be included"
            assert not (expected_dst_path / "memo.txt").exists(), "memo.txt should be excluded"
            assert not (expected_dst_path / ".cache").exists(), ".cache directory should be excluded"


@pytest.mark.asyncio
async def test_uvproject_handler_with_project_install():
    with tempfile.TemporaryDirectory() as tmp_context:
        context_path = Path(tmp_context)

        with tempfile.TemporaryDirectory() as tmp_user_folder:
            user_folder = Path(tmp_user_folder)
            pyproject_file = user_folder / "pyproject.toml"
            pyproject_file.write_text("[project]\nname = 'test-project'\nversion='0.1.0'")
            uv_lock_file = user_folder / "uv.lock"
            uv_lock_file.write_text("lock content")

            # Create UVProject installing the whole project
            from flyte._image import UVProject

            uv_project = UVProject(
                pyproject=pyproject_file.absolute(),
                uvlock=uv_lock_file.absolute(),
                project_install_mode="install_project",
            )

            cache_dir = user_folder / ".cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "temp.txt").write_text("temp")
            (user_folder / "memo.txt").write_text("memo")
            (user_folder / "main.py").write_text("print('hello')")

            initial_dockerfile = "FROM python:3.9\n"
            result = await UVProjectHandler.handle(
                layer=uv_project,
                context_path=context_path,
                dockerfile=initial_dockerfile,
                docker_ignore_patterns=["*.txt", ".cache", "pyproject.toml", "*.toml", "uv.lock", "*.lock"],
            )

            assert result.startswith(initial_dockerfile)
            assert "RUN --mount=type=cache,sharing=locked,mode=0777,target=/root/.cache/uv,id=uv" in result
            assert "uv sync" in result

            # Calculate expected destination path
            src_absolute = user_folder.absolute()
            rel_path = PurePath(*src_absolute.parts[1:])
            expected_dst_path = context_path / "_flyte_abs_context" / rel_path

            # Verify directory copy results and file exclusions
            assert expected_dst_path.exists(), f"Directory should be copied to {expected_dst_path}"
            assert expected_dst_path.is_dir(), "Should be a directory"
            assert (expected_dst_path / "main.py").exists(), "main.py should be included"
            assert (expected_dst_path / "pyproject.toml").exists(), "pyproject.toml should be included"
            assert (expected_dst_path / "uv.lock").exists(), "uv.lock should be included"
            assert not (expected_dst_path / "memo.txt").exists(), "memo.txt should be excluded"
            assert not (expected_dst_path / ".cache").exists(), ".cache directory should be excluded"


@pytest_asyncio.fixture
async def uv_project_with_editable(tmp_path: Path):
    """An empty uv project with a single editable dependency"""

    async def _uv(cmd: list[str], cwd: Path):
        return await asyncio.to_thread(
            subprocess.run, ["uv", *cmd], cwd=str(cwd), capture_output=True, text=True, check=True
        )

    project_root = tmp_path / "project"
    project_root.mkdir(parents=True)
    # Create a main project
    await _uv(["init", "--lib"], project_root)
    # Create an editable dependency
    dep_folder = project_root / "libs" / "editable_dep"
    dep_folder.mkdir(parents=True)
    # Create an editable dependency project and add it to the main project
    await _uv(["init", "--lib"], dep_folder)
    await _uv(["add", "--editable", "./libs/editable_dep", "--no-sync"], project_root)
    # Generate a lock file for the main project
    await _uv(["lock"], project_root)
    yield project_root, dep_folder


@pytest.mark.asyncio
async def test_uvproject_handler_includes_editable_mounts_in_dependencies_only_mode(uv_project_with_editable):
    with tempfile.TemporaryDirectory() as tmp_context:
        context_path = Path(tmp_context)

        project_root, dep_folder = uv_project_with_editable
        pyproject_file = project_root / "pyproject.toml"
        uv_lock_file = project_root / "uv.lock"

        uv_project = UVProject(
            pyproject=pyproject_file.absolute(),
            uvlock=uv_lock_file.absolute(),
            project_install_mode="dependencies_only",
        )

        initial_dockerfile = "FROM python:3.9\n"
        result = await UVProjectHandler.handle(
            layer=uv_project,
            context_path=context_path,
            dockerfile=initial_dockerfile,
            docker_ignore_patterns=[],
        )
        expected_dep_in_context = "_flyte_abs_context" + str(dep_folder)
        expected_dep_in_container = dep_folder.relative_to(project_root)
        expected_mount = f"--mount=type=bind,src={expected_dep_in_context},target={expected_dep_in_container}"
        assert expected_mount in result


@pytest.mark.asyncio
async def test_uvproject_handler_without_uvlock():
    """Test that UVProjectHandler works correctly when uvlock is None."""
    with tempfile.TemporaryDirectory() as tmp_context, tempfile.TemporaryDirectory() as tmp_user:
        context_path = Path(tmp_context)
        user_folder = Path(tmp_user)

        # Create a pyproject.toml but no uv.lock file
        pyproject_file = user_folder / "pyproject.toml"
        pyproject_file.write_text("[project]\nname = 'test-project'\nversion='0.1.0'")

        # Create UVProject without uvlock
        uv_project = UVProject(
            pyproject=pyproject_file.absolute(),
            uvlock=None,
            project_install_mode="dependencies_only",
        )

        initial_dockerfile = "FROM python:3.9\n"
        result = await UVProjectHandler.handle(
            layer=uv_project,
            context_path=context_path,
            dockerfile=initial_dockerfile,
            docker_ignore_patterns=[],
        )

        # Verify the dockerfile is generated correctly
        assert result.startswith(initial_dockerfile)
        assert "RUN --mount=type=cache,sharing=locked,mode=0777,target=/root/.cache/uv,id=uv" in result
        assert "uv sync" in result
        # Verify that uvlock mount is NOT present
        assert "--mount=type=bind,target=uv.lock" not in result
        # Verify pyproject mount IS present
        assert "--mount=type=bind,target=pyproject.toml" in result


@pytest.mark.asyncio
async def test_pixi_handler_dependencies_only():
    with tempfile.TemporaryDirectory() as tmp_context, tempfile.TemporaryDirectory() as tmp_user:
        context_path = Path(tmp_context)
        user_folder = Path(tmp_user)

        manifest = user_folder / "pixi.toml"
        manifest.write_text("[project]\nname = 'test-project'")
        pixi_lock = user_folder / "pixi.lock"
        pixi_lock.write_text("version: 6")

        pixi_project = PixiProject(manifest=manifest.absolute(), pixi_lock=pixi_lock.absolute())

        initial_dockerfile = "FROM python:3.12\n"
        result = await PixiProjectHandler.handle(
            layer=pixi_project,
            context_path=context_path,
            dockerfile=initial_dockerfile,
            docker_ignore_patterns=[],
        )

        assert result.startswith(initial_dockerfile)
        # The pinned pixi binary is copied out of the official pixi image
        assert f"COPY --from=ghcr.io/prefix-dev/pixi:{PIXI_VERSION} /usr/local/bin/pixi /usr/local/bin/pixi" in result
        # Only the manifest and lock file are copied into the image
        assert " /opt/pixi-project/pixi.toml" in result
        assert " /opt/pixi-project/pixi.lock" in result
        assert "--mount=type=cache,sharing=locked,mode=0777,target=/root/.cache/rattler,id=pixi" in result
        assert "pixi install --manifest-path /opt/pixi-project/pixi.toml" in result
        # A lock file means a reproducible install
        assert "--environment default --locked" in result
        # The pixi environment becomes the runtime env for the entrypoint and later uv/pip layers
        assert "VIRTUAL_ENV=/opt/pixi-project/.pixi/envs/default" in result
        assert "UV_PYTHON=/opt/pixi-project/.pixi/envs/default/bin/python" in result
        assert "PIXI_PROJECT_MANIFEST=/opt/pixi-project/pixi.toml" in result
        assert "PATH=/opt/flyte-pixi/bin:/opt/pixi-project/.pixi/envs/default/bin:$PATH" in result
        activation = pixi_activation_command("pixi", "/opt/pixi-project/pixi.toml", "default")
        assert f"\nRUN {activation}\n" in result


@pytest.mark.asyncio
async def test_pixi_handler_without_lock():
    """Without a pixi.lock, the environment is resolved at build time (no --locked)."""
    with tempfile.TemporaryDirectory() as tmp_context, tempfile.TemporaryDirectory() as tmp_user:
        context_path = Path(tmp_context)
        user_folder = Path(tmp_user)

        manifest = user_folder / "pixi.toml"
        manifest.write_text("[project]\nname = 'test-project'")

        pixi_project = PixiProject(manifest=manifest.absolute(), pixi_lock=None)

        initial_dockerfile = "FROM python:3.12\n"
        result = await PixiProjectHandler.handle(
            layer=pixi_project,
            context_path=context_path,
            dockerfile=initial_dockerfile,
            docker_ignore_patterns=[],
        )

        assert "pixi install --manifest-path /opt/pixi-project/pixi.toml" in result
        assert "--locked" not in result
        assert "/opt/pixi-project/pixi.lock" not in result


@pytest.mark.asyncio
async def test_pixi_handler_named_environment_and_extra_args():
    with tempfile.TemporaryDirectory() as tmp_context, tempfile.TemporaryDirectory() as tmp_user:
        context_path = Path(tmp_context)
        user_folder = Path(tmp_user)

        manifest = user_folder / "pixi.toml"
        manifest.write_text("[project]\nname = 'test-project'")

        pixi_project = PixiProject(manifest=manifest.absolute(), environment="prod", extra_args="--verbose")

        initial_dockerfile = "FROM python:3.12\n"
        result = await PixiProjectHandler.handle(
            layer=pixi_project,
            context_path=context_path,
            dockerfile=initial_dockerfile,
            docker_ignore_patterns=[],
        )

        assert "--environment prod --verbose" in result
        assert "VIRTUAL_ENV=/opt/pixi-project/.pixi/envs/prod" in result
        assert "PATH=/opt/flyte-pixi/bin:/opt/pixi-project/.pixi/envs/prod/bin:$PATH" in result
        assert pixi_activation_command("pixi", "/opt/pixi-project/pixi.toml", "prod") in result


@pytest.mark.asyncio
async def test_pixi_handler_frozen_extra_args_suppress_locked():
    """A user-supplied --frozen replaces the default --locked (mutually exclusive pixi flags),
    so manifests with editable path deps absent from the context can install with --skip."""
    with tempfile.TemporaryDirectory() as tmp_context, tempfile.TemporaryDirectory() as tmp_user:
        context_path = Path(tmp_context)
        user_folder = Path(tmp_user)

        manifest = user_folder / "pixi.toml"
        manifest.write_text("[project]\nname = 'test-project'")
        pixi_lock = user_folder / "pixi.lock"
        pixi_lock.write_text("version: 6")

        pixi_project = PixiProject(
            manifest=manifest.absolute(),
            pixi_lock=pixi_lock.absolute(),
            extra_args="--frozen --skip my-pkg",
        )

        result = await PixiProjectHandler.handle(
            layer=pixi_project,
            context_path=context_path,
            dockerfile="FROM python:3.12\n",
            docker_ignore_patterns=[],
        )

        assert "--locked" not in result
        assert "--environment default --frozen --skip my-pkg" in result
        # The lock file is still copied and honoured by --frozen.
        assert " /opt/pixi-project/pixi.lock" in result


@pytest.mark.asyncio
async def test_pixi_handler_with_project_install():
    """install_project mode copies the whole project directory, but the manifest and
    lock file survive .dockerignore exclusions."""
    with tempfile.TemporaryDirectory() as tmp_context, tempfile.TemporaryDirectory() as tmp_user:
        context_path = Path(tmp_context)
        user_folder = Path(tmp_user)

        # A pyproject.toml-based pixi project that installs the project itself
        manifest = user_folder / "pyproject.toml"
        manifest.write_text("[project]\nname = 'test-project'\nversion='0.1.0'\n[tool.pixi.workspace]")
        pixi_lock = user_folder / "pixi.lock"
        pixi_lock.write_text("version: 6")
        (user_folder / "main.py").write_text("print('hello')")
        (user_folder / "memo.txt").write_text("memo")

        pixi_project = PixiProject(
            manifest=manifest.absolute(),
            pixi_lock=pixi_lock.absolute(),
            project_install_mode="install_project",
        )

        initial_dockerfile = "FROM python:3.12\n"
        result = await PixiProjectHandler.handle(
            layer=pixi_project,
            context_path=context_path,
            dockerfile=initial_dockerfile,
            docker_ignore_patterns=["*.txt", "pyproject.toml", "*.toml", "pixi.lock", "*.lock"],
        )

        assert "pixi install --manifest-path /opt/pixi-project/pyproject.toml" in result
        assert "--environment default --locked" in result
        assert "PIXI_PROJECT_MANIFEST=/opt/pixi-project/pyproject.toml" in result

        # Calculate expected destination path
        src_absolute = user_folder.absolute()
        rel_path = PurePath(*src_absolute.parts[1:])
        expected_dst_path = context_path / "_flyte_abs_context" / rel_path

        assert f"COPY {expected_dst_path.relative_to(context_path)} /opt/pixi-project" in result
        assert expected_dst_path.is_dir(), "Project directory should be copied into the context"
        assert (expected_dst_path / "main.py").exists(), "main.py should be included"
        assert (expected_dst_path / "pyproject.toml").exists(), "the manifest should survive dockerignore"
        assert (expected_dst_path / "pixi.lock").exists(), "pixi.lock should survive dockerignore"
        assert not (expected_dst_path / "memo.txt").exists(), "memo.txt should be excluded"


def test_pixi_project_lowers_to_primitive_layers():
    """The imagebuilder IDL has no pixi layer; PixiProject is lowered into apt / copy /
    commands / env primitives that both builders' IDL understands."""
    from flyte._image import Env
    from flyte._internal.imagebuild.utils import pixi_project_to_primitive_layers

    with tempfile.TemporaryDirectory() as tmp_user:
        user_folder = Path(tmp_user)
        manifest = user_folder / "pixi.toml"
        manifest.write_text("[project]\nname = 'test-project'")
        pixi_lock = user_folder / "pixi.lock"
        pixi_lock.write_text("version: 6")

        layer = PixiProject(manifest=manifest.absolute(), pixi_lock=pixi_lock.absolute())
        lowered = pixi_project_to_primitive_layers(layer)

        apt = [lyr for lyr in lowered if isinstance(lyr, AptPackages)]
        commands = [cmd for lyr in lowered if isinstance(lyr, Commands) for cmd in lyr.commands]
        copies = [lyr for lyr in lowered if isinstance(lyr, CopyConfig)]
        envs = dict(kv for lyr in lowered if isinstance(lyr, Env) for kv in lyr.env_vars)

        assert "curl" in apt[0].packages
        assert any(f"PIXI_VERSION=v{PIXI_VERSION}" in cmd for cmd in commands)
        install_cmd = next(cmd for cmd in commands if "pixi install" in cmd)
        assert "--manifest-path /opt/pixi-project/pixi.toml" in install_cmd
        assert "--environment default" in install_cmd
        assert "--locked" in install_cmd
        assert {c.dst for c in copies} == {"/opt/pixi-project/pixi.toml", "/opt/pixi-project/pixi.lock"}
        assert envs["VIRTUAL_ENV"] == "/opt/pixi-project/.pixi/envs/default"
        assert envs["UV_PYTHON"] == "/opt/pixi-project/.pixi/envs/default/bin/python"
        assert envs["PATH"].startswith("/opt/flyte-pixi/bin:/opt/pixi-project/.pixi/envs/default/bin:")
        activation = pixi_activation_command("/opt/pixi/bin/pixi", "/opt/pixi-project/pixi.toml", "default")
        assert commands.index(activation) == commands.index(install_cmd) + 1


@pytest.mark.skipif(sys.platform == "win32", reason="runs the image's shell commands")
@pytest.mark.parametrize("command", ["a0", "fserve"])
def test_pixi_activation_runs_before_the_container_command(tmp_path, command):
    """Runs the generated build command and launcher, with a stub standing in for `pixi shell-hook`."""
    env_bin = tmp_path / "pixi-project/.pixi/envs/default/bin"
    env_bin.mkdir(parents=True)
    script = tmp_path / "activate.d.sh"
    script.write_text('export PROJ_DATA="/share/proj" SCRIPT_ARGS="$#"\n')
    pixi = tmp_path / "pixi"
    pixi.write_text(f"#!/bin/sh\necho 'export PATH=\"/build/only\"'\necho '. \"{script}\"'\n")
    real = env_bin / command
    real.write_text('#!/bin/sh\nprintf "%s\\n" "$PROJ_DATA" "$SCRIPT_ARGS" "$PATH" "$@"\nexit 7\n')
    pixi.chmod(0o755)
    real.chmod(0o755)

    def in_tmp(text: str) -> str:
        return text.replace("/opt/", f"{tmp_path}/")

    build = in_tmp(pixi_activation_command("pixi", "/opt/pixi-project/pixi.toml", "default"))
    subprocess.run(["sh", "-c", build], check=True, env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"})

    path = f"{env_bin}:/set/at/runtime:{os.environ['PATH']}"
    result = subprocess.run(
        [str(tmp_path / "flyte-pixi/bin" / command), "--name", "two words"],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": f"{tmp_path}/flyte-pixi/bin:{path}"},
    )

    assert result.returncode == 7, result.stderr
    assert result.stdout.splitlines() == ["/share/proj", "0", f"{env_bin}:{path}", "--name", "two words"]


def test_pixi_project_lowers_frozen_extra_args_suppress_locked():
    """The primitive-layer lowering honours a user-supplied --frozen the same way the
    docker builder does."""
    from flyte._internal.imagebuild.utils import pixi_project_to_primitive_layers

    with tempfile.TemporaryDirectory() as tmp_user:
        user_folder = Path(tmp_user)
        manifest = user_folder / "pixi.toml"
        manifest.write_text("[project]\nname = 'test-project'")
        pixi_lock = user_folder / "pixi.lock"
        pixi_lock.write_text("version: 6")

        layer = PixiProject(
            manifest=manifest.absolute(),
            pixi_lock=pixi_lock.absolute(),
            extra_args="--frozen --skip my-pkg",
        )
        lowered = pixi_project_to_primitive_layers(layer)

        commands = [cmd for lyr in lowered if isinstance(lyr, Commands) for cmd in lyr.commands]
        install_cmd = next(cmd for cmd in commands if "pixi install" in cmd)
        assert "--locked" not in install_cmd
        assert "--frozen --skip my-pkg" in install_cmd


def test_remote_builder_layers_proto_for_pixi_project():
    """_get_layers_proto expands a PixiProject into IDL-supported layers instead of
    silently skipping it."""
    from flyte._internal.imagebuild.remote_builder import _get_layers_proto

    with tempfile.TemporaryDirectory() as tmp_context, tempfile.TemporaryDirectory() as tmp_user:
        manifest = Path(tmp_user) / "pixi.toml"
        manifest.write_text("[project]\nname = 'test-project'")

        img = Image.from_debian_base(registry="localhost", name="test-image").with_pixi_project(
            manifest_file=manifest,
        )

        spec = _get_layers_proto(img, Path(tmp_context))
        all_commands = [cmd for lyr in spec.layers for cmd in lyr.commands.cmd]
        assert any("pixi install" in cmd for cmd in all_commands)
        env_layers = [lyr.env.env_variables for lyr in spec.layers if lyr.WhichOneof("layer") == "env"]
        assert any(env.get("VIRTUAL_ENV") == "/opt/pixi-project/.pixi/envs/default" for env in env_layers)
        copy_dsts = {lyr.copy_config.dst for lyr in spec.layers if lyr.WhichOneof("layer") == "copy_config"}
        assert "/opt/pixi-project/pixi.toml" in copy_dsts


def test_get_secret_commands_deduplicates_secrets(monkeypatch):
    """Test that _get_secret_commands does not add duplicate secrets."""
    monkeypatch.setenv("GITHUB_TOKEN", "test-value")

    # Create layers with the same secret used multiple times
    same_secret = Secret(key="github_token")
    layers = (
        AptPackages(packages=("git", "vim"), secret_mounts=(same_secret,)),
        PipPackages(packages=("requests",), secret_mounts=(same_secret,)),
        Commands(commands=("echo hello",), secret_mounts=(same_secret,)),
    )

    commands = _get_secret_commands(layers)

    # Count how many times the secret appears in commands
    secret_count = sum(1 for cmd in commands if cmd == "--secret")
    assert secret_count == 1, f"Expected 1 secret, got {secret_count}. Commands: {commands}"


def test_get_secret_commands_allows_different_secrets(monkeypatch):
    """Test that _get_secret_commands allows different secrets."""
    monkeypatch.setenv("SECRET_A", "value-a")
    monkeypatch.setenv("SECRET_B", "value-b")

    secret_a = Secret(key="secret_a")
    secret_b = Secret(key="secret_b")
    layers = (
        AptPackages(packages=("git",), secret_mounts=(secret_a,)),
        PipPackages(packages=("requests",), secret_mounts=(secret_b,)),
    )

    commands = _get_secret_commands(layers)

    # Should have 2 different secrets
    secret_count = sum(1 for cmd in commands if cmd == "--secret")
    assert secret_count == 2, f"Expected 2 secrets, got {secret_count}. Commands: {commands}"


def test_get_secret_commands_deduplicates_string_secrets(monkeypatch):
    """Test that _get_secret_commands deduplicates string-based secrets."""
    monkeypatch.setenv("MY_TOKEN", "test-value")

    layers = (
        AptPackages(packages=("git",), secret_mounts=("my_token",)),
        PipPackages(packages=("requests",), secret_mounts=("my_token",)),
    )

    commands = _get_secret_commands(layers)

    secret_count = sum(1 for cmd in commands if cmd == "--secret")
    assert secret_count == 1, f"Expected 1 secret, got {secret_count}. Commands: {commands}"


def test_get_secret_commands_deduplicates_with_group(monkeypatch):
    """Test that _get_secret_commands deduplicates secrets with the same group and key."""
    monkeypatch.setenv("MYGROUP_MYKEY", "test-value")

    same_secret = Secret(group="mygroup", key="mykey")
    layers = (
        AptPackages(packages=("git",), secret_mounts=(same_secret,)),
        PipPackages(packages=("requests",), secret_mounts=(same_secret,)),
    )

    commands = _get_secret_commands(layers)

    secret_count = sum(1 for cmd in commands if cmd == "--secret")
    assert secret_count == 1, f"Expected 1 secret, got {secret_count}. Commands: {commands}"


def test_get_build_secrets_from_image_deduplicates_secrets():
    """Test that _get_build_secrets_from_image does not add duplicate secrets."""
    same_secret = Secret(key="github_token")

    image = (
        Image.from_debian_base(registry="localhost:30000", name="test", install_flyte=False)
        .with_apt_packages("git", "vim", secret_mounts=same_secret)
        .with_pip_packages("requests", secret_mounts=same_secret)
        .with_commands(["echo hello"], secret_mounts=same_secret)
    )

    secrets = _get_build_secrets_from_image(image)

    # Should only have 1 secret, not 3
    assert len(secrets) == 1, f"Expected 1 secret, got {len(secrets)}. Secrets: {secrets}"
    assert secrets[0].key == "github_token"


def test_get_build_secrets_from_image_allows_different_secrets():
    """Test that _get_build_secrets_from_image allows different secrets."""
    secret_a = Secret(key="secret_a")
    secret_b = Secret(key="secret_b")

    image = (
        Image.from_debian_base(registry="localhost:30000", name="test", install_flyte=False)
        .with_apt_packages("git", secret_mounts=secret_a)
        .with_pip_packages("requests", secret_mounts=secret_b)
    )

    secrets = _get_build_secrets_from_image(image)

    assert len(secrets) == 2, f"Expected 2 secrets, got {len(secrets)}. Secrets: {secrets}"
    keys = {s.key for s in secrets}
    assert keys == {"secret_a", "secret_b"}


def test_get_build_secrets_from_image_deduplicates_string_secrets():
    """Test that _get_build_secrets_from_image deduplicates string-based secrets."""
    image = (
        Image.from_debian_base(registry="localhost:30000", name="test", install_flyte=False)
        .with_apt_packages("git", secret_mounts="my_token")
        .with_pip_packages("requests", secret_mounts="my_token")
    )

    secrets = _get_build_secrets_from_image(image)

    assert len(secrets) == 1, f"Expected 1 secret, got {len(secrets)}. Secrets: {secrets}"
    assert secrets[0].key == "my_token"


def test_get_build_secrets_from_image_deduplicates_with_group():
    """Test that _get_build_secrets_from_image deduplicates secrets with the same group and key."""
    same_secret = Secret(group="mygroup", key="mykey")

    image = (
        Image.from_debian_base(registry="localhost:30000", name="test", install_flyte=False)
        .with_apt_packages("git", secret_mounts=same_secret)
        .with_pip_packages("requests", secret_mounts=same_secret)
    )

    secrets = _get_build_secrets_from_image(image)

    assert len(secrets) == 1, f"Expected 1 secret, got {len(secrets)}. Secrets: {secrets}"
    assert secrets[0].key == "mykey"
    assert secrets[0].group == "mygroup"


def test_uv_base_template_default_venv():
    """When base image has no UV_PYTHON, the template should default to /opt/venv and create a venv."""
    dockerfile = DOCKER_FILE_UV_BASE_TEMPLATE.substitute(
        BASE_IMAGE="python:3.12-slim",
        PYTHON_VERSION="3.12",
    )

    # Should declare default paths via ARG
    assert "ARG VIRTUALENV=/opt/venv" in dockerfile
    assert "ARG UV_PYTHON=$VIRTUALENV/bin/python" in dockerfile

    # Should set ENV from ARGs
    assert "VIRTUALENV=$VIRTUALENV" in dockerfile
    assert "UV_PYTHON=$UV_PYTHON" in dockerfile

    # Should conditionally create venv only if UV_PYTHON binary doesn't exist
    assert 'if [ ! -f "$UV_PYTHON" ]' in dockerfile
    assert "uv venv $VIRTUALENV --python=3.12" in dockerfile

    # Should add VIRTUALENV/bin to PATH
    assert 'PATH="$VIRTUALENV/bin:$PATH"' in dockerfile


def test_uv_base_template_preserves_existing_uv_python():
    """When base image has UV_PYTHON set, the template should preserve it and skip venv creation."""
    dockerfile = DOCKER_FILE_UV_BASE_TEMPLATE.substitute(
        BASE_IMAGE="my-custom-image:latest",
        PYTHON_VERSION="3.12",
    )

    # UV_PYTHON ARG defaults to $VIRTUALENV/bin/python but can be overridden by base image
    assert "ARG UV_PYTHON=$VIRTUALENV/bin/python" in dockerfile

    # The conditional block skips venv creation when UV_PYTHON binary already exists
    assert 'if [ ! -f "$UV_PYTHON" ]' in dockerfile

    # PATH includes VIRTUALENV/bin
    assert 'PATH="$VIRTUALENV/bin:$PATH"' in dockerfile


@pytest.mark.asyncio
async def test_ensure_buildx_builder_creates_with_host_network():
    """When creating a new buildx builder, it should use --driver-opt network=host."""
    calls = []

    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        result = subprocess.CompletedProcess(cmd, 0)
        # For 'docker buildx ls', return output without the builder name
        if cmd == ["docker", "buildx", "ls"]:
            result.stdout = "default"
            result.stderr = ""
        return result

    with patch(
        "flyte._internal.imagebuild.docker_builder.run_sync_in_thread", side_effect=lambda fn, *a, **kw: fn(*a, **kw)
    ):
        with patch("subprocess.run", side_effect=mock_run):
            await DockerImageBuilder._ensure_buildx_builder()

    # Find the create command
    create_cmds = [c for c in calls if "create" in c]
    assert len(create_cmds) == 1
    create_cmd = create_cmds[0]
    assert "--driver-opt" in create_cmd
    assert "network=host" in create_cmd


@pytest.mark.asyncio
async def test_ensure_buildx_builder_skips_when_network_host_present():
    """When the builder already exists with network=host, it should not recreate."""
    calls = []

    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        result = subprocess.CompletedProcess(cmd, 0)
        if cmd == ["docker", "buildx", "ls"]:
            result.stdout = f"default\n{DockerImageBuilder._builder_name}  docker-container"
            result.stderr = ""
        elif "inspect" in cmd:
            result.stdout = (
                f"Name:          {DockerImageBuilder._builder_name}\n"
                "Driver:        docker-container\n"
                "Nodes:\n"
                'Driver Options: network="host"\n'
            )
            result.stderr = ""
        return result

    with patch(
        "flyte._internal.imagebuild.docker_builder.run_sync_in_thread", side_effect=lambda fn, *a, **kw: fn(*a, **kw)
    ):
        with patch("subprocess.run", side_effect=mock_run):
            await DockerImageBuilder._ensure_buildx_builder()

    # Should NOT have called create or rm
    assert not any("create" in c for c in calls)
    assert not any("rm" in c for c in calls)


@pytest.mark.asyncio
async def test_ensure_buildx_builder_recreates_when_network_host_missing():
    """When the builder exists but is missing network=host, it should be removed and recreated."""
    calls = []

    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        result = subprocess.CompletedProcess(cmd, 0)
        if cmd == ["docker", "buildx", "ls"]:
            result.stdout = f"default\n{DockerImageBuilder._builder_name}  docker-container"
            result.stderr = ""
        elif "inspect" in cmd:
            result.stdout = (
                f"Name:          {DockerImageBuilder._builder_name}\n"
                "Driver:        docker-container\n"
                "Nodes:\n"
                "Driver Options: <none>\n"
            )
            result.stderr = ""
        return result

    with patch(
        "flyte._internal.imagebuild.docker_builder.run_sync_in_thread", side_effect=lambda fn, *a, **kw: fn(*a, **kw)
    ):
        with patch("subprocess.run", side_effect=mock_run):
            await DockerImageBuilder._ensure_buildx_builder()

    # Should have called rm then create
    rm_cmds = [c for c in calls if "rm" in c]
    create_cmds = [c for c in calls if "create" in c]
    assert len(rm_cmds) == 1
    assert DockerImageBuilder._builder_name in rm_cmds[0]
    assert len(create_cmds) == 1
    assert "--driver-opt" in create_cmds[0]
    assert "network=host" in create_cmds[0]


@pytest.mark.asyncio
async def test_ensure_buildx_builder_wraps_create_failure_as_image_build_error():
    """When `docker buildx create` fails, the raw CalledProcessError should not bubble out.

    Previously this leaked into Sentry as a RuntimeSystem/CalledProcessError crash report
    (FLYTE-SDK-4R). It should be wrapped in an actionable ImageBuildError, which is filtered.
    """
    from flyte.errors import ImageBuildError

    def mock_run(cmd, **kwargs):
        result = subprocess.CompletedProcess(cmd, 0)
        if cmd == ["docker", "buildx", "ls"]:
            result.stdout = "default"
            result.stderr = ""
            return result
        if "create" in cmd:
            raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr="ERROR: failed to find driver")
        return result

    with patch(
        "flyte._internal.imagebuild.docker_builder.run_sync_in_thread", side_effect=lambda fn, *a, **kw: fn(*a, **kw)
    ):
        with patch("subprocess.run", side_effect=mock_run):
            with pytest.raises(ImageBuildError, match="Failed to create docker buildx builder"):
                await DockerImageBuilder._ensure_buildx_builder()


@pytest.mark.asyncio
async def test_ensure_buildx_builder_reuses_existing_on_already_exists():
    """If `docker buildx create` fails because the builder already exists (e.g. a concurrent
    build created it), it should be reused rather than raising."""

    def mock_run(cmd, **kwargs):
        result = subprocess.CompletedProcess(cmd, 0)
        if cmd == ["docker", "buildx", "ls"]:
            result.stdout = "default"
            result.stderr = ""
            return result
        if "create" in cmd:
            raise subprocess.CalledProcessError(
                returncode=1,
                cmd=cmd,
                stderr=f'ERROR: existing instance for "{DockerImageBuilder._builder_name}" already exists',
            )
        return result

    with patch(
        "flyte._internal.imagebuild.docker_builder.run_sync_in_thread", side_effect=lambda fn, *a, **kw: fn(*a, **kw)
    ):
        with patch("subprocess.run", side_effect=mock_run):
            # Should not raise.
            await DockerImageBuilder._ensure_buildx_builder()


@pytest.mark.asyncio
async def test_ensure_buildx_builder_wraps_ls_failure_as_image_build_error():
    """When `docker buildx ls` fails, surface an actionable ImageBuildError instead of a crash."""
    from flyte.errors import ImageBuildError

    def mock_run(cmd, **kwargs):
        if cmd == ["docker", "buildx", "ls"]:
            raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr="Cannot connect to the Docker daemon")
        return subprocess.CompletedProcess(cmd, 0)

    with patch(
        "flyte._internal.imagebuild.docker_builder.run_sync_in_thread", side_effect=lambda fn, *a, **kw: fn(*a, **kw)
    ):
        with patch("subprocess.run", side_effect=mock_run):
            with pytest.raises(ImageBuildError, match="Failed to list docker buildx builders"):
                await DockerImageBuilder._ensure_buildx_builder()


@pytest.mark.asyncio
async def test_build_image_uses_custom_builder_from_env(monkeypatch):
    """When FLYTE_DOCKER_BUILDKIT_BUILDER_NAME is set, _build_image should use it and skip _ensure_buildx_builder."""
    from flyte._internal.imagebuild import docker_builder as db

    monkeypatch.setenv("FLYTE_DOCKER_BUILDKIT_BUILDER_NAME", "my-custom-builder")

    calls = []

    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    ensure_called = False

    async def fake_ensure():
        nonlocal ensure_called
        ensure_called = True

    img = Image.from_debian_base(registry="localhost:30000", name="custom_builder_test", install_flyte=False)

    with patch.object(db.DockerImageBuilder, "_ensure_buildx_builder", side_effect=fake_ensure):
        with patch(
            "flyte._internal.imagebuild.docker_builder.run_sync_in_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ):
            with patch("subprocess.run", side_effect=mock_run):
                await db.DockerImageBuilder()._build_image(img, push=False, dry_run=False)

    assert ensure_called is False
    build_cmds = [c for c in calls if isinstance(c, list) and "build" in c and "buildx" in c]
    assert build_cmds, "expected a buildx build command"
    cmd = build_cmds[0]
    builder_idx = cmd.index("--builder")
    assert cmd[builder_idx + 1] == "my-custom-builder"


@pytest.mark.asyncio
async def test_build_image_uses_default_builder_when_env_unset(monkeypatch):
    # When FLYTE_DOCKER_BUILDKIT_BUILDER_NAME is unset, _build_image should
    # call _ensure_buildx_builder and use the default name.
    from flyte._internal.imagebuild import docker_builder as db

    monkeypatch.delenv("FLYTE_DOCKER_BUILDKIT_BUILDER_NAME", raising=False)

    calls = []

    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    ensure_called = False

    async def fake_ensure():
        nonlocal ensure_called
        ensure_called = True

    img = Image.from_debian_base(registry="localhost:30000", name="default_builder_test", install_flyte=False)

    with patch.object(db.DockerImageBuilder, "_ensure_buildx_builder", side_effect=fake_ensure):
        with patch(
            "flyte._internal.imagebuild.docker_builder.run_sync_in_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ):
            with patch("subprocess.run", side_effect=mock_run):
                await db.DockerImageBuilder()._build_image(img, push=False, dry_run=False)

    assert ensure_called is True
    build_cmds = [c for c in calls if isinstance(c, list) and "build" in c and "buildx" in c]
    assert build_cmds
    cmd = build_cmds[0]
    builder_idx = cmd.index("--builder")
    assert cmd[builder_idx + 1] == db.DockerImageBuilder._builder_name


@pytest.mark.asyncio
async def test_build_from_dockerfile_uses_custom_builder_from_env(monkeypatch):
    """_build_from_dockerfile should respect FLYTE_DOCKER_BUILDKIT_BUILDER_NAME and skip ensure when set."""
    from flyte._internal.imagebuild import docker_builder as db

    monkeypatch.setenv("FLYTE_DOCKER_BUILDKIT_BUILDER_NAME", "my-custom-builder")

    calls = []

    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    ensure_called = False

    async def fake_ensure():
        nonlocal ensure_called
        ensure_called = True

    with tempfile.TemporaryDirectory() as tmp_dir:
        dockerfile = Path(tmp_dir) / "Dockerfile"
        dockerfile.write_text("FROM python:3.12\n")

        img = Image.from_dockerfile(file=dockerfile, registry="localhost:30000", name="custom_dockerfile_test")

        with patch.object(db.DockerImageBuilder, "_ensure_buildx_builder", side_effect=fake_ensure):
            with patch(
                "flyte._internal.imagebuild.docker_builder.run_sync_in_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ):
                with patch("subprocess.run", side_effect=mock_run):
                    await db.DockerImageBuilder()._build_from_dockerfile(img, push=False)

    assert ensure_called is False
    build_cmds = [c for c in calls if isinstance(c, list) and "build" in c and "buildx" in c]
    assert build_cmds
    cmd = build_cmds[0]
    builder_idx = cmd.index("--builder")
    assert cmd[builder_idx + 1] == "my-custom-builder"


def test_get_extra_build_args_splits_with_shell_quoting(monkeypatch):
    """FLYTE_DOCKER_BUILD_EXTRA_ARGS is split like a shell would, so a quoted value stays one argument."""
    from flyte._internal.imagebuild.docker_builder import _get_extra_build_args

    monkeypatch.delenv("FLYTE_DOCKER_BUILD_EXTRA_ARGS", raising=False)
    assert _get_extra_build_args() == []

    monkeypatch.setenv("FLYTE_DOCKER_BUILD_EXTRA_ARGS", "   ")
    assert _get_extra_build_args() == []

    monkeypatch.setenv("FLYTE_DOCKER_BUILD_EXTRA_ARGS", '--provenance=false --label "my label"')
    assert _get_extra_build_args() == ["--provenance=false", "--label", "my label"]


@pytest.mark.asyncio
async def test_build_image_appends_extra_build_args(monkeypatch):
    """Extra args land after the flags flyte generates and before the positional context path."""
    zstd_output = "--output=type=image,push=true,compression=zstd,oci-mediatypes=true"
    monkeypatch.setenv("FLYTE_DOCKER_BUILDKIT_BUILDER_NAME", "my-custom-builder")
    monkeypatch.setenv("FLYTE_DOCKER_BUILD_EXTRA_ARGS", zstd_output)

    calls = []

    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    img = Image.from_debian_base(registry="localhost:30000", name="extra_args_test", install_flyte=False)

    with patch(
        "flyte._internal.imagebuild.docker_builder.run_sync_in_thread",
        side_effect=lambda fn, *a, **kw: fn(*a, **kw),
    ):
        with patch("subprocess.run", side_effect=mock_run):
            await DockerImageBuilder()._build_image(img, push=True)

    cmd = next(c for c in calls if isinstance(c, list) and "buildx" in c and "build" in c)
    assert cmd.index(zstd_output) > cmd.index("--push")
    assert cmd[-1] != zstd_output, "the build context must stay the last argument"


@pytest.mark.asyncio
async def test_build_image_omits_extra_build_args_when_unset(monkeypatch):
    """An unset FLYTE_DOCKER_BUILD_EXTRA_ARGS must not add an empty argument to the command."""
    monkeypatch.setenv("FLYTE_DOCKER_BUILDKIT_BUILDER_NAME", "my-custom-builder")
    monkeypatch.delenv("FLYTE_DOCKER_BUILD_EXTRA_ARGS", raising=False)

    calls = []

    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    img = Image.from_debian_base(registry="localhost:30000", name="no_extra_args_test", install_flyte=False)

    with patch(
        "flyte._internal.imagebuild.docker_builder.run_sync_in_thread",
        side_effect=lambda fn, *a, **kw: fn(*a, **kw),
    ):
        with patch("subprocess.run", side_effect=mock_run):
            await DockerImageBuilder()._build_image(img, push=True)

    cmd = next(c for c in calls if isinstance(c, list) and "buildx" in c and "build" in c)
    assert all(arg.strip() for arg in cmd)


@pytest.mark.asyncio
async def test_build_from_dockerfile_appends_extra_build_args(monkeypatch):
    """The from_dockerfile path honours the same extra args as the generated-Dockerfile path."""
    zstd_output = "--output=type=image,push=true,compression=zstd,oci-mediatypes=true"
    monkeypatch.setenv("FLYTE_DOCKER_BUILDKIT_BUILDER_NAME", "my-custom-builder")
    monkeypatch.setenv("FLYTE_DOCKER_BUILD_EXTRA_ARGS", zstd_output)

    calls = []

    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    with tempfile.TemporaryDirectory() as tmp_dir:
        dockerfile = Path(tmp_dir) / "Dockerfile"
        dockerfile.write_text("FROM python:3.12\n")

        img = Image.from_dockerfile(file=dockerfile, registry="localhost:30000", name="extra_args_dockerfile_test")

        with patch(
            "flyte._internal.imagebuild.docker_builder.run_sync_in_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ):
            with patch("subprocess.run", side_effect=mock_run):
                await DockerImageBuilder()._build_from_dockerfile(img, push=True)

    cmd = next(c for c in calls if isinstance(c, list) and "buildx" in c and "build" in c)
    assert cmd.index(zstd_output) > cmd.index("--push")


def test_dockerfile_base_footer_always_applies():
    """The base footer carries the image id and bash shell for every image, but must NOT
    force a runtime user — that is added separately only for images that create it."""
    from flyte._internal.imagebuild.docker_builder import DOCKER_FILE_BASE_FOOTER

    rendered = DOCKER_FILE_BASE_FOOTER.substitute(F_IMG_ID="some-image-id")

    assert "ENV _F_IMG_ID=some-image-id" in rendered
    assert "USER flyte" not in rendered
    assert "WORKDIR /home/flyte" not in rendered


def test_dockerfile_flyte_user_footer_switches_user():
    """The flyte-user footer switches the runtime user and workdir to the flyte user."""
    from flyte._internal.imagebuild.docker_builder import DOCKER_FILE_FLYTE_USER_FOOTER

    assert "USER flyte" in DOCKER_FILE_FLYTE_USER_FOOTER
    assert "WORKDIR /home/flyte" in DOCKER_FILE_FLYTE_USER_FOOTER


def test_image_creates_flyte_user_only_for_debian_base():
    """`from_debian_base` creates the flyte user, so its image gets the user footer;
    `from_base` does not, so forcing `USER flyte` on it would break at runtime."""
    import flyte
    from flyte._internal.imagebuild.docker_builder import _image_creates_flyte_user

    debian = flyte.Image.from_debian_base()
    assert _image_creates_flyte_user(debian) is True

    external = flyte.Image.from_base("apache/spark:3.5.8-python3")
    assert _image_creates_flyte_user(external) is False


@pytest.mark.asyncio
async def test_copy_config_handler_uses_chown_flyte():
    """CopyConfigHandler should emit COPY --chown=flyte:flyte so the runtime user owns the
    files added via with_source_file / with_source_folder."""
    with tempfile.TemporaryDirectory() as tmp_context:
        context_path = Path(tmp_context)

        with tempfile.TemporaryDirectory() as tmp_src_dir:
            src_dir = Path(tmp_src_dir)
            test_file = src_dir / "main.py"
            test_file.write_text("print('hello')")

            copy_config = CopyConfig(
                src=test_file,
                dst="/home/flyte/main.py",
                path_type=0,
            )

            result = await CopyConfigHandler.handle(
                layer=copy_config,
                context_path=context_path,
                dockerfile="FROM python:3.12\n",
                docker_ignore_patterns=[],
            )

            assert "COPY --chown=flyte:flyte" in result
            assert "/home/flyte/main.py" in result


@pytest.mark.asyncio
async def test_code_bundle_handler_uses_chown_flyte():
    """_CodeBundleHandler should emit COPY --chown=flyte:flyte for code bundles baked into the image."""
    from flyte._image import CodeBundleLayer
    from flyte._internal.imagebuild.docker_builder import _CodeBundleHandler

    with tempfile.TemporaryDirectory() as tmp_context:
        context_path = Path(tmp_context)

        with tempfile.TemporaryDirectory() as tmp_src_dir:
            src_dir = Path(tmp_src_dir)
            (src_dir / "task.py").write_text("print('task')")

            layer = CodeBundleLayer(copy_style="all", dst="/home/flyte/code", root_dir=src_dir)

            result = await _CodeBundleHandler.handle(
                layer=layer,
                context_path=context_path,
                dockerfile="FROM python:3.12\n",
            )

            assert "COPY --chown=flyte:flyte" in result
            assert "/home/flyte/code" in result


@pytest.mark.asyncio
async def test_dockerignore_handler_missing_file_raises_image_build_error(tmp_path):
    """FLYTE-SDK-4Z: a missing .dockerignore must surface as ImageBuildError at build time.

    The raw `shutil.copy` used to raise `FileNotFoundError: '.dockerignore'`, which got
    crash-reported to Sentry as an SDK bug instead of being shown to the user as the config
    mistake it is (typically running `flyte deploy` from outside the project root).
    """
    from flyte._image import DockerIgnore
    from flyte._internal.imagebuild.docker_builder import DockerIgnoreHandler
    from flyte.errors import ImageBuildError

    layer = DockerIgnore(path=str(tmp_path / "does-not-exist" / ".dockerignore"))
    with pytest.raises(ImageBuildError, match="with_dockerignore"):
        await DockerIgnoreHandler.handle(layer, tmp_path, "")


@pytest.mark.asyncio
async def test_dockerignore_handler_copies_existing_file(tmp_path):
    """The happy path is unchanged: an existing .dockerignore is copied into the context."""
    from flyte._image import DockerIgnore
    from flyte._internal.imagebuild.docker_builder import DockerIgnoreHandler

    src = tmp_path / ".dockerignore"
    src.write_text("*.log\n")
    context = tmp_path / "context"
    context.mkdir()

    await DockerIgnoreHandler.handle(DockerIgnore(path=str(src)), context, "")
    assert (context / ".dockerignore").read_text() == "*.log\n"


# --- podman builder (image.builder: local-podman) -------------------------------------------


def _capture_build_commands(monkeypatch):
    """Record every argv the builder shells out to, and make them all succeed."""
    calls: list = []

    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        result = subprocess.CompletedProcess(cmd, 0)
        result.stdout = ""
        result.stderr = ""
        return result

    monkeypatch.setattr(
        "flyte._internal.imagebuild.docker_builder.run_sync_in_thread",
        lambda fn, *a, **kw: _as_coro(fn(*a, **kw)),
    )
    monkeypatch.setattr("flyte._internal.imagebuild.docker_builder.subprocess.run", mock_run)
    return calls


async def _as_coro(value):
    return value


def test_local_podman_resolves_to_podman_builder():
    """`image.builder: local-podman` in config must select the podman builder."""
    from flyte._internal.imagebuild.docker_builder import PodmanImageBuilder
    from flyte._internal.imagebuild.image_builder import ImageBuildEngine, _builds_locally

    assert isinstance(ImageBuildEngine._get_builder("local-podman"), PodmanImageBuilder)
    assert isinstance(ImageBuildEngine._get_builder("local"), DockerImageBuilder)
    # Both build on this machine, so both need a client-side push registry.
    assert _builds_locally("local-podman")
    assert _builds_locally("local")
    assert not _builds_locally("remote")


@pytest.mark.asyncio
async def test_podman_build_uses_plain_build_and_pushes_manifest(monkeypatch):
    """Multi-platform: `podman build --manifest`, then `podman manifest push`. Never buildx."""
    from flyte._internal.imagebuild.docker_builder import PodmanImageBuilder

    calls = _capture_build_commands(monkeypatch)
    img = Image.from_debian_base(registry="localhost:30000", name="pod_multi", platform=("linux/amd64", "linux/arm64"))

    await PodmanImageBuilder().build_image(img)

    version, build, push = calls
    assert version == ["podman", "version"]
    assert build[:2] == ["podman", "build"]
    assert "buildx" not in build and "--builder" not in build
    assert build[build.index("--manifest") + 1] == img.uri
    assert "--tag" not in build
    # `podman build` cannot push, so the manifest list goes out in its own command.
    assert "--push" not in build and "--load" not in build
    assert push == ["podman", "manifest", "push", "--all", img.uri, f"docker://{img.uri}"]


@pytest.mark.asyncio
async def test_podman_single_platform_tags_and_pushes(monkeypatch):
    """Single platform needs no manifest list: plain `--tag`, then `podman push`."""
    from flyte._internal.imagebuild.docker_builder import PodmanImageBuilder

    calls = _capture_build_commands(monkeypatch)
    img = Image.from_debian_base(registry="localhost:30000", name="pod_single", platform=("linux/arm64",))

    await PodmanImageBuilder().build_image(img)

    _version, build, push = calls
    assert build[build.index("--tag") + 1] == img.uri
    assert "--manifest" not in build
    assert push == ["podman", "push", img.uri]


@pytest.mark.asyncio
async def test_podman_skips_push_when_there_is_nowhere_to_push(monkeypatch):
    """No registry (or push=False) means the image just stays in the local container store."""
    from flyte._internal.imagebuild.docker_builder import PodmanImageBuilder

    calls = _capture_build_commands(monkeypatch)
    img = Image.from_debian_base(registry="localhost:30000", name="pod_nopush", platform=("linux/arm64",))

    await PodmanImageBuilder()._build_image(img, push=False, wait=True)

    assert not any("push" in c for c in calls)


@pytest.mark.asyncio
async def test_podman_missing_binary_raises_actionable_error(monkeypatch):
    """A machine without podman should say so, not surface a bare FileNotFoundError."""
    from flyte._internal.imagebuild.docker_builder import PodmanImageBuilder
    from flyte.errors import ImageBuildError

    def _raise_filenotfound(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "podman")

    monkeypatch.setattr(
        "flyte._internal.imagebuild.docker_builder.run_sync_in_thread",
        lambda fn, *a, **kw: _as_coro(fn(*a, **kw)),
    )
    monkeypatch.setattr("flyte._internal.imagebuild.docker_builder.subprocess.run", _raise_filenotfound)

    with pytest.raises(ImageBuildError, match="Podman is not installed"):
        await PodmanImageBuilder._ensure_podman()


@pytest.mark.asyncio
async def test_docker_build_command_shape_unchanged(monkeypatch):
    """Guard the docker argv against regressions from sharing code with podman."""
    calls = _capture_build_commands(monkeypatch)
    monkeypatch.setattr(
        DockerImageBuilder, "_resolve_builder_name", classmethod(lambda cls: _as_coro(cls._builder_name))
    )
    img = Image.from_debian_base(registry="localhost:30000", name="dock", platform=("linux/amd64", "linux/arm64"))

    await DockerImageBuilder()._build_image(img, push=True, wait=True)

    (build,) = calls
    assert build[:5] == ["docker", "buildx", "build", "--builder", DockerImageBuilder._builder_name]
    assert build[build.index("--tag") + 1] == img.uri
    assert build[build.index("--platform") + 1] == "linux/amd64,linux/arm64"
    assert "--push" in build and "--load" not in build


@pytest.mark.parametrize(
    "registry, expected_host",
    [
        ("ghcr.io/flyteorg", "ghcr.io"),
        ("docker.io/alexwu", "docker.io"),
        ("localhost:30000", "localhost:30000"),
        ("108304870347.dkr.ecr.us-east-2.amazonaws.com", "108304870347.dkr.ecr.us-east-2.amazonaws.com"),
    ],
)
def test_podman_login_hint_points_at_the_host_not_the_namespace(registry, expected_host):
    """`podman login` takes a host; `image.registry` carries the namespace too."""
    from flyte._internal.imagebuild.docker_builder import PodmanImageBuilder

    assert PodmanImageBuilder._registry_host(registry) == expected_host


@pytest.mark.asyncio
async def test_podman_push_failure_suggests_token_login(monkeypatch):
    """A failed push should name the registry host and show the token-login form."""
    from flyte._internal.imagebuild.docker_builder import PodmanImageBuilder
    from flyte.errors import ImageBuildError

    def _raise_called_process(cmd, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd)

    monkeypatch.setattr(
        "flyte._internal.imagebuild.docker_builder.run_sync_in_thread",
        lambda fn, *a, **kw: _as_coro(fn(*a, **kw)),
    )
    monkeypatch.setattr("flyte._internal.imagebuild.docker_builder.subprocess.run", _raise_called_process)

    img = Image.from_debian_base(registry="ghcr.io/flyteorg", name="pod_auth", platform=("linux/arm64",))
    with pytest.raises(ImageBuildError) as excinfo:
        await PodmanImageBuilder._push(img)

    message = str(excinfo.value)
    assert "podman login ghcr.io --username" in message
    assert "--password-stdin" in message
    # The namespaced form is not a valid login target.
    assert "podman login ghcr.io/flyteorg" not in message

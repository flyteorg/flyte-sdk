import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePath
from typing import List, Optional

from flyte._code_bundle._ignore import STANDARD_IGNORE_PATTERNS
from flyte._image import (
    AptPackages,
    Commands,
    CopyConfig,
    DockerIgnore,
    Env,
    Image,
    Layer,
    PixiProject,
    PixiScript,
)
from flyte._logging import logger
from flyte.errors import ImageBuildError

# Pinned pixi version used when installing pixi into an image. Note: the
# ghcr.io/prefix-dev/pixi image tags (used by the local docker builder) come from the
# pixi-docker repo and can lag behind pixi releases, so bump this only to versions
# that have a published image tag.
PIXI_VERSION = "0.72.2"

# Where the pixi binary is installed when it cannot be copied out of the official pixi
# image (i.e. when a PixiProject is lowered to Commands for the remote builder).
PIXI_INSTALL_DIR = "/opt/pixi"

# Where the pixi project (manifest, lock, and `.pixi/envs/*`) lives inside the image.
# Kept stable across pixi layers so a later superset manifest incrementally updates the
# same environment instead of resolving from scratch.
PIXI_PROJECT_DIR = "/opt/pixi-project"

# Holds the environment's activation script, and in `bin` the launchers that source it.
# Outside PIXI_PROJECT_DIR so that copying a project into the image can't clash with it.
PIXI_ACTIVATION_DIR = "/opt/flyte-pixi"
PIXI_LAUNCHER_DIR = f"{PIXI_ACTIVATION_DIR}/bin"

# The commands flyte starts task, app and connector containers with.
_PIXI_LAUNCHED_COMMANDS = ("a0", "clustered", "fserve", "c0")

# Activates the environment, then runs the command of the same name. It drops its own
# directory from PATH first, so the lookup finds the real command and child processes
# aren't activated again. The function keeps the arguments out of the activation scripts' sight.
_PIXI_LAUNCHER_LINES = (
    "#!/bin/bash",
    '_flyte_path=":$PATH:"',
    f'_flyte_path="${{_flyte_path//:"{PIXI_LAUNCHER_DIR}":/:}}"',
    '_flyte_path="${_flyte_path#:}"',
    'export PATH="${_flyte_path%:}"',
    f'activate() {{ . "{PIXI_ACTIVATION_DIR}/activate.sh"; }}',
    "activate",
    'exec "${0##*/}" "$@"',
)


def pixi_activation_command(pixi: str, manifest: str, environment: str) -> str:
    """Shell command that makes flyte's runtime commands start in the activated pixi environment.

    Conda packages set variables such as `PROJ_DATA` from scripts in `etc/conda/activate.d`,
    which only run on activation. An image ENTRYPOINT can't do that for every container: the
    remote builder has no layer for it, and app containers set `command`, which overrides it.

    Args:
        pixi: The pixi executable.
        manifest: Path of the manifest inside the image.
        environment: Name of the installed pixi environment.
    """
    env_bin = f"{PIXI_PROJECT_DIR}/.pixi/envs/{environment}/bin"
    activate = f"{PIXI_ACTIVATION_DIR}/activate.sh"
    launcher = f"{PIXI_LAUNCHER_DIR}/{_PIXI_LAUNCHED_COMMANDS[0]}"
    lines = " ".join(f"'{line}'" for line in _PIXI_LAUNCHER_LINES)
    return " && ".join(
        [
            f"mkdir -p {PIXI_LAUNCHER_DIR}",
            # --as-is: `extra_args` may have skipped packages, which must not be installed here.
            f"{pixi} shell-hook --as-is --no-completions --shell bash"
            f" --manifest-path {manifest} --environment {environment} > {activate}",
            # The hook hard-codes the build's PATH; extend the container's PATH instead.
            f"sed -i 's|^export PATH=.*|export PATH=\"{env_bin}:$PATH\"|' {activate}",
            f"printf '%s\\n' {lines} > {launcher}",
            f"chmod 755 {launcher}",
            *(f"ln -sf {_PIXI_LAUNCHED_COMMANDS[0]} {PIXI_LAUNCHER_DIR}/{c}" for c in _PIXI_LAUNCHED_COMMANDS[1:]),
        ]
    )


def pixi_script_to_project(layer: PixiScript) -> PixiProject:
    """Lower a PixiScript layer into the equivalent PixiProject layer.

    Pixi cannot install a script's environment without running the script, and puts it in a
    rattler cache directory rather than one that survives into the image. So the script's
    PEP 723 metadata is rendered as a `pixi.toml` workspace manifest, written next to a copy
    of the script's sidecar lock file (if it has one), and installed by the ordinary pixi
    project path.

    The generated manifest is written to a temp directory keyed by its own content, so
    repeated calls for the same script reuse it and concurrent builds cannot collide.
    """
    manifest_source = layer.render_manifest()
    pixi_lock = layer.pixi_lock

    digest = hashlib.sha256(manifest_source.encode("utf-8"))
    if pixi_lock is not None:
        digest.update(pixi_lock.read_bytes())

    project_dir = Path(tempfile.gettempdir()) / f"flyte-pixi-script-{digest.hexdigest()[:16]}"
    project_dir.mkdir(parents=True, exist_ok=True)

    manifest = project_dir / "pixi.toml"
    manifest.write_text(manifest_source, encoding="utf-8")
    if pixi_lock is not None:
        shutil.copy(pixi_lock, project_dir / "pixi.lock")
    logger.debug(f"Lowered pixi script {layer.script} to generated manifest {manifest}")

    return PixiProject(
        manifest=manifest,
        pixi_lock=(project_dir / "pixi.lock") if pixi_lock is not None else None,
        environment=layer.environment,
        extra_args=layer.extra_args,
        project_install_mode="dependencies_only",
        secret_mounts=layer.secret_mounts,
    )


def pixi_project_to_primitive_layers(layer: PixiProject) -> List[Layer]:
    """Lower a PixiProject layer into primitive layers (apt / copy / commands / env).

    The remote image builder's protobuf IDL has no pixi layer, but it understands these
    primitives, so a pixi project is expressed with them: install the pixi binary, copy
    the manifest (and lock / project) into the image, run `pixi install`, and re-point
    the runtime environment at the pixi environment.
    """
    manifest_dst = f"{PIXI_PROJECT_DIR}/{layer.manifest.name}"
    env_dir = f"{PIXI_PROJECT_DIR}/.pixi/envs/{layer.environment}"

    # Idempotent pinned install via the official install script (the primitive layers
    # cannot express the local builder's `COPY --from=ghcr.io/prefix-dev/pixi`).
    install_pixi_cmd = (
        f"if [ ! -x {PIXI_INSTALL_DIR}/bin/pixi ]; then "
        f"curl -fsSL https://pixi.sh/install.sh | "
        f"PIXI_HOME={PIXI_INSTALL_DIR} PIXI_VERSION=v{PIXI_VERSION} PIXI_NO_PATH_UPDATE=1 bash; "
        f"fi"
    )

    pixi_install_parts = [
        f"{PIXI_INSTALL_DIR}/bin/pixi install",
        f"--manifest-path {manifest_dst}",
        f"--environment {layer.environment}",
    ]
    # --frozen and --locked are mutually exclusive. Honour a user-supplied --frozen.
    if layer.pixi_lock is not None and "--frozen" not in (layer.extra_args or ""):
        pixi_install_parts.append("--locked")
    if layer.extra_args:
        pixi_install_parts.append(layer.extra_args)

    layers: List[Layer] = [
        # git so that manifests referencing git sources (conda or pypi) resolve.
        AptPackages(packages=("curl", "ca-certificates", "bzip2", "git")),
        Commands(commands=(install_pixi_cmd,)),
    ]
    if layer.project_install_mode == "dependencies_only":
        layers.append(CopyConfig(path_type=0, src=layer.manifest, dst=manifest_dst))
        if layer.pixi_lock is not None:
            layers.append(CopyConfig(path_type=0, src=layer.pixi_lock, dst=f"{PIXI_PROJECT_DIR}/pixi.lock"))
    else:
        layers.append(CopyConfig(path_type=1, src=layer.manifest.parent, dst=PIXI_PROJECT_DIR))
    layers.extend(
        [
            Commands(
                commands=(
                    " ".join(pixi_install_parts),
                    pixi_activation_command(f"{PIXI_INSTALL_DIR}/bin/pixi", manifest_dst, layer.environment),
                ),
                secret_mounts=layer.secret_mounts,
            ),
            # Make the pixi environment the active runtime for the task entrypoint and
            # any subsequent uv/pip layers.
            Env.from_dict(
                {
                    "VIRTUAL_ENV": env_dir,
                    "UV_PYTHON": f"{env_dir}/bin/python",
                    "PIXI_PROJECT_MANIFEST": manifest_dst,
                    "PATH": f"{PIXI_LAUNCHER_DIR}:{env_dir}/bin:{PIXI_INSTALL_DIR}/bin:$PATH",
                }
            ),
        ]
    )
    return layers


def copy_files_to_context(src: Path, context_path: Path, ignore_patterns: list[str] = STANDARD_IGNORE_PATTERNS) -> Path:
    """
    This helper function ensures that absolute paths that users specify are converted correctly to a path in the
    context directory. Doing this prevents collisions while ensuring files are available in the context.

    For example, if a user has
        img.with_requirements(Path("/Users/username/requirements.txt"))
           .with_requirements(Path("requirements.txt"))
           .with_requirements(Path("../requirements.txt"))

    copying with this function ensures that the Docker context folder has all three files.

    Args:
        src: The source path to copy
        context_path: The context path where the files should be copied to
        ignore_patterns: A list of ignore patterns to apply when copying files. This is used to filter out files
            that should not be included in the Docker build context, such as those specified in a .dockerignore file.
    """
    # Surface a user-actionable error if the user pointed an image layer at a path that doesn't
    # exist on disk. Without this guard, ``shutil.copy`` raises ``FileNotFoundError`` from deep in
    # the stack and the raw traceback ends up in Sentry as an unhandled SDK crash (see
    # FLYTE-SDK-2X).
    if not src.exists():
        raise ImageBuildError(
            f"Cannot copy '{src}' into the image build context: the path does not exist on disk. "
            "Check that the file/directory you passed to your image layer "
            "(e.g. with_requirements, with_source_folder, with_pyproject) is correct and "
            "reachable from where you are running `flyte deploy`."
        )

    if src.is_absolute() or ".." in str(src):
        rel_path = PurePath(*src.parts[1:])
        dst_path = context_path / "_flyte_abs_context" / rel_path
    else:
        dst_path = context_path / src

    if src.is_dir():
        from .docker import PatternMatcher

        pm = PatternMatcher(ignore_patterns)

        # Use walk() to get list of files to include
        for rel_file in pm.walk(str(src)):
            src_file = src / rel_file
            dst_file = dst_path / rel_file

            # Create parent directory if needed
            dst_file.parent.mkdir(parents=True, exist_ok=True)

            # Copy file (not directory). Skip any entries that disappeared between
            # ``pm.walk`` enumerating them and the copy (e.g. broken symlinks, transient venv
            # files, or files removed mid-build) — surface a warning rather than aborting the
            # entire image build.
            if src_file.is_file():
                try:
                    shutil.copy2(src_file, dst_file)
                except FileNotFoundError:
                    logger.warning(
                        f"Skipping '{src_file}' while building image context: file disappeared "
                        "between enumeration and copy."
                    )
                except PermissionError:
                    # ``shutil.copy2`` also copies file metadata (mode, timestamps, flags and
                    # xattrs via ``copystat``), which can raise ``PermissionError`` ([Errno 1]
                    # Operation not permitted) on macOS for files carrying special flags or SIP
                    # protection — e.g. entries under a user's ``.git`` directory that get pulled
                    # into the build context. Fall back to copying just the file contents; only if
                    # even the data cannot be read do we skip it with a warning, rather than
                    # aborting the whole image build with a raw traceback (see FLYTE-SDK-6F).
                    try:
                        shutil.copyfile(src_file, dst_file)
                    except OSError:
                        logger.warning(
                            f"Skipping '{src_file}' while building image context: permission "
                            "denied. Check the file's permissions or exclude it via .dockerignore."
                        )

    else:
        # Single file
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst_path)

    return Path(os.path.normpath(dst_path))


def get_and_list_dockerignore(image: Image) -> List[str]:
    """
    Get and parse dockerignore patterns from .dockerignore file.

    This function first looks for a DockerIgnore layer in the image's layers. If found, it uses
    the path specified in that layer. If no DockerIgnore layer is found, it falls back to looking
    for a .dockerignore file in the root_path directory.

    Args:
        image: The Image object
    """
    from flyte._initialize import _get_init_config

    # Look for DockerIgnore layer in the image layers
    dockerignore_path: Optional[Path] = None
    patterns: List[str] = []

    for layer in image._layers:
        if isinstance(layer, DockerIgnore) and layer.path.strip():
            dockerignore_path = Path(layer.path)
    # If DockerIgnore layer not specified, set dockerignore_path under root_path
    init_config = _get_init_config()
    root_path = init_config.root_dir if init_config else None
    if not dockerignore_path and root_path:
        dockerignore_path = Path(root_path) / ".dockerignore"
    # Return empty list if no .dockerignore file found
    if not dockerignore_path or not dockerignore_path.exists() or not dockerignore_path.is_file():
        logger.info(f".dockerignore file not found at path: {dockerignore_path}")
        return patterns

    try:
        with open(dockerignore_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped_line = line.strip()
                # Skip empty lines, whitespace-only lines, and comments
                if not stripped_line or stripped_line.startswith("#"):
                    continue
                patterns.append(stripped_line)
    except Exception as e:
        logger.error(f"Failed to read .dockerignore file at {dockerignore_path}: {e}")
        return []
    return patterns


def _extract_editables_from_uv_export(project_root: Path) -> list[str]:
    """Extracts editable dependencies from a uv export output."""
    cmd = ["uv", "export", "--no-emit-project"]
    try:
        uv_export = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True, check=True)
    except FileNotFoundError as e:
        raise ImageBuildError(
            f"`uv` was not found on PATH while inspecting editable dependencies in {project_root}. "
            "Install uv (https://docs.astral.sh/uv/) or ensure it is on PATH before running image build."
        ) from e
    except subprocess.CalledProcessError as e:
        stderr = (e.stderr or "").strip()
        stdout = (e.stdout or "").strip()
        detail = stderr or stdout or "(no output from uv)"
        raise ImageBuildError(
            f"`{' '.join(cmd)}` failed in {project_root} with exit code {e.returncode} "
            f"while resolving editable dependencies for image build:\n{detail}\n\n"
            "Fix the uv project (e.g. resolve the failing lock or dependency conflict, "
            "or run `uv lock` locally) and retry."
        ) from e
    matches = []
    for line in uv_export.stdout.splitlines():
        if match := re.search(r"-e\s+([^\s]+)", line):
            matches.append(match.group(1))
    return matches


def get_uv_project_editable_dependencies(project_root: Path) -> list[Path]:
    """Parses uv export output to find editable path dependencies for a given project.

    Args:
        project_root: Root of the uv project to inspect.

    Returns:
        A list of local paths referenced as editable dependencies.
    """
    paths = []
    for match in _extract_editables_from_uv_export(project_root):
        # If the the path is absolute already, keep as-is
        # otherwise we need to complete it by prepending the project root where 'uv export' was run from.
        resolved_path = Path(match) if Path(match).is_absolute() else (project_root / match)
        paths.append(resolved_path)
    return paths


def get_uv_editable_install_mounts(
    project_root: Path, context_path: Path, ignore_patterns: list[str] | None = None
) -> str:
    """Builds Docker bind mounts for uv editable path dependencies.

    Args:
        project_root: Root of the uv project to inspect.
        context_path: Build context directory for Docker.
        ignore_patterns: A list of ignore patterns to apply when copying editable dependency contents.
            If None, the standard ignore patterns of 'StandardIgnore' will be used.
    Returns:
        A string of Docker bind-mount arguments for editable dependencies.
    """
    ignore_patterns = ignore_patterns or STANDARD_IGNORE_PATTERNS.copy()
    mounts = []
    for editable_dep in get_uv_project_editable_dependencies(project_root):
        # Copy the contents of the editable install by applying ignores
        editable_dep_within_context = copy_files_to_context(editable_dep, context_path, ignore_patterns=ignore_patterns)
        mounts.append(
            "--mount=type=bind,"
            f"src={editable_dep_within_context.relative_to(context_path)},"
            f"target={editable_dep.relative_to(project_root)},rw"
        )
    return " ".join(mounts)

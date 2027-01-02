import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import List, Tuple

import click

import flyte.errors
from flyte._code_bundle._ignore import GitIgnore, IgnoreGroup, StandardIgnore
from flyte._constants import FLYTE_SYS_PATH
from flyte._logging import logger


def _names_missing_module(err: ModuleNotFoundError, mod: str) -> bool:
    """Whether `err` reports that `mod` itself -- rather than one of its imports -- is absent.

    `importlib.import_module(mod)` raises `ModuleNotFoundError` both when `mod` does not exist
    and when `mod` imports something that does not exist. Only the first means "this directory
    is not an importable package"; the second is a user dependency error worth surfacing.
    `ModuleNotFoundError.name` distinguishes them.
    """
    name = err.name
    if not name:
        # No name to compare against, so keep the historical skip-and-continue behaviour.
        return True
    return mod == name or mod.startswith(f"{name}.")


def _relative_to_root(path: Path, root_dir: Path) -> Path:
    """Resolve `path` relative to `root_dir` and translate `ValueError` into a clear ClickException.

    `pathlib.Path.relative_to` raises `ValueError` with an unhelpful "is not in the subpath of"
    message when a user runs `flyte deploy` against a file that lives outside of the configured
    project root (commonly: a src-layout project where the file is under `src/` but the root was
    inferred as the project itself, or vice versa). Surfacing this as a `click.ClickException`
    gives the user an actionable message and short-circuits Sentry's user-error filter.
    """
    try:
        return path.resolve().relative_to(root_dir)
    except ValueError as e:
        raise click.ClickException(
            f"Cannot load '{path}' because it is not inside the project root '{root_dir}'.\n"
            "This usually happens when running `flyte deploy` from outside your source root, "
            "or when your project uses a src/ layout but --root-dir was not set.\n"
            "Try passing --root-dir <your source root> (e.g. --root-dir src) so the file lives "
            "underneath it."
        ) from e


def load_python_modules(
    path: Path, root_dir: Path, recursive: bool = False
) -> Tuple[List[ModuleType], List[Tuple[Path, str]]]:
    """
    Load all Python modules from a path and return list of loaded module names.

    Args:
        path: File or directory path
        root_dir: Root directory to search for modules
        recursive: If True, load modules recursively from subdirectories

    Returns:
        List of loaded module names, and list of file paths that failed to load
    """
    from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

    loaded_modules = []
    failed_paths = []

    if path.is_file() and path.suffix == ".py":
        rel_path = _relative_to_root(path, root_dir)
        mod = (".".join(rel_path.parts))[:-3]
        try:
            imported_module = importlib.import_module(mod)
            loaded_modules.append(imported_module)
        except flyte.errors.ModuleLoadError as e:
            failed_paths.append((path, str(e)))
        except Exception as e:
            # Anything raised inside ``importlib.import_module(<user-module>)`` is by definition an
            # error in the user's code or one of its third-party imports (e.g.
            # ``google.api_core.exceptions.RetryError`` from expired gcloud creds at module top-level
            # — FLYTE-SDK-39). Wrap as ``ModuleLoadError`` (a ``RuntimeUserError`` that
            # ``flyte/_sentry.py:_is_user_error`` filters out) so deploy surfaces a clean message
            # via ``--ignore-load-errors`` instead of crash-reporting to Sentry.
            raise flyte.errors.ModuleLoadError(f"Failed to load {path}: {type(e).__name__}: {e}") from e

    elif path.is_dir():
        # Directory case - find all Python files
        if recursive:
            ignore = IgnoreGroup(root_dir.resolve(), StandardIgnore, GitIgnore)
            python_files = []
            for dirpath, dirnames, filenames in os.walk(path.resolve(), topdown=True):
                dirnames[:] = [d for d in dirnames if not ignore.is_ignored(Path(os.path.join(dirpath, d)))]
                for f in filenames:
                    if f.endswith(".py"):
                        file_path = Path(dirpath) / f
                        if not ignore.is_ignored(file_path):
                            python_files.append(file_path)
        else:
            python_files = list(path.glob("*.py"))

        # Filter out __init__.py files
        python_files = [f for f in python_files if f.name != "__init__.py"]

        if not python_files:
            # If no .py files found, try importing as a module
            try:
                rel_path = path.resolve().relative_to(root_dir)
            except ValueError:
                # Outside the root, so there is no module name to import it under.
                rel_path = None
            # `rel_path.parts` is empty when `path` is the root itself, which has no module name either.
            if rel_path is not None and rel_path.parts:
                mod = ".".join(rel_path.parts)
                try:
                    imported_module = importlib.import_module(mod)
                    loaded_modules.append(imported_module)
                except flyte.errors.ModuleLoadError as e:
                    failed_paths.append((path, str(e)))
                except ModuleNotFoundError as e:
                    # `mod` itself not being importable just means this directory is not a
                    # package, which is the case this branch has always skipped. A module
                    # missing from *inside* the package's `__init__.py` is a different thing
                    # -- a user dependency error -- and swallowing it silently deploys zero
                    # environments with no explanation.
                    if not _names_missing_module(e, mod):
                        failed_paths.append((path, f"{type(e).__name__}: {e}"))
                except Exception as e:
                    # Anything else raised inside `importlib.import_module(<user-package>)` is an
                    # error in the user's `__init__.py` or one of its third-party imports, not an
                    # SDK bug. Record it as a load failure (consistent with the .py-file branch
                    # below) so deploy surfaces a clean message via `--ignore-load-errors`
                    # instead of crash-reporting to Sentry.
                    failed_paths.append((path, f"{type(e).__name__}: {e}"))
        else:
            with Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                "[progress.percentage]{task.percentage:>3.0f}%",
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                TextColumn("• {task.fields[current_file]}"),
            ) as progress:
                task = progress.add_task(f"Loading {len(python_files)} files", total=len(python_files), current_file="")

                for file_path in python_files:
                    progress.update(task, advance=1, current_file=file_path.name)

                    try:
                        rel_path = file_path.resolve().relative_to(root_dir)
                        mod = (".".join(rel_path.parts))[:-3]
                        imported_module = importlib.import_module(mod)
                        loaded_modules.append(imported_module)
                    except flyte.errors.ModuleLoadError as e:
                        failed_paths.append((file_path, str(e)))
                    except Exception as e:
                        # Anything raised inside ``importlib.import_module(<user-module>)`` is by
                        # definition an error in the user's code or one of its third-party imports
                        # (e.g. ``google.api_core.exceptions.RetryError`` from expired gcloud creds
                        # at module top-level — FLYTE-SDK-39). Record as a load failure (consistent
                        # with ``ModuleLoadError`` above) so deploy can either warn or abort via
                        # ``--ignore-load-errors`` instead of crash-reporting to Sentry.
                        failed_paths.append((file_path, f"{type(e).__name__}: {e}"))

                progress.update(task, current_file="[green]Done[/green]")

    return loaded_modules, failed_paths


def _load_module_from_file(file_path: Path) -> str | None:
    """
    Load a Python module from a file path.

    Args:
        file_path: Path to the Python file

    Returns:
        Module name if successfully loaded, None otherwise
    """
    try:
        # Use the file stem as module name
        module_name = file_path.stem

        # Load the module specification
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            return None

        # Create and execute the module
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        module_path = os.path.dirname(os.path.abspath(file_path))
        sys.path.append(module_path)
        spec.loader.exec_module(module)

        return module_name

    except Exception as e:
        raise flyte.errors.ModuleLoadError(f"Failed to load module from {file_path}: {e}") from e


def local_sys_paths_env(root_dir: Path) -> dict[str, str]:
    """
    Mirror the local `sys.path` entries that live under `root_dir` as the `FLYTE_SYS_PATH` env var.

    Entries are rewritten relative to `root_dir` (`./examples/foo`) so `adjust_sys_path` can re-add them
    at runtime, where the code bundle is extracted into the working directory. This is what lets a task or app
    module import its sibling files (`from _agent import ...`) when it was loaded from a subdirectory of the
    root directory.
    """
    root_dir_abs = Path(root_dir).resolve()
    value = ":".join(
        f"./{Path(path).relative_to(root_dir_abs)}" for path in sys.path if Path(path).is_relative_to(root_dir_abs)
    )
    return {FLYTE_SYS_PATH: value}


def adjust_sys_path(additional_paths: List[str] | None = None):
    """
    Adjust sys.path to include local sys.path entries under the root directory.
    """
    if "." not in sys.path or os.getcwd() not in sys.path:
        sys.path.insert(0, ".")
        logger.info(f"Added {os.getcwd()} to sys.path")
    entries = [p for p in os.environ.get(FLYTE_SYS_PATH, "").split(":") if p and p not in sys.path]
    for p in reversed(entries):
        sys.path.insert(0, p)
        logger.info(f"Added {p} to sys.path")
    if additional_paths:
        for p in additional_paths:
            if p and p not in sys.path:
                sys.path.insert(0, p)
                logger.info(f"Added {p} to sys.path")

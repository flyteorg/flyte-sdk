import copy
import hashlib
import inspect
import json
import os
import pathlib
import shutil
from dataclasses import fields, replace
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union

from flyteidl2.core import tasks_pb2

from flyte import Image, storage
from flyte._cache.cache import VersionParameters, cache_from_request
from flyte._cache.policy_function_body import FunctionBodyPolicy
from flyte._logging import logger
from flyte._task import TaskTemplate
from flyte.io import Dir, File
from flyte.models import NativeInterface, SerializationContext


def _extract_command_key(cmd: str, **kwargs) -> List[Any] | None:
    """
    Extract the key from the command using regex.
    """
    import re

    input_regex = r"\{\{\.inputs\.([a-zA-Z0-9_]+)\}\}"
    return re.findall(input_regex, cmd)


def _extract_path_command_key(cmd: str, input_data_dir: Optional[str]) -> Optional[str]:
    """
    Extract the key from the path-like command using regex.
    """
    import re

    input_data_dir = input_data_dir or ""
    input_regex = rf"{re.escape(input_data_dir)}/([\w\-.]+)"  # captures file or dir names

    match = re.search(input_regex, cmd)
    if match:
        return match.group(1)
    return None


def _image_identity(image: Union[str, Image, None]) -> str:
    if image is None or isinstance(image, str):
        return image or ""
    try:
        return image.uri
    except Exception:
        return repr(image)


class ContainerBodyPolicy:
    """
    Cache policy that versions a container task by what it actually runs: its image,
    command and arguments, and how its inputs and outputs are staged (data directories,
    metadata format and file input layout).

    The default `FunctionBodyPolicy` hashes a Python function's source, but a container
    task has no Python function, so that policy returns an empty version for every
    container task. Without this policy, editing the command/script or changing the
    image of a cached container task keeps hitting the old cache entry.

    `env_vars` are left out on purpose, as `FunctionBodyPolicy` leaves them out for
    function tasks. An image is identified by its URI, so a mutable tag (e.g.
    `alpine:latest`) keeps the same version when the tag moves to a new image.

    The policy holds the values it hashes, not the task, so a `Cache` copied onto
    another task doesn't stay bound to this one.
    """

    def __init__(self, image: Union[str, Image, None], spec: Dict[str, Any]):
        self._image = image
        self._spec = spec

    def get_version(self, salt: str, params: VersionParameters) -> str:
        image = params.image
        # Serialization passes task.image, which TaskTemplate has already resolved from "auto"
        # to the base Image. Fall back to the image resolved at construction if a caller passes
        # no image or the literal "auto", so the version still follows the base image.
        if image is None or image == "auto":
            image = self._image
        body = json.dumps({"image": _image_identity(image), **self._spec}, sort_keys=True)
        return hashlib.sha256((body + salt).encode("utf-8")).hexdigest()


class ContainerTask(TaskTemplate):
    """
    This is an intermediate class that represents Flyte Tasks that run a container at execution time. This is the vast
    majority of tasks - the typical `@task` decorated tasks; for instance, all run a container. An example of
    something that doesn't run a container would be something like the Athena SQL task.

    Args:
        name: Name of the task
        image: The container image to use for the task. This can be a string or an Image object.
        command: The command to run in the container. This can be a list of strings or a single string.
        inputs: The inputs to the task. This is a dictionary of input names to types.
        arguments: The arguments to pass to the command. This is a list of strings.
        outputs: The outputs of the task. This is a dictionary of output names to types.
        input_data_dir: The directory where the input data is stored. This is a string or a Path object.
        output_data_dir: The directory where the output data is stored. This is a string or a Path object.
        metadata_format: The format of the output file. This can be "JSON", "YAML", or "PROTO".
        local_logs: If True, logs will be printed to the console in the local execution.
        file_input_layout: How CoPilot stages File / list[File] inputs on disk.
            "DIRECT" (default) uses the bare path/index; "NAMED_DIR" preserves each input's
            original basename (and extension), so extension-sniffing tools work.
        data_loading: If True (default), CoPilot downloads inputs into `input_data_dir` before the
            container starts and uploads outputs from `output_data_dir` after it exits. Set False for
            a container that reads its inputs from template arguments (e.g. "{{.inputs.x}}") and
            writes its outputs itself (e.g. to "{{.outputPrefix}}"): no CoPilot containers are added
            to the pod. Only affects remote execution.
    """

    MetadataFormat = Literal["JSON", "YAML", "PROTO"]

    def __init__(
        self,
        name: str,
        image: Union[str, Image],
        command: List[str],
        inputs: Optional[Dict[str, Type]] = None,
        arguments: Optional[List[str]] = None,
        outputs: Optional[Dict[str, Type]] = None,
        input_data_dir: str | pathlib.Path = "/var/inputs",
        output_data_dir: str | pathlib.Path = "/var/outputs",
        metadata_format: MetadataFormat = "JSON",
        local_logs: bool = True,
        file_input_layout: Literal["DIRECT", "NAMED_DIR"] = "DIRECT",
        data_loading: bool = True,
        **kwargs,
    ):
        super().__init__(
            task_type="raw-container",
            name=name,
            image=image,
            interface=NativeInterface(
                {k: (v, inspect.Parameter.empty) for k, v in inputs.items()} if inputs else {},
                outputs or {},
            ),
            **kwargs,
        )
        self._image = image
        if isinstance(image, str):
            if image == "auto":
                self._image = Image.from_debian_base()
            else:
                self._image = Image.from_base(image)

        if command and any(not isinstance(c, str) for c in command):
            raise ValueError("All elements in the command list must be strings.")
        if arguments and any(not isinstance(a, str) for a in arguments):
            raise ValueError("All elements in the arguments list must be strings.")
        self._cmd = command
        self._args = arguments
        self._input_data_dir = input_data_dir
        if isinstance(input_data_dir, str):
            self._input_data_dir = pathlib.Path(input_data_dir)
        self._output_data_dir = output_data_dir
        if isinstance(output_data_dir, str):
            self._output_data_dir = pathlib.Path(output_data_dir)
        self._metadata_format = metadata_format
        self._inputs = inputs
        self._outputs = outputs
        self.local_logs = local_logs
        self._file_input_layout = file_input_layout
        self._data_loading = data_loading
        self._version_cache()

    def _replace(self, **changes: Any) -> "ContainerTask":
        """
        Return a copy of this task with `changes` applied, for `override`.

        `dataclasses.replace` can't rebuild a `ContainerTask`: `__init__` takes `command` and the like, not the
        dataclass's fields. So the copy keeps them, and what `__init__` derives from the fields is derived again.
        """
        unknown = changes.keys() - {f.name for f in fields(self) if f.init}
        if unknown:
            raise TypeError(f"{type(self).__name__} has no fields {sorted(unknown)} to override")
        new = copy.copy(self)
        for name, value in changes.items():
            setattr(new, name, value)
        new.__post_init__()
        new._version_cache()
        return new

    def _version_cache(self) -> None:
        # "auto" caching versions a task by its Python function body, which a container task
        # doesn't have. Version it by what the container runs instead, keeping any other
        # policies the caller supplied. Explicit "override" versions are left untouched.
        cache = cache_from_request(self.cache)
        if cache.behavior == "auto":
            existing = cache.policies if isinstance(cache.policies, list) else [cache.policies]
            policies = [
                p for p in existing if p is not None and not isinstance(p, (FunctionBodyPolicy, ContainerBodyPolicy))
            ]
            spec: Dict[str, Any] = {
                "command": list(self._cmd or []),
                "args": list(self._args or []),
                "input_data_dir": str(self._input_data_dir),
                "output_data_dir": str(self._output_data_dir),
                "metadata_format": self._metadata_format,
                "file_input_layout": self._file_input_layout,
            }
            # Only when disabled, so tasks that leave it at the default keep their cache version.
            if not self._data_loading:
                spec["data_loading"] = False
            self.cache = replace(cache, policies=[ContainerBodyPolicy(self._image, spec), *policies])

    def _render_command_and_volume_binding(self, cmd: str, **kwargs) -> Tuple[str, Dict[str, Dict[str, str]]]:
        """
        We support template-style references to inputs, e.g., "{{.inputs.infile}}".

        For FlyteFile and FlyteDirectory commands, e.g., "/var/inputs/inputs", we extract the key from strings that
         begin with the specified `input_data_dir`.
        """
        from flyte.io import Dir, File

        volume_binding: Dict[str, Dict[str, str]] = {}
        path_k = _extract_path_command_key(cmd, str(self._input_data_dir))
        keys = [path_k] if path_k else _extract_command_key(cmd)

        command = cmd

        if keys:
            for k in keys:
                input_val = kwargs.get(k)
                # TODO: Add support file and directory transformer first
                if input_val and type(input_val) in [File, Dir]:
                    if not path_k:
                        raise AssertionError(
                            "File and Directory commands should not use the template syntax "
                            "like this: {{.inputs.infile}}\n"
                            "Please use a path-like syntax, such as: /var/inputs/infile.\n"
                            "This requirement is due to how Flyte Propeller processes template syntax inputs."
                        )
                    # Under NAMED_DIR, File inputs stage into a per-input directory
                    # (handled in execute); don't direct-bind them here. Dir
                    # inputs still bind directly.
                    if self._file_input_layout == "NAMED_DIR" and type(input_val) is File:
                        continue
                    local_flyte_file_or_dir_path = input_val.path
                    remote_flyte_file_or_dir_path = os.path.join(self._input_data_dir, k)  # type: ignore
                    volume_binding[local_flyte_file_or_dir_path] = {
                        "bind": remote_flyte_file_or_dir_path,
                        "mode": "rw",
                    }
                else:
                    # Normalize booleans to lowercase so local template
                    # substitution matches the string form used by
                    # container/runtime execution ("true"/"false")
                    # instead of Python's "True"/"False".
                    rendered = str(input_val).lower() if isinstance(input_val, bool) else str(input_val)
                    command = command.replace(f"{{{{.inputs.{k}}}}}", rendered)
        else:
            command = cmd

        return command, volume_binding

    def _prepare_command_and_volumes(
        self, cmd_and_args: List[str], **kwargs
    ) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
        """
        Prepares the command and volume bindings for the container based on input arguments and command templates.

        Parameters:
        - cmd_and_args (List[str]): The command and arguments to prepare.
        - **kwargs: Keyword arguments representing task inputs.

        - Tuple[List[str], Dict[str, Dict[str, str]]]: A tuple containing the prepared commands and volume bindings.
        """

        commands = []
        volume_bindings = {}

        for cmd in cmd_and_args:
            command, volume_binding = self._render_command_and_volume_binding(cmd, **kwargs)
            commands.append(command)
            volume_bindings.update(volume_binding)

        return commands, volume_bindings

    def _pull_image_if_not_exists(self, client, image: str):
        try:
            if not client.images.list(filters={"reference": image}):
                logger.info(f"Pulling image: {image} for container task: {self.name}")
                client.images.pull(image)
        except Exception as e:
            logger.error(f"Failed to pull image {image}: {e!s}")
            raise

    def _string_to_timedelta(self, s: str):
        import datetime
        import re

        regex = r"(?:(\d+) days?, )?(?:(\d+):)?(\d+):(\d+)(?:\.(\d+))?"
        parts = re.match(regex, s)
        if not parts:
            raise ValueError("Invalid timedelta string format")

        days = int(parts.group(1)) if parts.group(1) else 0
        hours = int(parts.group(2)) if parts.group(2) else 0
        minutes = int(parts.group(3)) if parts.group(3) else 0
        seconds = int(parts.group(4)) if parts.group(4) else 0
        microseconds = int(parts.group(5)) if parts.group(5) else 0

        return datetime.timedelta(
            days=days,
            hours=hours,
            minutes=minutes,
            seconds=seconds,
            microseconds=microseconds,
        )

    async def _convert_output_val_to_correct_type(
        self, output_path: pathlib.Path, output_val: Any, output_type: Type
    ) -> Any:
        import datetime

        if issubclass(output_type, bool):
            return output_val.lower() != "false"
        elif issubclass(output_type, datetime.datetime):
            return datetime.datetime.fromisoformat(output_val)
        elif issubclass(output_type, datetime.timedelta):
            return self._string_to_timedelta(output_val)
        elif issubclass(output_type, File):
            return await File.from_local(output_path)
        elif issubclass(output_type, Dir):
            return await Dir.from_local(output_path)
        else:
            return output_type(output_val)

    async def _get_output(self, output_directory: pathlib.Path) -> Tuple[Any]:
        output_items = []
        if self._outputs:
            for k, output_type in self._outputs.items():
                output_path = output_directory / k

                # File/Dir outputs are rebuilt from the path, so only scalar
                # outputs should be read back as text here.
                if isinstance(output_type, type) and issubclass(output_type, (File, Dir)):
                    output_val = None
                elif os.path.isfile(output_path):
                    with output_path.open("r") as f:
                        output_val = f.read()
                else:
                    output_val = None

                parsed = await self._convert_output_val_to_correct_type(output_path, output_val, output_type)
                output_items.append(parsed)
        # return a tuple so that each element is treated as a separate output.
        # this allows flyte to map the user-defined output types (dict) to individual values.
        # if we returned a list instead, it would be treated as a single output.
        return tuple(output_items)

    def _prepare_execution_volumes(
        self, output_directory: pathlib.Path, **kwargs
    ) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
        """
        Build the command list and full set of Docker volume bindings for a local run.

        This is the Docker-independent half of execute(): it renders command templates,
        stages File / list[File] / Dir inputs into the layout CoPilot uses remotely, and
        binds the output directory.
        """

        # Normalize the input and output directories
        self._input_data_dir = os.path.normpath(self._input_data_dir) if self._input_data_dir else ""
        self._output_data_dir = os.path.normpath(self._output_data_dir) if self._output_data_dir else ""

        cmd_and_args = (self._cmd or []) + (self._args or [])
        commands, volume_bindings = self._prepare_command_and_volumes(cmd_and_args, **kwargs)

        # Stage File / list[File] inputs into a per-input directory, mirroring how
        # CoPilot stages them remotely for the chosen layout so `--local` matches:
        #   NAMED_DIR -> keep each file's original basename (and extension), so
        #               extension-sniffing tools (salmon, STAR, ...) work without
        #               the wrapper renaming anything; collisions get an index prefix.
        #   DIRECT    -> bare index names (0, 1, ...), matching CoPilot's default.
        # A single File is staged into a dir only under NAMED_DIR; under DIRECT it
        # binds directly at /var/inputs/<name>. Dir inputs always bind directly.
        named = self._file_input_layout == "NAMED_DIR"

        def _stage_files_into_dir(items: list) -> str:
            local_dir = storage.get_random_local_directory()
            used: set[str] = set()
            for i, item in enumerate(items):
                if named:
                    base = (item.name or os.path.basename(item.path)) or str(i)
                    name = base
                    n = 1
                    while name in used:
                        name = f"{n}_{base}"
                        n += 1
                    used.add(name)
                    target = pathlib.Path(local_dir) / name
                else:
                    target = pathlib.Path(local_dir) / str(i)
                shutil.copy2(item.path, target)
            return str(local_dir)

        for k, v in kwargs.items():
            remote_path = os.path.join(str(self._input_data_dir), k)
            if isinstance(v, File):
                if named:
                    volume_bindings[_stage_files_into_dir([v])] = {"bind": remote_path, "mode": "rw"}
                elif v.path not in volume_bindings:
                    volume_bindings[v.path] = {"bind": remote_path, "mode": "rw"}
            elif isinstance(v, Dir):
                if v.path not in volume_bindings:
                    volume_bindings[v.path] = {"bind": remote_path, "mode": "rw"}
            elif isinstance(v, list) and v and all(isinstance(item, File) for item in v):
                volume_bindings[_stage_files_into_dir(v)] = {"bind": remote_path, "mode": "rw"}

        volume_bindings[str(output_directory)] = {
            "bind": self._output_data_dir,
            "mode": "rw",
        }

        return commands, volume_bindings

    async def execute(self, **kwargs) -> Any:
        try:
            import docker
        except ImportError:
            raise ImportError("Docker is not installed. Please install Docker by running `pip install docker`.")

        output_directory = storage.get_random_local_directory()
        commands, volume_bindings = self._prepare_execution_volumes(output_directory, **kwargs)

        client = docker.from_env()
        if isinstance(self._image, str):
            raise AssertionError(f"Only Image objects are supported, not strings. Got {self._image} instead.")
        uri = self._image.uri
        self._pull_image_if_not_exists(client, uri)

        run_kwargs: Dict[str, Any] = {
            "volumes": volume_bindings,
            "detach": True,
        }

        if self.local_logs:
            logger.debug(f"Container command for task {self.name!r}: {commands!r}")

        # Rendering maps command + arguments 1:1, so the first len(command) entries are the command.
        n_cmd = len(self._cmd or [])
        if n_cmd:
            run_kwargs["entrypoint"] = commands[:n_cmd]

        container = client.containers.run(uri, command=commands[n_cmd:], **run_kwargs)

        # Wait for the container to finish the task
        # TODO: Add a 'timeout' parameter to control the max wait time for the container to finish the task.
        container.wait()

        if self.local_logs:
            logs = container.logs()
            for line in logs.splitlines():
                logger.debug(f"[Local Container {self.name!r}] {line!r}")

        output = await self._get_output(output_directory)

        container.remove()
        return output

    def data_loading_config(self, sctx: SerializationContext) -> Optional[tasks_pb2.DataLoadingConfig]:
        if not self._data_loading:
            return None
        literal_to_protobuf = {
            "JSON": tasks_pb2.DataLoadingConfig.JSON,
            "YAML": tasks_pb2.DataLoadingConfig.YAML,
            "PROTO": tasks_pb2.DataLoadingConfig.PROTO,
        }

        config = tasks_pb2.DataLoadingConfig(
            input_path=str(self._input_data_dir) if self._input_data_dir else None,
            output_path=str(self._output_data_dir) if self._output_data_dir else None,
            enabled=True,
            format=literal_to_protobuf.get(self._metadata_format, "JSON"),
        )
        # NAMED_DIR preserves each input's original basename; DIRECT (default) leaves the
        # field unset, so existing tasks keep working on older flyteidl2.
        if self._file_input_layout == "NAMED_DIR":
            if not hasattr(tasks_pb2.DataLoadingConfig, "NAMED_DIR"):
                raise ValueError(
                    "file_input_layout='NAMED_DIR' requires a newer flyteidl2 that includes "
                    "DataLoadingConfig.file_input_layout; please upgrade flyteidl2."
                )
            config.file_input_layout = tasks_pb2.DataLoadingConfig.NAMED_DIR
        return config

    def container_command(self, serialize_context: SerializationContext) -> List[str]:
        return list(self._cmd)

    def container_args(self, serialize_context: SerializationContext) -> List[str]:
        return list(self._args or [])

import re
import shlex
from dataclasses import dataclass, field
from typing import List

import rich.repr

from flyte.app import AppEnvironment
from flyte.app._parameter import Parameter
from flyte.app._types import Port
from flyte.models import SerializationContext


@rich.repr.auto
@dataclass(init=True, repr=True)
class ConnectorEnvironment(AppEnvironment):
    """
    Configure a connector environment for custom Flyte connectors.

    Example — single-file connector:

    ```python
    connector = flyte.app.ConnectorEnvironment(
        name="my-connector",
        image=image,
        include=["my_connector.py"],
    )
    ```

    Example — connector inside a package:

    ```python
    connector = flyte.app.ConnectorEnvironment(
        name="my-connector",
        image=image,
        include=["my_connector"],
    )
    ```

    Args:
        include: List of file paths to connector modules. Each path is converted
            to a Python module name and passed to the connector process via `--modules`.
            For example, `"my_connector/connector.py"` becomes module
            `"my_connector.connector"`.
    """

    type: str = "connector"
    port: int | Port = field(default=Port(port=8080, name="h2c"))

    def __post_init__(self):
        super().__post_init__()

    def container_args(self, serialize_context: SerializationContext) -> List[str]:
        if self.args is None:
            if isinstance(self.port, Port):
                port = self.port.port
            else:
                port = self.port
            base_args = ["c0", "--port", str(port), "--prometheus_port", "9092"]
            if self.include:
                for file_path in self.include:
                    # Convert file path to dotted module name (e.g. my_connector/connector.py -> my_connector.connector)
                    parts = [p for p in re.split(r"[\\/]", file_path.removesuffix(".py")) if p not in ("", ".")]
                    # `c0 --modules` is a click multiple option, so it has to be repeated for each module.
                    base_args.extend(["--modules", ".".join(parts)])
            return base_args
        return super().container_args(serialize_context)

    def container_cmd(
        self, serialize_context: SerializationContext, parameter_overrides: list[Parameter] | None = None
    ) -> List[str]:
        if isinstance(self.command, str):
            return shlex.split(self.command)
        elif isinstance(self.command, list):
            return self.command
        else:
            # command is None, use default from parent class
            return super().container_cmd(serialize_context, parameter_overrides)

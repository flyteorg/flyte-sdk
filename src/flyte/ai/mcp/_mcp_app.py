from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import rich.repr

import flyte.app
from flyte._image import Image
from flyte._resources import Resources
from flyte.app._types import Link
from flyte.models import SerializationContext

if TYPE_CHECKING:
    import uvicorn
    from mcp.server.fastmcp import FastMCP
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.routing import BaseRoute

# Named so the CLI and any other caller can share one definition instead of
# repeating the literal and letting the two drift apart.
MCPTransport = Literal["stdio", "sse", "streamable-http"]


@dataclass(kw_only=True, repr=True)
class MCPAppEnvironment(flyte.app.AppEnvironment):
    """Serve a FastMCP server over HTTP (Starlette + Uvicorn) or over stdio.

    Pass a configured `FastMCP` instance and optional HTTP layout settings.
    Install extras with `pip install 'flyte[mcp]'`.

    **HTTP layout** (`transport="streamable-http"` or `"sse"`)

    - `GET /health` — liveness/readiness JSON `{"status": "healthy"}`.
    - The MCP ASGI app is mounted at `mcp_mount_path` (default `/mcp`). With
      `transport="streamable-http"`, the session endpoint is `{mcp_mount_path}/mcp`.
      SSE transport uses `{mcp_mount_path}/sse` instead.

    **stdio** (`transport="stdio"`)

    Speaks JSON-RPC over the current process's stdin/stdout, for MCP clients that
    launch the server as a subprocess. There is no HTTP surface at all: no Starlette
    app, no `/health` route, no links, and `mcp_mount_path` is unused.

    stdio is a *local* transport and cannot be deployed or served via
    `flyte.serve` — that path runs the server on a background thread and polls
    an HTTP health check, neither of which applies to a process-bound stdio stream.
    Run it directly instead:

    ```python
    env = MCPAppEnvironment(name="my-mcp", mcp=mcp, transport="stdio")
    env.run_stdio()
    ```

    Anything written to stdout corrupts the JSON-RPC stream, so route logging and
    diagnostics to stderr.
    """

    type: str = "MCPApp"

    mcp: FastMCP

    mcp_mount_path: str = "/mcp"
    transport: MCPTransport = "streamable-http"
    uvicorn_config: uvicorn.Config | None = None

    _starlette_app: Starlette | None = field(init=False, default=None)

    def __post_init__(self):
        if getattr(self, "image", None) in (None, "auto"):
            self.image = Image.from_debian_base().with_pip_packages("mcp", "starlette", "uvicorn")
        if getattr(self, "resources", None) is None:
            self.resources = Resources(cpu=1, memory="512Mi")

        super().__post_init__()

        if self.transport not in ["stdio", "sse", "streamable-http"]:
            raise ValueError("transport must be either 'stdio', 'sse', or 'streamable-http'.")

        if not isinstance(self.mcp_mount_path, str) or not self.mcp_mount_path.startswith("/"):
            raise ValueError("mcp_mount_path must be an absolute path starting with '/'.")

        if self.transport == "stdio":
            # No HTTP surface exists for stdio, so build no Starlette app and advertise
            # no links. ``_server`` stays ``None``: flyte.serve() would run it on a
            # background thread and wait on an HTTP health check that never comes up, so
            # we let serve() fail fast rather than hang. Callers use run_stdio().
            return

        self._starlette_app = self._create_starlette_app()

        default_links = [
            Link(path=self._mcp_endpoint_path, title="MCP Endpoint", is_relative=True),
            Link(path="/health", title="Health", is_relative=True),
        ]
        # `clone_with` reruns this on links that already hold them.
        self.links = [*(link for link in default_links if link not in self.links), *self.links]

        self._server = self._starlette_app_server

    async def run_stdio_async(self) -> None:
        """Serve MCP over this process's stdin/stdout until the client disconnects.

        Validates the transport and then delegates to the wrapped `FastMCP`,
        whose method of the same name does the actual serving.

        Raises:
            ValueError: if `transport` is not `"stdio"`.
        """

        if self.transport != "stdio":
            raise ValueError(
                f"run_stdio_async() requires transport='stdio', got {self.transport!r}. "
                "Serve HTTP transports with flyte.serve() instead."
            )
        await self.mcp.run_stdio_async()

    def run_stdio(self) -> None:
        """Blocking wrapper around `MCPAppEnvironment.run_stdio_async`, for use as a process entry point."""
        import anyio

        anyio.run(self.run_stdio_async)

    @property
    def _mcp_endpoint_path(self) -> str:
        """Path of the MCP session endpoint: what a client puts after the host in its server URL."""
        if self.transport == "streamable-http":
            return f"{self.mcp_mount_path}/mcp"
        if self.transport == "sse":
            return f"{self.mcp_mount_path}/sse"
        return self.mcp_mount_path

    @property
    def _mcp_server(self) -> FastMCP:
        """Alias for `MCPAppEnvironment.mcp` (matches historical attribute name)."""
        return self.mcp

    def _starlette_middleware(self) -> list[Middleware]:
        """Return Starlette middleware to install on the app.

        Subclasses may override to inject middleware (e.g. authentication).
        Defaults to an empty list.
        """
        return []

    def _starlette_routes(self) -> list[BaseRoute]:
        """Return extra Starlette routes to serve beside the MCP mount and `/health`.

        Subclasses may override to add endpoints (e.g. OAuth metadata documents).
        Defaults to an empty list.
        """
        return []

    async def _starlette_lifespan_startup(self) -> None:
        """Hook invoked during Starlette lifespan startup, before requests are served.

        Subclasses may override to perform async startup (e.g. `flyte.init_passthrough`).
        Defaults to a no-op.
        """
        return None

    def _create_starlette_app(self) -> Starlette:
        try:
            from starlette.applications import Starlette
            from starlette.responses import JSONResponse
            from starlette.routing import Mount, Route
        except ModuleNotFoundError as e:  # pragma: no cover
            raise ModuleNotFoundError(
                "starlette is not installed. Please install 'flyte[mcp]' to use MCPAppEnvironment."
            ) from e

        async def _health(_: Any) -> JSONResponse:
            return JSONResponse({"status": "healthy"})

        mcp_asgi = None
        if self.transport == "sse":
            if hasattr(self.mcp, "sse_app"):
                mcp_asgi = self.mcp.sse_app()
            else:  # pragma: no cover
                raise RuntimeError("FastMCP does not expose sse_app(); cannot use transport='sse'.")
        elif hasattr(self.mcp, "streamable_http_app"):
            mcp_asgi = self.mcp.streamable_http_app()
        elif hasattr(self.mcp, "sse_app"):  # pragma: no cover
            mcp_asgi = self.mcp.sse_app()
        else:  # pragma: no cover
            raise RuntimeError("FastMCP does not expose an ASGI app (expected streamable_http_app or sse_app).")

        routes = [
            Mount(self.mcp_mount_path, app=mcp_asgi),
            Route("/health", endpoint=_health, methods=["GET"]),
            *self._starlette_routes(),
        ]

        @asynccontextmanager
        async def lifespan(_app: Starlette):
            await self._starlette_lifespan_startup()
            async with mcp_asgi.router.lifespan_context(mcp_asgi):
                yield

        return Starlette(routes=routes, lifespan=lifespan, middleware=self._starlette_middleware())

    async def _starlette_app_server(self):
        try:
            import uvicorn
        except ModuleNotFoundError as e:  # pragma: no cover
            raise ModuleNotFoundError("uvicorn is not installed. Please install 'flyte[mcp]' to serve this app.") from e

        assert self._starlette_app is not None
        port = cast(flyte.app.Port, self.port).port
        if self.uvicorn_config is None:
            self.uvicorn_config = uvicorn.Config(self._starlette_app, port=port)
        elif self.uvicorn_config.port is None:
            self.uvicorn_config.port = port

        await uvicorn.Server(self.uvicorn_config).serve()

    def container_command(self, serialization_context: SerializationContext) -> list[str]:
        return []

    def __rich_repr__(self) -> rich.repr.Result:
        yield "name", self.name
        yield "type", self.type
        yield "mcp_mount_path", self.mcp_mount_path

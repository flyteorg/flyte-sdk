import contextvars
import random
import re
import string
from uuid import uuid4

import flyte
from flyte._logging import logger
from flyte.remote._client._connect_compat import request_headers

ALPHABET = string.ascii_lowercase + string.digits
_SAFE_CLIENT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_SAFE_COMMAND_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

_CLIENT_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("flyte_client", default="sdk")
_COMMAND_VAR: contextvars.ContextVar[str | None] = contextvars.ContextVar("flyte_command", default=None)


def set_client_metadata(
    client: str, command: str | None = None
) -> tuple[contextvars.Token[str], contextvars.Token[str | None]]:
    """Set zero-PII client attribution metadata for outgoing RPCs in the current context.

    Only bounded ASCII identifiers (e.g. ``client="cli"``, ``command="run"``) are accepted;
    invalid values fall back to ``"sdk"`` / ``None`` so user arguments or paths are never sent.
    """
    safe_client = client.strip().lower() if isinstance(client, str) else ""
    if not _SAFE_CLIENT_RE.match(safe_client):
        safe_client = "sdk"

    safe_command: str | None = None
    if isinstance(command, str):
        candidate = command.strip().lower()
        if _SAFE_COMMAND_RE.match(candidate):
            safe_command = candidate

    return _CLIENT_VAR.set(safe_client), _COMMAND_VAR.set(safe_command)


def reset_client_metadata(tokens: tuple[contextvars.Token[str], contextvars.Token[str | None]]) -> None:
    """Restore previous client attribution metadata."""
    client_token, command_token = tokens
    _CLIENT_VAR.reset(client_token)
    _COMMAND_VAR.reset(command_token)


def fast_short_id():
    return "".join(random.choices(ALPHABET, k=4))


def _generate_request_id() -> str:
    """
    Generate a request ID based on the current Flyte context.
    If running within a Flyte task context, creates a request ID using the action's unique_id_str method.
    Otherwise, falls back to a UUID4.
    """
    ctx = flyte.ctx()
    if ctx and ctx.action:
        return ctx.action.unique_id_str(salt=fast_short_id())
    return str(uuid4())


class DefaultMetadataInterceptor:
    """Injects request-id and zero-PII client metadata headers into every outgoing RPC.

    Attached headers (preserved if already set by the caller):
    - ``x-request-id``: correlation ID for the request
    - ``x-flyte-client``: client surface (``"sdk"`` or ``"cli"``)
    - ``x-flyte-sdk-version``: installed ``flyte`` SDK version
    - ``x-flyte-command``: CLI subcommand name (only when invoked via the CLI)

    Implements the connectrpc MetadataInterceptor protocol:
    - on_start(ctx) -> token
    - on_end(token, ctx, error) -> None
    """

    async def on_start(self, ctx) -> None:
        headers = request_headers(ctx)
        if headers.get("x-request-id") is None:
            rid = _generate_request_id()
            logger.debug(f"request-id: {rid}")
            headers["x-request-id"] = rid

        if headers.get("x-flyte-client") is None:
            headers["x-flyte-client"] = _CLIENT_VAR.get()

        if headers.get("x-flyte-sdk-version") is None:
            version = flyte.version()
            if version:
                headers["x-flyte-sdk-version"] = version

        command = _COMMAND_VAR.get()
        if command and headers.get("x-flyte-command") is None:
            headers["x-flyte-command"] = command

        return None

    async def on_end(self, token, ctx, error) -> None:
        pass

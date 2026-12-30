from __future__ import annotations

from flyte._context import ctx


def llm_gateway_headers() -> dict[str, str]:
    """Return the headers that attribute an LLM call to the current action.

    The Union LLM gateway reads these headers to record which project, domain, run and action made a call.
    They work with any client that accepts custom headers, such as the OpenAI client.

    Call this function inside a running task, not at submission time, when the context holds template strings
    and not the real names. A client that is shared between actions, for example in a reusable
    container, must pass the headers on each request (`extra_headers`) and not once on the client
    (`default_headers`).

    Example:
        ```python
        from flyte.ai import llm_gateway_headers

        @env.task
        async def ask(question: str) -> str:
            client = AsyncOpenAI(base_url=GATEWAY_URL, default_headers=llm_gateway_headers())
            ...
        ```

    Returns:
        The `X-Union-Project`, `X-Union-Domain`, `X-Union-Run` and `X-Union-Action` headers. A header is left out
        when the action has no value for it, as in a local run without a project, or when the value is not printable
        ASCII, which HTTP clients reject. Outside a task the dict is empty.
    """
    action = ctx().action
    if action is None:
        return {}
    headers = {
        "X-Union-Project": action.project,
        "X-Union-Domain": action.domain,
        "X-Union-Run": action.run_name,
        "X-Union-Action": action.name,
    }
    return {name: value for name, value in headers.items() if value and value.isascii() and value.isprintable()}

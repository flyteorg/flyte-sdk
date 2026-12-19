"""One app environment that receives webhooks from every supported provider.

`WebhookAppEnvironment` serves a setup dashboard at `/` and a verified receiver
at `/webhook/{provider}`. Deliveries are authenticated with the provider's own
scheme, normalized into a `WebhookEvent`, and dispatched to handlers registered
with `on_event`.

```python
import flyte
from flyte.extras.webhooks import run_once
from flyteplugins.github import GitHubProvider, events

# Each provider's secret is mounted for you, from its default_secret_env.
app_env = WebhookAppEnvironment(name="saas-webhooks", providers=[GitHubProvider()])

@app_env.on_event(events.PullRequest.OPENED)
async def triage(event: WebhookEvent):
    import flyte.remote as remote

    task = remote.Task.get(name="github-triage.triage_pr", auto_version="latest")
    result = await run_once.aio(task, key=event.dedupe_key(), repo=event.scope)
    return {"run": result.run.name}

flyte.serve(app_env)
```

Handlers must `await run_once.aio(...)`: the blocking form stalls the
app's event loop, and webhook senders time deliveries out in seconds.
"""

from __future__ import annotations

import html
import logging
import os
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Sequence

from flyte._secret import Secret, secrets_from_request
from flyte.app.extras import FastAPIAppEnvironment

from ._event import WebhookEvent
from ._event_type import EventType
from ._provider import Provider

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)

#: Handler signature: receives a `WebhookEvent`, returns optional result JSON.
EventHandler = Callable[[WebhookEvent], Awaitable[dict[str, Any] | None]]


@dataclass(kw_only=True)
class WebhookAppEnvironment(FastAPIAppEnvironment):
    """Dashboard plus a verified webhook receiver for one or more providers.

    Args:
        name: App environment name, and the app name on the platform.
        providers: Which providers to accept, by name (`github`, `slack`,
            `linear`, `clickup`, `jira`). Each gets a route at
            `{webhook_prefix}/{name}`; anything not listed 404s.
        scopes: Optional allowlist of repositories / channels / teams / lists /
            project keys. Events from anywhere else are acknowledged but not
            dispatched, as are events carrying no scope at all — an allowlist
            cannot vouch for an event it cannot attribute.
        webhook_prefix: URL prefix for the receiver routes.
        require_signature: Reject deliveries that fail verification. When True
            and a provider's secret is not mounted, that provider's deliveries
            are refused with an explanatory error. Set False for local
            development only.
        secrets: Extra secrets to mount. Each provider's own secret is added
            automatically from its `default_secret_env`, so it only needs naming
            here to point it at a secret stored under a different key.
        max_recent_events: Size of the in-memory buffer shown on the dashboard.
        event_handlers: Optional initial `(pattern, handler)` list; prefer the
            `on_event` decorator.
    """

    # Defaulted to None and built in __post_init__, unlike the base class which
    # requires an app up front — callers configure providers, not FastAPI.
    app: FastAPI | None = None  # type: ignore[assignment]
    providers: Sequence[Provider] = ()
    scopes: list[str] = field(default_factory=list)
    webhook_prefix: str = "/webhook"
    require_signature: bool = True
    max_recent_events: int = 200
    event_handlers: list[tuple[str, EventHandler]] = field(default_factory=list)

    recent_events: deque[WebhookEvent] = field(init=False, repr=False)

    def __post_init__(self):
        if not self.providers:
            raise ValueError(
                "configure at least one provider, e.g. "
                "`from flyteplugins.github import GitHubProvider` then `providers=[GitHubProvider()]`"
            )
        bad = [p for p in self.providers if not isinstance(p, Provider)]
        if bad:
            raise TypeError(f"providers must be Provider instances, got {bad!r}")
        duplicates = {p.name for p in self.providers if [q.name for q in self.providers].count(p.name) > 1}
        if duplicates:
            raise ValueError(f"more than one provider named {sorted(duplicates)}; each name owns one route")
        self.secrets = self._with_provider_secrets()
        self.recent_events = deque(maxlen=self.max_recent_events)
        if self.app is None:
            self.app = self._build_app()
        super().__post_init__()
        import flyte.app

        dashboard_link = flyte.app.Link(path="/", title="Setup Dashboard", is_relative=True)
        # `clone_with` reruns this on links that already hold it.
        if dashboard_link not in self.links:
            self.links = [dashboard_link, *self.links]

    def _with_provider_secrets(self) -> list[str | Secret]:
        """Mount each provider's secret, unless the caller already declared it.

        A provider knows which environment variable it reads, so naming it again
        in `secrets=` is duplication the app can do itself. Anything the caller
        did declare wins, which is how you point a provider at a secret stored
        under a different key.
        """
        declared: list[str | Secret] = []
        # secrets_from_request normalizes strings to Secret, so everything below
        # can assume the richer type even though the field accepts either.
        resolved = list(secrets_from_request(self.secrets)) if self.secrets else []
        # A secret with no explicit as_env_var still lands as its key, uppercased.
        mounted = {(s.as_env_var or s.key).replace("-", "_").upper() for s in resolved}
        declared.extend(resolved)
        for provider in self.providers:
            if provider.secret_env not in mounted:
                declared.append(Secret(key=provider.secret_env, as_env_var=provider.secret_env))
                mounted.add(provider.secret_env)
        return declared

    @property
    def _by_name(self) -> dict[str, Provider]:
        return {p.name: p for p in self.providers}

    # ------------------------------------------------------------------
    # handler registration
    # ------------------------------------------------------------------

    def on_event(
        self,
        event_type: str | type[EventType] = "",
        *,
        action: str | None = None,
    ) -> Callable[[EventHandler], EventHandler]:
        """Register an async handler for webhook events.

        Args:
            event_type: The event to match. Prefer the typed constants in the
                provider plugin's `events` module — `events.PullRequest.OPENED`
                for one action, `events.PullRequest.ANY` for every action on
                that type. An `EventType` class works too and means its `ANY`.
                Raw strings still work, which is the escape hatch for events
                the constants do not cover yet. An empty string matches every
                event from every configured provider.
            action: The user-defined half of an event, for providers that
                split type and action but cannot enumerate the actions — a
                Slack button's `action_id`, a shortcut's `callback_id`, a
                slash command's name. `on_event(Interaction.BLOCK_ACTIONS,
                action="approve")` matches exactly one button where the bare
                constant matches them all. A leading `/` is dropped, so a
                slash command reads the way Slack displays it:
                `on_event(events.Command, action="/deploy")`.

        Returns:
            A decorator that registers the handler and returns it unchanged.
        """
        if isinstance(event_type, type) and issubclass(event_type, EventType):
            if "ANY" not in event_type.__members__:
                raise ValueError(
                    f"{event_type.__name__} has no ANY member; pass one of its constants instead, "
                    f"e.g. {event_type.__name__}.{next(iter(event_type.__members__))}"
                )
            pattern = event_type.__members__["ANY"].value
        else:
            pattern = str(event_type)

        if action is not None:
            if not pattern:
                raise ValueError(
                    "action= needs an event type to qualify, e.g. on_event(Interaction.BLOCK_ACTIONS, ...)"
                )
            if "." in pattern:
                raise ValueError(
                    f"{pattern!r} already names an action; drop action={action!r} or start from the bare type"
                )
            pattern = f"{pattern}.{action.lstrip('/')}"

        def decorator(fn: EventHandler) -> EventHandler:
            self.event_handlers.append((pattern, fn))
            return fn

        return decorator

    def _matches(self, pattern: str, event: WebhookEvent) -> bool:
        if not pattern:
            return True
        return pattern == event.event_type or pattern == event.qualified_type

    # ------------------------------------------------------------------
    # FastAPI app construction
    # ------------------------------------------------------------------

    def _build_app(self) -> FastAPI:
        try:
            from fastapi import FastAPI, Request
            from fastapi.responses import HTMLResponse
        except ModuleNotFoundError as exc:  # pragma: no cover - depends on extras
            raise ModuleNotFoundError(
                "fastapi is not installed. Install 'flyteplugins-webhooks[app]' to use WebhookAppEnvironment."
            ) from exc

        app = FastAPI(
            title=f"{self.name} — SaaS webhooks",
            description="Setup dashboard and verified webhook receiver.",
            version="1.0.0",
        )

        @app.get("/healthz")
        async def healthz() -> dict[str, str]:
            return {"status": "healthy"}

        @app.get("/api/status")
        async def status() -> dict[str, Any]:
            return self._status_payload()

        @app.get("/api/events")
        async def events() -> list[dict[str, Any]]:
            return [e.model_dump(mode="json", exclude={"payload"}) for e in reversed(self.recent_events)]

        # Routes taking `request` are registered via add_api_route with concrete
        # annotations; this module uses string annotations, which FastAPI cannot
        # resolve for closures defined inside a method.
        async def dashboard(request):  # type: ignore[no-untyped-def]
            return self._dashboard_html(str(request.base_url).rstrip("/"))

        dashboard.__annotations__ = {"request": Request}
        app.add_api_route("/", dashboard, methods=["GET"], response_class=HTMLResponse)

        async def receive(request):  # type: ignore[no-untyped-def]
            return await self._handle(request.path_params["provider"], request)

        receive.__annotations__ = {"request": Request}
        app.add_api_route(f"{self.webhook_prefix}/{{provider}}", receive, methods=["POST"])

        return app

    # ------------------------------------------------------------------
    # status
    # ------------------------------------------------------------------

    def _status_payload(self) -> dict[str, Any]:
        return {
            "app": self.name,
            "require_signature": self.require_signature,
            "scopes": list(self.scopes),
            "handlers": [pattern or "*" for pattern, _ in self.event_handlers],
            "recent_event_count": len(self.recent_events),
            "providers": [
                {
                    "name": p.name,
                    "path": f"{self.webhook_prefix}/{p.name}",
                    "secret_env": p.secret_env,
                    "secret_mounted": bool(os.environ.get(p.secret_env)),
                    "signed": p.signed,
                }
                for p in self.providers
            ],
        }

    # ------------------------------------------------------------------
    # receiving
    # ------------------------------------------------------------------

    async def _handle(self, provider_name: str, request: Any) -> Any:
        from fastapi import HTTPException
        from fastapi.responses import JSONResponse

        provider = self._by_name.get(provider_name)
        if provider is None:
            configured = sorted(self._by_name)
            raise HTTPException(
                status_code=404,
                detail=f"provider {provider_name!r} is not configured on this app; configured: {configured}",
            )

        body = await request.body()
        headers = dict(request.headers)

        # Setup handshakes (GitHub's ping, Slack's url_verification) are answered
        # before verification, since the product sends them to prove reachability
        # before any secret is in play. Providers that have none skip this.
        if provider.handshake is not None:
            answer = provider.handshake(headers, body)
            if answer is not None:
                return JSONResponse(answer)

        if self.require_signature:
            secret = os.environ.get(provider.secret_env)
            if not secret:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"{provider.secret_env} is not mounted; refusing {provider.name} deliveries. "
                        "Create the secret and add it to this app's secrets, or set require_signature=False "
                        "for local development."
                    ),
                )
            if not provider.verify(body, headers, secret):
                raise HTTPException(status_code=401, detail=f"invalid {provider.name} signature")

        try:
            event = provider.parse(headers, body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"could not parse {provider.name} webhook: {exc}") from exc

        self.recent_events.append(event)

        if self.scopes and event.scope not in self.scopes:
            return JSONResponse({"ok": True, "skipped": f"scope {event.scope} not in allowlist"})

        results: dict[str, Any] = {}
        errors: dict[str, str] = {}
        for pattern, handler in self.event_handlers:
            if not self._matches(pattern, event):
                continue
            handler_name = getattr(handler, "__name__", repr(handler))
            try:
                results[handler_name] = await handler(event)
            except Exception as exc:
                logger.exception("event handler %s failed for %s", handler_name, event.qualified_type)
                errors[handler_name] = str(exc)

        return JSONResponse(
            {
                "ok": not errors,
                "provider": event.provider,
                "event": event.qualified_type,
                "resource_id": event.resource_id,
                "handlers_run": list(results),
                "results": results,
                "errors": errors,
            }
        )

    # ------------------------------------------------------------------
    # dashboard
    # ------------------------------------------------------------------

    def _dashboard_html(self, base_url: str) -> str:
        status = self._status_payload()
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        esc = html.escape

        provider_row_parts = []
        for entry in status["providers"]:
            secret_env = entry["secret_env"]
            badge = _badge(entry["secret_mounted"], f"{secret_env} mounted", f"{secret_env} missing")
            verification = "HMAC" if entry["signed"] else "shared token (provider does not sign)"
            provider_row_parts.append(
                "<tr>"
                f"<td><code>{esc(entry['name'])}</code></td>"
                f"<td><code>{esc(base_url)}{esc(entry['path'])}</code></td>"
                f"<td>{badge}</td>"
                f"<td>{verification}</td>"
                "</tr>"
            )
        provider_rows = "".join(provider_row_parts)

        scopes = ", ".join(esc(s) for s in self.scopes) if self.scopes else "<em>all scopes (no allowlist)</em>"
        handlers = (
            ", ".join(f"<code>{esc(p or '*')}</code>" for p, _ in self.event_handlers) or "<em>none registered</em>"
        )

        # The buffer appends on the right, so read from the end for the newest.
        rows = "".join(
            "<tr>"
            f"<td>{esc(e.received_at.strftime('%m-%d %H:%M:%S'))}</td>"
            f"<td><code>{esc(e.provider)}</code></td>"
            f"<td><code>{esc(e.qualified_type)}</code></td>"
            f"<td>{esc(e.resource_id or '')}</td>"
            f"<td>{esc((e.title or '')[:60])}</td>"
            "</tr>"
            for e in reversed(list(self.recent_events)[-25:])
        )
        events_table = (
            "<table><thead><tr><th>Received</th><th>Provider</th><th>Event</th>"
            "<th>Resource</th><th>Title</th></tr></thead>"
            f"<tbody>{rows or '<tr><td colspan=5>No events received yet.</td></tr>'}</tbody></table>"
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{esc(self.name)} — SaaS webhooks</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         margin: 0; background: #f6f8fa; color: #1f2328; }}
  .wrap {{ max-width: 960px; margin: 0 auto; padding: 24px; }}
  h1 {{ font-size: 24px; }} h2 {{ font-size: 18px; margin-top: 32px; }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px;
           padding: 16px 20px; margin: 12px 0; }}
  .badge {{ display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 13px; }}
  .ok {{ background: #dafbe1; color: #1a7f37; }}
  .warn {{ background: #fff8c5; color: #9a6700; }}
  code {{ background: #eff2f5; border-radius: 4px; padding: 1px 5px; }}
  pre {{ background: #eff2f5; border-radius: 4px; padding: 12px; overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; }}
  th, td {{ border: 1px solid #d0d7de; padding: 6px 10px; text-align: left; font-size: 13px; }}
  th {{ background: #f6f8fa; }}
  ol li {{ margin: 10px 0; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{esc(self.name)} — SaaS webhooks</h1>
  <p>One receiver for every configured provider. Generated {now}.</p>

  <div class="card">
    <h2 style="margin-top:0">Providers</h2>
    <table><thead><tr><th>Provider</th><th>Payload URL</th><th>Secret</th><th>Verification</th></tr></thead>
    <tbody>{provider_rows}</tbody></table>
    <p style="margin-bottom:0">Scopes: {scopes}<br>Handlers: {handlers}<br>
       Recent events: {len(self.recent_events)}</p>
  </div>

  <div class="card">
    <h2 style="margin-top:0">Setup</h2>
    <ol>
      <li><strong>Store each provider's secret</strong> and mount it on this app:
        <pre>flyte create secret &lt;SECRET_NAME&gt; --value &lt;secret&gt;</pre></li>
      <li><strong>Point each provider at its URL</strong> from the table above.
          GitHub sends a <code>ping</code> and Slack a <code>url_verification</code>
          challenge on setup; both are answered automatically, so a green check
          there means the app is reachable.</li>
      <li><strong>Register handlers</strong> with <code>on_event</code>, using the
          typed constants in <code>the provider plugin's <code>events</code></code>, and launch
          runs with <code>flyte.extras.webhooks.run_once</code> so redeliveries never
          launch twice.</li>
    </ol>
    <p style="margin-bottom:0">Machine-readable status is at
       <a href="/api/status"><code>/api/status</code></a>; recent events at
       <a href="/api/events"><code>/api/events</code></a>.</p>
  </div>

  <div class="card">
    <h2 style="margin-top:0">Recent events</h2>
    {events_table}
  </div>
</div>
</body>
</html>"""


def _badge(ok: bool, ok_text: str, warn_text: str) -> str:
    css, text = ("ok", f"✓ {ok_text}") if ok else ("warn", f"! {warn_text}")
    return f'<span class="badge {css}">{html.escape(text)}</span>'

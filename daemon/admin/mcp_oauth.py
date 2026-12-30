"""OAuth for MCP servers, bridged across two HTTP requests.

docs/design/2026-08-07-m5-admin-web-design.md, "OAuth (Phase 2b)". The SDK's
`OAuthClientProvider` drives an *inline* flow: on a 401 it discovers the server's
metadata, dynamically registers a client (RFC 7591), builds an authorize URL and
hands it to a `redirect_handler`, then suspends inside a `callback_handler`
awaiting the redirect back with `code` + `state`. That shape assumes one process
that can both open a browser and receive the callback - which a CLI or a chat
frontend cannot honestly do, and is exactly why earlier grillings deferred OAuth.
A loopback web admin *can*: the callback is one more route on the same server.

So this module bridges that one inline flow across two HTTP requests. `start` kicks
off `bridge.connect_server(config, auth=provider)` as a background task; the
provider suspends at `callback_handler`, `start` returns the authorize URL the
`redirect_handler` produced, and the browser follows it. The provider's redirect
carries `code`+`state` back to the `callback` route, which resolves the future the
suspended `callback_handler` is awaiting; the connect then completes and the SDK
persists the tokens through `FileTokenStorage`. Pending flows are keyed by the
OAuth `state` - the one value that survives the round-trip through the provider and
comes back on the redirect - so the callback can find the flow it belongs to.

Tokens are at-rest 0600 under the data dir, never in a service unit file - the same
rule `daemon/service.py` and the bearer-key path follow. The SDK refreshes them on
its own *while the process lives*, but not across a restart: it derives the deadline
from `expires_in` the moment a token arrives and keeps it in memory only, so a
reloaded token comes back looking like one that never expires. `token_expiry` and
`_prime_token_expiry` restore that deadline - without them an eight-hour Notion token
sends a corpse, 401s, and escalates to a full re-authorization the owner has to click
through on every restart, refresh token in hand.

A server with no dynamic registration (Slack) takes a client the owner registered
themselves. Nothing about the flow above changes for it except where the client
comes from: `FileTokenStorage.get_client_info` answers with the owner's client id
and secret, and the SDK only registers when that answer is None. The pair lives in
its own 0600 file beside the tokens (`<name>.client.json`), is never logged, and
never travels back to the page. The endpoints and scopes still come from the
server's metadata. Slack answers a refused token request with HTTP 200 and
`{"ok": false, "error": ...}`, which the SDK would parse as a malformed token;
`_refusal_of` turns it into one line naming who refused and why.

The owner is a person. The connect is suspended in `callback_handler` for as long
as the consent screen takes, up to `CALLBACK_TIMEOUT`, and the bridge is told so
(`waiting_on_owner`) so that its thirty-second startup ceiling does not run
meanwhile. A flow still pending holds the bridge's lock for that one server, which
is why starting over or removing the server ends it first (`abandon_pending_flows`).

The `mcp` SDK is imported lazily (inside `_build_provider` and `FileTokenStorage`'s
methods) so importing this module - which the admin router does at process start -
never requires the optional `mcp` extra; a flow is only ever *started* when MCP is
enabled and a catalog entry is `auth="oauth"`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from daemon.fs import write_private_replace
from daemon.mcp_catalog import CatalogEntry, lookup
from daemon.tools.mcp import ServerConfig, save_server, server_config_from_catalog

logger = logging.getLogger(__name__)

TOKENS_DIRNAME = "mcp_tokens"
"""Under the data dir, one JSON file per server, 0600. Beside `mcp.json` rather
than inside it because `mcp.json` is the shareable, secret-free config and these
files are the secret."""

START_TIMEOUT = 30.0
"""How long `start` waits for the provider to produce an authorize URL. Discovery
plus dynamic registration is a couple of round-trips; past this the server is not
answering and returning is better than a request that hangs open."""

CALLBACK_TIMEOUT = 300.0
"""How long the suspended connect waits for its redirect to come back before it gives
up (finding #4). Without a ceiling, an owner who closes the OAuth tab strands the
connect task, its open connection and its `_FLOWS` entry forever. Five minutes is
long enough for a human to authorise in another tab and short enough that an
abandoned flow does not linger; when it fires, the connect fails and its `finally`
evicts the `_FLOWS` entry."""

ALREADY_EXPIRED = 1.0
"""An expiry the wall clock is always past, for a token whose age we cannot know.
Deliberately not `0.0`: the SDK's `is_token_valid` reads a *falsy* expiry as "the
server declared no expiry", so zero would mean the exact opposite - never expires."""


class OAuthError(RuntimeError):
    """A flow that could not start or complete. Its message is safe to return to
    the client - it names the failure, never a token."""


CALLBACK_PATH = "/admin/api/mcp/oauth/callback"

PREREGISTERED_TOKEN_AUTH = "client_secret_post"
"""How a pre-registered (confidential) client presents its secret at the token
endpoint. The one method Slack's authorization-server metadata advertises
(`token_endpoint_auth_methods_supported: ["client_secret_post"]`, read live
2026-12-30) - and Slack is the one pre-registered entry there is."""


def oauth_redirect_uri(name: str, host: str, port: int) -> str:
    """The redirect URI this server's flow uses - the string the owner registers.

    A server that registers its client dynamically accepts whatever we tell it, so
    it gets the address the admin is bound to, as it always has. A pre-registered
    client's redirect must equal one the owner typed into the provider's app
    settings, character for character, and `localhost` is the form a provider is
    sure to accept (Slack may refuse a bare `127.0.0.1`). One function, so the page
    that shows the string, the flow that sends it and the startup reconnect cannot
    disagree."""
    entry = lookup(name)
    if entry is not None and entry.oauth_client == "preregistered":
        host = "localhost"
    return f"http://{host}:{port}{CALLBACK_PATH}"


def _token_path(data_dir: Path, name: str) -> Path:
    return Path(data_dir) / TOKENS_DIRNAME / f"{name}.json"


def _client_path(data_dir: Path, name: str) -> Path:
    return Path(data_dir) / TOKENS_DIRNAME / f"{name}.client.json"


def load_client_credentials(data_dir: Path, name: str) -> tuple[str, str] | None:
    """The owner's own OAuth client for this server as `(client_id, client_secret)`,
    or None when there is not a complete one on disk."""
    try:
        raw = json.loads(_client_path(data_dir, name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    client_id, client_secret = raw.get("client_id"), raw.get("client_secret")
    if not (isinstance(client_id, str) and client_id):
        return None
    if not (isinstance(client_secret, str) and client_secret):
        return None
    return client_id, client_secret


def update_client_credentials(
    data_dir: Path, name: str, client_id: object, client_secret: object
) -> None:
    """Save the client the owner typed, keeping whatever a blank field leaves alone.

    The secret is never sent back to the page, so "keep the saved one" can only be
    said by leaving the field empty - the rule the settings page has for its keys.
    Raises `OAuthError` (and writes nothing) unless the result is a complete pair.
    The file is 0600 beside the tokens: it is a secret, so it does not belong in
    `mcp.json`, and it is not daemon configuration, so it does not belong in `.env`.
    """
    saved = load_client_credentials(data_dir, name) or ("", "")
    new_id = str(client_id).strip() if client_id is not None else ""
    new_secret = str(client_secret).strip() if client_secret is not None else ""
    final_id, final_secret = new_id or saved[0], new_secret or saved[1]
    missing = [
        label
        for label, value in (("Client ID", final_id), ("Client Secret", final_secret))
        if not value
    ]
    if missing:
        raise OAuthError(f"{name} needs your app's {' and '.join(missing)}")
    if (final_id, final_secret) == saved:
        return
    write_private_replace(
        _client_path(data_dir, name),
        json.dumps({"client_id": final_id, "client_secret": final_secret}, indent=2) + "\n",
    )
    if saved[0] and final_id != saved[0]:
        # The stored token was issued to the app being replaced. Kept, it would
        # connect straight away - green, on the old app, the new one never used.
        # After the write, so a failed write does not cost a working token. A new
        # secret for the same id is the same app, and keeps it.
        _token_path(data_dir, name).unlink(missing_ok=True)


def forget_authorization(data_dir: Path, name: str) -> None:
    """Delete this server's stored token and the owner's client for it.

    For Remove. Left behind, the token is a live credential for the owner's account
    and the client file is their app's secret, both for a server the page says is
    gone - and adding it back would connect on the old token without asking."""
    _token_path(data_dir, name).unlink(missing_ok=True)
    _client_path(data_dir, name).unlink(missing_ok=True)


@dataclass
class OAuthStart:
    """The outcome of `start_oauth_flow`, distinguishing the two success shapes.

    `authorize_url` set means the browser must visit it and the connect is suspended
    at the callback (the first-auth path). `authorize_url is None` with
    `connected` True means the provider connected straight away with a stored token -
    no redirect was ever produced, so there is nothing for the browser to do and the
    frontend just refreshes. A failure is an `OAuthError` raised, never an instance of
    this."""

    authorize_url: str | None
    connected: bool


class FileTokenStorage:
    """A `mcp.client.auth.TokenStorage` persisting tokens and the registered client
    at 0600 under the data dir.

    Not declared as inheriting `TokenStorage`: it is a `Protocol`, so structural
    typing is enough and the class definition then needs no import of the optional
    `mcp` extra. The token and client-info models *are* imported, but lazily, inside
    the methods the SDK calls - reached only once a flow is actually running.
    """

    def __init__(self, data_dir: Path, name: str) -> None:
        self._data_dir = Path(data_dir)
        self._name = name
        self._path = _token_path(data_dir, name)

    def _read(self) -> dict[str, Any]:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _write(self, data: dict[str, Any]) -> None:
        # One atomic 0600 write for both halves, the same durable writer the rest of
        # the data dir uses. `set_tokens` and `set_client_info` are called at
        # different points in the flow, so each merges into what is already there.
        write_private_replace(
            self._path, json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        )

    async def get_tokens(self) -> Any:
        from mcp.shared.auth import OAuthToken

        raw = self._read().get("tokens")
        return OAuthToken.model_validate(raw) if raw else None

    async def set_tokens(self, tokens: Any) -> None:
        data = self._read()
        data["tokens"] = tokens.model_dump(mode="json", exclude_none=True)
        # `expires_in` is a duration, so by itself it says nothing once the process
        # that received it is gone. Stamp the arrival, which is what `token_expiry`
        # turns back into an absolute deadline on the next boot.
        data["obtained_at"] = time.time()
        self._write(data)

    def token_expiry(self) -> float | None:
        """When the stored access token dies, as a unix timestamp, or None if it
        never does. `None` and `ALREADY_EXPIRED` are opposites here, not neighbours.

        This exists because the SDK never persists the deadline: `OAuthContext`
        computes `token_expiry_time` the moment a token arrives over the wire and
        keeps it in memory, so a reloaded token comes back with the field at `None` -
        which `is_token_valid` reads as "no expiry declared". The stale token is then
        sent, 401s, and the SDK escalates to a *full* authorization instead of the
        refresh it had the token for. Reconstructing the deadline puts it back on the
        refresh path.
        """
        data = self._read()
        tokens = data.get("tokens")
        if not isinstance(tokens, dict) or not tokens.get("access_token"):
            return None
        expires_in = tokens.get("expires_in")
        if expires_in is None:
            return None  # the server declared no expiry; do not invent one
        obtained_at = data.get("obtained_at")
        if not isinstance(obtained_at, int | float):
            # A file written before `obtained_at` existed - every install authorized
            # before this. Its age is unknowable, so assume the worst and let the
            # refresh decide; a good refresh token then rewrites the file with a stamp.
            return ALREADY_EXPIRED
        try:
            return float(obtained_at) + float(expires_in)  # some servers send a string
        except (TypeError, ValueError):
            return ALREADY_EXPIRED

    async def get_client_info(self) -> Any:
        from mcp.shared.auth import OAuthClientInformationFull

        # The owner's own app, when there is one. The SDK registers a client only
        # if this returns None, so answering here is what skips a registration the
        # server would refuse - on the first authorize and on every later refresh,
        # because both read the client from this one place. Read from its own file
        # each time rather than copied into the token file: one home for the secret.
        # `redirect_uris` is None because the SDK sends the redirect from the client
        # metadata it was built with, never from here.
        client = load_client_credentials(self._data_dir, self._name)
        if client is not None:
            return OAuthClientInformationFull(
                client_id=client[0],
                client_secret=client[1],
                redirect_uris=None,
                token_endpoint_auth_method=PREREGISTERED_TOKEN_AUTH,
            )
        raw = self._read().get("client_info")
        return OAuthClientInformationFull.model_validate(raw) if raw else None

    async def set_client_info(self, client_info: Any) -> None:
        data = self._read()
        data["client_info"] = client_info.model_dump(mode="json", exclude_none=True)
        self._write(data)


@dataclass
class PendingFlow:
    """One suspended connect, waiting for its redirect to come back.

    `future` is what the provider's `callback_handler` awaits; the callback route
    resolves it with `(code, state)`. `ready` is set once the authorize URL exists
    (or the connect failed before producing one), which is what `start` waits on.
    """

    name: str
    ready: asyncio.Event
    future: asyncio.Future[tuple[str, str | None]]
    authorize_url: str = ""
    error: Exception | None = None
    task: asyncio.Task[None] | None = None
    waiting_on_owner: bool = False
    """True exactly while the connect is parked in `callback_handler`. The bridge
    reads it to stop its startup ceiling for that long: thirty seconds is a hung
    server, not a person reading a consent screen."""


_FLOWS: dict[str, PendingFlow] = {}
"""Pending flows keyed by OAuth `state`. Module-level because the two requests
that make up one flow (`start` and `callback`) do not share anything else, and the
`state` is the only value that survives the round-trip through the provider."""


def _state_of(url: str) -> str | None:
    """The `state` query parameter of an authorize URL, or None. That is the key
    the callback will arrive with, so it is how the flow is registered."""
    values = parse_qs(urlsplit(url).query).get("state")
    return values[0] if values else None


async def abandon_pending_flows(name: str | None = None) -> None:
    """End every authorization still waiting on the owner for this server - or, with
    no name, for every server, which is what shutdown wants: the bridge's `aclose`
    only closes connections that finished, and one parked on a consent screen has
    not.

    A pending connect holds the bridge's lock for this server until the owner
    answers or `CALLBACK_TIMEOUT` passes. So pressing Connect again after closing
    the consent tab, or pressing Remove, would queue behind it for up to five
    minutes. Whoever is about to do either calls this first. Cancelling the task
    releases the lock and closes the connection it had open; the abandoned tab, if
    it ever comes back, is told its request is no longer pending."""
    for state, flow in list(_FLOWS.items()):
        if name is not None and flow.name != name:
            continue
        _FLOWS.pop(state, None)
        flow.error = flow.error or OAuthError(
            f"{flow.name}: this authorization was replaced by a newer attempt, or "
            "the server was removed"
        )
        if flow.task is not None and not flow.task.done():
            flow.task.cancel()
            await asyncio.wait({flow.task})


_REFUSAL_CODE = re.compile(r"[A-Za-z0-9_.:-]{1,80}")
"""What a refusal's `error` must look like to be shown. Slack's are identifiers
(`bad_client_secret`); the text lands on an HTML page, so anything else is not
passed through."""


def _refusal_of(host: str, content: bytes) -> str | None:
    """One line for a token endpoint that said no with HTTP 200, or None.

    Slack answers a refused exchange with status 200 and `{"ok": false, "error":
    "invalid_client_id"}`. The SDK only treats a non-200 as a refusal, so it went on
    to parse that body as a token and reported four lines of pydantic with the
    reason inside an `input_value=` repr. Only the server's own `error` code is
    used, and the request - which carries the client secret - is never consulted.
    """
    try:
        body = json.loads(content)
    except ValueError:
        return None
    if not isinstance(body, dict) or body.get("ok") is not False:
        return None
    code = body.get("error")
    reason = (
        code
        if isinstance(code, str) and _REFUSAL_CODE.fullmatch(code)
        else "(no readable reason given)"
    )
    return f"{host} refused the token exchange: {reason}"


def _build_provider(
    server_url: str,
    redirect_uri: str,
    storage: FileTokenStorage,
    redirect_handler: Any,
    callback_handler: Any,
) -> Any:
    """The real `OAuthClientProvider`. A module-level function so a test can replace
    it (monkeypatch) with a fake that captures the handlers, keeping the network at
    the edge exactly as the model/embedder/telegram fakes do - the coordination
    around it is what these routes get wrong, not the SDK's own token exchange."""
    from mcp.client.auth import OAuthClientProvider
    from mcp.shared.auth import OAuthClientMetadata

    # The one-line refusal is a nicety and must never be what stops an
    # authorization. `mcp>=1.9` is allowed and 1.9 has no `OAuthTokenError`; an
    # unconditional import here broke every OAuth server on it, Notion included.
    # Without the name there is nothing to raise, so the SDK's own provider is used
    # as it is and a refusal reads the SDK's longer way.
    provider_class: Any = OAuthClientProvider
    try:
        from mcp.client.auth import OAuthTokenError
    except ImportError:
        pass
    else:

        class Provider(OAuthClientProvider):
            # The one hook between the token endpoint's reply and the SDK parsing
            # it. A private method, so an SDK that renames it simply stops calling
            # this, with the same fallback as above.
            async def _handle_token_response(self, response: Any) -> Any:
                refusal = _refusal_of(response.request.url.host, await response.aread())
                if refusal is not None:
                    raise OAuthTokenError(refusal)
                return await super()._handle_token_response(response)

        provider_class = Provider

    metadata = OAuthClientMetadata(
        client_name="Daemon admin",
        redirect_uris=[redirect_uri],  # type: ignore[list-item]  # pydantic coerces str -> AnyUrl
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="none",
    )
    return provider_class(
        server_url=server_url,
        client_metadata=metadata,
        storage=storage,
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
    )


def _prime_token_expiry(provider: Any, storage: FileTokenStorage) -> None:
    """Hand the provider the deadline the SDK forgot across the restart.

    `OAuthContext.token_expiry_time` is the one piece of token state that lives only
    in memory; every other field is reloaded through `TokenStorage`. Setting it here
    is what makes `is_token_valid()` tell the truth about a reloaded token, so an
    expired one takes the refresh branch rather than 401ing into a full
    re-authorization the owner has to click through. Written defensively - a provider
    without a `context` is a test double, and priming is an optimisation to it, not a
    requirement.
    """
    context = getattr(provider, "context", None)
    if context is None:
        return
    context.token_expiry_time = storage.token_expiry()


def build_reconnect_provider(
    data_dir: Path,
    config: ServerConfig,
    *,
    redirect_uri: str,
    build_provider: Any = None,
) -> Any:
    """A non-interactive OAuth provider for reconnecting a server at startup.

    Unlike `start_oauth_flow`'s provider, this one has no browser behind it: there is
    no owner watching a boot. Its `redirect_handler` and `callback_handler` therefore
    *raise* rather than block - a valid stored token connects silently (the handlers
    are never reached), and a missing or expired-unrefreshable one fails fast with a
    clean "reauthorize in the admin" message that `McpBridge.start` records against
    the server. The alternative - a handler that waits - would hang startup on a
    redirect nobody can follow.

    `app.py:_build_tools` wires this into `McpBridge(oauth_provider_factory=...)`; the
    bridge itself never imports this module (CONTRACTS 4). `build_provider` is the
    same test seam `start_oauth_flow` exposes."""
    build = build_provider or _build_provider
    storage = FileTokenStorage(data_dir, config.name)

    async def redirect_handler(_url: str) -> None:
        raise OAuthError(
            f"{config.name}: its stored authorization is missing or expired - "
            "reauthorize it in the admin"
        )

    async def callback_handler() -> tuple[str, str | None]:
        raise OAuthError(
            f"{config.name}: its stored authorization is missing or expired - "
            "reauthorize it in the admin"
        )

    provider = build(config.url, redirect_uri, storage, redirect_handler, callback_handler)
    # Without this a merely *expired* token boots down the same path as a revoked
    # one - the handlers above raise and the owner is told to reauthorize, with a
    # perfectly good refresh token on disk.
    _prime_token_expiry(provider, storage)
    return provider


async def start_oauth_flow(
    bridge: Any,
    data_dir: Path,
    entry: CatalogEntry,
    *,
    redirect_uri: str,
    build_provider: Any = None,
) -> OAuthStart:
    """Begin an OAuth connect and report how it resolved.

    Kicks `bridge.connect_server(config, auth=provider)` off as a background task and
    persists the server to `mcp.json` first (mirroring the key path in
    `save_server`), so a flow the owner never finishes still shows as
    configured-but-not-connected rather than vanishing on restart.

    Three outcomes, all after the connect has either produced an authorize URL or
    finished:

      * the connect failed before redirecting -> raise `OAuthError`;
      * a `redirect_handler` produced an authorize URL -> return it, connect suspended
        at the callback (the first-auth path, unchanged);
      * the connect completed with no error and no authorize URL -> the provider used
        a stored token and connected directly. This is success, not the old false
        "no authorization URL was produced" error: return `connected=True`.

    `build_provider` defaults to the module's real one; the parameter, and the
    `or _build_provider` fallthrough (a live global lookup, so a monkeypatch on the
    module attribute wins), are the seam a test drives without a network.
    """
    build = build_provider or _build_provider
    config = server_config_from_catalog(entry)
    # Starting over replaces whatever was pending: the earlier connect is parked on
    # a callback that may never come and would hold this server's lock until it does.
    await abandon_pending_flows(entry.name)
    # Persist before connecting, exactly as the key path does (routes.py
    # `mcp_connect`): the entry survives a failed or abandoned flow, so it reads as
    # configured-but-not-connected and reconnects on the next start.
    save_server(data_dir, config)
    loop = asyncio.get_running_loop()
    flow = PendingFlow(name=entry.name, ready=asyncio.Event(), future=loop.create_future())
    storage = FileTokenStorage(data_dir, entry.name)
    registered_state: str | None = None

    async def redirect_handler(url: str) -> None:
        nonlocal registered_state
        flow.authorize_url = url
        state = _state_of(url)
        if state is None:
            # A provider that produced no state is one whose callback we could never
            # match, so this is a dead flow rather than one to register.
            flow.error = OAuthError("the authorization URL carried no state parameter")
        else:
            registered_state = state
            _FLOWS[state] = flow
        flow.ready.set()

    async def callback_handler() -> tuple[str, str | None]:
        # Bounded (finding #4): an abandoned flow - the owner closed the OAuth tab -
        # would otherwise suspend this connect on `flow.future` forever, holding its
        # connection and its `_FLOWS` entry. On timeout the connect below fails and its
        # `finally` evicts the registry entry, so the flow cleans itself up.
        flow.waiting_on_owner = True
        try:
            return await asyncio.wait_for(flow.future, timeout=CALLBACK_TIMEOUT)
        except TimeoutError as exc:
            raise OAuthError(
                f"{entry.name}: timed out waiting for the authorization callback"
            ) from exc
        finally:
            flow.waiting_on_owner = False

    provider = build(config.url, redirect_uri, storage, redirect_handler, callback_handler)
    # Same restart amnesia as the reconnect path: an owner pressing Connect on a
    # server whose token merely expired gets a silent refresh instead of another
    # trip through the provider's consent screen.
    _prime_token_expiry(provider, storage)

    async def connect() -> None:
        try:
            # `CALLBACK_TIMEOUT` above is the wait for the person; the bridge's own
            # startup ceiling covers everything else and must not run during it.
            await bridge.connect_server(
                config, auth=provider, waiting_on_owner=lambda: flow.waiting_on_owner
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to whichever request is waiting
            flow.error = flow.error or exc
            logger.error("MCP OAuth connect for %r failed: %s", entry.name, exc)
        finally:
            # `start` may still be waiting (a failure before the redirect); release
            # it. And drop the flow from the registry now the connect is over, so a
            # completed or failed flow's state can never be resolved twice.
            if not flow.ready.is_set():
                flow.ready.set()
            if registered_state is not None:
                _FLOWS.pop(registered_state, None)

    flow.task = asyncio.create_task(connect(), name=f"mcp-oauth-{entry.name}")

    def _abandon() -> None:
        """Tear down a flow that will never complete (finding #4): cancel the
        suspended connect task and drop any registry entry it left. Without this the
        error returns below strand the task - the no-state case in particular leaves
        it parked in `callback_handler` on a future nothing will ever resolve."""
        if flow.task is not None:
            flow.task.cancel()
        if registered_state is not None:
            _FLOWS.pop(registered_state, None)

    try:
        await asyncio.wait_for(flow.ready.wait(), timeout=START_TIMEOUT)
    except TimeoutError:
        _abandon()
        raise OAuthError(
            f"{entry.name}: timed out waiting for the authorization URL"
        ) from None

    if flow.error is not None:
        _abandon()
        raise OAuthError(str(flow.error)) from flow.error
    if flow.authorize_url:
        return OAuthStart(authorize_url=flow.authorize_url, connected=False)
    # No error and no authorize URL: `redirect_handler` never fired because the
    # provider connected with a stored token. `ready` was set by connect()'s finally,
    # so the connect is already done - this is a completed connection, not a dead
    # flow. (The old code raised "no authorization URL was produced" here, turning a
    # successful second connect into a false error.)
    return OAuthStart(authorize_url=None, connected=True)


async def complete_oauth_flow(code: str, state: str) -> str:
    """Resolve the pending flow for `state` and wait for its connect to finish.

    Returns the server name on success. Awaits the suspended connect so that by the
    time the callback route answers, the SDK has exchanged the code and persisted the
    tokens - the page can then honestly say the server is connected. Raises
    `OAuthError` for an unknown/expired state or a connect that then failed.
    """
    flow = _FLOWS.get(state)
    if flow is None:
        raise OAuthError(
            "no authorization is pending for this request; it may have expired or "
            "already completed"
        )
    if not flow.future.done():
        flow.future.set_result((code, state))
    if flow.task is not None:
        # connect() swallows its own exception into flow.error, so this cannot raise
        # for a failed connect; it just lets the token exchange and 0600 persist
        # complete. `wait` rather than `await`: a flow replaced or removed while the
        # exchange is in flight is *cancelled*, and that must reach this request as
        # the flow's error, not as a cancellation of the request itself.
        await asyncio.wait({flow.task})
    if flow.error is not None:
        raise OAuthError(str(flow.error)) from flow.error
    return flow.name

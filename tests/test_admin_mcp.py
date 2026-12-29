"""M5 admin web, Phase 2 + 2b — MCP install routes and the OAuth bridge.

What matters here (docs/design/2026-08-07-m5-admin-web-design.md, "JSON API" and
"OAuth (Phase 2b)"), and the CONTRACTS 12 rule that MCP lives behind its own
switch:

  a. every MCP route is a 409 while DAEMON_MCP_ENABLED is off.
  b. the catalog is listed with the fields the UI needs and no command/url.
  c. connect persists the server block *before* it connects, so a failed connect
     leaves it configured-but-not-connected rather than vanishing.
  d. a key server's secret is written to `.env` under the entry's key_env and then
     passed to the connect explicitly (a fresh `.env` is not in os.environ).
  e. the OAuth flow coordinates across two requests: start yields an authorize URL
     and invokes connect_server with `auth=`; the callback resolves the suspended
     connect and the tokens land 0600.

No network: the provider and the bridge are faked at the network edge exactly as
the model/embedder/telegram are elsewhere. The fake bridge *drives* the OAuth
handlers the way `streamablehttp_client(auth=...)` would, so what is under test is
the coordination this module owns, not Notion's token endpoint.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from daemon.admin import mcp_oauth
from daemon.app import create_app
from daemon.config import ENV_FILE_KEYS, Settings
from daemon.mcp_catalog import lookup
from daemon.tools.mcp import ServerConfig, load_config, save_server, server_config_from_catalog

# The admin router is loopback-only (routes.py `_loopback_only`); a real browser on
# 127.0.0.1 sends this Host, and `TestClient`'s default `testserver` is rejected.
LOOPBACK = "http://127.0.0.1"

OAUTH_REDIRECT = "http://127.0.0.1:8787/admin/api/mcp/oauth/callback"


def _settings(tmp_path: Path, **kw: object) -> Settings:
    return Settings(_env_file=None, provider="ollama", data_dir=tmp_path, **kw)


class FakeBridge:
    """A stand-in for `McpBridge` at the network edge.

    Records how connect/disconnect were called, and for an OAuth connect drives the
    provider's redirect/callback handlers and persists a token - the coordination a
    real `streamablehttp_client(auth=...)` performs, minus the socket.
    """

    def __init__(self) -> None:
        self.failures: dict[str, str] = {}
        self.connected: list[tuple[ServerConfig, str | None, Any]] = []
        self.disconnected: list[str] = []
        self.fail_connect = False
        self.live: set[str] = set()
        """Names with a live session, the way the real bridge tracks `_sessions`.
        `/servers` reads `is_connected`, so a test states liveness here rather than
        inferring it from `failures`."""
        self.tools: dict[str, tuple[str, ...]] = {}
        """What each server registered, the way the real bridge tracks `_registered`.
        `/servers` reports it so the admin can show that a connected server actually
        gave the model something."""

    def is_connected(self, name: str) -> bool:
        return name in self.live

    def registered_tools(self, name: str) -> tuple[str, ...]:
        return self.tools.get(name, ())

    def connected_names(self) -> tuple[str, ...]:
        return tuple(self.live)

    async def connect_server(
        self, config: ServerConfig, *, secret: str | None = None, auth: Any = None
    ) -> int:
        self.connected.append((config, secret, auth))
        if self.fail_connect:
            self.failures[config.name] = "the server refused the connection"
            raise RuntimeError("the server refused the connection")
        self.live.add(config.name)
        if auth is not None:
            # What the SDK's streamable-HTTP client does when it hits a 401: hand the
            # authorize URL to the redirect handler, wait for the code+state on the
            # callback, then exchange and store the token.
            await auth.redirect_handler(
                "https://auth.example/authorize?state=STATE-XYZ&client_id=abc"
            )
            code, _state = await auth.callback_handler()
            from mcp.shared.auth import OAuthToken

            await auth.storage.set_tokens(
                OAuthToken(access_token=f"tok-{code}", token_type="Bearer")
            )
        return 3

    async def disconnect_server(self, name: str) -> None:
        self.disconnected.append(name)

    async def aclose(self) -> None:  # the lifespan teardown calls this
        return None


def _fake_build_provider(
    server_url: str,
    redirect_uri: str,
    storage: Any,
    redirect_handler: Any,
    callback_handler: Any,
) -> SimpleNamespace:
    """The provider the fake bridge drives - it just carries the handlers and the
    token storage the coordination needs, no SDK and no network."""
    return SimpleNamespace(
        server_url=server_url,
        redirect_uri=redirect_uri,
        storage=storage,
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
    )


@pytest.fixture(autouse=True)
def _clear_flows() -> Any:
    """The pending-flow registry is module-level; keep tests independent of order."""
    mcp_oauth._FLOWS.clear()
    yield
    mcp_oauth._FLOWS.clear()


def _enabled_app(tmp_path: Path, bridge: FakeBridge | None = None) -> Any:
    """An app with MCP on, a fake bridge on `app.state.mcp`, and `.env` pointed at
    the temp dir - assembled without the lifespan the way the Phase 1 tests do."""
    app = create_app(_settings(tmp_path, mcp_enabled=True))
    app.state.mcp = bridge if bridge is not None else FakeBridge()
    app.state.env_path = tmp_path / ".env"
    return app


# --- a. every route is gated on the switch -----------------------------------


def test_mcp_routes_are_409_when_disabled(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path, mcp_enabled=False))  # MCP defaults on; turn it off
    app.state.env_path = tmp_path / ".env"
    client = TestClient(app, base_url=LOOPBACK)

    assert client.get("/admin/api/mcp/catalog").status_code == 409
    assert client.get("/admin/api/mcp/servers").status_code == 409
    assert client.post("/admin/api/mcp/connect", json={"name": "fetch"}).status_code == 409
    assert client.delete("/admin/api/mcp/servers/fetch").status_code == 409
    assert client.post("/admin/api/mcp/oauth/start", json={"name": "notion"}).status_code == 409
    # And the 409 names the setting that turns it on, not a bare code.
    assert "DAEMON_MCP_ENABLED" in client.get("/admin/api/mcp/catalog").json()["detail"]


# --- b. the catalog is listed for the UI, without command/url ----------------


def test_catalog_lists_entries_without_leaking_commands(tmp_path: Path) -> None:
    client = TestClient(_enabled_app(tmp_path), base_url=LOOPBACK)
    body = client.get("/admin/api/mcp/catalog").json()
    by_name = {c["name"]: c for c in body["catalog"]}

    assert by_name["fetch"]["auth"] == "none"
    assert by_name["fetch"]["needs_key"] is False
    assert by_name["tavily"]["auth"] == "key"
    assert by_name["tavily"]["needs_key"] is True
    assert by_name["notion"]["auth"] == "oauth"
    # notion's live DCR + localhost flow is confirmed (a token persists under
    # mcp_tokens/), so the one-click is on. Unconfirmed OAuth servers stay off.
    assert by_name["notion"]["oauth_verified"] is True
    # The command a server runs is a code constant, never sent to the browser.
    for card in body["catalog"]:
        assert "command" not in card and "url" not in card and "args" not in card


# --- c/d. connect: persist first, key handling -------------------------------


def test_connect_keyless_saves_then_connects(tmp_path: Path) -> None:
    bridge = FakeBridge()
    client = TestClient(_enabled_app(tmp_path, bridge), base_url=LOOPBACK)

    resp = client.post("/admin/api/mcp/connect", json={"name": "fetch"})
    assert resp.status_code == 200
    assert resp.json()["connected"] is True

    # Persisted to mcp.json, and connected with no secret.
    assert "fetch" in {c.name for c in load_config(tmp_path).servers}
    config, secret, auth = bridge.connected[0]
    assert config.name == "fetch" and secret is None and auth is None


def test_connect_warns_when_passthrough_env_is_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """google starts and lists its tools without its Google OAuth client, so the
    process reads 'connected' - but the tools fail on first use until the env is set.
    The connect response says so rather than showing a bare green (the false-green
    finding: a card looked connected while nothing could actually reach Google)."""
    monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_SECRET", raising=False)
    bridge = FakeBridge()
    client = TestClient(_enabled_app(tmp_path, bridge), base_url=LOOPBACK)

    body = client.post("/admin/api/mcp/connect", json={"name": "google"}).json()

    assert body["connected"] is True
    assert "GOOGLE_OAUTH_CLIENT_ID" in body["warning"]
    assert "GOOGLE_OAUTH_CLIENT_SECRET" in body["warning"]


def test_connect_does_not_warn_when_passthrough_env_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "gcid")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_SECRET", "gcsecret")
    bridge = FakeBridge()
    client = TestClient(_enabled_app(tmp_path, bridge), base_url=LOOPBACK)

    body = client.post("/admin/api/mcp/connect", json={"name": "google"}).json()

    assert body["connected"] is True
    assert "warning" not in body


def test_connect_key_server_writes_env_then_passes_secret(tmp_path: Path) -> None:
    bridge = FakeBridge()
    client = TestClient(_enabled_app(tmp_path, bridge), base_url=LOOPBACK)

    resp = client.post(
        "/admin/api/mcp/connect", json={"name": "tavily", "secret": "tvly-abc123"}
    )
    assert resp.status_code == 200

    # The value is in .env under the catalog's key_env, and mcp.json holds only the
    # name (server_config_from_catalog carries key_env, never the value).
    env_text = (tmp_path / ".env").read_text(encoding="utf-8")
    assert "TAVILY_API_KEY=tvly-abc123" in env_text
    saved = {c.name: c for c in load_config(tmp_path).servers}["tavily"]
    assert saved.key_env == "TAVILY_API_KEY"
    # Passed explicitly: a fresh .env is not in this process's environment.
    _config, secret, _auth = bridge.connected[0]
    assert secret == "tvly-abc123"


def test_connect_key_server_needs_a_secret(tmp_path: Path) -> None:
    client = TestClient(_enabled_app(tmp_path), base_url=LOOPBACK)
    resp = client.post("/admin/api/mcp/connect", json={"name": "tavily"})
    assert resp.status_code == 400
    # Nothing written when the secret is missing.
    assert not (tmp_path / "mcp.json").exists()


def test_connect_rejects_unknown_and_oauth_names(tmp_path: Path) -> None:
    client = TestClient(_enabled_app(tmp_path), base_url=LOOPBACK)
    assert client.post("/admin/api/mcp/connect", json={"name": "nope"}).status_code == 400
    # OAuth goes through oauth/start, not here.
    resp = client.post("/admin/api/mcp/connect", json={"name": "notion"})
    assert resp.status_code == 400
    assert "oauth" in resp.json()["detail"].lower()


def test_a_failed_connect_leaves_the_entry_persisted(tmp_path: Path) -> None:
    bridge = FakeBridge()
    bridge.fail_connect = True
    client = TestClient(_enabled_app(tmp_path, bridge), base_url=LOOPBACK)

    resp = client.post("/admin/api/mcp/connect", json={"name": "fetch"})
    assert resp.status_code == 502
    assert resp.json()["connected"] is False
    # Persisted before the connect, so it shows as configured-but-not-connected.
    assert "fetch" in {c.name for c in load_config(tmp_path).servers}


# --- servers listing ----------------------------------------------------------


def test_servers_reports_connection_state(tmp_path: Path) -> None:
    save_server(tmp_path, server_config_from_catalog(lookup("fetch")))
    save_server(tmp_path, server_config_from_catalog(lookup("tavily")))
    bridge = FakeBridge()
    bridge.live.add("fetch")  # fetch has a live session; tavily does not
    bridge.failures["tavily"] = "bad key"
    client = TestClient(_enabled_app(tmp_path, bridge), base_url=LOOPBACK)

    servers = {s["name"]: s for s in client.get("/admin/api/mcp/servers").json()["servers"]}
    assert servers["fetch"]["connected"] is True
    assert servers["fetch"]["reason"] is None
    assert servers["tavily"]["connected"] is False
    assert servers["tavily"]["reason"] == "bad key"


def test_servers_configured_but_never_connected_is_not_green(tmp_path: Path) -> None:
    """Bug 3: a server persisted in mcp.json that no connect ever succeeded for is in
    neither `live` nor `failures`. "not in failures" showed it falsely connected; the
    live-session check reports it honestly as not connected."""
    save_server(tmp_path, server_config_from_catalog(lookup("notion")))
    bridge = FakeBridge()  # nothing live, nothing failed
    client = TestClient(_enabled_app(tmp_path, bridge), base_url=LOOPBACK)

    servers = {s["name"]: s for s in client.get("/admin/api/mcp/servers").json()["servers"]}
    assert servers["notion"]["connected"] is False
    assert servers["notion"]["reason"] == "not connected"


# --- delete -------------------------------------------------------------------


def test_delete_removes_and_disconnects_idempotently(tmp_path: Path) -> None:
    save_server(tmp_path, server_config_from_catalog(lookup("fetch")))
    bridge = FakeBridge()
    client = TestClient(_enabled_app(tmp_path, bridge), base_url=LOOPBACK)

    first = client.delete("/admin/api/mcp/servers/fetch")
    assert first.status_code == 200 and first.json()["removed"] is True
    assert "fetch" not in {c.name for c in load_config(tmp_path).servers}
    assert bridge.disconnected == ["fetch"]

    # Idempotent: removing it again is a no-op, still 200.
    second = client.delete("/admin/api/mcp/servers/fetch")
    assert second.status_code == 200 and second.json()["removed"] is False


# --- e. the OAuth bridge, driven directly (the coordination this module owns) --


async def test_oauth_flow_start_then_callback_persists_token_0600(tmp_path: Path) -> None:
    entry = lookup("notion")
    bridge = FakeBridge()

    result = await mcp_oauth.start_oauth_flow(
        bridge,
        tmp_path,
        entry,
        redirect_uri="http://127.0.0.1:8787/admin/api/mcp/oauth/callback",
        build_provider=_fake_build_provider,
    )
    # start returns the URL the browser must open, and connect was invoked with the
    # provider as `auth=` (the 2b seam), not as a bearer secret.
    assert result.connected is False
    assert result.authorize_url is not None and "state=STATE-XYZ" in result.authorize_url
    _config, secret, auth = bridge.connected[0]
    assert secret is None and auth is not None
    # Bug 1: the server is persisted to mcp.json before the connect, carrying
    # auth="oauth" so a restart knows to reconnect it through its stored token.
    saved = {c.name: c for c in load_config(tmp_path).servers}
    assert "notion" in saved and saved["notion"].auth == "oauth"

    name = await mcp_oauth.complete_oauth_flow("the-code", "STATE-XYZ")
    assert name == "notion"

    token_file = tmp_path / "mcp_tokens" / "notion.json"
    assert token_file.exists()
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600, "token store is not 0600"
    stored = json.loads(token_file.read_text(encoding="utf-8"))
    assert stored["tokens"]["access_token"] == "tok-the-code"
    # The completed flow is cleaned out of the registry.
    assert "STATE-XYZ" not in mcp_oauth._FLOWS


class _StoredTokenBridge(FakeBridge):
    """The second-connect path (bug 2): the provider already has a stored token, so
    the SDK connects without ever hitting a 401. `redirect_handler` never fires,
    `authorize_url` stays empty, and the connect simply finishes."""

    async def connect_server(
        self, config: ServerConfig, *, secret: str | None = None, auth: Any = None
    ) -> int:
        self.connected.append((config, secret, auth))
        self.live.add(config.name)
        # No redirect: a valid stored token means the SDK connects straight through.
        return 3


async def test_oauth_stored_token_is_success_not_a_false_error(tmp_path: Path) -> None:
    """Bug 2: after the first auth, a second connect uses the stored token and returns
    without a redirect. `start_oauth_flow` must report that as connected, not raise
    the old "no authorization URL was produced"."""
    bridge = _StoredTokenBridge()
    result = await mcp_oauth.start_oauth_flow(
        bridge, tmp_path, lookup("notion"),
        redirect_uri=OAUTH_REDIRECT, build_provider=_fake_build_provider,
    )
    assert result.connected is True
    assert result.authorize_url is None
    # Persisted, and no dead flow or task left behind (no redirect ever registered).
    assert "notion" in {c.name for c in load_config(tmp_path).servers}
    assert mcp_oauth._FLOWS == {}


def test_oauth_start_route_reports_a_stored_token_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route turns a stored-token connect into {authorize_url: null,
    connected: true}, so the frontend refreshes instead of redirecting."""
    monkeypatch.setattr(mcp_oauth, "_build_provider", _fake_build_provider)
    app = create_app(_settings(tmp_path, mcp_enabled=True))
    app.state.env_path = tmp_path / ".env"
    with TestClient(app, base_url=LOOPBACK) as client:
        app.state.mcp = _StoredTokenBridge()
        start = client.post("/admin/api/mcp/oauth/start", json={"name": "notion"})
        assert start.status_code == 200
        body = start.json()
        assert body["authorize_url"] is None
        assert body["connected"] is True


async def test_reconnect_provider_handlers_raise_rather_than_block(tmp_path: Path) -> None:
    """The startup provider has no browser behind it, so both handlers must raise a
    clean 'reauthorize' message rather than blocking - a boot with a dead token fails
    fast rather than hanging on a redirect nobody can follow."""
    captured: dict[str, Any] = {}

    def build(
        url: str, redirect_uri: str, storage: Any, redirect_handler: Any, callback_handler: Any
    ) -> SimpleNamespace:
        captured["redirect"] = redirect_handler
        captured["callback"] = callback_handler
        return SimpleNamespace()

    config = server_config_from_catalog(lookup("notion"))
    mcp_oauth.build_reconnect_provider(
        tmp_path, config, redirect_uri=OAUTH_REDIRECT, build_provider=build
    )
    with pytest.raises(mcp_oauth.OAuthError):
        await captured["redirect"]("https://auth.example/authorize")
    with pytest.raises(mcp_oauth.OAuthError):
        await captured["callback"]()


# --- token expiry survives the restart the SDK forgets it across ---


class _ContextProvider(SimpleNamespace):
    """A provider shaped like the SDK's: it carries the `context` whose
    `token_expiry_time` the SDK consults, and which it only ever fills in when a
    token arrives over the wire."""


def _context_build_provider(
    url: str, redirect_uri: str, storage: Any, redirect_handler: Any, callback_handler: Any
) -> _ContextProvider:
    return _ContextProvider(context=SimpleNamespace(token_expiry_time=None), storage=storage)


async def _store_token(tmp_path: Path, *, expires_in: int | None = 28800) -> None:
    from mcp.shared.auth import OAuthToken

    storage = mcp_oauth.FileTokenStorage(tmp_path, "notion")
    await storage.set_tokens(
        OAuthToken(access_token="at", refresh_token="rt", expires_in=expires_in)
    )


async def test_stored_token_records_when_it_was_obtained(tmp_path: Path) -> None:
    """`expires_in` is a duration, so on its own it says nothing after a restart.
    Persist the moment the token arrived, or its age is unknowable."""
    await _store_token(tmp_path)
    saved = json.loads((tmp_path / mcp_oauth.TOKENS_DIRNAME / "notion.json").read_text())
    assert isinstance(saved["obtained_at"], (int, float))
    assert saved["tokens"]["expires_in"] == 28800


async def test_reconnect_refreshes_an_expired_token_instead_of_demanding_reauth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The defect: the SDK keeps `token_expiry_time` in memory only, so after a
    restart a *stale* token reads as valid (`not None` is "no expiry declared"), the
    refresh branch is skipped, the dead token 401s and the owner is told to
    reauthorize - with a good refresh token sitting on disk. The provider must boot
    knowing the token is expired so the SDK refreshes it."""
    await _store_token(tmp_path)
    # 9 hours later: past the 8-hour lifetime, so this token is dead.
    monkeypatch.setattr(mcp_oauth.time, "time", lambda: _obtained_at(tmp_path) + 9 * 3600)

    config = server_config_from_catalog(lookup("notion"))
    provider = mcp_oauth.build_reconnect_provider(
        tmp_path, config, redirect_uri=OAUTH_REDIRECT, build_provider=_context_build_provider
    )
    expiry = provider.context.token_expiry_time
    assert expiry is not None, "the SDK would treat the stale token as valid and never refresh"
    assert expiry < mcp_oauth.time.time()


async def test_a_live_token_is_not_forced_through_a_refresh(tmp_path: Path) -> None:
    """The other direction: a token still inside its lifetime keeps a future expiry,
    so a restart reconnects on it silently rather than burning a refresh."""
    await _store_token(tmp_path)
    config = server_config_from_catalog(lookup("notion"))
    provider = mcp_oauth.build_reconnect_provider(
        tmp_path, config, redirect_uri=OAUTH_REDIRECT, build_provider=_context_build_provider
    )
    assert provider.context.token_expiry_time > mcp_oauth.time.time()


async def test_a_token_of_unknown_age_is_treated_as_expired(tmp_path: Path) -> None:
    """A file written before `obtained_at` existed - every already-authorized
    install. Its age is unknowable, so assume the worst and let the refresh decide;
    the expiry must be *truthy*, since the SDK reads a falsy one as 'never expires'
    and would be back to sending the dead token."""
    await _store_token(tmp_path)
    path = tmp_path / mcp_oauth.TOKENS_DIRNAME / "notion.json"
    saved = json.loads(path.read_text())
    del saved["obtained_at"]
    path.write_text(json.dumps(saved))

    config = server_config_from_catalog(lookup("notion"))
    provider = mcp_oauth.build_reconnect_provider(
        tmp_path, config, redirect_uri=OAUTH_REDIRECT, build_provider=_context_build_provider
    )
    expiry = provider.context.token_expiry_time
    assert expiry, "a falsy expiry means 'no expiry declared' to the SDK"
    assert expiry < mcp_oauth.time.time()


async def test_a_token_with_no_declared_lifetime_keeps_no_expiry(tmp_path: Path) -> None:
    """A server that declares no `expires_in` is saying the token does not expire.
    Inventing an expiry for it would refresh a token that never needed it."""
    await _store_token(tmp_path, expires_in=None)
    config = server_config_from_catalog(lookup("notion"))
    provider = mcp_oauth.build_reconnect_provider(
        tmp_path, config, redirect_uri=OAUTH_REDIRECT, build_provider=_context_build_provider
    )
    assert provider.context.token_expiry_time is None


def _obtained_at(tmp_path: Path) -> float:
    saved = json.loads((tmp_path / mcp_oauth.TOKENS_DIRNAME / "notion.json").read_text())
    return float(saved["obtained_at"])


async def test_complete_oauth_flow_rejects_unknown_state() -> None:
    with pytest.raises(mcp_oauth.OAuthError):
        await mcp_oauth.complete_oauth_flow("code", "not-a-real-state")


async def test_start_oauth_flow_surfaces_a_connect_failure(tmp_path: Path) -> None:
    bridge = FakeBridge()
    bridge.fail_connect = True
    with pytest.raises(mcp_oauth.OAuthError):
        await mcp_oauth.start_oauth_flow(
            bridge,
            tmp_path,
            lookup("notion"),
            redirect_uri="http://127.0.0.1:8787/admin/api/mcp/oauth/callback",
            build_provider=_fake_build_provider,
        )


# --- the OAuth routes over HTTP (persistent loop for the cross-request flow) ---


def test_oauth_routes_bridge_two_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_oauth, "_build_provider", _fake_build_provider)
    app = create_app(_settings(tmp_path, mcp_enabled=True))
    app.state.env_path = tmp_path / ".env"

    # `with` keeps one event loop for the client's lifetime, so the connect task the
    # start request suspends survives until the callback request resolves it.
    with TestClient(app, base_url=LOOPBACK) as client:
        app.state.mcp = FakeBridge()

        start = client.post("/admin/api/mcp/oauth/start", json={"name": "notion"})
        assert start.status_code == 200
        assert "state=STATE-XYZ" in start.json()["authorize_url"]

        done = client.get("/admin/api/mcp/oauth/callback?code=xyz&state=STATE-XYZ")
        assert done.status_code == 200
        assert done.headers["content-type"].startswith("text/html")
        assert "connected" in done.text.lower()

    assert (tmp_path / "mcp_tokens" / "notion.json").exists()


def test_oauth_start_rejects_a_non_oauth_name(tmp_path: Path) -> None:
    client = TestClient(_enabled_app(tmp_path), base_url=LOOPBACK)
    resp = client.post("/admin/api/mcp/oauth/start", json={"name": "fetch"})
    assert resp.status_code == 400
    assert "not an OAuth server" in resp.json()["detail"]


def test_oauth_callback_reports_unknown_state_in_html(tmp_path: Path) -> None:
    client = TestClient(_enabled_app(tmp_path), base_url=LOOPBACK)
    resp = client.get("/admin/api/mcp/oauth/callback?code=x&state=stale")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "failed" in resp.text.lower()


# --- the OAuth flow does not leak tasks or registry entries (finding #4) -------
# `callback_handler` awaits the redirect with a timeout, and every error/return path
# in `start` cancels the connect task and evicts the state, so an abandoned flow, a
# stateless authorize URL, and a burst of starts all clean up after themselves.


class _StatelessBridge(FakeBridge):
    """Drives the OAuth handlers with an authorize URL that carries no `state`, the
    one the callback could never be matched to - so `start` must treat it as dead."""

    async def connect_server(
        self, config: ServerConfig, *, secret: str | None = None, auth: Any = None
    ) -> int:
        self.connected.append((config, secret, auth))
        if auth is not None:
            await auth.redirect_handler("https://auth.example/authorize?client_id=abc")
            await auth.callback_handler()  # suspends until start cancels the task
        return 3


class _CountingBridge(FakeBridge):
    """A distinct `state` per flow, so several pending flows coexist in `_FLOWS`
    rather than colliding on one key."""

    def __init__(self) -> None:
        super().__init__()
        self._n = 0

    async def connect_server(
        self, config: ServerConfig, *, secret: str | None = None, auth: Any = None
    ) -> int:
        self.connected.append((config, secret, auth))
        if auth is not None:
            self._n += 1
            await auth.redirect_handler(f"https://auth.example/authorize?state=S{self._n}")
            await auth.callback_handler()
        return 3


async def test_an_abandoned_oauth_flow_is_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner opens the authorize URL, then closes the tab and never returns. The
    suspended connect must give up rather than hold its task and `_FLOWS` entry."""
    monkeypatch.setattr(mcp_oauth, "CALLBACK_TIMEOUT", 0.05)
    bridge = FakeBridge()

    await mcp_oauth.start_oauth_flow(
        bridge, tmp_path, lookup("notion"),
        redirect_uri=OAUTH_REDIRECT, build_provider=_fake_build_provider,
    )
    flow = mcp_oauth._FLOWS["STATE-XYZ"]
    task = flow.task
    assert task is not None

    await asyncio.sleep(0.2)  # past CALLBACK_TIMEOUT

    assert "STATE-XYZ" not in mcp_oauth._FLOWS, "an abandoned flow leaked its registry entry"
    assert task.done(), "an abandoned flow leaked its connect task"


async def test_a_stateless_authorize_url_cancels_the_connect_task(tmp_path: Path) -> None:
    """An authorize URL with no `state` is a flow whose callback can never be matched.
    `start` raises, and it must first cancel the task it left parked in the callback."""
    bridge = _StatelessBridge()
    with pytest.raises(mcp_oauth.OAuthError):
        await mcp_oauth.start_oauth_flow(
            bridge, tmp_path, lookup("notion"),
            redirect_uri=OAUTH_REDIRECT, build_provider=_fake_build_provider,
        )

    await asyncio.sleep(0.05)  # let the cancellation propagate
    lingering = [
        t for t in asyncio.all_tasks()
        if t.get_name() == "mcp-oauth-notion" and not t.done()
    ]
    assert not lingering, "the no-state error stranded the connect task"
    assert mcp_oauth._FLOWS == {}, "a dead flow was left in the registry"


async def test_pending_flows_do_not_grow_without_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of abandoned flows must not pile up in `_FLOWS` forever - the timeout
    reaps every one of them."""
    monkeypatch.setattr(mcp_oauth, "CALLBACK_TIMEOUT", 0.05)
    bridge = _CountingBridge()

    for _ in range(5):
        await mcp_oauth.start_oauth_flow(
            bridge, tmp_path, lookup("notion"),
            redirect_uri=OAUTH_REDIRECT, build_provider=_fake_build_provider,
        )
    # Each abandoned flow (its callback never arrives) reaps itself when
    # CALLBACK_TIMEOUT fires. Don't assert the intermediate "all 5 live" count: with
    # a 50ms timeout a slow runner reaps the early flows before the last one starts
    # (that raced on CI). Assert only the invariant the name promises - none linger -
    # polling generously so the reaper cannot lose the race.
    for _ in range(200):
        if not mcp_oauth._FLOWS:
            break
        await asyncio.sleep(0.02)
    assert mcp_oauth._FLOWS == {}, "abandoned flows were never reaped"


# --- the connect/disconnect lock serialises mcp.json writers (finding #6) ------


class _OrderBridge(FakeBridge):
    """Records the interleaving of its connect bodies. With the route-level lock the
    two persist+connect regions run one after the other; without it they overlap at
    the await and the `mcp.json` read-modify-write can lose an update."""

    def __init__(self) -> None:
        super().__init__()
        self.order: list[str] = []

    async def connect_server(
        self, config: ServerConfig, *, secret: str | None = None, auth: Any = None
    ) -> int:
        self.order.append(f"start:{config.name}")
        await asyncio.sleep(0.02)
        self.order.append(f"end:{config.name}")
        self.connected.append((config, secret, auth))
        return 3


async def test_concurrent_connects_are_serialized(tmp_path: Path) -> None:
    bridge = _OrderBridge()
    app = _enabled_app(tmp_path, bridge)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=LOOPBACK) as client:
        await asyncio.gather(
            client.post("/admin/api/mcp/connect", json={"name": "fetch"}),
            client.post("/admin/api/mcp/connect", json={"name": "time"}),
        )

    assert bridge.order == ["start:fetch", "end:fetch", "start:time", "end:time"], (
        "the two persist+connect regions interleaved"
    )
    # Both landed in mcp.json - the serialised read-modify-write lost neither.
    assert {c.name for c in load_config(tmp_path).servers} == {"fetch", "time"}


# --- g. a server's own credentials live on its card --------------------------
#
# `GOOGLE_OAUTH_CLIENT_ID`/`SECRET` are a property of one catalog entry, not of the
# daemon, so they belong here rather than in Settings' KEYS card - and a card only
# rendered when MCP is on answers "only when MCP is enabled" for free.


def test_catalog_reports_passthrough_names_and_whether_they_are_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "id-value")
    monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_SECRET", raising=False)
    client = TestClient(_enabled_app(tmp_path), base_url=LOOPBACK)

    entries = {e["name"]: e for e in client.get("/admin/api/mcp/catalog").json()["catalog"]}
    google = entries["google"]
    states = {p["name"]: p["set"] for p in google["passthrough"]}

    assert states == {"GOOGLE_OAUTH_CLIENT_ID": True, "GOOGLE_OAUTH_CLIENT_SECRET": False}
    assert "id-value" not in json.dumps(google), "a credential value left the machine"


def test_connect_writes_passthrough_credentials_and_makes_them_effective_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`.env` is only read into `os.environ` at boot (daemon/cli.py) and the stdio
    child gets these from `os.environ` - so writing the file alone would leave the
    value the owner just typed unusable until a restart."""
    monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_ID", raising=False)
    env = tmp_path / ".env"
    env.write_text("DAEMON_PROVIDER=ollama\n", encoding="utf-8")
    app = _enabled_app(tmp_path)
    app.state.env_path = env
    client = TestClient(app, base_url=LOOPBACK)

    resp = client.post(
        "/admin/api/mcp/connect",
        json={"name": "google", "passthrough": {"GOOGLE_OAUTH_CLIENT_ID": "written-id"}},
    )

    assert resp.status_code == 200, resp.text
    assert "GOOGLE_OAUTH_CLIENT_ID=written-id" in env.read_text(encoding="utf-8")
    assert os.environ["GOOGLE_OAUTH_CLIENT_ID"] == "written-id", (
        "the child reads this from os.environ; a file-only write is invisible until reboot"
    )
    assert "GOOGLE_OAUTH_CLIENT_ID" in ENV_FILE_KEYS, "a shell command would be handed it"


def test_connect_refuses_a_variable_the_entry_does_not_declare(tmp_path: Path) -> None:
    """The allowlist is the catalog's, not the client's (CONTRACTS 13). Otherwise a
    page could write arbitrary environment into the owner's `.env`."""
    env = tmp_path / ".env"
    original = "DAEMON_PROVIDER=ollama\n"
    env.write_text(original, encoding="utf-8")
    app = _enabled_app(tmp_path)
    app.state.env_path = env
    client = TestClient(app, base_url=LOOPBACK)

    resp = client.post(
        "/admin/api/mcp/connect",
        json={"name": "google", "passthrough": {"DAEMON_HOST": "0.0.0.0"}},
    )

    assert resp.status_code == 400
    assert env.read_text(encoding="utf-8") == original
    assert "DAEMON_HOST" not in env.read_text(encoding="utf-8")


# --- the calendar account check (docs/adr/0021) ------------------------------
#
# The settings page cannot offer a real account picker: `get_events` needs the
# address and no google tool will reveal it (see `daemon/admin/google_accounts.py`
# for the measurement). So the page suggests, and this endpoint is how the owner
# confirms a suggestion is actually reachable before saving it.


class _CalendarBridge(FakeBridge):
    """A live `google` server that answers `list_calendars` and nothing else."""

    def __init__(self, reply: str | None = None, *, error: Exception | None = None) -> None:
        super().__init__()
        self.live.add("google")
        self.reply = reply
        self.error = error
        self.calls: list[tuple[str, str, dict]] = []

    async def call(self, server: str, name: str, arguments: dict) -> str:
        self.calls.append((server, name, dict(arguments)))
        if self.error is not None:
            raise self.error
        return self.reply or json.dumps({"result": "Successfully listed 0 calendars:"})


# The live reply, verbatim (2026-09-01).
_LIVE_CALENDARS = json.dumps(
    {
        "result": (
            "Successfully listed 2 calendars for x@y.com:\n"
            '- "Holidays in South Korea" (ID: en.south_korea#holiday@group.v.calendar.google.com)\n'
            '- "x@y.com" (Primary) (ID: x@y.com)'
        )
    }
)


def test_the_calendar_check_reports_the_calendar_names(tmp_path: Path) -> None:
    bridge = _CalendarBridge(_LIVE_CALENDARS)
    client = TestClient(_enabled_app(tmp_path, bridge), base_url=LOOPBACK)

    body = client.post("/admin/api/calendar/check", json={"email": "x@y.com"}).json()

    assert body["calendars"] == ["Holidays in South Korea", "x@y.com"]
    assert bridge.calls == [("google", "list_calendars", {"user_google_email": "x@y.com"})]


def test_the_calendar_check_drops_the_calendar_ids(tmp_path: Path) -> None:
    """Same discipline as `agenda._EVENT_RE`: keep the name, drop everything after
    it. The id is an address-shaped string nothing downstream needs, and every
    string that reaches the page is one more to have to reason about."""
    client = TestClient(
        _enabled_app(tmp_path, _CalendarBridge(_LIVE_CALENDARS)), base_url=LOOPBACK
    )

    body = client.post("/admin/api/calendar/check", json={"email": "x@y.com"}).json()

    assert not any("group.v.calendar.google.com" in name for name in body["calendars"])
    assert not any("ID:" in name for name in body["calendars"])


def test_the_calendar_check_needs_an_address(tmp_path: Path) -> None:
    """There is nothing to fall back to - the whole point of the field is that the
    address cannot be discovered."""
    client = TestClient(_enabled_app(tmp_path, _CalendarBridge()), base_url=LOOPBACK)

    assert client.post("/admin/api/calendar/check", json={}).status_code == 400
    assert client.post("/admin/api/calendar/check", json={"email": "  "}).status_code == 400


def test_the_calendar_check_says_which_thing_is_missing(tmp_path: Path) -> None:
    """A wrong address, a lapsed consent and an absent server are three different
    fixes, so they must not all read as "it didn't work"."""
    app = create_app(_settings(tmp_path, mcp_enabled=True))
    app.state.env_path = tmp_path / ".env"
    app.state.mcp = FakeBridge()  # running, but no google server connected
    client = TestClient(app, base_url=LOOPBACK)

    unconnected = client.post("/admin/api/calendar/check", json={"email": "x@y.com"})
    assert unconnected.status_code == 409
    assert "google" in unconnected.json()["detail"]

    from daemon.tools.base import ToolError

    refused = TestClient(
        _enabled_app(tmp_path, _CalendarBridge(error=ToolError("invalid_grant"))),
        base_url=LOOPBACK,
    ).post("/admin/api/calendar/check", json={"email": "x@y.com"})
    assert refused.status_code == 502
    assert "invalid_grant" in refused.json()["detail"]


def test_the_calendar_check_is_gated_on_the_mcp_switch(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path, mcp_enabled=False))
    app.state.env_path = tmp_path / ".env"
    client = TestClient(app, base_url=LOOPBACK)

    reply = client.post("/admin/api/calendar/check", json={"email": "x@y.com"})

    assert reply.status_code == 409
    assert "DAEMON_MCP_ENABLED" in reply.json()["detail"]


def test_an_unparseable_reply_still_counts_as_reached(tmp_path: Path) -> None:
    """The button asks "does this address reach a calendar", and a reply we cannot
    parse still answers yes. Reporting a 502 here would send the owner hunting for
    an auth problem that does not exist."""
    client = TestClient(
        _enabled_app(tmp_path, _CalendarBridge("(no output)")), base_url=LOOPBACK
    )

    reply = client.post("/admin/api/calendar/check", json={"email": "x@y.com"})

    assert reply.status_code == 200
    assert reply.json()["calendars"] == []


def test_an_unauthorised_address_is_summarised_not_dumped(tmp_path: Path) -> None:
    """Measured on the live server: an address it holds no credential for makes it
    open Google's consent page in the owner's browser and answer with ~1.2KB of
    markdown wrapping the authorize URL - a code challenge and the full workspace
    scope included. Useful behaviour (it is how a second account gets authorised)
    and unreadable in a one-line note, so the page gets a sentence and the log gets
    the link.

    409, not 502: nothing is broken, an action is pending.
    """
    long_reply = (
        "**ACTION REQUIRED: Google Authentication Needed for Google Calendar for "
        "'nobody@example.com'**\n\n1. The authorization page has been "
        "**automatically opened in your browser**.\n   Authorization URL: "
        "https://accounts.google.com/o/oauth2/auth?response_type=code&code_challenge=X"
        + "&scope=" + "x" * 900
    )
    from daemon.tools.base import ToolError

    client = TestClient(
        _enabled_app(tmp_path, _CalendarBridge(error=ToolError(long_reply))),
        base_url=LOOPBACK,
    )

    reply = client.post("/admin/api/calendar/check", json={"email": "nobody@example.com"})

    assert reply.status_code == 409
    detail = reply.json()["detail"]
    assert "nobody@example.com" in detail and "sign-in" in detail
    assert "accounts.google.com" not in detail, "the authorize url reached the page"
    assert "code_challenge" not in detail
    assert len(detail) < 300, "the markdown wall reached the page"


def test_a_calendar_name_containing_a_quote_is_not_truncated(tmp_path: Path) -> None:
    """The non-greedy first draft reported `He said "hi"` as `He said ` - a name
    the owner does not recognise, which reads as the check having found the wrong
    account. Greedy against a required literal suffix, like `agenda._EVENT_RE`."""
    reply = json.dumps(
        {
            "result": (
                "Successfully listed 2 calendars for x@y.com:\n"
                '- "He said "hi"" (ID: weird@group.calendar.google.com)\n'
                '- "x@y.com" (Primary) (ID: x@y.com)'
            )
        }
    )
    client = TestClient(_enabled_app(tmp_path, _CalendarBridge(reply)), base_url=LOOPBACK)

    body = client.post("/admin/api/calendar/check", json={"email": "x@y.com"}).json()

    assert body["calendars"] == ['He said "hi"', "x@y.com"]

"""The admin JSON API and its server-rendered shell.

Endpoints (docs/design/2026-08-07-m5-admin-web-design.md, "JSON API"):

    GET   /admin/                 the shell page (static, self-contained, offline)
    GET   /admin/api/health       the same body as /health
    POST  /admin/api/chat-test    {text} -> {reply}; side-effect free
    GET   /admin/api/settings     editable settings, secrets masked
    PATCH /admin/api/settings     validate -> write .env -> {restart_required, supervised}
    POST  /admin/api/restart      graceful exit, only when supervised
    GET   /admin/api/voice-sample/{provider}/{voice}  a preview clip (audio/mpeg), allowlist-gated
    GET   /admin/api/activity     the merged decision log (proactivity, tools, reflection)
    GET   /admin/api/proactive/today   today's rounds, budget and timeline marks
    GET   /admin/api/proactive/wakes   today's wakes, the quiet hold, fuses, usage, rules
    POST  /admin/api/proactive/quiet   {until: ISO | null} -> {quiet}; null lifts the hold
    GET   /admin/api/tools/log    tool calls and refusals with their policy decision
    GET   /admin/api/memory       USER.md, the last weekly tidy-up, curated facts,
                                  entity notes, the reflection history
    POST  /admin/api/memory/{id}/status  {status} -> {id, status, changed}; 409 on a held key
    POST  /admin/api/memory/{id}/mention  {no_mention} -> {id, no_mention, changed}
    GET   /admin/api/persona      the anchor, learned rules with evidence, diaries
    GET   /admin/api/persona/seed the seed for editing, unbudgeted; 409 if undecodable
    PUT   /admin/api/persona/seed {text, sha256} -> {saved, sha256, lines, backup}
    POST  /admin/api/persona/forget  {id, why} -> {retired, id}; 409 on a diverged file
    POST  /admin/api/reflect      {} -> {results: [...]}; runs under the shared catch-up lock
    POST  /admin/api/persona/evolve  {force} -> {date, skipped, ...}; same lock

    --- Phase 2, all behind DAEMON_MCP_ENABLED (409 with guidance when off) ---
    GET    /admin/api/mcp/catalog          the trusted catalog (no commands/urls)
    GET    /admin/api/mcp/servers          configured servers + connection state
    POST   /admin/api/mcp/connect          {name, secret?} -> persist then connect
    DELETE /admin/api/mcp/servers/{name}   unregister + disconnect (idempotent)
    POST   /admin/api/mcp/oauth/start      {name, client_id?, client_secret?} -> {authorize_url}
    GET    /admin/api/mcp/oauth/callback   code+state -> finish connect, persist token
    POST   /admin/api/calendar/check       {email} -> {calendars: [...]}; read-only probe

The chat test is the load-bearing one. It calls the gateway directly with
`Task.CHAT_TEXT` and **no tools**, records nothing, embeds nothing, and never
claims owner origin (decision 2). That is not a shortcut - with no auth (decision
1) the web cannot honestly prove owner origin, and a tool path reachable from
127.0.0.1 is exactly the CONTRACTS-10 hole the origin gate exists to close. So
the path simply does not exist here.

The MCP routes stay honest about the same boundary a different way: they install
and connect servers, but every tool a server offers is registered `guarded` by the
engine (daemon/tools/mcp.py) and still passes the origin gate, so nothing the web
adds here can run on a turn that is not the owner's (CONTRACTS 10, 12).
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
import sqlite3
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from daemon import clock
from daemon.admin.activity import (
    activity_payload,
    clamp_limit,
    quiet_view,
    today_payload,
    tool_log_payload,
    wakes_payload,
)
from daemon.admin.mcp_oauth import (
    OAuthError,
    abandon_pending_flows,
    complete_oauth_flow,
    forget_authorization,
    load_client_credentials,
    oauth_redirect_uri,
    start_oauth_flow,
    update_client_credentials,
)
from daemon.admin.mind import memory_payload, persona_payload
from daemon.admin.restart import is_supervised, schedule_exit
from daemon.admin.seed_io import (
    SeedConflict,
    SeedRejected,
    SeedUnreadable,
    read_seed,
    write_seed,
)
from daemon.admin.settings_io import (
    PatchError,
    apply_patch,
    current_settings_payload,
    write_env_secret,
)
from daemon.app import (
    health_payload,
    open_store,
    run_persona_evolution_now,
    run_reflection_now,
)
from daemon.config import (
    ENV_FILE_KEYS,
    GEMINI_LIVE_VOICES,
    OPENAI_REALTIME_VOICES,
    VOICE_PROVIDERS,
)
from daemon.llm.base import Message, ProviderError
from daemon.mcp_catalog import CATALOG, CatalogEntry, lookup
from daemon.memory.curated import CuratedMemory
from daemon.memory.quality import OWNER_REASON, QUALITIES, QualityDoor, QualitySidecar
from daemon.persona.rules import LearnedFileDiverged, LearnedRules
from daemon.proactivity import agenda
from daemon.proactivity.journal import Journal, Quiet
from daemon.setup import check_anthropic, check_gemini, check_openai
from daemon.tasks import Task
from daemon.tools.base import ToolError
from daemon.tools.mcp import (
    load_config,
    missing_passthrough_env,
    remove_server,
    save_server,
    server_config_from_catalog,
)

SHELL = Path(__file__).parent / "static" / "index.html"

VOICE_SAMPLES = Path(__file__).parent / "static" / "voice-samples"
"""Committed MP3 previews, produced offline by evals/gen_voice_samples.py, one per
voice under <provider>/. Served locally so preview needs no key and no network -
the admin stays offline (design decision 4: no CDN, offline operation preserved)."""

CHAT_TEST_TIMEOUT = 60.0
"""Ceiling on the chat-test round-trip. A hung provider must not hold the admin
request open forever - past this the answer is a 504 that says so, not a socket that
never closes (finding #7)."""

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
"""The only Host/Origin hostnames the admin serves. Anything else is either a
DNS-rebinding attempt or a genuinely remote caller, and the admin is loopback-only
by design (docs/design decision 1)."""

_UNSAFE_METHODS = frozenset({"POST", "PATCH", "PUT", "DELETE"})
_SAFE_FETCH_SITES = frozenset({"same-origin", "same-site", "none"})


def _hostname(authority: str) -> str:
    """The bare host of a `Host`/`Origin` authority, port and IPv6 brackets removed.

    `127.0.0.1:8787` -> `127.0.0.1`; `[::1]:8787` -> `::1`; `localhost` -> `localhost`.
    """
    authority = authority.strip()
    if not authority:
        return ""
    if authority.startswith("["):  # `[::1]` or `[::1]:8787`
        return authority[1:].split("]", 1)[0]
    return authority.rsplit(":", 1)[0] if ":" in authority else authority


async def _loopback_only(request: Request) -> None:
    """Reject CSRF and DNS-rebinding on the no-auth loopback admin (finding #1).

    The admin deliberately has no auth: local is owner (docs/design decision 1). That
    makes two browser attacks reachable, and this router-level guard closes both:

      * DNS-rebinding - a page whose domain the attacker has re-pointed at 127.0.0.1
        can talk to us same-origin. The defence is the `Host` header: the browser
        still sends the attacker's name, and we serve only loopback hostnames.
      * cross-site CSRF - a *simple* request (text/plain body, no custom header) skips
        the CORS preflight, so its side effect lands unseen. For unsafe methods we
        refuse a request the browser labels cross-site (`Sec-Fetch-Site`) or whose
        `Origin` is not loopback. The admin's own same-origin fetches carry neither
        signal against them, so the served page keeps working.
    """
    if _hostname(request.headers.get("host", "")) not in LOOPBACK_HOSTS:
        raise HTTPException(
            status_code=403,
            detail=(
                "the admin is loopback-only; this request's Host is not a loopback "
                "address (a DNS-rebinding attempt looks exactly like this)."
            ),
        )
    if request.method not in _UNSAFE_METHODS:
        return
    fetch_site = request.headers.get("sec-fetch-site")
    if fetch_site is not None and fetch_site not in _SAFE_FETCH_SITES:
        raise HTTPException(
            status_code=403,
            detail=(
                f"cross-site request refused (Sec-Fetch-Site: {fetch_site}); the "
                "admin accepts writes only from its own page."
            ),
        )
    origin = request.headers.get("origin")
    if origin and _hostname(urlsplit(origin).netloc) not in LOOPBACK_HOSTS:
        raise HTTPException(
            status_code=403,
            detail="cross-origin request refused; the Origin is not a loopback address.",
        )


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", dependencies=[Depends(_loopback_only)])


@router.get("/", response_class=HTMLResponse)
async def shell() -> HTMLResponse:
    """The one page. Read from disk each request rather than cached in memory:
    it is one small file, and a running daemon should serve an edited admin
    without a restart of its own."""
    return HTMLResponse(SHELL.read_text(encoding="utf-8"))


@router.get("/api/health")
async def health(request: Request) -> dict[str, Any]:
    return health_payload(request.app.state, request.app.state.settings)


@router.post("/api/chat-test")
async def chat_test(request: Request) -> JSONResponse:
    """A routed provider round-trip and nothing else - the chat version of /health.

    No persona, no recall, no history, no tools, no write. Just: is the model
    DAEMON_PROVIDER routes `chat_text` to reachable, and what does it say back? Everything
    that would make it a conversation is deliberately absent (see module docstring).
    """
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    text = str(body.get("text", "")).strip() if isinstance(body, dict) else ""
    if not text:
        return JSONResponse({"detail": "text is required"}, status_code=400)

    gateway = request.app.state.gateway
    try:
        completion = await asyncio.wait_for(
            gateway.complete(Task.CHAT_TEXT, [Message(role="user", content=text)]),
            timeout=CHAT_TEST_TIMEOUT,
        )
    except TimeoutError:
        # A hung provider would otherwise hold this request open forever (finding #7).
        return JSONResponse(
            {"detail": "the model did not respond in time"}, status_code=504
        )
    except ProviderError as exc:
        # An unreachable or misconfigured provider is exactly what this endpoint
        # exists to surface (a missing model, a bad key, ollama down). Return the
        # message as a 502 so the UI shows "model not found" rather than a 500
        # traceback - the diagnostic is the whole point of a chat health check.
        return JSONResponse({"detail": str(exc)}, status_code=502)
    return JSONResponse({"reply": completion.text})


_PROBES: dict[str, tuple[str, str, str]] = {
    # provider -> (key attr, model attr, the `.env` key its model list answers).
    "anthropic": ("anthropic_api_key", "anthropic_model", "DAEMON_ANTHROPIC_MODEL"),
    "openai": ("openai_api_key", "openai_model", "DAEMON_OPENAI_MODEL"),
    "gemini": ("gemini_api_key", "gemini_model", "DAEMON_GEMINI_MODEL"),
}

# Substrings marking a model the account can reach but nobody picks as a *chat*
# model: image, audio, embedding and tool specialties. A key's `/models` lists them
# all - Gemini alone returns image/tts/robotics/deep-research/computer-use variants
# that all pass its `generateContent` filter - and a picker of every capability is a
# wall the owner scrolls past when the one question here is "which model answers".
# Substrings, not a fixed id set, so a newly released `-image`/`-tts` variant is
# excluded on arrival; the tradeoff is that it drifts as vendors coin new families.
#
# Two markers deliberately drop ids that *are* chat-capable, because this picker
# configures the ordinary text path and those aren't the mainstream answer: `vision`
# (the legacy `gpt-4-vision-preview` shape; today's flagships fold vision in without
# the suffix) and `audio` (`gpt-4o-audio-preview`). `search` is intentionally absent
# - a grounded-search chat variant is still a chat model, so it is not hidden.
#
# Applied ONLY here (the admin picker), not to the wizard: `_chat_only` is imported
# nowhere in `daemon/setup.py`. The wizard's own defence is weaker than it looks and
# left as-is on purpose - `setup._newest_first` sinks non-chat ids by real date for
# OpenAI/Anthropic, but `DAEMON_GEMINI_MODEL` is not date-ordered (it sorts by a
# version parsed from the id), so a Gemini specialty preview sharing the flagship's
# version can still surface in the wizard's folded menu. Narrowing that is a separate
# change against `setup`'s deliberate no-hide-list stance, not this admin-only fix.
_NOT_CHAT_MARKERS: tuple[str, ...] = (
    "image", "dall-e", "vision", "tts", "audio", "speech", "whisper",
    "transcribe", "embed", "moderation", "guard", "rerank", "lyria", "nano-banana",
    "robotics", "computer-use", "deep-research", "antigravity", "realtime", "-live",
    "veo", "sora",
)


def _chat_only(ids: Iterable[str]) -> list[str]:
    """Drop the non-chat specialties (`_NOT_CHAT_MARKERS`) from a probed model list."""
    return [m for m in ids if not any(mark in m.lower() for mark in _NOT_CHAT_MARKERS)]


async def _live_model_lists(settings: Any) -> dict[str, list[str]]:
    """The chat-three providers' live model ids, keyed by provider, for the admin
    datalist (D6, "the daemon-freeze guard").

    `check_anthropic`/`check_openai`/`check_gemini` are sync and hit the network with
    the user's key - up to `HTTP_TIMEOUT` (15s) each. Called directly inside this
    `async def` handler, one slow or hung provider would block the event loop for
    that long, freezing the whole daemon (channel loop, scheduler), not just this
    request - the PortAudio-deadlock class of bug. So each probe runs in its own
    thread (`asyncio.to_thread`) and all three run concurrently (`asyncio.gather`);
    a raise or timeout in any one becomes an empty list for that provider, never a
    propagated exception. Only providers whose key is set are probed at all - a
    provider without a key is absent from the result, not `[]`.
    """

    async def one(
        name: str, key_attr: str, model_attr: str, env_key: str
    ) -> tuple[str, list[str] | None]:
        key = getattr(settings, key_attr, "")
        if not key:
            return name, None
        try:
            # Dispatched on bare names rather than a dict of function objects built
            # once at import time: that would freeze the original check_gemini and
            # make a test's `monkeypatch.setattr(routes, "check_gemini", ...)`
            # silently miss it, running the real (network) one instead. A bare name
            # resolves fresh from this module's globals on every call, so the
            # patched version is what actually runs.
            model = getattr(settings, model_attr, "")
            if name == "gemini":  # check_gemini takes only the key
                verdict = await asyncio.to_thread(check_gemini, key)
            elif name == "openai":
                verdict = await asyncio.to_thread(check_openai, key, model)
            else:
                verdict = await asyncio.to_thread(check_anthropic, key, model)
            return name, _chat_only(verdict.models.get(env_key, ()))
        except Exception:  # noqa: BLE001 - a bad key or a down provider, never our problem
            return name, []

    pairs = await asyncio.gather(*(one(name, *cfg) for name, cfg in _PROBES.items()))
    return {name: ids for name, ids in pairs if ids is not None}


@router.get("/api/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    payload = current_settings_payload(settings, request.app.state.env_path)
    payload["options"]["model_lists"] = await _live_model_lists(settings)
    payload["supervised"] = is_supervised()
    return payload


@router.patch("/api/settings")
async def patch_settings(request: Request) -> JSONResponse:
    """Validate current-plus-patch, and only then write the changed keys to `.env`.

    A rejected patch is a 400 whose body names the problem and whose side effect is
    nothing at all - the write is downstream of a successful `Settings`
    construction (daemon/admin/settings_io.py)."""
    try:
        patch = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    if not isinstance(patch, dict):
        return JSONResponse({"detail": "body must be an object"}, status_code=400)

    try:
        result = apply_patch(patch, request.app.state.env_path)
    except PatchError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    return JSONResponse(
        {"restart_required": bool(result.changed), "supervised": is_supervised()}
    )


@router.post("/api/restart")
async def restart(request: Request) -> JSONResponse:
    """Exit gracefully so the supervisor revives us on the new config - but only
    if a supervisor exists. Otherwise say so plainly rather than killing a process
    nothing will bring back (decision 3).

    The face bus goes to `schedule_exit`, which closes it before the signal: an open
    `/face/stream` is a response uvicorn cannot close, and it used to hold the exit
    this endpoint promises. `getattr` because a test app need not have built one."""
    if not is_supervised():
        return JSONResponse(
            {
                "restarted": False,
                "supervised": False,
                "detail": (
                    "Not running under launchd or systemd, so exiting would just stop "
                    "the daemon. Install it as a service first: `daemon install`."
                ),
            },
            status_code=409,
        )
    schedule_exit(getattr(request.app.state, "face", None))
    return JSONResponse({"restarted": True, "supervised": True})


_VOICE_ALLOWLISTS = {"gemini": GEMINI_LIVE_VOICES, "openai": OPENAI_REALTIME_VOICES}
"""Which voice names each provider serves. A literal map, not zip(VOICE_PROVIDERS, ...):
zip couples this to the tuple's declaration order, so a reorder there would silently swap
the two allowlists (same length, no error). The check below is the loud version of that
coupling - it fails at import if a provider is added to config without an allowlist here."""
if set(_VOICE_ALLOWLISTS) != set(VOICE_PROVIDERS):
    raise RuntimeError(
        f"_VOICE_ALLOWLISTS {sorted(_VOICE_ALLOWLISTS)} out of sync with "
        f"VOICE_PROVIDERS {sorted(VOICE_PROVIDERS)}"
    )


@router.get("/api/voice-sample/{provider}/{voice}")
async def voice_sample(provider: str, voice: str) -> Response:
    """A short preview clip for one voice, as audio/mpeg.

    Both `provider` and `voice` are checked against fixed sets BEFORE any path is
    built, so an unknown provider/voice or a traversal name can never resolve a file.
    A known voice whose clip was not generated is a 404, not a 500 - a missing asset
    degrades to 'no preview'. Clips live under voice-samples/<provider>/<voice>.mp3."""
    allow = _VOICE_ALLOWLISTS.get(provider)
    if allow is None or voice not in allow:
        return JSONResponse({"detail": f"no such voice {provider}/{voice}"}, status_code=404)
    path = VOICE_SAMPLES / provider / f"{voice}.mp3"
    if not path.is_file():
        return JSONResponse(
            {"detail": f"no preview generated for {provider}/{voice}"}, status_code=404
        )
    return Response(path.read_bytes(), media_type="audio/mpeg")


# --- what the daemon decided, read back --------------------------------------
#
# Read-only, and deliberately so: these three exist because the process already
# writes down every gate verdict, tool call and reflection pass and then showed
# none of them. Nothing here writes, and the store handle is opened and closed per
# request (daemon/app.py `open_store`) rather than held, so a page left open
# overnight does not sit on a connection.


@router.get("/api/activity")
async def activity(request: Request, kind: str = "all", limit: int = 60) -> JSONResponse:
    """The merged log: proactivity rounds, tool calls, reflection passes."""
    settings = request.app.state.settings
    with open_store(settings) as store:
        payload = activity_payload(store, kind=kind, limit=clamp_limit(limit))
    return JSONResponse(payload)


@router.get("/api/proactive/today")
async def proactive_today(request: Request) -> JSONResponse:
    """Today's rounds, the budget still left, and the 24-hour timeline's marks."""
    settings = request.app.state.settings
    with open_store(settings) as store:
        payload = today_payload(store, settings)
    return JSONResponse(payload)


@router.get("/api/proactive/wakes")
async def proactive_wakes(request: Request) -> JSONResponse:
    """The Proactive view in wake mode. `Journal` and `Quiet` are built here from the
    data dir rather than shared with the lifespan: this only reads the journal (ids
    are issued by the writer's instance), `Quiet` re-reads its file every time, and
    the page must also work when proactivity is off and the lifespan built neither."""
    settings = request.app.state.settings
    with open_store(settings) as store:
        payload = wakes_payload(
            store,
            Journal(settings.data_dir),
            Quiet(settings.data_dir),
            settings,
            clock.now(),
        )
    return JSONResponse(payload)


@router.post("/api/proactive/quiet")
async def proactive_quiet(request: Request) -> JSONResponse:
    """Pause her until a time, or lift the hold with an explicit `null`."""
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    # A missing key is refused: read as `null` it would lift the owner's hold.
    if not isinstance(body, dict) or "until" not in body:
        return JSONResponse({"detail": "body must be {until: ISO time | null}"}, status_code=400)

    quiet = Quiet(request.app.state.settings.data_dir)
    now = clock.now()
    until = None
    if body["until"] is not None:
        try:
            until = datetime.fromisoformat(body["until"])
        except (TypeError, ValueError):
            until = None
        if until is None or until.tzinfo is None or until <= now:
            return JSONResponse(
                {"detail": "until must be a future ISO-8601 time with an offset"},
                status_code=400,
            )
    try:
        if until is None:
            quiet.clear()
        else:
            quiet.set(until, by="admin", why="paused from the admin page", now=now)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"the hold was not changed: quiet.md could not be written ({exc.strerror})",
        ) from exc
    return JSONResponse({"quiet": quiet_view(quiet, now)})


@router.get("/api/tools/log")
async def tools_log(request: Request, limit: int = 60) -> JSONResponse:
    """Tool calls with the policy decision that let them run, refusals included."""
    settings = request.app.state.settings
    with open_store(settings) as store:
        payload = tool_log_payload(store, limit=clamp_limit(limit))
    return JSONResponse(payload)


# --- Memory and Persona: what she knows, and what she worked out -------------
# The read half. Not on the 15-second poll the browser runs for health/activity:
# these change once a day and carry ~12 KB of markdown, so `index.html` loads them
# on tab entry, on an explicit refresh, and after a write.


@router.get("/api/memory")
async def memory(request: Request) -> JSONResponse:
    """Curated facts, entity notes, and the reflection history with its artifacts."""
    settings = request.app.state.settings
    with open_store(settings) as store:
        payload = memory_payload(store, settings.data_dir)
    return JSONResponse(payload)


@router.patch("/api/messages/{message_id}/quality")
async def message_quality(request: Request, message_id: int) -> JSONResponse:
    """The owner overrules the door on one message, either way.

    `ok` puts a row the classifier set aside back among the things reflection and
    recall may read; `ambient` or `noise` sets aside one it missed. Written as
    `quality_by = owner`, which the classifier never overrides, and through
    `QualityDoor` - so `memory/quality.jsonl` has it before the mirror does and
    the ruling survives a rebuild (daemon/memory/quality.py).

    Nothing is deleted on either side of this: the row and its markdown record
    stay exactly as they were, and the flip can be flipped back.
    """
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "body must be an object"}, status_code=400)
    quality = body.get("quality")
    if quality not in QUALITIES:
        raise HTTPException(
            status_code=400, detail="quality must be one of " + ", ".join(QUALITIES)
        )

    settings = request.app.state.settings
    with open_store(settings) as store:
        if message_id not in store.messages_by_ids([message_id]):
            raise HTTPException(status_code=404, detail=f"no message with id {message_id}")
        door = QualityDoor(store, QualitySidecar(settings.data_dir))
        # False here only means the row already carried exactly this ruling.
        changed = door.label(message_id, quality, OWNER_REASON, by="owner")
    return JSONResponse(
        {"id": message_id, "quality": quality, "by": "owner", "changed": changed}
    )


OWNER_CORRECTION = "owner_correction"
"""`memory_entries.status_reason` when the owner marks a fact wrong or outdated
on this page. The same word `correct_memory` writes - it is the same act, and
`status_by` (`owner` here, `correction` there) is what tells a click from a
sentence."""

OWNER_RESTORE = "owner_restore"
"""`memory_entries.status_reason` when the owner puts an ended fact back."""

FACT_LOCK_WAIT_SECONDS = 3.0
"""How long a fact button waits for `catchup_lock` - `correct_memory`'s bound
(`tools/memory_tool.LOCK_WAIT_SECONDS`), for its reason. The nightly and weekly
passes hold the lock only while they write, not across their model calls, so
this is rarely reached; it is still a bound, because a click that waits without
one is a page that looks hung, and a browser that gives up first leaves the
owner not knowing whether the fact changed. Past this the answer is a 409
saying nothing was changed."""

FACT_STATUSES = ("active", "retired", "expired")
"""`memory_entries.status`, exactly. `retired` is the page's "Wrong" (it was never
true), `expired` its "Outdated" (it was and no longer is), `active` its "Restore"."""


@router.post("/api/memory/{fact_id}/status")
async def memory_fact_status(request: Request, fact_id: int) -> JSONResponse:
    """The owner rules on one curated fact: wrong, outdated, or back.

    The same move `correct_memory` makes mid-conversation
    (daemon/tools/memory_tool.py), plus the one that tool cannot make - `active`,
    which is what makes every ending reversible, the tool's and consolidation's
    included (docs/adr/0022). Through `CuratedMemory.set_status`, so `core.md`
    has the fact under its new heading before the mirror commits; nothing is
    deleted in either direction.

    A restore can be refused: if another active fact holds the same supersession
    key - the fact that replaced this one - two active rows for one key is the
    contradiction the index exists to prevent, and which of the two is true is
    the owner's call. That is a 409 naming the way out, not a 500.
    """
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "body must be an object"}, status_code=400)
    status = body.get("status")
    if status not in FACT_STATUSES:
        raise HTTPException(
            status_code=400, detail="status must be one of " + ", ".join(FACT_STATUSES)
        )

    settings = request.app.state.settings
    with open_store(settings) as store:
        if store.entry_by_id(fact_id) is None:
            raise HTTPException(status_code=404, detail=f"no fact with id {fact_id}")
        try:
            # The lock a pass holds while it writes: core.md is rewritten whole
            # from what this connection can see, and a pass mid-write on its own
            # connection has rows this one cannot.
            lock = request.app.state.catchup_lock
            try:
                await asyncio.wait_for(lock.acquire(), FACT_LOCK_WAIT_SECONDS)
            except TimeoutError:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Memory is busy: a reflection or tidy-up pass is writing it "
                        f"right now. Fact {fact_id} was not changed - try again in a "
                        "few minutes."
                    ),
                ) from None
            try:
                replacement = _instruction_replacement(store, fact_id)
                if status == "active" and replacement is not None:
                    # An instruction saved by `remember` has no supersession key,
                    # so the index below never refuses this: both would be in
                    # force, the old one and the one that corrected it.
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"fact {fact_id} was replaced by fact {replacement}, which "
                            "is still active. Mark that one wrong or outdated first, "
                            "then restore this one."
                        ),
                    )
                changed = await CuratedMemory(settings.data_dir, store).set_status(
                    fact_id,
                    status,
                    reason=OWNER_RESTORE if status == "active" else OWNER_CORRECTION,
                    by="owner",
                    now=clock.now(),
                )
            finally:
                lock.release()
        except sqlite3.IntegrityError:
            # `set_entry_status` has rolled back, so these reads see the table as
            # it stands. Only the one collision this route can explain gets the
            # explanation: an IntegrityError for any other reason is a defect, and
            # telling the owner to go and retire some other fact would send them
            # to fix something that is not broken.
            holder = _key_holder(store, fact_id) if status == "active" else None
            if holder is None:
                raise
            raise HTTPException(
                status_code=409,
                detail=(
                    f"fact {fact_id} was replaced by fact {holder}, which is still "
                    "active. Mark that one wrong or outdated first, then restore "
                    "this one."
                ),
            ) from None
    # False only means the fact was already in that status.
    return JSONResponse({"id": fact_id, "status": status, "by": "owner", "changed": changed})


@router.post("/api/memory/{fact_id}/mention")
async def memory_fact_mention(request: Request, fact_id: int) -> JSONResponse:
    """The owner's "Don't bring up" on one memory, and taking it back.

    Not a status: the memory stays in force and answers a question; what changes
    is whether it is brought up unasked (docs/adr/0028). Same lock and same bound
    as the status route, because it rewrites `core.md` the same way.
    """
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "body must be an object"}, status_code=400)
    flag = body.get("no_mention")
    if not isinstance(flag, bool):
        raise HTTPException(status_code=400, detail="no_mention must be true or false")

    settings = request.app.state.settings
    with open_store(settings) as store:
        if store.entry_by_id(fact_id) is None:
            raise HTTPException(status_code=404, detail=f"no fact with id {fact_id}")
        lock = request.app.state.catchup_lock
        try:
            await asyncio.wait_for(lock.acquire(), FACT_LOCK_WAIT_SECONDS)
        except TimeoutError:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Memory is busy: a reflection or tidy-up pass is writing it "
                    f"right now. Fact {fact_id} was not changed - try again in a "
                    "few minutes."
                ),
            ) from None
        try:
            changed = await CuratedMemory(settings.data_dir, store).set_no_mention(
                fact_id, flag, now=clock.now()
            )
        finally:
            lock.release()
    # False only means the flag already had that value.
    return JSONResponse({"id": fact_id, "no_mention": flag, "changed": changed})


def _instruction_replacement(store: Any, fact_id: int) -> int | None:
    """The id of the active standing instruction that replaced this ended one, or
    None when it is not an instruction, was not replaced, or what replaced it has
    ended too."""
    row = store.entry_by_id(fact_id)
    if (
        row is None
        or row["kind"] != "instruction"
        or row["status"] == "active"
        or row["superseded_by"] is None
    ):
        return None
    successor = store.entry_by_id(int(row["superseded_by"]))
    if successor is None or successor["status"] != "active":
        return None
    return int(successor["id"])


def _key_holder(store: Any, fact_id: int) -> int | None:
    """The id of the *other* active fact holding this fact's supersession key,
    or None when that is not what is in the way."""
    row = store.entry_by_id(fact_id)
    if row is None or not row["supersession_key"]:
        return None
    holder = store.active_entry_for_key(row["supersession_key"])
    if holder is None or int(holder["id"]) == fact_id:
        return None
    return int(holder["id"])


@router.get("/api/persona")
async def persona(request: Request) -> JSONResponse:
    """The anchor readout, learned rules with their evidence, observations, diaries."""
    settings = request.app.state.settings
    with open_store(settings) as store:
        payload = persona_payload(store, settings.data_dir, settings)
    return JSONResponse(payload)


@router.get("/api/persona/seed")
async def persona_seed(request: Request) -> JSONResponse:
    """The seed as the editor must load it: whole, and with the hash a save needs.

    Deliberately *not* `/api/persona`'s copy of the same file. That one shares a
    64 KB body budget with the diaries and comes back `text: None` once they fill
    it (`daemon/admin/mind.py:_file_view`), which an editor would show as an empty
    box over a file full of text - and then save.
    """
    settings = request.app.state.settings
    try:
        view = read_seed(settings.data_dir)
    except SeedUnreadable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    return JSONResponse(
        {
            "text": view.text,
            "sha256": view.sha256,
            "exists": view.exists,
            "file": view.file,
        }
    )


# The write half: four handles. Three call a function the CLI already calls, and
# none of them adds or edits a learned rule - `persona/learned.md` is AI-owned
# (docs/CONTRACTS.md non-negotiable 5) and retiring is the one thing a human was
# ever able to ask for (`daemon persona forget`).
#
# The fourth writes `seed.md`, which no route used to do. docs/adr/0019 is the
# record: the anchor is that no *model output* reaches the seed, and this handler
# writes one string that arrived on the request and calls nothing that thinks.
# `daemon/admin/seed_io.py` carries the refusals; there is no second write path,
# and `tests/test_admin_seed.py` fails if one appears.


@router.put("/api/persona/seed")
async def persona_seed_save(request: Request) -> JSONResponse:
    """Replace `persona/seed.md` with what the owner typed.

    No lock, unlike the three handlers below it. Nothing else in the
    daemon writes this file, and the passes that *read* it (`persona/evolve.py`,
    `proactivity/judge.py`, `load_persona` on every turn) get the old text or the
    new one from an atomic replace - never a half-written file. A lock here would
    serialise the save behind a reflection run for no property it needs.
    """
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "body must be an object"}, status_code=400)
    text = body.get("text")
    if not isinstance(text, str):
        raise HTTPException(status_code=400, detail="text must be a string")
    expected = body.get("sha256")
    if not isinstance(expected, str):
        # Required, not defaulted. A missing hash standing for "there was no
        # file" is the one reading that overwrites, and it is exactly what a
        # client that forgot the field sends.
        raise HTTPException(
            status_code=400, detail="sha256 is required - reload the seed and save again"
        )

    settings = request.app.state.settings
    try:
        saved = write_seed(settings.data_dir, text, expected_sha256=expected)
    except SeedRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except (SeedConflict, SeedUnreadable) as exc:
        # 409 and the exception's own words, the same shape `forget` uses for a
        # diverged `learned.md`: a refusal with a fix in it, not a broken button.
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"could not write the seed: {exc}") from None
    return JSONResponse(
        {"saved": True, "sha256": saved.sha256, "lines": saved.lines, "backup": saved.backup}
    )


@router.post("/api/persona/forget")
async def persona_forget(request: Request) -> JSONResponse:
    """Retire one learned rule. The browser's `daemon persona forget`."""
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "body must be an object"}, status_code=400)
    raw_id = body.get("id")
    # `bool` is an `int` subclass and JSON numbers with a fraction decode as
    # `float`, so a bare `int(...)` coercion also accepts `true` (-> 1) and
    # `3.9` (-> 3) - either retires a rule the caller never named.
    if isinstance(raw_id, bool) or not isinstance(raw_id, int):
        raise HTTPException(status_code=400, detail="id must be a rule id")
    rule_id = raw_id
    why = str(body.get("why") or "").strip()
    if not why:
        # Required for the same reason the CLI requires it: a rule that vanished
        # with no reason is indistinguishable from one that vanished by accident.
        raise HTTPException(status_code=400, detail="why is required")

    settings = request.app.state.settings
    with open_store(settings) as store:
        try:
            # Same lock reflect_now/persona_evolve take: `retire` snapshots the
            # active rows, then awaits a file read and a threaded write, and
            # nothing in `diverged_bodies` catches a mirror row that outran the
            # snapshot - only the other direction (file has an orphan the mirror
            # doesn't). Without this lock, a weekly `add()` finishing inside that
            # window would have its new bullets silently dropped by this rewrite.
            # `pass_lock`, not `catchup_lock`: the weekly persona pass is the
            # other writer of `learned.md`, and `pass_lock` is the one it holds.
            async with request.app.state.pass_lock:
                retired = await LearnedRules(settings.data_dir, store).retire(rule_id, why=why)
        except LearnedFileDiverged as diverged:
            # 409, and the exception's own words. This is a refusal with a fix -
            # the file holds bullets the mirror does not know, and rewriting it
            # would drop them (daemon/cli.py:1237-1239). A generic failure here
            # reads as a broken button.
            raise HTTPException(status_code=409, detail=str(diverged)) from None
    if not retired:
        raise HTTPException(status_code=404, detail=f"no active rule with id {rule_id}")
    return JSONResponse({"retired": True, "id": rule_id})


@router.post("/api/reflect")
async def reflect_now(request: Request) -> JSONResponse:
    """Run the reflection pass over every unreflected day, now.

    Takes `app.state.pass_lock` - the same lock the 04:00 cron and the boot
    catch-up take. Two `run(date)` for one day double-write its append-only
    artifact and its observations (`_lifespan` in daemon/app.py). The pass is
    also handed `app.state.catchup_lock`, which it holds only while it writes
    `core.md`.
    """
    settings = request.app.state.settings
    state = request.app.state
    try:
        results = await run_reflection_now(
            settings, state.pass_lock, state.catchup_lock, state.open_voice
        )
    except Exception as exc:  # noqa: BLE001 - a person is waiting for the answer
        raise HTTPException(status_code=502, detail=str(exc)) from None
    return JSONResponse(
        {
            "results": [
                {
                    "date": r.date,
                    "status": r.status,
                    "messages_read": r.messages_read,
                    "facts": r.facts,
                    "entities": r.entities,
                    "observations": r.observations,
                    "problems": list(r.problems),
                }
                for r in results
            ]
        }
    )


@router.post("/api/persona/evolve")
async def persona_evolve(request: Request) -> JSONResponse:
    """Run the weekly persona pass now - the only way to see it without waiting
    for Monday 05:00. Same two locks, same reason as `reflect_now`."""
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "body must be an object"}, status_code=400)
    force = bool(body.get("force"))
    settings = request.app.state.settings
    try:
        result = await run_persona_evolution_now(
            settings,
            request.app.state.pass_lock,
            request.app.state.catchup_lock,
            force=force,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from None
    return JSONResponse(
        {
            "date": result.date,
            "skipped": result.skipped,
            "observations_read": result.observations_read,
            "proposed": result.proposed,
            "added": result.added,
            "retired": result.retired,
            "problems": list(result.problems),
        }
    )


# --- MCP (Phase 2), all behind DAEMON_MCP_ENABLED ----------------------------

MCP_OFF = (
    "MCP is off. Enable DAEMON_MCP_ENABLED on the settings page and restart the "
    "daemon, then this page can install servers."
)


def _mcp_off() -> JSONResponse:
    """The shared 409 for every MCP route when the switch is off.

    A 409 rather than a 404 because the routes exist and the feature is real - it is
    a conflict with the current configuration, and the body says which setting turns
    it on. The engine reads `mcp.json` only when this switch is set (config.py), so
    connecting while it is off would write a server nothing would ever load."""
    return JSONResponse({"detail": MCP_OFF}, status_code=409)


@router.get("/api/mcp/catalog")
async def mcp_catalog(request: Request) -> JSONResponse:
    """The trusted catalog, structured fields only.

    Deliberately not the command or the url: the front-end needs a name, a
    description, and enough about auth to draw the right button (a password field, a
    "Connect with OAuth" button, or a plain Connect). The command a server runs is a
    code constant (CONTRACTS 13) and nothing the browser needs to see."""
    settings = request.app.state.settings
    if not settings.mcp_enabled:
        return _mcp_off()

    def client_of(entry: CatalogEntry) -> dict[str, Any]:
        # For a server whose OAuth client the owner registers themselves: the exact
        # redirect URL to register, the saved client id, and *whether* a secret is
        # saved. The secret itself never travels back to the page.
        name = entry.name
        saved = load_client_credentials(settings.data_dir, name)
        origin = urlsplit(entry.url)
        return {
            "redirect_uri": oauth_redirect_uri(name, settings.host, settings.port),
            # The flow asks for every scope the server advertises, so the owner's app
            # has to hold them all. A link to the server's own list (RFC 9728) rather
            # than a copy here that goes stale the day the server adds one.
            "scopes_url": (
                f"{origin.scheme}://{origin.netloc}/.well-known/oauth-protected-resource"
            ),
            "client_id": saved[0] if saved else "",
            "secret_saved": saved is not None,
        }

    return JSONResponse(
        {
            "catalog": [
                {
                    "name": entry.name,
                    "description": entry.description,
                    "auth": entry.auth,
                    "oauth_verified": entry.oauth_verified,
                    "client": (
                        client_of(entry)
                        if entry.oauth_client == "preregistered"
                        else None
                    ),
                    "needs_key": entry.key_env is not None,
                    # The credentials this server runs its *own* auth with (google's
                    # Google OAuth client). Names and set/unset only, never values -
                    # the same rule the settings page follows for its secrets. They
                    # belong on this card rather than in Settings because they are a
                    # property of one catalog entry, not of the daemon.
                    "passthrough": [
                        {"name": name, "set": bool(os.environ.get(name))}
                        for name in entry.env_passthrough
                    ],
                }
                for entry in CATALOG
            ]
        }
    )


CALENDAR_CHECK_TIMEOUT = 30.0
"""Seconds to wait for `list_calendars`. Longer than a chat test's because the
first call after a restart also pays a stdio server launch and a token refresh
(measured on the live install: an OAuth refresh plus the Calendar round trip).
Bounded at all because a hung MCP server would otherwise hold this request open
forever - the same finding that put a timeout on the chat test."""


@router.post("/api/calendar/check")
async def calendar_check(request: Request) -> JSONResponse:
    """Does this address actually reach a calendar? Read-only, and the answer is
    the calendar names.

    The settings page's `calendar_email` field is a datalist over
    `daemon/admin/google_accounts.py`'s suggestions, which are filenames rather
    than a promise - the address may be stale, mistyped, or for an account whose
    consent has lapsed. `get_events` requires the address (ADR 0021) and there is
    no way to discover it from the server, so the substitute for a picker that
    cannot exist is being able to *check* before saving.

    **Why calling `list_calendars` here is not the shape ADR 0015 forbids.** That
    rule is about the unprompted proactive path, where no person is present and a
    lookup result would silently become the next lookup's argument. Here the owner
    typed the address, pressed a button, and reads the result; nothing this returns
    is fed to another call, and the proactive path still reads only the fixed
    `DAEMON_CALENDAR_EMAIL` the owner then saves. A human in the loop is the whole
    difference, and it is the difference that rule is drawn around.

    Calls the bridge directly, like the other MCP routes, so it reports the live
    connection rather than one this request built and tore down.
    """
    if not request.app.state.settings.mcp_enabled:
        return _mcp_off()
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    email = str(body.get("email", "")).strip() if isinstance(body, dict) else ""
    if not email:
        return JSONResponse({"detail": "email is required"}, status_code=400)

    bridge = request.app.state.mcp
    if bridge is None:
        return JSONResponse({"detail": "the MCP bridge is not running"}, status_code=409)
    if not bridge.is_connected(agenda.SERVER):
        return JSONResponse(
            {
                "detail": (
                    f"the {agenda.SERVER!r} MCP server is not connected - add it on "
                    "the MCP tab first"
                )
            },
            status_code=409,
        )
    try:
        raw = await asyncio.wait_for(
            bridge.call(agenda.SERVER, "list_calendars", {"user_google_email": email}),
            timeout=CALENDAR_CHECK_TIMEOUT,
        )
    except TimeoutError:
        return JSONResponse(
            {"detail": "the calendar did not answer in time"}, status_code=504
        )
    except ToolError as exc:
        # The diagnostic is the point: a wrong address, a lapsed consent and a dead
        # server all land here and all say something the owner can act on.
        detail = str(exc)
        if _NEEDS_CONSENT in detail:
            # Measured on the live server: an address it has no credential for makes
            # it *open Google's consent page in the owner's browser* and answer with
            # ~1.2KB of markdown wrapping the authorize URL. That is genuinely useful
            # - it is how you authorise a second account - but the raw text is
            # unreadable in a one-line note, and the URL carries a code challenge and
            # the full workspace scope, neither of which belongs on a page. Summarised
            # here and logged whole, so `daemon log` still has the link if the browser
            # did not actually open.
            logger.info("calendar check: consent needed for %s: %s", email, detail)
            return JSONResponse(
                {
                    "detail": (
                        f"{email} is not authorised yet - a Google sign-in page has "
                        "been opened in your browser. Finish it, then press Test "
                        "again. (The full link is in `daemon log`.)"
                    )
                },
                status_code=409,
            )
        return JSONResponse({"detail": detail}, status_code=502)
    return JSONResponse({"calendars": _calendar_names(raw)})


_NEEDS_CONSENT = "Authentication Needed"
"""The marker in `workspace-mcp`'s auth-required reply, matched as a substring.

Deliberately one short phrase rather than the whole sentence: the surrounding
markdown carries the service name and the address, so any longer match would be
version- and service-specific. A miss costs the summary, not correctness - the
raw text still reaches the page as a 502.
"""


_CALENDAR_LINE_RE = re.compile(r'^-\s+"(?P<name>.*)"\s+\((?:Primary\)\s+\()?ID:')
r"""One rendered `list_calendars` line, matching what to keep.

Measured shape, 2026-09-01: `- "owner@gmail.com" (Primary) (ID: ...)`. The
id is dropped for the same reason `agenda._EVENT_RE` drops the `Link:` tail -
nothing downstream needs it, and every string that reaches a page is one more
thing to have to reason about.

Greedy against a required literal suffix, not non-greedy up to the first quote:
a calendar named `He said "hi"` renders as `- "He said "hi"" (ID: ...)`, and the
non-greedy form reported it as `He said ` - a name the owner does not recognise,
which reads as the check having found the wrong account. Same shape, and the same
reasoning, as `agenda._EVENT_RE`.
"""


def _calendar_names(raw: str) -> list[str]:
    """The calendar names in a `list_calendars` reply, or `[]`.

    Tolerant on purpose: the reply is a human-readable string wrapped in
    `{"result": ...}`, and an unparseable one still means the call *succeeded*,
    which is the question the button is asking. An empty list renders as "reached
    it, no calendars listed" rather than as a failure.
    """
    try:
        payload = json.loads(raw)
        text = payload.get("result") if isinstance(payload, dict) else None
    except (TypeError, ValueError):
        text = None
    if not isinstance(text, str):
        text = raw
    names = []
    for line in text.splitlines():
        match = _CALENDAR_LINE_RE.match(line.strip())
        if match is not None:
            names.append(match.group("name")[:120])
    return names


@router.get("/api/mcp/servers")
async def mcp_servers(request: Request) -> JSONResponse:
    """The configured servers and whether each is actually connected.

    "Connected" is the bridge's *live session* for that name, not "absent from
    `failures`" - a persisted server that no connect ever succeeded for is in neither
    dict, and the old "not in failures" test showed it falsely green (bug 3). The
    failure reason still rides along for the not-connected ones, because a silently
    absent tool is indistinguishable from a model that chose not to use it."""
    if not request.app.state.settings.mcp_enabled:
        return _mcp_off()
    data_dir = request.app.state.settings.data_dir
    bridge = request.app.state.mcp
    failures: dict[str, str] = dict(getattr(bridge, "failures", {}) or {})
    servers = []
    for config in load_config(data_dir).servers:
        connected = bridge is not None and bridge.is_connected(config.name)
        servers.append(
            {
                "name": config.name,
                "remote": config.is_remote,
                "connected": connected,
                # What the model actually gained. A server that comes up and
                # registers nothing reads as green without this.
                "tools": list(bridge.registered_tools(config.name)) if connected else [],
                "reason": (
                    None
                    if connected
                    else failures.get(config.name)
                    or (
                        "not connected"
                        if bridge is not None
                        else "the MCP bridge is not running"
                    )
                ),
            }
        )
    return JSONResponse({"servers": servers})


@router.post("/api/mcp/connect")
async def mcp_connect(request: Request) -> JSONResponse:
    """Install and connect a catalog server. Persist first, then connect.

    Only a catalog `name` crosses from the client (CONTRACTS 13); the command, url
    and key-var name all come from the trusted entry. OAuth servers are refused here
    - they go through `oauth/start`. A key server needs its secret, which is written
    to `.env` under the entry's `key_env` and then passed to `connect_server`
    explicitly, because a freshly-written `.env` is not yet in this process's
    environment. `save_server` runs before the connect, so a connect that then fails
    leaves the entry showing as configured-but-not-connected rather than vanishing.
    """
    if not request.app.state.settings.mcp_enabled:
        return _mcp_off()
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "body must be an object"}, status_code=400)
    name = str(body.get("name", "")).strip()
    entry = lookup(name)
    if entry is None:
        return JSONResponse(
            {"detail": f"no catalog server named {name!r}"}, status_code=400
        )
    if entry.auth == "oauth":
        return JSONResponse(
            {"detail": f"{name} uses OAuth; start it through /admin/api/mcp/oauth/start"},
            status_code=400,
        )

    bridge = request.app.state.mcp
    if bridge is None:
        return JSONResponse(
            {"detail": "the MCP bridge is not running"}, status_code=409
        )
    settings = request.app.state.settings

    secret: str | None = None
    if entry.auth == "key":
        raw = body.get("secret")
        secret = str(raw).strip() if raw is not None else ""
        if not secret:
            return JSONResponse(
                {"detail": f"{name} needs an API key"}, status_code=400
            )
        assert entry.key_env  # a key server always names its env var (catalog invariant)
        try:
            write_env_secret(request.app.state.env_path, entry.key_env, secret)
        except PatchError as exc:
            # A key carrying a newline would inject an `.env` line (finding #2).
            return JSONResponse({"detail": str(exc)}, status_code=400)

    # Credentials the entry declares it reads from the environment. The allowlist is
    # the *catalog's*, never the client's (CONTRACTS 13): a body naming any other
    # variable would otherwise let a page write arbitrary environment into `.env`.
    supplied = body.get("passthrough")
    if supplied is not None:
        if not isinstance(supplied, dict):
            return JSONResponse(
                {"detail": "passthrough must be an object of name -> value"},
                status_code=400,
            )
        unknown = set(supplied) - set(entry.env_passthrough)
        if unknown:
            return JSONResponse(
                {"detail": f"{name} does not read: {', '.join(sorted(unknown))}"},
                status_code=400,
            )
        for var, raw in supplied.items():
            value = str(raw).strip()
            if not value:
                continue  # empty means "leave the working value alone", as for secrets
            try:
                write_env_secret(request.app.state.env_path, var, value)
            except PatchError as exc:
                return JSONResponse({"detail": str(exc)}, status_code=400)
            # `.env` is read into `os.environ` at boot (daemon/cli.py), and
            # `_stdio_env` passes these through from `os.environ` - so without this
            # the value the owner just typed would not reach the child until a
            # restart, and the connect below would warn that it is still missing.
            os.environ[var] = value
            ENV_FILE_KEYS.add(var)

    config = server_config_from_catalog(entry)
    # Persist-then-connect, serialised against a concurrent disconnect (finding #6):
    # two tabs, or a double-click, would otherwise interleave the `mcp.json`
    # read-modify-write with `remove_server` and lose one update.
    async with request.app.state.mcp_persist_lock:
        # Persist before connecting (see docstring). The entry survives a failed connect.
        save_server(settings.data_dir, config)
        try:
            landed = await bridge.connect_server(config, secret=secret)
        except Exception as exc:  # noqa: BLE001 - the server, not us; reported to the client
            return JSONResponse(
                {
                    "detail": f"{name} was saved but did not connect: {exc}",
                    "connected": False,
                },
                status_code=502,
            )
    payload: dict[str, Any] = {"name": name, "connected": True, "tools": landed}
    # The process started and offered its tools, but a server that runs its own auth
    # from passed-through env (google) will fail on first real use if those are unset -
    # a green badge would be lying. Say what is missing rather than show a bare success.
    missing = missing_passthrough_env(config)
    if missing:
        payload["warning"] = (
            f"{name} started, but these environment variables are not set: "
            f"{', '.join(missing)}. Its tools will fail until they are set and you "
            "complete the one-time authorization."
        )
    return JSONResponse(payload)


@router.delete("/api/mcp/servers/{name}")
async def mcp_disconnect(request: Request, name: str) -> JSONResponse:
    """Remove a server from `mcp.json` and close its session. Idempotent - removing
    one that was never there, or disconnecting one that never connected, is a no-op,
    so a half-happened removal is safe to retry."""
    if not request.app.state.settings.mcp_enabled:
        return _mcp_off()
    # The same lock the connect route takes (finding #6), so persist+disconnect cannot
    # interleave with a concurrent persist+connect and lose an `mcp.json` update.
    async with request.app.state.mcp_persist_lock:
        # An authorization still waiting on the owner holds this server's connect
        # lock; without ending it first, the disconnect below would queue behind a
        # consent screen for up to five minutes, with this lock held.
        await abandon_pending_flows(name)
        removed = remove_server(request.app.state.settings.data_dir, name)
        bridge = request.app.state.mcp
        if bridge is not None:
            await bridge.disconnect_server(name)
        # Removed means the daemon can no longer act there: the user token and the
        # owner's client secret go too. After the disconnect, so a session that was
        # mid-refresh cannot write the token back. Only for a name the catalog knows
        # as OAuth - `name` is a path segment from the request, and a catalog name
        # is the only one trusted to become a filename (CONTRACTS 13).
        entry = lookup(name)
        if entry is not None and entry.auth == "oauth":
            forget_authorization(request.app.state.settings.data_dir, name)
    return JSONResponse({"removed": removed})


@router.post("/api/mcp/oauth/start")
async def mcp_oauth_start(request: Request) -> JSONResponse:
    """Begin an OAuth connect and return the URL the browser must open.

    The redirect comes back to this same loopback server - which is the whole reason
    OAuth is possible here and was not from the CLI (docs/design). The connect
    suspends until `oauth/callback` resolves it; this returns as soon as the
    authorize URL exists."""
    if not request.app.state.settings.mcp_enabled:
        return _mcp_off()
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse({"detail": "body must be valid JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "body must be an object"}, status_code=400)
    name = str(body.get("name", "")).strip()
    entry = lookup(name)
    if entry is None:
        return JSONResponse(
            {"detail": f"no catalog server named {name!r}"}, status_code=400
        )
    if entry.auth != "oauth":
        return JSONResponse(
            {"detail": f"{name} is not an OAuth server; use /admin/api/mcp/connect"},
            status_code=400,
        )

    bridge = request.app.state.mcp
    if bridge is None:
        return JSONResponse(
            {"detail": "the MCP bridge is not running"}, status_code=409
        )
    settings = request.app.state.settings
    redirect_uri = oauth_redirect_uri(name, settings.host, settings.port)
    # `start_oauth_flow` writes the server to mcp.json before connecting, so it takes
    # the same lock the key connect/disconnect routes do (finding #6) - two starts, or
    # a start racing a disconnect, must not interleave the read-modify-write.
    try:
        async with request.app.state.mcp_persist_lock:
            if entry.oauth_client == "preregistered":
                # Whether a server takes a client at all is the catalog's decision
                # (CONTRACTS 13); the body only supplies the two values. Saved before
                # the flow starts, and refused before anything is persisted when the
                # pair is incomplete - a flow with half a client cannot succeed.
                try:
                    update_client_credentials(
                        settings.data_dir,
                        name,
                        body.get("client_id"),
                        body.get("client_secret"),
                    )
                except OAuthError as exc:
                    return JSONResponse({"detail": str(exc)}, status_code=400)
            result = await start_oauth_flow(
                bridge, settings.data_dir, entry, redirect_uri=redirect_uri
            )
    except OAuthError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=502)
    # authorize_url null + connected true means the provider used a stored token and
    # connected without a browser step; the frontend refreshes instead of redirecting.
    return JSONResponse(
        {"authorize_url": result.authorize_url, "connected": result.connected}
    )


CALLBACK_PAGE = """<!doctype html><meta charset="utf-8">
<title>Daemon — {title}</title>{extra}
<style>body{{font-family:ui-monospace,Menlo,monospace;background:#120F18;color:#ECE7F5;
display:flex;min-height:100vh;align-items:center;justify-content:center;margin:0}}
.box{{max-width:32rem;padding:2rem;text-align:center}}
h1{{color:#A78BFA;font-size:1rem;letter-spacing:.05em}}p{{color:#8E85A3}}
a{{color:#A78BFA}}</style>
<div class="box"><h1>{heading}</h1><p>{message}</p></div>"""

# On success the browser is on this page in the tab the OAuth provider redirected;
# send it straight back to the admin's MCP tab rather than leaving the owner to
# close the tab by hand. A meta refresh (not JS) so it works with scripts disabled.
_RETURN_TO_ADMIN = '\n<meta http-equiv="refresh" content="1.5;url=/admin/#mcp">'


@router.get("/api/mcp/oauth/callback", response_class=HTMLResponse)
async def mcp_oauth_callback(
    request: Request, code: str = "", state: str = ""
) -> HTMLResponse:
    """Where the OAuth provider sends the browser back. Resolve the pending flow so
    its suspended connect finishes and the tokens land 0600, then show a small page
    telling the owner to return to the admin tab. This is a browser redirect target,
    so it answers in HTML rather than JSON, and always 200 - the browser is a person,
    not the admin's fetch()."""
    if not request.app.state.settings.mcp_enabled:
        return HTMLResponse(
            CALLBACK_PAGE.format(
                extra="",
                title="MCP off",
                heading="MCP is off",
                message="Enable DAEMON_MCP_ENABLED and try again.",
            )
        )
    if not code or not state:
        return HTMLResponse(
            CALLBACK_PAGE.format(
                extra="",
                title="authorization failed",
                heading="Authorization failed",
                message="The provider returned no code. Nothing was connected.",
            )
        )
    try:
        name = await complete_oauth_flow(code, state)
    except OAuthError as exc:
        return HTMLResponse(
            CALLBACK_PAGE.format(
                extra="",
                title="authorization failed",
                heading="Authorization failed",
                # Text, not markup: the reason can quote what a remote server said,
                # and this page is served from the admin's own origin.
                message=html.escape(str(exc)),
            )
        )
    return HTMLResponse(
        CALLBACK_PAGE.format(
            extra=_RETURN_TO_ADMIN,
            title="connected",
            heading=f"{html.escape(name)} connected",
            message='Returning to the admin… <a href="/admin/#mcp">go now</a>.',
        )
    )

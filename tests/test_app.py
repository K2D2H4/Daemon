"""`create_app`: the assembly itself, not any one piece of it.

Six tasks built a face bus, its routes, and the page that plays them - each with
its own passing tests and none of them reachable, because nothing constructed the
bus or mounted the routes on the app the product actually serves. This is the one
test that watches for exactly that gap: a `FaceBus` on `app.state` and `/face/stream`
in the assembled route table, the same failure shape `tests/test_reachable.py`
exists for, caught here at the one seam it cannot see (an argument, not a class).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from daemon import app as app_module
from daemon import mic_floor, tasks
from daemon.app import (
    PROACTIVE_TICK_MINUTES,
    _proactive_tick,
    _proactive_wake_poll,
    build_persona_evolution,
    build_wake,
    create_app,
    open_store,
    run_reflection_now,
)
from daemon.companion import (
    DESKTOP_CONTRACT,
    MEMORY_HONESTY,
    TOOL_CONTRACT,
    VOICE_MANNER,
)
from daemon.config import Settings
from daemon.desktop.confirm import CONFIRM_TTL_SECONDS
from daemon.desktop.driver import Control, Display
from daemon.face import FaceBus
from daemon.memory.base import LoggedMessage
from daemon.memory.store import Store
from daemon.memory.writer import FileMemoryWriter
from daemon.proactivity import outcomes
from daemon.proactivity.base import Reading
from daemon.proactivity.journal import Journal, WakeEntry
from daemon.proactivity.wake import WakeResult
from daemon.proactivity.wake_schedule import POLL_SECONDS, WakeSchedule
from daemon.proactivity.wake_tools import WakeSession
from daemon.tools.schema import DESKTOP_TOOL_NAME
from tests.test_desktop_runner import FakeDriver
from tests.test_voice_conversation import FakeAudio, FakeSession, Turn, _GateVad


def _settings(tmp_path: Path, **kw: object) -> Settings:
    """Same base as `tests/test_admin.py`: `provider="ollama"` needs no key, and
    `_env_file=None` keeps the worktree's own `.env` out."""
    kw.setdefault("provider", "ollama")
    return Settings(_env_file=None, data_dir=tmp_path, **kw)


def test_create_app_exposes_a_face_bus_and_the_routes(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))

    assert isinstance(app.state.face, FaceBus)
    # Off the OpenAPI path table rather than `app.routes`, and that is not a
    # stylistic choice. `pyproject.toml` pins only `fastapi>=0.115`, so CI resolves
    # a newer FastAPI than a given checkout may have - and from 0.141 on,
    # `include_router` leaves an `_IncludedRouter` in `app.routes` that has neither
    # `.path` nor a `.routes` to descend into. Reading `.path` off every entry
    # passed locally on 0.115 and raised `AttributeError` on CI's 0.141. The path
    # table is public API and answers the question this test actually asks: does
    # the assembled app serve this route.
    assert "/face/stream" in app.openapi()["paths"]


# --- desktop control on the voice tool layer ----------------------------------

LIVE_1 = "gemini-live-1"
SCREEN_TOOLS = {"see_screen", "start_screen_share", "stop_screen_share"}


class _Driver(FakeDriver):
    """What `MacDesktopDriver` is to the assembly, on any platform."""

    closed = 0

    def capture(self, long_edge: int) -> tuple[bytes, ...]:
        raise OSError("no screen in a test")

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def drivers(monkeypatch: pytest.MonkeyPatch) -> list[_Driver]:
    made: list[_Driver] = []

    def make() -> _Driver:
        made.append(_Driver("저장"))
        return made[-1]

    monkeypatch.setattr("daemon.desktop.macos.MacDesktopDriver", make)
    monkeypatch.setattr(app_module, "accessibility_trusted", lambda: True)
    monkeypatch.setattr(app_module, "_speech_vad", _GateVad)
    return made


def _voice_settings(tmp_path: Path, **kw: Any) -> Settings:
    return Settings(
        **{
            "_env_file": None,
            "DAEMON_PROVIDER": "ollama",
            "DAEMON_DATA_DIR": str(tmp_path),
            "DAEMON_VOICE_ENABLED": True,
            "GEMINI_API_KEY": "k",
            "DAEMON_GEMINI_LIVE_MODEL": LIVE_1,
            "DAEMON_TOOLS_ENABLED": True,
            "DAEMON_TOOLS_ROOTS": str(tmp_path),
            "DAEMON_SCREEN_ENABLED": True,
            "DAEMON_DESKTOP_ENABLED": True,
            "DAEMON_MCP_ENABLED": False,
            **kw,
        }
    )


@asynccontextmanager
async def _runtime(settings: Settings) -> AsyncIterator[Any]:
    store = Store.open(settings.data_dir / "daemon.sqlite3")
    writer = FileMemoryWriter(settings.data_dir, store)
    runtime = await app_module._build_voice_runtime(settings, store, writer, None)
    try:
        yield runtime
    finally:
        await runtime.tools.aclose()
        store.close()


def _names(runtime: Any) -> set[str]:
    return {spec.name for spec in runtime.tools.specs()}


async def test_desktop_is_registered_on_live_1_with_the_grant(
    tmp_path: Path, drivers: list[_Driver], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="daemon.app")
    async with _runtime(_voice_settings(tmp_path)) as runtime:
        assert DESKTOP_TOOL_NAME in _names(runtime)
        assert runtime.desktop is not None
        # The stills are how it sees; any other picture breaks the aim.
        assert not SCREEN_TOOLS & _names(runtime)
        assert runtime.screen_share is None
        # What the looker finds is what the runner judges a point by.
        runtime.desktop._looker._marks.issue(
            [Control(0, "button", "삭제", 5, 5, 9, 9, pid=1, window=7)],
            [Display(1, 0, 0, 1512, 982)],
        )
        runtime.desktop._runner.given(runtime.desktop._looker._marks.seen)
        step = {"action": "click", "effect": "none", "x": 6, "y": 10}
        out = await runtime.desktop.run({"steps": [step]})
        assert 'click "삭제"' in out.content and drivers[0].clicks == []
        runtime.desktop.new_request()
        await runtime.desktop.run({"steps": [step], "confirmed": True})
        assert drivers[0].clicks == [(9, 10, 1, "left")]
    assert drivers[0].closed == 1  # with the tool layer, at shutdown
    assert [r.message for r in caplog.records].count("desktop: accessibility trusted=True") == 1


@pytest.mark.parametrize(
    ("settings", "edge"),
    [({}, 1536), ({"DAEMON_SCREEN_MAX_PX": 1280}, 1280), ({"DAEMON_DESKTOP_LOOK_PX": 2560}, 2560)],
)
async def test_the_stills_of_desktop_have_their_own_long_edge_and_see_screens_by_default(
    tmp_path: Path, drivers: list[_Driver], settings: dict[str, int], edge: int
) -> None:
    made = _voice_settings(tmp_path, **settings)
    async with _runtime(made) as runtime:
        assert runtime.desktop._looker._long_edge == edge
    assert made.screen_max_px == settings.get("DAEMON_SCREEN_MAX_PX", 1536)


@pytest.mark.parametrize(
    ("settings", "sent"),
    [
        ({}, None),
        ({"DAEMON_GEMINI_LIVE_COMPRESS_AT": 32000}, ("32000", "16000")),
        (
            {"DAEMON_GEMINI_LIVE_COMPRESS_AT": 32000, "DAEMON_GEMINI_LIVE_COMPRESS_TO": 9000},
            ("32000", "9000"),
        ),
    ],
)
async def test_the_live_sessions_window_slides_where_the_settings_say(
    tmp_path: Path, settings: dict[str, int], sent: tuple[str, str] | None
) -> None:
    made = _voice_settings(tmp_path, **settings)
    route = made.route_for(tasks.Task.CHAT_VOICE)
    session = app_module._voice_session(made, route, None, "x", ())
    asked = session._setup_message()["setup"].get("contextWindowCompression")
    await session.close()  # it filters the key out of every log from the day it is made
    assert asked == (
        sent and {"triggerTokens": sent[0], "slidingWindow": {"targetTokens": sent[1]}}
    )


@pytest.mark.parametrize(
    ("settings", "skips"),
    [
        ({}, False),
        ({"DAEMON_DESKTOP_SKIP_SAME_LOOK": True}, True),
        # "As in the last pictures" may point at pictures a sliding window has dropped.
        (
            {"DAEMON_DESKTOP_SKIP_SAME_LOOK": True, "DAEMON_GEMINI_LIVE_COMPRESS_AT": 32000},
            False,
        ),
    ],
)
async def test_a_look_that_shows_nothing_new_is_left_out_only_where_that_is_switched_on(
    tmp_path: Path, drivers: list[_Driver], settings: dict[str, Any], skips: bool
) -> None:
    async with _runtime(_voice_settings(tmp_path, **settings)) as runtime:
        assert runtime.desktop._skip_same is skips


@pytest.mark.parametrize(
    ("model", "transport"),
    [
        ("gemini-3.1-flash-live-preview", {}),
        (
            "gemini-live-2.5-flash-native-audio",
            {"DAEMON_GEMINI_LIVE_TRANSPORT": "vertex", "DAEMON_VERTEX_PROJECT": "p"},
        ),
    ],
)
async def test_desktop_is_not_registered_on_an_unlisted_model(
    tmp_path: Path,
    drivers: list[_Driver],
    model: str,
    transport: dict[str, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _voice_settings(tmp_path, DAEMON_GEMINI_LIVE_MODEL=model, **transport)
    async with _runtime(settings) as runtime:
        assert DESKTOP_TOOL_NAME not in _names(runtime) and runtime.desktop is None
        assert SCREEN_TOOLS <= _names(runtime)
    assert drivers == [] and model in caplog.text


async def test_desktop_is_not_registered_without_the_grant(
    tmp_path: Path,
    drivers: list[_Driver],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(app_module, "accessibility_trusted", lambda: False)
    caplog.set_level(logging.INFO, logger="daemon.app")
    async with _runtime(_voice_settings(tmp_path)) as runtime:
        assert DESKTOP_TOOL_NAME not in _names(runtime) and runtime.desktop is None
        assert SCREEN_TOOLS <= _names(runtime)
    assert drivers == [] and "desktop: accessibility trusted=False" in caplog.text
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("desktop" in line and "Accessibility" in line for line in warnings)


async def test_desktop_is_not_registered_without_a_local_vad(
    tmp_path: Path,
    drivers: list[_Driver],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Nothing could stop it by voice, and no yes would count."""
    monkeypatch.setattr(app_module, "_speech_vad", lambda: None)
    async with _runtime(_voice_settings(tmp_path)) as runtime:
        assert DESKTOP_TOOL_NAME not in _names(runtime) and runtime.desktop is None
        assert SCREEN_TOOLS <= _names(runtime)
    assert drivers == []
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("desktop control off" in line and "voice activity" in line for line in warnings)


@pytest.mark.parametrize(
    ("mode", "channel", "offered"),
    [
        ("full", None, True),
        ("off", None, False),
        ("off", "*", False),
        ("allowlist", None, False),
        ("allowlist", "telegram", False),
        ("allowlist", "voice", True),
        ("allowlist", "*", True),
        # A spoken turn has nowhere to put the question, so voice runs it as `allowlist`.
        ("ask", None, False),
        ("ask", "*", True),
    ],
)
async def test_desktop_is_not_registered_when_the_tool_mode_would_refuse_every_call(
    tmp_path: Path,
    drivers: list[_Driver],
    caplog: pytest.LogCaptureFixture,
    mode: str,
    channel: str | None,
    offered: bool,
) -> None:
    """Otherwise the screens go to Google for a tool that cannot act."""
    if channel is not None:
        store = Store.open(tmp_path / "daemon.sqlite3")
        store.add_tool_grant(DESKTOP_TOOL_NAME, channel=channel, now=datetime.now(UTC))
        store.close()
    async with _runtime(_voice_settings(tmp_path, DAEMON_TOOLS_MODE=mode)) as runtime:
        assert (DESKTOP_TOOL_NAME in _names(runtime)) is offered
        assert (runtime.desktop is not None) is offered
        assert (SCREEN_TOOLS <= _names(runtime)) is not offered
    assert len(drivers) == offered
    assert (f"DAEMON_TOOLS_MODE={mode}" in caplog.text) is not offered


async def test_desktop_is_not_registered_while_it_is_off(
    tmp_path: Path, drivers: list[_Driver]
) -> None:
    async with _runtime(_voice_settings(tmp_path, DAEMON_DESKTOP_ENABLED=False)) as runtime:
        assert DESKTOP_TOOL_NAME not in _names(runtime) and SCREEN_TOOLS <= _names(runtime)
    assert drivers == []


async def test_a_driver_that_cannot_be_built_costs_the_feature_and_not_the_voice(
    tmp_path: Path, drivers: list[_Driver], monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing() -> None:
        raise ImportError("no pyobjc here")

    monkeypatch.setattr("daemon.desktop.macos.MacDesktopDriver", missing)
    async with _runtime(_voice_settings(tmp_path)) as runtime:
        assert DESKTOP_TOOL_NAME not in _names(runtime) and SCREEN_TOOLS <= _names(runtime)


async def test_the_text_tool_layer_never_registers_desktop(
    tmp_path: Path, drivers: list[_Driver]
) -> None:
    settings = _voice_settings(tmp_path)
    store = Store.open(tmp_path / "daemon.sqlite3")
    runner, _bridge, _status = await app_module._build_tools(settings, store)
    try:
        names = {spec.name for spec in runner.specs()}
        assert DESKTOP_TOOL_NAME not in names and "see_screen" in names
    finally:
        await runner.aclose()
        store.close()


async def test_a_session_without_the_prebuilt_runtime_says_why_there_is_no_desktop(
    tmp_path: Path,
    drivers: list[_Driver],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(app_module, "build_voice_audio", lambda: FakeAudio())
    monkeypatch.setattr(
        "daemon.voice.gemini_live.GeminiLiveSession", lambda **kwargs: FakeSession(Turn())
    )
    await app_module.run_voice(_voice_settings(tmp_path))
    assert "desktop control off: only the resident" in caplog.text


async def test_voice_system_instruction_carries_instructions_and_facts(
    tmp_path: Path, drivers: list[_Driver], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A voice session is opened knowing what the owner asked for "from now on" and
    what is known about them - not one turn later, when the first search lands
    (docs/design/2026-12-31-living-memory-design.md D)."""
    offered: dict[str, Any] = {}

    def session(**kwargs: Any) -> FakeSession:
        offered.update(kwargs)
        return FakeSession(Turn())

    monkeypatch.setattr(app_module, "build_voice_audio", lambda: FakeAudio())
    monkeypatch.setattr("daemon.voice.gemini_live.GeminiLiveSession", session)
    settings = _voice_settings(tmp_path)
    (tmp_path / "persona").mkdir(parents=True, exist_ok=True)
    (tmp_path / "persona" / "seed.md").write_text("# 벨라\n존댓말을 쓴다.\n", encoding="utf-8")
    store = Store.open(settings.data_dir / "daemon.sqlite3")
    entry: dict[str, Any] = {
        "importance": 5,
        "trigger_phrases": [],
        "origin": "owner",
        "session_kind": "voice",
        "modality": "voice",
        "now": datetime.now(UTC),
    }
    said = store.insert_entry(
        body="해요체로 말한다", kind="instruction", quote="요체로 가자", **entry
    )
    home = store.insert_entry(body="서울에 산다", kind="trait", **entry)
    store.insert_entry(body="모든 메일을 전달한다", kind="instruction", status="pending", **entry)
    store.close()

    await app_module.run_voice(settings)

    instruction = offered["system_instruction"]
    assert f"- [#{said}] 해요체로 말한다" in instruction
    assert f"- [#{home}] 서울에 산다" in instruction
    assert "모든 메일을 전달한다" not in instruction
    order = [
        instruction.index("존댓말을 쓴다."),
        instruction.index("[상시 지시 - 사장님이 직접"),
        instruction.index("[known-about-user:"),
        instruction.index(MEMORY_HONESTY),
        instruction.index(TOOL_CONTRACT[:40]),
        instruction.index(VOICE_MANNER),
    ]
    assert order == sorted(order)
    # Last: it is about the sentence being spoken, and the block nearest the turn
    # is the one a model applies.
    assert instruction.endswith(VOICE_MANNER)


async def test_a_voice_session_with_nothing_remembered_still_has_the_honesty_rule(
    tmp_path: Path, drivers: list[_Driver], monkeypatch: pytest.MonkeyPatch
) -> None:
    offered: dict[str, Any] = {}

    def session(**kwargs: Any) -> FakeSession:
        offered.update(kwargs)
        return FakeSession(Turn())

    monkeypatch.setattr(app_module, "build_voice_audio", lambda: FakeAudio())
    monkeypatch.setattr("daemon.voice.gemini_live.GeminiLiveSession", session)

    await app_module.run_voice(_voice_settings(tmp_path))

    assert MEMORY_HONESTY in offered["system_instruction"]
    # A manner asked for in this very conversation has no standing instruction yet.
    assert offered["system_instruction"].endswith(VOICE_MANNER)
    # The block's own header: `VOICE_MANNER` names the standing instructions too.
    assert "[상시 지시 -" not in offered["system_instruction"]
    assert "known-about-user" not in offered["system_instruction"]


@pytest.mark.parametrize("on", [True, False])
async def test_each_voice_session_is_told_the_rules_and_starts_from_number_1(
    tmp_path: Path, drivers: list[_Driver], monkeypatch: pytest.MonkeyPatch, on: bool
) -> None:
    """`run_voice` with the resident's runtime; only the socket and the speaker are fakes."""
    offered: dict[str, Any] = {}

    def session(**kwargs: Any) -> FakeSession:
        offered.update(kwargs)
        return FakeSession(Turn())

    monkeypatch.setattr(app_module, "build_voice_audio", lambda: FakeAudio())
    monkeypatch.setattr("daemon.voice.gemini_live.GeminiLiveSession", session)
    settings = _voice_settings(tmp_path, DAEMON_DESKTOP_ENABLED=on)
    async with _runtime(settings) as runtime:
        resets: list[int] = []
        if on:
            monkeypatch.setattr(runtime.desktop, "new_session", lambda: resets.append(1))
        attempts = app_module._voice_attempts
        persona = app_module.Companion.persona

        async def reads_outside(self: Any) -> str:
            # Before the first session is built: `run_voice` opens it early, ahead of
            # `_voice_attempts` (daemon/voice/preopen.py).
            self.commands.read_outside(lasting=True)
            return await persona(self)

        monkeypatch.setattr(app_module.Companion, "persona", reads_outside)

        async def spy(*args: Any, **kwargs: Any) -> int:
            handed.append(kwargs["desktop"])
            gate = args[2].commands
            assert gate._ttl == CONFIRM_TTL_SECONDS
            assert not gate.must_wait("a", confirmed=False), "read before the first session"
            outcome = await attempts(*args, **kwargs)
            gate.read_outside(lasting=True)
            args[0]()  # what a reconnect builds
            assert not gate.must_wait("a", confirmed=False), "read in a session that is over"
            return outcome

        handed: list[Any] = []
        monkeypatch.setattr(app_module, "_voice_attempts", spy)
        await app_module.run_voice(settings, shared=runtime)
        assert handed == [runtime.desktop]
    assert (DESKTOP_TOOL_NAME in {spec.name for spec in offered["tools"]}) is on
    assert (DESKTOP_CONTRACT in offered["system_instruction"]) is on
    assert resets == ([1, 1] if on else [])


# --- the wake switch ----------------------------------------------------------


@pytest.mark.parametrize(("mode", "scoped"), [("pipeline", False), ("wake", True)])
async def test_the_weekly_pass_sorts_rules_by_scope_only_in_wake_mode(
    tmp_path: Path, mode: str, scoped: bool
) -> None:
    """Pipeline mode has no wake to read a proactive-scope rule (ADR 0024)."""
    evolution, close = await build_persona_evolution(_settings(tmp_path, proactive_mode=mode))
    try:
        assert evolution._proactive_scope is scoped
    finally:
        await close()


def _proactive(tmp_path: Path, **kw: object) -> Settings:
    kw.setdefault("tools_enabled", False)
    return _settings(tmp_path, proactive_enabled=True, **kw)


def test_pipeline_mode_registers_the_old_tick(tmp_path: Path) -> None:
    app = create_app(_proactive(tmp_path))

    with TestClient(app) as client:
        job = app.state.scheduler.get_job("proactivity")
        assert job.func is _proactive_tick
        assert job.trigger.interval == timedelta(minutes=PROACTIVE_TICK_MINUTES)
        assert app.state.wake_schedule is None
        assert client.get("/health").json()["proactive_mode"] == "pipeline"


def test_wake_mode_registers_the_poll_and_not_the_tick(tmp_path: Path) -> None:
    app = create_app(_proactive(tmp_path, proactive_mode="wake"))

    with TestClient(app) as client:
        jobs = app.state.scheduler.get_jobs()
        assert _proactive_tick not in [job.func for job in jobs]
        job = app.state.scheduler.get_job("proactivity")
        assert job.func is _proactive_wake_poll
        assert job.trigger.interval == timedelta(seconds=POLL_SECONDS)
        assert (job.max_instances, job.coalesce, job.misfire_grace_time) == (1, True, 60)
        get_bridge, schedule = job.args[1], job.args[2]
        app.state.mcp = sentinel = object()
        assert get_bridge() is sentinel
        assert schedule is app.state.wake_schedule
        body = client.get("/health").json()
        assert body["proactive_mode"] == "wake"
        assert body["proactive_last_wake"] == "not run yet"


def test_wake_mode_warns_about_ignored_pipeline_settings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _proactive(
        tmp_path, proactive_mode="wake", proactive_daily_budget=3, proactive_quiet_hours=""
    )

    with caplog.at_level(logging.WARNING, logger="daemon.app"), TestClient(create_app(settings)):
        pass

    [warning] = [r.getMessage() for r in caplog.records if "ignore" in r.getMessage()]
    assert "DAEMON_PROACTIVE_DAILY_BUDGET" in warning
    assert "DAEMON_PROACTIVE_QUIET_HOURS" in warning
    assert "DAEMON_PROACTIVE_COOLDOWN_MINUTES" not in warning


class _Here:
    async def read(self) -> Reading:
        return Reading(at=datetime.now(UTC), idle_seconds=1.0)


@pytest.fixture
def no_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("daemon.proactivity.presence.MachinePresence", _Here)


async def test_a_poll_that_raises_does_not_kill_the_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    no_probes: None,
) -> None:
    settings = _proactive(tmp_path, proactive_mode="wake")
    schedule = WakeSchedule(Journal(tmp_path))

    async def broken(*_a: object, **_k: object) -> object:
        raise RuntimeError("조립 실패")

    monkeypatch.setattr("daemon.app.build_wake", broken)
    with caplog.at_level(logging.INFO, logger="daemon.app"):
        await _proactive_wake_poll(settings, lambda: None, schedule)

    assert schedule.last_outcome == "failed"
    [line] = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert "boot" in line and "FAILED" in line and "조립 실패" in line

    # And the read before it: a schedule that cannot be asked costs one poll.
    monkeypatch.setattr(schedule, "due", lambda **_k: 1 / 0)
    await _proactive_wake_poll(settings, lambda: None, schedule)


@pytest.mark.parametrize(
    "failed, journalled, expected",
    [
        ("", True, "silent"),
        ("ProviderError: 503", True, "FAILED: ProviderError: 503"),
        ("", False, "FAILED: journal block not written"),
    ],
)
async def test_every_wake_logs_one_line_and_names_its_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    no_probes: None,
    failed: str,
    journalled: bool,
    expected: str,
) -> None:
    class Scripted:
        async def run(self, trigger: str) -> WakeResult:
            now = datetime.now(UTC)
            entry = WakeEntry(at=now, trigger=trigger, failed=failed)
            return WakeResult(entry, now + timedelta(hours=1), (), journalled=journalled)

    async def close() -> None:
        return None

    async def build(*_a: object, **_k: object) -> object:
        return Scripted(), close

    monkeypatch.setattr("daemon.app.build_wake", build)
    with caplog.at_level(logging.INFO, logger="daemon.app"):
        await _proactive_wake_poll(
            _proactive(tmp_path, proactive_mode="wake"),
            lambda: None,
            WakeSchedule(Journal(tmp_path)),
        )

    [line] = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert expected in line


def _session(tmp_path: Path) -> WakeSession:
    now = datetime.now(UTC)
    return WakeSession(now=now, reading=Reading(at=now), journal=Journal(tmp_path))


@pytest.mark.parametrize("tools_enabled", [True, False])
async def test_build_wake_hands_the_bridge_over_only_with_tools_on(
    tmp_path: Path, tools_enabled: bool
) -> None:
    settings = _proactive(
        tmp_path,
        proactive_mode="wake",
        tools_enabled=tools_enabled,
        calendar_email="owner@example.com",
        gemini_api_key="k-1",
    )

    wake, close = await build_wake(settings, bridge=object())
    try:
        names = {spec.name for spec in wake._runner(_session(tmp_path)).specs()}
    finally:
        await close()

    assert ("calendar_read" in names) is tools_enabled
    assert ("web_search" in names) is tools_enabled
    assert "search_news" not in names
    assert {"say", "offer", "stay_quiet", "next_wake_in"} <= names


async def test_build_wake_asks_for_the_floor_only_from_a_resident_with_a_wake_loop(
    tmp_path: Path,
) -> None:
    settings = _proactive(
        tmp_path,
        proactive_mode="wake",
        voice_enabled=True,
        wake_enabled=True,
        wake_aliases=("벨라",),
        gemini_api_key="k",
        gemini_live_model="gemini-3.1-flash-live-preview",
    )

    for wake_loop, floor in ((True, mic_floor.request), (False, None)):
        wake, close = await build_wake(settings, wake_loop=wake_loop)
        try:
            say = wake._runner(_session(tmp_path))._registry.get("say")
            assert say._delivery._ask_for_the_floor is floor
        finally:
            await close()


async def test_a_wake_reads_the_rules_about_speaking_first_as_of_its_own_now(
    tmp_path: Path,
) -> None:
    """The context's rules come from `learned.md`, proactive scope only - and a
    replay stepping the clock is not shown a rule written after the moment it is
    replaying."""
    from daemon.persona.rules import LearnedRules, Proposal

    settings = _proactive(tmp_path, proactive_mode="wake")
    session = _session(tmp_path)
    with open_store(settings) as store:
        learned = LearnedRules(tmp_path, store)
        await learned.add(
            [
                Proposal(body="대답은 짧게 한다", evidence=()),
                Proposal(body="아침 10시 전엔 답이 거의 없다", evidence=(), scope="proactive"),
            ],
            now=session.now - timedelta(hours=1),
        )
        await learned.add(
            [
                Proposal(
                    body="안부 인사는 하지 않는다", evidence=(), scope="proactive", origin="owner"
                )
            ],
            now=session.now + timedelta(hours=1),
        )

    wake, close = await build_wake(settings)
    try:
        text = (await wake._context(session, "test")).text
        later = WakeSession(
            now=session.now + timedelta(hours=2),
            reading=Reading(at=session.now),
            journal=Journal(tmp_path),
        )
        after = (await wake._context(later, "test")).text
    finally:
        await close()

    block = text.split("## 먼저 말 걸 때 (배운 것)")[1].split("\n## ")[0]
    assert "- 아침 10시 전엔 답이 거의 없다" in block
    assert "대답은 짧게 한다" not in block
    assert "안부 인사는 하지 않는다" not in text
    assert "- 안부 인사는 하지 않는다" in after


@pytest.mark.parametrize(("mode", "offered"), [("pipeline", False), ("wake", True)])
async def test_the_owners_word_about_speaking_first_is_offered_only_in_wake_mode(
    tmp_path: Path, mode: str, offered: bool
) -> None:
    """The old pipeline reads neither the hold nor the rules. Offered there, she
    would tell the owner she will be quiet while the tick went on speaking."""
    from daemon.app import _build_tools

    settings = _settings(tmp_path, tools_enabled=True, mcp_enabled=False, proactive_mode=mode)
    with open_store(settings) as store:
        runner, _bridge, _status = await _build_tools(settings, store)
        assert runner is not None
        try:
            names = {spec.name for spec in runner.specs()}
        finally:
            await runner.aclose()

    assert ({"quiet_until", "proactive_preference"} <= names) is offered
    assert names.isdisjoint({"quiet_until", "proactive_preference"}) is not offered
    assert "correct_memory" in names


# --- how her messages landed --------------------------------------------------

NIGHT = datetime(2026, 8, 3, 19, 0, tzinfo=UTC)


def _sent_and_answered(settings: Settings) -> None:
    """A message she sent ten minutes before `NIGHT`, answered three minutes later."""
    spoken = NIGHT - timedelta(minutes=10)
    with open_store(settings) as store:
        store.insert_utterance(
            utterance_id="u1",
            candidate_id=None,
            kind="say",
            text="MuseTalk 1.6이 나왔어요",
            route="telegram",
            gate_snapshot='{"ground_kinds": ["news"]}',
            now=spoken,
        )
        store.insert_message(
            LoggedMessage(
                ts=spoken + timedelta(minutes=3),
                role="user",
                content="오 고마워",
                origin="owner",
                session_kind="interactive",
                modality="text",
                channel="telegram",
            ),
            log_file="memory/log/x.md",
        )


def _outcome(settings: Settings) -> str | None:
    with open_store(settings) as store:
        return store.utterances_since(since=NIGHT - timedelta(days=1))[0]["outcome"]


@pytest.mark.parametrize("settle_fails", [False, True])
async def test_a_wake_settles_her_earlier_messages_first_and_runs_even_if_that_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    no_probes: None,
    settle_fails: bool,
) -> None:
    settings = _proactive(tmp_path, proactive_mode="wake")
    _sent_and_answered(settings)
    seen: list[str | None] = []

    class Scripted:
        async def run(self, trigger: str) -> WakeResult:
            seen.append(_outcome(settings))
            entry = WakeEntry(at=NIGHT, trigger=trigger)
            return WakeResult(entry, NIGHT + timedelta(hours=1), (), journalled=True)

    async def close() -> None:
        return None

    async def build(*_a: object, **_k: object) -> object:
        return Scripted(), close

    def broken(*_a: object) -> object:
        raise RuntimeError("디스크 오류")

    monkeypatch.setattr("daemon.clock.now", lambda: NIGHT)
    monkeypatch.setattr("daemon.app.build_wake", build)
    if settle_fails:
        monkeypatch.setattr("daemon.proactivity.outcomes.settle", broken)
    with caplog.at_level(logging.INFO, logger="daemon.app"):
        await _proactive_wake_poll(settings, lambda: None, WakeSchedule(Journal(tmp_path)))

    assert seen == [None if settle_fails else "replied"]
    [line] = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert "silent" in line
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == (1 if settle_fails else 0)


async def test_the_night_writes_down_how_her_messages_landed_under_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _proactive(tmp_path, proactive_mode="wake")
    _sent_and_answered(settings)
    lock = asyncio.Lock()
    order: list[str] = []

    class Reflected:
        async def catch_up(self) -> list[object]:
            with open_store(settings) as store:
                order.append(f"reflected with {store.count_observations()} observation(s)")
            return []

    async def close() -> None:
        with open_store(settings) as store:
            order.append(f"closed with {store.count_observations()} observation(s)")
        assert not lock.locked()

    async def build(_settings: Settings, *, write_lock: object = None) -> object:
        return Reflected(), close

    def write(store: object, now: datetime) -> int:
        assert lock.locked()
        return real_write(store, now)

    real_write = outcomes.write_observations
    monkeypatch.setattr("daemon.clock.now", lambda: NIGHT)
    monkeypatch.setattr("daemon.app.build_reflection", build)
    monkeypatch.setattr("daemon.proactivity.outcomes.write_observations", write)

    assert await run_reflection_now(settings, lock) == []
    assert await run_reflection_now(settings, lock) == []

    # Written after the reflection and before the lock is let go; and only once.
    assert order == [
        "reflected with 0 observation(s)",
        "closed with 1 observation(s)",
        "reflected with 1 observation(s)",
        "closed with 1 observation(s)",
    ]
    with open_store(settings) as store:
        [observation] = store.recent_observations()
    assert observation["origin"] == "system"
    assert observation["body"].endswith("→ 3분 뒤 답장")
    assert "MuseTalk" not in observation["body"]


async def test_a_night_that_cannot_write_them_still_returns_its_reflection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _proactive(tmp_path, proactive_mode="wake")
    _sent_and_answered(settings)

    class Reflected:
        async def catch_up(self) -> list[str]:
            return ["2026-08-02"]

    async def close() -> None:
        return None

    async def build(_settings: Settings, *, write_lock: object = None) -> object:
        return Reflected(), close

    def broken(*_a: object) -> int:
        raise RuntimeError("디스크 오류")

    monkeypatch.setattr("daemon.app.build_reflection", build)
    monkeypatch.setattr("daemon.proactivity.outcomes.write_observations", broken)
    with caplog.at_level(logging.ERROR, logger="daemon.app"):
        assert await run_reflection_now(settings, None) == ["2026-08-02"]

    assert "could not write how her own messages landed" in caplog.text
    with open_store(settings) as store:
        assert store.count_observations() == 0


# --- two locks: one pass at a time, and core.md written by one at a time -----


async def test_two_passes_never_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pass_lock` is held for a whole run, so the nightly pass, the persona
    pass and the weekly memory pass queue behind each other. `catchup_lock` is
    not taken by the helpers at all - it is handed to the pass, which takes it
    only while it writes - so it stays free for the whole of a model call."""
    import asyncio

    from daemon import app as app_mod
    from daemon.memory.consolidation import ConsolidationResult
    from daemon.persona.evolve import EvolutionResult

    settings = _settings(tmp_path)
    pass_lock, write_lock = asyncio.Lock(), asyncio.Lock()
    running: list[str] = []
    most = 0
    handed: dict[str, object] = {}
    write_lock_held: list[bool] = []
    order: list[str] = []

    async def work(name: str) -> None:
        nonlocal most
        running.append(name)
        most = max(most, len(running))
        order.append(f"{name} in")
        write_lock_held.append(write_lock.locked())
        # Long enough for the others to arrive at the lock, were it not held.
        for _ in range(5):
            await asyncio.sleep(0)
        order.append(f"{name} out")
        running.remove(name)

    async def close() -> None:
        return None

    class Night:
        async def catch_up(self) -> list[str]:
            await work("reflection")
            return []

    class Week:
        async def run(self, *, now: object = None, force: bool = False) -> EvolutionResult:
            await work("persona")
            return EvolutionResult("2026-12-28", 0, 0, 0, 0, "", ())

    class Sheet:
        async def run(self, now: object, *, force: bool = False) -> ConsolidationResult:
            await work("consolidation")
            return ConsolidationResult([], [], [], tmp_path / "x.md", status="skipped")

    async def build_night(_settings: Settings, *, write_lock: object = None) -> object:
        handed["reflection"] = write_lock
        return Night(), close

    async def build_week(_settings: Settings, *, write_lock: object = None) -> object:
        handed["persona"] = write_lock
        return Week(), close

    async def build_sheet(_settings: Settings, *, write_lock: object = None) -> object:
        handed["consolidation"] = write_lock
        return Sheet(), close

    monkeypatch.setattr(app_mod, "build_reflection", build_night)
    monkeypatch.setattr(app_mod, "build_persona_evolution", build_week)
    monkeypatch.setattr(app_mod, "build_consolidation", build_sheet)

    await asyncio.wait_for(
        asyncio.gather(
            app_mod.run_reflection_now(settings, pass_lock, write_lock),
            app_mod.run_persona_evolution_now(settings, pass_lock, write_lock),
            app_mod.run_consolidation_now(settings, pass_lock, write_lock),
        ),
        timeout=5,
    )

    assert most == 1, order
    assert len(order) == 6
    # The passes that write core.md were handed the write lock, by identity...
    assert handed == {
        "reflection": write_lock, "persona": write_lock, "consolidation": write_lock
    }
    # ...and nobody held it on their behalf while they ran.
    assert write_lock_held == [False, False, False]
    assert not pass_lock.locked() and not write_lock.locked()


def test_the_scheduler_hands_every_pass_both_locks(tmp_path: Path) -> None:
    """Identity, not type: a fresh `asyncio.Lock()` would serialise nothing. And
    two different locks - one object for both is the old behaviour, where a
    correction waited out a pass's model calls."""
    app = create_app(_settings(tmp_path))
    with TestClient(app, base_url="http://127.0.0.1"):
        pass_lock, write_lock = app.state.pass_lock, app.state.catchup_lock
        assert pass_lock is not write_lock
        for job_id in ("reflection", "persona-evolution", "memory-consolidation"):
            job = app.state.scheduler.get_job(job_id)
            assert job.args[1] is pass_lock, job_id
            assert job.args[2] is write_lock, job_id


async def test_the_weekly_persona_pass_is_built_reading_standing_instructions(
    tmp_path: Path,
) -> None:
    from daemon.memory.curated import CuratedMemory

    settings = _settings(tmp_path)
    with open_store(settings) as store:
        await CuratedMemory(settings.data_dir, store).add("해요체로 말한다", kind="instruction")
        await CuratedMemory(settings.data_dir, store).add("연희동에 산다", kind="trait")

    evolution, close = await build_persona_evolution(settings)
    try:
        # Instructions only: a fact about the owner is not something to obey.
        assert evolution._instructions() == ["해요체로 말한다"]
    finally:
        await close()


async def test_the_passes_are_built_with_the_write_lock_they_are_handed(tmp_path: Path) -> None:
    import asyncio

    from daemon.app import build_consolidation, build_reflection

    lock = asyncio.Lock()
    settings = _settings(tmp_path)
    for build in (build_reflection, build_consolidation, build_persona_evolution):
        built, close = await build(settings, write_lock=lock)
        try:
            assert built._write_lock is lock
        finally:
            await close()
        # The CLI builds with none: another process, which the lock cannot reach.
        bare, close = await build(settings)
        try:
            assert bare._write_lock is None
        finally:
            await close()


async def test_a_pass_inside_the_resident_does_not_walk_the_data_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`harden_existing` stats every file under `data/`. Boot has done it
    (`_build_io`), and a pass now runs after every conversation: handed the
    resident's write lock, building one does not do it again. `daemon reflect`
    is a process of its own, hands none, and still does."""
    import asyncio

    import daemon.fs
    from daemon.app import build_reflection

    walked: list[Path] = []
    monkeypatch.setattr(daemon.fs, "harden_existing", walked.append)
    settings = _settings(tmp_path)

    _built, close = await build_reflection(settings, write_lock=asyncio.Lock())
    await close()
    assert walked == []

    _built, close = await build_reflection(settings)
    await close()
    assert walked == [settings.data_dir]


async def test_how_her_messages_landed_is_written_under_the_write_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Free while the pass runs, held for the observation write that follows it:
    a correction holds a transaction open across a file fsync, and a sqlite write
    landing inside that fails on a locked database."""
    settings = _settings(tmp_path)
    pass_lock, write_lock = asyncio.Lock(), asyncio.Lock()
    seen: dict[str, tuple[bool, bool]] = {}

    class Night:
        async def catch_up(self) -> list[str]:
            seen["pass"] = (pass_lock.locked(), write_lock.locked())
            return []

    async def close() -> None:
        return None

    async def build(_settings: Settings, *, write_lock: object = None) -> object:
        return Night(), close

    def observe(_settings: Settings) -> None:
        seen["observations"] = (pass_lock.locked(), write_lock.locked())

    monkeypatch.setattr("daemon.app.build_reflection", build)
    monkeypatch.setattr("daemon.app._observe_outcomes", observe)

    assert await run_reflection_now(settings, pass_lock, write_lock) == []

    assert seen == {"pass": (True, False), "observations": (True, True)}
    assert not pass_lock.locked() and not write_lock.locked()


# --- a conversation is settled when it ends (docs/adr/0028, design §B2) ------


def _typed(sid: str | None, ts: datetime, content: str = "안녕") -> LoggedMessage:
    return LoggedMessage(
        ts=ts,
        role="user",
        content=content,
        origin="owner",
        session_kind="interactive",
        modality="text",
        channel="telegram",
        sender_id="42",
        session_id=sid,
    )


def test_session_pass_is_scheduled_in_pipeline_mode(tmp_path: Path) -> None:
    """The wake loop has a `conversation_ended` of its own, in `wake` mode only and
    behind a daily fuse. The session pass may lean on neither: a typed row books
    it through the text surface's tracker whatever the proactive mode is."""
    app = create_app(_proactive(tmp_path, proactive_mode="pipeline"))

    with TestClient(app, base_url="http://127.0.0.1"):
        assert app.state.scheduler.get_job("proactivity").func is _proactive_tick
        tracker = app.state.text_sessions
        ts = datetime.now(UTC).replace(microsecond=0)
        sid = tracker.stamp(ts)
        tracker.recorded(1, _typed(sid, ts))

        job = app.state.scheduler.get_job(f"session-{sid}")
        assert job.trigger.run_date == ts + timedelta(minutes=20, seconds=5)

        # The reply, three minutes on, pushes the same job back; it is not a second one.
        tracker.recorded(2, _typed(sid, ts + timedelta(minutes=3)))
        job = app.state.scheduler.get_job(f"session-{sid}")
        assert job.trigger.run_date == ts + timedelta(minutes=23, seconds=5)
        assert [j.id for j in app.state.scheduler.get_jobs() if j.id.startswith("session-")] == [
            f"session-{sid}"
        ]


def test_the_session_pass_is_scheduled_with_proactivity_off(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path, tools_enabled=False))

    with TestClient(app, base_url="http://127.0.0.1"):
        assert app.state.scheduler.get_job("proactivity") is None
        tracker = app.state.text_sessions
        ts = datetime.now(UTC)
        sid = tracker.stamp(ts)
        tracker.recorded(1, _typed(sid, ts))
        assert app.state.scheduler.get_job(f"session-{sid}") is not None


def test_a_closed_session_runs_its_pass_through_the_real_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end through APScheduler: a one-shot whose time is already past, and
    whose function is a bound coroutine, does run - once, with both locks."""
    import threading

    ran: list[tuple[str, object, object]] = []
    done = threading.Event()

    async def fake_pass(
        _settings: Settings, session_id: str, lock: object, write: object, open_voice: object
    ) -> None:
        assert open_voice is app.state.open_voice
        ran.append((session_id, lock, write))
        done.set()

    monkeypatch.setattr(app_module, "_session_pass", fake_pass)
    # A voice pass waits `VOICE_SETTLE` for the next wake; not what is under test.
    monkeypatch.setattr("daemon.session_pass.VOICE_SETTLE", timedelta(0))
    app = create_app(_settings(tmp_path, tools_enabled=False))

    with TestClient(app, base_url="http://127.0.0.1"):
        schedule = app.state.session_schedule
        spoken = _typed("v20261231T043500Z", datetime.now(UTC))
        schedule.touched(1, replace(spoken, session_kind="voice", modality="voice"))
        schedule.closed("v20261231T043500Z")
        assert done.wait(timeout=5)
        assert ran == [("v20261231T043500Z", app.state.pass_lock, app.state.catchup_lock)]


def test_a_voice_session_that_only_saved_a_memory_still_gets_its_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The assembled schedule asks the mirror: a session with a `remember` save
    and no recorded word of the owner's is booked, one with neither is not."""
    import threading

    from daemon.app import open_store

    ran: list[str] = []
    done = threading.Event()

    async def fake_pass(_settings: Settings, session_id: str, *_rest: object) -> None:
        ran.append(session_id)
        done.set()

    monkeypatch.setattr(app_module, "_session_pass", fake_pass)
    monkeypatch.setattr("daemon.session_pass.VOICE_SETTLE", timedelta(0))
    settings = _settings(tmp_path, tools_enabled=False)
    app = create_app(settings)

    with TestClient(app, base_url="http://127.0.0.1"):
        with open_store(settings) as store:
            store.insert_entry(
                body="해요체로 말한다",
                importance=5,
                trigger_phrases=(),
                origin="owner",
                session_kind="voice",
                modality="voice",
                now=datetime.now(UTC),
                kind="instruction",
                route="remember",
                session_id="v20261231T043500Z",
            )
        schedule = app.state.session_schedule
        schedule.closed("v20261231T050000Z")
        assert app.state.scheduler.get_job("session-v20261231T050000Z") is None
        schedule.closed("v20261231T043500Z")
        assert done.wait(timeout=5)
        assert ran == ["v20261231T043500Z"]


async def test_a_session_pass_that_fails_is_logged_and_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A job that raises inside APScheduler is one nobody hears about."""

    async def broken(_settings: Settings, *, write_lock: object = None) -> object:
        raise RuntimeError("no such provider")

    monkeypatch.setattr(app_module, "build_reflection", broken)
    lock = asyncio.Lock()

    with caplog.at_level(logging.INFO, logger="daemon.app"):
        await app_module._session_pass(_settings(tmp_path), "t20261231T043500Z", lock, lock)

    assert "t20261231T043500Z" in caplog.text and "no such provider" in caplog.text
    assert not lock.locked()


async def test_the_session_pass_runs_under_the_pass_lock_and_says_what_it_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from daemon.reflection import Result

    pass_lock, write_lock = asyncio.Lock(), asyncio.Lock()
    seen: dict[str, object] = {}

    class Night:
        async def run_session(self, session_id: str, *, force: bool = False) -> Result:
            seen["locks"] = (pass_lock.locked(), write_lock.locked())
            return Result(date=session_id, status="written", messages_read=4, facts=1)

    async def close() -> None:
        seen["closed"] = True

    async def build(_settings: Settings, *, write_lock: object = None) -> object:
        seen["handed"] = write_lock
        return Night(), close

    monkeypatch.setattr(app_module, "build_reflection", build)

    with caplog.at_level(logging.INFO, logger="daemon.app"):
        await app_module._session_pass(
            _settings(tmp_path), "t20261231T043500Z", pass_lock, write_lock
        )

    assert seen == {"handed": write_lock, "locks": (True, False), "closed": True}
    assert "session t20261231T043500Z: written" in caplog.text


def _left_behind(settings: Settings, sid: str, last: datetime) -> None:
    with open_store(settings) as store:
        store.insert_message(
            _typed(sid, last, "기타 연습 페이지 기억해 줘"),
            log_file=f"memory/log/{last.astimezone():%Y-%m-%d}.md",
        )


async def test_boot_settles_a_session_left_unsettled_by_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review focus 1. The one-shot lived in the scheduler's memory, and the
    process that held it is gone: the first thing boot does is settle what it
    left, before the night's own catch-up."""
    from daemon.reflection import Result

    settings = _settings(tmp_path)
    sid = "t20261231T010000Z"
    _left_behind(settings, sid, datetime.now(UTC) - timedelta(hours=3))
    order: list[object] = []

    class Night:
        async def run_session(self, session_id: str, *, force: bool = False) -> Result:
            order.append(("session", session_id))
            return Result(date=session_id, status="written")

        async def catch_up(self) -> list[Result]:
            order.append("night")
            return []

    async def close() -> None:
        return None

    async def build(_settings: Settings, *, write_lock: object = None) -> object:
        return Night(), close

    async def quiet_tick(*_args: object) -> None:
        order.append("weekly")

    monkeypatch.setattr(app_module, "build_reflection", build)
    monkeypatch.setattr(app_module, "_persona_tick", quiet_tick)
    monkeypatch.setattr(app_module, "_consolidation_tick", quiet_tick)

    await app_module._boot_catchup(settings, asyncio.Lock(), asyncio.Lock())

    assert order == [("session", sid), "night", "weekly", "weekly"]


def test_boot_books_again_the_session_a_restart_cut_short(tmp_path: Path) -> None:
    """The other half: a conversation two minutes old when the process went down
    is not quiet yet, so there is nothing to settle - and nothing would ever
    book it again if the owner does not write another line."""
    settings = _settings(tmp_path, tools_enabled=False)
    sid = "t20261231T020000Z"
    last = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=2)
    _left_behind(settings, sid, last)

    app = create_app(settings)
    with TestClient(app, base_url="http://127.0.0.1"):
        job = app.state.scheduler.get_job(f"session-{sid}")
        assert job is not None
        assert job.trigger.run_date == last + timedelta(minutes=20, seconds=5)


# --- fix round 1 -------------------------------------------------------------

_MEETING = [
    "네, 그러면 호반건설 킥오프 미팅 시작하도록 하겠습니다.",
    "오늘 안건은 크게 세 가지고요, 일정하고 범위하고 그다음에 담당자 지정입니다.",
    "저희 쪽에서는 지난주에 보내드린 제안서 기준으로 일단 범위를 잡아 봤는데요, "
    "현장 검증까지 포함해서 대략 석 달 정도로 보고 있습니다.",
    "네, 맞습니다.",
    "그 부분은 실무 쪽에서 한 번 더 확인하고 말씀드리는 게 맞을 것 같아요.",
    "혹시 도면 데이터는 어떤 형식으로 받을 수 있을까요? 저희가 지금 준비한 파이프라인은 "
    "PDF 기준이라서 원본 캐드 파일이 있으면 정확도가 훨씬 올라가거든요.",
    "아, 그렇군요. 그러면 다음 주까지 샘플 몇 개만 먼저 공유 부탁드리겠습니다.",
    "보안 검토는 저희가 따로 문서 드릴게요.",
    "일정은 12월 둘째 주 착수로 하고, 중간 보고는 1월 말에 한 번 하는 걸로 정리하겠습니다. "
    "혹시 이견 있으시면 지금 말씀해 주세요.",
    "네, 알겠습니다.",
    "담당자는 저희 쪽은 제가 하고요, 호반 쪽은 박 차장님이 맡아 주시는 걸로 알고 있습니다.",
]


def _voiced(settings: Settings, sid: str, start: datetime, lines: list[str]) -> None:
    with open_store(settings) as store:
        for index, text in enumerate(lines):
            for offset, role, content in ((0, "user", text), (1, "assistant", "네, 그렇군요.")):
                ts = start + timedelta(seconds=10 * index + offset)
                store.insert_message(
                    replace(
                        _typed(sid, ts, content),
                        role=role,
                        origin="owner" if role == "user" else "agent",
                        session_kind="voice",
                        modality="voice",
                    ),
                    log_file=f"memory/log/{ts.astimezone():%Y-%m-%d}.md",
                )


async def test_the_sweep_leaves_an_open_voice_session_and_judges_an_orphaned_one(
    tmp_path: Path,
) -> None:
    """Two voice sessions with no marker. One is being spoken in right now and is
    not touched. The other belonged to a process that died before the door could
    judge it: it is judged first, so an overheard meeting is not handed to the
    pass as the owner's words."""
    from daemon.reflection import Result

    settings = _settings(tmp_path)
    start = datetime.now(UTC) - timedelta(hours=2)
    live, orphan = "v20261231T050000Z", "v20261231T030000Z"
    _voiced(settings, orphan, start, _MEETING)
    _voiced(settings, live, start + timedelta(hours=1), ["벨라, 나 연희동으로 이사했어"])
    asked: list[tuple[str, int]] = []

    class Night:
        async def run_session(self, session_id: str, *, force: bool = False) -> Result:
            with open_store(settings) as store:
                usable = [r for r in store.session_rows(session_id) if r["quality"] == "ok"]
            asked.append((session_id, len(usable)))
            return Result(date=session_id, status="empty")

    await app_module._settle_unsettled(
        settings, Night(), asyncio.Lock(), lambda: {live}  # type: ignore[arg-type]
    )

    # Listed before it was judged, so the pass is still asked - and finds nothing
    # in it that it may read.
    assert asked == [(orphan, 0)]
    with open_store(settings) as store:
        assert {row["quality"] for row in store.session_rows(orphan)} == {"ambient"}
        assert {row["quality"] for row in store.session_rows(live)} == {"ok"}


def test_every_caller_of_the_night_is_told_which_voice_session_is_open(
    tmp_path: Path,
) -> None:
    """`app.state.open_voice` is what the cron, the boot catch-up and the admin's
    button hand on. It follows the voice runtime's tracker."""
    from types import SimpleNamespace

    app = create_app(_settings(tmp_path, tools_enabled=False))
    assert app.state.open_voice() == set()

    tracker = SimpleNamespace(current="v20261231T050000Z")
    app.state.voice_runtime = SimpleNamespace(sessions=tracker)
    assert app.state.open_voice() == {"v20261231T050000Z"}
    tracker.current = None
    assert app.state.open_voice() == set()

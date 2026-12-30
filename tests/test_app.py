"""`create_app`: the assembly itself, not any one piece of it.

Six tasks built a face bus, its routes, and the page that plays them - each with
its own passing tests and none of them reachable, because nothing constructed the
bus or mounted the routes on the app the product actually serves. This is the one
test that watches for exactly that gap: a `FaceBus` on `app.state` and `/face/stream`
in the assembled route table, the same failure shape `tests/test_reachable.py`
exists for, caught here at the one seam it cannot see (an argument, not a class).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from daemon import app as app_module
from daemon.app import create_app
from daemon.companion import DESKTOP_CONTRACT
from daemon.config import Settings
from daemon.desktop.confirm import CONFIRM_TTL_SECONDS
from daemon.desktop.driver import Control, Display
from daemon.face import FaceBus
from daemon.memory.store import Store
from daemon.memory.writer import FileMemoryWriter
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
        # The numbered stills are how it sees; any other picture breaks the aim.
        assert not SCREEN_TOOLS & _names(runtime)
        assert runtime.screen_share is None
        # The same numbers for the looker that draws them and the runner that presses.
        runtime.desktop._looker._marks.issue(
            [Control(0, "button", "저장", 5, 5, 9, 9, pid=1, window=7)],
            [Display(1, 0, 0, 1512, 982)],
        )
        await runtime.desktop.run({"steps": [{"action": "click", "effect": "none", "mark": 1}]})
        assert drivers[0].pressed == ["저장"]
    assert drivers[0].closed == 1  # with the tool layer, at shutdown
    assert [r.message for r in caplog.records].count("desktop: accessibility trusted=True") == 1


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

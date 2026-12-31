"""The session kept ready between conversations (daemon/voice/standby.py).

What these pin is less the saving than the fallback: a held session that is stale, dead
or no longer what a new one would be must never reach a conversation, and every session
opened must be closed by somebody. No network, key, microphone or speaker.
"""

from __future__ import annotations

import asyncio
import base64
import pathlib
from typing import Any

import pytest

from daemon.voice import standby as standby_module
from daemon.voice.conversation import CALLED_BY_NAME
from daemon.voice.gemini_live import GeminiLiveSession
from daemon.voice.preopen import PreOpenedSession
from daemon.voice.standby import (
    AWAKE_SECONDS,
    KEEPALIVE_SECONDS,
    ROTATE_SECONDS,
    VoiceStandby,
)
from tests.test_voice import Hanging, connector
from tests.test_voice_conversation import FakeAudio, FakeSession, Says, Turn, _voice_settings

LIMIT = 5.0


class Clock:
    """Both clocks. `sleep` is the Mac asleep: only the wall one moves."""

    def __init__(self) -> None:
        self.mono = 1000.0
        self.asleep = 0.0

    def monotonic(self) -> float:
        return self.mono

    def wall(self) -> float:
        return 1_800_000_000.0 + self.mono + self.asleep


class Held(FakeSession):
    def __init__(self, *script: Any) -> None:
        super().__init__(*script)
        self.enters = 0
        self.answers = True
        self.kept = 0
        self.gone = False

    async def keepalive(self) -> None:
        if self.gone:
            raise RuntimeError("connection closed 1008: inactivity")
        self.kept += 1

    async def __aenter__(self) -> Held:
        self.enters += 1
        await super().__aenter__()
        return self

    async def alive(self, within: float) -> bool:
        return self.answers


class Rig:
    def __init__(self) -> None:
        self.clock = Clock()
        self.setup: Any = "setup"
        self.built: list[Held] = []
        self.fail: Exception | None = None
        self.standby = VoiceStandby(
            self.build, wall=self.clock.wall, monotonic=self.clock.monotonic
        )

    async def build(self) -> tuple[Any, Any]:
        if self.fail is not None:
            raise self.fail
        self.built.append(Held())
        return self.setup, self.built[-1]


async def settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def test_a_ready_session_is_handed_over_once_and_open() -> None:
    rig = Rig()
    await rig.standby.tick()
    session = await rig.standby.take("setup")
    assert session is rig.built[0]
    assert session.enters == 1 and not session.closed
    assert await rig.standby.take("setup") is None, "one session went to two conversations"


async def test_nothing_is_sent_on_a_session_that_is_only_waiting() -> None:
    rig = Rig()
    await rig.standby.tick()
    rig.clock.mono += 60
    await rig.standby.tick()
    held = rig.built[0]
    assert (held.sent, held.texts, held.contexts, held.frames) == ([], [], [], [])


async def test_a_waiting_session_is_kept_alive_inside_the_servers_two_minutes() -> None:
    rig = Rig()
    await rig.standby.tick()
    for _ in range(24):
        rig.clock.mono += 5
        await rig.standby.tick()
    assert KEEPALIVE_SECONDS < 120
    assert rig.built[0].kept == 120 // KEEPALIVE_SECONDS
    assert len(rig.built) == 1


async def test_a_session_the_server_ended_is_replaced_in_the_same_look() -> None:
    rig = Rig()
    await rig.standby.tick()
    rig.built[0].gone = True
    rig.clock.mono += KEEPALIVE_SECONDS
    await rig.standby.tick()
    await settle()
    assert [s.closed for s in rig.built] == [True, False]
    assert await rig.standby.take("setup") is rig.built[1]


async def test_nothing_is_opened_while_a_conversation_runs() -> None:
    rig = Rig()
    await rig.standby.tick()
    await rig.standby.take("setup")
    await rig.standby.tick()
    assert len(rig.built) == 1
    rig.standby.release()
    await rig.standby.tick()
    assert len(rig.built) == 2


@pytest.mark.parametrize("reason", ["changed", "dead", "slept", "raises"])
async def test_a_doubtful_session_is_closed_and_not_handed_over(reason: str) -> None:
    rig = Rig()
    await rig.standby.tick()
    held = rig.built[0]
    if reason == "dead":
        held.answers = False
    elif reason == "slept":
        rig.clock.asleep += 3600
    elif reason == "raises":
        held.alive = None  # type: ignore[assignment,method-assign]
    got = await rig.standby.take("another setup" if reason == "changed" else "setup")
    await settle()
    assert got is None
    assert held.closed


async def test_closing_a_dead_session_does_not_hold_up_the_wake_word() -> None:
    rig = Rig()
    await rig.standby.tick()
    held = rig.built[0]
    held.answers = False

    async def hangs(*exc: object) -> None:
        await asyncio.Event().wait()

    held.__class__ = type("Wedged", (Held,), {"__aexit__": lambda self, *exc: hangs()})
    assert await asyncio.wait_for(rig.standby.take("setup"), 1.0) is None
    for task in rig.standby._closing:
        task.cancel()


async def test_being_cancelled_during_the_check_still_closes_the_session() -> None:
    rig = Rig()
    await rig.standby.tick()
    held = rig.built[0]
    asked = asyncio.Event()

    async def silent(within: float) -> bool:
        asked.set()
        await asyncio.Event().wait()
        return True

    held.alive = silent  # type: ignore[method-assign]
    taking = asyncio.create_task(rig.standby.take("setup"))
    await asyncio.wait_for(asked.wait(), LIMIT)
    taking.cancel()
    await asyncio.gather(taking, return_exceptions=True)
    await settle()
    assert held.closed


async def test_it_is_replaced_before_the_server_ends_it() -> None:
    rig = Rig()
    await rig.standby.tick()
    rig.clock.mono += ROTATE_SECONDS - 1
    await rig.standby.tick()
    assert len(rig.built) == 1
    rig.clock.mono += 1
    await rig.standby.tick()
    await settle()
    assert [s.closed for s in rig.built] == [True, False]
    assert await rig.standby.take("setup") is rig.built[1]


async def test_a_mac_that_surfaces_for_ten_seconds_opens_nothing() -> None:
    """All night, a sleeping Mac wakes for about ten seconds at a time."""
    rig = Rig()
    await rig.standby.tick()
    for _ in range(20):
        rig.clock.asleep += 150
        for _ in range(2):
            await rig.standby.tick()
            rig.clock.mono += 5
    await settle()
    assert len(rig.built) == 1 and rig.built[0].closed
    rig.clock.mono += AWAKE_SECONDS
    await rig.standby.tick()
    assert len(rig.built) == 2


async def test_failures_back_off_and_a_success_resets_them() -> None:
    rig = Rig()
    rig.fail = RuntimeError("no network")
    await rig.standby.tick()
    first = rig.standby._not_before - rig.clock.mono
    rig.clock.mono += first
    await rig.standby.tick()
    assert rig.standby._not_before - rig.clock.mono == 2 * first
    rig.fail = None
    rig.clock.mono += 2 * first
    await rig.standby.tick()
    assert await rig.standby.take("setup") is rig.built[0]


async def test_a_refusal_for_good_stops_it_and_says_so() -> None:
    rig = Rig()
    rig.fail = RuntimeError("bad key")
    rig.fail.permanent = True  # type: ignore[attr-defined]
    await asyncio.wait_for(rig.standby.run(), LIMIT)
    assert rig.standby.describe() == "stopped: bad key"


async def test_a_session_that_finishes_opening_mid_conversation_is_closed() -> None:
    rig = Rig()
    release = asyncio.Event()
    building = asyncio.Event()
    real = rig.build

    async def slow() -> tuple[Any, Any]:
        building.set()
        await release.wait()
        return await real()

    rig.standby._build = slow
    tick = asyncio.create_task(rig.standby.tick())
    await asyncio.wait_for(building.wait(), LIMIT)
    assert await rig.standby.take("setup") is None
    release.set()
    await asyncio.wait_for(tick, LIMIT)
    await settle()
    assert rig.built[0].closed


async def test_shutting_down_closes_what_is_held() -> None:
    rig = Rig()
    run = asyncio.create_task(rig.standby.run())
    await settle()
    assert rig.standby.describe().startswith("ready")
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    assert rig.built[0].closed


# --- the ping ----------------------------------------------------------------


class Ponging(Hanging):
    def __init__(self, *, pongs: bool) -> None:
        super().__init__({"setupComplete": {}})
        self.pongs = pongs

    async def ping(self) -> asyncio.Future[float]:
        pong: asyncio.Future[float] = asyncio.get_running_loop().create_future()
        if self.pongs:
            pong.set_result(0.01)
        return pong


@pytest.mark.parametrize("pongs", [True, False])
async def test_gemini_is_alive_only_if_it_answers(pongs: bool) -> None:
    session = GeminiLiveSession(
        "k", "gemini-live-1", connect=connector(Ponging(pongs=pongs)), max_attempts=1
    )
    async with session:
        assert await session.alive(0.05) is pongs
    assert await session.alive(0.05) is False, "a closed session said it was alive"


async def test_the_keepalive_is_digital_silence_and_not_a_turn() -> None:
    connection = Ponging(pongs=True)
    session = GeminiLiveSession(
        "k", "gemini-live-1", connect=connector(connection), max_attempts=1
    )
    async with session:
        await session.keepalive()
    assert connection.messages("clientContent") == []
    (sent,) = connection.messages("realtimeInput")
    audio = base64.b64decode(sent["audio"]["data"])
    assert audio and not any(audio)


# --- run_voice ---------------------------------------------------------------


async def test_an_adopted_session_is_never_entered_again() -> None:
    held = Held()
    await held.__aenter__()
    async with PreOpenedSession(held, opened=True) as session:
        assert session is held
    assert held.enters == 1 and held.closed


def _run_voice_rig(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, Any, Any, list[Held]]:
    """The real `_build_voice_standby` and `run_voice`, over fakes for the two devices."""
    from daemon import app as app_module

    built: list[Held] = []

    def factory(**kwargs: Any) -> Held:
        built.append(Held(Says("assistant", "네?"), b"\x01" * 480, Turn()))
        return built[-1]

    monkeypatch.setattr(app_module, "build_voice_audio", lambda: FakeAudio())
    monkeypatch.setattr("daemon.voice.gemini_live.GeminiLiveSession", factory)
    settings = _voice_settings(tmp_path, DAEMON_VOICE_STANDBY="true")
    return app_module, settings, None, built


async def _runtime(app_module: Any, settings: Any) -> Any:
    from daemon.memory.store import Store
    from daemon.memory.writer import FileMemoryWriter

    store = Store.open(settings.data_dir / "daemon.sqlite3")
    return await app_module._build_voice_runtime(
        settings, store, FileMemoryWriter(settings.data_dir, store), None
    )


@pytest.mark.parametrize("edited", [False, True])
async def test_run_voice_uses_the_held_session_unless_the_persona_was_edited(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, edited: bool
) -> None:
    app_module, settings, _, built = _run_voice_rig(tmp_path, monkeypatch)
    seed = tmp_path / "persona" / "seed.md"
    seed.parent.mkdir(parents=True, exist_ok=True)
    seed.write_text("짧게 말한다.", encoding="utf-8")
    shared = await _runtime(app_module, settings)
    standby = app_module._build_voice_standby(settings, shared, None)
    assert standby is not None
    await standby.tick()
    if edited:
        seed.write_text("길게 말한다.", encoding="utf-8")
    code = await asyncio.wait_for(
        app_module.run_voice(
            settings, opening_text=CALLED_BY_NAME, shared=shared, standby=standby
        ),
        LIMIT,
    )
    await settle()
    assert code == 0
    assert len(built) == (2 if edited else 1)
    assert [s.enters for s in built] == [1] * len(built)
    assert all(s.closed for s in built)
    assert built[-1].texts == [CALLED_BY_NAME]
    if edited:
        assert built[0].texts == [], "a stale persona answered the owner"


async def test_a_wake_round_releases_the_standby_even_when_the_conversation_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_wake import app_module, fake_machine, voice_settings

    fake_machine(monkeypatch)
    app = app_module()
    rig = Rig()
    await rig.standby.tick()

    async def breaks(_settings: Any, *, standby: Any, **kwargs: Any) -> int:
        await standby.take("setup")
        raise RuntimeError("the conversation broke")

    monkeypatch.setattr(app, "run_voice", breaks)

    class State:
        voice_standby = rig.standby

    settings = voice_settings(DAEMON_WAKE_ENABLED="true", DAEMON_WAKE_ALIASES="루시")
    with pytest.raises(RuntimeError, match="broke"):
        await app._wake_round(settings, state=State())
    await rig.standby.tick()
    assert len(rig.built) == 2, "the standby stayed off after one failed conversation"


async def test_it_is_off_by_default_and_without_a_prebuilt_runtime(
    tmp_path: pathlib.Path,
) -> None:
    from daemon import app as app_module

    assert app_module._build_voice_standby(_voice_settings(tmp_path), object(), None) is None
    on = _voice_settings(tmp_path, DAEMON_VOICE_STANDBY="true")
    assert app_module._build_voice_standby(on, None, None) is None


def test_the_rotation_stays_under_the_ten_minute_connection() -> None:
    assert standby_module.ROTATE_SECONDS < 600

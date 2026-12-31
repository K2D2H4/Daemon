"""A voice call runs on the standing instructions in force now, not on the ones it
opened with (docs/adr/0028, corrections of 2027-01-01).

The system instruction used to be built once per call. Gemini ends a socket after
about ten minutes and the call reconnects: the new socket got the old instruction,
so "앞으로 대현 님이라고 불러 줘" said in minute two was gone in minute eleven, and one
withdrawn was back. And an instruction saved by text, restored in the admin or
ruled on by a pass while a call was live never reached that call at all.

No network, key, microphone or speaker: scripted sessions only.
"""

from __future__ import annotations

import asyncio
import contextlib
import pathlib
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from daemon import clock
from daemon.companion import Companion, render_continuity
from daemon.memory.base import LoggedMessage
from daemon.memory.sessions import SessionTracker
from daemon.memory.standing import StandingReader
from daemon.memory.store import Store
from daemon.voice import conversation as conversation_module
from daemon.voice.conversation import VoiceConversation
from tests.test_voice_conversation import (
    NO_DATA_DIR,
    Does,
    FakeAudio,
    FakeMemory,
    FakeSession,
    Hang,
    Says,
    Turn,
    _voice_settings,
)

LIMIT = 5.0
NAME = "사용자를 '대현 님'으로 부른다."
UPDATE = "상시 지시 갱신"


def instruct(store: Store, body: str, *, minutes: int = 0) -> int:
    return store.insert_entry(
        body=body, importance=7, trigger_phrases=(), origin="owner", session_kind="voice",
        modality="voice", now=clock.now() + timedelta(minutes=minutes), kind="instruction",
        route="remember",
    )


class GoingAway(FakeSession):
    """A session the server ends with `goAway`: the call reconnects."""

    going_away = True


# --- through run_voice: the reconnect, and the push at the turn boundary ------------------


async def test_an_instruction_saved_mid_call_is_in_the_reconnects_system_instruction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from daemon import app as app_module
    from daemon.app import DB_FILENAME

    settings = _voice_settings(tmp_path)
    saved: list[int] = []

    def save() -> None:
        other = Store.open(tmp_path / DB_FILENAME)  # the `remember` tool's own connection
        try:
            saved.append(instruct(other, NAME))
        finally:
            other.close()

    scripts = [
        lambda: GoingAway(Says("user", "앞으로 대현 님이라고 불러 줘"), b"\x01" * 480,
                          Does(save), Says("assistant", "네, 대현 님."), Turn()),
        lambda: FakeSession(Turn()),
    ]
    built: list[tuple[FakeSession, str]] = []

    def factory(**kwargs: Any) -> FakeSession:
        session = scripts[len(built)]()
        built.append((session, kwargs["system_instruction"] or ""))
        return session

    monkeypatch.setattr(app_module, "build_voice_audio", lambda: FakeAudio())
    monkeypatch.setattr("daemon.voice.gemini_live.GeminiLiveSession", factory)

    assert await asyncio.wait_for(app_module.run_voice(settings), LIMIT) == 0

    assert saved and len(built) == 2
    (first, opened_with), (_second, reconnected_with) = built
    assert "대현 님" not in opened_with
    assert f"[#{saved[0]}] {NAME}" in reconnected_with
    # And the live session was told at the turn boundary, not in the middle of the
    # answer the save landed in: `clientContent` there cuts the answer off.
    pushed = [text for text in first.contexts if UPDATE in text]
    assert len(pushed) == 1 and f"[#{saved[0]}] {NAME}" in pushed[0]
    assert not [text for text in first.sent_while_generating if UPDATE in text]


# --- the conversation on its own ------------------------------------------------------------


@pytest.fixture
def store(db: Any) -> Store:
    return Store(db)


def companion(store: Store, sessions: SessionTracker | None = None) -> Companion:
    made = Companion(FakeMemory(), data_dir=NO_DATA_DIR, standing=StandingReader(store),
                     sessions=sessions)
    made.standing_opening()  # what `_voice_setup` reads as the call opens
    return made


async def test_a_change_made_elsewhere_reaches_a_quiet_call(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saved by text, restored in the admin, ruled on by a pass: nothing in the call
    did it, and the call is not mid-answer. It is told before the owner's next
    request, not one turn after it."""
    monkeypatch.setattr(conversation_module, "STANDING_POLL_SECONDS", 0.0)
    old = instruct(store, "다나까체로 말한다.")
    made = companion(store)
    events: list[str] = []

    def change() -> None:
        store.set_entry_status(old, "retired", when=clock.now(), reason="owner_correction",
                               by="owner")
        instruct(store, "요체로 말한다.", minutes=1)
        events.append("changed")

    session = FakeSession(Says("user", "안녕"), b"\x01" * 480, Turn(), Does(change), Turn(),
                          events=events)

    await asyncio.wait_for(VoiceConversation(session, FakeAudio(), made).run(), LIMIT)

    pushed = [text for text in session.contexts if UPDATE in text]
    assert len(pushed) == 1
    assert "요체로 말한다." in pushed[0] and "다나까체" not in pushed[0]
    assert not session.sent_while_generating
    assert events.index("changed") < len(events) - 1, "nothing was sent after the change"


async def test_every_instruction_withdrawn_is_said_too(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(conversation_module, "STANDING_POLL_SECONDS", 0.0)
    only = instruct(store, "다나까체로 말한다.")
    made = companion(store)

    def withdraw() -> None:
        store.set_entry_status(only, "retired", when=clock.now(), reason="owner_correction",
                               by="owner")

    session = FakeSession(Says("user", "안녕"), b"\x01" * 480, Turn(), Does(withdraw), Turn())

    await asyncio.wait_for(VoiceConversation(session, FakeAudio(), made).run(), LIMIT)

    pushed = [text for text in session.contexts if UPDATE in text]
    assert len(pushed) == 1 and "다나까체" not in pushed[0]
    assert "지금 유효한 상시 지시는 없다" in pushed[0]


async def test_a_change_reaches_a_call_that_has_no_turn_boundary_after_it(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No `Turn()` follows the change, so only the poll can tell it (review round 1,
    minor 7): the call is idle, the owner says nothing, and the update still goes."""
    monkeypatch.setattr(conversation_module, "STANDING_POLL_SECONDS", 0.01)
    instruct(store, "다나까체로 말한다.")
    made = companion(store)
    told = asyncio.Event()

    class Told(FakeSession):
        async def send_context(self, text: str) -> None:
            await super().send_context(text)
            if UPDATE in text:
                told.set()

    session = Told(Says("user", "안녕"), b"\x01" * 480, Turn(),
                   Does(lambda: instruct(store, "요체로 말한다.", minutes=1)), Hang())
    call = asyncio.create_task(VoiceConversation(session, FakeAudio(), made).run())
    try:
        await asyncio.wait_for(told.wait(), LIMIT)
    finally:
        call.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await call

    [pushed] = [text for text in session.contexts if UPDATE in text]
    assert "요체로 말한다." in pushed
    assert session.turns == 2, "the second turn never ended"


def test_an_update_that_was_lost_is_sent_again_even_when_it_is_every_one_withdrawn(
    store: Store,
) -> None:
    """The empty list is a list too (review round 1, minor 1): "lost" used to be
    recorded as the empty block, which then read as already told."""
    only = instruct(store, "다나까체로 말한다.")
    made = companion(store)
    store.set_entry_status(only, "retired", when=clock.now(), reason="owner_correction",
                           by="owner")

    first = made.standing_update()
    made.standing_update_lost()
    again = made.standing_update()

    assert first is not None and "지금 유효한 상시 지시는 없다" in first
    assert again == first
    assert made.standing_update() is None


async def test_a_call_whose_instructions_did_not_change_is_sent_nothing(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(conversation_module, "STANDING_POLL_SECONDS", 0.0)
    instruct(store, "요체로 말한다.")
    session = FakeSession(Says("user", "안녕"), b"\x01" * 480, Turn(), Does(lambda: None), Turn())

    await asyncio.wait_for(VoiceConversation(session, FakeAudio(), companion(store)).run(), LIMIT)

    assert not [text for text in session.contexts if UPDATE in text]


async def test_standing_memory_that_cannot_be_read_is_not_read_as_withdrawn(
    store: Store,
) -> None:
    instruct(store, "요체로 말한다.")
    made = companion(store)

    class Broken:
        def instructions(self) -> list[Any]:
            raise OSError("database is locked")

        def facts(self) -> list[Any]:
            raise OSError("database is locked")

    made._standing = Broken()  # type: ignore[assignment]

    assert made.standing_update() is None


# --- the continuity header (J10) -----------------------------------------------------------


def test_the_continuity_header_does_not_put_the_persona_over_a_standing_instruction() -> None:
    said = LoggedMessage(ts=datetime(2027, 1, 1, 1, 0, tzinfo=UTC), role="user",
                         content="앞으로 요체로 말해 줘", origin="owner", session_kind="voice",
                         modality="voice", channel="voice")

    header = render_continuity([said], "N").split("\n")[0]

    assert "persona alone" not in header
    assert "상시 지시" in header


# --- the two voice-path minors -------------------------------------------------------------


async def test_a_session_whose_handshake_fails_is_not_left_open(store: Store) -> None:
    sessions = SessionTracker("voice")
    closed: list[str] = []
    sessions.subscribe(on_close=closed.append)

    class Refused(FakeSession):
        async def __aenter__(self) -> FakeSession:
            raise ConnectionError("handshake refused")

    with pytest.raises(ConnectionError):
        await VoiceConversation(Refused(), FakeAudio(), companion(store, sessions)).run()

    assert sessions.current is None, "a session that never opened is reported as open"
    assert len(closed) == 1


async def test_a_round_that_builds_its_own_tracker_is_followed_by_the_app(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fallback where no voice runtime was prebuilt: `run_voice` makes a tracker
    of its own. Nothing booked its session's pass, and `open_voice` did not know
    the session was open, so a sweep could settle it mid-call."""
    from daemon import app as app_module

    settings = _voice_settings(tmp_path)
    app = app_module.create_app(settings)

    class Schedule:
        def __init__(self) -> None:
            self.rows: list[str | None] = []
            self.closes: list[str] = []

        def touched(self, message_id: int | None, message: LoggedMessage) -> None:
            self.rows.append(message.session_id)

        def closed(self, session_id: str) -> None:
            self.closes.append(session_id)

    schedule = Schedule()
    app.state.session_schedule = schedule
    open_during: list[set[str]] = []

    def look() -> None:
        open_during.append(set(app.state.open_voice()))

    monkeypatch.setattr(app_module, "build_voice_audio", lambda: FakeAudio())
    monkeypatch.setattr(
        "daemon.voice.gemini_live.GeminiLiveSession",
        lambda **kwargs: FakeSession(Says("user", "기타 사이트 띄워 줘"), b"\x01" * 480,
                                     Does(look), Turn()),
    )

    code = await asyncio.wait_for(
        app_module.run_voice(settings, on_sessions=app.state.follow_voice_sessions), LIMIT
    )

    assert code == 0
    assert len(open_during) == 1 and len(open_during[0]) == 1
    (session_id,) = open_during[0]
    assert schedule.closes == [session_id]
    assert session_id in schedule.rows
    assert app.state.open_voice() == set()

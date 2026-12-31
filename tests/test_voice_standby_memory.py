"""A session kept ready (daemon/voice/standby.py, docs/adr/0027) beside a memory that is
written in the conversation (docs/adr/0028).

Two things can go wrong where they meet. The session that waited was opened with the
standing instructions and the facts as they were then, and the owner may have changed
them since - by text, while it waited. And a session that only waits is not a
conversation: nothing may be recorded, counted or settled on its account.

The real `_build_voice_standby` and `run_voice` over the real store; fakes for the two
devices. No network, key, microphone or speaker.
"""

from __future__ import annotations

import asyncio
import pathlib
from datetime import UTC, datetime
from typing import Any

import pytest

from daemon.companion import Companion
from daemon.llm.base import ToolCall
from daemon.memory.standing import StandingReader
from daemon.memory.store import Store
from daemon.voice.conversation import CALLED_BY_NAME
from tests.test_standing import NoMemory, fact, instruct
from tests.test_voice_conversation import Calls, FakeAudio, Says, Turn, _voice_settings
from tests.test_voice_standby import LIMIT, Held, _runtime, settle

NOW = datetime(2026, 12, 31, 4, 0, tzinfo=UTC)


class Rig:
    """One resident's voice side: the runtime, its standby, and every session built."""

    def __init__(self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from daemon import app as app_module

        self.app = app_module
        self.built: list[Held] = []
        self.opened_with: list[str] = []
        self.script: tuple[Any, ...] = (Says("assistant", "네?"), b"\x01" * 480, Turn())
        monkeypatch.setattr(app_module, "build_voice_audio", lambda: FakeAudio())
        monkeypatch.setattr("daemon.voice.gemini_live.GeminiLiveSession", self._session)
        self.settings = _voice_settings(
            tmp_path, DAEMON_VOICE_STANDBY="true", DAEMON_TOOLS_MODE="full"
        )
        self.shared: Any = None
        self.standby: Any = None

    def _session(self, **kwargs: Any) -> Held:
        self.built.append(Held(*self.script))
        self.opened_with.append(kwargs["system_instruction"] or "")
        return self.built[-1]

    async def start(self) -> Store:
        self.shared = await _runtime(self.app, self.settings)
        self.standby = self.app._build_voice_standby(self.settings, self.shared, None)
        assert self.standby is not None
        return self.shared.store

    async def wake(self) -> int:
        """One wake round, as `_wake_round` holds it: the conversation, then the release."""
        try:
            return await asyncio.wait_for(
                self.app.run_voice(
                    self.settings,
                    opening_text=CALLED_BY_NAME,
                    shared=self.shared,
                    standby=self.standby,
                ),
                LIMIT,
            )
        finally:
            self.standby.release()
            await settle()

    async def close(self) -> None:
        if self.shared is not None:
            if self.shared.tools is not None:
                await self.shared.tools.aclose()
            self.shared.store.close()


@pytest.fixture
async def rig(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    it = Rig(tmp_path, monkeypatch)
    yield it
    await it.close()


# --- what the session that waited was opened knowing ----------------------------


def test_two_readings_of_an_unchanged_memory_compare_equal(
    tmp_path: pathlib.Path, db: Any
) -> None:
    """The block itself never does: its markers carry a nonce drawn per read."""
    store = Store(db)
    instruct(store, "해요체로 말한다")
    fact(store, "서울에 산다")
    one = Companion(NoMemory(), data_dir=tmp_path, standing=StandingReader(store))
    other = Companion(NoMemory(), data_dir=tmp_path, standing=StandingReader(store))

    first, first_same = one.standing_opening()
    second, second_same = other.standing_opening()

    assert first != second, "the nonce was not drawn again"
    assert first_same == second_same
    assert "해요체로 말한다" in first_same and "서울에 산다" in first_same
    instruct(store, "반말로 말한다")
    assert other.standing_opening()[1] != first_same
    assert Companion(NoMemory(), data_dir=tmp_path).standing_opening() == ("", "")


async def test_the_session_that_waited_is_taken_by_an_owner_with_memory(rig: Rig) -> None:
    """With a fact in it the instruction is never the same text twice. Compared whole, no
    session kept ready would ever be taken, and the switch would be on and do nothing."""
    store = await rig.start()
    instruct(store, "해요체로 말한다")
    fact(store, "서울에 산다")
    await rig.standby.tick()

    assert await rig.wake() == 0

    assert len(rig.built) == 1, "a session was dialled though one was ready and current"
    assert rig.built[0].texts == [CALLED_BY_NAME]
    assert "해요체로 말한다" in rig.opened_with[0]
    assert "서울에 산다" in rig.opened_with[0]


@pytest.mark.parametrize(
    "change", ["instruction given", "instruction withdrawn", "fact learned", "fact ended"]
)
async def test_what_the_owner_changed_while_a_session_waited_is_in_the_one_that_answers(
    rig: Rig, change: str
) -> None:
    """Said by text while the session waited: the owner calls her a minute later, and
    the session opened before it must not be the one that answers."""
    store = await rig.start()
    old_rule = instruct(store, "설정은 관리 화면에서 바꾼다")
    old_fact = fact(store, "커피를 좋아한다")
    await rig.standby.tick()
    assert len(rig.built) == 1

    if change == "instruction given":
        instruct(store, "해요체로 말한다")
    elif change == "instruction withdrawn":
        store.set_entry_status(old_rule, "retired", when=NOW, reason="그만", by="owner")
    elif change == "fact learned":
        fact(store, "서울에 산다")
    else:
        store.set_entry_status(old_fact, "retired", when=NOW, reason="아니다", by="owner")

    assert await rig.wake() == 0

    assert len(rig.built) == 2, "the session opened before the change answered"
    assert rig.built[0].texts == [] and rig.built[0].closed
    assert rig.built[1].texts == [CALLED_BY_NAME]
    answered = rig.opened_with[1]
    assert ("해요체로 말한다" in answered) == (change == "instruction given")
    assert ("설정은 관리 화면에서 바꾼다" in answered) == (change != "instruction withdrawn")
    assert ("서울에 산다" in answered) == (change == "fact learned")
    assert ("커피를 좋아한다" in answered) == (change != "fact ended")


async def test_the_search_leaves_out_what_the_taken_session_was_opened_with(rig: Rig) -> None:
    """`Companion._opened_with` is the conversation's companion's, read at the wake word:
    the facts it names are the ones in the session it took."""
    store = await rig.start()
    fact(store, "서울에 산다")
    await rig.standby.tick()
    held: list[Any] = []
    real = rig.app._voice_attempts

    async def spy(new_session: Any, audio: Any, companion: Any, *args: Any, **kw: Any) -> int:
        held.append(companion)
        return await real(new_session, audio, companion, *args, **kw)

    rig.app._voice_attempts = spy
    try:
        assert await rig.wake() == 0
    finally:
        rig.app._voice_attempts = real

    assert len(rig.built) == 1
    (entry,) = [row["id"] for row in store.active_entries(10)]
    assert held[0]._opened_with == frozenset({entry})


# --- a session that only waits is not a conversation ----------------------------


def _counts(store: Store) -> tuple[int, int]:
    said = store.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    done = store.conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0]
    return int(said), int(done)


async def test_a_session_that_only_waits_is_no_conversation(rig: Rig) -> None:
    """Opened, kept, replaced and closed without the owner: no session id, nobody told of
    a row or a close - so no pass is booked - and nothing sent to it."""
    store = await rig.start()
    events: list[str] = []
    rig.shared.sessions.subscribe(
        on_row=lambda _id, _message: events.append("row"),
        on_close=lambda session_id: events.append(f"close {session_id}"),
    )

    await rig.standby.tick()
    assert len(rig.built) == 1 and rig.built[0].entered
    assert rig.shared.sessions.current is None, "a waiting session reads as an open one"
    # Replaced, as at `ROTATE_SECONDS`: the second is no more a conversation than the first.
    rig.standby._drop("")
    await rig.standby.tick()
    assert len(rig.built) == 2
    # And shut down while it holds one.
    running = asyncio.create_task(rig.standby.run())
    await settle()
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    await settle()

    assert all(session.closed for session in rig.built)
    assert all(not (s.texts or s.contexts or s.sent) for s in rig.built)
    assert rig.shared.sessions.current is None
    assert events == []
    assert _counts(store) == (0, 0)


async def test_what_is_said_and_done_belongs_to_the_conversation_that_took_it(
    rig: Rig, tmp_path: pathlib.Path
) -> None:
    """Two wake rounds on sessions that waited: each is one session of the runtime's
    tracker, opened when the owner called and closed once, and its rows and its action
    record carry that id."""
    (tmp_path / "notes.md").write_text("발표는 목요일", encoding="utf-8")
    rig.script = (
        Says("user", "메모 좀 읽어 줘"),
        Calls(ToolCall(id="1", name="read_file", arguments={"path": str(tmp_path / "notes.md")})),
        b"\x01" * 480,
        Says("assistant", "목요일이라고 적혀 있어요"),
        Turn(),
    )
    store = await rig.start()
    closed: list[str] = []
    seen_open: list[str | None] = []
    rig.shared.sessions.subscribe(
        on_row=lambda _id, _message: seen_open.append(rig.shared.sessions.current),
        on_close=closed.append,
    )

    await rig.standby.tick()
    assert rig.shared.sessions.current is None and closed == []
    assert await rig.wake() == 0
    await rig.standby.tick()
    assert rig.shared.sessions.current is None and len(closed) == 1
    # A second apart at least: the id is the instant the conversation opened.
    await asyncio.sleep(1.05)
    assert await rig.wake() == 0

    assert len(rig.built) == 2, "a round dialled though a session was ready"
    assert len(closed) == 2 and closed[0] != closed[1]
    said = store.conn.execute("SELECT session_id FROM messages ORDER BY id").fetchall()
    done = store.conn.execute("SELECT session_id, tool FROM actions ORDER BY id").fetchall()
    assert [row["session_id"] for row in said] == [closed[0]] * 2 + [closed[1]] * 2
    assert [(row["session_id"], row["tool"]) for row in done] == [
        (closed[0], "read_file"),
        (closed[1], "read_file"),
    ]
    assert seen_open == [row["session_id"] for row in said]
    assert rig.shared.sessions.current is None

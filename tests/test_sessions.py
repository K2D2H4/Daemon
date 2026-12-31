"""Which conversation a row belongs to: `SessionTracker` (docs/adr/0027).

The id format and the store's side of it are in `tests/test_store.py`. This file is
the part that decides, while the daemon runs, where one conversation ends and the
next begins - and that a restart in the middle of one does not cut it in two.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from daemon.memory.base import LoggedMessage
from daemon.memory.sessions import SESSION_QUIET, SessionTracker
from daemon.memory.store import Store

START = datetime(2026, 8, 3, 11, 32, 0, tzinfo=UTC)
LOG = "memory/log/2026-08-03.md"


def _at(minutes: float) -> datetime:
    return START + timedelta(minutes=minutes)


def _typed(content: str, at: datetime, session: str | None = None) -> LoggedMessage:
    return LoggedMessage(
        ts=at,
        role="user",
        content=content,
        origin="owner",
        session_kind="interactive",
        modality="text",
        channel="telegram",
        session_id=session,
    )


# --- typed conversation: a session ends when it has been quiet ----------------


def test_text_rows_within_the_gap_share_a_session() -> None:
    """The gap is measured from the row before, not from the session's start: an
    hour of steady talk is one conversation."""
    tracker = SessionTracker("text")

    ids = [tracker.stamp(_at(minutes)) for minutes in (0, 15, 30, 45, 65)]

    assert ids == ["t20260803T113200Z"] * 5
    assert tracker.current == "t20260803T113200Z"


def test_a_row_exactly_the_gap_later_is_still_the_same_session() -> None:
    tracker = SessionTracker("text", quiet=timedelta(minutes=20))

    assert tracker.stamp(_at(0)) == tracker.stamp(_at(20))


def test_a_longer_gap_starts_a_new_session() -> None:
    tracker = SessionTracker("text")

    first = tracker.stamp(_at(0))
    second = tracker.stamp(_at(0) + SESSION_QUIET + timedelta(seconds=1))
    third = tracker.stamp(_at(0) + SESSION_QUIET + timedelta(minutes=1))

    assert first == "t20260803T113200Z"
    assert second == "t20260803T115201Z"
    assert third == second, "the new session is the one later rows join"


def test_the_gap_is_a_setting() -> None:
    tracker = SessionTracker("text", quiet=timedelta(minutes=1))

    assert tracker.stamp(_at(0)) != tracker.stamp(_at(2))


def test_a_row_stamped_out_of_order_stays_in_the_session() -> None:
    """Two rows of one turn can carry timestamps a clock step apart in the wrong
    order. That is not a gap."""
    tracker = SessionTracker("text")

    first = tracker.stamp(_at(5))

    assert tracker.stamp(_at(4)) == first
    assert tracker.stamp(_at(24.5)) == first, "the gap still counts from the latest row"


def test_a_naive_timestamp_is_read_as_utc() -> None:
    tracker = SessionTracker("text")

    first = tracker.stamp(_at(0))

    assert tracker.stamp(_at(5).replace(tzinfo=None)) == first


def test_tracker_seeded_from_the_store_continues_the_session_after_restart(
    tmp_path: Path,
) -> None:
    """Review Focus 1: the daemon restarts in the middle of a typed conversation.
    The row written five minutes before it went down names the session, and the
    first row after it comes back has to carry the same one - or one conversation
    is settled as two halves, neither of which holds the whole exchange."""
    store = Store.open(tmp_path / "daemon.sqlite3")
    try:
        before = SessionTracker("text")
        session = before.stamp(_at(0))
        store.insert_message(_typed("기타 연습 페이지 좀 열어 줘", _at(0), session), log_file=LOG)

        after = SessionTracker("text", seed=store.last_session("text"))

        assert after.current == session
        assert after.stamp(_at(5)) == session
    finally:
        store.close()


def test_a_seed_older_than_the_gap_is_not_continued() -> None:
    tracker = SessionTracker("text", seed=("t20260803T113200Z", _at(0)))

    assert tracker.stamp(_at(21)) == "t20260803T115300Z"


def test_a_session_guessed_from_a_rebuild_is_continued_too() -> None:
    """Review Focus 1 after `daemon reindex`: the mirror was rebuilt, so the row
    from five minutes ago carries an `r…` id guessed from the gaps
    (`Store.assign_sessions`). It is still the conversation the owner is in the
    middle of, and the next row joins it rather than starting a second one."""
    tracker = SessionTracker("text", seed=("r20260803T113200Z", _at(0)))

    assert tracker.current == "r20260803T113200Z"
    assert tracker.stamp(_at(5)) == "r20260803T113200Z"
    assert tracker.stamp(_at(26)) == "t20260803T115800Z", "the next session is observed"


def test_a_delegated_tasks_row_does_not_cost_the_restart_its_session(
    tmp_path: Path,
) -> None:
    """Review Focus 1, with a delegation in between. A delegated task runs through
    the text loop with no tracker, so its rows are `interactive` with no session
    (`daemon/delegation.py`). One of those being the newest row at a restart must
    not make the typed conversation before it look finished."""
    store = Store.open(tmp_path / "daemon.sqlite3")
    try:
        session = SessionTracker("text").stamp(_at(0))
        store.insert_message(_typed("메일 정리 좀 해 줘", _at(0), session), log_file=LOG)
        store.insert_message(
            LoggedMessage(
                ts=_at(2),
                role="assistant",
                content="메일 세 통을 정리했어요",
                origin="agent",
                session_kind="interactive",
                modality="text",
                channel="delegate",
            ),
            log_file=LOG,
        )

        after = SessionTracker("text", seed=store.last_session("text"))

        assert after.current == session
        assert after.stamp(_at(5)) == session
        assert after.stamp(_at(24)) == session, "the gap counts from the last row stamped"
        fresh = SessionTracker("text", seed=store.last_session("text"))
        assert fresh.stamp(_at(21)) != session, (
            "the gap is measured from the typed row, not from the delegated one"
        )
    finally:
        store.close()


def test_nothing_is_current_before_the_first_row() -> None:
    assert SessionTracker("text").current is None
    assert SessionTracker("voice").current is None


# --- voice: a session is the session ------------------------------------------


def test_voice_session_gets_one_id_for_all_its_rows() -> None:
    """However long it runs and however long the room is silent inside it."""
    tracker = SessionTracker("voice")

    opened = tracker.open(_at(0))
    ids = [tracker.stamp(_at(minutes)) for minutes in (0.1, 3, 40, 95)]

    assert opened == "v20260803T113200Z"
    assert ids == [opened] * 4


def test_two_voice_sessions_a_minute_apart_get_two_ids() -> None:
    """Closeness in time does not join two voice sessions the way it joins typed
    rows: each wake word is its own conversation."""
    tracker = SessionTracker("voice")

    first = tracker.open(_at(0))
    tracker.stamp(_at(0.2))
    assert tracker.close() == first
    second = tracker.open(_at(1))

    assert (first, second) == ("v20260803T113200Z", "v20260803T113300Z")
    assert tracker.stamp(_at(1.1)) == second


def test_a_voice_session_is_opened_anew_even_if_the_last_was_never_closed() -> None:
    tracker = SessionTracker("voice")

    first = tracker.open(_at(0))

    assert tracker.open(_at(1)) != first


def test_a_voice_row_with_no_open_session_opens_one() -> None:
    tracker = SessionTracker("voice")

    assert tracker.stamp(_at(3)) == "v20260803T113500Z"
    assert tracker.current == "v20260803T113500Z"


def test_a_voice_tracker_takes_no_seed() -> None:
    """A voice session ends with its socket. There is nothing to carry over a
    restart."""
    tracker = SessionTracker("voice", seed=("v20260803T113200Z", _at(0)))

    assert tracker.current is None


def test_closing_ends_the_session_and_says_which() -> None:
    tracker = SessionTracker("voice")
    opened = tracker.open(_at(0))

    assert tracker.close() == opened
    assert tracker.current is None
    assert tracker.close() is None, "nothing was open the second time"


# --- subscribers --------------------------------------------------------------


def test_subscribers_hear_each_row_and_the_close() -> None:
    tracker = SessionTracker("voice")
    rows: list[tuple[int | None, str]] = []
    closed: list[str] = []
    tracker.subscribe(on_row=lambda message_id, row: rows.append((message_id, row.content)))
    tracker.subscribe(on_close=closed.append)

    opened = tracker.open(_at(0))
    tracker.recorded(7, _typed("이거 기억해 줘", _at(0.1), opened))
    tracker.recorded(None, _typed("네, 기억할게요", _at(0.2), opened))
    tracker.close()
    tracker.close()

    assert rows == [(7, "이거 기억해 줘"), (None, "네, 기억할게요")]
    assert closed == [opened], "a close with nothing open tells nobody"


def test_a_subscriber_that_raises_is_logged_and_the_rest_still_hear(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tracker = SessionTracker("voice")
    heard: list[Any] = []

    def broken(*_args: Any) -> None:
        raise RuntimeError("세션 정리가 넘어졌다")

    tracker.subscribe(on_row=broken, on_close=broken)
    tracker.subscribe(
        on_row=lambda message_id, _row: heard.append(message_id), on_close=heard.append
    )

    opened = tracker.open(_at(0))
    tracker.recorded(3, _typed("안녕", _at(0.1), opened))
    assert tracker.close() == opened

    assert heard == [3, opened]
    failures = [record.getMessage() for record in caplog.records]
    assert failures == [
        "a session subscriber failed on a recorded row",
        f"a session subscriber failed on the close of {opened}",
    ]


# --- the assembled app ---------------------------------------------------------


class _Quiet:
    """A channel nobody writes to: the real one long-polls api.telegram.org."""

    name = "telegram"

    async def send(self, message: Any) -> None: ...

    async def listen(self) -> Any:
        await asyncio.Event().wait()
        yield  # pragma: no cover

    async def close(self) -> None: ...


def test_the_app_gives_the_text_loop_and_its_tools_one_tracker_that_carries_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review Focus 1 through `create_app`: the mirror holds a typed row from five
    minutes ago, the daemon boots, and the tracker its conversation loop records
    through is in that row's session - and is the very object its tool layer got."""
    from starlette.testclient import TestClient

    from daemon import app as app_module
    from daemon import clock
    from daemon.config import Settings

    settings = Settings(
        _env_file=None,
        DAEMON_PROVIDER="ollama",
        DAEMON_OLLAMA_MODEL="gemma3:4b",
        DAEMON_DATA_DIR=str(tmp_path),
        TELEGRAM_BOT_TOKEN="123456:AAHfake-token-value",
        DAEMON_TOOLS_ROOTS=str(tmp_path),
        DAEMON_SESSION_QUIET_MINUTES="30",
    )
    earlier = clock.now() - timedelta(minutes=25)
    seeded = Store.open(settings.data_dir / app_module.DB_FILENAME)
    session = SessionTracker("text").stamp(earlier)
    seeded.insert_message(_typed("기타 연습 페이지 좀 열어 줘", earlier, session), log_file=LOG)
    seeded.close()

    companions: list[dict[str, Any]] = []
    tool_layers: list[dict[str, Any]] = []
    real_companion, real_build_tools = app_module.Companion, app_module._build_tools

    def spy_companion(*args: Any, **kwargs: Any) -> Any:
        companions.append(kwargs)
        return real_companion(*args, **kwargs)

    async def spy_build_tools(*args: Any, **kwargs: Any) -> Any:
        tool_layers.append(kwargs)
        return await real_build_tools(*args, **kwargs)

    monkeypatch.setattr(app_module, "Companion", spy_companion)
    monkeypatch.setattr(app_module, "_build_tools", spy_build_tools)
    monkeypatch.setattr(app_module, "_build_channel", lambda *_a, **_k: _Quiet())
    monkeypatch.setattr(app_module, "_build_recall", lambda *_a, **_k: (None, "off", None))

    with TestClient(app_module.create_app(settings)) as client:
        assert client.get("/health").json()["conversation_loop"] == "running"

    tracker = companions[0]["sessions"]
    assert isinstance(tracker, SessionTracker)
    assert tracker.current == session
    assert tracker.stamp(clock.now()) == session, (
        "25 minutes is inside the owner's 30-minute gap, so the setting did not arrive"
    )
    assert tool_layers[0]["sessions"] is tracker
    assert "recall" in tool_layers[0]


def test_a_mirror_that_cannot_name_the_last_session_does_not_stop_the_boot(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from daemon import app as app_module
    from daemon.config import Settings

    class Broken:
        def last_session(self, surface: str) -> Any:
            raise RuntimeError("미러가 잠겨 있다")

    settings = Settings(
        _env_file=None,
        DAEMON_PROVIDER="ollama",
        DAEMON_OLLAMA_MODEL="gemma3:4b",
        DAEMON_DATA_DIR=str(tmp_path),
    )

    tracker = app_module._session_tracker(settings, "text", Broken())

    assert tracker.current is None
    assert tracker.stamp(_at(0)) == "t20260803T113200Z"
    assert "could not read the last text session" in caplog.text

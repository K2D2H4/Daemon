"""`daemon reindex` after the database is gone: what was said and what was done
both come back, each to its own table, and neither comes back as evidence."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from daemon.memory import log
from daemon.memory.actions import ActionLog, ActionRecord
from daemon.memory.base import LoggedMessage
from daemon.memory.reindex import reindex
from daemon.memory.store import Store
from daemon.memory.writer import FileMemoryWriter

TS = datetime(2026, 12, 30, 11, 32, 0, tzinfo=UTC)
DB = "daemon.sqlite3"


def _message(
    content: str, minutes: float, role: Literal["user", "assistant"] = "user"
) -> LoggedMessage:
    return LoggedMessage(
        ts=TS + timedelta(minutes=minutes),
        role=role,
        content=content,
        origin="owner" if role == "user" else "agent",
        session_kind="interactive",
        modality="text",
        channel="telegram",
        sender_id="42",
        session_id="t20261230T113200Z",
    )


def _action(
    minutes: float, tool: str, arguments: str, result: str, **extra: object
) -> ActionRecord:
    fields: dict[str, object] = dict(
        ts=TS + timedelta(minutes=minutes),
        tool=tool,
        arguments=arguments,
        result=result,
        ok=True,
        outside=False,
        session_id="t20261230T113200Z",
        session_kind="interactive",
        modality="text",
        channel="telegram",
    )
    return ActionRecord(**{**fields, **extra})  # type: ignore[arg-type]


async def _a_day(data_dir: Path, store: Store) -> None:
    """Two stretches of conversation, 40 minutes apart, with three things done."""
    writer = FileMemoryWriter(data_dir, store)
    journal = ActionLog(data_dir, store)
    await writer.record(_message("기타 연습 사이트 열어 줘", 0))
    await journal.record(
        _action(0.1, "run_command", '{"command": "open ~/Guitar/start.command"}', "열었다")
    )
    await writer.record(_message("열었어요", 0.2, role="assistant"))
    await writer.record(_message("택배 메일 왔는지 봐 줘", 40))
    await journal.record(
        _action(40.1, "read_mail", '{"query": "택배"}', "메일 2통을 읽었다", outside=True)
    )
    await journal.record(
        _action(40.2, "notes_write", '{"제목": "택배"}', "그런 노트가 없다", ok=False)
    )
    await writer.record(_message("두 통 왔어요", 40.3, role="assistant"))


def _delete_database(data_dir: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        (data_dir / f"{DB}{suffix}").unlink(missing_ok=True)


async def test_reindex_restores_actions_beside_messages(tmp_path: Path) -> None:
    """Review Focus 3: delete the sqlite file, reindex, and the counts are the
    same - with every action record back as a rebuilt row, which is what keeps it
    from being evidence."""
    store = Store.open(tmp_path / DB)
    await _a_day(tmp_path, store)
    messages_before = store.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    actions_before = [
        (row["ts"], row["tool"], row["arguments"], row["result"], row["ok"], row["log_file"])
        for row in store.actions_between(TS, TS + timedelta(days=1))
    ]
    assert (messages_before, len(actions_before)) == (4, 3)
    store.close()
    _delete_database(tmp_path)

    rebuilt = Store.open(tmp_path / DB)
    try:
        assert rebuilt.actions_between(TS, TS + timedelta(days=1)) == []
        assert reindex(tmp_path, rebuilt) == 4, "the return value still counts messages"

        assert rebuilt.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 4
        rows = rebuilt.actions_between(TS, TS + timedelta(days=1))
        assert [
            (row["ts"], row["tool"], row["arguments"], row["result"], row["ok"], row["log_file"])
            for row in rows
        ] == actions_before, "tool, arguments, result and outcome are what the markdown held"
        for row in rows:
            assert row["reindexed"] == 1
            # What the markdown never carried comes back as a default, not a guess
            # dressed as an observation: the mail read is no longer marked outside.
            assert (row["outside"], row["session_kind"], row["modality"], row["channel"]) == (
                0,
                "interactive",
                "text",
                "unknown",
            )
        # A command is not something the owner said: it is in no message row.
        said = [row["content"] for row in rebuilt.recent()]
        assert said == [
            "기타 연습 사이트 열어 줘",
            "열었어요",
            "택배 메일 왔는지 봐 줘",
            "두 통 왔어요",
        ]
        assert all(row["reindexed"] == 1 for row in rebuilt.recent())
    finally:
        rebuilt.close()


async def test_reindex_guesses_sessions_for_what_it_restored(tmp_path: Path) -> None:
    """The markdown keeps no session. Rebuilt messages and action records are cut
    into `r…` sessions at the quiet gaps, together, as one timeline."""
    store = Store.open(tmp_path / DB)
    await _a_day(tmp_path, store)
    store.close()
    _delete_database(tmp_path)

    rebuilt = Store.open(tmp_path / DB)
    try:
        reindex(tmp_path, rebuilt)
        first, second = "r20261230T113200Z", "r20261230T121200Z"
        assert [row["session_id"] for row in rebuilt.recent()] == [first, first, second, second]
        assert [
            row["session_id"] for row in rebuilt.actions_between(TS, TS + timedelta(days=1))
        ] == [first, second, second]
        assert not rebuilt.session_has_outside(second), "a rebuilt row claims nothing"
    finally:
        rebuilt.close()


async def test_reindex_twice_inserts_nothing(tmp_path: Path) -> None:
    store = Store.open(tmp_path / DB)
    await _a_day(tmp_path, store)

    # A healthy mirror: nothing is missing, so nothing is added and nothing that
    # was observed live is relabelled as rebuilt.
    assert reindex(tmp_path, store) == 0
    assert store.conn.execute("SELECT COUNT(*) FROM actions WHERE reindexed = 1").fetchone()[0] == 0
    store.close()
    _delete_database(tmp_path)

    rebuilt = Store.open(tmp_path / DB)
    try:
        assert reindex(tmp_path, rebuilt) == 4
        window = (TS, TS + timedelta(days=1))
        sessions = [row["session_id"] for row in rebuilt.actions_between(*window)]
        assert reindex(tmp_path, rebuilt) == 0, "a second pass duplicated messages"
        after = rebuilt.actions_between(TS, TS + timedelta(days=1))
        assert len(after) == 3, "a second pass duplicated action records"
        assert [row["session_id"] for row in after] == sessions
        assert rebuilt.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 4
    finally:
        rebuilt.close()


async def test_an_action_the_mirror_missed_is_repaired_without_touching_messages(
    tmp_path: Path,
) -> None:
    """The two kinds are counted apart. With one count for the file, a missing
    action would be 'repaired' by inserting the last *message* a second time."""
    store = Store.open(tmp_path / DB)
    try:
        await _a_day(tmp_path, store)
        relative = log.log_path(tmp_path, TS).relative_to(tmp_path).as_posix()
        # The process died between the markdown write and the mirror write.
        await log.append_record(
            tmp_path,
            TS + timedelta(minutes=41),
            "action",
            'run_command {"command": "open -a 메모"}\nok: 메모를 열었다',
        )
        assert store.count_actions_for_log_file(relative) == 3

        assert reindex(tmp_path, store) == 0, "no message was missing"

        assert store.count_for_log_file(relative) == 4
        rows = store.actions_between(TS, TS + timedelta(days=1))
        assert [row["reindexed"] for row in rows] == [0, 0, 0, 1]
        assert (rows[-1]["tool"], rows[-1]["arguments"], rows[-1]["result"]) == (
            "run_command",
            '{"command": "open -a 메모"}',
            "메모를 열었다",
        )
        assert rows[0]["session_id"] == "t20261230T113200Z", "an observed session is kept"
    finally:
        store.close()


async def test_an_action_record_nobody_can_read_is_skipped_not_fatal(tmp_path: Path) -> None:
    """A hand-edited record degrades to fewer rows. It never becomes a message,
    and it does not make every later reindex insert something."""
    store = Store.open(tmp_path / DB)
    try:
        await FileMemoryWriter(tmp_path, store).record(_message("메모 열어 줘", 0))
        await log.append_record(tmp_path, TS, "action", "사람이 고쳐 쓴 줄\n결과도 없다")
        await log.append_record(
            tmp_path, TS, "action", 'run_command {"command": "open -a 메모"}\nfailed: 앱이 없다'
        )

        assert reindex(tmp_path, store) == 0
        rows = store.actions_between(TS, TS + timedelta(days=1))
        assert [(row["tool"], row["ok"]) for row in rows] == [("run_command", 0)]
        assert store.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 1
        assert reindex(tmp_path, store) == 0
        assert len(store.actions_between(TS, TS + timedelta(days=1))) == 1
    finally:
        store.close()

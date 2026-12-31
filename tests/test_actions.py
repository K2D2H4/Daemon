"""Action records: what she did, written in the log first and mirrored after."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from daemon.memory import actions, log
from daemon.memory.actions import ActionLog, ActionRecord
from daemon.memory.store import Store

TS = datetime(2026, 12, 30, 11, 32, 5, tzinfo=UTC)


def action(**changes: Any) -> ActionRecord:
    fields: dict[str, Any] = dict(
        ts=TS,
        tool="run_command",
        arguments='{"command": "open ~/Guitar/start.command"}',
        result="기타 연습 페이지를 열었다",
        ok=True,
        outside=False,
        session_id="t20261230T113200Z",
        session_kind="interactive",
        modality="text",
        channel="telegram",
    )
    return ActionRecord(**{**fields, **changes})


def _count(data_dir: Path) -> int:
    """`actions` as a second connection sees it - committed rows only."""
    other = sqlite3.connect(data_dir / "daemon.sqlite3")
    try:
        return int(other.execute("SELECT COUNT(*) FROM actions").fetchone()[0])
    finally:
        other.close()


# --- the body ---------------------------------------------------------------


def test_the_body_is_the_tool_its_sorted_arguments_and_one_result_line() -> None:
    assert actions.render_body(action()) == (
        'run_command {"command": "open ~/Guitar/start.command"}\n'
        "ok: 기타 연습 페이지를 열었다"
    )


def test_arguments_are_sorted_and_korean_is_not_escaped() -> None:
    body = actions.render_body(
        action(tool="notes_write", arguments='{"제목": "장보기", "body": "두부\\n대파"}')
    )
    assert body.split("\n")[0] == 'notes_write {"body": "두부\\n대파", "제목": "장보기"}'


def test_a_failure_says_failed_and_a_long_result_stays_on_one_line() -> None:
    body = actions.render_body(action(ok=False, result="권한이 없다\n\n  다시 시도해 봐"))
    assert body.split("\n")[1] == "failed: 권한이 없다 다시 시도해 봐"
    assert len(body.split("\n")) == 2


def test_action_body_round_trips() -> None:
    for record in (
        action(),
        action(ok=False, result="그런 파일이 없다"),
        action(tool="desktop", arguments='{"steps": [{"x": 3, "y": 4}], "app": "메모"}'),
        action(result=""),
        action(result="ok: 라고 시작하는 결과"),
    ):
        parsed = actions.parse_body(actions.render_body(record))
        assert parsed is not None
        tool, arguments, ok, result = parsed
        assert (tool, ok, result) == (record.tool, record.ok, record.result)
        assert json.loads(arguments) == json.loads(record.arguments)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "run_command",
        'run_command {"command": "ls"}',  # no result line
        'run_command {"command": "ls"}\n아마 됐을걸',  # neither ok nor failed
        "run_command {command: ls}\nok: 됨",  # arguments are not JSON
        '{"command": "ls"}\nok: 됨',  # no tool
    ],
)
def test_an_unreadable_body_is_none_not_an_exception(content: str) -> None:
    assert actions.parse_body(content) is None


def test_arguments_that_are_not_json_are_refused_before_anything_is_written() -> None:
    with pytest.raises(ValueError):
        actions.render_body(action(arguments="open ~/Guitar"))
    with pytest.raises(ValueError):
        actions.render_body(action(tool="run command"))


# --- the write order --------------------------------------------------------


async def test_action_log_writes_markdown_before_the_mirror(
    data_dir: Path, db: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-negotiable 1, both ways: while the markdown is being written no other
    connection sees a row, and if the markdown cannot be written there is never
    one."""
    store = Store(db)
    journal = ActionLog(data_dir, store)
    seen_while_writing: list[int] = []
    real = log._append_blocking

    def observe(path: Path, record: str, date_header: str) -> None:
        seen_while_writing.append(_count(data_dir))
        real(path, record, date_header)

    monkeypatch.setattr(log, "_append_blocking", observe)
    action_id = await journal.record(action())

    assert seen_while_writing == [0]
    assert _count(data_dir) == 1
    row = store.actions_by_ids([action_id])[action_id]
    records = log.read(data_dir / row["log_file"])
    assert [record.role for record in records] == ["action"]
    assert actions.parse_body(records[0].content) == (
        row["tool"],
        row["arguments"],
        bool(row["ok"]),
        row["result"],
    ), "the mirror holds what the markdown holds, byte for byte"

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(log, "_append_blocking", boom)
    with pytest.raises(OSError):
        await journal.record(action(tool="notes_write", arguments='{"제목": "장보기"}'))

    assert _count(data_dir) == 1, "nothing is mirrored for a record that was never written"
    assert len(log.read(data_dir / row["log_file"])) == 1


async def test_a_failed_mirror_write_leaves_the_markdown(
    data_dir: Path, db: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other direction: the record is in the file, the error is raised, and
    `daemon reindex` has something to rebuild from."""
    store = Store(db)
    journal = ActionLog(data_dir, store)

    def boom(**_: object) -> int:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "insert_action", boom)
    with pytest.raises(sqlite3.OperationalError):
        await journal.record(action())

    assert _count(data_dir) == 0
    (record,) = log.read(log.log_path(data_dir, TS))
    assert record.role == "action"


async def test_the_columns_the_markdown_cannot_carry_reach_the_mirror(
    data_dir: Path, db: Any
) -> None:
    store = Store(db)
    journal = ActionLog(data_dir, store)
    action_id = await journal.record(
        action(
            tool="read_mail",
            arguments='{"query": "택배", "max": 3}',
            result="메일 3통을 읽었다",
            outside=True,
            session_id="v20261230T113200Z",
            session_kind="voice",
            modality="voice",
            channel="voice",
        )
    )

    row = store.actions_by_ids([action_id])[action_id]
    assert row["arguments"] == '{"max": 3, "query": "택배"}', "stored as it is written"
    assert (row["outside"], row["reindexed"], row["ok"]) == (1, 0, 1)
    assert (row["session_id"], row["session_kind"], row["modality"], row["channel"]) == (
        "v20261230T113200Z",
        "voice",
        "voice",
        "voice",
    )
    text = (data_dir / row["log_file"]).read_text(encoding="utf-8")
    assert "v20261230T113200Z" not in text, "provenance is columns, never prose"


async def test_between_reads_back_what_was_recorded(data_dir: Path, db: Any) -> None:
    journal = ActionLog(data_dir, Store(db))
    first = action()
    later = action(
        ts=TS + timedelta(minutes=5),
        tool="read_mail",
        arguments='{"query": "택배"}',
        result="메일 2통을 읽었다",
        ok=False,
        outside=True,
        session_id=None,
        session_kind="voice",
        modality="voice",
        channel="voice",
    )
    await journal.record(first)
    await journal.record(later)

    assert journal.between(TS, TS + timedelta(minutes=5)) == [first, later]
    assert journal.between(TS + timedelta(minutes=1), TS + timedelta(hours=1)) == [later]
    assert journal.between(TS - timedelta(hours=1), TS - timedelta(seconds=1)) == []

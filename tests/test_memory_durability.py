"""What is remembered stays remembered across a crash, a second writer, a rebuild
and a hand edit (docs/adr/0028, corrections of 2027-01-01 - injection & durability).

Each case here was a probe that reproduced the loss on v0.1.104.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import stat
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from daemon import clock
from daemon.memory import curated, log
from daemon.memory.actions import ActionLog, ActionRecord, render_body
from daemon.memory.base import LoggedMessage
from daemon.memory.reindex import reindex
from daemon.memory.standing import StandingReader
from daemon.memory.store import Store
from daemon.memory.writer import FileMemoryWriter

T0 = datetime(2027, 1, 1, 1, 0, tzinfo=UTC)
SID = "v20270101T010000Z"


@pytest.fixture
def store(db: Any) -> Store:
    return Store(db)


@pytest.fixture
def tier(data_dir: Path, store: Store) -> curated.CuratedMemory:
    return curated.CuratedMemory(data_dir, store)


@pytest.fixture(autouse=True)
def frozen(monkeypatch: pytest.MonkeyPatch) -> list[datetime]:
    now = [T0]
    monkeypatch.setattr(clock, "now", lambda: now[0])
    monkeypatch.setattr(curated, "clock_now", lambda: now[0])
    return now


def action(tool: str, args: dict[str, Any], at: datetime) -> ActionRecord:
    return ActionRecord(ts=at, tool=tool, arguments=json.dumps(args), result="ok", ok=True,
                        outside=False, session_id=SID, session_kind="voice", modality="voice",
                        channel="voice")


def spoken(text: str, seconds: int, role: str = "user") -> LoggedMessage:
    return LoggedMessage(ts=T0 + timedelta(seconds=seconds), role=role, content=text,  # type: ignore[arg-type]
                         origin="owner" if role == "user" else "agent", session_kind="voice",
                         modality="voice", channel="voice", session_id=SID)


# --- a second connection writes while the tier is being written (L-I1) ----------------------


async def test_writes_on_a_second_connection_land_while_core_md_is_being_written(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pass saves through its own connection while the owner talks in the next
    session. The tier write used to hold its transaction across an await on the
    fsync thread; the other connection's insert then sat in sqlite's busy handler on
    the event loop, the holder could not reach its commit, and the utterance and
    the action record reached the markdown and never the mirror."""
    real = curated.write_private_replace

    def slow(path: Path, text: str, **kw: Any) -> None:
        time.sleep(0.05)  # stands for the two fsyncs
        real(path, text, **kw)

    monkeypatch.setattr(curated, "write_private_replace", slow)
    path = data_dir / "daemon.sqlite3"
    saving, talking = Store.open(path), Store.open(path)
    try:
        tier = curated.CuratedMemory(data_dir, saving)
        count = iter(range(10))

        async def save() -> None:
            await tier.add(f"기타 사이트를 열어 달라고 하면 start.command 를 연다 {next(count)}.",
                           kind="instruction", origin="owner", session_kind="voice",
                           modality="voice", route="remember", session_id=SID, now=T0)

        async def act() -> None:
            await asyncio.sleep(0.01)  # lands while the save is being written
            await ActionLog(data_dir, talking).record(
                action("run_command", {"command": "/Users/x/Guitar/start.command"}, T0))

        async def say() -> None:
            await asyncio.sleep(0.01)
            await FileMemoryWriter(data_dir, talking).record(
                spoken("이거 기억해 놨다가 바로 실행해 주면 돼", 0))

        await asyncio.gather(save(), act())
        await asyncio.gather(save(), say())

        text = "".join(p.read_text() for p in (data_dir / "memory/log").glob("*.md"))
        assert "run_command" in text and "바로 실행" in text
        assert talking.conn.execute("SELECT count(*) FROM actions").fetchone()[0] == 1
        assert talking.conn.execute("SELECT count(*) FROM messages").fetchone()[0] == 1
        assert talking.conn.execute(
            "SELECT count(*) FROM memory_entries WHERE status = 'active'").fetchone()[0] == 2
    finally:
        saving.close()
        talking.close()


async def test_a_tier_write_leaves_no_transaction_open_across_an_await(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    """The rule the fix rests on: nothing else on the loop runs between a tier
    write's insert and its commit."""
    seen: list[bool] = []

    async def watcher() -> None:
        for _ in range(20):
            seen.append(store.conn.in_transaction)
            await asyncio.sleep(0)

    task = asyncio.create_task(watcher())
    entry = await tier.add("요체로 말한다.", kind="instruction", origin="owner", now=T0)
    await tier.set_no_mention(entry, True, now=T0)
    await tier.set_status(entry, "retired", reason="owner_correction", by="owner", now=T0)
    await task
    assert seen and not any(seen)


# --- core.md is ahead of the mirror at boot (L-C7) ----------------------------------------


class _Dies(Exception):
    pass


class _CommitDies:
    """A connection whose next commit is the process being killed."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn, self.armed = conn, True

    def commit(self) -> None:
        if self.armed:
            self.armed = False
            raise _Dies("SIGKILL between the fsync and the commit")
        self._conn.commit()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


async def test_a_save_whose_mirror_commit_was_lost_is_back_after_boot(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    from daemon.app import _restore_curated

    await tier.add("반려견 이름은 키위다.", kind="trait", origin="owner", now=T0)
    first = "앞으로 대현 님이라고 부른다."
    real = store.conn
    store.conn = _CommitDies(real)  # type: ignore[assignment]
    with pytest.raises(_Dies):
        await tier.add(first, kind="instruction", origin="owner", session_kind="voice",
                       modality="voice", route="remember", session_id="v1", now=T0)
    real.rollback()
    store.conn = real
    assert curated.read_core(data_dir).instructions == [first]

    _restore_curated(data_dir, store)  # boot, on a mirror that is not empty

    assert [item.content for item in StandingReader(store).instructions()] == [first]
    await tier.add("연희동에 산다.", kind="state", origin="owner", now=T0)
    assert curated.read_core(data_dir).instructions == [first]


# --- the log repair matches records, it does not count them (L-I2) -------------------------


async def test_a_lost_middle_action_is_the_one_put_back(data_dir: Path, store: Store) -> None:
    actions = ActionLog(data_dir, store)
    await actions.record(action("recall", {"query": "기타"}, T0))
    lost = action("run_command", {"command": "/Users/x/Guitar/start.command"},
                  T0 + timedelta(seconds=5))
    await log.append_record(data_dir, lost.ts, "action", render_body(lost))  # mirror insert failed
    await actions.record(action("open_path", {"target": "http://localhost:8123"},
                                T0 + timedelta(seconds=9)))

    reindex(data_dir, store)

    tools = sorted(row["tool"] for row in store.conn.execute("SELECT tool FROM actions"))
    assert tools == ["open_path", "recall", "run_command"]
    assert reindex(data_dir, store) == 0
    assert store.conn.execute("SELECT count(*) FROM actions").fetchone()[0] == 3


async def test_a_lost_middle_utterance_is_the_one_put_back(data_dir: Path, store: Store) -> None:
    writer = FileMemoryWriter(data_dir, store)
    await writer.record(spoken("뭘 쳐다보고 있어?", 0))
    await log.append(data_dir, spoken("이거 기억해 놨다가 바로 실행해 주면 돼", 5))  # mirror failed
    await writer.record(spoken("네, 기억해 둘게요.", 6, "assistant"))

    assert reindex(data_dir, store) == 1

    rows = store.conn.execute("SELECT content FROM messages ORDER BY ts")
    said = [row["content"] for row in rows]
    assert said == [
        "뭘 쳐다보고 있어?", "이거 기억해 놨다가 바로 실행해 주면 돼", "네, 기억해 둘게요."
    ]
    assert reindex(data_dir, store) == 0


async def test_the_same_words_twice_in_one_second_are_still_two_records(
    data_dir: Path, store: Store
) -> None:
    writer = FileMemoryWriter(data_dir, store)
    await writer.record(spoken("ㅇㅇ", 0))
    await log.append(data_dir, spoken("ㅇㅇ", 0))  # the second one's mirror insert failed

    assert reindex(data_dir, store) == 1
    assert store.conn.execute("SELECT count(*) FROM messages").fetchone()[0] == 2
    assert reindex(data_dir, store) == 0


# --- what the stamp carries and a rebuild reads back (J5, L-I4) ----------------------------


async def test_an_instructions_end_date_survives_a_rebuild(
    data_dir: Path, store: Store, tier: curated.CuratedMemory, frozen: list[datetime]
) -> None:
    await tier.add("반말로 말한다.", kind="instruction", origin="owner", session_kind="voice",
                   route="remember", session_id="s", valid_until="2027-01-03",
                   quote="이번 주말까지만 반말로 해 줘 ~2030-01-01", now=T0)
    store.conn.execute("DELETE FROM memory_entries")
    store.conn.commit()

    assert curated.rebuild(data_dir, store) == 1

    row = store.conn.execute("SELECT * FROM memory_entries").fetchone()
    assert (row["body"], row["valid_until"], row["kind"]) == ("반말로 말한다.", "2027-01-03",
                                                                "instruction")
    frozen[0] = T0 + timedelta(days=10)
    assert StandingReader(store).instructions() == []


async def test_dont_bring_up_and_the_owners_restore_survive_a_rebuild(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    from daemon.admin.routes import OWNER_RESTORE

    home = await tier.add("집 주소는 의정부시 어딘가이다.", kind="state", origin="owner", now=T0)
    await tier.set_no_mention(home, True, now=T0)
    job = await tier.add("이직을 준비 중이다.", kind="state", origin="owner", now=T0)
    await tier.set_status(job, "expired", reason="stale", by="consolidation", now=T0)
    await tier.set_status(job, "active", reason=OWNER_RESTORE, by="owner", now=T0)
    store.conn.execute("DELETE FROM memory_entries")
    store.conn.commit()

    curated.rebuild(data_dir, store)

    rows = {row["body"]: row for row in store.conn.execute(
        "SELECT * FROM memory_entries WHERE status = 'active'")}
    assert rows["집 주소는 의정부시 어딘가이다."]["no_mention"] == 1
    assert rows["이직을 준비 중이다."]["no_mention"] == 0
    assert (rows["이직을 준비 중이다."]["status_by"],
            rows["이직을 준비 중이다."]["status_reason"]) == ("owner", OWNER_RESTORE)
    assert rows["집 주소는 의정부시 어딘가이다."]["status_by"] is None
    assert curated.OWNER_RESTORE == OWNER_RESTORE
    assert [item.content for item in StandingReader(store).facts()] == ["이직을 준비 중이다."]


async def test_a_stamp_shaped_end_to_a_body_is_not_read_as_a_date(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    """Only the stamp is read. A body that talks about a date keeps its words and
    gets no end."""
    body = "여행은 ~2027-03-01 까지라고 적어 둔다."
    await tier.add(body, kind="instruction", origin="owner", now=T0)
    store.conn.execute("DELETE FROM memory_entries")
    store.conn.commit()

    curated.rebuild(data_dir, store)

    row = store.conn.execute("SELECT body, valid_until FROM memory_entries").fetchone()
    assert (row["body"], row["valid_until"]) == (body, None)


# --- the owner edits `## 상시 지시` by hand (J5) ---------------------------------------------


async def test_a_line_the_owner_deleted_by_hand_is_withdrawn(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    name = await tier.add("사용자를 '대현 님'으로 부른다.", kind="instruction", origin="owner",
                          session_kind="voice", route="remember", session_id="v", now=T0)
    await tier.add("기타 연습 사이트를 열어달라고 하면 start.command 를 연다.", kind="instruction",
                   origin="owner", session_kind="voice", route="remember", session_id="v",
                   now=T0 + timedelta(minutes=1))
    path = curated.core_path(data_dir)
    _owner_writes(data_dir, "\n".join(
        line for line in path.read_text().splitlines() if "대현 님" not in line) + "\n")

    curated.rebuild(data_dir, store, owner_edits=True)

    row = store.entry_by_id(name)
    assert (row["status"], row["status_by"]) == ("retired", "owner")
    assert [item.content for item in StandingReader(store).instructions()] == [
        "기타 연습 사이트를 열어달라고 하면 start.command 를 연다."]
    await tier.add("아무 사실.", kind="trait", origin="owner", now=T0)
    core = curated.read_core(data_dir)
    assert core.instructions == ["기타 연습 사이트를 열어달라고 하면 start.command 를 연다."]
    assert "사용자를 '대현 님'으로 부른다." in core.history


async def test_a_line_the_owner_corrected_by_hand_replaces_the_old_wording(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    typo = await tier.add("기타 사이트를 열어달라고 하면 /Users/x/Guitr/start.command 를 연다.",
                          kind="instruction", origin="owner", session_kind="voice",
                          route="remember", session_id="v", now=T0)
    newer = await tier.add("요체로 말한다.", kind="instruction", origin="owner",
                           session_kind="voice", route="remember", session_id="v",
                           now=T0 + timedelta(minutes=5))
    path = curated.core_path(data_dir)
    _owner_writes(data_dir, path.read_text().replace("/Users/x/Guitr/", "/Users/x/Guitar/"))

    curated.rebuild(data_dir, store, owner_edits=True)

    fixed = "기타 사이트를 열어달라고 하면 /Users/x/Guitar/start.command 를 연다."
    items = StandingReader(store).instructions()
    # One line, not two, and still below the instruction said after it.
    assert [item.content for item in items] == ["요체로 말한다.", fixed]
    assert items[0].entry_id == newer
    old = store.entry_by_id(typo)
    assert (old["status"], old["superseded_by"]) == ("retired", items[1].entry_id)
    assert curated.rebuild(data_dir, store) == 0


async def test_a_file_from_before_the_instructions_heading_withdraws_nothing(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    kept = await tier.add("요체로 말한다.", kind="instruction", origin="owner", now=T0)
    curated.core_path(data_dir).write_text("# core\n\n- 연희동에 산다\n")

    curated.rebuild(data_dir, store)

    assert store.entry_by_id(kept)["status"] == "active"


# --- only the owner's edit is read as one (review round 1) ----------------------------------


def _owner_writes(data_dir: Path, text: str) -> None:
    """The owner saves the file in an editor: new bytes, newer than the daemon's
    last write."""
    path = curated.core_path(data_dir)
    path.write_text(text, encoding="utf-8")
    later = curated.written_path(data_dir).stat().st_mtime + 5
    os.utime(path, (later, later))


def _back_date(path: Path) -> None:
    """A copy restored with its old time (`cp -p`, a backup tool)."""
    earlier = curated.written_path(path.parent.parent).stat().st_mtime - 3600
    os.utime(path, (earlier, earlier))


async def _two(tier: curated.CuratedMemory) -> tuple[int, int]:
    first = await tier.add("요체로 말한다.", kind="instruction", origin="owner",
                           session_kind="voice", route="remember", session_id="v", now=T0)
    second = await tier.add("사용자를 '대현 님'으로 부른다.", kind="instruction",
                            origin="owner", session_kind="voice", route="remember",
                            session_id="v", now=T0 + timedelta(minutes=1))
    return first, second


def _in_force(store: Store) -> list[str]:
    return [item.content for item in StandingReader(store).instructions()]


async def test_the_record_is_the_hash_of_the_file_the_daemon_wrote(
    data_dir: Path, tier: curated.CuratedMemory
) -> None:
    await tier.add("요체로 말한다.", kind="instruction", origin="owner", now=T0)

    record = curated.written_path(data_dir)
    digest = hashlib.sha256(curated.core_path(data_dir).read_bytes()).hexdigest()
    assert record.read_text().strip() == digest
    assert stat.S_IMODE(record.stat().st_mode) == 0o600


async def test_an_older_copy_restored_is_healed_not_read_as_withdrawing(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    """The owner puts back yesterday's core.md from a backup, with its old time: it
    lacks the instruction said since, and that is not the owner taking it back."""
    await tier.add("요체로 말한다.", kind="instruction", origin="owner", now=T0)
    older = curated.core_path(data_dir).read_bytes()
    since = await tier.add("사용자를 '대현 님'으로 부른다.", kind="instruction",
                           origin="owner", now=T0 + timedelta(minutes=1))
    path = curated.core_path(data_dir)
    path.write_bytes(older)
    _back_date(path)

    curated.rebuild(data_dir, store, owner_edits=True)

    assert store.entry_by_id(since)["status"] == "active"
    assert "사용자를 '대현 님'으로 부른다." in curated.read_core(data_dir).instructions


async def _corrected(data_dir: Path, tier: curated.CuratedMemory) -> tuple[int, int, bytes]:
    """"반말로" said, then corrected to "존댓말로"; the file from before the correction."""
    casual = await tier.add("반말로 말한다.", kind="instruction", origin="owner", now=T0)
    older = curated.core_path(data_dir).read_bytes()
    polite = await tier.add("존댓말로 말한다.", kind="instruction", origin="owner",
                            supersedes=casual, now=T0 + timedelta(minutes=1))
    return casual, polite, older


async def test_a_healed_copy_does_not_bring_back_an_instruction_that_ended(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    """The reviewer's probe, inverted (review round 2): yesterday's file put back with
    its old time. The line it lists that the mirror has ended is not restored -
    only a line the mirror never had would be."""
    casual, polite, older = await _corrected(data_dir, tier)
    path = curated.core_path(data_dir)
    path.write_bytes(older)
    _back_date(path)

    curated.rebuild(data_dir, store, owner_edits=True)

    assert _in_force(store) == ["존댓말로 말한다."]
    assert store.entry_by_id(casual)["status"] == "retired"
    assert curated.read_core(data_dir).instructions == ["존댓말로 말한다."]


async def test_a_copy_put_back_with_a_new_time_never_revives_what_was_corrected(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    """A plain `cp` reads as the owner's edit. At most it withdraws what the copy
    lacks; the ended line it lists is not read as a rewording of its correction."""
    casual, polite, older = await _corrected(data_dir, tier)
    _owner_writes(data_dir, older.decode())

    curated.rebuild(data_dir, store, owner_edits=True)

    assert "반말로 말한다." not in _in_force(store)
    assert store.entry_by_id(casual)["status"] == "retired"
    row = store.entry_by_id(polite)
    assert (row["status"], row["status_reason"]) == ("retired", curated.HAND_REMOVED)


async def test_a_file_restored_with_its_record_is_healed(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    """data/memory restored as a whole: the file is exactly the one the record names,
    however much newer the mirror is."""
    await tier.add("요체로 말한다.", kind="instruction", origin="owner", now=T0)
    path, record = curated.core_path(data_dir), curated.written_path(data_dir)
    older, older_record = path.read_bytes(), record.read_bytes()
    since = await tier.add("사용자를 '대현 님'으로 부른다.", kind="instruction",
                           origin="owner", now=T0 + timedelta(minutes=1))
    record.write_bytes(older_record)
    path.write_bytes(older)

    curated.rebuild(data_dir, store, owner_edits=True)

    assert store.entry_by_id(since)["status"] == "active"
    assert "사용자를 '대현 님'으로 부른다." in curated.read_core(data_dir).instructions


async def test_a_stale_render_by_another_process_is_healed(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    """A `daemon` command in another process rendered the file from a mirror that
    had not yet seen the resident's save, and wrote it last."""
    await tier.add("요체로 말한다.", kind="instruction", origin="owner", now=T0)
    stale = curated._render_from(store, T0)
    since = await tier.add("사용자를 '대현 님'으로 부른다.", kind="instruction",
                           origin="owner", now=T0 + timedelta(minutes=1))
    curated._write_core(data_dir, stale)  # the other process's write

    curated.rebuild(data_dir, store, owner_edits=True)

    assert store.entry_by_id(since)["status"] == "active"
    assert "사용자를 '대현 님'으로 부른다." in curated.read_core(data_dir).instructions


async def test_a_line_that_did_not_decode_is_never_an_edit(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    first, second = await _two(tier)
    path = curated.core_path(data_dir)
    garbled = path.read_bytes().replace("대현".encode(), b"\xff\xfe")
    path.write_bytes(garbled)
    later = curated.written_path(data_dir).stat().st_mtime + 5
    os.utime(path, (later, later))
    rows = store.conn.execute("SELECT count(*) FROM memory_entries").fetchone()[0]

    curated.rebuild(data_dir, store, owner_edits=True)

    assert store.entry_by_id(second)["status"] == "active"
    assert store.conn.execute("SELECT count(*) FROM memory_entries").fetchone()[0] == rows
    assert curated.UNREADABLE not in path.read_text()
    assert set(_in_force(store)) == {"요체로 말한다.", "사용자를 '대현 님'으로 부른다."}


async def test_without_owner_edits_a_hand_delete_withdraws_nothing(
    data_dir: Path, store: Store, tier: curated.CuratedMemory
) -> None:
    """`daemon reindex` and a standalone voice run: the line comes back instead."""
    _first, second = await _two(tier)
    path = curated.core_path(data_dir)
    _owner_writes(data_dir, "\n".join(
        line for line in path.read_text().splitlines() if "대현 님" not in line) + "\n")

    curated.rebuild(data_dir, store)

    assert store.entry_by_id(second)["status"] == "active"
    assert "사용자를 '대현 님'으로 부른다." in curated.read_core(data_dir).instructions


def test_only_the_residents_boot_reads_a_hand_delete(tmp_path: Path) -> None:
    from daemon.app import DB_FILENAME, _build_io, _restore_curated
    from daemon.config import Settings

    settings = Settings(_env_file=None, data_dir=tmp_path, provider="ollama",
                        # Not a short word: `_build_io` installs a log filter that
                        # redacts the token for the rest of the process.
                        telegram_bot_token="123456:AAHfake-token-value",
                        telegram_allowed_users=[1])

    def seed() -> int:
        own = Store.open(tmp_path / DB_FILENAME)
        try:
            tier = curated.CuratedMemory(tmp_path, own)
            asyncio.run(tier.add("요체로 말한다.", kind="instruction", origin="owner", now=T0))
            return asyncio.run(tier.add("사용자를 '대현 님'으로 부른다.", kind="instruction",
                                        origin="owner", now=T0 + timedelta(minutes=1)))
        finally:
            own.close()

    second = seed()
    path = curated.core_path(tmp_path)
    _owner_writes(tmp_path, "\n".join(
        line for line in path.read_text().splitlines() if "대현 님" not in line) + "\n")
    own = Store.open(tmp_path / DB_FILENAME)
    try:
        _restore_curated(tmp_path, own)  # what run_voice(owns) calls
        assert own.entry_by_id(second)["status"] == "active"
    finally:
        own.close()

    _owner_writes(tmp_path, "\n".join(
        line for line in path.read_text().splitlines() if "대현 님" not in line) + "\n")
    io = _build_io(settings)
    try:
        row = io.store.entry_by_id(second)
        assert (row["status"], row["status_reason"]) == ("retired", curated.HAND_REMOVED)
    finally:
        io.close()

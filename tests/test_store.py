"""The sqlite mirror. Nothing here is allowed to be the only copy of anything."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pytest

from daemon.memory.base import LoggedMessage
from daemon.memory.store import SCHEMA_VERSION, Store


def message(
    content: str,
    *,
    ts: datetime | None = None,
    role: Literal["user", "assistant"] = "user",
) -> LoggedMessage:
    return LoggedMessage(
        ts=ts or datetime(2026, 8, 3, 7, 14, 0, tzinfo=UTC),
        role=role,
        content=content,
        origin="owner" if role == "user" else "agent",
        session_kind="interactive",
        modality="text",
        channel="telegram",
        sender_id="42",
    )


def test_open_applies_schema_and_records_its_version(tmp_path: Path) -> None:
    store = Store.open(tmp_path / "sub" / "daemon.sqlite3")
    try:
        assert store.schema_version() == SCHEMA_VERSION
        assert store.recent() == []
    finally:
        store.close()


def test_apply_schema_is_idempotent(tmp_path: Path) -> None:
    """Same call is the rebuild path, so running it twice must not double up."""
    store = Store.open(tmp_path / "daemon.sqlite3")
    try:
        store.insert_message(message("안녕"), log_file="memory/log/2026-08-03.md")
        store.apply_schema()

        assert store.conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 1
        assert len(store.recent()) == 1
    finally:
        store.close()


def test_insert_keeps_provenance_in_columns(db: sqlite3.Connection) -> None:
    store = Store(db)
    store.insert_message(
        replace(message("음성으로 말했어"), modality="voice", session_kind="voice"),
        log_file="memory/log/2026-08-03.md",
    )

    (row,) = store.recent()
    assert row["origin"] == "owner"
    assert row["session_kind"] == "voice"
    assert row["modality"] == "voice"
    assert row["channel"] == "telegram"
    assert row["sender_id"] == "42"
    assert row["log_file"] == "memory/log/2026-08-03.md"
    assert row["recalled"] == 0


def test_recent_is_oldest_first(db: sqlite3.Connection) -> None:
    store = Store(db)
    for minute in (3, 1, 2):  # inserted out of order on purpose
        store.insert_message(
            message(f"{minute}분", ts=datetime(2026, 8, 3, 7, minute, tzinfo=UTC)),
            log_file="memory/log/2026-08-03.md",
        )

    assert [row["content"] for row in store.recent()] == ["1분", "2분", "3분"]


def test_recent_limit_keeps_the_newest(db: sqlite3.Connection) -> None:
    store = Store(db)
    for minute in range(1, 6):
        store.insert_message(
            message(f"{minute}분", ts=datetime(2026, 8, 3, 7, minute, tzinfo=UTC)),
            log_file="memory/log/2026-08-03.md",
        )

    assert [row["content"] for row in store.recent(limit=2)] == ["4분", "5분"]


def test_messages_sharing_a_second_keep_insertion_order(db: sqlite3.Connection) -> None:
    """Timestamps are second-resolution, so a question and its answer can collide."""
    store = Store(db)
    store.insert_message(message("질문"), log_file="f.md")
    store.insert_message(message("대답", role="assistant"), log_file="f.md")

    assert [row["content"] for row in store.recent()] == ["질문", "대답"]


def test_korean_full_text_search(db: sqlite3.Connection) -> None:
    """FTS5 with unicode61 has no Korean morphology, so it matches whitespace
    tokens and prefixes. That is what M1b recall will be built on, so verify the
    behaviour we actually get rather than assume word-level matching."""
    store = Store(db)
    store.insert_message(message("오늘 저녁에 김치찌개 먹었어"), log_file="f.md")
    store.insert_message(message("어제는 파스타 만들었어", role="assistant"), log_file="f.md")

    def search(query: str) -> list[str]:
        rows = db.execute(
            "SELECT m.content FROM messages_fts f JOIN messages m ON m.id = f.rowid"
            " WHERE messages_fts MATCH ? ORDER BY m.id",
            (query,),
        ).fetchall()
        return [row["content"] for row in rows]

    assert search("김치찌개") == ["오늘 저녁에 김치찌개 먹었어"]
    assert search("파스타") == ["어제는 파스타 만들었어"]
    assert search("김치*") == ["오늘 저녁에 김치찌개 먹었어"]
    assert search("먹었어 OR 만들었어") == [
        "오늘 저녁에 김치찌개 먹었어",
        "어제는 파스타 만들었어",
    ]
    # A substring that is not a token boundary does not match - a known limit of
    # unicode61 on Korean, to be solved with embeddings in M1b, not here.
    assert search("김치찌") == []


def test_bad_provenance_is_rejected_by_the_schema(db: sqlite3.Connection) -> None:
    store = Store(db)
    with pytest.raises(sqlite3.IntegrityError):
        store.insert_message(replace(message("x"), origin="whoever"), log_file="f.md")


def test_enqueue_then_claim_marks_running_and_returns_it(db: sqlite3.Connection) -> None:
    store = Store(db)
    tid = store.enqueue_task(
        request="노션에 페이지 만들어줘",
        origin="owner",
        channel="voice",
        sender_id=None,
    )
    assert tid > 0
    row = store.claim_next_queued()
    assert row is not None
    assert row["id"] == tid
    assert row["request"] == "노션에 페이지 만들어줘"
    assert row["status"] == "running"
    # Only one queued row existed, so the next claim finds nothing.
    assert store.claim_next_queued() is None


def test_mark_done_records_the_result(db: sqlite3.Connection) -> None:
    store = Store(db)
    tid = store.enqueue_task(request="r", origin="owner", channel="voice", sender_id=None)
    store.claim_next_queued()
    store.mark_task_done(tid, "만들었어요")
    (row,) = [r for r in store.pending_tasks()] or [None]
    assert row is None  # a done task is not pending
    done = store.conn.execute(
        "SELECT status, result FROM delegated_tasks WHERE id=?", (tid,)
    ).fetchone()
    assert done["status"] == "done"
    assert done["result"] == "만들었어요"


def test_mark_failed_records_the_error(db: sqlite3.Connection) -> None:
    store = Store(db)
    tid = store.enqueue_task(request="r", origin="owner", channel="voice", sender_id=None)
    store.claim_next_queued()
    store.mark_task_failed(tid, "notion 400")
    row = store.conn.execute(
        "SELECT status, error FROM delegated_tasks WHERE id=?", (tid,)
    ).fetchone()
    assert row["status"] == "failed"
    assert row["error"] == "notion 400"


def test_pending_reports_queued_and_running_left_by_a_restart(
    db: sqlite3.Connection,
) -> None:
    store = Store(db)
    a = store.enqueue_task(request="a", origin="owner", channel="voice", sender_id=None)
    b = store.enqueue_task(request="b", origin="owner", channel="voice", sender_id=None)
    store.claim_next_queued()  # a -> running
    pending = store.pending_tasks()
    assert [r["id"] for r in pending] == [a, b]
    assert {r["status"] for r in pending} == {"running", "queued"}


# --- tool calls, by the local day ------------------------------------------


def _tool_call(store: Store, tool: str, ts: datetime, *, ok: bool = True) -> None:
    store.record_tool_call(
        tool=tool,
        arguments="{}",
        preview=f"{tool} ...",
        verdict="allow",
        mode="full",
        reason="",
        origin="owner",
        channel="telegram",
        sender_id="1",
        ran=True,
        ok=ok,
        output_excerpt="발표는 목요일",
        now=ts,
    )


def test_a_tool_call_belongs_to_the_local_day_not_the_utc_one(
    db: sqlite3.Connection, seoul: None
) -> None:
    """`tool_calls` carries only a UTC `ts`, and reflection reads days that were
    split locally. 23:00Z is already tomorrow morning in Seoul, so a BETWEEN over
    `ts` would hand that call to the wrong night - the same nine-hour shift
    `messages_for_day` refuses by filtering on `log_file` instead.
    """
    store = Store(db)
    _tool_call(store, "read_page", datetime(2026, 8, 3, 23, 0, tzinfo=UTC))
    _tool_call(store, "fetch_page", datetime(2026, 8, 3, 1, 0, tzinfo=UTC))

    third = [row["tool"] for row in store.tool_calls_for_day("2026-08-03")]
    fourth = [row["tool"] for row in store.tool_calls_for_day("2026-08-04")]

    assert third == ["fetch_page"]
    assert fourth == ["read_page"]


def test_owner_id_names_the_approved_owner(tmp_path):
    """Who an unaddressed message is *for*. `has_owner` answers whether onboarding
    happened; nothing answered who it happened with, so a paired install had an owner
    it could not address."""
    from datetime import timedelta

    from daemon.clock import now
    from daemon.memory.store import Store

    stamp = now()
    store = Store.open(tmp_path / "daemon.sqlite3")
    try:
        assert store.owner_id("telegram") is None
        store.create_pairing(
            channel="telegram",
            sender_id="8675309",
            code="ABCD",
            created_at=stamp,
            expires_at=stamp + timedelta(hours=1),
        )
        assert store.owner_id("telegram") is None, "pending is not approved"
        store.approve_pairing(channel="telegram", sender_id="8675309", approved_at=now())
        assert store.owner_id("telegram") == "8675309"
        assert store.owner_id("slack") is None, "another channel's owner is not this one's"
    finally:
        store.close()


def test_a_v7_database_gains_the_topic_kind_without_losing_its_candidates(
    tmp_path: Path,
) -> None:
    """The CHECK on `proactive_candidates.kind` lists its kinds by name, and SQLite
    cannot alter a CHECK in place - the table has to be rebuilt. A rebuild that
    forgets to copy is indistinguishable from a working migration until someone
    looks for a candidate that is no longer there, so this asserts the old row
    survives, not merely that the new kind inserts."""
    path = tmp_path / "old.sqlite3"
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL) STRICT;
        INSERT INTO schema_version (version, applied_at) VALUES (7, '2026-08-01T00:00:00Z');
        CREATE TABLE proactive_candidates (
            id INTEGER PRIMARY KEY,
            kind TEXT NOT NULL CHECK (kind IN
                ('open_loop','emotional','silence','pattern_time','association')),
            reason TEXT NOT NULL,
            payload TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(payload)),
            created_at TEXT NOT NULL,
            due_at TEXT, expires_at TEXT,
            state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN (
                'pending', 'armed', 'fired', 'done', 'cancelled', 'expired'
            )),
            fire_count INTEGER NOT NULL DEFAULT 0,
            fire_budget INTEGER NOT NULL DEFAULT 1,
            cooldown_secs INTEGER NOT NULL DEFAULT 86400,
            last_fired_at TEXT
        ) STRICT;
        INSERT INTO proactive_candidates (kind, reason, created_at)
            VALUES ('open_loop', '08월 01일에 시험 이야기를 했다', '2026-08-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    store = Store.open(path)
    assert store.schema_version() == SCHEMA_VERSION

    kept = store.conn.execute(
        "SELECT kind, reason FROM proactive_candidates"
    ).fetchall()
    assert [(r["kind"], r["reason"]) for r in kept] == [
        ("open_loop", "08월 01일에 시험 이야기를 했다")
    ], "the rebuild dropped the rows it was supposed to carry over"

    for kind, reason in (
        ("topic", "Sendbird 이야기를 한 지 12일 됐다"),
        # v9 (docs/adr/0021). A v7 file reaches the current shape in ONE rebuild -
        # `_migrate`'s condition is `found < 9` and its DDL is the current table -
        # so this asserts the single rebuild admitted both widenings, not just the
        # older one it was originally written for.
        ("calendar", "25분 뒤에 유저의 캘린더에 적힌 일정이 하나 시작된다"),
    ):
        store.conn.execute(
            "INSERT INTO proactive_candidates (kind, reason, created_at) VALUES (?, ?, ?)",
            (kind, reason, "2026-09-01T00:00:00Z"),
        )
    store.conn.commit()


def test_a_v8_database_gains_the_calendar_kind_without_losing_its_candidates(
    tmp_path: Path,
) -> None:
    """The live install is at v8, so this is the migration that actually runs on
    the owner's machine - the v7 case above is the older path kept working.

    Same reasoning as that test: a rebuild that forgets to copy looks exactly like
    a working migration until someone goes looking for a candidate that is not
    there, so the surviving row is asserted rather than only the new insert.
    """
    path = tmp_path / "v8.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL) STRICT;
        INSERT INTO schema_version (version, applied_at) VALUES (8, '2026-08-26T00:00:00Z');
        CREATE TABLE proactive_candidates (
            id INTEGER PRIMARY KEY,
            kind TEXT NOT NULL CHECK (kind IN
                ('open_loop','emotional','silence','pattern_time','association','topic')),
            reason TEXT NOT NULL,
            payload TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(payload)),
            created_at TEXT NOT NULL,
            due_at TEXT, expires_at TEXT,
            state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN (
                'pending', 'armed', 'fired', 'done', 'cancelled', 'expired'
            )),
            fire_count INTEGER NOT NULL DEFAULT 0,
            fire_budget INTEGER NOT NULL DEFAULT 1,
            cooldown_secs INTEGER NOT NULL DEFAULT 86400,
            last_fired_at TEXT
        ) STRICT;
        INSERT INTO proactive_candidates (kind, reason, created_at)
            VALUES ('topic', 'Sendbird 이야기를 한 지 12일 됐다', '2026-08-26T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    store = Store.open(path)
    assert store.schema_version() == SCHEMA_VERSION

    kept = store.conn.execute("SELECT kind, reason FROM proactive_candidates").fetchall()
    assert [(r["kind"], r["reason"]) for r in kept] == [
        ("topic", "Sendbird 이야기를 한 지 12일 됐다")
    ], "the rebuild dropped the rows it was supposed to carry over"

    store.conn.execute(
        "INSERT INTO proactive_candidates (kind, reason, created_at) VALUES (?, ?, ?)",
        ("calendar", "25분 뒤에 일정이 하나 시작된다", "2026-09-01T00:00:00Z"),
    )
    store.conn.commit()


def test_an_interrupted_v8_migration_leaves_the_original_table_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The create-copy-drop-rename in `_migrate` is only as crash-safe as its
    comment claims if the four statements run in one real transaction.
    `sqlite3.Connection.executescript` does not provide that - it issues an
    implicit COMMIT up front and each statement lands as it runs - so this
    interrupts the migration between DROP and RENAME (the worst point: the old
    table is already gone) and asserts a *fresh* connection, opened after the
    interruption the way a restart would, still sees the original table and its
    row rather than an empty rebuilt table or an orphaned `_v8` copy nothing
    reads."""
    path = tmp_path / "old.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL) STRICT;
        INSERT INTO schema_version (version, applied_at) VALUES (7, '2026-08-01T00:00:00Z');
        CREATE TABLE proactive_candidates (
            id INTEGER PRIMARY KEY,
            kind TEXT NOT NULL CHECK (kind IN
                ('open_loop','emotional','silence','pattern_time','association')),
            reason TEXT NOT NULL,
            payload TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(payload)),
            created_at TEXT NOT NULL,
            due_at TEXT, expires_at TEXT,
            state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN (
                'pending', 'armed', 'fired', 'done', 'cancelled', 'expired'
            )),
            fire_count INTEGER NOT NULL DEFAULT 0,
            fire_budget INTEGER NOT NULL DEFAULT 1,
            cooldown_secs INTEGER NOT NULL DEFAULT 86400,
            last_fired_at TEXT
        ) STRICT;
        INSERT INTO proactive_candidates (kind, reason, created_at)
            VALUES ('open_loop', '08월 01일에 시험 이야기를 했다', '2026-08-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    # sqlite3.Connection is a C-level type - it cannot take a monkeypatched
    # attribute directly ("immutable type"). A subclass can override the method,
    # and sqlite3.connect(..., factory=...) is the documented way to get one back
    # from Store.open, which calls plain sqlite3.connect(path) and does not know
    # about the substitution.
    class ExplodingConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if isinstance(sql, str) and "RENAME TO proactive_candidates" in sql:
                raise RuntimeError("simulated crash between DROP and RENAME")
            return super().execute(sql, *args, **kwargs)

    real_connect = sqlite3.connect

    def connect_with_exploding_execute(*args, **kwargs):
        kwargs.setdefault("factory", ExplodingConnection)
        return real_connect(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(sqlite3, "connect", connect_with_exploding_execute)
        with pytest.raises(RuntimeError, match="simulated crash"):
            Store.open(path)

    # Unpatched, as a restart's first connection would be. If the rebuild were
    # not atomic, this would see either no proactive_candidates at all (schema.sql
    # would then recreate it empty) or an orphaned proactive_candidates_v9 holding
    # the row nothing reads again.
    conn2 = sqlite3.connect(path)
    conn2.row_factory = sqlite3.Row
    tables = {
        r["name"]
        for r in conn2.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert "proactive_candidates" in tables
    assert "proactive_candidates_v9" not in tables

    rows = conn2.execute("SELECT kind, reason FROM proactive_candidates").fetchall()
    assert [(r["kind"], r["reason"]) for r in rows] == [
        ("open_loop", "08월 01일에 시험 이야기를 했다")
    ], "the interrupted rebuild lost or orphaned the original row"

    version = conn2.execute("SELECT version FROM schema_version").fetchone()["version"]
    assert version == 7, (
        "the crash happened before _migrate's own commit; a real restart must see "
        "found=7 and retry the rebuild, not believe the new version already landed"
    )
    conn2.close()


@pytest.mark.parametrize("write", ["message", "start", "finish"])
def test_a_write_that_met_a_lock_does_not_poison_the_connection(
    tmp_path: Path, write: str
) -> None:
    """A failed INSERT leaves sqlite inside the transaction it had opened. The next read
    pinned that snapshot, so once anyone else had committed every later write failed as
    "database is locked", with nothing holding a lock, until a restart."""
    path = tmp_path / "daemon.sqlite3"
    store = Store.open(path)
    other = sqlite3.connect(path)

    def start() -> int:
        return store.record_tool_call(
            tool="t", arguments="{}", preview="t", verdict="allow", mode="full", reason="",
            origin="owner", channel="cli", sender_id=None, ran=True,
        )

    row = start()
    writes = {
        "message": lambda: store.insert_message(message("x"), log_file="memory/log/a.md"),
        "start": start,
        "finish": lambda: store.finish_tool_call(row, ok=True, output_excerpt="", elapsed_ms=1),
    }
    try:
        other.execute("BEGIN IMMEDIATE")
        other.execute("UPDATE tool_calls SET reason = 'theirs'")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            writes[write]()
        store.recent_tool_calls()
        other.commit()

        for again in writes.values():
            again()
        assert store.recent_tool_calls()[-1]["ok"] == 1
    finally:
        other.close()
        store.close()


# --- v10: facts that know their age (docs/adr/0022, design 2) ---------------

FACT_NOW = datetime(2026, 9, 2, 3, 0, 0, tzinfo=UTC)  # 9/2 12:00 in Seoul


def _fact(store: Store, body: str, **extra: object) -> int:
    defaults: dict[str, object] = dict(
        importance=5,
        trigger_phrases=(),
        origin="agent",
        session_kind="reflection",
        modality="text",
        now=FACT_NOW,
    )
    return store.insert_entry(body=body, **{**defaults, **extra})  # type: ignore[arg-type]


def _entry(store: Store, entry_id: int) -> sqlite3.Row:
    return store.conn.execute("SELECT * FROM memory_entries WHERE id = ?", (entry_id,)).fetchone()


def _pin_today(monkeypatch: pytest.MonkeyPatch, moment: datetime) -> None:
    monkeypatch.setattr("daemon.clock.now", lambda: moment)


def test_a_fact_carries_its_kind_dates_evidence_and_source(db: sqlite3.Connection) -> None:
    store = Store(db)
    message_id = store.insert_message(message("나 이직 준비해"), log_file="memory/log/x.md")

    entry_id = _fact(
        store,
        "이직을 준비 중이다",
        kind="state",
        observed_at=FACT_NOW,
        evidence=[message_id],
        source="owner_correction",
        valid_until="2026-12-31",
    )

    row = _entry(store, entry_id)
    assert row["kind"] == "state"
    assert row["observed_at"] == "2026-09-02T03:00:00Z"
    assert row["last_confirmed_at"] == row["observed_at"], "the first message also confirms"
    assert row["evidence"] == f"[{message_id}]"
    assert row["source"] == "owner_correction"
    assert row["valid_until"] == "2026-12-31"


def test_a_fact_without_the_new_arguments_is_an_unconfirmed_conversation_fact(
    db: sqlite3.Connection,
) -> None:
    """Every pre-v10 caller, and `curated.rebuild`: no kind and no dates is a real
    state of the row, not an error."""
    store = Store(db)
    row = _entry(store, _fact(store, "연희동에 산다"))
    assert (row["kind"], row["observed_at"], row["last_confirmed_at"]) == (None, None, None)
    assert (row["evidence"], row["source"], row["valid_until"]) == ("[]", "conversation", None)


def test_a_kind_outside_the_vocabulary_is_refused_and_nothing_is_retired(
    db: sqlite3.Connection,
) -> None:
    """'event' is deliberately not a kind. The refusal must also undo the retire
    that ran before the insert, or the old fact is gone with nothing in its place."""
    store = Store(db)
    old = _fact(store, "여자친구가 있다", supersession_key="relationship")
    with pytest.raises(sqlite3.IntegrityError):
        _fact(store, "어제 회의를 했다", kind="event", supersession_key="relationship")
    assert _entry(store, old)["status"] == "active"


def test_supersession_records_why_the_old_fact_ended(db: sqlite3.Connection) -> None:
    store = Store(db)
    old = _fact(store, "이직 준비 중")
    new = _fact(store, "퇴사 후 휴식 중", supersedes=old)

    row = _entry(store, old)
    assert (row["status"], row["status_reason"], row["superseded_by"]) == (
        "retired",
        "superseded",
        new,
    )


def test_expire_due_moves_past_valid_until(
    db: sqlite3.Connection, seoul: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(db)
    past = _fact(store, "9월 1일에 제주행 비행기를 탄다", valid_until="2026-09-01")
    today = _fact(store, "9월 2일이 마감이다", valid_until="2026-09-02")
    later = _fact(store, "10월에 이사한다", valid_until="2026-10-15")
    undated = _fact(store, "강아지 이름은 키위")
    _pin_today(monkeypatch, FACT_NOW)

    assert store.expire_due("2026-09-02") == [past]

    row = _entry(store, past)
    assert (row["status"], row["status_reason"], row["status_by"]) == (
        "expired",
        "valid_until",
        "expiry",
    )
    assert row["updated_at"] == "2026-09-02T03:00:00Z", "when it ended, for the history date"
    # A deadline that is today is still true today.
    assert {_entry(store, i)["status"] for i in (today, later, undated)} == {"active"}
    assert store.expire_due("2026-09-02") == [], "running it twice does nothing more"


def test_expire_due_can_leave_the_commit_to_the_caller(
    db: sqlite3.Connection, tmp_path: Path, seoul: None
) -> None:
    """`commit=False` is how `curated` writes core.md before the mirror is durable."""
    store = Store(db)
    past = _fact(store, "어제 끝난 일", valid_until="2026-09-01")

    assert store.expire_due("2026-09-02", commit=False) == [past]

    other = sqlite3.connect(tmp_path / "daemon.sqlite3")
    try:
        seen = other.execute("SELECT status FROM memory_entries WHERE id = ?", (past,)).fetchone()
    finally:
        other.close()
    assert seen[0] == "active", "another connection must not see it before the commit"
    store.conn.rollback()
    assert _entry(store, past)["status"] == "active"


def test_past_valid_until_is_not_injected_before_expire_due_runs(
    db: sqlite3.Connection, seoul: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review Focus 3. The daemon was down when the date passed and nothing has
    expired the row yet - the read that reaches the model must not wait for it."""
    store = Store(db)
    flight = _fact(store, "9월 1일에 제주행 비행기를 탄다", valid_until="2026-09-01")
    _fact(store, "9월 2일이 마감이다", valid_until="2026-09-02")
    _fact(store, "강아지 이름은 키위")
    _pin_today(monkeypatch, FACT_NOW)

    assert _entry(store, flight)["status"] == "active", "expire_due has not run"
    assert sorted(row["body"] for row in store.active_entries()) == [
        "9월 2일이 마감이다",
        "강아지 이름은 키위",
    ]


def test_the_local_day_decides_what_is_past_not_the_utc_one(
    db: sqlite3.Connection, seoul: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`valid_until` is a local date. At 00:30 in Seoul on the 3rd it is still the
    2nd in UTC, and a UTC comparison would keep offering yesterday's deadline."""
    store = Store(db)
    _fact(store, "9월 2일이 마감이다", valid_until="2026-09-02")
    _pin_today(monkeypatch, datetime(2026, 9, 2, 15, 30, tzinfo=UTC))
    assert store.active_entries() == []


def test_set_entry_status_retires_and_says_who_and_why(db: sqlite3.Connection) -> None:
    store = Store(db)
    entry_id = _fact(store, "이직 준비 중")

    assert store.set_entry_status(
        entry_id, "retired", when=FACT_NOW, reason="owner said it ended", by="owner"
    )

    row = _entry(store, entry_id)
    assert (row["status"], row["status_reason"], row["status_by"]) == (
        "retired",
        "owner said it ended",
        "owner",
    )
    assert row["superseded_by"] is None, "retired with no successor is a real state"
    assert store.active_entries() == []
    assert [r["id"] for r in store.history_entries()] == [entry_id]


def test_set_entry_status_is_false_for_a_missing_row_or_no_change(
    db: sqlite3.Connection,
) -> None:
    store = Store(db)
    entry_id = _fact(store, "이직 준비 중")
    args = dict(when=FACT_NOW, reason="r", by="owner")

    assert store.set_entry_status(999, "retired", **args) is False  # type: ignore[arg-type]
    assert store.set_entry_status(entry_id, "active", **args) is False  # type: ignore[arg-type]
    assert store.set_entry_status(entry_id, "expired", **args) is True  # type: ignore[arg-type]
    assert store.set_entry_status(entry_id, "expired", **args) is False  # type: ignore[arg-type]
    assert _entry(store, entry_id)["status"] == "expired"


def test_restoring_a_fact_clears_what_would_contradict_it(
    db: sqlite3.Connection, seoul: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restored row must not still point at a replacement, and a hard end that
    already passed must not have `expire_due` take it straight back out."""
    store = Store(db)
    old = _fact(store, "이직 준비 중")
    _fact(store, "퇴사 후 휴식 중", supersedes=old)
    flight = _fact(store, "제주행 비행기", valid_until="2026-09-01")
    future = _fact(store, "10월에 이사한다", valid_until="2026-10-15")
    _pin_today(monkeypatch, FACT_NOW)
    store.expire_due("2026-09-02")
    store.set_entry_status(future, "retired", when=FACT_NOW, reason="r", by="owner")

    for entry_id in (old, flight, future):
        assert store.set_entry_status(
            entry_id, "active", when=FACT_NOW, reason="still true", by="owner"
        )

    assert _entry(store, old)["superseded_by"] is None
    assert _entry(store, flight)["valid_until"] is None
    assert _entry(store, future)["valid_until"] == "2026-10-15", "a future end is kept"
    assert store.expire_due("2026-09-02") == []
    assert len(store.active_entries()) == 4


def test_restoring_into_a_key_another_fact_holds_is_refused(db: sqlite3.Connection) -> None:
    """Two active facts for one key is the contradiction the unique index refuses.
    Which of them is true is not the store's to decide."""
    store = Store(db)
    old = _fact(store, "여자친구가 있다", supersession_key="relationship")
    new = _fact(store, "여자친구가 없다", supersession_key="relationship")

    with pytest.raises(sqlite3.IntegrityError):
        store.set_entry_status(old, "active", when=FACT_NOW, reason="r", by="owner")

    assert not store.conn.in_transaction
    assert [row["id"] for row in store.active_entries()] == [new]
    assert _entry(store, old)["status"] == "retired"


def test_confirm_entry_appends_evidence_once_and_moves_the_confirmed_date(
    db: sqlite3.Connection,
) -> None:
    store = Store(db)
    entry_id = _fact(store, "이직 준비 중", kind="state", observed_at=FACT_NOW, evidence=[3])
    before = _entry(store, entry_id)["updated_at"]
    later = datetime(2026, 9, 20, 3, 0, tzinfo=UTC)

    store.confirm_entry(entry_id, 7, later)
    store.confirm_entry(entry_id, 7, later)
    store.confirm_entry(999, 7, later)  # an unknown fact is not an error

    row = _entry(store, entry_id)
    assert row["evidence"] == "[3, 7]"
    assert row["last_confirmed_at"] == "2026-09-20T03:00:00Z"
    assert row["observed_at"] == "2026-09-02T03:00:00Z"
    assert row["updated_at"] == before, "being repeated does not reorder the injection"


def test_confirm_entry_can_leave_the_commit_to_the_caller(db: sqlite3.Connection) -> None:
    store = Store(db)
    entry_id = _fact(store, "이직 준비 중", kind="state", observed_at=FACT_NOW)

    store.confirm_entry(entry_id, 7, FACT_NOW, commit=False)

    assert store.conn.in_transaction
    store.conn.rollback()
    assert _entry(store, entry_id)["evidence"] == "[]"


def test_active_entries_can_be_asked_about_a_given_day(
    db: sqlite3.Connection, seoul: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(db)
    _fact(store, "제주행 비행기", valid_until="2026-09-10")
    _pin_today(monkeypatch, datetime(2026, 9, 20, 3, 0, tzinfo=UTC))

    assert store.active_entries() == []
    assert [row["body"] for row in store.active_entries(today="2026-09-02")] == ["제주행 비행기"]


def test_history_is_retired_and_expired_newest_ending_first(db: sqlite3.Connection) -> None:
    store = Store(db)
    first = _fact(store, "먼저 끝난 것")
    second = _fact(store, "나중에 끝난 것")
    _fact(store, "아직 참인 것")
    store.set_entry_status(first, "retired", when=FACT_NOW, reason="r", by="owner")
    store.set_entry_status(
        second, "expired", when=datetime(2026, 9, 5, tzinfo=UTC), reason="r", by="consolidation"
    )

    assert [row["id"] for row in store.history_entries()] == [second, first]
    assert [row["id"] for row in store.history_entries(limit=1)] == [second]

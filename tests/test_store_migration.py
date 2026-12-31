"""Schema v9 -> v10 (docs/adr/0022).

v10 is the first migration that rebuilds a table holding what the owner said
about themselves. `proactive_candidates` (v8, v9) was regenerable work-in-flight;
`memory_entries` carries `importance`, `supersession_key` and the retirement
chain, none of which `daemon reindex` can restore from `core.md`. So every test
here asserts on rows that were there *before*, not merely that the new columns
accept a value: a rebuild that forgets to copy is indistinguishable from a
working one until someone looks for a fact that is gone.

The v9 file is built from `tests/fixtures/schema_v9.sql`, a frozen copy of the
real v9 contract, rather than from an abridged CREATE TABLE written here - an
abridged table would migrate cleanly while the real one, with its FTS triggers
and partial unique index, did not.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from daemon.memory.store import SCHEMA_VERSION, Store

SCHEMA_V9 = Path(__file__).parent / "fixtures" / "schema_v9.sql"
SCHEMA_V10 = Path(__file__).parent / "fixtures" / "schema_v10.sql"

LOG = "memory/log/2026-08-03.md"


def v9_database(path: Path) -> None:
    """A v9 file with something in every table v10 touches.

    Three curated facts, one of them retired into another: `superseded_by` is the
    pointer a careless rebuild loses (copying without `id` renumbers the rows and
    the pointer then names a different fact).
    """
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA_V9.read_text(encoding="utf-8"))
    conn.execute(
        "INSERT INTO schema_version (version, applied_at) VALUES (9, '2026-09-01T00:00:00Z')"
    )
    seed(conn)
    conn.commit()
    conn.close()


def open_seeded(tmp_path: Path, *, migrated: bool) -> Store:
    """The same rows behind a v10 store that either started life as v9 or did not.

    schema.sql and `_migrate_v10` are two copies of one contract, so a constraint
    test that runs against only one of them proves half of it.
    """
    path = tmp_path / "daemon.sqlite3"
    if migrated:
        v9_database(path)
        return Store.open(path)
    store = Store.open(path)
    seed(store.conn)
    store.conn.commit()
    return store


BOTH = pytest.mark.parametrize("migrated", [False, True], ids=["fresh", "migrated"])


def seed(conn: sqlite3.Connection) -> None:
    """v9 columns only, so the same rows go into a v9 file or a fresh v10 one."""
    conn.executemany(
        "INSERT INTO messages (id, ts, role, content, origin, session_kind, modality, "
        "channel, sender_id, log_file) VALUES (?, ?, ?, ?, ?, ?, ?, 'telegram', '42', ?)",
        [
            (1, "2026-08-03T07:14:00Z", "user", "우리 강아지 이름은 키위야", "owner",
             "interactive", "text", LOG),
            (2, "2026-08-03T07:14:05Z", "assistant", "키위, 귀여운 이름이네요", "agent",
             "interactive", "text", LOG),
            (3, "2026-08-03T09:00:00Z", "user", "요즘 이직을 준비하고 있어", "owner",
             "voice", "voice", LOG),
        ],
    )
    conn.executemany(
        "INSERT INTO memory_entries (id, body, importance, trigger_phrases, origin, "
        "session_kind, modality, created_at, updated_at, supersession_key, status, "
        "superseded_by, source_file, source_anchor) "
        "VALUES (?, ?, ?, ?, 'agent', 'reflection', 'text', ?, ?, ?, ?, ?, ?, ?)",
        [
            # ids are deliberately not 1..3: a rebuild that lets sqlite assign
            # them would land on 1, 2, 3 and still pass a count check.
            (5, "사용자의 이름은 김대현이다", 9, '["이름"]', "2026-08-04T00:00:00Z",
             "2026-08-10T00:00:00Z", "user_name", "active", None, "memory/core.md", "a5"),
            (2, "사용자는 개발자이다", 6, "[]", "2026-08-03T00:00:00Z",
             "2026-08-10T00:00:00Z", "user_job", "retired", 5, "memory/core.md", "a2"),
            (7, "강아지 키위를 키운다", 7, '["키위", "강아지"]', "2026-08-05T00:00:00Z",
             "2026-08-05T00:00:00Z", None, "active", None, None, None),
        ],
    )
    conn.executemany(
        "INSERT INTO entities (id, name, kind, file, created_at, updated_at, mention_count) "
        "VALUES (?, ?, ?, ?, '2026-08-03T00:00:00Z', '2026-08-03T00:00:00Z', ?)",
        [
            (1, "Kiwi", "person", "memory/entities/Kiwi.md", 4),
            (2, "UJET", "organization", "memory/entities/UJET.md", 2),
        ],
    )
    conn.execute("INSERT INTO entity_links (src_id, dst_id) VALUES (1, 2)")


COUNTED = ("messages", "memory_entries", "entities", "entity_links")


def counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in COUNTED}


def shape(conn: sqlite3.Connection, table: str) -> list[tuple]:
    """Columns as sqlite reports them, in order: (name, type, notnull, default)."""
    return [
        (r[1], r[2], r[3], r[4]) for r in conn.execute(f"PRAGMA table_info({table})")
    ]


def test_fresh_db_is_v12(tmp_path: Path) -> None:
    store = Store.open(tmp_path / "daemon.sqlite3")
    try:
        assert SCHEMA_VERSION == 12
        assert store.schema_version() == 12
        columns = {
            table: {r["name"] for r in store.conn.execute(f"PRAGMA table_info({table})")}
            for table in (
                "messages", "memory_entries", "entities", "persona_rules",
                "proactive_utterances", "actions",
            )
        }
        assert "session_id" in columns["messages"]
        assert {
            "route", "session_id", "evidence_actions", "quote", "no_mention", "replaces",
        } <= columns["memory_entries"]
        assert {
            "tool", "arguments", "result", "ok", "outside", "session_id", "session_kind",
            "modality", "channel", "log_file", "reindexed",
        } <= columns["actions"]
        assert {"scope", "origin"} <= columns["persona_rules"]
        assert {
            "outcome", "reply_latency_s", "grounds", "observed",
        } <= columns["proactive_utterances"]
        assert {"quality", "quality_reason", "quality_by"} <= columns["messages"]
        assert {
            "kind", "observed_at", "last_confirmed_at", "valid_until", "evidence",
            "source", "status_reason", "status_by",
        } <= columns["memory_entries"]
        assert {"merged_into", "aliases"} <= columns["entities"]
    finally:
        store.close()


def test_v9_file_migrates_to_v10_keeping_every_row(tmp_path: Path) -> None:
    path = tmp_path / "v9.sqlite3"
    v9_database(path)
    before_conn = sqlite3.connect(path)
    before = counts(before_conn)
    before_conn.close()
    assert before == {"messages": 3, "memory_entries": 3, "entities": 2, "entity_links": 1}

    store = Store.open(path)
    try:
        assert store.schema_version() == SCHEMA_VERSION
        assert counts(store.conn) == before

        # Every old column of every old fact, by id - not just how many there are.
        facts = {
            r["id"]: dict(r)
            for r in store.conn.execute("SELECT * FROM memory_entries ORDER BY id")
        }
        assert sorted(facts) == [2, 5, 7]
        assert facts[2]["status"] == "retired"
        assert facts[2]["superseded_by"] == 5, "the retirement chain lost its pointer"
        assert facts[5]["body"] == "사용자의 이름은 김대현이다"
        assert facts[5]["importance"] == 9, "importance cannot be rebuilt from core.md"
        assert facts[5]["supersession_key"] == "user_name"
        assert facts[5]["trigger_phrases"] == '["이름"]'
        assert facts[5]["created_at"] == "2026-08-04T00:00:00Z"
        assert facts[5]["updated_at"] == "2026-08-10T00:00:00Z"
        assert facts[5]["source_file"] == "memory/core.md"
        assert facts[5]["source_anchor"] == "a5"
        assert facts[7]["trigger_phrases"] == '["키위", "강아지"]'

        # New columns at their defaults: nothing is guessed during the migration.
        # Dating and kinding existing facts is the cleanup command's job (it has
        # to look for evidence), not something a schema bump may invent.
        for fact in facts.values():
            assert fact["kind"] is None
            assert fact["observed_at"] is None
            assert fact["last_confirmed_at"] is None
            assert fact["valid_until"] is None
            assert fact["evidence"] == "[]"
            assert fact["source"] == "conversation"
            assert fact["status_reason"] is None
            assert fact["status_by"] is None

        messages = store.conn.execute("SELECT * FROM messages ORDER BY id").fetchall()
        assert [m["content"] for m in messages] == [
            "우리 강아지 이름은 키위야",
            "키위, 귀여운 이름이네요",
            "요즘 이직을 준비하고 있어",
        ]
        assert [m["modality"] for m in messages] == ["text", "text", "voice"]
        for m in messages:
            assert m["quality"] == "ok"
            assert m["quality_reason"] is None
            assert m["quality_by"] == "classifier"

        entities = store.conn.execute("SELECT * FROM entities ORDER BY id").fetchall()
        assert [(e["name"], e["kind"], e["mention_count"]) for e in entities] == [
            ("Kiwi", "person", 4),
            ("UJET", "organization", 2),
        ]
        for e in entities:
            assert e["merged_into"] is None
            assert e["aliases"] == "[]"

        # FTS is an external-content index keyed by rowid. The rebuild keeps the
        # ids, so the existing index still points at the right bodies...
        hit = store.conn.execute(
            "SELECT rowid FROM memory_fts WHERE memory_fts MATCH '김대현이다'"
        ).fetchall()
        assert [r["rowid"] for r in hit] == [5]
        hit = store.conn.execute(
            "SELECT rowid FROM messages_fts WHERE messages_fts MATCH '이직을'"
        ).fetchall()
        assert [r["rowid"] for r in hit] == [3]
        # ...and sqlite's own check agrees the index matches the rebuilt table.
        store.conn.execute(
            "INSERT INTO memory_fts (memory_fts, rank) VALUES ('integrity-check', 1)"
        )

        # DROP TABLE takes the table's triggers with it. Without them a fact
        # written after the migration is stored and never findable.
        store.conn.execute(
            "INSERT INTO memory_entries (body, origin, session_kind, created_at, updated_at) "
            "VALUES ('주말마다 한강에서 러닝을 한다', 'agent', 'reflection', "
            "'2026-09-02T00:00:00Z', '2026-09-02T00:00:00Z')"
        )
        hit = store.conn.execute(
            "SELECT rowid FROM memory_fts WHERE memory_fts MATCH '한강에서'"
        ).fetchall()
        assert len(hit) == 1, "the insert trigger did not survive the rebuild"
        store.conn.execute(
            "UPDATE memory_entries SET body = '주말마다 탄천에서 러닝을 한다' WHERE id = ?",
            (hit[0]["rowid"],),
        )
        assert not store.conn.execute(
            "SELECT 1 FROM memory_fts WHERE memory_fts MATCH '한강에서'"
        ).fetchall(), "the update trigger did not survive the rebuild"
        assert store.conn.execute(
            "SELECT 1 FROM memory_fts WHERE memory_fts MATCH '탄천에서'"
        ).fetchall()

        names = {
            r["name"]
            for r in store.conn.execute(
                "SELECT name FROM sqlite_master WHERE tbl_name = 'memory_entries'"
            )
        }
        assert {
            "idx_memory_active", "idx_memory_supersession",
            "memory_ai", "memory_ad", "memory_au",
        } <= names
        assert not store.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'memory_entries_v10'"
        ).fetchall()

        # The partial unique index is what keeps one active fact per key.
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute(
                "INSERT INTO memory_entries (body, origin, session_kind, created_at, "
                "updated_at, supersession_key) VALUES ('이름은 김대현', 'agent', "
                "'reflection', '2026-09-02T00:00:00Z', '2026-09-02T00:00:00Z', 'user_name')"
            )
        # ...and the self-reference is still a real foreign key.
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute("UPDATE memory_entries SET superseded_by = 999 WHERE id = 7")
        assert store.conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        store.close()


def test_a_migrated_file_has_the_shape_of_a_fresh_one(tmp_path: Path) -> None:
    """The v10 DDL is written twice - schema.sql for a new file, `_migrate` for an
    old one - and nothing but this stops the two drifting. Column *order* is part
    of it: `ALTER TABLE ADD COLUMN` appends, so schema.sql has to list the added
    `messages` and `entities` columns last or the same SELECT * means two things."""
    old = tmp_path / "v9.sqlite3"
    v9_database(old)
    migrated = Store.open(old)
    fresh = Store.open(tmp_path / "fresh.sqlite3")
    try:
        for table in (
            "messages", "memory_entries", "entities", "persona_rules", "proactive_utterances",
        ):
            assert shape(migrated.conn, table) == shape(fresh.conn, table), table
    finally:
        migrated.close()
        fresh.close()


@BOTH
def test_status_accepts_expired_after_migration(tmp_path: Path, migrated: bool) -> None:
    store = open_seeded(tmp_path, migrated=migrated)
    try:
        store.conn.execute(
            "UPDATE memory_entries SET status = 'expired', status_reason = 'valid_until', "
            "status_by = 'expiry' WHERE id = 7"
        )
        row = store.conn.execute("SELECT status FROM memory_entries WHERE id = 7").fetchone()
        assert row["status"] == "expired"
        # Widened, not removed: a status outside the vocabulary is still refused.
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute("UPDATE memory_entries SET status = 'deleted' WHERE id = 7")
    finally:
        store.close()


@pytest.mark.parametrize("migrated", [False, True], ids=["fresh", "migrated"])
def test_quality_rejects_unknown_value(tmp_path: Path, migrated: bool) -> None:
    path = tmp_path / "daemon.sqlite3"
    if migrated:
        v9_database(path)
    store = Store.open(path)
    try:
        insert = (
            "INSERT INTO messages (ts, role, content, origin, session_kind, modality, "
            "channel, log_file, quality) VALUES ('2026-08-03T10:00:00Z', 'user', ?, "
            "'owner', 'voice', 'voice', 'voice', ?, ?)"
        )
        for quality in ("ok", "ambient", "noise"):
            store.conn.execute(insert, ("회의 중에 들린 말", LOG, quality))
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute(insert, ("회의 중에 들린 말", LOG, "overheard"))
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute("UPDATE messages SET quality_by = 'model' WHERE id = 1")
    finally:
        store.close()


@pytest.mark.parametrize(
    ("statement", "why"),
    [
        ("UPDATE memory_entries SET kind = 'event' WHERE id = 7",
         "events are not curated (design 2), so the column refuses one"),
        ("UPDATE memory_entries SET source = 'notion' WHERE id = 7", "unknown source"),
        ("UPDATE memory_entries SET evidence = 'not json' WHERE id = 7", "evidence is JSON"),
        ("UPDATE entities SET aliases = '키위' WHERE id = 1", "aliases is JSON"),
        ("UPDATE entities SET merged_into = 999 WHERE id = 1", "merged_into is a foreign key"),
    ],
)
@BOTH
def test_the_new_columns_refuse_values_outside_their_vocabulary(
    tmp_path: Path, statement: str, why: str, migrated: bool
) -> None:
    store = open_seeded(tmp_path, migrated=migrated)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute(statement)
        store.conn.execute(
            "UPDATE memory_entries SET kind = 'state', source = 'owner_correction', "
            "evidence = '[1, 3]', valid_until = '2026-11-22' WHERE id = 7"
        )
        store.conn.execute(
            "UPDATE entities SET merged_into = 2, aliases = '[\"키위\"]' WHERE id = 1"
        )
    finally:
        store.close()


def test_an_interrupted_v10_migration_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted at the worst point - `memory_entries` already dropped, its
    replacement not yet renamed - a restart must find the v9 file exactly as it
    was, *including* `messages` and `entities` without their new columns. A
    half-applied v10 that still says v9 would be migrated again, and the second
    run would then be adding columns that are already there."""
    path = tmp_path / "v9.sqlite3"
    v9_database(path)

    # sqlite3.Connection cannot be monkeypatched in place (immutable C type);
    # see test_an_interrupted_v8_migration_leaves_the_original_table_intact.
    class ExplodingConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if isinstance(sql, str) and "RENAME TO memory_entries" in sql:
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

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 9
        assert not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'memory_entries_v10'"
        ).fetchall()
        rows = conn.execute(
            "SELECT id, status, superseded_by FROM memory_entries ORDER BY id"
        ).fetchall()
        assert [tuple(r) for r in rows] == [
            (2, "retired", 5), (5, "active", None), (7, "active", None),
        ]
        for table, column in (
            ("messages", "quality"), ("memory_entries", "kind"), ("entities", "aliases"),
        ):
            names = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            assert column not in names, f"{table}.{column} landed without the rest of v10"
    finally:
        conn.close()

    # And the retry a restart performs then completes.
    store = Store.open(path)
    try:
        assert store.schema_version() == SCHEMA_VERSION
        # Each attempt took its own backup, the second without overwriting the
        # first even when both fall inside one second.
        assert len(backups(tmp_path)) == 2
        assert counts(store.conn) == {
            "messages": 3, "memory_entries": 3, "entities": 2, "entity_links": 1,
        }
    finally:
        store.close()


def test_a_file_older_than_the_curated_tier_still_reaches_v10(tmp_path: Path) -> None:
    """A v1 file holds `messages` and nothing else. There is no `memory_entries`
    to rebuild and no `entities` to alter - schema.sql creates both, already in
    the v10 shape, right after `_migrate` returns."""
    path = tmp_path / "v1.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL) STRICT;
        INSERT INTO schema_version VALUES (1, '2026-08-01T00:00:00Z');
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY, ts TEXT NOT NULL, role TEXT NOT NULL,
            content TEXT NOT NULL, origin TEXT NOT NULL, session_kind TEXT NOT NULL,
            modality TEXT NOT NULL, channel TEXT NOT NULL, sender_id TEXT,
            log_file TEXT NOT NULL, recalled INTEGER NOT NULL DEFAULT 0
        ) STRICT;
        INSERT INTO messages (ts, role, content, origin, session_kind, modality, channel, log_file)
            VALUES ('2026-08-01T00:00:00Z', 'user', '안녕', 'owner', 'interactive', 'text',
                    'telegram', 'memory/log/2026-08-01.md');
        """
    )
    conn.commit()
    conn.close()

    store = Store.open(path)
    try:
        assert store.schema_version() == SCHEMA_VERSION
        row = store.conn.execute("SELECT content, quality FROM messages").fetchone()
        assert (row["content"], row["quality"]) == ("안녕", "ok")
        store.conn.execute(
            "INSERT INTO memory_entries (body, origin, session_kind, created_at, updated_at, "
            "status) VALUES ('만료된 사실', 'agent', 'reflection', '2026-08-01T00:00:00Z', "
            "'2026-08-01T00:00:00Z', 'expired')"
        )
    finally:
        store.close()


# --- the way back --------------------------------------------------------------


def backups(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if ".bak-" in p.name)


def test_migrating_a_v9_file_leaves_a_v9_backup_beside_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A build older than this one refuses a v10 file, so without the v9 copy
    starting once on v10 cannot be undone. The backup has to be a *usable* v9
    database - it opens, says v9, and holds every row - not merely a file with
    the right name."""
    path = tmp_path / "daemon.sqlite3"
    v9_database(path)
    # WAL, like the live file: the newest rows sit in -wal, which is exactly
    # what a plain file copy would have left behind. A second connection held
    # open keeps them there (closing the last connection checkpoints).
    holder = sqlite3.connect(path)
    holder.execute("PRAGMA journal_mode = WAL")
    holder.execute(
        "INSERT INTO messages (ts, role, content, origin, session_kind, modality, channel, "
        "log_file) VALUES ('2026-08-03T11:00:00Z', 'user', '방금 한 말', 'owner', "
        "'interactive', 'text', 'telegram', ?)",
        (LOG,),
    )
    holder.commit()
    assert path.with_name(path.name + "-wal").stat().st_size > 0, "the row is not in the WAL"

    with caplog.at_level("WARNING", logger="daemon.memory.store"):
        store = Store.open(path)
    try:
        expected = counts(store.conn)
        assert expected["messages"] == 4
    finally:
        store.close()
        holder.close()

    (backup,) = backups(tmp_path)
    assert backup.name.startswith("daemon.sqlite3.bak-v9-")
    stamp = backup.name.removeprefix("daemon.sqlite3.bak-v9-")
    assert len(stamp) == len("20260825-141402") and stamp[8] == "-"
    assert stamp.replace("-", "").isdigit()
    assert backup.stat().st_mode & 0o777 == 0o600, "it holds everything the main file does"
    assert str(backup) in caplog.text, "the owner has to be able to find it"

    conn = sqlite3.connect(backup)
    conn.row_factory = sqlite3.Row
    try:
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 9
        assert counts(conn) == expected
        assert conn.execute(
            "SELECT 1 FROM messages WHERE content = '방금 한 말'"
        ).fetchone(), "the row that was only in the WAL did not reach the backup"
        assert "quality" not in {r["name"] for r in conn.execute("PRAGMA table_info(messages)")}
        row = conn.execute("SELECT status, superseded_by FROM memory_entries WHERE id = 2")
        assert tuple(row.fetchone()) == ("retired", 5)
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        conn.close()

    # An ordinary restart migrates nothing, so it backs nothing up.
    Store.open(path).close()
    assert backups(tmp_path) == [backup]


def test_a_failed_backup_refuses_to_migrate_and_touches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refusing to start costs a restart; migrating without the copy could cost
    the facts. So a backup that fails stops the migration before its first
    statement, and leaves no half-written file that looks like a backup."""
    path = tmp_path / "daemon.sqlite3"
    v9_database(path)

    class NoBackupConnection(sqlite3.Connection):
        def backup(self, *args, **kwargs):
            raise sqlite3.OperationalError("disk I/O error")

    real_connect = sqlite3.connect

    def connect(*args, **kwargs):
        kwargs.setdefault("factory", NoBackupConnection)
        return real_connect(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(sqlite3, "connect", connect)
        with pytest.raises(RuntimeError, match="Refusing to migrate") as raised:
            Store.open(path)
    assert "disk I/O error" in str(raised.value)

    assert backups(tmp_path) == [], "a partial file was left where a backup would be"
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 9
        assert counts(conn) == {
            "messages": 3, "memory_entries": 3, "entities": 2, "entity_links": 1,
        }
        for table, column in (
            ("messages", "quality"), ("memory_entries", "kind"), ("entities", "aliases"),
        ):
            names = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            assert column not in names, f"{table}.{column}: migrated without a backup"
    finally:
        conn.close()


def test_an_in_memory_database_migrates_without_a_backup(tmp_path: Path) -> None:
    """Nothing to put back, and no file to put it beside."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA_V9.read_text(encoding="utf-8"))
    conn.execute(
        "INSERT INTO schema_version (version, applied_at) VALUES (9, '2026-09-01T00:00:00Z')"
    )
    seed(conn)
    conn.commit()
    store = Store(conn)
    try:
        store.apply_schema()
        assert store.schema_version() == SCHEMA_VERSION
        assert counts(conn)["memory_entries"] == 3
        assert backups(tmp_path) == []
    finally:
        store.close()


def test_the_migration_itself_recreates_the_triggers_and_indexes(tmp_path: Path) -> None:
    """`apply_schema` runs schema.sql right after `_migrate`, and its
    CREATE ... IF NOT EXISTS would quietly put back anything the rebuild forgot -
    so every test that goes through `Store.open` passes with the recreation
    deleted. This one stops before schema.sql: what is in sqlite_master here is
    what a crash between the two steps would leave on disk."""
    path = tmp_path / "v9.sqlite3"
    v9_database(path)
    conn = sqlite3.connect(path)
    store = Store(conn)
    try:
        store._migrate(9)
        names = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE tbl_name = 'memory_entries'"
            )
        }
        assert {
            "memory_ai", "memory_ad", "memory_au",
            "idx_memory_active", "idx_memory_supersession",
        } <= names
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        store.close()


def test_a_failed_migration_leaves_foreign_keys_enforced(tmp_path: Path) -> None:
    """The rebuild runs with enforcement off. A caller that catches the failure
    keeps the connection, and must not keep one that stopped checking references."""
    path = tmp_path / "v9.sqlite3"
    v9_database(path)

    class ExplodingConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if isinstance(sql, str) and "RENAME TO memory_entries" in sql:
                raise RuntimeError("simulated crash between DROP and RENAME")
            return super().execute(sql, *args, **kwargs)

    conn = sqlite3.connect(path, factory=ExplodingConnection)
    conn.execute("PRAGMA foreign_keys = ON")
    store = Store(conn)
    try:
        with pytest.raises(RuntimeError, match="simulated crash"):
            store._migrate(9)
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE memory_entries SET superseded_by = 999 WHERE id = 7")
    finally:
        store.close()


# --- v10 -> v11 (docs/adr/0024) ----------------------------------------------


def v10_database(path: Path) -> None:
    """A v10 file with learned rules and proactive history, one of it labelled."""
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA_V10.read_text(encoding="utf-8"))
    conn.execute(
        "INSERT INTO schema_version (version, applied_at) VALUES (10, '2026-12-29T00:00:00Z')"
    )
    conn.executemany(
        "INSERT INTO persona_rules (id, body, created_at) VALUES (?, ?, '2026-12-01T00:00:00Z')",
        [(3, "짧게 말한다"), (8, "밤에는 조용히")],
    )
    conn.executemany(
        "INSERT INTO proactive_utterances (id, kind, text, spoken_at, route, label, responded) "
        "VALUES (?, 'topic', ?, '2026-12-01T00:00:00Z', 'telegram', ?, ?)",
        [("u1", "키위 잘 지내요?", "bad", 0), ("u2", "회의 준비해요", None, 1),
         ("u3", "좋은 밤이에요", None, 0)],
    )
    conn.commit()
    conn.close()


def test_v10_file_migrates_to_v11_keeping_every_row(tmp_path: Path) -> None:
    path = tmp_path / "daemon.sqlite3"
    v10_database(path)

    store = Store.open(path)
    try:
        assert store.schema_version() == SCHEMA_VERSION
        rules = store.conn.execute(
            "SELECT id, body, scope, origin FROM persona_rules ORDER BY id"
        ).fetchall()
        assert [tuple(r) for r in rules] == [
            (3, "짧게 말한다", "persona", "agent"),
            (8, "밤에는 조용히", "persona", "agent"),
        ]
        rows = store.conn.execute(
            "SELECT id, label, responded, outcome, reply_latency_s, grounds, observed "
            "FROM proactive_utterances ORDER BY id"
        ).fetchall()
        assert [tuple(r) for r in rows] == [
            ("u1", "bad", 0, None, None, "[]", 0),
            ("u2", None, 1, None, None, "[]", 0),
            ("u3", None, 0, None, None, "[]", 0),
        ]
    finally:
        store.close()


def test_migration_to_v11_writes_a_backup(tmp_path: Path) -> None:
    path = tmp_path / "daemon.sqlite3"
    v10_database(path)

    Store.open(path).close()

    (backup,) = backups(tmp_path)
    assert backup.name.startswith("daemon.sqlite3.bak-v10-")
    conn = sqlite3.connect(backup)
    try:
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 10
        assert conn.execute("SELECT COUNT(*) FROM persona_rules").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM proactive_utterances").fetchone()[0] == 3
    finally:
        conn.close()


def test_an_interrupted_v11_migration_changes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "daemon.sqlite3"
    v10_database(path)

    class ExplodingConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if isinstance(sql, str) and "ADD COLUMN observed" in sql:
                raise RuntimeError("simulated crash part-way through v11")
            return super().execute(sql, *args, **kwargs)

    conn = sqlite3.connect(path, factory=ExplodingConnection)
    store = Store(conn)
    try:
        with pytest.raises(RuntimeError, match="simulated crash"):
            store.apply_schema()
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 10
        names = {r[1] for r in conn.execute("PRAGMA table_info(persona_rules)")}
        assert "scope" not in names
    finally:
        store.close()


def open_v11(tmp_path: Path, *, migrated: bool) -> Store:
    path = tmp_path / "daemon.sqlite3"
    if migrated:
        v10_database(path)
    return Store.open(path)


@BOTH
def test_persona_rule_scope_rejects_unknown_value(tmp_path: Path, migrated: bool) -> None:
    store = open_v11(tmp_path, migrated=migrated)
    try:
        for column in ("scope", "origin"):
            with pytest.raises(sqlite3.IntegrityError):
                store.conn.execute(
                    f"INSERT INTO persona_rules (body, created_at, {column}) "
                    "VALUES ('x', '2026-12-30T00:00:00Z', 'nonsense')"
                )
        store.conn.execute(
            "INSERT INTO persona_rules (body, created_at, scope, origin) "
            "VALUES ('x', '2026-12-30T00:00:00Z', 'proactive', 'owner')"
        )
    finally:
        store.close()


@BOTH
def test_utterance_outcome_rejects_unknown_value(tmp_path: Path, migrated: bool) -> None:
    store = open_v11(tmp_path, migrated=migrated)
    insert = (
        "INSERT INTO proactive_utterances (id, kind, text, spoken_at, route, {column}) "
        "VALUES (?, 'say', 'x', '2026-12-30T00:00:00Z', 'telegram', ?)"
    )
    try:
        for column, bad in (("outcome", "nonsense"), ("grounds", "not json")):
            with pytest.raises(sqlite3.IntegrityError):
                store.conn.execute(insert.format(column=column), (column, bad))
        for outcome in ("replied", "ignored", "stopped", None):
            store.conn.execute(insert.format(column="outcome"), (f"ok-{outcome}", outcome))
    finally:
        store.close()


# --- v11 -> v12 (docs/adr/0027) ----------------------------------------------

SCHEMA_V11 = Path(__file__).parent / "fixtures" / "schema_v11.sql"


def v11_database(path: Path) -> None:
    """A v11 file with the v10 columns filled in, so the second rebuild of
    `memory_entries` is checked for what the first one added: a copy that names
    only the v9 columns would pass every v9 assertion and drop each fact's kind,
    dates and evidence."""
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA_V11.read_text(encoding="utf-8"))
    conn.execute(
        "INSERT INTO schema_version (version, applied_at) VALUES (11, '2026-12-30T00:00:00Z')"
    )
    seed(conn)
    conn.execute(
        "UPDATE memory_entries SET kind = 'state', observed_at = '2026-08-05T00:00:00Z', "
        "last_confirmed_at = '2026-08-09T00:00:00Z', valid_until = '2026-11-22', "
        "evidence = '[1, 3]', source = 'owner_correction' WHERE id = 7"
    )
    conn.execute(
        "UPDATE memory_entries SET status_reason = 'superseded', status_by = 'consolidation' "
        "WHERE id = 2"
    )
    conn.execute("UPDATE messages SET quality = 'ambient', quality_by = 'owner' WHERE id = 3")
    conn.executemany(
        "INSERT INTO embeddings (message_id, model, dim, vector, created_at) "
        "VALUES (?, 'bge-m3', 2, ?, '2026-08-03T07:15:00Z')",
        [(1, b"\x00\x00\x80?\x00\x00\x00\x00"), (3, b"\x00\x00\x00\x00\x00\x00\x80?")],
    )
    conn.commit()
    conn.close()


def open_v12(tmp_path: Path, *, migrated: bool) -> Store:
    """The same rows behind a v12 store that either started life as v11 or did not."""
    path = tmp_path / "daemon.sqlite3"
    if migrated:
        v11_database(path)
        return Store.open(path)
    store = Store.open(path)
    seed(store.conn)
    store.conn.commit()
    return store


def test_v11_file_migrates_to_v12_keeping_every_row(tmp_path: Path) -> None:
    path = tmp_path / "daemon.sqlite3"
    v11_database(path)
    before_conn = sqlite3.connect(path)
    before = counts(before_conn)
    embedded = before_conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    before_conn.close()
    assert before == {"messages": 3, "memory_entries": 3, "entities": 2, "entity_links": 1}
    assert embedded == 2

    store = Store.open(path)
    try:
        assert store.schema_version() == 12
        assert counts(store.conn) == before
        # `messages` is altered, not rebuilt: a rebuild would take `embeddings`
        # with it through the cascade.
        assert store.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 2

        facts = {
            r["id"]: dict(r)
            for r in store.conn.execute("SELECT * FROM memory_entries ORDER BY id")
        }
        assert sorted(facts) == [2, 5, 7]
        assert facts[2]["status"] == "retired"
        assert facts[2]["superseded_by"] == 5, "the retirement chain lost its pointer"
        assert facts[2]["status_reason"] == "superseded"
        assert facts[2]["status_by"] == "consolidation"
        assert facts[5]["body"] == "사용자의 이름은 김대현이다"
        assert facts[5]["importance"] == 9
        assert facts[5]["supersession_key"] == "user_name"
        assert facts[5]["trigger_phrases"] == '["이름"]'
        assert facts[5]["created_at"] == "2026-08-04T00:00:00Z"
        assert facts[5]["updated_at"] == "2026-08-10T00:00:00Z"
        assert facts[5]["source_file"] == "memory/core.md"
        assert facts[5]["source_anchor"] == "a5"
        # What v10 added, which this rebuild has to carry and v10's did not.
        assert facts[7]["kind"] == "state"
        assert facts[7]["observed_at"] == "2026-08-05T00:00:00Z"
        assert facts[7]["last_confirmed_at"] == "2026-08-09T00:00:00Z"
        assert facts[7]["valid_until"] == "2026-11-22"
        assert facts[7]["evidence"] == "[1, 3]"
        assert facts[7]["source"] == "owner_correction"

        # New columns at their defaults. Every fact that was there came from the
        # nightly pass - it was the only writer - so `route` says so.
        for fact in facts.values():
            assert fact["route"] == "nightly"
            assert fact["session_id"] is None
            assert fact["evidence_actions"] == "[]"
            assert fact["quote"] is None
            assert fact["no_mention"] == 0
            assert fact["replaces"] is None

        messages = store.conn.execute("SELECT * FROM messages ORDER BY id").fetchall()
        assert [m["content"] for m in messages] == [
            "우리 강아지 이름은 키위야",
            "키위, 귀여운 이름이네요",
            "요즘 이직을 준비하고 있어",
        ]
        assert [m["quality"] for m in messages] == ["ok", "ok", "ambient"]
        assert messages[2]["quality_by"] == "owner"
        assert [m["session_id"] for m in messages] == [None, None, None]

        hit = store.conn.execute(
            "SELECT rowid FROM memory_fts WHERE memory_fts MATCH '김대현이다'"
        ).fetchall()
        assert [r["rowid"] for r in hit] == [5]
        store.conn.execute(
            "INSERT INTO memory_fts (memory_fts, rank) VALUES ('integrity-check', 1)"
        )

        # The triggers DROP TABLE took with it are back: a fact written after the
        # migration is findable, and an edited one is found by its new words only.
        store.conn.execute(
            "INSERT INTO memory_entries (body, origin, session_kind, created_at, updated_at, "
            "kind, status, route) VALUES ('기타 연습 페이지는 start.command로 연다', 'owner', "
            "'interactive', '2026-12-31T00:00:00Z', '2026-12-31T00:00:00Z', 'instruction', "
            "'pending', 'remember')"
        )
        hit = store.conn.execute(
            "SELECT rowid FROM memory_fts WHERE memory_fts MATCH '기타'"
        ).fetchall()
        assert len(hit) == 1, "the insert trigger did not survive the rebuild"
        store.conn.execute(
            "UPDATE memory_entries SET body = '피아노 연습 페이지' WHERE id = ?",
            (hit[0]["rowid"],),
        )
        assert not store.conn.execute(
            "SELECT 1 FROM memory_fts WHERE memory_fts MATCH '기타'"
        ).fetchall(), "the update trigger did not survive the rebuild"

        assert not store.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'memory_entries_v12'"
        ).fetchall()
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute(
                "INSERT INTO memory_entries (body, origin, session_kind, created_at, "
                "updated_at, supersession_key) VALUES ('이름은 김대현', 'agent', "
                "'reflection', '2026-09-02T00:00:00Z', '2026-09-02T00:00:00Z', 'user_name')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute("UPDATE memory_entries SET superseded_by = 999 WHERE id = 7")
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute("UPDATE memory_entries SET replaces = 999 WHERE id = 7")
        assert store.conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert store.conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        store.close()


def test_migrated_file_matches_a_fresh_one_column_by_column(tmp_path: Path) -> None:
    """The v12 shape of `memory_entries` is written twice, like v10's was. Every
    table is compared, not only the ones v12 names: a table that only schema.sql
    creates (`actions`) has to be there in a migrated file too."""
    old = tmp_path / "v11.sqlite3"
    v11_database(old)
    migrated = Store.open(old)
    fresh = Store.open(tmp_path / "fresh.sqlite3")

    def objects(conn: sqlite3.Connection) -> set[tuple[str, str, str]]:
        return {
            (r["type"], r["name"], r["tbl_name"])
            for r in conn.execute(
                "SELECT type, name, tbl_name FROM sqlite_master "
                "WHERE name NOT LIKE 'sqlite_%'"
            )
        }

    try:
        assert objects(migrated.conn) == objects(fresh.conn)
        tables = [name for kind, name, _ in objects(fresh.conn) if kind == "table"]
        assert {"messages", "memory_entries", "actions", "actions_fts"} <= set(tables)
        for table in sorted(tables):
            assert shape(migrated.conn, table) == shape(fresh.conn, table), table

        # `shape` does not see a CHECK. `actions` is created by schema.sql in
        # both files, so its DDL has to be the same text, constraints included.
        def ddl(conn: sqlite3.Connection) -> str:
            return conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'actions'"
            ).fetchone()[0]

        assert ddl(migrated.conn) == ddl(fresh.conn)
        assert "CHECK (modality IN ('text', 'voice'))" in ddl(migrated.conn)
    finally:
        migrated.close()
        fresh.close()


def test_migration_takes_a_backup_first(tmp_path: Path) -> None:
    """A v11 build refuses a v12 file, so the way back is the v11 copy - and it
    has to be the file as it was, not one the migration had already touched."""
    path = tmp_path / "daemon.sqlite3"
    v11_database(path)

    Store.open(path).close()

    (backup,) = backups(tmp_path)
    assert backup.name.startswith("daemon.sqlite3.bak-v11-")
    assert backup.stat().st_mode & 0o777 == 0o600
    conn = sqlite3.connect(backup)
    conn.row_factory = sqlite3.Row
    try:
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 11
        assert counts(conn) == {
            "messages": 3, "memory_entries": 3, "entities": 2, "entity_links": 1,
        }
        assert "session_id" not in {r["name"] for r in conn.execute("PRAGMA table_info(messages)")}
        assert "route" not in {
            r["name"] for r in conn.execute("PRAGMA table_info(memory_entries)")
        }
        assert not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'actions'"
        ).fetchall()
    finally:
        conn.close()

    Store.open(path).close()
    assert backups(tmp_path) == [backup], "an ordinary restart backs nothing up"


def test_a_failed_backup_refuses_the_v12_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "daemon.sqlite3"
    v11_database(path)

    class NoBackupConnection(sqlite3.Connection):
        def backup(self, *args, **kwargs):
            raise sqlite3.OperationalError("disk I/O error")

    real_connect = sqlite3.connect

    def connect(*args, **kwargs):
        kwargs.setdefault("factory", NoBackupConnection)
        return real_connect(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(sqlite3, "connect", connect)
        with pytest.raises(RuntimeError, match="Refusing to migrate"):
            Store.open(path)

    conn = sqlite3.connect(path)
    try:
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 11
        assert "route" not in {r[1] for r in conn.execute("PRAGMA table_info(memory_entries)")}
        assert "session_id" not in {r[1] for r in conn.execute("PRAGMA table_info(messages)")}
    finally:
        conn.close()


def test_an_interrupted_v12_migration_changes_nothing(tmp_path: Path) -> None:
    """Stopped between DROP and RENAME, a restart finds the v11 file whole -
    `messages` without its new column too, since both changes are one
    transaction."""
    path = tmp_path / "daemon.sqlite3"
    v11_database(path)

    class ExplodingConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if isinstance(sql, str) and "RENAME TO memory_entries" in sql:
                raise RuntimeError("simulated crash between DROP and RENAME")
            return super().execute(sql, *args, **kwargs)

    conn = sqlite3.connect(path, factory=ExplodingConnection)
    conn.execute("PRAGMA foreign_keys = ON")
    store = Store(conn)
    try:
        with pytest.raises(RuntimeError, match="simulated crash"):
            store.apply_schema()
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        store.close()

    conn = sqlite3.connect(path)
    try:
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 11
        assert not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'memory_entries_v12'"
        ).fetchall()
        rows = conn.execute(
            "SELECT id, status, superseded_by FROM memory_entries ORDER BY id"
        ).fetchall()
        assert [tuple(r) for r in rows] == [
            (2, "retired", 5), (5, "active", None), (7, "active", None),
        ]
        assert "session_id" not in {r[1] for r in conn.execute("PRAGMA table_info(messages)")}
        assert "route" not in {r[1] for r in conn.execute("PRAGMA table_info(memory_entries)")}
    finally:
        conn.close()

    store = Store.open(path)
    try:
        assert store.schema_version() == SCHEMA_VERSION
        assert counts(store.conn)["memory_entries"] == 3
    finally:
        store.close()


def test_the_v12_migration_itself_recreates_the_triggers_and_indexes(tmp_path: Path) -> None:
    """Stops before schema.sql, whose IF NOT EXISTS would put back whatever the
    rebuild forgot (see the v10 test of the same name)."""
    path = tmp_path / "daemon.sqlite3"
    v11_database(path)
    conn = sqlite3.connect(path)
    store = Store(conn)
    try:
        store._migrate(11)
        names = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE tbl_name = 'memory_entries'"
            )
        }
        assert {
            "memory_ai", "memory_ad", "memory_au",
            "idx_memory_active", "idx_memory_supersession",
        } <= names
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        store.close()


@BOTH
def test_kind_accepts_instruction_and_status_accepts_pending(
    tmp_path: Path, migrated: bool
) -> None:
    store = open_v12(tmp_path, migrated=migrated)
    try:
        store.conn.execute(
            "UPDATE memory_entries SET kind = 'instruction', status = 'pending' WHERE id = 7"
        )
        row = store.conn.execute(
            "SELECT kind, status FROM memory_entries WHERE id = 7"
        ).fetchone()
        assert tuple(row) == ("instruction", "pending")
        # Widened, not removed.
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute("UPDATE memory_entries SET kind = 'event' WHERE id = 7")
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute("UPDATE memory_entries SET status = 'deleted' WHERE id = 7")
        for status in ("active", "retired", "expired"):
            store.conn.execute("UPDATE memory_entries SET status = ? WHERE id = 7", (status,))
        # A pending fact does not hold its key: the one it would replace is still
        # the active one until it is promoted.
        store.conn.execute(
            "INSERT INTO memory_entries (body, origin, session_kind, created_at, updated_at, "
            "supersession_key, status) VALUES ('이름은 김데몬', 'owner', 'interactive', "
            "'2026-12-31T00:00:00Z', '2026-12-31T00:00:00Z', 'user_name', 'pending')"
        )
    finally:
        store.close()


@BOTH
def test_route_rejects_unknown_value(tmp_path: Path, migrated: bool) -> None:
    store = open_v12(tmp_path, migrated=migrated)
    try:
        for route in ("remember", "session", "nightly"):
            store.conn.execute("UPDATE memory_entries SET route = ? WHERE id = 7", (route,))
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute("UPDATE memory_entries SET route = 'wake' WHERE id = 7")
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute("UPDATE memory_entries SET route = NULL WHERE id = 7")
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute("UPDATE memory_entries SET no_mention = 2 WHERE id = 7")
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute(
                "UPDATE memory_entries SET evidence_actions = '기타' WHERE id = 7"
            )
        store.conn.execute(
            "UPDATE memory_entries SET no_mention = 1, evidence_actions = '[4]', "
            "quote = '이거 실행해 주면 되거든', session_id = 't20261230T113200Z', replaces = 5 "
            "WHERE id = 7"
        )
    finally:
        store.close()


@BOTH
def test_an_action_row_refuses_what_is_not_json_or_has_no_surface(
    tmp_path: Path, migrated: bool
) -> None:
    store = open_v12(tmp_path, migrated=migrated)
    insert = (
        "INSERT INTO actions (ts, tool, arguments, ok, session_kind, modality, channel, "
        "log_file) VALUES ('2026-12-30T11:32:00Z', 'run_command', ?, 1, ?, 'text', "
        "'telegram', ?)"
    )
    try:
        store.conn.execute(insert, ('{"command": "open ~/Guitar"}', "interactive", LOG))
        row = store.conn.execute("SELECT * FROM actions").fetchone()
        assert (row["result"], row["outside"], row["reindexed"], row["session_id"]) == (
            "", 0, 0, None,
        )
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute(insert, ("open ~/Guitar", "interactive", LOG))
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute(insert, ("{}", None, LOG))
        # The vocabularies `messages` has, so a row cannot name a surface no
        # turn has, and a flag is a flag.
        for kind in ("voice", "proactive", "reflection"):
            store.conn.execute(insert, ("{}", kind, LOG))
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute(insert, ("{}", "delegated", LOG))
        for statement in (
            "UPDATE actions SET modality = 'video'",
            "UPDATE actions SET ok = 2",
            "UPDATE actions SET outside = 2",
            "UPDATE actions SET reindexed = -1",
        ):
            with pytest.raises(sqlite3.IntegrityError):
                store.conn.execute(statement)
        store.conn.execute("UPDATE actions SET modality = 'voice', outside = 1, reindexed = 1")
    finally:
        store.close()

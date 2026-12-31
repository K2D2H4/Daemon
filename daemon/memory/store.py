"""SQLite access.

This database is a **rebuildable index**, never an original: markdown under
`memory/` is the source of truth (docs/CONTRACTS.md non-negotiable 1). The rule
that follows from that, and the one to keep in mind when extending this module:
nothing may live here that cannot be reconstructed from the markdown, except the
provenance columns, which exist precisely because a model must not be able to
write them in prose (non-negotiable 3).

M1a touches `messages` only; M1b adds `embeddings` and the FTS5 read path. The
other tables in schema.sql belong to later milestones and are created up front so
those milestones need no migration.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np

from daemon import clock
from daemon.fs import secure_dir, secure_file
from daemon.memory.base import LoggedMessage
from daemon.memory.log import from_iso, local_date, utc_iso
from daemon.memory.sessions import session_id as make_session_id

logger = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = 12

ENTITY_KINDS = frozenset(
    {"person", "pet", "organization", "project", "place", "topic", "self", "assistant"}
)
"""The vocabulary of `entities.kind` (design §5), which the schema leaves unchecked.
`self` is the owner and `assistant` the daemon. Here rather than in `entities.py`
because that module imports this one."""

_INSERT_MESSAGE = """
INSERT INTO messages
    (ts, role, content, origin, session_kind, modality, channel, sender_id, log_file,
     external_id, reindexed, quality, quality_reason, quality_by, session_id)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def instruction_said(row: sqlite3.Row) -> str:
    """When the owner last asked for an instruction: the later of when it was said
    and when it was last said again, or when it was stored. What the list of them is
    ordered by, everywhere it is shown (`Store.active_instructions`)."""
    stamps = [stamp for stamp in (row["observed_at"], row["last_confirmed_at"]) if stamp]
    return max(stamps) if stamps else str(row["created_at"])


class Store:
    """Owns one sqlite connection.

    Why the methods are synchronous even though every caller is async: each one
    is a single indexed insert or a LIMIT-ed index scan against a local file -
    tens of microseconds, less than the cost of an executor round trip - and a
    sqlite3 connection is bound to the thread that created it unless we take on
    cross-thread coordination we do not need at one user's message rate. When a
    genuinely slow statement appears later (an FTS rebuild, a full re-index from
    the markdown), that one call gets `asyncio.to_thread`; the class does not
    need to become async for it.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.conn.row_factory = sqlite3.Row

    @classmethod
    def open(cls, path: Path) -> Store:
        """Connect, creating and migrating the file if needed."""
        secure_dir(path.parent)
        store = cls(sqlite3.connect(path))
        store.apply_schema()
        # sqlite creates the db, -wal and -shm itself, so they have to be
        # tightened after the fact. -wal holds recent rows in the clear, so
        # leaving it readable would defeat locking down the db alone.
        for suffix in ("", "-wal", "-shm"):
            secure_file(path.with_name(path.name + suffix))
        return store

    def close(self) -> None:
        self.conn.close()

    # --- schema -------------------------------------------------------------

    def apply_schema(self) -> None:
        """Idempotent: schema.sql is all `IF NOT EXISTS`, so this also serves as
        the rebuild path after the sqlite file has been thrown away.

        `IF NOT EXISTS` is also why an existing file needs explicit migration: a
        table that is already there is skipped, so a column added later would
        never appear. And a file written by a *newer* version has to be refused
        rather than opened optimistically - recording the version without ever
        comparing it would let new code write into an old shape and believe it
        was current.
        """
        found = self.schema_version()
        if found is not None and found > SCHEMA_VERSION:
            raise RuntimeError(
                f"database schema is v{found}, this build understands v{SCHEMA_VERSION}. "
                "Refusing to open it: markdown under memory/ is the source of truth, "
                "so a newer file is safer to leave alone than to write into."
            )
        # Migrate *before* running schema.sql, not after: schema.sql creates an
        # index over external_id, and on a pre-existing table that column does
        # not exist yet, so the whole script would fail before the ALTER ran.
        if found is not None and found < SCHEMA_VERSION:
            self._migrate(found)
        self.conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        # WAL is durable in the file header, but foreign_keys is per-connection,
        # so the PRAGMA inside schema.sql only covers the connection that ran it.
        self.conn.execute("PRAGMA foreign_keys = ON")
        # Default 5s: with a second writer on the file (a backup tool, the sqlite
        # CLI, a stray instance) a single insert would block the whole event loop
        # for that long, stalling the inbound poll with it.
        self.conn.execute("PRAGMA busy_timeout = 300")
        if found is None:
            self.conn.execute(
                "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                (SCHEMA_VERSION, utc_iso(datetime.now(UTC))),
            )
            self.conn.commit()

    def _migrate(self, found: int) -> None:
        """Bring an older file up to SCHEMA_VERSION, additively."""
        if found < 12:
            self._backup_before_migration(found)
        existing = {row["name"] for row in self.conn.execute("PRAGMA table_info(messages)")}
        if found < 2:
            for column, ddl in (
                ("external_id", "ALTER TABLE messages ADD COLUMN external_id TEXT"),
                (
                    "reindexed",
                    "ALTER TABLE messages ADD COLUMN reindexed INTEGER NOT NULL DEFAULT 0",
                ),
            ):
                if column not in existing:
                    self.conn.execute(ddl)
            # The index over external_id is left to schema.sql, which runs next
            # now that the column exists.
        # v3 to v7 add only new tables, which schema.sql creates on its own.
        has_candidates = (
            self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'proactive_candidates'"
            ).fetchone()
            is not None
        )
        if found < 9 and has_candidates:
            # A file older than M3 has no proactive_candidates table at all, and
            # schema.sql's CREATE TABLE IF NOT EXISTS creates it fresh - already
            # with every kind allowed - right after this method returns, so there
            # is nothing here to rebuild.
            #
            # One block, not one per version. v8 widened the kind CHECK to admit
            # 'topic' and v9 widens it again to admit 'calendar'; a file at v7
            # would otherwise be rebuilt twice in a row to reach the same shape.
            # The condition is `found < 9` and the DDL below is the *current*
            # shape, so any older file lands on it in a single rebuild.
            #
            # For a file that does have the table: the kind CHECK names its kinds,
            # so widening it is a table rebuild - `ALTER TABLE ... ADD CONSTRAINT`
            # does not exist in SQLite. Copying first and renaming last means a
            # crash mid-migration leaves the original table intact - but only
            # because these four statements run inside one explicit transaction.
            # `executescript` does NOT give that: it issues its own implicit COMMIT
            # before the script starts and each statement lands as it runs, so a
            # crash between DROP and RENAME would leave no proactive_candidates at
            # all and an orphaned _v9 copy nothing ever reads again - the silent
            # degradation non-negotiable 1 exists to rule out. Explicit BEGIN and
            # per-statement execute() is what actually makes the ordering matter:
            # a failure anywhere in the loop rolls every statement back, so the
            # original table is either fully replaced or not touched at all.
            statements = (
                """
                CREATE TABLE proactive_candidates_v9 (
                    id            INTEGER PRIMARY KEY,
                    kind          TEXT    NOT NULL CHECK (kind IN (
                                      'open_loop', 'emotional', 'silence',
                                      'pattern_time', 'association', 'topic',
                                      'calendar'
                                  )),
                    reason        TEXT    NOT NULL,
                    payload       TEXT    NOT NULL DEFAULT '{}' CHECK (json_valid(payload)),
                    created_at    TEXT    NOT NULL,
                    due_at        TEXT,
                    expires_at    TEXT,
                    state         TEXT    NOT NULL DEFAULT 'pending' CHECK (state IN (
                                      'pending', 'armed', 'fired', 'done', 'cancelled', 'expired'
                                  )),
                    fire_count    INTEGER NOT NULL DEFAULT 0,
                    fire_budget   INTEGER NOT NULL DEFAULT 1,
                    cooldown_secs INTEGER NOT NULL DEFAULT 86400,
                    last_fired_at TEXT
                ) STRICT
                """,
                """
                INSERT INTO proactive_candidates_v9
                    SELECT id, kind, reason, payload, created_at, due_at, expires_at,
                           state, fire_count, fire_budget, cooldown_secs, last_fired_at
                    FROM proactive_candidates
                """,
                "DROP TABLE proactive_candidates",
                "ALTER TABLE proactive_candidates_v9 RENAME TO proactive_candidates",
            )
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                for statement in statements:
                    self.conn.execute(statement)
            except BaseException:
                self.conn.rollback()
                raise
            else:
                self.conn.commit()
        if found < 10:
            self._migrate_v10(existing)
        if found < 11:
            self._migrate_v11()
        if found < 12:
            self._migrate_v12()
        self.conn.execute(
            "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
            (SCHEMA_VERSION, utc_iso(datetime.now(UTC))),
        )
        self.conn.commit()

    def _migrate_v10(self, message_columns: set[str]) -> None:
        """v10 (docs/adr/0022): quality labels on `messages`, kind / dates /
        evidence on `memory_entries` with `status` widened to admit 'expired',
        merge pointers on `entities`.

        This is the first migration that rebuilds a table the markdown cannot
        fully restore. `proactive_candidates` (v8, v9) was work in flight;
        `memory_entries` holds `importance`, `supersession_key` and the
        retirement chain, and `curated.py` says in so many words that a rebuild
        from `core.md` does not bring those back. So the rules the v9 block
        states apply here with more at stake:

        * **One explicit transaction for all three tables**, not one each. If
          `messages` gained its columns and the `memory_entries` rebuild then
          failed, the file would still say v9 and be half v10. Everything below
          is guarded by "is the column already there", so that state would be
          survivable - but not being in it is better than surviving it. SQLite
          DDL is transactional, and `execute()` after an explicit BEGIN does not
          auto-commit; `executescript` would (see the v9 comment above).
        * **Ids are copied, never reassigned.** `superseded_by` names a row id,
          and `memory_fts` is an external-content index keyed by rowid: it is not
          touched by the DROP, so it stays correct exactly as long as every body
          keeps the rowid it had.
        * **DROP TABLE takes the table's indexes and triggers with it.** They are
          recreated inside the transaction rather than left to schema.sql, which
          runs next and would also create them: between the commit here and that
          script, the table would otherwise exist with no partial unique index
          and no FTS triggers, and a crash in that window is a file whose later
          facts are stored and never findable.
        * **Nothing is guessed.** New columns land at their defaults: `kind` NULL,
          no dates, no evidence, every message 'ok'. Labelling the existing log
          and dating the existing facts needs the classifier and a search for
          evidence - that is the cleanup command's job, dry-run first, not
          something a schema bump may do unannounced on open.

        A file old enough to lack `memory_entries` or `entities` skips that part;
        schema.sql creates the table fresh, already in this shape.
        """

        def columns(table: str) -> set[str]:
            return {row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})")}

        statements: list[str] = []
        for column, ddl in (
            (
                "quality",
                "ALTER TABLE messages ADD COLUMN quality TEXT NOT NULL DEFAULT 'ok' "
                "CHECK (quality IN ('ok', 'ambient', 'noise'))",
            ),
            ("quality_reason", "ALTER TABLE messages ADD COLUMN quality_reason TEXT"),
            (
                "quality_by",
                "ALTER TABLE messages ADD COLUMN quality_by TEXT NOT NULL DEFAULT 'classifier' "
                "CHECK (quality_by IN ('classifier', 'owner'))",
            ),
        ):
            if message_columns and column not in message_columns:
                statements.append(ddl)

        entity_columns = columns("entities")
        for column, ddl in (
            (
                "merged_into",
                "ALTER TABLE entities ADD COLUMN merged_into INTEGER REFERENCES entities (id)",
            ),
            (
                "aliases",
                "ALTER TABLE entities ADD COLUMN aliases TEXT NOT NULL DEFAULT '[]' "
                "CHECK (json_valid(aliases))",
            ),
        ):
            if entity_columns and column not in entity_columns:
                statements.append(ddl)

        memory_columns = columns("memory_entries")
        # `kind` already present means the rebuild has happened (a retry after a
        # failure later in `_migrate`); doing it again would copy only the v9
        # columns and reset the new ones.
        if memory_columns and "kind" not in memory_columns:
            # Widening `status` is a CHECK change, so a rebuild - the same
            # create-copy-drop-rename as proactive_candidates_v9. The DDL is the
            # *current* shape, new columns included, so the table is rebuilt once.
            # tests/test_store_migration.py compares the result column by column
            # with a fresh file, because this text and schema.sql's are two
            # copies of one contract.
            statements += [
                """
                CREATE TABLE memory_entries_v10 (
                    id                INTEGER PRIMARY KEY,
                    body              TEXT    NOT NULL,
                    importance        INTEGER NOT NULL DEFAULT 5
                                      CHECK (importance BETWEEN 1 AND 10),
                    trigger_phrases   TEXT    NOT NULL DEFAULT '[]'
                                      CHECK (json_valid(trigger_phrases)),
                    origin            TEXT    NOT NULL CHECK (origin IN (
                                          'owner', 'agent', 'untrusted', 'system'
                                      )),
                    session_kind      TEXT    NOT NULL CHECK (session_kind IN (
                                          'interactive', 'voice', 'proactive', 'reflection'
                                      )),
                    modality          TEXT    NOT NULL DEFAULT 'text'
                                      CHECK (modality IN ('text', 'voice')),
                    created_at        TEXT    NOT NULL,
                    updated_at        TEXT    NOT NULL,
                    supersession_key  TEXT,
                    status            TEXT    NOT NULL DEFAULT 'active'
                                      CHECK (status IN ('active', 'retired', 'expired')),
                    superseded_by     INTEGER REFERENCES memory_entries (id),
                    source_file       TEXT,
                    source_anchor     TEXT,
                    kind              TEXT    CHECK (kind IS NULL OR kind IN ('trait', 'state')),
                    observed_at       TEXT,
                    last_confirmed_at TEXT,
                    valid_until       TEXT,
                    evidence          TEXT    NOT NULL DEFAULT '[]' CHECK (json_valid(evidence)),
                    source            TEXT    NOT NULL DEFAULT 'conversation' CHECK (source IN (
                                          'conversation', 'gmail', 'slack', 'calendar',
                                          'owner_correction'
                                      )),
                    status_reason     TEXT,
                    status_by         TEXT
                ) STRICT
                """,
                """
                INSERT INTO memory_entries_v10
                    (id, body, importance, trigger_phrases, origin, session_kind, modality,
                     created_at, updated_at, supersession_key, status, superseded_by,
                     source_file, source_anchor)
                    SELECT id, body, importance, trigger_phrases, origin, session_kind,
                           modality, created_at, updated_at, supersession_key, status,
                           superseded_by, source_file, source_anchor
                    FROM memory_entries
                """,
                "DROP TABLE memory_entries",
                "ALTER TABLE memory_entries_v10 RENAME TO memory_entries",
                "CREATE INDEX idx_memory_active ON memory_entries (status, updated_at)",
                "CREATE UNIQUE INDEX idx_memory_supersession ON memory_entries (supersession_key) "
                "WHERE status = 'active' AND supersession_key IS NOT NULL",
                """
                CREATE TRIGGER memory_ai AFTER INSERT ON memory_entries BEGIN
                    INSERT INTO memory_fts (rowid, body) VALUES (new.id, new.body);
                END
                """,
                """
                CREATE TRIGGER memory_ad AFTER DELETE ON memory_entries BEGIN
                    INSERT INTO memory_fts (memory_fts, rowid, body)
                        VALUES ('delete', old.id, old.body);
                END
                """,
                """
                CREATE TRIGGER memory_au AFTER UPDATE ON memory_entries BEGIN
                    INSERT INTO memory_fts (memory_fts, rowid, body)
                        VALUES ('delete', old.id, old.body);
                    INSERT INTO memory_fts (rowid, body) VALUES (new.id, new.body);
                END
                """,
            ]
        if not statements:
            return
        # Off for the rebuild, as SQLite's own table-rebuild procedure has it:
        # with enforcement on, DROP TABLE is an implicit DELETE of every row of a
        # table that references itself. A no-op inside a transaction, so it has to
        # come before BEGIN. `apply_schema` turns it back on right after this
        # method returns. No `PRAGMA foreign_key_check` gate afterwards, on
        # purpose: ids and pointers are copied verbatim, so the copy cannot create
        # a dangling `superseded_by`, and one that was already there must not be
        # what stops the daemon from starting.
        self.conn.execute("PRAGMA foreign_keys = OFF")
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            before = self._count("memory_entries") if memory_columns else 0
            for statement in statements:
                self.conn.execute(statement)
            if memory_columns:
                after = self._count("memory_entries")
                if after != before:
                    raise RuntimeError(
                        f"schema v10: memory_entries held {before} rows before the rebuild "
                        f"and {after} after; rolled back, nothing was changed"
                    )
        except BaseException:
            self.conn.rollback()
            # Not left to `apply_schema`: it never gets there when this raises,
            # and a caller that catches the error would keep a connection that
            # silently stopped enforcing references.
            self.conn.execute("PRAGMA foreign_keys = ON")
            raise
        else:
            self.conn.commit()
            self.conn.execute("PRAGMA foreign_keys = ON")

    def _migrate_v11(self) -> None:
        """v11 (docs/adr/0024): rule scope and origin on `persona_rules`, outcomes
        and grounds on `proactive_utterances`.

        Only `ADD COLUMN`, so no table is rebuilt and every row lands at the
        defaults. One explicit transaction for both tables, as in v10. A table a
        file is too old to have is skipped; schema.sql creates it in this shape.
        """
        added = (
            (
                "persona_rules",
                "scope",
                "TEXT NOT NULL DEFAULT 'persona' CHECK (scope IN ('persona', 'proactive'))",
            ),
            (
                "persona_rules",
                "origin",
                "TEXT NOT NULL DEFAULT 'agent' CHECK (origin IN ('owner', 'agent'))",
            ),
            (
                "proactive_utterances",
                "outcome",
                "TEXT CHECK (outcome IS NULL OR outcome IN ('replied', 'ignored', 'stopped'))",
            ),
            ("proactive_utterances", "reply_latency_s", "INTEGER"),
            (
                "proactive_utterances",
                "grounds",
                "TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(grounds))",
            ),
            ("proactive_utterances", "observed", "INTEGER NOT NULL DEFAULT 0"),
        )
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            for table, column, ddl in added:
                names = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
                if names and column not in names:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
        except BaseException:
            self.conn.rollback()
            raise
        else:
            self.conn.commit()

    def _migrate_v12(self) -> None:
        """v12 (docs/adr/0028): `session_id` on `messages`; on `memory_entries`,
        `kind` widened to admit 'instruction', `status` to admit 'pending', and
        six new columns.

        `messages` only gains a column, so it is altered in place - a rebuild of
        it would take every vector with it, through the cascade from `embeddings`.
        Widening a CHECK is a rebuild, so `memory_entries` is rebuilt, and by the
        rules `_migrate_v10` states: one explicit transaction for both tables, ids
        copied and never reassigned, the indexes and FTS triggers that DROP TABLE
        takes recreated inside the transaction, the row count compared before the
        commit. What differs is the copy: this one carries the v10 columns too,
        which is every column a fact has that `core.md` cannot give back.

        Nothing is guessed. Every existing fact gets `route = 'nightly'`, which is
        not a guess: the nightly pass was the only writer there was. The `actions`
        table and its index are new, so schema.sql creates them right after this.
        """

        def columns(table: str) -> set[str]:
            return {row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})")}

        statements: list[str] = []
        message_columns = columns("messages")
        if message_columns and "session_id" not in message_columns:
            statements.append("ALTER TABLE messages ADD COLUMN session_id TEXT")

        memory_columns = columns("memory_entries")
        # `route` already present means the rebuild has happened; see the same
        # guard on `kind` in `_migrate_v10`.
        if memory_columns and "route" not in memory_columns:
            carried = (
                "id, body, importance, trigger_phrases, origin, session_kind, modality, "
                "created_at, updated_at, supersession_key, status, superseded_by, "
                "source_file, source_anchor, kind, observed_at, last_confirmed_at, "
                "valid_until, evidence, source, status_reason, status_by"
            )
            # The DDL is the current shape, and a second copy of schema.sql's.
            # tests/test_store_migration.py compares the two column by column.
            statements += [
                """
                CREATE TABLE memory_entries_v12 (
                    id                INTEGER PRIMARY KEY,
                    body              TEXT    NOT NULL,
                    importance        INTEGER NOT NULL DEFAULT 5
                                      CHECK (importance BETWEEN 1 AND 10),
                    trigger_phrases   TEXT    NOT NULL DEFAULT '[]'
                                      CHECK (json_valid(trigger_phrases)),
                    origin            TEXT    NOT NULL CHECK (origin IN (
                                          'owner', 'agent', 'untrusted', 'system'
                                      )),
                    session_kind      TEXT    NOT NULL CHECK (session_kind IN (
                                          'interactive', 'voice', 'proactive', 'reflection'
                                      )),
                    modality          TEXT    NOT NULL DEFAULT 'text'
                                      CHECK (modality IN ('text', 'voice')),
                    created_at        TEXT    NOT NULL,
                    updated_at        TEXT    NOT NULL,
                    supersession_key  TEXT,
                    status            TEXT    NOT NULL DEFAULT 'active'
                                      CHECK (status IN ('active', 'retired', 'expired', 'pending')),
                    superseded_by     INTEGER REFERENCES memory_entries (id),
                    source_file       TEXT,
                    source_anchor     TEXT,
                    kind              TEXT    CHECK (
                                          kind IS NULL OR kind IN ('trait', 'state', 'instruction')
                                      ),
                    observed_at       TEXT,
                    last_confirmed_at TEXT,
                    valid_until       TEXT,
                    evidence          TEXT    NOT NULL DEFAULT '[]' CHECK (json_valid(evidence)),
                    source            TEXT    NOT NULL DEFAULT 'conversation' CHECK (source IN (
                                          'conversation', 'gmail', 'slack', 'calendar',
                                          'owner_correction'
                                      )),
                    status_reason     TEXT,
                    status_by         TEXT,
                    route             TEXT    NOT NULL DEFAULT 'nightly'
                                      CHECK (route IN ('remember', 'session', 'nightly')),
                    session_id        TEXT,
                    evidence_actions  TEXT    NOT NULL DEFAULT '[]'
                                      CHECK (json_valid(evidence_actions)),
                    quote             TEXT,
                    no_mention        INTEGER NOT NULL DEFAULT 0 CHECK (no_mention IN (0, 1)),
                    replaces          INTEGER REFERENCES memory_entries (id)
                ) STRICT
                """,
                f"INSERT INTO memory_entries_v12 ({carried}) SELECT {carried} FROM memory_entries",
                "DROP TABLE memory_entries",
                "ALTER TABLE memory_entries_v12 RENAME TO memory_entries",
                "CREATE INDEX idx_memory_active ON memory_entries (status, updated_at)",
                "CREATE UNIQUE INDEX idx_memory_supersession ON memory_entries (supersession_key) "
                "WHERE status = 'active' AND supersession_key IS NOT NULL",
                """
                CREATE TRIGGER memory_ai AFTER INSERT ON memory_entries BEGIN
                    INSERT INTO memory_fts (rowid, body) VALUES (new.id, new.body);
                END
                """,
                """
                CREATE TRIGGER memory_ad AFTER DELETE ON memory_entries BEGIN
                    INSERT INTO memory_fts (memory_fts, rowid, body)
                        VALUES ('delete', old.id, old.body);
                END
                """,
                """
                CREATE TRIGGER memory_au AFTER UPDATE ON memory_entries BEGIN
                    INSERT INTO memory_fts (memory_fts, rowid, body)
                        VALUES ('delete', old.id, old.body);
                    INSERT INTO memory_fts (rowid, body) VALUES (new.id, new.body);
                END
                """,
            ]
        if not statements:
            return
        # Enforcement off for the rebuild and back on whatever happens, for the
        # reasons given at the same lines of `_migrate_v10`.
        self.conn.execute("PRAGMA foreign_keys = OFF")
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            before = self._count("memory_entries") if memory_columns else 0
            for statement in statements:
                self.conn.execute(statement)
            if memory_columns:
                after = self._count("memory_entries")
                if after != before:
                    raise RuntimeError(
                        f"schema v12: memory_entries held {before} rows before the rebuild "
                        f"and {after} after; rolled back, nothing was changed"
                    )
        except BaseException:
            self.conn.rollback()
            self.conn.execute("PRAGMA foreign_keys = ON")
            raise
        else:
            self.conn.commit()
            self.conn.execute("PRAGMA foreign_keys = ON")

    def _backup_before_migration(self, found: int) -> Path | None:
        """Copy the file aside before a migration rewrites it, or refuse to migrate.

        v10 is the first migration whose damage `daemon reindex` could not undo
        (see `_migrate_v10`), and a build older than this one refuses a v10 file
        outright - so without a copy of the v9 file, starting once on this build
        is a one-way door. The copy is the way back: stop the daemon, put
        `daemon.sqlite3.bak-v9-<stamp>` back as `daemon.sqlite3`. v11 takes one
        too, for the same one-way door (`bak-v10-<stamp>`), and so does v12
        (`bak-v11-<stamp>`), which rebuilds `memory_entries` a second time.

        * **sqlite's online backup, not a file copy.** The file is in WAL mode, so
          its most recent rows live in `-wal`; copying the main file alone loses
          them, and loses them silently.
        * **Created 0600 before sqlite writes a byte into it**, and exclusively:
          it holds everything the main file does, and an existing backup is never
          overwritten.
        * **A failed backup aborts the migration.** Nothing has been rewritten at
          this point, so refusing to start costs a restart; migrating without the
          copy could cost the facts. The partial file is removed so it cannot be
          mistaken for a good one.

        An in-memory database has no file to put back and is skipped. Returns the
        backup's path, or None when there was nothing to back up.
        """
        row = self.conn.execute("PRAGMA database_list").fetchone()
        source = row["file"] if row is not None else ""
        if not source:
            return None
        stamp = datetime.now(UTC).astimezone().strftime("%Y%m%d-%H%M%S")
        path = Path(source)
        backup = path.with_name(f"{path.name}.bak-v{found}-{stamp}")
        created = False
        try:
            # A retry inside the same second (a supervisor restarting a failed
            # migration at once) meets its own earlier backup. That one is kept
            # and this one takes the next name: refusing to start over a name
            # would turn one failed migration into a daemon that never comes up.
            for attempt in range(2, 100):
                try:
                    os.close(os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
                    break
                except FileExistsError:
                    backup = path.with_name(f"{path.name}.bak-v{found}-{stamp}-{attempt}")
            else:
                raise FileExistsError(f"{backup} and 97 siblings already exist")
            created = True
            target = sqlite3.connect(backup)
            try:
                self.conn.backup(target)
            finally:
                target.close()
            secure_file(backup)
        except Exception as exc:
            if created:  # never an earlier backup that happened to hold the name
                try:
                    backup.unlink(missing_ok=True)
                except OSError:
                    pass
            raise RuntimeError(
                f"could not back up {path} to {backup} before migrating schema "
                f"v{found} to v{SCHEMA_VERSION} ({exc}). Refusing to migrate: nothing "
                "has been changed, and an older build cannot open a migrated file."
            ) from exc
        logger.warning(
            "schema v%s -> v%s: backed up %s to %s before migrating",
            found, SCHEMA_VERSION, path, backup,
        )
        return backup

    def _count(self, table: str) -> int:
        return int(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    # --- channel cursor -----------------------------------------------------

    def load_cursor(self, channel: str) -> int | None:
        row = self.conn.execute(
            "SELECT offset_at FROM channel_cursor WHERE channel = ?", (channel,)
        ).fetchone()
        return None if row is None else int(row["offset_at"])

    def save_cursor(self, channel: str, offset: int) -> None:
        self.conn.execute(
            "INSERT INTO channel_cursor (channel, offset_at, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT (channel) DO UPDATE SET offset_at = excluded.offset_at, "
            "updated_at = excluded.updated_at",
            (channel, offset, utc_iso(datetime.now(UTC))),
        )
        self.conn.commit()

    # --- channel pairing ----------------------------------------------------
    # The one thing in this file that is NOT rebuildable from the markdown: these
    # rows *are* the allowlist (schema.sql). Losing them costs a pairing round,
    # not user data, which is why the file is still an index in spirit.
    #
    # Every timestamp here is written with `utc_iso` and every comparison happens
    # against a value written the same way. That is load-bearing: mixing it with
    # a millisecond form would break the lexicographic ordering the expiry DELETE
    # relies on, since '.' sorts before 'Z'.

    def is_allowed(self, channel: str, sender_id: str) -> bool:
        """Whether this sender has been approved. Numeric id only - the caller
        must never pass a username or display name (see channels/base.py)."""
        row = self.conn.execute(
            "SELECT 1 FROM channel_pairing "
            "WHERE channel = ? AND sender_id = ? AND state = 'approved' LIMIT 1",
            (channel, sender_id),
        ).fetchone()
        return row is not None

    def has_owner(self, channel: str) -> bool:
        """Whether first-run onboarding is over for this channel.

        Distinguishes "nobody has ever been approved" from "an owner exists and
        this is a guest request", which is what lets the pending cap be generous
        exactly once - see channels/pairing.BOOTSTRAP_MAX_PENDING.
        """
        row = self.conn.execute(
            "SELECT 1 FROM channel_pairing WHERE channel = ? AND is_owner = 1 LIMIT 1",
            (channel,),
        ).fetchone()
        return row is not None

    def owner_id(self, channel: str) -> str | None:
        """The approved owner's sender id, or None if nobody has been approved.

        `has_owner` answers whether onboarding happened; this answers who it happened
        with, which is what an *unaddressed* message needs. Under `dm_policy=pairing`
        the channel's own allowlist only ever holds the configured env ids - empty on
        a paired install - so a caller with nobody to name had nobody to send to.
        """
        row = self.conn.execute(
            "SELECT sender_id FROM channel_pairing "
            "WHERE channel = ? AND is_owner = 1 AND state = 'approved' LIMIT 1",
            (channel,),
        ).fetchone()
        return str(row[0]) if row else None

    def create_pairing(
        self,
        channel: str,
        sender_id: str,
        code: str,
        *,
        created_at: datetime,
        expires_at: datetime,
    ) -> bool:
        """Record a pending request. False when the code collided with a live one
        (or the sender already has a row), so the caller can retry with a new code
        instead of an IntegrityError escaping into the inbound poll loop."""
        try:
            self.conn.execute(
                "INSERT INTO channel_pairing "
                "(channel, sender_id, code, state, created_at, expires_at) "
                "VALUES (?, ?, ?, 'pending', ?, ?)",
                (channel, sender_id, code, utc_iso(created_at), utc_iso(expires_at)),
            )
        except sqlite3.IntegrityError:
            self.conn.rollback()
            return False
        self.conn.commit()
        return True

    def pairing_by_code(self, channel: str, code: str) -> sqlite3.Row | None:
        """The pending row holding this code. Scoped by channel, and approved rows
        have their code cleared, so a spent code matches nothing."""
        return self.conn.execute(
            "SELECT * FROM channel_pairing WHERE channel = ? AND code = ?",
            (channel, code),
        ).fetchone()

    def pending_pairings(self, channel: str) -> list[sqlite3.Row]:
        """Requests awaiting approval, oldest first. Includes rows whose deadline
        has passed - call `expire_pairings` first."""
        return self.conn.execute(
            "SELECT * FROM channel_pairing WHERE channel = ? AND state = 'pending' "
            "ORDER BY created_at, sender_id",
            (channel,),
        ).fetchall()

    def approve_pairing(
        self, channel: str, sender_id: str, *, approved_at: datetime
    ) -> bool | None:
        """Approve a pending sender permanently. Returns whether this approval
        bootstrapped the owner, or None if there was nothing pending to approve.

        The owner check and the write are one transaction: two approvals racing on
        a "is there an owner yet" read would otherwise both see none and mint two
        owners. `code` is cleared so it cannot be replayed.
        """
        with self.conn:  # commit on success, roll back on error
            owned = self.conn.execute(
                "SELECT 1 FROM channel_pairing WHERE channel = ? AND is_owner = 1 LIMIT 1",
                (channel,),
            ).fetchone()
            is_owner = owned is None
            cursor = self.conn.execute(
                "UPDATE channel_pairing SET state = 'approved', code = NULL, expires_at = NULL, "
                "approved_at = ?, is_owner = ? WHERE channel = ? AND sender_id = ? "
                "AND state = 'pending'",
                (utc_iso(approved_at), 1 if is_owner else 0, channel, sender_id),
            )
        return is_owner if cursor.rowcount else None

    def expire_pairings(self, channel: str, *, now: datetime) -> int:
        """Delete pending requests whose deadline has passed, returning how many.

        Deleting rather than flagging: `state` admits only 'pending'/'approved'
        (schema.sql is frozen), and a row that is gone is what lets the caller
        read "a row exists" as "this sender has already been sent a code".
        """
        cursor = self.conn.execute(
            "DELETE FROM channel_pairing WHERE channel = ? AND state = 'pending' "
            "AND expires_at IS NOT NULL AND expires_at <= ?",
            (channel, utc_iso(now)),
        )
        self.conn.commit()
        return cursor.rowcount

    def seen_external(self, channel: str, external_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM messages WHERE channel = ? AND external_id = ? LIMIT 1",
            (channel, external_id),
        ).fetchone()
        return row is not None

    # --- tool use -----------------------------------------------------------
    # Not rebuildable from the markdown either (schema.sql): an audit trail of what
    # the machine did, and the standing approvals that let it. Same timestamp
    # discipline as pairing above - every value written with `utc_iso`, so the
    # expiry comparison stays a lexicographic one.

    def record_tool_call(
        self,
        *,
        tool: str,
        arguments: str,
        preview: str,
        verdict: str,
        mode: str,
        reason: str,
        origin: str,
        channel: str,
        sender_id: str | None,
        ran: bool = False,
        ok: bool | None = None,
        output_excerpt: str | None = None,
        elapsed_ms: int | None = None,
        now: datetime | None = None,
    ) -> int:
        """Append one audit row, returning its id.

        Written for refused calls as well as executed ones. A denial that leaves no
        trace is the same as no policy at all when someone later asks what happened.
        """
        # `with`, for the rollback: a write that met another connection's lock leaves its
        # transaction open, the next read pins that snapshot, and then every later write
        # is "locked" until a restart. Same in `finish_tool_call` and `insert_message`.
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO tool_calls (ts, tool, arguments, preview, verdict, mode, reason, "
                "origin, channel, sender_id, ran, ok, output_excerpt, elapsed_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    utc_iso(now or datetime.now(UTC)),
                    tool,
                    arguments,
                    preview,
                    verdict,
                    mode,
                    reason,
                    origin,
                    channel,
                    sender_id,
                    1 if ran else 0,
                    None if ok is None else (1 if ok else 0),
                    output_excerpt,
                    elapsed_ms,
                ),
            )
        return int(cursor.lastrowid or 0)

    def finish_tool_call(
        self,
        row_id: int,
        *,
        ok: bool,
        output_excerpt: str,
        elapsed_ms: int,
        now: datetime | None = None,
    ) -> None:
        """Complete the row a tool's start left behind.

        Until this runs the row says `ran = 1, ok = NULL`: it started, and nobody saw
        it end. `ts` moves to the end as well, which is what it has always meant."""
        with self.conn:
            self.conn.execute(
                "UPDATE tool_calls SET ts = ?, ok = ?, output_excerpt = ?, elapsed_ms = ? "
                "WHERE id = ?",
                (
                    utc_iso(now or datetime.now(UTC)),
                    1 if ok else 0,
                    output_excerpt,
                    elapsed_ms,
                    row_id,
                ),
            )

    def recent_tool_calls(self, limit: int = 20) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM tool_calls ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()

    def tool_runs_since(self, tool: str, *, since: datetime) -> int:
        """How many calls to `tool` ran and succeeded since `since`.

        A refused call and one the tool itself turned down (`ok = 0`) are left out:
        this counts what was actually done, which for `web_search` is what was
        actually sent.
        """
        row = self.conn.execute(
            "SELECT COUNT(*) FROM tool_calls WHERE tool = ? AND ran = 1 AND ok = 1 AND ts >= ?",
            (tool, utc_iso(since)),
        ).fetchone()
        return int(row[0])

    def tool_calls_for_day(self, date: str) -> list[sqlite3.Row]:
        """One local day's tool calls, oldest first - reflection's second input.

        `tool_calls` carries no `log_file`, only a UTC `ts`, so the local day has
        to be recovered rather than looked up. A `BETWEEN` over `ts` would be
        wrong by up to a day in either direction: 23:00Z is already tomorrow
        morning in Seoul. So the SQL window is deliberately loose - a day either
        side, which covers every real offset - and `local_date` decides
        membership, the same function that named the log file this day's messages
        went into.

        Refused and failed calls come back too. What to do with them is the
        caller's question: they carry no output to remember but they are part of
        what the day looked like.
        """
        day = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=UTC)
        rows = self.conn.execute(
            "SELECT * FROM tool_calls WHERE ts >= ? AND ts < ? ORDER BY ts ASC, id ASC",
            (utc_iso(day - timedelta(days=1)), utc_iso(day + timedelta(days=2))),
        ).fetchall()
        return [row for row in rows if local_date(from_iso(row["ts"])) == date]

    def tool_calls_between(self, since: datetime, until: datetime) -> list[sqlite3.Row]:
        """The audit rows of a window, inclusive at both ends, oldest first.

        `tool_calls_for_day` for a session instead of a day: the pass that reads
        one conversation's tool output asks for the calls between its first row
        and its last. Refused and failed calls come back too, as there.
        """
        return self.conn.execute(
            "SELECT * FROM tool_calls WHERE ts >= ? AND ts <= ? ORDER BY ts ASC, id ASC",
            (utc_iso(since), utc_iso(until)),
        ).fetchall()

    def create_tool_approval(
        self,
        *,
        code: str,
        channel: str,
        sender_id: str,
        tool: str,
        arguments: str,
        fingerprint: str,
        preview: str,
        created_at: datetime,
        expires_at: datetime,
    ) -> bool:
        """Record a pending approval. False when the code collided with a live one,
        so the caller retries with a fresh code rather than letting an
        IntegrityError escape into the conversation loop (as `create_pairing` does).
        """
        try:
            self.conn.execute(
                "INSERT INTO tool_approvals (code, channel, sender_id, tool, arguments, "
                "fingerprint, preview, state, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                (
                    code,
                    channel,
                    sender_id,
                    tool,
                    arguments,
                    fingerprint,
                    preview,
                    utc_iso(created_at),
                    utc_iso(expires_at),
                ),
            )
        except sqlite3.IntegrityError:
            self.conn.rollback()
            return False
        self.conn.commit()
        return True

    def count_pending_tool_approvals(self, *, now: datetime) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM tool_approvals WHERE state = 'pending' "
            "AND expires_at > ?",
            (utc_iso(now),),
        ).fetchone()
        return int(row["n"])

    def tool_approval(self, code: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM tool_approvals WHERE code = ?", (code,)
        ).fetchone()

    def pending_tool_approvals(self, *, now: datetime) -> list[sqlite3.Row]:
        """Live pending approvals, oldest first."""
        return self.conn.execute(
            "SELECT * FROM tool_approvals WHERE state = 'pending' AND expires_at > ? "
            "ORDER BY created_at, code",
            (utc_iso(now),),
        ).fetchall()

    def spend_tool_approval(
        self, code: str, *, sender_id: str, denied: bool, now: datetime
    ) -> sqlite3.Row | None:
        """Claim a pending, unexpired approval, returning the row that was claimed.

        Two statements in one transaction, and the `state = 'pending'` in the SELECT
        is what makes it single-use: once the UPDATE has landed, a second attempt
        selects nothing. (An earlier version of this docstring claimed "one statement",
        which was simply wrong about its own mechanism.) `sender_id` is part of the
        WHERE clause because a guest who was allowlisted for conversation must not be
        able to spend an approval addressed to the owner.
        """
        with self.conn:
            row = self.conn.execute(
                "SELECT * FROM tool_approvals WHERE code = ? AND sender_id = ? "
                "AND state = 'pending' AND expires_at > ?",
                (code, sender_id, utc_iso(now)),
            ).fetchone()
            if row is None:
                return None
            self.conn.execute(
                "UPDATE tool_approvals SET state = ?, decided_at = ? WHERE code = ?",
                ("denied" if denied else "spent", utc_iso(now), code),
            )
        return row

    def expire_tool_approvals(self, *, now: datetime) -> int:
        """Delete pending approvals past their deadline, returning how many."""
        cursor = self.conn.execute(
            "DELETE FROM tool_approvals WHERE state = 'pending' AND expires_at <= ?",
            (utc_iso(now),),
        )
        self.conn.commit()
        return cursor.rowcount

    def add_tool_allowlist_entry(self, tool: str, pattern: str, *, now: datetime) -> None:
        """Grant a standing approval. Idempotent - re-granting the same pattern is
        what a user does when they have forgotten they already did."""
        self.conn.execute(
            "INSERT INTO tool_allowlist (tool, pattern, created_at) VALUES (?, ?, ?) "
            "ON CONFLICT (tool, pattern) DO NOTHING",
            (tool, pattern, utc_iso(now)),
        )
        self.conn.commit()

    def tool_allowlist(self, tool: str) -> list[str]:
        return [
            str(row["pattern"])
            for row in self.conn.execute(
                "SELECT pattern FROM tool_allowlist WHERE tool = ? ORDER BY pattern", (tool,)
            )
        ]

    def all_tool_allowlist(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM tool_allowlist ORDER BY tool, pattern"
        ).fetchall()

    def remove_tool_allowlist_entry(self, pattern: str) -> int:
        """Revoke a standing approval, returning how many rows went.

        By pattern across every tool rather than by (tool, pattern): the user typing
        this has seen `git status` in a list and should not also have to know which
        tool it belongs to.
        """
        cursor = self.conn.execute(
            "DELETE FROM tool_allowlist WHERE pattern = ?", (" ".join(pattern.split()),)
        )
        self.conn.commit()
        return cursor.rowcount

    # Per-tool grants, the other standing axis. `'*'` rather than an import of
    # `daemon.tools.policy.ANY_CHANNEL`: memory is foundation and the tool layer
    # sits above it, so importing upwards to share one character would invert the
    # layering - the same trade `config.py` takes with the voice sensitivities.

    def add_tool_grant(self, tool: str, *, channel: str = "*", now: datetime) -> None:
        """Grant a whole tool. Idempotent, for the reason
        `add_tool_allowlist_entry` is."""
        self.conn.execute(
            "INSERT INTO tool_grants (tool, channel, created_at) VALUES (?, ?, ?) "
            "ON CONFLICT (tool, channel) DO NOTHING",
            (tool, channel, utc_iso(now)),
        )
        self.conn.commit()

    def tool_grants(self, tool: str) -> list[str]:
        """Channels this tool is granted on, `'*'` meaning all of them.

        Read on every decision rather than cached: the row may be written by
        something else - a web admin, another process - into a database this one
        already has open, and a grant that needed a restart would be a setting
        that lies.
        """
        return [
            str(row["channel"])
            for row in self.conn.execute(
                "SELECT channel FROM tool_grants WHERE tool = ? ORDER BY channel", (tool,)
            )
        ]

    def all_tool_grants(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM tool_grants ORDER BY tool, channel"
        ).fetchall()

    def remove_tool_grant(self, tool: str) -> int:
        """Revoke a tool everywhere, returning how many rows went.

        By tool and not by (tool, channel), for the reason
        `remove_tool_allowlist_entry` takes the whole pattern: someone revoking a
        grant wants the tool to stop, and leaving one channel's row behind would
        be a revocation that did not revoke.
        """
        cursor = self.conn.execute("DELETE FROM tool_grants WHERE tool = ?", (tool,))
        self.conn.commit()
        return cursor.rowcount

    # --- delegated tasks - async work queue ----------------------------------

    def enqueue_task(
        self,
        *,
        request: str,
        origin: str,
        channel: str,
        sender_id: str | None,
        now: datetime | None = None,
    ) -> int:
        """Insert a queued task, returning its id."""
        cursor = self.conn.execute(
            "INSERT INTO delegated_tasks (request, status, created_ts, origin, channel, sender_id) "
            "VALUES (?, 'queued', ?, ?, ?, ?)",
            (request, utc_iso(now or datetime.now(UTC)), origin, channel, sender_id),
        )
        self.conn.commit()
        return int(cursor.lastrowid or 0)

    def claim_next_queued(self, *, now: datetime | None = None) -> sqlite3.Row | None:
        """Flip the oldest queued row to running and return it, atomically."""
        row = self.conn.execute(
            "SELECT * FROM delegated_tasks WHERE status='queued' ORDER BY id LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        self.conn.execute(
            "UPDATE delegated_tasks SET status='running' WHERE id=?", (row["id"],)
        )
        self.conn.commit()
        return self.conn.execute(
            "SELECT * FROM delegated_tasks WHERE id=?", (row["id"],)
        ).fetchone()

    def mark_task_done(
        self, task_id: int, result: str, *, now: datetime | None = None
    ) -> None:
        """Mark a task as done with its result."""
        self.conn.execute(
            "UPDATE delegated_tasks SET status='done', result=?, finished_ts=? WHERE id=?",
            (result, utc_iso(now or datetime.now(UTC)), task_id),
        )
        self.conn.commit()

    def mark_task_failed(
        self, task_id: int, error: str, *, now: datetime | None = None
    ) -> None:
        """Mark a task as failed with its error message."""
        self.conn.execute(
            "UPDATE delegated_tasks SET status='failed', error=?, finished_ts=? WHERE id=?",
            (error, utc_iso(now or datetime.now(UTC)), task_id),
        )
        self.conn.commit()

    def pending_tasks(self) -> list[sqlite3.Row]:
        """Every row still queued or running, oldest first."""
        return self.conn.execute(
            "SELECT * FROM delegated_tasks WHERE status IN ('queued', 'running') ORDER BY id"
        ).fetchall()

    def schema_version(self) -> int | None:
        """None for a database that has no version recorded yet - including a
        brand new file, where the table itself does not exist so the version has
        to be read before schema.sql has had a chance to create it."""
        exists = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'"
        ).fetchone()
        if exists is None:
            return None
        row = self.conn.execute("SELECT MAX(version) AS version FROM schema_version").fetchone()
        return None if row["version"] is None else int(row["version"])

    # --- messages -----------------------------------------------------------

    def insert_message(
        self,
        message: LoggedMessage,
        *,
        log_file: str,
        external_id: str | None = None,
        reindexed: bool = False,
        quality: str = "ok",
        quality_reason: str | None = None,
        quality_by: str = "classifier",
    ) -> int:
        """Mirror one already-written markdown record. `log_file` points back at
        the original so a row can always be traced to the file it came from.

        The three `quality*` arguments are the door's label
        (`daemon/memory/quality.py`). They default to what the schema defaults to;
        a caller passes them only when it already knows better than "ok" at the
        moment of the insert."""
        with self.conn:
            cursor = self.conn.execute(
                _INSERT_MESSAGE,
                (
                    utc_iso(message.ts),
                    message.role,
                    message.content,
                    message.origin,
                    message.session_kind,
                    message.modality,
                    message.channel,
                    message.sender_id,
                    log_file,
                    external_id,
                    1 if reindexed else 0,
                    quality,
                    quality_reason,
                    quality_by,
                    message.session_id,
                ),
            )
        return int(cursor.lastrowid or 0)

    # --- the door: quality labels (daemon/memory/quality.py) ----------------

    def set_message_quality(
        self, message_id: int, quality: str, reason: str | None, *, by: str
    ) -> bool:
        """Label one row. False, and nothing changed, when the classifier asks to
        relabel a row the owner has already ruled on, or the row does not exist.

        The stickiness is in the WHERE clause rather than in a read-then-write,
        so there is no window in which an owner's flip and a session-end pass can
        interleave and the classifier win: `quality_by = 'owner'` is only ever
        overwritten by another owner write.

        **This writes the mirror only.** A label that must survive a rebuild has
        to reach `memory/quality.jsonl` first - `quality.QualityDoor.label` is the
        write-through, and the one caller that may skip it is `reindex`, which is
        copying the sidecar back.
        """
        guard = "" if by == "owner" else " AND quality_by != 'owner'"
        cursor = self.conn.execute(
            "UPDATE messages SET quality = ?, quality_reason = ?, quality_by = ? "
            f"WHERE id = ?{guard}",
            (quality, reason, by, int(message_id)),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def voice_session_rows(self, since: datetime) -> list[sqlite3.Row]:
        """What a voice session has written since `since`, in reading order.

        `session_kind = 'voice'` and not `modality`: the proactive line a session
        was opened to say is `session_kind = 'proactive'` with a voice modality,
        and it is the daemon's own sentence, not part of what was overheard.
        Rendered with `utc_iso` for the reason given above `last_conversation_at`.
        """
        return self.conn.execute(
            "SELECT * FROM messages WHERE session_kind = 'voice' AND ts >= ? "
            "ORDER BY ts ASC, id ASC",
            (utc_iso(since),),
        ).fetchall()

    def messages_in_log_file(self, log_file: str) -> list[sqlite3.Row]:
        """Every mirrored row of one markdown file. `reindex` reads this to put
        the sidecar's labels back on rows that are identified by
        `(log_file, ts, sha1(content))`, never by an id a rebuild reassigns."""
        return self.conn.execute(
            "SELECT * FROM messages WHERE log_file = ? ORDER BY ts ASC, id ASC",
            (log_file,),
        ).fetchall()

    def labelled_messages(self, limit: int = 200) -> list[sqlite3.Row]:
        """Rows the door set aside, and rows the owner ruled on, newest first.

        What the admin shows: every label has to be visible to be reversible, and
        an owner's own "keep this" stays listed so it can be undone too.
        """
        return self.conn.execute(
            "SELECT * FROM messages WHERE quality != 'ok' OR quality_by = 'owner' "
            "ORDER BY ts DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    def count_messages_by_quality(self) -> dict[str, int]:
        """`{quality: rows}` over the whole mirror, absent labels as 0."""
        counts = {"ok": 0, "ambient": 0, "noise": 0}
        for row in self.conn.execute(
            "SELECT quality, COUNT(*) AS n FROM messages GROUP BY quality"
        ):
            counts[row["quality"]] = int(row["n"])
        return counts

    def count_embeddings(self, model: str) -> int:
        """How many vectors this model has. A COUNT, not a load: the point of the
        number is observability, and reading it off the in-memory cache made it
        lag behind reality in the one direction that hides progress."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM embeddings WHERE model = ?", (model,)
        ).fetchone()
        return int(row["n"])

    def count_for_log_file(self, log_file: str) -> int:
        """How many rows this markdown file has been mirrored into. The log is
        append-only, so the mirror being short always means a missing tail."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM messages WHERE log_file = ?", (log_file,)
        ).fetchone()
        return int(row["n"])

    def recent(self, limit: int = 20) -> list[sqlite3.Row]:
        """The last `limit` messages, oldest first - i.e. in reading order, ready
        to become a context window. `id` breaks ties because several messages can
        share a whole-second timestamp."""
        rows = self.conn.execute(
            "SELECT * FROM messages ORDER BY ts DESC, id DESC LIMIT ?", (limit,)
        ).fetchall()
        rows.reverse()
        return rows

    def newest_message(self, *, until: datetime) -> sqlite3.Row | None:
        """The last message written at or before `until`, whoever wrote it. The
        bound is for a replay, which steps the clock over a log that runs on."""
        return self.conn.execute(
            "SELECT * FROM messages WHERE ts <= ? ORDER BY ts DESC, id DESC LIMIT 1",
            (utc_iso(until),),
        ).fetchone()

    def messages_by_ids(self, ids: Sequence[int]) -> dict[int, sqlite3.Row]:
        """Rows for a set of ids, keyed by id. The vector lane produces ids and
        needs the text and timestamp back; returning a mapping keeps the caller
        from re-deriving the order it already knows."""
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        rows = self.conn.execute(
            f"SELECT * FROM messages WHERE id IN ({placeholders})", tuple(ids)
        ).fetchall()
        return {int(row["id"]): row for row in rows}

    def mark_recalled(self, ids: Sequence[int]) -> None:
        """Flag rows that recall put in front of the model.

        **Nothing reads this flag any more** (2026-08-05). It existed for
        docs/PLAN.md 4.2 hygiene rule 2, which excluded flagged rows from
        `messages_for_day` permanently; that exclusion cost 29 of 38 messages on a
        real day and blocked no loop, so it is gone and the reasoning is written
        out in `messages_for_day`. The write stays because "recall has surfaced
        this row" is a true and cheap thing to record, and because deleting a
        column from a frozen schema is a bigger decision than this was.

        **Do not reinstate a reflection filter on it** without reading that
        docstring first: the input it removes is exactly what persona evolution
        runs on. Note also that this UPDATE fires `messages_au`, which rewrites the
        row's FTS entry with identical content - correct, just not free.
        """
        if not ids:
            return
        self.conn.executemany(
            "UPDATE messages SET recalled = 1 WHERE id = ? AND recalled = 0",
            [(int(i),) for i in ids],
        )
        self.conn.commit()

    # --- v12: sessions (docs/adr/0028) ---------------------------------------

    def session_rows(self, session_id: str) -> list[sqlite3.Row]:
        """Every message of one session, in reading order.

        Unfiltered on purpose - overheard rows, forwarded rows and rebuilt ones
        all come back. Which of them may be evidence is the reader's rule
        (`reflection._usable`), and a reader cannot apply it to rows it was never
        handed.
        """
        return self.conn.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY ts ASC, id ASC",
            (session_id,),
        ).fetchall()

    def last_session(self, surface: Literal["text", "voice"]) -> tuple[str, datetime] | None:
        """The newest session of a surface, and when its newest row was written -
        what a restart needs to carry a typed conversation on instead of splitting
        it in two.

        `text` is `session_kind = 'interactive'`. Rows with no session are looked
        past, not taken as the end of the one before them: a delegated task runs
        through the text loop and writes `interactive` rows that belong to no
        conversation (`daemon/delegation.py`), and one of those being the newest
        row at a restart would otherwise cut the owner's conversation in two. None
        when the surface has no row with a session - no rows at all, or only ones
        written before v12.
        """
        kind = "interactive" if surface == "text" else "voice"
        row = self.conn.execute(
            "SELECT session_id, ts FROM messages "
            "WHERE session_kind = ? AND session_id IS NOT NULL "
            "ORDER BY ts DESC, id DESC LIMIT 1",
            (kind,),
        ).fetchone()
        if row is None:
            return None
        return str(row["session_id"]), from_iso(row["ts"])

    def sessions_between(self, since: datetime, until: datetime) -> list[sqlite3.Row]:
        """The sessions with a message in a window (inclusive at both ends), as
        `session_id, first_ts, last_ts, rows`, earliest first.

        Each is reported **whole**: `first_ts`, `last_ts` and `rows` cover every
        message of the session, also the ones outside the window. A conversation
        that began at 23:50 and ran past midnight is one session whichever day
        asks, so a reader keyed on the session cannot be handed half of it twice.
        Rows with no session are not in any.
        """
        return self.conn.execute(
            'SELECT session_id, MIN(ts) AS first_ts, MAX(ts) AS last_ts, COUNT(*) AS "rows" '
            "FROM messages WHERE session_id IN ("
            "  SELECT session_id FROM messages "
            "  WHERE session_id IS NOT NULL AND ts >= ? AND ts <= ?"
            ") GROUP BY session_id ORDER BY first_ts ASC, session_id ASC",
            (utc_iso(since), utc_iso(until)),
        ).fetchall()

    def assign_sessions(self, quiet: timedelta) -> int:
        """Give rebuilt rows a guessed session, returning how many rows got one.

        The markdown keeps no session, so after `daemon reindex` every restored
        message and action record has `session_id` NULL. They are read as one
        timeline, cut wherever more than `quiet` passes between two rows, and
        each stretch gets an `r…` id from its first row.

        Only rows with `reindexed = 1` and no session: a row observed live keeps
        what was observed, NULL included. A guess, and marked as one by the
        letter - nothing rebuilt is evidence anyway (CONTRACTS 1).
        """
        rows = self.conn.execute(
            "SELECT 'messages' AS source, id, ts FROM messages "
            "WHERE session_id IS NULL AND reindexed = 1 "
            "UNION ALL "
            "SELECT 'actions' AS source, id, ts FROM actions "
            "WHERE session_id IS NULL AND reindexed = 1 "
            "ORDER BY ts ASC, source DESC, id ASC"
        ).fetchall()
        current = ""
        previous: datetime | None = None
        assigned: dict[str, list[tuple[str, int]]] = {"messages": [], "actions": []}
        for row in rows:
            at = from_iso(row["ts"])
            if previous is None or at - previous > quiet:
                current = make_session_id("rebuilt", at)
            previous = at
            assigned[row["source"]].append((current, int(row["id"])))
        with self.conn:
            for table, pairs in assigned.items():
                # No FTS column changes, but `messages_au` / `actions_au` still
                # rewrite each row's index entry - correct, and a rebuild is the
                # one place that cost is paid in bulk.
                self.conn.executemany(
                    f"UPDATE {table} SET session_id = ? WHERE id = ? AND session_id IS NULL",
                    pairs,
                )
        return len(rows)

    def session_has_outside(self, session_id: str) -> bool:
        """Whether text the owner did not write came into this session.

        Narrow, and by structure only (docs/adr/0028): an action record whose
        tool brings outside content in (`actions.outside = 1`), or a message
        that was forwarded (`origin = 'untrusted'`). A command, a search of the
        owner's own records and an old row recall showed again are none of
        those - counting them would make almost every session that uses its
        memory one that cannot write to it.
        """
        row = self.conn.execute(
            "SELECT EXISTS (SELECT 1 FROM actions WHERE session_id = ? AND outside = 1) "
            "OR EXISTS (SELECT 1 FROM messages WHERE session_id = ? AND origin = 'untrusted')",
            (session_id, session_id),
        ).fetchone()
        return bool(row[0])

    # --- v12: action records (docs/adr/0028) ---------------------------------
    # The mirror of the markdown's `action` records, as `messages` is of what was
    # said. `tool_calls` above is the audit and is not this: see schema.sql.

    def insert_action(
        self,
        *,
        ts: datetime,
        tool: str,
        arguments: str,
        result: str,
        ok: bool,
        outside: bool,
        session_id: str | None,
        session_kind: str,
        modality: str,
        channel: str,
        log_file: str,
        reindexed: bool = False,
    ) -> int:
        """Mirror one already-written `action` record, returning its id.

        `arguments` is JSON text and the column refuses anything else.
        `reindexed` marks a row rebuilt from the markdown, whose `outside` and
        `session_kind` the file could not supply. `with`, for the rollback - see
        `record_tool_call`.
        """
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO actions (ts, tool, arguments, result, ok, outside, session_id, "
                "session_kind, modality, channel, log_file, reindexed) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    utc_iso(ts),
                    tool,
                    arguments,
                    result,
                    1 if ok else 0,
                    1 if outside else 0,
                    session_id,
                    session_kind,
                    modality,
                    channel,
                    log_file,
                    1 if reindexed else 0,
                ),
            )
        return int(cursor.lastrowid or 0)

    def actions_for_session(self, session_id: str) -> list[sqlite3.Row]:
        """One session's action records, oldest first. Unfiltered, like
        `session_rows`."""
        return self.conn.execute(
            "SELECT * FROM actions WHERE session_id = ? ORDER BY ts ASC, id ASC",
            (session_id,),
        ).fetchall()

    def actions_between(self, since: datetime, until: datetime) -> list[sqlite3.Row]:
        """Action records in a window, inclusive at both ends, oldest first."""
        return self.conn.execute(
            "SELECT * FROM actions WHERE ts >= ? AND ts <= ? ORDER BY ts ASC, id ASC",
            (utc_iso(since), utc_iso(until)),
        ).fetchall()

    def actions_by_ids(self, ids: Sequence[int]) -> dict[int, sqlite3.Row]:
        """Rows for a set of action ids, keyed by id; an unknown id is absent."""
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        rows = self.conn.execute(
            f"SELECT * FROM actions WHERE id IN ({placeholders})", tuple(int(i) for i in ids)
        ).fetchall()
        return {int(row["id"]): row for row in rows}

    def count_actions_for_log_file(self, log_file: str) -> int:
        """How many action records of this markdown file are mirrored. Counted
        apart from `count_for_log_file`: the two kinds of record go to two
        tables, so a rebuild compares each against its own tail."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM actions WHERE log_file = ?", (log_file,)
        ).fetchone()
        return int(row["n"])

    def search_actions_fts(self, match_query: str, limit: int) -> list[tuple[sqlite3.Row, float]]:
        """Action records whose tool name or arguments match, best first.

        The result text is not indexed (schema.sql). Nothing is filtered here:
        the row carries `outside` and `reindexed`, and whether those may be
        shown is the caller's rule. `match_query` is FTS5 syntax and a malformed
        one is logged and answered with nothing, as in `search_fts`.
        """
        try:
            rows = self.conn.execute(
                "SELECT a.*, bm25(actions_fts) AS rank FROM actions_fts "
                "JOIN actions a ON a.id = actions_fts.rowid "
                "WHERE actions_fts MATCH ? ORDER BY rank LIMIT ?",
                (match_query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            logger.warning("recall: sqlite rejected FTS query %r", match_query)
            return []
        return [(row, float(row["rank"])) for row in rows]

    # --- keyword search -----------------------------------------------------

    def search_fts(self, match_query: str, limit: int) -> list[tuple[sqlite3.Row, float]]:
        """FTS5 hits with their bm25 rank, best first.

        `match_query` must already be valid FTS5 *query syntax*, not raw user
        text - FTS5 parses bound values as syntax, so quoting is the caller's job
        (see `recall.fts_query`). A malformed query is an OperationalError, which
        is caught here rather than allowed to kill a conversation turn: keyword
        recall going quiet is recoverable, a raised exception mid-turn is not.
        """
        try:
            rows = self.conn.execute(
                "SELECT m.*, bm25(messages_fts) AS rank FROM messages_fts "
                "JOIN messages m ON m.id = messages_fts.rowid "
                # The door (daemon/memory/quality.py): overheard speech and
                # transcription noise stay in the mirror and never come back as a
                # memory. Filtered here rather than after the LIMIT, so a pool
                # cannot be spent on rows that will be thrown away.
                "WHERE messages_fts MATCH ? AND m.quality = 'ok' ORDER BY rank LIMIT ?",
                (match_query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            logger.warning("recall: sqlite rejected FTS query %r", match_query)
            return []
        return [(row, float(row["rank"])) for row in rows]

    # --- embeddings ---------------------------------------------------------

    def upsert_embedding(self, message_id: int, model: str, vector: Sequence[float]) -> None:
        """Store one vector as a raw float32 BLOB.

        Normalisation belongs to the embedder (llm/base.py), not here; this method
        stores what it is given. `load_embeddings` re-normalises on the way out,
        which is where the dot-product-as-cosine invariant is actually relied on.
        """
        array = np.asarray(vector, dtype=np.float32)
        if array.ndim != 1 or array.size == 0:
            raise ValueError(f"embedding for message {message_id} has shape {array.shape}")
        self.conn.execute(
            "INSERT INTO embeddings (message_id, model, dim, vector, created_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (message_id) DO UPDATE SET model = excluded.model, "
            "dim = excluded.dim, vector = excluded.vector, created_at = excluded.created_at",
            (
                int(message_id),
                model,
                int(array.size),
                array.tobytes(),
                utc_iso(datetime.now(UTC)),
            ),
        )
        self.conn.commit()

    def load_embeddings(self, model: str) -> tuple[list[int], np.ndarray]:
        """Every vector for one model as (message ids, (N, dim) matrix).

        Rows are L2-normalised here so recall can score with a plain dot product.
        Rows whose width disagrees with the newest row are dropped: re-tagging a
        model without renaming it would otherwise mix two vector spaces into one
        matrix, and `frombuffer` would fail on the reshape rather than degrade.
        """
        newest = self.conn.execute(
            "SELECT dim FROM embeddings WHERE model = ? ORDER BY message_id DESC LIMIT 1",
            (model,),
        ).fetchone()
        if newest is None:
            return [], np.zeros((0, 0), dtype=np.float32)

        dim = int(newest["dim"])
        rows = self.conn.execute(
            "SELECT message_id, vector FROM embeddings WHERE model = ? AND dim = ? "
            "ORDER BY message_id",
            (model, dim),
        ).fetchall()

        ids = [int(row["message_id"]) for row in rows]
        matrix = np.zeros((len(ids), dim), dtype=np.float32)
        for index, row in enumerate(rows):
            matrix[index] = np.frombuffer(row["vector"], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        np.divide(matrix, norms, out=matrix, where=norms > 0)
        return ids, matrix

    def messages_without_embedding(self, model: str, limit: int) -> list[sqlite3.Row]:
        """Messages this model has not embedded yet, oldest first. The backfill
        path after a re-index or a model change."""
        return self.conn.execute(
            "SELECT m.id, m.content FROM messages m "
            "LEFT JOIN embeddings e ON e.message_id = m.id AND e.model = ? "
            # Newest first. Recency decay gives recent messages the highest
            # scores, so a backfill that stops early must have covered those
            # rather than the oldest history.
            "WHERE e.message_id IS NULL ORDER BY m.id DESC LIMIT ?",
            (model, limit),
        ).fetchall()

    def delete_embeddings(self, model: str) -> int:
        """Drop one model's vectors. Safe by construction - the vectors are an
        index, re-derivable from the markdown - and the way a model change is
        rolled out without mixing vector spaces."""
        cursor = self.conn.execute("DELETE FROM embeddings WHERE model = ?", (model,))
        self.conn.commit()
        return cursor.rowcount

    # --- M2: the curated tier -----------------------------------------------

    def insert_entry(
        self,
        *,
        body: str,
        importance: int,
        trigger_phrases: Sequence[str],
        origin: str,
        session_kind: str,
        modality: str,
        now: datetime,
        supersession_key: str | None = None,
        supersedes: int | None = None,
        source_file: str | None = None,
        source_anchor: str | None = None,
        kind: str | None = None,
        observed_at: datetime | None = None,
        evidence: Sequence[int] = (),
        source: str = "conversation",
        valid_until: str | None = None,
        route: str = "nightly",
        session_id: str | None = None,
        evidence_actions: Sequence[int] = (),
        quote: str | None = None,
        status: Literal["active", "pending"] = "active",
        commit: bool = True,
    ) -> int:
        """Add one curated fact and retire whatever it supersedes, in ONE
        transaction.

        `route`, `session_id`, `evidence_actions` and `quote` are the v12 columns
        (docs/adr/0028): which write path stored the row, in which conversation,
        the action records whose arguments it rests on, and the owner's words
        verbatim. They only ever arrive as arguments, like the v10 ones below.

        `status="pending"` stores a row that is not in force yet - remembered in a
        session that had read text the owner did not write. **It retires
        nothing**: the fact holding its key stays active (the unique index only
        covers active rows), and `supersedes` is written to `replaces` and left
        there. `promote_entry` applies both when the row becomes active.

        `kind`, `observed_at`, `evidence`, `source` and `valid_until` are the v10
        columns (docs/adr/0022) and, like `importance`, only ever arrive as
        arguments from code - never parsed out of prose (non-negotiable 3).
        `last_confirmed_at` starts equal to `observed_at`: the message that
        produced a fact is also the first one to confirm it, and `confirm_entry`
        moves it from there. Both stay NULL when the caller knows no
        `observed_at`, which is what a rebuilt row looks like and what
        `curated.stamp` renders as "확인 안 됨". `valid_until` is a LOCAL date
        'YYYY-MM-DD', compared as text.

        Atomic because the unique index on `supersession_key` only permits one
        active row per key: as two commits there is a window with no active row for
        that key, and if the second then fails the fact is gone from the mirror
        entirely. All of it or none of it.

        The order inside is forced by that same index - retire, insert, then point
        the retired row at its replacement. Inserting first raises
        `UNIQUE constraint failed` before anything has been retired, which is the
        index doing its job.

        `commit=False` leaves the transaction open so the caller can write the
        markdown *before* the mirror is durable, which is what non-negotiable 1
        requires. This connection then sees its own uncommitted rows, so the
        caller can render the file from the post-insert state without
        reimplementing the ordering. The caller owns the commit and the rollback -
        see `memory.curated.CuratedMemory.add`.

        `supersedes` names a row directly, which is how reflection retires a fact
        the model chose to update (ADR 0010). It is *additional* to the key match,
        not an alternative: a fact can both replace row 4 and carry a key row 7
        holds, and retiring only one of them would hit the unique index. Both
        retire into the new row. Already-retired ids are the caller's to reject -
        this only ever retires what is active, so a settled `superseded_by`
        pointer cannot be moved.
        """
        stamp = utc_iso(now)
        observed = utc_iso(observed_at) if observed_at is not None else None
        try:
            # The retire set is *read* below and acted on immediately after, so the
            # read has to be under the write lock. sqlite's legacy transaction
            # handling opens the implicit BEGIN on the first write, which left that
            # SELECT in autocommit - a check-then-act across connections, and
            # `daemon reflect` during the 04:00 pass is two connections. Measured
            # lock hold for one supersession is 0.5-2.7ms against the 300ms
            # busy_timeout set in `apply_schema`, so taking it earlier costs
            # nothing a second writer would notice.
            if not self.conn.in_transaction:
                self.conn.execute("BEGIN IMMEDIATE")
            previous = (
                []
                if status == "pending"
                else [
                    int(row["id"])
                    for row in self.conn.execute(
                        "SELECT id FROM memory_entries WHERE status = 'active' "
                        "AND (id = ? OR (supersession_key IS NOT NULL AND supersession_key = ?))",
                        (supersedes, supersession_key),
                    ).fetchall()
                ]
            )
            for entry_id in previous:
                # `status_reason` is what `## 이력` and the admin read to tell a
                # fact that was replaced from one that was withdrawn or aged out.
                # `status_by` is left alone: this method does not know whether
                # reflection, consolidation or a correction asked.
                self.conn.execute(
                    "UPDATE memory_entries SET status = 'retired', "
                    "status_reason = 'superseded', updated_at = ? WHERE id = ?",
                    (stamp, entry_id),
                )

            cursor = self.conn.execute(
                "INSERT INTO memory_entries "
                "(body, importance, trigger_phrases, origin, session_kind, modality,"
                " created_at, updated_at, supersession_key, source_file, source_anchor,"
                " kind, observed_at, last_confirmed_at, evidence, source, valid_until,"
                " status, route, session_id, evidence_actions, quote, replaces) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    body,
                    importance,
                    json.dumps(list(trigger_phrases), ensure_ascii=False),
                    origin,
                    session_kind,
                    modality,
                    stamp,
                    stamp,
                    supersession_key,
                    source_file,
                    source_anchor,
                    kind,
                    observed,
                    observed,
                    json.dumps([int(message_id) for message_id in evidence]),
                    source,
                    valid_until,
                    status,
                    route,
                    session_id,
                    json.dumps([int(action_id) for action_id in evidence_actions]),
                    quote,
                    supersedes if status == "pending" else None,
                ),
            )
            new_id = int(cursor.lastrowid or 0)
            for entry_id in previous:
                self.conn.execute(
                    "UPDATE memory_entries SET superseded_by = ? WHERE id = ?",
                    (new_id, entry_id),
                )
        except Exception:
            # Discards the retire too. Without this a failed insert would leave
            # the old fact retired and nothing active for its key.
            self.conn.rollback()
            raise
        if commit:
            self.conn.commit()
        return new_id

    def active_entries(
        self,
        limit: int = 50,
        today: str | None = None,
        *,
        kinds: Literal["facts", "instructions", "all"] = "facts",
    ) -> list[sqlite3.Row]:
        """The curated tier, most important first, then most recent.

        `kinds` defaults to the facts and leaves standing instructions
        (`kind = 'instruction'`, docs/adr/0028) out, which is what every caller
        older than v12 means: an instruction read as a fact would be aged,
        consolidated and injected as something the owner *is*. `active_instructions`
        is the read for those, in the order they need.

        Ordered by importance rather than recency because this tier is *always*
        injected under a budget (docs/PLAN.md 4.1): when the budget truncates, it
        must drop the least important fact, not the oldest one.

        A fact whose `valid_until` is before the local today is left out even
        while its row still says 'active'. `expire_due` is what moves the row,
        and it runs at boot and inside every `core.md` rewrite - but this read is
        the one that reaches the model, so it must not depend on that having
        happened yet: a flight that landed while the daemon was down is not
        offered as upcoming on the first turn after boot.

        `today` (a LOCAL date 'YYYY-MM-DD') defaults to the clock's, which is
        what every read for a prompt wants. A `core.md` rewrite passes its own:
        it has just run `expire_due` with the caller's date, and filtering here
        by a different one would leave a row whose `valid_until` falls between
        the two in neither section of the file while still active in the mirror.
        """
        which = {
            "facts": "AND (kind IS NULL OR kind != 'instruction') ",
            "instructions": "AND kind = 'instruction' ",
            "all": "",
        }[kinds]
        return self.conn.execute(
            "SELECT * FROM memory_entries WHERE status = 'active' "
            f"{which}"
            "AND (valid_until IS NULL OR valid_until >= ?) "
            "ORDER BY importance DESC, updated_at DESC, id DESC LIMIT ?",
            (today or local_date(clock.now()), limit),
        ).fetchall()

    def active_instructions(self, limit: int = 30) -> list[sqlite3.Row]:
        """Standing instructions in force, the one the owner said last first.

        Not `active_entries`' order: when a budget cuts this list, the one that
        must survive is the latest thing the owner asked for, not the one a model
        scored highest. An instruction given an end date leaves on it, as a fact
        does.

        "Last" is when it was said (`observed_at`, or `created_at` on a row with
        none), never `updated_at`: a promote, a restore and a rebuild all move
        that, and the prompt reads the upper line as the one that wins - an older
        instruction put back would overrule the one that corrected it
        (docs/adr/0028, corrections of 2027-01-01). Or when it was last said again
        (`last_confirmed_at`), if that is later (`instruction_said`): the owner
        repeating an older instruction is asking for it over the ones since
        (review round 1).
        """
        return self.conn.execute(
            "SELECT * FROM memory_entries WHERE status = 'active' AND kind = 'instruction' "
            "AND (valid_until IS NULL OR valid_until >= ?) "
            "ORDER BY COALESCE(MAX(observed_at, last_confirmed_at), observed_at, "
            "last_confirmed_at, created_at) DESC, id DESC LIMIT ?",
            (local_date(clock.now()), limit),
        ).fetchall()

    def pending_entries(self, limit: int = 200) -> list[sqlite3.Row]:
        """Memories stored and not yet in force, oldest first."""
        return self.conn.execute(
            "SELECT * FROM memory_entries WHERE status = 'pending' "
            "ORDER BY created_at ASC, id ASC LIMIT ?",
            (limit,),
        ).fetchall()

    def sessions_with_remembered(self) -> list[str]:
        """The sessions holding a memory the conversation stored itself that is
        waiting or in force, oldest first. Which of them a pass has ruled on is
        not a column: the caller takes out the ones with a marker
        (`reflection.settled_sessions`)."""
        rows = self.conn.execute(
            "SELECT session_id, MIN(id) AS first FROM memory_entries "
            "WHERE route = 'remember' AND session_id IS NOT NULL "
            "AND status IN ('pending', 'active') GROUP BY session_id ORDER BY first ASC"
        ).fetchall()
        return [str(row["session_id"]) for row in rows]

    def entries_for_session(self, session_id: str, *, route: str) -> list[sqlite3.Row]:
        """What one write path stored for one session, in every status, oldest
        first. `route='remember'` is what the conversation itself saved, which a
        later pass still has to verify."""
        return self.conn.execute(
            "SELECT * FROM memory_entries WHERE session_id = ? AND route = ? ORDER BY id ASC",
            (session_id, route),
        ).fetchall()

    def promote_entry(self, entry_id: int, *, when: datetime, commit: bool = True) -> bool:
        """Put a pending memory in force. False, and nothing changed, when there
        is no such row or it is not pending.

        This is where a pending row's supersession finally happens: the active
        fact holding its `supersession_key` and the fact `replaces` names are
        retired into it (`status_reason = 'superseded'`, `superseded_by` set),
        exactly as `insert_entry` would have done had the row been stored active.
        Retire first, then activate - the unique index on the key forces that
        order. `replaces` is cleared: once applied, the pointer lives on the rows
        it retired, the way it does for a fact that was never pending.

        One transaction, read under the write lock for the reason `insert_entry`
        gives. `commit=False` leaves it open for a caller that rewrites `core.md`
        before the mirror becomes durable (non-negotiable 1) - on a hit only; a
        miss leaves no transaction behind that this call opened.

        **`commit=True`, the default, makes the promotion durable in the mirror
        alone.** `core.md` is not rewritten: the row stays under `## 확인 대기` in
        the file while it is active in sqlite, until some later write of the tier
        re-renders it. That is the order non-negotiable 1 forbids, so nothing
        outside a test calls it that way - `memory.curated.CuratedMemory.promote`
        is the door, and it passes `commit=False`. And if this call found a
        transaction already open, `commit=True` commits whatever the caller had
        pending in it as well.
        """
        stamp = utc_iso(when)
        opened = not self.conn.in_transaction
        try:
            if opened:
                self.conn.execute("BEGIN IMMEDIATE")
            row = self.conn.execute(
                "SELECT supersession_key, replaces FROM memory_entries "
                "WHERE id = ? AND status = 'pending'",
                (int(entry_id),),
            ).fetchone()
            if row is not None:
                previous = [
                    int(old["id"])
                    for old in self.conn.execute(
                        "SELECT id FROM memory_entries WHERE status = 'active' "
                        "AND (id = ? OR (supersession_key IS NOT NULL AND supersession_key = ?))",
                        (row["replaces"], row["supersession_key"]),
                    ).fetchall()
                ]
                for old_id in previous:
                    self.conn.execute(
                        "UPDATE memory_entries SET status = 'retired', "
                        "status_reason = 'superseded', superseded_by = ?, updated_at = ? "
                        "WHERE id = ?",
                        (int(entry_id), stamp, old_id),
                    )
                self.conn.execute(
                    "UPDATE memory_entries SET status = 'active', replaces = NULL, "
                    "updated_at = ? WHERE id = ?",
                    (stamp, int(entry_id)),
                )
        except Exception:
            self.conn.rollback()
            raise
        if row is None:
            # A miss wrote nothing. The transaction this call opened is closed
            # again whatever `commit` says: a caller told False has nothing to
            # commit and would otherwise be left holding the write lock. One the
            # caller opened is the caller's.
            if opened:
                self.conn.rollback()
            return False
        if commit:
            self.conn.commit()
        return True

    def history_entries(self, limit: int = 200) -> list[sqlite3.Row]:
        """Facts that ended - retired and expired - newest ending first.

        The read behind `## 이력` in `core.md`. Ordered by `updated_at` because
        every path out of 'active' (`insert_entry`'s supersession,
        `set_entry_status`, `expire_due`) stamps it with the moment the fact
        ended, so this is "what stopped being true most recently" rather than
        "what was learned most recently".
        """
        return self.conn.execute(
            "SELECT * FROM memory_entries WHERE status IN ('retired', 'expired') "
            "ORDER BY updated_at DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    def insert_history_entry(self, *, body: str, now: datetime, commit: bool = True) -> int:
        """Restore one `## 이력` bullet as a retired row. For `curated.rebuild` only.

        Inserted already retired rather than inserted active and then retired,
        so there is no instant at which a fact that ended is active again. What
        the markdown cannot give back is not invented: no kind, no dates, no
        `superseded_by` (row ids do not survive a rebuild), `origin='system'`,
        and `status_reason='rebuilt'` so the admin can tell this row from one
        whose ending was recorded when it happened. An expired fact also comes
        back as 'retired' - the file's status word is prose, and prose does not
        set a status (non-negotiable 3).
        """
        stamp = utc_iso(now)
        cursor = self.conn.execute(
            "INSERT INTO memory_entries "
            "(body, importance, trigger_phrases, origin, session_kind, modality,"
            " created_at, updated_at, status, status_reason) "
            "VALUES (?, 5, '[]', 'system', 'reflection', 'text', ?, ?, 'retired', 'rebuilt')",
            (body, stamp, stamp),
        )
        if commit:
            self.conn.commit()
        return int(cursor.lastrowid or 0)

    def set_entry_status(
        self,
        entry_id: int,
        status: Literal["active", "retired", "expired"],
        *,
        when: datetime,
        reason: str,
        by: Literal[
            "owner", "consolidation", "correction", "expiry", "review", "session", "nightly"
        ],
        commit: bool = True,
    ) -> bool:
        """Move one fact between active / retired / expired. False when there is
        no such row or it is already in that status, so a caller can tell "done"
        from "nothing to do" without a second read.

        Never a delete: a fact that ended stays as a row, with why and by what
        (docs/adr/0022). `active` is the restore, and it undoes the two things
        that would otherwise contradict it:

          * `superseded_by` is cleared - an active row pointing at its
            replacement reads as both current and replaced;
          * a `valid_until` already in the past is cleared - the owner saying
            "this is still true" overrules the hard end, and leaving it would
            have `expire_due` take the fact straight back out. A date still in
            the future is kept.

        A `pending` row (docs/adr/0028) can be retired here like any other, which
        is how a memory the session pass could not support is withdrawn. It
        cannot be made `active` here: that is `promote_entry`, which also retires
        what the row replaces, and this door would leave both in force.

        A restore that collides with the unique index on `supersession_key`
        (another active fact holds the key) raises `sqlite3.IntegrityError` and
        rolls back, the same as `insert_entry`: two active facts for one key is
        the contradiction the index exists to refuse, and which of the two is
        true is not something this method can decide.

        One conditional UPDATE rather than read-then-write, so there is no
        check-then-act window to lock around. `commit=False` is for
        `memory.curated.CuratedMemory.set_status`, which writes the markdown
        before the mirror becomes durable (non-negotiable 1).
        """
        stamp = utc_iso(when)
        try:
            if status == "active":
                cursor = self.conn.execute(
                    "UPDATE memory_entries SET status = 'active', superseded_by = NULL, "
                    "valid_until = CASE WHEN valid_until < ? THEN NULL ELSE valid_until END, "
                    "status_reason = ?, status_by = ?, updated_at = ? "
                    "WHERE id = ? AND status IN ('retired', 'expired')",
                    (local_date(when), reason, by, stamp, entry_id),
                )
            else:
                cursor = self.conn.execute(
                    "UPDATE memory_entries SET status = ?, status_reason = ?, status_by = ?, "
                    "updated_at = ? WHERE id = ? AND status != ?",
                    (status, reason, by, stamp, entry_id, status),
                )
        except Exception:
            self.conn.rollback()
            raise
        if commit:
            self.conn.commit()
        return cursor.rowcount > 0

    def confirm_entry(
        self, entry_id: int, message_id: int, when: datetime, *, commit: bool = True
    ) -> None:
        """Record that a message re-supported a fact: append it to `evidence`
        and move `last_confirmed_at`.

        `updated_at` is deliberately not touched. It is the tiebreak
        `active_entries` truncates the injection budget by, and being said twice
        does not make a fact newer than one of equal importance - it makes it
        better supported, which is what these two columns record. The same id
        is not appended twice, so re-running a pass over one day does not
        inflate the evidence. An unknown id is a no-op rather than an error.
        `commit=False` leaves the transaction to the caller, like the other
        writers here.
        """
        row = self.conn.execute(
            "SELECT evidence FROM memory_entries WHERE id = ?", (entry_id,)
        ).fetchone()
        if row is None:
            return
        evidence = [int(item) for item in json.loads(row["evidence"])]
        if int(message_id) not in evidence:
            evidence.append(int(message_id))
        self.conn.execute(
            "UPDATE memory_entries SET evidence = ?, last_confirmed_at = ? WHERE id = ?",
            (json.dumps(evidence), utc_iso(when), entry_id),
        )
        if commit:
            self.conn.commit()

    def entry_by_id(self, entry_id: int) -> sqlite3.Row | None:
        """One curated fact in whatever status it is in, or None. The `[#N]` a
        correction names (`daemon/tools/memory_tool.py`) has to be looked up
        among the ended facts too, so "already expired" can be told from "no
        such fact"."""
        return self.conn.execute(
            "SELECT * FROM memory_entries WHERE id = ?", (int(entry_id),)
        ).fetchone()

    def entries_superseded_by(self, entry_id: int) -> list[sqlite3.Row]:
        """The facts `entry_id` retired by taking their place, oldest first: still
        retired, for that reason, and still pointing at it. What is put back when
        the memory that replaced them is withdrawn
        (`memory.curated.CuratedMemory.withdraw`)."""
        return self.conn.execute(
            "SELECT * FROM memory_entries WHERE superseded_by = ? AND status = 'retired' "
            "AND status_reason = 'superseded' ORDER BY id ASC",
            (int(entry_id),),
        ).fetchall()

    def active_entry_for_key(self, supersession_key: str) -> sqlite3.Row | None:
        """The active fact holding a supersession key, or None. At most one can:
        that is what the unique index is. Straight from the table rather than
        through `active_entries`, which hides a row past its `valid_until` - that
        row still holds the key as far as the index is concerned."""
        return self.conn.execute(
            "SELECT * FROM memory_entries WHERE status = 'active' AND supersession_key = ?",
            (supersession_key,),
        ).fetchone()

    def add_entry_evidence(
        self, entry_id: int, message_id: int, *, commit: bool = True
    ) -> None:
        """Append one message id to a fact's `evidence` and touch nothing else.

        `confirm_entry` without the confirmation. The message an owner
        correction cites is the one that *ended* the fact, and moving
        `last_confirmed_at` for it would have a restored fact read "confirmed"
        on the day the owner said it was wrong. Same no-duplicate and
        unknown-id-is-a-no-op rules as `confirm_entry`; `commit=False` lets the
        id ride the transaction that changes the status, so the two land - or
        roll back - together.
        """
        row = self.entry_by_id(entry_id)
        if row is None:
            return
        evidence = [int(item) for item in json.loads(row["evidence"])]
        if int(message_id) not in evidence:
            evidence.append(int(message_id))
            self.conn.execute(
                "UPDATE memory_entries SET evidence = ? WHERE id = ?",
                (json.dumps(evidence), int(entry_id)),
            )
        if commit:
            self.conn.commit()

    def set_entry_evidence_actions(
        self, entry_id: int, action_ids: Sequence[int], *, commit: bool = True
    ) -> None:
        """Replace one memory's `evidence_actions` and touch nothing else: what
        `standing.freeze_bindings` writes the call an instruction is bound to into."""
        self.conn.execute(
            "UPDATE memory_entries SET evidence_actions = ? WHERE id = ?",
            (json.dumps([int(item) for item in action_ids]), int(entry_id)),
        )
        if commit:
            self.conn.commit()

    def set_entry_quote(self, entry_id: int, quote: str, *, commit: bool = True) -> bool:
        """Give a memory the owner's words verbatim, when it has none. False, and
        nothing changed, when there is no such row or it already has a quote.

        Only ever fills: the quote is the sentence a memory was saved on, and a
        spoken one is saved before that sentence is written down
        (`daemon/tools/remember_tool.py`). `commit=False` rides the caller's
        transaction, like the evidence it arrives with.
        """
        cursor = self.conn.execute(
            "UPDATE memory_entries SET quote = ? WHERE id = ? AND (quote IS NULL OR quote = '')",
            (quote, int(entry_id)),
        )
        if commit:
            self.conn.commit()
        return cursor.rowcount > 0

    def set_entry_note(
        self, entry_id: int, reason: str | None, *, by: str, commit: bool = True
    ) -> bool:
        """Say why a memory is as it is, without moving it: `status_reason` and
        `status_by` of a row that is `active` or `pending`. False when there is
        no such row or it already says exactly that.

        For a memory the owner asked for that a pass could not verify
        (docs/adr/0028, Corrections R1): it keeps its status, and this is the
        only place that says nobody confirmed it. `updated_at` is left alone, as
        in `confirm_entry` - being looked at does not make a memory newer.
        """
        cursor = self.conn.execute(
            "UPDATE memory_entries SET status_reason = ?, status_by = ? "
            "WHERE id = ? AND status IN ('active', 'pending') "
            "AND (status_reason IS NOT ? OR status_by IS NOT ?)",
            (reason, by, int(entry_id), reason, by),
        )
        if commit:
            self.conn.commit()
        return cursor.rowcount > 0

    def clear_entry_valid_until(self, entry_id: int, *, commit: bool = True) -> bool:
        """Take the end date off a memory. False when it had none.

        The other half of `insert_entry`'s `valid_until`: `remember` stores the
        date the model gave, and the pass that checks the memory removes one the
        owner's words do not state (`reflection.Reflection._weigh`).
        """
        cursor = self.conn.execute(
            "UPDATE memory_entries SET valid_until = NULL "
            "WHERE id = ? AND valid_until IS NOT NULL",
            (int(entry_id),),
        )
        if commit:
            self.conn.commit()
        return cursor.rowcount > 0

    def set_entry_no_mention(self, entry_id: int, flag: bool, *, commit: bool = True) -> bool:
        """Mark a fact as one not to bring up first, or lift that. False when
        there is no such row or the flag already has that value.

        The fact stays in whatever status it is in and still answers a question;
        what changes is whether a reader that *volunteers* memories may pick it.
        `updated_at` is left alone, as in `confirm_entry`: it orders the injection
        budget, and being hushed does not make a fact newer.
        """
        value = 1 if flag else 0
        cursor = self.conn.execute(
            "UPDATE memory_entries SET no_mention = ? WHERE id = ? AND no_mention != ?",
            (value, int(entry_id), value),
        )
        if commit:
            self.conn.commit()
        return cursor.rowcount > 0

    def absorb_entry(self, keep_id: int, other_id: int, *, commit: bool = True) -> None:
        """Carry over to `keep` what `other` holds and its sentence does not say.

        For a pass that ends one row in favour of another saying the same thing
        (the nightly tidy-up, `daemon/reflection.py`): ending `other` must not
        end what was attached to it.

          * `no_mention` - set on either, set on the one that stays. A "don't
            bring this up" is the owner's, and is never lost to a clean-up.
          * `evidence` and `evidence_actions` - the union, `keep`'s first.
          * `last_confirmed_at` - the later of the two.
          * `quote` and `supersession_key` - `keep`'s own, or `other`'s where
            `keep` has none. The key only when no active row holds it, so call
            this after `other` has left `active`.

        The evidence, the confirmation and the quote are not carried from a row
        read off a tool's output onto one that is not: that would put outside
        text behind a fact the owner's words stand behind (CONTRACTS 3).
        `updated_at` is left alone, as in `confirm_entry`. An unknown id is a
        no-op; `commit=False` rides the caller's transaction.
        """
        keep, other = self.entry_by_id(keep_id), self.entry_by_id(other_id)
        if keep is None or other is None:
            return
        evidence = [int(item) for item in json.loads(keep["evidence"])]
        actions = [int(item) for item in json.loads(keep["evidence_actions"])]
        confirmed, quote = keep["last_confirmed_at"], keep["quote"]
        if other["origin"] != "untrusted" or keep["origin"] == "untrusted":
            evidence += [
                int(item) for item in json.loads(other["evidence"]) if int(item) not in evidence
            ]
            actions += [
                int(item)
                for item in json.loads(other["evidence_actions"])
                if int(item) not in actions
            ]
            stamps = [stamp for stamp in (confirmed, other["last_confirmed_at"]) if stamp]
            confirmed = max(stamps, key=from_iso) if stamps else None
            quote = quote or other["quote"]
        key = keep["supersession_key"]
        if key is None and other["supersession_key"] is not None:
            if self.active_entry_for_key(other["supersession_key"]) is None:
                key = other["supersession_key"]
        self.conn.execute(
            "UPDATE memory_entries SET no_mention = ?, evidence = ?, evidence_actions = ?, "
            "last_confirmed_at = ?, quote = ?, supersession_key = ? WHERE id = ?",
            (
                1 if keep["no_mention"] or other["no_mention"] else 0,
                json.dumps(evidence),
                json.dumps(actions),
                confirmed,
                quote,
                key,
                int(keep_id),
            ),
        )
        if commit:
            self.conn.commit()

    def search_entries_fts(
        self, match_query: str, limit: int, *, statuses: Sequence[str] = ("active",)
    ) -> list[tuple[sqlite3.Row, float]]:
        """Curated facts whose body matches, best first - the read `memory_fts`
        was kept up to date for and never had.

        `statuses` chooses which rows may answer: the default is what is in
        force; a search of the history passes the ended ones too. `match_query`
        is FTS5 syntax, handled as in `search_fts`.
        """
        if not statuses:
            return []
        placeholders = ",".join("?" * len(statuses))
        try:
            rows = self.conn.execute(
                "SELECT e.*, bm25(memory_fts) AS rank FROM memory_fts "
                "JOIN memory_entries e ON e.id = memory_fts.rowid "
                f"WHERE memory_fts MATCH ? AND e.status IN ({placeholders}) "
                "ORDER BY rank LIMIT ?",
                (match_query, *statuses, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            logger.warning("recall: sqlite rejected FTS query %r", match_query)
            return []
        return [(row, float(row["rank"])) for row in rows]

    def set_entry_kind(
        self, entry_id: int, kind: Literal["trait", "state"], *, commit: bool = True
    ) -> bool:
        """Re-kind one active fact. False when there is no such active fact or it
        already has that kind.

        Like every other v10 column this only ever arrives as an argument from
        code (non-negotiable 3); the weekly pass is the caller, after its own
        evidence check (`daemon/memory/consolidation.py`). `updated_at` is left
        alone for the reason `confirm_entry` gives: it orders the injection
        budget, and being reclassified does not make a fact newer. The column's
        CHECK refuses anything outside the two kinds.

        `commit=False` is for `memory.curated.CuratedMemory.set_kind`: the kind
        is in the stamp `core.md` shows, so the file is rewritten before this
        becomes durable.
        """
        try:
            cursor = self.conn.execute(
                "UPDATE memory_entries SET kind = ? "
                "WHERE id = ? AND status = 'active' AND kind IS NOT ?",
                (kind, int(entry_id), kind),
            )
        except Exception:
            self.conn.rollback()
            raise
        if commit:
            self.conn.commit()
        return cursor.rowcount > 0

    def set_entry_successor(
        self, entry_id: int, successor_id: int, *, commit: bool = True
    ) -> None:
        """Point one fact at the fact that stands in its place.

        `insert_entry` sets `superseded_by` when a new fact retires an old one in
        the same breath. This is for the other case: the weekly pass retiring a
        duplicate in favour of a fact that already exists
        (`daemon/memory/consolidation.py`). It changes no status - the caller
        retires the row in the same transaction, which is why `commit=False`
        exists - and a restore clears the pointer again (`set_entry_status`).
        """
        self.conn.execute(
            "UPDATE memory_entries SET superseded_by = ? WHERE id = ?",
            (int(successor_id), int(entry_id)),
        )
        if commit:
            self.conn.commit()

    def expire_due(self, today: str, *, commit: bool = True) -> list[int]:
        """Expire every active fact whose hard end has passed, returning their
        ids. `today` is a LOCAL date 'YYYY-MM-DD', the same form `valid_until`
        is stored in, so the comparison is text against text.

        Strictly less than: a flight on the 3rd is still true on the 3rd.

        Deterministic on purpose (design 2): no model decides that a deadline
        has passed. This is the durable half; `active_entries` applies the same
        comparison on every read, so a fact whose date passed while the daemon
        was down is already out of the injection before this has run.

        Callers outside tests want `memory.curated.expire_due`, not this: the
        fact also has to move from `## 지금` to `## 이력` in `core.md`, and
        before this commit rather than after it (non-negotiable 1).
        """
        stamp = utc_iso(clock.now())
        try:
            # Read-then-act, so under the write lock - same reasoning as
            # `insert_entry`.
            if not self.conn.in_transaction:
                self.conn.execute("BEGIN IMMEDIATE")
            due = [
                int(row["id"])
                for row in self.conn.execute(
                    "SELECT id FROM memory_entries WHERE status = 'active' "
                    "AND valid_until IS NOT NULL AND valid_until < ? ORDER BY id",
                    (today,),
                ).fetchall()
            ]
            for entry_id in due:
                self.conn.execute(
                    "UPDATE memory_entries SET status = 'expired', "
                    "status_reason = 'valid_until', status_by = 'expiry', updated_at = ? "
                    "WHERE id = ?",
                    (stamp, entry_id),
                )
        except Exception:
            self.conn.rollback()
            raise
        if commit:
            self.conn.commit()
        return due

    def recent_entries(self, limit: int = 100) -> list[sqlite3.Row]:
        """Every curated fact, retired ones included, most important first.

        `active_entries` is what gets injected and deliberately hides the retired
        rows. This is the admin's read: a fact that was superseded is the evidence
        that supersession works, and dropping it makes a wrong fact look like it
        was never there.
        """
        return self.conn.execute(
            "SELECT * FROM memory_entries "
            "ORDER BY importance DESC, updated_at DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    def count_entries(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM memory_entries WHERE status = 'active'"
        ).fetchone()
        return int(row["n"])

    def count_active_instructions(self) -> int:
        """The standing instructions among `count_entries`, for a caller that
        counts facts."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM memory_entries "
            "WHERE status = 'active' AND kind = 'instruction'"
        ).fetchone()
        return int(row["n"])

    def count_retired_entries(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM memory_entries WHERE status = 'retired'"
        ).fetchone()
        return int(row["n"])

    def count_expired_entries(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM memory_entries WHERE status = 'expired'"
        ).fetchone()
        return int(row["n"])

    # --- M2: entity notes ---------------------------------------------------

    def upsert_entity(self, *, name: str, kind: str | None, file: str, now: datetime) -> int:
        """Create or touch one entity, returning its id and counting the mention.

        `kind` is only ever filled in, never overwritten with NULL: a later pass
        that mentions someone without classifying them must not erase what an
        earlier pass worked out. Two more things a later mention cannot undo: the
        reserved `self` / `assistant` (one night calling the owner a `person`
        would make them a proactive topic again), and a specific kind giving way
        to `topic`, which is what `normalize_kind` answers for a word it does not
        know. `set_entity_kind` is how those are changed on purpose.
        """
        stamp = utc_iso(now)
        with self.conn:
            self.conn.execute(
                "INSERT INTO entities (name, kind, file, created_at, updated_at, mention_count) "
                "VALUES (?, ?, ?, ?, ?, 1) "
                "ON CONFLICT (name) DO UPDATE SET "
                "  kind = CASE "
                "    WHEN entities.kind IN ('self', 'assistant') THEN entities.kind "
                "    WHEN excluded.kind = 'topic' THEN COALESCE(entities.kind, 'topic') "
                "    ELSE COALESCE(excluded.kind, entities.kind) END, "
                "  file = excluded.file, "
                "  updated_at = excluded.updated_at, "
                "  mention_count = entities.mention_count + 1",
                (name, kind, file, stamp, stamp),
            )
            row = self.conn.execute("SELECT id FROM entities WHERE name = ?", (name,)).fetchone()
        return int(row["id"])

    def set_mention_count(self, entity_id: int, count: int) -> None:
        """Overwrite the count rather than increment it. Only the rebuild path uses
        this: the count is implied by how many dated sections the note has, so a
        rebuild that incremented would double it on every run."""
        self.conn.execute(
            "UPDATE entities SET mention_count = ? WHERE id = ?", (count, entity_id)
        )
        self.conn.commit()

    def entity_by_name(self, name: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM entities WHERE name = ?", (name,)).fetchone()

    def entities(self, limit: int = 500) -> list[sqlite3.Row]:
        """Most-mentioned first - the reading order for a graph nobody curated.
        A merged duplicate is its winner's alias now, so it is not listed."""
        return self.conn.execute(
            "SELECT * FROM entities WHERE merged_into IS NULL "
            "ORDER BY mention_count DESC, name ASC LIMIT ?",
            (limit,),
        ).fetchall()

    def count_entities(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM entities WHERE merged_into IS NULL"
        ).fetchone()
        return int(row["n"])

    def entity_winner(self, name: str) -> sqlite3.Row | None:
        """The row `name` stands for now: its own, or the one it was merged into."""
        row = self.entity_by_name(name)
        return None if row is None else self._follow_merges(row)

    def _follow_merges(self, row: sqlite3.Row) -> sqlite3.Row:
        # `seen` because the pointers can come from files a person edited, and a
        # loop there must not hang the process.
        seen = {int(row["id"])}
        while row["merged_into"] is not None and int(row["merged_into"]) not in seen:
            seen.add(int(row["merged_into"]))
            row = self.conn.execute(
                "SELECT * FROM entities WHERE id = ?", (row["merged_into"],)
            ).fetchone()
        return row

    def set_entity_kind(self, entity_id: int, kind: str) -> None:
        """Re-kind one entity, reserved kinds included. The column has no CHECK, so
        this is where the vocabulary is enforced."""
        if kind not in ENTITY_KINDS:
            raise ValueError(f"unknown entity kind {kind!r}")
        with self.conn:
            self.conn.execute("UPDATE entities SET kind = ? WHERE id = ?", (kind, entity_id))

    def merge_entities(self, loser_id: int, winner_id: int, *, now: datetime) -> None:
        """Make `loser_id` an alias of `winner_id`: links repointed, the loser's
        names added to the winner's `aliases`, the loser row kept with
        `merged_into`. Nothing is deleted except link rows, which are redrawn
        against the winner in the same transaction.

        A winner that was itself merged is followed to the end, and whatever
        already pointed at the loser is moved along, so every `merged_into` names
        a live row whichever order a chain of merges arrives in. Running it twice
        changes nothing - `rebuild` relies on that.
        """
        query = "SELECT * FROM entities WHERE id = ?"
        loser = self.conn.execute(query, (loser_id,)).fetchone()
        winner = self.conn.execute(query, (winner_id,)).fetchone()
        if loser is None or winner is None:
            raise ValueError(f"no such entity: {loser_id if loser is None else winner_id}")
        winner = self._follow_merges(winner)
        winner_id = int(winner["id"])
        if winner_id == loser_id:
            raise ValueError(f"cannot merge {loser['name']!r} into itself")

        aliases = json.loads(winner["aliases"]) + [loser["name"]] + json.loads(loser["aliases"])
        stamp = utc_iso(now)
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO entity_links (src_id, dst_id) "
                "SELECT ?, dst_id FROM entity_links WHERE src_id = ? AND dst_id != ?",
                (winner_id, loser_id, winner_id),
            )
            self.conn.execute(
                "INSERT OR IGNORE INTO entity_links (src_id, dst_id) "
                "SELECT src_id, ? FROM entity_links WHERE dst_id = ? AND src_id != ?",
                (winner_id, loser_id, winner_id),
            )
            self.conn.execute(
                "DELETE FROM entity_links WHERE src_id = ? OR dst_id = ?", (loser_id, loser_id)
            )
            self.conn.execute(
                "UPDATE entities SET merged_into = ? WHERE id = ? OR merged_into = ?",
                (winner_id, loser_id, loser_id),
            )
            self.conn.execute("UPDATE entities SET updated_at = ? WHERE id = ?", (stamp, loser_id))
            # The winner was last talked about whenever either name was; stamping
            # `now` would hide it from `stale_entities` for having been tidied.
            self.conn.execute(
                "UPDATE entities SET aliases = ?, updated_at = MAX(updated_at, ?) WHERE id = ?",
                (
                    json.dumps(list(dict.fromkeys(aliases)), ensure_ascii=False),
                    loser["updated_at"],
                    winner_id,
                ),
            )

    def link_entities(self, src_id: int, dst_id: int) -> None:
        """Record that two entities appeared together. Undirected in meaning, so
        both directions are stored - a graph read from either end shows the edge.
        Self-links are dropped rather than rejected: the extractor naming the same
        entity twice in one note is not an error worth failing a reflection over.
        """
        if src_id == dst_id:
            return
        with self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO entity_links (src_id, dst_id) VALUES (?, ?)",
                [(src_id, dst_id), (dst_id, src_id)],
            )

    def links_for(self, entity_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT e.* FROM entity_links l JOIN entities e ON e.id = l.dst_id "
            "WHERE l.src_id = ? AND e.merged_into IS NULL ORDER BY e.name",
            (entity_id,),
        ).fetchall()

    # --- M2: observations (append-only) -------------------------------------

    def insert_observation(
        self,
        *,
        body: str,
        observed_from: str,
        now: datetime,
        modality: str = "text",
        origin: str = "agent",
        confidence: float = 0.5,
    ) -> int:
        """Append one observation about how to deal with this person.

        There is deliberately no update or delete for this table. It is the log
        clock (docs/PLAN.md 8.1): persona evolution needs weeks of accumulated
        real observations before it can be judged, and an observation that can be
        rewritten later is not evidence of anything.
        """
        cursor = self.conn.execute(
            "INSERT INTO observations "
            "(body, created_at, observed_from, modality, origin, confidence) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (body, utc_iso(now), observed_from, modality, origin, confidence),
        )
        self.conn.commit()
        return int(cursor.lastrowid or 0)

    def unconsumed_observations(self, limit: int = 200) -> list[sqlite3.Row]:
        """Observations no persona rule has used yet - M4's input, oldest first."""
        return self.conn.execute(
            "SELECT * FROM observations WHERE consumed_by IS NULL "
            "ORDER BY created_at ASC, id ASC LIMIT ?",
            (limit,),
        ).fetchall()

    def count_observations(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS n FROM observations").fetchone()
        return int(row["n"])

    def count_consumed_observations(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM observations WHERE consumed_by IS NOT NULL"
        ).fetchone()
        return int(row["n"])

    def recent_observations(self, limit: int = 200) -> list[sqlite3.Row]:
        """Every observation, newest first, with whichever rule consumed it.

        The opposite order from `unconsumed_observations`: that one feeds M4 and
        wants the oldest evidence first, this one is read top-down as "the most
        recent thing she noticed about me".
        """
        return self.conn.execute(
            "SELECT * FROM observations ORDER BY created_at DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    def observations_by_ids(self, ids: Sequence[int]) -> dict[int, sqlite3.Row]:
        """Rows for a set of observation ids, keyed by id - the same shape as
        `messages_by_ids`. A persona rule's evidence names ids from whenever the
        rule was created, which can predate `recent_observations`' own display
        cap; resolving evidence against this instead of that capped list is what
        keeps old evidence from reading as a row that no longer exists."""
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        rows = self.conn.execute(
            f"SELECT * FROM observations WHERE id IN ({placeholders})", tuple(ids)
        ).fetchall()
        return {int(row["id"]): row for row in rows}

    # --- M4: persona rules ---------------------------------------------------
    # Body lives in persona/learned.md (docs/CONTRACTS.md non-negotiable 5);
    # these columns are the metadata a model must not be able to forge in prose
    # (non-negotiable 3). Unlike memory_entries there is no unique index on
    # supersession_key - persona.rules.LearnedRules is what keeps one active row
    # per key, by resolving a batch before it ever reaches these methods.

    def insert_persona_rule(
        self,
        *,
        body: str,
        created_at: datetime,
        evidence: Sequence[int],
        supersession_key: str | None = None,
        scope: str = "persona",
        origin: str = "agent",
    ) -> int:
        """Append one persona rule to the mirror. Self-commits: the caller
        (`persona.rules.LearnedRules.add`) writes and fsyncs `learned.md`
        *before* calling this, so nothing here needs to defer a commit the way
        `insert_entry` does for the curated tier.

        `scope` is what the rule is about - `persona`, or `proactive` for when and
        how much she speaks first. `origin` is who decided it: `agent` for the
        weekly pass and for a rebuilt row, `owner` for the owner's own word."""
        cursor = self.conn.execute(
            "INSERT INTO persona_rules "
            "(body, created_at, evidence, supersession_key, scope, origin) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                body,
                utc_iso(created_at),
                json.dumps(list(evidence)),
                supersession_key,
                scope,
                origin,
            ),
        )
        self.conn.commit()
        return int(cursor.lastrowid or 0)

    def active_persona_rules(self, scope: str | None = None) -> list[sqlite3.Row]:
        """Active rules, oldest first - reads as an accumulated history. Every
        scope unless one is named."""
        return self.conn.execute(
            "SELECT * FROM persona_rules WHERE status = 'active' "
            "AND (? IS NULL OR scope = ?) ORDER BY created_at ASC, id ASC",
            (scope, scope),
        ).fetchall()

    def retire_persona_rule(self, rule_id: int, *, when: datetime, why: str) -> bool:
        """Retire one rule - a human's `daemon persona forget`, or one batch
        auto-superseding an older rule that shares its key. Returns whether a
        matching active row existed; never raises."""
        cursor = self.conn.execute(
            "UPDATE persona_rules SET status = 'retired', retired_at = ?, retired_why = ? "
            "WHERE id = ? AND status = 'active'",
            (utc_iso(when), why, rule_id),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def count_active_persona_rules(
        self, scope: str | None = None, origin: str | None = None
    ) -> int:
        """How many rules are active - of one scope, of one origin, or both."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM persona_rules WHERE status = 'active' "
            "AND (? IS NULL OR scope = ?) AND (? IS NULL OR origin = ?)",
            (scope, scope, origin, origin),
        ).fetchone()
        return int(row["n"])

    def retired_persona_rules(self, limit: int = 50) -> list[sqlite3.Row]:
        """Retired rules, most recently retired first - with `retired_why`.

        `learned.md` is rewritten whole on every change, so a rule that vanished
        leaves no trace in the file. This is the only place "what did she stop
        believing, and why" can be read.
        """
        return self.conn.execute(
            "SELECT * FROM persona_rules WHERE status = 'retired' "
            "ORDER BY retired_at DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    def persona_rules_created_since(self, ts: str) -> int:
        """How many rules (any status) were created at or after `ts` - the
        weekly cap's raw input for `daemon doctor` / `daemon persona`."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM persona_rules WHERE created_at >= ?", (ts,)
        ).fetchone()
        return int(row["n"])

    def consume_observations(self, ids: Sequence[int], rule_id: int) -> None:
        """Mark observations consumed by this rule. Only `consumed_by IS NULL`
        rows are touched, so an observation is consumed exactly once - the one
        field on an append-only table (docs/CONTRACTS.md non-negotiable 6) that
        may be set later, and only the once."""
        if not ids:
            return
        self.conn.executemany(
            "UPDATE observations SET consumed_by = ? WHERE id = ? AND consumed_by IS NULL",
            [(rule_id, int(i)) for i in ids],
        )
        self.conn.commit()

    def last_persona_rule_created_at(self) -> str | None:
        """When the most recent persona rule (any status) was created, for
        `daemon doctor` / `daemon persona` - not evolve.py's own idempotency
        check, which is the diary file's existence."""
        row = self.conn.execute("SELECT MAX(created_at) AS ts FROM persona_rules").fetchone()
        return row["ts"]

    # --- M3: proactive candidates -------------------------------------------

    def insert_candidate(
        self,
        *,
        kind: str,
        reason: str,
        payload: str,
        now: datetime,
        due_at: datetime | None = None,
        expires_at: datetime | None = None,
        fire_budget: int = 1,
        cooldown_secs: int = 86_400,
    ) -> int:
        """Mirror one candidate. Payload arrives already JSON-encoded so this layer
        does not have to know what any generator puts in it."""
        cursor = self.conn.execute(
            "INSERT INTO proactive_candidates "
            "(kind, reason, payload, created_at, due_at, expires_at, fire_budget, cooldown_secs) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                kind,
                reason,
                payload,
                utc_iso(now),
                None if due_at is None else utc_iso(due_at),
                None if expires_at is None else utc_iso(expires_at),
                fire_budget,
                cooldown_secs,
            ),
        )
        self.conn.commit()
        return int(cursor.lastrowid or 0)

    _LIVE = (
        # `fired` is live too, as long as the candidate's own budget is not spent.
        # Leaving it out meant a candidate allowed to fire twice was silently
        # retired after the first - the state machine in schema.sql distinguishes
        # `fired` from `done` precisely so that can be told apart, and a query that
        # stops at 'armed' throws the distinction away.
        "state IN ('pending', 'armed', 'fired') "
        "AND fire_count < fire_budget "
        "AND (expires_at IS NULL OR expires_at > :now)"
    )

    def live_candidates(self, *, now: datetime) -> list[sqlite3.Row]:
        """Candidates still in play.

        **Not the deduplication check**, which an earlier version of this docstring
        claimed. It excludes `done`, `cancelled` and `expired`, and rows whose
        budget is spent - so an open loop that already fired and was marked `done`
        has no live row, is regenerated on the next tick, and the daemon asks about
        the same presentation again. That is the stalker failure, arriving through
        the one method that looked like it prevented it. Use
        `existing_dedup_keys`, which reads *every* state.
        """
        return self.conn.execute(
            f"SELECT * FROM proactive_candidates WHERE {self._LIVE} "
            "ORDER BY due_at IS NULL, due_at ASC, id ASC",
            {"now": utc_iso(now)},
        ).fetchall()

    def due_candidates(self, *, now: datetime) -> list[sqlite3.Row]:
        """Live candidates whose moment has arrived - what the gate is offered.

        Two separate cooldowns exist and this is the per-candidate one
        (`cooldown_secs`): "do not raise *this* again for a day". The global gap
        between any two utterances is the gate's, from settings. Conflating them
        would let five different candidates fire in five minutes, each within its
        own cooldown.
        """
        return self.conn.execute(
            f"SELECT * FROM proactive_candidates WHERE {self._LIVE} "
            "AND (due_at IS NULL OR due_at <= :now) "
            "AND (last_fired_at IS NULL OR strftime('%Y-%m-%dT%H:%M:%SZ', last_fired_at, "
            "     '+' || cooldown_secs || ' seconds') <= :now) "
            "ORDER BY due_at IS NULL, due_at ASC, id ASC",
            {"now": utc_iso(now)},
        ).fetchall()

    def set_candidate_state(self, candidate_id: int, state: str) -> None:
        self.conn.execute(
            "UPDATE proactive_candidates SET state = ? WHERE id = ?", (state, candidate_id)
        )
        self.conn.commit()

    def push_candidate_due(self, candidate_id: int, *, due_at: datetime) -> None:
        """Move a candidate's `due_at` forward without touching `state` or
        `fire_count`.

        For a judge that declined: `due_candidates` reads `due_at` and not the
        clock the judge ran on, so leaving it alone means the very next tick
        offers the same candidate again - one hosted-model call per tick,
        forever, for a decision that already had its answer. This is the rest
        `daemon/proactivity/tick.py` gives a declined candidate; state and
        `fire_count` stay as they were because nothing fired.
        """
        self.conn.execute(
            "UPDATE proactive_candidates SET due_at = ? WHERE id = ?",
            (utc_iso(due_at), candidate_id),
        )
        self.conn.commit()

    def mark_candidate_fired(self, candidate_id: int, *, now: datetime) -> None:
        """One more firing against this candidate's own budget.

        `state` becomes `done` once the budget is spent, so a candidate that may
        fire twice is not silently retired after the first.
        """
        stamp = utc_iso(now)
        with self.conn:
            self.conn.execute(
                "UPDATE proactive_candidates "
                "SET fire_count = fire_count + 1, last_fired_at = ?, "
                "    state = CASE WHEN fire_count + 1 >= fire_budget THEN 'done' ELSE 'fired' END "
                "WHERE id = ?",
                (stamp, candidate_id),
            )

    def expire_candidates(self, *, now: datetime) -> int:
        """Retire what ran out of time. Returns how many.

        Separate from `live_candidates` filtering it out: a row left `pending`
        forever is indistinguishable from one still waiting, and the state machine
        in schema.sql is the thing a human reads to understand why nothing spoke.
        """
        cursor = self.conn.execute(
            "UPDATE proactive_candidates SET state = 'expired' "
            "WHERE state IN ('pending', 'armed') AND expires_at IS NOT NULL AND expires_at <= ?",
            (utc_iso(now),),
        )
        self.conn.commit()
        return cursor.rowcount

    def existing_dedup_keys(self, keys: Sequence[str]) -> set[str]:
        """Which of these dedup keys the candidate table has *ever* held.

        Every state, on purpose - see `live_candidates`. A key is spent the moment
        a candidate carrying it exists, whatever became of that candidate: fired,
        cancelled by hand, or expired unspoken. "It has been quiet too long" is one
        observation, and a version that retries is an alarm clock.

        The key lives in `payload` rather than a column only because
        `daemon/memory/schema.sql` is frozen; a column with a unique index is the
        better shape whenever v5 opens.
        """
        if not keys:
            return set()
        placeholders = ",".join("?" * len(keys))
        rows = self.conn.execute(
            "SELECT json_extract(payload, '$.dedup') AS dedup FROM proactive_candidates "
            f"WHERE json_extract(payload, '$.dedup') IN ({placeholders})",
            tuple(keys),
        ).fetchall()
        return {row["dedup"] for row in rows}

    # --- M3: what the generators read ---------------------------------------
    # `session_kind IN ('interactive', 'voice')` in all three is load-bearing, not
    # hygiene: without it one proactive utterance resets the silence clock, and
    # speaking becomes its own excuse to stop noticing the silence.
    #
    # Bounds are rendered with `utc_iso`, never `to_iso`. `messages.ts` is written
    # at second precision, and as strings "...T12:00:00Z" > "...T12:00:00.000Z"
    # because 'Z' > '.', so a millisecond bound silently drops a row sitting
    # exactly on it.

    def last_conversation_at(self) -> datetime | None:
        """When the user and the daemon last actually talked."""
        row = self.conn.execute(
            "SELECT MAX(ts) AS ts FROM messages WHERE session_kind IN ('interactive', 'voice')"
        ).fetchone()
        return None if row["ts"] is None else from_iso(row["ts"])

    def conversation_between(
        self, start: datetime, end: datetime, *, proactive: bool = False
    ) -> list[sqlite3.Row]:
        """Conversation in a window, inclusive at both ends, in reading order.

        `proactive` adds the lines she sent first (`session_kind='proactive'`).
        Off by default: her own speech is not evidence of the owner's day (hygiene
        rule 1, docs/PLAN.md 4.2). A wake's context asks for them, because the
        owner's reply to one reads as a non sequitur without it.
        """
        kinds = "'interactive', 'voice', 'proactive'" if proactive else "'interactive', 'voice'"
        return self.conn.execute(
            f"SELECT * FROM messages WHERE session_kind IN ({kinds}) "
            "AND ts >= ? AND ts <= ? ORDER BY ts ASC, id ASC",
            (utc_iso(start), utc_iso(end)),
        ).fetchall()

    def owner_rows_since(self, since: datetime, limit: int = 400) -> list[sqlite3.Row]:
        """What the owner said to the daemon since `since`, in reading order -
        the newest `limit` of it.

        The weekly pass's window (`daemon/memory/consolidation.py`). The same
        three columns reflection's evidence rule reads (`reflection._usable`),
        applied in the query so that nothing else is even shown: `role='user'`,
        `origin='owner'`, `quality='ok'`, in a session the owner was part of.
        Nor a row rebuilt from the markdown (`reindexed`), for the reason
        `messages_for_day` gives: its `owner` is a guess from the role.
        A range over `ts` rather than `log_file`, unlike `messages_for_day`:
        "the last seven days" is a duration, not a set of local days.
        """
        rows = self.conn.execute(
            "SELECT * FROM messages WHERE session_kind IN ('interactive', 'voice') "
            "AND role = 'user' AND origin = 'owner' AND reindexed = 0 "
            "AND quality = 'ok' AND ts >= ? "
            "ORDER BY ts DESC, id DESC LIMIT ?",
            (utc_iso(since), limit),
        ).fetchall()
        return rows[::-1]

    def user_rows_mentioning(self, text: str, limit: int = 200) -> list[sqlite3.Row]:
        """`user` rows whose content contains `text`, newest first - whatever
        their label.

        For the one-time review (`daemon/memory/review.py`), which asks of each
        entity whether its name was ever said to the daemon or only overheard,
        so it needs the set-aside rows as well as the `ok` ones and applies
        `reflection._usable` itself. A substring, not FTS: a name is matched
        inside "유젯에서" and "UJET.cx", which whole-token search misses.
        `lower()` folds ASCII only, which is all the folding a name here needs -
        Hangul has no case.
        """
        return self.conn.execute(
            "SELECT * FROM messages WHERE role = 'user' "
            "AND instr(lower(content), lower(?)) > 0 ORDER BY ts DESC, id DESC LIMIT ?",
            (text, limit),
        ).fetchall()

    def conversation_times(self, since: datetime) -> list[datetime]:
        """Just the timestamps. `pattern_time` reads two months of them to learn
        which hours this person talks in, and wants none of the text."""
        rows = self.conn.execute(
            "SELECT ts FROM messages WHERE session_kind IN ('interactive', 'voice') "
            "AND ts >= ? ORDER BY ts ASC",
            (utc_iso(since),),
        ).fetchall()
        return [from_iso(row["ts"]) for row in rows]

    def stale_entities(
        self, limit: int, quiet_since: datetime, raised_since: datetime
    ) -> list[sqlite3.Row]:
        """Entities gone quiet, quietest first - what a `topic` candidate rotates
        through. `updated_at` moves whenever reflection touches the note, but the
        proactive path itself never writes it, so an entity already raised as a
        `topic` inside `raised_since` is excluded here, in SQL, anchored to *its
        own* most recent row in `proactive_candidates` - not to a shared clock
        every entity would otherwise share, and not to a Python-side dedup key
        that cannot remove it from `ORDER BY ... LIMIT` before a later entity
        gets a chance at the slot."""
        return self.conn.execute(
            "SELECT e.name, e.updated_at FROM entities e "
            "WHERE e.updated_at < ? "
            "AND e.merged_into IS NULL "
            "AND NOT EXISTS ("
            "  SELECT 1 FROM proactive_candidates c "
            "  WHERE c.kind = 'topic' "
            "  AND json_extract(c.payload, '$.entity') = e.name "
            "  AND c.created_at >= ?"
            ") "
            "ORDER BY e.updated_at ASC LIMIT ?",
            (utc_iso(quiet_since), utc_iso(raised_since), limit),
        ).fetchall()

    # --- M3: what was actually said -----------------------------------------

    def insert_utterance(
        self,
        *,
        utterance_id: str,
        candidate_id: int | None,
        kind: str,
        text: str,
        route: str,
        gate_snapshot: str,
        now: datetime,
        grounds: Sequence[str] = (),
    ) -> None:
        """Record one proactive utterance. `utterance_id` is a uuid the label
        button echoes back, so it is chosen by the caller rather than by sqlite.

        `grounds` are the ids a wake's message cited (docs/adr/0024); the old
        pipeline passes none."""
        self.conn.execute(
            "INSERT INTO proactive_utterances "
            "(id, candidate_id, kind, text, spoken_at, route, gate_snapshot, grounds) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                utterance_id,
                candidate_id,
                kind,
                text,
                utc_iso(now),
                route,
                gate_snapshot,
                json.dumps(list(grounds), ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def set_utterance_route(self, utterance_id: str, route: str) -> None:
        """Correct the route to what delivery actually achieved.

        The row is written *before* sending so the id on the label button resolves
        the moment it is pressed, which means the route stored at that point is the
        intended one. A speaker that failed while Telegram succeeded turns `both`
        into `telegram`, and the snapshot has to say what happened rather than what
        was planned.
        """
        self.conn.execute(
            "UPDATE proactive_utterances SET route = ? WHERE id = ?", (route, utterance_id)
        )
        self.conn.commit()

    def delete_utterance(self, utterance_id: str) -> None:
        """Remove a row for an utterance that was never delivered.

        Deliberate, and the one place this table is written destructively -
        non-negotiable 6 makes `observations` append-only and says nothing about
        this one, because these rows are a record of *what was said*. An utterance
        that reached nobody was not said, and leaving the row would spend the day's
        budget on silence and put an unlabelable message in the precision numbers.
        """
        self.conn.execute("DELETE FROM proactive_utterances WHERE id = ?", (utterance_id,))
        self.conn.commit()

    def last_utterance_at(self) -> datetime | None:
        """When it last spoke first, of any kind - the cooldown's input."""
        row = self.conn.execute(
            "SELECT spoken_at FROM proactive_utterances ORDER BY spoken_at DESC LIMIT 1"
        ).fetchone()
        return None if row is None else from_iso(row["spoken_at"])

    def utterances_since(self, *, since: datetime) -> list[sqlite3.Row]:
        """Everything spoken since `since`, newest first.

        The budget is per *local* day while `spoken_at` is UTC, so the caller
        passes the local day's start converted to UTC rather than this method
        trying to know which day it is - the same reason `messages_for_day`
        filters on `log_file`.
        """
        return self.conn.execute(
            "SELECT * FROM proactive_utterances WHERE spoken_at >= ? ORDER BY spoken_at DESC",
            (utc_iso(since),),
        ).fetchall()

    def label_utterance(self, utterance_id: str, label: str, *, now: datetime) -> bool:
        """Record the user's verdict. Returns whether the row existed.

        This is the label clock (docs/PLAN.md 8.1): tuning proactivity needs weeks
        of real "that was good" / "that was annoying", and no amount of thinking
        substitutes for it.
        """
        cursor = self.conn.execute(
            "UPDATE proactive_utterances SET label = ?, labeled_at = ? WHERE id = ?",
            (label, utc_iso(now), utterance_id),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def mark_responded(self, utterance_id: str) -> None:
        """The user replied to it, which is a label nobody had to press."""
        self.conn.execute(
            "UPDATE proactive_utterances SET responded = 1 WHERE id = ?", (utterance_id,)
        )
        self.conn.commit()

    # --- how a wake's message landed (docs/adr/0024) -------------------------
    # Only a wake's rows, `kind IN ('say', 'offer')`: the old pipeline's rows are
    # never settled and never observed.

    def pending_utterances(self, *, now: datetime) -> list[sqlite3.Row]:
        """A wake's messages that have no outcome yet, oldest first. Nothing spoken
        later than `now` is read, because a replay steps the clock through this."""
        return self.conn.execute(
            "SELECT * FROM proactive_utterances WHERE kind IN ('say', 'offer') "
            "AND outcome IS NULL AND spoken_at <= ? ORDER BY spoken_at ASC, id ASC",
            (utc_iso(now),),
        ).fetchall()

    def first_owner_message_after(self, ts: datetime, *, until: datetime) -> sqlite3.Row | None:
        """The first thing the owner said to the daemon after `ts`, up to and
        including `until`.

        The columns `owner_rows_since` reads, for its reason: a forward is
        `role='user'` too, and a voice row is `origin='owner'` whatever the
        microphone heard, so only `quality='ok'` makes it the owner talking."""
        return self.conn.execute(
            "SELECT * FROM messages WHERE session_kind IN ('interactive', 'voice') "
            "AND role = 'user' AND origin = 'owner' AND quality = 'ok' "
            "AND ts > ? AND ts <= ? ORDER BY ts ASC, id ASC LIMIT 1",
            (utc_iso(ts), utc_iso(until)),
        ).fetchone()

    def set_utterance_outcome(
        self, utterance_id: str, outcome: str, *, latency_s: int | None = None
    ) -> bool:
        """Record how a message landed. False, and nothing changes, when it already
        has an outcome: the first one stands.

        `replied` also sets `responded`, the column `mark_responded` was meant to
        fill and nothing calls."""
        cursor = self.conn.execute(
            "UPDATE proactive_utterances SET outcome = ?, reply_latency_s = ?, "
            "responded = CASE WHEN ? = 'replied' THEN 1 ELSE responded END "
            "WHERE id = ? AND outcome IS NULL",
            (outcome, latency_s, outcome, utterance_id),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def unobserved_settled_utterances(self) -> list[sqlite3.Row]:
        """A wake's messages with an outcome that no observation has been written
        from yet, oldest first."""
        return self.conn.execute(
            "SELECT * FROM proactive_utterances WHERE kind IN ('say', 'offer') "
            "AND outcome IS NOT NULL AND observed = 0 ORDER BY spoken_at ASC, id ASC"
        ).fetchall()

    def mark_utterances_observed(self, ids: Sequence[str]) -> None:
        self.conn.executemany(
            "UPDATE proactive_utterances SET observed = 1 WHERE id = ?",
            [(utterance_id,) for utterance_id in ids],
        )
        self.conn.commit()

    def label_counts(self) -> dict[str, int]:
        """`good` / `bad` / `unlabeled` / `responded`. What `daemon doctor` prints,
        because "is it a stalker or a dead bot" is the M3 gate and it is not
        answerable from a log line."""
        rows = self.conn.execute(
            "SELECT COALESCE(label, 'unlabeled') AS verdict, COUNT(*) AS n "
            "FROM proactive_utterances GROUP BY verdict"
        ).fetchall()
        counts = {row["verdict"]: int(row["n"]) for row in rows}
        responded = self.conn.execute(
            "SELECT COUNT(*) AS n FROM proactive_utterances WHERE responded = 1"
        ).fetchone()
        counts["responded"] = int(responded["n"])
        return counts

    def recent_bad_labels(self, *, since: datetime) -> list[tuple[str, datetime]]:
        """(kind, labeled_at) for every 👎 at or after `since`, newest first.

        The gate counts them itself, for the same reason it counts utterances
        itself (`utterances_since`): the day boundary is local and `labeled_at`
        is UTC, so which rows belong to today is the caller's question.
        """
        rows = self.conn.execute(
            "SELECT kind, labeled_at FROM proactive_utterances "
            "WHERE label = 'bad' AND labeled_at >= ? ORDER BY labeled_at DESC",
            (utc_iso(since),),
        ).fetchall()
        return [(row["kind"], from_iso(row["labeled_at"])) for row in rows]

    # --- M5: telemetry the admin reads back ----------------------------------

    def record_proactive_round(
        self,
        *,
        generated: int,
        expired: int,
        considered: int,
        spoke: int,
        declined: int,
        blocked_by: str,
        now: datetime,
    ) -> int:
        """Append one round to the audit, returning its id.

        Written for the rounds that did nothing too. Those are the majority and
        they are the point: "288 rounds, none of them spoke" and "the loop stopped
        running" are the same picture without them.
        """
        cursor = self.conn.execute(
            "INSERT INTO proactive_rounds "
            "(ts, generated, expired, considered, spoke, declined, blocked_by) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (utc_iso(now), generated, expired, considered, spoke, declined, blocked_by),
        )
        self.conn.commit()
        return int(cursor.lastrowid or 0)

    def proactive_rounds_since(self, *, since: datetime) -> list[sqlite3.Row]:
        """Every round since `since`, oldest first - the timeline's reading order."""
        return self.conn.execute(
            "SELECT * FROM proactive_rounds WHERE ts >= ? ORDER BY ts",
            (utc_iso(since),),
        ).fetchall()

    def record_reflection_run(
        self,
        *,
        date: str,
        status: str,
        messages_read: int,
        facts: int,
        entities: int,
        observations: int,
        detail: str,
        now: datetime,
    ) -> int:
        """Append one pass to the audit, returning its id.

        Includes the passes that failed, which the artifact file cannot: it is not
        written when the model is unreachable, so a broken night and a night with
        nothing to say look identical on disk.
        """
        cursor = self.conn.execute(
            "INSERT INTO reflection_runs "
            "(ts, date, status, messages_read, facts, entities, observations, detail) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                utc_iso(now),
                date,
                status,
                messages_read,
                facts,
                entities,
                observations,
                detail,
            ),
        )
        self.conn.commit()
        return int(cursor.lastrowid or 0)

    def reflection_runs_since(self, *, since: datetime) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM reflection_runs WHERE ts >= ? ORDER BY ts",
            (utc_iso(since),),
        ).fetchall()

    def recent_reflection_runs(self, limit: int = 20) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM reflection_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()

    def reflection_runs_by_dates(self, dates: Sequence[str]) -> dict[str, sqlite3.Row]:
        """Reflection-run rows for a set of dates, keyed by date - the same
        shape as `observations_by_ids`. The admin Memory tab's day list comes
        from the reflection artifacts on disk, which outlive any row-count
        window on this table; resolving by the exact dates being rendered
        instead of `recent_reflection_runs`'s capped window is what keeps an
        old day from reading as artifact-only when its row is still here.
        Ordered by id ASC so a date with two passes (a re-run) has its later
        row win the dict assignment, not its first."""
        if not dates:
            return {}
        placeholders = ",".join("?" * len(dates))
        rows = self.conn.execute(
            f"SELECT * FROM reflection_runs WHERE date IN ({placeholders}) "
            "ORDER BY id ASC",
            tuple(dates),
        ).fetchall()
        return {row["date"]: row for row in rows}

    # --- M2: what reflection reads ------------------------------------------

    def messages_for_day(self, date: str) -> list[sqlite3.Row]:
        """One local day's conversation, in reading order.

        `log_file` is the filter rather than a range over `ts`, because the log is
        split on the *local* day while timestamps are UTC - a KST day legitimately
        holds records whose UTC date is the day before, so a BETWEEN on `ts` would
        silently reflect on a nine-hour-shifted window.

        Rule 1 of docs/PLAN.md 4.2 is here: proactive and reflection sessions are
        excluded, because their content is the daemon's own speech and letting
        that become evidence is the self-amplifying loop the rule blocks.

        A forward is excluded too, and the reply to it (2026-12-30; `loop.handle`
        records both as `untrusted`). Reflection labels a line by who typed it, so
        one read as the owner speaking, and what it concludes has nowhere
        to say otherwise: notes and observations carry no origin, and an observation
        can become a persona rule. Same reasoning as the tool digest
        (`reflection._clean_tool_facts`): what cannot be marked is not written.

        So is a row rebuilt from the markdown (`reindexed`). Its origin is a guess from the
        role, and the rebuild runs at every start, so a lost row used to bring a forward
        back as the owner's. The price: a day whose rows were rebuilt before it was
        reflected on teaches nothing.

        **Rule 2 used to be here too and is not any more** (2026-08-05). It
        excluded `recalled = 1` - rows recall had put in front of the model - and
        the exclusion was permanent. Two things measured on one real day of use:

          * It removed 29 of 38 messages, and the 29 were the persona-relevant
            ones ("너무 말이 길이 조금 짧게 대답해줄래", "답장이 왜케 오래걸려")
            while the 9 survivors were wake-word noise ("루시아", "에이데몬").
            Reflection produced 0 facts, 0 entities, 0 observations - it was not
            judging badly, it was handed nothing to judge.
          * It never blocked the loop it named. Recall injects its hits as a
            *system block*; `loop.py` records only the user turn and the reply, so
            injected context is never a row in the first place. The path that does
            exist - the reply restating what was recalled - produces a fresh row
            carrying no flag, which this filter never saw.

        So the cost was the whole of M4's input and the benefit was nothing. The
        column and `mark_recalled` are left alone: the flag still records what
        recall has surfaced, and nothing now reads it (see its docstring).

        **`quality = 'ok'` is the door** (schema v10, `daemon/memory/quality.py`):
        a meeting the microphone overheard and a transcript in a language nobody
        spoke are not the owner telling the daemon something, and this query is
        where reflection - facts, entity notes, observations - gets its input. It
        is not rule 2 coming back: that filter removed what the owner said because
        of what *recall* did; this one removes what the owner never said to the
        daemon at all, the label is shown in the admin with its reason, and the
        owner can flip it.
        """
        return self.conn.execute(
            "SELECT * FROM messages WHERE log_file = ? "
            "AND session_kind IN ('interactive', 'voice') "
            "AND origin != 'untrusted' AND reindexed = 0 "
            "AND quality = 'ok' "
            "ORDER BY ts ASC, id ASC",
            (f"memory/log/{date}.md",),
        ).fetchall()

"""Action records: what she did, in the log beside what was said (docs/adr/0027).

A tool call on the owner's turn leaves one `action` record in the day's
markdown, and a row in `actions` that mirrors it:

    ## 2026-12-30T11:32:05Z action
    run_command {"command": "open ~/Guitar/start.command"}
    ok: (one line of result)

The first body line is the tool and its arguments as JSON with sorted keys; the
second is `ok: ` or `failed: ` and a one-line summary. `log.py` owns the heading
and the file; this module owns those two lines.

Markdown first, then the mirror (docs/CONTRACTS.md non-negotiable 1), and for
the reason the audit table cannot stand in for this: `tool_calls` exists only in
sqlite and cannot be rebuilt, so a memory resting on it would rest on something
that deleting the database loses. An action record comes back with
`daemon reindex`, as a message does.

What the markdown does not carry is the same list as for a message, for the same
reason (non-negotiable 3): `outside`, the session, the surface and the channel
are columns, so nothing a model writes in a result can claim them. A rebuilt row
gets defaults for all four and is flagged `reindexed`.

This module writes what it is handed. Masking a secret in the arguments and
deciding how much of a result to keep happen before a record is built.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from daemon.memory import log
from daemon.memory.base import Modality, SessionKind
from daemon.memory.store import Store

ROLE = "action"

_OK = "ok"
_FAILED = "failed"

_HEAD_RE = re.compile(r"^(?P<tool>\S+) (?P<arguments>.+)$")
_RESULT_RE = re.compile(rf"^(?P<word>{_OK}|{_FAILED}):(?: (?P<result>.*))?$")


@dataclass(frozen=True, slots=True)
class ActionRecord:
    """One thing she did on a turn.

    `arguments` is JSON text and `result` a short summary. `outside` says the
    tool brings in text the owner did not write. Like the session and the surface
    it reaches the mirror and never the markdown.
    """

    ts: datetime
    tool: str
    arguments: str
    result: str
    ok: bool
    outside: bool
    session_id: str | None
    session_kind: SessionKind
    modality: Modality
    channel: str


def render_body(action: ActionRecord) -> str:
    """The two lines under an `action` heading.

    Raises `ValueError` for a record that could not be read back: arguments that
    are not JSON, or a tool name with whitespace in it (the first space on the
    line is where the arguments start).
    """
    if not action.tool or any(char.isspace() for char in action.tool):
        raise ValueError(f"not a tool name: {action.tool!r}")
    word = _OK if action.ok else _FAILED
    head = f"{action.tool} {_canonical(action.arguments)}"
    return f"{head}\n{word}: {_one_line(action.result)}".rstrip()


def parse_body(content: str) -> tuple[str, str, bool, str] | None:
    """`(tool, arguments, ok, result)` from a record's body, or None when it is
    not one this module wrote.

    None rather than an exception for the reason `log.parse` is forgiving: the
    file is the source of truth and a person can edit it, so a mangled record
    has to cost that one record and not the rebuild. Lines after the second are
    ignored, never appended to the result - a summary is one line.
    """
    lines = content.split("\n")
    if len(lines) < 2:
        return None
    head = _HEAD_RE.match(lines[0].rstrip())
    outcome = _RESULT_RE.match(lines[1].rstrip())
    if head is None or outcome is None:
        return None
    try:
        arguments = _canonical(head["arguments"])
    except ValueError:
        return None
    return head["tool"], arguments, outcome["word"] == _OK, outcome["result"] or ""


def _canonical(arguments: str) -> str:
    """Arguments as they are written: one line, keys sorted, Korean left readable.

    One spelling, so the file and its mirror hold the same bytes and a rebuilt
    row's arguments equal the ones recorded live. `json.dumps` escapes a newline
    inside a string, which is what keeps this to one line.
    """
    return json.dumps(json.loads(arguments), ensure_ascii=False, sort_keys=True)


def _one_line(text: str) -> str:
    return " ".join(text.split())


class ActionLog:
    """Writes action records and reads them back. Owns the write order."""

    def __init__(self, data_dir: Path, store: Store) -> None:
        self._data_dir = data_dir
        self._store = store

    async def record(self, action: ActionRecord) -> int:
        """Write one action record - markdown first, then the mirror - and return
        the mirror's row id.

        A markdown write that fails raises and nothing is mirrored: a row for a
        record that does not exist would survive until the next rebuild and then
        vanish. A mirror write that fails raises too, with the record already in
        the file, which is the direction `daemon reindex` repairs.

        The mirror gets the arguments and the result exactly as the file holds
        them, so the two can be compared.
        """
        log_file = await log.append_record(self._data_dir, action.ts, ROLE, render_body(action))
        return self._store.insert_action(
            ts=action.ts,
            tool=action.tool,
            arguments=_canonical(action.arguments),
            result=_one_line(action.result),
            ok=action.ok,
            outside=action.outside,
            session_id=action.session_id,
            session_kind=action.session_kind,
            modality=action.modality,
            channel=action.channel,
            log_file=log_file,
        )

    def between(self, since: datetime, until: datetime) -> list[ActionRecord]:
        """The action records in a window, inclusive at both ends, oldest first -
        from the mirror, which is where the columns the markdown lacks are."""
        return [_from_row(row) for row in self._store.actions_between(since, until)]


def _from_row(row: sqlite3.Row) -> ActionRecord:
    return ActionRecord(
        ts=log.from_iso(row["ts"]),
        tool=row["tool"],
        arguments=row["arguments"],
        result=row["result"],
        ok=bool(row["ok"]),
        outside=bool(row["outside"]),
        session_id=row["session_id"],
        session_kind=row["session_kind"],
        modality=row["modality"],
        channel=row["channel"],
    )

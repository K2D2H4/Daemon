"""Markdown conversation log - the SOURCE OF TRUTH.

One file per *local* calendar day, `memory/log/YYYY-MM-DD.md`:

    # 2026-08-03

    ## 2026-08-02T17:00:00Z user
    오늘 저녁에 김치찌개 먹었어.

    ## 2026-08-02T17:00:09Z assistant
    맛있었어?

and, since docs/adr/0028, a third kind of record for what she did:

    ## 2026-12-30T11:32:05Z action
    run_command {"command": "open ~/Guitar/start.command"}
    ok: (one line of result)

This module knows an `action` record only as a role with a body. What the two
lines of that body mean is `daemon/memory/actions.py`'s, and its mirror is the
`actions` table rather than `messages` - a command is not something that was
said. A build older than 0028 reads an `action` heading as part of the record
before it; nothing is lost from the file, it is mis-read there.

Why this shape, and why it re-parses (docs/CONTRACTS.md non-negotiable 1 makes
this file the original, so a later reflection pass has to be able to read it
back exactly):

  * One `## ` heading per record, carrying the two fields a human reader needs
    to follow a conversation: when, and who spoke. Body follows verbatim on the
    next lines. Records are append-only, so a whole day reads in one sequential
    scan.
  * The heading carries the **full** ISO-8601 UTC timestamp, not just the time
    of day. The file is split on the *local* day while timestamps are UTC, so a
    KST file legitimately contains records whose UTC date is the day before -
    a bare `17:00:00Z` would need the parser to know the writer's UTC offset to
    resolve. Writing the date makes a record self-contained and reparsable on
    any machine, in any timezone, and matches the ISO-8601-UTC-with-Z
    convention in schema.sql.
  * `RECORD_RE` anchors the entire line, so the only text that can be mistaken
    for a heading is that exact line. Bodies are escaped on write with a
    leading backslash - standard markdown escaping, so Obsidian still renders a
    literal `##` - and unescaped on read. Round-tripping is therefore lossless
    for arbitrary user text, including text that looks like a log heading.
  * Plain markdown only: no YAML front matter, no HTML comments. In particular
    provenance (`origin` / `session_kind` / `modality` / `sender_id`)
    deliberately does **not** appear here. It lives in sqlite columns so a
    model cannot forge it in prose (docs/CONTRACTS.md non-negotiable 3).

Trailing whitespace on a body is not preserved: the blank line between records
is structure, so the parser trims it. Callers normalise before writing (see
writer.py) to keep the markdown and the sqlite mirror byte-identical.
"""

from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import re
import weakref
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from daemon.fs import open_private_append, secure_dir
from daemon.memory.base import LoggedMessage

logger = logging.getLogger(__name__)

LOG_SUBDIR = Path("memory") / "log"

_TS = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"
_ROLE = r"user|assistant|action"
ROLES = frozenset(_ROLE.split("|"))

RECORD_RE = re.compile(rf"^## ({_TS}) ({_ROLE})$")
"""A record heading. Anchored both ends on purpose - see the module docstring."""

_ESCAPED_RE = re.compile(rf"^(\\+)(## {_TS} (?:{_ROLE}))$")


@dataclass(frozen=True, slots=True)
class LogRecord:
    """What the markdown alone can tell us. Provenance is not in here by design."""

    ts: datetime
    role: Literal["user", "assistant", "action"]
    content: str


# --- timestamps -------------------------------------------------------------
# The single helper the contract asks for (docs/CONTRACTS.md 8). It lives here
# rather than in store.py because markdown defines the format and sqlite mirrors
# it, so the dependency points from the mirror to the original, never back.


def utc_iso(ts: datetime) -> str:
    """ISO-8601 UTC with `Z`. A naive datetime is read as already-UTC."""
    return _as_utc(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


def from_iso(value: str) -> datetime:
    """Inverse of `utc_iso`, returning a UTC-aware datetime."""
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def _as_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        # Read as UTC, but say so: a caller passing datetime.now() in KST is off
        # by nine hours, lands in the wrong day's file, and the markdown records
        # that silently and permanently.
        logger.warning("log: naive timestamp %s read as UTC; pass an aware datetime", ts)
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


# --- paths ------------------------------------------------------------------


def local_date(ts: datetime) -> str:
    """The day this message belongs to, from the user's point of view.

    Days are split locally because "what happened on the 3rd" is a human
    question; the timestamps inside stay UTC.
    """
    return _as_utc(ts).astimezone().strftime("%Y-%m-%d")


def log_path(data_dir: Path, ts: datetime) -> Path:
    return data_dir / LOG_SUBDIR / f"{local_date(ts)}.md"


# --- rendering / parsing ----------------------------------------------------


def render(message: LoggedMessage) -> str:
    """One record, newline-terminated."""
    return _render(message.ts, message.role, message.content)


def _render(ts: datetime, role: str, content: str) -> str:
    return f"## {utc_iso(ts)} {role}\n{_escape(content)}\n"


def read(path: Path) -> list[LogRecord]:
    """Read a day's log, surviving a torn tail.

    Decoding is why this helper exists rather than callers using read_text: a
    write cut mid-record (SIGKILL, ENOSPC, a record over the 8KiB buffer) can
    split a UTF-8 sequence, and strict decoding then raises for the *whole file*
    - losing a day of conversation because one record lost its tail. With
    replacement the damage stays inside the record that was cut, and parse()
    drops it. The markdown is the source of truth, so there is nothing else to
    fall back on.
    """
    if not path.exists():
        return []
    return parse(path.read_bytes().decode("utf-8", errors="replace"))


def parse(text: str) -> list[LogRecord]:
    """Read a day's log back. Lines outside any record (the date header, stray
    notes a human added) are ignored rather than fatal - a hand-edited log
    should degrade to fewer records, never to an exception."""
    records: list[LogRecord] = []
    heading: re.Match[str] | None = None
    body: list[str] = []

    for line in text.split("\n"):
        match = RECORD_RE.match(line)
        if match:
            if heading is not None:
                _push(records, heading, body)
            heading, body = match, []
        elif heading is not None:
            body.append(line)

    if heading is not None:
        _push(records, heading, body)
    return records


def _push(records: list[LogRecord], heading: re.Match[str], body: list[str]) -> None:
    """Append the record, or drop it if the heading is not actually parseable.

    RECORD_RE is looser than strptime - it accepts `2026-99-99T99:99:99Z` as a
    heading shape - and parse() promises that a hand-edited or sync-mangled log
    yields fewer records rather than an exception. Something else can write
    these files: the user, Obsidian conflict copies, a future importer. The
    markdown is the source of truth, so a crash here has nothing to fall back
    on: reflection would fail on that day forever.
    """
    try:
        records.append(_record(heading, body))
    except ValueError:
        # Heading only, never the body - the body is private conversation.
        logger.warning("log: skipping record with unparseable timestamp %r", heading[1])


def _record(heading: re.Match[str], body: list[str]) -> LogRecord:
    while body and not body[-1].strip():
        body.pop()  # the blank line separating records is structure, not content
    role: Literal["user", "assistant", "action"]
    if heading[2] == "user":
        role = "user"
    elif heading[2] == "action":
        role = "action"
    else:
        role = "assistant"
    return LogRecord(ts=from_iso(heading[1]), role=role, content=_unescape("\n".join(body)))


def _escape(body: str) -> str:
    return "\n".join(
        "\\" + line if RECORD_RE.match(line) or _ESCAPED_RE.match(line) else line
        for line in body.split("\n")
    )


def _unescape(body: str) -> str:
    lines = []
    for line in body.split("\n"):
        match = _ESCAPED_RE.match(line)
        lines.append(match[1][1:] + match[2] if match else line)
    return "\n".join(lines)


# --- appending --------------------------------------------------------------

_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]]
_locks = weakref.WeakKeyDictionary()


def _lock_for(path: Path) -> asyncio.Lock:
    """One lock per log file, per event loop.

    Keyed by the running loop because an asyncio.Lock binds to the loop it first
    contends on: a module-level dict outlives the loop, so a second asyncio.run
    would reuse a lock tied to the dead one - which raises, and worse, leaves it
    latched so every later append to that path fails. Weak keys let a finished
    loop's locks go.

    Keyed by the resolved path because Path equality is textual: `data/x`,
    `/Users/...` vs `/users/...` on case-insensitive APFS, and `a/../b` are three
    keys for one file, which would silently defeat the serialisation.
    """
    loop = asyncio.get_running_loop()
    per_loop = _locks.setdefault(loop, {})
    key = str(path.resolve())
    lock = per_loop.get(key)
    if lock is None:
        lock = per_loop.setdefault(key, asyncio.Lock())
    return lock


async def append(data_dir: Path, message: LoggedMessage) -> str:
    """Append one record and return the log file's path relative to `data_dir`,
    which is what the sqlite mirror stores to point back at the original."""
    return await append_record(data_dir, message.ts, message.role, message.content)


async def append_record(data_dir: Path, ts: datetime, role: str, content: str) -> str:
    """Append one record of any role and return the log file's path relative to
    `data_dir`.

    The one way into the file, for what was said (`append`) and for what was done
    (`daemon/memory/actions.py`): both kinds interleave in one day's file, so they
    have to share one lock, one flock and one fsync or their order on disk stops
    being the order they happened in.

    A role the parser does not know is refused before anything is written. Its
    heading would not be read back as one, so the record would be swallowed into
    the body of the record before it - in a message's case, into the owner's
    words.
    """
    if role not in ROLES:
        raise ValueError(f"the log has no {role!r} records")
    path = log_path(data_dir, ts)
    async with _lock_for(path):
        await asyncio.to_thread(_append_blocking, path, _render(ts, role, content), local_date(ts))
    return path.relative_to(data_dir).as_posix()


def _append_blocking(path: Path, record: str, date_header: str) -> None:
    # Owner-only: these are the user's verbatim private conversations, and the
    # default of 0o644 under a 022 umask hands them to every local account.
    secure_dir(path.parent)
    is_new = not path.exists()
    with open_private_append(path) as fh:
        # The asyncio lock only covers this process. Two instances - overlapping
        # systemd restarts, a stray second copy, a backfill script - both see
        # path.exists() as False and both write the date header, and the extra
        # heading is absorbed into the previous record's body, so the markdown
        # and the sqlite mirror stop agreeing. O_APPEND makes a single write
        # under 8KiB atomic but nothing larger.
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        header = f"# {date_header}\n" if is_new and path.stat().st_size == 0 else ""
        fh.write(f"{header}\n{record}")
        # The mirror is fsynced on every commit (WAL with synchronous=FULL), so
        # without this the source of truth is *less* durable than its own index:
        # a power loss inside the page-cache window leaves a row in sqlite whose
        # record is missing from the markdown. Writing the markdown first would
        # be call order only, not persistence order.
        fh.flush()
        os.fsync(fh.fileno())
    if is_new:
        # The file's own fsync does not promise its directory entry survives.
        _fsync_dir(path.parent)


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)

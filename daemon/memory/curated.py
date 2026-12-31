"""The curated tier: `memory/core.md` and its mirror in `memory_entries`.

Layer 2 of the five in docs/PLAN.md 4.1 - small, and **always injected**, which is
what separates it from the episodic log. The log is large and searched; this is
tiny and unconditional. Mixing them blows the context window or makes recall
meaningless, so the boundary is the point.

Markdown first, then the mirror, same as `log.append` and for the same reason
(docs/CONTRACTS.md non-negotiable 1). The difference is that this file is
*rewritten whole* rather than appended to, so the write has to be atomic and
durable - see `fs.write_private_replace`.

## What the file deliberately does not carry

Only the bodies, plus a stamp a human reads and nothing reads back. Not
`importance`, not `supersession_key`, not `trigger_phrases`, and since schema v10
(docs/adr/0022) not `kind`, the dates, `evidence` or `valid_until` either. Those
live in sqlite columns because a model must not be able
to write them in prose (non-negotiable 3), and the two that matter are worth
spelling out:

  * `importance` multiplies the recall score. In the file, a model could inflate
    its own conclusions until they crowd out everything else.
  * `supersession_key` *retires* an existing fact. In the file, a model could
    silently delete something the user said by claiming the same key.

The cost is that a rebuild from markdown restores bodies with defaults and
`origin='system'` - the same trade the message log already makes, and the reason
rebuilt rows are distinguishable at all. Since reflection started producing trigger
phrases that trade has a behavioural price: a fact that used to surface on the word
"이사" stops doing so after a `daemon reindex`, and only the next reflection pass over
that day puts it back. Recorded rather than fixed, because the alternative is
letting a model write its own recall multipliers into prose.

## Four sections, and a stamp that is display-only

`## 지금` holds every active fact, `## 이력` every fact that ended - retired or
expired. A fact that stops being true moves down the file instead of leaving it,
so the owner can see what the daemon used to believe and what replaced it, and so
a rebuild does not resurrect it as true: history bullets come back as `retired`
rows.

Since schema v12 (docs/adr/0028) two more, and the order in the file is
`## 상시 지시`, `## 지금`, `## 확인 대기`, `## 이력`:

  * `## 상시 지시` - the standing instructions in force (`kind = 'instruction'`),
    newest first, above the facts because that is where they are injected.
  * `## 확인 대기` - memories stored and not in force yet (`status = 'pending'`).

**These two headings are read back, and they are the only thing in the file
besides a body that is** - the one exception to the rule below, and ADR 0028
section 4 is where it is argued. A bullet under the first is rebuilt as an
instruction: otherwise a `daemon reindex` would turn "해요체로" into an unclassified
fact and it would silently stop being applied. A bullet under the second is
rebuilt as pending: otherwise a rebuild would put a memory that was waiting on
verification straight into force. A heading gives a bullet no more than the place
the daemon had already written it in; the rebuilt row is still `origin='system'`,
with no quote, no evidence and no session.

Each bullet ends in ` — {stamp}` (`— 상태, 9/2 확인`, `— 대체 9/20, → #41`,
`— 지시, 12/30 "요체로 대답하라니까"`, `— 대기, 12/31`). The stamp is rendered from
the columns and **never parsed back into them** - the owner's quoted words on an
instruction included. `parse`
strips it and keeps the body; `rebuild` restores `kind=NULL` and no dates, which
is rendered and treated as a state nobody has confirmed. So editing a date in the
file changes nothing, and a hand-edited date cannot expire a fact - the same
non-negotiable 3 trade as `importance`, with the same recorded price: after a
`daemon reindex` every fact reads "확인 안 됨" until a pass re-confirms it, an
expired fact is merely `retired`, and "→ #41" is gone because row ids do not
survive.

## Three marks in a stamp that are read back (docs/adr/0028, corrections 2027-01-01)

`~2027-01-03` (the row's `valid_until`), `먼저 꺼내지 않음` (`no_mention`) and
`사장님 복원` (the owner put it back). They are on the line of a row in force or
waiting, never in `## 이력`, and `rebuild` gives them to the row it restores.
Without them a rebuild turned "이번 주말까지만 반말로" into an instruction with no
end, brought a memory the owner had hushed back up, and let the weekly pass
expire again what the owner had restored. Each can only take something out of a
prompt or keep the owner's own ruling: none raises a row's rank, changes whose
words it is or brings an ended fact back, which is what non-negotiable 3 is
about. The price is the sentence above: a `~date` typed into the file by hand
now does end that line on that date. Only what stands before the quoted words is
read, so the owner's sentence cannot carry a mark.

## `## 상시 지시` edited by hand

`rebuild` reads that section as the owner's ruling on which instructions are in
force: a line that is gone is withdrawn, a line whose words changed replaces the
one it was. Only when the heading is in the file, and only that section - a
fact's line that is gone is left alone, as before.

Only at the resident's boot, and only when the owner is the one who changed the
file (review round 1): `.core.md.written` holds the hash of the last file this code
wrote, and the file is the owner's edit when it is not that text and is newer than
that record. A restored older copy, or a render another process made from a mirror
that had not caught up, is the daemon's own file behind the mirror and is rendered
again instead; a line that did not decode (U+FFFD) is never read as an edit.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

from daemon.clock import local as clock_local
from daemon.clock import now as clock_now
from daemon.clock import parse_iso
from daemon.fs import write_private_replace
from daemon.fs import write_private_replace as _write_record
from daemon.memory.log import from_iso, local_date
from daemon.memory.store import Store, instruction_said

logger = logging.getLogger(__name__)

CORE_FILE = Path("memory") / "core.md"

HEADER = """# core

What I know about you that is worth always remembering. Written by the daemon -
when you ask it to remember something, after a conversation ends, and by the
nightly reflection pass - and rewritten whole each time, so notes added here by
hand do not survive. The file this reads from is `memory/log/`, and the one you
own is `persona/seed.md`.
"""

_BULLET_RE = re.compile(r"^- (?P<body>.+)$")

INSTRUCTIONS_HEADING = "## 상시 지시"
NOW_HEADING = "## 지금"
PENDING_HEADING = "## 확인 대기"
HISTORY_HEADING = "## 이력"

_STAMP_SEP = " — "

_STAMP_RE = re.compile(r" — (?:성향|상태|대체|철회|만료|종료|지시|대기)(?![^\s,])[^—]*$")
"""A trailing stamp: the separator, one of the words `stamp`, `_history_stamp`,
`_instruction_stamp` and `_pending_stamp` open with, then anything up to the end
of the line that is not another dash.

Recognised by its opening word rather than by "everything after the last dash",
because a body may contain a dash itself ("커피 — 특히 라떼 — 를 좋아한다") and a v9
file has no stamps at all: cutting at the last dash would silently shorten a fact
the owner stated. Loose about what *follows* the word, because the owner may edit
a stamp and the edit must still be thrown away rather than welded onto the body."""

NO_MENTION_MARK = "먼저 꺼내지 않음"
OWNER_RESTORE_MARK = "사장님 복원"
_UNTIL_MARK_RE = re.compile(r"~(\d{4}-\d{2}-\d{2})")
"""The three marks a stamp carries that `rebuild` reads back (module docstring)."""

OWNER_RESTORE = "owner_restore"
"""`memory_entries.status_reason` when the owner puts an ended fact back - the
word `admin/routes.py` writes, which cannot be imported from here."""

UNREADABLE = "\ufffd"
"""What a byte that is not UTF-8 decodes to (`read_core`)."""

HAND_REMOVED = "removed from core.md by hand"
"""`status_reason` of an instruction whose line the owner deleted from the file."""

EDIT_SIMILARITY = 0.6
"""How alike a new line under `## 상시 지시` and an instruction that is gone from
it must be for the first to be the second, reworded. A corrected path or a fixed
typo is above 0.9; two different instructions are well under this."""

MAX_INJECTED = 50
"""Injection budget, in entries. The tier is unconditional, so this is the only
thing standing between it and the context window."""

ALL_ACTIVE = 10_000
"""What the *file* holds: every active fact, which is not the same set as what gets
injected. Rendering `core.md` from `MAX_INJECTED` conflated the two, and since the
file is written as a whole replace, the 51st fact was dropped from the source of
truth while staying active in the mirror - unnoticeable to `rebuild`, which only
adds what the markdown already has. A ceiling rather than no limit, so a runaway
mirror cannot render an unbounded file; the same number `rebuild` reads with."""


def core_path(data_dir: Path) -> Path:
    return data_dir / CORE_FILE


WRITTEN_FILE = "memory/.core.md.written"
"""The sha256 of the last `core.md` this code wrote (`_write_core`). What tells a
file the owner edited from one the daemon wrote - an older render restored, a render
another process made from a mirror that had not caught up (docs/adr/0028, review
round 1). Data dir relative; owner-only and replaced
atomically like the file.

Only the last, not every render: deleting the line said last gives back, byte for
byte, the render from before it was said - which is the owner's edit, and a list
of past hashes would read it as a restored copy. So a copy restored with a fresh
time (a plain `cp`) reads as an edit; one that keeps its time (`cp -p`, a backup
restore) is older than the record and is healed."""


def written_path(data_dir: Path) -> Path:
    return data_dir / WRITTEN_FILE


def _write_core(data_dir: Path, text: str) -> None:
    """Write `core.md`, the hash of what is written first.

    In that order so a crash between the two leaves a file *older* than its
    record, which `_owner_edited` reads as the daemon's - never a daemon write
    that looks like the owner's."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    # The same atomic, owner-only write under a name of its own, so that what
    # replaces `write_private_replace` to watch the file being written sees that
    # file alone.
    _write_record(written_path(data_dir), digest + "\n")
    write_private_replace(core_path(data_dir), text)


def _owner_edited(data_dir: Path) -> bool:
    """Whether `core.md` changed after the daemon last wrote it: it is not the text
    whose hash `_write_core` recorded, and it is newer than that record. With no
    record there is no telling, and the answer is no."""
    path, record = core_path(data_dir), written_path(data_dir)
    try:
        recorded = record.read_text(encoding="utf-8").strip()
        if hashlib.sha256(path.read_bytes()).hexdigest() == recorded:
            return False
        return path.stat().st_mtime_ns > record.stat().st_mtime_ns
    except OSError:
        return False


# --- rendering / parsing ----------------------------------------------------


@dataclass(frozen=True)
class ParsedCore:
    """What `core.md` says, as bodies only: the facts under `## 지금`, the ones
    under `## 이력`, the standing instructions under `## 상시 지시` and the memories
    under `## 확인 대기`, each in file order, stamps already stripped."""

    active: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    instructions: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    marks: dict[tuple[str, str], StampMarks] = field(default_factory=dict, compare=False)
    """The marks read off a stamp, by (heading, body), for the bullets that had
    any. Nothing under `## 이력` is in it."""
    has_instructions_heading: bool = field(default=False, compare=False)
    """Whether `## 상시 지시` is in the file at all: without it the file says
    nothing about which instructions are in force."""


@dataclass(frozen=True)
class StampMarks:
    """What a stamp says that a rebuild gives back to the row (module docstring)."""

    valid_until: str | None = None
    no_mention: bool = False
    owner_restore: bool = False


def _marks_of(row: sqlite3.Row) -> str:
    """The marks of one row, as the end of its stamp before any quote."""
    parts = []
    if row["valid_until"]:
        parts.append(f"~{row['valid_until']}")
    if row["no_mention"]:
        parts.append(NO_MENTION_MARK)
    if row["status_by"] == "owner" and row["status_reason"] == OWNER_RESTORE:
        parts.append(OWNER_RESTORE_MARK)
    return "".join(f", {part}" for part in parts)


def _read_marks(stamp_text: str) -> StampMarks | None:
    """The marks in one stamp, or None when it has none. Only what stands before
    the quoted words, and only whole comma-separated parts."""
    until = None
    no_mention = restored = False
    for part in stamp_text.split('"', 1)[0].split(","):
        part = part.strip()
        dated = _UNTIL_MARK_RE.fullmatch(part)
        if dated:
            try:
                until = date.fromisoformat(dated[1]).isoformat()
            except ValueError:
                pass
        elif part == NO_MENTION_MARK:
            no_mention = True
        elif part == OWNER_RESTORE_MARK:
            restored = True
    if until is None and not no_mention and not restored:
        return None
    return StampMarks(valid_until=until, no_mention=no_mention, owner_restore=restored)


def stamp(row: sqlite3.Row, today: date) -> str:
    """The few words after an active fact's dash, for a human reading the file.

    A trait is stable and gets no date. A state shows the local day a message last
    supported it, because "이직 준비 중" in the file means something different in the
    week it was said and three months later. A row with no kind is one a rebuild
    restored (or a pre-v10 fact): the design treats it as a state, and since
    nothing recorded when it was last supported it says so rather than guess.

    `today` only decides whether the year is worth printing: "9/2" is unambiguous
    for a few months and then quietly starts meaning the wrong September.

    Display only. Nothing parses this back - see the module docstring.
    """
    if row["kind"] == "trait":
        return "성향"
    confirmed = row["last_confirmed_at"]
    if not confirmed:
        return "상태, 확인 안 됨"
    return f"상태, {_month_day(confirmed, today)} 확인"


def _history_stamp(row: sqlite3.Row, today: date) -> str:
    """`{status_word} {M/D}{, → #{superseded_by}}` for a fact that ended.

    The date is `updated_at`, which every path out of 'active' sets to the moment
    the fact ended. `retired` is two things a reader wants told apart - replaced
    by a newer fact ("대체") or simply withdrawn ("철회") - and the pointer is only
    there when the row has one: retired does not imply replaced (docs/adr/0022),
    and the live store held such a row before this was written.

    A row a rebuild restored (`status_reason='rebuilt'`) gets the neutral "종료"
    and no date. Its `updated_at` is when the reindex ran, not when the fact
    ended, and how it ended did not survive either - printing "철회 12/29" would
    state both as known.
    """
    if row["status_reason"] == "rebuilt":
        return "종료"
    successor = row["superseded_by"]
    if row["status"] == "expired":
        word = "만료"
    else:
        word = "대체" if successor is not None else "철회"
    text = f"{word} {_month_day(row['updated_at'], today)}"
    if successor is not None:
        text += f", → #{successor}"
    return text


def _instruction_stamp(row: sqlite3.Row, today: date) -> str:
    """`지시, {M/D}` and, when the row has them, the owner's words in quotes.

    The date is the day the instruction was stored, and it is not an age: an
    instruction is not a state that goes stale, it holds until the owner changes
    it. The quote is what lets someone reading the file see the sentence the
    instruction rests on. A rebuilt row has none and shows none.

    A long dash in the quote is written as a hyphen. `_STAMP_RE` ends a stamp at
    the next one, so a quote containing it would stop being recognised as part of
    the stamp and a rebuild would weld the stamp onto the instruction itself. The
    column keeps the words verbatim; this is the display.

    Display only, like every stamp: `parse` drops all of it.
    """
    text = f"지시, {_month_day(row['created_at'], today)}{_marks_of(row)}"
    quote = _one_line(row["quote"] or "").replace("—", "-")
    return f'{text} "{quote}"' if quote else text


def _pending_stamp(row: sqlite3.Row, today: date) -> str:
    """`대기, {M/D}`: waiting to be checked since the day it was stored."""
    return f"대기, {_month_day(row['created_at'], today)}"


def _month_day(iso: str, today: date) -> str:
    """`9/2`, in the owner's zone - the same local split as `log.local_date`, so a
    fact confirmed at 00:30 is stamped with the day the owner lived it on."""
    day = clock_local(parse_iso(iso)).date()
    if day.year != today.year:
        return f"{day.year}/{day.month}/{day.day}"
    return f"{day.month}/{day.day}"


def render(
    active: Sequence[sqlite3.Row],
    history: Sequence[sqlite3.Row],
    *,
    today: date,
    instructions: Sequence[sqlite3.Row] = (),
    pending: Sequence[sqlite3.Row] = (),
) -> str:
    """The whole file: the header, the standing instructions under `## 상시 지시`,
    every active fact under `## 지금`, what is stored and not in force yet under
    `## 확인 대기`, every fact that ended under `## 이력`. Rows are written in the
    order given.

    Multi-line bodies are folded to one line: the format is one bullet per entry,
    so a body containing a newline would parse back as two entries - and a curated
    fact is a sentence, not a document.

    All four headings are always written, even over an empty section. A file
    with no headings is how `parse` recognises one written before v10, and an
    empty section is not that.
    """
    lines = [HEADER, INSTRUCTIONS_HEADING, ""]
    for row in instructions:
        lines.append(f"- {_one_line(row['body'])}{_STAMP_SEP}{_instruction_stamp(row, today)}")
    lines += ["", NOW_HEADING, ""]
    for row in active:
        lines.append(
            f"- {_one_line(row['body'])}{_STAMP_SEP}{stamp(row, today)}{_marks_of(row)}"
        )
    lines += ["", PENDING_HEADING, ""]
    for row in pending:
        lines.append(
            f"- {_one_line(row['body'])}{_STAMP_SEP}{_pending_stamp(row, today)}{_marks_of(row)}"
        )
    lines += ["", HISTORY_HEADING, ""]
    for row in history:
        lines.append(f"- {_one_line(row['body'])}{_STAMP_SEP}{_history_stamp(row, today)}")
    return "\n".join(lines) + "\n"


def parse(text: str) -> ParsedCore:
    """Bodies, in file order, split by section. Anything that is not a bullet is
    ignored rather than fatal, for the same reason `log.parse` is forgiving: this
    is the source of truth, so a hand-mangled file must degrade to fewer entries,
    never to an exception that fails every future reflection.

    Stamps are stripped, and of what is in one only the three marks are read
    (`StampMarks`, module docstring): not the kind, not the date it was confirmed or
    stored, not the successor, not the quoted words. The four headings are read,
    and nothing else is.

    Bullets are active until one of the other three headings says otherwise, so a
    file from before v10 - no headings, no stamps - parses as all active, a file
    from before v12 has no instructions and nothing pending, and a bullet under a
    heading a person added stays in the section it was already in. Erring toward
    active is erring toward keeping: the alternative reading would retire facts on
    the strength of a typo in a heading.
    """
    active: list[str] = []
    history: list[str] = []
    instructions: list[str] = []
    pending: list[str] = []
    sections = {
        INSTRUCTIONS_HEADING: instructions,
        NOW_HEADING: active,
        PENDING_HEADING: pending,
        HISTORY_HEADING: history,
    }
    marks: dict[tuple[str, str], StampMarks] = {}
    target = active
    heading = NOW_HEADING
    seen_instructions = False
    for raw in text.split("\n"):
        line = raw.rstrip()
        if line in sections:
            target, heading = sections[line], line
            seen_instructions = seen_instructions or line == INSTRUCTIONS_HEADING
            continue
        match = _BULLET_RE.match(line)
        if match:
            stamped = _STAMP_RE.search(match["body"])
            body = _STAMP_RE.sub("", match["body"]).strip()
            if body:
                target.append(body)
                found = _read_marks(stamped[0]) if stamped else None
                if found is not None and heading != HISTORY_HEADING:
                    marks[(heading, body)] = found
    return ParsedCore(
        active=active,
        history=history,
        instructions=instructions,
        pending=pending,
        marks=marks,
        has_instructions_heading=seen_instructions,
    )


def read_core(data_dir: Path) -> ParsedCore:
    path = core_path(data_dir)
    if not path.exists():
        return ParsedCore()
    return parse(path.read_bytes().decode("utf-8", errors="replace"))


def read(data_dir: Path) -> list[str]:
    """The active bodies - what the file says is true now. `read_core` has the
    history as well."""
    return read_core(data_dir).active


def _one_line(body: str) -> str:
    return " ".join(body.split())


# --- writing ----------------------------------------------------------------


class CuratedMemory:
    """Reads and writes the curated tier. Owns the write order."""

    def __init__(self, data_dir: Path, store: Store) -> None:
        self._data_dir = data_dir
        self._store = store

    def entries(self, limit: int = MAX_INJECTED) -> list[str]:
        """The bodies to inject, most important first."""
        return [row["body"] for row in self._store.active_entries(limit)]

    async def add(
        self,
        body: str,
        *,
        importance: int = 5,
        trigger_phrases: tuple[str, ...] = (),
        supersession_key: str | None = None,
        supersedes: int | None = None,
        origin: str = "agent",
        session_kind: str = "reflection",
        modality: str = "text",
        kind: Literal["trait", "state", "instruction"] | None = None,
        observed_at: datetime | None = None,
        evidence: Sequence[int] = (),
        valid_until: str | None = None,
        route: str = "nightly",
        session_id: str | None = None,
        evidence_actions: Sequence[int] = (),
        quote: str | None = None,
        status: Literal["active", "pending"] = "active",
        now: datetime | None = None,
    ) -> int:
        """Record one curated fact: markdown first, then the mirror. Returns the
        mirror's row id.

        The ordering here is the contract (docs/CONTRACTS.md non-negotiable 1) and
        it needs three steps rather than two, because the file is a rewrite of the
        whole active set and only the mirror knows what this fact *retires*:

          1. run the retire-and-insert without committing. This connection now
             sees its own uncommitted rows, so the file can be rendered from the
             post-insert ordering instead of that ordering being reimplemented
             here and drifting.
          2. write and fsync the markdown.
          3. commit the mirror.

        A failure at 2 rolls step 1 back, so neither side moved. A failure at 3
        leaves the fact in the file and not in the mirror, which is the direction
        the contract prefers: `rebuild()` puts it back, whereas the reverse is
        unrecoverable.

        `kind`, `observed_at`, `evidence` and `valid_until` go straight to the
        columns (docs/adr/0022) and reach the file only as the display stamp.
        They are arguments so that the caller - reflection, after its evidence
        check and verification call - is the only thing that can set them; left
        out, the row is what a rebuild restores: no kind, never observed.

        `route`, `session_id`, `evidence_actions` and `quote` are the v12 columns
        (docs/adr/0028), set the same way and for the same reason; of them only
        `quote` is shown in the file, and it is not read back. `kind="instruction"`
        puts the row under `## 상시 지시`. `status="pending"` stores a memory that
        is not in force: it goes under `## 확인 대기`, retires nothing, and stays
        out of every read of the tier until `promote`.
        """
        body = _one_line(body)
        if not body:
            raise ValueError("a curated entry cannot be empty")

        moment = now or clock_now()
        entry_id = self._store.insert_entry(
            body=body,
            importance=importance,
            trigger_phrases=trigger_phrases,
            origin=origin,
            session_kind=session_kind,
            modality=modality,
            now=moment,
            supersession_key=supersession_key,
            supersedes=supersedes,
            kind=kind,
            observed_at=observed_at,
            evidence=evidence,
            valid_until=valid_until,
            route=route,
            session_id=session_id,
            evidence_actions=evidence_actions,
            quote=quote,
            status=status,
            commit=False,
        )
        await self._write_then_commit(moment)
        return entry_id

    async def promote(self, entry_id: int, *, now: datetime) -> bool:
        """Put a pending memory in force: markdown first, then the mirror. False -
        and nothing written - when there is no such memory or it is not pending.

        The same three steps as `add`. The promotion runs uncommitted, and it is
        where the pending row finally retires what it replaces
        (`Store.promote_entry`), so one rewrite moves it from `## 확인 대기` to its
        section and the fact it replaced down to `## 이력`. A failed write rolls
        both back: the memory is still waiting and the old fact still true.
        """
        if not self._store.promote_entry(entry_id, when=now, commit=False):
            # A miss leaves no transaction that call opened.
            return False
        await self._write_then_commit(now)
        return True

    async def set_no_mention(self, entry_id: int, flag: bool, *, now: datetime) -> bool:
        """Mark a memory as one not to bring up first, or lift that: markdown
        first, then the mirror. False - and nothing written - when there is no
        such memory or the flag already has that value.

        The flag is a column and is not on the page, so the rewrite changes no
        line of its own. It takes the three steps anyway: every change to the
        tier goes through `_write_then_commit`, so the file is always what the
        mirror says at the moment of the commit, and a hush that cannot write the
        file is not half-applied.
        """
        opened = not self._store.conn.in_transaction
        if not self._store.set_entry_no_mention(entry_id, flag, commit=False):
            # A no-op UPDATE still opened the implicit transaction. Only that
            # one is closed here: a transaction the caller already had open is
            # the caller's, and rolling it back would discard their work.
            if opened:
                self._store.conn.rollback()
            return False
        await self._write_then_commit(now)
        return True

    async def note(
        self,
        entry_id: int,
        *,
        reason: str | None,
        by: Literal["session", "nightly"],
        now: datetime,
    ) -> bool:
        """Say why a memory is as it is without moving it (`Store.set_entry_note`):
        markdown first, then the mirror. False - and nothing written - when there
        is no such memory in force or waiting, or it already says that.

        The reason is a column and is not on the page; the three steps are taken
        anyway, for `set_no_mention`'s reason.
        """
        opened = not self._store.conn.in_transaction
        if not self._store.set_entry_note(entry_id, reason, by=by, commit=False):
            if opened:
                self._store.conn.rollback()
            return False
        await self._write_then_commit(now)
        return True

    async def clear_until(self, entry_id: int, *, now: datetime) -> bool:
        """Take the end date off a memory (`Store.clear_entry_valid_until`):
        markdown first, then the mirror. False - and nothing written - when it
        had none."""
        opened = not self._store.conn.in_transaction
        if not self._store.clear_entry_valid_until(entry_id, commit=False):
            if opened:
                self._store.conn.rollback()
            return False
        await self._write_then_commit(now)
        return True

    async def supersede(
        self,
        old_id: int,
        new_id: int,
        *,
        by: Literal["session", "nightly"],
        now: datetime,
    ) -> bool:
        """Retire `old` because `new`, which is already stored, says it is no
        longer so: markdown first, then the mirror, as one change. False - and
        nothing written - when `old` is not in force.

        What `add(supersedes=...)` does for a memory being stored, for one that
        was stored without naming what it ends (docs/adr/0028, Corrections R10).
        `old` goes to `## 이력` pointing at `new`, and a Restore brings it back.
        """
        row = self._store.entry_by_id(old_id)
        if row is None or row["status"] != "active":
            return False
        changed = self._store.set_entry_status(
            old_id, "retired", when=now, reason="superseded", by=by, commit=False
        )
        if not changed:
            self._store.conn.rollback()
            return False
        try:
            self._store.set_entry_successor(old_id, new_id, commit=False)
        except BaseException:
            # The status change above is uncommitted on this connection: left
            # there, the next commit of anything would retire `old` with no
            # successor and no markdown line saying so.
            self._store.conn.rollback()
            raise
        await self._write_then_commit(now)
        return True

    async def absorb(
        self,
        keep_id: int,
        other_id: int,
        *,
        reason: str,
        by: Literal["consolidation", "nightly"],
        now: datetime,
    ) -> bool:
        """Retire `other` because `keep` says the same thing, and carry over to
        `keep` what was attached to it (`Store.absorb_entry`): markdown first,
        then the mirror, as one change. False - and nothing written - when
        `other` is not active.

        One transaction so that there is no moment at which the row is gone and
        its "don't bring this up" has not arrived on the one that stays.
        """
        changed = self._store.set_entry_status(
            other_id, "retired", when=now, reason=reason, by=by, commit=False
        )
        if not changed:
            self._store.conn.rollback()
            return False
        self._store.absorb_entry(keep_id, other_id, commit=False)
        await self._write_then_commit(now)
        return True

    async def reword(self, entry_id: int, body: str, *, now: datetime) -> int:
        """Replace one memory's sentence and nothing else about it: the new row
        supersedes the old and takes every column it had - what it rests on, its
        route and session, its key, and the columns `add` has no argument for
        (`no_mention`, `last_confirmed_at`). Returns the new row's id.

        Markdown first, then the mirror, in one transaction like `add`.
        """
        row = self._store.entry_by_id(entry_id)
        if row is None:
            raise ValueError(f"no memory #{entry_id}")
        body = _one_line(body)
        if not body:
            raise ValueError("a curated entry cannot be empty")
        new_id = self._store.insert_entry(
            body=body,
            importance=int(row["importance"]),
            trigger_phrases=tuple(json.loads(row["trigger_phrases"])),
            origin=row["origin"],
            session_kind=row["session_kind"],
            modality=row["modality"],
            now=now,
            supersession_key=row["supersession_key"],
            supersedes=int(entry_id),
            kind=row["kind"],
            observed_at=from_iso(row["observed_at"]) if row["observed_at"] else None,
            evidence=json.loads(row["evidence"]),
            source=row["source"],
            valid_until=row["valid_until"],
            route=row["route"],
            session_id=row["session_id"],
            evidence_actions=json.loads(row["evidence_actions"]),
            quote=row["quote"],
            commit=False,
        )
        self._store.absorb_entry(new_id, entry_id, commit=False)
        await self._write_then_commit(now)
        return new_id

    async def set_status(
        self,
        entry_id: int,
        status: Literal["active", "retired", "expired"],
        *,
        reason: str,
        by: Literal[
            "owner", "consolidation", "correction", "expiry", "review", "session", "nightly"
        ],
        now: datetime,
    ) -> bool:
        """Move one fact between `## 지금` and `## 이력`: markdown first, then the
        mirror. False - and nothing written - when there is no such fact or it is
        already in that status. `active` restores a fact that ended.

        The same three steps as `add`, for the same reason: the status change
        runs uncommitted, the file is rendered from what this connection now
        sees and fsynced, and only then does the mirror commit. A failed write
        rolls the change back, so a fact is never retired in the mirror while
        the source of truth still lists it as true - the direction in which a
        `daemon reindex` would bring it back.

        The other failure, for a retire or an expire: the file is written and the
        commit then fails. The file says the fact ended and the mirror still has
        it active. `rebuild` only fills gaps, so it adds a `retired` copy for the
        history bullet and leaves the active row alone, and the next rewrite
        renders from the mirror and puts the fact back under `## 지금`. The
        retirement is silently undone and has to be asked for again; nothing the
        owner said is lost, which is why this is the direction the order accepts.
        """
        changed = self._store.set_entry_status(
            entry_id, status, when=now, reason=reason, by=by, commit=False
        )
        if not changed:
            # A no-op UPDATE still opened the implicit transaction.
            self._store.conn.rollback()
            return False
        await self._write_then_commit(now)
        return True

    async def withdraw(
        self,
        entry_id: int,
        *,
        reason: str,
        by: Literal["session", "nightly"],
        now: datetime,
        restore: bool = True,
    ) -> list[int] | None:
        """Retire a memory that should not have been stored, and put back what it
        replaced: markdown first, then the mirror, in one rewrite. The ids put
        back, or None - and nothing written - when there is no such memory or it
        is already retired.

        `restore=False` puts nothing back. For a memory the owner asked for
        (docs/adr/0028, Corrections R1): what it replaced is something they were
        correcting, and a pass does not put back in force the thing the owner
        said was wrong. Both are then under `## 이력`.

        A memory stored in force retires what its `replaces` named on the way in
        (`Store.insert_entry`). When a pass then finds nothing of the owner's
        behind it - a room that was overheard, a sentence the evidence does not
        say - retiring it alone would leave neither in force: the instruction the
        owner did give would stay ended by one they never gave.

        Put back is only a row this memory retired (`Store.entries_superseded_by`)
        that can still be true: not one whose date has passed since - a restore
        would clear that date (`Store.set_entry_status`), which is the owner's
        call and not a pass's - and not one whose key another fact has taken,
        which the unique index would refuse and the whole write with it.
        """
        changed = self._store.set_entry_status(
            entry_id, "retired", when=now, reason=reason, by=by, commit=False
        )
        if not changed:
            self._store.conn.rollback()
            return None
        today = local_date(now)
        restored: list[int] = []
        for row in self._store.entries_superseded_by(entry_id) if restore else ():
            if row["valid_until"] is not None and row["valid_until"] < today:
                continue
            key = row["supersession_key"]
            if key is not None and self._store.active_entry_for_key(key) is not None:
                continue
            if self._store.set_entry_status(
                int(row["id"]),
                "active",
                when=now,
                reason=f"restored: #{entry_id}, which replaced it, was withdrawn",
                by=by,
                commit=False,
            ):
                restored.append(int(row["id"]))
        await self._write_then_commit(now)
        return restored

    async def confirm(
        self,
        entry_id: int,
        message_ids: Sequence[int],
        when: datetime,
        *,
        now: datetime,
        ends: int | None = None,
    ) -> None:
        """Record that the owner said a fact again: markdown first, then the
        mirror. `when` is when they said it, `now` the moment of the rewrite.

        A file write for what looks like two columns, because one of them is on
        the page: a state's stamp is the day it was last confirmed (`stamp`), so
        a confirmation that only reached the mirror would leave `core.md` saying
        "9/2 확인" about a fact the owner repeated yesterday. Same three steps as
        `set_status`; the caller - the weekly pass - has already checked that the
        ids are the owner's words.

        With `ends`, the memory said again also takes the place of that one, if it
        is still in force - `remember` when the owner repeats an older instruction
        over the one that replaced it. One rewrite for both, so nothing can land
        between the confirmation and the replacement (review round 2).
        """
        try:
            for message_id in message_ids:
                self._store.confirm_entry(entry_id, message_id, when, commit=False)
            # Re-read here, as `supersede` does: only a memory still in force is
            # ended - `set_entry_status` would retire one waiting to be checked too.
            row = self._store.entry_by_id(ends) if ends is not None else None
            if row is not None and row["status"] == "active" and self._store.set_entry_status(
                int(row["id"]), "retired", when=now, reason="superseded", by="correction",
                commit=False,
            ):
                self._store.set_entry_successor(int(row["id"]), entry_id, commit=False)
        except BaseException:
            # The changes above are uncommitted on this connection: left there, the
            # next commit of anything would make them durable with no markdown.
            self._store.conn.rollback()
            raise
        await self._write_then_commit(now)

    async def set_kind(
        self, entry_id: int, kind: Literal["trait", "state"], *, now: datetime
    ) -> bool:
        """Re-kind one active fact: markdown first, then the mirror. False - and
        nothing written - when there is no such active fact or it already is
        that kind. The kind is the first word of the stamp, hence the rewrite.
        """
        if not self._store.set_entry_kind(entry_id, kind, commit=False):
            self._store.conn.rollback()
            return False
        await self._write_then_commit(now)
        return True

    async def _write_then_commit(self, moment: datetime) -> None:
        """Steps 2 and 3 of the write order, shared by everything that changes
        the tier. The caller has run step 1 uncommitted on this connection.

        Expiry is folded into step 1 here rather than left to boot. The file is
        a whole rewrite from `active_entries` + `history_entries`, and a row past
        its `valid_until` that still says 'active' is in neither - so on a
        resident that has been up since before the date passed, the next write
        would drop that fact from the source of truth entirely while the mirror
        kept it. Expiring first puts it under `## 이력` in the same rewrite.
        """
        try:
            # Inside the guard, not before it: these run on the connection that
            # is already mid-transaction, so a failure here leaves the caller's
            # change open. `reflection.Reflection.run` commits this same
            # connection to record the run, which would make that durable with no
            # markdown behind it - the unrecoverable direction.
            self._store.expire_due(local_date(moment), commit=False)
            text = _render_from(self._store, moment)
            # **No await between step 1 and the commit** (docs/adr/0028,
            # corrections of 2027-01-01). The write used to go to a thread, and
            # that await let the loop run another connection's insert - the
            # owner's next utterance, an action record - while this one held the
            # write lock. sqlite's busy handler then blocked the loop for its
            # 300 ms, in which this coroutine could not reach its commit either,
            # and the other write failed "database is locked": in the markdown,
            # never in the mirror. So the two fsyncs are paid on the loop
            # (measured in daemon/MEASURED.md), and nothing runs in between.
            _write_core(self._data_dir, text)
        except BaseException:
            # BaseException: a KeyboardInterrupt in the write must not leave the
            # transaction open either.
            self._store.conn.rollback()
            raise
        self._store.conn.commit()


def _render_from(store: Store, moment: datetime) -> str:
    """The file as the mirror stands on this connection, uncommitted rows
    included. ADR 0011: every active fact and every ended one, not the injected
    subset - `ALL_ACTIVE` bounds both."""
    # One "today" for the whole rewrite: the caller's. `_write_then_commit` and
    # `expire_due` expired with this same date, and the default (the clock's)
    # can be a different day - a pass run for an earlier `now`, or midnight
    # crossing between the two reads.
    today = local_date(moment)
    # `kinds="instructions"` with this rewrite's date, not the store's dedicated
    # read for instructions in force, which filters by the clock's: an
    # instruction whose `valid_until` falls between the two would be in no
    # section while still active. Sorted here into that read's order, the one
    # said last first.
    instructions = sorted(
        store.active_entries(ALL_ACTIVE, today=today, kinds="instructions"),
        key=lambda row: (instruction_said(row), row["id"]),
        reverse=True,
    )
    return render(
        store.active_entries(ALL_ACTIVE, today=today),
        store.history_entries(ALL_ACTIVE),
        today=clock_local(moment).date(),
        instructions=instructions,
        pending=store.pending_entries(ALL_ACTIVE),
    )


def expire_due(data_dir: Path, store: Store, now: datetime) -> list[int]:
    """Expire every fact whose `valid_until` has passed, in the file and then the
    mirror, returning their ids. What the app calls once at boot.

    Synchronous because boot is: `app._build_io` runs before there is a loop to
    hand the fsync to, and this happens once. The order is the same as
    `CuratedMemory.add` - mirror change uncommitted, markdown written, mirror
    committed - because an expiry that only touched the mirror would leave
    `core.md` listing the fact under `## 지금`, and the next `daemon reindex` would
    bring it back as true with no date left to expire it by.

    Nothing due means nothing written. A failure rolls back and raises; the
    caller can carry on, because `Store.active_entries` already keeps a
    past-dated fact out of the injection whether or not this succeeded.
    """
    try:
        expired = store.expire_due(local_date(now), commit=False)
        if expired:
            _write_core(data_dir, _render_from(store, now))
    except BaseException:
        store.conn.rollback()
        raise
    store.conn.commit()
    return expired


# --- rebuild ----------------------------------------------------------------


def rebuild(data_dir: Path, store: Store, *, owner_edits: bool = False) -> int:
    """Restore `memory_entries` from `core.md`, returning how many landed.

    Called by `daemon reindex`. Only fills a gap: an entry whose body is already
    active is left alone, so running it twice does nothing the second time. There
    is no content key to dedupe on beyond the body itself, which is correct here
    in a way it would not be for messages - two identical curated facts *are* one
    fact, whereas the same message twice is two messages.

    Provenance cannot come back (see the module docstring), so restored rows are
    `origin='system'` with default importance. That is deliberately visible:
    reflection can tell a fact it concluded from one that a rebuild guessed at.

    Bullets under `## 이력` come back as `retired` rows with
    `status_reason='rebuilt'`, deduped against the rows that already ended the
    same way active ones are against active. Without this a rebuild would either
    lose what the daemon used to believe or - worse - restore it as true. The two
    sets are checked separately because the same sentence can honestly be in
    both: withdrawn once, then said again.

    Bullets under `## 상시 지시` come back as `kind='instruction'`, active, and
    bullets under `## 확인 대기` as `status='pending'` - the two headings the
    module docstring says are read back (docs/adr/0028 section 4). Both are
    `origin='system'` like every rebuilt row, so neither is evidence for
    anything, and neither gets a quote, a route other than the default or a
    session. A pending row with no session is the nightly pass's to verify or
    retire; until then it is in no prompt. Each is deduped against its own kind:
    an instruction against the instructions in force, a pending memory against
    the ones waiting.

    With `owner_edits` - the resident's boot only, never `daemon reindex` or a
    standalone voice run - an instruction the mirror holds and the file does not is
    withdrawn, and a reworded line replaces it, **when the owner edited the file**:
    it is not the text the daemon last wrote, and it is newer than that write
    (`_owner_edited`), and no line under `## 상시 지시` came back with a byte that
    did not decode. Otherwise the file is the daemon's own, behind the mirror - an
    older copy restored, a render another process made from a mirror that had not
    caught up - and it is healed: rendered again from the mirror, nothing withdrawn
    (docs/adr/0028, review round 1).
    """
    parsed = read_core(data_dir)
    if not (
        parsed.active
        or parsed.history
        or parsed.instructions
        or parsed.pending
        or parsed.has_instructions_heading
    ):
        return 0
    # Straight from the table rather than through `active_entries`, which hides a
    # row past its `valid_until`: that row is still active in the mirror, and
    # counting it as missing would insert a second copy with no date at all.
    # Compared as the file shows a body (`_one_line`), which is what `parse`
    # gives back for it.
    active: set[str] = set()
    in_force: dict[str, sqlite3.Row] = {}
    for row in store.conn.execute("SELECT * FROM memory_entries WHERE status = 'active'"):
        if row["kind"] == "instruction":
            in_force[_one_line(row["body"])] = row
        else:
            active.add(_one_line(row["body"]))
    waiting = {_one_line(row["body"]) for row in store.pending_entries(ALL_ACTIVE)}
    history = store.history_entries(limit=ALL_ACTIVE)
    ended = {_one_line(row["body"]) for row in history}
    # An instruction the mirror has ended - superseded, withdrawn, expired. A line
    # in the file that says it is an older copy of the file, not the owner asking
    # again (review round 2): it is never put back, and never read as the owner's
    # rewording of what replaced it. The owner saying it again goes through
    # `remember`, which brings an ended instruction back on their words.
    ended_rules = {_one_line(row["body"]) for row in history if row["kind"] == "instruction"}
    populated = bool(active or in_force or waiting or ended)
    edited = (
        owner_edits
        and parsed.has_instructions_heading
        and not any(UNREADABLE in body for body in parsed.instructions)
        and _owner_edited(data_dir)
    )
    moment = clock_now()
    restored = 0
    def garbled(body: str) -> bool:
        # Boot reconciles a populated mirror, whose rows are not lost: a line
        # that did not decode is that row garbled, not a memory to add beside it.
        return populated and UNREADABLE in body

    for body in parsed.history:
        if body in ended or garbled(body):
            continue
        store.insert_history_entry(body=body, now=moment)
        restored += 1
    for body in parsed.active:
        if body in active or garbled(body):
            continue
        active.add(body)
        new_id = store.insert_entry(
            body=body,
            importance=5,
            trigger_phrases=(),
            origin="system",
            session_kind="reflection",
            modality="text",
            now=moment,
            valid_until=_until_of(parsed, NOW_HEADING, body),
        )
        _apply_marks(store, new_id, parsed.marks.get((NOW_HEADING, body)))
        restored += 1

    # `## 상시 지시` is read as the owner's ruling on what is in force (module
    # docstring). A row past its date is not "gone from the file": the rewrite
    # that follows the date moves it to `## 이력` by itself.
    today = local_date(moment)
    listed = set(parsed.instructions)
    gone = [
        row
        for body, row in in_force.items()
        if parsed.has_instructions_heading
        and body not in listed
        and not (row["valid_until"] is not None and row["valid_until"] < today)
    ]
    added = [
        body
        for body in parsed.instructions
        if body not in in_force and body not in ended_rules and not garbled(body)
    ]
    reworded = _reworded(added, gone) if edited else {}
    # The file lists instructions with the one said last on top, and that order
    # is the precedence the prompt states. A restored line is therefore dated
    # just before the line above it - or now, when it is the top one - and a
    # reworded one keeps the moment the line it replaces was said. Never the
    # rebuild's clock for all of them, which would put an old instruction back
    # above every one still in the mirror. Inserted oldest first, so that lines
    # given the same second are still ordered by id.
    above: datetime | None = None
    missing: list[tuple[str, datetime]] = []
    seen: set[str] = set()
    for body in parsed.instructions:
        if body in seen or garbled(body) or (body in ended_rules and body not in in_force):
            continue
        seen.add(body)
        if body in in_force:
            above = _said(in_force[body])
        elif body in reworded:
            above = _said(reworded[body])
            missing.append((body, above))
        else:
            above = moment if above is None else above - timedelta(seconds=1)
            missing.append((body, above))
    for body, when in reversed(missing):
        old = reworded.get(body)
        new_id = store.insert_entry(
            body=body,
            importance=5,
            trigger_phrases=(),
            origin="system",
            session_kind="reflection",
            modality="text",
            now=moment,
            kind="instruction",
            observed_at=when,
            supersedes=int(old["id"]) if old is not None else None,
            valid_until=_until_of(parsed, INSTRUCTIONS_HEADING, body),
        )
        _apply_marks(store, new_id, parsed.marks.get((INSTRUCTIONS_HEADING, body)))
        restored += 1
    replaced = {int(row["id"]) for row in reworded.values()}
    withdrawn = 0
    for row in gone if edited else []:
        if int(row["id"]) in replaced:
            continue
        withdrawn += store.set_entry_status(
            int(row["id"]), "retired", when=moment, reason=HAND_REMOVED, by="owner"
        )
    for body in parsed.pending:
        if body in waiting or garbled(body):
            continue
        waiting.add(body)
        new_id = store.insert_entry(
            body=body,
            importance=5,
            trigger_phrases=(),
            origin="system",
            session_kind="reflection",
            modality="text",
            now=moment,
            status="pending",
            valid_until=_until_of(parsed, PENDING_HEADING, body),
        )
        _apply_marks(store, new_id, parsed.marks.get((PENDING_HEADING, body)))
        restored += 1
    if withdrawn or replaced:
        # The owner's edit is now in the mirror; the file gets the lines it does
        # not have yet - what was withdrawn or replaced, under `## 이력`.
        _write_core(data_dir, _render_from(store, moment))
        logger.warning(
            "core.md was edited by hand under %s: %d instruction(s) withdrawn, %d reworded",
            INSTRUCTIONS_HEADING,
            withdrawn,
            len(replaced),
        )
    elif gone and not edited:
        # The daemon's own file, behind the mirror: put the lines back.
        _write_core(data_dir, _render_from(store, moment))
        logger.warning(
            "core.md lacked %d instruction(s) the mirror holds and was not edited by "
            "the owner since the daemon wrote it; rendered again, nothing withdrawn",
            len(gone),
        )
    if restored:
        logger.warning(
            "restored %d curated entry(ies) from core.md; their importance, "
            "supersession keys and trigger phrases are defaults, not what "
            "reflection chose - a trigger that used to pull a fact forward is gone, "
            "and dates, evidence and - except for a standing instruction, which "
            "its heading restores - kind are empty until a pass re-confirms them",
            restored,
        )
    return restored


def _said(row: sqlite3.Row) -> datetime:
    """When the owner said an instruction: what orders the list
    (`Store.active_instructions`)."""
    return parse_iso(instruction_said(row))


def _until_of(parsed: ParsedCore, heading: str, body: str) -> str | None:
    found = parsed.marks.get((heading, body))
    return found.valid_until if found is not None else None


def _apply_marks(store: Store, entry_id: int, found: StampMarks | None) -> None:
    """Give a restored row the two marks `insert_entry` has no argument for."""
    if found is None:
        return
    if found.no_mention:
        store.set_entry_no_mention(entry_id, True)
    if found.owner_restore:
        store.conn.execute(
            "UPDATE memory_entries SET status_reason = ?, status_by = 'owner' WHERE id = ?",
            (OWNER_RESTORE, entry_id),
        )
        store.conn.commit()


def _reworded(added: Sequence[str], gone: Sequence[sqlite3.Row]) -> dict[str, sqlite3.Row]:
    """Which new line is which missing instruction with its words changed: each new
    line with the missing one most like it, closest pairs first, each used once."""
    scored = sorted(
        (
            (difflib.SequenceMatcher(None, body, _one_line(row["body"])).ratio(), body, n)
            for body in added
            for n, row in enumerate(gone)
        ),
        reverse=True,
    )
    pairs: dict[str, sqlite3.Row] = {}
    used: set[int] = set()
    for ratio, body, n in scored:
        if ratio < EDIT_SIMILARITY:
            break
        if body in pairs or n in used:
            continue
        pairs[body] = gone[n]
        used.add(n)
    return pairs

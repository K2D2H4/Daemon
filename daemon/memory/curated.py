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

## Two sections, and a stamp that is display-only

`## 지금` holds every active fact, `## 이력` every fact that ended - retired or
expired. A fact that stops being true moves down the file instead of leaving it,
so the owner can see what the daemon used to believe and what replaced it, and so
a rebuild does not resurrect it as true: history bullets come back as `retired`
rows.

Each bullet ends in ` — {stamp}` (`— 상태, 9/2 확인`, `— 대체 9/20, → #41`). The
stamp is rendered from the columns and **never parsed back into them**. `parse`
strips it and keeps the body; `rebuild` restores `kind=NULL` and no dates, which
is rendered and treated as a state nobody has confirmed. So editing a date in the
file changes nothing, and a hand-edited date cannot expire a fact - the same
non-negotiable 3 trade as `importance`, with the same recorded price: after a
`daemon reindex` every fact reads "확인 안 됨" until a pass re-confirms it, an
expired fact is merely `retired`, and "→ #41" is gone because row ids do not
survive.
"""

from __future__ import annotations

import asyncio
import logging
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from daemon.clock import local as clock_local
from daemon.clock import now as clock_now
from daemon.clock import parse_iso
from daemon.fs import write_private_replace
from daemon.memory.log import local_date
from daemon.memory.store import Store

logger = logging.getLogger(__name__)

CORE_FILE = Path("memory") / "core.md"

HEADER = """# core

What I know about you that is worth always remembering. Written by the nightly
reflection pass and rewritten whole, so notes added here by hand do not survive -
the file this reads from is `memory/log/`, and the one you own is
`persona/seed.md`.
"""

_BULLET_RE = re.compile(r"^- (?P<body>.+)$")

NOW_HEADING = "## 지금"
HISTORY_HEADING = "## 이력"

_STAMP_SEP = " — "

_STAMP_RE = re.compile(r" — (?:성향|상태|대체|철회|만료|종료)(?![^\s,])[^—]*$")
"""A trailing stamp: the separator, one of the words `stamp` and `_history_stamp`
open with, then anything up to the end of the line that is not another dash.

Recognised by its opening word rather than by "everything after the last dash",
because a body may contain a dash itself ("커피 — 특히 라떼 — 를 좋아한다") and a v9
file has no stamps at all: cutting at the last dash would silently shorten a fact
the owner stated. Loose about what *follows* the word, because the owner may edit
a stamp and the edit must still be thrown away rather than welded onto the body."""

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


# --- rendering / parsing ----------------------------------------------------


@dataclass(frozen=True)
class ParsedCore:
    """What `core.md` says, as bodies only: the facts under `## 지금` and the ones
    under `## 이력`, each in file order, stamps already stripped."""

    active: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)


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


def _month_day(iso: str, today: date) -> str:
    """`9/2`, in the owner's zone - the same local split as `log.local_date`, so a
    fact confirmed at 00:30 is stamped with the day the owner lived it on."""
    day = clock_local(parse_iso(iso)).date()
    if day.year != today.year:
        return f"{day.year}/{day.month}/{day.day}"
    return f"{day.month}/{day.day}"


def render(active: list[sqlite3.Row], history: list[sqlite3.Row], *, today: date) -> str:
    """The whole file: the header, every active fact under `## 지금`, every fact
    that ended under `## 이력`.

    Multi-line bodies are folded to one line: the format is one bullet per entry,
    so a body containing a newline would parse back as two entries - and a curated
    fact is a sentence, not a document.

    Both headings are always written, even over an empty section. A file with no
    headings is how `parse` recognises one written before v10, and an empty
    history is not that.
    """
    lines = [HEADER, NOW_HEADING, ""]
    for row in active:
        lines.append(f"- {_one_line(row['body'])}{_STAMP_SEP}{stamp(row, today)}")
    lines += ["", HISTORY_HEADING, ""]
    for row in history:
        lines.append(f"- {_one_line(row['body'])}{_STAMP_SEP}{_history_stamp(row, today)}")
    return "\n".join(lines) + "\n"


def parse(text: str) -> ParsedCore:
    """Bodies, in file order, split by section. Anything that is not a bullet is
    ignored rather than fatal, for the same reason `log.parse` is forgiving: this
    is the source of truth, so a hand-mangled file must degrade to fewer entries,
    never to an exception that fails every future reflection.

    Stamps are stripped and **nothing in them is read**: not the kind, not the
    date, not the successor (module docstring).

    Bullets are active until `## 이력` says otherwise, so a file from before v10 -
    no headings, no stamps - parses as all active, and so does a bullet under a
    heading a person added. Erring toward active is erring toward keeping: the
    alternative reading would retire facts on the strength of a typo in a heading.
    """
    active: list[str] = []
    history: list[str] = []
    target = active
    for raw in text.split("\n"):
        line = raw.rstrip()
        if line == HISTORY_HEADING:
            target = history
            continue
        if line == NOW_HEADING:
            target = active
            continue
        match = _BULLET_RE.match(line)
        if match:
            body = _STAMP_RE.sub("", match["body"]).strip()
            if body:
                target.append(body)
    return ParsedCore(active=active, history=history)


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
        kind: Literal["trait", "state"] | None = None,
        observed_at: datetime | None = None,
        evidence: Sequence[int] = (),
        valid_until: str | None = None,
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
            commit=False,
        )
        await self._write_then_commit(moment)
        return entry_id

    async def set_status(
        self,
        entry_id: int,
        status: Literal["active", "retired", "expired"],
        *,
        reason: str,
        by: Literal["owner", "consolidation", "correction", "expiry", "review"],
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

    async def confirm(
        self, entry_id: int, message_ids: Sequence[int], when: datetime, *, now: datetime
    ) -> None:
        """Record that the owner said a fact again: markdown first, then the
        mirror. `when` is when they said it, `now` the moment of the rewrite.

        A file write for what looks like two columns, because one of them is on
        the page: a state's stamp is the day it was last confirmed (`stamp`), so
        a confirmation that only reached the mirror would leave `core.md` saying
        "9/2 확인" about a fact the owner repeated yesterday. Same three steps as
        `set_status`; the caller - the weekly pass - has already checked that the
        ids are the owner's words.
        """
        for message_id in message_ids:
            self._store.confirm_entry(entry_id, message_id, when, commit=False)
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
            # Rendered on this thread because a sqlite connection belongs to the
            # thread that made it (see store.Store); only the write, which fsyncs
            # twice, is worth handing to the executor.
            #
            # Inside the guard, not before it: these run on the connection that
            # is already mid-transaction, so a failure here leaves the caller's
            # change open. `reflection.Reflection.run` commits this same
            # connection to record the run, which would make that durable with no
            # markdown behind it - the unrecoverable direction.
            self._store.expire_due(local_date(moment), commit=False)
            text = _render_from(self._store, moment)
            await asyncio.to_thread(write_private_replace, core_path(self._data_dir), text)
        except BaseException:
            # BaseException because the await above is a cancellation point, and a
            # daemon shutting down mid-pass must not leave the transaction open
            # either - `app.py` cancels the reflection catch-up task on every
            # lifespan exit.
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
    return render(
        store.active_entries(ALL_ACTIVE, today=local_date(moment)),
        store.history_entries(ALL_ACTIVE),
        today=clock_local(moment).date(),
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
            write_private_replace(core_path(data_dir), _render_from(store, now))
    except BaseException:
        store.conn.rollback()
        raise
    store.conn.commit()
    return expired


# --- rebuild ----------------------------------------------------------------


def rebuild(data_dir: Path, store: Store) -> int:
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
    """
    parsed = read_core(data_dir)
    if not parsed.active and not parsed.history:
        return 0
    # Straight from the table rather than through `active_entries`, which hides a
    # row past its `valid_until`: that row is still active in the mirror, and
    # counting it as missing would insert a second copy with no date at all.
    active = {
        row["body"]
        for row in store.conn.execute("SELECT body FROM memory_entries WHERE status = 'active'")
    }
    ended = {row["body"] for row in store.history_entries(limit=ALL_ACTIVE)}
    moment = clock_now()
    restored = 0
    for body in parsed.history:
        if body in ended:
            continue
        store.insert_history_entry(body=body, now=moment)
        restored += 1
    for body in parsed.active:
        if body in active:
            continue
        store.insert_entry(
            body=body,
            importance=5,
            trigger_phrases=(),
            origin="system",
            session_kind="reflection",
            modality="text",
            now=moment,
        )
        restored += 1
    if restored:
        logger.warning(
            "restored %d curated entry(ies) from core.md; their importance, "
            "supersession keys and trigger phrases are defaults, not what "
            "reflection chose - a trigger that used to pull a fact forward is gone, "
            "and kind, dates and evidence are empty until a pass re-confirms them",
            restored,
        )
    return restored

"""When a conversation is over, and which ones nobody has gone over yet
(docs/adr/0028, docs/design/2026-12-31-living-memory-design.md §B2).

The pass itself is `daemon/reflection.py:Reflection.run_session`. This module is
only the question of *when*: it holds no store and makes no call.

  * **Typed conversation** ends by going quiet. Every typed row books a one-shot
    for `quiet` after it, under the session's own job id, so the next row moves
    that same job instead of adding one. It fires when nothing has been said for
    that long.
  * **A voice session** ends when it is closed, and its pass is booked for
    `VOICE_SETTLE` later - and moved again if the conversation goes on in
    another session before then (docs/adr/0028, Corrections R2).

Its own detector, on purpose. The wake loop also knows when a conversation
ended, but only in `wake` mode and behind a daily fuse - and the session pass has
to run in every mode, the default `pipeline` included.

A one-shot lives in the scheduler's memory, so a restart loses it. The two
functions at the bottom are what boot reads to put that right: the sessions to
settle now, and the ones to book again.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

from daemon.clock import now as clock_now
from daemon.memory.base import LoggedMessage
from daemon.memory.log import from_iso
from daemon.memory.store import Store
from daemon.reflection import NEAR_SESSION, eligible, settled_sessions

MARGIN = timedelta(seconds=5)
"""Past the quiet gap by this much, so the pass does not arrive in the very second
the gap closes and find the conversation, by a rounding, still going."""

VOICE_SETTLE = timedelta(minutes=3)
"""How long after a voice session closes its pass runs. Not at once: the next
wake word is usually seconds away and belongs to the same exchange, and the pass
reads the conversation after as well as the one before
(`reflection.NEAR_SESSION`). The cost is that a memory waiting to be checked
waits three minutes longer."""

Schedule = Callable[[str, datetime, Callable[[], Awaitable[None]]], None]
"""`(job id, when, what to run)`. Booking an id a second time moves the job."""


def job_id(session_id: str) -> str:
    return f"session-{session_id}"


class SessionSchedule:
    """Books a session's pass. Subscribed to both surfaces' `SessionTracker`s."""

    def __init__(
        self,
        *,
        quiet: timedelta,
        schedule: Schedule,
        run: Callable[[str], Awaitable[None]],
        saved: Callable[[str], bool] | None = None,
    ) -> None:
        self._quiet = quiet
        self._schedule = schedule
        self._run = run
        # Did this session store a memory itself (`remember`). Asked only of a
        # voice session that closed with nothing of the owner's recorded in it.
        self._saved = saved
        # The voice sessions the owner said something in. One that opened on a
        # false wake and closed with no row, or with only the daemon's own
        # line in it, has nothing to settle, and is told from a real one here
        # because this object has no store to ask.
        self._spoken: set[str] = set()
        # The voice sessions that have closed and whose pass has not come due,
        # with when it is booked for, when they closed, and the one session
        # after the close they wait for (`_hold`).
        self._settling: dict[str, datetime] = {}
        self._closed_at: dict[str, datetime] = {}
        self._follower: dict[str, str] = {}

    def touched(self, message_id: int | None, message: LoggedMessage) -> None:
        """A row was written. A typed one pushes its session's pass to `quiet`
        after it; a spoken one is only noted, since a voice session has an end
        of its own. A row with no session - a proactive line - books nothing.

        Either kind also holds back a voice session that has just closed
        (`_hold`): the conversation went on.

        A typed row that arrives late books from when it *arrived*, not from the
        time it carries. A message sent while the machine slept is stamped with
        the sender's clock; booked from that, its pass came due in the past and
        ran while the turn it belonged to was still being answered."""
        session_id = message.session_id
        if session_id is None:
            return
        self._hold(session_id)
        if message.modality != "text":
            if message.role == "user":
                self._spoken.add(session_id)
            return
        now = clock_now()
        self.resumed(session_id, message.ts if now - message.ts < self._quiet else now)

    def resumed(self, session_id: str, last: datetime) -> None:
        """Book a typed session whose newest row was written at `last`. Also what
        boot calls for a conversation a restart cut short (`waiting_sessions`)."""
        self._book(session_id, last + self._quiet + MARGIN)

    def closed(self, session_id: str) -> None:
        """A voice session ended: its pass is booked for `VOICE_SETTLE` from now,
        and so again is every one that closed before it and has not come due.
        Unless the owner said nothing in it. A reconnect is a new session with a
        new id, and gets a pass of its own if anything was said in *it*.

        Or unless it saved a memory all the same (`saved`): a spoken `remember`
        runs before its utterance is written down, and a session that closed in
        between holds a memory in force with no row behind it. The pass is what
        withdraws it, and nothing else would ever come for it."""
        if session_id not in self._spoken and not (
            self._saved is not None and self._saved(session_id)
        ):
            return
        self._spoken.discard(session_id)
        self._hold(session_id)
        self._settle(session_id)

    def _settle(self, session_id: str) -> None:
        now = clock_now()
        self._closed_at[session_id] = now
        self._follower.pop(session_id, None)
        self._wait(session_id, now + VOICE_SETTLE)

    def _wait(self, session_id: str, when: datetime) -> None:
        self._settling[session_id] = when
        self._book(session_id, when)

    def _hold(self, session_id: str) -> None:
        """Something happened in `session_id`: a voice session that closed and is
        still waiting for its pass waits again, `VOICE_SETTLE` from now, when
        this is the session it waits for.

        A wake word a minute later opens a new session, and the two are one
        exchange to the owner: "기억해 줘" in the first and "띄워 줘" in the
        second, or the value in the first and "아까 그거 기억해 줘" in the second.
        In v0.1.104 the first one's pass ran the moment it closed, twelve seconds
        before the second began, and judged a save whose command had not been
        run yet. One whose time has already come is not moved: it has run, or is
        about to.

        It waits for one session: the first that has a row after it closed,
        within `NEAR_SESSION` of the close - the sessions its pass reads. Not for
        whatever comes after that one, and never past the close plus
        `NEAR_SESSION` plus `VOICE_SETTLE` (review round 1): typed chat every two
        minutes moved the pass along for as long as it went on, and the memory
        waited unchecked behind it.
        """
        now = clock_now()
        for waiting, due in list(self._settling.items()):
            if due <= now:
                del self._settling[waiting]
                self._closed_at.pop(waiting, None)
                self._follower.pop(waiting, None)
                continue
            if waiting == session_id:
                continue
            closed = self._closed_at[waiting]
            if waiting not in self._follower and now - closed <= NEAR_SESSION:
                self._follower[waiting] = session_id
            if self._follower.get(waiting) == session_id:
                cap = closed + NEAR_SESSION + VOICE_SETTLE
                self._wait(waiting, min(now + VOICE_SETTLE, cap))

    def _book(self, session_id: str, at: datetime) -> None:
        self._schedule(job_id(session_id), at, partial(self._run, session_id))


def _unmarked(
    data_dir: Path, store: Store, *, now: datetime, days: int
) -> list[tuple[str, datetime, bool]]:
    """Sessions of the last `days` with no marker and something in them a pass
    could read: `(id, when its last row was written, is it a voice session)`.

    "Something a pass could read" is what keeps the rebuilt out. After `daemon
    reindex` every restored row sits in an `r…` session and none of them may be
    evidence (docs/adr/0028 §4), so such a session would be a model call that
    cannot store anything, once per conversation in the whole history. One that
    was carried on after the rebuild has live rows in it and is read like any
    other.
    """
    settled = settled_sessions(data_dir)
    out = []
    for session in store.sessions_between(now - timedelta(days=days), now):
        session_id = session["session_id"]
        if session_id in settled:
            continue
        rows = store.session_rows(session_id)
        if not any(eligible(row) for row in rows):
            continue
        out.append((session_id, from_iso(session["last_ts"]), rows[-1]["session_kind"] == "voice"))
    return out


def unsettled_sessions(
    data_dir: Path,
    store: Store,
    *,
    now: datetime,
    quiet: timedelta,
    days: int = 2,
    open_voice: Collection[str] = (),
) -> list[str]:
    """The sessions that are over and that no pass has settled, earliest first.

    Over means quiet for `quiet`, for a typed one. A voice session has an end
    somebody announces instead: it is over unless it is in `open_voice`, the
    sessions the voice surface has open right now - one found in the mirror and
    not open has been closed, or the process that held it is gone. Older than
    `days` is not this function's: the nightly pass reads those with their day
    (`Reflection.run`).
    """
    return [
        session_id
        for session_id, last, voice in _unmarked(data_dir, store, now=now, days=days)
        if session_id not in open_voice and (voice or now - last >= quiet)
    ]


def waiting_sessions(
    data_dir: Path, store: Store, *, now: datetime, quiet: timedelta, days: int = 2
) -> list[tuple[str, datetime]]:
    """The typed sessions still inside their quiet gap, with the time of their
    last row: what a restart has to book again, or nobody will until the night."""
    return [
        (session_id, last)
        for session_id, last, voice in _unmarked(data_dir, store, now=now, days=days)
        if not voice and now - last < quiet
    ]

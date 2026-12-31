"""Which conversation a row belongs to (docs/adr/0028).

A session is one voice session, or one stretch of typed conversation with no
`SESSION_QUIET` of silence in it. Its id is a column (`messages.session_id`,
`actions.session_id`, `memory_entries.session_id`) and never prose, for the reason
every other provenance field is (docs/CONTRACTS.md non-negotiable 3).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Literal

from daemon.memory.base import LoggedMessage

logger = logging.getLogger(__name__)

SESSION_QUIET = timedelta(minutes=20)
"""How long a typed conversation is quiet before the next message starts a new one."""

NEAR_SESSION = timedelta(minutes=15)
"""How close another conversation has to be to count as the same exchange: the
one before, if it ended this long or less before this one began, and the one
after, if it began this long or less after this one ended. Every wake word opens
a new voice session, so "벨라 그리고 아까 그거 기억해 줘" is a save in one session
about a value in the one before, and "기억해 줘" followed by "띄워 줘" a minute
later is a save whose command ran in the one after.

Here, in the memory layer, so that `daemon.memory.standing` can cut with it;
`daemon.reflection` re-exports it."""

_PREFIX = {"text": "t", "voice": "v", "rebuilt": "r"}


def session_id(surface: Literal["text", "voice", "rebuilt"], at: datetime) -> str:
    """`t20261230T113200Z`: the surface's letter and the session's first instant in UTC.

    `rebuilt` is a guess made from the gaps between rows restored from the markdown,
    which keeps no session (`Store.assign_sessions`). The letter says so, so that a
    reader can tell a session that was observed from one that was inferred. A naive
    datetime is read as already UTC, as `daemon.memory.log.utc_iso` reads one.
    """
    return f"{_PREFIX[surface]}{_utc(at).strftime('%Y%m%dT%H%M%SZ')}"


def _utc(at: datetime) -> datetime:
    return at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)


RowListener = Callable[[int | None, LoggedMessage], None]
CloseListener = Callable[[str], None]


class SessionTracker:
    """Which session the row being written belongs to, for one surface.

    One per surface per process: the text loop's, and the voice runtime's. It
    holds no storage and makes no call - `Companion.record` asks it for an id
    before a row is written and tells it once the row is.

    **Typed conversation** has no beginning or end anyone announces, so a session
    is a stretch with no `quiet` of silence in it, measured from the row before.
    `seed` is `Store.last_session("text")` at boot: without it a restart in the
    middle of a conversation would cut it into two sessions, and the half before
    the restart would be settled without the half after.

    **Voice** has both: `open` when the conversation starts, `close` when it ends,
    and every row in between carries that one id however long the room is silent.

    Subscribers are how the rest of the daemon follows along without `Companion`
    knowing them (the session pass, a `remember` waiting for the words it rests
    on). A subscriber that raises is logged and skipped: the row is already
    written, and what it would have done is a smaller loss than the turn.
    """

    def __init__(
        self,
        surface: Literal["text", "voice"],
        *,
        quiet: timedelta = SESSION_QUIET,
        seed: tuple[str, datetime] | None = None,
    ) -> None:
        self._surface: Literal["text", "voice"] = surface
        self._quiet = quiet
        self._current: str | None = None
        self._last: datetime | None = None
        self._on_row: list[RowListener] = []
        self._on_close: list[CloseListener] = []
        # Only a typed session outlives the process. One guessed from a rebuild (an
        # `r…` id, `Store.assign_sessions`) is carried on like one that was observed:
        # after `daemon reindex` it is still the conversation the owner is in.
        if seed is not None and surface == "text":
            self._current, self._last = seed[0], _utc(seed[1])

    @property
    def surface(self) -> Literal["text", "voice"]:
        """Which surface's conversations this follows."""
        return self._surface

    @property
    def current(self) -> str | None:
        """The session the last row went into, or the open voice session. None
        before the first row, and after `close`.

        For text it is not a claim that the session is still going: whether the
        next row joins it is decided when that row arrives (`stamp`).
        """
        return self._current

    def open(self, at: datetime) -> str:
        """Start a session at `at`, whatever came before. Voice calls this once per
        conversation, so two a minute apart are two sessions."""
        self._current = session_id(self._surface, at)
        self._last = _utc(at)
        return self._current

    def stamp(self, ts: datetime) -> str:
        """The session a row written at `ts` belongs to.

        Text: the current one if the row before it was at most `quiet` earlier,
        otherwise a new one that starts at `ts`. Voice: the open one, and a row
        that arrives with none open starts one rather than going without.
        """
        moment = _utc(ts)
        if self._current is None or self._last is None:
            return self.open(moment)
        if self._surface == "text" and moment - self._last > self._quiet:
            return self.open(moment)
        # A row stamped a clock step before the last one is not a gap, and must not
        # move the point the next gap is measured from backwards.
        self._last = max(self._last, moment)
        return self._current

    def recorded(self, message_id: int | None, message: LoggedMessage) -> None:
        """A row has been written. `message_id` is None when its id could not be
        resolved; `message.session_id` is None for a row that belongs to no
        session (a proactive line), which subscribers are told about too."""
        for listener in self._on_row:
            try:
                listener(message_id, message)
            except Exception:
                logger.exception("a session subscriber failed on a recorded row")

    def close(self) -> str | None:
        """End the current session and say which it was. None, and nobody is told,
        when none was open."""
        closed, self._current, self._last = self._current, None, None
        if closed is None:
            return None
        for listener in self._on_close:
            try:
                listener(closed)
            except Exception:
                logger.exception("a session subscriber failed on the close of %s", closed)
        return closed

    def subscribe(
        self,
        *,
        on_row: RowListener | None = None,
        on_close: CloseListener | None = None,
    ) -> None:
        """Be told of every recorded row, of every close, or both."""
        if on_row is not None:
            self._on_row.append(on_row)
        if on_close is not None:
            self._on_close.append(on_close)


def session_start(session_id: str) -> datetime | None:
    """The instant in a session's id, or None for an id that holds none."""
    try:
        return datetime.strptime(session_id[1:], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    except ValueError:
        return None

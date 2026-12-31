"""Which conversation a row belongs to (docs/adr/0027).

A session is one voice session, or one stretch of typed conversation with no
`SESSION_QUIET` of silence in it. Its id is a column (`messages.session_id`,
`actions.session_id`, `memory_entries.session_id`) and never prose, for the reason
every other provenance field is (docs/CONTRACTS.md non-negotiable 3).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal

SESSION_QUIET = timedelta(minutes=20)
"""How long a typed conversation is quiet before the next message starts a new one."""

_PREFIX = {"text": "t", "voice": "v", "rebuilt": "r"}


def session_id(surface: Literal["text", "voice", "rebuilt"], at: datetime) -> str:
    """`t20261230T113200Z`: the surface's letter and the session's first instant in UTC.

    `rebuilt` is a guess made from the gaps between rows restored from the markdown,
    which keeps no session (`Store.assign_sessions`). The letter says so, so that a
    reader can tell a session that was observed from one that was inferred. A naive
    datetime is read as already UTC, as `daemon.memory.log.utc_iso` reads one.
    """
    moment = at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)
    return f"{_PREFIX[surface]}{moment.strftime('%Y%m%dT%H%M%SZ')}"

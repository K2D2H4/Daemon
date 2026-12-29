"""Whether what she cites is something real.

`say`, `offer` and `hold` must each cite at least one ground, and this is the one
content check code makes on a wake (docs/adr/0024): it does not judge whether she
should speak, only that what she says is about something that exists - a fact she
holds, a line of conversation, an event she was shown, a search result, or an item
on her later list.

| id | resolves when | kind |
|---|---|---|
| `f:<n>` | `memory_entries` row, active and not past its `valid_until` | `fact` |
| `m:<n>` | `messages` row with `quality='ok'`, not her own proactive line | `thread` |
| `e:<n>` | an event listed to her in this wake | `event` |
| `s:<date>:<n>` | a search hit from this wake, or journalled in the last 48 hours | `news` |
| `h:<date>:<n>` | an open item on the later list, or one held in this wake | its first ground's |

Nothing later than `session.now` resolves: a replay steps the clock through this
code, and a row that does not exist yet is not real yet.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

from daemon.memory.log import local_date, utc_iso
from daemon.memory.store import Store
from daemon.proactivity.journal import Held

if TYPE_CHECKING:
    from daemon.proactivity.wake_tools import WakeSession

GroundKind = Literal["event", "thread", "fact", "news"]

_ROW_RE = re.compile(r"[fm]:(\d{1,18})")
"""ASCII digits only and short enough for sqlite's integer: `int()` would also take
`١٢`, `1_0` and a number no rowid can be."""

_KIND_BY_PREFIX: dict[str, GroundKind] = {"f": "fact", "m": "thread", "e": "event", "s": "news"}


def resolve(ground: str, *, session: WakeSession, store: Store) -> GroundKind | None:
    """The kind of thing `ground` points at, or None when it points at nothing."""
    prefix = ground[:2]
    if prefix in {"f:", "m:"}:
        match = _ROW_RE.fullmatch(ground)
        if match is None:
            return None
        row_id = int(match[1])
        if prefix == "f:":
            return "fact" if _active_fact(store, row_id, session) else None
        return "thread" if _ok_message(store, row_id, session) else None
    if prefix == "e:":
        return "event" if ground in session.events else None
    if prefix == "s:":
        if ground in session.hits or ground in session.journal.search_hits(session.now):
            return "news"
        return None
    if prefix == "h:":
        held = _open_held(session)
        return _held_kind(held[ground], held) if ground in held else None
    return None


def _active_fact(store: Store, entry_id: int, session: WakeSession) -> bool:
    row = store.entry_by_id(entry_id)
    if row is None or row["status"] != "active":
        return False
    # The same end-date rule `Store.active_entries` applies before a fact reaches a
    # prompt: a row can still say 'active' the morning after its `valid_until`.
    if row["valid_until"] is not None and row["valid_until"] < local_date(session.now):
        return False
    return row["created_at"] <= utc_iso(session.now)


def _ok_message(store: Store, message_id: int, session: WakeSession) -> bool:
    row = store.messages_by_ids([message_id]).get(message_id)
    return (
        row is not None
        and row["quality"] == "ok"
        # Her own earlier line is not a thread with the owner: citing it would make
        # having spoken a reason to speak again.
        and row["session_kind"] != "proactive"
        and row["ts"] <= utc_iso(session.now)
    )


def _open_held(session: WakeSession) -> dict[str, Held]:
    """The later list as she can cite it: what the journal holds open, plus what this
    wake has held, which the journal does not have until the wake ends."""
    cited = {ground for sent in session.sent for ground in sent.grounds}
    items = [*session.journal.held_open(session.now), *session.held]
    return {
        held.id: held
        for held in items
        if held.id not in cited and held.expires_at > session.now
    }


def _held_kind(item: Held, held: dict[str, Held]) -> GroundKind | None:
    """What a held item is about: the kind of its first ground.

    Read off the id's prefix rather than resolved again. Its grounds were resolved
    when it was held, and some of them cannot be resolved twice - an `e:` id belongs
    to the wake that listed the event. An item held on the strength of another held
    item is followed to that one; `seen` ends a chain that loops.
    """
    seen = {item.id}
    while True:
        first = item.grounds[0] if item.grounds else ""
        if first[:2] != "h:":
            return _KIND_BY_PREFIX.get(first[:1]) if first[1:2] == ":" else None
        if first in seen or first not in held:
            return None
        seen.add(first)
        item = held[first]

"""What is always in front of the model, read without a search.

Two lists (docs/design/2026-12-31-living-memory-design.md C, D): the standing
instructions in force - what the owner asked for "from now on" - and the facts. The
text path already gets the facts with every search (`MemoryRecall._curated_tier`);
a voice session is opened before anything has been said, so there is no query to
search with, and a wake has none either. This is the read for a moment like that.

**No model call and no embedder call**: two indexed reads of `memory_entries`. It
runs on every text turn and at the opening of every voice session, which is the
latency path (docs/CONTRACTS.md 2).

A memory that is `pending` is in neither list. The store's two reads leave it out,
and nothing here adds it back: it was stored in a session that had read somebody
else's text, and it is not in force until a later pass has checked it
(docs/adr/0027).
"""

from __future__ import annotations

from daemon.memory.base import RecalledItem
from daemon.memory.curated import MAX_INJECTED
from daemon.memory.recall import _curated_item
from daemon.memory.store import Store


class StandingReader:
    """The standing instructions and the facts, as the items a prompt is rendered from."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def instructions(self, limit: int = 30) -> list[RecalledItem]:
        """Standing instructions in force, newest first: when a budget cuts the
        list, what survives is the latest thing the owner asked for."""
        return [
            _curated_item(row, triggered=False)
            for row in self._store.active_instructions(limit)
        ]

    def facts(self, limit: int = MAX_INJECTED) -> list[RecalledItem]:
        """The facts, most important first, with no query to rank them by. The same
        rows the search's curated tier injects, less the trigger ordering."""
        return [
            _curated_item(row, triggered=False) for row in self._store.active_entries(limit)
        ]

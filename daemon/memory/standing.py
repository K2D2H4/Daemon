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
(docs/adr/0028).
"""

from __future__ import annotations

import logging

from daemon.memory.base import RecalledItem
from daemon.memory.recall import curated_item
from daemon.memory.store import Store

logger = logging.getLogger(__name__)

STANDING_ROWS = 500
"""How many rows either list reads. Not the limit that decides what is shown: the
block has a ceiling in characters for each list (`daemon/companion.py`), and says
how many it left out. This is far above what either ceiling admits, so that count
is true and a row limit never cuts first, unseen."""


class StandingReader:
    """The standing instructions and the facts, as the items a prompt is rendered from."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def instructions(self, limit: int = STANDING_ROWS) -> list[RecalledItem]:
        """Standing instructions in force, newest first: when a budget cuts the
        list, what survives is the latest thing the owner asked for.

        One whose origin is `untrusted` is left out and logged. Nothing writes such
        a row - an instruction is stored only on the owner's own words
        (docs/adr/0028) - and this is the backstop for the day something does: text
        from elsewhere must not be read as "the owner told you to". Not "only the
        owner's": a `daemon reindex` brings an instruction back as `system`, and it
        is still in force.
        """
        items = []
        for row in self._store.active_instructions(limit):
            if row["origin"] == "untrusted":
                logger.warning(
                    "standing: instruction %s has an untrusted origin and is not injected",
                    row["id"],
                )
                continue
            items.append(curated_item(row, triggered=False))
        return items

    def facts(self, limit: int = STANDING_ROWS) -> list[RecalledItem]:
        """The facts, most important first, with no query to rank them by. The same
        rows the search's curated tier injects, less the trigger ordering.

        A `no_mention` fact is left out: there is no query here that could have
        named it."""
        return [
            curated_item(row, triggered=False)
            for row in self._store.active_entries(limit)
            if not row["no_mention"]
        ]

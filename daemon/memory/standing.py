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

import json
import logging
import re
import shlex
import sqlite3
from pathlib import PurePath
from typing import Any

from daemon.memory.base import RecalledItem
from daemon.memory.recall import curated_item
from daemon.memory.store import Store

logger = logging.getLogger(__name__)

STANDING_ROWS = 500
"""How many rows either list reads. Not the limit that decides what is shown: the
block has a ceiling in characters for each list (`daemon/companion.py`), and says
how many it left out. This is far above what either ceiling admits, so that count
is true and a row limit never cuts first, unseen."""

REMEMBER_CUES = (
    "기억", "잊지", "앞으로", "다음부터", "이제부터", "저장", "메모", "적어", "알아둬", "알아 둬",
)
"""Words by which the owner asks for something to be kept (docs/adr/0028,
corrections of 2027-01-01, R1). An instruction with one in the owner's words behind
it was *asked for*, and only such a one has a call bound to it (`bound_actions`)."""

BINDABLE_TOOLS = ("open_path", "run_command")
"""The calls an instruction can be bound to: what "X 하면 이거 실행해 줘" points at."""

BoundCall = tuple[str, dict[str, Any]]
"""A tool's name and the one argument that says what it starts."""

_TOKEN_EDGE = r"A-Za-z0-9_./~-"
"""What may not stand right before a path or file name for the body to name it: a
longer name may not, a space or a Korean word may."""

_TOKEN_AFTER = r"A-Za-z0-9_/~-"
"""The same for what follows, less the full stop that ends a sentence. A Korean
particle may follow ("start.command를")."""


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

    def bound_actions(self) -> dict[int, BoundCall]:
        """The call each standing instruction is followed with, by entry id, for the
        instructions that have one (docs/adr/0028, corrections of 2027-01-01, R6).

        "기타 연습 사이트 띄워 달라고 하면 이거 바로 실행해 줘" points at a call the
        owner had just watched run. The instruction's words name it loosely ("Guitar
        폴더의 start.command"); the call says exactly what was started. So an
        instruction is bound to the last `open_path` or `run_command` of its own
        conversation whose target its words name - not a call made from somebody
        else's text, not one rebuilt from the markdown, and not a fallback the
        words do not name.

        Only for an instruction in force that is the owner's own and that they asked
        to be kept (`REMEMBER_CUES`): the call is shown on its line, and the command
        gate does not hold it for what was read since (`Companion.remembered_call`).
        A rebuilt instruction has no conversation and gets none.

        Indexed reads only, no model call (docs/CONTRACTS.md 2).
        """
        bound: dict[int, BoundCall] = {}
        for row in self._store.active_instructions(STANDING_ROWS):
            if row["origin"] != "owner" or not row["session_id"] or not self._asked(row):
                continue
            call = _named_call(row["body"], self._candidates(row))
            if call is not None:
                bound[int(row["id"])] = call
        return bound

    def _asked(self, row: sqlite3.Row) -> bool:
        words = [str(row["quote"] or "")]
        ids = [int(i) for i in json.loads(row["evidence"] or "[]")]
        words += [
            str(said["content"])
            for said in self._store.messages_by_ids(ids).values()
            if said["role"] == "user" and said["origin"] == "owner"
        ]
        return any(cue in text for text in words for cue in REMEMBER_CUES)

    def _candidates(self, row: sqlite3.Row) -> list[sqlite3.Row]:
        """The calls of the instruction's conversation, and those it cites, oldest first."""
        cited = [int(i) for i in json.loads(row["evidence_actions"] or "[]")]
        rows = {int(a["id"]): a for a in self._store.actions_for_session(row["session_id"])}
        rows.update(self._store.actions_by_ids(cited))
        return sorted(
            (
                a
                for a in rows.values()
                if a["tool"] in BINDABLE_TOOLS and not a["outside"] and not a["reindexed"]
            ),
            key=lambda a: (a["ts"], a["id"]),
        )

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


def _named_call(body: str, candidates: list[sqlite3.Row]) -> BoundCall | None:
    """The last of `candidates` whose target `body` names, as a call."""
    for action in reversed(candidates):
        try:
            arguments = json.loads(action["arguments"])
        except ValueError:
            continue
        key = "target" if action["tool"] == "open_path" else "command"
        value = arguments.get(key) if isinstance(arguments, dict) else None
        if isinstance(value, str) and value.strip() and _names(body, value.strip()):
            return str(action["tool"]), {key: value.strip()}
    return None


def _names(body: str, target: str) -> bool:
    """Does the instruction's text name this target: the whole of it, or - for a
    single path - its file name ("…Guitar 폴더의 start.command 파일")."""
    if _stands_in(body, target) or _stands_in(body, target.rstrip("/")):
        return True
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", target):
        return False
    try:
        words = shlex.split(target)
    except ValueError:
        return False
    if len(words) != 1:
        return False
    name = PurePath(words[0].rstrip("/")).name
    return len(name) >= 3 and _stands_in(body, name)


def _stands_in(body: str, token: str) -> bool:
    if not token:
        return False
    pattern = rf"(?<![{_TOKEN_EDGE}]){re.escape(token)}(?![{_TOKEN_AFTER}])"
    return re.search(pattern, body) is not None

"""Lane 1 recall (docs/PLAN.md 4.3). Zero LLM calls, two lanes, one score.

The hard constraint first: **no model call happens here.** Recall runs on every
turn including voice turns, where the whole round trip has a sub-second budget.
Embedding the query is allowed - that is a local model, single-digit
milliseconds - and nothing else that thinks.

Why two lanes rather than FTS5 alone. SQLite's `unicode61` tokenizer does not
know Korean morphology, and the failure is not subtle:

    stored: "어제 저녁에 김치찌개 먹었어"
    query "김치찌개"  -> hit           (whole token)
    query "김치"      -> MISS          (not a token boundary)
    query "찌개"      -> MISS          (mid-token)
    query "어제는"    -> MISS          ("어제는" and "어제" are different tokens)

In English, FTS5 alone carries recall. In Korean it does not, which is why the
vector index moved from M2 into M1b - the M1b gate ("quotes yesterday
accurately") is unreachable in Korean without it. A morphological analyser would
be the other answer and was declined: too heavy a dependency for self-hosters.
`tests/test_recall.py` pins the above behaviour so a tokenizer change cannot
quietly invalidate the reasoning.

Scoring, per docs/PLAN.md 4.3:

    score = similarity x exp recency decay (30d half-life) x importance

`similarity` is the sum of the two lanes' contributions, each in [0, 1], so a
message both lanes agree on outranks one only a single lane found. The result is
an ordering key, not a calibrated probability - nothing downstream compares
scores across queries.

**Two tiers come back, and keeping them apart is the point** (docs/PLAN.md 4.1).
The episodic log is large and *searched* - that is the scoring above. The curated
tier (`memory/core.md`, mirrored in `memory_entries`) is small and *always
injected*: no query, no similarity, no decay, and no embedder call, because it is
unconditional and this lane runs on every voice turn. Mixing the two blows the
context window or makes recall meaningless, so they are merged only at the very
end of `search`, with the injected tier appended after the search hits so that it
competes for none of `limit`'s slots.

`importance` (1-10) therefore multiplies nothing here. `messages` has no
importance column and should not get one - rating a raw observation is a
judgement about evidence rather than evidence - so `_importance` below is 1.0 for
every searched row. It is the curated tier that carries importance, as the
ordering key its injection budget truncates by (`Store.active_entries`). That is
a narrower reading of PLAN 4.3's formula than the formula states, and the
deliberate one: nothing this module scores has an importance to multiply by.

**Three more signals, added with the living-memory work (docs/adr/0028), and still
no model call.** An entity the question names lifts the rows that name it
(`ENTITY_BOOST`): "김철수 요즘 어때" should find "김철수가 이직한대", which FTS5 misses
on the particle and a vector may or may not catch. A remembered fact that matches
the question points back at the sentence it was drawn from (`FACT_SOURCE_BOOST`):
the owner asks in the words of the conclusion, not of the day they explained it,
and `memory_fts` - kept current since M2 and read by nothing until now - is the
bridge. And a time word lifts what was said on the days it names (`RANGE_BOOST`,
read by `daemon/memory/timeparse.py`). All three are added to `similarity`; none
changes what the two lanes are.

`lookup` is the same search for a different reader: the owner's `recall` tool
(`daemon/tools/recall_tool.py`). It returns rows with when and where they came
from rather than items for a prompt block, searches what was done and what was
concluded as well as what was said, and - asked to - leaves out everything the
owner did not write.

Degrading is a feature. No embedder, an unreachable Ollama, a malformed FTS
query: each one narrows recall and logs, and none of them raises. A worse recall
result costs the model some context; an exception costs the user their turn.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import sqlite3
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal

import numpy as np

from daemon.clock import local as clock_local
from daemon.clock import now as clock_now
from daemon.llm.base import Embedder, EmbedderRefused
from daemon.memory import timeparse
from daemon.memory.base import RecalledItem
from daemon.memory.curated import MAX_INJECTED
from daemon.memory.entities import UnsafeName, note_path
from daemon.memory.log import from_iso
from daemon.memory.store import Store

logger = logging.getLogger(__name__)

HALF_LIFE_DAYS = 30.0
"""docs/PLAN.md 4.3. A month-old memory is worth half a fresh one."""

CANDIDATE_FACTOR = 4
"""Each lane over-fetches this many times `limit` before scoring, because recency
and importance reorder the pool - taking exactly `limit` per lane would let a
stale top hit crowd out a fresher one that recency would have promoted."""

MIN_CANDIDATES = 20

MAX_QUERY_TOKENS = 32
"""A pasted wall of text would otherwise become a 400-term FTS query."""

BACKFILL_BATCH = 32

SHORTEN_FLOOR = 2000
"""A row longer than this that the embedder refuses is tried again by its first
half, and again, down to here. There is no length to cut to up front: measured
against Ollama's bge-m3 (2026-12-31), a 64,000-character text embeds and one
particular 12,240-character turn is refused with HTTP 400 "the input length exceeds
the context length" from about its 8,000th character on - the server's own
truncation miscounts some text."""

TRIGGER_SCAN = 10 * MAX_INJECTED
"""How far below the injection budget a trigger phrase can reach.

The curated tier is ordered importance DESC and cut off at `MAX_INJECTED`, so
without a wider read a fact the user just named by phrase is unreachable the
moment a budget's worth of more important facts exist - which makes `trigger_phrases`
(docs/PLAN.md 4.3, "+ 트리거 구절 매칭") decorative. Ten budgets deep, because the
scan is what it costs: measured on an M4 Max at 500 active entries, reading them
is 0.75 ms and matching their phrases 0.36 ms, the same order as the FTS5 lane's
1.9 ms and under 1% of the embedder round trip that dominates the turn. It is not
free at absurd sizes - 50k active entries measures 10 ms, because the tier's
ordering has no covering index - but that is a tier that stopped being curated.
"""

CURATED_ROLE = "memory"
"""`role` for an injected curated item. `memory_entries` has no role column and
should not have one: the tier is not something either side said, it is a
conclusion reflection reached, and labelling it "user" would let the daemon's own
inference come back as the user's words."""

SPARE_ROWS = 256
"""Rows kept free at the end of the cached vector matrix so appending one costs no
copy. See `_grow` for why the buffer is over-allocated at all."""

VECTOR_LANE_BUDGET_SECONDS = 3.0
"""Wall-clock ceiling for the query embedding. Generous enough for a cold model
load to sometimes make it, short enough that a stalled Ollama costs one turn of
keyword-only recall instead of half a minute of silence."""

ENTITY_BOOST = 0.15
"""Added to a row's similarity when it names an entity the question names. Small
against a lane's contribution (each is up to 1.0) on purpose: it reorders rows the
lanes already found and never makes a candidate of one they did not."""

FACT_SOURCE_BOOST = 0.2
"""Added to a row a matching active fact cites as evidence. Unlike the entity boost
it can bring in a row neither lane found - that is the point of following a fact
back - and such a row then scores this and nothing else, so it ranks below
anything a lane matched and above nothing at all.

Both weights are starting values. The golden set (`evals/golden_set.py`) cannot
move them: its fixtures hold no entity and no curated fact, so every one of its 50
questions scores the same with these at 0."""

RANGE_BOOST = 0.3
"""Added to a row said on the days a time word in the question names ("어제",
"지난주", "12월 말").

A lift and not a filter, in `search`. Lane 1 runs on everything the owner says, not
only on questions about a day, and what they say is full of these words: "오늘 김철수
만났는데 이직한대" must still find last month's rows about 김철수, and "어제 저녁에 뭐
먹었지?" is as often answered by this morning's "어제 김치찌개 먹었어" as by anything
said yesterday. Keeping only the range was measured on the golden set
(`evals/golden_set.py`, 2026-12-31) and cost one case with every embedder - 94.0 to
92.0% with bge-m3, 60.0 to 58.0% with the stand-in, 56.0 to 54.0% keyword-only -
all of it q01, whose "어제" names a day on which dinner was mentioned and not eaten.
As a lift the set is unchanged, case for case, from 0 up to 0.7; at 1.0 q01 is lost
again. `lookup` does keep to the range, because there a range is what was asked
for.

Twice the entity boost: a day is a stronger hint than a name, and still under what
one lane contributes, so a strong match on another day outranks a weak one on this."""

FACT_SOURCES = 8
"""How many matching facts are followed back to their evidence in one search."""

MIN_NAME_CHARS = 2
"""A one-character entity name is inside nearly every sentence."""

UNBOOSTED_KINDS = frozenset({"self", "assistant"})
"""Entities that are in every conversation. The owner says her name at the start of
most spoken turns; a boost on it would be a boost on every row that greets her."""

DAY_ROWS = 12
"""How much of a named range `lookup` shows when the question's words match less
than was asked for: "어제 뭐 얘기했지?" has no words to match, only a day."""

BESIDE_ACTIONS = 3
"""Action records `lookup` adds for one message it found: what was done in the
same session around the time it was said."""

BESIDE_WINDOW = timedelta(minutes=10)
"""How far from a found message an action of its session still counts as done
about it. A voice session can run for an hour; a request and the command that
answered it are seconds apart."""

NOTE_SECTIONS = 2
"""Dated sections of an entity note `lookup` returns, newest last."""

NOTE_ENTITIES = 2
"""Entity notes returned by one `lookup`."""

HISTORY_STATUSES = ("active", "retired", "expired")
"""What `lookup` reads from the curated tier: what is in force, and what ended.
Not `pending`, which is not in force yet and may never be (docs/adr/0028)."""

_NOTE_SECTION_RE = re.compile(r"^## (\d{4}-\d{2}-\d{2})\s*$")

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
"""Word characters only, matching what `unicode61` treats as token content.
Everything it drops - quotes, `*`, `:`, `^`, `-`, parens - is FTS5 *syntax*, and
that is exactly the point: see `fts_query`."""

_PARTICLES = (
    "에서", "으로", "한테", "께서", "부터", "까지", "이랑", "하고", "에게", "보다",
    "랑", "은", "는", "이", "가", "을", "를", "에", "로", "와", "과", "도", "만", "의", "께",
)
"""Longest first. What `_stem` takes off the end of a word."""

_PREDICATE_ENDINGS = ("다", "고", "요", "서", "며")

_EVERYDAY = frozenset(
    """있다 없다 하다 되다 있는 없는 하는 되는 받는 먹는 싶은 같은 좋은
    요즘 오늘 어제 내일 지금 이번 다음 이름 사람 우리 정말 진짜 그냥 다시 자주
    그거 이거 저거 때문 생각 얘기 이야기 시간 사용자 사장님
    작년 올해 내년 지난주 이번주 다음주 지난달 이번달 다음달 주말 아침 저녁 밤 낮
    회사 집 일 거 것
    that this with what when where which from have been will your about they them
    then than there here just like some more also into over were does
    year years last next week weeks month today tonight yesterday tomorrow time
    thing things""".split()
)
"""Words said about anything at all, so naming no fact in particular (`_body_hit`)."""


def fts_query(text: str) -> str:
    """Turn arbitrary user text into a safe FTS5 MATCH expression.

    FTS5 parses a *bound parameter* as query syntax, so `MATCH ?` with raw user
    text is not safe the way ordinary SQL binding is safe. Real user utterances
    that break it:

        어제 "김치찌개" 먹었나?   ->  unbalanced quote handling, phrase semantics
        C:\\Users 경로 알려줘      ->  `C:` reads as a column filter, "no such
                                      column: C"  ->  OperationalError
        NEAR 라는 단어            ->  `NEAR` is an operator, not a term
        3*4 계산해줘              ->  `*` is the prefix operator

    So: extract word tokens, wrap each in double quotes (a quoted token is a
    literal, and having stripped every non-word character there is no quote left
    inside to escape), and OR them together. OR rather than FTS5's implicit AND
    because this is recall, not retrieval - one matching term is a lead worth
    scoring, and requiring all of them makes any question longer than four words
    return nothing.

    Returns "" when there is nothing to search for; callers skip the lane.
    """
    tokens = _TOKEN_RE.findall(text)[:MAX_QUERY_TOKENS]
    return " OR ".join(f'"{token}"' for token in tokens)


@dataclass(frozen=True, slots=True)
class Hit:
    """One thing `lookup` found, with where it came from.

    Not a `RecalledItem`: that is a line for the prompt block every turn gets, and
    this is an answer to a question somebody asked - so it says which conversation,
    and it can be something that was done or concluded rather than said.
    """

    kind: Literal["message", "action", "fact", "history", "note"]
    at: datetime | None
    """When it was said or done; when a fact was last written. None for a note,
    whose sections carry their own dates in `text`."""
    text: str
    """What was said; an action's arguments as the JSON that was recorded, and
    never its result; a fact's body; a note's newest sections."""
    who: str
    """Whose it is, in the sense its kind has: `owner` or `assistant` for a message
    (the row's origin when a `user` row is not the owner's), the tool for an
    action, the status (`retired`, `expired`) for a history row, the entity's name
    for a note. `instruction` for a standing instruction in force, which the
    recall tool labels 지시 (docs/adr/0028, corrections of 2027-01-01, R8); empty
    for a fact in force."""
    session_id: str | None
    ref: int | str
    """The row's id in its own table: `messages`, `actions`, `memory_entries`,
    `entities`."""


class MemoryRecall:
    """`Recall` over the sqlite mirror: FTS5 keyword lane + numpy vector lane."""

    def __init__(
        self,
        store: Store,
        embedder: Embedder | None = None,
        *,
        now: datetime | None = None,
        half_life_days: float = HALF_LIFE_DAYS,
        data_dir: Path | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        # Where the entity notes are, for `lookup`. The mirror holds their names
        # and not their text; without this a person is found and their note is not.
        self._data_dir = data_dir
        # Configurable because DAEMON_RECALL_HALF_LIFE_DAYS exists: a setting the
        # code ignores is worse than no setting, since it reads as a tuning knob
        # that has been tried.
        self._half_life_days = half_life_days
        # Pinned time makes recency decay - and therefore the golden set's pass
        # rate - reproducible. None means read the clock per call.
        self._now = now
        # The vector index, cached and kept up to date in place rather than
        # reloaded - see `_embeddings` and `_remember`. `_buffer is None` means
        # cold; `_buffer[:_rows]` is the matrix; `_row_of` maps a message id to its
        # row so an upsert can overwrite instead of appending a second vector.
        # Message ids `backfill` found it cannot embed. In memory only: a restart
        # tries each once more, which is how a fixed embedder gets them back.
        self._unembeddable: set[int] = set()
        self._buffer: np.ndarray | None = None
        self._rows = 0
        self._ids: list[int] = []
        self._row_of: dict[int, int] = {}
        # The vector lane can die three ways - no embedder reachable, a dimension
        # mismatch after a model swap, an unfinished backfill - and all three look
        # identical from outside: no exception, no failure, just Korean recall
        # quietly capped at the keyword-only ceiling (measured: 50% against 93%).
        # So the state is recorded rather than only logged, and /health reports it.
        self._vector_lane_error: str | None = None

    # --- search -------------------------------------------------------------

    async def search(self, query: str, *, limit: int = 8) -> list[RecalledItem]:
        """`limit` search hits, then the always-injected curated tier after them.

        One list because `Recall.search` in memory/base.py is the seam both callers
        (daemon/loop.py, daemon/voice/conversation.py) use and it is frozen: a
        second return value or an attribute nobody reads would leave the curated
        tier written every night and injected never, which is the M2 gap this
        closes. `limit` still means what it meant - the tier is *appended*, past
        the cut - so a caller measuring the rank of a search hit (evals/golden_set)
        reads the same index it read before.
        """
        # Read before the lanes so an unhelpful query still injects the tier.
        curated = self._curated_tier(query)
        pool = max(limit * CANDIDATE_FACTOR, MIN_CANDIDATES)
        # A time word in the turn lifts what was said on the days it names
        # (`RANGE_BOOST` says why it lifts and does not filter).
        span = timeparse.date_range(query, clock_local(self._now or clock_now()))
        scored = await self._ranked(query, pool, span=span)
        if not scored:
            return curated

        top = scored[:limit]
        # Messages only. A curated entry is reflection's own output, so marking it
        # would mean nothing to the hygiene rule this serves (docs/PLAN.md 4.2 rule
        # 2, which guards `messages_for_day` against re-extracting what was already
        # injected) - and `memory_entries` has no such column.
        self._store.mark_recalled([message_id for _, message_id, _ in top])
        return [item for _, _, item in top] + curated

    async def _ranked(
        self,
        query: str,
        pool: int,
        *,
        now: datetime | None = None,
        span: tuple[date, date] | None = None,
    ) -> list[tuple[float, int, RecalledItem]]:
        """Both lanes, the facts that point back at a row, and the names the
        question uses, as one ranking. What `search` and `lookup` share."""
        keyword = self._keyword_lane(query, pool)
        vector = await self._vector_lane(query, pool)
        facts = self._fact_sources(query)
        if not keyword and not vector and not facts:
            return []
        names = tuple(
            name
            for row, found in self._entities_named(query)
            if row["kind"] not in UNBOOSTED_KINDS
            for name in found
        )
        return self._score(
            keyword, vector, decay=True, facts=facts, names=names, span=span, now=now
        )

    def _fact_sources(self, query: str) -> set[int]:
        """Ids of the messages that active facts matching `query` rest on.

        `memory_fts` is the keyword lane's twin over the curated tier, with the
        same whole-token strictness - so this finds a fact that shares a word with
        the question, and through it a sentence that shares none. Only facts in
        force: one that was retired no longer says its evidence is worth finding.
        A fact rebuilt from `core.md` cites nothing (the file keeps no evidence),
        so after a rebuild this returns nothing rather than stale ids.
        """
        match = fts_query(query)
        if not match:
            return set()
        found: set[int] = set()
        for row, _ in self._store.search_entries_fts(match, FACT_SOURCES):
            found.update(_int_list(row["evidence"]))
        return found

    def _entities_named(self, query: str) -> list[tuple[sqlite3.Row, tuple[str, ...]]]:
        """Entities whose name or alias appears in `query`, each with all its names
        (casefolded), most mentioned first.

        A substring, for the reason `_trigger_hit` gives: "김철수가" is one token and
        FTS5 would not find 김철수 in it. One read of a table that is a few dozen
        rows on a real install and capped at 500 (`Store.entities`).
        """
        folded = query.casefold()
        if not folded.strip():
            return []
        found = []
        for row in self._store.entities():
            names = _entity_names(row)
            if any(name in folded for name in names):
                found.append((row, names))
        return found

    def _score(
        self,
        keyword: dict[int, float],
        vector: dict[int, float],
        *,
        decay: bool,
        older_than: datetime | None = None,
        exclude_reindexed: bool = False,
        facts: Collection[int] = (),
        names: Sequence[str] = (),
        span: tuple[date, date] | None = None,
        now: datetime | None = None,
    ) -> list[tuple[float, int, RecalledItem]]:
        """Lane hits turned into scored items, best first.

        `decay=False` and `older_than` exist for `associate`, which wants what
        recency decay is there to bury. Shared with `search` so the two cannot
        drift in how a hit becomes an item - only in how it is ranked.

        `exclude_reindexed`, also `associate`-only: `messages.reindexed` marks a
        row `daemon/memory/reindex.py` rebuilt from markdown after the mirror was
        thrown away or fell behind. The markdown carries no provenance
        (non-negotiable 3), so a rebuilt row's `origin` is inferred from `role`,
        not observed - a forward is `role='user'` exactly like the owner's own
        words, so a reindex can hand it `origin='owner'` it never earned. `search`
        still renders such a row (`_label` says "untrusted source" either way,
        reindexed or not), but `associate` treats `origin == 'owner'` as licence
        to quote the content verbatim into a model prompt, and that is exactly
        the check a fabricated `'owner'` slips past.

        **A row the door set aside is never an item**, for `search` and `associate`
        alike (`daemon/memory/quality.py`): `ambient` is a conversation the daemon
        overheard and `noise` is a transcript of nothing, and replaying either as
        "something you said" is how a meeting became the owner's memory. The
        keyword lane already skips them in SQL (`Store.search_fts`); this is the
        vector lane's half, done here because the vector index is a cached matrix
        that knows ids and nothing else - and read from the row at query time, so
        an owner's flip in the admin takes effect on the next search.

        `facts`, `names` and `span` are `search`'s three extra signals (module
        docstring): ids an active fact cites, the casefolded names of entities the
        question names, and the local days a time word in it names. Each adds to
        the similarity before decay, so an old row is still an old row, and only
        `facts` can make a candidate of a row no lane found - such a row has
        `reason="fact"`.
        """
        rows = self._store.messages_by_ids(list(keyword.keys() | vector.keys() | set(facts)))
        now = now or self._now or clock_now()
        scored: list[tuple[float, int, RecalledItem]] = []
        for message_id, row in rows.items():
            if row["quality"] != "ok":
                continue
            if exclude_reindexed and row["reindexed"]:
                continue
            kw = keyword.get(message_id, 0.0)
            vec = vector.get(message_id, 0.0)
            ts = from_iso(row["ts"])
            if older_than is not None and ts >= older_than:
                continue
            recency = _decay(ts, now, self._half_life_days) if decay else 1.0
            similarity = kw + vec
            if message_id in facts:
                similarity += FACT_SOURCE_BOOST
            if names and similarity > 0:
                content = row["content"].casefold()
                if any(name in content for name in names):
                    similarity += ENTITY_BOOST
            if span is not None and similarity > 0 and _in_span(ts, span):
                similarity += RANGE_BOOST
            score = similarity * recency * _importance(row)
            if score <= 0:
                continue
            scored.append(
                (
                    score,
                    message_id,
                    RecalledItem(
                        content=row["content"],
                        ts=ts,
                        role=row["role"],
                        score=score,
                        reason=_reason(kw > 0, vec > 0) if kw > 0 or vec > 0 else "fact",
                        # Carried, not dropped: the column is unforgeable so the
                        # renderer can tell relayed text from the owner's own.
                        origin=row["origin"],
                        message_id=message_id,
                    ),
                )
            )
        # id descending breaks score ties towards the newer message, which is the
        # same preference the decay expresses at coarser resolution.
        scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return scored

    async def associate(
        self, query: str, *, limit: int = 3, min_age_days: float = 30.0
    ) -> list[RecalledItem]:
        """Old memories strongly connected to `query` - PLAN 6.1's type E.

        A separate entry point rather than a flag on `search`, because `search` is
        wrong for this twice and both are load-bearing:

        1. **It multiplies by recency decay.** At a 30-day half-life a
           three-month-old memory arrives at 0.125x, so the items type E is
           looking for are exactly the ones the scoring exists to bury. Here decay
           is off and `min_age_days` is a *floor*: anything recent is excluded,
           because a memory from this morning is not an association, it is the
           conversation.
        2. **It calls `mark_recalled`.** That is right for a turn - the hygiene rule
           in PLAN 4.2 stops reflection re-extracting what the model was just
           shown. It is wrong from a five-minute background tick, which shows
           nobody anything: those rows would be flagged as already-seen and
           `messages_for_day` would drop them from reflection **permanently**. A
           generator that silently starves the reflection pass is worse than an
           absent one, which is why type E shipped as silence until this existed.

        **It also excludes `messages.reindexed` rows**, which `search` does not -
        see `_score`'s docstring. `association_candidates`
        (`daemon/proactivity/candidates.py`) is this method's only caller and
        trusts `origin == "owner"` to decide whether a memory's words may reach a
        model prompt; a reindexed row's `origin` is inferred, not observed, so
        letting one through here would let `daemon reindex` fabricate the one
        thing that check relies on. `tests/test_recall.py` pins this.

        Makes no model call beyond the embedder, same as Lane 1.
        """
        if not query.strip():
            return []
        pool = max(limit * 8, 40)
        keyword = self._keyword_lane(query, pool)
        vector = await self._vector_lane(query, pool)
        if not keyword and not vector:
            return []
        cutoff = (self._now or clock_now()) - timedelta(days=min_age_days)
        scored = self._score(
            keyword, vector, decay=False, older_than=cutoff, exclude_reindexed=True
        )
        return [item for _, _, item in scored[:limit]]

    # --- lookup: a question somebody asked (docs/adr/0028) --------------------

    async def lookup(
        self,
        query: str,
        *,
        limit: int = 8,
        when: tuple[date, date] | None = None,
        trusted_only: bool = False,
        now: datetime | None = None,
    ) -> list[Hit]:
        """What the records hold about `query`: what was said, what was done, what
        is known and what stopped being true, and the notes on anyone it names.

        The engine under the owner's `recall` tool. Deterministic, like `search`:
        the embedder is asked for the question's vector once and nothing else
        thinks. In the order returned:

        * **messages**, ranked exactly as `search` ranks them, at most `limit`;
        * **action records** whose tool name or arguments match, at most half of
          that. The arguments and never the result: a result may be a page or a
          mail, and the schema does not even index it;
        * **what was done beside** those messages (`_beside`): action records of
          a found message's session within `BESIDE_WINDOW` of it, `BESIDE_ACTIONS`
          a message and at most half of `limit` in all, whatever their words;
        * **facts**, in force and ended, whose body matches, at most half of
          `limit`, the ones in force first;
        * **notes** on entities the question names: each one's newest
          `NOTE_SECTIONS` dated sections. Needs `data_dir`.

        **A range of days** is `when`, or else what `timeparse.date_range` reads
        in the question. Messages and actions are kept to it, and when fewer than
        `limit` messages matched, the rest of what was said and done on those days
        is added in the order it happened, up to `DAY_ROWS` rows in all - "어제 뭐
        얘기했지?" has no words to match, only a day. One day is filled from its
        start, a longer range from its end. With a range everything comes
        back in that order. A range read from the question is a hint: if those days
        hold nothing at all, the ranking stands unfiltered. `when` is what the
        caller asked for, and an empty range is then an empty answer.
        Facts and notes are not about a day and are never filtered by one.

        **`trusted_only`** is what makes the owner's tool one that brings nothing
        in from outside (docs/CONTRACTS.md 10). It leaves out, by column and never
        by content:

        * a message whose `origin` is `untrusted`;
        * a message or action rebuilt from the markdown (`reindexed`), whose
          origin is a guess;
        * a fact whose `origin` is `untrusted`;
        * a memory a pass withdrew because nothing of the owner's stood behind
          it (`WITHDRAWN`): a save made in a room that was overheard, or one
          the verifier found the evidence does not say. It is in `## 이력` and
          the admin for the owner to see; handed back here it would read as
          something they once said;
        * an action whose tool brings outside text in (`outside`), and every
          action of a session written after outside text first came into it -
          its first `outside` action or forwarded message - because arguments
          written after a page was read may be the page's;
        * the daemon's own line (`role = 'assistant'`) when its session read
          outside text (`Store.session_has_outside`), because that reply may be
          the page, summarised; when it spoke unasked (`session_kind =
          'proactive'`); and when it answered a delegated task (`channel =
          'delegate'`). The last two have no session id to ask about.

        What it does not leave out, because no column says anything against it:
        the daemon's line with no session id on the owner's own surfaces (a row
        older than schema v12), and the owner-origin request row of a delegated
        task. Nor an action with no session id, which nothing writes: action
        records began with v12 and carry their turn's session, and a delegated
        task records none. A row the door set aside (`quality`) is left out
        either way.
        """
        moment = now or self._now or clock_now()
        span = when or timeparse.date_range(query, clock_local(moment))
        side = max(limit // 2, 1)
        pool = max(limit * CANDIDATE_FACTOR, MIN_CANDIDATES)
        match = fts_query(query)
        shown = _Shown(self._store, trusted_only)

        scored = (
            await self._ranked(query, pool, now=moment, span=span) if query.strip() else []
        )
        rows = self._store.messages_by_ids([message_id for _, message_id, _ in scored])
        messages = [
            rows[message_id]
            for _, message_id, _ in scored
            if message_id in rows and shown.message(rows[message_id])
        ]
        actions = (
            [row for row, _ in self._store.search_actions_fts(match, pool) if shown.action(row)]
            if match
            else []
        )

        found: list[Hit] = []
        if span is not None:
            found = self._days(span, messages, actions, limit=limit, side=side, shown=shown)
        if span is None or (not found and when is None):
            said = messages[:limit]
            done = actions[:side]
            done += self._beside(said, {int(row["id"]) for row in done}, side, shown)
            found = [_message_hit(row) for row in said] + [_action_hit(row) for row in done]

        entries: list[Hit] = []
        if match:
            for row, _ in self._store.search_entries_fts(match, pool, statuses=HISTORY_STATUSES):
                if trusted_only and (row["origin"] == "untrusted" or _withdrawn(row)):
                    continue
                entries.append(_entry_hit(row))
                if len(entries) == side:
                    break
        # Stable, so each half keeps its bm25 order.
        entries.sort(key=lambda hit: hit.kind != "fact")
        found += entries

        if self._data_dir is not None:
            for row, _ in self._entities_named(query)[:NOTE_ENTITIES]:
                text = await asyncio.to_thread(_note_sections, self._data_dir, row["name"])
                if text:
                    found.append(Hit("note", None, text, row["name"], None, int(row["id"])))
        return found

    def _days(
        self,
        span: tuple[date, date],
        messages: list[sqlite3.Row],
        actions: list[sqlite3.Row],
        *,
        limit: int,
        side: int,
        shown: _Shown,
    ) -> list[Hit]:
        """The matches that fall in `span`, filled out with the rest of those days
        when the matches are few, in the order it all happened."""
        said = [row for row in messages if _in_span(from_iso(row["ts"]), span)][:limit]
        done = [row for row in actions if _in_span(from_iso(row["ts"]), span)][:side]
        done += [
            row
            for row in self._beside(said, {int(row["id"]) for row in done}, side, shown)
            if _in_span(from_iso(row["ts"]), span)
        ]
        hits = [_message_hit(row) for row in said] + [_action_hit(row) for row in done]
        if len(said) < limit:
            start, end = _bounds(span)
            have_said = {int(row["id"]) for row in said}
            have_done = {int(row["id"]) for row in done}
            rest = [
                _message_hit(row)
                # Her proactive lines too: they are part of what was said that day.
                for row in self._store.conversation_between(start, end, proactive=True)
                if int(row["id"]) not in have_said and shown.message(row)
            ]
            rest += [
                _action_hit(row)
                for row in self._store.actions_between(start, end)
                if int(row["id"]) not in have_done and shown.action(row)
            ]
            rest.sort(key=_reading_order)
            room = max(DAY_ROWS - len(hits), 0)
            # One day is read from its morning. A longer range is asked for what
            # came last in it.
            hits += rest[:room] if span[0] == span[1] else rest[max(len(rest) - room, 0) :]
        hits.sort(key=_reading_order)
        return hits

    def _beside(
        self, said: list[sqlite3.Row], have: set[int], most: int, shown: _Shown
    ) -> list[sqlite3.Row]:
        """What was done about the messages found: for each, in rank order, the
        `BESIDE_ACTIONS` action records of its session nearest to it in time and
        no further than `BESIDE_WINDOW` away, `most` in all.

        A request and the command that answered it seldom share a whole word -
        "기타 연습 페이지 띄워 줘" and `open ~/Guitar/start.command` - so the
        search of the arguments alone finds the words and not the deed.
        """
        seen = set(have)
        found: list[sqlite3.Row] = []
        by_session: dict[str, list[sqlite3.Row]] = {}
        for message in said:
            session_id = message["session_id"]
            if session_id is None:
                continue
            if session_id not in by_session:
                by_session[session_id] = [
                    row for row in self._store.actions_for_session(session_id) if shown.action(row)
                ]
            at = from_iso(message["ts"])
            near = sorted(
                (
                    (abs(from_iso(row["ts"]) - at), int(row["id"]), row)
                    for row in by_session[session_id]
                    if int(row["id"]) not in seen
                ),
                key=lambda item: item[:2],
            )
            for apart, action_id, row in near[:BESIDE_ACTIONS]:
                if apart > BESIDE_WINDOW or len(found) == most:
                    break
                seen.add(action_id)
                found.append(row)
        return found

    # --- the curated tier (docs/PLAN.md 4.1 layer 2) -------------------------

    def _curated_tier(self, query: str) -> list[RecalledItem]:
        """The always-injected facts: triggered first, then most important, cut at
        the budget.

        Injected, not searched: no similarity, no recency decay, and above all **no
        embedder call**. Non-negotiable 2 gives this lane zero model calls, and
        unlike the vector lane - which spends one round trip on a query that may be
        worth it - this tier runs on every single turn including voice, so a round
        trip here would be an unconditional tax on the latency path. sqlite instead,
        and it is cheap: measured on an M4 Max, 0.07 ms at 50 active entries and
        0.75 ms at 500, against the 117 ms embedder call that dominates the turn
        (docs/PLAN.md 4.3.1).

        `Store.active_entries` orders by importance DESC precisely so truncation
        drops the least important fact rather than the oldest one.

        A `no_mention` fact (docs/adr/0028) is not injected unconditionally: only a
        query that names it, by a trigger phrase or a word of its body, brings it
        in, and then as a triggered one.
        """
        rows = self._store.active_entries(TRIGGER_SCAN)
        if not rows:
            return []
        lowered = query.casefold()
        triggered: list[RecalledItem] = []
        rest: list[RecalledItem] = []
        for row in rows:
            hit = _trigger_hit(row, lowered)
            if row["no_mention"]:
                hit = hit or _body_hit(row, lowered)
                if not hit:
                    continue
            (triggered if hit else rest).append(curated_item(row, triggered=hit))
        # Triggered first, so the budget cannot truncate away a fact the query
        # literally named. Both partitions keep the importance order they arrived
        # in, because appending in row order is stable.
        return (triggered + rest)[:MAX_INJECTED]

    def _keyword_lane(self, query: str, pool: int) -> dict[int, float]:
        """message id -> similarity in (0, 1], best hit 1.0.

        bm25 is negative and unbounded, so it cannot be summed with a cosine as
        it stands. Normalising against the best hit *within this query* makes the
        two lanes commensurable, which is all the merge needs; the price is that
        a query whose only keyword hit is weak still scores that hit 1.0. Given
        the tokens come from the query itself, a hit means the message literally
        contains one of the user's words, which in Korean is a strong signal
        precisely because whole-token matching is so strict.
        """
        match = fts_query(query)
        if not match:
            return {}
        hits = self._store.search_fts(match, pool)
        if not hits:
            return {}
        best = min(rank for _, rank in hits)  # most negative bm25 = best match
        if best >= 0:
            return {int(row["id"]): 1.0 for row, _ in hits}
        return {int(row["id"]): min(1.0, rank / best) for row, rank in hits}

    async def _vector_lane(self, query: str, pool: int) -> dict[int, float]:
        """message id -> cosine in [0, 1]. Empty when the lane is unavailable."""
        if self._embedder is None:
            self._vector_lane_error = "no embedder configured"
            return {}
        try:
            # Bounded on purpose. The only limit otherwise is httpx's 30 s, and a
            # cold Ollama reloading an unloaded model is slow rather than broken -
            # so a lane declared to have a sub-second budget would sit there for
            # half a minute, in voice mode as pure silence. One keyword-only turn
            # is the better trade; the next turn finds the model warm.
            async with asyncio.timeout(VECTOR_LANE_BUDGET_SECONDS):
                vectors = await self._embedder.embed([query])
        except (Exception, TimeoutError) as exc:  # noqa: BLE001 - module docstring
            self._vector_lane_error = f"embedder failed: {type(exc).__name__}"
            logger.warning("recall: vector lane unavailable, keyword only (%s)", exc)
            return {}
        if not vectors:
            self._vector_lane_error = "embedder returned nothing"
            return {}

        ids, matrix = self._embeddings()
        if matrix.shape[0] == 0:
            # Not recorded as an error: "the index is empty" is a fact anyone can
            # count at any time, and remembering it made the status stale the
            # moment the first vector landed - reporting a problem that had
            # already fixed itself. Real failures (no embedder, wrong dimension)
            # stay remembered, because those are not visible from a count.
            return {}
        probe = np.asarray(vectors[0], dtype=np.float32)
        if probe.shape[0] != matrix.shape[1]:
            # A model change that kept the same name, or a half-finished
            # backfill. Silence beats scoring against the wrong vector space.
            self._vector_lane_error = (
                f"dimension mismatch: query {probe.shape[0]}, index {matrix.shape[1]}"
            )
            logger.warning(
                "recall: query is %d-dim but the index is %d-dim; run backfill",
                probe.shape[0],
                matrix.shape[1],
            )
            return {}

        # errstate because Apple's Accelerate BLAS leaves the FP exception flags
        # set after a perfectly ordinary float32 matmul, so numpy reports
        # "divide by zero encountered in matmul" on every single recall. Verified
        # spurious: the result agrees with a float64 einsum to 8e-8. Suppressed
        # here rather than globally so a real NaN elsewhere still surfaces.
        with np.errstate(all="ignore"):
            similarities = matrix @ probe
        k = min(pool, similarities.shape[0])
        # argpartition is O(N) against argsort's O(N log N); at 50k messages the
        # whole lane measures ~1 ms, which is what keeps voice inside budget.
        top = np.argpartition(-similarities, k - 1)[:k]
        found = {}
        for index in top:
            similarity = float(similarities[index])
            if similarity > 0:  # a negative cosine is evidence against, not for
                found[ids[index]] = min(1.0, similarity)
        # Cleared only here, on a lane that actually answered, so a stale error
        # cannot make /health look worse than it is - or better.
        self._vector_lane_error = None
        return found

    def _embeddings(self) -> tuple[list[int], np.ndarray]:
        """The whole vector index, cached across searches and updated in place.

        Loaded once, then maintained by our own writes only. Nothing else writes
        this table while the daemon runs - docs/CONTRACTS.md non-negotiable 9 makes
        it a single process - so a validity token queried per search would cost
        latency on every turn to catch a case that cannot happen without a restart,
        and by the same argument an incrementally updated cache cannot silently miss
        a row: every row that lands goes through `index` or `backfill`.

        What this replaces is the cache being *invalidated* by those writes, which
        moved a full reload onto the next turn - synchronous, on the event loop, on
        the voice latency path, and growing with history. Measured on an M4 Max at
        dim 1024: 23 ms at 10k vectors, 121 ms at 50k, every turn. Now the reload
        happens once per process (or once per embedding-model change) and a turn
        costs two in-place row writes - 0.005 ms at both sizes, measured through
        this code. docs/PLAN.md's audit item quotes 183 ms at 10k; this build does
        not reproduce that number, but the defect is the same one and it scales
        linearly either way.
        """
        buffer = self._buffer
        if buffer is None:
            ids, matrix = self._store.load_embeddings(self._model())
            buffer = self._adopt(ids, matrix)
            logger.debug("recall: loaded %d vectors for %s", len(self._ids), self._model())
        return self._ids, buffer[: self._rows]

    def _adopt(self, ids: list[int], matrix: np.ndarray) -> np.ndarray:
        """Take a freshly loaded index and leave room to grow into."""
        self._ids = list(ids)
        self._row_of = {message_id: row for row, message_id in enumerate(ids)}
        self._rows = len(ids)
        # Width 0 for a model with no vectors yet; the first `_remember` then finds
        # that mismatch, reloads, and picks the real width up from sqlite.
        buffer = np.zeros(
            (self._rows + max(self._rows // 4, SPARE_ROWS), matrix.shape[1]), np.float32
        )
        buffer[: self._rows] = matrix
        self._buffer = buffer
        return buffer

    def _remember(self, message_id: int, vector: Sequence[float]) -> None:
        """Fold one just-stored vector into the cached matrix. Never raises.

        Called after the row is safely in sqlite, so the worst case here is a cache
        that has to reload - never a lost vector.
        """
        buffer = self._buffer
        if buffer is None:
            return  # cold: the next search loads the index with this row in it
        row = np.asarray(vector, dtype=np.float32)
        if row.ndim != 1 or row.shape[0] != buffer.shape[1]:
            # An embedding model swapped under the same name, or the first vector
            # after loading an empty index (width 0). Reload rather than reshape:
            # `Store.load_embeddings` is the single place that decides which width
            # wins and drops the rows of the losing one, and appending a foreign
            # width here would instead score two vector spaces against each other -
            # the one failure `_vector_lane`'s dimension check cannot see, because
            # the query would match the matrix.
            self._buffer = None
            return
        # Unit rows are the invariant that makes a dot product a cosine
        # (`Store.load_embeddings` re-normalises on the way out and so does this,
        # rather than trusting the embedder to have done it). A zero vector has no
        # direction, and `load_embeddings` leaves it alone; leaving it zero here
        # keeps the cache identical to what a reload would produce, and it scores 0
        # either way.
        norm = float(np.linalg.norm(row))
        if norm > 0:
            row = row / norm
        existing = self._row_of.get(message_id)
        if existing is not None:
            # `upsert_embedding` is a REPLACE, so an id already held is an
            # overwrite. Appending would leave the superseded vector in the matrix,
            # still being scored, under an id that now means something else.
            buffer[existing] = row
            return
        if self._rows == buffer.shape[0]:
            buffer = self._grow(buffer)
        buffer[self._rows] = row
        # `load_embeddings` returns ids ordered by message_id and appends here do not
        # preserve that (backfill walks newest first). Nothing needs the order: the
        # only thing asked of `_ids` is which message row i belongs to.
        self._ids.append(message_id)
        self._row_of[message_id] = self._rows
        self._rows += 1

    def _grow(self, buffer: np.ndarray) -> np.ndarray:
        """Make room for more rows, by a fraction rather than a fixed amount.

        A copy per append is what the over-allocation buys off: appending with
        `np.vstack` measures 12 ms of blocked event loop per turn at 50k x 1024,
        against 0.005 ms here. The copy still happens when the buffer fills - 3.2 ms
        at 10k x 1024 - but once every `_rows // 4` appends, so ~2500 turns apart at
        that size.

        A quarter rather than the textbook doubling because this matrix is already
        the daemon's largest resident object - 205 MB at 50k x 1024 - and holding a
        spare copy of all of it is a worse trade than four row-copies per append.
        """
        bigger = np.zeros(
            (self._rows + max(self._rows // 4, SPARE_ROWS), buffer.shape[1]), np.float32
        )
        bigger[: self._rows] = buffer[: self._rows]
        self._buffer = bigger
        return bigger

    def _model(self) -> str:
        return "" if self._embedder is None else self._embedder.model

    # --- indexing -----------------------------------------------------------

    async def index(self, message_id: int, text: str) -> None:
        """Embed and store one message. Never raises: this is called just after
        the message was recorded, and the markdown - the source of truth - already
        has it. Losing a vector costs recall quality until the next backfill;
        raising here would cost the user the reply to the message itself."""
        if self._embedder is None or not text.strip():
            return
        try:
            vectors = await self._embedder.embed([text])
            self._store.upsert_embedding(message_id, self._embedder.model, vectors[0])
        except Exception as exc:  # noqa: BLE001 - a failed index must not fail a turn
            logger.warning("recall: could not index message %d (%s)", message_id, exc)
            return
        self._remember(message_id, vectors[0])

    def vector_lane_status(self) -> str:
        """`ok`, or why the vector lane is not answering."""
        return self._vector_lane_error or "ok"

    def vector_count(self) -> int:
        """How many vectors exist for the current model.

        Counted in sqlite rather than read off `_ids`, which is only as fresh as the
        cache: before the first search there is no cache at all, so a freshly
        indexed message looked like no progress whatsoever. (That is now the only
        gap - `index` keeps a warm cache current - and it is still the wrong number
        to report from, because it is exactly the startup window where a backfill's
        progress is what somebody is watching.) Distinguishes "no embedder" from
        "embedder fine, backfill unfinished".
        """
        if self._embedder is None:
            return 0
        return self._store.count_embeddings(self._embedder.model)

    async def backfill(self, limit: int = 500) -> int:
        """Embed messages this model has no vector for, returning how many landed.

        Run after a re-index from the markdown (which recreates rows with new ids),
        after switching embedding models, and at startup so a turn dropped by
        `index` heals itself. Reports what it managed rather than raising: a cold
        Ollama at startup should not stop the daemon from serving text.

        Returns fewer than `limit` only when nothing embeddable is left or the
        embedder stopped answering, which is how the startup loop reads it.

        A batch the embedder refuses (`EmbedderRefused`) is asked for again one
        row at a time, because one row can fail the request for all of them and
        the rows come newest first: stopping there would stop every later run at
        the same batch and leave everything older unembedded for good. A row
        refused alone is tried by its beginning (`SHORTEN_FLOOR`); refused still,
        it is logged, left out of this process's later runs, and the row behind
        the window is fetched in its place. Any other failure is an outage: the
        run stops with what it has landed, writes nothing off and shortens
        nothing - a row that timed out is not one to store by its first half.
        """
        if self._embedder is None:
            return 0
        done = 0
        while done < limit:
            want = limit - done
            rows = [
                row
                for row in self._store.messages_without_embedding(
                    self._embedder.model, want + len(self._unembeddable)
                )
                if int(row["id"]) not in self._unembeddable
            ][:want]
            settled = done + len(self._unembeddable)
            for start in range(0, len(rows), BACKFILL_BATCH):
                batch = rows[start : start + BACKFILL_BATCH]
                try:
                    vectors = await self._embedder.embed([row["content"] for row in batch])
                except EmbedderRefused as exc:
                    logger.warning("recall: backfill batch refused, trying rows singly (%s)", exc)
                    landed, answering = await self._backfill_singly(batch)
                    done += landed
                    if not answering:
                        return done
                    continue
                except Exception as exc:  # noqa: BLE001 - partial progress is progress
                    logger.warning("recall: backfill stopped after %d message(s) (%s)", done, exc)
                    return done
                for row, vector in zip(batch, vectors, strict=False):
                    self._land(int(row["id"]), vector)
                    done += 1
            if done + len(self._unembeddable) == settled:
                # Nothing left, or a pass that settled no row: do not spin on it.
                break
        return done

    async def _backfill_singly(self, batch: list[sqlite3.Row]) -> tuple[int, bool]:
        """Embed a refused batch row by row: how many landed, and whether the
        embedder was still answering at the end."""
        done = 0
        for row in batch:
            message_id = int(row["id"])
            try:
                vector = await self._embed_alone(row["content"])
            except Exception as exc:  # noqa: BLE001 - an outage; `backfill` says why
                logger.warning("recall: backfill stopped at message %d (%s)", message_id, exc)
                return done, False
            if vector is None:
                logger.warning("recall: message %d cannot be embedded; skipping it", message_id)
                self._unembeddable.add(message_id)
                continue
            self._land(message_id, vector)
            done += 1
        return done, True

    async def _embed_alone(self, content: str) -> list[float] | None:
        """One text's vector, by a shorter beginning while the embedder refuses
        the whole; None when it refuses the shortest. Anything but a refusal is
        the caller's to handle."""
        assert self._embedder is not None
        text = content
        while True:
            try:
                vectors = await self._embedder.embed([text])
            except EmbedderRefused:
                if len(text) <= SHORTEN_FLOOR:
                    return None
                text = text[: max(len(text) // 2, SHORTEN_FLOOR)]
                continue
            return vectors[0] if vectors else None

    def _land(self, message_id: int, vector: list[float]) -> None:
        assert self._embedder is not None
        self._store.upsert_embedding(message_id, self._embedder.model, vector)
        # Same path as a single turn's `index`, batch or not: hundreds of
        # in-place row writes are still cheaper than the one full reload
        # that invalidating the cache used to buy, and one path means the
        # startup backfill cannot leave the cache in a state a turn never
        # produces. With a cold cache each of these is a no-op and the
        # first search loads all of it at once.
        self._remember(message_id, vector)


# --- lookup -----------------------------------------------------------------


class _Shown:
    """Which rows one `lookup` may return. The rule is `lookup`'s docstring."""

    def __init__(self, store: Store, trusted_only: bool) -> None:
        self._store = store
        self._trusted_only = trusted_only
        self._outside: dict[str, bool] = {}
        self._outside_from: dict[str, tuple[str, int] | None] = {}

    def message(self, row: sqlite3.Row) -> bool:
        if row["quality"] != "ok":
            return False
        if not self._trusted_only:
            return True
        if row["origin"] == "untrusted" or row["reindexed"]:
            return False
        if row["role"] != "assistant":
            return True
        # A wake's line and a delegated task's reply carry no session id, so the
        # question below cannot be asked of them, and either may have been
        # written with outside text in front of it. `delivery._log` writes the
        # first, `delegation.text_agent_runner` the channel of the second.
        if row["session_kind"] == "proactive" or row["channel"] == "delegate":
            return False
        return not self._read_outside(row["session_id"])

    def action(self, row: sqlite3.Row) -> bool:
        if not self._trusted_only:
            return True
        if row["outside"] or row["reindexed"]:
            return False
        first = self._first_outside(row["session_id"])
        return first is None or (row["ts"], int(row["id"])) < first

    def _read_outside(self, session_id: str | None) -> bool:
        if session_id is None:
            # No session to ask about: every row older than v12. Nothing recorded
            # says such a reply read anything.
            return False
        if session_id not in self._outside:
            self._outside[session_id] = self._store.session_has_outside(session_id)
        return self._outside[session_id]

    def _first_outside(self, session_id: str | None) -> tuple[str, int] | None:
        """When outside text first came into a session, as an action's sort key
        (`ts`, id), or None if it never did. What `Store.session_has_outside`
        counts, dated: the first action whose tool brings outside content in, or
        the first forwarded message. A forward is keyed below every action of its
        own second, since the two tables' ids say nothing about which was first."""
        if session_id is None or not self._read_outside(session_id):
            return None
        if session_id not in self._outside_from:
            keys = [
                (row["ts"], int(row["id"]))
                for row in self._store.actions_for_session(session_id)
                if row["outside"]
            ]
            keys += [
                (row["ts"], 0)
                for row in self._store.session_rows(session_id)
                if row["origin"] == "untrusted"
            ]
            self._outside_from[session_id] = min(keys, default=None)
        return self._outside_from[session_id]


def _message_hit(row: sqlite3.Row) -> Hit:
    if row["role"] == "assistant":
        who = "assistant"
    else:
        who = "owner" if row["origin"] == "owner" else str(row["origin"])
    return Hit("message", from_iso(row["ts"]), row["content"], who, row["session_id"], row["id"])


def _action_hit(row: sqlite3.Row) -> Hit:
    return Hit(
        "action", from_iso(row["ts"]), row["arguments"], row["tool"], row["session_id"], row["id"]
    )


WITHDRAWN = ("unverified", "no owner words", "rebuilt while waiting")
"""How the reason starts when a pass takes back a memory that was never shown to
be the owner's (`daemon/reflection.py`: `Reflection._verify` writes the first,
`_weigh` the other two). `tests/test_session_pass.py` runs the pass and reads
the result back through `lookup`, so the two cannot drift apart unnoticed."""


def _withdrawn(row: sqlite3.Row) -> bool:
    """Did a pass retire this memory as unverified. By the three columns that
    say so: an owner's correction, a replacement and a merged duplicate are also
    endings, and those were true."""
    return (
        row["status"] == "retired"
        and row["status_by"] in ("session", "nightly")
        and str(row["status_reason"] or "").startswith(WITHDRAWN)
    )


def _entry_hit(row: sqlite3.Row) -> Hit:
    ended = row["status"] != "active"
    return Hit(
        "history" if ended else "fact",
        from_iso(row["updated_at"]),
        row["body"],
        row["status"] if ended else "instruction" if row["kind"] == "instruction" else "",
        row["session_id"],
        row["id"],
    )


def _reading_order(hit: Hit) -> tuple[datetime, int, int]:
    """Time first; within one second, what the owner said, then what was done about
    it, then what she answered."""
    turn = 1 if hit.kind == "action" else 2 if hit.who == "assistant" else 0
    return hit.at or datetime.min.replace(tzinfo=UTC), turn, int(hit.ref)


def _in_span(ts: datetime, span: tuple[date, date]) -> bool:
    """Whether `ts` falls on one of the owner's local days `span` names."""
    return span[0] <= clock_local(ts).date() <= span[1]


def _bounds(span: tuple[date, date]) -> tuple[datetime, datetime]:
    """The first and last second of a span of local days. Seconds, because that is
    the resolution rows are stored at (`log.utc_iso`) and the store's window is
    inclusive at both ends."""
    start = datetime.combine(span[0], time.min).astimezone()
    end = datetime.combine(span[1] + timedelta(days=1), time.min).astimezone()
    return start, end - timedelta(seconds=1)


def _note_sections(data_dir: Path, name: str) -> str:
    """The newest dated sections of one entity note, on one line, or "".

    Dated sections only: the header, the kind line and a `## merged from` heading
    are not something that was noted on a day. Sorted by their dates rather than
    taken from the end of the file, because a merge appends the other note's older
    sections after this one's newer ones.
    """
    try:
        text = note_path(data_dir, name).read_text(encoding="utf-8", errors="replace")
    except (UnsafeName, OSError):
        return ""
    sections: list[tuple[str, list[str]]] = []
    body: list[str] | None = None
    for raw in text.split("\n"):
        line = raw.rstrip()
        if match := _NOTE_SECTION_RE.match(line):
            body = []
            sections.append((match[1], body))
        elif line.startswith("#"):
            body = None
        elif body is not None:
            body.append(line)
    newest = sorted(sections, key=lambda section: section[0])[-NOTE_SECTIONS:]
    return " / ".join(
        f"{day} {said}" for day, lines in newest if (said := " ".join(" ".join(lines).split()))
    )


def _int_list(raw: object) -> list[int]:
    """A JSON list of ids out of a column, or nothing. The CHECK proves valid JSON
    and no more, for the reason `_trigger_hit` gives."""
    try:
        values = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        return []
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, int) and not isinstance(value, bool)]


def _entity_names(row: sqlite3.Row) -> tuple[str, ...]:
    """An entity's name and the names merged into it, casefolded, long enough to
    mean something."""
    try:
        aliases = json.loads(row["aliases"])
    except (TypeError, ValueError):
        aliases = []
    names = [row["name"], *(aliases if isinstance(aliases, list) else [])]
    return tuple(
        name.casefold()
        for name in names
        if isinstance(name, str) and len(name.strip()) >= MIN_NAME_CHARS
    )


# --- scoring ----------------------------------------------------------------


def _decay(ts: datetime, now: datetime, half_life_days: float = HALF_LIFE_DAYS) -> float:
    age_days = max((now - ts).total_seconds(), 0.0) / 86400.0
    return math.exp(-math.log(2.0) * age_days / half_life_days)


def _importance(row: sqlite3.Row) -> float:
    """Flat 1.0, and staying that way - see the module docstring. `messages` has no
    importance column; the 1-10 rating lives on `memory_entries`, which this
    function is never asked about because the curated tier is injected rather than
    scored (`MemoryRecall._curated_tier`)."""
    return 1.0


def _trigger_hit(row: sqlite3.Row, query_casefolded: str) -> bool:
    """Does the query contain one of this entry's trigger phrases?

    docs/PLAN.md 4.3 lists phrase matching as part of Lane 1. Substring rather than
    token matching, deliberately: the reason the vector lane exists at all is that
    `unicode61` matches a Korean token only whole, so a phrase trigger that
    respected token boundaries would miss the phrase "어제" in "어제는" - the exact
    failure documented at the top of this file. A phrase is also a phrase, not a
    bag of words, so "생일 선물" must not fire on "선물" alone.

    A malformed `trigger_phrases` is ignored, never fatal. schema.sql's CHECK proves
    only that the value is valid JSON, so `{}`, `[1, 2]` or `null` can be in there -
    a hand edit, a future writer - and this runs on every turn, so raising would
    break every turn rather than one. The two `isinstance` guards are what actually
    hold; the `except` is for a JSON value SQLite accepted and Python will not.
    """
    try:
        phrases = json.loads(row["trigger_phrases"])
    except (TypeError, ValueError):
        logger.warning("recall: entry %s has unreadable trigger phrases", row["id"])
        return False
    if not isinstance(phrases, list):
        return False
    return any(
        isinstance(phrase, str) and phrase.strip() and phrase.casefold() in query_casefolded
        for phrase in phrases
    )


def _body_hit(row: sqlite3.Row, query_casefolded: str) -> bool:
    """Does the query name something this entry's body names?

    For a `no_mention` fact, so a miss is the cheaper mistake: a hit brings up
    what the owner asked not to have brought up, and a miss leaves it to a trigger
    phrase or to `recall`. So equality, never a prefix, and no everyday word.

    A Korean word is compared as its stem (`_stem`), two characters or more, and
    a body word that ends like a predicate or an adverb names nothing. An English
    word is four letters or more and not a common one.
    """
    said = {_stem(token) for token in _TOKEN_RE.findall(query_casefolded)}
    for word in _TOKEN_RE.findall(row["body"].casefold()):
        stem = _stem(word)
        if stem.isascii():
            if len(stem) >= 4 and stem.isalpha() and stem not in _EVERYDAY and stem in said:
                return True
        elif (
            len(stem) >= 2
            # A date or a count ("2026년", "3시") names no fact.
            and not stem[0].isdigit()
            and not stem.endswith(_PREDICATE_ENDINGS)
            and word not in _EVERYDAY
            and stem not in _EVERYDAY
            and stem in said
        ):
            return True
    return False


def _stem(word: str) -> str:
    """`word` without the particles on its end ("병원에서는" -> "병원"), as long as
    two characters are left. Both sides of a comparison go through this, so a noun
    that only looks like it ends in one ("고양이") is cut the same way twice."""
    while True:
        for particle in _PARTICLES:
            if word.endswith(particle) and len(word) - len(particle) >= 2:
                word = word[: -len(particle)]
                break
        else:
            return word


def curated_item(row: sqlite3.Row, *, triggered: bool) -> RecalledItem:
    """One always-injected fact as a `RecalledItem`."""
    return RecalledItem(
        content=row["body"],
        # When the fact was last true, not when it was first written: a
        # supersession retires the old row and stamps the new one.
        ts=from_iso(row["updated_at"]),
        role=CURATED_ROLE,
        # Its importance, not a similarity, and not comparable with a search hit's
        # score - this tier is not ranked against the log, it is injected alongside
        # it. Reported rather than flattened to 1.0 so a caller looking at the block
        # can see which facts the budget would drop first.
        score=float(row["importance"]),
        reason="curated-trigger" if triggered else "curated",
        # Carried verbatim, like a message's: a fact reflection drew from relayed
        # text is 'untrusted' and must not be rendered as the owner's own words.
        origin=row["origin"],
        # `memory_entries` has its own id space, disjoint from `messages.id` -
        # stamping this row's id in here would let a caller that dedups on
        # `message_id` (type E) collide a curated fact with an unrelated message.
        message_id=None,
        entry_id=row["id"],
        kind=row["kind"],
        last_confirmed_at=(
            from_iso(row["last_confirmed_at"]) if row["last_confirmed_at"] else None
        ),
        no_mention=bool(row["no_mention"]),
    )


def _reason(by_keyword: bool, by_vector: bool) -> str:
    if by_keyword and by_vector:
        return "both"
    return "keyword" if by_keyword else "vector"

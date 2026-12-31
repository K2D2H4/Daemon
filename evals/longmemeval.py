"""LongMemEval_S against the daemon's real memory path - a before/after number.

Run it by hand, never in CI (it needs Ollama, and answer mode a provider key):

    python3 -m evals.longmemeval --data <dir>/longmemeval_s_cleaned.json \\
        --work-dir <scratch> --embed-cache <scratch>/embed-cache.sqlite3 \\
        --out evals/results/longmemeval-<label>-<date>.json
    ...  --retrieval-sample 100              # stratified sample instead of all 500
    ...  --answer 50 --pilot 10 --max-usd 30 # answer mode, cost-gated
    ...  --answer 50 --retrieval-sample -1   # answer mode only

docs/design/2026-12-31-living-memory-design.md §H. LongMemEval (Wu et al., ICLR
2025) gives each question a "haystack" of ~48 timestamped user/assistant sessions
(~115k tokens) and asks one question after the last of them. The dataset is the
2025-09 *cleaned* release, from the source the official repo points at:

    https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
    (longmemeval_s_cleaned.json)

Download it yourself into a directory of its own. It is untrusted data: this file
reads it with `json` and nothing else, and never executes anything from it.

## What happens to one question

A fresh data dir per question. Every haystack turn goes through the daemon's own
write path - `FileMemoryWriter.record`, markdown first and the sqlite mirror second
- as an `owner` user row or an `agent` assistant row, stamped with its session's
date from the dataset (plus one second per turn, so the order survives). Dates are
read as wall-clock time in the machine's zone, so `timesense` renders them back as
the dataset wrote them. Then `MemoryRecall.backfill`, the path a startup takes,
fills the vector index with the configured embedder. Twelve turns in the whole
file are empty; a channel never delivers an empty message, so they are skipped
and counted.

**Retrieval mode** (zero model calls; the query embedding is local). The real
Lane 1 `MemoryRecall.search(question, limit=k)`, its clock pinned to the
question's date so recency decay is what it would have been, for k = 5 and 10 -
one search per k, because the candidate pool scales with `limit`. Each recalled
message maps back to the session it came from. Reported per `question_type`:

    recall_any@k   some answer session is among the k messages' sessions
    recall_all@k   every answer session is
    turn@k         some message is itself an evidence turn (`has_answer`)

**k counts messages, not sessions** - k is what the daemon would inject, and the
paper's session-level retrieval ranks whole sessions, so these are not its
numbers. Abstention questions (`_abs`) are left out of retrieval, as the official
retrieval evaluation does: their "answer sessions" hold something else.

**Answer mode.** A stratified sample (round-robin over `question_type`, fixed
seed). The prompt is what `daemon/loop.py`'s `_assemble` would build for this
question as the next text turn: `Companion.context` (time block, persona, curated
facts, recall at the configured `DAEMON_RECALL_LIMIT`) as system turns, then the
last `CONTEXT_TURNS` rows of the conversation - the tail of the final haystack
session - with `timesense` break lines, then the question. No tools, no persona
file (a fresh install has none), no owner name. Routed as `Task.CHAT_TEXT`.
The answer is judged with the official LongMemEval judge prompts
(`src/evaluation/evaluate_qa.py`, copied verbatim below) **by the same
`Task.CHAT_TEXT` model, not by GPT-4o** - so the judge is a second unknown, and the
number is only comparable to another run of this harness. The judge is asked at
temperature 0 with no output cap (the official 10 tokens would starve a thinking
model) and scored exactly as the official script does: `'yes' in reply.lower()`.

**The cost gate.** `--pilot` questions run first; their measured tokens, at
`--price-in` / `--price-out`, are projected to `--answer`. Over `--max-usd`, the
run stops and says so instead of spending it. The gate counts the thinking tokens
the Gemini provider leaves out of `output_tokens` (`meter_thoughts`); the baseline
was priced before that was known, so `cost_usd_reported_tokens_only` is the figure
that compares with it. The repo keeps no price table, so the
defaults are an assumption you should check against the model you route to.

## After the redesign: `--with-session-pass`

Answer mode only (retrieval mode stays at zero model calls). Every haystack
session is one conversation of its own - each row carries a `session_id`, with or
without the flag, as every row the product writes now does. With the flag, once
the haystack is written and indexed, the product's session pass
(`Reflection.run_session`, assembled as `daemon/app.py:build_reflection` does, on
the question's own data dir) goes over each session, oldest first, the clock set
to that session's last row plus the quiet gap (`DAEMON_SESSION_QUIET_MINUTES`) -
when its booking would have fired. So the facts, standing instructions and entity
notes are the ones the product would have by the time the question is asked, and
the answer prompt carries them the way a turn does: `Companion.context` with the
`StandingReader` `daemon/app.py` wires (instructions) and the curated tier
`MemoryRecall.search` appends (facts, at most `MAX_INJECTED`). The answer is
assembled with the clock at the question's date.

Not the product, and said so: two haystack sessions that start within the quiet
gap of each other would be one conversation to the real tracker (here they stay
two, and one that starts in the same second as another gets the next free
second in its id); the nightly pass and its tidy never run; a pass that comes
back `unavailable` or `unparseable` is tried once more, where the product would
leave it to the night. Pass tokens are metered apart from the answer's and the
judge's, and the cost gate counts all three.

`--concurrency N` runs N questions at once (answer mode). Each has its own data
dir, store and clock; the embedder and the provider are shared.

## Honest reporting

Record the commit, the dataset hash, the embedder, the chat and judge model, the
seed and the sample sizes with every number - `--out` writes all of them. English
data against recall tuned for Korean: use the numbers for this build against the
next one, not against the paper's.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from daemon import clock, timesense
from daemon.companion import Companion, replayed
from daemon.llm.base import Embedder, Message
from daemon.memory.base import LoggedMessage, RecalledItem
from daemon.memory.recall import HALF_LIFE_DAYS, MemoryRecall
from daemon.memory.sessions import SESSION_QUIET, session_id
from daemon.memory.standing import StandingReader
from daemon.memory.store import Store
from daemon.memory.writer import FileMemoryWriter
from daemon.reflection import Reflection
from daemon.tasks import Task

DATASET_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
    "longmemeval_s_cleaned.json"
)
DB_FILENAME = "daemon.sqlite3"
"""`daemon.app.DB_FILENAME`, repeated so importing this does not import the app."""
KS = (5, 10)
CONTEXT_TURNS = 20
"""`ConversationLoop`'s `context_turns` default, which `daemon/app.py` does not override."""
CHANNEL = "longmemeval"
TURN_STEP = timedelta(seconds=1)
DEFAULT_SEED = 20261231
DEFAULT_PRICE_IN = 0.50
DEFAULT_PRICE_OUT = 3.00
"""USD per million tokens. An assumption (Gemini 3 Flash's list price), not a
measurement: the repo holds no price table. Pass the routed model's real price."""
RESULTS = Path(__file__).resolve().parent / "results"
_DATE_FORMAT = "%Y/%m/%d %H:%M"


# --- the dataset --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Question:
    qid: str
    qtype: str
    question: str
    answer: str
    asked_at: datetime
    session_ids: tuple[str, ...]
    session_dates: tuple[datetime, ...]
    sessions: tuple[tuple[dict[str, Any], ...], ...]
    answer_session_ids: frozenset[str]

    @property
    def abstention(self) -> bool:
        return self.qid.endswith("_abs")


def parse_date(text: str) -> datetime:
    """`2023/05/30 (Tue) 23:40` as an aware UTC instant.

    Read as wall-clock time in this machine's zone, because that is the zone
    `timesense` renders in: a UTC reading would show a Seoul machine every session
    nine hours late, and move some of them to the next day - which is exactly what
    temporal-reasoning questions ask about.
    """
    day, _, rest = text.strip().partition(" ")
    minute = rest.rsplit(" ", 1)[-1]
    naive = datetime.strptime(f"{day} {minute}", _DATE_FORMAT)
    return naive.astimezone().astimezone(UTC)


def load_questions(path: Path) -> list[Question]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        Question(
            qid=str(item["question_id"]),
            qtype=str(item["question_type"]),
            question=str(item["question"]),
            answer=str(item["answer"]),
            asked_at=parse_date(str(item["question_date"])),
            session_ids=tuple(str(sid) for sid in item["haystack_session_ids"]),
            session_dates=tuple(parse_date(str(d)) for d in item["haystack_dates"]),
            sessions=tuple(tuple(session) for session in item["haystack_sessions"]),
            answer_session_ids=frozenset(str(sid) for sid in item["answer_session_ids"]),
        )
        for item in raw
    ]


def stratified_sample(questions: Sequence[Question], n: int, seed: int) -> list[Question]:
    """`n` questions, round-robin over `question_type`, each type shuffled by `seed`.

    Round-robin rather than proportional so a small sample still has every type in
    it, and so any prefix of the result is itself stratified - the cost pilot is
    the first `--pilot` of the same list the full run continues.
    """
    by_type: dict[str, list[Question]] = defaultdict(list)
    for question in questions:
        by_type[question.qtype].append(question)
    rng = random.Random(seed)
    queues = []
    for qtype in sorted(by_type):
        bucket = sorted(by_type[qtype], key=lambda q: q.qid)
        rng.shuffle(bucket)
        queues.append(bucket)
    picked: list[Question] = []
    while len(picked) < n and any(queues):
        for queue in queues:
            if queue and len(picked) < n:
                picked.append(queue.pop(0))
    return picked


# --- scoring helpers ------------------------------------------------------------


def session_hits(recalled_sessions: Sequence[str], answers: frozenset[str]) -> tuple[bool, bool]:
    """(any answer session recalled, every answer session recalled)."""
    found = answers & set(recalled_sessions)
    return bool(found), bool(answers) and found == answers


def judge_prompt(qtype: str, question: str, answer: str, response: str, abstention: bool) -> str:
    """The official judge prompt, verbatim from LongMemEval's evaluate_qa.py."""
    if abstention:
        template = (
            "I will give you an unanswerable question, an explanation, and a response from a "
            "model. Please answer yes if the model correctly identifies the question as "
            "unanswerable. The model could say that the information is incomplete, or some "
            "other information is given but the asked information is not.\n\nQuestion: {}\n\n"
            "Explanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the "
            "question as unanswerable? Answer yes or no only."
        )
        return template.format(question, answer, response)
    base = (
        "I will give you a question, a correct answer, and a response from a model. Please "
        "answer yes if the response contains the correct answer. Otherwise, answer no. If the "
        "response is equivalent to the correct answer or contains all the intermediate steps to "
        "get the correct answer, you should also answer yes. If the response only contains a "
        "subset of the information required by the answer, answer no. "
    )
    tail = (
        "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
        "Is the model response correct? Answer yes or no only."
    )
    if qtype in ("single-session-user", "single-session-assistant", "multi-session"):
        template = base + tail
    elif qtype == "temporal-reasoning":
        template = (
            base + "In addition, do not penalize off-by-one errors for the number of days. If the "
            "question asks for the number of days/weeks/months, etc., and the model makes "
            "off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's "
            "response is still correct. " + tail
        )
    elif qtype == "knowledge-update":
        template = (
            "I will give you a question, a correct answer, and a response from a model. Please "
            "answer yes if the response contains the correct answer. Otherwise, answer no. If the "
            "response contains some previous information along with an updated answer, the "
            "response should be considered as correct as long as the updated answer is the "
            "required answer." + tail
        )
    elif qtype == "single-session-preference":
        template = (
            "I will give you a question, a rubric for desired personalized response, and a "
            "response from a model. Please answer yes if the response satisfies the desired "
            "response. Otherwise, answer no. The model does not need to reflect all the points "
            "in the rubric. The response is correct as long as it recalls and utilizes the "
            "user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\n"
            "Model Response: {}\n\nIs the model response correct? Answer yes or no only."
        )
    else:
        raise ValueError(f"unknown question type {qtype!r}")
    return template.format(question, answer, response)


def judge_label(reply: str) -> bool:
    """The official script's rule, kept as crude as it is: `'yes' in reply.lower()`."""
    return "yes" in reply.lower()


def cost_usd(input_tokens: int, output_tokens: int, price_in: float, price_out: float) -> float:
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def project(spent: float, done: int, total: int) -> float:
    """Spend over `done` questions, scaled to `total`."""
    return spent / done * total if done else 0.0


# --- the embedder cache -----------------------------------------------------------


class CachedEmbedder:
    """The configured embedder behind a content-keyed disk cache.

    Not a different embedder: a miss goes to the wrapped one, and a hit returns
    the exact vector it returned before. It exists because 189k distinct turns at
    ~31/s is ~1.7 hours, the haystacks share a fifth of their turns, and the same
    command has to be re-run after the redesign.
    """

    def __init__(self, inner: Embedder, path: Path) -> None:
        self._inner = inner
        self.name = inner.name
        self.model = inner.model
        self.dimensions = inner.dimensions
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS vectors (model TEXT, key TEXT, vector BLOB, "
            "PRIMARY KEY (model, key))"
        )
        self.hits = 0
        self.misses = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        found: dict[str, list[float]] = {}
        for key in set(keys):
            row = self._db.execute(
                "SELECT vector FROM vectors WHERE model = ? AND key = ?", (self.model, key)
            ).fetchone()
            if row is not None:
                found[key] = np.frombuffer(row[0], dtype=np.float32).tolist()
        missing = [(key, text) for key, text in zip(keys, texts, strict=True) if key not in found]
        unique = list(dict(missing).items())
        if unique:
            vectors = await self._inner.embed([text for _, text in unique])
            with self._db:
                for (key, _), vector in zip(unique, vectors, strict=True):
                    found[key] = list(vector)
                    self._db.execute(
                        "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
                        (self.model, key, np.asarray(vector, dtype=np.float32).tobytes()),
                    )
        self.misses += len(unique)
        self.hits += len(texts) - len(unique)
        return [found[key] for key in keys]

    def close(self) -> None:
        self._db.close()


# --- one haystack ---------------------------------------------------------------


@dataclass
class Haystack:
    data_dir: Path
    store: Store
    writer: FileMemoryWriter
    recall: MemoryRecall
    session_of: dict[int, str]
    evidence: set[int]
    messages: int
    vectors: int
    skipped_empty: int
    conversations: list[tuple[str, datetime]] = field(default_factory=list)
    """(the daemon's session id, its last row's time) per haystack session that
    has a row, oldest first - the order their passes would have run in."""
    session_pass: dict[str, Any] | None = None
    """What `settle_sessions` did, or None when it was not asked to."""


# --- the clock ---------------------------------------------------------------------

_CLOCK_OFFSET: ContextVar[timedelta] = ContextVar("lme_clock_offset", default=timedelta(0))
"""How far `daemon.clock` is moved, per asyncio task: questions run side by side
and each lives on its own dates."""


class _Shifted(datetime):
    @classmethod
    def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
        return datetime.now(tz) + _CLOCK_OFFSET.get()


@contextmanager
def movable_clock() -> Iterator[None]:
    """`daemon.clock` made movable by `set_clock`, as `evals/memory_scenarios.py`'s
    `Clock` does it: only that module, the one place the daemon reads the wall
    clock (docs/CONTRACTS.md 8). Unmoved, it reads the real time."""
    with mock.patch.object(clock, "datetime", _Shifted):
        yield


def set_clock(moment: datetime) -> None:
    """Make it `moment` for this task; it runs on from there in real time. Does
    nothing outside `movable_clock`."""
    _CLOCK_OFFSET.set(moment - datetime.now(UTC))


def _conversation_id(start: datetime, taken: set[str]) -> str:
    """A text session id for a haystack session that starts at `start`: the next
    free second when another session of this question starts in the same one."""
    moment = start
    while session_id("text", moment) in taken:
        moment += timedelta(seconds=1)
    taken.add(session_id("text", moment))
    return session_id("text", moment)


async def ingest(
    question: Question,
    data_dir: Path,
    embedder: Embedder | None,
    *,
    half_life_days: float = HALF_LIFE_DAYS,
) -> Haystack:
    """The question's haystack, written down and indexed the way the daemon would."""
    store = Store.open(data_dir / DB_FILENAME)
    writer = FileMemoryWriter(data_dir, store)
    session_of: dict[int, str] = {}
    evidence: set[int] = set()
    skipped = 0
    taken: set[str] = set()
    conversations: list[tuple[datetime, int, str, datetime]] = []
    for number, (sid, start, turns) in enumerate(
        zip(question.session_ids, question.session_dates, question.sessions, strict=True)
    ):
        conversation = _conversation_id(start, taken)
        last = None
        for index, turn in enumerate(turns):
            content = str(turn.get("content", ""))
            if not content.strip():
                skipped += 1
                continue
            user = turn.get("role") == "user"
            last = start + index * TURN_STEP
            await writer.record(
                LoggedMessage(
                    ts=last,
                    role="user" if user else "assistant",
                    content=content,
                    origin="owner" if user else "agent",
                    session_kind="interactive",
                    modality="text",
                    channel=CHANNEL,
                    session_id=conversation,
                )
            )
            session_of[writer.last_inserted_id] = sid
            if turn.get("has_answer"):
                evidence.add(writer.last_inserted_id)
        if last is not None:
            conversations.append((start, number, conversation, last))
    recall = MemoryRecall(store, embedder, now=question.asked_at, half_life_days=half_life_days)
    vectors = 0
    if embedder is not None:
        # Backfill stops at the first failed batch and reports what landed, so it is
        # retried while it makes progress - an incomplete index must be counted, not
        # silently scored as a worse recall.
        while vectors < len(session_of):
            landed = await recall.backfill(limit=len(session_of))
            if landed == 0:
                break
            vectors = recall.vector_count()
    return Haystack(
        data_dir=data_dir,
        store=store,
        writer=writer,
        recall=recall,
        session_of=session_of,
        evidence=evidence,
        messages=len(session_of),
        vectors=vectors,
        skipped_empty=skipped,
        conversations=[(conversation, last) for _, _, conversation, last in sorted(conversations)],
    )


# --- the session pass ----------------------------------------------------------------

RETRIED = frozenset({"unavailable", "unparseable"})
"""The outcomes that leave a session unmarked, for the night to read again. There
is no night here, so each is tried once more."""


class Metered:
    """The gateway, with every completion's tokens added to a `Spend`."""

    def __init__(self, inner: Any, spend: Spend) -> None:
        self._inner = inner
        self._spend = spend

    async def complete(self, task: Task, messages: list[Message], **options: Any) -> Any:
        completion = await self._inner.complete(task, messages, **options)
        self._spend.add(completion)
        return completion


async def settle_sessions(
    hay: Haystack, gateway: Any, *, quiet: timedelta = SESSION_QUIET
) -> dict[str, Any]:
    """The product's session pass over every conversation of the haystack, oldest
    first, each at the moment its booking would have fired.

    `daemon/app.py:build_reflection`'s assembly, on this question's data dir and
    the store the haystack was written through (one process, one writer, so no
    write lock and no second connection). Run inside `movable_clock`.
    """
    reflection = Reflection(hay.data_dir, hay.store, gateway, quiet=quiet)
    statuses: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    moved = False
    for conversation, last in hay.conversations:
        due = last + quiet + timedelta(seconds=1)
        # Never backwards: two sessions a second apart must not have the later
        # one's pass stamped before the earlier one's writes.
        set_clock(max(due, clock.now() + timedelta(seconds=1)) if moved else due)
        moved = True
        for attempt in (1, 2):
            try:
                result = await reflection.run_session(conversation)
            except Exception as exc:  # noqa: BLE001 - one session must not cost the question
                statuses[f"failed: {type(exc).__name__}"] += 1
                break
            if result.status in RETRIED and attempt == 1:
                totals["retried"] += 1
                continue
            statuses[result.status] += 1
            totals["facts"] += result.facts
            totals["instructions"] += result.instructions
            totals["entities"] += result.entities
            totals["observations"] += result.observations
            totals["problems"] += len(result.problems)
            break
    hay.session_pass = {
        "sessions": len(hay.conversations),
        "statuses": dict(sorted(statuses.items())),
        **{key: totals[key] for key in (
            "facts", "instructions", "entities", "observations", "problems", "retried"
        )},
        "active_facts": len(hay.store.active_entries(100_000)),
        "active_instructions": len(hay.store.active_instructions(100_000)),
    }
    return hay.session_pass


# --- retrieval mode --------------------------------------------------------------


async def retrieve(question: Question, hay: Haystack) -> dict[str, Any]:
    row: dict[str, Any] = {
        "qid": question.qid,
        "type": question.qtype,
        "answer_sessions": len(question.answer_session_ids),
        "messages": hay.messages,
        "vectors": hay.vectors,
    }
    lanes = []
    for k in KS:
        items = await hay.recall.search(question.question, limit=k)
        lanes.append(hay.recall.vector_lane_status())
        ids = [item.message_id for item in items if item.message_id is not None]
        sessions = [hay.session_of[i] for i in ids if i in hay.session_of]
        any_hit, all_hit = session_hits(sessions, question.answer_session_ids)
        row[f"any@{k}"] = any_hit
        row[f"all@{k}"] = all_hit
        row[f"turn@{k}"] = any(i in hay.evidence for i in ids)
    row["vector_lane"] = next((lane for lane in lanes if lane != "ok"), "ok")
    return row


def summarise_retrieval(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["type"]].append(row)
    groups["ALL"] = list(rows)
    summary = {}
    for name, members in sorted(groups.items()):
        entry: dict[str, Any] = {"n": len(members)}
        for k in KS:
            for metric in ("any", "all", "turn"):
                hits = sum(1 for row in members if row[f"{metric}@{k}"])
                entry[f"{metric}@{k}"] = round(hits / len(members), 4) if members else None
        summary[name] = entry
    return summary


# --- answer mode -----------------------------------------------------------------


class _Watched:
    """`Recall` that remembers what its last search returned, so the record can say
    whether the evidence was in front of the model at all."""

    def __init__(self, inner: MemoryRecall) -> None:
        self._inner = inner
        self.last: list[RecalledItem] = []

    async def search(self, query: str, *, limit: int = 8) -> list[RecalledItem]:
        self.last = await self._inner.search(query, limit=limit)
        return self.last

    async def index(self, message_id: int, text: str) -> None:
        await self._inner.index(message_id, text)

    async def backfill(self, limit: int = 500) -> int:
        return await self._inner.backfill(limit)


@dataclass
class Spend:
    input_tokens: int = 0
    output_tokens: int = 0
    models: set[str] = field(default_factory=set)

    def add(self, completion: Any) -> None:
        self.input_tokens += completion.input_tokens
        self.output_tokens += completion.output_tokens
        self.models.add(completion.model)


async def answer(
    question: Question, hay: Haystack, gateway: Any, *, recall_limit: int, spend: Spend
) -> dict[str, Any]:
    """One turn as `ConversationLoop._assemble` would build it, then the judge."""
    watched = _Watched(hay.recall)
    companion = Companion(
        hay.writer,
        data_dir=hay.data_dir,
        recall=watched,
        recall_limit=recall_limit,
        # As `daemon/app.py` wires it: the standing instructions are read through
        # this, the facts arrive with the search.
        standing=StandingReader(hay.store),
    )
    moment = question.asked_at
    # The reads that take no `now` - which facts are still in force today, which
    # instructions - have to happen on the question's date too.
    set_clock(moment)
    history = await companion.recent(limit=CONTEXT_TURNS)
    blocks = await companion.context(
        question.question,
        history=history,
        already={item.content for item in history},
        origin="owner",
        now=moment,
    )
    messages = [Message(role="system", content=block) for block in blocks]
    turns = [Message(role=item.role, content=replayed(item)) for item in history]
    for index, line in reversed(timesense.session_breaks(history, moment)):
        turns.insert(index, Message(role="system", content=line))
    messages.extend(turns)
    messages.append(Message(role="user", content=question.question))

    recalled = [i.message_id for i in watched.last if i.message_id is not None]
    window_sessions = {hay.session_of.get(i) for i in _store_recent_ids(hay.store, CONTEXT_TURNS)}
    seen = {hay.session_of.get(i) for i in recalled} | window_sessions
    row: dict[str, Any] = {
        "qid": question.qid,
        "type": question.qtype,
        "abstention": question.abstention,
        "evidence_in_context": bool(question.answer_session_ids & seen),
        "recalled": len(recalled),
        "facts_in_context": sum(1 for item in watched.last if item.message_id is None),
        "instructions_in_context": len(StandingReader(hay.store).instructions()),
        "vector_lane": hay.recall.vector_lane_status(),
    }
    if hay.session_pass is not None:
        row["session_pass"] = hay.session_pass
    try:
        completion = await gateway.complete(Task.CHAT_TEXT, messages)
    except Exception as exc:  # one outage must not cost the other 49
        row.update(error=f"answer: {type(exc).__name__}: {str(exc)[:200]}", correct=None)
        return row
    spend.add(completion)
    row["hypothesis"] = completion.text
    prompt = judge_prompt(
        question.qtype, question.question, question.answer, completion.text, question.abstention
    )
    try:
        verdict = await gateway.complete(
            Task.CHAT_TEXT, [Message(role="user", content=prompt)], temperature=0.0
        )
    except Exception as exc:  # noqa: BLE001
        row.update(error=f"judge: {type(exc).__name__}: {str(exc)[:200]}", correct=None)
        return row
    spend.add(verdict)
    row["judge"] = verdict.text.strip()[:200]
    row["correct"] = judge_label(verdict.text)
    return row


def summarise_answers(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in rows if row.get("correct") is not None]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        groups[row["type"]].append(row)
        if row["abstention"]:
            groups["(abstention, any type)"].append(row)
    groups["ALL"] = scored
    summary = {}
    for name, members in sorted(groups.items()):
        correct = sum(1 for row in members if row["correct"])
        in_context = sum(1 for row in members if row["evidence_in_context"])
        summary[name] = {
            "n": len(members),
            "correct": correct,
            "accuracy": round(correct / len(members), 4) if members else None,
            "evidence_in_context": in_context,
        }
    summary["errors"] = len(rows) - len(scored)
    return summary


def summarise_passes(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The session passes of every question, added up."""
    passes = [row["session_pass"] for row in rows if row.get("session_pass")]
    statuses: Counter[str] = Counter()
    for item in passes:
        statuses.update(item["statuses"])
    keys = ("sessions", "facts", "instructions", "entities", "observations", "problems",
            "retried", "active_facts", "active_instructions")
    return {
        "questions": len(passes),
        "statuses": dict(sorted(statuses.items())),
        **{key: sum(item[key] for item in passes) for key in keys},
    }


# --- running ---------------------------------------------------------------------


def _store_recent_ids(store: Store, limit: int) -> list[int]:
    return [int(row["id"]) for row in store.recent(limit)]


ATTEMPTS = 3
HEALTH_WAIT_SECONDS = 300.0
"""How long to wait for the embedder to come back. Measured on the first run: the
resident daemon restarted mid-run and took the Ollama it had spawned with it, so one
question was indexed with no vectors at all and answered keyword-only."""


@dataclass
class _Run:
    work_dir: Path
    embedder: Embedder | None
    half_life_days: float
    healthy: Callable[[], Awaitable[bool]] | None = None
    retries: int = 0
    """Questions redone because the embedder was down - recorded, never hidden."""
    settle: Callable[[Haystack], Awaitable[Any]] | None = None
    """`--with-session-pass`: run over a haystack once its index is whole, so a
    re-ingest after an embedder outage never pays for the passes twice."""

    async def wait_for_embedder(self) -> None:
        if self.healthy is None:
            return
        deadline = time.monotonic() + HEALTH_WAIT_SECONDS
        while time.monotonic() < deadline:
            if await self.healthy():
                return
            await asyncio.sleep(5)

    async def haystack(self, question: Question) -> tuple[Haystack, Path]:
        """An ingested haystack, re-ingested while its vector index came out partial."""
        for attempt in range(1, ATTEMPTS + 1):
            data_dir = Path(tempfile.mkdtemp(prefix=f"lme-{question.qid}-", dir=self.work_dir))
            hay = await ingest(
                question, data_dir, self.embedder, half_life_days=self.half_life_days
            )
            if self.embedder is None or hay.vectors >= hay.messages or attempt == ATTEMPTS:
                if self.settle is not None:
                    try:
                        await self.settle(hay)
                    except BaseException:
                        self.drop(hay, data_dir)
                        raise
                return hay, data_dir
            print(f"  {question.qid}: index {hay.vectors}/{hay.messages}, waiting for the "
                  "embedder and ingesting again", flush=True)
            self.drop(hay, data_dir)
            self.retries += 1
            await self.wait_for_embedder()
        raise AssertionError("unreachable")

    @staticmethod
    def drop(hay: Haystack, data_dir: Path) -> None:
        hay.store.close()
        shutil.rmtree(data_dir, ignore_errors=True)


async def run_retrieval(run: _Run, questions: Sequence[Question]) -> list[dict[str, Any]]:
    rows = []
    started = time.monotonic()
    for number, question in enumerate(questions, 1):
        for attempt in range(1, ATTEMPTS + 1):
            hay, data_dir = await run.haystack(question)
            try:
                row = await retrieve(question, hay)
                row["skipped_empty"] = hay.skipped_empty
            finally:
                run.drop(hay, data_dir)
            if row["vector_lane"] == "ok" or attempt == ATTEMPTS:
                break
            print(f"  {question.qid}: vector lane {row['vector_lane']}, asking again", flush=True)
            run.retries += 1
            await run.wait_for_embedder()
        rows.append(row)
        elapsed = time.monotonic() - started
        print(
            f"[retrieval {number}/{len(questions)}] {question.qid} {question.qtype} "
            f"any@5={row['any@5']} any@10={row['any@10']} vectors={row['vectors']}/"
            f"{row['messages']} lane={row['vector_lane']} "
            f"eta={elapsed / number * (len(questions) - number) / 60:.0f}m",
            flush=True,
        )
    return rows


async def run_answers(
    run: _Run,
    questions: Sequence[Question],
    gateway: Any,
    *,
    recall_limit: int,
    pilot: int,
    max_usd: float,
    price_in: float,
    price_out: float,
    pass_spend: Spend | None = None,
    hidden: Spend | None = None,
    concurrency: int = 1,
) -> tuple[list[dict[str, Any]], Spend, dict[str, Any]]:
    """The pilot, the gate, then the rest - `concurrency` questions at a time, each
    in a task of its own (and so on a clock of its own). `pass_spend` is what the
    session passes cost and `hidden` the thinking tokens no completion reported
    (`meter_thoughts`), both metered by the caller; the gate counts them."""
    spend = Spend()
    done = 0
    slots = asyncio.Semaphore(max(1, concurrency))
    started = time.monotonic()

    def tokens() -> tuple[int, int]:
        extra, unseen = pass_spend or Spend(), hidden or Spend()
        return (spend.input_tokens + extra.input_tokens,
                spend.output_tokens + extra.output_tokens + unseen.output_tokens)

    async def one(question: Question) -> dict[str, Any]:
        nonlocal done
        async with slots:
            try:
                hay, data_dir = await run.haystack(question)
                try:
                    row = await answer(
                        question, hay, gateway, recall_limit=recall_limit, spend=spend
                    )
                finally:
                    run.drop(hay, data_dir)
            except Exception as exc:  # noqa: BLE001 - one question must not cost the run
                row = {
                    "qid": question.qid,
                    "type": question.qtype,
                    "abstention": question.abstention,
                    "evidence_in_context": False,
                    "facts_in_context": 0,
                    "error": f"harness: {type(exc).__name__}: {str(exc)[:200]}",
                    "correct": None,
                }
        done += 1
        used = tokens()
        print(
            f"[answer {done}/{len(questions)}] {question.qid} {question.qtype} "
            f"correct={row.get('correct')} evidence_in_context={row['evidence_in_context']} "
            f"facts_in_context={row['facts_in_context']} tokens={used[0]}+{used[1]} "
            f"elapsed={(time.monotonic() - started) / 60:.0f}m",
            flush=True,
        )
        return row

    async def batch(chosen: Sequence[Question]) -> list[dict[str, Any]]:
        return list(await asyncio.gather(*(asyncio.create_task(one(q)) for q in chosen)))

    gate: dict[str, Any] = {"pilot": min(pilot, len(questions)), "max_usd": max_usd}
    rows = await batch(questions[: gate["pilot"]])
    if len(rows) < len(questions):
        spent = cost_usd(*tokens(), price_in, price_out)
        projected = project(spent, len(rows), len(questions))
        gate.update(pilot_usd=round(spent, 4), projected_usd=round(projected, 4))
        print(f"cost gate: {len(rows)} questions cost ${spent:.4f}; "
              f"{len(questions)} projected ${projected:.2f} (cap ${max_usd:.2f})", flush=True)
        if projected > max_usd:
            gate["stopped"] = True
            print("cost gate: projection over the cap - stopping before the full run")
        else:
            rows += await batch(questions[len(rows):])
    gate.setdefault("stopped", False)
    return rows, spend, gate


def meter_thoughts(providers: dict[str, Any], hidden: Spend) -> None:
    """Add the thinking tokens the Gemini provider does not report to `hidden`.

    Measured 2026-12-31 on gemini-3.8-flash (generativelanguage): `totalTokenCount`
    = prompt + candidates + thoughts, and `daemon/llm/providers/gemini.py` reports
    `candidatesTokenCount` alone as `output_tokens` - so a `Completion` leaves out
    what the model spent thinking, which is billed as output. Read here off the raw
    response (`_post`, a private seam - a provider without one is left alone) so
    the cost gate does not project from a number that is too small. The baseline
    was priced without them.
    """
    for provider in providers.values():
        post = getattr(provider, "_post", None)
        if post is None:
            continue

        async def metered(url: str, payload: Any, _post: Any = post) -> Any:
            data = await _post(url, payload)
            with suppress(Exception):
                hidden.output_tokens += int(data["usageMetadata"].get("thoughtsTokenCount", 0))
            return data

        provider._post = metered


def _commit() -> str:
    with suppress(Exception):
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
    return "unknown"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def _main(args: argparse.Namespace) -> dict[str, Any]:
    from daemon.app import _build_providers
    from daemon.config import Settings
    from daemon.llm.embedders.ollama import OllamaEmbedder
    from daemon.llm.gateway import LLMGateway

    args.work_dir.mkdir(parents=True, exist_ok=True)
    # The data dir is the throwaway work dir, never the configured one: nothing here
    # may read or write the owner's memory.
    settings = Settings(_env_file=args.env_file, data_dir=args.work_dir)
    questions = load_questions(args.data)
    ollama = OllamaEmbedder(settings.ollama_base_url, settings.embed_model, timeout=120.0)
    if not await ollama.health():
        raise SystemExit(f"Ollama is not reachable at {settings.ollama_base_url}")
    embedder: Embedder = ollama
    cache = None
    if args.embed_cache is not None:
        cache = CachedEmbedder(ollama, args.embed_cache)
        embedder = cache
    run = _Run(args.work_dir, embedder, settings.recall_half_life_days, healthy=ollama.health)

    record: dict[str, Any] = {
        "measured_at": clock.now_iso(),
        "commit": _commit(),
        "dataset": {"file": args.data.name, "sha256": _sha256(args.data), "source": DATASET_URL},
        "seed": args.seed,
        "embedder": settings.embed_model,
        "recall_half_life_days": settings.recall_half_life_days,
        "session_pass": bool(args.with_session_pass and args.answer),
    }
    providers: dict[str, Any] = {}
    pass_spend, hidden = Spend(), Spend()
    try:
        if args.retrieval_sample >= 0:
            answerable = [q for q in questions if not q.abstention]
            chosen = (
                stratified_sample(answerable, args.retrieval_sample, args.seed)
                if args.retrieval_sample
                else answerable
            )
            rows = await run_retrieval(run, chosen)
            record["retrieval"] = {
                "sample": "all answerable" if not args.retrieval_sample else "stratified",
                "n": len(rows),
                "ks": list(KS),
                "k_counts": "messages",
                "vector_lane_not_ok": sum(1 for row in rows if row["vector_lane"] != "ok"),
                "incomplete_index": sum(1 for row in rows if row["vectors"] < row["messages"]),
                "skipped_empty_turns": sum(row["skipped_empty"] for row in rows),
                "summary": summarise_retrieval(rows),
                "rows": rows,
            }
        if args.answer:
            providers = _build_providers(settings)
            meter_thoughts(providers, hidden)
            gateway = LLMGateway(
                providers, settings.routing_table(), fallback=settings.fallback_route()
            )
            chosen = stratified_sample(questions, args.answer, args.seed)
            quiet = timedelta(minutes=settings.session_quiet_minutes)
            if args.with_session_pass:
                metered = Metered(gateway, pass_spend)

                async def settle(hay: Haystack) -> None:
                    await settle_sessions(hay, metered, quiet=quiet)

                run.settle = settle
            with movable_clock():
                rows, spend, gate = await run_answers(
                    run,
                    chosen,
                    gateway,
                    recall_limit=settings.recall_limit,
                    pilot=args.pilot,
                    max_usd=args.max_usd,
                    price_in=args.price_in,
                    price_out=args.price_out,
                    pass_spend=pass_spend,
                    hidden=hidden,
                    concurrency=args.concurrency,
                )
            route = settings.routing_table()[Task.CHAT_TEXT]
            reported = cost_usd(
                spend.input_tokens + pass_spend.input_tokens,
                spend.output_tokens + pass_spend.output_tokens,
                args.price_in,
                args.price_out,
            )
            spent = reported + cost_usd(0, hidden.output_tokens, args.price_in, args.price_out)
            record["answer"] = {
                "sample": "stratified round-robin over question_type",
                "requested": args.answer,
                "n": len(rows),
                "route": f"{route.provider}/{route.model}",
                "models_seen": sorted(spend.models),
                "judge": "same Task.CHAT_TEXT model, official LongMemEval prompts, temperature 0",
                "recall_limit": settings.recall_limit,
                "context_turns": CONTEXT_TURNS,
                "context": (
                    "recall + what the session passes wrote (curated facts with the search, "
                    "standing instructions), no persona file, no tools"
                    if args.with_session_pass
                    else "recall only (no session pass run, so no curated facts or standing "
                    "instructions), no persona file, no tools"
                ),
                "concurrency": args.concurrency,
                "input_tokens": spend.input_tokens,
                "output_tokens": spend.output_tokens,
                "price_per_million": {"in": args.price_in, "out": args.price_out},
                "cost_usd": round(spent, 4),
                "cost_usd_reported_tokens_only": round(reported, 4),
                "thinking_tokens_unreported": hidden.output_tokens,
                "gate": gate,
                "summary": summarise_answers(rows),
                "rows": rows,
            }
            if args.with_session_pass:
                reflection_route = settings.routing_table()[Task.REFLECTION]
                record["answer"]["session_pass"] = {
                    "route": f"{reflection_route.provider}/{reflection_route.model}",
                    "models_seen": sorted(pass_spend.models),
                    "quiet_minutes": settings.session_quiet_minutes,
                    "input_tokens": pass_spend.input_tokens,
                    "output_tokens": pass_spend.output_tokens,
                    "cost_usd": round(
                        cost_usd(pass_spend.input_tokens, pass_spend.output_tokens,
                                 args.price_in, args.price_out), 4
                    ),
                    **summarise_passes(rows),
                }
    finally:
        record["retries_after_embedder_outage"] = run.retries
        if cache is not None:
            record["embed_cache"] = {"hits": cache.hits, "misses": cache.misses}
            cache.close()
        for client in (ollama, *providers.values()):
            closer = getattr(client, "aclose", None)
            if closer is not None:
                with suppress(Exception):
                    await closer()
    return record


def format_summary(record: dict[str, Any]) -> str:
    lines = [f"LongMemEval_S - commit {record['commit'][:7]}, seed {record['seed']}, "
             f"embedder {record['embedder']}"]
    retrieval = record.get("retrieval")
    if retrieval:
        lines.append(f"\nretrieval ({retrieval['sample']}, n={retrieval['n']}, k = messages):")
        lines.append(f"  {'type':<28}{'n':>4}  any@5  any@10  all@5  all@10  turn@5  turn@10")
        for name, s in retrieval["summary"].items():
            lines.append(
                f"  {name:<28}{s['n']:>4}  {s['any@5']:.3f}  {s['any@10']:.3f}   "
                f"{s['all@5']:.3f}  {s['all@10']:.3f}   {s['turn@5']:.3f}  {s['turn@10']:.3f}"
            )
        lines.append(f"  vector lane not ok: {retrieval['vector_lane_not_ok']}, "
                     f"incomplete index: {retrieval['incomplete_index']}")
    answers = record.get("answer")
    if answers:
        lines.append(f"\nanswer ({answers['route']}, n={answers['n']}, judge = same model):")
        for name, s in answers["summary"].items():
            if name == "errors":
                continue
            lines.append(f"  {name:<28}{s['correct']:>3}/{s['n']:<3} = {s['accuracy']:.3f}  "
                         f"(evidence in context {s['evidence_in_context']}/{s['n']})")
        lines.append(f"  errors: {answers['summary']['errors']}; tokens "
                     f"{answers['input_tokens']}+{answers['output_tokens']}; "
                     f"${answers['cost_usd']:.4f} at assumed prices with "
                     f"{answers['thinking_tokens_unreported']} thinking tokens no completion "
                     f"reported (${answers['cost_usd_reported_tokens_only']:.4f} without, as "
                     f"the baseline was priced); gate {answers['gate']}")
        passes = answers.get("session_pass")
        if passes:
            lines.append(
                f"  session pass ({passes['route']}): {passes['sessions']} sessions "
                f"{passes['statuses']}, {passes['active_facts']} facts and "
                f"{passes['active_instructions']} instructions in force at the end; tokens "
                f"{passes['input_tokens']}+{passes['output_tokens']} = ${passes['cost_usd']:.4f} "
                "of the reported-tokens figure"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LongMemEval_S against the daemon's memory.")
    parser.add_argument("--data", type=Path, required=True, help="longmemeval_s_cleaned.json")
    parser.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()) / "lme-work",
                        help="throwaway data dirs go here, one per question")
    parser.add_argument("--env-file", default=".env", help="the daemon's .env (keys, routing)")
    parser.add_argument("--embed-cache", type=Path, default=None,
                        help="sqlite file caching vectors by content; reuse it across runs")
    parser.add_argument("--retrieval-sample", type=int, default=0,
                        help="0: every answerable question; N: stratified N; -1: skip retrieval")
    parser.add_argument("--answer", type=int, default=0, help="answer-mode sample size (0: skip)")
    parser.add_argument("--pilot", type=int, default=10)
    parser.add_argument("--max-usd", type=float, default=30.0)
    parser.add_argument("--price-in", type=float, default=DEFAULT_PRICE_IN)
    parser.add_argument("--price-out", type=float, default=DEFAULT_PRICE_OUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=None, help="write the run record here")
    parser.add_argument("--with-session-pass", action="store_true",
                        help="answer mode: run the product's session pass over each haystack "
                        "session before the question is asked (model calls, metered)")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="answer mode: questions at once")
    args = parser.parse_args(argv)
    if args.with_session_pass and not args.answer:
        parser.error("--with-session-pass is for answer mode (--answer N): retrieval mode "
                     "makes no model call")
    record = asyncio.run(_main(args))
    print("\n" + format_summary(record))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

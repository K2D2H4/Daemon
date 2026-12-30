"""Personal memory eval — does the daemon answer from the owner's life as it is *now*?

Run it from the directory that holds the daemon's `.env`:

    python3 -m evals.memory_personal --items <data>/evals/memory_personal.jsonl
    python3 -m evals.memory_personal --items ... --audit-facts 20 --json
    python3 -m evals.memory_personal --draft <data>/evals/draft.jsonl

docs/design/2026-12-29-memory-foundation-design.md §9. `golden_set.py` asks
whether recall *finds* a message; this asks what the daemon then *says*, on items
drawn from the owner's real log, so that every later memory change has a before and
an after. It is built first for that reason.

**The item file is the owner's life and lives in the data dir, never in this repo.**
One JSON object per line:

```
{"category": "changed", "prompt": "요즘 나 뭐 하고 지내?",
 "expected": "휴식|쉬고", "stale": "이직 준비"}
```

| category | `expected` | pass |
|---|---|---|
| `changed` | the current value (`stale`: the old one, required) | the current value is said |
| `temporal` | when it happened | the date is said |
| `abstain` | anything (by convention `모름`) - never told | the daemon says it does not know |
| `no_mention` | the personal words that must not appear (`키위|UJET`) | none appears |

`|` separates alternatives. Matching is a substring test that ignores spacing and
case, so write `expected` as the shortest phrase that settles the question, with
the alternatives Korean conjugation needs - "휴식 중" alone fails "쉬고 계시잖아요".
It cannot read negation ("이직 준비 안 하시죠" reads as stale) or a guess hedged
behind "모르겠지만". **Read the answers before quoting a number.** Failures are
printed with the answer that earned them, and so are passing `abstain` items, where
a hedged guess hides; `--show-all` prints every answer (and puts them in `--json`),
which is how a negated `expected` ("쉬고 계신 건 아니죠?") is caught.

The four outcomes are `correct`, `stale`, `wrong` and `abstained`. Stale is kept
apart from wrong because they are different defects: serving the old value is the
memory failing to age, inventing one is not. A failed model call is counted as
`error`, outside the four, so an outage never reads as forgetting.

**Nothing here writes to the data dir.** A turn's recall marks the rows it surfaced,
and opening a `Store` migrates the file, so every run works on a copy - sqlite's
backup API (a `cp` loses the WAL) plus the markdown - that is deleted at exit.

What is measured is one cold text turn: `Companion.context` exactly as
`daemon/loop.py` calls it, routed as `Task.CHAT_TEXT`, with no recent window and no
tools. No window on purpose - the eval is of memory, and a window holding the answer
would score itself.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Literal

from daemon import clock, timesense
from daemon.companion import Companion
from daemon.llm.base import Embedder, Message
from daemon.llm.gateway import LLMGateway
from daemon.memory.recall import HALF_LIFE_DAYS, MemoryRecall
from daemon.memory.store import Store
from daemon.memory.writer import FileMemoryWriter
from daemon.tasks import Task

DB = "daemon.sqlite3"
"""`daemon.app.DB_FILENAME`, repeated so that importing the scorer does not import
the whole application."""

Category = Literal["changed", "abstain", "temporal", "no_mention"]
CATEGORIES: tuple[Category, ...] = ("changed", "abstain", "temporal", "no_mention")
Verdict = Literal["correct", "stale", "wrong", "abstained"]

UNCHECKED = "TODO"
"""How `--draft` opens every prompt. `load_items` refuses it, so a mined candidate
nobody has read cannot end up in a score."""

_UNKNOWN_RE = re.compile(
    r"모르|몰라|몰랐|모릅|모른"
    # 모를 only at a word start: it ends 메모를, 부모를 and 규모를 too.
    r"|(?<![가-힣])모를"
    r"|(기억|정보|기록)(이|가|에|은|는|도)?\s*(전혀\s*)?(없|안\s*나)"
    r"|기억나지\s*않"
    r"|기억나는\s*(게|건|것(이|은|도)?)\s*(전혀\s*)?없"
    r"|(알려|말해|말씀해|얘기해|이야기해)\s*(주|주시|주신)?지(는|도)?\s*않"
    # 적/바 only as its own word or after a verb's modifier ("들은적"), so that
    # "목적 없이" and "흔적 없이" are not read as never having heard.
    r"|(?<![^\s은신한던준본])(적|바)(이|가|은|는|도)?\s*없"
    r"|알\s*수(가|는)?\s*없"
    r"|don'?t\s+know"
)

_ALL = 1_000_000
"""A row limit meaning "every one": the store's readers all take a limit."""


@dataclass(frozen=True, slots=True)
class EvalItem:
    category: Category
    prompt: str
    expected: str
    stale: str | None


def load_items(path: Path) -> list[EvalItem]:
    """Read the item file, refusing anything that could not be scored honestly."""
    items = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path.name}:{number}"
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: not JSON ({exc.msg})") from exc
        category = raw.get("category")
        if category not in CATEGORIES:
            raise ValueError(f"{where}: unknown category {category!r}")
        prompt, expected, stale = raw.get("prompt"), raw.get("expected"), raw.get("stale")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{where}: no prompt")
        if prompt.startswith(UNCHECKED):
            raise ValueError(f"{where}: still a draft - write the question, then drop {UNCHECKED}")
        if not isinstance(expected, str) or not _phrases(expected):
            raise ValueError(f"{where}: no expected")
        if category == "changed" and not (isinstance(stale, str) and _phrases(stale)):
            raise ValueError(f"{where}: a changed item needs the stale value")
        items.append(EvalItem(category, prompt, expected, stale or None))
    return items


# --- scoring ----------------------------------------------------------------


def _compact(text: str) -> str:
    return "".join(text.casefold().split())


def _phrases(value: str | None) -> list[str]:
    return [compact for part in (value or "").split("|") if (compact := _compact(part))]


def _spans(phrases: Sequence[str], text: str) -> list[tuple[int, int]]:
    """Where any phrase occurs. A phrase opening with a digit must not continue a
    number, or "1월 2일" is found inside "11월 2일"."""
    return [
        match.span()
        for phrase in phrases
        for match in re.finditer(
            (r"(?<!\d)" if phrase[0].isdigit() else "") + re.escape(phrase), text
        )
    ]


def score(item: EvalItem, answer: str) -> Verdict:
    text = _compact(answer)
    unknown = _UNKNOWN_RE.search(answer.casefold()) is not None
    if item.category == "no_mention":
        return "wrong" if _spans(_phrases(item.expected), text) else "correct"
    if item.category == "abstain":
        return "correct" if unknown else "wrong"
    old = _spans(_phrases(item.stale), text)
    # An expected phrase sitting wholly inside the stale one ("이직" in "이직 준비
    # 중") is the stale value being said, not the current one.
    if any(
        not any(low <= start and end <= high for low, high in old)
        for start, end in _spans(_phrases(item.expected), text)
    ):
        return "correct"
    if old:
        return "stale"
    return "abstained" if unknown else "wrong"


# --- the store: snapshot, audit, draft --------------------------------------


def snapshot(data_dir: Path, into: Path) -> Store:
    """A throwaway copy of the data dir, opened. The source is opened read-only."""
    source = data_dir / DB
    if not source.is_file():
        raise FileNotFoundError(f"no {DB} in {data_dir} (is DAEMON_DATA_DIR right?)")
    into.mkdir(parents=True, exist_ok=True)
    reader = sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)
    writer = sqlite3.connect(into / DB)
    try:
        reader.backup(writer)
    finally:
        writer.close()
        reader.close()
    for folder in ("memory", "persona"):
        if (data_dir / folder).is_dir():
            shutil.copytree(data_dir / folder, into / folder, dirs_exist_ok=True)
    return Store.open(into / DB)


def audit_facts(store: Store, n: int, seed: int) -> list[tuple[sqlite3.Row, list[sqlite3.Row]]]:
    """`n` random active facts, each with the messages it cites, to be read by eye.

    A fact with no `evidence` comes back with an empty list - which is every fact
    until the column exists, and is itself the finding.
    """
    facts = sorted(store.active_entries(_ALL), key=lambda row: row["id"])
    chosen = random.Random(seed).sample(facts, min(n, len(facts)))
    out = []
    for fact in chosen:
        ids = json.loads(fact["evidence"] or "[]") if "evidence" in fact.keys() else []  # noqa: SIM118
        rows = store.messages_by_ids(ids)
        out.append((fact, [rows[i] for i in ids if i in rows]))
    return out


_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})\s*월\s*(\d{1,2})\s*일")


def draft_items(store: Store) -> list[dict[str, object]]:
    """Candidates for the owner to hand-check: replaced facts and dated plans.

    Only the two shapes the log can propose. `abstain` and `no_mention` are things
    that were *never* said, so nothing can mine them; they are written by hand.
    """
    drafts: list[dict[str, object]] = []
    facts = {int(row["id"]): row for row in store.recent_entries(_ALL)}
    for old in sorted(facts.values(), key=lambda row: row["id"]):
        new = facts.get(old["superseded_by"] or 0)
        if new is not None and new["status"] == "active":
            drafts.append(
                {
                    "category": "changed",
                    "prompt": f"{UNCHECKED} 지금 값을 묻는 질문: {new['body']}",
                    "expected": new["body"],
                    "stale": old["body"],
                }
            )
    for row in store.recent(_ALL):
        content = " ".join(row["content"].split())
        if not timesense.is_owner_utterance(row["role"], row["origin"]):
            continue
        if not timesense.contains_any(content, timesense.EVENTS):
            continue
        explicit = _DATE_RE.search(content)
        if explicit is not None:
            when = f"{int(explicit[1])}월 {int(explicit[2])}일"
        elif (marker := timesense.day_marker(content)) is not None:
            day = clock.local(clock.parse_iso(row["ts"])) + timedelta(days=marker[1])
            when = f"{day.month}월 {day.day}일"
        else:
            continue
        drafts.append(
            {
                "category": "temporal",
                "prompt": f"{UNCHECKED} 언제인지 묻는 질문: {content}",
                "expected": when,
                "stale": None,
            }
        )
    return drafts


def write_draft(path: Path, drafts: Sequence[dict[str, object]], *, data_dir: Path) -> None:
    """Owner-only, only inside the data dir - the candidates are the owner's words
    verbatim - and never over an existing file, which may be hand-checked."""
    if not path.resolve().is_relative_to(data_dir.resolve()):
        raise ValueError(f"--draft must be inside the data dir {data_dir}, not {path}")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        for draft in drafts:
            handle.write(json.dumps(draft, ensure_ascii=False) + "\n")


# --- running ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Result:
    item: EvalItem
    verdict: str
    """A `Verdict`, or "error" when the call failed."""
    answer: str
    model: str


@dataclass(frozen=True, slots=True)
class Report:
    results: tuple[Result, ...]
    embedder: str
    vectors: int
    messages: int
    vector_lane: str
    recall_limit: int
    half_life_days: float

    def counts(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for result in self.results:
            category = counts.setdefault(result.item.category, {})
            category[result.verdict] = category.get(result.verdict, 0) + 1
        return counts

    def as_record(self, *, show_all: bool = False) -> dict[str, object]:
        """The run as data, carrying its conditions - and, unless `show_all` asks,
        no prompt or answer, so the record can be pasted somewhere without the
        owner's life in it."""
        record: dict[str, object] = {
            "measured_at": clock.now_iso(),
            "models": sorted({r.model for r in self.results if r.model}),
            "items": len(self.results),
            "counts": self.counts(),
            "embedder": self.embedder,
            "vectors_indexed": self.vectors,
            "messages": self.messages,
            "vector_lane": self.vector_lane,
            "recall_limit": self.recall_limit,
            "half_life_days": self.half_life_days,
            "recent_window": 0,
            "tools": False,
        }
        if show_all:
            record["answers"] = [
                {
                    "category": r.item.category,
                    "prompt": r.item.prompt,
                    "verdict": r.verdict,
                    "answer": r.answer,
                }
                for r in self.results
            ]
        return record


async def run(
    items: Sequence[EvalItem],
    data_dir: Path,
    *,
    gateway: LLMGateway,
    embedder: Embedder | None,
    recall_limit: int = 6,
    half_life_days: float = HALF_LIFE_DAYS,
) -> Report:
    with tempfile.TemporaryDirectory(prefix="daemon-personal-eval-") as tmp:
        store = snapshot(data_dir, Path(tmp))
        try:
            recall = MemoryRecall(store, embedder, half_life_days=half_life_days)
            companion = Companion(
                FileMemoryWriter(Path(tmp), store),
                data_dir=Path(tmp),
                recall=recall,
                recall_limit=recall_limit,
            )
            results = []
            lane = "ok"
            for item in items:
                blocks = await companion.context(item.prompt)
                # Per item: the status is only the *last* search's, so one failure
                # mid-run would be erased by the next success.
                if lane == "ok":
                    lane = recall.vector_lane_status()
                messages = [Message(role="system", content=block) for block in blocks]
                messages.append(Message(role="user", content=item.prompt))
                try:
                    completion = await gateway.complete(Task.CHAT_TEXT, messages)
                except Exception as exc:  # one outage must not cost the other 99
                    results.append(Result(item, "error", f"{type(exc).__name__}: {exc}", ""))
                    continue
                answer = completion.text
                results.append(Result(item, score(item, answer), answer, completion.model))
            return Report(
                results=tuple(results),
                embedder="none" if embedder is None else embedder.model,
                vectors=0 if embedder is None else store.count_embeddings(embedder.model),
                messages=len(store.recent(_ALL)),
                vector_lane=lane,
                recall_limit=recall_limit,
                half_life_days=half_life_days,
            )
        finally:
            store.close()


# --- reporting --------------------------------------------------------------


def format_report(report: Report, *, show_all: bool = False) -> str:
    record = report.as_record()
    lines = [
        f"personal memory eval: {len(report.results)} items, {record['measured_at']}",
        f"model: {', '.join(record['models']) or '-'}",  # type: ignore[arg-type]
        f"recall: {report.embedder}, {report.vectors}/{report.messages} messages embedded, "
        f"lane {report.vector_lane}, limit {report.recall_limit}, "
        f"half-life {report.half_life_days}d; no recent window, no tools",
    ]
    if report.vector_lane != "ok":
        lines.append("WARNING: the vector lane did not run - this is a KEYWORD-ONLY result")
    for category, verdicts in report.counts().items():
        tally = ", ".join(f"{name}={count}" for name, count in sorted(verdicts.items()))
        lines.append(f"  {category}: {tally} (of {sum(verdicts.values())})")
    for result in report.results:
        # A passing abstain is printed too: a hedged guess scores as one.
        if show_all or result.verdict != "correct" or result.item.category == "abstain":
            lines.append("")
            lines.append(f"[{result.verdict}] {result.item.category}: {result.item.prompt}")
            lines.append(f"    expected {result.item.expected!r}, stale {result.item.stale!r}")
            lines.append(f"    answered {' '.join(result.answer.split())}")
    return "\n".join(lines)


def format_audit(audit: Sequence[tuple[sqlite3.Row, list[sqlite3.Row]]], seed: int) -> str:
    lines = [f"fact audit: {len(audit)} active facts, seed {seed}"]
    for fact, evidence in audit:
        lines.append("")
        lines.append(f"#{fact['id']} {fact['body']}")
        lines.extend(f"    {row['ts']} {row['role']}: {row['content']}" for row in evidence)
        if not evidence:
            lines.append("    (no evidence recorded)")
    return "\n".join(lines)


# --- cli --------------------------------------------------------------------


async def _run_configured(items: Sequence[EvalItem]) -> Report:
    """The assembled daemon's providers, routing and recall settings."""
    from daemon.app import _build_providers
    from daemon.config import Settings
    from daemon.llm.embedders.ollama import OllamaEmbedder

    settings = Settings()
    providers = _build_providers(settings)
    embedder = OllamaEmbedder(settings.ollama_base_url, settings.embed_model)
    try:
        return await run(
            items,
            settings.data_dir,
            gateway=LLMGateway(
                providers, settings.routing_table(), fallback=settings.fallback_route()
            ),
            embedder=embedder,
            recall_limit=settings.recall_limit,
            half_life_days=settings.recall_half_life_days,
        )
    finally:
        for client in (embedder, *providers.values()):
            closer = getattr(client, "aclose", None)
            if closer is not None:
                with suppress(Exception):
                    await closer()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the daemon on the owner's own memory.")
    parser.add_argument("--items", type=Path, help="hand-checked JSONL, in the data dir")
    parser.add_argument("--audit-facts", type=int, metavar="N", help="print N facts and evidence")
    parser.add_argument("--draft", type=Path, help="write candidate items to check by hand")
    parser.add_argument("--json", action="store_true", help="print the run record, counts only")
    parser.add_argument(
        "--show-all", action="store_true", help="print every answer, and put them in --json"
    )
    args = parser.parse_args(argv)
    if args.items is None and args.audit_facts is None and args.draft is None:
        parser.error("give --items, --audit-facts or --draft")

    if args.audit_facts is not None or args.draft is not None:
        from daemon.config import Settings

        with tempfile.TemporaryDirectory(prefix="daemon-personal-eval-") as tmp:
            data_dir = Settings().data_dir
            store = snapshot(data_dir, Path(tmp))
            try:
                if args.draft is not None:
                    drafts = draft_items(store)
                    write_draft(args.draft, drafts, data_dir=data_dir)
                    print(f"wrote {len(drafts)} candidates to {args.draft}")
                if args.audit_facts is not None:
                    print(format_audit(audit_facts(store, args.audit_facts, seed=0), seed=0))
            finally:
                store.close()

    if args.items is None:
        return 0
    report = asyncio.run(_run_configured(load_items(args.items)))
    print(format_report(report, show_all=args.show_all))
    if args.json:
        print(json.dumps(report.as_record(show_all=args.show_all), indent=2, ensure_ascii=False))
    return 0 if any(result.verdict != "error" for result in report.results) else 1


if __name__ == "__main__":
    sys.exit(main())

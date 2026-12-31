"""The LongMemEval harness's pure parts. Offline: no dataset download, no Ollama, no key.

The run itself is by hand (evals/CLAUDE.md). What is pinned here is what would make
its number quietly wrong: a date read in the wrong zone, a sample that is not
stratified, a session hit counted from the wrong rows, a judge prompt that drifted
from the official one, and a cost gate that projects the wrong way.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import UTC, timedelta
from pathlib import Path
from typing import Any

import pytest

from daemon import clock
from daemon.llm.base import Completion, Message
from daemon.reflection import SYSTEM, VERIFY_SYSTEM, settled_sessions
from daemon.tasks import Task
from evals.golden_set import CharGramEmbedder
from evals.longmemeval import (
    CachedEmbedder,
    Metered,
    Question,
    Spend,
    _Run,
    answer,
    ingest,
    judge_label,
    judge_prompt,
    main,
    meter_thoughts,
    movable_clock,
    parse_date,
    project,
    retrieve,
    run_answers,
    session_hits,
    set_clock,
    settle_sessions,
    stratified_sample,
)


def _question(qid: str, qtype: str = "single-session-user", **overrides: object) -> Question:
    fields: dict[str, object] = {
        "qid": qid,
        "qtype": qtype,
        "question": "Where did I park my bike?",
        "answer": "behind the library",
        "asked_at": parse_date("2023/05/30 (Tue) 23:40"),
        "session_ids": ("s1", "s2"),
        "session_dates": (
            parse_date("2023/05/20 (Sat) 02:21"),
            parse_date("2023/05/21 (Sun) 10:00"),
        ),
        "sessions": (
            (
                {"role": "user", "content": "I parked my bike behind the library today.",
                 "has_answer": True},
                {"role": "assistant", "content": "Good spot, it is covered there."},
            ),
            (
                {"role": "user", "content": "Can you suggest a pasta recipe?"},
                {"role": "assistant", "content": "Try aglio e olio."},
                {"role": "user", "content": "   "},
            ),
        ),
        "answer_session_ids": frozenset({"s1"}),
    }
    fields.update(overrides)
    return Question(**fields)  # type: ignore[arg-type]


def test_a_dataset_date_keeps_its_wall_clock_in_the_local_zone() -> None:
    """Rendered back through `clock.local` it must read as the dataset wrote it - a
    UTC reading would move late-evening sessions to the next day on a Seoul machine."""
    moment = parse_date("2023/05/30 (Tue) 23:40")
    assert moment.tzinfo is UTC
    here = clock.local(moment)
    assert (here.year, here.month, here.day, here.hour, here.minute) == (2023, 5, 30, 23, 40)


def test_the_sample_is_round_robin_over_types_and_fixed_by_the_seed() -> None:
    questions = [_question(f"{t}-{i}", t) for t in ("a", "b", "c") for i in range(10)]
    picked = stratified_sample(questions, 6, seed=7)
    assert [q.qtype for q in picked] == ["a", "b", "c", "a", "b", "c"]
    assert picked == stratified_sample(list(reversed(questions)), 6, seed=7)
    assert picked != stratified_sample(questions, 6, seed=8)
    # The pilot is a prefix of the full run, so it is stratified too.
    assert stratified_sample(questions, 3, seed=7) == picked[:3]


def test_a_small_type_runs_out_without_stopping_the_others() -> None:
    questions = [_question("a-0", "a")] + [_question(f"b-{i}", "b") for i in range(5)]
    assert [q.qtype for q in stratified_sample(questions, 4, seed=1)] == ["a", "b", "b", "b"]


def test_session_hits_separate_any_from_all() -> None:
    answers = frozenset({"s1", "s2"})
    assert session_hits(["s3", "s1", "s1"], answers) == (True, False)
    assert session_hits(["s2", "s1"], answers) == (True, True)
    assert session_hits(["s3"], answers) == (False, False)
    assert session_hits([], frozenset()) == (False, False)


def test_the_judge_prompts_are_the_official_ones() -> None:
    plain = judge_prompt("multi-session", "Q?", "A", "R", abstention=False)
    assert plain.startswith("I will give you a question, a correct answer, and a response")
    assert plain.endswith("Is the model response correct? Answer yes or no only.")
    assert "Question: Q?\n\nCorrect Answer: A\n\nModel Response: R" in plain
    assert "off-by-one" in judge_prompt("temporal-reasoning", "Q", "A", "R", abstention=False)
    assert "updated answer" in judge_prompt("knowledge-update", "Q", "A", "R", abstention=False)
    assert "Rubric: A" in judge_prompt("single-session-preference", "Q", "A", "R", False)
    unanswerable = judge_prompt("multi-session", "Q", "A", "R", abstention=True)
    assert "correctly identify the question as unanswerable" in unanswerable
    with pytest.raises(ValueError):
        judge_prompt("made-up", "Q", "A", "R", abstention=False)


def test_the_judge_label_is_the_official_substring_rule() -> None:
    assert judge_label("Yes.")
    assert not judge_label("No")
    # As crude as the official script: kept so the number is comparable, not because
    # it is right.
    assert judge_label("no, not yesterday")


def test_the_cost_gate_projects_per_question() -> None:
    assert project(0.5, 10, 50) == pytest.approx(2.5)
    assert project(0.0, 0, 50) == 0.0


def test_the_session_pass_flag_is_refused_without_answer_mode(tmp_path: Path) -> None:
    """Retrieval mode is the zero-model-call number; the pass is model calls."""
    with pytest.raises(SystemExit) as exit_info:
        main(["--data", str(tmp_path / "x.json"), "--with-session-pass"])
    assert exit_info.value.code == 2


async def test_the_cache_returns_what_the_embedder_returned(tmp_path: Path) -> None:
    inner = CharGramEmbedder()
    cache = CachedEmbedder(inner, tmp_path / "cache.sqlite3")
    try:
        first = await cache.embed(["김치찌개", "pasta", "김치찌개"])
        again = await cache.embed(["pasta"])
    finally:
        cache.close()
    expected = await inner.embed(["김치찌개", "pasta"])
    assert first[0] == pytest.approx(expected[0], abs=1e-6)
    assert first[2] == first[0]
    assert again[0] == pytest.approx(expected[1], abs=1e-6)
    assert (cache.hits, cache.misses) == (2, 2)


async def test_ingest_maps_every_row_to_its_session_and_retrieval_finds_it(
    tmp_path: Path,
) -> None:
    question = _question("q1")
    hay = await ingest(question, tmp_path, CharGramEmbedder())
    try:
        assert hay.skipped_empty == 1
        assert hay.messages == hay.vectors == 4
        assert sorted(set(hay.session_of.values())) == ["s1", "s2"]
        assert len(hay.evidence) == 1
        rows = hay.store.recent(10)
        assert [row["origin"] for row in rows] == ["owner", "agent", "owner", "agent"]
        assert rows[0]["ts"] < rows[1]["ts"]
        row = await retrieve(question, hay)
    finally:
        hay.store.close()
    assert row["any@5"] and row["all@5"] and row["turn@5"]
    assert row["vector_lane"] == "ok"


FACT = "자전거를 도서관 뒤에 세워 두었다"


class FakeGateway:
    """A model that finds one fact - where the bike is - in the session that says
    so, supports whatever it is asked to verify, answers and judges 'yes'."""

    def __init__(self) -> None:
        self.calls: list[tuple[Task, list[Message]]] = []
        self.clock_at: list[Any] = []

    async def complete(self, task: Task, messages: list[Message], **_: Any) -> Completion:
        self.calls.append((task, messages))
        self.clock_at.append(clock.now())
        head = messages[0].content
        if head == SYSTEM:
            cited = re.search(r"\[#(\d+)\][^\n]*behind the library", messages[1].content)
            facts = (
                [{"body": FACT, "importance": 7, "key": None, "updates": None,
                  "triggers": ["bike"], "kind": "state", "evidence": [int(cited.group(1))],
                  "actions": [], "valid_until": None}]
                if cited
                else []
            )
            text = json.dumps({"facts": facts, "instructions": [], "entities": [],
                               "observations": []}, ensure_ascii=False)
        elif head == VERIFY_SYSTEM:
            text = json.dumps({"verdicts": [{"i": 0, "verdict": "supported"}]})
        elif head.startswith("I will give you a question"):
            text = "yes"
        else:
            text = "Behind the library."
        return Completion(text=text, model="fake", input_tokens=100, output_tokens=10)


async def test_the_session_pass_settles_every_session_and_its_fact_reaches_the_prompt(
    tmp_path: Path,
) -> None:
    question = _question("q1")
    gateway = FakeGateway()
    pass_spend, spend = Spend(), Spend()
    with movable_clock():
        hay = await ingest(question, tmp_path, CharGramEmbedder())
        try:
            done = await settle_sessions(hay, Metered(gateway, pass_spend))
            passes = list(gateway.clock_at)
            row = await answer(question, hay, gateway, recall_limit=6, spend=spend)
            entries = hay.store.active_entries(10)
            written = hay.store.conn.execute("SELECT session_id FROM messages").fetchall()
            stamped = {item["session_id"] for item in written}
        finally:
            hay.store.close()

    # One conversation per haystack session, each settled by the real pass.
    assert len(hay.conversations) == 2
    assert stamped == {
        sid for sid, _ in hay.conversations
    }
    assert settled_sessions(tmp_path) == {sid for sid, _ in hay.conversations}
    assert done["sessions"] == 2 and done["statuses"] == {"written": 2}
    assert done["facts"] == done["active_facts"] == 1
    assert [entry["body"] for entry in entries] == [FACT]
    # s1: the conversation and the verifier; s2: the conversation, nothing to verify.
    assert [task for task, _ in gateway.calls[:3]] == [Task.REFLECTION] * 3
    assert (pass_spend.input_tokens, pass_spend.output_tokens) == (300, 30)
    # Each pass ran when its booking would have: the quiet gap after its last row.
    for (_, last), at in zip(hay.conversations, (passes[0], passes[2]), strict=True):
        assert timedelta(minutes=20) < at - last < timedelta(minutes=21)
    # The answer prompt is the turn's: assembled on the question's date, the fact
    # among what the search injected.
    prompt = "\n".join(message.content for message in gateway.calls[3][1])
    assert FACT in prompt
    assert abs(gateway.clock_at[3] - question.asked_at) < timedelta(minutes=1)
    assert row["facts_in_context"] == 1 and row["correct"] is True
    assert row["session_pass"] == done
    # The answer and the judge are metered apart from the passes.
    assert (spend.input_tokens, spend.output_tokens) == (200, 20)


async def test_a_pass_the_model_could_not_finish_is_tried_once_more(tmp_path: Path) -> None:
    class Flaky(FakeGateway):
        async def complete(self, task: Task, messages: list[Message], **_: Any) -> Completion:
            if not self.calls:
                self.calls.append((task, messages))
                return Completion(text="not json", model="fake")
            return await super().complete(task, messages)

    with movable_clock():
        hay = await ingest(_question("q1"), tmp_path, CharGramEmbedder())
        try:
            done = await settle_sessions(hay, Flaky())
        finally:
            hay.store.close()
    assert done["retried"] == 1 and done["statuses"] == {"written": 2}


async def test_questions_side_by_side_each_keep_their_own_clock() -> None:
    first, second = parse_date("2023/05/30 (Tue) 23:40"), parse_date("2024/01/02 (Tue) 08:00")

    async def lives_on(moment: Any) -> Any:
        set_clock(moment)
        await asyncio.sleep(0.01)
        return clock.now()

    with movable_clock():
        seen = await asyncio.gather(
            asyncio.create_task(lives_on(first)), asyncio.create_task(lives_on(second))
        )
        assert abs(seen[0] - first) < timedelta(seconds=5)
        assert abs(seen[1] - second) < timedelta(seconds=5)
        # Nobody moved the caller's.
        assert abs(clock.now() - clock.datetime.now(UTC)) < timedelta(seconds=5)
    assert clock.now().year >= 2026


async def test_the_cost_gate_counts_the_passes_and_stops_before_the_rest(tmp_path: Path) -> None:
    questions = [_question(f"q{i}") for i in range(4)]
    gateway = FakeGateway()
    pass_spend = Spend()
    run = _Run(tmp_path, CharGramEmbedder(), 30.0)

    async def settle(hay: Any) -> None:
        await settle_sessions(hay, Metered(gateway, pass_spend))

    run.settle = settle
    with movable_clock():
        rows, spend, gate = await run_answers(
            run, questions, gateway, recall_limit=6, pilot=2, max_usd=0.0005,
            price_in=1.0, price_out=1.0, pass_spend=pass_spend, concurrency=2,
        )
    # Two questions: 2 x (3 pass calls + answer + judge) x 110 tokens at $1/M.
    assert gate["pilot_usd"] == pytest.approx(0.0011)
    assert gate["projected_usd"] == pytest.approx(0.0022)
    assert gate["stopped"] is True
    assert [row["qid"] for row in rows] == ["q0", "q1"]
    assert (pass_spend.input_tokens, spend.input_tokens) == (600, 400)


async def test_thinking_tokens_the_provider_left_out_are_counted() -> None:
    class Provider:
        async def _post(self, url: str, payload: Any) -> Any:
            return {"usageMetadata": {"candidatesTokenCount": 5, "thoughtsTokenCount": 40}}

    provider, hidden = Provider(), Spend()
    meter_thoughts({"gemini": provider, "ollama": object()}, hidden)
    assert (await provider._post("u", {}))["usageMetadata"]["candidatesTokenCount"] == 5
    await provider._post("u", {})
    assert hidden.output_tokens == 80

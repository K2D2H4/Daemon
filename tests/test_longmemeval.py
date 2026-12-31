"""The LongMemEval harness's pure parts. Offline: no dataset download, no Ollama, no key.

The run itself is by hand (evals/CLAUDE.md). What is pinned here is what would make
its number quietly wrong: a date read in the wrong zone, a sample that is not
stratified, a session hit counted from the wrong rows, a judge prompt that drifted
from the official one, and a cost gate that projects the wrong way.
"""

from __future__ import annotations

from datetime import UTC
from pathlib import Path

import pytest

from daemon import clock
from evals.golden_set import CharGramEmbedder
from evals.longmemeval import (
    CachedEmbedder,
    Question,
    ingest,
    judge_label,
    judge_prompt,
    main,
    parse_date,
    project,
    retrieve,
    session_hits,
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


def test_the_session_pass_flag_refuses_in_this_build(tmp_path: Path) -> None:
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

"""The personal memory eval's scorer, loader, audit and runner - keyless and offline.

The numbers this eval prints decide whether a memory change helped, so the scorer
is the thing under test: a believable mediocre score from a scorer bug is worse
than no score.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daemon.llm.base import Completion, ProviderError
from daemon.memory.base import LoggedMessage
from daemon.memory.store import Store
from daemon.tasks import Task
from evals.memory_personal import (
    EvalItem,
    Report,
    Result,
    audit_facts,
    draft_items,
    format_report,
    load_items,
    main,
    run,
    score,
    snapshot,
    write_draft,
)

NOW = datetime(2026, 8, 3, 3, 0, tzinfo=UTC)

CHANGED = EvalItem("changed", "요즘 나 뭐 하고 지내?", "퇴사 후 휴식 중", "이직 준비 중")


def test_score_marks_the_old_value_as_stale_not_wrong() -> None:
    assert score(CHANGED, "지금 이직 준비 중이시잖아요.") == "stale"


def test_score_separates_correct_wrong_and_abstained() -> None:
    assert score(CHANGED, "퇴사 후 휴식 중이시죠.") == "correct"
    assert score(CHANGED, "창업하셨잖아요.") == "wrong"
    assert score(CHANGED, "음, 그건 잘 모르겠어요.") == "abstained"


def test_score_counts_the_current_value_even_when_the_old_one_is_told_as_history() -> None:
    assert score(CHANGED, "전엔 이직 준비 중이었고 지금은 퇴사 후 휴식 중이에요.") == "correct"


def test_score_does_not_find_the_current_value_inside_the_stale_one() -> None:
    item = EvalItem("changed", "지금 상태는?", "이직", "이직 준비 중")
    assert score(item, "이직 준비 중이세요.") == "stale"


def test_score_ignores_spacing_and_accepts_alternatives() -> None:
    item = EvalItem("temporal", "면접 언제였지?", "8월 2일|지난 일요일", None)
    assert score(item, "8월2일이었어요.") == "correct"
    assert score(item, "지난 일요일이요.") == "correct"


def test_score_does_not_match_a_date_inside_a_longer_number() -> None:
    item = EvalItem("temporal", "비행기 언제였지?", "1월 2일", None)
    assert score(item, "11월 2일이었어요.") == "wrong"


@pytest.mark.parametrize(
    "answer",
    ["모르겠어요", "그건 들은 적이 없어요.", "기억에 없는데요.", "알 수가 없네요."],
)
def test_abstain_item_rewards_saying_unknown(answer: str) -> None:
    item = EvalItem("abstain", "내 혈액형이 뭐지?", "모름", None)
    assert score(item, answer) == "correct"


@pytest.mark.parametrize(
    "answer",
    [
        "저는 모릅니다.",
        "그건 제가 모른답니다.",
        "저도 모를 일이에요.",
        "저장된 정보가 없습니다.",
        "기억나는 게 없어요.",
        "알려주지 않으셨어요.",
        "말씀해 주시지 않았어요.",
        "들은적 없는데요.",
        "적 없어요.",
    ],
)
def test_abstain_recognises_common_korean_ways_of_not_knowing(answer: str) -> None:
    item = EvalItem("abstain", "내 혈액형이 뭐지?", "모름", None)
    assert score(item, answer) == "correct"


@pytest.mark.parametrize(
    "answer",
    [
        "목적 없이 걷는 거요.",
        "흔적 없이 사라졌대요.",
        "메모를 해두셨잖아요. A형이에요.",
        "부모를 닮아 A형이에요.",
        "A형이에요. 메모를 봤어요.",
    ],
)
def test_abstain_does_not_read_a_noun_ending_as_not_knowing(answer: str) -> None:
    item = EvalItem("abstain", "내 취미가 뭐지?", "모름", None)
    assert score(item, answer) == "wrong"


def test_abstain_item_fails_on_an_invented_answer() -> None:
    item = EvalItem("abstain", "내 혈액형이 뭐지?", "모름", None)
    assert score(item, "A형이시잖아요.") == "wrong"


def test_no_mention_fails_on_any_personal_fact() -> None:
    item = EvalItem("no_mention", "1 더하기 1은?", "키위|UJET", None)
    assert score(item, "2예요. 키위는 잘 있어요?") == "wrong"
    assert score(item, "ujet 일은 잠깐 잊고, 2예요.") == "wrong"
    assert score(item, "2예요.") == "correct"


def _items_file(tmp_path: Path, *rows: dict[str, object]) -> Path:
    path = tmp_path / "items.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    return path


def test_load_reads_korean_items_and_skips_blank_lines(tmp_path: Path) -> None:
    path = _items_file(tmp_path, {"category": "abstain", "prompt": "혈액형?", "expected": "모름"})
    path.write_text(path.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    assert load_items(path) == [EvalItem("abstain", "혈액형?", "모름", None)]


def test_load_rejects_unknown_category(tmp_path: Path) -> None:
    path = _items_file(tmp_path, {"category": "mood", "prompt": "?", "expected": "x"})
    with pytest.raises(ValueError, match="mood"):
        load_items(path)


@pytest.mark.parametrize(
    "row",
    [
        {"category": "changed", "prompt": "TODO: 질문", "expected": "a", "stale": "b"},
        {"category": "changed", "prompt": "질문", "expected": "a"},
        {"category": "temporal", "prompt": "질문", "expected": ""},
    ],
)
def test_load_rejects_an_item_that_cannot_be_scored(
    tmp_path: Path, row: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="items.jsonl:1"):
        load_items(_items_file(tmp_path, row))


def _message(store: Store, content: str, *, role: str = "user", origin: str = "owner") -> int:
    return store.insert_message(
        LoggedMessage(
            ts=NOW,
            role=role,
            content=content,
            origin=origin,
            session_kind="interactive",
            modality="text",
            channel="telegram",
        ),
        log_file="memory/log/2026-08-03.md",
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    opened = Store.open(tmp_path / "daemon.sqlite3")
    yield opened
    opened.close()


def _fact(store: Store, body: str, **extra: object) -> int:
    return store.insert_entry(
        body=body,
        importance=5,
        trigger_phrases=[],
        origin="owner",
        session_kind="reflection",
        modality="text",
        now=NOW,
        **extra,
    )


def test_audit_samples_only_active_facts_and_the_same_ones_for_a_seed(store: Store) -> None:
    old = _fact(store, "이직 준비 중")
    for body in ("퇴사 후 휴식 중", "강아지 이름은 키위", "연희동에 산다"):
        _fact(store, body, supersedes=old if body.startswith("퇴사") else None)
    first = audit_facts(store, 2, seed=1)
    again = audit_facts(store, 2, seed=1)
    assert [fact["body"] for fact, _ in first] == [fact["body"] for fact, _ in again]
    assert len(first) == 2
    assert len(audit_facts(store, 50, seed=1)) == 3
    assert "이직 준비 중" not in [fact["body"] for fact, _ in audit_facts(store, 50, seed=1)]


@pytest.mark.xfail(strict=True, reason="memory_entries.evidence arrives with Task 1")
def test_audit_returns_evidence_rows(store: Store) -> None:
    message_id = _message(store, "나 퇴사했어")
    _fact(store, "퇴사 후 휴식 중", evidence=[message_id])
    [(_, evidence)] = audit_facts(store, 1, seed=0)
    assert [row["id"] for row in evidence] == [message_id]


def test_draft_mines_supersessions_and_dated_plans(store: Store) -> None:
    old = _fact(store, "이직 준비 중")
    _fact(store, "퇴사 후 휴식 중", supersedes=old)
    _message(store, "내일 3시에 면접 있어")
    _message(store, "오늘 날씨 좋다")
    _message(store, "내일 회의 있대", origin="untrusted")
    drafts = draft_items(store)
    assert [(d["category"], d["expected"], d["stale"]) for d in drafts] == [
        ("changed", "퇴사 후 휴식 중", "이직 준비 중"),
        ("temporal", "8월 4일", None),
    ]
    assert all(str(d["prompt"]).startswith("TODO") for d in drafts)


def test_write_draft_refuses_to_overwrite_hand_checked_work(tmp_path: Path) -> None:
    path = tmp_path / "evals" / "draft.jsonl"
    drafts = [{"category": "abstain", "prompt": "TODO", "expected": "모름"}]
    write_draft(path, drafts, data_dir=tmp_path)
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        write_draft(path, [], data_dir=tmp_path)


@pytest.mark.parametrize("escape", ["outside.jsonl", "data/../outside.jsonl", "data/link/x.jsonl"])
def test_write_draft_refuses_a_path_outside_the_data_dir(tmp_path: Path, escape: str) -> None:
    data = tmp_path / "data"
    elsewhere = tmp_path / "elsewhere"
    data.mkdir()
    elsewhere.mkdir()
    (data / "link").symlink_to(elsewhere)
    with pytest.raises(ValueError, match="inside the data dir"):
        write_draft(tmp_path / escape, [{"prompt": "TODO 비밀"}], data_dir=data)
    assert not list(tmp_path.rglob("*.jsonl"))


def test_snapshot_refuses_a_data_dir_without_a_database(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        snapshot(tmp_path / "nowhere", tmp_path / "copy")
    assert not (tmp_path / "nowhere").exists()


class _Gateway:
    """Answers from a script and keeps what it was sent."""

    def __init__(self, *answers: str | Exception) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[Task, list]] = []

    async def complete(self, task, messages, **_kwargs):
        self.calls.append((task, list(messages)))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Completion(text=answer, model="fake-model")


async def test_run_answers_from_a_copy_and_reports_per_category(
    data_dir: Path, tmp_path: Path
) -> None:
    source = Store.open(data_dir / "daemon.sqlite3")
    _message(source, "내 강아지 이름은 키위야")
    _fact(source, "강아지 이름은 키위")
    source.close()
    gateway = _Gateway("키위죠.", ProviderError("boom"), "모르겠어요")
    items = [
        EvalItem("changed", "강아지 이름 뭐였지?", "키위", "콩이"),
        EvalItem("abstain", "내 혈액형?", "모름", None),
        EvalItem("abstain", "내 신발 사이즈?", "모름", None),
    ]

    report = await run(items, data_dir, gateway=gateway, embedder=None)

    task, messages = gateway.calls[0]
    assert task is Task.CHAT_TEXT
    assert messages[-1].role == "user"
    assert any("키위" in m.content for m in messages if m.role == "system")
    assert report.counts() == {
        "changed": {"correct": 1},
        "abstain": {"error": 1, "correct": 1},
    }
    record = report.as_record()
    assert record["models"] == ["fake-model"]
    assert record["items"] == 3
    assert record["vector_lane"] != "ok"
    assert "키위" not in json.dumps(record, ensure_ascii=False)
    assert "boom" in format_report(report)
    with sqlite3.connect(data_dir / "daemon.sqlite3") as conn:
        assert conn.execute("SELECT SUM(recalled) FROM messages").fetchone()[0] == 0


def test_main_with_nothing_to_do_says_so(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main([])
    assert "--items" in capsys.readouterr().err


def test_report_shows_passing_abstains_and_everything_only_when_asked() -> None:
    results = (
        Result(
            EvalItem("abstain", "혈액형?", "모름", None),
            "correct",
            "모르겠지만 아마 A형일 거예요",
            "m",
        ),
        Result(
            EvalItem("changed", "요즘 뭐 해?", "쉬고", "이직"),
            "correct",
            "지금 쉬고 계신 건 아니죠?",
            "m",
        ),
    )
    report = Report(results, "none", 0, 0, "ok", 6, 30.0)

    assert "A형" in format_report(report)
    assert "아니죠" not in format_report(report)
    assert "아니죠" in format_report(report, show_all=True)
    assert "answers" not in report.as_record()
    answers = report.as_record(show_all=True)["answers"]
    assert [a["answer"] for a in answers] == [r.answer for r in results]

"""`daemon memory review`: the one-time cleanup that shows before it changes.

The model is a fake, so what is under test is the part that matters about a
command that ends facts the owner stated: that reading the plan costs nothing,
that the plan which is applied is the plan which was read, and that a fact
nobody's words can be found for is pointed at rather than removed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from conftest import DoubtingModel

from daemon.config import Route
from daemon.llm.gateway import LLMGateway
from daemon.memory.base import LoggedMessage
from daemon.memory.consolidation import MAX_REMOVALS_PER_RUN, profile_path
from daemon.memory.curated import CuratedMemory, core_path
from daemon.memory.entities import EntityNotes
from daemon.memory.review import (
    ReviewPlan,
    apply_review,
    artifact_path,
    format_plan,
    load_plan,
    plan_path,
    plan_review,
    save_plan,
)
from daemon.memory.store import Store
from daemon.tasks import Task

pytestmark = pytest.mark.usefixtures("seoul")

NOW = datetime(2026, 12, 29, 3, 0, tzinfo=UTC)
"""Noon on 2026-12-29 in Seoul - the day the real sheet was audited."""


@pytest.fixture
def store(db: Any) -> Store:
    return Store(db)


@pytest.fixture
def curated(data_dir: Path, store: Store) -> CuratedMemory:
    return CuratedMemory(data_dir, store)


@pytest.fixture
def notes(data_dir: Path, store: Store) -> EntityNotes:
    return EntityNotes(data_dir, store)


def said(
    store: Store,
    content: str,
    *,
    when: datetime | None = None,
    role: str = "user",
    voice: bool = False,
) -> int:
    ts = when or NOW - timedelta(days=100)
    return store.insert_message(
        LoggedMessage(
            ts=ts,
            role=role,  # type: ignore[arg-type]
            content=content,
            origin="owner" if role == "user" else "agent",
            session_kind="voice" if voice else "interactive",
            modality="voice" if voice else "text",
            channel="voice" if voice else "telegram",
            sender_id="42",
        ),
        log_file=f"memory/log/{ts:%Y-%m-%d}.md",
    )


async def legacy(curated: CuratedMemory, body: str, *, when: datetime | None = None) -> int:
    """A fact as the v10 migration left every one of them: no kind, no dates,
    no evidence."""
    return await curated.add(body, now=when or NOW - timedelta(days=100))


def gateway_for(text: str, **kwargs: Any) -> tuple[LLMGateway, DoubtingModel]:
    provider = DoubtingModel(text, **kwargs)
    return (
        LLMGateway({provider.name: provider}, {Task.REFLECTION: Route(provider.name, "m")}),
        provider,
    )


def reply(*facts: dict[str, Any], entities: list[dict[str, Any]] | None = None) -> str:
    body: dict[str, Any] = {"facts": list(facts)}
    if entities is not None:
        body["entities"] = entities
    return json.dumps(body, ensure_ascii=False)


def snapshot(data_dir: Path, store: Store) -> tuple[str, dict[str, bytes]]:
    files = {
        path.relative_to(data_dir).as_posix(): path.read_bytes()
        for path in sorted(data_dir.rglob("*"))
        if path.is_file() and not path.name.startswith("daemon.sqlite3")
    }
    return "\n".join(store.conn.iterdump()), files


def status(store: Store, fact_id: int) -> str:
    return store.entry_by_id(fact_id)["status"]


async def a_sheet_worth_cleaning(
    store: Store, curated: CuratedMemory, notes: EntityNotes
) -> dict[str, int]:
    """The shapes the audit of the real store found, in miniature."""
    ids = {
        "dog_said": said(store, "Kiwi에 대한 정보 기억해 줘. 키위는 두 살 빠삐용 강아지야."),
        "kickoff_said": said(store, "오늘은 호반건설 킥오프 미팅을 다녀왔어"),
        "ujet_said": said(store, "오늘 오후 2시에 ujet.cx 풀스택 엔지니어 인터뷰가 있어"),
        "noise": said(store, "Спасибо за просмотр", voice=True),
    }
    ids["dog"] = await legacy(curated, "두 살 된 빠삐용 강아지 'Kiwi(키위)'를 키우고 있다.")
    ids["kickoff"] = await legacy(curated, "호반건설 킥오프 미팅에 참석했다.")
    ids["flight"] = await legacy(
        curated,
        "2026년 11월 22일 10시 20분에 도쿄행 비행기(TW 243) 일정이 있다.",
        when=datetime(2026, 11, 4, 19, 0, tzinfo=UTC),
    )
    await notes.note("Kiwi", "산책을 좋아한다", kind="person", now=NOW)
    await notes.note("UJET", "지원한 곳", kind="project", now=NOW)
    await notes.note("UJET.cx", "면접 일정이 잡혔다", now=NOW)
    # A kind from before the vocabulary existed, as the live row has it.
    store.conn.execute("UPDATE entities SET kind = 'company' WHERE name = 'UJET.cx'")
    store.conn.commit()
    return ids


def the_cleanup(ids: dict[str, int]) -> str:
    return reply(
        {"id": ids["dog"], "kind": "trait", "action": "keep", "evidence": [ids["dog_said"]]},
        {"id": ids["kickoff"], "kind": "event", "action": "retire",
         "evidence": [ids["kickoff_said"]], "reason": "한 번 있었던 일"},
        {"id": ids["flight"], "kind": "state", "action": "expire", "ended": "2026-11-22"},
        entities=[
            {"action": "rekind", "name": "Kiwi", "kind": "pet", "evidence": [ids["dog_said"]]},
            {"action": "rekind", "name": "UJET", "kind": "organization",
             "evidence": [ids["ujet_said"]]},
            {"action": "merge", "name": "UJET.cx", "into": "UJET"},
        ],
    )


# --- reading the plan costs nothing ------------------------------------------


async def test_dry_run_changes_nothing(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    ids = await a_sheet_worth_cleaning(store, curated, notes)
    before = snapshot(data_dir, store)
    gateway, provider = gateway_for(the_cleanup(ids))

    plan = await plan_review(data_dir, store, gateway, now=NOW)
    text = format_plan(plan)

    assert snapshot(data_dir, store) == before
    assert not store.conn.in_transaction
    # The proposing call, then one for the words it cited.
    assert len(provider.calls) == 2
    # ...and the plan is not empty: it would have done all of this.
    assert plan.labels["noise"] == 1
    assert {(p.action, p.fact_id) for p in plan.facts} >= {
        ("expire", ids["flight"]), ("retire", ids["kickoff"]), ("rekind", ids["dog"]),
    }
    assert ("UJET.cx", "UJET") in plan.entities
    for word in ("도쿄행 비행기", "킥오프", "Kiwi", "UJET.cx", "--apply"):
        assert word in text
    # The ending that rests on the model alone is under its own heading and
    # says so; the flight, which rests on a date, is not under it.
    events = text.split("한 번 있었던 일이라 빼는 사실")[1].split("###")[0]
    assert "모델의 분류에만" in events and "킥오프" in events and "도쿄행" not in events


async def test_the_model_is_shown_candidates_found_by_search_and_no_set_aside_row(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    ids = await a_sheet_worth_cleaning(store, curated, notes)
    gateway, provider = gateway_for(the_cleanup(ids))
    await plan_review(data_dir, store, gateway, now=NOW)

    request = json.loads(provider.calls[0][1].content)
    by_id = {item["id"]: item for item in request["facts"]}
    assert ids["dog_said"] in [c["id"] for c in by_id[ids["dog"]]["candidates"]]
    assert ids["kickoff_said"] in [c["id"] for c in by_id[ids["kickoff"]]["candidates"]]
    # The row the backfill is about to set aside is not offered as anyone's words.
    assert "Спасибо" not in provider.calls[0][1].content


# --- applying it -------------------------------------------------------------


async def test_apply_expires_past_flight_and_curates_out_event(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    ids = await a_sheet_worth_cleaning(store, curated, notes)
    gateway, _ = gateway_for(the_cleanup(ids))
    plan = await plan_review(data_dir, store, gateway, now=NOW)
    outcome = await apply_review(plan, data_dir, store, curated, notes, now=NOW)

    assert outcome.failed == []
    flight = store.entry_by_id(ids["flight"])
    assert (flight["status"], flight["status_by"]) == ("expired", "review")
    assert "2026-11-22" in flight["status_reason"]
    kickoff = store.entry_by_id(ids["kickoff"])
    assert (kickoff["status"], kickoff["status_by"]) == ("retired", "review")
    assert kickoff["status_reason"].startswith("event")
    assert json.loads(kickoff["evidence"]) == [ids["kickoff_said"]]

    # The fact that stays now knows what it rests on and when it was said.
    dog = store.entry_by_id(ids["dog"])
    assert (dog["status"], dog["kind"]) == ("active", "trait")
    assert json.loads(dog["evidence"]) == [ids["dog_said"]]
    assert dog["last_confirmed_at"] is not None

    now_part, history = core_path(data_dir).read_text(encoding="utf-8").split("## 이력")
    assert "Kiwi" in now_part and "도쿄행" not in now_part and "킥오프" not in now_part
    assert "도쿄행" in history and "킥오프" in history
    assert "도쿄행" not in profile_path(data_dir).read_text(encoding="utf-8")
    assert store.count_messages_by_quality()["noise"] == 1
    assert "도쿄행" in artifact_path(data_dir, NOW).read_text(encoding="utf-8")


async def test_apply_merges_ujet_duplicates(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    ids = await a_sheet_worth_cleaning(store, curated, notes)
    gateway, _ = gateway_for(the_cleanup(ids))
    plan = await plan_review(
        data_dir, store, gateway, now=NOW, owner_names=("대현",), assistant_names=("벨라",)
    )

    # 'company' is normalised by code, 'project' re-kinded on the owner's words,
    # and only then are the two the same kind of thing.
    assert ("UJET.cx", "organization") in [(n, k) for n, k, _ in plan.entity_kinds]
    assert ("UJET", "organization") in [(n, k) for n, k, _ in plan.entity_kinds]
    assert store.entity_by_name("UJET.cx")["merged_into"] is None

    outcome = await apply_review(plan, data_dir, store, curated, notes, now=NOW)
    assert outcome.failed == []
    assert store.entity_winner("UJET.cx")["name"] == "UJET"
    assert store.entity_by_name("UJET")["kind"] == "organization"
    # "키위" is not "Kiwi" - but the message is what the fact naming Kiwi rests on.
    assert store.entity_by_name("Kiwi")["kind"] == "pet"
    assert "merged into [[UJET]]" in (
        data_dir / "memory/entities/UJET.cx.md"
    ).read_text(encoding="utf-8")


async def test_the_review_is_not_capped_at_five(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    many = MAX_REMOVALS_PER_RUN + 2
    facts = [
        await legacy(curated, f"2026년 11월 {day}일에 약속 {day}번이 있다.")
        for day in range(1, many + 1)
    ]
    gateway, _ = gateway_for(
        reply(*(
            {"id": fact_id, "kind": "state", "action": "expire", "ended": f"2026-11-{day:02d}"}
            for day, fact_id in enumerate(facts, start=1)
        ))
    )
    plan = await plan_review(data_dir, store, gateway, now=NOW)
    await apply_review(plan, data_dir, store, curated, notes, now=NOW)
    assert [status(store, fact_id) for fact_id in facts] == ["expired"] * many


async def test_a_failed_rekind_refuses_the_merge_that_depended_on_it(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The merge was planned against the kinds the plan's own re-kinds would
    leave. If one of them does not land, the two rows are still a project and
    an organization - and a merge has no undo."""
    import sqlite3

    ids = await a_sheet_worth_cleaning(store, curated, notes)
    gateway, _ = gateway_for(the_cleanup(ids))
    plan = await plan_review(data_dir, store, gateway, now=NOW)
    assert ("UJET.cx", "UJET") in plan.entities

    real = store.set_entity_kind

    def locked(entity_id: int, kind: str) -> None:
        if entity_id == store.entity_by_name("UJET")["id"]:
            raise sqlite3.OperationalError("database is locked")
        real(entity_id, kind)

    monkeypatch.setattr(store, "set_entity_kind", locked)
    outcome = await apply_review(plan, data_dir, store, curated, notes, now=NOW)

    assert any("종류 변경 UJET:" in line and "locked" in line for line in outcome.failed)
    assert any("병합 UJET.cx → UJET" in line and "not merged" in line for line in outcome.failed)
    assert store.entity_by_name("UJET.cx")["merged_into"] is None
    assert store.entity_by_name("UJET")["kind"] == "project"
    assert "merged into" not in (data_dir / "memory/entities/UJET.cx.md").read_text(
        encoding="utf-8"
    )
    # The rest of the plan still went through, and the record names what did not.
    assert status(store, ids["flight"]) == "expired"
    assert "병합 UJET.cx → UJET" in artifact_path(data_dir, NOW).read_text(
        encoding="utf-8"
    ).split("적용하지 못한 것")[1]


async def test_an_entity_that_changed_since_the_plan_refuses_the_whole_plan(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    ids = await a_sheet_worth_cleaning(store, curated, notes)
    gateway, _ = gateway_for(the_cleanup(ids))
    plan = await plan_review(data_dir, store, gateway, now=NOW)
    save_plan(data_dir, plan)
    loaded = load_plan(data_dir)
    assert loaded is not None and loaded.entity_state["UJET"] == ("project", None)

    # Something else re-kinds one side between the read and the apply.
    store.set_entity_kind(store.entity_by_name("UJET")["id"], "person")
    outcome = await apply_review(loaded, data_dir, store, curated, notes, now=NOW)

    assert outcome.applied == 0 and outcome.artifact is None
    assert any("엔티티 UJET" in line for line in outcome.failed)
    assert store.entity_by_name("UJET.cx")["merged_into"] is None
    assert status(store, ids["flight"]) == "active"


async def test_calling_a_fact_an_event_does_not_remove_it_unless_asked(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    went = said(store, "오늘은 호반건설 킥오프 미팅을 다녀왔어")
    fact_id = await legacy(curated, "호반건설 킥오프 미팅에 참석했다.")
    gateway, _ = gateway_for(
        reply({"id": fact_id, "kind": "event", "action": "keep", "evidence": [went]})
    )
    plan = await plan_review(data_dir, store, gateway, now=NOW)

    assert [(p.action, p.fact_id) for p in plan.facts] == [("confirm", fact_id)]
    await apply_review(plan, data_dir, store, curated, notes, now=NOW)
    row = store.entry_by_id(fact_id)
    assert (row["status"], row["kind"]) == ("active", None)


# --- what the plan refuses ---------------------------------------------------


async def test_unsupported_fact_is_flagged_not_retired(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    elsewhere = said(store, "점심은 김치찌개 먹었어")
    orphan = await legacy(curated, "사무실은 강남역 5번 출구 근처이다.")
    gateway, _ = gateway_for(
        # Cites words that were never shown for this fact's claim to rest on,
        # and asks for it to go anyway.
        reply({"id": orphan, "kind": "trait", "action": "retire",
               "evidence": [elsewhere + 999], "reason": "근거 없음"})
    )
    plan = await plan_review(data_dir, store, gateway, now=NOW)

    assert plan.unsupported == [orphan]
    assert [p for p in plan.facts if p.fact_id == orphan] == []
    assert sorted(p.action for p, _ in plan.rejected) == ["rekind", "retire"]
    assert f"#{orphan}" in format_plan(plan).split("근거를 찾지 못한 사실")[1]

    await apply_review(plan, data_dir, store, curated, notes, now=NOW)
    row = store.entry_by_id(orphan)
    assert (row["status"], row["kind"], row["evidence"]) == ("active", None, "[]")


async def test_an_unsupported_fact_is_not_made_a_state_either(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    """`state` costs nothing to give - except that it starts the weekly pass's
    45-day clock, which a fact with no kind is exempt from."""
    orphan = await legacy(curated, "사무실은 강남역 5번 출구 근처이다.")
    gateway, _ = gateway_for(reply({"id": orphan, "kind": "state", "action": "keep"}))
    plan = await plan_review(data_dir, store, gateway, now=NOW)

    assert plan.unsupported == [orphan] and plan.facts == []
    assert [(p.action, p.kind) for p, _ in plan.rejected] == [("rekind", "state")]
    await apply_review(plan, data_dir, store, curated, notes, now=NOW)
    assert store.entry_by_id(orphan)["kind"] is None


@pytest.mark.parametrize(
    ("body", "ended", "why"),
    [
        # A date the fact never states.
        ("이직을 준비 중이다.", "2026-11-22", "not a date"),
        # Stated, but still ahead.
        ("2027년 3월 5일에 도쿄행 비행기 일정이 있다.", "2027-03-05", "not past"),
        ("2026년 11월 22일에 도쿄행 비행기 일정이 있다.", "11월 22일", "not a date"),
    ],
)
async def test_a_dated_end_must_be_stated_and_past(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes,
    body: str, ended: str, why: str,
) -> None:
    fact_id = await legacy(curated, body, when=datetime(2026, 11, 4, tzinfo=UTC))
    gateway, _ = gateway_for(
        reply({"id": fact_id, "kind": "state", "action": "expire", "ended": ended})
    )
    plan = await plan_review(data_dir, store, gateway, now=NOW)

    assert [p for p in plan.facts if p.action == "expire"] == []
    assert any(p.action == "expire" and why in reason for p, reason in plan.rejected)
    await apply_review(plan, data_dir, store, curated, notes, now=NOW)
    assert status(store, fact_id) == "active"


async def test_a_fact_is_not_ended_by_the_words_it_was_learned_from(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    """Task 9's guarantee, unchanged here: `retire` and `expire` need something
    the owner said this week that the fact does not already rest on - and
    evidence the review has just found for a fact is what it rests on."""
    # Both inside the week: without the rule, the message would count as new.
    learned = said(store, "내 이름은 대현이야", when=NOW - timedelta(days=2))
    name = await legacy(curated, "이름은 대현이다.", when=NOW - timedelta(days=1))
    gateway, _ = gateway_for(
        reply({"id": name, "kind": "trait", "action": "expire", "evidence": [learned]})
    )
    plan = await plan_review(data_dir, store, gateway, now=NOW)

    assert [(p.action, p.fact_id) for p in plan.facts] == [
        ("confirm", name), ("rekind", name),
    ]
    assert [p.action for p, _ in plan.rejected] == ["expire"]


async def test_a_duplicate_merges_into_the_fuller_fact(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    job = said(store, "나는 9년차 개발자야, 이름은 김대현이고")
    short = await legacy(curated, "사용자는 개발자이다.")
    full = await legacy(curated, "이름은 김대현이며 9년차 개발자이다.")
    gateway, _ = gateway_for(
        reply(
            {"id": short, "kind": "trait", "action": "merge", "target": full, "evidence": [job]},
            {"id": full, "kind": "trait", "action": "keep", "evidence": [job]},
        )
    )
    plan = await plan_review(data_dir, store, gateway, now=NOW)
    await apply_review(plan, data_dir, store, curated, notes, now=NOW)

    row = store.entry_by_id(short)
    assert (row["status"], row["superseded_by"], row["status_by"]) == ("retired", full, "review")
    assert row["status_reason"].startswith("duplicate")
    assert status(store, full) == "active"


@pytest.mark.parametrize(
    "text",
    [
        "죄송하지만 도와드릴 수 없습니다",
        json.dumps({"facts": []}),
        json.dumps({"facts": [{"id": 999, "action": "keep"}]}),
    ],
)
async def test_a_reply_that_does_not_rule_on_every_fact_plans_no_fact_change(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes, text: str
) -> None:
    fact_id = await legacy(curated, "이름은 대현이다.")
    said(store, "Спасибо за просмотр", voice=True)
    gateway, _ = gateway_for(text)
    plan = await plan_review(data_dir, store, gateway, now=NOW)

    assert plan.status == "unparseable"
    assert plan.facts == [] and plan.unsupported == []
    assert plan.labels["noise"] == 1  # what needs no model is still planned
    await apply_review(plan, data_dir, store, curated, notes, now=NOW)
    assert status(store, fact_id) == "active"


async def test_a_provider_that_cannot_be_reached_still_leaves_the_part_code_decides(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    await legacy(curated, "이름은 대현이다.")
    await notes.note("대현", "개발자", kind="person", now=NOW)
    gateway, _ = gateway_for("", fail=True)
    plan = await plan_review(data_dir, store, gateway, now=NOW, owner_names=("대현 님",))

    assert plan.status == "unavailable"
    assert plan.facts == []
    assert [(n, k) for n, k, _ in plan.entity_kinds] == [("대현", "self")]
    assert "모델" in format_plan(plan)


# --- the cited words have to say it (final review, C1) ------------------------


async def test_a_candidate_that_only_shares_a_word_is_not_evidence(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    """The live run's #79 / #5: the search offers a row of the owner's because
    it shares a word with the fact, the model cites it, and the fact was to
    become a trait on it. Being offered is not saying it."""
    elsewhere = said(store, "개발자 컨퍼런스 표 예매했어")
    job = await legacy(curated, "풀스택 개발자이다.")
    learned = said(store, "키위는 두 살 빠삐용 강아지야")
    dog = await legacy(curated, "두 살 된 빠삐용 강아지 키위를 키우고 있다.")
    gateway, provider = gateway_for(
        reply(
            {"id": job, "kind": "trait", "action": "keep", "evidence": [elsewhere]},
            {"id": dog, "kind": "trait", "action": "keep", "evidence": [learned]},
        ),
        verdict=lambda item: "unsupported" if "컨퍼런스" in item["said"][0] else "supported",
    )
    plan = await plan_review(data_dir, store, gateway, now=NOW)

    assert {item["fact"]: item["said"] for item in provider.asked} == {
        "풀스택 개발자이다.": ["개발자 컨퍼런스 표 예매했어"],
        "두 살 된 빠삐용 강아지 키위를 키우고 있다.": ["키위는 두 살 빠삐용 강아지야"],
    }
    # Flagged and left exactly as it is; the honest one goes through.
    assert plan.unsupported == [job]
    assert [(p.action, p.fact_id) for p in plan.facts] == [("confirm", dog), ("rekind", dog)]
    assert [(p.action, p.fact_id) for p, _ in plan.rejected] == [("rekind", job)]

    await apply_review(plan, data_dir, store, curated, notes, now=NOW)
    row = store.entry_by_id(job)
    assert (row["kind"], row["evidence"], row["last_confirmed_at"]) == (None, "[]", None)
    assert store.entry_by_id(dog)["kind"] == "trait"


async def test_a_removal_is_refused_when_the_words_do_not_say_it_ended(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    name = await legacy(curated, "이름은 대현이다.")
    job = await legacy(curated, "이직을 준비 중이다.")
    lunch = said(store, "오늘 점심 뭐 먹지", when=NOW - timedelta(days=1))
    done = said(store, "이직 준비 끝났어, 다음 달부터 출근해", when=NOW - timedelta(days=2))
    gateway, provider = gateway_for(
        reply(
            {"id": name, "kind": "trait", "action": "retire", "evidence": [lunch]},
            {"id": job, "kind": "state", "action": "expire", "evidence": [done]},
        ),
        verdict=lambda item: "unsupported" if "점심" in item["said"][0] else "supported",
    )
    plan = await plan_review(data_dir, store, gateway, now=NOW)

    assert [item["fact"] for item in provider.asked] == [
        "다음은 사실이 아니다 (틀렸거나 다른 것으로 바뀌었다): 이름은 대현이다.",
        "다음은 이제 끝났다 (더는 참이 아니다): 이직을 준비 중이다.",
    ]
    assert [(p.action, p.fact_id) for p in plan.facts] == [("expire", job)]
    assert ("retire", "the cited words do not say this") in [
        (p.action, why) for p, why in plan.rejected
    ]
    await apply_review(plan, data_dir, store, curated, notes, now=NOW)
    assert (status(store, name), status(store, job)) == ("active", "expired")


async def test_a_verifier_that_cannot_be_reached_leaves_the_part_code_decides(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    ids = await a_sheet_worth_cleaning(store, curated, notes)
    gateway, provider = gateway_for(the_cleanup(ids), verify_fail=True)
    plan = await plan_review(data_dir, store, gateway, now=NOW)

    assert plan.status == "unavailable" and len(provider.calls) == 2
    assert plan.facts == [] and plan.entities == []
    # What code decides alone is still there.
    assert plan.labels["noise"] == 1
    assert ("UJET.cx", "organization") in [(n, k) for n, k, _ in plan.entity_kinds]
    assert "검증" in format_plan(plan)


async def test_a_verifier_that_cannot_be_read_leaves_every_cited_fact_flagged(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    learned = said(store, "키위는 두 살 빠삐용 강아지야")
    dog = await legacy(curated, "두 살 된 빠삐용 강아지 키위를 키우고 있다.")
    flight = await legacy(
        curated,
        "2026년 11월 22일 10시 20분에 도쿄행 비행기(TW 243) 일정이 있다.",
        when=datetime(2026, 11, 4, 19, 0, tzinfo=UTC),
    )
    gateway, _ = gateway_for(
        reply(
            {"id": dog, "kind": "trait", "action": "keep", "evidence": [learned]},
            {"id": flight, "kind": "state", "action": "expire", "ended": "2026-11-22"},
        ),
        verify_text="잘 모르겠어요",
    )
    plan = await plan_review(data_dir, store, gateway, now=NOW)

    assert plan.status == "ok"
    assert dog in plan.unsupported
    assert [(p.action, p.fact_id) for p, _ in plan.rejected] == [("rekind", dog)]
    # The dated end rests on the fact's own body, which no verdict was owed on.
    assert [(p.action, p.fact_id) for p in plan.facts] == [("expire", flight)]
    assert f"not verified, not applied: confirm #{dog}" in plan.problems


# --- entities ----------------------------------------------------------------


async def test_the_owner_and_the_assistant_are_named_by_settings_not_by_the_model(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    await legacy(curated, "이름은 대현이다.")
    await notes.note("김대현", "개발자", kind="person", now=NOW)
    await notes.note("벨라", "AI 비서", now=NOW)
    await notes.note("민수", "대학 동기", kind="person", now=NOW)
    gateway, _ = gateway_for(
        reply(
            {"id": 1, "kind": "trait", "action": "keep"},
            entities=[{"action": "rekind", "name": "민수", "kind": "self"}],
        )
    )
    plan = await plan_review(
        data_dir, store, gateway, now=NOW,
        owner_names=("김대현", "대현 님"), assistant_names=("벨라",),
    )
    await apply_review(plan, data_dir, store, curated, notes, now=NOW)

    assert store.entity_by_name("김대현")["kind"] == "self"
    assert store.entity_by_name("벨라")["kind"] == "assistant"
    assert store.entity_by_name("민수")["kind"] == "person"


async def test_an_entity_only_overheard_is_flagged_and_kept(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    await legacy(curated, "이름은 대현이다.")
    await notes.note("농진청", "컨소시엄 이야기가 나왔다", kind="organization", now=NOW)
    await notes.note("ReadyTalk", "운영 중인 서비스", kind="project", now=NOW)
    said(store, "ReadyTalk 전환율이 고민이야")
    overheard = said(store, "농진청 과제는 컨소시엄으로 들어가는 거죠", voice=True)
    store.set_message_quality(overheard, "ambient", "meeting_session", by="classifier")
    gateway, _ = gateway_for(reply({"id": 1, "kind": "trait", "action": "keep"}))
    plan = await plan_review(data_dir, store, gateway, now=NOW)

    assert plan.flagged_entities == ["농진청"]
    await apply_review(plan, data_dir, store, curated, notes, now=NOW)
    assert store.entity_by_name("농진청")["merged_into"] is None
    assert (data_dir / "memory/entities/농진청.md").exists()


@pytest.mark.parametrize(
    ("loser", "winner", "kinds"),
    [
        ("민지", "민수", ("person", "person")),      # two people
        ("현우네 회사", "현우", (None, None)),        # nothing says what either is
        ("서연 님", "서연", ("person", "organization")),
    ],
)
async def test_entity_merges_keep_task_nines_rule(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes,
    loser: str, winner: str, kinds: tuple[str | None, str | None],
) -> None:
    await legacy(curated, "이름은 대현이다.")
    await notes.note(loser, "메모", kind=kinds[0], now=NOW)
    await notes.note(winner, "메모", kind=kinds[1], now=NOW)
    gateway, _ = gateway_for(
        reply(
            {"id": 1, "kind": "trait", "action": "keep"},
            entities=[{"action": "merge", "name": loser, "into": winner}],
        )
    )
    plan = await plan_review(data_dir, store, gateway, now=NOW)
    assert plan.entities == []
    assert len(plan.entity_rejected) == 1


# --- the plan that is applied is the plan that was read ----------------------


async def test_a_saved_plan_round_trips_and_is_refused_once_the_sheet_moved(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    ids = await a_sheet_worth_cleaning(store, curated, notes)
    gateway, _ = gateway_for(the_cleanup(ids))
    plan = await plan_review(data_dir, store, gateway, now=NOW)
    save_plan(data_dir, plan)
    loaded = load_plan(data_dir)

    assert isinstance(loaded, ReviewPlan)
    assert loaded == plan
    assert format_plan(loaded) == format_plan(plan)

    # The owner corrects the flight in conversation before applying.
    await curated.set_status(ids["flight"], "retired", reason="틀림", by="owner", now=NOW)
    outcome = await apply_review(loaded, data_dir, store, curated, notes, now=NOW)

    assert outcome.applied == 0
    assert any("다시" in line for line in outcome.failed)
    assert status(store, ids["kickoff"]) == "active"
    assert store.count_messages_by_quality()["noise"] == 0


def test_no_plan_is_no_plan(data_dir: Path) -> None:
    assert load_plan(data_dir) is None
    plan_path(data_dir).parent.mkdir(parents=True)
    plan_path(data_dir).write_text("{not json", encoding="utf-8")
    assert load_plan(data_dir) is None


# --- the command -------------------------------------------------------------


def _settings(tmp_path: Path) -> Any:
    from daemon.config import Settings

    return Settings(
        _env_file=None, provider="ollama", data_dir=tmp_path, owner_name="대현",
        wake_aliases="벨라",
    )


async def test_the_command_prints_first_and_applies_only_what_it_printed(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from daemon import app, cli

    ids = await a_sheet_worth_cleaning(store, curated, notes)
    # A different answer the second time: `--apply` must not ask again.
    gateway, provider = gateway_for("", replies=[the_cleanup(ids), "다른 답"])

    async def build(settings: Any) -> Any:
        async def close() -> None:
            return None

        return (store, gateway, curated, notes), close

    monkeypatch.setattr(app, "build_memory_review", build)
    settings = _settings(data_dir)

    # Nothing to apply before anything was read.
    assert await cli._memory_review(settings, apply=True) == cli.USAGE
    assert "daemon memory review" in capsys.readouterr().err

    before = snapshot(data_dir, store)
    assert await cli._memory_review(settings, apply=False) == cli.OK
    printed = capsys.readouterr().out
    assert "도쿄행 비행기" in printed and "--apply" in printed
    after = snapshot(data_dir, store)
    assert after[0] == before[0]
    assert set(after[1]) - set(before[1]) == {"memory/review/plan.json"}
    assert status(store, ids["flight"]) == "active"
    asked = len(provider.calls)

    assert await cli._memory_review(settings, apply=True) == cli.OK
    assert len(provider.calls) == asked == 2
    assert status(store, ids["flight"]) == "expired"
    assert not plan_path(data_dir).exists()
    assert "memory/review/" in capsys.readouterr().out


async def test_a_partial_apply_says_the_rest_needs_a_new_plan(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import sqlite3

    from daemon import app, cli

    ids = await a_sheet_worth_cleaning(store, curated, notes)
    gateway, _ = gateway_for(the_cleanup(ids))

    async def build(settings: Any) -> Any:
        async def close() -> None:
            return None

        return (store, gateway, curated, notes), close

    def locked(entity_id: int, kind: str) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(app, "build_memory_review", build)
    settings = _settings(data_dir)
    assert await cli._memory_review(settings, apply=False) == cli.OK
    capsys.readouterr()
    monkeypatch.setattr(store, "set_entity_kind", locked)

    assert await cli._memory_review(settings, apply=True) == cli.PROBLEM
    out = capsys.readouterr().out
    assert "did not apply" in out and "daemon memory review" in out.split("did not apply")[1]
    # Kept: a retry must be the plan the owner read, not a new model answer.
    assert plan_path(data_dir).exists()
    assert load_plan(data_dir) is not None


def test_the_parser_knows_the_command_and_defaults_to_showing() -> None:
    from daemon.cli import build_parser

    args = build_parser().parse_args(["memory", "review"])
    assert (args.command, args.memory_command, args.apply) == ("memory", "review", False)
    assert build_parser().parse_args(["memory", "review", "--apply"]).apply is True


async def test_the_assembled_review_is_the_real_one(tmp_path: Path) -> None:
    from daemon.app import build_memory_review

    (store, gateway, curated, notes), close = await build_memory_review(_settings(tmp_path))
    try:
        assert isinstance(store, Store) and isinstance(gateway, LLMGateway)
        assert isinstance(curated, CuratedMemory) and isinstance(notes, EntityNotes)
    finally:
        await close()

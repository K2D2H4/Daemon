"""The weekly consolidation pass and the profile view it generates.

The model is a fake, so what is under test is everything the code does with a
reply it does not trust: what it shows, what a proposal has to cite before it is
applied, what the cap leaves for next week, and what a reply that cannot be read
costs - which has to be nothing.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from conftest import DoubtingModel

from daemon.clock import parse_iso
from daemon.config import Route
from daemon.llm.gateway import LLMGateway
from daemon.memory import consolidation as cons
from daemon.memory.base import LoggedMessage
from daemon.memory.consolidation import (
    MAX_ENTITY_MERGES_PER_RUN,
    MAX_REMOVALS_PER_RUN,
    STATE_STALE_DAYS,
    Consolidation,
    render_profile,
)
from daemon.memory.curated import CuratedMemory, core_path
from daemon.memory.entities import EntityNotes
from daemon.memory.store import Store
from daemon.tasks import Task

pytestmark = pytest.mark.usefixtures("seoul")

NOW = datetime(2026, 12, 28, 20, 30, tzinfo=UTC)
"""Tuesday 05:30 in Seoul; the week's marker is Monday 2026-12-28."""
WEEK = "2026-12-28"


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
    days_ago: float = 1,
    role: str = "user",
    origin: str | None = None,
    quality: str = "ok",
    kind: str = "interactive",
) -> int:
    ts = NOW - timedelta(days=days_ago)
    return store.insert_message(
        LoggedMessage(
            ts=ts,
            role=role,  # type: ignore[arg-type]
            content=content,
            origin=origin or ("owner" if role == "user" else "agent"),  # type: ignore[arg-type]
            session_kind=kind,  # type: ignore[arg-type]
            modality="text",
            channel="telegram",
            sender_id="42",
        ),
        log_file=f"memory/log/{ts:%Y-%m-%d}.md",
        quality=quality,
    )


async def fact(
    curated: CuratedMemory,
    body: str,
    *,
    kind: str | None = "state",
    days_ago: float | None = 100,
    evidence: tuple[int, ...] = (),
    importance: int = 5,
    key: str | None = None,
) -> int:
    return await curated.add(
        body,
        kind=kind,  # type: ignore[arg-type]
        importance=importance,
        supersession_key=key,
        observed_at=None if days_ago is None else NOW - timedelta(days=days_ago),
        evidence=evidence,
        now=NOW - timedelta(days=days_ago or 0),
    )


def reply(*facts: dict[str, Any], entities: list[dict[str, Any]] | None = None) -> str:
    body: dict[str, Any] = {"facts": list(facts)}
    if entities is not None:
        body["entities"] = entities
    return json.dumps(body, ensure_ascii=False)


def pass_for(
    data_dir: Path,
    store: Store,
    curated: CuratedMemory,
    notes: EntityNotes,
    text: str,
    **kwargs: Any,
) -> tuple[Consolidation, DoubtingModel]:
    provider = DoubtingModel(text, **kwargs)
    gateway = LLMGateway({provider.name: provider}, {Task.REFLECTION: Route(provider.name, "m")})
    return Consolidation(data_dir, store, gateway, curated, notes), provider


def status(store: Store, fact_id: int) -> str:
    return store.entry_by_id(fact_id)["status"]


# --- what the model is shown ------------------------------------------------


async def test_one_call_sees_every_fact_and_only_the_owners_week(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    cited = said(store, "이직 준비하고 있어", days_ago=90)
    job = await fact(curated, "이직을 준비 중이다", evidence=(cited,))
    name = await fact(curated, "이름은 대현이다", kind="trait")
    recent = said(store, "나 다음 달부터 새 회사 출근해", days_ago=2)
    said(store, "축하해요!", days_ago=2, role="assistant")
    said(store, "회의록 3번 안건으로 넘어가죠", days_ago=2, quality="ambient")
    said(store, "Give me a lap", days_ago=3, quality="noise")
    said(store, "오늘 뭐 먹지 물어봤다", days_ago=1, kind="proactive")
    said(store, "작년 여름에는 부산에 살았어", days_ago=8)

    run, provider = pass_for(
        data_dir, store, curated, notes,
        reply({"id": job, "action": "keep"}, {"id": name, "action": "keep"}),
    )
    await run.run(NOW)

    assert len(provider.calls) == 1
    shown = json.loads(provider.calls[0][-1].content)
    assert {item["id"] for item in shown["facts"]} == {job, name}
    by_id = {item["id"]: item for item in shown["facts"]}
    assert by_id[job]["kind"] == "state"
    assert by_id[job]["evidence"] == [{"id": cited, "said": "이직 준비하고 있어"}]
    assert by_id[job]["last_confirmed"] is not None
    # The week is the owner's own words to the daemon and nothing else: not the
    # reply, not a meeting the microphone overheard, not noise, not the daemon
    # speaking first, and not something from before the window.
    assert [(item["id"], item["said"]) for item in shown["recent"]] == [
        (recent, "나 다음 달부터 새 회사 출근해")
    ]


# --- the cap (Review Focus 5) -----------------------------------------------


async def test_cap_defers_the_sixth_removal(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    # Six stale states, each older than the last one made. The newest-confirmed
    # is the one that waits.
    ids = [
        await fact(curated, f"진행 중인 일 {index}", days_ago=200 - index * 10)
        for index in range(MAX_REMOVALS_PER_RUN + 1)
    ]
    # Proposed newest first, so the order applied is the code's and not the reply's.
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(*({"id": i, "action": "expire", "reason": "오래됨"} for i in reversed(ids))),
    )
    result = await run.run(NOW)

    assert [p.fact_id for p in result.applied] == ids[:MAX_REMOVALS_PER_RUN]
    assert [p.fact_id for p in result.deferred] == [ids[-1]]
    assert result.rejected == []
    assert [status(store, i) for i in ids] == ["expired"] * MAX_REMOVALS_PER_RUN + ["active"]
    assert store.count_entries() == 1
    # Announced: every row says what moved it, and the file moved before the mirror.
    assert {store.entry_by_id(i)["status_by"] for i in ids[:-1]} == {"consolidation"}
    core = core_path(data_dir).read_text(encoding="utf-8")
    now_section, history = core.split("## 이력")
    assert f"진행 중인 일 {MAX_REMOVALS_PER_RUN}" in now_section
    assert all(f"진행 중인 일 {index} " in history for index in range(MAX_REMOVALS_PER_RUN))


async def test_the_cap_counts_retire_expire_and_merge_together(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    word = said(store, "그거 다 옛날 얘기야, 정리해", days_ago=1)
    keep = await fact(curated, "이름은 대현이다", kind="trait")
    stale = [await fact(curated, f"상태 {index}", days_ago=300 - index) for index in range(3)]
    retire = [await fact(curated, f"틀린 것 {index}", days_ago=50 - index) for index in range(2)]
    dup = await fact(curated, "이름이 대현", days_ago=10)

    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": keep, "action": "keep"},
            *({"id": i, "action": "expire"} for i in stale),
            *({"id": i, "action": "retire", "evidence": [word]} for i in retire),
            {"id": dup, "action": "merge", "target": keep, "evidence": [word]},
        ),
    )
    result = await run.run(NOW)

    assert len(result.applied) == MAX_REMOVALS_PER_RUN
    assert [(p.action, p.fact_id) for p in result.deferred] == [("merge", dup)]
    assert status(store, dup) == "active"


# --- evidence ---------------------------------------------------------------


@pytest.mark.parametrize("citing", ["nothing", "unknown", "assistant", "ambient", "old"])
async def test_retire_without_valid_evidence_is_rejected(
    citing: str, data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    target = await fact(curated, "연희동에 산다", kind="trait")
    cited = {
        "nothing": [],
        "unknown": [987654],
        "assistant": [said(store, "이사하셨다고 했죠", role="assistant")],
        "ambient": [said(store, "저는 판교로 이사했습니다", quality="ambient")],
        # The owner's, but from before the week and cited by no fact: not shown.
        "old": [said(store, "나 이사했어", days_ago=30)],
    }[citing]
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply({"id": target, "action": "retire", "evidence": cited, "reason": "이사함"}),
    )
    result = await run.run(NOW)

    assert result.applied == []
    assert [(p.action, p.fact_id) for p, _ in result.rejected] == [("retire", target)]
    assert status(store, target) == "active"
    assert "연희동에 산다" in core_path(data_dir).read_text(encoding="utf-8").split("## 이력")[0]


async def test_evidence_since_set_aside_is_neither_shown_nor_citable(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    # The fact's own column still lists a row the door has since labelled as a
    # meeting it overheard. Being on a fact does not make it the owner's.
    overheard = said(store, "저는 판교로 이사했습니다", days_ago=40, quality="ambient")
    home = await fact(curated, "판교에 산다", kind="trait", evidence=(overheard,))
    other = await fact(curated, "연희동에 산다", kind="trait")
    run, provider = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": home, "action": "keep"},
            {"id": other, "action": "retire", "evidence": [overheard], "target": home},
        ),
    )
    result = await run.run(NOW)

    shown = json.loads(provider.calls[0][-1].content)
    assert "판교로 이사" not in json.dumps(shown, ensure_ascii=False)
    assert result.applied == [] and [p.fact_id for p, _ in result.rejected] == [other]
    assert status(store, other) == "active"


async def test_a_fact_cannot_be_ended_by_the_message_it_was_learned_from(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    # Both founding messages are inside the week, so they are shown twice over -
    # in the window and as the fact's evidence. Neither is the owner taking it back.
    named = said(store, "내 이름은 대현이야", days_ago=3)
    name = await fact(curated, "이름은 대현이다", kind="trait", days_ago=3, evidence=(named,))
    studying = said(store, "요즘 토익 공부해", days_ago=2)
    study = await fact(curated, "토익 공부 중이다", days_ago=2, evidence=(studying,))
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": name, "action": "expire", "evidence": [named]},
            {"id": study, "action": "retire", "evidence": [studying]},
        ),
    )
    result = await run.run(NOW)

    assert result.applied == []
    assert sorted(p.fact_id for p, _ in result.rejected) == sorted([name, study])
    assert status(store, name) == status(store, study) == "active"


async def test_another_facts_old_evidence_does_not_end_a_fact_either(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    old = said(store, "망원동으로 이사했어", days_ago=60)
    new = await fact(curated, "망원동에 산다", kind="trait", days_ago=60, evidence=(old,))
    home = await fact(curated, "연희동에 산다", kind="trait", days_ago=300)
    stale = await fact(curated, "이직을 준비 중이다", days_ago=200, evidence=(old,))
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": new, "action": "keep"},
            {"id": home, "action": "retire", "evidence": [old], "target": new},
            # Its own evidence gives it nothing, but it is a stale state anyway -
            # and is recorded as stale, not as something the owner ended.
            {"id": stale, "action": "expire", "evidence": [old]},
        ),
    )
    result = await run.run(NOW)

    assert [(p.fact_id, p.evidence) for p in result.applied] == [(stale, ())]
    assert [p.fact_id for p, _ in result.rejected] == [home]
    assert store.entry_by_id(stale)["status_reason"] == "stale"
    assert status(store, home) == "active"


async def test_retire_on_the_owners_words_is_applied_and_keeps_them(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    old = await fact(curated, "연희동에 산다", kind="trait")
    new = await fact(curated, "망원동에 산다", kind="trait", days_ago=2)
    moved = said(store, "나 지난주에 망원동으로 이사했어", days_ago=2)
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": old, "action": "retire", "evidence": [moved, 31337], "target": new,
             "reason": "이사했다고 말함"},
            {"id": new, "action": "keep"},
        ),
    )
    result = await run.run(NOW)

    assert [(p.action, p.fact_id, p.evidence) for p in result.applied] == [
        ("retire", old, (moved,))
    ]
    row = store.entry_by_id(old)
    assert (row["status"], row["status_by"], row["superseded_by"]) == (
        "retired", "consolidation", new,
    )
    assert "이사했다고 말함" in row["status_reason"]
    assert json.loads(row["evidence"]) == [moved]


async def test_expire_stale_state_without_evidence_allowed_after_45_days(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    stale = await fact(curated, "이직을 준비 중이다", days_ago=STATE_STALE_DAYS + 1)
    fresh = await fact(curated, "토익 공부 중이다", days_ago=STATE_STALE_DAYS - 1)
    trait = await fact(curated, "강아지 이름은 키위다", kind="trait", days_ago=400)
    # A state with no dates at all - a migrated or rebuilt row, re-kinded since.
    # However long ago the row was made, no message ever dated it, so it does
    # not go stale: it ends on the owner's words or not at all.
    undated_old = await fact(curated, "요가를 다닌다", days_ago=None)
    store.conn.execute(
        "UPDATE memory_entries SET created_at = ?, updated_at = ? WHERE id = ?",
        ("2026-06-01T00:00:00Z", "2026-06-01T00:00:00Z", undated_old),
    )
    undated_now = await fact(curated, "수영을 배운다", days_ago=None)
    # No kind is what the whole pre-v10 sheet looks like, the owner's name
    # included. Old is not enough: it has to be classified before it can go stale.
    unclassified = await fact(curated, "이름은 대현이다", kind=None, days_ago=None)
    store.conn.execute(
        "UPDATE memory_entries SET created_at = ?, updated_at = ? WHERE id = ?",
        ("2026-06-01T00:00:00Z", "2026-06-01T00:00:00Z", unclassified),
    )
    store.conn.commit()

    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(*({"id": i, "action": "expire"}
                for i in (stale, fresh, trait, undated_old, undated_now, unclassified))),
    )
    result = await run.run(NOW)

    assert [p.fact_id for p in result.applied] == [stale]
    kept = [fresh, trait, undated_old, undated_now, unclassified]
    assert sorted(p.fact_id for p, _ in result.rejected) == sorted(kept)
    assert status(store, stale) == "expired"
    assert {status(store, i) for i in kept} == {"active"}


async def test_a_fresh_state_or_a_trait_expires_on_the_owners_words(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    fresh = await fact(curated, "토익 공부 중이다", days_ago=5)
    done = said(store, "토익 어제 시험 봤어, 이제 끝", days_ago=1)
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply({"id": fresh, "action": "expire", "evidence": [done]}),
    )
    result = await run.run(NOW)
    assert [p.fact_id for p in result.applied] == [fresh]
    assert status(store, fresh) == "expired"


async def test_a_merge_never_ends_what_the_owner_asked_to_be_saved(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    """Task B review round 3: a pass may confirm the owner's own save, never put
    another row in its place - the weekly pass included."""
    # Spoken: the utterance is attached a minute after the call it asked for.
    asked = said(store, "우리 강아지 이름은 키위야, 기억해 줘", days_ago=10 - 1 / 1440)
    saved = await curated.add(
        "강아지 이름은 키위다", kind="trait", origin="owner", route="remember",
        session_kind="interactive", evidence=(asked,), quote="우리 강아지 이름은 키위야, 기억해 줘",
        observed_at=NOW - timedelta(days=10), now=NOW - timedelta(days=10),
    )
    other = await fact(curated, "강아지 키위를 키운다", kind="trait", days_ago=60)
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": saved, "action": "merge", "target": other, "evidence": [asked]},
            {"id": other, "action": "keep"},
        ),
    )

    result = await run.run(NOW)

    assert status(store, saved) == "active"
    assert result.applied == []
    assert any("already saved by the owner" in why for _p, why in result.rejected), result.rejected


@pytest.mark.parametrize("with_its_words", [False, True])
async def test_a_later_word_of_the_owners_may_retire_their_save(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes, with_its_words: bool
) -> None:
    """Review round 3, I1: immune only from what rests on nothing said after it -
    and citing the save's own words beside the later one changes nothing (round 4)."""
    asked = said(store, "우리 강아지 이름은 키위야, 기억해 줘", days_ago=10)
    saved = await curated.add(
        "강아지 이름은 키위다", kind="trait", origin="owner", route="remember",
        session_kind="interactive", evidence=(asked,), quote="우리 강아지 이름은 키위야, 기억해 줘",
        observed_at=NOW - timedelta(days=10), now=NOW - timedelta(days=10),
    )
    renamed = said(store, "강아지 이름 망고로 바꿨어", days_ago=2)
    other = await fact(curated, "강아지 이름은 망고다", kind="trait", days_ago=2,
                       evidence=(renamed,))
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": saved, "action": "retire", "target": other,
             "evidence": [asked, renamed] if with_its_words else [renamed]},
            {"id": other, "action": "keep"},
        ),
    )

    result = await run.run(NOW)

    assert [(p.action, p.fact_id) for p in result.applied] == [("retire", saved)], result.rejected
    assert status(store, saved) == "retired"


async def test_a_later_word_that_changes_nothing_does_not_retire_the_save(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    """Review round 6, 1: "고마워" said after the save is not what retires it."""
    asked = said(store, "우리 강아지 이름은 키위야, 기억해 줘", days_ago=10)
    saved = await curated.add(
        "강아지 이름은 키위다", kind="trait", origin="owner", route="remember",
        session_kind="interactive", evidence=(asked,), quote="우리 강아지 이름은 키위야, 기억해 줘",
        observed_at=NOW - timedelta(days=10), now=NOW - timedelta(days=10),
    )
    thanks = said(store, "고마워", days_ago=2)
    other = await fact(curated, "강아지 이름은 망고다", kind="trait", days_ago=60)
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": saved, "action": "retire", "target": other, "evidence": [asked, thanks]},
            {"id": other, "action": "keep"},
        ),
    )

    result = await run.run(NOW)

    assert status(store, saved) == "active"
    assert any("already saved by the owner" in why for _p, why in result.rejected), result.rejected


@pytest.mark.parametrize(
    ("saved_body", "line", "later_line", "replaced_by"),
    [
        ("호칭은 대현 님이다", "내 호칭은 대현 님이야, 기억해 줘", "님 빼고 그냥 대현이라고 불러",
         "호칭은 대현이다"),
        ("기상 시간은 세 시 반이다", "나 세 시 반에 일어나, 기억해 줘", "반 빼고 세 시로 바꿔",
         "기상 시간은 세 시다"),
    ],
)
async def test_a_later_word_taking_a_word_out_retires_the_save(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes,
    saved_body: str, line: str, later_line: str, replaced_by: str,
) -> None:
    """Review round 7: a plain word the replacement drops, named with what takes
    it out, is a later word of the owner's - the weekly pass may retire the save."""
    asked = said(store, line, days_ago=10)
    saved = await curated.add(
        saved_body, kind="trait", origin="owner", route="remember",
        session_kind="interactive", evidence=(asked,), quote=line,
        observed_at=NOW - timedelta(days=10), now=NOW - timedelta(days=10),
    )
    later = said(store, later_line, days_ago=2)
    other = await fact(curated, replaced_by, kind="trait", days_ago=2, evidence=(later,))
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": saved, "action": "retire", "target": other, "evidence": [asked, later]},
            {"id": other, "action": "keep"},
        ),
    )

    result = await run.run(NOW)

    assert [(p.action, p.fact_id) for p in result.applied] == [("retire", saved)], result.rejected


async def test_merge_retires_duplicate_pointing_at_winner(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    first = said(store, "우리 강아지 이름은 키위야", days_ago=120)
    again = said(store, "키위 산책 시켜야 돼", days_ago=3)
    loser = await fact(curated, "강아지를 키운다", kind="trait", evidence=(first,))
    winner = await fact(curated, "강아지 키위를 키운다", kind="trait", days_ago=60)
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            # A fact's own stored evidence is shown, so it may be cited.
            {"id": loser, "action": "merge", "target": winner, "evidence": [first, again]},
            {"id": winner, "action": "keep"},
        ),
    )
    result = await run.run(NOW)

    assert [(p.action, p.fact_id, p.target_id) for p in result.applied] == [
        ("merge", loser, winner)
    ]
    row = store.entry_by_id(loser)
    assert (row["status"], row["superseded_by"], row["status_by"]) == (
        "retired", winner, "consolidation",
    )
    assert status(store, winner) == "active"
    history = core_path(data_dir).read_text(encoding="utf-8").split("## 이력")[1]
    assert "강아지를 키운다" in history and f"→ #{winner}" in history


@pytest.mark.parametrize("target", ["missing", "self", "gone", "leaving"])
async def test_merge_into_something_that_is_not_staying_is_rejected(
    target: str, data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    word = said(store, "같은 얘기야", days_ago=1)
    loser = await fact(curated, "강아지를 키운다", kind="trait")
    other = await fact(curated, "강아지 키위를 키운다", kind="trait")
    ended = await fact(curated, "고양이를 키운다", kind="trait")
    await curated.set_status(ended, "retired", reason="r", by="owner", now=NOW)
    into = {"missing": None, "self": loser, "gone": ended, "leaving": other}[target]
    rulings = [
        {"id": loser, "action": "merge", "target": into, "evidence": [word]},
        # In the last case the "winner" is itself proposed for removal: two facts
        # merged into each other would both leave.
        {"id": other, "action": "merge", "target": loser, "evidence": [word]}
        if target == "leaving"
        else {"id": other, "action": "keep"},
    ]
    run, _ = pass_for(data_dir, store, curated, notes, reply(*rulings))
    result = await run.run(NOW)

    assert result.applied == []
    assert status(store, loser) == status(store, other) == "active"


async def test_confirm_needs_a_new_message_from_the_week(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    first = said(store, "이직 준비하고 있어", days_ago=90)
    job = await fact(curated, "이직을 준비 중이다", days_ago=90, evidence=(first,))
    study = await fact(curated, "토익 공부 중이다", days_ago=90, evidence=(first,))
    again = said(store, "이직 준비 아직 하는 중이야, 면접 하나 잡혔어", days_ago=2)
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": job, "action": "confirm", "evidence": [again]},
            # Its own old evidence, re-cited: that is not the owner saying it again.
            {"id": study, "action": "confirm", "evidence": [first]},
        ),
    )
    result = await run.run(NOW)

    assert [p.fact_id for p in result.applied] == [job]
    assert [p.fact_id for p, _ in result.rejected] == [study]
    row = store.entry_by_id(job)
    assert json.loads(row["evidence"]) == [first, again]
    # Confirmed when the owner said it, not when the pass ran.
    assert row["last_confirmed_at"] == store.messages_by_ids([again])[again]["ts"]
    assert store.entry_by_id(study)["last_confirmed_at"] != row["last_confirmed_at"]
    # The stamp a person reads moved with it - the file was rewritten.
    assert "이직을 준비 중이다 — 상태, 12/27 확인" in core_path(data_dir).read_text("utf-8")


async def test_rekind_to_trait_needs_the_owners_words_and_to_state_does_not(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    word = said(store, "내 이름은 대현이야", days_ago=2)
    name = await fact(curated, "이름은 대현이다", kind=None, days_ago=None)
    bare = await fact(curated, "커피를 좋아한다", kind=None, days_ago=None)
    job = await fact(curated, "이직을 준비 중이다", kind="trait")
    odd = await fact(curated, "요가를 다닌다", kind="state")
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": name, "action": "rekind", "kind": "trait", "evidence": [word]},
            {"id": bare, "action": "rekind", "kind": "trait"},
            {"id": job, "action": "rekind", "kind": "state"},
            {"id": odd, "action": "rekind", "kind": "event"},
        ),
    )
    result = await run.run(NOW)

    assert sorted(p.fact_id for p in result.applied) == sorted([name, job])
    assert sorted(p.fact_id for p, _ in result.rejected) == sorted([bare, odd])
    assert store.entry_by_id(name)["kind"] == "trait"
    assert store.entry_by_id(bare)["kind"] is None
    assert store.entry_by_id(job)["kind"] == "state"
    core = core_path(data_dir).read_text(encoding="utf-8")
    assert "이름은 대현이다 — 성향" in core and "이직을 준비 중이다 — 상태" in core


# --- the cited words have to say it (final review, C1) ------------------------


def lunch_is_not_evidence(item: dict[str, Any]) -> str:
    """A verifier that reads: words about lunch support nothing but lunch."""
    return "unsupported" if any("점심" in line for line in item["said"]) else "supported"


async def test_an_unrelated_message_of_the_owners_supports_nothing(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    """The final review's probe. The cited row is the owner's, was shown and is
    new this week - every column check passes - and it is about lunch."""
    job = await fact(curated, "이직을 준비 중이다", days_ago=110)
    coffee = await fact(curated, "커피를 좋아한다", kind=None, days_ago=None)
    name = await fact(curated, "이름은 대현이다", kind="trait", days_ago=200)
    study = await fact(curated, "토익 공부 중이다", days_ago=5)
    yoga = await fact(curated, "요가를 다닌다", days_ago=60)
    lunch = said(store, "오늘 점심 뭐 먹지", days_ago=1)
    still = said(store, "요가 아직 다니고 있어, 이번 주에도 갔어", days_ago=2)
    before = core_path(data_dir).read_text(encoding="utf-8")

    run, provider = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": job, "action": "confirm", "evidence": [lunch]},
            {"id": coffee, "action": "rekind", "kind": "trait", "evidence": [lunch]},
            {"id": name, "action": "retire", "evidence": [lunch]},
            {"id": study, "action": "expire", "evidence": [lunch]},
            # The honest one, in the same reply: the refusal is per proposal.
            {"id": yoga, "action": "confirm", "evidence": [still]},
        ),
        verdict=lunch_is_not_evidence,
    )
    result = await run.run(NOW)

    assert [p.fact_id for p in result.applied] == [yoga]
    assert sorted(p.fact_id for p, _ in result.rejected) == sorted([job, coffee, name, study])
    assert {why for _, why in result.rejected} == {cons.UNVERIFIED}
    row = store.entry_by_id(job)
    # Still dated 110 days ago: the staleness clock was not restarted.
    assert parse_iso(row["last_confirmed_at"]) == NOW - timedelta(days=110)
    assert json.loads(row["evidence"]) == []
    assert store.entry_by_id(coffee)["kind"] is None
    assert {status(store, i) for i in (job, coffee, name, study)} == {"active"}
    assert store.entry_by_id(yoga)["last_confirmed_at"] is not None
    for body in ("이직을 준비 중이다", "커피를 좋아한다", "이름은 대현이다", "토익 공부 중이다"):
        line = next(text for text in before.splitlines() if body in text)
        assert line in core_path(data_dir).read_text(encoding="utf-8")

    # A removal is put to the verifier as the sentence the words would have to
    # say - the fact's ending, not the fact.
    asked = {item["fact"]: item["said"] for item in provider.asked}
    assert asked["다음은 사실이 아니다 (틀렸거나 다른 것으로 바뀌었다): 이름은 대현이다"] == [
        "오늘 점심 뭐 먹지"
    ]
    assert "다음은 이제 끝났다 (더는 참이 아니다): 토익 공부 중이다" in asked
    assert asked["이직을 준비 중이다"] == ["오늘 점심 뭐 먹지"]
    # ...and the refusal is announced with the words, so a person can see why.
    text = result.artifact.read_text(encoding="utf-8")
    assert f"#{lunch} (2026-12-28: 오늘 점심 뭐 먹지)" in text.split("## 받아들이지 않은 것")[1]


async def test_a_merge_needs_the_words_to_say_both_facts(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    word = said(store, "키위는 두 살 빠삐용이야", days_ago=90)
    dog = await fact(curated, "키위는 두 살 빠삐용이다", kind="trait", evidence=(word,))
    job = await fact(curated, "이직을 준비 중이다", kind="state")
    run, provider = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": dog, "action": "keep"},
            {"id": job, "action": "merge", "target": dog, "evidence": [word]},
        ),
        # The words do say the dog. They do not say the job.
        verdict=lambda item: "supported" if "키위" in item["fact"] else "unsupported",
    )
    result = await run.run(NOW)

    assert [item["fact"] for item in provider.asked] == [
        "이직을 준비 중이다", "키위는 두 살 빠삐용이다",
    ]
    assert [(p.action, why) for p, why in result.rejected] == [("merge", cons.UNVERIFIED)]
    assert status(store, job) == "active"


async def test_a_refused_removal_does_not_take_a_slot_from_the_cap(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    lunch = said(store, "오늘 점심 뭐 먹지", days_ago=1)
    # The oldest, so the cap's sort would have put it first.
    wrong = await fact(curated, "이름은 대현이다", kind="trait", days_ago=400)
    stale = [await fact(curated, f"오래된 일 {index}", days_ago=300 - index) for index in range(5)]
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": wrong, "action": "retire", "evidence": [lunch]},
            *({"id": i, "action": "expire"} for i in stale),
        ),
        verdict=lunch_is_not_evidence,
    )
    result = await run.run(NOW)

    assert sorted(p.fact_id for p in result.applied) == sorted(stale)
    assert result.deferred == []
    assert status(store, wrong) == "active"


async def test_a_verifier_that_cannot_be_reached_writes_nothing(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    job = await fact(curated, "이직을 준비 중이다", days_ago=110)
    stale = await fact(curated, "토익 공부 중이다", days_ago=200)
    again = said(store, "이직 준비 아직 하는 중이야", days_ago=2)
    before = core_path(data_dir).read_text(encoding="utf-8")
    text = reply(
        {"id": job, "action": "confirm", "evidence": [again]},
        # Cites nothing, so it could have gone ahead - and must not: applying
        # it and stopping would leave a half-done week with no marker.
        {"id": stale, "action": "expire"},
    )
    run, provider = pass_for(data_dir, store, curated, notes, text, verify_fail=True)
    result = await run.run(NOW)

    assert result.status == "unavailable" and not result.ok
    assert len(provider.calls) == 2
    assert not result.artifact.exists()
    assert not result.artifact.with_suffix(".plan").exists()
    assert not cons.profile_path(data_dir).exists()
    assert core_path(data_dir).read_text(encoding="utf-8") == before
    assert {status(store, job), status(store, stale)} == {"active"}
    assert not store.conn.in_transaction

    # The week was not marked, so the next run does all of it.
    run, _ = pass_for(data_dir, store, curated, notes, text)
    result = await run.run(NOW + timedelta(hours=3))
    assert sorted(p.fact_id for p in result.applied) == sorted([job, stale])


@pytest.mark.parametrize(
    "verify_text",
    [
        "잘 모르겠어요",
        '{"verdicts": [{"i": 1, "verdict": "supported"}]}',
        '{"verdicts": [{"i": 0, "verdict": "아마도"}]}',
    ],
)
async def test_a_verifier_that_cannot_be_read_refuses_only_what_cited_words(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes,
    verify_text: str,
) -> None:
    job = await fact(curated, "이직을 준비 중이다", days_ago=110)
    stale = await fact(curated, "토익 공부 중이다", days_ago=200)
    loose = await fact(curated, "요가를 다닌다", kind="trait")
    again = said(store, "이직 준비 아직 하는 중이야", days_ago=2)
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": job, "action": "confirm", "evidence": [again]},
            {"id": stale, "action": "expire"},
            {"id": loose, "action": "rekind", "kind": "state"},
        ),
        verify_text=verify_text,
    )
    result = await run.run(NOW)

    # The week is marked: the verifier answered, and what never needed its
    # word went ahead.
    assert result.status == "written" and result.artifact.exists()
    assert sorted(p.fact_id for p in result.applied) == sorted([stale, loose])
    assert [(p.fact_id, why) for p, why in result.rejected] == [(job, cons.UNREADABLE)]
    assert parse_iso(store.entry_by_id(job)["last_confirmed_at"]) == NOW - timedelta(days=110)
    assert f"not verified, not applied: confirm #{job}" in result.problems
    assert "## 문제" in result.artifact.read_text(encoding="utf-8")


async def test_the_verifier_is_asked_eight_claims_at_a_time(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    pairs = []
    for index in range(9):
        fact_id = await fact(curated, f"취미 {index}번을 하고 있다", days_ago=60)
        pairs.append((fact_id, said(store, f"취미 {index}번 아직 하고 있어", days_ago=2)))
    run, provider = pass_for(
        data_dir, store, curated, notes,
        reply(*({"id": f, "action": "confirm", "evidence": [m]} for f, m in pairs)),
        # Only the ninth is refused: its verdict has to land on the ninth.
        verdict=lambda item: "unsupported" if "8번" in item["fact"] else "supported",
    )
    result = await run.run(NOW)

    batches = [json.loads(call[-1].content)["facts"] for call in provider.calls[1:]]
    assert [len(batch) for batch in batches] == [8, 1]
    assert [item["i"] for item in batches[1]] == [0]
    assert [p.fact_id for p, _ in result.rejected] == [pairs[8][0]]
    assert sorted(p.fact_id for p in result.applied) == sorted(f for f, _ in pairs[:8])


# --- what the owner brought back, and what nobody ever dated ------------------


async def test_an_owners_restore_is_not_undone_the_next_week(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    from daemon.admin import routes

    # One word, written by the admin and read here.
    assert routes.OWNER_RESTORE == cons.OWNER_RESTORE

    stale = await fact(curated, "이직을 준비 중이다", days_ago=STATE_STALE_DAYS + 30)
    text = reply({"id": stale, "action": "expire"})
    run, _ = pass_for(data_dir, store, curated, notes, text)
    assert [p.fact_id for p in (await run.run(NOW)).applied] == [stale]
    assert status(store, stale) == "expired"

    restored = NOW + timedelta(days=2)
    assert await curated.set_status(
        stale, "active", reason=routes.OWNER_RESTORE, by="owner", now=restored
    )
    # The dates are left alone: no message confirmed anything.
    assert parse_iso(store.entry_by_id(stale)["last_confirmed_at"]) == NOW - timedelta(
        days=STATE_STALE_DAYS + 30
    )

    next_week = NOW + timedelta(days=7)
    run, _ = pass_for(data_dir, store, curated, notes, text)
    result = await run.run(next_week)
    assert result.applied == []
    assert [p.fact_id for p, _ in result.rejected] == [stale]
    assert "5 day(s) ago" in result.rejected[0][1]
    assert status(store, stale) == "active"

    # It is protected for the 45 days, not for ever.
    much_later = restored + timedelta(days=STATE_STALE_DAYS + 7)
    run, _ = pass_for(data_dir, store, curated, notes, text)
    assert [p.fact_id for p in (await run.run(much_later)).applied] == [stale]


async def test_a_fact_no_message_ever_dated_is_not_expired_on_no_words(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    """Every fact the v10 migration carried over: no kind, no dates, made months
    ago. Re-kinding it to `state` needs nobody's word, and used to start a clock
    that ended it a week later."""
    name = await fact(curated, "이름은 대현이다", kind=None, days_ago=None)
    store.conn.execute(
        "UPDATE memory_entries SET created_at = ?, updated_at = ? WHERE id = ?",
        ("2026-08-01T00:00:00Z", "2026-08-01T00:00:00Z", name),
    )
    store.conn.commit()

    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply({"id": name, "action": "rekind", "kind": "state"}),
    )
    assert [p.action for p in (await run.run(NOW)).applied] == ["rekind"]

    run, _ = pass_for(data_dir, store, curated, notes, reply({"id": name, "action": "expire"}))
    result = await run.run(NOW + timedelta(days=7))
    assert result.applied == []
    assert "no message has ever dated this fact" in result.rejected[0][1]
    assert status(store, name) == "active"

    # The owner's words still end it.
    over = said(store, "나 개명했어, 이제 대현 아니야", days_ago=-13)
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply({"id": name, "action": "expire", "evidence": [over]}),
    )
    result = await run.run(NOW + timedelta(days=14))
    assert [p.fact_id for p in result.applied] == [name]


# --- a reply that cannot be read --------------------------------------------


def _malformed(first: int, second: int, word: int) -> dict[str, str]:
    retire = {"id": first, "action": "retire", "evidence": [word]}
    return {
        "not json": "네, 정리해 드릴게요!",
        "no list": json.dumps({"facts": "none"}),
        "a fact left out": reply(retire),
        "ruled on twice": reply(retire, {"id": second, "action": "keep"}, retire),
        "an id that is no fact": reply(retire, {"id": second, "action": "keep"},
                                       {"id": 424242, "action": "expire"}),
        "an unknown action": reply(retire, {"id": second, "action": "delete"}),
        "an entry that is no object": json.dumps({"facts": [retire, "keep"]}),
        "a boolean id": reply(retire, {"id": True, "action": "keep"}),
    }


@pytest.mark.parametrize(
    "case",
    ["not json", "no list", "a fact left out", "ruled on twice", "an id that is no fact",
     "an unknown action", "an entry that is no object", "a boolean id"],
)
async def test_malformed_reply_changes_nothing(
    case: str, data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    word = said(store, "그거 이제 아니야", days_ago=1)
    first = await fact(curated, "연희동에 산다", kind="trait")
    second = await fact(curated, "이직을 준비 중이다", days_ago=200)
    before_core = core_path(data_dir).read_text(encoding="utf-8")
    before_rows = [tuple(row) for row in store.conn.execute("SELECT * FROM memory_entries")]

    run, _ = pass_for(data_dir, store, curated, notes, _malformed(first, second, word)[case])
    result = await run.run(NOW)

    # Even the one entry that was fine on its own: a ruling is tied to its fact
    # only by a number the model wrote.
    assert result.status == "unparseable"
    assert result.applied == [] and result.deferred == []
    assert core_path(data_dir).read_text(encoding="utf-8") == before_core
    assert [tuple(row) for row in store.conn.execute("SELECT * FROM memory_entries")] == before_rows
    assert not (data_dir / cons.PROFILE_FILE).exists()
    # The week is marked, with what happened written down for a person to read.
    assert result.artifact.exists()
    assert "적용한 것은 없다" in result.artifact.read_text(encoding="utf-8")


async def test_a_provider_that_cannot_be_reached_leaves_the_week_for_the_next_run(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    stale = await fact(curated, "이직을 준비 중이다", days_ago=200)
    run, _ = pass_for(data_dir, store, curated, notes, "", fail=True)
    result = await run.run(NOW)

    assert result.status == "unavailable"
    assert not result.artifact.exists()
    assert status(store, stale) == "active"

    # The next scheduled run, or the next boot, does the whole thing.
    run, provider = pass_for(
        data_dir, store, curated, notes, reply({"id": stale, "action": "expire"})
    )
    result = await run.run(NOW + timedelta(hours=3))
    assert result.status == "written" and status(store, stale) == "expired"

    # And a third run in the same week is not a second pass.
    again = await run.run(NOW + timedelta(days=2))
    assert again.status == "skipped" and len(provider.calls) == 1


async def test_a_crash_part_way_leaves_a_plan_and_no_marker(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = await fact(curated, "오래된 일 하나", days_ago=300)
    second = await fact(curated, "오래된 일 둘", days_ago=200)
    text = reply({"id": first, "action": "expire"}, {"id": second, "action": "expire"})
    run, _ = pass_for(data_dir, store, curated, notes, text)

    real = curated.set_status
    calls = 0

    async def dies_on_the_second(*args: Any, **kwargs: Any) -> bool:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("power cut")
        return await real(*args, **kwargs)

    monkeypatch.setattr(curated, "set_status", dies_on_the_second)
    with pytest.raises(RuntimeError, match="power cut"):
        await run.run(NOW)

    marker = cons.artifact_path(data_dir, WEEK)
    plan = marker.with_suffix(".plan")
    assert not marker.exists()
    # What was decided is on disk all the same: the first change was announced.
    assert "오래된 일 하나" in plan.read_text(encoding="utf-8")
    assert (status(store, first), status(store, second)) == ("expired", "active")
    assert not store.conn.in_transaction

    # No marker, so the next run is not skipped; it rules on the sheet as it is.
    monkeypatch.setattr(curated, "set_status", real)
    again, _ = pass_for(
        data_dir, store, curated, notes, reply({"id": second, "action": "expire"})
    )
    result = await again.run(NOW + timedelta(hours=1))
    assert result.status == "written" and status(store, second) == "expired"
    assert marker.exists() and not plan.exists()
    assert cons.latest_artifact(data_dir) == marker


async def test_an_empty_sheet_makes_no_call(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    run, provider = pass_for(data_dir, store, curated, notes, "{}")
    result = await run.run(NOW)
    assert provider.calls == []
    assert result.status == "nothing" and result.artifact.exists()


# --- the profile view -------------------------------------------------------


async def test_user_md_groups_by_section_and_ages_states(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    name = await fact(curated, "이름은 대현이다", kind="trait")
    work = await fact(curated, "스타트업에서 개발자로 일한다", kind="trait")
    dog = await fact(curated, "강아지 키위를 키운다", kind="trait")
    hobby = await fact(curated, "러닝을 좋아한다", kind="trait")
    unsorted = await fact(curated, "왼손잡이다", kind="trait")
    old_state = await fact(curated, "이직을 준비 중이다", days_ago=117)
    new_state = await fact(curated, "토익 공부 중이다", days_ago=3)
    rebuilt = await fact(curated, "요가를 다닌다", kind=None, days_ago=None)
    gone = await fact(curated, "11월 22일에 제주행 비행기를 탄다", days_ago=60)

    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": name, "action": "keep", "section": "기본 정보"},
            {"id": work, "action": "keep", "section": "일·커리어"},
            {"id": dog, "action": "keep", "section": "관계"},
            {"id": hobby, "action": "keep", "section": "관심사"},
            {"id": unsorted, "action": "keep", "section": "비밀"},
            {"id": old_state, "action": "keep", "section": "일·커리어"},
            {"id": new_state, "action": "keep"},
            {"id": rebuilt, "action": "keep"},
            {"id": gone, "action": "expire", "section": "지금 진행 중"},
        ),
    )
    await run.run(NOW)

    text = (data_dir / cons.PROFILE_FILE).read_text(encoding="utf-8")
    head, *sections = text.split("\n## ")
    # The header says what the file is and where a correction goes instead.
    assert "generated" in head.lower() and "admin" in head.lower()
    assert "not a second store" in head or "view" in head
    # Who reads it depends on the mode, and the header is written in either.
    assert "DAEMON_PROACTIVE_MODE=wake" in head and "no other model turn reads it" in head
    assert [block.splitlines()[0] for block in sections] == list(cons.SECTIONS)
    by_section = {block.splitlines()[0]: block for block in sections}
    assert "이름은 대현이다" in by_section["기본 정보"]
    # A section the model made up is not a section; a trait falls back to the first.
    assert "왼손잡이다" in by_section["기본 정보"]
    assert "스타트업에서 개발자로 일한다" in by_section["일·커리어"]
    assert "강아지 키위를 키운다" in by_section["관계"]
    assert "러닝을 좋아한다" in by_section["관심사"]
    # A state carries its age wherever it is filed, and a state nobody filed
    # is something in progress.
    assert "이직을 준비 중이다 (9월 3일 기준, 이후 확인 안 됨)" in by_section["일·커리어"]
    assert "토익 공부 중이다 (12월 26일 확인)" in by_section["지금 진행 중"]
    assert "요가를 다닌다 (확인 날짜 없음)" in by_section["지금 진행 중"]
    # A trait is stable and carries none.
    assert "이름은 대현이다 (" not in text
    # What this very pass ended is not in the view.
    assert "제주행" not in text
    assert f"[#{name}]" in text


def test_render_profile_is_a_pure_view_of_the_rows(store: Store) -> None:
    assert render_profile({}).count("\n## ") == len(cons.SECTIONS)


# --- the artifact -----------------------------------------------------------


async def test_artifact_lists_applied_deferred_rejected(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    stale = [await fact(curated, f"오래된 일 {index}", days_ago=300 - index) for index in range(6)]
    trait = await fact(curated, "연희동에 산다", kind="trait")
    word = said(store, "오래된 일 얘기는 다 끝났어", days_ago=1)
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": stale[0], "action": "retire", "evidence": [word], "reason": "끝났다고 말함"},
            *({"id": i, "action": "expire", "reason": "오래 확인 안 됨"} for i in stale[1:]),
            {"id": trait, "action": "retire", "reason": "근거 없이"},
        ),
    )
    result = await run.run(NOW)

    assert result.artifact == data_dir / "memory" / "consolidation" / f"{WEEK}.md"
    text = result.artifact.read_text(encoding="utf-8")
    assert text.startswith(f"# {WEEK} 주간 정리")
    assert "이번 주 정리: 4개 만료, 1개 철회" in text
    applied, rest = text.split("## 적용한 것")[1].split("## 다음 주로 미룬 것")
    deferred, rejected = rest.split("## 받아들이지 않은 것")
    assert f"#{stale[0]}" in applied and "끝났다고 말함" in applied
    # The cited message as words and a day, not only as a number.
    assert f"근거: #{word} (2026-12-28: 오래된 일 얘기는 다 끝났어)" in applied
    assert all(f"#{i} " in applied for i in stale[1:5])
    assert f"#{stale[5]} " in deferred and f"#{stale[5]} " not in applied
    assert f"#{trait} " in rejected and "연희동에 산다" in rejected
    # Nothing is deleted, and the file says how to undo it.
    assert "되살" in text


# --- entities ---------------------------------------------------------------


async def test_entities_merge_two_spellings_and_rekind_on_the_owners_words(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    await fact(curated, "이름은 대현이다", kind="trait")
    await notes.note("UJET", "지원한 회사", kind="organization", now=NOW)
    await notes.note("UJET.cx", "면접 일정이 잡혔다", kind="organization", now=NOW)
    # Contained in one another, and nothing says what either is: a person
    # folded into a company is the merge with no undo.
    await notes.note("현우", "고등학교 친구", now=NOW)
    await notes.note("현우네 회사", "스타트업", now=NOW)
    await notes.note("서연", "동생", kind="person", now=NOW)
    await notes.note("서연 님", "동생", now=NOW)
    await notes.note("Kiwi", "산책을 좋아한다", kind="person", now=NOW)
    await notes.note("민수", "대학 동기", kind="person", now=NOW)
    await notes.note("민지", "회사 동료", kind="person", now=NOW)
    await notes.note("지현", "친구", now=NOW)
    walk = said(store, "Kiwi 산책 다녀왔어, 우리 강아지 신났더라", days_ago=1)

    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": 1, "action": "keep"},
            entities=[
                {"action": "merge", "name": "UJET.cx", "into": "UJET"},
                # Two people. Nothing about the names says they are one.
                {"action": "merge", "name": "민지", "into": "민수"},
                {"action": "merge", "name": "현우네 회사", "into": "현우"},
                {"action": "merge", "name": "서연 님", "into": "서연"},
                {"action": "rekind", "name": "Kiwi", "kind": "pet", "evidence": [walk]},
                # No words behind it, and words that never mention her.
                {"action": "rekind", "name": "지현", "kind": "pet"},
                {"action": "rekind", "name": "민수", "kind": "pet", "evidence": [walk]},
                # Who the owner and the assistant are is not the model's to say.
                {"action": "rekind", "name": "민지", "kind": "self", "evidence": [walk]},
                "merge everything",
            ],
        ),
    )
    result = await run.run(NOW)

    assert [(p.action, p.name) for p in result.entities_applied] == [
        ("merge", "UJET.cx"), ("rekind", "Kiwi"),
    ]
    assert len(result.entities_rejected) == 6
    assert store.entity_by_name("현우네 회사")["merged_into"] is None
    assert store.entity_by_name("서연 님")["merged_into"] is None
    assert any("not an object" in problem for problem in result.problems)
    assert store.entity_winner("UJET.cx")["name"] == "UJET"
    assert store.entity_by_name("Kiwi")["kind"] == "pet"
    assert store.entity_by_name("민지")["merged_into"] is None
    assert store.entity_by_name("민지")["kind"] == "person"
    assert store.entity_by_name("지현")["kind"] is None
    text = result.artifact.read_text(encoding="utf-8")
    assert "UJET.cx" in text and "Kiwi" in text and "민지" in text


async def test_entity_merges_have_their_own_small_cap(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    await fact(curated, "이름은 대현이다", kind="trait")
    count = MAX_ENTITY_MERGES_PER_RUN + 1
    pairs = [(f"회사{index}", f"회사{index} 본사") for index in range(count)]
    for short, long in pairs:
        await notes.note(short, "메모", kind="organization", now=NOW)
        await notes.note(long, "메모", kind="organization", now=NOW)
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": 1, "action": "keep"},
            entities=[{"action": "merge", "name": long, "into": short} for short, long in pairs],
        ),
    )
    result = await run.run(NOW)
    assert len(result.entities_applied) == MAX_ENTITY_MERGES_PER_RUN
    assert [p.name for p in result.entities_deferred] == [pairs[-1][1]]
    assert store.entity_by_name(pairs[-1][1])["merged_into"] is None


# --- wiring: the cron, the lock, the admin ----------------------------------


def _settings(tmp_path: Path) -> Any:
    from daemon.config import Settings

    return Settings(_env_file=None, provider="ollama", data_dir=tmp_path)


def test_the_weekly_job_runs_beside_persona_and_shares_the_lock(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from daemon.app import PERSONA_DAY, create_app

    app = create_app(_settings(tmp_path))
    with TestClient(app, base_url="http://127.0.0.1"):
        job = app.state.scheduler.get_job("memory-consolidation")
        assert job is not None
        # The very lock the nightly pass and the persona pass hold for a run -
        # identity, because a fresh Lock would serialise nothing - and then the
        # one `correct_memory` waits on, which this pass takes only to write.
        assert job.args[1] is app.state.pass_lock
        assert job.args[2] is app.state.catchup_lock
        assert app.state.pass_lock is not app.state.catchup_lock
        assert str(job.trigger.fields[job.trigger.FIELD_NAMES.index("day_of_week")]) == PERSONA_DAY


async def test_run_now_holds_the_pass_lock_not_the_write_lock_and_the_tick_swallows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import asyncio

    from daemon import app as app_mod

    held, release = asyncio.Event(), asyncio.Event()
    closed = False
    handed: list[Any] = []

    class Slow:
        async def run(self, now: datetime, *, force: bool = False) -> cons.ConsolidationResult:
            held.set()
            await release.wait()
            return cons.ConsolidationResult([], [], [], tmp_path / "x.md", status="skipped")

    async def build(settings: Any, *, write_lock: Any = None) -> Any:
        handed.append(write_lock)

        async def close() -> None:
            nonlocal closed
            closed = True

        return Slow(), close

    monkeypatch.setattr(app_mod, "build_consolidation", build)
    lock, write_lock = asyncio.Lock(), asyncio.Lock()
    task = asyncio.create_task(
        app_mod.run_consolidation_now(_settings(tmp_path), lock, write_lock)
    )
    await asyncio.wait_for(held.wait(), timeout=2)
    # The pass lock for the whole run; the write lock handed on and left free,
    # so a correction made while the model is out is not refused.
    assert lock.locked()
    assert not write_lock.locked() and handed == [write_lock]
    release.set()
    result = await asyncio.wait_for(task, timeout=2)
    assert result.status == "skipped" and not lock.locked() and closed

    async def boom(settings: Any, *, write_lock: Any = None) -> Any:
        raise RuntimeError("no provider")

    monkeypatch.setattr(app_mod, "build_consolidation", boom)
    with pytest.raises(RuntimeError, match="no provider"):
        await app_mod.run_consolidation_now(_settings(tmp_path), None)
    with caplog.at_level("ERROR"):
        await app_mod._consolidation_tick(_settings(tmp_path), None)
    assert "memory consolidation tick failed" in caplog.text


async def test_the_assembled_pass_is_the_real_one(tmp_path: Path) -> None:
    from daemon import app as app_mod

    built, close = await app_mod.build_consolidation(_settings(tmp_path))
    try:
        assert isinstance(built, Consolidation)
        # An empty sheet: runs end to end against a real store, with no call.
        result = await built.run(NOW)
        assert result.status == "nothing"
        assert (tmp_path / cons.PROFILE_FILE).exists()
    finally:
        await close()


async def test_the_admin_shows_the_profile_and_the_last_run(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    from daemon.admin.mind import memory_payload

    empty = memory_payload(store, data_dir)
    assert empty["profile"]["text"] is None and empty["consolidation"] is None

    word = said(store, "같은 얘기야", days_ago=1)
    name = await fact(curated, "이름은 대현이다", kind="trait")
    stale = await fact(curated, "이직을 준비 중이다", days_ago=200)
    gone = await fact(curated, "토익 공부 중이다", days_ago=150)
    dup = await fact(curated, "이름이 대현", days_ago=10)
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": name, "action": "keep"},
            {"id": stale, "action": "expire"},
            {"id": gone, "action": "expire"},
            {"id": dup, "action": "merge", "target": name, "evidence": [word]},
        ),
    )
    await run.run(NOW)
    # The owner puts one back: the line is what is in effect, not what was done.
    await curated.set_status(gone, "active", reason="owner_restore", by="owner", now=NOW)
    # Replaced by a different fact is not merged with it, though both point at one.
    newer = await fact(curated, "개발자로 일한다", kind="trait", days_ago=1)
    older = await fact(curated, "학생이다", kind="trait", days_ago=1)
    store.set_entry_successor(older, newer, commit=False)
    await curated.set_status(
        older, "retired", reason="superseded: 취직함", by="consolidation", now=NOW
    )

    payload = memory_payload(store, data_dir)
    assert "이름은 대현이다" in payload["profile"]["text"]
    assert payload["profile"]["file"] == "memory/USER.md"
    last = payload["consolidation"]
    assert (last["date"], last["expired"], last["merged"], last["retired"]) == (WEEK, 1, 1, 1)
    assert "이번 주 정리: 2개 만료, 1개 병합" in last["body"]
    assert last["file"] == f"memory/consolidation/{WEEK}.md"


def test_the_memory_tab_puts_the_profile_first_and_in_english() -> None:
    page = (Path(cons.__file__).parents[1] / "admin" / "static" / "index.html").read_text("utf-8")
    view = page.split('<section id="view-memory">')[1].split("</section>")[0]
    assert view.index("PROFILE") < view.index("FACTS")
    card = view.split("PROFILE")[1].split("FACTS")[0]
    # Silkscreen has no Hangul: admin copy is English only.
    assert not any("\uac00" <= ch <= "\ud7a3" for ch in card)
    assert "read-only" in card


# --- the write lock is held only while writing (docs/adr/0028) ---------------


class HeldDoubting(DoubtingModel):
    """`DoubtingModel` whose proposing call waits for the test: `out` is set once
    it is in flight, and it answers when `release` is."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        import asyncio

        super().__init__(*args, **kwargs)
        self.out = asyncio.Event()
        self.release = asyncio.Event()

    async def complete(self, messages: list[Any], **kwargs: Any) -> Any:
        if messages[0].content == cons.SYSTEM:
            self.out.set()
            await self.release.wait()
        return await super().complete(messages, **kwargs)


async def held_pass(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes, text: str
) -> tuple[Any, Any, HeldDoubting]:
    import asyncio

    lock = asyncio.Lock()
    provider = HeldDoubting(text)
    gateway = LLMGateway({provider.name: provider}, {Task.REFLECTION: Route(provider.name, "m")})
    run = Consolidation(data_dir, store, gateway, curated, notes, write_lock=lock)
    running = asyncio.create_task(run.run(NOW))
    await asyncio.wait_for(provider.out.wait(), timeout=2)
    # Here, so that a pass holding the lock fails the tests below rather than
    # hanging them: they go on to take the lock themselves.
    assert not lock.locked(), "the pass must not hold the write lock across a model call"
    return running, lock, provider


async def test_consolidation_rejects_a_ruling_on_a_fact_changed_during_its_call(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    import asyncio

    from daemon.tools.memory_tool import CorrectMemory

    stale = await fact(curated, "이직을 준비 중이다", days_ago=300)
    back = await fact(curated, "수영을 배우고 있다", kind=None, days_ago=200)
    other = await fact(curated, "오래된 일 하나", days_ago=250)
    text = reply(
        {"id": stale, "action": "expire"},
        {"id": back, "action": "rekind", "kind": "state"},
        {"id": other, "action": "expire"},
    )
    running, lock, provider = await held_pass(data_dir, store, curated, notes, text)

    # While the model is out the lock is free, so the correction is not refused.
    tool = CorrectMemory(curated, store, lock=lock, lock_timeout=0.05)
    await tool.run({"fact_id": stale, "action": "retire"})
    # And a change that leaves the fact active again: the owner marks it wrong
    # and then restores it from the admin page. Active, but not the row the
    # model was shown.
    async with lock:
        for to, why in (("retired", "owner"), ("active", "owner_restore")):
            assert await curated.set_status(
                back, to, reason=why, by="owner", now=NOW + timedelta(minutes=5)  # type: ignore[arg-type]
            )
    provider.release.set()
    result = await asyncio.wait_for(running, timeout=2)

    rejected = {p.fact_id: why for p, why in result.rejected}
    assert "changed during the pass" in rejected[stale]
    assert "changed during the pass" in rejected[back]
    # The correction stands as the owner made it - `retired`, not the pass's
    # `expired` - and the restored fact was not re-kinded behind the owner.
    assert status(store, stale) == "retired"
    assert store.entry_by_id(stale)["status_by"] == "correction"
    assert status(store, back) == "active" and store.entry_by_id(back)["kind"] is None
    # What nobody touched is still ruled on.
    assert [p.fact_id for p in result.applied] == [other]
    assert status(store, other) == "expired"
    assert not lock.locked()


async def test_a_merge_into_a_fact_changed_during_the_call_is_rejected(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    import asyncio

    cited = said(store, "나 개발자로 일해", days_ago=2)
    winner = await fact(curated, "개발자로 일한다", days_ago=30, evidence=(cited,))
    twin = await fact(curated, "개발 일을 한다", days_ago=40, evidence=(cited,))
    text = reply(
        {"id": winner, "action": "keep"},
        {"id": twin, "action": "merge", "target": winner, "evidence": [cited]},
    )
    running, lock, provider = await held_pass(data_dir, store, curated, notes, text)
    async with lock:
        await curated.set_status(
            winner, "retired", reason="owner_correction", by="correction",
            now=NOW + timedelta(minutes=5),
        )
    provider.release.set()
    result = await asyncio.wait_for(running, timeout=2)

    # Merging into a fact the owner has since taken back would leave neither.
    assert [(p.fact_id, why) for p, why in result.rejected] == [
        (twin, f"#{winner} changed during the pass")
    ]
    assert status(store, twin) == "active"


async def test_a_rekind_by_the_pass_does_not_block_a_merge_into_the_same_fact(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    """The second look compares each row against what the model was shown, so the
    pass's own earlier change to a row must not read as someone else's. A re-kind
    leaves `updated_at` alone (`Store.set_entry_kind`), which is why it does not;
    this pins that the two stay in step."""
    cited = said(store, "나 개발자로 일해", days_ago=2)
    winner = await fact(curated, "개발자로 일한다", kind=None, days_ago=30, evidence=(cited,))
    twin = await fact(curated, "개발 일을 한다", days_ago=40, evidence=(cited,))
    run, _ = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": winner, "action": "rekind", "kind": "state"},
            {"id": twin, "action": "merge", "target": winner, "evidence": [cited]},
        ),
    )
    result = await run.run(NOW)

    assert result.rejected == []
    assert store.entry_by_id(winner)["kind"] == "state"
    assert status(store, twin) == "retired"


# --- standing instructions (docs/adr/0028) -----------------------------------


async def test_consolidation_never_rules_on_an_instruction(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    cited = said(store, "앞으로 해요체로 말해 줘", days_ago=2)
    polite = await curated.add(
        "해요체로 말한다", kind="instruction", evidence=(cited,), now=NOW - timedelta(days=2)
    )
    job = await fact(curated, "이직을 준비 중이다", days_ago=300)
    twin = await fact(curated, "해요체를 원한다", days_ago=40, evidence=(cited,))
    run, provider = pass_for(
        data_dir, store, curated, notes,
        reply(
            {"id": job, "action": "keep"},
            # Ruled on directly, and named as what a fact merges into.
            {"id": polite, "action": "expire", "reason": "오래됨"},
            {"id": twin, "action": "merge", "target": polite, "evidence": [cited]},
        ),
    )
    result = await run.run(NOW)

    shown = json.loads(provider.calls[0][-1].content)
    # Shown for reference under its own heading, and not among what is ruled on.
    heading = "# 상시 지시 (참고, 판정하지 않는다)"
    assert shown[heading] == [{"id": polite, "body": "해요체로 말한다"}]
    assert {item["id"] for item in shown["facts"]} == {job, twin}
    # A reply that rules on one is not void - the facts were each ruled on once -
    # but that ruling, and the merge into it, are refused by name.
    assert result.status == "written" and result.applied == []
    rejected = {p.fact_id: why for p, why in result.rejected}
    assert rejected[polite] == cons.INSTRUCTION_NOT_RULED
    assert rejected[twin] == f"#{polite} is not another active fact"
    assert status(store, polite) == "active" and status(store, twin) == "active"
    assert "해요체로 말한다" in core_path(data_dir).read_text(encoding="utf-8")
    # Not filed in the profile either: USER.md is what the owner *is*.
    assert "해요체로 말한다" not in cons.profile_path(data_dir).read_text(encoding="utf-8")


async def test_a_sheet_with_no_instruction_shows_no_instruction_heading(
    data_dir: Path, store: Store, curated: CuratedMemory, notes: EntityNotes
) -> None:
    job = await fact(curated, "이직을 준비 중이다", days_ago=300)
    run, provider = pass_for(
        data_dir, store, curated, notes, reply({"id": job, "action": "keep"})
    )
    await run.run(NOW)

    assert "상시 지시" not in provider.calls[0][-1].content

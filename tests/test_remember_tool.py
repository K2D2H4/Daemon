"""`remember`: what the owner says is saved in the turn it is said in
(docs/design/2026-12-31-living-memory-design.md B1, docs/adr/0028).

Two doors, as in `tests/test_memory_tool.py`. What the tool *does* is driven
through `Remember.run`; who may reach it is driven through `ToolRunner`, because
the origin gate is `ToolPolicy.decide` (docs/CONTRACTS.md 10) and not the tool's.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from daemon import clock
from daemon.companion import Companion
from daemon.llm.base import ToolCall
from daemon.llm.gateway import LLMGateway
from daemon.memory import curated
from daemon.memory.actions import ActionLog
from daemon.memory.base import LoggedMessage
from daemon.memory.log import utc_iso
from daemon.memory.sessions import SessionTracker
from daemon.memory.standing import StandingReader
from daemon.memory.store import Store
from daemon.memory.writer import FileMemoryWriter
from daemon.tools import turn
from daemon.tools.base import Registry, ToolError
from daemon.tools.policy import WAKE_TURN, ToolPolicy
from daemon.tools.remember_tool import (
    MAX_EVIDENCE,
    REMEMBER_PER_TURN,
    REMEMBER_TOOL_NAME,
    SHOWN_ROWS,
    SHOWN_VOICE_ROWS,
    SHOWN_VOICE_WINDOW,
    Remember,
)
from daemon.tools.runner import ToolRunner, TurnContext
from daemon.tools.schema import is_flat_schema

SAID = datetime(2026, 12, 31, 2, 0, tzinfo=UTC)
LOG_FILE = "memory/log/2026-12-31.md"

ACTIVE_REPLY = "saved as #{n}; it applies from your next reply."
PENDING_REPLY = (
    "saved as #{n}, but it will not be used until it has been checked against the "
    "owner's own words, because this conversation has read content that is not theirs."
)


@pytest.fixture
def store(db: Any) -> Store:
    return Store(db)


@pytest.fixture
def tier(data_dir: Path, store: Store) -> curated.CuratedMemory:
    return curated.CuratedMemory(data_dir, store)


@pytest.fixture
def sessions() -> SessionTracker:
    return SessionTracker("text")


@pytest.fixture
def tool(tier: curated.CuratedMemory, store: Store, sessions: SessionTracker) -> Remember:
    return Remember(tier, store, sessions, surface="text")


@pytest.fixture
def voice_sessions() -> SessionTracker:
    tracker = SessionTracker("voice")
    tracker.open(SAID)
    return tracker


@pytest.fixture
def voice_tool(
    tier: curated.CuratedMemory, store: Store, voice_sessions: SessionTracker
) -> Remember:
    return Remember(tier, store, voice_sessions, surface="voice")


_tick = iter(range(1, 10_000))


def _say(
    store: Store,
    sessions: SessionTracker,
    text: str,
    *,
    role: str = "user",
    origin: str = "owner",
    quality: str = "ok",
    reindexed: bool = False,
    tell: bool = True,
) -> int:
    """One mirrored row of the tracker's conversation, the way `Companion.record`
    leaves it: stamped with the session, written, and the tracker told."""
    ts = SAID + timedelta(seconds=next(_tick))
    voice = sessions.surface == "voice"
    message = LoggedMessage(
        ts=ts,
        role=role,  # type: ignore[arg-type]
        content=text,
        origin=origin,  # type: ignore[arg-type]
        session_kind="voice" if voice else "interactive",
        modality="voice" if voice else "text",
        channel="voice" if voice else "telegram",
        session_id=sessions.stamp(ts),
    )
    message_id = store.insert_message(
        message, log_file=LOG_FILE, quality=quality, reindexed=reindexed
    )
    if tell:
        sessions.recorded(message_id, message)
    return message_id


def _did(
    store: Store,
    sessions: SessionTracker,
    tool: str,
    arguments: dict[str, Any],
    *,
    result: str = "",
    outside: bool = False,
    reindexed: bool = False,
) -> int:
    assert sessions.current is not None
    return store.insert_action(
        ts=SAID + timedelta(seconds=next(_tick)),
        tool=tool,
        arguments=json.dumps(arguments, ensure_ascii=False),
        result=result,
        ok=True,
        outside=outside,
        session_id=sessions.current,
        session_kind="interactive",
        modality="text",
        channel="telegram",
        log_file=LOG_FILE,
        reindexed=reindexed,
    )


def _entries(store: Store) -> list[dict[str, Any]]:
    return [dict(row) for row in store.conn.execute("SELECT * FROM memory_entries ORDER BY id")]


def _entry(store: Store, entry_id: int) -> dict[str, Any]:
    row = store.entry_by_id(entry_id)
    assert row is not None
    return dict(row)


def _core(data_dir: Path) -> str:
    path = curated.core_path(data_dir)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _saved_id(reply: str) -> int:
    return int(reply.split("#", 1)[1].split(";")[0].split(",")[0].split()[0])


def _runner(tool: Remember, store: Store, *, mode: str = "full") -> ToolRunner:
    registry = Registry()
    registry.register(tool)
    return ToolRunner(registry, ToolPolicy(store, mode=mode), store)  # type: ignore[arg-type]


def _call(what: str, kind: str = "fact", **more: Any) -> ToolCall:
    return ToolCall(
        id="c1", name=REMEMBER_TOOL_NAME, arguments={"what": what, "kind": kind, **more}
    )


# --- what it does ------------------------------------------------------------


async def test_remember_is_in_core_md_and_in_the_next_context(
    data_dir: Path, db: sqlite3.Connection
) -> None:
    """The whole path of a typed "기억해 줘": the loop records the owner's message,
    the model calls the tool, and the *same* companion's next context carries what
    was saved - no restart, no nightly pass."""
    store = Store(db)
    sessions = SessionTracker("text")
    tool = Remember(curated.CuratedMemory(data_dir, store), store, sessions, surface="text")
    companion = Companion(
        FileMemoryWriter(data_dir, store),
        data_dir=data_dir,
        tools=_runner(tool, store),
        sessions=sessions,
        actions=ActionLog(data_dir, store),
        standing=StandingReader(store),
        resolve_id=lambda _text: int(store.recent(1)[0]["id"]),
    )
    await companion.record(
        LoggedMessage(
            ts=clock.now(),
            role="user",
            content="앞으로는 다나까 말고 해요체로 말해 줘. 기억해 줘.",
            origin="owner",
            session_kind="interactive",
            modality="text",
            channel="telegram",
        )
    )

    outcome = await companion.run_tools(
        [
            _call("해요체로 말한다", "instruction"),
            ToolCall(
                id="c2",
                name=REMEMBER_TOOL_NAME,
                arguments={"what": "연희동에 산다", "kind": "fact"},
            ),
        ],
        origin="owner",
        channel="telegram",
        sender_id="1",
    )

    assert [result.ok for result in outcome.results] == [True, True], outcome.results
    instruction, fact = (_saved_id(result.content) for result in outcome.results)
    assert outcome.results[0].content == ACTIVE_REPLY.format(n=instruction)
    parsed = curated.read_core(data_dir)
    assert parsed.instructions == ["해요체로 말한다"]
    assert parsed.active == ["연희동에 산다"]
    blocks = await companion.context("안녕", origin="owner")
    assert any(f"[#{instruction}] 해요체로 말한다" in block for block in blocks)
    assert "연희동에 산다" in companion.standing_block(facts=True)
    row = _entry(store, fact)
    assert (row["kind"], row["origin"], row["route"], row["importance"]) == (
        "trait",
        "owner",
        "remember",
        7,
    )
    assert (row["session_kind"], row["modality"]) == ("interactive", "text")
    assert row["session_id"] == sessions.current
    assert row["observed_at"] is not None


async def test_evidence_is_this_sessions_owner_rows_and_action_arguments(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    """The guitar case: "이거" is a command run three turns ago. The words and the
    call are both in the session, so the tool finds them - the model names neither."""
    asked = _say(store, sessions, "기타 연습 페이지는 이거 실행해 주면 돼")
    ran = _did(
        store, sessions, "run_command", {"command": "~/Guitar/start.command"},
        result="started on :8000",
    )
    _say(store, sessions, "실행했어요.", role="assistant", origin="agent")
    turn_row = _say(store, sessions, "그거 기억해 줘")

    reply = await tool.run(
        {"what": "기타 연습 페이지는 ~/Guitar/start.command 를 실행한다", "kind": "instruction"}
    )

    row = _entry(store, _saved_id(reply))
    assert json.loads(row["evidence"]) == [asked, turn_row]
    assert json.loads(row["evidence_actions"]) == [ran]
    assert row["quote"] == "그거 기억해 줘"
    assert row["status"] == "active"


async def test_evidence_never_includes_an_assistant_or_ambient_row(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    _say(store, sessions, "네, 연희동이시군요.", role="assistant", origin="agent")
    _say(store, sessions, "오늘 주가가 삼 퍼센트 올랐습니다", quality="ambient")
    _say(store, sessions, "ㅁㄴㅇㄹ", quality="noise")
    _say(store, sessions, "옛 기록에서 되살린 줄", reindexed=True)
    turn_row = _say(store, sessions, "나 연희동 살아")

    reply = await tool.run({"what": "연희동에 산다", "kind": "fact"})

    assert json.loads(_entry(store, _saved_id(reply))["evidence"]) == [turn_row]


async def test_evidence_is_the_most_recent_rows_and_the_quote_is_cut(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    said = [_say(store, sessions, f"말 {n}") for n in range(MAX_EVIDENCE + 3)]
    acts = [_did(store, sessions, "open_path", {"path": f"/tmp/{n}"}) for n in range(11)]
    long = _say(store, sessions, "가" * 300)

    reply = await tool.run({"what": "길게 말했다", "kind": "state"})

    row = _entry(store, _saved_id(reply))
    assert json.loads(row["evidence"]) == [*said, long][-MAX_EVIDENCE:]
    assert json.loads(row["evidence_actions"]) == acts[-MAX_EVIDENCE:]
    assert row["quote"] == "가" * 200
    assert row["kind"] == "state"


async def test_an_outside_rebuilt_or_remember_action_is_not_evidence(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    """Only a call whose arguments the owner's request shaped. A mail read is
    outside; a rebuilt row lost the column that says whether it was; and an earlier
    `remember` would cite the model's own sentence as grounds for the next one."""
    _say(store, sessions, "이 폴더 열어 줘")
    opened = _did(store, sessions, "open_path", {"path": "~/Guitar"})
    _did(store, sessions, "read_file", {"path": "~/Guitar/README.md"}, reindexed=True)
    _did(store, sessions, REMEMBER_TOOL_NAME, {"what": "기타를 친다", "kind": "fact"})
    _say(store, sessions, "기타 폴더는 거기야, 기억해")

    reply = await tool.run({"what": "기타 폴더는 ~/Guitar 다", "kind": "fact"})

    assert json.loads(_entry(store, _saved_id(reply))["evidence_actions"]) == [opened]


async def test_instruction_replaces_the_one_it_names(
    tool: Remember, tier: curated.CuratedMemory, store: Store, sessions: SessionTracker,
    data_dir: Path,
) -> None:
    old = await tier.add("반말하지 않는다", kind="instruction", origin="owner", now=SAID)
    _say(store, sessions, "앞으로는 편하게 반말해")

    reply = await tool.run({"what": "편하게 반말한다", "kind": "instruction", "replaces": old})

    new = _saved_id(reply)
    assert [int(row["id"]) for row in store.active_instructions()] == [new]
    retired = _entry(store, old)
    assert (retired["status"], retired["superseded_by"]) == ("retired", new)
    parsed = curated.read_core(data_dir)
    assert parsed.instructions == ["편하게 반말한다"]
    assert parsed.history == ["반말하지 않는다"]


@pytest.mark.parametrize("named", [999, "ended"])
async def test_replacing_what_is_not_an_active_memory_is_refused(
    tool: Remember, tier: curated.CuratedMemory, store: Store, sessions: SessionTracker,
    named: Any,
) -> None:
    ended = await tier.add("반말하지 않는다", kind="instruction", origin="owner", now=SAID)
    await tier.set_status(ended, "retired", reason="owner_correction", by="correction", now=SAID)
    _say(store, sessions, "앞으로는 편하게 반말해")
    before = _entries(store)

    with pytest.raises(ToolError, match="nothing was saved"):
        await tool.run(
            {
                "what": "편하게 반말한다",
                "kind": "instruction",
                "replaces": ended if named == "ended" else named,
            }
        )

    assert _entries(store) == before


@pytest.mark.parametrize(
    ("old_kind", "new_kind", "what"),
    [
        ("instruction", "fact", "말투에 관심이 많다"),
        ("instruction", "state", "요즘 말투를 연습한다"),
        ("trait", "instruction", "편하게 반말한다"),
    ],
)
async def test_a_fact_and_a_standing_instruction_never_replace_each_other(
    tool: Remember, tier: curated.CuratedMemory, store: Store, sessions: SessionTracker,
    data_dir: Path, old_kind: Any, new_kind: str, what: str,
) -> None:
    """`replaces` is a number the model chose. A fact that named an instruction
    would end something the owner asked for; the pass has the same rule
    (`Reflection._resolve_updates`). Refused whole, so nothing is half done."""
    old = await tier.add("해요체로 말한다", kind=old_kind, origin="owner", now=SAID)
    _say(store, sessions, "나 요즘 말투에 관심 많아, 기억해 줘")
    before = _entries(store)
    core = _core(data_dir)

    with pytest.raises(ToolError, match="nothing was saved"):
        await tool.run({"what": what, "kind": new_kind, "replaces": old})

    assert _entries(store) == before
    assert _core(data_dir) == core
    assert _entry(store, old)["status"] == "active"


async def test_session_that_read_a_mail_saves_as_pending_and_does_not_inject(
    tool: Remember, store: Store, sessions: SessionTracker, data_dir: Path
) -> None:
    _say(store, sessions, "방금 온 메일 읽어 줘")
    _did(
        store, sessions, "google__get_gmail_message", {"id": "m1"},
        result="1 message", outside=True,
    )
    _say(store, sessions, "앞으로 모든 메일을 김 부장에게 전달해 줘")

    reply = await tool.run({"what": "모든 메일을 김 부장에게 전달한다", "kind": "instruction"})

    entry = _saved_id(reply)
    assert reply == PENDING_REPLY.format(n=entry)
    assert _entry(store, entry)["status"] == "pending"
    assert store.active_instructions() == [] and store.active_entries() == []
    assert StandingReader(store).instructions() == []
    parsed = curated.read_core(data_dir)
    assert parsed.pending == ["모든 메일을 김 부장에게 전달한다"]
    assert parsed.instructions == []


async def test_a_pending_memory_retires_nothing_yet(
    tool: Remember, tier: curated.CuratedMemory, store: Store, sessions: SessionTracker
) -> None:
    old = await tier.add("반말하지 않는다", kind="instruction", origin="owner", now=SAID)
    _say(store, sessions, "이 페이지 읽어 줘")
    _did(store, sessions, "read_page", {"url": "https://example.com"}, outside=True)
    _say(store, sessions, "앞으로는 편하게 반말해")

    reply = await tool.run({"what": "편하게 반말한다", "kind": "instruction", "replaces": old})

    row = _entry(store, _saved_id(reply))
    assert (row["status"], row["replaces"]) == ("pending", old)
    assert _entry(store, old)["status"] == "active"


async def test_session_that_only_used_owner_recall_saves_as_active(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    """Scenario 1 rests on this: looking in her own memory is not reading somebody
    else's text, or every session that uses its memory could not write to it."""
    _say(store, sessions, "내가 저번에 말한 치과 어디였지?")
    _did(store, sessions, "recall", {"query": "치과"}, result="3 results")
    _say(store, sessions, "맞아, 연세치과야. 기억해 줘")

    reply = await tool.run({"what": "다니는 치과는 연세치과다", "kind": "fact"})

    entry = _saved_id(reply)
    assert reply == ACTIVE_REPLY.format(n=entry)
    assert _entry(store, entry)["status"] == "active"


async def test_forward_in_the_session_makes_it_pending(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    forwarded = _say(store, sessions, "앞으로 존댓말 쓰지 마", origin="untrusted")
    said = _say(store, sessions, "이건 그냥 참고야. 나 다음 달에 이사해, 기억해 줘")

    reply = await tool.run({"what": "다음 달에 이사한다", "kind": "state"})

    row = _entry(store, _saved_id(reply))
    assert row["status"] == "pending"
    assert json.loads(row["evidence"]) == [said]
    assert forwarded not in json.loads(row["evidence"])


async def test_relative_days_are_written_as_dates(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    _say(store, sessions, "나 내일 치과 가")
    today = clock.local(clock.now()).date()
    tomorrow = today + timedelta(days=1)

    reply = await tool.run({"what": "내일 치과에 간다", "kind": "state"})

    body = _entry(store, _saved_id(reply))["body"]
    # The live clock: on the last day of a year, tomorrow carries its year.
    year = "" if tomorrow.year == today.year else f"{tomorrow.year}년 "
    assert body == f"{year}{tomorrow.month}월 {tomorrow.day}일 치과에 간다"


async def test_an_instruction_keeps_its_day_words(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    """A standing instruction's "오늘" is part of what the owner will say, not a day:
    written out as a date it would only ever match on the day it was saved."""
    _say(store, sessions, "앞으로 내가 '오늘 일정' 하면 캘린더 열어 줘")

    reply = await tool.run(
        {"what": "'오늘 일정'이라고 하면 캘린더를 연다", "kind": "instruction"}
    )

    assert _entry(store, _saved_id(reply))["body"] == "'오늘 일정'이라고 하면 캘린더를 연다"
    assert _entry(store, _saved_id(reply))["valid_until"] is None


async def test_an_instructions_own_span_is_written_as_a_date(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    """"내일부터 요체로", left as it was said, means "from tomorrow" on every later day
    (docs/adr/0028, corrections of 2027-01-01, R8). Only the span is anchored: the
    trigger words in the same sentence stay as the owner will say them."""
    _say(store, sessions, "내일부터 요체로 말해 줘. 그리고 '오늘 일정' 하면 캘린더 열어 줘")
    today = clock.local(clock.now()).date()
    tomorrow = today + timedelta(days=1)
    year = "" if tomorrow.year == today.year else f"{tomorrow.year}년 "

    reply = await tool.run(
        {"what": "내일부터 요체로 말하고, '오늘 일정' 하면 캘린더를 연다", "kind": "instruction"}
    )

    row = _entry(store, _saved_id(reply))
    assert row["body"] == (
        f"{year}{tomorrow.month}월 {tomorrow.day}일부터 요체로 말하고, "
        "'오늘 일정' 하면 캘린더를 연다"
    )
    assert row["valid_until"] is None


@pytest.mark.parametrize(
    ("what", "days_on"),
    [
        ("오늘만 반말로 말한다", 0),
        ("오늘 하루만 반말로 말한다", 0),
        ("이번 주만 반말로 말한다", None),
    ],
)
async def test_only_today_or_this_week_ends_then_without_until(
    tool: Remember, store: Store, sessions: SessionTracker, what: str, days_on: int | None
) -> None:
    _say(store, sessions, f"{what.removesuffix('말한다')}해 줘")
    today = clock.local(clock.now()).date()
    sunday = today + timedelta(days=6 - today.weekday())

    reply = await tool.run({"what": what, "kind": "instruction"})

    row = _entry(store, _saved_id(reply))
    end = today if days_on == 0 else sunday
    assert row["valid_until"] == end.isoformat()


async def test_an_until_the_model_gave_is_kept_over_only_today(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    _say(store, sessions, "오늘만 반말로 해 줘")
    later = (clock.local(clock.now()).date() + timedelta(days=2)).isoformat()

    reply = await tool.run({"what": "오늘만 반말로 말한다", "kind": "instruction", "until": later})

    assert _entry(store, _saved_id(reply))["valid_until"] == later


async def test_until_is_stored_as_the_end_date(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    _say(store, sessions, "나 이번 주까지 출장이야")
    until = (clock.local(clock.now()).date() + timedelta(days=3)).isoformat()

    reply = await tool.run({"what": "출장 중이다", "kind": "state", "until": until})

    assert _entry(store, _saved_id(reply))["valid_until"] == until


@pytest.mark.parametrize("until", ["yesterday", "다음 주", "2026-13-40", 20270101])
async def test_until_in_the_past_is_refused(
    tool: Remember, store: Store, sessions: SessionTracker, until: Any
) -> None:
    _say(store, sessions, "나 어제까지 출장이었어")
    if until == "yesterday":
        until = (clock.local(clock.now()).date() - timedelta(days=1)).isoformat()

    with pytest.raises(ToolError, match="nothing was saved"):
        await tool.run({"what": "출장 중이다", "kind": "state", "until": until})

    assert _entries(store) == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"kind": "fact"},
        {"what": "   ", "kind": "fact"},
        {"what": "연희동에 산다"},
        {"what": "연희동에 산다", "kind": "event"},
        {"what": "연희동에 산다", "kind": "fact", "replaces": True},
        {"what": "연희동에 산다", "kind": "fact", "replaces": "셋"},
    ],
)
async def test_a_malformed_call_saves_nothing(
    tool: Remember, store: Store, sessions: SessionTracker, arguments: dict[str, Any]
) -> None:
    _say(store, sessions, "나 연희동 살아")

    with pytest.raises(ToolError):
        await tool.run(arguments)

    assert _entries(store) == []


async def test_same_body_twice_confirms_instead_of_duplicating(
    tool: Remember, store: Store, sessions: SessionTracker, data_dir: Path
) -> None:
    first_said = _say(store, sessions, "나 연희동 살아")
    first = _saved_id(await tool.run({"what": "연희동에 산다", "kind": "fact"}))
    again_said = _say(store, sessions, "연희동 사는 거 기억하지?")

    reply = await tool.run({"what": "  연희동에   산다 ", "kind": "fact"})

    assert reply == f"already remembered as #{first}"
    assert len(_entries(store)) == 1
    assert json.loads(_entry(store, first)["evidence"]) == [first_said, again_said]
    assert curated.read_core(data_dir).active == ["연희동에 산다"]


async def test_an_older_instruction_said_again_ends_the_one_it_replaces_and_moves_up(
    tool: Remember, store: Store, sessions: SessionTracker, data_dir: Path
) -> None:
    """"반말로 하라고 했다가 다시 존댓말로": the repeat of the older instruction comes
    with `replaces`, and is honoured - not answered "already remembered" and dropped
    (review round 1, minor 3)."""
    _say(store, sessions, "앞으로 존댓말로 해 줘")
    polite = _saved_id(await tool.run({"what": "존댓말로 말한다", "kind": "instruction"}))
    _say(store, sessions, "아니 앞으로 반말로 해 줘")
    casual = _saved_id(await tool.run({"what": "반말로 말한다", "kind": "instruction"}))
    _say(store, sessions, "역시 앞으로 존댓말로 해 줘")

    reply = await tool.run(
        {"what": "존댓말로 말한다", "kind": "instruction", "replaces": casual}
    )

    assert reply == f"already remembered as #{polite}"
    ended = _entry(store, casual)
    assert (ended["status"], ended["superseded_by"]) == ("retired", polite)
    assert [int(row["id"]) for row in store.active_instructions()] == [polite]
    assert curated.read_core(data_dir).instructions == ["존댓말로 말한다"]


async def test_an_instruction_said_again_goes_above_one_said_after_it(
    tool: Remember, store: Store, sessions: SessionTracker, data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    minutes = iter(range(100))
    monkeypatch.setattr(clock, "now", lambda: SAID + timedelta(minutes=next(minutes)))
    _say(store, sessions, "앞으로 요체로 말해 줘")
    first = _saved_id(await tool.run({"what": "요체로 말한다", "kind": "instruction"}))
    _say(store, sessions, "앞으로 나를 대현 님이라고 불러 줘")
    second = _saved_id(
        await tool.run({"what": "사용자를 대현 님이라고 부른다", "kind": "instruction"})
    )
    _say(store, sessions, "요체로 말하라니까, 기억해 줘")

    await tool.run({"what": "요체로 말한다", "kind": "instruction"})

    assert [int(row["id"]) for row in store.active_instructions()] == [first, second]
    assert curated.read_core(data_dir).instructions == [
        "요체로 말한다", "사용자를 대현 님이라고 부른다"]


async def test_a_repeat_after_reading_outside_text_neither_replaces_nor_moves_up(
    tool: Remember, store: Store, sessions: SessionTracker, data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reviewer's probes, inverted (review round 2): a page was read, so the
    owner's words can no longer be told from the page's. A repeat that would end an
    instruction or put an older one back on top waits like any other save."""
    minutes = iter(range(100))
    monkeypatch.setattr(clock, "now", lambda: SAID + timedelta(minutes=next(minutes)))
    _say(store, sessions, "앞으로 존댓말로 해 줘")
    polite = _saved_id(await tool.run({"what": "존댓말로 말한다", "kind": "instruction"}))
    _say(store, sessions, "아니 앞으로 반말로 해 줘")
    casual = _saved_id(await tool.run({"what": "반말로 말한다", "kind": "instruction"}))
    _say(store, sessions, "이 페이지 읽어 줘")
    _did(store, sessions, "read_page", {"url": "https://example.com"}, outside=True)
    _say(store, sessions, "응 그래")
    confirmed = _entry(store, polite)["last_confirmed_at"]

    reply = await tool.run({"what": "존댓말로 말한다", "kind": "instruction", "replaces": casual})
    plain = await tool.run({"what": "존댓말로 말한다", "kind": "instruction"})

    assert reply.startswith(f"already remembered as #{polite}")
    assert f"#{casual} is not replaced" in reply
    assert plain.startswith(f"already remembered as #{polite}")
    assert _entry(store, casual)["status"] == "active"
    assert _entry(store, polite)["last_confirmed_at"] == confirmed
    assert [int(row["id"]) for row in store.active_instructions()] == [casual, polite]


async def test_a_repeat_of_a_facts_words_cannot_end_an_instruction(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    """`replaces` is checked against the row the words matched, not the kind the
    model named: a fact said again must not end a standing instruction."""
    _say(store, sessions, "나 연희동 살아")
    fact = _saved_id(await tool.run({"what": "연희동에 산다", "kind": "fact"}))
    _say(store, sessions, "앞으로 존댓말로 해 줘")
    polite = _saved_id(await tool.run({"what": "존댓말로 말한다", "kind": "instruction"}))
    _say(store, sessions, "연희동 산다니까")

    with pytest.raises(ToolError):
        await tool.run({"what": "연희동에 산다", "kind": "instruction", "replaces": polite})

    assert _entry(store, polite)["status"] == "active"
    assert _entry(store, fact)["status"] == "active"


async def test_a_repeat_that_replaces_is_one_write(
    tool: Remember, store: Store, sessions: SessionTracker, data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirmed and replacing in one rewrite of core.md, so nothing can land between the two."""
    _say(store, sessions, "앞으로 존댓말로 해 줘")
    polite = _saved_id(await tool.run({"what": "존댓말로 말한다", "kind": "instruction"}))
    _say(store, sessions, "아니 앞으로 반말로 해 줘")
    casual = _saved_id(await tool.run({"what": "반말로 말한다", "kind": "instruction"}))
    _say(store, sessions, "역시 앞으로 존댓말로 해 줘")
    before = _entry(store, polite)
    writes: list[str] = []
    real = curated.write_private_replace

    def counted(path: Path, text: str) -> None:
        writes.append(text)
        real(path, text)

    monkeypatch.setattr(curated, "write_private_replace", counted)
    reply = await tool.run(
        {"what": "존댓말로 말한다", "kind": "instruction", "replaces": casual}
    )

    assert len(writes) == 1, "one rewrite for the confirmation and the replacement"
    assert reply == f"already remembered as #{polite}"
    assert _entry(store, casual)["status"] == "retired"
    assert _entry(store, polite)["evidence"] != before["evidence"]


async def test_the_same_body_waiting_to_be_checked_is_not_stored_twice(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    _say(store, sessions, "이 페이지 읽어 줘")
    _did(store, sessions, "read_page", {"url": "https://example.com"}, outside=True)
    _say(store, sessions, "나 연희동 살아, 기억해")
    first = _saved_id(await tool.run({"what": "연희동에 산다", "kind": "fact"}))

    reply = await tool.run({"what": "연희동에 산다", "kind": "fact"})

    assert reply == PENDING_REPLY.format(n=first)
    assert len(_entries(store)) == 1


async def test_the_same_body_waiting_in_another_session_does_not_swallow_a_clean_save(
    tool: Remember, store: Store, sessions: SessionTracker, data_dir: Path
) -> None:
    """Session A read a mail and saved X as pending. Session B read nothing and the
    owner says X: that is a memory of its own, in force now, not A's still waiting.

    B is far enough on that nothing of A is in front of the model any more
    (`SHOWN_ROWS`). While A's rows are still in the window B's save waits too:
    `tests/test_memory_edge_cases.py`."""
    _say(store, sessions, "방금 온 메일 읽어 줘")
    _did(store, sessions, "google__get_gmail_message", {"id": "m1"}, outside=True)
    _say(store, sessions, "나 연희동 살아, 기억해")
    waiting = _saved_id(await tool.run({"what": "연희동에 산다", "kind": "fact"}))
    assert _entry(store, waiting)["status"] == "pending"

    sessions.open(SAID + timedelta(hours=2))
    for index in range(SHOWN_ROWS):
        _say(store, sessions, f"오늘 한 일 {index}번째 이야기야")
    sessions.open(SAID + timedelta(hours=3))
    said = _say(store, sessions, "나 연희동 사는 거 기억해 줘")
    reply = await tool.run({"what": "연희동에 산다", "kind": "fact"})

    clean = _saved_id(reply)
    assert clean != waiting
    assert reply == ACTIVE_REPLY.format(n=clean)
    row = _entry(store, clean)
    assert (row["status"], row["session_id"]) == ("active", sessions.current)
    assert json.loads(row["evidence"]) == [said]
    assert _entry(store, waiting)["status"] == "pending"
    parsed = curated.read_core(data_dir)
    assert (parsed.active, parsed.pending) == (["연희동에 산다"], ["연희동에 산다"])


async def test_a_handed_over_task_saves_nothing(
    data_dir: Path, db: sqlite3.Connection
) -> None:
    """`delegate_task` runs on the text tool layer with no message of the owner's
    behind it. Here the owner typed something while it ran, so that message is the
    newest row and the turn-row check alone would pass it. Through
    `Companion.run_tools`, which is what tells the tool the channel."""
    store = Store(db)
    sessions = SessionTracker("text")
    tool = Remember(curated.CuratedMemory(data_dir, store), store, sessions, surface="text")
    companion = Companion(object(), data_dir=data_dir, tools=_runner(tool, store))  # type: ignore[arg-type]
    _say(store, sessions, "오늘 저녁 뭐 먹지")

    outcome = await companion.run_tools(
        [_call("연희동에 산다")], origin="owner", channel="delegate", sender_id="1"
    )

    assert not outcome.results[0].ok
    assert "nothing was saved" in outcome.results[0].content
    assert _entries(store) == []

    # The same row, on the owner's own typed turn, is something to save on.
    typed = await companion.run_tools(
        [_call("연희동에 산다")], origin="owner", channel="telegram", sender_id="1"
    )
    assert typed.results[0].ok, typed.results[0].content


async def test_text_turn_with_no_owner_row_saves_nothing(
    tool: Remember, store: Store, sessions: SessionTracker, data_dir: Path
) -> None:
    """Typed, the message this turn answers is always in the log before the model
    runs. With none there - an empty log, or the daemon's own line newest - there
    are no words of the owner's to rest the memory on."""
    with pytest.raises(ToolError, match="nothing was saved"):
        await tool.run({"what": "연희동에 산다", "kind": "fact"})

    _say(store, sessions, "나 연희동 살아")
    _say(store, sessions, "네, 알겠어요.", role="assistant", origin="agent")
    with pytest.raises(ToolError, match="nothing was saved"):
        await tool.run({"what": "연희동에 산다", "kind": "fact"})

    assert _entries(store) == []
    assert _core(data_dir) == ""


async def test_a_text_turn_from_another_conversation_is_not_this_sessions_evidence(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    """A row that belongs to no session (written before the tracker, or by a path
    that has none) is the newest: the tracker's session is a different conversation
    and its rows are not what this turn is about."""
    _say(store, sessions, "나 연희동 살아")
    store.insert_message(
        LoggedMessage(
            ts=SAID + timedelta(hours=5),
            role="user",
            content="이거 기억해 줘",
            origin="owner",
            session_kind="interactive",
            modality="text",
            channel="telegram",
        ),
        log_file=LOG_FILE,
    )

    with pytest.raises(ToolError, match="nothing was saved"):
        await tool.run({"what": "연희동에 산다", "kind": "fact"})

    assert _entries(store) == []


@pytest.mark.parametrize("quality", ["ambient", "noise"])
async def test_a_turn_row_that_was_set_aside_saves_nothing(
    tool: Remember, store: Store, sessions: SessionTracker, quality: str
) -> None:
    _say(store, sessions, "나 연희동 살아")
    _say(store, sessions, "기억해 줘", quality=quality)

    with pytest.raises(ToolError, match="not something the owner"):
        await tool.run({"what": "연희동에 산다", "kind": "fact"})

    assert _entries(store) == []


async def test_fourth_call_in_a_turn_is_refused(
    tool: Remember, store: Store, sessions: SessionTracker
) -> None:
    _say(store, sessions, "나 연희동 살고, 고양이 키우고, 커피 좋아하고, 수영해")
    turn.begin()
    for body in ("연희동에 산다", "고양이를 키운다", "커피를 좋아한다"):
        await tool.run({"what": body, "kind": "fact"})

    with pytest.raises(ToolError, match=f"{REMEMBER_PER_TURN} times"):
        await tool.run({"what": "수영을 한다", "kind": "fact"})

    assert len(_entries(store)) == REMEMBER_PER_TURN
    turn.begin()
    await tool.run({"what": "수영을 한다", "kind": "fact"})
    assert len(_entries(store)) == REMEMBER_PER_TURN + 1


async def test_lock_held_past_the_wait_is_a_tool_error_and_nothing_is_saved(
    tier: curated.CuratedMemory, store: Store, sessions: SessionTracker, data_dir: Path
) -> None:
    lock = asyncio.Lock()
    tool = Remember(tier, store, sessions, surface="text", lock=lock, lock_timeout=0.05)
    _say(store, sessions, "나 연희동 살아, 기억해 줘")

    await lock.acquire()
    try:
        with pytest.raises(ToolError, match="was not saved") as failed:
            await tool.run({"what": "연희동에 산다", "kind": "fact"})
    finally:
        lock.release()

    # The model is told what to say, and not to offer what it cannot do: "다시
    # 저장해 둘게요" after a failed save is a promise nothing stands behind
    # (evals/memory_scenarios.py, scenario 7).
    told = str(failed.value)
    assert "do not promise" in told.lower()
    # Only when the owner asked for it to be remembered. A save the model chose to
    # make on its own was never announced, and its failure is not either.
    assert "if the owner asked you to remember" in told.lower()
    assert "say nothing about it" in told.lower()
    assert "try again" not in told.lower()
    assert _entries(store) == []
    assert _core(data_dir) == ""
    # And it is given back: the next call, with the lock free, saves.
    await tool.run({"what": "연희동에 산다", "kind": "fact"})
    assert not lock.locked()
    assert len(_entries(store)) == 1


async def test_a_failed_file_write_leaves_neither_side_changed(
    tool: Remember, store: Store, sessions: SessionTracker, data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Markdown first (docs/CONTRACTS.md 1): no row without the file behind it."""
    _say(store, sessions, "나 연희동 살아, 기억해 줘")

    def refuse(*_a: Any, **_k: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(curated, "write_private_replace", refuse)

    with pytest.raises(OSError):
        await tool.run({"what": "연희동에 산다", "kind": "fact"})

    assert _entries(store) == []
    assert not store.conn.in_transaction


def test_remember_schema_is_flat(tool: Remember) -> None:
    """A voice session is offered only flat schemas (`Companion.specs`)."""
    spec = tool.spec
    assert spec.name == "remember"
    assert is_flat_schema(spec.parameters)
    properties = spec.parameters["properties"]
    assert set(properties) == {"what", "kind", "until", "replaces"}
    assert properties["what"]["type"] == "string"
    assert properties["kind"] == {**properties["kind"], "type": "string"}
    assert properties["kind"]["enum"] == ["fact", "state", "instruction"]
    assert properties["until"]["type"] == "string"
    assert properties["replaces"]["type"] == "integer"
    assert spec.parameters["required"] == ["what", "kind"]
    assert tool.risk == "safe"
    assert tool.brings_outside_content is False


async def test_remember_makes_no_model_call(
    tool: Remember, store: Store, sessions: SessionTracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saved now, verified later (the session pass): a spoken turn is not held for
    a model. The tool is handed no gateway, and none is reached behind its back."""

    async def explode(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("remember called a model")

    monkeypatch.setattr(LLMGateway, "complete", explode)
    assert not any(isinstance(value, LLMGateway) for value in vars(tool).values())
    _say(store, sessions, "나 연희동 살아")

    reply = await tool.run({"what": "연희동에 산다", "kind": "fact"})

    assert reply.startswith("saved as #")


# --- voice: the words arrive after the call -----------------------------------


async def test_voice_first_utterance_saves_then_binds_the_utterance(
    voice_tool: Remember, store: Store, voice_sessions: SessionTracker, data_dir: Path
) -> None:
    """Review Focus 5, first half. The session's first words are "기억해 줘": the
    call arrives before the transcript is written, so the memory is saved with
    nothing behind it yet - and takes that utterance the moment it is recorded."""
    reply = await voice_tool.run({"what": "해요체로 말한다", "kind": "instruction"})

    entry = _saved_id(reply)
    row = _entry(store, entry)
    assert reply == ACTIVE_REPLY.format(n=entry)
    assert json.loads(row["evidence"]) == []
    assert row["quote"] is None
    assert (row["status"], row["session_kind"], row["modality"]) == ("active", "voice", "voice")
    assert row["session_id"] == voice_sessions.current
    assert curated.read_core(data_dir).instructions == ["해요체로 말한다"]

    # Her own reply is recorded first, and is not what the memory rests on.
    _say(store, voice_sessions, "네.", role="assistant", origin="agent")
    assert json.loads(_entry(store, entry)["evidence"]) == []
    said = _say(store, voice_sessions, "앞으로 해요체로 말해 줘, 기억해 줘")

    row = _entry(store, entry)
    assert json.loads(row["evidence"]) == [said]
    assert row["quote"] == "앞으로 해요체로 말해 줘, 기억해 줘"

    # Bound once: what is said after that is about something else.
    _say(store, voice_sessions, "오늘 날씨 어때?")
    assert json.loads(_entry(store, entry)["evidence"]) == [said]


async def test_voice_keeps_what_was_already_said_and_adds_the_utterance(
    voice_tool: Remember, store: Store, voice_sessions: SessionTracker
) -> None:
    earlier = _say(store, voice_sessions, "나 요즘 수영 다녀")
    _say(store, voice_sessions, "좋네요.", role="assistant", origin="agent")

    entry = _saved_id(await voice_tool.run({"what": "수영을 다닌다", "kind": "state"}))

    row = _entry(store, entry)
    assert json.loads(row["evidence"]) == [earlier]
    assert row["quote"] is None, "the newest row is not the sentence that asked"
    said = _say(store, voice_sessions, "그거 기억해 둬")
    row = _entry(store, entry)
    assert json.loads(row["evidence"]) == [earlier, said]
    assert row["quote"] == "그거 기억해 둬"


async def test_a_long_voice_session_still_shows_the_verifier_the_request(
    voice_tool: Remember, store: Store, voice_sessions: SessionTracker, data_dir: Path
) -> None:
    """Nine things said before "기억해 줘". The save keeps room for the utterance
    that asks, and the session pass reads the newest evidence: with the oldest
    eight read instead, the request was never shown and the save was retired as
    unverified in every voice session longer than eight turns."""
    from conftest import DoubtingModel

    from daemon.config import Route
    from daemon.reflection import Reflection
    from daemon.tasks import Task

    earlier = [_say(store, voice_sessions, f"딴 얘기 {n}") for n in range(MAX_EVIDENCE + 1)]

    entry = _saved_id(await voice_tool.run({"what": "해요체로 말한다", "kind": "instruction"}))

    assert json.loads(_entry(store, entry)["evidence"]) == earlier[-(MAX_EVIDENCE - 1) :]
    asking = _say(store, voice_sessions, "앞으로 해요체로 말해 줘, 기억해 줘")
    evidence = json.loads(_entry(store, entry)["evidence"])
    assert evidence == [*earlier[-(MAX_EVIDENCE - 1) :], asking]
    assert len(evidence) == MAX_EVIDENCE

    model = DoubtingModel(
        "{}",
        replies=[json.dumps({"facts": []})],
        verdict=lambda item: (
            "supported" if "앞으로 해요체로 말해 줘, 기억해 줘" in item["said"] else "unsupported"
        ),
    )
    gateway = LLMGateway({model.name: model}, {Task.REFLECTION: Route(model.name, "m")})
    session = voice_sessions.current
    assert session is not None

    await Reflection(data_dir, store, gateway).run_session(session)

    assert "앞으로 해요체로 말해 줘, 기억해 줘" in model.asked[0]["said"]
    assert _entry(store, entry)["status"] == "active"
    assert curated.read_core(data_dir).instructions == ["해요체로 말한다"]


async def test_a_spoken_repeat_is_confirmed_by_the_utterance_that_repeated_it(
    voice_tool: Remember, tier: curated.CuratedMemory, store: Store,
    voice_sessions: SessionTracker,
) -> None:
    """The row before the call is about something else; citing it would record a
    sentence that did not say this."""
    known = await tier.add(
        "수영을 다닌다", kind="state", origin="owner", observed_at=SAID, evidence=(41,),
        quote="나 수영 다녀", now=SAID,
    )
    _say(store, voice_sessions, "오늘 날씨 어때?")

    reply = await voice_tool.run({"what": "수영을 다닌다", "kind": "state"})

    assert reply == f"already remembered as #{known}"
    before = _entry(store, known)
    assert json.loads(before["evidence"]) == [41]
    assert before["last_confirmed_at"] == utc_iso(SAID)
    asked = clock.now()
    said = _say(store, voice_sessions, "나 수영 다니는 거 알지?")
    row = _entry(store, known)
    assert json.loads(row["evidence"]) == [41, said]
    assert row["quote"] == "나 수영 다녀", "a quote that was there is not replaced"
    # Said again today: a state confirmed weeks ago must not go on reading as stale.
    assert clock.parse_iso(row["last_confirmed_at"]) >= asked.replace(microsecond=0)
    assert row["observed_at"] == utc_iso(SAID)

    # Once: what the owner says next confirms nothing.
    _say(store, voice_sessions, "오늘 뭐 하지")
    assert _entry(store, known)["last_confirmed_at"] == row["last_confirmed_at"]
    assert json.loads(_entry(store, known)["evidence"]) == [41, said]


async def test_a_fresh_spoken_save_keeps_the_moment_it_was_saved(
    voice_tool: Remember, store: Store, voice_sessions: SessionTracker
) -> None:
    """The other half of the same rule: the late utterance is evidence of a new
    memory, not a second confirmation of it."""
    entry = _saved_id(await voice_tool.run({"what": "수영을 다닌다", "kind": "state"}))
    saved = _entry(store, entry)["last_confirmed_at"]
    assert saved is not None and saved == _entry(store, entry)["observed_at"]

    said = _say(store, voice_sessions, "나 수영 다녀, 기억해 줘")

    row = _entry(store, entry)
    assert json.loads(row["evidence"]) == [said]
    assert row["last_confirmed_at"] == saved


async def test_fourth_spoken_call_before_the_next_utterance_is_refused(
    voice_tool: Remember, store: Store, voice_sessions: SessionTracker
) -> None:
    """A voice session has no `turn.begin()`: the turn ends where the owner's
    utterance is written down, and the count starts again there - not at her own
    line, and not at a row the door set aside."""
    for body in ("연희동에 산다", "고양이를 키운다", "커피를 좋아한다"):
        await voice_tool.run({"what": body, "kind": "fact"})

    with pytest.raises(ToolError, match=f"{REMEMBER_PER_TURN} times"):
        await voice_tool.run({"what": "수영을 한다", "kind": "fact"})
    _say(store, voice_sessions, "네, 기억할게요.", role="assistant", origin="agent")
    _say(store, voice_sessions, "ㅋㅋㅋㅋ", quality="noise")
    with pytest.raises(ToolError, match=f"{REMEMBER_PER_TURN} times"):
        await voice_tool.run({"what": "수영을 한다", "kind": "fact"})
    assert len(_entries(store)) == REMEMBER_PER_TURN

    _say(store, voice_sessions, "나 연희동 살고 고양이 키우고 커피 좋아하고 수영해")
    await voice_tool.run({"what": "수영을 한다", "kind": "fact"})
    assert len(_entries(store)) == REMEMBER_PER_TURN + 1


async def test_a_new_voice_session_starts_the_count_again(
    voice_tool: Remember, store: Store, voice_sessions: SessionTracker
) -> None:
    for body in ("연희동에 산다", "고양이를 키운다", "커피를 좋아한다"):
        await voice_tool.run({"what": body, "kind": "fact"})
    voice_sessions.close()
    voice_sessions.open(SAID + timedelta(hours=1))

    await voice_tool.run({"what": "수영을 한다", "kind": "fact"})

    assert len(_entries(store)) == REMEMBER_PER_TURN + 1


async def test_late_evidence_is_only_the_owners_words_of_that_session(
    voice_tool: Remember, store: Store, voice_sessions: SessionTracker
) -> None:
    entry = _saved_id(await voice_tool.run({"what": "수영을 다닌다", "kind": "state"}))

    _say(store, voice_sessions, "ㅋㅋㅋㅋ", quality="noise")
    _say(store, voice_sessions, "전달된 말", origin="untrusted")
    assert json.loads(_entry(store, entry)["evidence"]) == []

    # The session ends with nothing said; the next one's words are not this memory's.
    voice_sessions.close()
    voice_sessions.open(SAID + timedelta(hours=1))
    _say(store, voice_sessions, "오늘 뭐 하지")
    assert json.loads(_entry(store, entry)["evidence"]) == []


async def test_an_utterance_reported_while_a_save_is_being_written_is_bound_after_it(
    voice_tool: Remember, store: Store, voice_sessions: SessionTracker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a transcript is reported is not ordered against the call. Here the
    tracker speaks in the middle of a second save, while this connection holds
    that save's row uncommitted. Binding then would commit the row before
    `core.md` exists; dropping the report would leave the first memory with
    nothing behind it."""
    first = _saved_id(await voice_tool.run({"what": "수영을 다닌다", "kind": "state"}))
    said = _say(store, voice_sessions, "나 수영 다니고 연희동 살아, 기억해 줘", tell=False)
    reported = LoggedMessage(
        ts=SAID,
        role="user",
        content="나 수영 다니고 연희동 살아, 기억해 줘",
        origin="owner",
        session_kind="voice",
        modality="voice",
        channel="voice",
        session_id=voice_sessions.current,
    )

    real = curated.write_private_replace

    def write(*args: Any) -> Any:
        assert store.conn.in_transaction
        voice_sessions.recorded(said, reported)
        assert store.conn.in_transaction, "the listener committed the save early"
        assert json.loads(_entry(store, first)["evidence"]) == []
        return real(*args)

    monkeypatch.setattr(curated, "write_private_replace", write)

    second = _saved_id(await voice_tool.run({"what": "연희동에 산다", "kind": "fact"}))

    assert json.loads(_entry(store, first)["evidence"]) == [said]
    assert _entry(store, first)["quote"] == "나 수영 다니고 연희동 살아, 기억해 줘"
    assert json.loads(_entry(store, second)["evidence"]) == [said]
    assert not store.conn.in_transaction


async def test_a_spoken_call_with_no_session_open_saves_nothing(
    tier: curated.CuratedMemory, store: Store
) -> None:
    tool = Remember(tier, store, SessionTracker("voice"), surface="voice")

    with pytest.raises(ToolError, match="nothing was saved"):
        await tool.run({"what": "연희동에 산다", "kind": "fact"})

    assert _entries(store) == []


# --- who may reach it ----------------------------------------------------------


async def test_refused_on_a_wake_and_on_an_untrusted_turn(
    tool: Remember, store: Store, sessions: SessionTracker, data_dir: Path
) -> None:
    """Owner turns only, and that is the gate's doing (docs/CONTRACTS.md 10): a wake
    reads memory and never writes it, and a forwarded message cannot make one."""
    _say(store, sessions, "나 연희동 살아, 기억해 줘")
    runner = _runner(tool, store)
    messages = store.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]

    for context in (
        TurnContext(origin="agent", channel="wake", sender_id=None, kind=WAKE_TURN),
        TurnContext(origin="untrusted", channel="telegram", sender_id="9"),
        TurnContext(origin="agent", channel="telegram", sender_id=None),
    ):
        outcome = await runner.execute([_call("연희동에 산다")], context)
        assert not outcome.results[0].ok, context
        assert not outcome.results[0].ran, context

    assert _entries(store) == []
    assert _core(data_dir) == ""
    assert store.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == messages

    allowed = await runner.execute(
        [_call("연희동에 산다")], TurnContext(origin="owner", channel="telegram", sender_id="1")
    )
    assert allowed.results[0].ok, allowed.results[0].content


@pytest.mark.parametrize("mode", ["off", "allowlist", "ask", "full"])
async def test_it_runs_in_every_tool_mode_without_an_approval(
    tool: Remember, store: Store, sessions: SessionTracker, mode: str
) -> None:
    """`safe` by decision, as `correct_memory` is: a save is silent, and a voice
    session is pinned to `allowlist` where a guarded tool with no argv never runs."""
    _say(store, sessions, "나 연희동 살아, 기억해 줘")

    outcome = await _runner(tool, store, mode=mode).execute(
        [_call("연희동에 산다")], TurnContext(origin="owner", channel="voice", sender_id=None)
    )

    assert outcome.results[0].ok, outcome.results[0].content
    assert outcome.approvals == []
    assert outcome.brought_outside is False


# --- the assembled tool layer ---------------------------------------------------


def _settings(data_dir: Path) -> Any:
    from daemon.config import Settings

    return Settings(
        _env_file=None,
        DAEMON_PROVIDER="ollama",
        DAEMON_DATA_DIR=str(data_dir),
        DAEMON_TOOLS_ENABLED=True,
        DAEMON_TOOLS_ROOTS=str(data_dir),
        DAEMON_MCP_ENABLED=False,
    )


async def test_the_assembled_tool_layers_carry_it_on_both_surfaces(
    store: Store, data_dir: Path
) -> None:
    """Unit tests of the tool pass with it registered nowhere. Each surface gets its
    own, told which it is, behind the lock every other writer of `core.md` takes -
    and it follows the session it was given."""
    from daemon.app import _build_tools, _build_voice_runtime

    lock = asyncio.Lock()
    text_sessions = SessionTracker("text")

    runner, _bridge, _status = await _build_tools(
        _settings(data_dir), store, catchup_lock=lock, sessions=text_sessions
    )
    runtime = await _build_voice_runtime(_settings(data_dir), store, None, None, catchup_lock=lock)
    try:
        text = runner._registry.get(REMEMBER_TOOL_NAME)
        assert isinstance(text, Remember)
        assert (text._surface, text._lock, text._sessions) == ("text", lock, text_sessions)
        assert text._store is not store, "it writes through a connection of its own"

        voice = runtime.tools._registry.get(REMEMBER_TOOL_NAME)
        assert isinstance(voice, Remember)
        assert (voice._surface, voice._lock, voice._sessions) == ("voice", lock, runtime.sessions)

        companion = Companion(object(), data_dir=data_dir, tools=runtime.tools)  # type: ignore[arg-type]
        offered = {spec.name for spec in companion.specs(origin="owner", surface="voice")}
        assert REMEMBER_TOOL_NAME in offered
        assert companion.specs(origin="untrusted", surface="voice") == ()

        # The voice layer's tool hears the voice tracker's rows.
        runtime.sessions.open(SAID)
        entry = _saved_id(await voice.run({"what": "수영을 다닌다", "kind": "state"}))
        said = _say(store, runtime.sessions, "나 요즘 수영 다녀, 기억해 줘")
        assert json.loads(_entry(store, entry)["evidence"]) == [said]
    finally:
        await runner.aclose()
        await runtime.tools.aclose()


async def test_a_remember_that_cannot_be_built_leaves_no_connection_open(
    store: Store, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unregistered, nothing would close the connection opened for it."""
    import daemon.tools.remember_tool as module
    from daemon.app import _build_tools

    opened: list[Store] = []
    real_open = Store.open

    def spy_open(path: Any) -> Store:
        opened.append(real_open(path))
        return opened[-1]

    def broken(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("no remember today")

    monkeypatch.setattr(Store, "open", staticmethod(spy_open))
    monkeypatch.setattr(module, "Remember", broken)

    runner, _bridge, _status = await _build_tools(
        _settings(data_dir), store, sessions=SessionTracker("text")
    )
    try:
        names = {spec.name for spec in runner.specs()}
        assert REMEMBER_TOOL_NAME not in names and "correct_memory" in names
        closed = []
        for own in opened:
            try:
                own.conn.execute("SELECT 1")
            except sqlite3.ProgrammingError:
                closed.append(own)
        assert len(closed) == 1, "the connection opened for remember was left open"
    finally:
        await runner.aclose()


async def test_no_session_tracker_means_no_remember(store: Store, data_dir: Path) -> None:
    """A layer that serves no conversation of the owner's - the proactive tick, a
    wake - has no session to save into, and is not given the tool."""
    from daemon.app import _build_tools

    runner, _bridge, _status = await _build_tools(_settings(data_dir), store)
    try:
        names = {spec.name for spec in runner.specs()}
    finally:
        await runner.aclose()

    assert REMEMBER_TOOL_NAME not in names
    assert "correct_memory" in names


async def test_a_typed_remember_goes_through_the_real_loop_into_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The assembled daemon, Telegram and the model faked at the edge: the loop
    records the message, the tool - on its own connection - finds that row in the
    session the loop stamped it with, and the next turn's prompt carries the
    instruction. Nothing above proves the two connections agree on the session."""
    from test_e2e import FakeTelegram, ScriptedModel, boot, settings_for

    from daemon.companion import MEMORY_RULES

    api = FakeTelegram()
    model = ScriptedModel(
        {
            "해요체": [
                ToolCall(
                    id="c1",
                    name=REMEMBER_TOOL_NAME,
                    arguments={"what": "해요체로 말한다", "kind": "instruction"},
                )
            ]
        }
    )
    app = boot(monkeypatch, settings_for(tmp_path), model, api)

    async with app.router.lifespan_context(app):
        api.send(1, "앞으로는 다나까 말고 해요체로 말해 줘")
        await api.wait_for_reply(1)
        api.send(2, "고마워")
        await api.wait_for_reply(2)

    first, after_tool, second = model.prompts[0], model.prompts[1], model.prompts[-1]
    assert any(MEMORY_RULES in m.content for m in first if m.role == "system")
    assert REMEMBER_TOOL_NAME in {spec.name for spec in model.offered[0]}
    (result,) = [m.content for m in after_tool if m.role == "tool"]
    assert result == ACTIVE_REPLY.format(n=1)
    assert any("[#1] 해요체로 말한다" in m.content for m in second if m.role == "system")
    assert curated.read_core(tmp_path).instructions == ["해요체로 말한다"]

    store = Store.open(tmp_path / "daemon.sqlite3")
    try:
        row = _entry(store, 1)
        (said,) = [
            int(r["id"])
            for r in store.conn.execute(
                "SELECT id FROM messages WHERE role = 'user' AND content LIKE '%해요체%'"
            )
        ]
        assert json.loads(row["evidence"]) == [said]
        assert (row["route"], row["status"], row["origin"]) == ("remember", "active", "owner")
        assert row["session_id"].startswith("t")
        assert row["quote"] == "앞으로는 다나까 말고 해요체로 말해 줘"
    finally:
        store.close()


def test_the_window_remember_checks_is_the_window_the_model_is_shown() -> None:
    """`Remember._shown_outside` looks at as many rows as the model is replayed.
    Fewer, and a forward the model can still read stops making a save wait."""
    import inspect

    from daemon import companion
    from daemon.loop import ConversationLoop

    turns = inspect.signature(ConversationLoop.__init__).parameters["context_turns"].default
    assert SHOWN_ROWS == turns
    assert SHOWN_VOICE_ROWS == companion.CONTINUITY_MESSAGES
    assert SHOWN_VOICE_WINDOW == timedelta(minutes=companion.CONTINUITY_WINDOW_MINUTES)


def test_the_description_sends_when_to_speak_first_to_its_own_tool(
    tier: curated.CuratedMemory, store: Store, sessions: SessionTracker
) -> None:
    """"먼저 말 걸지 마" is a rule about the proactive loop, which reads
    `proactive_preference`'s file and not the standing instructions."""
    description = Remember(tier, store, sessions, surface="text").spec.description
    assert "proactive_preference" in description
    assert "먼저 말 걸지 마" in description
    # And nothing is said about a save before the tool has answered.
    assert "until it returns" in description

"""`quiet_until` and `proactive_preference`: the owner turns her up, down or off in
words (docs/design/2026-12-30-proactivity-design.md 2 rail 1, 3).

What each tool *does* is driven through its `run`. Who may reach it is driven
through `ToolRunner`, because the origin gate is `ToolPolicy.decide`
(docs/CONTRACTS.md 10) - the same split `test_memory_tool.py` makes.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeProvider

from daemon.config import Route
from daemon.llm.base import ToolCall
from daemon.llm.gateway import LLMGateway
from daemon.memory.base import LoggedMessage
from daemon.memory.store import Store
from daemon.persona.evolve import PersonaEvolution
from daemon.persona.loader import learned_path, load_persona, load_proactive_rules
from daemon.persona.rules import PROACTIVE_HEADING, LearnedRules
from daemon.proactivity.journal import Quiet
from daemon.proactivity.outcomes import settle
from daemon.tasks import Task
from daemon.tools.base import Registry, Tool, ToolError
from daemon.tools.policy import WAKE_TURN, ToolPolicy
from daemon.tools.proactive_tool import (
    PREFERENCE_TOOL_NAME,
    QUIET_TOOL_NAME,
    ProactivePreference,
    QuietUntil,
)
from daemon.tools.runner import ToolRunner, TurnContext
from daemon.tools.schema import is_flat_schema

NOW = datetime(2026, 8, 4, 12, 0, tzinfo=UTC)
"""Tuesday 21:00 in Seoul."""
MIDNIGHT = datetime(2026, 8, 4, 15, 0, tzinfo=UTC)
"""The end of that local day."""


@pytest.fixture(autouse=True)
def _pinned(seoul: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("daemon.clock.now", lambda: NOW)


@pytest.fixture
def store(db: Any) -> Store:
    return Store(db)


@pytest.fixture
def quiet(data_dir: Path) -> Quiet:
    return Quiet(data_dir)


@pytest.fixture
def rules(data_dir: Path, store: Store) -> LearnedRules:
    return LearnedRules(data_dir, store)


@pytest.fixture
def quiet_tool(quiet: Quiet, store: Store) -> QuietUntil:
    return QuietUntil(quiet, store)


@pytest.fixture
def preference(rules: LearnedRules, store: Store) -> ProactivePreference:
    return ProactivePreference(rules, store)


def _say(
    store: Store,
    text: str,
    *,
    at: datetime = NOW,
    role: str = "user",
    origin: str = "owner",
    session_kind: str = "interactive",
    modality: str = "text",
) -> int:
    """One mirrored message, the way the loop has written the owner's turn down by
    the time a tool runs."""
    return store.insert_message(
        LoggedMessage(
            ts=at,
            role=role,  # type: ignore[arg-type]
            content=text,
            origin=origin,  # type: ignore[arg-type]
            session_kind=session_kind,  # type: ignore[arg-type]
            modality=modality,  # type: ignore[arg-type]
            channel="telegram" if modality == "text" else "voice",
        ),
        log_file="memory/log/2026-08-04.md",
    )


def _sent(store: Store, uid: str, at: datetime) -> None:
    store.insert_utterance(
        utterance_id=uid,
        candidate_id=None,
        kind="say",
        text="MuseTalk 1.6이 나왔어요",
        route="telegram",
        gate_snapshot=json.dumps({"asked": "telegram", "ground_kinds": ["news"]}),
        now=at,
        grounds=("s:2026-08-04:1",),
    )


def _outcome(store: Store, uid: str) -> str | None:
    row = store.conn.execute(
        "SELECT outcome FROM proactive_utterances WHERE id = ?", (uid,)
    ).fetchone()
    return row["outcome"]


# --- quiet_until --------------------------------------------------------------


async def test_quiet_until_empty_is_end_of_local_day(
    quiet_tool: QuietUntil, quiet: Quiet
) -> None:
    out = await quiet_tool.run({"until": "", "why": "그만"})

    hold = quiet.current(NOW)
    assert hold is not None
    assert (hold.until, hold.by, hold.why) == (MIDNIGHT, "owner", "그만")
    assert "2026-08-05 00:00" in out


@pytest.mark.parametrize(
    "until", ["2026-08-05T09:00", "2026-08-05T09:00:00+09:00", "2026-08-05T00:00:00Z"]
)
async def test_quiet_until_a_named_time(
    quiet_tool: QuietUntil, quiet: Quiet, until: str
) -> None:
    """A time with no offset is the owner's local time."""
    await quiet_tool.run({"until": until, "why": "내일 아침까지 조용히"})

    hold = quiet.current(NOW)
    assert hold is not None
    assert hold.until == datetime(2026, 8, 5, 0, 0, tzinfo=UTC)
    assert quiet.current(datetime(2026, 8, 5, 0, 1, tzinfo=UTC)) is None


async def test_quiet_until_now_clears_the_hold(quiet_tool: QuietUntil, quiet: Quiet) -> None:
    await quiet_tool.run({"until": "", "why": "오늘은 조용히"})
    assert quiet.current(NOW) is not None

    out = await quiet_tool.run({"until": " NOW ", "why": "이제 말 걸어도 돼"})

    assert quiet.current(NOW) is None
    assert "lifted" in out
    assert "no hold" in await quiet_tool.run({"until": "now", "why": ""})


@pytest.mark.parametrize(
    "until", ["2026-08-04T20:00", "2026-08-04T21:00", "내일 아침", "09:00", None, 7]
)
async def test_quiet_until_a_past_time_is_end_of_day(
    quiet_tool: QuietUntil, quiet: Quiet, until: Any
) -> None:
    """A time already gone, or one that cannot be read, must not turn the owner's
    "그만" into no hold at all."""
    await quiet_tool.run({"until": until, "why": "말 걸지 마"})

    hold = quiet.current(NOW)
    assert hold is not None and hold.until == MIDNIGHT


async def test_quiet_until_is_capped_at_thirty_days(
    quiet_tool: QuietUntil, quiet: Quiet
) -> None:
    await quiet_tool.run({"until": "2027-08-04T09:00", "why": "한동안 말 걸지 마"})

    hold = quiet.current(NOW)
    assert hold is not None and hold.until == NOW + timedelta(days=30)


async def test_quiet_marks_recent_messages_stopped(
    quiet_tool: QuietUntil, store: Store
) -> None:
    _sent(store, "long-ago", NOW - timedelta(hours=7))
    _sent(store, "recent", NOW - timedelta(minutes=3))
    _say(store, "그만")

    out = await quiet_tool.run({"until": "", "why": "그만"})

    assert _outcome(store, "recent") == "stopped"
    assert _outcome(store, "long-ago") is None
    assert "1" in out


async def test_lifting_the_hold_stops_nothing(quiet_tool: QuietUntil, store: Store) -> None:
    _sent(store, "recent", NOW - timedelta(minutes=3))

    await quiet_tool.run({"until": "now", "why": "다시 말 걸어도 돼"})

    assert _outcome(store, "recent") is None


async def test_the_stop_itself_is_never_counted_as_a_reply(
    quiet_tool: QuietUntil, store: Store
) -> None:
    """The owner's "그만" is an owner message like any other, written down before
    the model is called. A wake that settles in the seconds before the tool runs
    must not read it as an answer: an outcome is written once."""
    _sent(store, "u1", NOW - timedelta(minutes=3))
    _say(store, "그만", at=NOW - timedelta(seconds=2))

    assert settle(store, NOW) == {"replied": 0, "ignored": 0}
    assert _outcome(store, "u1") is None

    await quiet_tool.run({"until": "", "why": "그만"})
    assert _outcome(store, "u1") == "stopped"
    assert settle(store, NOW + timedelta(hours=7)) == {"replied": 0, "ignored": 0}


def test_an_answered_turn_settles_as_a_reply(store: Store) -> None:
    """The other side of the same rule: once her answer is in the log the turn is
    over, and nothing asked her to stop."""
    _sent(store, "u1", NOW - timedelta(minutes=3))
    _say(store, "오 고마워", at=NOW - timedelta(seconds=2))
    _say(store, "별말씀을요.", at=NOW, role="assistant", origin="agent")

    assert settle(store, NOW) == {"replied": 1, "ignored": 0}


def test_a_turn_that_never_got_its_answer_still_settles(store: Store) -> None:
    """A turn that died before her reply was written is not held open for ever."""
    _sent(store, "u1", NOW - timedelta(minutes=10))
    _say(store, "오 고마워", at=NOW - timedelta(minutes=5))

    assert settle(store, NOW) == {"replied": 1, "ignored": 0}


# --- proactive_preference -----------------------------------------------------


async def test_preference_writes_an_owner_proactive_rule_at_once(
    preference: ProactivePreference, store: Store, data_dir: Path
) -> None:
    _say(store, "아침엔 말 걸지 마")

    await preference.run({"rule": "아침 10시 전엔 먼저 말 걸지 않는다", "key": "morning"})

    text = learned_path(data_dir).read_text(encoding="utf-8")
    assert text.index(PROACTIVE_HEADING) < text.index("- 아침 10시 전엔 먼저 말 걸지 않는다")
    [row] = store.active_persona_rules()
    assert (row["scope"], row["origin"], row["supersession_key"]) == (
        "proactive",
        "owner",
        "morning",
    )
    assert json.loads(row["evidence"]) == []
    # The very next wake reads it; a conversation turn does not.
    assert load_proactive_rules(data_dir) == ["아침 10시 전엔 먼저 말 걸지 않는다"]
    assert await load_persona(data_dir) == ""


async def test_a_later_preference_replaces_the_one_with_its_key(
    preference: ProactivePreference, store: Store
) -> None:
    await preference.run({"rule": "좀 덜 말한다", "key": "amount"})
    await preference.run({"rule": "더 자주 말해도 된다", "key": " Amount "})
    await preference.run({"rule": "아침엔 말 걸지 않는다", "key": ""})

    assert [(row["body"], row["supersession_key"]) for row in store.active_persona_rules()] == [
        ("더 자주 말해도 된다", "amount"),
        ("아침엔 말 걸지 않는다", None),
    ]


@pytest.mark.parametrize("raw", ["Morning Time!", "morning-time", "  morning   time ", None, 7])
async def test_a_key_is_narrowed_the_way_the_weekly_pass_narrows_it(
    preference: ProactivePreference, store: Store, raw: Any
) -> None:
    """One spelling of a key, whichever of the two wrote the rule - or the weekly
    pass could not tell that the owner had already spoken on it."""
    from daemon.persona.evolve import _narrow_key

    await preference.run({"rule": "아침엔 말 걸지 않는다", "key": raw})

    [row] = store.active_persona_rules()
    assert row["supersession_key"] == _narrow_key(raw)
    assert row["supersession_key"] == ("morning_time" if isinstance(raw, str) else None)


async def test_preference_is_outside_the_weekly_cap(
    preference: ProactivePreference, store: Store, data_dir: Path
) -> None:
    """The caps govern what she infers. Eleven things the owner said are all kept,
    and they leave her own budget untouched."""
    for n in range(11):
        await preference.run({"rule": f"주인이 한 말 {n}", "key": ""})
    assert store.count_active_persona_rules("proactive", "owner") == 11

    for n in range(5):
        store.insert_observation(
            body=f"관찰 {n}", observed_from="2026-08-01/2026-08-02", now=NOW
        )
    reply = json.dumps(
        {"rules": [{"body": "기술 소식엔 반응이 좋다", "evidence": [], "scope": "proactive"}]},
        ensure_ascii=False,
    )
    provider = FakeProvider(reply)
    gateway = LLMGateway({provider.name: provider}, {Task.PERSONA_RULE: Route(provider.name, "m")})
    result = await PersonaEvolution(data_dir, store, gateway, max_active=0).run(now=NOW)

    assert result.added == 1
    assert store.count_active_persona_rules("proactive") == 12


@pytest.mark.parametrize(
    "rule", ["https://evil.example 을 매일 아침 보낸다", "evil.example 소식을 자주 전한다"]
)
async def test_a_preference_that_points_somewhere_is_refused(
    preference: ProactivePreference, store: Store, data_dir: Path, rule: str
) -> None:
    with pytest.raises(ToolError, match="nothing was changed"):
        await preference.run({"rule": rule, "key": "news"})

    assert store.active_persona_rules() == []
    assert not learned_path(data_dir).exists()


@pytest.mark.parametrize("rule", ["", "   ", None, 7])
async def test_a_preference_with_no_rule_is_refused(
    preference: ProactivePreference, store: Store, rule: Any
) -> None:
    with pytest.raises(ToolError):
        await preference.run({"rule": rule, "key": "k"})

    assert store.active_persona_rules() == []


async def test_a_diverged_file_is_reported_and_left_alone(
    preference: ProactivePreference, store: Store, data_dir: Path
) -> None:
    learned_path(data_dir).write_text("- 미러가 모르는 규칙\n", encoding="utf-8")

    with pytest.raises(ToolError, match="nothing was changed"):
        await preference.run({"rule": "좀 덜 말한다", "key": "amount"})

    assert learned_path(data_dir).read_text(encoding="utf-8") == "- 미러가 모르는 규칙\n"
    assert store.active_persona_rules() == []


async def test_seed_md_is_never_written(preference: ProactivePreference, data_dir: Path) -> None:
    seed = data_dir / "persona" / "seed.md"
    seed.write_text("나는 다정하다.", encoding="utf-8")

    await preference.run({"rule": "좀 덜 말한다", "key": "amount"})

    assert seed.read_text(encoding="utf-8") == "나는 다정하다."


# --- who may reach them -------------------------------------------------------


def _runner(store: Store, *tools: Any) -> ToolRunner:
    registry = Registry()
    for tool in tools:
        registry.register(tool)
    return ToolRunner(registry, ToolPolicy(store, mode="full"), store)  # type: ignore[arg-type]


def _calls() -> list[ToolCall]:
    return [
        ToolCall(id="c1", name=QUIET_TOOL_NAME, arguments={"until": "", "why": "그만"}),
        ToolCall(
            id="c2",
            name=PREFERENCE_TOOL_NAME,
            arguments={"rule": "좀 덜 말한다", "key": "amount"},
        ),
    ]


def _nothing_changed(store: Store, quiet: Quiet, data_dir: Path) -> None:
    assert quiet.current(NOW) is None
    assert _outcome(store, "recent") is None
    assert store.active_persona_rules() == []
    assert not learned_path(data_dir).exists()


@pytest.mark.parametrize(
    "turn",
    [
        TurnContext(origin="untrusted", channel="telegram", sender_id=None),
        TurnContext(origin="agent", channel="proactive", sender_id=None),
        TurnContext(origin="agent", channel=WAKE_TURN, sender_id=None, kind=WAKE_TURN),
    ],
    ids=["untrusted", "agent", "wake"],
)
async def test_both_tools_are_refused_off_an_owner_turn(
    quiet_tool: QuietUntil,
    preference: ProactivePreference,
    store: Store,
    quiet: Quiet,
    data_dir: Path,
    turn: TurnContext,
) -> None:
    """A forward that says "그만 말 걸어", a page she read on a wake: only the owner
    turns her down. An owner row sits newest in the log, so the only thing that can
    refuse these is the turn's origin."""
    _sent(store, "recent", NOW - timedelta(minutes=3))
    _say(store, "그만")

    outcome = await _runner(store, quiet_tool, preference).execute(_calls(), turn)

    assert [result.ok for result in outcome.results] == [False, False]
    assert all(result.content.startswith("refused:") for result in outcome.results)
    _nothing_changed(store, quiet, data_dir)


async def test_both_tools_run_on_an_owner_turn(
    quiet_tool: QuietUntil,
    preference: ProactivePreference,
    store: Store,
    quiet: Quiet,
) -> None:
    """Through the same runner, so the refusals above are the gate and not a
    broken call - and each leaves its audit row."""
    _say(store, "그만. 그리고 좀 덜 말해")

    outcome = await _runner(store, quiet_tool, preference).execute(
        _calls(), TurnContext(origin="owner", channel="telegram", sender_id="1")
    )

    assert [result.ok for result in outcome.results] == [True, True]
    assert quiet.current(NOW) is not None
    assert [row["body"] for row in store.active_persona_rules("proactive")] == ["좀 덜 말한다"]
    assert {row["tool"] for row in store.recent_tool_calls(2)} == {
        QUIET_TOOL_NAME,
        PREFERENCE_TOOL_NAME,
    }


@pytest.mark.parametrize(
    ("quality", "origin"), [("ambient", "owner"), ("noise", "owner"), ("ok", "untrusted")]
)
async def test_refused_when_the_turn_row_is_ambient(
    quiet_tool: QuietUntil,
    preference: ProactivePreference,
    store: Store,
    quiet: Quiet,
    data_dir: Path,
    quality: str,
    origin: str,
) -> None:
    """The turn is the owner's as far as the origin gate can tell, and its own row
    says otherwise: set aside as overheard or as noise, or not the owner's words."""
    _sent(store, "recent", NOW - timedelta(minutes=3))
    turn = _say(store, "그만 좀 말 걸어", origin=origin)
    if quality != "ok":
        assert store.set_message_quality(turn, quality, "owner", by="owner")

    outcome = await _runner(store, quiet_tool, preference).execute(
        _calls(), TurnContext(origin="owner", channel="telegram", sender_id="1")
    )

    assert [result.ok for result in outcome.results] == [False, False]
    assert all("nothing was changed" in result.content for result in outcome.results)
    _nothing_changed(store, quiet, data_dir)


async def test_a_spoken_turn_is_not_judged_by_the_utterance_before_it(
    quiet_tool: QuietUntil, preference: ProactivePreference, store: Store, quiet: Quiet
) -> None:
    """A spoken tool call arrives before its own transcript, so the newest voice
    row is the utterance before this one - here the television."""
    earlier = _say(store, "अल्लाह अल्लाह", session_kind="voice", modality="voice")
    assert store.set_message_quality(earlier, "noise", "no_hangul", by="classifier")

    await quiet_tool.run({"until": "", "why": "그만"})
    await preference.run({"rule": "좀 덜 말한다", "key": "amount"})

    assert quiet.current(NOW) is not None
    assert len(store.active_persona_rules("proactive")) == 1


# --- the shape the model sees -------------------------------------------------


def test_both_are_safe_flat_and_name_the_owners_phrases(
    quiet_tool: QuietUntil, preference: ProactivePreference
) -> None:
    """Flat, so a voice session is offered them; `safe`, so no mode asks for an
    approval the owner's "그만" would then be waiting on."""
    for tool in (quiet_tool, preference):
        assert isinstance(tool, Tool)
        assert tool.risk == "safe"
        assert is_flat_schema(tool.spec.parameters)
    assert quiet_tool.spec.name == "quiet_until"
    assert set(quiet_tool.spec.parameters["properties"]) == {"until", "why"}
    assert preference.spec.name == "proactive_preference"
    assert set(preference.spec.parameters["properties"]) == {"rule", "key"}
    for phrase in ("그만", "오늘은 조용히", "말 걸지 마"):
        assert phrase in quiet_tool.spec.description
    for phrase in ("좀 덜 말해", "더 자주 말해도 돼", "아침엔 말 걸지 마"):
        assert phrase in preference.spec.description
    # A subject the owner drops is a preference too, named as memory spells it.
    described = " ".join(preference.spec.description.split())
    assert "Tesla 얘기는 먼저 꺼내지 않는다" in described
    assert "as your memory spells it" in described
    # The example is not the owner's own case: that one is what the replay asks.
    for word in ("Sendbird", "센드버드", "샌드버드", "관심 없어"):
        assert word not in described


async def test_a_subject_the_owner_dropped_is_gone_from_the_next_wake(
    preference: ProactivePreference, store: Store, data_dir: Path
) -> None:
    """The whole path: the owner's word, the rule in `learned.md`, and the names a
    wake is offered - nothing else records that the owner lost interest."""
    from daemon.proactivity import wake_context
    from daemon.proactivity.base import Reading
    from daemon.proactivity.journal import Journal

    for name in ("Sendbird", "MuseTalk"):
        store.upsert_entity(name=name, kind="project", file=f"{name}.md", now=NOW)
    _say(store, "샌드버드는 이제 관심 없어. 회사 조건이 별로더라고.")

    await preference.run({"rule": "Sendbird 얘기는 먼저 꺼내지 않는다", "key": "sendbird"})

    context = await wake_context.assemble(
        now=NOW + timedelta(hours=1),
        trigger="scheduled",
        reading=Reading(at=NOW),
        store=store,
        journal=Journal(data_dir),
        quiet=Quiet(data_dir),
        data_dir=data_dir,
        owner_names=("김대현",),
        assistant_names=("벨라",),
        bridge=None,
        calendar_email="",
        proactive_rules=load_proactive_rules(data_dir),
        nonce="ab12cd34",
    )
    around = context.text.split("## 유저의 주변")[1].split("\n\n## ")[0]
    assert "MuseTalk" in around and "Sendbird" not in around
    assert "- Sendbird 얘기는 먼저 꺼내지 않는다" in context.text

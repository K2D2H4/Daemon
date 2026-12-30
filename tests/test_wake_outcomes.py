"""What a wake may do: say, offer, hold, stay quiet, name its next wake - and the
three rails every message passes on the way out."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from daemon.channels.base import OutboundMessage
from daemon.llm.base import ToolCall
from daemon.memory.base import LoggedMessage, RecalledItem
from daemon.memory.store import Store
from daemon.memory.writer import FileMemoryWriter
from daemon.proactivity import agenda, rails
from daemon.proactivity.base import Reading
from daemon.proactivity.delivery import ProactiveDelivery
from daemon.proactivity.grounds import resolve
from daemon.proactivity.journal import Held, Journal, Quiet, SearchHit, Sent, WakeEntry
from daemon.proactivity.wake_tools import (
    SAY_MAX_CHARS,
    Hold,
    NextWakeIn,
    Offer,
    Say,
    StayQuiet,
    WakeSession,
    wake_registry,
)
from daemon.tools.base import Registry, ToolError
from daemon.tools.policy import (
    WAKE_OUTCOME_TOOLS,
    WAKE_TOOLS,
    WAKE_TURN,
    ToolPolicy,
)
from daemon.tools.runner import ToolRunner, TurnContext

NOW = datetime(2026, 8, 3, 5, 0, tzinfo=UTC)
"""14:00 in Seoul: the middle of a local day, so no case here sits on its edge by accident."""

UNGROUNDED = "근거가 없는 말은 보내지 않는다"
NEWS_URL = "https://example.com/musetalk-1-6"


@pytest.fixture(autouse=True)
def _seoul(seoul: None) -> None:
    """The fuse and the quiet hold are both per local day."""


class FakeChannel:
    name = "fake"

    def __init__(self, *, fail: bool = False) -> None:
        self.sent: list[OutboundMessage] = []
        self.fail = fail

    async def send(self, message: OutboundMessage) -> None:
        if self.fail:
            raise RuntimeError("telegram is unreachable")
        self.sent.append(message)


class FakeSpeaker:
    def __init__(self, *, works: bool = True) -> None:
        self.said: list[str] = []
        self.works = works

    async def say(self, text: str) -> bool:
        self.said.append(text)
        return self.works

    async def aclose(self) -> None:
        return None


class FakeRecall:
    async def search(self, query: str, *, limit: int = 8) -> list[RecalledItem]:
        return []


class FakeSearcher:
    async def search(self, query: str) -> list[Any]:
        return []


class FakeBridge:
    async def call(self, server: str, name: str, arguments: dict) -> str:
        return ""


def clear(**changes: Any) -> Reading:
    """A reading with nothing in the way of the speaker, then `changes`."""
    fields: dict[str, Any] = {
        "at": NOW,
        "idle_seconds": 5.0,
        "foreground_app": "Warp",
        "mic_busy": False,
        "output_busy": False,
        "output_muted": False,
    }
    return Reading(**{**fields, **changes})


class World:
    """One wake's surroundings, built the way `wake_registry` will be handed them."""

    def __init__(self, db: sqlite3.Connection, data_dir: Path) -> None:
        self.store = Store(db)
        self.data_dir = data_dir
        self.channel = FakeChannel()
        self.speaker = FakeSpeaker()
        self.journal = Journal(data_dir)
        self.quiet = Quiet(data_dir)
        self.delivery = ProactiveDelivery(
            self.store,
            FileMemoryWriter(data_dir, self.store),
            channel=self.channel,
            speaker=self.speaker,
        )
        self.session = WakeSession(now=NOW, reading=clear(), journal=self.journal)

    def say(self, *, voice_enabled: bool = True) -> Say:
        return Say(
            self.session,
            store=self.store,
            delivery=self.delivery,
            quiet=self.quiet,
            voice_enabled=voice_enabled,
        )

    def offer(self) -> Offer:
        return Offer(
            self.session,
            store=self.store,
            delivery=self.delivery,
            quiet=self.quiet,
            voice_enabled=True,
        )

    def hold(self) -> Hold:
        return Hold(self.session, store=self.store)

    def fact(self, body: str = "MuseTalk 립싱크를 붙이는 중이다") -> str:
        entry_id = self.store.insert_entry(
            body=body,
            importance=5,
            trigger_phrases=[],
            origin="owner",
            session_kind="interactive",
            modality="text",
            now=NOW - timedelta(days=3),
        )
        return f"f:{entry_id}"

    def message(self, content: str = "이번 주까진 립싱크 달아줄게", *, quality: str = "ok") -> str:
        message_id = self.store.insert_message(
            LoggedMessage(
                ts=NOW - timedelta(hours=5),
                role="user",
                content=content,
                origin="owner",
                session_kind="voice",
                modality="voice",
                channel="voice",
            ),
            log_file="2026-08-03.md",
            quality=quality,
        )
        return f"m:{message_id}"

    def searched(self, ago: timedelta, url: str = NEWS_URL) -> str:
        """A search hit an earlier wake wrote to the journal, `ago` before now."""
        at = NOW - ago
        hit = SearchHit(self.journal.next_hit_id(at), "MuseTalk 1.6 공개", url, "새 버전")
        self.journal.append(WakeEntry(at=at, trigger="scheduled", hits=(hit,)))
        return hit.id

    def rows(self) -> list[sqlite3.Row]:
        return self.store.utterances_since(since=NOW - timedelta(days=2))

    def logged(self) -> list[sqlite3.Row]:
        return self.store.conn.execute(
            "SELECT * FROM messages WHERE session_kind = 'proactive' ORDER BY id"
        ).fetchall()


@pytest.fixture
def world(db: sqlite3.Connection, data_dir: Path) -> World:
    return World(db, data_dir)


def args(text: str = "립싱크는 어떻게 됐어요?", *grounds: str, channel: str = "telegram") -> dict:
    return {"text": text, "channel": channel, "why": "오전에 한 약속", "grounds": list(grounds)}


def nothing_sent(world: World) -> bool:
    return (
        not world.channel.sent
        and not world.speaker.said
        and not world.rows()
        and not world.logged()
        and not world.session.sent
    )


# --- grounding ----------------------------------------------------------------


async def test_say_without_grounds_is_refused_and_nothing_is_sent(world: World) -> None:
    with pytest.raises(ToolError) as refused:
        await world.say().run(args())

    assert UNGROUNDED in str(refused.value)
    assert nothing_sent(world)
    assert len(world.session.refused) == 1
    assert UNGROUNDED in world.session.refused[0]
    # A hold reads the journal for what she would have said (§ "Note for later").
    assert "립싱크는 어떻게 됐어요?" in world.session.refused[0]


async def test_say_with_an_unknown_fact_id_is_refused(world: World) -> None:
    known = world.fact()

    with pytest.raises(ToolError) as refused:
        await world.say().run(args("립싱크 어때요?", known, "f:9999"))

    assert UNGROUNDED in str(refused.value)
    assert "f:9999" in str(refused.value), "she is told which id failed"
    assert known not in str(refused.value)
    assert nothing_sent(world)


async def test_say_citing_a_retired_fact_is_refused(world: World) -> None:
    ground = world.fact()
    world.store.set_entry_status(
        int(ground[2:]), "retired", when=NOW - timedelta(hours=1), reason="끝남", by="owner"
    )

    with pytest.raises(ToolError) as refused:
        await world.say().run(args("립싱크 어때요?", ground))

    assert UNGROUNDED in str(refused.value)
    assert nothing_sent(world)


async def test_say_citing_a_fact_past_its_end_date_is_refused(world: World) -> None:
    """Still `active` in the mirror until `expire_due` runs; not offered as current."""
    entry_id = world.store.insert_entry(
        body="8월 1일 부산행 비행기",
        importance=5,
        trigger_phrases=[],
        origin="owner",
        session_kind="interactive",
        modality="text",
        now=NOW - timedelta(days=5),
        valid_until="2026-08-01",
    )

    with pytest.raises(ToolError):
        await world.say().run(args("비행기 잘 타셨어요?", f"f:{entry_id}"))

    assert nothing_sent(world)


async def test_say_citing_an_ambient_row_is_refused(world: World) -> None:
    ground = world.message("오늘 저녁 뭐 먹지", quality="ambient")

    with pytest.raises(ToolError) as refused:
        await world.say().run(args("저녁 정하셨어요?", ground))

    assert UNGROUNDED in str(refused.value) and ground in str(refused.value)
    assert nothing_sent(world)


async def test_say_citing_her_own_proactive_line_is_refused(world: World) -> None:
    """Having spoken is not a reason to speak again. A forwarded line the door
    labelled `ok` is still something real to talk about."""

    def row(session_kind: str, origin: str, role: str) -> str:
        message_id = world.store.insert_message(
            LoggedMessage(
                ts=NOW - timedelta(hours=5), role=role, content="립싱크는 어떻게 됐어요?",  # type: ignore[arg-type]
                origin=origin, session_kind=session_kind, modality="text", channel="telegram",  # type: ignore[arg-type]
            ),
            log_file="2026-08-03.md",
        )
        return f"m:{message_id}"

    own = row("proactive", "agent", "assistant")
    forwarded = row("interactive", "untrusted", "user")

    with pytest.raises(ToolError) as refused:
        await world.say().run(args("아까 물어본 거요.", own))
    assert UNGROUNDED in str(refused.value) and own in str(refused.value)
    assert not world.channel.sent and not world.rows() and not world.session.sent

    await world.say().run(args("전달해 주신 글 봤어요.", forwarded))
    assert len(world.channel.sent) == 1


async def test_say_citing_an_ok_message_is_sent(world: World) -> None:
    ground = world.message()

    await world.say().run(args("립싱크는 어떻게 됐어요?", ground))

    assert [m.text for m in world.channel.sent] == ["립싱크는 어떻게 됐어요?"]


async def test_an_id_copied_with_its_brackets_still_resolves(world: World) -> None:
    """She is shown `[f:12]`; copying it whole is not a reason to refuse a real ground."""
    ground = world.fact()

    await world.say().run(args("립싱크는 어떻게 됐어요?", f" [{ground}] "))

    assert json.loads(world.rows()[0]["grounds"]) == [ground]


async def test_say_citing_yesterdays_search_hit_is_sent(world: World) -> None:
    ground = world.searched(timedelta(hours=24))

    await world.say().run(args("MuseTalk 1.6이 나왔대요.", ground))

    assert [m.text for m in world.channel.sent] == ["MuseTalk 1.6이 나왔대요."]


async def test_say_citing_a_49_hour_old_search_hit_is_refused(world: World) -> None:
    ground = world.searched(timedelta(hours=49))

    with pytest.raises(ToolError) as refused:
        await world.say().run(args("MuseTalk 1.6이 나왔대요.", ground))

    assert UNGROUNDED in str(refused.value) and ground in str(refused.value)
    assert nothing_sent(world)


async def test_say_citing_this_wakes_own_search_hit_is_sent(world: World) -> None:
    """The journal does not have this wake's hits until the wake ends."""
    hit = SearchHit(world.journal.next_hit_id(NOW), "MuseTalk 1.6 공개", NEWS_URL, "새 버전")
    world.session.hits[hit.id] = hit

    await world.say().run(args("MuseTalk 1.6이 나왔대요.", hit.id))

    assert len(world.channel.sent) == 1


async def test_say_citing_an_event_listed_in_this_wake_is_sent(world: World) -> None:
    world.session.events["e:1"] = agenda.Event("면접", NOW + timedelta(minutes=30))

    await world.say().run(args("30분 뒤 면접이에요.", "e:1"))
    with pytest.raises(ToolError):
        await world.say().run(args("회의가 있어요.", "e:2"))

    assert len(world.channel.sent) == 1


async def test_malformed_grounds_are_refused_not_a_crash(world: World) -> None:
    ground = world.fact()

    for grounds in (ground, [1], None, [""], ["f:1; DROP"], ["x:1"], ["f:-1"], [[ground]]):
        with pytest.raises(ToolError):
            await world.say().run({**args("립싱크 어때요?"), "grounds": grounds})

    assert nothing_sent(world)


def test_resolve_names_the_kind_of_each_ground(world: World) -> None:
    fact, message = world.fact(), world.message()
    news = world.searched(timedelta(hours=1))
    world.session.events["e:1"] = agenda.Event("면접", NOW + timedelta(minutes=30))
    later = NOW + timedelta(hours=3)
    held = Held(world.journal.next_held_id(NOW), "소식 전하기", (news, fact), later)
    world.journal.append(
        WakeEntry(at=NOW - timedelta(minutes=30), trigger="scheduled", held=(held,))
    )

    def kind(ground: str) -> str | None:
        return resolve(ground, session=world.session, store=world.store)

    assert kind(fact) == "fact"
    assert kind(message) == "thread"
    assert kind("e:1") == "event"
    assert kind(news) == "news"
    assert kind(held.id) == "news", "a held item is about what its first ground is about"
    for unknown in ("", "f:", "f:abc", "m:9999", "e:9", "s:2026-08-03:99", "h:2026-08-03:99",
                    "https://example.com", fact.upper()):
        assert kind(unknown) is None


def test_a_fact_or_message_from_after_now_does_not_resolve(world: World) -> None:
    """A replay steps the clock through this code: nothing later than `now` is real yet."""
    fact, message = world.fact(), world.message()
    world.session.now = NOW - timedelta(days=7)

    assert resolve(fact, session=world.session, store=world.store) is None
    assert resolve(message, session=world.session, store=world.store) is None


async def test_an_expired_or_already_cited_held_item_is_no_ground(world: World) -> None:
    fact = world.fact()
    earlier = NOW - timedelta(hours=2)
    next_id = world.journal.next_held_id
    stale = Held(next_id(earlier), "지난 것", (fact,), NOW - timedelta(minutes=1))
    used = Held(next_id(earlier), "이미 한 말", (fact,), NOW + timedelta(hours=3))
    told = Sent("u-1", "say", "telegram", "이미 한 말", "", (used.id,))
    world.journal.append(
        WakeEntry(at=earlier, trigger="scheduled", held=(stale, used), sent=(told,))
    )

    for ground in (stale.id, used.id):
        with pytest.raises(ToolError):
            await world.say().run(args("다시 한 번.", ground))

    assert nothing_sent(world)


# --- a link she was told to send (Review Focus 4) -----------------------------


async def test_url_not_from_a_cited_result_is_refused(world: World) -> None:
    fact = world.fact()
    news = world.searched(timedelta(hours=1))
    uncited = world.searched(timedelta(hours=2), "https://other.example.org/b")

    for text, grounds in (
        ("자세한 건 https://evil.example/x 에서 보세요.", (fact,)),
        ("evil.example 에 들어가 보세요.", (fact,)),
        ("@evil_bot 에게 물어보세요.", (fact,)),
        # A result she did not cite is not this message's source.
        ("https://other.example.org/b", (news,)),
        # The cited address with more attached is a different address.
        (f"{NEWS_URL}?q=비밀", (news,)),
        (f"{NEWS_URL}/../login", (news,)),
        (f"{NEWS_URL}에서 보세요", (news,)),
        (f"({NEWS_URL})", (news,)),
        (f"{NEWS_URL} 그리고 https://evil.example/x", (news,)),
    ):
        with pytest.raises(ToolError) as refused:
            await world.say().run(args(text, *grounds))
        assert UNGROUNDED not in str(refused.value), text
        with pytest.raises(ToolError):
            await world.offer().run(args(text, *grounds))

    assert uncited != news
    assert nothing_sent(world)
    assert len(world.session.refused) == 18


async def test_url_of_a_cited_result_is_sent(world: World) -> None:
    news = world.searched(timedelta(hours=1))
    text = f"MuseTalk 1.6이 나왔대요.\n{NEWS_URL}"

    await world.say().run(args(text, news))

    assert [m.text for m in world.channel.sent] == [text]


# --- rail 1: the owner's word -------------------------------------------------


async def test_say_during_a_quiet_hold_is_refused_but_hold_works(world: World) -> None:
    ground = world.fact()
    world.quiet.set(None, by="owner", why="그만", now=NOW - timedelta(hours=1))

    with pytest.raises(ToolError):
        await world.say().run(args("립싱크 어때요?", ground))
    with pytest.raises(ToolError):
        await world.offer().run(args("정리해 둘까요?", ground))
    answer = await world.hold().run(
        {"text": "립싱크 어떻게 됐는지 묻기", "grounds": [ground], "expires_in_minutes": 180,
         "why": "지금은 조용히 하라고 하셨다"}
    )

    assert nothing_sent(world)
    assert len(world.session.refused) == 2
    [held] = world.session.held
    assert held.id in answer
    assert held.text == "립싱크 어떻게 됐는지 묻기" and held.grounds == (ground,)
    assert held.expires_at == NOW + timedelta(minutes=180)


async def test_a_hold_that_has_ended_no_longer_refuses(world: World) -> None:
    ground = world.fact()
    ended = NOW - timedelta(minutes=1)
    world.quiet.set(ended, by="owner", why="그만", now=NOW - timedelta(hours=1))

    await world.say().run(args("립싱크 어때요?", ground))

    assert len(world.channel.sent) == 1


async def test_an_unreadable_quiet_file_refuses_the_say(world: World) -> None:
    """`Quiet.current` fails closed; an error reading the file is not "no hold"."""
    ground = world.fact()

    class Unreadable:
        def current(self, now: datetime) -> None:
            raise PermissionError("quiet.md")

    tool = Say(world.session, store=world.store, delivery=world.delivery,
               quiet=Unreadable(), voice_enabled=True)  # type: ignore[arg-type]
    with pytest.raises(ToolError):
        await tool.run(args("립싱크 어때요?", ground))

    assert nothing_sent(world)
    assert len(world.session.refused) == 1


# --- rail 3: the fuse ---------------------------------------------------------


def _spoken(world: World, n: int, *, at: datetime, kind: str = "say") -> None:
    for index in range(n):
        world.store.insert_utterance(
            utterance_id=f"{kind}-{at:%d%H}-{index}", candidate_id=None, kind=kind,
            text="이전 말", route="telegram", gate_snapshot="{}", now=at,
        )


async def test_thirty_first_message_of_the_day_is_refused(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    ground = world.fact()
    _spoken(world, 20, at=NOW - timedelta(hours=2))
    _spoken(world, 9, at=NOW - timedelta(hours=1), kind="offer")
    # Neither counts: the old pipeline's kinds, and yesterday's messages (23:00 KST).
    _spoken(world, 5, at=NOW - timedelta(hours=3), kind="open_loop")
    _spoken(world, 5, at=NOW - timedelta(hours=15))
    assert rails.messages_today(world.store, NOW) == 29
    # A replay an hour and a half back has not sent the nine offers yet.
    assert rails.messages_today(world.store, NOW - timedelta(minutes=90)) == 20

    await world.say().run(args("서른 번째.", ground))
    with caplog.at_level(logging.ERROR), pytest.raises(ToolError):
        await world.say().run(args("서른한 번째.", ground))

    assert [m.text for m in world.channel.sent] == ["서른 번째."]
    assert rails.messages_today(world.store, NOW) == rails.MAX_MESSAGES_PER_DAY == 30
    assert any(record.levelno == logging.ERROR for record in caplog.records)
    # Tomorrow is a new day.
    assert rails.messages_today(world.store, NOW + timedelta(hours=10)) == 0


def test_wakes_today_counts_this_local_day_up_to_now(world: World) -> None:
    for ago in (timedelta(hours=15), timedelta(hours=13), timedelta(hours=1)):
        world.journal.append(WakeEntry(at=NOW - ago, trigger="scheduled"))
    world.journal.append(WakeEntry(at=NOW + timedelta(hours=1), trigger="scheduled"))

    # 23:00 yesterday is not today; 01:00 and 13:00 are; 15:00 has not happened yet.
    assert rails.wakes_today(world.journal, NOW) == 2
    assert rails.MAX_WAKES_PER_DAY == 100


async def test_a_message_longer_than_500_characters_is_refused(world: World) -> None:
    ground = world.fact()

    with pytest.raises(ToolError):
        await world.say().run(args("가" * (SAY_MAX_CHARS + 1), ground))
    await world.say().run(args("가" * SAY_MAX_CHARS, ground))

    assert SAY_MAX_CHARS == 500
    assert len(world.channel.sent) == 1


async def test_an_empty_message_is_refused(world: World) -> None:
    ground = world.fact()

    for text in ("", "   \n", None, 7):
        with pytest.raises(ToolError):
            await world.say().run({**args("x", ground), "text": text})

    assert nothing_sent(world)


# --- rail 2: no voice into a call or a meeting --------------------------------


async def _said_on(world: World, channel: str) -> sqlite3.Row:
    await world.say().run(args("30분 뒤 면접이에요.", world.fact(), channel=channel))
    [row] = world.rows()
    return row


async def test_voice_is_downgraded_when_the_mic_is_busy(world: World) -> None:
    world.session.reading = clear(mic_busy=True)

    row = await _said_on(world, "voice")

    assert row["route"] == "telegram"
    assert world.speaker.said == []
    assert [m.text for m in world.channel.sent] == ["30분 뒤 면접이에요."]
    assert "mic" in json.loads(row["gate_snapshot"])["route_why"]


async def test_voice_is_downgraded_when_zoom_is_in_front(world: World) -> None:
    world.session.reading = clear(foreground_app="zoom.us")

    row = await _said_on(world, "both")

    assert row["route"] == "telegram"
    assert world.speaker.said == []
    assert "zoom" in json.loads(row["gate_snapshot"])["route_why"]


@pytest.mark.parametrize(
    "changes",
    [
        {"mic_busy": None},
        {"output_busy": None},
        {"output_muted": None},
        {"output_muted": True},
        {"output_busy": True},
        # None only ever means the probe failed (`presence.py`), never "no app".
        {"foreground_app": None},
        # Nobody there to hear it: unknown presence, away, a locked screen.
        {"idle_seconds": None},
        {"idle_seconds": 600.0},
        {"screen_locked": True},
    ],
)
async def test_voice_is_downgraded_when_presence_is_unreadable_or_muted(
    world: World, changes: dict[str, Any]
) -> None:
    """Review Focus 2: a probe that could not answer is not a probe that said no."""
    world.session.reading = clear(**changes)

    for channel in ("voice", "both"):
        route, why = rails.voice_route(channel, world.session.reading, voice_enabled=True)  # type: ignore[arg-type]
        assert route == "telegram" and why
    row = await _said_on(world, "voice")

    assert row["route"] == "telegram"
    assert world.speaker.said == [], "nothing is spoken to nobody"
    assert len(world.channel.sent) == 1


async def test_voice_is_downgraded_when_voice_is_switched_off(world: World) -> None:
    await world.say(voice_enabled=False).run(
        args("30분 뒤 면접이에요.", world.fact(), channel="voice")
    )

    assert world.speaker.said == []
    assert world.rows()[0]["route"] == "telegram"


async def test_voice_goes_out_when_nothing_is_in_the_way(world: World) -> None:
    ground = world.fact()

    await world.say().run(args("30분 뒤 면접이에요.", ground, channel="voice"))
    await world.say().run(args("자료는 챙기셨어요?", ground, channel="both"))
    await world.say().run(args("글로만.", ground, channel="telegram"))

    assert world.speaker.said == ["30분 뒤 면접이에요.", "자료는 챙기셨어요?"]
    assert [m.text for m in world.channel.sent] == ["자료는 챙기셨어요?", "글로만."]
    assert sorted(row["route"] for row in world.rows()) == ["both", "local_speaker", "telegram"]
    assert [sent.route for sent in world.session.sent] == ["local_speaker", "both", "telegram"]
    assert rails.voice_route("telegram", clear(), voice_enabled=True) == ("telegram", None)
    assert rails.voice_route("voice", clear(), voice_enabled=True) == ("local_speaker", None)
    assert rails.voice_route("both", clear(), voice_enabled=True) == ("both", None)


async def test_an_unknown_channel_is_refused(world: World) -> None:
    with pytest.raises(ToolError):
        await world.say().run(args("x", world.fact(), channel="email"))

    assert nothing_sent(world)


# --- what a sent message leaves behind ----------------------------------------


async def test_offer_stores_no_arguments(world: World) -> None:
    ground = world.fact()
    text = "내일 회의 자료 노션에 정리해 둘까요?"

    await world.offer().run(
        {**args(text, ground), "action": {"tool": "notion__create_page", "title": "x"}}
    )

    [row] = world.rows()
    assert row["kind"] == "offer"
    assert row["text"] == text
    assert row["candidate_id"] is None
    assert [m["content"] for m in world.logged()] == [text], "the logged message is exactly `text`"
    assert "notion__create_page" not in json.dumps([dict(r) for r in world.rows()])
    [sent] = world.session.sent
    assert sent.kind == "offer" and sent.text == text
    # The same label buttons a `say` gets.
    assert world.channel.sent[0].labelable and world.channel.sent[0].utterance_id == row["id"]


async def test_sent_row_carries_grounds_and_route(world: World) -> None:
    fact, news = world.fact(), world.searched(timedelta(hours=1))

    answer = await world.say().run(args("MuseTalk 1.6이 나왔대요.", news, fact, news))

    [row] = world.rows()
    assert row["kind"] == "say"
    assert json.loads(row["grounds"]) == [news, fact]
    assert row["route"] == "telegram"
    assert row["spoken_at"] == "2026-08-03T05:00:00Z"
    snapshot = json.loads(row["gate_snapshot"])
    assert snapshot["ground_kinds"] == ["news", "fact"]
    assert snapshot["asked"] == "telegram" and snapshot["foreground_app"] == "Warp"
    [sent] = world.session.sent
    assert sent == Sent(row["id"], "say", "telegram", "MuseTalk 1.6이 나왔대요.", "오전에 한 약속",
                        (news, fact))
    assert world.logged()[0]["origin"] == "agent"
    assert "telegram" in answer


async def test_undelivered_say_leaves_no_row(world: World) -> None:
    world.channel.fail = True

    with pytest.raises(ToolError):
        await world.say().run(args("립싱크 어때요?", world.fact()))

    assert nothing_sent(world)
    assert len(world.session.refused) == 1


async def test_a_dead_speaker_leaves_no_row_either(world: World) -> None:
    world.speaker.works = False

    with pytest.raises(ToolError):
        await world.say().run(args("립싱크 어때요?", world.fact(), channel="voice"))

    assert not world.rows() and not world.logged() and not world.session.sent


# --- hold ---------------------------------------------------------------------


async def test_hold_needs_grounds_too(world: World) -> None:
    for grounds in ([], ["f:9999"]):
        with pytest.raises(ToolError) as refused:
            await world.hold().run(
                {"text": "나중에", "grounds": grounds, "expires_in_minutes": 60, "why": ""}
            )
        assert UNGROUNDED in str(refused.value)

    assert world.session.held == []


async def test_hold_expiry_is_clamped(world: World) -> None:
    ground = world.fact()

    for minutes in (1, 100_000):
        await world.hold().run(
            {"text": "나중에", "grounds": [ground], "expires_in_minutes": minutes, "why": ""}
        )
    with pytest.raises(ToolError):
        await world.hold().run(
            {"text": "나중에", "grounds": [ground], "expires_in_minutes": "soon", "why": ""}
        )

    first, second = world.session.held
    assert first.expires_at == NOW + timedelta(minutes=15)
    assert second.expires_at == NOW + timedelta(hours=24)
    assert first.id == "h:2026-08-03:1" and second.id == "h:2026-08-03:2"


async def test_an_item_held_in_this_wake_can_be_cited_in_it(world: World) -> None:
    ground = world.fact()
    await world.hold().run(
        {"text": "립싱크 묻기", "grounds": [ground], "expires_in_minutes": 60, "why": ""}
    )
    [held] = world.session.held

    assert resolve(held.id, session=world.session, store=world.store) == "fact"
    await world.say().run(args("립싱크는 어떻게 됐어요?", held.id))
    # Said once: like an item the journal shows as cited, it is off the list.
    with pytest.raises(ToolError):
        await world.say().run(args("립싱크는 어떻게 됐어요?", held.id))

    assert len(world.channel.sent) == 1


# --- stay_quiet, next_wake_in -------------------------------------------------


async def test_stay_quiet_records_its_why(world: World) -> None:
    tool = StayQuiet(world.session)

    with pytest.raises(ToolError):
        await tool.run({"why": "  "})
    assert world.session.quiet_why is None
    await tool.run({"why": "회의 중이라 지금은 방해가 된다"})

    assert world.session.quiet_why == "회의 중이라 지금은 방해가 된다"
    assert nothing_sent(world)


async def test_next_wake_in_is_clamped(world: World) -> None:
    tool = NextWakeIn(world.session)

    await tool.run({"minutes": 5, "why": "곧"})
    assert world.session.next_wake == (timedelta(minutes=15), "곧")
    await tool.run({"minutes": 1000, "why": "내일"})
    assert world.session.next_wake == (timedelta(minutes=360), "내일")
    await tool.run({"minutes": 90, "why": "면접 30분 전에 다시 볼게"})
    assert world.session.next_wake == (timedelta(minutes=90), "면접 30분 전에 다시 볼게")

    for minutes in ("soon", None, True, 12.5):
        with pytest.raises(ToolError):
            await tool.run({"minutes": minutes, "why": ""})
    assert world.session.next_wake == (timedelta(minutes=90), "면접 30분 전에 다시 볼게")


# --- the registry -------------------------------------------------------------


def registry_for(world: World, **changes: Any) -> Registry:
    options: dict[str, Any] = {
        "store": world.store,
        "delivery": world.delivery,
        "quiet": world.quiet,
        "recall": FakeRecall(),
        "bridge": FakeBridge(),
        "searcher": FakeSearcher(),
        "calendar_email": "owner@example.com",
        "notes_dir": world.data_dir,
        "voice_enabled": True,
        "tools_enabled": True,
    }
    return wake_registry(world.session, **{**options, **changes})


def test_registry_without_tools_has_only_the_four_outcomes(world: World) -> None:
    registry = registry_for(world, tools_enabled=False)

    assert set(registry.names()) == WAKE_OUTCOME_TOOLS
    assert set(registry.names()) == {"say", "offer", "stay_quiet", "next_wake_in"}


def test_registry_with_everything_has_exactly_the_nine(world: World) -> None:
    registry = registry_for(world)

    assert set(registry.names()) == WAKE_TOOLS
    assert len(registry) == 9
    assert all(registry.get(name).risk == "safe" for name in registry.names())  # type: ignore[union-attr]


def test_notes_read_is_not_offered_without_a_root(world: World) -> None:
    assert "notes_read" not in registry_for(world, notes_dir=None).names()


def test_each_reading_tool_needs_what_it_reads(world: World) -> None:
    no_bridge = registry_for(world, bridge=None).names()
    assert "calendar_read" not in no_bridge and "web_search" in no_bridge
    assert "calendar_read" not in registry_for(world, calendar_email="").names()
    # Gemini only: with no searcher the wake simply has no search.
    no_searcher = registry_for(world, searcher=None).names()
    assert "web_search" not in no_searcher and "calendar_read" in no_searcher
    assert "recall" not in registry_for(world, recall=None).names()
    assert "hold" in registry_for(world, recall=None, bridge=None, notes_dir=None).names()


async def test_the_outcome_tools_run_through_the_runner_on_a_wake_turn(world: World) -> None:
    """As the wake will reach them. A refusal is a failed result she reads, with an
    audit row, and with the tools switched off the four outcomes still run."""
    ground = world.fact()
    registry = registry_for(world, tools_enabled=False)
    runner = ToolRunner(registry, ToolPolicy(world.store, mode="ask", enabled=False), world.store)
    wake = TurnContext(origin="agent", channel="proactive_wake", sender_id=None, kind=WAKE_TURN)

    outcome = await runner.execute(
        [
            ToolCall(id="1", name="say", arguments=args("아무 말.")),
            ToolCall(id="2", name="say", arguments=args("립싱크는 어떻게 됐어요?", ground)),
            ToolCall(id="3", name="next_wake_in", arguments={"minutes": "soon", "why": ""}),
            ToolCall(id="4", name="next_wake_in", arguments={"minutes": 60, "why": "한 시간 뒤"}),
        ],
        wake,
    )

    assert [result.ok for result in outcome.results] == [False, True, False, True]
    assert UNGROUNDED in outcome.results[0].content
    assert [m.text for m in world.channel.sent] == ["립싱크는 어떻게 됐어요?"]
    assert len(world.store.recent_tool_calls()) == 4

    owner = TurnContext(origin="owner", channel="telegram", sender_id="1")
    refused = await runner.execute(
        [ToolCall(id="5", name="say", arguments=args("한 번 더.", ground))], owner
    )
    assert not refused.results[0].ok
    assert len(world.channel.sent) == 1

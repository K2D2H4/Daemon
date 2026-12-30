"""Delivering a proactive utterance, and what it records.

The interesting cases are the failures. A half-delivered utterance decides whether
the day's budget was spent, whether the user can label it, and whether the daemon's
own voice becomes evidence for the next time it decides to speak.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from daemon.channels.base import OutboundMessage
from daemon.memory.base import LoggedMessage
from daemon.memory.store import Store
from daemon.memory.writer import FileMemoryWriter
from daemon.proactivity.base import Candidate, Reading, Utterance, Verdict
from daemon.proactivity.delivery import ProactiveDelivery

NOW = datetime(2026, 8, 4, 12, 0, tzinfo=UTC)
SAID = Utterance(text="발표 어떻게 됐어?")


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


def reading() -> Reading:
    return Reading(
        at=NOW, idle_seconds=5.0, foreground_app="Warp", mic_busy=False, output_busy=False
    )


def verdict(delivery: str = "telegram") -> Verdict:
    return Verdict(allowed=True, why="ok", reading=reading(), delivery=delivery)  # type: ignore[arg-type]


@pytest.fixture
def store(db: Any) -> Store:
    return Store(db)


def candidate(store: Store) -> Candidate:
    cid = store.insert_candidate(
        kind="open_loop", reason="발표 시각이 지났다", payload="{}", now=NOW
    )
    return Candidate(kind="open_loop", reason="발표 시각이 지났다", id=cid)


def delivery_for(
    store: Store, data_dir: Path, **kwargs: Any
) -> tuple[ProactiveDelivery, FileMemoryWriter]:
    memory = FileMemoryWriter(data_dir, store)
    return ProactiveDelivery(store, memory, **kwargs), memory


# --- the happy paths --------------------------------------------------------


async def test_a_telegram_utterance_is_recorded_and_labelable(
    store: Store, data_dir: Path
) -> None:
    channel = FakeChannel()
    delivery, _ = delivery_for(store, data_dir, channel=channel)

    result = await delivery.deliver(candidate(store), SAID, verdict(), now=NOW)

    assert result.route == "telegram"
    sent = channel.sent[0]
    assert sent.text == "발표 어떻게 됐어?"
    # Without both of these the label clock never starts (docs/PLAN.md 8.1).
    assert sent.labelable is True
    assert sent.utterance_id == result.utterance_id
    # Unsolicited: it answers no request, so the channel picks its owner.
    assert sent.recipient_id is None


async def test_both_routes_speak_and_send_the_same_words(
    store: Store, data_dir: Path
) -> None:
    """docs/PLAN.md 6.3: answering a speaker on a keyboard is awkward without a
    thread to answer in, and a line nobody heard is lost otherwise."""
    channel, speaker = FakeChannel(), FakeSpeaker()
    delivery, _ = delivery_for(store, data_dir, channel=channel, speaker=speaker)

    result = await delivery.deliver(candidate(store), SAID, verdict("both"), now=NOW)

    assert result.route == "both"
    assert speaker.said == ["발표 어떻게 됐어?"]
    assert [m.text for m in channel.sent] == ["발표 어떻게 됐어?"]


async def test_the_gate_snapshot_is_stored_with_the_utterance(
    store: Store, data_dir: Path
) -> None:
    """The column exists so a bad call can be diagnosed later instead of guessed
    at, which means the reading has to survive the trip."""
    import json

    delivery, _ = delivery_for(store, data_dir, channel=FakeChannel())

    await delivery.deliver(candidate(store), SAID, verdict(), now=NOW)

    row = store.utterances_since(since=NOW)[0]
    snapshot = json.loads(row["gate_snapshot"])
    assert snapshot["why"] == "ok"
    assert snapshot["foreground_app"] == "Warp"
    assert snapshot["idle_seconds"] == 5.0


async def test_the_candidate_is_marked_fired(store: Store, data_dir: Path) -> None:
    delivery, _ = delivery_for(store, data_dir, channel=FakeChannel())
    target = candidate(store)

    await delivery.deliver(target, SAID, verdict(), now=NOW)

    assert store.due_candidates(now=NOW) == []


# --- the hygiene guarantee --------------------------------------------------


async def test_the_utterance_is_logged_so_the_next_turn_has_context(
    store: Store, data_dir: Path
) -> None:
    """"잘 됐어" answering a question that is not in the history reads as a non
    sequitur."""
    delivery, memory = delivery_for(store, data_dir, channel=FakeChannel())

    await delivery.deliver(candidate(store), SAID, verdict(), now=NOW)

    recent = await memory.recent()
    assert [m.content for m in recent] == ["발표 어떻게 됐어?"]


async def test_the_daemons_own_utterance_cannot_become_its_own_evidence(
    store: Store, data_dir: Path
) -> None:
    """Hygiene rule 1 (docs/PLAN.md 4.2) filters on `session_kind`, so this is the
    field that stops speaking from being its own excuse to speak: it must not reset
    the silence clock, and reflection must not read it back as something the user
    said.
    """
    delivery, _ = delivery_for(store, data_dir, channel=FakeChannel())

    await delivery.deliver(candidate(store), SAID, verdict(), now=NOW)

    row = store.utterances_since(since=NOW)[0]
    assert row["kind"] == "open_loop"
    # The three reads the generators use, and the one reflection uses.
    assert store.last_conversation_at() is None
    assert store.conversation_between(NOW, NOW) == []
    assert store.conversation_times(NOW) == []
    assert store.messages_for_day("2026-08-04") == []


async def test_a_spoken_utterance_is_logged_as_voice(store: Store, data_dir: Path) -> None:
    """The column records that a paralinguistic channel was involved (PLAN 4.2),
    so `both` counts as voice - it used the speaker too."""
    delivery, _ = delivery_for(
        store, data_dir, channel=FakeChannel(), speaker=FakeSpeaker()
    )

    await delivery.deliver(candidate(store), SAID, verdict("both"), now=NOW)

    row = store.conn.execute("SELECT modality FROM messages").fetchone()
    assert row["modality"] == "voice"


# --- half-delivered --------------------------------------------------------


async def test_a_failed_speaker_keeps_the_telegram_copy(store: Store, data_dir: Path) -> None:
    """`base.Speaker` returns False rather than raising for exactly this: a silent
    speaker must not cost the message that went with it."""
    channel, speaker = FakeChannel(), FakeSpeaker(works=False)
    delivery, _ = delivery_for(store, data_dir, channel=channel, speaker=speaker)

    result = await delivery.deliver(candidate(store), SAID, verdict("both"), now=NOW)

    assert result.route == "telegram"
    assert len(channel.sent) == 1
    # The stored route says what happened, not what was planned.
    assert store.utterances_since(since=NOW)[0]["route"] == "telegram"


async def test_a_failed_channel_keeps_the_spoken_copy(store: Store, data_dir: Path) -> None:
    channel, speaker = FakeChannel(fail=True), FakeSpeaker()
    delivery, _ = delivery_for(store, data_dir, channel=channel, speaker=speaker)

    result = await delivery.deliver(candidate(store), SAID, verdict("both"), now=NOW)

    assert result.route == "local_speaker"
    assert speaker.said == ["발표 어떻게 됐어?"]
    assert store.utterances_since(since=NOW)[0]["route"] == "local_speaker"


async def test_nothing_delivered_leaves_no_record_and_no_spent_budget(
    store: Store, data_dir: Path
) -> None:
    """An utterance that reached nobody was not said. Keeping the row would spend
    the day's budget on silence and put an unlabelable message into the precision
    numbers M3's own gate is judged on.
    """
    delivery, memory = delivery_for(store, data_dir, channel=FakeChannel(fail=True))
    target = candidate(store)

    result = await delivery.deliver(target, SAID, verdict(), now=NOW)

    assert result.route is None
    assert not result
    assert store.utterances_since(since=NOW) == []
    assert await memory.recent() == []
    # And still live, so the next tick tries again.
    assert len(store.due_candidates(now=NOW)) == 1


async def test_a_speaker_route_with_no_speaker_does_not_crash(
    store: Store, data_dir: Path
) -> None:
    """A mismatch between the gate's route and what was assembled must not lose the
    other half - or, here, take the process down."""
    delivery, _ = delivery_for(store, data_dir, channel=FakeChannel())

    result = await delivery.deliver(candidate(store), SAID, verdict("both"), now=NOW)

    assert result.route == "telegram"


async def test_a_log_failure_does_not_lose_the_utterance(
    store: Store, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The words already reached the user. Losing the log costs context on the next
    turn; raising here would also lose the label row."""

    async def boom(message: LoggedMessage) -> None:
        raise OSError("disk full")

    delivery, memory = delivery_for(store, data_dir, channel=FakeChannel())
    monkeypatch.setattr(memory, "record", boom)

    result = await delivery.deliver(candidate(store), SAID, verdict(), now=NOW)

    assert result.route == "telegram"
    assert store.utterances_since(since=NOW)[0]["text"] == "발표 어떻게 됐어?"


# --- guards ----------------------------------------------------------------


async def test_delivering_a_decline_is_a_programming_error(
    store: Store, data_dir: Path
) -> None:
    """A judge that declined has nothing to deliver, and silently sending an empty
    message would be worse than the exception."""
    delivery, _ = delivery_for(store, data_dir, channel=FakeChannel())

    with pytest.raises(ValueError):
        await delivery.deliver(candidate(store), Utterance(why_not="할 말 없음"), verdict())


async def test_the_row_exists_before_the_message_leaves(store: Store, data_dir: Path) -> None:
    """The id is on the button, so a fast tap has to resolve. If the row were
    written after the send, the user would be told their label was stale."""
    seen: list[bool] = []

    class WatchingChannel(FakeChannel):
        async def send(self, message: OutboundMessage) -> None:
            assert message.utterance_id is not None
            seen.append(
                store.label_utterance(message.utterance_id, "good", now=NOW)
            )
            await super().send(message)

    delivery, _ = delivery_for(store, data_dir, channel=WatchingChannel())
    await delivery.deliver(candidate(store), SAID, verdict(), now=NOW)

    assert seen == [True]


async def test_the_speaker_is_reached_through_the_mic_floor_when_one_is_wired(
    store: Store, data_dir: Path
) -> None:
    """The wake gate holds the capture stream, and `Speaker.say` refuses outright
    while this process does - so on the resident, calling the speaker directly is
    the same as not speaking. Measured 2026-08-26: the gate chose `both` and the
    line went to Telegram alone.

    Asserts the speaker is *not* called directly, because that is the half that
    silently did nothing. A test that only checked the floor was asked would pass
    on an implementation that asked and then spoke anyway."""
    asked: list[str] = []
    speaker = FakeSpeaker()

    async def floor(text: str) -> str:
        asked.append(text)
        return "spoke"

    delivery, _ = delivery_for(
        store, data_dir, channel=FakeChannel(), speaker=speaker, ask_for_the_floor=floor
    )

    result = await delivery.deliver(candidate(store), SAID, verdict("both"), now=NOW)

    assert asked == ["발표 어떻게 됐어?"]
    assert speaker.said == [], "the speaker was called directly and would have refused"
    assert result.route == "both"


async def test_a_floor_that_could_not_speak_leaves_the_channel_carrying_it(
    store: Store, data_dir: Path
) -> None:
    """The wake loop answers `False` when nobody took the line, when the speaker
    refused, and when the synthesiser failed. All three mean the same thing here:
    the words still have to reach the owner."""

    async def floor(text: str) -> str:
        return "not-spoken"

    channel = FakeChannel()
    delivery, _ = delivery_for(
        store, data_dir, channel=channel, speaker=FakeSpeaker(), ask_for_the_floor=floor
    )

    result = await delivery.deliver(candidate(store), SAID, verdict("both"), now=NOW)

    assert result.route == "telegram", "a `both` that could not speak is a telegram"
    assert channel.sent[0].text == "발표 어떻게 됐어?"


async def test_with_no_floor_wired_the_speaker_is_still_called_directly(
    store: Store, data_dir: Path
) -> None:
    """`daemon proactive --speak` from a terminal has no wake round to take the
    request, and neither does an install with the wake word off. Asking there would
    cost the utterance ten seconds and then fall back to the speaker it could have
    used at once."""
    speaker = FakeSpeaker()
    delivery, _ = delivery_for(store, data_dir, channel=FakeChannel(), speaker=speaker)

    result = await delivery.deliver(candidate(store), SAID, verdict("both"), now=NOW)

    assert speaker.said == ["발표 어떻게 됐어?"]
    assert result.route == "both"


async def test_no_listener_falls_through_to_the_speaker(store: Store, data_dir: Path) -> None:
    """The wake word is configured but its loop is not running - no on-device
    recognizer, a microphone grant this build cannot use, a task that died. Nobody
    takes the line, so nothing is holding the microphone and the speaker works.

    PR #115 review: the first version collapsed this into the same `False` as "the
    wake loop tried and could not", and proactivity went silent on the local machine
    while a speaker that would have worked was never called - with nothing saying
    why, because from the outside it looked exactly like the bug this whole change
    was fixing."""
    speaker = FakeSpeaker()

    async def floor(text: str) -> str:
        return "no-listener"

    delivery, _ = delivery_for(
        store, data_dir, channel=FakeChannel(), speaker=speaker, ask_for_the_floor=floor
    )

    result = await delivery.deliver(candidate(store), SAID, verdict("both"), now=NOW)

    assert speaker.said == ["발표 어떻게 됐어?"], "the speaker was never tried"
    assert result.route == "both"


async def test_not_spoken_does_not_go_around_the_wake_loop(store: Store, data_dir: Path) -> None:
    """The other half of the distinction: a wake loop that took the line and could
    not say it is still the one in charge, so reaching for the speaker here would be
    a second attempt at what just failed - and it would race the gate the wake loop
    is already rebuilding (`ProactiveDelivery._say`).

    Not "it still has the microphone": `daemon/mic_floor.py` retracts that reading
    explicitly, and the reasons that survive it are the two above."""
    speaker = FakeSpeaker()

    async def floor(text: str) -> str:
        return "not-spoken"

    delivery, _ = delivery_for(
        store, data_dir, channel=FakeChannel(), speaker=speaker, ask_for_the_floor=floor
    )

    result = await delivery.deliver(candidate(store), SAID, verdict("both"), now=NOW)

    assert speaker.said == []
    assert result.route == "telegram"


# --- send: a wake's message, which has no candidate --------------------------


async def send(delivery: ProactiveDelivery, route: str = "telegram", **changes: Any) -> Any:
    options: dict[str, Any] = {
        "kind": "say",
        "route": route,
        "snapshot": {"asked": "telegram", "foreground_app": "Warp"},
        "grounds": ["f:1", "s:2026-08-04:2"],
        "now": NOW,
    }
    return await delivery.send("립싱크는 어떻게 됐어요?", **{**options, **changes})


async def test_send_records_a_wake_message_with_its_grounds_and_no_candidate(
    store: Store, data_dir: Path
) -> None:
    import json

    channel = FakeChannel()
    delivery, memory = delivery_for(store, data_dir, channel=channel)

    result = await send(delivery, kind="offer")

    assert result.route == "telegram" and result.sent_to_channel
    row = store.utterances_since(since=NOW)[0]
    assert row["id"] == result.utterance_id
    assert (row["kind"], row["candidate_id"], row["route"]) == ("offer", None, "telegram")
    assert json.loads(row["grounds"]) == ["f:1", "s:2026-08-04:2"]
    assert json.loads(row["gate_snapshot"]) == {"asked": "telegram", "foreground_app": "Warp"}
    # The same label buttons `deliver` attaches.
    sent = channel.sent[0]
    assert (sent.text, sent.labelable, sent.utterance_id, sent.recipient_id) == (
        "립싱크는 어떻게 됐어요?",
        True,
        result.utterance_id,
        None,
    )
    assert [m.content for m in await memory.recent()] == ["립싱크는 어떻게 됐어요?"]


async def test_send_logs_its_message_as_proactive(store: Store, data_dir: Path) -> None:
    """The same hygiene `deliver` keeps: her own line is not the owner talking."""
    delivery, _ = delivery_for(store, data_dir, channel=FakeChannel(), speaker=FakeSpeaker())

    await send(delivery, route="both")

    row = store.conn.execute("SELECT * FROM messages").fetchone()
    assert (row["session_kind"], row["origin"], row["role"]) == ("proactive", "agent", "assistant")
    assert (row["modality"], row["channel"]) == ("voice", "both")
    assert store.last_conversation_at() is None


async def test_send_writes_the_row_before_the_message_leaves(
    store: Store, data_dir: Path
) -> None:
    seen: list[bool] = []

    class WatchingChannel(FakeChannel):
        async def send(self, message: OutboundMessage) -> None:
            assert message.utterance_id is not None
            seen.append(store.label_utterance(message.utterance_id, "good", now=NOW))
            await super().send(message)

    delivery, _ = delivery_for(store, data_dir, channel=WatchingChannel())
    await send(delivery)

    assert seen == [True]


async def test_send_corrects_the_route_to_what_was_achieved(store: Store, data_dir: Path) -> None:
    delivery, _ = delivery_for(
        store, data_dir, channel=FakeChannel(), speaker=FakeSpeaker(works=False)
    )

    result = await send(delivery, route="both")

    assert result.route == "telegram" and not result.spoke_locally
    assert store.utterances_since(since=NOW)[0]["route"] == "telegram"


async def test_send_that_reaches_nobody_leaves_no_row_and_no_log(
    store: Store, data_dir: Path
) -> None:
    delivery, memory = delivery_for(store, data_dir, channel=FakeChannel(fail=True))

    result = await send(delivery)

    assert not result and result.route is None
    assert store.utterances_since(since=NOW) == []
    assert await memory.recent() == []


async def test_send_refuses_an_empty_message(store: Store, data_dir: Path) -> None:
    delivery, _ = delivery_for(store, data_dir, channel=FakeChannel())

    with pytest.raises(ValueError):
        await delivery.send("", kind="say", route="telegram", snapshot={}, grounds=[], now=NOW)

    assert store.utterances_since(since=NOW) == []


class RaisingSpeaker(FakeSpeaker):
    """`base.Speaker` asks for False on failure. This one raises instead."""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.error = error

    async def say(self, text: str) -> bool:
        raise self.error


async def test_send_whose_speaker_raises_leaves_no_orphan_row(
    store: Store, data_dir: Path
) -> None:
    """The row is written before the send. A speaker that raises instead of
    returning False must not leave it behind to spend the day's fuse."""
    delivery, memory = delivery_for(
        store, data_dir, channel=FakeChannel(), speaker=RaisingSpeaker(OSError("coreaudio"))
    )

    result = await send(delivery, route="local_speaker")

    assert not result and result.route is None
    assert store.utterances_since(since=NOW) == []
    assert await memory.recent() == []


async def test_send_whose_speaker_raises_still_sends_the_telegram_half(
    store: Store, data_dir: Path
) -> None:
    channel = FakeChannel()
    delivery, _ = delivery_for(
        store, data_dir, channel=channel, speaker=RaisingSpeaker(OSError("coreaudio"))
    )

    result = await send(delivery, route="both")

    assert result.route == "telegram" and not result.spoke_locally
    assert [m.text for m in channel.sent] == ["립싱크는 어떻게 됐어요?"]
    assert store.utterances_since(since=NOW)[0]["route"] == "telegram"


async def test_send_cancelled_mid_delivery_keeps_the_row(store: Store, data_dir: Path) -> None:
    """`sent` means "confirmed delivered", not "nothing left the process". Telegram
    can accept a message whose reply is never read because the task was cancelled;
    the owner then has it on their phone. Deleting its row would make the label
    buttons resolve to nothing, drop it from the day's count, and let the next wake
    say it again - so the row stays, as `deliver` leaves it."""
    import asyncio

    class AcceptedThenCancelled(FakeChannel):
        async def send(self, message: OutboundMessage) -> None:
            await super().send(message)
            raise asyncio.CancelledError

    channel = AcceptedThenCancelled()
    delivery, _ = delivery_for(store, data_dir, channel=channel)

    with pytest.raises(asyncio.CancelledError):
        await send(delivery)

    [row] = store.utterances_since(since=NOW)
    assert row["id"] == channel.sent[0].utterance_id, "the button on the phone still resolves"
    assert (row["kind"], row["route"]) == ("say", "telegram")
    assert store.label_utterance(row["id"], "good", now=NOW) is True

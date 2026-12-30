"""Wake word to first spoken reply: the two overlaps, and the lines that time them.

Measured on the owner's resident (2026-12-29, `gemini-live-1`, API-key transport):
the wake word was followed by ~1.2 s of audio-engine build inside the ready cue's
`play`, *then* a 0.65-0.75 s WebSocket handshake, *then* the context and the
opening, *then* ~0.55 s to the first audio. Nothing in the first two depends on the
other, so the handshake now runs while the engine is built
(`daemon/voice/preopen.py`) - the engine first, since the chime waits on it and it
needs nothing from the persona - and the opening goes out the moment `setupComplete`
lands instead of waiting for the cue - the reply queues behind the cue on the same
player.

Both overlaps have a way to go wrong that is worse than the latency they save, and
those are what these tests pin:

* a pre-opened socket nobody claims bills per minute and holds the key-redaction
  log filter, so every failure path must close it;
* a session must never be handshaken twice for one attempt - a probe in this repo
  once did exactly that and it read as the endpoint failing (daemon/MEASURED.md);
* the cue must reach the speaker before any reply chunk, enforced rather than won
  by timing, or the owner hears the answer and then the chime that says "go ahead".

No network, key, microphone or speaker; every wait is bounded.
"""

from __future__ import annotations

import asyncio
import logging
import pathlib
import time
from typing import Any

import pytest

from daemon.voice.conversation import CALLED_BY_NAME, VoiceConversation
from daemon.voice.preopen import PreOpenedSession
from daemon.voice.timing import VoiceTimeline
from tests.test_voice_conversation import (
    _SPEECH_FRAME,
    Cut,
    FakeAudio,
    FakeSession,
    Says,
    Turn,
    _attempts,
    _GateVad,
    _room_frames,
    _voice_settings,
    companion_for,
)

LIMIT = 5.0
"""Ceiling on anything awaited here. Nothing approaches it; a hang fails the test
instead of the suite."""


class SlowHandshake(FakeSession):
    """A session whose `__aenter__` is a handshake that takes as long as the test
    says, and counts how many times it was asked for one.

    The count is the point: "pre-opened and then opened again by the conversation"
    is the double handshake MEASURED.md records as having looked like an outage."""

    def __init__(self, *script: Any, events: list[str] | None = None) -> None:
        super().__init__(*script, events=events)
        self.enters = 0
        self.exits = 0
        self.release = asyncio.Event()
        self.handshaking = asyncio.Event()
        self.cleaned_up_after_failed_enter = False

    async def __aenter__(self) -> SlowHandshake:
        self.enters += 1
        self.events.append("handshake")
        self.handshaking.set()
        try:
            await self.release.wait()
        except BaseException:
            # What both real sessions do: __aexit__ never runs when __aenter__
            # raises, so the cleanup happens on the way out of every failure.
            self.cleaned_up_after_failed_enter = True
            self.closed = True
            raise
        self.entered = True
        self.events.append("setup complete")
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.exits += 1
        await super().__aexit__(*exc)


class EngineAudio(FakeAudio):
    """A speaker whose *first* `play` is the engine being built: it does not return
    until the test says so. That first play is the ready cue, exactly as on the Mac,
    where `VoiceProcessingAudio._play_blocking` builds and starts the engine under its
    lock before scheduling the cue's buffer.

    A `play` called *while* that build is running is scheduled at once, ahead of the
    cue. That is the adversarial reading of the real thing: each `play` is a worker
    thread contending for the engine's `threading.Lock`, which promises no order, so
    a reply chunk's thread may well get it first. A fake that queued it politely
    behind the cue would pass against a conversation with no ordering guard at all -
    which is what the first version of this fake did."""

    def __init__(self, *blocks: bytes, events: list[str] | None = None) -> None:
        super().__init__(*blocks, events=events)
        self.engine_ready = asyncio.Event()
        self.building = asyncio.Event()

    async def play(self, chunk: bytes) -> None:
        if not self.building.is_set():
            self.events.append("engine building")
            self.building.set()
            await self.engine_ready.wait()
        await super().play(chunk)


# --- the wrapper on its own -------------------------------------------------


async def test_a_pre_opened_session_is_handshaken_exactly_once() -> None:
    inner = SlowHandshake()
    wrapper = PreOpenedSession(inner)
    wrapper.start()
    wrapper.start()  # idempotent: a second call must not start a second handshake
    await asyncio.wait_for(inner.handshaking.wait(), LIMIT)
    inner.release.set()
    async with asyncio.timeout(LIMIT):
        async with wrapper as session:
            assert session is inner, "the conversation must talk to the session itself"
    assert inner.enters == 1
    assert inner.exits == 1
    # And once claimed it cannot be entered again: the second `async with` would be a
    # second handshake on a socket the first one already owns.
    with pytest.raises(RuntimeError):
        await wrapper.__aenter__()


async def test_entering_without_start_still_handshakes_once() -> None:
    inner = SlowHandshake()
    inner.release.set()
    wrapper = PreOpenedSession(inner)
    async with asyncio.timeout(LIMIT):
        async with wrapper:
            pass
    assert inner.enters == 1


async def test_discarding_a_finished_handshake_closes_the_socket() -> None:
    inner = SlowHandshake()
    inner.release.set()
    wrapper = PreOpenedSession(inner)
    wrapper.start()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert inner.entered
    await asyncio.wait_for(wrapper.discard(), LIMIT)
    assert inner.closed, "an unclaimed open socket bills per minute"
    assert inner.exits == 1


async def test_discarding_a_handshake_in_flight_cancels_and_cleans_up() -> None:
    inner = SlowHandshake()
    wrapper = PreOpenedSession(inner)
    wrapper.start()
    await asyncio.wait_for(inner.handshaking.wait(), LIMIT)
    await asyncio.wait_for(wrapper.discard(), LIMIT)
    assert inner.cleaned_up_after_failed_enter
    assert inner.closed
    assert inner.enters == 1


async def test_discarding_before_the_handshake_ever_ran_still_closes() -> None:
    """A task cancelled before its first step never runs the session's own
    cleanup-on-failure, and the real sessions install the log filter that holds the
    key in their *constructor* - so discard has to close explicitly."""
    inner = SlowHandshake()
    wrapper = PreOpenedSession(inner)
    wrapper.start()
    await asyncio.wait_for(wrapper.discard(), LIMIT)  # no yield in between
    assert inner.enters == 0
    assert inner.closed


async def test_discard_after_the_conversation_claimed_it_is_a_no_op() -> None:
    inner = SlowHandshake()
    inner.release.set()
    wrapper = PreOpenedSession(inner)
    wrapper.start()
    async with asyncio.timeout(LIMIT):
        async with wrapper:
            await wrapper.discard()
            assert not inner.closed, "discard closed a socket the conversation owns"
    assert inner.exits == 1


async def test_a_failed_pre_open_surfaces_to_whoever_claims_it() -> None:
    class Refused(SlowHandshake):
        async def __aenter__(self) -> Refused:
            self.enters += 1
            raise Cut("handshake rejected with HTTP 403")

    inner = Refused()
    wrapper = PreOpenedSession(inner)
    wrapper.start()
    with pytest.raises(Cut):
        async with asyncio.timeout(LIMIT):
            async with wrapper:
                pass
    assert inner.enters == 1


async def test_the_wrapper_reads_through_to_the_session() -> None:
    """`_voice_attempts` reads `going_away` off whatever it built; a wrapper that
    hid it would turn a server `goAway` into a conversation that simply ended."""
    inner = SlowHandshake()
    inner.going_away = True  # type: ignore[attr-defined]
    assert PreOpenedSession(inner).going_away is True


# --- the timeline -------------------------------------------------------------


def test_timing_lines_are_one_greppable_line_with_an_offset(
    caplog: pytest.LogCaptureFixture,
) -> None:
    timeline = VoiceTimeline(origin=100.0, since="wake", clock=lambda: 101.234)
    with caplog.at_level(logging.INFO, logger="daemon.voice.timing"):
        timeline.mark("setup complete")
    assert caplog.messages == ["voice timing: setup complete +1.234s since wake"]


# --- the conversation: ordering ----------------------------------------------


async def test_the_cue_reaches_the_speaker_before_a_reply_that_beat_the_engine() -> None:
    """setupComplete lands, the opening goes out, the answer arrives - all while the
    engine is still being built inside the cue's `play`. The reply must still queue
    *behind* the cue, and not because the engine happened to win a race."""
    events: list[str] = []
    reply = b"\x01" * 4800
    session = FakeSession(Says("assistant", "네?"), reply, Turn(), events=events)
    audio = EngineAudio(events=events)

    async def cue() -> float:
        await audio.play(b"CUE")
        return asyncio.get_running_loop().time() + 0.18

    cue_task = asyncio.ensure_future(cue())
    conv = VoiceConversation(
        session, audio, companion_for(), opening_text=CALLED_BY_NAME, cue=cue_task
    )
    run = asyncio.ensure_future(conv.run())
    await asyncio.wait_for(audio.building.wait(), LIMIT)
    # Let the conversation get as far as it can while the engine is still building.
    for _ in range(50):
        await asyncio.sleep(0)
    assert session.texts == [CALLED_BY_NAME], (
        "the opening waited for the cue instead of going out at setupComplete"
    )
    assert audio.played == [], "a reply chunk reached the speaker before the cue"
    audio.engine_ready.set()
    await asyncio.wait_for(run, LIMIT)
    assert audio.played[:2] == [b"CUE", reply]


async def test_the_first_reply_is_counted_as_playing_after_the_cue() -> None:
    """The half-duplex gate reopens the microphone off `_playback_until`. A reply
    queued behind 180 ms of cue finishes 180 ms later than its own byte count says,
    and reopening the room into that tail is the echo leak MEASURED.md records."""
    session = FakeSession(b"\x01" * 480, Turn())  # 10 ms of audio at 24 kHz
    audio = FakeAudio()
    loop = asyncio.get_running_loop()
    cue_end = loop.time() + 1.0
    cue_task: asyncio.Future[float] = loop.create_future()
    cue_task.set_result(cue_end)
    conv = VoiceConversation(session, audio, companion_for(), cue=cue_task)
    await asyncio.wait_for(conv.run(), LIMIT)
    assert conv._playback_until == pytest.approx(cue_end + 0.01, abs=0.005)


async def test_a_cue_that_failed_does_not_hold_the_reply() -> None:
    session = FakeSession(b"\x01" * 480, Turn())
    audio = FakeAudio()
    cue_task: asyncio.Future[float] = asyncio.get_running_loop().create_future()
    cue_task.set_exception(RuntimeError("no speaker"))
    conv = VoiceConversation(session, audio, companion_for(), cue=cue_task)
    await asyncio.wait_for(conv.run(), LIMIT)
    assert audio.played == [b"\x01" * 480]


async def test_first_audio_counts_from_a_handshake_that_began_before_run() -> None:
    """`first_audio_seconds` says it covers the handshake. With the handshake
    started before `run`, a clock started in `run` would quietly drop it."""
    inner = SlowHandshake(b"\x01" * 480, Turn())
    wrapper = PreOpenedSession(inner)
    wrapper.start()
    await asyncio.sleep(0.05)
    inner.release.set()
    conv = VoiceConversation(wrapper, FakeAudio(), companion_for())
    await asyncio.wait_for(conv.run(), LIMIT)
    first = conv.stats.first_audio_seconds
    assert first is not None and first >= 0.05
    assert inner.enters == 1


async def test_the_conversation_times_its_own_opening(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = FakeSession(b"\x01" * 480, Turn())
    timeline = VoiceTimeline(since="wake")
    conv = VoiceConversation(
        session,
        FakeAudio(),
        companion_for(),
        opening_text=CALLED_BY_NAME,
        timeline=timeline,
    )
    with caplog.at_level(logging.INFO, logger="daemon.voice.timing"):
        await asyncio.wait_for(conv.run(), LIMIT)
    events = [m.split(" +")[0] for m in caplog.messages if m.startswith("voice timing:")]
    assert events == [
        "voice timing: handshake started",
        "voice timing: setup complete",
        "voice timing: opening sent",
        "voice timing: first model audio received",
        "voice timing: first reply handed to the speaker",
    ]
    # No transcript content in a timing line, ever.
    assert not any(CALLED_BY_NAME in m for m in caplog.messages if "voice timing" in m)


async def test_each_turn_is_timed_from_the_speech_gate_closing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The per-turn number: the owner stops talking, the local gate closes after
    its hangover, and the first chunk of the answer arrives."""
    release = asyncio.Event()
    session = FakeSession(Says("user", "점심 뭐 먹지"), Turn())
    conv = VoiceConversation(
        session, FakeAudio(), companion_for(), vad=_GateVad(), timeline=VoiceTimeline()
    )

    async def mic() -> Any:
        for frame in [_SPEECH_FRAME] * 12 + _room_frames(25):
            yield frame
        release.set()
        await asyncio.Event().wait()

    pump = asyncio.ensure_future(conv._forward_microphone(session, mic()))
    await asyncio.wait_for(release.wait(), LIMIT)
    assert conv._gate_closed_at is not None, "the gate's closing was not noted"
    session.script = [b"\x01" * 480, Turn()]
    with caplog.at_level(logging.INFO, logger="daemon.voice.timing"):
        async with asyncio.timeout(LIMIT):
            await conv._one_turn(session, _NoBudget())
    pump.cancel()
    await asyncio.gather(pump, return_exceptions=True)
    turn_lines = [m for m in caplog.messages if "after the speech gate closed" in m]
    assert len(turn_lines) == 1
    assert turn_lines[0].startswith("voice timing: turn first audio +")


class _NoBudget:
    def reschedule(self, when: float | None) -> None:
        pass


# --- _voice_attempts: only the first attempt is pre-opened -------------------


async def test_a_retry_is_not_pre_opened_and_the_first_is_not_built_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daemon import app as app_module

    monkeypatch.setattr(app_module, "VOICE_RECONNECT_BACKOFF_SECONDS", 0.0)
    failing = SlowHandshake(Cut("connection closed 1011: internal error"))
    failing.release.set()
    first = PreOpenedSession(failing)
    first.start()
    working = FakeSession(Says("user", "다시"), b"\x01", Turn())
    _app, new_session, built, companion = _attempts(working)

    code = await asyncio.wait_for(
        app_module._voice_attempts(
            new_session, FakeAudio(), companion, Cut, first_session=first
        ),
        LIMIT,
    )
    assert code == 0
    assert failing.enters == 1, "the pre-opened session was handshaken twice"
    assert failing.turns == 1, "the first attempt did not run on the pre-opened session"
    assert built == [working], "the retry did not build a fresh, plain session"
    assert not isinstance(built[0], PreOpenedSession)


# --- run_voice end to end -----------------------------------------------------


def _patch_run_voice(
    monkeypatch: pytest.MonkeyPatch, make_session: Any, make_audio: Any
) -> list[Any]:
    from daemon import app as app_module

    built: list[Any] = []

    def factory(**kwargs: Any) -> Any:
        session = make_session()
        built.append(session)
        return session

    monkeypatch.setattr(app_module, "build_voice_audio", make_audio)
    monkeypatch.setattr("daemon.voice.gemini_live.GeminiLiveSession", factory)
    return built


async def test_run_voice_overlaps_the_handshake_with_the_engine_build(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from daemon import app as app_module

    events: list[str] = []
    audio = EngineAudio(events=events)
    built = _patch_run_voice(
        monkeypatch,
        lambda: SlowHandshake(Says("assistant", "네?"), b"\x01" * 4800, Turn(), events=events),
        lambda: audio,
    )
    run = asyncio.ensure_future(
        app_module.run_voice(_voice_settings(tmp_path), opening_text=CALLED_BY_NAME)
    )
    await asyncio.wait_for(audio.building.wait(), LIMIT)
    session = await _first(built)
    await asyncio.wait_for(session.handshaking.wait(), LIMIT)
    # Both in flight at once: that is the whole saving.
    assert "handshake" in events and "engine building" in events
    session.release.set()
    for _ in range(50):
        await asyncio.sleep(0)
    assert session.texts == [CALLED_BY_NAME], "the opening waited for the engine"
    audio.engine_ready.set()
    code = await asyncio.wait_for(run, LIMIT)
    assert code == 0
    assert len(built) == 1 and session.enters == 1
    assert audio.played[0] != b"\x01" * 4800 and audio.played[1] == b"\x01" * 4800, (
        "the reply reached the speaker before the cue"
    )
    assert session.closed


async def test_run_voice_starts_the_engine_before_the_persona_is_assembled(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chime's path was the persona-and-tools preamble *then* the engine build:
    0.14 s warm and 1.15 s on the first round after a restart, read off the
    resident's log (2026-12-29), spent before the engine was even asked for. The
    build needs nothing from the persona, so it starts first and the preamble runs
    beside it - and the handshake, which does need the persona, still starts the
    moment the preamble is done."""
    from daemon import app as app_module
    from daemon.companion import Companion

    events: list[str] = []
    audio = EngineAudio(events=events)
    preamble = asyncio.Event()
    in_preamble = asyncio.Event()
    real_persona = Companion.persona

    async def slow_persona(self: Companion) -> str:
        in_preamble.set()
        await preamble.wait()
        return await real_persona(self)

    monkeypatch.setattr(Companion, "persona", slow_persona)
    built = _patch_run_voice(
        monkeypatch,
        lambda: SlowHandshake(Says("assistant", "네?"), b"\x01" * 4800, Turn(), events=events),
        lambda: audio,
    )
    run = asyncio.ensure_future(
        app_module.run_voice(_voice_settings(tmp_path), opening_text=CALLED_BY_NAME)
    )
    await asyncio.wait_for(in_preamble.wait(), LIMIT)
    await asyncio.wait_for(audio.building.wait(), LIMIT)
    assert built == [], "the session was built before the persona it carries"
    preamble.set()
    session = await _first(built)
    await asyncio.wait_for(session.handshaking.wait(), LIMIT)
    # Still overlapped: the handshake runs while the engine is building.
    assert not audio.engine_ready.is_set()
    session.release.set()
    audio.engine_ready.set()
    assert await asyncio.wait_for(run, LIMIT) == 0
    assert len(built) == 1 and session.enters == 1
    assert audio.played[0] != b"\x01" * 4800, "the reply reached the speaker before the cue"


async def _first(built: list[Any]) -> Any:
    for _ in range(200):
        if built:
            return built[0]
        await asyncio.sleep(0)
    raise AssertionError("no session was ever built")


async def test_run_voice_opens_no_session_when_audio_cannot_be_built(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The device is built before the session now, so a device that cannot be built
    never dials at all - nothing to bill, no key filter left installed."""
    from daemon import app as app_module

    def no_audio() -> Any:
        raise RuntimeError("macOS will not convert 48000 Hz / 5 ch to 16000 Hz mono")

    def ready() -> SlowHandshake:
        session = SlowHandshake(Turn())
        session.release.set()
        return session

    built = _patch_run_voice(monkeypatch, ready, no_audio)
    with pytest.raises(RuntimeError):
        await asyncio.wait_for(app_module.run_voice(_voice_settings(tmp_path)), LIMIT)
    assert built == [], "a session was dialled for a device that does not exist"


async def test_run_voice_closes_the_pre_opened_session_when_the_preamble_fails_late(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine and its cue now start before the persona, so a failure in between
    must still settle the cue and close the device it was building."""
    from daemon import app as app_module
    from daemon.companion import Companion

    audio = EngineAudio()

    async def broken_persona(self: Companion) -> str:
        await asyncio.wait_for(audio.building.wait(), LIMIT)
        raise OSError("persona.md is unreadable")

    monkeypatch.setattr(Companion, "persona", broken_persona)
    built = _patch_run_voice(monkeypatch, SlowHandshake, lambda: audio)
    with pytest.raises(OSError):
        await asyncio.wait_for(app_module.run_voice(_voice_settings(tmp_path)), LIMIT)
    assert built == []
    assert audio.closed, "the device being built outlived the failed round"


async def test_run_voice_closes_the_pre_opened_session_when_cancelled(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelled while the handshake is still in flight - a shutdown landing on the
    wake word."""
    from daemon import app as app_module

    audio = EngineAudio()
    built = _patch_run_voice(monkeypatch, SlowHandshake, lambda: audio)
    run = asyncio.ensure_future(app_module.run_voice(_voice_settings(tmp_path)))
    await asyncio.wait_for(audio.building.wait(), LIMIT)
    await asyncio.wait_for((await _first(built)).handshaking.wait(), LIMIT)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run, LIMIT)
    assert built[0].closed
    assert built[0].enters == 1


async def test_run_voice_closes_an_open_session_when_cancelled_waiting_on_the_engine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other cancellation: the handshake already finished, the conversation has
    the socket, and the round is cancelled while it waits on the engine."""
    from daemon import app as app_module

    audio = EngineAudio()

    def ready() -> SlowHandshake:
        session = SlowHandshake(b"\x01" * 480, Turn())
        session.release.set()
        return session

    built = _patch_run_voice(monkeypatch, ready, lambda: audio)
    run = asyncio.ensure_future(app_module.run_voice(_voice_settings(tmp_path)))
    await asyncio.wait_for(audio.building.wait(), LIMIT)
    for _ in range(50):
        await asyncio.sleep(0)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run, LIMIT)
    assert built[0].closed
    assert built[0].exits == 1


async def test_run_voice_logs_the_wake_timeline(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from daemon import app as app_module

    def ready() -> SlowHandshake:
        session = SlowHandshake(Says("assistant", "네?"), b"\x01" * 480, Turn())
        session.release.set()
        return session

    _patch_run_voice(monkeypatch, ready, FakeAudio)
    woke_at = time.monotonic()
    with caplog.at_level(logging.INFO, logger="daemon.voice.timing"):
        code = await asyncio.wait_for(
            app_module.run_voice(
                _voice_settings(tmp_path), opening_text=CALLED_BY_NAME, woke_at=woke_at
            ),
            LIMIT,
        )
    assert code == 0
    lines = [m for m in caplog.messages if m.startswith("voice timing:")]
    for event in (
        "handshake started",
        "setup complete",
        "cue scheduled",
        "opening sent",
        "first model audio received",
        "first reply handed to the speaker",
    ):
        assert any(f"voice timing: {event} +" in m and "since wake" in m for m in lines), (
            f"no timing line for {event!r}: {lines}"
        )
    # Exactly one handshake line: a second would be the double handshake.
    assert sum("handshake started" in m for m in lines) == 1


async def test_a_proactive_session_is_pre_opened_but_plays_no_cue(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_speak_unprompted` gets the earlier handshake too; the cue stays off there
    for the reason `run_voice` gives (the daemon is about to talk, not listen)."""
    from daemon import app as app_module

    events: list[str] = []

    def ready() -> SlowHandshake:
        session = SlowHandshake(b"\x01" * 480, Turn(), events=events)
        session.release.set()
        return session

    built = _patch_run_voice(monkeypatch, ready, lambda: FakeAudio(events=events))
    code = await asyncio.wait_for(
        app_module.run_voice(
            _voice_settings(tmp_path),
            opening_text="말해라",
            on_spoke=lambda: events.append("answered"),
            opening_already_logged=True,
        ),
        LIMIT,
    )
    assert code == 0
    assert built[0].enters == 1
    assert events.index("answered") < events.index("play")
    assert events.count("play") == 1

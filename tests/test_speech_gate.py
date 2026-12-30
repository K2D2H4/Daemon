"""The speech gate: only a person talking reaches the model.

Measured 2026-09-02 on the owner's Mac (evals notes in daemon/MEASURED.md): the
echo-cancelled microphone carries the room at about -57 dBFS all the time, leaks
the daemon's own voice in bursts of at most three consecutive VAD frames, and hears
a person at 72% speech frames with sustained runs. Vertex 2.5 native audio answers
the first two as if the owner had spoken; 3.1 ignores them. The gate turns
everything that is not a sustained run of speech into digital silence, which is
the input shape 2.5 was measured to answer fastest and most reliably on.
"""

from __future__ import annotations

from daemon.voice.speech_gate import ANSWER_OPEN_FRAMES, SpeechGate
from daemon.voice.vad import FRAME_BYTES

ROOM = b"\x01\x00" * (FRAME_BYTES // 2)
"""A frame with content the VAD does not call speech - the room."""
SPEECH = b"\x10\x00" * (FRAME_BYTES // 2)
"""A frame the fake VAD calls speech."""
ZEROS = bytes(FRAME_BYTES)


class FakeVad:
    """Speech is whatever starts with 0x10. Stateful only in that it counts resets."""

    sample_rate = 16_000
    frame_samples = FRAME_BYTES // 2

    def __init__(self) -> None:
        self.resets = 0
        self.seen: list[bytes] = []

    def probability(self, frame: bytes) -> float:
        assert len(frame) == FRAME_BYTES, len(frame)
        self.seen.append(frame)
        return 0.9 if frame[0] == 0x10 else 0.1

    def reset(self) -> None:
        self.resets += 1


def gate(**kwargs) -> SpeechGate:
    defaults = dict(open_after_frames=4, pre_roll_frames=6, hangover_frames=10,
                    density_open_frames=1000)  # density off unless a test asks for it
    defaults.update(kwargs)
    return SpeechGate(FakeVad(), **defaults)


def feed_all(g: SpeechGate, frames: list[bytes]) -> list[bytes]:
    out: list[bytes] = []
    for frame in frames:
        sent = g.feed(frame)
        if sent:
            out.append(sent)
    return out


def split(sent: list[bytes]) -> list[bytes]:
    joined = b"".join(sent)
    return [joined[i:i + FRAME_BYTES] for i in range(0, len(joined), FRAME_BYTES)]


def test_the_room_alone_becomes_digital_silence_of_the_same_length() -> None:
    g = gate()
    frames = split(feed_all(g, [ROOM] * 20))
    assert len(frames) == 20
    assert all(f == ZEROS for f in frames)


def test_a_leak_shorter_than_the_opening_run_never_gets_through() -> None:
    """The echo canceller's worst measured leak was eight consecutive frames."""
    g = gate(open_after_frames=12)
    frames = split(feed_all(g, [ROOM] * 5 + [SPEECH] * 8 + [ROOM] * 5))
    assert len(frames) == 18
    assert all(f == ZEROS for f in frames)


def test_the_shipped_numbers_clear_the_measured_leak() -> None:
    """A regression guard on the fit, not a restatement of it: the leak measured on
    the owner's machine was 8 consecutive frames and 8 in its densest 25, and the
    defaults must not open on either."""
    from daemon.voice.speech_gate import SpeechGate

    g = SpeechGate(FakeVad())
    leak = [ROOM] * 30 + [SPEECH] * 8 + [ROOM] * 30
    assert all(f == ZEROS for f in split(feed_all(g, leak)))
    assert g.open is False


def test_speech_the_vad_scores_unevenly_opens_on_density() -> None:
    """A quiet voice gives no long run. 18 of 25 opens it; the leak's 8 does not."""
    g = gate(open_after_frames=12, density_open_frames=18, pre_roll_frames=0)
    uneven = ([SPEECH] * 3 + [ROOM]) * 6  # 18 speech in 24 frames, never 12 in a row
    feed_all(g, uneven)
    assert g.open is True


def test_sustained_speech_opens_with_the_head_kept_by_the_pre_roll() -> None:
    g = gate(open_after_frames=4, pre_roll_frames=6)
    marked = [bytes([0x01, i]) * (FRAME_BYTES // 2) for i in range(8)]  # 8 distinct room frames
    frames = split(feed_all(g, marked + [SPEECH] * 4))
    # 8 room frames and the first 3 speech frames went out as zeros while the gate
    # was shut ...
    assert frames[:11] == [ZEROS] * 11
    # ... then, on the fourth speech frame, the pre-roll flushes: the two room
    # frames just before speech began plus the four speech frames, verbatim. The
    # stream carries that stretch twice - once as silence, once as recorded - which
    # the server tolerates and a lost syllable would not be.
    assert frames[11:] == marked[6:8] + [SPEECH] * 4


def test_the_gate_stays_open_across_a_pause_shorter_than_the_hangover() -> None:
    g = gate(open_after_frames=2, pre_roll_frames=0, hangover_frames=5)
    frames = split(feed_all(g, [SPEECH] * 2 + [ROOM] * 4 + [SPEECH] * 2))
    # the first speech frame went out as silence (gate still shut), the second
    # opened it and flushed both; from there everything crossed as recorded - the
    # pause included
    assert frames == [ZEROS] + [SPEECH] * 2 + [ROOM] * 4 + [SPEECH] * 2


def test_the_gate_closes_after_the_hangover_and_goes_back_to_silence() -> None:
    g = gate(open_after_frames=2, pre_roll_frames=0, hangover_frames=3)
    frames = split(feed_all(g, [SPEECH] * 2 + [ROOM] * 6))
    assert frames[:3] == [ZEROS] + [SPEECH] * 2
    # three room frames of hangover cross as recorded, the rest are zeros
    assert frames[3:6] == [ROOM] * 3
    assert frames[6:] == [ZEROS] * 3


def test_blocks_are_reframed_and_the_remainder_carried() -> None:
    g = gate()
    first = g.feed(ROOM[:700])
    assert first == b""  # not a whole frame yet
    second = g.feed(ROOM[700:] + ROOM[:100])
    assert second == ZEROS  # exactly one frame completed
    third = g.feed(ROOM[100:])
    assert third == ZEROS


def test_reset_forgets_the_pre_roll_and_resets_the_vad() -> None:
    """Called whenever the half-duplex gate drops audio: room sound from before the
    daemon spoke must not flush as the head of what comes after."""
    g = gate(open_after_frames=2, pre_roll_frames=4)
    marked = [bytes([0x01, i]) * (FRAME_BYTES // 2) for i in range(4)]
    feed_all(g, marked)
    g.reset()
    frames = split(feed_all(g, [SPEECH] * 2))
    # the first speech frame went out as zeros (gate still shut); the second opened
    # it and flushed a pre-roll holding only the two speech frames - no room frame
    # from before the reset
    assert frames == [ZEROS, SPEECH, SPEECH]
    assert not any(f in marked for f in frames)
    assert g.vad.resets == 1


def test_a_second_reset_with_nothing_pending_is_free() -> None:
    g = gate()
    g.reset()
    assert g.vad.resets == 0  # a fresh gate has nothing to forget
    g.feed(ROOM)
    g.reset()
    g.reset()
    assert g.vad.resets == 1  # nothing to forget the second time


def test_open_reports_the_state_for_the_caller() -> None:
    g = gate(open_after_frames=2, pre_roll_frames=0, hangover_frames=2)
    assert g.open is False
    feed_all(g, [SPEECH] * 2)
    assert g.open is True
    feed_all(g, [ROOM] * 3)
    assert g.open is False


def test_speaking_ends_with_the_speech_and_not_with_the_hangover() -> None:
    g = gate()
    feed_all(g, [SPEECH] * 3)
    assert g.speaking is False
    feed_all(g, [SPEECH])
    assert g.speaking is True
    feed_all(g, [ROOM])
    assert g.open is True and g.speaking is False



def test_an_utterance_begins_with_the_speech_that_would_open_the_gate() -> None:
    g = gate()
    feed_all(g, [ROOM] * 3 + [SPEECH] * 3)
    assert g.onset is None and g.heard == 6, "three frames may be the daemon's own voice"
    feed_all(g, [SPEECH])
    assert g.onset == 4, "and it began with the first of the four"
    feed_all(g, [SPEECH] * 2 + [ROOM] * 9 + [SPEECH] * 4)
    assert g.onset == 4, "a pause shorter than the hangover is inside the utterance"
    feed_all(g, [ROOM] * 10)
    assert g.onset is None
    feed_all(g, [SPEECH] * 3)
    assert g.onset is None
    feed_all(g, [SPEECH])
    assert g.onset == 33


def test_bursts_too_short_to_open_the_gate_are_nobody_talking() -> None:
    g = gate()
    feed_all(g, ([SPEECH] * 3 + [ROOM]) * 10)
    assert g.onset is None
    feed_all(g, [ROOM] * 25 + [SPEECH] * 4)
    assert g.onset == 66, "and they are not the start of what is said after them"


def test_a_word_cut_short_just_before_is_where_the_utterance_began() -> None:
    g = gate()
    feed_all(g, [ROOM] * 30 + [SPEECH] * 2 + [ROOM] * 3 + [SPEECH] * 4)
    assert g.onset == 31


def test_speech_scored_unevenly_is_an_utterance_from_its_first_frame_in_the_window() -> None:
    g = gate(open_after_frames=100, density_window_frames=8, density_open_frames=5)
    feed_all(g, [ROOM] * 20 + [SPEECH, ROOM, SPEECH, SPEECH, ROOM, SPEECH])
    assert g.onset is None
    feed_all(g, [SPEECH])
    assert g.open is True and g.onset == 21


def test_a_reset_does_not_end_the_utterance_it_cuts() -> None:
    g = gate()
    feed_all(g, [SPEECH] * 4 + [ROOM] * 2)
    g.reset()
    assert g.open is False and g.onset == 1
    feed_all(g, [SPEECH] * 4)
    assert g.open is True and g.onset == 1, "the same words, going on"


def test_dropped_audio_is_forgotten_but_heard() -> None:
    g = gate(open_after_frames=2, pre_roll_frames=4)
    marked = [bytes([0x01, i]) * (FRAME_BYTES // 2) for i in range(3)]
    feed_all(g, [SPEECH] * 2)
    for frame in [SPEECH] * 6:  # more than enough to open it, were it listened to
        g.drop(frame)
    assert g.open is False and g.onset == 1 and g.heard == 8
    for frame in marked:
        g.drop(frame)
    frames = split(feed_all(g, [SPEECH] * 2))
    assert frames == [ZEROS, SPEECH, SPEECH], "nothing that was dropped is sent later"
    assert g.onset == 1, "three frames of quiet are a pause"
    for frame in [ROOM] * 10:
        g.drop(frame)
    assert g.onset is None, "the utterance ended while nothing was being sent"
    for frame in [SPEECH] * 2:
        g.drop(frame)
    assert g.open is False and g.onset == 24, "and the next began"


def test_dropped_audio_is_reframed_like_any_other() -> None:
    g = gate(open_after_frames=2)
    half = FRAME_BYTES // 2
    for _ in range(4):
        g.drop(SPEECH[:half])
    assert g.heard == 2 and g.onset == 1


# --- the answer to a question ------------------------------------------------------


def test_an_answer_opens_on_fewer_frames_with_its_head() -> None:
    g = gate(open_after_frames=12, pre_roll_frames=31)
    g.await_answer(True)
    feed_all(g, [ROOM] * 3 + [SPEECH] * (ANSWER_OPEN_FRAMES - 1))
    assert not g.open
    assert split(feed_all(g, [SPEECH])) == [ROOM] * 3 + [SPEECH] * ANSWER_OPEN_FRAMES
    assert g.open and g.onset == 4, "it is an utterance, from its first frame"
    # And back to the ordinary rule.
    feed_all(g, [ROOM] * 10)
    g.await_answer(False)
    feed_all(g, [SPEECH] * 11)
    assert not g.open
    feed_all(g, [SPEECH])
    assert g.open


def test_the_vad_starts_afresh_once_for_an_answer() -> None:
    """What it heard before makes it score a short word lower, sometimes to nothing."""
    g = gate()
    for _ in range(3):
        g.await_answer(True)
        g.feed(ROOM)
    assert g.vad.resets == 1


def test_the_vad_starts_afresh_after_every_utterance_while_an_answer_is_waited_for() -> None:
    """A noise may have come before the answer, and it lowers the score just the same."""
    g = gate(open_after_frames=12, hangover_frames=4)
    g.await_answer(True)
    feed_all(g, [ROOM] + [SPEECH] * ANSWER_OPEN_FRAMES + [ROOM] * 3)
    assert g.vad.resets == 1, "not within one"
    feed_all(g, [ROOM])
    assert g.onset is None and g.vad.resets == 2
    g.await_answer(False)
    feed_all(g, [SPEECH] * 12 + [ROOM] * 4)
    assert g.onset is None and g.vad.resets == 2


def test_words_already_being_said_get_no_shorter_rule() -> None:
    """They are not an answer, and neither is the tail of the daemon's own voice."""
    g = gate(open_after_frames=12)
    g.drop(SPEECH)
    for _ in range(ANSWER_OPEN_FRAMES + 2):
        g.await_answer(True)
        g.feed(SPEECH)
    assert not g.open and g.vad.resets == 0
    g.feed(ROOM)
    g.await_answer(True)
    feed_all(g, [SPEECH] * ANSWER_OPEN_FRAMES)
    assert g.open


def test_a_held_microphone_ends_the_shorter_rule() -> None:
    """The daemon's own voice, as long as the longest leak measured."""
    g = gate(open_after_frames=12)
    g.await_answer(True)
    g.feed(ROOM)
    for _ in range(8):
        g.drop(SPEECH)
    assert g.onset is None, "a leak is nobody talking"

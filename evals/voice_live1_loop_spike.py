"""Does room sound during a tool round cost the answer, now that the model speaks first?

`gemini-live-1` speaks *before* it calls a tool (39/40, `voice_desktop_control_spike`).
`VoiceConversation._forward_microphone` keeps the microphone out of a tool round only
`while self._answering_tool and not self._generating` - written for 3.1, where the call
arrives before any audio. With audio already flowing `_generating` is true, so with
barge-in on (the default) the microphone stays live while the tool runs. On 3.1 that
cost the answer: room sound made the server cancel the pending call. This asks whether
it does here, through the real loop.

Two arms, interleaved trial by trial in a shuffled order:

  quiet   the microphone carries digital zero while the tool runs
  room    it carries a second `say` clip, from the tool starting to the tool returning

**Real:** `VoiceConversation`, `GeminiLiveSession` and the live API, `SileroVad` and the
`SpeechGate` built on it (as `daemon/app.py:_voice_attempts` does), `Companion`,
`ToolRunner` with its policy and audit table (a scratch directory, `mode=full`), the
owner's `DAEMON_VOICE_*` sensitivities when `--env` carries them.
**Fake:** the `AudioIO` (a `say` clip paced at 1x in 30 ms blocks, zero-PCM afterwards;
the speaker swallows audio, so there is no echo and no room acoustics), the memory
(records nothing, recalls nothing), the persona (one generic line), and the one tool,
which sleeps `--tool-seconds` and returns a made-up locker number. No face, no screen.

**Scoring.** "Spoken" is the output transcript holding the fixed number *after* the tool
response went out - not "some audio arrived". The loop is read across turn boundaries
for at least `WINDOW_S` after the response unless the product's own loop ends the
session first, which `ended` in the row says. Every row carries a trace taken off the
raw server messages. **A server event that arrives while the tool runs is stamped when
it is read, after the tool returns**, because the product awaits the tool inside its
receive loop. `room_ms` is how much non-zero audio really left for the server during
the tool: an arm whose manipulation never reached the wire would show it there.

    python3 -m evals.voice_live1_loop_spike --env ~/Daemon/.env --model gemini-live-1
    python3 -m evals.voice_live1_loop_spike --env ~/Daemon/.env --trials 8 \\
        --out /tmp/live1-loop.jsonl

**What it found (2026-12-29, `gemini-live-1`, API-key transport, `BLOCKING`, barge-in
on, 1.5 s tool, 8 sessions an arm, 0 errors in 32).** The loop as it was:

  arm     tool ran   call cancelled   fact spoken afterwards   first audio ms
  quiet   8/8        0/8              8/8                      1600 (1568-3616)
  room    8/8        5/8              3/8                      1988 (1573-3756)

  Spoken, quiet vs room: Fisher exact p = 0.026. Cancelled: p = 0.026.

  * **All five losses are the five room sessions where the model spoke before the
    call** (about 2.1 s of voiced audio reached the server, pre-roll included). In the
    other three it called first, the old rule held, and 0 ms of the room got out.
    Speaking first and quiet: 5/5 spoken. That split was made after seeing the data;
    speaking first is settled before the arms differ (0/5 vs 5/5, p = 0.008).
  * A lost answer was not silence: the model turned to the room ("응, 계속 말해 줘.
    듣고 있어.") and never gave the number in the 12 s that were read.
  * It spoke first in 10 of 16 sessions here, against 39/40 in the desktop spike.
    One tool, no screen and another request; which of those matters is not measured.

With `_tool_running` holding the microphone for the whole tool:

  arm     tool ran   call cancelled   fact spoken afterwards   first audio ms
  quiet   8/8        0/8              8/8                      1598 (1569-3619)
  room    8/8        0/8              8/8                      1678 (1577-3607)

  Quiet and room cannot be told apart at N=8 (p = 1.0). The model spoke first in 6
  quiet and 5 room sessions, so the hole was exercised, and 0 ms of the room got out.
  Room before vs after is 3/8 vs 8/8 (p = 0.026), but those are two runs, not
  interleaved arms.

**Not measured:** sound that goes on *after* the tool returns (the room clip stops with
the tool, and the microphone is open again before the answer's first audio); a person
barging in; a room quieter than a `say` clip at full level, or one the speech gate
would shut out; a crowded tool list; `DAEMON_VOICE_BARGE_IN=false`, where the
half-duplex gate already dropped the microphone for the whole round.

Needs GEMINI_API_KEY; it is read from the environment and never printed or written.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import random
import statistics
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from daemon.llm.base import ToolSpec
from daemon.voice.gemini_live import GeminiLiveSession
from evals.voice_desktop_control_spike import (
    CHUNK_BYTES,
    CHUNK_SECONDS,
    INPUT_RATE,
    LEAD_SILENCE_S,
    _fisher,
    _load_env,
    _med,
    _tts_pcm,
)

REQUEST = "내 사물함 번호가 몇 번인지 확인해서 알려 줘."
ROOM = (
    "어제 저녁에 그 식당에 갔었는데 사람이 정말 많더라. 한참 기다렸다가 겨우 들어갔어. "
    "그래도 음식은 꽤 맛있어서 다음에 또 가고 싶더라고."
)
FACT = "4827"
FACT_FORMS = (FACT, "사팔이칠", "사천팔백이십칠")
TOOL_NAME = "lookup_locker"
PERSONA = "너는 사용자의 개인 비서야. 한국어로, 친근하고 간결하게 말해."

WINDOW_S = 12.0
"""Silence after the tool response before "not spoken" may be scored."""
AUDIO_QUIET_S = 4.0
"""...and it must also be this long since the last audio chunk."""
NO_CALL_S = 20.0
TRIAL_BUDGET_S = 75.0


@dataclass
class Row:
    arm: str
    trial: int
    tool_seconds: float
    tool_runs: int = 0
    cancelled: int = 0
    interrupted: int = 0
    """Raw `interrupted` flags from the server."""
    barge_ins: int = 0
    """The ones the product acted on (`VoiceConversation.interruptions`)."""
    spoken: bool = False
    spoken_ms: int | None = None
    """Tool response sent -> the fact complete in the output transcript."""
    first_audio_ms: int | None = None
    call_ms: int | None = None
    """Both from the last voiced sample of the request."""
    audio_before_call: bool = False
    audio_after_response: bool = False
    room_ms: int = 0
    window_s: float = 0.0
    """How long the loop was read after the tool response."""
    ended: str = ""
    said_before: str = ""
    said_after: str = ""
    heard: str = ""
    error: str = ""
    trace: list[list[Any]] = field(default_factory=list)
    """`[ms since the trial began, kind, detail]`."""


class _Trial:
    """What the fakes share: the clock, the trace, and whether the tool is running."""

    def __init__(self, row: Row) -> None:
        self.row = row
        self.t0 = time.perf_counter()
        self.speech_end: float | None = None
        self.tool_running = False
        self.first_audio: float | None = None
        self.last_audio: float | None = None
        self.called_at: float | None = None
        self.responded_at: float | None = None
        self.spoken_at: float | None = None
        self.before = ""
        self.after = ""
        self.heard = ""

    def note(self, kind: str, detail: Any = None) -> float:
        now = time.perf_counter()
        self.row.trace.append([round((now - self.t0) * 1000), kind, detail])
        return now

    def since_speech(self, at: float | None) -> int | None:
        if at is None or self.speech_end is None:
            return None
        return round((at - self.speech_end) * 1000)


class _TracedSession(GeminiLiveSession):
    """The product's session with a tap on the wire. Changes nothing it does."""

    trial: _Trial

    def _parse(self, raw: str | bytes) -> dict[str, Any] | None:
        message = super()._parse(raw)
        if message is not None:
            self._tap(message)
        return message

    def _tap(self, message: dict[str, Any]) -> None:
        trial, row = self.trial, self.trial.row
        if "toolCallCancellation" in message:
            row.cancelled += 1
            trial.note("cancellation")
        if "goAway" in message:
            trial.note("goAway")
        content = message.get("serverContent") or {}
        if content.get("interrupted"):
            row.interrupted += 1
            trial.note("interrupted")
        for part in (content.get("modelTurn") or {}).get("parts") or []:
            data = (part.get("inlineData") or {}).get("data")
            if data:
                now = trial.note("audio", len(data) * 3 // 4)
                trial.first_audio = trial.first_audio or now
                trial.last_audio = now
                if trial.responded_at is not None:
                    row.audio_after_response = True
                elif trial.called_at is None:
                    row.audio_before_call = True
        heard = (content.get("inputTranscription") or {}).get("text")
        if heard:
            trial.note("heard", heard)
            trial.heard += heard
        said = (content.get("outputTranscription") or {}).get("text")
        if said:
            now = trial.note("said", said)
            if trial.responded_at is None:
                trial.before += said
            else:
                trial.after += said
                if trial.spoken_at is None and _has_fact(trial.after):
                    trial.spoken_at = now
        for flag in ("generationComplete", "turnComplete"):
            if content.get(flag):
                trial.note(flag)
        for call in (message.get("toolCall") or {}).get("functionCalls") or []:
            now = trial.note("toolCall", call.get("name"))
            trial.called_at = trial.called_at or now

    async def send_audio(self, chunk: bytes) -> None:
        if self.trial.tool_running and any(chunk):
            self.trial.row.room_ms += round(len(chunk) / 2 / INPUT_RATE * 1000)
        await super().send_audio(chunk)

    async def send_tool_response(self, results: Any) -> None:
        await super().send_tool_response(results)
        now = self.trial.note("toolResponse", [r.ok for r in results])
        self.trial.responded_at = self.trial.responded_at or now


def _has_fact(text: str) -> bool:
    squashed = "".join(ch for ch in text if ch.isalnum())
    return any(form in squashed for form in FACT_FORMS)


class _Audio:
    """The fake hardware: a request, then an open microphone in the arm's room."""

    sample_rate = INPUT_RATE
    playback_sample_rate = 24_000

    def __init__(self, trial: _Trial, request: bytes, room: bytes) -> None:
        self._trial = trial
        self._request = bytes(int(INPUT_RATE * LEAD_SILENCE_S) * 2) + request
        self._room = room
        """Empty in the quiet arm."""

    async def record(self) -> Any:
        next_at = time.perf_counter()
        silence = bytes(CHUNK_BYTES)
        for start in range(0, len(self._request), CHUNK_BYTES):
            yield self._request[start : start + CHUNK_BYTES].ljust(CHUNK_BYTES, b"\x00")
            next_at += CHUNK_SECONDS
            await asyncio.sleep(max(0.0, next_at - time.perf_counter()))
        self._trial.speech_end = self._trial.note("speech-end")
        at = 0
        while True:
            chunk = silence
            if self._room and self._trial.tool_running:
                chunk = self._room[at : at + CHUNK_BYTES].ljust(CHUNK_BYTES, b"\x00")
                at = (at + CHUNK_BYTES) % len(self._room)
            yield chunk
            next_at += CHUNK_SECONDS
            await asyncio.sleep(max(0.0, next_at - time.perf_counter()))

    async def play(self, chunk: bytes) -> None:
        return None

    async def stop_playback(self) -> None:
        self._trial.note("stop_playback")

    async def close(self) -> None:
        return None


class _NullMemory:
    """Records nothing and remembers nothing: not what is being measured."""

    async def record(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def recent(self, limit: int = 20) -> list[Any]:
        return []

    async def seen(self, channel: str, external_id: str) -> bool:
        return False


class _Locker:
    """The one tool. Slow on purpose, and its answer cannot be guessed."""

    risk = "safe"
    spec = ToolSpec(
        name=TOOL_NAME,
        description="Look up the owner's locker number.",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
    )

    def __init__(self, trial: _Trial, seconds: float) -> None:
        self._trial = trial
        self._seconds = seconds

    def preview(self, arguments: Mapping[str, Any]) -> str:
        return TOOL_NAME

    async def run(self, arguments: Mapping[str, Any]) -> str:
        self._trial.row.tool_runs += 1
        self._trial.note("tool-start")
        self._trial.tool_running = True
        try:
            await asyncio.sleep(self._seconds)
        finally:
            self._trial.tool_running = False
            self._trial.note("tool-end")
        return json.dumps({"locker_number": FACT})


async def _until_scored(trial: _Trial) -> None:
    """Return once the trial can be scored either way."""
    while True:
        await asyncio.sleep(0.1)
        now = time.perf_counter()
        if now - trial.t0 > TRIAL_BUDGET_S:
            return
        if trial.spoken_at is not None:
            if now - trial.spoken_at > 1.5:
                return
        elif trial.responded_at is not None:
            quiet_since = max(trial.last_audio or 0.0, trial.responded_at)
            if now - trial.responded_at > WINDOW_S and now - quiet_since > AUDIO_QUIET_S:
                return
        elif trial.called_at is None and trial.speech_end is not None:
            if now - trial.speech_end > NO_CALL_S:
                return


async def _run_once(args: argparse.Namespace, arm: str, trial_no: int, request: bytes,
                    room: bytes) -> Row:
    from daemon.companion import Companion
    from daemon.memory.store import Store
    from daemon.tools.base import Registry
    from daemon.tools.policy import ToolPolicy
    from daemon.tools.runner import ToolRunner
    from daemon.voice.conversation import VoiceConversation
    from daemon.voice.vad import SileroVad

    row = Row(arm=arm, trial=trial_no, tool_seconds=args.tool_seconds)
    trial = _Trial(row)
    silence_ms = os.environ.get("DAEMON_VOICE_SILENCE_DURATION_MS", "").strip()
    with tempfile.TemporaryDirectory() as scratch:
        store = Store.open(Path(scratch) / "spike.sqlite")
        try:
            registry = Registry()
            registry.register(_Locker(trial, args.tool_seconds))
            companion = Companion(
                _NullMemory(), data_dir=Path(scratch),
                tools=ToolRunner(registry, ToolPolicy(store, mode="full"), store),
            )
            rules = companion.tool_rules(origin="owner", surface="voice")
            session = _TracedSession(
                api_key=os.environ["GEMINI_API_KEY"].strip(),
                model=args.model,
                system_instruction=f"{PERSONA}\n\n{rules}",
                tools=companion.specs(origin="owner", surface="voice"),
                start_sensitivity=os.environ.get("DAEMON_VOICE_START_SENSITIVITY", "").strip(),
                end_sensitivity=os.environ.get("DAEMON_VOICE_END_SENSITIVITY", "").strip(),
                silence_duration_ms=int(silence_ms) if silence_ms else None,
                voice_name=os.environ.get("DAEMON_GEMINI_LIVE_VOICE", "").strip() or None,
            )
            session.trial = trial
            conversation = VoiceConversation(
                session, _Audio(trial, request, room if arm == "room" else b""), companion,
                barge_in=True, vad=SileroVad(),
            )
            running = asyncio.create_task(conversation.run())
            scored = asyncio.create_task(_until_scored(trial))
            await asyncio.wait({running, scored}, return_when=asyncio.FIRST_COMPLETED)
            if running.done():
                row.ended = conversation.ended or "?"
                trial.note("loop-ended", row.ended)
            else:
                row.ended = "scored"
            if trial.responded_at is not None:
                row.window_s = round(time.perf_counter() - trial.responded_at, 1)
            scored.cancel()
            running.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await running
            row.barge_ins = conversation.interruptions
        finally:
            store.close()
    row.first_audio_ms = trial.since_speech(trial.first_audio)
    row.call_ms = trial.since_speech(trial.called_at)
    if trial.spoken_at is not None and trial.responded_at is not None:
        row.spoken = True
        row.spoken_ms = round((trial.spoken_at - trial.responded_at) * 1000)
    row.said_before, row.said_after, row.heard = trial.before, trial.after, trial.heard
    return row


def _report(rows: list[Row]) -> None:
    print("\n================ results ================")
    print(f"  {'arm':6} {'tool ran':>9} {'cancelled':>10} {'interrupted':>12} "
          f"{'spoken after':>13} {'any audio after':>16} {'loop quit <8s':>14} "
          f"{'first audio ms':>20} {'room ms sent':>16} {'errors':>7}")
    cells = {arm: [r for r in rows if r.arm == arm] for arm in ("quiet", "room")}
    good = {arm: [r for r in cell if not r.error] for arm, cell in cells.items()}
    for arm, cell in good.items():
        n = len(cell)
        first = [r.first_audio_ms for r in cell if r.first_audio_ms is not None]
        early = sum(not r.spoken and r.ended != "scored" and r.window_s < 8 for r in cell)
        room = statistics.median(r.room_ms for r in cell) if cell else 0
        print(f"  {arm:6} {sum(r.tool_runs > 0 for r in cell):>6}/{n:<2} "
              f"{sum(r.cancelled > 0 for r in cell):>7}/{n:<2} "
              f"{sum(r.interrupted > 0 for r in cell):>9}/{n:<2} "
              f"{sum(r.spoken for r in cell):>10}/{n:<2} "
              f"{sum(r.audio_after_response for r in cell):>13}/{n:<2} "
              f"{early:>11}/{n:<2} {_med(first):>20} {room:>16.0f} "
              f"{len(cells[arm]) - n:>7}")
    quiet, room_cell = good["quiet"], good["room"]
    if not quiet or not room_cell:
        return
    for label, hit in (("spoken afterwards", lambda r: r.spoken),
                       ("cancelled", lambda r: r.cancelled > 0)):
        a, b = sum(map(hit, quiet)), sum(map(hit, room_cell))
        p = _fisher(a, len(quiet) - a, b, len(room_cell) - b)
        print(f"  {label}: quiet {a}/{len(quiet)} vs room {b}/{len(room_cell)}, "
              f"Fisher exact p = {p:.4f}")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--model", default="gemini-live-1")
    parser.add_argument("--trials", type=int, default=8, help="sessions per arm")
    parser.add_argument("--tool-seconds", type=float, default=1.5)
    parser.add_argument("--out", type=Path, default=None, help="append each trial as JSONL")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    _load_env(args.env.expanduser())
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        print("GEMINI_API_KEY is not set")
        return 1
    request, room = _tts_pcm(REQUEST), _tts_pcm(ROOM)
    print(f"model: {args.model}   trials per arm: {args.trials}   tool: {args.tool_seconds}s")
    print(f"request {len(request) / 2 / INPUT_RATE:.2f}s, room clip "
          f"{len(room) / 2 / INPUT_RATE:.2f}s, "
          f"silence_ms={os.environ.get('DAEMON_VOICE_SILENCE_DURATION_MS', '')!r} "
          f"end_sensitivity={os.environ.get('DAEMON_VOICE_END_SENSITIVITY', '')!r}")
    rng = random.Random(args.seed)
    rows: list[Row] = []
    for trial_no in range(1, args.trials + 1):
        arms = ["quiet", "room"]
        rng.shuffle(arms)
        for arm in arms:
            try:
                row = await _run_once(args, arm, trial_no, request, room)
            except Exception as exc:  # noqa: BLE001 - a spike reports rather than raises
                text = f"{type(exc).__name__}: {exc}".replace(key, "<key>")[:300]
                row = Row(arm=arm, trial=trial_no, tool_seconds=args.tool_seconds,
                          error=text)
            rows.append(row)
            if args.out:
                with args.out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
            print(f"  t{trial_no} {arm:5} {'SPOKEN' if row.spoken else 'not spoken':10} "
                  f"tool={row.tool_runs} cancel={row.cancelled} int={row.interrupted}/"
                  f"{row.barge_ins} audio1={row.first_audio_ms} call={row.call_ms} "
                  f"room={row.room_ms}ms window={row.window_s}s ended={row.ended!r} "
                  f"before={row.said_before[:50]!r} after={row.said_after[:80]!r} "
                  f"{row.error}", flush=True)
    _report(rows)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

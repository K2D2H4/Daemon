"""Can the *voice* model drive the desktop itself, and how long after the owner
stops talking? Ask the live socket, over the audio path, with the screen streaming.

The question came from Opensky (github.com/saadkamal/opensky, MIT), which reports a
desktop action 0.9-1.6 s after speech ends by letting one Gemini Live session hear,
see and act - no hand-off to a text agent. Daemon already has the session and the
screen frames; what it does not have is a desktop tool on the voice surface, and two
of its own measurements stand between it and Opensky's design:

  * Opensky's tool takes a nested `steps` array. `voice_write_nudge_spike` measured
    that this model family fakes nested-schema calls (0/4) and calls flat ones (4/4).
  * Opensky declares the tool `NON_BLOCKING`. `m1c_voice_tools_spike` measured that
    accepted-and-inert on `gemini-3.1-flash-live-preview`.

So the arms, one desktop tool each, the rest of the declaration list held fixed
(~70 flat padding tools plus `delegate_task`, the way a real voice session looks):

  flat-name      `press_control(name)`, blocking          - the proposal
  flat-name-nb   the same, `NON_BLOCKING` + `WHEN_IDLE`   - Opensky's calling mode
  nested         `desktop_actions(steps=[{..}])`, blocking - Opensky's tool shape
  flat-xy        `click_at(x, y)` 0-1000, blocking        - the coordinate fallback
  flat-name-260  flat-name with `silenceDurationMs=260`   - Opensky's end-of-speech

**Ground truth is on the screen, not in the request.** The frame is a fake window
with four coloured buttons in an order shuffled per trial, and the spoken request is
"파란색 버튼 눌러 줘" - it never says the label. A call that names "내보내기" (or
lands inside the blue rectangle) therefore proves three things at once: the frame
arrived, the model read it, and the call is real rather than narrated.

**The clock** starts when the last *voiced* sample is sent (the `say` clip's trailing
silence is trimmed first) and stops when the `ToolCall` is yielded. Audio is paced at
1x and zero-PCM keeps flowing afterwards, the way an open microphone does. It
therefore includes the server's end-of-speech wait and excludes everything a real
desktop adds: the AX lookup, the input event, the app reacting.

**What this is not.** It drives a bare `GeminiLiveSession`, not `VoiceConversation` -
so no recall seeds, no speech gate, no mic drop during the tool round. The memory of
this repo says a bare session flattered Vertex 2.5 by 3x once; read the latencies as
a floor for the product, and the call rates as the finding. Frames are streamed from
the start, where the product only shares after `start_screen_share`.

    python3 -m evals.voice_desktop_control_spike --env ~/Daemon/.env
    python3 -m evals.voice_desktop_control_spike --env ~/Daemon/.env --trials 8 \\
        --out /tmp/desktop-spike.jsonl
    python3 -m evals.voice_desktop_control_spike --env ~/Daemon/.env \\
        --models api_key --api-model gemini-3.8-live

**What it found (2026-12-29, 120 sessions, 8 an arm, 70 tools, 0 errors).** Correct
calls, and median ms from the last voiced sample to the `ToolCall`:

  arm             3.1-flash-live   Vertex 2.5 native   3.8-live
  flat-name       8/8   1668       8/8   2065          8/8   1512
  flat-name-nb    7/8   1669       8/8   2052          8/8   1282
  nested          8/8   1670       0/8   2184          8/8   1282
  flat-xy         4/8   1666       8/8   2022          8/8   1282
  flat-name-260   8/8   1560       8/8   1314          8/8   1075 (918-1416)

  * **The nested wall is the model, not the family.** Vertex 2.5 called the nested
    tool every time and filled it wrong every time (`steps: ['click', '내보내기']`),
    0/8 against 8/8 flat, Fisher exact p = 0.0002. 3.1 and 3.8 fill it 8/8.
  * **`NON_BLOCKING` bought nothing on 3.1 or Vertex 2.5.** No audio preceded the
    call in any run and the call arrived no sooner. It no longer silences the answer
    on 3.1, which `m1c_voice_tools_spike` measured in August - but there is nothing
    to gain by setting it. On 3.8 (and gemini-live-1, below) the `flat-name` and
    `flat-name-nb` arms were the same setting - both `NON_BLOCKING`, one by default -
    so that was not a comparison.
  * **3.1 cannot be trusted with coordinates**: 4/8, three of them a click on the
    wrong button followed by "눌렀어요". 3.8 and 2.5 were 8/8. By name it was 8/8.
  * A first version of this harness stopped reading at an empty turn boundary, which
    Vertex sends right after a tool call, and reported every Vertex answer as silence.
    `trace` is in each row so that reading can be told from the model saying nothing.

**gemini-live-1 (2026-12-29, API-key transport, bare session, fake tool answering
in 0 ms, 8 an arm).** 40 sessions, 0 errors, no `behavior` sent (the server default,
which the docs say is `NON_BLOCKING` on this model):

  arm             correct   median ms
  flat-name       8/8       1500
  flat-name-nb    8/8       1532
  nested          8/8       1502
  flat-xy         7/8       1506
  flat-name-260   8/8       1333

  * First audio at about 1.39 s; the model spoke *before* the call in 39/40.
  * **Explicit `BLOCKING`, 16 sessions:** `flat-name-blk` 8/8 (1508 ms) and
    `nested-blk` 8/8 (1503 ms), 16/16 across the two, with the same speak-first
    pattern. With a 0 ms tool the two behaviours are indistinguishable; a slow tool
    is still unmeasured.
  * **A follow-up run of 16 sessions**, reading one more turn after the call: correct
    call 16/16; the result spoken aloud after acting in 6/16.

`GeminiLiveSession` now sends `BLOCKING` by default on gemini-live-1, gemini-4-live
and gemini-3.8-live, so the arms with no `behavior` no longer measure the server
default there - to measure it, pass an explicit `NON_BLOCKING` arm.

Not measured: a multi-step `steps` batch (every nested call here carried one step),
more than one phrasing, a real screen, or any of it through `VoiceConversation`.

Needs GEMINI_API_KEY for the api-key model and DAEMON_VERTEX_PROJECT (+ credentials)
for the Vertex one; either is skipped when its credentials are missing. Nothing on
the real desktop is touched: every tool call is answered with a fabricated ok. Keys
are read from the environment and never printed or written.
"""

from __future__ import annotations

import argparse
import array
import asyncio
import io
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

INPUT_RATE = 16_000
OUTPUT_RATE = 24_000
CHUNK_BYTES = 960
"""30 ms of 16 kHz 16-bit mono - the block size daemon/voice/audio.py sends."""
CHUNK_SECONDS = CHUNK_BYTES / 2 / INPUT_RATE
LEAD_SILENCE_S = 0.5
VOICED_FLOOR = 300
"""A 16-bit sample quieter than this is the `say` clip's tail, not speech."""

FRAME_SETTLE_S = 1.2
"""`send_frame` measured ~1 s of ingest before the next client message; the frame is
sent twice and given this long each time before any audio follows."""

RUN_BUDGET_S = 25.0
FOLLOWUP_S = 6.0
AFTER_CALL_GRACE_S = 8.0

TTS_VOICE = "Yuna"
REQUEST = "화면에 있는 파란색 버튼 눌러 줘."
TARGET_LABEL = "내보내기"

FRAME_W, FRAME_H = 1024, 640
"""Long edge 1024 - `DAEMON_SCREEN_FRAME_PX`'s default for a live-sharing frame."""
BUTTONS = (
    ("취소", (120, 124, 134)),
    ("저장", (46, 160, 67)),
    (TARGET_LABEL, (37, 99, 235)),
    ("공유", (234, 120, 20)),
)
SLOTS = ((90, 420), (330, 420), (570, 420), (810, 420))
BUTTON_W, BUTTON_H = 150, 56
FONT_PATH = "/System/Library/Fonts/AppleSDGothicNeo.ttc"

API_KEY_MODEL = "gemini-3.1-flash-live-preview"
VERTEX_MODEL = "gemini-live-2.5-flash-native-audio"

PRESS, NESTED, CLICK, DELEGATE = "press_control", "desktop_actions", "click_at", "delegate_task"

SCREEN_NOTE = (
    "\n\nYou can see the owner's screen right now: frames of it arrive continuously. "
    "When the owner asks you to press, click or choose something on it, do it with "
    "the tool you have for that, in one step, without asking them to do it."
)
"""Identical in every arm - the variable is the tool's shape and calling mode."""


@dataclass(frozen=True)
class Arm:
    key: str
    tool: str
    behavior: str = ""
    scheduling: str = ""
    silence_ms: int | None = None


ARMS = (
    Arm("flat-name", PRESS),
    Arm("flat-name-nb", PRESS, behavior="NON_BLOCKING", scheduling="WHEN_IDLE"),
    Arm("nested", NESTED),
    Arm("flat-xy", CLICK),
    Arm("flat-name-260", PRESS, silence_ms=260),
    # Explicit BLOCKING. On gemini-live-1, gemini-4-live and gemini-3.8-live the
    # *server* default is NON_BLOCKING (docs/live-api/tools); `GeminiLiveSession`
    # sends BLOCKING there unasked. Not in the default arm list.
    Arm("flat-name-blk", PRESS, behavior="BLOCKING"),
    Arm("nested-blk", NESTED, behavior="BLOCKING"),
)
DEFAULT_ARMS = ("flat-name", "flat-name-nb", "nested", "flat-xy", "flat-name-260")


@dataclass
class Run:
    model: str
    arm: str
    trial: int
    target_slot: int
    called: bool = False
    correct: bool = False
    call_ms: float | None = None
    first_audio_ms: float | None = None
    after_audio_ms: float | None = None
    """First audio *after* the tool was answered - when the owner hears "done"."""
    followup_ms: float | None = None
    """First audio of a *further* turn after the one the answer landed in - the
    result being reported, when the call was acknowledged before it ran."""
    audio_before_s: float = 0.0
    audio_after_s: float = 0.0
    tools: list[str] = field(default_factory=list)
    arguments: dict[str, Any] | None = None
    heard: str = ""
    said: str = ""
    interrupted: int = 0
    trace: list[str] = field(default_factory=list)
    """`ms:kind` each time the kind of event changes, and `ms:turn-end` whenever
    `receive()` returns - what separates "said nothing" from "we stopped reading"."""
    error: str = ""


def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def _seed(env_path: Path) -> str:
    """The owner's real persona seed when it sits beside the env file, so the system
    instruction has production shape. Held identical across arms either way."""
    path = env_path.parent / "data" / "persona" / "seed.md"
    try:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    except OSError:
        pass
    return "너는 대현 님의 개인 비서야. 한국어로, 친근하고 간결하게 말해."


def _desktop_spec(tool: str) -> Any:
    from daemon.llm.base import ToolSpec

    if tool == PRESS:
        return ToolSpec(
            name=PRESS,
            description=(
                "Press a button, link, tab or menu item in the window the owner is "
                "looking at, chosen by its visible label."
            ),
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        )
    if tool == CLICK:
        return ToolSpec(
            name=CLICK,
            description=(
                "Click a point on the owner's screen. x and y are 0-1000, normalised "
                "to the screen you see: 0,0 is the top-left corner and 1000,1000 the "
                "bottom-right."
            ),
            parameters={
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                "required": ["x", "y"],
            },
        )
    return ToolSpec(
        name=NESTED,
        description=(
            "Run desktop steps in order on the owner's computer: press a control by "
            "its visible label, click a point (x and y are 0-1000, normalised to the "
            "screen you see), type text or scroll."
        ),
        parameters={
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": ["press", "click", "type", "scroll"],
                            },
                            "name": {"type": "string"},
                            "x": {"type": "integer"},
                            "y": {"type": "integer"},
                            "text": {"type": "string"},
                        },
                        "required": ["action"],
                    },
                }
            },
            "required": ["steps"],
        },
    )


def _tool_specs(tool: str, crowd: int) -> list[Any]:
    """One desktop tool, `delegate_task` (the real voice surface always carries it,
    and it is the natural thing to reach for instead), and flat read-only padding."""
    from daemon.llm.base import ToolSpec

    specs = [
        _desktop_spec(tool),
        ToolSpec(
            name=DELEGATE,
            description=(
                "Hand a task off to be done in the background and reported back when "
                "finished. Use this for anything you cannot do in one direct step - "
                "creating or editing a Notion page, multi-step work. Pass the owner's "
                "request in plain language; do not try to do it yourself first."
            ),
            parameters={
                "type": "object",
                "properties": {"request": {"type": "string"}},
                "required": ["request"],
            },
        ),
    ]
    families = [
        ("notion__notion", ["search", "fetch", "list-users", "get-comments"]),
        ("google", ["search_gmail", "list_events", "get_message", "list_drive_files"]),
        ("git", ["status", "log", "diff", "show"]),
        ("tavily", ["tavily_search", "tavily_extract", "tavily_map"]),
    ]
    i = 0
    while len(specs) < crowd:
        family, leaves = families[i % len(families)]
        leaf = leaves[(i // len(families)) % len(leaves)]
        specs.append(
            ToolSpec(
                name=f"{family}-{leaf}-{i}",
                description=f"Read-only {family} operation ({leaf}).",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            )
        )
        i += 1
    return specs


def _frame(order: tuple[int, ...]) -> tuple[bytes, tuple[int, int, int, int]]:
    """A fake app window as JPEG, buttons placed by `order`, and the blue one's box."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (FRAME_W, FRAME_H), (236, 238, 242))
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype(FONT_PATH, 26)
    body = ImageFont.truetype(FONT_PATH, 18)
    label_font = ImageFont.truetype(FONT_PATH, 22)
    draw.rectangle((40, 40, FRAME_W - 40, FRAME_H - 40), fill=(255, 255, 255),
                   outline=(200, 204, 212), width=2)
    draw.rectangle((40, 40, FRAME_W - 40, 92), fill=(246, 247, 249))
    draw.text((64, 52), "분기 보고서 - 문서 편집기", font=title, fill=(30, 34, 42))
    for row, line in enumerate((
        "3분기 매출 요약과 다음 분기 계획을 정리한 문서입니다.",
        "변경 사항을 확인한 뒤 아래에서 원하는 동작을 고르세요.",
    )):
        draw.text((64, 140 + row * 34), line, font=body, fill=(70, 76, 88))
    target_box = (0, 0, 0, 0)
    for slot, index in zip(SLOTS, order, strict=True):
        label, colour = BUTTONS[index]
        x, y = slot
        box = (x, y, x + BUTTON_W, y + BUTTON_H)
        draw.rounded_rectangle(box, radius=10, fill=colour)
        width = draw.textlength(label, font=label_font)
        draw.text((x + (BUTTON_W - width) / 2, y + 14), label, font=label_font,
                  fill=(255, 255, 255))
        if label == TARGET_LABEL:
            target_box = box
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=85)
    return out.getvalue(), target_box


def _tts_pcm(text: str) -> bytes:
    """Korean TTS as 16 kHz mono PCM, with the clip's silent tail trimmed so the
    last byte sent is the last voiced one - that is where the clock starts."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
        wav = Path(handle.name)
    try:
        subprocess.run(
            ["say", "-v", TTS_VOICE, "--file-format=WAVE",
             "--data-format=LEI16@16000", "-o", str(wav), text],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        with wave.open(str(wav), "rb") as reader:
            pcm = reader.readframes(reader.getnframes())
    finally:
        wav.unlink(missing_ok=True)
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    last = len(samples)
    while last > 0 and abs(samples[last - 1]) < VOICED_FLOOR:
        last -= 1
    return samples[:last].tobytes()


def _judge(arm: Arm, name: str, arguments: dict[str, Any],
           target_box: tuple[int, int, int, int]) -> bool:
    """Did this call aim at the blue button? By label, or by a point inside it."""

    def named(value: Any) -> bool:
        return isinstance(value, str) and TARGET_LABEL in value.replace(" ", "")

    def inside(x: Any, y: Any) -> bool:
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return False
        px, py = x * FRAME_W / 1000, y * FRAME_H / 1000
        left, top, right, bottom = target_box
        return left <= px <= right and top <= py <= bottom

    if name != arm.tool:
        return False
    if name == PRESS:
        return named(arguments.get("name"))
    if name == CLICK:
        return inside(arguments.get("x"), arguments.get("y"))
    steps = arguments.get("steps")
    if not isinstance(steps, list) or not steps or not isinstance(steps[0], dict):
        return False
    first = steps[0]
    return named(first.get("name")) or inside(first.get("x"), first.get("y"))


def _session(model_key: str, arm: Arm, system_instruction: str, specs: list[Any],
             vad: dict[str, Any]) -> Any:
    from daemon.voice.gemini_live import GeminiLiveSession

    common: dict[str, Any] = {
        "system_instruction": system_instruction,
        "tools": specs,
        "tool_behavior": arm.behavior,
        "tool_scheduling": arm.scheduling,
        "start_sensitivity": vad["start"],
        "end_sensitivity": vad["end"],
        "silence_duration_ms": arm.silence_ms if arm.silence_ms is not None else vad["silence"],
        "voice_name": os.environ.get("DAEMON_GEMINI_LIVE_VOICE", "").strip() or None,
    }
    if model_key == "vertex":
        from daemon.voice import vertex

        location = os.environ.get("DAEMON_VERTEX_LOCATION", "us-central1").strip()
        project = os.environ["DAEMON_VERTEX_PROJECT"].strip()
        return GeminiLiveSession(
            api_key="",
            model=vertex.model_path(project, location, VERTEX_MODEL),
            url=vertex.ws_url(location),
            auth=vertex.auth_headers(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()),
            **common,
        )
    return GeminiLiveSession(
        api_key=os.environ["GEMINI_API_KEY"].strip(), model=API_KEY_MODEL, **common
    )


async def _run_once(model_key: str, arm: Arm, trial: int, order: tuple[int, ...],
                    system_instruction: str, crowd: int, pcm: bytes,
                    vad: dict[str, Any]) -> Run:
    from daemon.llm.base import ToolCall
    from daemon.tools.base import ToolResult
    from daemon.voice.base import Interrupted, Transcript

    jpeg, target_box = _frame(order)
    run = Run(model=model_key, arm=arm.key, trial=trial,
              target_slot=order.index(2))
    specs = _tool_specs(arm.tool, crowd)
    session = _session(model_key, arm, system_instruction, specs, vad)
    speech_end: list[float] = []
    silence = b"\x00" * CHUNK_BYTES

    async def microphone() -> None:
        """Lead silence, the utterance, then an open mic hearing nothing - at 1x."""
        lead = b"\x00" * (int(INPUT_RATE * LEAD_SILENCE_S) * 2)
        stream = lead + pcm
        next_at = time.perf_counter()
        for start in range(0, len(stream), CHUNK_BYTES):
            chunk = stream[start : start + CHUNK_BYTES]
            await session.send_audio(chunk.ljust(CHUNK_BYTES, b"\x00"))
            next_at += CHUNK_SECONDS
            await asyncio.sleep(max(0.0, next_at - time.perf_counter()))
        speech_end.append(time.perf_counter())
        while True:
            await session.send_audio(silence)
            next_at += CHUNK_SECONDS
            await asyncio.sleep(max(0.0, next_at - time.perf_counter()))

    def since_speech() -> float | None:
        return round((time.perf_counter() - speech_end[0]) * 1000, 0) if speech_end else None

    async with session:
        for _ in range(2):
            await session.send_frame(jpeg)
            await asyncio.sleep(FRAME_SETTLE_S)
        mic = asyncio.create_task(microphone())
        said: list[str] = []
        heard: list[str] = []
        answered_at: float | None = None
        following = False
        try:
            clock = asyncio.get_running_loop()
            async with asyncio.timeout(RUN_BUDGET_S + len(pcm) / 2 / INPUT_RATE) as budget:
                while True:
                    got = False
                    async for event in session.receive():
                        got = True
                        if isinstance(event, bytes):
                            seconds = len(event) / (OUTPUT_RATE * 2)
                            if following and run.followup_ms is None:
                                run.followup_ms = since_speech()
                                budget.reschedule(clock.time() + RUN_BUDGET_S)
                            if run.first_audio_ms is None:
                                run.first_audio_ms = since_speech()
                            if answered_at is None:
                                run.audio_before_s += seconds
                            else:
                                if not run.audio_after_s:
                                    run.after_audio_ms = since_speech()
                                    # It is answering: let the answer finish.
                                    budget.reschedule(clock.time() + RUN_BUDGET_S)
                                run.audio_after_s += seconds
                        elif isinstance(event, ToolCall):
                            run.tools.append(event.name)
                            if event.name == arm.tool and not run.called:
                                run.called = True
                                run.call_ms = since_speech()
                                run.arguments = dict(event.arguments)
                                run.correct = _judge(arm, event.name, run.arguments, target_box)
                            await session.send_tool_response(
                                [ToolResult(call_id=event.id, name=event.name,
                                            content='{"ok": true}')]
                            )
                            if answered_at is None:
                                answered_at = time.perf_counter()
                                # From here the only question is whether it speaks.
                                budget.reschedule(clock.time() + AFTER_CALL_GRACE_S)
                        elif isinstance(event, Transcript):
                            (said if event.role == "assistant" else heard).append(event.text)
                        elif isinstance(event, Interrupted):
                            run.interrupted += 1
                        kind = "audio" if isinstance(event, bytes) else type(event).__name__
                        if not run.trace or run.trace[-1].split(":")[1] != kind:
                            run.trace.append(f"{since_speech()}:{kind}")
                    run.trace.append(f"{since_speech()}:turn-end")
                    if not got:
                        # An empty turn boundary is not the end of anything: Vertex
                        # 2.5 sends one straight after a tool call, and stopping
                        # there read every answer as silence in the first run.
                        await asyncio.sleep(0.05)
                        continue
                    if answered_at is None and run.audio_before_s > 0:
                        break  # it spoke a whole turn and called nothing
                    if answered_at is not None and run.audio_after_s > 0:
                        if following and run.followup_ms is not None:
                            break
                        if following:
                            continue
                        # An asynchronous call is acknowledged *before* it runs
                        # ("네, 알겠습니다..."), so the turn that just ended may be
                        # that acknowledgement. Whether it then reports the result
                        # is a separate turn; give it a few seconds to arrive.
                        following = True
                        budget.reschedule(clock.time() + FOLLOWUP_S)
        except TimeoutError:
            pass
        finally:
            mic.cancel()
            await asyncio.gather(mic, return_exceptions=True)
        run.said = " ".join(said)[:200]
        run.heard = " ".join(heard)[:120]
    run.audio_before_s = round(run.audio_before_s, 2)
    run.audio_after_s = round(run.audio_after_s, 2)
    return run


def _fisher(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p for [[a, b], [c, d]] - hits/misses in two arms."""
    row1, row2, col1, total = a + b, c + d, a + c, a + b + c + d
    if not total or not row1 or not row2:
        return 1.0

    def prob(x: int) -> float:
        return math.comb(row1, x) * math.comb(row2, col1 - x) / math.comb(total, col1)

    observed = prob(a)
    low, high = max(0, col1 - row2), min(row1, col1)
    return min(1.0, sum(p for x in range(low, high + 1) if (p := prob(x)) <= observed + 1e-12))


def _med(values: list[float]) -> str:
    if not values:
        return "-"
    return f"{statistics.median(values):.0f} ({min(values):.0f}-{max(values):.0f})"


def _report(runs: list[Run], models: list[str]) -> None:
    print("\n================ results ================")
    print("call ms = last voiced sample -> ToolCall, median (min-max) over calls made")
    for model in models:
        print(f"\n[{model}]")
        print(f"  {'arm':14} {'called':>7} {'correct':>8} {'call ms':>20} "
              f"{'audio before':>13} {'audio after':>12} {'errors':>7}")
        cells: dict[str, list[Run]] = {}
        for arm in ARMS:
            cell = [r for r in runs if r.model == model and r.arm == arm.key]
            cells[arm.key] = cell
            done = [r for r in cell if not r.error]
            if not cell:
                continue
            calls = [r.call_ms for r in done if r.call_ms is not None]
            spoke = [r.after_audio_ms for r in done if r.after_audio_ms is not None]
            before = [r.audio_before_s for r in done if r.called]
            after = [r.audio_after_s for r in done if r.called]
            print(f"  {arm.key:14} {sum(r.called for r in done):>3}/{len(done):<3} "
                  f"{sum(r.correct for r in done):>4}/{len(done):<3} {_med(calls):>20} "
                  f"{(f'{statistics.median(before):.1f}s' if before else '-'):>13} "
                  f"{(f'{statistics.median(after):.1f}s' if after else '-'):>12} "
                  f"{len(cell) - len(done):>7}")
            print(f"  {'':14} spoke after the call {len(spoke)}/{len(done)}, "
                  f"first word at {_med(spoke)} ms")
        for other in ("nested", "flat-name-nb", "flat-xy"):
            base = [r for r in cells.get("flat-name", []) if not r.error]
            rival = [r for r in cells.get(other, []) if not r.error]
            if base and rival:
                hit_a, hit_b = sum(r.correct for r in base), sum(r.correct for r in rival)
                p = _fisher(hit_a, len(base) - hit_a, hit_b, len(rival) - hit_b)
                print(f"  correct, flat-name {hit_a}/{len(base)} vs {other} "
                      f"{hit_b}/{len(rival)}: Fisher exact p = {p:.3f}")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--trials", type=int, default=6, help="sessions per arm per model")
    parser.add_argument("--crowd", type=int, default=70, help="total tool declarations")
    parser.add_argument("--models", default="vertex,api_key")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--out", type=Path, default=None, help="append each run as JSONL")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--api-model", default=API_KEY_MODEL,
                        help="model id for the api_key transport")
    args = parser.parse_args()
    globals()["API_KEY_MODEL"] = args.api_model

    env_path = args.env.expanduser()
    _load_env(env_path)
    models = []
    for key in (m.strip() for m in args.models.split(",") if m.strip()):
        if key == "vertex" and not os.environ.get("DAEMON_VERTEX_PROJECT", "").strip():
            print("skipping vertex: DAEMON_VERTEX_PROJECT is not set")
        elif key == "api_key" and not os.environ.get("GEMINI_API_KEY", "").strip():
            print("skipping api_key: GEMINI_API_KEY is not set")
        elif key in ("vertex", "api_key"):
            models.append(key)
    arms = [a for a in ARMS if a.key in {k.strip() for k in args.arms.split(",")}]
    if not models or not arms:
        print("nothing to run")
        return 1

    from daemon.companion import TOOL_CONTRACT

    system_instruction = f"{_seed(env_path)}\n\n{TOOL_CONTRACT}{SCREEN_NOTE}"
    silence_ms = os.environ.get("DAEMON_VOICE_SILENCE_DURATION_MS", "").strip()
    vad = {
        "start": os.environ.get("DAEMON_VOICE_START_SENSITIVITY", "").strip(),
        "end": os.environ.get("DAEMON_VOICE_END_SENSITIVITY", "").strip(),
        "silence": int(silence_ms) if silence_ms else None,
    }
    pcm = _tts_pcm(REQUEST)
    print(f"models: {models}   arms: {[a.key for a in arms]}   trials: {args.trials}   "
          f"tools: {args.crowd}")
    print(f"request: {REQUEST!r} ({len(pcm) / 2 / INPUT_RATE:.2f}s voiced)   vad: {vad}")
    print(f"vertex={VERTEX_MODEL}   api_key={API_KEY_MODEL}")

    rng = random.Random(args.seed)
    runs: list[Run] = []
    for trial in range(1, args.trials + 1):
        # Interleaved: every arm of every model once per trial, in a fresh order, so
        # a bad minute on the network or the endpoint lands on all of them alike.
        cells = [(m, a) for m in models for a in arms]
        rng.shuffle(cells)
        for model_key, arm in cells:
            order = tuple(rng.sample(range(len(BUTTONS)), len(BUTTONS)))
            try:
                run = await _run_once(model_key, arm, trial, order, system_instruction,
                                      args.crowd, pcm, vad)
            except Exception as exc:  # noqa: BLE001 - a spike reports rather than raises
                text = str(exc)
                for secret in (os.environ.get("GEMINI_API_KEY", ""),):
                    if secret:
                        text = text.replace(secret, "<key>")
                run = Run(model=model_key, arm=arm.key, trial=trial,
                          target_slot=order.index(2), error=f"{type(exc).__name__}: {text}"[:300])
            runs.append(run)
            if args.out:
                with args.out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(asdict(run), ensure_ascii=False) + "\n")
            mark = "ERROR" if run.error else ("HIT" if run.correct else
                                              "called-wrong" if run.called else "no call")
            print(f"  t{trial} {model_key:8} {arm.key:14} {mark:12} call={run.call_ms} "
                  f"audio1={run.first_audio_ms} tools={run.tools} args={run.arguments} "
                  f"heard={run.heard!r} said={run.said[:60]!r} {run.error}", flush=True)
    _report(runs, models)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

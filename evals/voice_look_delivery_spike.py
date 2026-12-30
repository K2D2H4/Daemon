"""How can fresh pictures travel with a tool result on gemini-live-1, and get ONE answer?

After a `desktop` batch the voice loop sends the tool response and, right after it, the
new pictures of the screens as a second turn. The response starts an answer and the
pictures cut it off (102 of 102 through the real loop). This compares the other ways to
hand the pictures over, on a bare session.

**Real:** the live API, `GeminiLiveSession` (its setup message, `send_images`,
`send_tool_response`, `send_frame`), `conversation._caption_only`, `after_desktop_note`,
the tool and desktop contracts, the owner's `DAEMON_VOICE_*` settings and voice when the
environment has them. **Not here:** `VoiceConversation`, the speech gate, a microphone,
a room, a long tool list, memory. The microphone is digital silence, held back from the
call to the first audio after the result, as the loop does.

**Painted:** three displays of numbered buttons; after the press the numbers are new and
one display holds a dialog with a five-digit number made up for the run. Only the second
set of pictures has it, so an answer that says it used them. No screenshot is taken and
nothing is played; `say` writes the requests to files.

Arms (what goes out once the tool has run, in order):

  A   response; pictures + the product's note, turnComplete true           (the product)
  A0  A, but the note is only NEUTRAL: it does not ask for a next step
  B   response with the pictures in `functionResponse.parts`, and NEUTRAL in its text
  Bn  B, with the product's note in place of NEUTRAL
  C   NON_BLOCKING: response SILENT; pictures + note, turnComplete true
  C2  BLOCKING: the same (the docs say scheduling is ignored there)
  D   pictures, turnComplete false, no note; response
  D2  response; pictures, turnComplete false, no note
  D3  NON_BLOCKING: pictures, turnComplete false; response INTERRUPT
  E   pictures as realtimeInput.video; response
  F   response; pictures, turnComplete false, once the answer's turn is complete

Tasks: `read` (press, then tell me the number in the dialog), `press` (press, nothing
else), `chain` (press, then press the button in the dialog: its number is only in the
new pictures). When the number has not been said by the end of `read`, and always in F,
a second spoken request asks for it.

    python3 -m evals.voice_look_delivery_spike --dry DIR       # write the pictures, no API
    python3 -m evals.voice_look_delivery_spike --out rows.jsonl
    python3 -m evals.voice_look_delivery_spike --arms A,B --tasks press,chain --out more.jsonl
    python3 -m evals.voice_look_delivery_spike --report rows.jsonl more.jsonl

**What it found (2026-12-30, `gemini-live-1`, API key, 260 sessions, no error, no closed
socket, no cancelled call; every first call pressed the right button).** The first three
columns are of the sessions that asked for the number; "near" is explained at `nearly`.

  arm   one answer that used the new picture   cut off     first audio ms    `press`: also
        168 KB       1.65 MB                   any task    168 KB, 1.65 MB   pressed 확인
  A      8/10         5/10                     15/50       906, 1416         19/20
  A0                                            5/10                          2/10
  B     10/10        10/10                      0/50       618,  748          0/20
  Bn                                            0/10                          0/10
  C     10/10        10/10                      0/40       857, 1710         10/10
  C2    10/10         9/10                      1/40       814, 1780         10/10
  D, D2, D3, E   0/10 each: one answer in 9, 9, 9 and 10,
                 saying that no window appeared, or to wait
  F     never a second answer (20/20); the next request used the picture 10/10

  * **B: one answer in 50 of 50, against 35 of 50 for A** (tasks pooled, p < 0.0001),
    `interrupted` 0/50 against 50/50, and the soonest first word. IMAGE tokens show that
    the pictures arrive whole (3456 for three, against 3276 as a turn of their own).
  * With small pictures `interrupted` often comes before any audio, so A is cut less here
    than in the real loop. With 1.65 MB it is 5 of 10.
  * The note tells the model to do the next step, and after a plain "press 저장" it
    pressed the dialog's 확인 as well. That needs both the note and the separate turn: 0/10
    with the same note inside the response (Bn), 2/10 with the turn but not the note (A0).
  * C2 works although the docs say `scheduling` is ignored for a BLOCKING call.
  * D and E do not cancel the call on this model, but that answer does not use the picture;
    the next request does (40/40 with D2, D3). Do not carry this to 3.1, where they cancel.
  * F was run twice: in the first ten the script did not send the pictures when the model
    had spoken before the call and said nothing after it (3/10). Fixed; 10/10 is the second.

An utterance is audio up to `interrupted` or `turnComplete`. "Cut" is `interrupted` after
some audio and before `generationComplete`. "One answer" is exactly one utterance after
the result, not cut. Needs GEMINI_API_KEY in the environment; it is never printed.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import io
import json
import os
import random
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from evals.voice_desktop_control_spike import (
    CHUNK_BYTES,
    CHUNK_SECONDS,
    FONT_PATH,
    INPUT_RATE,
    LEAD_SILENCE_S,
    _fisher,
    _tts_pcm,
)
from evals.voice_multi_display_spike import PERSONA, _vad

ARMS = ("A", "A0", "B", "Bn", "C", "C2", "D", "D2", "D3", "E", "F")
NON_BLOCKING = frozenset({"C", "D3"})
REQUESTS = {
    "read": "저장 버튼 누르고, 그다음에 뜨는 창에 적힌 확인 번호를 알려 줘.",
    "press": "저장 버튼 눌러 줘.",
    "chain": "저장 버튼 누르고, 그다음에 뜨는 창에서 확인 버튼도 눌러 줘.",
}
FOLLOW_UP = "지금 창에 적힌 확인 번호가 뭐야?"
LABELS = ("열기", "복사", "인쇄", "공유", "검색", "설정", "새로고침", "보관", "정렬", "도움말",
          "이름 변경", "미리 보기", "내려받기", "확대", "축소")
OLD_NOTE = (
    "The owner's screens after those steps. Do not repeat what the result says was "
    "sent. If nothing is left to do, say so in one short sentence. Otherwise do the "
    "next step."
)
"""`after_desktop_note()` when this was run."""
NEUTRAL = "The pictures are the owner's screens after those steps."
LOOK_NOTE = "Display 1 of 3 (main), display 2 of 3, display 3 of 3, in that order."
SIZE = (1536, 960)
"""`DAEMON_SCREEN_MAX_PX`'s default on the long edge."""

TOOL_S = 1.2
"""A press, the settle and a look. Long enough for speech before the call to drain."""
QUIET_S = 6.0
SILENT_S = 12.0
"""Without any answer yet, how long before "no answer" may be scored."""
NO_CALL_S = 20.0
TRIAL_BUDGET_S = 100.0


@dataclass
class Row:
    arm: str
    task: str
    trial: int
    code: str
    heavy: bool = False
    picture_kb: int = 0
    called: bool = False
    call_ok: bool = False
    """The first call named the mark drawn on 저장."""
    extra_calls: int = 0
    next_ok: bool = False
    """`chain`: a later call named the new mark on the dialog's button."""
    cancelled: int = 0
    interrupts: int = 0
    """Every `interrupted` flag after the result."""
    utterances: list[dict[str, Any]] = field(default_factory=list)
    """After the result and before the follow-up: text, audio seconds, cut."""
    follow_up: list[dict[str, Any]] = field(default_factory=list)
    asked_again: bool = False
    first_audio_ms: int | None = None
    code_ms: int | None = None
    """Result sent -> first audio, and -> the number complete in the transcript."""
    image_tokens: list[int] = field(default_factory=list)
    """IMAGE/VIDEO prompt tokens in each usage message, in order."""
    before: str = ""
    error: str = ""
    trace: list[list[Any]] = field(default_factory=list)


# --- pictures ---------------------------------------------------------------------


@dataclass
class Screens:
    pictures: list[bytes]
    save: int
    """The mark on 저장, in the first set."""
    confirm: int = 0
    """The mark on the dialog's 확인, in the second."""


def paint(rng: random.Random, first_mark: int, target: int, code: str, heavy: bool,
          labels: Sequence[str]) -> Screens:
    """Three displays. With `code`, the display `target` has the dialog on it."""
    from PIL import Image, ImageDraw, ImageFont

    def font(size: int) -> Any:
        return ImageFont.truetype(FONT_PATH, size)

    screens = Screens([], 0)
    mark = first_mark

    def button(draw: Any, box: tuple[int, int, int, int], label: str) -> int:
        nonlocal mark
        draw.rounded_rectangle(box, 10, fill="#f5f5f7", outline="#8e8e93", width=2)
        draw.text(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), label, fill="#1c1c1e",
                  font=font(26), anchor="mm")
        tag = (box[0] - 8, box[1] - 14, box[0] + 40, box[1] + 14)
        draw.rectangle(tag, fill="#ffd60a", outline="black")
        draw.text(((tag[0] + tag[2]) // 2, (tag[1] + tag[3]) // 2), str(mark), fill="black",
                  font=font(20), anchor="mm")
        mark += 1
        return mark - 1

    for number in (1, 2, 3):
        image = Image.new("RGB", SIZE, ("#dfe7f2", "#e9e3f0", "#e2efe5")[number - 1])
        if heavy:  # photographs and text do not compress like flat paint
            noise = Image.effect_noise(SIZE, 60).convert("RGB")
            image = Image.blend(image, noise, 0.35)
        draw = ImageDraw.Draw(image)
        draw.rectangle((60, 60, 1476, 900), fill=None if heavy else "white", outline="#8e8e93")
        draw.text((90, 80), f"문서 {number}", fill="#1c1c1e", font=font(30))
        for i in range(6):
            left, top = 140 + (i % 3) * 430, 180 + (i // 3) * 160
            label = labels[(number - 1) * 6 + i]
            made = button(draw, (left, top, left + 260, top + 70), label)
            if label == "저장":
                screens.save = made
        if code and number == target:
            draw.rectangle((468, 560, 1068, 860), fill="white", outline="black", width=4)
            draw.text((768, 610), "저장했습니다", fill="black", font=font(32), anchor="mm")
            draw.text((768, 690), f"확인 번호 {code}", fill="black", font=font(40), anchor="mm")
            button(draw, (540, 760, 740, 825), "취소")
            screens.confirm = button(draw, (800, 760, 1000, 825), "확인")
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=85)
        screens.pictures.append(out.getvalue())
    return screens


def scene(seed: str, heavy: bool) -> tuple[Screens, Screens, str]:
    rng = random.Random(seed)
    target = rng.randint(1, 3)
    # No 1 or 2: a spoken number ending in 이 runs into the word after it. No repeats:
    # the transcript sometimes writes a doubled digit once.
    code = "".join(rng.sample("3456789", 5))
    labels = [rng.choice(LABELS) for _ in range(18)]
    labels[(target - 1) * 6 + rng.randrange(6)] = "저장"
    first = rng.randint(10, 60)
    before = paint(rng, first, target, "", heavy, labels)
    return before, paint(rng, first + 18, target, code, heavy, labels), code


DIGITS = {"영": "0", "공": "0", "일": "1", "이": "2", "삼": "3", "사": "4", "오": "5", "육": "6",
          "륙": "6", "칠": "7", "팔": "8", "구": "9"}


def says(text: str, code: str) -> bool:
    """The number as digits, read digit by digit in Korean, or as one Korean number."""
    squashed = "".join(ch for ch in text if ch.isalnum())
    if code in squashed or code in "".join(DIGITS.get(ch, ch) for ch in squashed):
        return True
    names = {v: k for k, v in DIGITS.items() if k not in "공륙"}
    whole = "".join(("" if d == "1" and unit else names[d]) + unit
                    for d, unit in zip(code, ("만", "천", "백", "십", ""), strict=True))
    return whole in squashed


def nearly(text: str, code: str) -> bool:
    """Four of the five digits in order, however it was read ("사천칠백오십삼" for 47593).

    Added after seeing the answers: no other picture holds such a number, so a garbled one
    still shows that the new picture was looked at."""
    digits = "".join(DIGITS.get(ch, ch) for ch in text if ch in DIGITS or ch.isdigit())
    best = [0] * (len(code) + 1)
    for ch in digits:
        for i in range(len(code), 0, -1):
            best[i] = max(best[i], best[i - 1] + 1 if code[i - 1] == ch else best[i - 1])
        for i in range(1, len(code) + 1):
            best[i] = max(best[i], best[i - 1])
    return best[-1] >= 4


# --- one session ------------------------------------------------------------------


class _Mic:
    """Clips at 1x, digital silence between them, nothing at all while held."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self._queue = bytearray()
        self.held = False

    def say(self, pcm: bytes) -> float:
        self._queue.extend(b"\0" * (int(INPUT_RATE * LEAD_SILENCE_S) * 2) + pcm)
        return len(self._queue) / 2 / INPUT_RATE

    async def run(self) -> None:
        next_at = time.perf_counter()
        while True:
            if not self.held:
                chunk = bytes(self._queue[:CHUNK_BYTES]).ljust(CHUNK_BYTES, b"\0")
                del self._queue[:CHUNK_BYTES]
                await self._session.send_audio(chunk)
            next_at += CHUNK_SECONDS
            await asyncio.sleep(max(0.0, next_at - time.perf_counter()))


def _inline(jpegs: Sequence[bytes]) -> list[dict[str, Any]]:
    return [{"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(j).decode()}}
            for j in jpegs]


async def deliver(session: Any, arm: str, result: Any, note: Any) -> None:
    """The arm. `note` is called where the response goes out, to start the clock."""
    from daemon.voice.conversation import _caption_only

    jpegs = [image.data for image in result.images]

    async def respond(content: str, **more: Any) -> None:
        await session._send({"toolResponse": {"functionResponses": [{
            "id": result.call_id, "name": result.name, "response": {"result": content},
            **more}]}})
        note("result-sent")

    async def pictures(text: str = "", *, done: bool = False) -> None:
        await session.send_images(jpegs, text, turn_complete=done)
        note("pictures-sent")

    if arm in ("A", "A0"):
        await session.send_tool_response(_caption_only([result]))
        note("result-sent")
        await pictures(OLD_NOTE if arm == "A" else NEUTRAL, done=True)
    elif arm in ("B", "Bn"):
        note_text = NEUTRAL if arm == "B" else OLD_NOTE
        await respond(f"{result.content}\n{note_text}", parts=_inline(jpegs))
    elif arm in ("C", "C2"):
        await respond(_caption_only([result])[0].content, scheduling="SILENT")
        await pictures(OLD_NOTE, done=True)
    elif arm == "D":
        await pictures()
        await respond(result.content)
    elif arm == "D2":
        await respond(result.content)
        await pictures()
    elif arm == "D3":
        await pictures()
        await respond(result.content, scheduling="INTERRUPT")
    elif arm == "E":
        for jpeg in jpegs:
            await session.send_frame(jpeg)
        note("pictures-sent")
        await respond(result.content)
    elif arm == "F":  # the pictures go later, from the receive loop
        await respond(result.content)


def _specs() -> list[Any]:
    from daemon.llm.base import ToolSpec

    return [ToolSpec(
        name="desktop",
        description=("Click one control on the owner's computer, on what the newest pictures of "
                     "the screens show. The result comes back with new pictures."),
        parameters={"type": "object", "properties": {
            "mark": {"type": "integer", "description": "The number drawn on the control."},
            "name": {"type": "string", "description": "The control's label."},
        }, "required": ["mark"]},
    )]


async def run_once(arm: str, task: str, trial: int, clips: dict[str, bytes],
                   args: argparse.Namespace) -> Row:
    from websockets.exceptions import ConnectionClosed

    from daemon.companion import DESKTOP_CONTRACT, TOOL_CONTRACT
    from daemon.llm.base import ImageBlock
    from daemon.tools.base import ToolResult
    from daemon.voice.conversation import TOOL_ANSWER_HOLD_SECONDS
    from daemon.voice.gemini_live import GeminiLiveSession

    # The same scene for every arm of one trial.
    before, after, code = scene(f"{args.seed}-{task}-{trial}", args.heavy)
    row = Row(arm=arm, task=task, trial=trial, code=code, heavy=args.heavy,
              picture_kb=sum(map(len, after.pictures)) // 1024)
    t0 = time.perf_counter()

    def note(kind: str, detail: Any = None) -> float:
        now = time.perf_counter()
        row.trace.append([round((now - t0) * 1000), kind, detail])
        if kind == "result-sent":
            nonlocal result_at
            result_at = result_at or now
        return now

    result_at: float | None = None
    session = GeminiLiveSession(
        api_key=os.environ["GEMINI_API_KEY"].strip(), model=args.model,
        system_instruction=f"{PERSONA}\n\n{TOOL_CONTRACT}\n\n{DESKTOP_CONTRACT}",
        tools=_specs(), tool_behavior="NON_BLOCKING" if arm in NON_BLOCKING else "",
        **_vad(),
    )
    mic = _Mic(session)
    current: dict[str, Any] = {"text": "", "audio_s": 0.0, "cut": False}
    into = row.utterances
    generated = False
    pictures_owed = arm == "F"
    asking_until = 0.0
    said_since = ""

    def close(cut: bool) -> None:
        nonlocal current, generated
        if result_at is not None and (current["audio_s"] or current["text"].strip()):
            current["cut"] = cut and not generated
            current["audio_s"] = round(current["audio_s"], 2)
            into.append(current)
        current, generated = {"text": "", "audio_s": 0.0, "cut": False}, False

    async def answer(call: dict[str, Any]) -> None:
        """The first call gets the arm; a later one gets words only."""
        mark = (call.get("args") or {}).get("mark")
        if row.called:
            row.extra_calls += 1
            right = mark == after.confirm
            row.next_ok = row.next_ok or right
            await session.send_tool_response([ToolResult(
                call_id=call.get("id", ""), name=call["name"],
                content=(f'Sent: click {mark} "확인". The dialog is closed.' if right else
                         "Not sent: there is no such number on the newest pictures."))])
            note("later-result")
            return
        row.called, row.call_ok = True, mark == before.save
        mic.held = True
        await asyncio.sleep(TOOL_S)
        await deliver(session, arm, ToolResult(
            call_id=call.get("id", ""), name=call["name"],
            content=f'Sent: click {mark} "저장".\n{LOOK_NOTE}',
            images=tuple(ImageBlock(p, "image/jpeg") for p in after.pictures)), note)

    tasks: list[asyncio.Task[None]] = []
    try:
        async with session:
            ws = session._ws
            await session.send_images(before.pictures, LOOK_NOTE, turn_complete=False)
            await asyncio.sleep(1.0)
            tasks.append(asyncio.create_task(mic.run()))
            asking_until = time.perf_counter() + mic.say(clips[task])
            running: asyncio.Task[None] | None = None
            last = time.perf_counter()
            while time.perf_counter() - t0 < TRIAL_BUDGET_S:
                now = time.perf_counter()
                if mic.held and result_at and now - result_at > TOOL_ANSWER_HOLD_SECONDS:
                    mic.held = False
                quiet = now - max(last, result_at or 0.0, asking_until)
                busy = running is not None and not running.done()
                if running is not None and running.done():
                    running.result()
                answered = bool(into) or bool(current["audio_s"])
                limit = NO_CALL_S if result_at is None else QUIET_S if answered else SILENT_S
                if not busy and quiet > limit:
                    close(False)
                    if result_at is None or row.asked_again:
                        break
                    seen = any(says(u["text"], code) for u in row.utterances)
                    if task == "chain" or seen or (task == "press" and arm != "F"):
                        break
                    row.asked_again, into, said_since = True, row.follow_up, ""
                    note("follow-up")
                    mic.held = False
                    asking_until = time.perf_counter() + mic.say(clips["follow-up"])
                    continue
                try:
                    raw = await asyncio.wait_for(ws.recv(), 0.25)
                except TimeoutError:
                    continue
                message = json.loads(raw)
                usage = message.get("usageMetadata") or {}
                tokens = sum(d.get("tokenCount") or 0
                             for d in usage.get("promptTokensDetails") or []
                             if d.get("modality") in ("IMAGE", "VIDEO"))
                if usage:
                    row.image_tokens.append(tokens)
                    note("usage", tokens)
                if "toolCallCancellation" in message:
                    row.cancelled += 1
                    note("cancellation")
                if "goAway" in message:
                    note("goAway")
                content = message.get("serverContent") or {}
                if content.get("interrupted"):
                    note("interrupted")
                    row.interrupts += result_at is not None
                    close(True)
                for part in (content.get("modelTurn") or {}).get("parts") or []:
                    data = (part.get("inlineData") or {}).get("data")
                    if not data:
                        continue
                    last = time.perf_counter()
                    seconds = len(data) * 3 / 4 / 2 / 24_000
                    if row.trace[-1][1] == "audio":
                        row.trace[-1][2] = round(row.trace[-1][2] + seconds, 2)
                    else:
                        note("audio", round(seconds, 2))
                    if result_at is not None:
                        current["audio_s"] += seconds
                        mic.held = False
                        if row.first_audio_ms is None and not row.asked_again:
                            row.first_audio_ms = round((last - result_at) * 1000)
                heard = (content.get("inputTranscription") or {}).get("text")
                if heard:
                    note("heard", heard)
                text = (content.get("outputTranscription") or {}).get("text")
                if text:
                    last = note("said", text)
                    if result_at is None:
                        row.before += text
                    else:
                        current["text"] += text
                        said_since += text
                        if row.code_ms is None and not row.asked_again and says(said_since, code):
                            row.code_ms = round((last - result_at) * 1000)
                if content.get("generationComplete"):
                    note("generationComplete")
                    generated = True
                if content.get("turnComplete"):
                    note("turnComplete")
                    close(False)
                    # Also when it says nothing more, having spoken before the call.
                    if pictures_owed and result_at is not None:
                        pictures_owed = False
                        await session.send_images(after.pictures, "", turn_complete=False)
                        note("pictures-sent")
                for call in (message.get("toolCall") or {}).get("functionCalls") or []:
                    last = note("call", call.get("args"))
                    if row.extra_calls < 4:
                        # Its own task: the socket is read while the tool runs.
                        running = asyncio.create_task(answer(call))
                for item in tasks:
                    if item.done():
                        item.result()
    except ConnectionClosed as exc:
        row.error = f"closed {exc.rcvd.code if exc.rcvd else 1006}: {exc.rcvd and exc.rcvd.reason}"
    except Exception as exc:  # noqa: BLE001 - a spike reports rather than raises
        row.error = f"{type(exc).__name__}: {exc}"
    finally:
        for item in tasks:
            item.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(*tasks, return_exceptions=True)
    row.error = row.error.replace(os.environ["GEMINI_API_KEY"].strip(), "<key>")[:300]
    return row


# --- counting ---------------------------------------------------------------------


def one_answer(row: dict[str, Any]) -> bool:
    return len(row["utterances"]) == 1 and not row["utterances"][0]["cut"]


def used(row: dict[str, Any]) -> bool:
    return any(says(u["text"], row["code"]) and not u["cut"] for u in row["utterances"])


def looked(row: dict[str, Any]) -> bool:
    return any(nearly(u["text"], row["code"]) and not u["cut"] for u in row["utterances"])


def report(rows: list[dict[str, Any]]) -> None:
    def spread(values: list[int]) -> str:
        return (f"{statistics.median(values):.0f} ({min(values)}-{max(values)})"
                if values else "-")

    for task, heavy in sorted({(r["task"], r["heavy"]) for r in rows}):
        cells = {arm: [r for r in rows if (r["arm"], r["task"], r["heavy"]) == (arm, task, heavy)]
                 for arm in ARMS}
        print(f"\n== {task}{' (heavy pictures)' if heavy else ''}")
        print("arm   n  no-call  one-answer  exact  near  both  flagged  cut  none  next-ok"
              "  cancelled  later-used  errors  first-audio-ms  number-ms")
        for arm, every in cells.items():
            if not every:
                continue
            cell = [r for r in every if r["called"] and not r["error"]]
            both = sum(one_answer(r) and looked(r) for r in cell)
            again = [r for r in cell if r["asked_again"]]
            later = sum(any(nearly(u["text"], r["code"]) for u in r["follow_up"]) for r in again)
            print(f"{arm:3} {len(cell):3} {sum(not r['called'] for r in every):7} "
                  f"{sum(map(one_answer, cell)):10} {sum(map(used, cell)):6} "
                  f"{sum(map(looked, cell)):5} {both:5} "
                  f"{sum(r['interrupts'] > 0 for r in cell):8} "
                  f"{sum(any(u['cut'] for u in r['utterances']) for r in cell):4} "
                  f"{sum(not r['utterances'] for r in cell):5} "
                  f"{sum(r['next_ok'] for r in cell):8} "
                  f"{sum(r['cancelled'] > 0 for r in cell):9} {later:7}/{len(again):<3} "
                  f"{sum(bool(r['error']) for r in every):6}  "
                  f"{spread([r['first_audio_ms'] for r in cell
                             if r['first_audio_ms'] and r['utterances']])}  "
                  f"{spread([r['code_ms'] for r in cell if r['code_ms']])}")
        a = [r for r in cells["A"] if r["called"] and not r["error"]]
        for arm in ARMS[1:]:
            b = [r for r in cells[arm] if r["called"] and not r["error"]]
            if a and b:
                x, y = sum(map(one_answer, a)), sum(map(one_answer, b))
                print(f"  one answer, A {x}/{len(a)} vs {arm} {y}/{len(b)}: "
                      f"p = {_fisher(x, len(a) - x, y, len(b) - y):.4f}")


async def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    clips = {name: _tts_pcm(text) for name, text in (*REQUESTS.items(), ("follow-up", FOLLOW_UP))}
    plan = [(arm, "press" if arm == "F" else task, trial)
            for trial in range(args.first, args.first + args.trials)
            for task in args.tasks.split(",") for arm in args.arms.split(",")]
    random.Random(args.seed).shuffle(plan)
    gate = asyncio.Semaphore(args.jobs)
    rows: list[dict[str, Any]] = []

    async def one(arm: str, task: str, trial: int) -> None:
        async with gate:
            row = asdict(await run_once(arm, task, trial, clips, args))
        rows.append(row)
        if args.out:
            with args.out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        said = " | ".join(("✂" if u["cut"] else "") + u["text"].strip() for u in row["utterances"])
        print(f"{arm:2} {task:5} t{trial} call={row['call_ok']} one={one_answer(row)} "
              f"used={used(row)} cancel={row['cancelled']} calls+{row['extra_calls']} "
              f"audio1={row['first_audio_ms']} [{row['code']}] {said[:160]!r} {row['error']}",
              flush=True)

    await asyncio.gather(*(one(*item) for item in plan))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-live-1")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--tasks", default="read")
    parser.add_argument("--trials", type=int, default=10, help="sessions per arm and task")
    parser.add_argument("--first", type=int, default=1, help="number of the first trial")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--heavy", action="store_true", help="noisy pictures, larger JPEGs")
    parser.add_argument("--out", type=Path, default=None, help="append each session as JSONL")
    parser.add_argument("--dry", type=Path, default=None, metavar="DIR")
    parser.add_argument("--report", type=Path, nargs="+", default=None)
    args = parser.parse_args(argv)
    if args.report:
        report([json.loads(line) for path in args.report
                for line in path.read_text(encoding="utf-8").splitlines()])
        return 0
    if args.dry:
        before, after, code = scene(f"{args.seed}-read-1", args.heavy)
        args.dry.mkdir(parents=True, exist_ok=True)
        for name, screens in (("before", before), ("after", after)):
            for i, picture in enumerate(screens.pictures, 1):
                (args.dry / f"{name}-{i}.jpg").write_bytes(picture)
        print(f"save={before.save} confirm={after.confirm} code={code} "
              f"kb={[len(p) // 1024 for p in after.pictures]}")
        return 0
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        print("GEMINI_API_KEY is not set")
        return 1
    report(asyncio.run(run(args)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

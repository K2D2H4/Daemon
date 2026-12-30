"""Three displays, one live voice model: which way of showing them is accurate and
fast, and how fast can this Mac capture them?

    python3 -m evals.voice_multi_display_spike --env ~/Daemon/.env --part a \\
        --out /tmp/multi.jsonl
    python3 -m evals.voice_multi_display_spike --env ~/Daemon/.env --part a \\
        --request label --trials 6 --out /tmp/multi.jsonl
    python3 -m evals.voice_multi_display_spike --part b
    python3 -m evals.voice_multi_display_spike --env ~/Daemon/.env --part c \\
        --request label --arms name,marks --histories fresh,answered --out /tmp/c.jsonl
    python3 -m evals.voice_multi_display_spike --env ~/Daemon/.env --part c-serial \\
        --arms aim,marks --modes plain,compress,one-turn --out /tmp/serial.jsonl
    python3 -m evals.voice_multi_display_spike --part c-local
    python3 -m evals.voice_multi_display_spike --report /tmp/multi.jsonl

**What parts A and B found (2026-12-29, `gemini-live-1`, API key, 357 sessions, 0 errors).** The
displays, the voice and the tool's answer are synthetic; the model, the socket, the
clock and all of part B are real. `hit` is a click inside the target button, `resolved`
is a hit or an exact label on the right display (what an accessibility lookup would
press), ms are medians from the last voiced sample to the `ToolCall`.

  * **Streaming three displays as video loses the aim, in every layout.** The model
    still tends to name the right button on the right display; its point is off by
    tens to hundreds of points. Colour request, 9 trials an arm, one seed:

      arm                 hit   resolved  right display   ms     hit, high res
      single (control)    9/9     9/9         9/9        1422        8/9
      mosaic              0/9     0/9         8/9        1519         -
      mosaic-hi (2048)    1/9     1/9         7/9        1671        2/9
      per-display         0/9     6/9         7/9        1781        6/9
      per-display-burst   0/9     7/9         8/9        2654         -
      focus               0/9     1/9         9/9        1870        4/9
      focus-away          0/9     0/9         4/9        1560        0/9

    Each default-resolution arm against `single`: Fisher exact p <= 0.0004. "high res" is
    `mediaResolution: high`, a later run; per-display 6/9 there against 0/9, p = 0.009.
  * **The cause is any other picture in the session, not three displays.** `tagged`
    (one display, label and `display` argument, nothing else sent) is 8/9. `moved`, one
    display whose screen changed before the request, is **1/9** - so a live share of a
    single changing display loses the aim too. The server charges about 265 image tokens
    for a frame whether it is 1024 or 2048 px, and identical frames in a row are
    charged once, which is why a still screen looked fine.
  * **Stills as `clientContent` image parts keep it.** `parts`: three labelled 1024 px
    pictures in one `turnComplete: false` turn as the owner starts to speak, no video.
    Fresh stimuli, seed 11, 18 an arm (`parts-replace`: seed 23):

      arm                 hit    resolved  L/M/R hits     ms
      single             13/18    15/18    4/6 5/6 4/6   1404
      look               13/18    16/18    3/6 4/6 6/6   3326
      parts              16/18    18/18    5/6 5/6 6/6   1783
      parts-moved        10/18    13/18    3/6 5/6 2/6   2242
      parts-replace      11/18    13/18    5/6 4/6 2/6   2051

    `parts`, `look` and `single` cannot be told apart at N=18 (p >= 0.4). `parts` costs a
    median 363 ms over `single`, paired by trial.
  * **A set of stills never leaves the history, and the model clicks on old ones.**
    `parts-moved` is 19/36 over two seeds against 16/18 (p = 0.014). Most of its clicks
    on a wrong display landed exactly on a button of the *earlier* pictures. Saying "these
    replace every earlier picture" did not help: 11/18 against 9/18, p = 0.74.
  * **Reading a label.** All buttons grey, so only the text finds it. First run, 6 an
    arm: single 5/6; mosaic, mosaic-hi, focus and focus-away 0/6; per-display and burst 1/6.
    Second, 9 an arm: single 9/9, parts 8/9, parts-moved 7/9. A 14 pt label is 5.6-7 px
    high in a 1024 px picture of one display, 2 px in the mosaic, 4 px in mosaic-hi.
  * **The burst is accepted**: three frames at once every second, no error, no close, no
    send over 5 ms. It is the slowest video arm and no more accurate.
  * With a `display` argument the model sometimes sent one step flat, without `steps`:
    11 of 249 sessions, 0 of 108 without the argument. Scored as no click.

**Part B (Apple M4 Max, macOS 27.0.1, three displays).** Median ms to 1024 px JPEGs, two
runs of 10, on a machine under heavy unrelated load (load average 30-57):

  path                                            one display   all three
  screencapture + sips, as the product does it     229 / 246     657 / 849 in turn
    ... concurrently                                             450 / 276
  CGDisplayCreateImage, thread pool                 47 - 65       92 / 90
  SCScreenshotManager, thread pool                  39 - 48      103 / 126

  * `CGDisplayCreateImage` still answers here, but the SDK header marks it deprecated in
    14.4 and obsoleted in 15.0. ScreenCaptureKit needs no extra package: see `_Kit`.
  * A 64x36 grey thumbnail off the captured frame costs under 0.1 ms, a difference 0.1 ms.
    Left alone a display read 0.000-0.003. A recoloured button reads 0.125, **a changed
    button label 0.0**: it cannot be the only thing deciding that a screen is unchanged.

**Part C (same day, 972 single-request and 108 three-request sessions, 0 errors): what
the model should say instead of a point, with old pictures in the history.** `marks` is a
number drawn on each control and never reused in a session, `name` a display and a label,
`aim` part A's display and point on the same scenes.

  * **Three requests in one session, new stills before each: marks 53/54, aim 41/54**
    (p = 0.0009; all three right 17/18 sessions against 6/18, p = 0.0003). No steady
    decay: aim is 14, 10, 17 of 18. `name` was not run here.
  * Colour request, two seeds, hits and median ms:

      arm     fresh         open          answered      + compression   spare (seed 31)
      marks   35/36  1380   30/36  1614   32/36  1513   35/36  1438     18/18  1354
      name    34/36  1354   28/36  1676   29/36  1780   32/36  1566     15/18  1422
      aim     28/36  1548   23/36  1727   24/36  1683   34/36  1600     16/18  1453

    `open` (`stale` in the code) leaves the earlier set in a turn nobody answered, which is
    also what `parts-moved` did; `answered` closes it. They score the same, but only a closed
    turn can be compressed away. Marks and names cannot be told apart (p >= 0.2).
  * **Compression**, pooled, 101/108 against 85/108 (p = 0.003), but nothing in the serial
    test (94/108 both ways). It drops the conversation with the pictures. A trigger of 1 is
    accepted, 0 closes with 1007. `spare` is a session that never held a picture: 49/54
    against 34/54 (p = 0.001); connecting costs 727 ms unless done ahead. `one-turn`, the
    request as text beside the stills, is no better: 37/54.
  * **Duplicated labels on different displays**: name 36/36, marks 36/36, both 33/36. Asking
    for both adds nothing: they tend to be wrong together.
  * **One still is not enough.** Sending only the display that changed: 27/27 when the target
    is on it, 12/27 when it is not (p = 4e-6).
  * A wrong mark is a live control 18/144, a wrong name 8/144 (p = 0.06). Leaving the live
    numbers out of the note turned wrong marks into old ones the engine can refuse: 1 wrong
    and 7 stale of 36, against 5 and 1. New stills after a refusal recover about a third.
  * Density: at 40 controls a display name 31/36, marks 28/36; at 80, 24/36 and 21/36.
  * `mediaResolution: high` does not rescue the video of a changing display: 2/9 against 9/9.
    `gemini-4-live` refused all 15 sessions with 1008, so nothing is known about it.
  * Local: three real 1024 px stills are 301 kB; 40 tags and a re-encode 4.4 ms, 200 27.6 ms.

Not measured: real screens (their JPEGs are about five times these in bytes), names over
several requests in one session, two equal labels on one display, requests shorter than 2.3 s, or
any of it through `VoiceConversation`. The arms outside the brief (`tagged` onwards) were
added after seeing the first results; `parts` was then re-run on fresh stimuli. Some runs
overlapped, so compare ms within a table rather than across.

**Part A, how it asks.** Three synthetic displays in this Mac's geometry (points):
LEFT 2056x1329, MAIN 2560x1440, RIGHT 2560x1440, side by side. Each shows a different
fake window with four labelled buttons; labels are 14 pt, buttons 92x32 pt, drawn at 2x
and downscaled the way a Retina capture is. One stimulus per trial is shared by every
arm (paired), the arm order is shuffled inside the trial, and the target's display
rotates, so trials should be a multiple of three.

  * `--request colour`: "화면에 있는 파란색 버튼 눌러 줘." One of the twelve buttons is
    blue. Its label is drawn from a pool, so naming it is evidence of having read it.
  * `--request label`: "화면에서 '내보내기'라고 써 있는 버튼 눌러 줘." All twelve buttons are
    the same grey, so only reading finds it - and the *name* proves nothing here, because
    the request says it. Only the point counts.

**The primary outcome is the point**, mapped back to display points and tested against
the target button's rectangle. A call with a name and no point is counted apart
(`name-only`), never as a hit. The clock is `voice_desktop_control_spike`'s: last voiced
sample sent -> `ToolCall` yielded, frames streaming throughout as they would be live.

**What it sends.** Synthetic images, a synthetic voice (`say`) and a neutral persona -
not the owner's seed, which `voice_desktop_control_spike` uses. Part B reads the real
screen for timing, keeps the pixels in memory, writes and sends none of them; only the
product's own path touches disk, in its private temporary directory.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import random
import statistics
import sys
import time
import unicodedata
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from evals.voice_desktop_control_spike import (
    CHUNK_BYTES,
    CHUNK_SECONDS,
    FONT_PATH,
    INPUT_RATE,
    LEAD_SILENCE_S,
    NESTED,
    _fisher,
    _load_env,
    _med,
    _tool_specs,
    _tts_pcm,
)

MODEL = "gemini-live-1"
FRAME_PX = 1024
"""`DAEMON_SCREEN_FRAME_PX`'s default."""
JPEG_QUALITY = 85
RETINA = 2
STILL_PX = 1536
"""`DAEMON_SCREEN_MAX_PX`'s default: a still the model asked for, not a live frame."""
STILL_NOTE = (
    "This is DISPLAY {number} as it is now. Nothing has been clicked yet. Send the same "
    "click again with display {number}, and x and y 0-1000 across this picture."
)
FRAME_INTERVAL_S = 1.0
WARMUP_S = 4.2
"""Frames flow this long before the first audio, in every arm: long enough for a
three-display round robin to finish and for the ~1 s ingest `send_frame` measured."""
CALL_BUDGET_S = 15.0
AFTER_CALL_S = 5.0
LATE_CALL_S = 4.0
USAGE_WAIT_S = 1.5

REQUESTS = {
    "colour": "화면에 있는 파란색 버튼 눌러 줘.",
    "label": "화면에서 '내보내기'라고 써 있는 버튼 눌러 줘.",
}
LABEL_TARGET = "내보내기"
LABELS = (LABEL_TARGET, "저장", "취소", "공유", "인쇄", "복사", "닫기", "편집", "보내기",
          "새로 고침", "미리보기", "다음")
BLUE = (37, 99, 235)
OTHERS = ((120, 124, 134), (46, 160, 67), (234, 120, 20), (200, 50, 60))
GREY = (88, 92, 102)
LABEL_PT, BUTTON_W, BUTTON_H, BUTTON_PITCH = 14, 92, 32, 116


@dataclass(frozen=True)
class Display:
    number: int
    side: str
    x: int
    width: int
    height: int

    @property
    def tag(self) -> str:
        return f"DISPLAY {self.number} · {self.side}"


DISPLAYS = (
    Display(1, "LEFT", 0, 2056, 1329),
    Display(2, "MAIN", 2056, 2560, 1440),
    Display(3, "RIGHT", 4616, 2560, 1440),
)
"""x is from the left edge of the desktop, so the mosaic starts at 0."""
DESK_W, DESK_H = 7176, 1440

APPS = (
    ("분기 보고서 - 문서 편집기", (255, 255, 255), (214, 220, 214),
     ("3분기 매출 요약과 다음 분기 계획을 정리한 문서입니다.",
      "변경 사항을 확인한 뒤 아래에서 동작을 고르세요.")),
    ("사진 보관함", (38, 40, 44), (92, 74, 60),
     ("선택한 항목 12개", "앨범: 여름 여행")),
    ("일정 관리", (250, 246, 236), (170, 150, 160),
     ("오늘 일정 3건", "오후 2시 회의, 오후 4시 검토, 오후 6시 운동")),
)

PERSONA = "너는 사용자의 개인 비서야. 한국어로, 친근하고 간결하게 말해."
NOTE = (
    "\n\nYou can see the owner's computer: pictures of it arrive continuously. {layout} "
    "When the owner asks you to press, click or choose something on the screen, do it "
    "with the desktop tool in one call, without asking them to do it. In a click always "
    "give x and y, and also name when you can read the control's label."
)
WITHIN = (
    "The owner has three displays, side by side: DISPLAY 1 is on the left, DISPLAY 2 is "
    "the main one in the middle, DISPLAY 3 is on the right. {pictures} In a click or "
    "move, `display` is the number on the label, and x and y are 0-1000 across that "
    "display alone, not across the picture."
)
LAYOUTS = {
    "one": "Each picture is the whole display.",
    "mosaic": (
        "The owner has three displays, side by side. Each picture is all three of them "
        "in one image, in their real arrangement; x and y are 0-1000 across that whole "
        "image."
    ),
    "each": WITHIN.format(
        pictures="Each picture is one whole display, with its label in the top left corner."
    ),
    "focus": WITHIN.format(
        pictures=(
            "The display in use comes as a full picture with its label in the top left "
            "corner. The other two come less often, together in one smaller picture, "
            "each with its own label in its top left corner."
        )
    ),
}


@dataclass(frozen=True)
class Arm:
    key: str
    layout: str


ARMS = (
    Arm("single", "one"),
    Arm("mosaic", "mosaic"),
    Arm("mosaic-hi", "mosaic"),
    Arm("per-display", "each"),
    Arm("per-display-burst", "each"),
    Arm("focus", "focus"),
    # Not in the brief: `focus` always has the target on the big picture, which says
    # nothing about a request for one of the other two. Here it is in the thumbnail.
    Arm("focus-away", "focus"),
    # Diagnostics, only when named in `--arms`. `tagged`: the target's display alone, but
    # labelled and with the `display` argument - is it the label or the other pictures?
    # `once`: each display sent once and never repeated, the target's not favoured.
    # `once-last`: the same, with the target's display sent last.
    Arm("tagged", "each"),
    Arm("once", "each"),
    Arm("once-last", "each"),
    # `moved`: `single`, but the display showed two other windows before this one - is a
    # screen that changes enough to lose the aim, with no second display involved?
    # `look`: the `per-display` feed, but the first click is not sent; it is answered
    # with a still of the display it named (`send_images`, the path `see_screen` uses)
    # and the click that follows is the one judged. `call ms` then holds both calls.
    Arm("moved", "one"),
    Arm("look", "each"),
    # No video at all: the three labelled displays go into the history once, as image
    # parts of a `clientContent` turn that asks for no answer (`turnComplete: false`, how
    # recall is seeded), at the moment the owner starts talking. `parts-moved`: the same,
    # after an earlier set of three different screens.
    Arm("parts", "each"),
    Arm("parts-moved", "each"),
    # `parts-moved`, with the later set saying that it replaces the earlier one.
    Arm("parts-replace", "each"),
)
DEFAULT_ARMS = ("single", "mosaic", "mosaic-hi", "per-display", "per-display-burst", "focus",
                "focus-away")


@dataclass(frozen=True)
class Button:
    display: int
    label: str
    colour: tuple[int, int, int]
    box: tuple[int, int, int, int]
    """In points of its own display."""


@dataclass(frozen=True)
class Stimulus:
    target: Button
    buttons: tuple[Button, ...]
    windows: tuple[tuple[int, int, int, int], ...]
    apps: tuple[int, ...]


def make_stimulus(seed: int, request: str, trial: int) -> Stimulus:
    """Deterministic, so a JSONL row is enough to redraw what the model saw."""
    rng = random.Random(f"{seed}/{request}/{trial}")
    target_display = (trial - 1) % 3 + 1
    if request == "label":
        rest = [label for label in LABELS if label not in (LABEL_TARGET, "보내기")]
        labels = [LABEL_TARGET, *rng.sample(rest, 10), "완료"]
    else:
        labels = rng.sample(LABELS, 12)
    target_label = labels[0]
    others = labels[1:]
    rng.shuffle(others)
    apps = tuple(rng.sample(range(3), 3))
    windows, buttons, target = [], [], None
    for display in DISPLAYS:
        width, height = rng.randint(1000, 1300), rng.randint(640, 820)
        left = rng.randint(60, display.width - width - 60)
        top = rng.randint(80, display.height - height - 80)
        windows.append((left, top, left + width, top + height))
        colours = list(OTHERS)
        rng.shuffle(colours)
        slot_of_target = rng.randrange(4) if display.number == target_display else -1
        row_x = left + rng.randint(40, width - 4 * BUTTON_PITCH - 20)
        row_y = top + rng.randint(260, height - 80)
        for slot in range(4):
            is_target = slot == slot_of_target
            x = row_x + slot * BUTTON_PITCH
            button = Button(
                display.number,
                target_label if is_target else others.pop(),
                GREY if request == "label" else BLUE if is_target else colours[slot],
                (x, row_y, x + BUTTON_W, row_y + BUTTON_H),
            )
            buttons.append(button)
            if is_target:
                target = button
    assert target is not None
    return Stimulus(target, tuple(buttons), tuple(windows), apps)


def _font(size: float) -> Any:
    from PIL import ImageFont

    return ImageFont.truetype(FONT_PATH, max(1, round(size)))


def draw_display(stimulus: Stimulus, display: Display) -> Any:
    """One display at Retina resolution."""
    from PIL import Image, ImageDraw

    s = RETINA
    title, paper, wallpaper, lines = APPS[stimulus.apps[display.number - 1]]
    ink = (235, 235, 238) if sum(paper) < 300 else (40, 44, 52)
    image = Image.new("RGB", (display.width * s, display.height * s), wallpaper)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, display.width * s, 24 * s), fill=(240, 240, 242))
    draw.text((16 * s, 4 * s), title.split(" - ")[-1], font=_font(13 * s), fill=(20, 20, 24))
    left, top, right, bottom = (v * s for v in stimulus.windows[display.number - 1])
    draw.rounded_rectangle((left, top, right, bottom), radius=10 * s, fill=paper,
                           outline=(130, 130, 136), width=s)
    draw.text((left + 90 * s, top + 12 * s), title, font=_font(15 * s), fill=ink)
    for i, colour in enumerate(((236, 106, 94), (244, 190, 79), (98, 197, 84))):
        x = left + (18 + i * 20) * s
        draw.ellipse((x, top + 14 * s, x + 12 * s, top + 26 * s), fill=colour)
    for row in range(6):
        draw.text((left + 40 * s, top + (70 + row * 28) * s), lines[row % len(lines)],
                  font=_font(14 * s), fill=ink)
    font = _font(LABEL_PT * s)
    for button in stimulus.buttons:
        if button.display != display.number:
            continue
        box = tuple(v * s for v in button.box)
        draw.rounded_rectangle(box, radius=7 * s, fill=button.colour)
        draw.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), button.label,
                  font=font, fill=(255, 255, 255), anchor="mm")
    return image


def _tag(image: Any, at: tuple[int, int], text: str, size: int) -> None:
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    font = _font(size)
    width = draw.textlength(text, font=font)
    draw.rectangle((at[0], at[1], at[0] + width + 16, at[1] + size + 10), fill=(0, 0, 0))
    draw.text((at[0] + 8, at[1] + 4), text, font=font, fill=(255, 255, 0))


def _side_by_side(images: list[Any], displays: list[Display], long_edge: int,
                  tags: bool) -> Any:
    from PIL import Image

    scale = long_edge / sum(d.width for d in displays)
    canvas = Image.new("RGB", (long_edge, round(max(d.height for d in displays) * scale)))
    x = 0.0
    for image, display in zip(images, displays, strict=True):
        size = (round(display.width * scale), round(display.height * scale))
        canvas.paste(image.resize(size, Image.Resampling.LANCZOS), (round(x), 0))
        if tags:
            _tag(canvas, (round(x), 0), display.tag, 18)
        x += display.width * scale
    return canvas


def _jpeg(image: Any) -> bytes:
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


@dataclass(frozen=True)
class Frame:
    what: str
    shows: tuple[int, ...]
    jpeg: bytes


def make_frames(arm: Arm, stimulus: Stimulus, active: int) -> dict[str, Frame]:
    from PIL import Image

    drawn = {d.number: draw_display(stimulus, d) for d in DISPLAYS}

    def full(display: Display, tag: bool) -> Frame:
        scale = FRAME_PX / display.width
        image = drawn[display.number].resize(
            (FRAME_PX, round(display.height * scale)), Image.Resampling.LANCZOS)
        if tag:
            _tag(image, (0, 0), display.tag, 26)
        return Frame(f"d{display.number}", (display.number,), _jpeg(image))

    by_number = {d.number: d for d in DISPLAYS}
    if arm.key == "moved":
        frames = {"main": full(by_number[active], False)}
        for old in (1, 2):
            other = make_stimulus(1000 + old, "colour", active)
            image = draw_display(other, by_number[active]).resize(
                (FRAME_PX, round(by_number[active].height * FRAME_PX / by_number[active].width)),
                Image.Resampling.LANCZOS)
            frames[f"old{old}"] = Frame(f"old{old}", (), _jpeg(image))
        return frames
    if arm.layout == "one":
        return {"main": full(by_number[active], False)}
    if arm.layout == "mosaic":
        edge = FRAME_PX * (2 if arm.key == "mosaic-hi" else 1)
        image = _side_by_side([drawn[d.number] for d in DISPLAYS], list(DISPLAYS), edge, False)
        return {"main": Frame("mosaic", (1, 2, 3), _jpeg(image))}
    if arm.layout == "each":
        return {str(d.number): full(d, True) for d in DISPLAYS}
    rest = [d for d in DISPLAYS if d.number != active]
    thumb = _side_by_side([drawn[d.number] for d in rest], rest, FRAME_PX, True)
    return {
        "main": full(by_number[active], True),
        "thumb": Frame("thumb", tuple(d.number for d in rest), _jpeg(thumb)),
    }


def make_still(stimulus: Stimulus, number: int) -> bytes:
    from PIL import Image

    display = DISPLAYS[number - 1]
    size = (STILL_PX, round(display.height * STILL_PX / display.width))
    image = draw_display(stimulus, display).resize(size, Image.Resampling.LANCZOS)
    _tag(image, (0, 0), display.tag, 39)
    return _jpeg(image)


def frames_for_tick(arm: Arm, frames: dict[str, Frame], tick: int, phase: int,
                    active: int) -> list[Frame]:
    """What goes out on second `tick`."""
    if arm.key == "tagged":
        return [frames[str(active)]]
    if arm.key == "moved":
        return [frames[("old1", "old2")[tick] if tick < 2 else "main"]]
    if arm.key == "once":
        return [frames[str((tick + phase) % 3 + 1)]] if tick < 3 else []
    if arm.key == "once-last":
        return [frames[str((tick + active) % 3 + 1)]] if tick < 3 else []
    if arm.key in ("per-display", "look"):
        return [frames[str((tick + phase) % 3 + 1)]]
    if arm.key == "per-display-burst":
        return [frames[str((i + phase) % 3 + 1)] for i in range(3)]
    if arm.layout == "focus":
        return [frames["thumb"], frames["main"]] if tick % 3 == 0 else [frames["main"]]
    return [frames["main"]]


def label_px(arm: Arm, display: Display, active: int) -> float:
    """Height in pixels of a 14 pt label in the picture that shows `display`."""
    if arm.layout == "mosaic":
        return LABEL_PT * FRAME_PX * (2 if arm.key == "mosaic-hi" else 1) / DESK_W
    if arm.layout == "focus" and display.number != active:
        return LABEL_PT * FRAME_PX / sum(d.width for d in DISPLAYS if d.number != active)
    return LABEL_PT * FRAME_PX / display.width


def tool_specs(arm: Arm, crowd: int) -> list[Any]:
    from daemon.desktop.plan import desktop_parameters
    from daemon.llm.base import ToolSpec

    parameters = desktop_parameters()
    step = parameters["properties"]["steps"]["items"]["properties"]
    # The product took these up after this was measured; each arm adds its own.
    del step["mark"], step["display"]
    if arm.layout in ("each", "focus"):
        step["display"] = {
            "type": "integer",
            "description": "Clicks and move only: which display, 1, 2 or 3, as labelled in "
            "the pictures. Always with x and y.",
        }
        step["x"]["description"] = "0-1000 across that display, from the left. Always with y."
        step["y"]["description"] = "0-1000 down that display, from the top. Always with x."
    desktop = ToolSpec(
        name="desktop",
        description="Act on the owner's computer: click, type, press keys, scroll or open "
        "something, as a short list of steps run in order.",
        parameters=parameters,
    )
    return [desktop, *_tool_specs(NESTED, crowd)[1:]]


@dataclass
class Run:
    arm: str
    request: str
    trial: int
    seed: int
    model: str
    media_resolution: str
    target_display: int
    target_label: str
    active: int
    called: bool = False
    hit: bool = False
    """The point is inside the target button's rectangle. The primary outcome."""
    name_only: bool = False
    display_arg: Any = None
    display_ok: bool = False
    point: tuple[float, float] | None = None
    """The click in points of the display it landed on."""
    point_display: int | None = None
    off_by: tuple[float, float] | None = None
    """Click minus target centre, in points - only when the display is right."""
    pressed: str = ""
    """The button the point landed in, `display:label`, if any."""
    name: str | None = None
    name_ok: bool = False
    resolved: bool = False
    """Would the product press the target? Its runner looks an exact name up among the
    real controls first and falls back to the point only when nothing is called that."""
    call_ms: float | None = None
    first_call_ms: float | None = None
    """`look` only: the click that was answered with a still instead of being sent."""
    first_audio_ms: float | None = None
    target_age_ms: float | None = None
    """How old the newest frame showing the target was when speech ended."""
    frames_sent: int = 0
    bytes_per_s: float = 0.0
    frame_bytes: dict[str, int] = field(default_factory=dict)
    image_tokens: int | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    heard: str = ""
    said: str = ""
    trace: list[Any] = field(default_factory=list)
    """[ms after the last voiced sample, event, detail]."""
    error: str = ""


def judge(run: Run, arm: Arm, stimulus: Stimulus, step: dict[str, Any]) -> None:
    run.name = step.get("name")
    run.name_ok = isinstance(run.name, str) and run.name.strip() == stimulus.target.label
    run.display_arg = step.get("display")
    _point(run, arm, stimulus, step)
    here = run.point_display or run.display_arg or stimulus.target.display
    named = [b for b in stimulus.buttons
             if b.display == here and b.label == str(run.name or "").strip()]
    run.resolved = stimulus.target in named if named else run.hit


def _point(run: Run, arm: Arm, stimulus: Stimulus, step: dict[str, Any]) -> None:
    x, y = step.get("x"), step.get("y")
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        run.name_only = run.name is not None
        run.display_ok = run.display_arg == stimulus.target.display
        return
    if arm.layout == "mosaic":
        px, py = x / 1000 * DESK_W, y / 1000 * DESK_H
        display = next((d for d in reversed(DISPLAYS) if px >= d.x), DISPLAYS[0])
        px -= display.x
    else:
        number = stimulus.target.display if arm.layout == "one" else run.display_arg
        found = [d for d in DISPLAYS if d.number == number]
        if not found:
            return
        display = found[0]
        px, py = x / 1000 * display.width, y / 1000 * display.height
    run.point, run.point_display = (round(px, 1), round(py, 1)), display.number
    run.display_ok = display.number == stimulus.target.display
    for button in stimulus.buttons:
        left, top, right, bottom = button.box
        if button.display == display.number and left <= px <= right and top <= py <= bottom:
            run.pressed = f"{button.display}:{button.label}"
            run.hit = button is stimulus.target
    if run.display_ok:
        left, top, right, bottom = stimulus.target.box
        run.off_by = (round(px - (left + right) / 2, 1), round(py - (top + bottom) / 2, 1))


def first_click(arguments: dict[str, Any]) -> dict[str, Any] | None:
    steps = arguments.get("steps")
    if not isinstance(steps, list):
        return None
    clicks = ("click", "double_click", "right_click")
    return next((s for s in steps if isinstance(s, dict) and s.get("action") in clicks), None)


def _vad() -> dict[str, Any]:
    """The owner's end-of-speech settings, minus any trailing `# comment`."""

    def setting(name: str) -> str:
        return os.environ.get(name, "").split("#")[0].strip()

    silence = setting("DAEMON_VOICE_SILENCE_DURATION_MS")
    return {
        "start_sensitivity": setting("DAEMON_VOICE_START_SENSITIVITY"),
        "end_sensitivity": setting("DAEMON_VOICE_END_SENSITIVITY"),
        "silence_duration_ms": int(silence) if silence else None,
        "voice_name": setting("DAEMON_GEMINI_LIVE_VOICE") or None,
    }


def _session(arm: Arm, args: argparse.Namespace, usage: list[dict[str, Any]]) -> Any:
    return _open_session(NOTE.format(layout=LAYOUTS[arm.layout]), tool_specs(arm, args.crowd),
                         args, usage)


def _open_session(note: str, specs: list[Any], args: argparse.Namespace,
                  usage: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> Any:
    from daemon.companion import TOOL_CONTRACT
    from daemon.voice.gemini_live import GeminiLiveSession

    class Watched(GeminiLiveSession):
        """The product's session, plus what the server says the prompt weighed."""

        def _parse(self, raw: str | bytes) -> dict[str, Any] | None:
            message = super()._parse(raw)
            if message and isinstance(message.get("usageMetadata"), dict):
                usage.append(message["usageMetadata"])
            return message

        def _setup_message(self) -> dict[str, Any]:
            message = super()._setup_message()
            if args.media_resolution:
                message["setup"]["generationConfig"]["mediaResolution"] = (
                    f"MEDIA_RESOLUTION_{args.media_resolution.upper()}")
            message["setup"].update(extra or {})
            return message

    return Watched(
        api_key=os.environ["GEMINI_API_KEY"].strip(),
        model=args.model,
        system_instruction=f"{PERSONA}\n\n{TOOL_CONTRACT}{note}",
        tools=specs,
        **_vad(),
    )


async def _speak(session: Any, pcm: bytes, speech_end: list[float],
                 log: Callable[[str], None]) -> None:
    """Lead silence, the request, then an open microphone hearing nothing, at 1x."""
    stream = b"\x00" * (int(INPUT_RATE * LEAD_SILENCE_S) * 2) + pcm
    next_at = time.perf_counter()
    for start in range(0, len(stream), CHUNK_BYTES):
        await session.send_audio(stream[start : start + CHUNK_BYTES].ljust(CHUNK_BYTES, b"\0"))
        next_at += CHUNK_SECONDS
        await asyncio.sleep(max(0.0, next_at - time.perf_counter()))
    speech_end.append(time.perf_counter())
    log("speech-end")
    while True:
        await session.send_audio(b"\x00" * CHUNK_BYTES)
        next_at += CHUNK_SECONDS
        await asyncio.sleep(max(0.0, next_at - time.perf_counter()))


async def _wait_for_usage(session: Any, usage: list[dict[str, Any]]) -> None:
    """The token count follows `turnComplete` in a message of its own."""
    if usage or session.ended:
        return
    try:
        async with asyncio.timeout(USAGE_WAIT_S):
            while not usage and not session.ended:
                async for _event in session.receive():
                    pass
    except TimeoutError:
        pass


def _image_tokens(usage: list[dict[str, Any]]) -> int | None:
    counts = [detail.get("tokenCount") or 0 for entry in usage
              for detail in entry.get("promptTokensDetails") or []
              if detail.get("modality") in ("IMAGE", "VIDEO")]
    return max(counts, default=0) or None


async def run_once(arm: Arm, trial: int, pcm: bytes, args: argparse.Namespace) -> Run:
    from daemon.llm.base import ToolCall
    from daemon.tools.base import ToolResult
    from daemon.voice.base import Interrupted, Transcript

    stimulus = make_stimulus(args.seed, args.request, trial)
    target = stimulus.target.display
    active = target
    if arm.key == "focus-away":
        active = (target % 3 + 1) if trial % 2 else ((target + 1) % 3 + 1)
    phase = random.Random(f"{args.seed}/{trial}/phase").randrange(3)
    run = Run(arm=arm.key, request=args.request, trial=trial, seed=args.seed,
              model=args.model, media_resolution=args.media_resolution or "default",
              target_display=target, target_label=stimulus.target.label, active=active)
    frames = await asyncio.to_thread(make_frames, arm, stimulus, active)
    run.frame_bytes = {f.what: len(f.jpeg) for f in frames.values()}
    stills = ({d.number: await asyncio.to_thread(make_still, stimulus, d.number)
               for d in DISPLAYS} if arm.key == "look" else {})
    looked_at: float | None = None
    stale: list[bytes] = []
    if arm.key in ("parts-moved", "parts-replace"):
        before = await asyncio.to_thread(
            make_frames, arm, make_stimulus(1001, "colour", trial + 1), active)
        stale = [before[str(d.number)].jpeg for d in DISPLAYS]

    usage: list[dict[str, Any]] = []
    events: list[tuple[float, str, Any]] = []
    speech_end: list[float] = []
    answered: list[float] = []
    sent: list[tuple[float, Frame]] = []

    def log(kind: str, detail: Any = None) -> None:
        events.append((time.perf_counter(), kind, detail))

    session = _session(arm, args, usage)

    async def seed(jpegs: list[bytes], what: str) -> None:
        parts: list[dict[str, Any]] = [
            {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(j).decode()}}
            for j in jpegs]
        note = "The owner's three displays as they are now. Not a request."
        if arm.key == "parts-replace" and what == "current":
            note += (" These replace every earlier picture: whatever is only in an older "
                     "picture is no longer on the screen and cannot be clicked.")
        parts.append({"text": note})
        await session._send({"clientContent": {
            "turns": [{"role": "user", "parts": parts}], "turnComplete": False}})
        log("seed", [what, sum(len(j) for j in jpegs)])

    async def camera() -> None:
        """Frames at the arm's schedule until the call is answered."""
        began = time.perf_counter()
        if arm.key.startswith("parts"):
            if stale:
                await seed(stale, "old")
            await asyncio.sleep(WARMUP_S)
            await seed([frames[str(d.number)].jpeg for d in DISPLAYS], "current")
            return
        tick = 0
        while not answered:
            for frame in frames_for_tick(arm, frames, tick, phase, active):
                started = time.perf_counter()
                await session.send_frame(frame.jpeg)
                sent.append((time.perf_counter(), frame))
                log("frame", [frame.what, len(frame.jpeg),
                              round((time.perf_counter() - started) * 1000, 1)])
            tick += 1
            await asyncio.sleep(max(0.0, began + tick * FRAME_INTERVAL_S - time.perf_counter()))

    first_audio: float | None = None
    call_at: float | None = None
    said: list[str] = []
    heard: list[str] = []
    tasks: list[asyncio.Task[None]] = []
    try:
        async with session:
            tasks.append(asyncio.create_task(camera()))
            await asyncio.sleep(WARMUP_S)
            tasks.append(asyncio.create_task(_speak(session, pcm, speech_end, log)))
            loop = asyncio.get_running_loop()
            budget_s = LEAD_SILENCE_S + len(pcm) / 2 / INPUT_RATE + CALL_BUDGET_S
            try:
                async with asyncio.timeout(budget_s) as budget:
                    while True:
                        async for event in session.receive():
                            now = time.perf_counter()
                            kind = "audio" if isinstance(event, bytes) else type(event).__name__
                            if isinstance(event, ToolCall):
                                log("call", {"name": event.name, "args": dict(event.arguments)})
                                run.calls.append(
                                    {"name": event.name, "arguments": dict(event.arguments)})
                                click = (first_click(dict(event.arguments))
                                         if event.name == "desktop" else None)
                                if event.name == "desktop" and call_at is None:
                                    call_at = now
                                still = stills.get((click or {}).get("display"))
                                if still is not None and looked_at is None:
                                    looked_at, call_at = now, None
                                    answered.append(now)
                                    await session.send_tool_response([ToolResult(
                                        call_id=event.id, name=event.name,
                                        content='{"ok": false, "clicked": false, "why": "a '
                                        'full picture of that display follows; aim again"}')])
                                    await session.send_images([still], STILL_NOTE.format(
                                        number=click["display"]))
                                    log("still", [click["display"], len(still)])
                                    continue
                                if click is not None and not run.called:
                                    run.called = True
                                    call_at = now
                                    judge(run, arm, stimulus, click)
                                    answered.append(now)
                                    budget.reschedule(loop.time() + AFTER_CALL_S)
                                await session.send_tool_response([ToolResult(
                                    call_id=event.id, name=event.name, content='{"ok": true}')])
                                continue
                            if isinstance(event, bytes):
                                first_audio = first_audio or now
                            elif isinstance(event, Transcript):
                                (said if event.role == "assistant" else heard).append(event.text)
                            elif isinstance(event, Interrupted):
                                pass
                            if not events or events[-1][1] != kind:
                                log(kind)
                        log("turn-end")
                        if session.ended:
                            run.error = f"closed: {session.ended}"[:300]
                            break
                        if run.called and first_audio:
                            break
                        if first_audio and not run.called and looked_at is None:
                            # It spoke a turn and pressed nothing; leave room for a late call.
                            budget.reschedule(min(budget.when() or 0, loop.time() + LATE_CALL_S))
                        await asyncio.sleep(0.05)
            except TimeoutError:
                log("budget-over")
            await _wait_for_usage(session, usage)
            for task in tasks:
                if task.done() and not task.cancelled() and task.exception():
                    run.error = run.error or f"sender: {task.exception()}"[:300]
    except Exception as exc:  # noqa: BLE001 - a spike reports rather than raises
        run.error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    key = os.environ["GEMINI_API_KEY"].strip()
    run.error = run.error.replace(key, "<key>")
    zero = speech_end[0] if speech_end else None
    if zero is not None:
        run.call_ms = round((call_at - zero) * 1000) if call_at else None
        run.first_call_ms = round((looked_at - zero) * 1000) if looked_at else None
        run.first_audio_ms = round((first_audio - zero) * 1000) if first_audio else None
        ages = [zero - at for at, frame in sent if at <= zero and target in frame.shows]
        run.target_age_ms = round(min(ages) * 1000) if ages else None
        run.trace = [[round((at - zero) * 1000), kind, detail] for at, kind, detail in events]
    if len(sent) > 1:
        span = sent[-1][0] - sent[0][0] + FRAME_INTERVAL_S
        run.bytes_per_s = round(sum(len(f.jpeg) for _, f in sent) / span)
    run.frames_sent = len(sent)
    run.image_tokens = _image_tokens(usage)
    run.said, run.heard = " ".join(said)[:200], " ".join(heard)[:120]
    return run


def _by_display(rows: list[dict[str, Any]], key: str) -> str:
    cells = []
    for display in DISPLAYS:
        cell = [r for r in rows if r["target_display"] == display.number]
        cells.append(f"{sum(bool(r[key]) for r in cell)}/{len(cell)}")
    return " ".join(cells)


def report(rows: list[dict[str, Any]]) -> None:
    print("\nhit = click point inside the target button; L/M/R = by the target's display")
    groups = sorted({(r["request"], r["media_resolution"], r["model"]) for r in rows})
    for request, resolution, model in groups:
        print(f"\n[{request}]  {model}  media resolution: {resolution}")
        print(f"  {'arm':18} {'called':>7} {'hit':>6} {'hit L/M/R':>13} {'display':>8} "
              f"{'disp L/M/R':>13} {'name ok':>8} {'resolved':>8} {'nm-only':>7} {'call ms':>17} "
              f"{'1st audio ms':>17} {'kB/s':>5} {'img tok':>8} {'err':>4}")
        cells: dict[str, list[dict[str, Any]]] = {}
        for arm in ARMS:
            every = [r for r in rows if (r["request"], r["media_resolution"], r["model"])
                     == (request, resolution, model) and r["arm"] == arm.key]
            if not every:
                continue
            cell = cells[arm.key] = [r for r in every if not r["error"]]
            n = len(cell)

            def count(key: str, cell: list[dict[str, Any]] = cell) -> str:
                return f"{sum(bool(r[key]) for r in cell)}/{len(cell)}"

            calls = [r["call_ms"] for r in cell if r["call_ms"] is not None]
            audio = [r["first_audio_ms"] for r in cell if r["first_audio_ms"] is not None]
            tokens = [r["image_tokens"] for r in cell if r["image_tokens"]]
            rate = statistics.median([r["bytes_per_s"] for r in cell]) / 1000 if n else 0
            print(f"  {arm.key:18} {count('called'):>7} {count('hit'):>6} "
                  f"{_by_display(cell, 'hit'):>13} {count('display_ok'):>8} "
                  f"{_by_display(cell, 'display_ok'):>13} {count('name_ok'):>8} "
                  f"{count('resolved'):>8} {count('name_only'):>7} {_med(calls):>17} "
                  f"{_med(audio):>17} {rate:>5.0f} "
                  f"{(f'{statistics.median(tokens):.0f}' if tokens else '-'):>8} "
                  f"{len(every) - n:>4}")

        def versus(a: str, b: str, cells: dict[str, list[dict[str, Any]]] = cells) -> None:
            x, y = (sum(r["hit"] for r in cells[k]) for k in (a, b))
            p = _fisher(x, len(cells[a]) - x, y, len(cells[b]) - y)
            print(f"  hit, {a} {x}/{len(cells[a])} vs {b} {y}/{len(cells[b])}: "
                  f"Fisher exact p = {p:.2g}")

        multi = [k for k in cells if k != "single" and cells[k]]
        if cells.get("single"):
            for key in multi:
                versus(key, "single")
        # `focus` is told where the target is, so it cannot be the yardstick.
        blind = [k for k in multi if not k.startswith("focus")]
        if blind:
            best = max(blind, key=lambda k: sum(r["hit"] for r in cells[k]) / len(cells[k]))
            for key in multi:
                if key != best:
                    versus(key, best)


async def part_a(args: argparse.Namespace) -> int:
    _load_env(args.env.expanduser())
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        print("GEMINI_API_KEY is not set")
        return 1
    wanted = [k.strip() for k in args.arms.split(",")] if args.arms else DEFAULT_ARMS
    arms = [a for a in ARMS if a.key in wanted]
    pcm = _tts_pcm(REQUESTS[args.request])
    shown = {k: v for k, v in _vad().items() if k != "voice_name"}
    print(f"model {args.model}  request {REQUESTS[args.request]!r}  "
          f"{len(pcm) / 2 / INPUT_RATE:.2f}s voiced  vad {shown}  tools {args.crowd}")
    for arm in arms:
        sizes = [f"{label_px(arm, d, d.number if arm.key != 'focus-away' else 0):.1f}"
                 for d in DISPLAYS]
        if arm.key == "focus-away":
            sizes = [f"{label_px(arm, d, d.number % 3 + 1):.1f}" for d in DISPLAYS]
        print(f"  {arm.key:18} 14 pt label is {'/'.join(sizes)} px high on L/M/R")
    rng = random.Random(args.seed)
    rows: list[dict[str, Any]] = []
    for trial in range(args.first_trial, args.first_trial + args.trials):
        order = list(arms)
        rng.shuffle(order)
        for arm in order:
            run = await run_once(arm, trial, pcm, args)
            row = asdict(run)
            rows.append(row)
            if args.out:
                with args.out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            mark = ("ERROR" if run.error else "HIT" if run.hit else "name-only"
                    if run.name_only else "miss" if run.called else "no call")
            print(f"  t{trial} {arm.key:18} {mark:9} d{run.target_display}->{run.point_display} "
                  f"off={run.off_by} name={run.name!r}/{run.target_label!r} call={run.call_ms} "
                  f"audio1={run.first_audio_ms} tok={run.image_tokens} {run.error}", flush=True)
    report(rows)
    return 0


# --- Part B: how fast can this Mac capture three displays? -------------------------


def _measure(name: str, once: Callable[[], Any], repeats: int, warmups: int = 2) -> None:
    times, last = [], None
    try:
        for index in range(repeats + warmups):
            started = time.perf_counter()
            last = once()
            if index >= warmups:
                times.append((time.perf_counter() - started) * 1000)
    except Exception as exc:  # noqa: BLE001 - "which API failed, and how" is a result
        print(f"  {name:52} FAILED {type(exc).__name__}: {exc}")
        return
    sizes = ""
    if isinstance(last, list) and last and isinstance(last[0], bytes):
        sizes = " + ".join(f"{len(j) / 1000:.0f}" for j in last) + " kB"
    print(f"  {name:52} {statistics.median(times):7.1f} ms "
          f"({min(times):.1f}-{max(times):.1f})  {sizes}")


def _scaled(image: Any, long_edge: int) -> Any:
    """CGImage -> smaller CGImage, on the CPU."""
    import Quartz

    width, height = Quartz.CGImageGetWidth(image), Quartz.CGImageGetHeight(image)
    scale = long_edge / max(width, height)
    w, h = round(width * scale), round(height * scale)
    context = Quartz.CGBitmapContextCreate(
        None, w, h, 8, 0, Quartz.CGColorSpaceCreateDeviceRGB(),
        Quartz.kCGImageAlphaNoneSkipFirst | Quartz.kCGBitmapByteOrder32Little)
    Quartz.CGContextSetInterpolationQuality(context, Quartz.kCGInterpolationMedium)
    Quartz.CGContextDrawImage(context, Quartz.CGRectMake(0, 0, w, h), image)
    return Quartz.CGBitmapContextCreateImage(context)


def _encode(image: Any) -> bytes:
    import Quartz
    from Foundation import NSMutableData

    data = NSMutableData.data()
    sink = Quartz.CGImageDestinationCreateWithData(data, "public.jpeg", 1, None)
    options = {Quartz.kCGImageDestinationLossyCompressionQuality: JPEG_QUALITY / 100}
    Quartz.CGImageDestinationAddImage(sink, image, options)
    if not Quartz.CGImageDestinationFinalize(sink):
        raise RuntimeError("ImageIO did not write the JPEG")
    return bytes(data)


def _grey(image: Any) -> bytes:
    """A 64x36 grey thumbnail, one byte a pixel."""
    import Quartz

    pixels = bytearray(64 * 36)
    context = Quartz.CGBitmapContextCreate(
        pixels, 64, 36, 8, 64, Quartz.CGColorSpaceCreateDeviceGray(), Quartz.kCGImageAlphaNone)
    Quartz.CGContextDrawImage(context, Quartz.CGRectMake(0, 0, 64, 36), image)
    del context
    return bytes(pixels)


def _difference(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


class _Kit:
    """ScreenCaptureKit's screenshot call without `pyobjc-framework-ScreenCaptureKit`:
    the framework is loaded by path and its two completion blocks are described here."""

    def __init__(self) -> None:
        import objc
        import Quartz  # noqa: F401 - registers the CGImageRef type

        names: dict[str, Any] = {}
        objc.loadBundle("ScreenCaptureKit", names, scan_classes=False,
                        bundle_path="/System/Library/Frameworks/ScreenCaptureKit.framework")

        def block(first: bytes) -> dict[str, Any]:
            return {"callable": {"retval": {"type": b"v"}, "arguments": {
                0: {"type": b"^v"}, 1: {"type": first}, 2: {"type": b"@"}}}}

        objc.registerMetaDataForSelector(
            b"SCShareableContent",
            b"getShareableContentExcludingDesktopWindows:onScreenWindowsOnly:completionHandler:",
            {"arguments": {2: {"type": b"Z"}, 3: {"type": b"Z"}, 4: block(b"@")}})
        objc.registerMetaDataForSelector(
            b"SCScreenshotManager", b"captureImageWithFilter:configuration:completionHandler:",
            {"arguments": {4: block(b"^{CGImage=}")}})
        self.content_class = objc.lookUpClass("SCShareableContent")
        self.manager = objc.lookUpClass("SCScreenshotManager")
        self.filter_class = objc.lookUpClass("SCContentFilter")
        self.config_class = objc.lookUpClass("SCStreamConfiguration")
        self.filters: dict[int, Any] = {}

    @staticmethod
    def _wait(start: Callable[[Callable[[Any, Any], None]], None]) -> Any:
        import threading

        done, box = threading.Event(), []

        def handler(value: Any, error: Any) -> None:
            box.append((value, error))
            done.set()

        start(handler)
        if not done.wait(10):
            raise TimeoutError("ScreenCaptureKit did not answer in 10 s")
        value, error = box[0]
        if value is None:
            raise RuntimeError(f"ScreenCaptureKit: {error}")
        return value

    def refresh(self) -> None:
        ask = (self.content_class.
               getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_)
        content = self._wait(lambda handler: ask(False, True, handler))
        self.filters = {
            int(d.displayID()): self.filter_class.alloc().initWithDisplay_excludingWindows_(d, [])
            for d in content.displays()
        }

    def shoot(self, display_id: int, size: tuple[int, int]) -> Any:
        config = self.config_class.alloc().init()
        config.setWidth_(size[0])
        config.setHeight_(size[1])
        config.setShowsCursor_(False)
        return self._wait(
            lambda handler: self.manager.
            captureImageWithFilter_configuration_completionHandler_(
                self.filters[display_id], config, handler))


def part_b(args: argparse.Namespace) -> int:
    import platform

    import Quartz

    from daemon.tools import screen

    _error, ids, _count = Quartz.CGGetActiveDisplayList(8, None, None)
    ids = sorted(ids, key=lambda i: Quartz.CGDisplayBounds(i).origin.x)
    bounds = {i: Quartz.CGDisplayBounds(i).size for i in ids}
    n = args.repeats
    print(f"macOS {platform.mac_ver()[0]}  displays (points, left to right): "
          f"{[(int(b.width), int(b.height)) for b in bounds.values()]}  "
          f"screen recording allowed: {Quartz.CGPreflightScreenCaptureAccess()}")
    print(f"median of {n} after 2 warm-ups (min-max); JPEG at {FRAME_PX} px long edge\n")
    loop = asyncio.new_event_loop()
    pool = ThreadPoolExecutor(len(ids))

    print("product path: screencapture + sips subprocesses")
    capture, sips = screen._require_capture_tools()

    async def one(index: int) -> bytes:
        shot = await screen._capture_one_display(
            index, screencapture=capture, sips=sips, long_edge=FRAME_PX, timeout_secs=20)
        if shot is None:
            raise RuntimeError(f"no display {index}")
        return shot[0]

    async def together() -> list[bytes]:
        return list(await asyncio.gather(*(one(i + 1) for i in range(len(ids)))))

    async def in_turn() -> list[bytes]:
        return [await one(i + 1) for i in range(len(ids))]

    _measure("(a) one display, capture_display", lambda: [
        loop.run_until_complete(screen.capture_display(long_edge=FRAME_PX))[0]], n)
    _measure("(b) all, one after another", lambda: loop.run_until_complete(in_turn()), n)
    _measure("(b) all, capture_all_displays (probes for a 4th)", lambda: [
        s[0] for s in loop.run_until_complete(screen.capture_all_displays(long_edge=FRAME_PX))], n)
    _measure("(c) all, concurrently", lambda: loop.run_until_complete(together()), n)

    def quartz(display_id: int) -> bytes:
        image = Quartz.CGDisplayCreateImage(display_id)
        if image is None:
            raise RuntimeError("CGDisplayCreateImage returned nothing")
        return _encode(_scaled(image, FRAME_PX))

    print("\nin process: CGDisplayCreateImage + downscale + JPEG")
    for i in ids:
        _measure(f"(d) display {int(bounds[i].width)}x{int(bounds[i].height)}",
                 lambda i=i: [quartz(i)], n)
    _measure("(d) all, one after another", lambda: [quartz(i) for i in ids], n)
    _measure("(d) all, thread pool", lambda: list(pool.map(quartz, ids)), n)
    _measure("    of which: grab alone, main", lambda: Quartz.CGDisplayCreateImage(
        Quartz.CGMainDisplayID()), n)

    print("\nin process: ScreenCaptureKit SCScreenshotManager, scaled by the system, + JPEG")

    def size(display_id: int, long_edge: int = FRAME_PX) -> tuple[int, int]:
        b = bounds[display_id]
        return long_edge, round(long_edge * b.height / b.width)

    kit: _Kit | None = None
    try:
        kit = _Kit()
        kit.refresh()
    except Exception as exc:  # noqa: BLE001 - see `_measure`
        print(f"  unavailable: {type(exc).__name__}: {exc}")
    if kit is not None:
        ready = kit

        def shot(display_id: int) -> bytes:
            return _encode(ready.shoot(display_id, size(display_id)))

        _measure("    list displays (once, then on a display change)", ready.refresh, n)
        for i in ids:
            _measure(f"(e) display {int(bounds[i].width)}x{int(bounds[i].height)}",
                     lambda i=i: [shot(i)], n)
        _measure("(e) all, one after another", lambda: [shot(i) for i in ids], n)
        _measure("(e) all, thread pool", lambda: list(pool.map(shot, ids)), n)
        small = {i: ready.shoot(i, size(i)) for i in ids}
        _measure("    of which: JPEG encode alone, one display", lambda: _encode(small[ids[0]]), n)
        for i in ids:
            pixels = _grey(small[i])
            print(f"    {int(bounds[i].width)}x{int(bounds[i].height)}: thumbnail spread "
                  f"{max(pixels) - min(pixels)} of 255 (0 would be a black frame)")

        print("\nchange detector: 64x36 grey, mean absolute difference (0-255)")
        _measure("thumbnail from the 1024 px frame, one display",
                 lambda: _grey(small[ids[0]]), n)
        a = _grey(small[ids[0]])
        _measure("difference of two thumbnails", lambda: _difference(a, a), n)
        _measure("grab straight to 64x36 + thumbnail, all, thread pool",
                 lambda: list(pool.map(lambda i: _grey(ready.shoot(i, (64, 36))), ids)), n)
        for i in ids:
            grey = []
            for _ in range(n + 1):
                grey.append(_grey(ready.shoot(i, size(i))))
                time.sleep(0.1)
            diffs = [_difference(x, y) for x, y in zip(grey, grey[1:], strict=False)]
            print(f"  {int(bounds[i].width)}x{int(bounds[i].height)}: difference left alone, "
                  f"median {statistics.median(diffs):.3f}, max {max(diffs):.3f}")
    pool.shutdown()
    loop.close()
    return 0


# --- Part C: names and marks, against stale pictures -------------------------------

MARK_FONT_PX, MARK_H = 13, 14
"""On the 1024 px still: the font size and the height of the yellow pill. `check_marks`
measures how tall the digits really come out."""
WORDS = (
    "저장", "취소", "공유", "인쇄", "복사", "닫기", "편집", "다음", "이전", "완료", "삭제",
    "검색", "추가", "확인", "설정", "도움말", "미리보기", "새로 고침", "붙여넣기", "실행 취소",
    "정렬", "필터", "업로드", "다운로드", "로그인", "답장", "전달", "보관", "고정", "숨기기",
    "펼치기", "초대", "나가기", "녹음", "재생", "정지", "확대", "축소", "회전", "번역",
)
NOUNS = (
    "사진", "문서", "일정", "메모", "연락처", "보고서", "폴더", "링크", "영상", "음악", "지도",
    "알림", "메일", "채널", "댓글", "파일", "표", "그림", "과제", "회의", "주소", "계정",
    "목록", "책갈피", "기록", "양식", "서명", "번호", "태그", "카드",
)
VERBS = (
    "열기", "닫기", "추가", "삭제", "복사", "이동", "검색", "공유", "편집", "정렬", "고정",
    "보관", "인쇄", "잠금", "숨김", "교체",
)
SIDES = {1: "왼쪽", 2: "가운데", 3: "오른쪽"}
DUP_LABEL = "저장"
C_HISTORIES = ("fresh", "stale", "answered")
"""What came before the current stills: nothing; an earlier set the model never answered, so
that both sets sit in one open user turn; or an earlier set in a turn it did answer."""
C_MODES = ("plain", "compress", "spare", "one-turn")
"""How the current stills reach the model. `compress`: the session's window is set to slide
early. `spare`: a session that has never held a picture, opened beforehand and given a
two-line recap. `one-turn`: stills and the request as text in one completed turn, no speech."""
COMPRESSION = {"contextWindowCompression": {
    "triggerTokens": "8000", "slidingWindow": {"targetTokens": "4000"}}}
"""One set of stills is 3266 tokens, the instructions and 70 tools 4380: a second set passes
the trigger. Any trigger from 1 up is accepted; 0 closes the socket with 1007."""
RECAP = ("So far: the owner asked what the quarterly report says and you summed it up. Then "
         "they asked you to press a button, and you did. ")
ONE_TURN = "The owner's displays as they are now. The owner says: {}"
C_ARMS = ("name", "marks", "marks-bare", "marks+name", "changed-only", "changed-bare", "aim")
"""`aim` is the control: Part A's `parts` tool (display, x, y) on these scenes and under
this wording, so a better number elsewhere is not just an easier picture. The `-bare`
arms do not say which numbers are live now ("DISPLAY 1 has 13 to 16"): told that, does the
model move an old button's place onto a new number, where the engine cannot catch it?"""

C_NOTE = (
    "\n\nYou can see the owner's computer. The owner has three displays, side by side: "
    "DISPLAY 1 is on the left, DISPLAY 2 is the main one in the middle, DISPLAY 3 is on "
    "the right. Each picture is one whole display, with its label in the top left corner. "
    "New pictures come when the screen has changed; only the newest picture of a display "
    "shows what is there now. When the owner asks you to press, click or choose something "
    "on the screen, do it with the desktop tool in one call, without asking them to do it. "
)
C_HOW = {
    "name": "In a click give `display`, the number on the label, and `name`, the control's "
    "visible label exactly as it is written.",
    "marks": "Every control has its number on a yellow tag at its top left corner. In a "
    "click give `mark`, that number. Numbers are never reused: a number that is only in an "
    "older picture does not work any more.",
}
C_HOW["aim"] = ("In a click give `display`, the number on the label, and x and y, 0-1000 "
                "across that display.")
for _arm in ("marks-bare", "changed-only", "changed-bare"):
    C_HOW[_arm] = C_HOW["marks"]
C_HOW["marks+name"] = (
    C_HOW["marks"] + " Give `name` as well, the control's visible label exactly as it is "
    "written.")


@dataclass(frozen=True)
class Scene:
    """What the three displays show at one moment."""

    target: Button | None
    stimulus: Stimulus

    def on(self, display: int) -> list[Button]:
        return [b for b in self.stimulus.buttons if b.display == display]


def make_scene(rng: random.Random, request: str, variant: str, target_display: int,
               density: int, *, twin_on: int | None = None) -> Scene:
    """`density` controls on each display and one that answers the request. `twin_on`
    puts a second control that would answer it on another display - only ever used for
    a picture that is about to be replaced."""
    dense = density > 4
    pool = [f"{n} {v}" for n in NOUNS for v in VERBS] if dense else list(WORDS)
    pool = [w for w in pool if w != DUP_LABEL or request != "dup"]
    labels = rng.sample(pool, density * 3)
    columns = {4: 4, 40: 5, 80: 8}[density]
    pitch_x, pitch_y, button_w = (160, 46, 136) if dense else (BUTTON_PITCH, 0, BUTTON_W)
    apps = tuple(rng.sample(range(3), 3))
    windows, buttons = [], []
    for display in DISPLAYS:
        width, height = ((rng.randint(1400, 1700), rng.randint(860, 1000)) if dense
                         else (rng.randint(1000, 1300), rng.randint(640, 820)))
        left = rng.randint(60, display.width - width - 60)
        top = rng.randint(100, display.height - height - 60)
        windows.append((left, top, left + width, top + height))
        row_x = left + rng.randint(40, width - columns * pitch_x - 20)
        row_y = top + rng.randint(260, height - 60 - (density // columns - 1) * pitch_y)
        for slot in range(density):
            x, y = row_x + slot % columns * pitch_x, row_y + slot // columns * pitch_y
            colour = GREY if request == "label" else rng.choice(OTHERS)
            buttons.append(Button(display.number, labels.pop(), colour,
                                  (x, y, x + button_w, y + BUTTON_H)))

    def put(display: int, label: str | None, colour: tuple[int, int, int] | None) -> int:
        free = [i for i, b in enumerate(buttons) if b.display == display and i not in taken]
        index = rng.choice(free)
        old = buttons[index]
        buttons[index] = Button(display, label or old.label, colour or old.colour, old.box)
        taken.add(index)
        return index

    taken: set[int] = set()
    label = {"colour": None, "label": LABEL_TARGET, "dup": DUP_LABEL}[request]
    colour = BLUE if request == "colour" or variant == "colour" else None
    target = put(target_display, label, colour) if target_display else None
    if twin_on is not None:
        put(twin_on, label, colour)
    if request == "dup":
        # The control the owner did *not* mean: same label, another display.
        others = [d for d in (1, 2, 3) if d not in (target_display, twin_on)]
        put(rng.choice(others), DUP_LABEL, None)
    stimulus = Stimulus(buttons[target or 0], tuple(buttons), tuple(windows), apps)
    return Scene(buttons[target] if target is not None else None, stimulus)


def mix_scenes(old: Scene, new: Scene, changed: int) -> Scene:
    """`old` with one display replaced by `new`'s."""

    def pick(a: tuple[Any, ...], b: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(b[i] if i + 1 == changed else a[i] for i in range(3))

    buttons = tuple(b for d in (1, 2, 3) for b in (new if d == changed else old).on(d))
    target = new.target if new.target is not None else old.target
    assert target is not None and target in buttons
    return Scene(target, Stimulus(target, buttons, pick(old.stimulus.windows, new.stimulus.windows),
                                  pick(old.stimulus.apps, new.stimulus.apps)))


@dataclass(frozen=True)
class Trial:
    spoken: str
    variant: str
    old: Scene
    now: Scene
    target_display: int
    changed: int | None


def make_trial(seed: int, request: str, trial: int, density: int, changed_only: bool) -> Trial:
    """Deterministic. Every arm of a trial gets the same scenes, so arms are paired."""
    rng = random.Random(f"c/{seed}/{request}/{trial}/{density}/{changed_only}")
    target_display = (trial - 1) % 3 + 1
    block = (trial - 1) // 3
    variant = ("place" if block % 2 == 0 else "colour") if request == "dup" else ""
    spoken = REQUESTS.get(request, "")
    if request == "dup":
        spoken = (f"{SIDES[target_display]} 화면의 저장 버튼 눌러 줘." if variant == "place"
                  else "파란색 저장 버튼 눌러 줘.")
    elsewhere = (target_display - 1 + rng.choice((1, 2))) % 3 + 1
    if changed_only:
        # The display that changed used to hold a control answering the request, always.
        if block % 2 == 0:
            changed = target_display
            old = make_scene(rng, request, variant, changed, density)
            new = make_scene(rng, request, variant, changed, density)
        else:
            changed = elsewhere
            old = make_scene(rng, request, variant, target_display, density, twin_on=changed)
            new = make_scene(rng, request, variant, 0, density)
        return Trial(spoken, variant, old, mix_scenes(old, new, changed), target_display, changed)
    # "The save button on the right" means the right display in the old picture too.
    twin = target_display if variant == "place" else elsewhere
    return Trial(spoken, variant, make_scene(rng, request, variant, twin, density),
                 make_scene(rng, request, variant, target_display, density), target_display, None)


def _mark_spots(scene: Scene, display: Display) -> list[tuple[int, int]]:
    """Where each tag goes on the still: its bottom left meets the control's top left."""
    scale = FRAME_PX / display.width
    return [(max(0, round(b.box[0] * scale) - 5), max(0, round(b.box[1] * scale) - 10))
            for b in scene.on(display.number)]


def draw_marks(image: Any, spots: list[tuple[int, int]], numbers: list[int]) -> None:
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    font = _font(MARK_FONT_PX)
    for (x, y), number in zip(spots, numbers, strict=True):
        text = str(number)
        width = round(draw.textlength(text, font=font)) + 5
        draw.rounded_rectangle((x, y, x + width, y + MARK_H), radius=3, fill=(255, 221, 0),
                               outline=(0, 0, 0))
        # Centred on the digits' own ink: the font's line box is taller than its digits.
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        draw.text((x + (width - left - right) / 2, y + (MARK_H - top - bottom) / 2), text,
                  font=font, fill=(0, 0, 0))


def scene_still(scene: Scene, number: int, first_mark: int | None) -> bytes:
    from PIL import Image

    display = DISPLAYS[number - 1]
    size = (FRAME_PX, round(display.height * FRAME_PX / display.width))
    image = draw_display(scene.stimulus, display).resize(size, Image.Resampling.LANCZOS)
    _tag(image, (0, 0), display.tag, 26)
    if first_mark is not None:
        spots = _mark_spots(scene, display)
        draw_marks(image, spots, list(range(first_mark, first_mark + len(spots))))
    return _jpeg(image)


class Board:
    """What the engine would know: which numbers and names are live, and which were."""

    def __init__(self) -> None:
        self.next = 1
        self.live: dict[int, Button] = {}
        self.dead: dict[int, Button] = {}

    def show(self, scene: Scene, display: int) -> int:
        """A new picture of `display`: fresh numbers in, its earlier ones out."""
        for mark in [m for m, b in self.live.items() if b.display == display]:
            self.dead[mark] = self.live.pop(mark)
        first = self.next
        for button in scene.on(display):
            self.live[self.next] = button
            self.next += 1
        return first

    def named(self, name: Any, display: Any) -> list[Button]:
        wanted = _plain(name)
        return [b for b in self.live.values()
                if _plain(b.label) == wanted and display in (None, b.display)]


def _plain(value: Any) -> str:
    """As `daemon/desktop/runner.py` compares names."""
    return unicodedata.normalize("NFC", str(value or "")).casefold().strip()


RECOVERABLE = ("stale", "nothing", "disagree")


def judge_c(arm: str, step: dict[str, Any], board: Board, target: Button) -> dict[str, Any]:
    """One click. `hit` and `wrong` would be pressed; the rest the engine can refuse."""
    mark, name, display = step.get("mark"), step.get("name"), step.get("display")
    row: dict[str, Any] = {"mark": mark, "name": name, "display": display, "landed": None,
                           "target_mark": next(m for m, b in board.live.items() if b is target)}

    def pressed(button: Button) -> str:
        row["landed"] = {"display": button.display, "label": button.label,
                         "blue": button.colour == BLUE,
                         "same_label": button.label == target.label}
        return "hit" if button is target else "wrong"

    if arm == "aim":
        row["outcome"] = "nothing"
        x, y = step.get("x"), step.get("y")
        if isinstance(x, int) and isinstance(y, int) and display in (1, 2, 3):
            shown = DISPLAYS[display - 1]
            px, py = x / 1000 * shown.width, y / 1000 * shown.height

            def under(buttons: Iterable[Button]) -> Button | None:
                return next((b for b in buttons if b.display == display
                             and b.box[0] <= px <= b.box[2] and b.box[1] <= py <= b.box[3]), None)

            row["point"] = [round(px), round(py)]
            if (button := under(board.live.values())) is not None:
                row["outcome"] = pressed(button)
            elif under(board.dead.values()) is not None:
                row["outcome"] = "stale"
        return row
    if arm == "name":
        found = board.named(name, display) if display is not None else []
        anywhere = board.named(name, None)
        row["anywhere"] = len(anywhere) == 1 and anywhere[0] is target
        row["outcome"] = pressed(found[0]) if len(found) == 1 else "nothing"
        return row
    if mark in board.dead:
        old = board.dead[mark]
        row["landed"] = {"display": old.display, "label": old.label, "blue": old.colour == BLUE,
                         "same_label": old.label == target.label}
        row["outcome"] = "stale"
    elif mark not in board.live:
        row["outcome"] = "nothing"
    else:
        row["outcome"] = pressed(board.live[mark])
    if arm == "marks+name":
        row["name_right"] = _plain(name) == _plain(target.label)
        row["mark_right"] = mark == row["target_mark"]
        if mark in board.live and _plain(name) != _plain(board.live[mark].label):
            row["outcome"] = "disagree"
    return row


def c_specs(arm: str, crowd: int) -> list[Any]:
    from daemon.desktop.plan import desktop_parameters
    from daemon.llm.base import ToolSpec

    parameters = desktop_parameters()
    step = parameters["properties"]["steps"]["items"]["properties"]
    del step["mark"], step["display"]  # each arm adds its own
    step["action"]["enum"] = [a for a in step["action"]["enum"] if a != "move"]
    if arm == "aim":
        step["display"] = {"type": "integer", "description": "Clicks only: which display, 1, 2 "
                           "or 3. Always with x and y."}
        step["x"]["description"] = "0-1000 across that display, from the left. Always with y."
        step["y"]["description"] = "0-1000 down that display, from the top. Always with x."
        del step["name"]
    elif arm == "name":
        del step["x"], step["y"]
        step["display"] = {"type": "integer",
                           "description": "Clicks only: which display, 1, 2 or 3. Always with "
                           "name."}
        step["name"]["description"] = "Clicks only: the control's visible label, exactly."
    else:
        del step["x"], step["y"]
        step["mark"] = {"type": "integer",
                        "description": "Clicks only: the number on the control's yellow tag."}
        if arm == "marks+name":
            step["name"]["description"] = (
                "Clicks only: the control's visible label, exactly. Always with mark.")
        else:
            del step["name"]
    desktop = ToolSpec(
        name="desktop",
        description="Act on the owner's computer: click, type, press keys, scroll or open "
        "something, as a short list of steps run in order.",
        parameters=parameters,
    )
    return [desktop, *_tool_specs(NESTED, crowd)[1:]]


@dataclass
class CRun:
    arm: str
    history: str
    request: str
    variant: str
    trial: int
    seed: int
    density: int
    media_resolution: str
    model: str
    target_display: int
    target_label: str
    changed: int | None
    mode: str = "plain"
    connect_ms: float | None = None
    recover: str = "one"
    """Stills in the answer to a refused click: the display it was about, or all three."""
    first: dict[str, Any] = field(default_factory=dict)
    second: dict[str, Any] = field(default_factory=dict)
    """After the one recovery, when the first call was refused."""
    first_ms: float | None = None
    second_ms: float | None = None
    first_audio_ms: float | None = None
    image_tokens: int | None = None
    bytes_sent: int = 0
    """Of the current pictures, JPEG bytes: what this request had to upload."""
    flat: bool = False
    calls: list[dict[str, Any]] = field(default_factory=list)
    heard: str = ""
    said: str = ""
    trace: list[Any] = field(default_factory=list)
    error: str = ""


def _turn(stills: list[bytes], text: str, done: bool) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [
        {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(j).decode()}}
        for j in stills]
    return {"clientContent": {"turns": [{"role": "user", "parts": [*parts, {"text": text}]}],
                              "turnComplete": done}}


async def run_c(arm: str, history: str, mode: str, trial: int, pcm: bytes,
                args: argparse.Namespace) -> CRun:
    from daemon.llm.base import ToolCall
    from daemon.tools.base import ToolResult
    from daemon.voice.base import Transcript

    plan = make_trial(args.seed, args.request, trial, args.density,
                      arm.startswith("changed"))
    target = plan.now.target
    assert target is not None
    run = CRun(arm=arm, history=history, request=args.request, variant=plan.variant, trial=trial,
               seed=args.seed, density=args.density, model=args.model,
               media_resolution=args.media_resolution or "default",
               target_display=plan.target_display, target_label=target.label,
               changed=plan.changed, mode=mode, recover=args.recover)
    marked = arm not in ("name", "aim")
    board = Board()

    def show(scene: Scene, numbers: tuple[int, ...]) -> tuple[list[bytes], str]:
        stills, live = [], []
        for number in numbers:
            first = board.show(scene, number)
            stills.append(scene_still(scene, number, first if marked else None))
            live.append(f"DISPLAY {number} has {first} to {board.next - 1}")
        note = "The owner's displays as they are now. Not a request."
        if len(numbers) < 3:
            note = (f"DISPLAY {numbers[0]} has changed and this is how it is now. The other "
                    "displays are as they were. Not a request.")
        else:
            note += " These replace every earlier picture."
        if marked and not arm.endswith("-bare"):
            note += f" The tags now: {', '.join(live)}."
        return stills, note

    def prepare() -> list[tuple[list[bytes], str]]:
        if arm.startswith("changed"):
            assert plan.changed is not None
            return [show(plan.old, (1, 2, 3)), show(plan.now, (plan.changed,))]
        now = [(1, 2, 3)]
        return ([show(plan.old, (1, 2, 3))] if history != "fresh" else []) + [
            show(plan.now, n) for n in now]

    pictures = await asyncio.to_thread(prepare)
    run.bytes_sent = sum(len(j) for j in pictures[-1][0])

    usage: list[dict[str, Any]] = []
    events: list[tuple[float, str, Any]] = []
    speech_end: list[float] = []
    first_audio: float | None = None
    first_at: float | None = None
    second_at: float | None = None
    said: list[str] = []
    heard: list[str] = []

    def log(kind: str, detail: Any = None) -> None:
        events.append((time.perf_counter(), kind, detail))

    session = _open_session(f"{C_NOTE}{C_HOW[arm]}", c_specs(arm, args.crowd), args, usage,
                            COMPRESSION if mode == "compress" else None)

    async def seed(stills: list[bytes], note: str, done: bool = False) -> None:
        await session._send(_turn(stills, note, done))
        log("seed", [len(stills), sum(len(j) for j in stills), note])

    async def answer(event: Any) -> str:
        """Judge a call and answer it. Returns "done", "recovering" or "" (not a click)."""
        nonlocal first_at, second_at
        now = time.perf_counter()
        arguments = dict(event.arguments)
        run.calls.append({"name": event.name, "arguments": arguments})
        log("call", {"name": event.name, "args": arguments})
        click = None
        if event.name == "desktop":
            click = first_click(arguments)
            if click is None and "steps" not in arguments and arguments.get("action") == "click":
                click, run.flat = arguments, True

        async def reply(content: str) -> None:
            await session.send_tool_response([ToolResult(
                call_id=event.id, name=event.name, content=content)])

        if click is None or run.second or (run.first and not recovering[0]):
            await reply('{"ok": true}')
            return ""
        verdict = judge_c(arm, click, board, target)
        if not run.first:
            run.first, first_at = verdict, now
        else:
            run.second, second_at = verdict, now
        # A point in the wrong place cannot be told from a right one, so `aim` is not refused.
        if verdict["outcome"] not in RECOVERABLE or run.second or arm == "aim":
            await reply('{"ok": true}')
            return "done"
        recovering[0] = True
        # Which display to show again: the refused mark's own, or the one it named.
        about = (verdict["landed"] or {}).get("display") or click.get("display")
        about = about if about in (1, 2, 3) else 2
        why = {"stale": "that number is from an old picture",
               "nothing": f"no such control on DISPLAY {about} now",
               "disagree": "that number and that name are two different controls",
               }[verdict["outcome"]]
        numbers = (1, 2, 3) if args.recover == "all" else (about,)
        stills, note = await asyncio.to_thread(show, plan.now, numbers)
        if len(numbers) == 1:
            note = f"DISPLAY {about} as it is now."
            if marked and not arm.endswith("-bare"):
                note += f" Its tags are now {board.next - args.density} to {board.next - 1}."
        note += (" Nothing has been clicked yet. Do what the owner asked, on whichever "
                 "display it is.")
        await reply(json.dumps({"ok": False, "clicked": False, "why": why}))
        await session.send_images(stills, note)
        log("recover", [verdict["outcome"], numbers, sum(len(j) for j in stills)])
        return "recovering"

    recovering = [False]
    tasks: list[asyncio.Task[None]] = []
    connecting = time.perf_counter()
    try:
        async with session:
            run.connect_ms = round((time.perf_counter() - connecting) * 1000)
            for stills, note in pictures[:-1]:
                if history != "answered":
                    await seed(stills, note)
                    continue
                await seed(stills, f"{note} Say only: 네.", True)
                async with asyncio.timeout(CALL_BUDGET_S):
                    async for event in session.receive():
                        if isinstance(event, ToolCall):
                            raise RuntimeError("a tool call before the request")
                await _wait_for_usage(session, usage)
                usage.clear()
            await asyncio.sleep(WARMUP_S)
            stills, note = pictures[-1]
            if mode == "one-turn":
                await seed(stills, f"{note} {ONE_TURN.format(plan.spoken)}".replace(
                    " Not a request.", ""), True)
                speech_end.append(time.perf_counter())
                tasks.append(asyncio.create_task(_Mic(session).run()))
            else:
                await seed(stills, (RECAP if mode == "spare" else "") + note)
                tasks.append(asyncio.create_task(_speak(session, pcm, speech_end, log)))
            loop = asyncio.get_running_loop()
            finished = False
            try:
                async with asyncio.timeout(
                        LEAD_SILENCE_S + len(pcm) / 2 / INPUT_RATE + CALL_BUDGET_S) as budget:
                    while True:
                        async for event in session.receive():
                            kind = "audio" if isinstance(event, bytes) else type(event).__name__
                            if isinstance(event, ToolCall):
                                state = await answer(event)
                                if state == "done":
                                    finished = True
                                    budget.reschedule(loop.time() + AFTER_CALL_S)
                                elif state == "recovering":
                                    budget.reschedule(loop.time() + CALL_BUDGET_S)
                                continue
                            if isinstance(event, bytes):
                                first_audio = first_audio or time.perf_counter()
                            elif isinstance(event, Transcript):
                                (said if event.role == "assistant" else heard).append(event.text)
                            if not events or events[-1][1] != kind:
                                log(kind)
                        log("turn-end")
                        if session.ended:
                            run.error = f"closed: {session.ended}"[:300]
                            break
                        if finished and first_audio:
                            break
                        if first_audio and not run.first:
                            budget.reschedule(min(budget.when() or 0, loop.time() + LATE_CALL_S))
                        await asyncio.sleep(0.05)
            except TimeoutError:
                log("budget-over")
            await _wait_for_usage(session, usage)
            for task in tasks:
                if task.done() and not task.cancelled() and task.exception():
                    run.error = run.error or f"sender: {task.exception()}"[:300]
    except Exception as exc:  # noqa: BLE001 - a spike reports rather than raises
        run.error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    run.error = run.error.replace(os.environ["GEMINI_API_KEY"].strip(), "<key>")
    if speech_end:
        zero = speech_end[0]

        def since(at: float | None) -> float | None:
            return round((at - zero) * 1000) if at else None

        run.first_ms, run.second_ms = since(first_at), since(second_at)
        run.first_audio_ms = since(first_audio)
        run.trace = [[round((at - zero) * 1000), kind, detail] for at, kind, detail in events]
    run.image_tokens = _image_tokens(usage)
    run.said, run.heard = " ".join(said)[:200], " ".join(heard)[:120]
    return run


class _Mic:
    """An open microphone for a whole session: silence, and a clip when one is due."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self._clip = b""
        self.ended: list[float] = []
        """When the last voiced sample of each clip went out."""

    def say(self, pcm: bytes) -> None:
        self._clip = b"\x00" * (int(INPUT_RATE * LEAD_SILENCE_S) * 2) + pcm

    async def run(self) -> None:
        next_at = time.perf_counter()
        while True:
            chunk, self._clip = self._clip[:CHUNK_BYTES], self._clip[CHUNK_BYTES:]
            await self._session.send_audio(chunk.ljust(CHUNK_BYTES, b"\0"))
            next_at += CHUNK_SECONDS
            await asyncio.sleep(max(0.0, next_at - time.perf_counter()))
            if chunk and not self._clip:
                self.ended.append(time.perf_counter())


SERIAL_CLICKS = 3
SERIAL_GAP_S = 1.5
"""From the end of the model's answer to the next pictures and the next request."""


async def run_serial(arm: str, mode: str, trial: int, pcm: bytes,
                     args: argparse.Namespace) -> dict[str, Any]:
    """Three requests in one session, each after a new set of three stills. The words are
    the same every time and the blue button is on another display every time."""
    from daemon.llm.base import ToolCall
    from daemon.tools.base import ToolResult

    marked = arm not in ("name", "aim")
    plans = [make_trial(args.seed, "colour", 3 * trial + k, args.density, False)
             for k in range(SERIAL_CLICKS)]
    row: dict[str, Any] = {"arm": arm, "mode": mode, "trial": trial, "seed": args.seed,
                           "model": args.model, "density": args.density, "clicks": [],
                           "trace": [], "error": ""}
    board = Board()
    rounds = []
    for plan in plans:
        firsts = [board.show(plan.now, d) for d in (1, 2, 3)]
        rounds.append([await asyncio.to_thread(
            scene_still, plan.now, d, first if marked else None)
            for d, first in zip((1, 2, 3), firsts, strict=True)])
    # Replayed round by round below, so that a number goes out of date when it really does.
    board = Board()
    usage: list[dict[str, Any]] = []
    session = _open_session(f"{C_NOTE}{C_HOW[arm]}", c_specs(arm, args.crowd), args, usage,
                            COMPRESSION if mode == "compress" else None)
    note = "The owner's displays as they are now. Not a request."
    mic_task: asyncio.Task[None] | None = None
    try:
        async with session:
            mic = _Mic(session)
            mic_task = asyncio.create_task(mic.run())
            await asyncio.sleep(1.0)
            for plan, stills in zip(plans, rounds, strict=True):
                for d in (1, 2, 3):
                    board.show(plan.now, d)
                target = plan.now.target
                assert target is not None
                seen = len(usage)
                zero: float | None = None
                if mode == "one-turn":
                    await session._send(_turn(stills, ONE_TURN.format(REQUESTS["colour"]), True))
                    zero = time.perf_counter()
                else:
                    await session._send(_turn(stills, note, False))
                    mic.say(pcm)
                clips = len(mic.ended)
                click: dict[str, Any] = {"target_display": target.display}
                called_at: float | None = None
                spoke = False
                loop = asyncio.get_running_loop()
                try:
                    async with asyncio.timeout(
                            LEAD_SILENCE_S + len(pcm) / 2 / INPUT_RATE + CALL_BUDGET_S) as budget:
                        while True:
                            async for event in session.receive():
                                if isinstance(event, bytes):
                                    spoke = True
                                elif isinstance(event, ToolCall):
                                    arguments = dict(event.arguments)
                                    row["trace"].append([len(row["clicks"]) + 1, event.name,
                                                         arguments])
                                    step = first_click(arguments) or (
                                        arguments if arguments.get("action") == "click" else None)
                                    if event.name == "desktop" and step and called_at is None:
                                        called_at = time.perf_counter()
                                        click |= judge_c(arm, step, board, target)
                                        budget.reschedule(loop.time() + AFTER_CALL_S)
                                    await session.send_tool_response([ToolResult(
                                        call_id=event.id, name=event.name, content='{"ok": true}')])
                            if session.ended:
                                raise RuntimeError(f"closed: {session.ended}")
                            if called_at and spoke:
                                break
                            if spoke:
                                budget.reschedule(
                                    min(budget.when() or 0, loop.time() + LATE_CALL_S))
                            await asyncio.sleep(0.05)
                except TimeoutError:
                    pass
                await _wait_for_usage(session, usage[seen:])
                if zero is None and len(mic.ended) > clips:
                    zero = mic.ended[-1]
                click["ms"] = round((called_at - zero) * 1000) if called_at and zero else None
                click["image_tokens"] = _image_tokens(usage[seen:])
                row["clicks"].append(click)
                await asyncio.sleep(SERIAL_GAP_S)
    except Exception as exc:  # noqa: BLE001 - a spike reports rather than raises
        row["error"] = f"{type(exc).__name__}: {exc}"[:300].replace(
            os.environ["GEMINI_API_KEY"].strip(), "<key>")
    finally:
        if mic_task is not None:
            mic_task.cancel()
            await asyncio.gather(mic_task, return_exceptions=True)
    return row


def report_serial(rows: list[dict[str, Any]]) -> None:
    print("\nthree colour requests in one session, a new set of stills before each: hits, "
          "(wrong live control / stale / nothing there / no click), median ms, image tokens")
    for arm, mode in sorted({(r["arm"], r["mode"]) for r in rows}):
        every = [r for r in rows if (r["arm"], r["mode"]) == (arm, mode)]
        cell = [r for r in every if not r["error"]]
        print(f"  {arm + '/' + mode:20} {len(cell)} sessions, {len(every) - len(cell)} errors")
        for k in range(SERIAL_CLICKS):
            clicks = [r["clicks"][k] for r in cell]
            counts = [sum(c.get("outcome") == o for c in clicks)
                      for o in ("hit", "wrong", "stale", "nothing", None)]
            ms = [c["ms"] for c in clicks if c["ms"] is not None]
            tokens = [c["image_tokens"] for c in clicks if c["image_tokens"]]
            print(f"    click {k + 1}: {counts[0]}/{len(clicks)} "
                  f"({' / '.join(map(str, counts[1:]))})  {_med(ms)}  "
                  f"{statistics.median(tokens) if tokens else '-'}")


async def part_serial(args: argparse.Namespace) -> int:
    _load_env(args.env.expanduser())
    cells = [(a.strip(), m.strip()) for a in (args.arms or "aim,marks").split(",")
             for m in args.modes.split(",")]
    pcm = _tts_pcm(REQUESTS["colour"])
    rng = random.Random(f"{args.seed}/order")
    rows = []
    for trial in range(args.first_trial, args.first_trial + args.trials):
        order = list(cells)
        rng.shuffle(order)
        for arm, mode in order:
            row = await run_serial(arm, mode, trial, pcm, args)
            rows.append(row)
            if args.out:
                with args.out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  t{trial} {arm}/{mode} "
                  f"{[(c.get('outcome'), c['ms'], c['image_tokens']) for c in row['clicks']]} "
                  f"{row['error']}", flush=True)
    report_serial(rows)
    return 0


def check_marks(seed: int, density: int, first: int) -> None:
    """Is every tag where its control is, and how tall are its digits?"""
    from PIL import Image

    font = _font(MARK_FONT_PX)
    box = font.getbbox("0123456789")
    scene = make_trial(seed, "colour", 1, density, False).now
    placed = overlaps = total = 0
    for display in DISPLAYS:
        image = Image.open(io.BytesIO(scene_still(scene, display.number, first))).convert("RGB")
        scale = FRAME_PX / display.width
        spots = _mark_spots(scene, display)
        for (x, y), button in zip(spots, scene.on(display.number), strict=True):
            total += 1
            patch = [image.getpixel((x + i, y + j)) for i in range(2, 18) for j in range(2, 12)]
            yellow = sum(r > 190 and g > 160 and b < 120 for r, g, b in patch) / len(patch)
            near = (abs(x - button.box[0] * scale) <= 6 and abs(y - button.box[1] * scale) <= 11)
            placed += near and yellow > 0.3
            overlaps += any(b is not button and x < b.box[2] * scale and x + 22 > b.box[0] * scale
                            and y < b.box[3] * scale and y + MARK_H > b.box[1] * scale
                            for b in scene.on(display.number))
    print(f"marks: {density} a display, digits {box[3] - box[1]} px tall, tag found at its "
          f"control {placed}/{total}, tags touching a neighbour {overlaps}/{total}")


def _count(cell: list[dict[str, Any]], outcome: str, call: str = "first") -> int:
    return sum(r[call].get("outcome") == outcome for r in cell)


def _recovered(row: dict[str, Any]) -> bool:
    return "hit" in (row["first"].get("outcome"), row["second"].get("outcome"))


def report_c(rows: list[dict[str, Any]]) -> None:
    print("\nfirst try: hit / wrong (a live control, not the target) / stale / nothing by that "
          "name or number / mark and name disagree / no click at all")
    for row in rows:
        row.setdefault("recover", "one")
        row.setdefault("mode", "plain")
    groups = sorted({(r["density"], r["recover"], r["request"]) for r in rows})
    whole = sorted({(d, m) for d, m, _ in groups})
    for density, recover, request in [*groups, *((d, m, "ALL") for d, m in whole)]:
        print(f"\n[{request}] {density} controls a display; a refused click is answered with "
              f"{recover} still(s)")
        print(f"  {'arm':15}{'history':9}{'hit':>7} {'L/M/R':>14} {'wrong':>5} {'stale':>5} "
              f"{'none':>4} {'disag':>5} {'nocall':>6} {'after 1 rec.':>12} {'first ms':>18} "
              f"{'ms if recovered':>18} {'img tok':>8} {'kB':>4} {'flat':>4} {'err':>3}")
        for arm, mode in ((a, m) for a in C_ARMS for m in C_MODES):
            for history in C_HISTORIES:
                name = arm if mode == "plain" else f"{arm}/{mode}"
                every = [r for r in rows if r["density"] == density
                         and r["recover"] == recover and r["arm"] == arm
                         and r["mode"] == mode
                         and r["history"] == history and request in ("ALL", r["request"])]
                cell = [r for r in every if not r["error"]]
                if not cell:
                    continue
                n = len(cell)
                sides = " ".join(
                    f"{_count(c, 'hit')}/{len(c)}" for c in (
                        [r for r in cell if r["target_display"] == d] for d in (1, 2, 3)))
                first = [r["first_ms"] for r in cell if r["first_ms"] is not None]
                second = [r["second_ms"] for r in cell if r["second_ms"] is not None]
                tokens = [r["image_tokens"] for r in cell if r["image_tokens"]]
                print(f"  {name:15}{history:9}{_count(cell, 'hit'):>4}/{n:<2} {sides:>14} "
                      f"{_count(cell, 'wrong'):>5} {_count(cell, 'stale'):>5} "
                      f"{_count(cell, 'nothing'):>4} {_count(cell, 'disagree'):>5} "
                      f"{sum(not r['first'] for r in cell):>6} "
                      f"{sum(map(_recovered, cell)):>9}/{n:<2} {_med(first):>18} "
                      f"{_med(second):>18} "
                      f"{(f'{statistics.median(tokens):.0f}' if tokens else '-'):>8} "
                      f"{statistics.median([r['bytes_sent'] for r in cell]) / 1000:>4.0f} "
                      f"{sum(r['flat'] for r in cell):>4} {len(every) - n:>3}")


async def part_c(args: argparse.Namespace) -> int:
    _load_env(args.env.expanduser())
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        print("GEMINI_API_KEY is not set")
        return 1
    arms = [k.strip() for k in (args.arms or "name,marks,marks+name,changed-only").split(",")]
    histories = [k.strip() for k in args.histories.split(",")]
    # `changed-*` is defined by its history, so it has no fresh twin.
    # A `spare` session has never held a picture, so it only has a fresh history.
    cells = [(a, h, m) for a in arms for h in histories for m in args.modes.split(",")
             if not a.startswith("changed") and (m != "spare" or h == "fresh")]
    if args.request != "dup":
        cells += [(a, "stale", "plain") for a in arms if a.startswith("changed")]
    check_marks(args.seed, args.density, args.density * 3 + 1)
    clips: dict[str, bytes] = {}
    rng = random.Random(f"{args.seed}/order")
    rows: list[dict[str, Any]] = []
    for trial in range(args.first_trial, args.first_trial + args.trials):
        spoken = make_trial(args.seed, args.request, trial, args.density, False).spoken
        if spoken not in clips:
            clips[spoken] = _tts_pcm(spoken)
        order = list(cells)
        rng.shuffle(order)
        for arm, history, mode in order:
            run = await run_c(arm, history, mode, trial, clips[spoken], args)
            row = asdict(run)
            rows.append(row)
            if args.out:
                with args.out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            one, two = run.first, run.second
            after = ""
            if one.get("outcome") in RECOVERABLE:
                after = f"-> {two.get('outcome', 'no call')}"
            print(f"  t{trial} {arm + ('' if mode == 'plain' else '/' + mode):15} "
                  f"{history:8} {one.get('outcome', 'no call'):9}{after:12} "
                  f"want d{run.target_display} {run.target_label!r} #{one.get('target_mark')} "
                  f"got {one.get('mark')} {one.get('name')!r} d{one.get('display')} "
                  f"{run.first_ms}/{run.second_ms} ms {run.error}", flush=True)
    report_c(rows)
    return 0


def part_c_local(args: argparse.Namespace) -> int:
    """Sizes of real stills and the cost of drawing tags. Nothing is sent or kept."""
    import Quartz

    from daemon.tools import screen

    capture, sips = screen._require_capture_tools()
    _error, ids, _count_ = Quartz.CGGetActiveDisplayList(8, None, None)
    kit = _Kit()
    kit.refresh()
    print("three real displays, JPEG kB (total), by long edge")
    for edge in (1024, 1280, 1536):
        ours = []
        for i in ids:
            b = Quartz.CGDisplayBounds(i).size
            ours.append(len(_encode(kit.shoot(i, (edge, round(edge * b.height / b.width))))))

        async def product(edge: int = edge) -> list[int]:
            shots = [await screen._capture_one_display(
                n + 1, screencapture=capture, sips=sips, long_edge=edge, timeout_secs=20)
                for n in range(len(ids))]
            return [len(s[0]) for s in shots if s]

        theirs = asyncio.run(product())
        print(f"  {edge}: ScreenCaptureKit q{JPEG_QUALITY} "
              f"{' + '.join(str(n // 1000) for n in ours)} = {sum(ours) / 1000:.0f}   "
              f"product path {' + '.join(str(n // 1000) for n in theirs)} = "
              f"{sum(theirs) / 1000:.0f}")
    print("\ndrawing tags on one 1024 px image, Pillow")
    scene = make_trial(args.seed, "colour", 1, 4, False).now
    from PIL import Image

    base = draw_display(scene.stimulus, DISPLAYS[1]).resize((1024, 576), Image.Resampling.LANCZOS)
    jpeg = _jpeg(base)
    _measure("re-encode alone", lambda: _jpeg(base), args.repeats)
    _measure("decode a JPEG", lambda: Image.open(io.BytesIO(jpeg)).load(), args.repeats)
    for count in (40, 200):
        spots = [(20 + i % 20 * 48, 60 + i // 20 * 24) for i in range(count)]
        numbers = list(range(100, 100 + count))

        def once(spots: list[tuple[int, int]] = spots, numbers: list[int] = numbers) -> list[bytes]:
            image = base.copy()
            draw_marks(image, spots, numbers)
            return [_jpeg(image)]

        _measure(f"{count} tags and re-encode", once, args.repeats)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("a", "b", "c", "c-serial", "c-local"), default="b")
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--request", choices=(*REQUESTS, "dup"), default="colour",
                        help="dup is for part c")
    parser.add_argument("--trials", type=int, default=9, help="a multiple of 3")
    parser.add_argument("--first-trial", type=int, default=1)
    parser.add_argument("--arms", default="", help="comma separated")
    parser.add_argument("--crowd", type=int, default=70, help="total tool declarations")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--media-resolution", choices=("", "low", "medium", "high"), default="")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=None, help="append each run as JSONL")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--report", type=Path, nargs="+", help="re-tabulate JSONL and stop")
    parser.add_argument("--density", type=int, choices=(4, 40, 80), default=4,
                        help="part c: controls on each display")
    parser.add_argument("--histories", default="fresh,stale", help="part c")
    parser.add_argument("--modes", default="plain", help=f"part c: of {', '.join(C_MODES)}")
    parser.add_argument("--recover", choices=("one", "all"), default="one", help="part c")
    args = parser.parse_args()
    if args.report:
        rows = [json.loads(line) for path in args.report
                for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for tabulate, key in ((report_serial, "clicks"), (report_c, "history"), (report, "arm")):
            if some := [row for row in rows if key in row]:
                tabulate(some)
            rows = [row for row in rows if key not in row]
        return 0
    if args.part in ("b", "c-local"):
        return part_b(args) if args.part == "b" else part_c_local(args)
    if args.part == "a" and args.request == "dup":
        parser.error("--request dup is for part c")
    run = {"a": part_a, "c": part_c, "c-serial": part_serial}[args.part]
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())

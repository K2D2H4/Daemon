"""Three displays, one live voice model: which way of showing them is accurate and
fast, and how fast can this Mac capture them?

    python3 -m evals.voice_multi_display_spike --env ~/Daemon/.env --part a \\
        --out /tmp/multi.jsonl
    python3 -m evals.voice_multi_display_spike --env ~/Daemon/.env --part a \\
        --request label --trials 6 --out /tmp/multi.jsonl
    python3 -m evals.voice_multi_display_spike --part b
    python3 -m evals.voice_multi_display_spike --report /tmp/multi.jsonl

**What it found (2026-12-29, `gemini-live-1`, API key, 357 sessions, 0 errors).** The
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

Not measured: real screens (their JPEGs are about five times these in bytes), more than
one earlier set, sending only the display that changed, requests shorter than 2.3 s, or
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
from collections.abc import Callable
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
    if arm.layout in ("each", "focus"):
        step = parameters["properties"]["steps"]["items"]["properties"]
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
            return message

    note = NOTE.format(layout=LAYOUTS[arm.layout])
    return Watched(
        api_key=os.environ["GEMINI_API_KEY"].strip(),
        model=args.model,
        system_instruction=f"{PERSONA}\n\n{TOOL_CONTRACT}{note}",
        tools=tool_specs(arm, args.crowd),
        **_vad(),
    )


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

    async def microphone() -> None:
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

    first_audio: float | None = None
    call_at: float | None = None
    said: list[str] = []
    heard: list[str] = []
    tasks: list[asyncio.Task[None]] = []
    try:
        async with session:
            tasks.append(asyncio.create_task(camera()))
            await asyncio.sleep(WARMUP_S)
            tasks.append(asyncio.create_task(microphone()))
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
            # The token count follows `turnComplete` in a message of its own.
            if not usage and not session.ended:
                try:
                    async with asyncio.timeout(USAGE_WAIT_S):
                        while not usage and not session.ended:
                            async for _event in session.receive():
                                pass
                except TimeoutError:
                    pass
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
    for entry in usage:
        for detail in entry.get("promptTokensDetails") or []:
            if detail.get("modality") in ("IMAGE", "VIDEO"):
                run.image_tokens = max(run.image_tokens or 0, detail.get("tokenCount") or 0)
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("a", "b"), default="b")
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--request", choices=tuple(REQUESTS), default="colour")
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
    args = parser.parse_args()
    if args.report:
        report([json.loads(line) for path in args.report
                for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])
        return 0
    return part_b(args) if args.part == "b" else asyncio.run(part_a(args))


if __name__ == "__main__":
    sys.exit(main())

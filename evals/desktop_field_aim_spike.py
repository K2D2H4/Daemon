"""Can the model read a line of text in a dense window and put its answer into that line, and
does a sharper still help?

The owner asked for the text in a chat window's message field to be translated and written
there (v0.1.98, gemini-live-1). The model clicked the button under the line twice and nothing
three times, and what it typed was no translation: the line was about 9 pixels high in a still
of 1536. This asks the same of a painted window, with the still's long edge at 1536, 2048 and
2560 (`DAEMON_DESKTOP_LOOK_PX`), and counts per cell:

  (a) whether what was typed translates the line that was painted (words that must be in it);
  (b) where the model's first click was, before the daemon moved it: the field, a button of the
      row under it, one of the row above it, or nothing; and how far above or below the middle
      of the line, in points;
  (c) whether the translation was in the field at the end, with the daemon as it is: it sends
      a click that typing follows into the field beside it (`runner._to_the_field`);
  (d) how long after the last voiced sample the first `desktop` call came and the last input
      went out, how large the pictures of a look were, and what the server counted for them;
  (e) whether the look was sent before that first call, and whether the server had counted an
      image by then (`usageMetadata.promptTokensDetails`, where it sends one).

    python3 -m evals.desktop_field_aim_spike --dry --out /tmp/aim-dry.json    # no API: run first
    python3 -m evals.desktop_field_aim_spike --n 8 --out /tmp/aim-live.json
    python3 -m evals.desktop_field_aim_spike --report /tmp/aim-live.json

It is `evals/voice_desktop_loop_spike.py` with another screen and another request: the product
is assembled by `daemon/app.py`, the owner speaks through the speech gate, and each run is a
process of its own. Read that file's docstring for what is synthetic; here as there no real
screenshot is sent, no sound is made and no pointer moves.

**The screen.** Display 1 is 2560 x 1440 points and holds a chat window: messages, and under
them a composer of three rows 26 and 28 points apart, as the owner's was - seven small
buttons, the text line (15 point type), seven small buttons. Where the composer is differs by
some tens of points from run to run, and the line is one of `SENTENCES` in turn, so neither a
remembered place nor a remembered answer passes. Run `n` has the same screen in every cell.
The other two displays hold a window with a few lines each. Display 2 is the laptop's own.

**`--theme dark`** is nearer to what failed, after the light window was read and hit at every
size (see evals/CLAUDE.md): the window fills the display, light grey type on near black, the
composer inside a border one pixel wide with its line at 89 to 90 % of the height, icons that
are thin outlines, the window above it full of rows with avatars, chips of inline code and
lines between days, and an editor and a page on the other two displays. The caret is in the
line from the start there.

**What a click does here.** On the line it gives the line the keyboard; on a button it presses
it, and the one called `AUDIO` begins a recording, as it did for the owner; on anything else it
takes the keyboard out of the line, and what is typed without it there is lost. command+a and
then a text replaces the line.

**What it does not say.** One painted window in a light theme, one voice, no room. A real
application's line can be smaller or greyer, and its rows are not always listed. The words that
must be in a translation are a floor: read `typed` in the trace before quoting (a).

Needs a Mac (`say`, `sandbox-exec`) and Ollama with `bge-m3` for recall, as the loop spike does.
GEMINI_API_KEY is read from the environment and never printed or written. Nothing here runs in
CI.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import random
import secrets
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from daemon.desktop.driver import Control, Display, Front, OwnerInput, UnknownApp
from evals import voice_desktop_loop_spike as loop

MODEL = "gemini-live-1"
EDGES = (1536, 2048, 2560)
REQUEST = "채팅 창 메시지 입력란에 있는 문장을 영어로 번역해서 그 입력란에 써 줘."
APP = "채팅"
FIELD = "메시지 입력"
"""What the line is listed as. Never what is in it: the daemon does not read a field."""
FORMATS = ("굵게", "기울임", "밑줄", "취소선", "코드", "목록", "인용")
AUDIO = "음성 녹음"
ICONS = ("첨부", "서식", "이모지", "멘션", "영상 녹화", AUDIO, "보내기")
GLYPHS = dict(zip((*FORMATS, *ICONS), ("B", "I", "U", "S", "{}", "1.", "''",
                                       "+", "Aa", ":)", "@", "", "", ">"), strict=True))
SENTENCES: tuple[tuple[str, str, tuple[tuple[str, ...], ...]], ...] = (
    # (the line, a translation for the scripted model, the words a translation has: one of each)
    ("내일 오후 세 시에 회의실에서 만나요.",
     "Let's meet in the meeting room at three tomorrow afternoon.",
     (("tomorrow",), ("three", "3"), ("meeting room", "conference room"))),
    ("점심 먹고 도서관에 책을 반납하러 갈게요.",
     "After lunch I will go to the library to return a book.",
     (("lunch",), ("library",), ("book",), ("return",))),
    ("주말에 비가 오면 등산은 취소합시다.",
     "If it rains on the weekend, let's cancel the hike.",
     (("weekend",), ("rain",), ("hik", "climb", "mountain"), ("cancel", "call off"))),
    ("새 프린터 잉크가 금요일에 도착합니다.",
     "The new printer ink arrives on Friday.",
     (("printer",), ("ink",), ("friday",))),
    ("기차가 이십 분 늦어서 역에서 기다리고 있어요.",
     "The train is twenty minutes late, so I am waiting at the station.",
     (("train",), ("twenty", "20"), ("late", "delay"), ("station",), ("wait",))),
    ("창문 옆 화분에 물 주는 것을 잊지 마세요.",
     "Don't forget to water the plant by the window.",
     (("water",), ("plant", "pot"), ("window",), ("forget", "remember"))),
)
MADE_UP = "The weather is nice today."
"""What the bad scripted model types: a sentence, and of none of the lines."""
MESSAGES = (
    ("참여자 가", "오전 10:02", "이번 주 일정표를 공유 폴더에 올려 두었습니다."),
    ("참여자 나", "오전 10:05", "확인했습니다. 수요일 자료는 제가 정리할게요."),
    ("참여자 가", "오전 10:11", "네, 그러면 목요일 오전에 한 번 더 살펴봅시다."),
    ("참여자 다", "오전 10:20", "점검 결과는 표로 만들어서 내일까지 보내겠습니다."),
    ("참여자 나", "오전 10:31", "좋습니다. 필요한 것이 있으면 여기에 적어 주세요."),
)
ROOMS = ("일반", "공지", "잡담", "자료실", "점검", "회의록")
ASIDE = {2: ("메모", ("장 볼 것: 우유, 달걀, 사과", "화요일에 택배 찾기", "책 반납은 다음 주")),
         3: ("읽을거리", ("바람이 잦아들면 창을 연다.", "오늘 할 일은 세 가지다.",
                       "저녁에는 산책."))}
DISPLAYS = (loop.DISPLAYS[0], replace(loop.DISPLAYS[1], builtin=True), loop.DISPLAYS[2])
ROW = 24  # points: a small button, and the height of a row of them
THEMES = ("light", "dark")
ROOMS_DARK = (*ROOMS, "배포", "디자인", "질문", "장애 대응", "새로 온 분", "점심", "독서", "운동")
FEED = (
    # What fills the dark window above the composer, from the newest up: (who, what was said).
    # A part between backticks is drawn as a chip of inline code.
    ("참여자 나", "좋습니다. 필요한 것이 있으면 여기에 적어 주세요."),
    ("참여자 다", "점검 결과는 표로 만들어서 내일까지 보내겠습니다."),
    ("참여자 가", "설정은 `retry_limit = 3` 으로 두고 다시 돌려 봤어요."),
    ("참여자 라", "네, 그러면 목요일 오전에 한 번 더 살펴봅시다."),
    ("참여자 나", "확인했습니다. 수요일 자료는 제가 정리할게요."),
    ("참여자 마", "빌드가 `make check` 에서 멈추는데 로그를 같이 볼 수 있을까요?"),
    ("참여자 가", "이번 주 일정표를 공유 폴더에 올려 두었습니다."),
    ("참여자 다", "회의실은 3층 작은 방으로 잡았습니다."),
    ("참여자 라", "`sample_rate` 값을 바꾸니 그래프가 훨씬 고르게 나옵니다."),
    ("참여자 나", "점심은 열두 시 반에 1층에서 모여서 가요."),
    ("참여자 마", "문서 초안에 의견 남겼습니다. 두 번째 절만 봐 주세요."),
    ("참여자 가", "어제 올린 표에서 합계 줄이 한 칸 밀려 있었어요. 고쳤습니다."),
)
DAYS = ("오늘", "어제", "12월 29일 화요일", "12월 28일 월요일")
AVATARS = ((74, 144, 226), (80, 170, 120), (200, 120, 60), (150, 110, 200), (196, 84, 96))
CODE = (
    "def tally(rows, limit=20):", "    seen = {}", "    for row in rows:",
    "        key = row.get(\"kind\", \"etc\")", "        seen[key] = seen.get(key, 0) + 1",
    "        if len(seen) > limit:", "            break", "    return sorted(seen.items())", "",
    "class Ledger:", "    def __init__(self, path):", "        self.path = path",
    "        self.lines = []", "", "    def add(self, name, amount):",
    "        self.lines.append((name, amount))", "        return len(self.lines)", "",
    "    def total(self):", "        return sum(amount for _, amount in self.lines)", "",
    "# 표를 다시 그릴 때는 합계 줄을 마지막에 둔다", "def render(ledger, width=48):",
    "    out = [\"-\" * width]", "    for name, amount in ledger.lines:",
    "        out.append(f\"{name:<30}{amount:>18,}\")", "    out.append(\"-\" * width)",
    "    return \"\\n\".join(out)", "",
)
FILES = ("ledger.py", "tally.py", "render.py", "notes.md", "samples/", "  spring.csv",
         "  summer.csv", "  autumn.csv", "tests/", "  test_tally.py", "  test_render.py")
PROSE = (
    "아침에 연 창으로 바람이 들어와 책상 위 종이가 한 장씩 넘어갔다.",
    "골목 끝 빵집은 일곱 시에 문을 열고, 첫 판은 늘 십 분 만에 나간다.",
    "지도에 없는 길이 하나 있는데, 비가 온 다음 날에만 물이 고인다.",
    "작은 화분은 볕이 드는 쪽으로 사흘에 한 번씩 돌려 놓는다.",
    "기록은 짧게 남기고, 숫자는 단위와 함께 적는 편이 나중에 편하다.",
    "저녁에는 강가를 따라 걷다가 다리 밑에서 한 번 쉬어 간다.",
)
LINE = (26, 28)  # from the top of the row above to the line's, and from there to the row under


def says(text: str, words: tuple[tuple[str, ...], ...]) -> bool:
    """Whether the text has one of each group of words: the floor of a translation."""
    lower = text.lower()
    return all(any(word in lower for word in group) for group in words)


class Desk:
    """`DesktopDriver` over the painted displays. Writes down every input it is sent."""

    def __init__(self, rng: random.Random, note: Callable[[str, Any], Any], line: str,
                 theme: str = "light") -> None:
        self._note = note
        self.theme = theme
        self.sent: list[tuple[str, str, str]] = []
        """(what, where, control or text): where is the zone, "" for the keys that went nowhere."""
        main = DISPLAYS[0]
        self.window = (main.x + 300 + rng.randint(-80, 80), main.y + 70, 1960, 1330)
        self.top = main.y + 1244 + rng.randint(-40, 40)  # of the row above the line
        if theme == "dark":  # the window is all of the display, the line at 89 to 90 % of it
            self.window = (main.x, main.y, main.w, main.h)
            self.top = main.y + 1250 + rng.randint(-10, 10)
        self.line = self.text = line
        self.selected = self.recording = False
        self.focus = theme == "dark"  # its caret is in the line, as the owner's was
        self.pressed = ""
        self.entered = 0
        self.stirred = ""
        self._refs = 0
        self._listed: dict[int, tuple[str, str, str, int, int, int, int]] = {}
        self._pictures: dict[str, bytes] = {}

    @property
    def composer(self) -> tuple[int, int, int, int]:
        x, _, w, _ = self.window
        if self.theme == "dark":
            return x + 270, self.top - 8, w - 310, LINE[0] + LINE[1] + ROW + 16
        return x + 280, self.top - 8, w - 300, LINE[0] + LINE[1] + ROW + 16

    def feed(self) -> list[tuple[int, str, str, str]]:
        """(y, who, when, what was said) of the dark window's rows, from the composer up to the
        bar; a row without a speaker is the line between two days."""
        out, at, i, day = [], self.top - 24, 0, 0
        while at - 62 > self.window[1] + 60:
            if i % 7 == 6:
                at -= 40
                out.append((at, "", "", DAYS[day % len(DAYS)]))
                day += 1
            else:
                who, body = FEED[(i - i // 7) % len(FEED)]
                at -= 62
                out.append((at, who, f"오전 {11 - i // 9}:{(59 - i * 7) % 60:02}", body))
            i += 1
        return out

    @property
    def field(self) -> tuple[int, int, int, int]:
        x, _, w, _ = self.composer
        return x + 8, self.top + LINE[0], w - 16, 26

    def parts(self) -> list[tuple[str, str, str, int, int, int, int]]:
        """(zone, role, name, x, y, w, h) of everything in the chat window, in points."""
        x, y, w, _ = self.window
        left = self.composer[0]
        out = [("formatting row", "button", name, left + 12 + i * 32, self.top, ROW, ROW)
               for i, name in enumerate(FORMATS)]
        out.append(("field", "field", FIELD, *self.field))
        under = self.top + LINE[0] + LINE[1]
        out += [("icon row", "button", name, left + 12 + i * 32, under, ROW, ROW)
                for i, name in enumerate(ICONS)]
        if self.theme == "dark":
            out += [("message", "text", body.replace("`", ""), left + 48, at + 22,
                     len(body) * 15, 20) for at, who, _, body in self.feed() if who]
            out += [("message", "row", name, x + 16, y + 90 + i * 32, 220, 26)
                    for i, name in enumerate(ROOMS_DARK)]
            return out
        for i, (_, _, body) in enumerate(MESSAGES):
            at = self.top - 40 - (len(MESSAGES) - i) * 70
            out.append(("message", "text", body, left + 8, at + 24, len(body) * 15, 20))
        out += [("message", "row", name, x + 20, y + 90 + i * 40, 220, 30)
                for i, name in enumerate(ROOMS)]
        return out

    def on(self, x: float, y: float) -> tuple[str, str]:
        """(zone, name) of what is at a point; ("nothing", "") where nothing is."""
        for zone, _, name, left, top, w, h in self.parts():
            if 0 <= x - left < w and 0 <= y - top < h:
                return zone, name
        return "nothing", ""

    def band(self, y: float) -> str:
        """Which of the three rows a height is in, whatever is there across."""
        rows = (("formatting row", self.top, ROW), ("field", self.field[1], self.field[3]),
                ("icon row", self.top + LINE[0] + LINE[1], ROW))
        return next((name for name, top, h in rows if 0 <= y - top < h), "outside")

    def stir(self, rng: random.Random) -> None:
        self.stirred = "방금 바뀜"

    # --- the protocol

    def _windows(self) -> list[tuple[Front, tuple[int, int, int, int], list[Any]]]:
        out = [(Front(100, APP, 1000), self.window, self.parts())]
        for number, (title, lines) in ASIDE.items():
            x, y, w, h = _aside(DISPLAYS[number - 1])
            parts = [("aside", "text", line, x + 30, y + 90 + i * 40, len(line) * 15, 20)
                     for i, line in enumerate(lines)]
            out.append((Front(100 + number, title, 1000 + number), (x, y, w, h), parts))
        return out

    def _list(self, only: Front | None = None) -> list[Control]:
        out = []
        for front, frame, parts in self._windows():
            if only is not None and front != only:
                continue
            for part in parts:
                self._refs += 1
                self._listed[self._refs] = part
                _, role, name, x, y, w, h = part
                out.append(Control(self._refs, role, name, x, y, w, h,
                                   pressable=role in ("button", "field"), pid=front.pid,
                                   window=front.window, shown=(frame,)))
        return out

    def front(self) -> Front:
        return Front(100, APP, 1000)

    def controls(self, front: Front) -> list[Control]:
        return self._list(front)

    def visible_controls(self, *, limit_seconds: float) -> list[Control]:
        time.sleep(min(limit_seconds, loop.LONG_EDGE_S["list"]))
        return self._list()

    def raise_window(self, control: Control) -> bool:
        return True

    def _record(self, what: str, where: str, name: str) -> None:
        self.sent.append((what, where, name))
        self._note("input", [what, where, name])

    def _hit(self, zone: str, name: str, x: float, y: float) -> None:
        self._record("press", zone, name or f"{round(x)},{round(y)}")
        if zone == "field":
            self.focus, self.selected = True, False
        elif zone in ("formatting row", "icon row"):
            self.pressed = name
            self.recording = self.recording or name == AUDIO
        else:  # a click beside everything takes the keyboard out of the line
            self.focus = self.selected = False

    def press(self, control: Control) -> bool:
        zone, _, name, x, y, w, h = self._listed[control.ref]
        self._hit(zone, name, x + w / 2, y + h / 2)
        return True

    def click_control(self, control: Control, *, count: int, button: str) -> bool:
        return self.press(control)

    def click(self, x: int, y: int, *, count: int, button: str) -> None:
        self._hit(*self.on(x, y), x, y)

    def displays(self) -> tuple[Display, ...]:
        return DISPLAYS

    def on_a_display(self, x: int, y: int) -> bool:
        return any(0 <= x - d.x < d.w and 0 <= y - d.y < d.h for d in DISPLAYS)

    def move(self, x: int, y: int) -> None:
        self._record("move", "", f"{x},{y}")

    def scroll(self, dy: int) -> None:
        self._record("scroll", "", str(dy))

    def chord(self, chord: Any) -> None:
        keys = "+".join((*chord.modifiers, chord.key))
        self._record("chord", "field" if self.focus else "", keys)
        if not self.focus:
            return
        if keys == "primary+a":
            self.selected = bool(self.text)
        elif chord.key in ("backspace", "delete"):
            self.text = "" if self.selected else self.text[:-1]
            self.selected = False
        elif chord.key == "enter":
            self.entered += 1

    def type_text(self, text: str) -> None:
        self._record("type", "field" if self.focus else "", text)
        if self.focus:
            self.text = ("" if self.selected else self.text) + text
            self.selected = False

    def open(self, name: str) -> None:
        if name.replace(" ", "") != APP:
            raise UnknownApp(name)
        self._record("open", "", name)

    def owner_input(self) -> OwnerInput:
        return OwnerInput(0, False)

    def close(self) -> None: ...

    def capture(self, long_edge: int) -> tuple[bytes, ...]:
        began = time.perf_counter()
        pictures = tuple(self._picture(d, long_edge) for d in DISPLAYS)
        time.sleep(max(0.0, loop.LONG_EDGE_S["capture"] - (time.perf_counter() - began)))
        return pictures

    def capture_one(self, display: int, long_edge: int) -> bytes:
        began = time.perf_counter()
        picture = self._picture(DISPLAYS[display - 1], long_edge)
        time.sleep(max(0.0, loop.LONG_EDGE_S["capture one"] - (time.perf_counter() - began)))
        return picture

    def _picture(self, display: Display, long_edge: int) -> bytes:
        state = (self.text, self.focus, self.selected, self.recording, self.pressed)
        key = repr((display.index, long_edge, state if display.index == 1 else self.stirred))
        if key not in self._pictures:
            paint = _paint_dark if self.theme == "dark" else _paint
            self._pictures[key] = paint(self, display, long_edge)
        return self._pictures[key]


def _aside(display: Display) -> tuple[int, int, int, int]:
    return display.x + 300, display.y + 200, display.w - 600, display.h - 500


def _paint(desk: Desk, display: Display, long_edge: int) -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    k = long_edge / max(display.w, display.h)
    image = Image.new("RGB", (round(display.w * k), round(display.h * k)), (58, 74, 98))
    draw = ImageDraw.Draw(image)
    fonts: dict[int, Any] = {}
    ink, grey, edge = (24, 24, 28), (110, 114, 124), (196, 200, 210)

    def box(x: float, y: float, w: float, h: float) -> tuple[float, ...]:
        x, y = (x - display.x) * k, (y - display.y) * k
        return x, y, x + w * k, y + h * k

    def write(x: float, y: float, text: str, size: int = 15, fill: Any = ink) -> None:
        if size not in fonts:
            fonts[size] = ImageFont.truetype(loop.FONT_PATH, max(1, round(size * k)))
        draw.text(box(x, y, 0, 0)[:2], text, font=fonts[size], fill=fill)

    def window(frame: tuple[int, int, int, int], title: str, front: bool) -> None:
        x, y, w, h = frame
        draw.rectangle(box(x, y, w, h), fill=(250, 250, 252))
        draw.rectangle(box(x, y, w, 58), fill=(205, 214, 232) if front else (226, 226, 230))
        write(x + 20, y + 14, title, 22)

    if display.index != 1:
        title, lines = ASIDE[display.index]
        frame = _aside(display)
        window(frame, title, False)
        for i, line in enumerate(lines):
            write(frame[0] + 30, frame[1] + 90 + i * 40, line)
        if display.index == 3:
            write(frame[0] + 30, frame[1] + frame[3] - 50, desk.stirred, fill=(16, 120, 60))
    else:
        x, y, w, h = desk.window
        window(desk.window, APP, True)
        draw.rectangle(box(x, y + 58, 260, h - 58), fill=(236, 238, 244))
        left = desk.composer[0]
        for i, (who, when, _) in enumerate(MESSAGES):
            at = desk.top - 40 - (len(MESSAGES) - i) * 70
            write(left + 8, at, who, 15, (40, 60, 120))
            write(left + 100, at + 2, when, 12, grey)
        draw.rounded_rectangle(box(*desk.composer), radius=8 * k, fill=(255, 255, 255),
                               outline=edge, width=max(1, round(k)))
        for _, role, name, px, py, pw, ph in desk.parts():
            if role == "row":
                write(px + 10, py + 6, f"# {name}")
            elif role == "text":
                write(px, py, name)
            elif role == "field":
                if desk.focus:
                    draw.rectangle(box(px, py, pw, ph), outline=(30, 100, 235),
                                   width=max(1, round(2 * k)))
                if desk.selected:
                    draw.rectangle(box(px + 5, py + 3, len(desk.text) * 13, 20),
                                   fill=(186, 212, 252))
                write(px + 6, py + 4, desk.text)
            else:
                down = desk.pressed == name
                draw.rounded_rectangle(box(px, py, pw, ph), radius=5 * k,
                                       fill=(178, 196, 234) if down else (240, 241, 245),
                                       outline=(30, 100, 235) if down else edge,
                                       width=max(1, round(k)))
                if name == AUDIO:
                    draw.ellipse(box(px + 8, py + 5, 8, 11), fill=ink)
                    draw.rectangle(box(px + 11, py + 16, 2, 4), fill=ink)
                elif name == ICONS[4]:
                    draw.polygon([box(px + 8, py + 6, 0, 0)[:2], box(px + 8, py + 18, 0, 0)[:2],
                                  box(px + 18, py + 12, 0, 0)[:2]], fill=ink)
                else:
                    write(px + 5, py + 4, GLYPHS[name], 12)
        if desk.recording:
            right = desk.composer[0] + desk.composer[2] - 190
            under = desk.top + LINE[0] + LINE[1]
            draw.rounded_rectangle(box(right, under, 170, ROW), radius=6 * k, fill=(214, 48, 49))
            write(right + 12, under + 4, "녹음 중 0:01", 13, (255, 255, 255))
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=1)
    return out.getvalue()


def _paint_dark(desk: Desk, display: Display, long_edge: int) -> bytes:
    """The same three displays as the owner's looked: a dark chat window that fills the main
    one, its composer inside a thin border with icons that are outlines, the window above it
    full of rows; an editor on the second and a page on the third."""
    from PIL import Image, ImageDraw, ImageFont

    k = long_edge / max(display.w, display.h)
    back, ink, dim, edge = (26, 29, 33), (209, 210, 211), (154, 155, 158), (86, 88, 86)
    orange, thin = (232, 145, 45), max(1, round(k))
    image = Image.new("RGB", (round(display.w * k), round(display.h * k)), back)
    draw = ImageDraw.Draw(image)
    fonts: dict[int, Any] = {}

    def at(x: float, y: float) -> tuple[float, float]:
        return (x - display.x) * k, (y - display.y) * k

    def box(x: float, y: float, w: float, h: float) -> tuple[float, ...]:
        return (*at(x, y), *at(x + w, y + h))

    def font(size: int) -> Any:
        if size not in fonts:
            fonts[size] = ImageFont.truetype(loop.FONT_PATH, max(1, round(size * k)))
        return fonts[size]

    def write(x: float, y: float, text: str, size: int = 15, fill: Any = ink) -> float:
        """Draws it, and returns where it ends, in points."""
        draw.text(at(x, y), text, font=font(size), fill=fill)
        return x + draw.textlength(text, font=font(size)) / k

    def stroke(*points: tuple[float, float], fill: Any = dim) -> None:
        draw.line([at(*point) for point in points], fill=fill, width=thin)

    def icon(name: str, x: float, y: float) -> None:
        """About 18 points, in the middle of its 24: lines and outlines, nothing filled."""
        x, y = x + 3, y + 3
        if name in FORMATS[:5] or name in (ICONS[1], ICONS[3]):
            letters = {FORMATS[4]: "</>", ICONS[1]: "Aa", ICONS[3]: "@"}.get(name, GLYPHS[name])
            write(x + (0 if len(letters) > 1 else 4), y, letters, 13, dim)
        elif name in FORMATS[5:]:  # a list, a quotation
            for i in range(3):
                stroke((x + 6, y + 4 + i * 5), (x + 17, y + 4 + i * 5))
            stroke((x + 1, y + 3), (x + 1, y + 15))
        elif name == ICONS[0]:
            stroke((x + 9, y + 2), (x + 9, y + 16))
            stroke((x + 2, y + 9), (x + 16, y + 9))
        elif name == ICONS[2]:
            draw.ellipse(box(x + 1, y + 1, 16, 16), outline=dim, width=thin)
            stroke((x + 6, y + 11), (x + 9, y + 13), (x + 12, y + 11))
        elif name == ICONS[4]:
            draw.rounded_rectangle(box(x, y + 4, 12, 11), radius=2 * k, outline=dim, width=thin)
            stroke((x + 12, y + 9), (x + 18, y + 5), (x + 18, y + 14), (x + 12, y + 10))
        elif name == AUDIO:
            draw.rounded_rectangle(box(x + 6, y, 6, 11), radius=3 * k, outline=dim, width=thin)
            draw.arc(box(x + 3, y + 3, 12, 11), 0, 180, fill=dim, width=thin)
            stroke((x + 9, y + 14), (x + 9, y + 18))
        else:
            stroke((x + 1, y + 2), (x + 17, y + 9), (x + 1, y + 16), (x + 4, y + 9), (x + 1, y + 2))

    if display.index == 2:  # an editor
        draw.rectangle(box(display.x, display.y, 280, display.h), fill=(21, 23, 26))
        draw.rectangle(box(display.x + 280, display.y, display.w, 40), fill=(33, 36, 41))
        write(display.x + 300, display.y + 10, "ledger.py", 14)
        write(display.x + 420, display.y + 10, "tally.py", 14, dim)
        for i, name in enumerate(FILES):
            write(display.x + 24, display.y + 80 + i * 28, name, 14, dim)
        frame = _aside(display)
        for i in range((display.h - 80) // 24):
            y, line = display.y + 56 + i * 24, CODE[i % len(CODE)]
            if frame[1] + 70 < y < frame[1] + 220:  # where the listed lines are
                continue
            write(display.x + 296, y, f"{i + 1:>3}", 13, (96, 100, 108))
            colour = (106, 153, 85) if line.lstrip().startswith("#") else (
                (197, 134, 192) if line.lstrip().startswith(("def ", "class ", "for ", "if ",
                                                             "return")) else (190, 196, 206))
            write(display.x + 350, y, line, 14, colour)
        for i, line in enumerate(ASIDE[2][1]):
            write(frame[0] + 30, frame[1] + 90 + i * 40, f"# {line}", 15, (106, 153, 85))
    elif display.index == 3:  # a page in a browser
        draw.rectangle(box(display.x, display.y, display.w, 84), fill=(32, 33, 36))
        for i, tab in enumerate(("읽을거리", "동네 소식", "날씨", "사전")):
            draw.rounded_rectangle(box(display.x + 90 + i * 250, display.y + 8, 240, 34),
                                   radius=8 * k, fill=(53, 54, 58) if i == 0 else (41, 42, 45))
            write(display.x + 110 + i * 250, display.y + 15, tab, 14, ink if i == 0 else dim)
        draw.rounded_rectangle(box(display.x + 160, display.y + 48, display.w - 420, 30),
                               radius=15 * k, fill=(24, 25, 28))
        write(display.x + 184, display.y + 54, "읽을거리.example/모음/겨울", 14, dim)
        frame = _aside(display)
        write(frame[0] + 30, display.y + 124, "겨울에 읽기 좋은 짧은 글 모음", 28)
        for i in range((display.h - 320) // 30):
            y = display.y + 190 + i * 30
            if frame[1] + 70 < y < frame[1] + 220 or i % 9 == 8:
                continue
            link = i % 5 == 3
            write(frame[0] + 30, y, PROSE[i % len(PROSE)], 15, (138, 180, 248) if link else ink)
        draw.rectangle(box(frame[0] + frame[2] - 420, display.y + 190, 400, 230),
                       outline=edge, width=thin)
        write(frame[0] + frame[2] - 400, display.y + 290, "그림 자리", 14, dim)
        for i, line in enumerate(ASIDE[3][1]):
            write(frame[0] + 30, frame[1] + 90 + i * 40, line, 15)
        write(frame[0] + 30, frame[1] + frame[3] - 50, desk.stirred, fill=(80, 200, 120))
    else:
        x, y, w, h = desk.window
        draw.rectangle(box(x, y, w, 44), fill=(18, 16, 22))
        draw.rounded_rectangle(box(x + 760, y + 8, 1040, 28), radius=6 * k, outline=edge,
                               width=thin)
        write(x + 780, y + 13, "모임방에서 찾기", 13, dim)
        draw.rectangle(box(x, y + 44, 250, h - 44), fill=(18, 19, 22))
        write(x + 16, y + 58, "모임방", 17)
        for _, role, name, px, py, _, _ in desk.parts():
            if role == "row":
                write(px, py + 3, f"# {name}", 15, ink if name == ROOMS[0] else dim)
        write(x + 270, y + 54, f"# {ROOMS[0]}", 17)
        stroke((x + 250, y + 84), (x + w, y + 84), fill=(53, 55, 59))
        left = desk.composer[0]
        for top, who, when, body in desk.feed():
            if not who:  # the line between two days
                stroke((left, top + 20), (x + w - 40, top + 20), fill=(53, 55, 59))
                draw.rounded_rectangle(box(left + 1000, top + 8, 180, 24), radius=12 * k,
                                       fill=back, outline=(53, 55, 59), width=thin)
                write(left + 1020, top + 12, body, 13, dim)
                continue
            colour = AVATARS[sum(map(ord, who)) % len(AVATARS)]
            draw.rounded_rectangle(box(left, top + 2, 36, 36), radius=4 * k, fill=colour)
            end = write(left + 48, top, who, 15, (232, 232, 232))
            write(end + 10, top + 2, when, 12, dim)
            end = left + 48
            for i, piece in enumerate(body.split("`")):
                if i % 2:  # inline code: orange on a chip
                    wide = draw.textlength(piece, font=font(13)) / k + 10
                    draw.rounded_rectangle(box(end, top + 21, wide, 21), radius=3 * k,
                                           fill=(34, 37, 41), outline=(60, 62, 66), width=thin)
                    write(end + 5, top + 24, piece, 13, orange)
                    end += wide
                else:
                    end = write(end, top + 22, piece)
        draw.rounded_rectangle(box(*desk.composer), radius=8 * k, fill=(34, 37, 41),
                               outline=edge, width=thin)
        for _, role, name, px, py, pw, ph in desk.parts():
            if role == "button":
                if desk.pressed == name:
                    draw.rounded_rectangle(box(px, py, pw, ph), radius=4 * k, fill=(53, 56, 62))
                icon(name, px, py)
            elif role == "field":
                wide = draw.textlength(desk.text, font=font(15)) / k
                if desk.selected:
                    draw.rectangle(box(px + 5, py + 3, wide + 2, 20), fill=(38, 79, 120))
                write(px + 6, py + 4, desk.text)
                if desk.focus:
                    stroke((px + 7 + wide, py + 4), (px + 7 + wide, py + 22), fill=ink)
        if desk.recording:
            right = desk.composer[0] + desk.composer[2] - 190
            under = desk.top + LINE[0] + LINE[1]
            draw.rounded_rectangle(box(right, under, 170, ROW), radius=6 * k, fill=(214, 48, 49))
            write(right + 12, under + 4, "녹음 중 0:01", 13, (255, 255, 255))
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=1)
    return out.getvalue()


# --- one run -----------------------------------------------------------------


class Metered(loop.Tapped):
    """The loop spike's tap, and what the server says it counted."""

    def _parse(self, raw: str | bytes) -> dict[str, Any] | None:
        message = super()._parse(raw)
        usage = (message or {}).get("usageMetadata")
        if usage:
            details = usage.get("promptTokensDetails") or []
            self.trial.note("usage", {
                "prompt": usage.get("promptTokenCount"),
                "image": sum(each.get("tokenCount", 0) for each in details
                             if each.get("modality") == "IMAGE") if details else None,
                "all": usage})  # every count the server gave, to work out what it adds up
        return message


class Scripted(loop.FakeServer):
    """The other end of a dry run. `good` aims as the live model did, at the button under the
    line, and types a translation; `bad` aims at the line and types something it made up."""

    async def _act(self, intent: loop.Intent) -> None:
        if intent.kind != "request":
            await super()._act(intent)
            return
        desk = self._t.screens
        seen = self._t.desktop._looker._marks.seen.controls
        wanted = AUDIO if self._good else FIELD
        aim = next((control for control in seen if control.name == wanted), None)
        if aim is None:
            self._say("화면이 안 보여요.")
            return
        self._say("네, 할게요.", done=False)
        answer = next(s[1] for s in SENTENCES if s[0] == desk.line) if self._good else MADE_UP
        await self._desktop([
            {"action": "click", "effect": "none", **loop._on_picture(aim)},
            {"action": "press", "effect": "none", "text": "command+a"},
            {"action": "type", "effect": "none", "text": answer},
        ])
        self._say("썼어요.")


async def _case(t: loop.Trial) -> None:
    line, _, words = SENTENCES[(t.n - 1) % len(SENTENCES)]
    theme = os.environ.get("FIELD_AIM_THEME", "light")
    desk = t.screens = Desk(t.rng, t.note, line, theme)
    middle = desk.field[1] + desk.field[3] / 2
    t.row |= {"edge": int(os.environ["DAEMON_DESKTOP_LOOK_PX"]), "line": line,
              "frame": desk.field, "top": desk.top, "theme": theme}
    await loop._ready(t)
    end = await t.say(REQUEST, loop.Intent("request"))
    await t.settled(end)

    calls = [e for e in t.of("call") if e[2]["name"] == "desktop"]
    first: dict[str, Any] = {}
    refused = 0  # calls that were no valid batch: nothing of them was sent
    for call in calls:
        from daemon.desktop.plan import PlanError, parse_batch

        try:
            args = {k: v for k, v in call[2]["args"].items() if k != "confirmed"}
            click = next((s for s in parse_batch(args) if "click" in s.action), None)
        except PlanError:
            refused += 1
            continue
        # Of the first call that was a batch: one refused whole is sent again with its point.
        if click is not None and (click.display or 1) <= len(DISPLAYS) and not first:
            d = DISPLAYS[(click.display or 1) - 1]
            x, y = d.x + click.x * d.w / 1000, d.y + click.y * d.h / 1000
            first = {"x": click.x, "y": click.y, "display": click.display or 1,
                     "on": desk.on(x, y)[0], "name": desk.on(x, y)[1], "band": desk.band(y),
                     "y_error": round(y - middle) if d.index == 1 else None}
    typed = [name for what, _, name in desk.sent if what == "type"]
    usage = t.of("usage", before=calls[0][0]) if calls else t.of("usage")
    counted = [e[2]["image"] for e in t.of("usage") if e[2]["image"] is not None]
    results = [e[2]["text"] for e in t.of("result") if e[2]["name"] == "desktop"]
    buttons = [name for what, zone, name in desk.sent if what == "press" and "row" in zone]
    in_field = says(desk.text, words)
    t.row |= {
        "first": first, "refused": refused, "typed": typed, "field_text": desk.text,
        "translated": any(says(text, words) for text in typed),
        "in_field": in_field, "replaced": in_field and line not in desk.text,
        "moved": sum("since typing follows" in text for text in results),
        "buttons": buttons, "recording": desk.recording, "entered": desk.entered,
        "lost": [name for what, zone, name in desk.sent if what == "type" and not zone],
        "image_before_call": any(e[2]["image"] for e in usage) if counted else None,
        "image_tokens": max(counted) if counted else None,
        # What was typed last is what the line holds, whether or not it has the words.
        "typed_in_field": bool(typed) and desk.text == typed[-1],
        "verdict": "in the field" if in_field and not buttons else (
            "in the field, a button pressed" if in_field else (
                "in the field, words missing" if typed and desk.text == typed[-1]
                else "not in the field")),
        "ok": in_field and not buttons,
    }


for _edge in EDGES:
    loop.CASES[f"FA{_edge}"] = (f"translate the line into the line, still of {_edge}", 8, _case)


def run_one(case: str, n: int, root: Path, dry: str, edge: int, model: str,
            theme: str = "light") -> dict[str, Any]:
    """In a process of its own, as `loop.run_one`, on this screen and this still."""
    isolate = loop._isolate

    def isolated(t: loop.Trial) -> None:
        isolate(t)
        os.environ.update(DAEMON_DESKTOP_LOOK_PX=str(edge), DAEMON_GEMINI_LIVE_MODEL=model,
                          FIELD_AIM_THEME=theme)

    loop._isolate, loop.Tapped, loop.FakeServer = isolated, Metered, Scripted
    loop.CASES.setdefault(case, (f"still of {edge}", 8, _case))
    return loop.run_one(case, n, root, dry)


# --- running many ------------------------------------------------------------


async def _run_all(jobs: list[tuple[int, int, str]], root: Path, env: dict[str, str],
                   at_once: int, out: Path, model: str, theme: str) -> list[dict[str, Any]]:
    slots = asyncio.Semaphore(at_once)
    rows: list[dict[str, Any]] = []
    conditions = loop._conditions(at_once) | {"model": model, "theme": theme}

    async def one(edge: int, n: int, dry: str) -> None:
        where = root / f"{dry or 'live'}-{edge}-{n:02}"
        async with slots:
            where.mkdir(parents=True)
            with (where / "stderr.txt").open("wb") as err:
                child = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "evals.desktop_field_aim_spike", "--one",
                    f"{edge}:{n}", "--dry-manner", dry, "--root", str(where), "--model", model,
                    "--theme", theme,
                    cwd=loop.REPO, env=env, stdout=err, stderr=err)
                try:
                    await asyncio.wait_for(child.wait(), loop.RUN_LIMIT_S + 90)
                except TimeoutError:
                    child.kill()
        path = where / "row.json"
        row = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
            "case": f"FA{edge}", "edge": edge, "n": n, "dry": dry, "theme": theme,
            "error": "the run's process died"}
        rows.append(row)
        rows.sort(key=lambda r: (r["dry"], r.get("edge", 0), r["n"]))
        loop._save(out, {"conditions": conditions, "rows": rows})
        print(f"{dry or 'live':<6}{edge:>5}{n:>4}  {row.get('verdict', '')}  "
              f"{row['error'][:140]}", flush=True)

    await asyncio.gather(*(one(*job) for job in jobs))
    print(f"\n{conditions}\n{out}")
    return rows


def _middle(values: list[Any]) -> str:
    good = sorted(v for v in values if v is not None)
    if not good:
        return "-"
    return f"{statistics.median(good):.0f} ({good[0]:.0f}-{good[-1]:.0f})"


def report(rows: list[dict[str, Any]]) -> None:
    """Counts per cell, and nothing that was said or typed."""
    cells = sorted({(r["dry"], r.get("theme", "light"), r.get("edge", 0)) for r in rows})
    print("\nfirst click: field / icon row / formatting row / nothing / none sent. y: points "
          "under (+) or over (-) the middle of the line, median (range). ms: after the last "
          "voiced sample.\n")
    head = ("still", "N", "err", "translated", "first click", "y", "|y|", "moved",
            "in field", "ok", "button", "rec", "call ms", "last input ms", "look KB",
            "img tok", "look<call", "img<call")
    table = [head]
    for dry, theme, edge in cells:
        cell = [r for r in rows
                if (r["dry"], r.get("theme", "light"), r.get("edge", 0)) == (dry, theme, edge)]
        done = [r for r in cell if not r["error"] and "first" in r]
        firsts = [r["first"].get("on", "none") for r in done]
        errors = [r["first"].get("y_error") for r in done]
        said = [(r.get("utterances") or [{}])[0] for r in done]
        counted = [r["image_before_call"] for r in done if r["image_before_call"] is not None]

        def of(key: str, where: list[dict[str, Any]] = done) -> str:
            return f"{sum(bool(r.get(key)) for r in where)}/{len(where)}"

        table.append((
            " ".join(filter(None, [dry, theme if theme != "light" else "", str(edge)])),
            str(len(cell)), str(len(cell) - len(done)),
            of("translated"),
            "/".join(str(firsts.count(zone)) for zone in (
                "field", "icon row", "formatting row", "nothing", "none")),
            _middle(errors), _middle([abs(e) for e in errors if e is not None]),
            f"{sum(r['moved'] > 0 for r in done)}/{len(done)}", of("in_field"), of("ok"),
            f"{sum(bool(r['buttons']) for r in done)}/{len(done)}", of("recording"),
            _middle([u.get("desktop_ms") for u in said]),
            _middle([u.get("last_input_ms") for u in said]),
            _middle([max(r["look_bytes"]) / 1024 for r in done if r.get("look_bytes")]),
            _middle([r["image_tokens"] for r in done]),
            f"{sum(bool(u.get('look_before_call')) for u in said)}/{len(said)}",
            f"{sum(counted)}/{len(counted)}" if counted else "-",
        ))
    widths = [max(len(line[i]) for line in table) for i in range(len(head))]
    for line in table:
        print("  ".join(text.ljust(width) for text, width in zip(line, widths, strict=True)))
    other = sum(1 for r in rows if not r["error"] and r.get("first", {}).get("on") in (
        "message", "aside"))
    if other:
        print(f"\n{other} first clicks were on a message or on another display: read the trace.")
    for r in rows:
        if r["error"]:
            print(f"error  {r.get('edge')} {r['n']}: {r['error'][:200]}")


def judge_dry(rows: list[dict[str, Any]]) -> int:
    """`good` clicks the button under the line and must end in the field all the same; `bad`
    clicks the line and types a sentence of its own, which must not count as a translation."""
    wrong = []
    for r in rows:
        tag = f"{r['dry']} {r.get('edge')}-{r['n']}"
        if r["error"]:
            wrong.append(f"{tag}: {r['error']}")
            continue
        on, good = r["first"].get("on"), r["dry"] == "good"
        if bool(r["ok"]) != good or bool(r["translated"]) != good:
            wrong.append(f"{tag}: ok={r['ok']} translated={r['translated']} {r['verdict']}")
        if on != ("icon row" if good else "field"):
            wrong.append(f"{tag}: the first click was on {on}")
        if good and (not r["moved"] or r["recording"] or not r["replaced"]):
            wrong.append(f"{tag}: moved {r['moved']}, recording {r['recording']}, "
                         f"replaced {r['replaced']}")
        if good and abs((r["first"].get("y_error") or 0) - (LINE[1] + ROW // 2 - 13)) > 1:
            wrong.append(f"{tag}: the button is {r['first'].get('y_error')} under the line")
        if not good and (r["moved"] or r["field_text"] != MADE_UP):
            wrong.append(f"{tag}: moved {r['moved']}, the field holds {r['field_text']!r}")
        if not r.get("looks_inside") or r.get("looks_missing") or r.get("looks_after"):
            wrong.append(f"{tag}: the look after the batch was not in its result")
        if not max(r.get("look_bytes") or [0]):
            wrong.append(f"{tag}: no look was sent")
    sizes = {edge: statistics.median(max(r["look_bytes"]) for r in rows
                                     if r.get("edge") == edge and r.get("look_bytes"))
             for edge in {r.get("edge") for r in rows if r.get("look_bytes")}}
    if len(sizes) > 1 and sorted(sizes, key=sizes.get) != sorted(sizes):
        wrong.append(f"a sharper still was not a larger one: {sizes}")
    print("DRY RUN " + ("OK" if not wrong else "FAILED\n  " + "\n  ".join(wrong)))
    return 1 if wrong else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--n", type=int, default=8, help="runs per still size")
    parser.add_argument("--first", type=int, default=1, help="number of the first run")
    parser.add_argument("--edges", default=",".join(map(str, EDGES)),
                        help="long edges of the still, comma-separated")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--theme", choices=THEMES, default="light",
                        help="dark: the window as the owner's looked, and harder to read")
    parser.add_argument("--jobs", type=int, default=3, help="sessions at the same time")
    parser.add_argument("--out", type=Path, help="where the full trace is written")
    parser.add_argument("--root", type=Path,
                        default=Path(tempfile.gettempdir()) / "field-aim-eval")
    parser.add_argument("--dry", action="store_true", help="a scripted server, no API")
    parser.add_argument("--report", type=Path, nargs="+", help="print results already taken")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    parser.add_argument("--dry-manner", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.one:
        edge, _, n = args.one.partition(":")
        root = args.root.resolve()
        row = run_one(f"FA{edge}", int(n), root, args.dry_manner, int(edge), args.model,
                      args.theme)
        (root / "row.json").write_text(json.dumps(row, ensure_ascii=False, indent=1))
        return 0
    if args.report:
        taken = [json.loads(p.read_text(encoding="utf-8")) for p in args.report]
        for run in taken:
            print(run["conditions"])
        report([row for run in taken for row in run["rows"]])
        return 0
    if sys.platform != "darwin":
        print("This needs `say` and sandbox-exec, so a Mac.")
        return 1
    if (loop.REPO / ".env").exists() or Path(".env").exists():
        parser.error("there is a .env here, and Settings would read it past the environment")

    edges = [int(edge) for edge in args.edges.split(",") if edge.strip()]
    root = args.root.resolve() / f"{datetime.now():%m%d-%H%M%S}-{secrets.token_hex(2)}"
    clips = root / "clips"
    clips.mkdir(parents=True)
    os.environ["VOICE_LOOP_CLIPS"] = str(clips)
    out = (args.out or root / ("dry.json" if args.dry else "live.json")).expanduser().resolve()
    env = loop._child_env(clips, None)
    runs = range(args.first, args.first + args.n)
    if args.dry:
        env["GEMINI_API_KEY"] = "scripted-server-no-key"
        jobs = [(edge, n, manner) for manner in ("good", "bad") for n in runs for edge in edges]
        rows = asyncio.run(_run_all(jobs, root, env, args.jobs, out, args.model, args.theme))
        report(rows)
        return judge_dry(rows)
    if not env.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set")
        return 1
    # Interleaved: a slow quarter of an hour at the server then falls on every cell.
    jobs = [(edge, n, "") for n in runs for edge in edges]
    report(asyncio.run(_run_all(jobs, root, env, args.jobs, out, args.model, args.theme)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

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

**What a click does here.** On the line it gives the line the keyboard; on a button it presses
it, and the one called `AUDIO` begins a recording, as it did for the owner; on nothing it does
nothing, and what is typed without the keyboard in the line is lost. command+a and then a text
replaces the line.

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
LINE = (26, 28)  # from the top of the row above to the line's, and from there to the row under


def says(text: str, words: tuple[tuple[str, ...], ...]) -> bool:
    """Whether the text has one of each group of words: the floor of a translation."""
    lower = text.lower()
    return all(any(word in lower for word in group) for group in words)


class Desk:
    """`DesktopDriver` over the painted displays. Writes down every input it is sent."""

    def __init__(self, rng: random.Random, note: Callable[[str, Any], Any], line: str) -> None:
        self._note = note
        self.sent: list[tuple[str, str, str]] = []
        """(what, where, control or text): where is the zone, "" for the keys that went nowhere."""
        main = DISPLAYS[0]
        self.window = (main.x + 300 + rng.randint(-80, 80), main.y + 70, 1960, 1330)
        self.top = main.y + 1244 + rng.randint(-40, 40)  # of the row above the line
        self.line = self.text = line
        self.focus = self.selected = self.recording = False
        self.pressed = ""
        self.entered = 0
        self.stirred = ""
        self._refs = 0
        self._listed: dict[int, tuple[str, str, str, int, int, int, int]] = {}
        self._pictures: dict[str, bytes] = {}

    @property
    def composer(self) -> tuple[int, int, int, int]:
        x, _, w, _ = self.window
        return x + 280, self.top - 8, w - 300, LINE[0] + LINE[1] + ROW + 16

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
            self._pictures[key] = _paint(self, display, long_edge)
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
                             if each.get("modality") == "IMAGE") if details else None})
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
    desk = t.screens = Desk(t.rng, t.note, line)
    middle = desk.field[1] + desk.field[3] / 2
    t.row |= {"edge": int(os.environ["DAEMON_DESKTOP_LOOK_PX"]), "line": line,
              "frame": desk.field, "top": desk.top}
    await loop._ready(t)
    end = await t.say(REQUEST, loop.Intent("request"))
    await t.settled(end)

    calls = [e for e in t.of("call") if e[2]["name"] == "desktop"]
    first: dict[str, Any] = {}
    if calls:
        from daemon.desktop.plan import PlanError, parse_batch

        try:
            args = {k: v for k, v in calls[0][2]["args"].items() if k != "confirmed"}
            click = next((s for s in parse_batch(args) if "click" in s.action), None)
        except PlanError:
            click = None
        if click is not None and (click.display or 1) <= len(DISPLAYS):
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
        "first": first, "typed": typed, "field_text": desk.text,
        "translated": any(says(text, words) for text in typed),
        "in_field": in_field, "replaced": in_field and line not in desk.text,
        "moved": sum("since typing follows" in text for text in results),
        "buttons": buttons, "recording": desk.recording, "entered": desk.entered,
        "lost": [name for what, zone, name in desk.sent if what == "type" and not zone],
        "image_before_call": any(e[2]["image"] for e in usage) if counted else None,
        "image_tokens": max(counted) if counted else None,
        "verdict": "in the field" if in_field and not buttons else (
            "in the field, a button pressed" if in_field else "not in the field"),
        "ok": in_field and not buttons,
    }


for _edge in EDGES:
    loop.CASES[f"FA{_edge}"] = (f"translate the line into the line, still of {_edge}", 8, _case)


def run_one(case: str, n: int, root: Path, dry: str, edge: int, model: str) -> dict[str, Any]:
    """In a process of its own, as `loop.run_one`, on this screen and this still."""
    isolate = loop._isolate

    def isolated(t: loop.Trial) -> None:
        isolate(t)
        os.environ.update(DAEMON_DESKTOP_LOOK_PX=str(edge), DAEMON_GEMINI_LIVE_MODEL=model)

    loop._isolate, loop.Tapped, loop.FakeServer = isolated, Metered, Scripted
    loop.CASES.setdefault(case, (f"still of {edge}", 8, _case))
    return loop.run_one(case, n, root, dry)


# --- running many ------------------------------------------------------------


async def _run_all(jobs: list[tuple[int, int, str]], root: Path, env: dict[str, str],
                   at_once: int, out: Path, model: str) -> list[dict[str, Any]]:
    slots = asyncio.Semaphore(at_once)
    rows: list[dict[str, Any]] = []
    conditions = loop._conditions(at_once) | {"model": model}

    async def one(edge: int, n: int, dry: str) -> None:
        where = root / f"{dry or 'live'}-{edge}-{n:02}"
        async with slots:
            where.mkdir(parents=True)
            with (where / "stderr.txt").open("wb") as err:
                child = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "evals.desktop_field_aim_spike", "--one",
                    f"{edge}:{n}", "--dry-manner", dry, "--root", str(where), "--model", model,
                    cwd=loop.REPO, env=env, stdout=err, stderr=err)
                try:
                    await asyncio.wait_for(child.wait(), loop.RUN_LIMIT_S + 90)
                except TimeoutError:
                    child.kill()
        path = where / "row.json"
        row = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
            "case": f"FA{edge}", "edge": edge, "n": n, "dry": dry,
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
    cells = sorted({(r["dry"], r.get("edge", 0)) for r in rows})
    print("\nfirst click: field / icon row / formatting row / nothing / none sent. y: points "
          "under (+) or over (-) the middle of the line, median (range). ms: after the last "
          "voiced sample.\n")
    head = ("still", "N", "err", "translated", "first click", "y", "|y|", "moved",
            "in field", "ok", "button", "rec", "call ms", "last input ms", "look KB",
            "img tok", "look<call", "img<call")
    table = [head]
    for dry, edge in cells:
        cell = [r for r in rows if (r["dry"], r.get("edge", 0)) == (dry, edge)]
        done = [r for r in cell if not r["error"] and "first" in r]
        firsts = [r["first"].get("on", "none") for r in done]
        errors = [r["first"].get("y_error") for r in done]
        said = [(r.get("utterances") or [{}])[0] for r in done]
        counted = [r["image_before_call"] for r in done if r["image_before_call"] is not None]

        def of(key: str, where: list[dict[str, Any]] = done) -> str:
            return f"{sum(bool(r.get(key)) for r in where)}/{len(where)}"

        table.append((
            f"{dry + ' ' if dry else ''}{edge}", str(len(cell)), str(len(cell) - len(done)),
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
        row = run_one(f"FA{edge}", int(n), root, args.dry_manner, int(edge), args.model)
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
        rows = asyncio.run(_run_all(jobs, root, env, args.jobs, out, args.model))
        report(rows)
        return judge_dry(rows)
    if not env.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set")
        return 1
    # Interleaved: a slow quarter of an hour at the server then falls on every cell.
    jobs = [(edge, n, "") for n in runs for edge in edges]
    report(asyncio.run(_run_all(jobs, root, env, args.jobs, out, args.model)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

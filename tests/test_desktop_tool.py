"""The `desktop` tool: what a batch gives back, what waits for the owner's yes, and what
is refused. The driver and the looker are fakes; the runner and the audit are real."""

from __future__ import annotations

import asyncio
import io
import threading
import zlib
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from daemon.companion import Companion
from daemon.desktop.confirm import Confirmations
from daemon.desktop.driver import Control, Display, Front, UnknownApp
from daemon.desktop.look import Look
from daemon.desktop.marks import Marks
from daemon.desktop.runner import BatchRunner
from daemon.llm.base import ToolCall
from daemon.memory.store import Store
from daemon.tools.base import Registry, Tool, ToolError
from daemon.tools.command_gate import ASK_AGAIN
from daemon.tools.desktop import DesktopTool
from daemon.tools.policy import ToolPolicy
from daemon.tools.runner import ToolRunner
from daemon.tools.schema import DESKTOP_TOOL_NAME
from tests.test_desktop_runner import FakeDriver

NOTE = "Display 1 of 2 (main), display 2 of 2, in that order."


class FakeLooker:
    """Finds the controls anew on every look, as the real one does."""

    def __init__(self, driver: FakeDriver, marks: Marks) -> None:
        self._driver, self._marks = driver, marks
        self.looks: list[bool] = []
        self.answers = True
        self.on_look: Callable[[], None] = lambda: None
        self.resets = self.closes = 0
        self.settling = 0.0  # seconds
        self.rests = True
        self.settled: list[tuple[int | None, float]] = []
        self.should_stop: Callable[[], bool] = lambda: False  # as given to the last settle
        self._last: tuple[Any, ...] | None = None  # what the last look returned showed

    async def settle(
        self, display: int | None, ceiling: float, should_stop: Callable[[], bool]
    ) -> bool:
        self.settled.append((display, ceiling))
        self.should_stop = should_stop
        await asyncio.sleep(self.settling)
        return self.rests

    def _shows(self) -> tuple[Any, ...]:
        driver = self._driver
        ink = tuple(getattr(driver, "ink", {}).items())
        return tuple(driver.found), tuple(driver.screens), driver.windows_unread, ink

    async def look(self, *, force: bool = False) -> Look | None:
        """The real one gives none when nothing has changed and it is not forced. This one
        gives the same again: what it found is then what it had found, and no newer."""
        self.looks.append(force)
        self.on_look()
        if not self.answers:
            return None
        if force or self._last != self._shows():
            self.see()
        return Look((b"one", b"two"), NOTE, self._marks.seen)

    def see(self) -> None:
        """As `look`, for the look that the owner's first words get before any call."""
        self._last = self._shows()
        self._marks.issue(
            self._driver.found,
            tuple(Display(i, *each) for i, each in enumerate(self._driver.screens, start=1)),
            self._driver.windows_unread,
            self._driver.capture(1536) if hasattr(self._driver, "capture") else (),
        )

    def reset(self) -> None:
        self.resets += 1
        self._last = None
        self._marks.reset()

    def close(self) -> None:
        self.closes += 1


@dataclass
class Rig:
    driver: FakeDriver
    looker: FakeLooker
    runner: BatchRunner
    tool: DesktopTool


MAIN = (1512, 982)  # the fake's one display, in points
_WHERE: dict[str, tuple[int, int]] = {}  # the middle of each control of the newest `rig`


def rig(
    *names: str,
    now: Callable[[], float] | None = None,
    settling: float = 0,
    driver: FakeDriver | None = None,
    **settings: Any,
) -> Rig:
    """One window with a button of each name, side by side."""
    driver, marks = driver or FakeDriver(), Marks()
    driver.found = [
        Control(i, "button", name, 100 + 130 * i, 100, 100, 40, pid=1, window=7)
        for i, name in enumerate(names)
    ]
    _WHERE.clear()
    _WHERE.update({control.name: control.centre for control in driver.found})
    looker = FakeLooker(driver, marks)
    looker.settling = settling
    runner = BatchRunner(driver, settle=0, wait_seconds=0, marks=marks)
    # The owner's first words got a look, and the model has its pictures.
    looker.see()
    runner.given(marks.seen)
    driver.calls.clear()
    held = Confirmations(now=now) if now else Confirmations()
    tool = DesktopTool(runner, looker=looker, confirmations=held, **settings)
    return Rig(driver, looker, runner, tool)


def grid(x: int, y: int) -> dict[str, int]:
    """A point of the fake's display as the model sends it."""
    return {"x": round(x * 1000 / MAIN[0]), "y": round(y * 1000 / MAIN[1])}


def click(name: str, effect: str = "none") -> dict[str, Any]:
    """A click in the middle of the button of that name, which is all the model can say."""
    return {"steps": [{"action": "click", "effect": effect, **grid(*_WHERE[name])}]}


def sent(name: str, done: str = "clicked") -> str:
    """The line that says so."""
    at = grid(*_WHERE[name])
    return f"Sent: {done} at ({at['x']}, {at['y']}) on '{name}' (button)"


def keys(text: str) -> dict[str, Any]:
    return {"steps": [{"action": "press", "effect": "none", "text": text}]}


def confirmed(arguments: dict[str, Any]) -> dict[str, Any]:
    return {**arguments, "confirmed": True}


async def yes(it: Rig, arguments: dict[str, Any]) -> Any:
    """The owner begins to answer, and the model takes it for a yes."""
    it.tool.new_request()
    return await it.tool.run(confirmed(arguments))


class Clock:
    def __init__(self) -> None:
        self.at = 1000.0

    def __call__(self) -> float:
        return self.at


# --- a batch ------------------------------------------------------------------


async def test_a_batch_runs_and_returns_the_new_pictures():
    it = rig("내보내기")
    out = await it.tool.run(click("내보내기"))
    assert sent("내보내기") in out.content and NOTE in out.content
    assert out.content.count("\n") == 2
    assert [image.data for image in out.images] == [b"one", b"two"]
    assert {image.media_type for image in out.images} == {"image/jpeg"}
    assert out.images_in_result
    assert out.content.endswith(
        "These are the owner's screens now. If what the owner asked for is not done yet, send "
        "the next step from these pictures; if it is done, say what happened and do nothing "
        "more."
    )
    assert it.looker.looks == [True]


async def test_a_click_that_met_no_control_is_told_beside_the_one_usual_ending():
    it = rig("내보내기")
    it.driver.found = [replace(it.driver.found[0], shown=((0, 0, 1512, 982),))]
    it.tool.look_given(await it.looker.look(force=True))
    out = await it.tool.run({"steps": [{"action": "click", "effect": "none", "x": 500, "y": 500}]})
    first, note, ending = out.content.split("\n")
    assert first == "Sent: clicked at (500, 500): no control there on the pictures."
    assert note == NOTE and ending.startswith("These are the owner's screens now.")


async def test_the_look_waits_for_the_screen_to_settle():
    it = rig("내보내기", settling=0.05)
    started = asyncio.get_running_loop().time()
    await it.tool.run(click("내보내기"))
    assert asyncio.get_running_loop().time() - started >= 0.045
    assert it.looker.looks == [True]


@pytest.mark.parametrize(
    ("steps", "display", "ceiling"),
    [
        ([{"action": "click", "x": 5, "y": 5}], 1, 1.2),
        ([{"action": "double_click", "x": 5, "y": 5, "display": 2}], 2, 1.2),
        ([{"action": "click", "x": 5, "y": 5}, {"action": "press", "text": "enter"}], 1, 1.0),
        ([{"action": "press", "text": "enter"}, {"action": "wait"}], 1, 1.0),
        ([{"action": "open", "text": "Mail"}], None, 2.0),
    ],
)
async def test_what_was_sent_last_says_which_display_is_watched_and_how_long(
    steps, display, ceiling
):
    it = rig("저장", "공유")
    it.driver.screens.append((1512, 0, 1512, 982))
    it.driver.found[1] = replace(it.driver.found[1], x=1600, window=8)
    await it.tool.look_for_speech()
    out = await it.tool.run({"steps": [{"effect": "none", **step} for step in steps]})
    assert "Stopped" not in out.content and it.looker.settled == [(display, ceiling)]


async def test_the_owner_speaking_ends_the_wait_for_the_screen():
    it = rig("내보내기")
    heard = []
    it.looker.on_look = lambda: heard.append(it.looker.should_stop())
    await it.tool.run(click("내보내기"))
    it.driver.on["click"] = it.tool.owner_spoke
    it.tool.new_request()
    await it.tool.run(click("내보내기"))
    assert heard == [False, True]


@pytest.mark.parametrize("rests", [True, False])
async def test_pictures_of_a_screen_that_was_still_changing_are_said_to_be(rests):
    it = rig("내보내기")
    it.looker.rests = rests
    out = await it.tool.run(click("내보내기"))
    moving = "\nThe screen was still changing when these pictures were taken.\n"
    assert (moving in out.content) is not rests
    assert out.content.count("These are the owner's screens now") == 1


async def test_a_batch_without_a_look_still_says_what_was_sent():
    it = rig("내보내기")
    it.looker.answers = False
    out = await it.tool.run(click("내보내기"))
    assert out.content.startswith(sent("내보내기") + ".") and out.images == ()
    assert "No picture of the screens could be taken" in out.content


async def test_a_malformed_batch_raises_toolerror_and_sends_nothing():
    it = rig("내보내기")
    with pytest.raises(ToolError, match="unknown action"):
        await it.tool.run({"steps": [{"action": "drag", "effect": "none"}]})
    assert it.driver.calls == [] and it.looker.looks == []


async def test_a_cut_batch_says_how_many_steps_wait_for_a_fresh_look():
    it = rig("내보내기", "저장")
    steps = [*click("내보내기")["steps"], *click("저장")["steps"], *keys("enter")["steps"]]
    out = await it.tool.run({"steps": steps})
    assert it.driver.landed == ["내보내기"]
    assert out.content.endswith(
        "The owner's request is not finished: 2 more steps waited for these pictures, so send "
        "them now, with what the pictures show."
    )
    assert "do nothing more" not in out.content


async def test_a_cut_batch_that_stopped_early_is_not_told_to_go_on():
    """The owner may have stopped it, or nothing the later steps rest on has happened."""
    it = rig("내보내기", "저장")
    it.driver.on["click"] = it.tool.owner_spoke
    steps = [
        *click("내보내기")["steps"], {"action": "wait", "effect": "none"},
        *click("저장")["steps"],
    ]
    out = await it.tool.run({"steps": steps})
    assert "Stopped: the owner spoke. 1 of 3 steps were sent; 2 were not tried." in out.content
    assert "more step" not in out.content
    assert out.content.endswith("do nothing more unless the owner asked for more.")
    assert "is not finished" not in out.content


@pytest.mark.parametrize("when", ["the last step", "the settle", "the look"])
async def test_words_after_the_last_step_keep_a_cut_batch_from_being_told_to_go_on(when):
    """No step is left to stop there, so the report does not say the owner spoke."""
    it = rig("내보내기", "저장", settling=0.05)
    if when == "the last step":
        it.driver.on["click"] = it.tool.owner_spoke
    elif when == "the settle":
        loop = asyncio.get_running_loop()
        it.driver.on["click"] = lambda: loop.call_soon_threadsafe(
            loop.call_later, 0.02, it.tool.owner_spoke
        )
    else:
        it.looker.on_look = it.tool.owner_spoke
    out = await it.tool.run({"steps": [*click("내보내기")["steps"], *click("저장")["steps"]]})
    assert it.driver.landed == ["내보내기"]
    assert "1 more step waited for a fresh look and was not sent." in out.content
    assert out.content.endswith("do nothing more unless the owner asked for more.")
    assert "is not finished" not in out.content


async def test_a_cut_batch_without_a_look_does_not_speak_of_pictures():
    it = rig("내보내기", "저장")
    it.looker.answers = False
    out = await it.tool.run({"steps": [*click("내보내기")["steps"], *click("저장")["steps"]]})
    assert "1 more step waited for a fresh look and was not sent." in out.content
    assert "these pictures" not in out.content


# --- a cut batch that is finished here ---------------------------------------


class Painted(FakeDriver):
    """Its pictures show its controls, and whatever else is in `ink` (frame -> colour)."""

    def __init__(self) -> None:
        super().__init__()
        self.ink: dict[tuple[int, int, int, int], tuple[int, int, int]] = {}

    def capture(self, long_edge: int) -> tuple[bytes, ...]:
        self._record("capture")
        return tuple(self._shot(screen, long_edge) for screen in self.screens)

    def _shot(self, screen: tuple[int, int, int, int], long_edge: int) -> bytes:
        left, top, width, height = screen
        scale = long_edge / width
        image = Image.new("RGB", (long_edge, round(height * scale)), (240, 240, 240))
        draw = ImageDraw.Draw(image)
        blobs = [
            ((c.x, c.y, c.w, c.h), (0, 0, zlib.crc32(c.name.encode()) % 200)) for c in self.found
        ]
        for (x, y, w, h), colour in [*blobs, *self.ink.items()]:
            box = [(x - left) * scale, (y - top) * scale, (x - left + w) * scale]
            draw.rectangle([*box, (y - top + h) * scale], fill=colour)
        out = io.BytesIO()
        image.save(out, format="BMP")
        return out.getvalue()


FAR = (0, 900, 20, 20)  # a corner of the display that is around none of the buttons


async def form(*names: str) -> Rig:
    """A window with a field and buttons, which the model has been shown. Every click shows,
    far from all of them: one that showed nowhere may have missed, and nothing goes on top."""
    it = rig("제목", *names, driver=Painted())
    it.driver.found[0] = replace(it.driver.found[0], role="field")
    turn = iter(range(1, 100))
    it.driver.on["click"] = lambda: it.driver.ink.update({FAR: (next(turn) * 20, 200, 0)})
    it.tool.look_given(await it.tool.look_for_speech())
    return it


def fill_in(*then: dict[str, Any]) -> dict[str, Any]:
    """A text for the field, by its point, and the steps after it."""
    typed = {"action": "type", "effect": "none", "text": "회의록", **grid(*_WHERE["제목"])}
    return {"steps": [typed, *(step for each in then for step in each["steps"])]}


async def test_a_waiting_click_is_made_when_the_screen_around_it_is_as_the_model_saw_it():
    it = await form("공유", "저장")
    out = await it.tool.run(fill_in(click("저장")))
    assert it.driver.landed == ["제목", "저장"] and it.driver.count("type_text") == 1
    first, typed, last = out.content.split("\n")[:3]
    assert first.startswith(sent("제목").replace("button", "field"))
    assert typed == "Sent: typed 3 characters." and last.startswith(sent("저장"))
    assert "wait" not in out.content and "is not finished" not in out.content
    assert out.content.endswith("do nothing more.")
    assert it.looker.looks == [False, True, True] and out.images_in_result
    # On the pictures of that result the next call goes where it says.
    assert sent("공유") in (await it.tool.run(click("공유"))).content


async def test_what_follows_a_waiting_click_goes_with_it():
    it = await form("저장")
    await it.tool.run(fill_in(click("저장"), keys("enter")))
    assert it.driver.acts() == ["click", "type_text", "click", "chord"]


async def test_every_later_click_gets_a_look_of_its_own():
    it = await form("굵게", "저장")
    out = await it.tool.run(fill_in(click("굵게"), click("저장")))
    assert it.driver.landed == ["제목", "굵게", "저장"]
    assert it.looker.looks == [False, True, True, True]
    assert out.content.count("Sent: ") == 4


async def test_nothing_goes_on_top_of_a_click_that_showed_nowhere():
    """Around the next point nothing has changed then either, and what the click was to open
    is not there."""
    it = await form("메뉴", "저장")
    del it.driver.on["click"]
    out = await it.tool.run({"steps": [*click("메뉴")["steps"], *click("저장")["steps"]]})
    assert it.driver.landed == ["메뉴"] and "no visible change" in out.content
    assert "The last click shows no change" in out.content


def laid_out() -> Rig:
    """A field with its label and a button to clear it inside, a button below, and
    another field below that."""
    it = rig("제목", "저장", "지우개", "입력하세요", "본문")
    field, save, clear, label, body = it.driver.found
    it.driver.found = [
        replace(field, role="field", x=100, y=100, w=400, h=50),
        replace(save, x=100, y=200, w=80, h=30),
        replace(clear, x=470, y=110, w=20, h=20),
        replace(label, role="text", x=110, y=110, w=90, h=20),
        replace(body, role="field", x=100, y=300, w=400, h=50),
    ]
    return it


ON_THE_FIELD = {"x": 90, "y": 125}  # of 1512 x 982 points: 136, 123, on the label too
FURTHER_ALONG = {"x": 200, "y": 127}  # 302, 125: on the field alone
ON_THE_BODY = {"x": 90, "y": 331}


def click_then_type(first: dict[str, Any], target: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"action": "click", "effect": "none", **first},
        {"action": "type", "effect": "none", "text": "회의록", **target},
    ]


@pytest.mark.parametrize(
    ("first", "target"),
    [
        ({"x": 5, "y": 5}, {"x": 5, "y": 5}),  # run 4: D2-18, D2-23
        (ON_THE_FIELD, ON_THE_FIELD),
        (ON_THE_FIELD, FURTHER_ALONG),
        (FURTHER_ALONG, {**ON_THE_FIELD, "display": 1}),
    ],
)
async def test_text_for_the_field_just_clicked_is_typed_at_once(first, target):
    """It was cut before the text, and the model sent the same batch again and again."""
    it = laid_out()
    await it.tool.look_for_speech()
    batch = {"steps": click_then_type(first, target)}
    assert it.tool.preview(batch).count("click") == 1
    await it.tool.run(batch)
    assert it.driver.acts() == ["click", "type_text"]


@pytest.mark.parametrize(
    ("first", "target"),
    [
        (ON_THE_FIELD, {"x": 90, "y": 220}),  # the button below
        (ON_THE_FIELD, {"x": 317, "y": 122}),  # the button inside the field
        (ON_THE_FIELD, {**FURTHER_ALONG, "display": 2}),
        ({"x": 90, "y": 220}, ON_THE_FIELD),
        ({"x": 5, "y": 5}, {"x": 6, "y": 5}),  # on nothing, and not the same point
        (ON_THE_FIELD, ON_THE_BODY),
    ],
)
async def test_text_for_something_else_waits_for_a_click_there(first, target):
    it = laid_out()
    await it.tool.look_for_speech()
    batch = {"steps": click_then_type(first, target)}
    assert it.tool.preview(batch).count("click") == 2


async def test_a_point_where_another_window_shows_is_not_on_the_field_under_it():
    it = laid_out()
    it.driver.found[0] = replace(it.driver.found[0], shown=((300, 0, 400, 400),))
    await it.tool.look_for_speech()
    batch = {"steps": click_then_type(ON_THE_FIELD, {"x": 95, "y": 125})}
    assert it.tool.preview(batch).count("click") == 2


@pytest.mark.parametrize(
    ("name", "effect", "after"),
    [("삭제", "none", []), ("저장", "delete", []), ("저장", "pay", []),
     ("저장", "none", [{"action": "press", "effect": "none", "text": "cmd+backspace"}])],
    ids=["by its label", "delete", "pay", "a chord after it"],
)
async def test_a_waiting_step_that_needs_a_yes_is_not_sent_here(name, effect, after):
    it = await form("삭제", "저장")
    then = {"steps": [*click(name, effect)["steps"], *after]}
    out = await it.tool.run(fill_in(then))
    assert it.driver.acts() == ["click", "type_text"]
    assert "is not finished" in out.content
    # Sent again on the new pictures it is held and asked about, as ever.
    assert (await it.tool.run(then)).content.startswith("Not sent. This would ")
    assert it.driver.acts() == ["click", "type_text"]


async def test_the_yes_to_a_batch_is_none_to_a_later_step_that_needs_one():
    it = await form("삭제", "저장", "휴지통")
    steps = [*click("삭제")["steps"], *click("저장")["steps"], *click("휴지통")["steps"]]
    await it.tool.run({"steps": steps})
    out = await yes(it, {"steps": steps})
    assert it.driver.landed == ["삭제", "저장"]
    assert "is not finished: 1 more step waited" in out.content


@pytest.mark.parametrize("when", ["the typing", "the look", "the next click"])
async def test_the_owner_speaking_stops_the_rest_of_a_batch_finished_here(when):
    it = await form("굵게", "저장")
    if when == "the look":
        it.looker.on_look = it.tool.owner_spoke
    else:
        method = "type_text" if when == "the typing" else "click"
        shows = it.driver.on["click"]

        def speak() -> None:
            if method == "click":
                shows()
            if when == "the typing" or len(it.driver.clicks) == 1:
                it.tool.owner_spoke()

        it.driver.on[method] = speak
    out = await it.tool.run(fill_in(click("굵게"), click("저장")))
    assert it.driver.landed == ["제목", "굵게"][: 1 + (when == "the next click")]
    assert out.content.endswith("do nothing more unless the owner asked for more.")
    assert "send" not in out.content


async def test_steps_that_had_all_gone_out_when_the_owner_spoke_are_said_to_have():
    """The daemon said that it stopped, and not that 저장 had been pressed (4 of 4 runs)."""
    it = await form("저장")
    shows = it.driver.on["click"]

    def speak() -> None:
        shows()
        if len(it.driver.clicks) == 1:  # as 저장 is being clicked
            it.tool.owner_spoke()

    it.driver.on["click"] = speak
    out = await it.tool.run(fill_in(click("저장")))
    assert it.driver.landed == ["제목", "저장"]
    assert out.content.count("Sent: ") == 3 and sent("저장") in out.content
    assert out.content.endswith(
        "\nThese are the owner's screens now. The owner spoke, but what is marked Sent had "
        "already gone out: tell them which steps those were, and do nothing more unless the "
        "owner asked for more."
    )
    assert out.content.count("These are the owner's screens now") == 1


async def test_words_just_before_a_waiting_click_stop_it():
    """Between the look and the click the window in front is read."""
    it = await form("저장")
    it.looker.on_look = lambda: it.driver.on.update(front=it.tool.owner_spoke)
    out = await it.tool.run(fill_in(click("저장")))
    assert it.driver.landed == ["제목"]
    assert "Stopped: the owner spoke. 2 of 3 steps were sent; 1 was not tried." in out.content
    assert out.content.endswith("do nothing more unless the owner asked for more.")


async def test_the_owner_typing_during_the_look_stops_the_waiting_click():
    it = await form("저장")

    def typed() -> None:
        it.driver.keys += 1

    it.looker.on_look = typed
    out = await it.tool.run(fill_in(click("저장")))
    assert it.driver.landed == ["제목"] and "2 of 3 steps were sent" in out.content
    assert "The owner spoke" not in out.content
    assert out.content.endswith("do nothing more unless the owner asked for more.")


async def test_nothing_waiting_is_sent_after_a_step_that_was_not():
    it = await form("저장")

    def unknown() -> None:
        raise UnknownApp("없는앱")

    it.driver.on["open"] = unknown
    opened = {"action": "open", "effect": "none", "text": "없는앱"}
    steps = [*click("제목")["steps"], opened, *click("저장")["steps"]]
    out = await it.tool.run({"steps": steps})
    assert it.driver.landed == ["제목"] and "Not sent: nothing called" in out.content


async def test_nothing_is_looked_at_when_nothing_was_sent():
    it = rig("취소")
    on_none = {"action": "click", "effect": "none", "x": 5, "y": 5, "display": 5}
    out = await it.tool.run({"steps": [on_none]})
    assert out.content.startswith("Not sent: display 5 is not connected") and out.images == ()
    assert it.looker.looks == []


async def test_a_point_sent_before_any_look_is_not_clicked_and_gets_the_pictures():
    """It is on no picture, and what it would press could not be asked about."""
    it = rig("삭제")
    call = click("삭제")
    it.tool.new_session()
    out = await it.tool.run(call)
    assert it.driver.acts() == [] and not it.tool.confirmation_pending()
    assert out.content == (
        "Not sent: there was no picture of the screens yet for that point to be on.\n"
        f"{NOTE}\nChoose again from these pictures."
    )
    assert len(out.images) == 2 and out.images_in_result
    assert (await it.tool.run(call)).content.startswith('Not sent. This would click "삭제"')
    # What has no point needs none.
    it.tool.new_session()
    assert "Sent: pressed the keys a" in (await it.tool.run(keys("a"))).content


async def test_a_step_that_may_have_arrived_is_looked_at():
    it = rig("저장")

    def fail() -> None:
        raise RuntimeError("no answer")

    it.driver.on["click"] = fail
    out = await it.tool.run(click("저장"))
    assert "may or may not have happened" in out.content and out.images


async def test_owner_spoke_stops_the_running_batch():
    it = rig("저장")
    it.driver.on["chord"] = it.tool.owner_spoke
    out = await it.tool.run({"steps": keys("a")["steps"] * 3})
    assert it.driver.count("chord") == 1
    assert "Stopped: the owner spoke. 1 of 3 steps were sent" in out.content
    del it.driver.on["chord"]
    assert "Stopped" not in (await it.tool.run(keys("b"))).content


async def test_speech_that_began_before_the_batch_stops_that_batch_only():
    it = rig("저장")
    it.tool.owner_spoke()
    out = await it.tool.run(keys("a"))
    assert it.driver.acts() == [] and "Stopped: the owner spoke" in out.content
    await it.tool.run(keys("b"))
    assert it.driver.count("chord") == 1


async def test_a_new_request_forgets_speech_no_batch_was_stopped_by():
    it = rig("저장")
    it.tool.owner_spoke()  # and then the call never reached the tool
    it.tool.new_request()
    await it.tool.run(keys("a"))
    assert it.driver.count("chord") == 1


async def test_a_second_batch_while_one_runs_is_refused_and_not_queued():
    it = rig("저장")
    release, started = threading.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()

    def hang() -> None:
        loop.call_soon_threadsafe(started.set)
        release.wait(5)

    it.driver.on["chord"] = hang
    first = asyncio.create_task(it.tool.run(keys("a")))
    try:
        await asyncio.wait_for(started.wait(), 5)
        refused = await it.tool.run(click("저장"))
        assert await it.tool.look_for_speech() is None  # its own look is coming
    finally:
        release.set()
    assert refused.content.startswith("Not sent: another batch is still running")
    assert "Sent: pressed the keys a" in (await first).content
    assert it.driver.landed == []


# --- asking first -------------------------------------------------------------


async def test_a_delete_step_holds_the_whole_batch_and_sends_nothing():
    it = rig("삭제")
    out = await it.tool.run({"steps": [*keys("a")["steps"], *keys("cmd+backspace")["steps"]]})
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert out.images == () and it.looker.looks == []
    assert out.content == (
        'Not sent. This would press "a"; press "cmd+backspace". Ask the owner, in one short '
        "sentence, whether to go ahead, and then wait. If they clearly say yes, call desktop "
        "again with the same steps and confirmed set to true. If they say no, or anything "
        "unclear, do not call: tell them nothing was done."
    )


async def test_a_control_named_delete_holds_even_with_effect_none():
    it = rig("삭제")
    await it.tool.run(click("삭제"))
    assert it.driver.landed == [] and it.tool.confirmation_pending()


async def test_a_confirmed_call_after_the_owner_spoke_runs_the_held_batch_once():
    it = rig("삭제")
    await it.tool.run(click("삭제", "delete"))
    out = await yes(it, click("삭제", "delete"))
    assert it.driver.landed == ["삭제"]
    assert sent("삭제") in out.content and NOTE in out.content
    assert [image.data for image in out.images] == [b"one", b"two"]
    assert not it.tool.confirmation_pending()
    again = await yes(it, click("삭제", "delete"))
    assert again.content.startswith("Not sent. This would") and it.driver.landed == ["삭제"]


async def test_a_single_step_sent_flat_is_confirmed_the_same_way():
    it = rig("삭제")
    flat = click("삭제", "delete")["steps"][0]
    await it.tool.run(flat)
    assert sent("삭제") in (await yes(it, flat)).content


async def test_a_confirmed_call_with_nothing_held_is_held_and_asked_about():
    it = rig("삭제")
    it.tool.new_request()
    out = await it.tool.run(confirmed(click("삭제", "delete")))
    assert out.content.startswith("Not sent. This would") and "confirmed set to true" in out.content
    assert it.driver.landed == [] and it.tool.confirmation_pending()


async def test_the_model_cannot_confirm_its_own_question():
    """No new utterance since the ask-first result: it is held again, and asked again."""
    it = rig("삭제")
    call = click("삭제", "delete")
    await it.tool.run(call)
    for _ in range(2):
        out = await it.tool.run(confirmed(call))
        assert out.content.startswith("Not sent. This would")
        assert it.driver.landed == [] and it.tool.confirmation_pending()
    assert sent("삭제") in (await yes(it, call)).content


async def test_a_yes_that_does_not_count_is_asked_for_again_and_the_next_one_counts():
    """A sound was the first thing heard after the question. Told only what it had been told
    before the yes, the model said that something was broken (9 of 12)."""
    it = rig("삭제")
    call = click("삭제", "delete")
    asked = (await it.tool.run(call)).content
    it.tool.new_request()  # the sound
    out = await yes(it, call)
    assert out.content == f"{asked} {ASK_AGAIN}"
    assert it.driver.landed == [] and it.tool.confirmation_pending()
    await yes(it, call)
    assert it.driver.landed == ["삭제"]


async def test_the_utterance_that_asked_for_it_is_not_the_answer():
    """The request's own words began before the hold, so nothing marks it."""
    it = rig("삭제")
    call = click("삭제", "delete")
    it.tool.new_request()  # "이 파일 지워 줘"
    await it.tool.run(call)
    assert (await it.tool.run(confirmed(call))).content.startswith("Not sent. This would")
    assert it.driver.landed == []


@pytest.mark.parametrize("began", ["before the call", "during the call"])
async def test_words_still_being_said_when_it_was_held_are_not_the_answer(began):
    """The conversation hands those words on as a new request once the result is out. They
    began before the question could be asked."""
    it = rig("삭제")
    call = click("삭제", "delete")
    if began == "before the call":
        it.tool.owner_spoke()
    else:
        it.driver.on["front"] = it.tool.owner_spoke  # while the window in front is read
    await it.tool.run(call)
    it.driver.on.clear()
    it.tool.new_request()  # the rest of those words
    assert it.tool.confirmation_pending()
    assert (await it.tool.run(confirmed(call))).content.startswith("Not sent. This would")
    assert it.driver.landed == []
    assert sent("삭제") in (await yes(it, call)).content, "the next utterance is"


async def test_words_that_began_while_the_result_was_going_out_are_not_the_answer():
    it = rig("삭제")
    call = click("삭제", "delete")
    await it.tool.run(call)
    it.tool.owner_spoke()  # the conversation is still sending the result
    it.tool.new_request()
    assert (await it.tool.run(confirmed(call))).content.startswith("Not sent. This would")
    assert it.driver.landed == []


async def test_an_answer_the_model_does_not_take_for_a_yes_runs_nothing_and_the_hold_lapses():
    now = Clock()
    it = rig("삭제", now=now)
    call = click("삭제", "delete")
    await it.tool.run(call)
    it.tool.new_request()  # "아니"
    assert it.driver.landed == [] and it.tool.confirmation_pending()
    now.at += 61
    assert not it.tool.confirmation_pending()


async def test_a_second_utterance_with_no_yes_to_the_first_ends_the_hold():
    """"아니", and then something else: the look that goes with it is not held back, and a
    yes the model sends late is asked about again."""
    it = rig("삭제")
    call = click("삭제", "delete")
    await it.tool.run(call)
    it.tool.new_request()  # "아니"
    assert it.tool.confirmation_pending() and await it.tool.look_for_speech() is None
    it.tool.new_request()  # "그럼 저 버튼 눌러 줘"
    assert not it.tool.confirmation_pending()
    assert (await it.tool.look_for_speech()).note == NOTE
    assert (await it.tool.run(confirmed(call))).content.startswith("Not sent. This would")
    assert it.driver.landed == []


async def test_words_that_ran_on_are_neither_the_answer_nor_the_utterance_after_it():
    it = rig("삭제")
    call = click("삭제", "delete")
    await it.tool.run(call)
    for _ in range(3):  # the request going on, cut twice more
        it.tool.owner_spoke()
        it.tool.new_request()
    assert it.tool.confirmation_pending()
    it.tool.new_request()  # "응"
    it.tool.owner_spoke()
    it.tool.new_request()  # and more of it, after a tool had the floor
    assert sent("삭제") in (await it.tool.run(confirmed(call))).content


async def test_a_confirmed_call_after_a_minute_is_held_and_asked_about_again():
    now = Clock()
    it = rig("삭제", now=now)
    call = click("삭제", "delete")
    await it.tool.run(call)
    now.at += 61
    out = await yes(it, call)
    assert out.content.startswith("Not sent. This would") and it.driver.landed == []
    assert it.tool.confirmation_pending()
    now.at += 59
    assert sent("삭제") in (await yes(it, call)).content


async def test_a_confirmed_call_with_other_steps_is_a_new_hold_for_those_steps():
    it = rig("삭제", "휴지통 비우기")
    await it.tool.run(click("삭제", "delete"))
    out = await yes(it, click("휴지통 비우기", "delete"))
    assert 'This would click "휴지통 비우기" at (' in out.content and "[delete]. Ask" in out.content
    assert it.driver.landed == [] and it.tool.confirmation_pending()
    # The first is no longer held, and the owner has not spoken since the second was.
    assert (await it.tool.run(confirmed(click("삭제", "delete")))).content.startswith("Not sent.")
    assert it.driver.landed == []
    await it.tool.run(click("휴지통 비우기", "delete"))
    await yes(it, click("휴지통 비우기", "delete"))
    assert it.driver.landed == ["휴지통 비우기"]


@pytest.mark.parametrize(("asked", "again"), [("none", "delete"), ("delete", "none")])
async def test_a_yes_counts_when_the_model_changes_its_label(asked, again):
    """`effect` is what the model calls the step, not part of what would be done."""
    it = rig("삭제")
    held = await it.tool.run(click("삭제", asked))
    assert held.content.startswith("Not sent. This would")
    out = await yes(it, click("삭제", again))
    assert sent("삭제") in out.content and it.driver.landed == ["삭제"]


@pytest.mark.parametrize("held", [True, False])
async def test_confirmed_on_a_batch_that_needs_no_yes_is_ignored(held):
    it = rig("삭제", "저장")
    if held:
        await it.tool.run(click("삭제", "delete"))
    out = await it.tool.run(confirmed(click("저장")))
    assert sent("저장") in out.content and out.images
    assert it.driver.landed == ["저장"] and not it.tool.confirmation_pending()


@pytest.mark.parametrize("value", ["true", 1, "yes", None, False])
async def test_only_true_confirms(value):
    it = rig("삭제")
    call = click("삭제", "delete")
    await it.tool.run(call)
    it.tool.new_request()
    out = await it.tool.run({**call, "confirmed": value})
    assert out.content.startswith("Not sent. This would") and it.driver.landed == []


async def test_a_new_batch_while_one_is_held_drops_the_hold():
    it = rig("삭제", "저장")
    await it.tool.run(click("삭제", "delete"))
    it.tool.new_request()
    await it.tool.run(click("저장"))
    assert not it.tool.confirmation_pending()
    out = await it.tool.run(confirmed(click("삭제", "delete")))
    assert out.content.startswith("Not sent. This would")
    assert it.driver.landed == ["저장"]


@pytest.mark.parametrize("refused", ["over the limit", "malformed", "busy"])
async def test_a_refused_batch_drops_the_hold_too(refused):
    """The next "응" would be to whatever the model asks after being refused."""
    it = rig("삭제", max_batches=1 if refused == "over the limit" else 20)
    await it.tool.run(click("삭제", "delete"))
    assert it.tool.confirmation_pending()
    if refused == "malformed":
        with pytest.raises(ToolError):
            await it.tool.run({"steps": [{"action": "drag", "effect": "none"}]})
    else:
        it.tool._running = refused == "busy"
        assert (await it.tool.run(keys("a"))).content.startswith("Not sent: ")
        it.tool._running = False
    assert not it.tool.confirmation_pending()
    out = await it.tool.run(confirmed(click("삭제", "delete")))
    assert out.content.startswith("Not sent") and it.driver.acts() == []


@pytest.mark.parametrize(
    "steps",
    [
        keys("cmd+backspace")["steps"],
        [{"action": "click", "effect": "delete", "x": 5, "y": 5}],
        # `open` does not look at what is in front.
        [{"action": "open", "effect": "delete", "text": "Finder"}],
    ],
)
@pytest.mark.parametrize("front", [Front(2, "Mail", 7), Front(1, "Finder", 8)])
async def test_a_yes_does_nothing_once_another_window_is_in_front(steps, front):
    it = rig()
    await it.tool.run({"steps": steps})
    it.driver.window = front
    out = await yes(it, {"steps": steps})
    assert out.content == (
        "Not done: the window in front changed while waiting. Nothing was sent."
    )
    assert it.driver.acts() == [] and out.images == ()
    assert not it.tool.confirmation_pending()


async def test_a_yes_with_the_same_window_in_front_runs():
    it = rig()
    await it.tool.run(keys("cmd+backspace"))
    out = await yes(it, keys("cmd+backspace"))
    assert "Sent: pressed the keys cmd+backspace" in out.content


async def test_a_window_that_comes_in_front_just_after_the_yes_gets_nothing():
    it = rig()
    await it.tool.run(keys("cmd+backspace"))
    it.driver.fronts = [Front(1, "Finder", 7), Front(2, "Mail", 9)]
    out = await yes(it, keys("cmd+backspace"))
    assert "Stopped: what the steps were aimed at changed" in out.content
    assert it.driver.acts() == []


async def test_nothing_is_held_when_the_window_in_front_cannot_be_read():
    it = rig()

    def fail() -> None:
        raise OSError("no answer")

    it.driver.on["front"] = fail
    out = await it.tool.run(keys("cmd+backspace"))
    assert out.content.startswith("Not sent: the Mac did not say which window is in front")
    assert not it.tool.confirmation_pending()


# --- limits -------------------------------------------------------------------


async def test_the_same_batch_twice_in_a_row_is_skipped_once():
    it = rig("저장")
    await it.tool.run(click("저장"))
    skipped = await it.tool.run(click("저장"))
    assert it.driver.landed == ["저장"] and skipped.images == ()
    assert skipped.content.startswith("Not sent: this is the batch that was just sent")
    await it.tool.run(click("저장"))
    assert it.driver.landed == ["저장"] * 2
    it.tool.new_request()
    await it.tool.run(click("저장"))
    assert it.driver.landed == ["저장"] * 3


async def test_more_than_20_batches_in_one_request_is_refused():
    it = rig()
    for index in range(20):
        assert "Sent" in (await it.tool.run(keys("ab"[index % 2]))).content
    refused = await it.tool.run(keys("c"))
    assert refused.content.startswith("Not sent: that is 20 batches")
    assert it.driver.count("chord") == 20
    it.tool.new_request()
    await it.tool.run(keys("c"))
    assert it.driver.count("chord") == 21


# --- the session, the end and the audit ----------------------------------------


async def test_a_new_voice_session_starts_with_nothing_held():
    it = rig("삭제")
    await it.tool.look_for_speech()
    await it.tool.run(click("삭제"))
    it.tool.new_session()
    assert it.looker.resets == 1 and not it.tool.confirmation_pending()
    it.tool.look_given(await it.tool.look_for_speech())
    await it.tool.run(click("삭제"))
    assert it.tool.confirmation_pending()


async def test_speech_gets_a_look_only_when_something_changed():
    it = rig("저장")
    assert (await it.tool.look_for_speech()).note == NOTE
    assert it.looker.looks == [False]


async def test_closing_ends_the_runner_and_the_looker():
    it = rig("저장")
    await it.tool.run(click("저장"))
    await it.tool.aclose()
    assert it.looker.closes == 1
    with pytest.raises(RuntimeError):
        it.runner._worker.submit(int)


def test_it_is_a_guarded_tool_whose_preview_is_its_steps():
    tool = rig("저장").tool
    assert isinstance(tool, Tool)
    assert tool.spec.name == DESKTOP_TOOL_NAME and tool.risk == "guarded"
    assert tool.preview({"steps": [*keys("cmd+s")["steps"], *click("저장", "send")["steps"]]}) == (
        'press "cmd+s"; click "저장" at (99, 122) [send]'
    )
    assert "unknown action" in tool.preview({"steps": [{"action": "drag"}]})
    assert tool.preview(confirmed(keys("cmd+s"))) == 'press "cmd+s"'
    assert tool.spec.parameters["properties"]["confirmed"]["type"] == "boolean"


@asynccontextmanager
async def audited(it: Rig, path: Path) -> AsyncIterator[tuple[Companion, Store]]:
    store = Store.open(path / "daemon.sqlite3")
    registry = Registry()
    registry.register(it.tool)
    tools = ToolRunner(registry, ToolPolicy(store, mode="full"), store)
    try:
        yield Companion(None, data_dir=path, tools=tools), store  # type: ignore[arg-type]
    finally:
        store.close()


OWNER = {"origin": "owner", "channel": "voice", "sender_id": None}


async def test_the_confirmed_run_leaves_the_ordinary_audit_row(tmp_path: Path):
    it = rig("삭제")
    arguments = click("삭제", "delete")
    async with audited(it, tmp_path) as (companion, store):
        first = ToolCall(id="1", name=DESKTOP_TOOL_NAME, arguments=arguments)
        await companion.run_tools([first], **OWNER)
        it.tool.new_request()
        second = ToolCall(id="2", name=DESKTOP_TOOL_NAME, arguments=confirmed(arguments))
        (result,) = (await companion.run_tools([second], **OWNER)).results
        rows = store.recent_tool_calls()
    assert it.driver.landed == ["삭제"]
    assert result.ok and result.images and result.name == DESKTOP_TOOL_NAME
    assert result.images_in_result
    assert len(rows) == 2 and all(row["tool"] == DESKTOP_TOOL_NAME for row in rows)
    ran = [row for row in rows if sent("삭제") in (row["output_excerpt"] or "")]
    assert len(ran) == 1 and ran[0]["ran"]
    assert ran[0]["preview"] == 'click "삭제" at (99, 122) [delete]'
    assert not hasattr(Companion, "run_held_desktop"), "there is one way in"


async def test_a_yes_for_a_window_that_is_gone_leaves_a_row(tmp_path: Path):
    it = rig()
    async with audited(it, tmp_path) as (companion, store):
        await it.tool.run(keys("cmd+backspace"))
        it.driver.window = Front(2, "Mail", 9)
        it.tool.new_request()
        call = ToolCall(
            id="1", name=DESKTOP_TOOL_NAME, arguments=confirmed(keys("cmd+backspace"))
        )
        (result,) = (await companion.run_tools([call], **OWNER)).results
        (row,) = store.recent_tool_calls()
    assert result.content == row["output_excerpt"]
    assert row["output_excerpt"].startswith("Not done: the window in front changed")


@pytest.mark.parametrize("when", ["between steps", "in a step", "waiting for the screen"])
async def test_a_batch_cancelled_part_way_leaves_one_row_saying_what_was_sent(
    tmp_path: Path, when: str
):
    it = rig()
    await it.tool.run(keys("z"))  # an earlier batch, which is not what was cancelled
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def reached() -> None:
        loop.call_soon_threadsafe(started.set)

    def hang() -> None:
        reached()
        release.wait(5)

    steps = keys("a")["steps"]
    if when == "in a step":
        it.driver.on["scroll"] = hang
        steps = [*steps, {"action": "scroll", "effect": "none", "dy": 5}]
    else:
        it.driver.on["chord"] = reached
    if when == "waiting for the screen":
        it.looker.settling = 30
    if when == "between steps":
        it.runner._settle = 30
        steps = steps * 2
    async with audited(it, tmp_path) as (companion, store):
        call = ToolCall(id="1", name=DESKTOP_TOOL_NAME, arguments={"steps": steps})
        running = asyncio.create_task(companion.run_tools([call], **OWNER))
        await asyncio.wait_for(started.wait(), 5)
        await asyncio.sleep(0.05)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        release.set()
        (row,) = store.recent_tool_calls()
    assert row["ran"] and not row["ok"]
    assert "cancelled" in row["output_excerpt"]
    assert "Sent: pressed the keys a." in row["output_excerpt"]
    assert "keys z" not in row["output_excerpt"]
    assert ("may or may not have happened" in row["output_excerpt"]) is (when == "in a step")


async def test_a_batch_finished_here_leaves_one_row_with_every_step(tmp_path: Path):
    it = await form("저장")
    async with audited(it, tmp_path) as (companion, store):
        call = ToolCall(id="1", name=DESKTOP_TOOL_NAME, arguments=fill_in(click("저장")))
        await companion.run_tools([call], **OWNER)
        (row,) = store.recent_tool_calls()
    assert row["preview"].startswith('click "제목" at (')
    assert '; click "저장" at (' in row["preview"]
    for line in (sent("제목")[:-8], "Sent: typed 3 characters.", sent("저장")):
        assert line in row["output_excerpt"]


async def test_a_batch_cancelled_after_a_waiting_click_says_all_that_was_sent(tmp_path: Path):
    it = await form("저장")
    loop, pressed = asyncio.get_running_loop(), asyncio.Event()
    shows = it.driver.on["click"]

    def press() -> None:
        shows()
        if len(it.driver.clicks) == 1:
            it.looker.settling = 30
            loop.call_soon_threadsafe(pressed.set)

    it.driver.on["click"] = press
    async with audited(it, tmp_path) as (companion, store):
        call = ToolCall(id="1", name=DESKTOP_TOOL_NAME, arguments=fill_in(click("저장")))
        running = asyncio.create_task(companion.run_tools([call], **OWNER))
        await asyncio.wait_for(pressed.wait(), 5)
        await asyncio.sleep(0.05)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        (row,) = store.recent_tool_calls()
    for line in (sent("제목")[:-8], "Sent: typed 3 characters.", sent("저장")):
        assert line in row["output_excerpt"]


async def test_a_batch_cancelled_before_anything_was_sent_claims_nothing(tmp_path: Path):
    it = rig("저장")
    await it.tool.run(keys("z"))
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def hang() -> None:
        loop.call_soon_threadsafe(started.set)
        release.wait(5)

    it.driver.on["owner_input"] = hang  # before the first step
    async with audited(it, tmp_path) as (companion, store):
        call = ToolCall(id="1", name=DESKTOP_TOOL_NAME, arguments=click("저장"))
        running = asyncio.create_task(companion.run_tools([call], **OWNER))
        await asyncio.wait_for(started.wait(), 5)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        release.set()
        (row,) = store.recent_tool_calls()
    assert "Sent" not in row["output_excerpt"] and it.driver.landed == []


async def test_a_confirmed_call_that_is_not_the_owners_runs_nothing(tmp_path: Path):
    it = rig("삭제")
    async with audited(it, tmp_path) as (companion, _store):
        await it.tool.run(click("삭제", "delete"))
        it.tool.new_request()
        call = ToolCall(
            id="1", name=DESKTOP_TOOL_NAME, arguments=confirmed(click("삭제", "delete"))
        )
        (result,) = (
            await companion.run_tools(
                [call], origin="untrusted", channel="voice", sender_id=None
            )
        ).results
    assert not result.ok and it.driver.landed == []

"""The `desktop` tool: what a batch gives back, what waits for the owner's yes, and what
is refused. The driver and the looker are fakes; the runner and the audit are real."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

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
from tests.test_desktop_runner import ITS_LABEL, FakeDriver, named

NOTE = "Display 1 of 2 (main), display 2 of 2, in that order."


class FakeLooker:
    """Draws new numbers on every look, as the real one does."""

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

    async def settle(
        self, display: int | None, ceiling: float, should_stop: Callable[[], bool]
    ) -> bool:
        self.settled.append((display, ceiling))
        self.should_stop = should_stop
        await asyncio.sleep(self.settling)
        return self.rests

    async def look(self, *, force: bool = False) -> Look | None:
        self.looks.append(force)
        self.on_look()
        if not self.answers:
            return None
        self._marks.issue(
            self._driver.found,
            tuple(Display(i, *each) for i, each in enumerate(self._driver.screens, start=1)),
            self._driver.windows_unread,
            self._driver.capture(1536) if hasattr(self._driver, "capture") else (),
        )
        return Look((b"one", b"two"), NOTE, self._marks.seen)

    def reset(self) -> None:
        self.resets += 1
        self._marks.reset()

    def close(self) -> None:
        self.closes += 1


@dataclass
class Rig:
    driver: FakeDriver
    looker: FakeLooker
    runner: BatchRunner
    tool: DesktopTool


def rig(
    *names: str,
    now: Callable[[], float] | None = None,
    settling: float = 0,
    driver: FakeDriver | None = None,
    **settings: Any,
) -> Rig:
    driver, marks = driver or FakeDriver(), Marks()
    driver.found = [
        Control(i, "button", name, 0, 0, 10, 10, pid=1, window=7) for i, name in enumerate(names)
    ]
    looker = FakeLooker(driver, marks)
    looker.settling = settling
    runner = BatchRunner(driver, settle=0, wait_seconds=0, marks=marks)
    read = runner.read
    runner.read = lambda steps, strict=False: read(  # type: ignore[method-assign]
        named(steps, marks), strict
    )
    held = Confirmations(now=now) if now else Confirmations()
    tool = DesktopTool(runner, looker=looker, confirmations=held, **settings)
    return Rig(driver, looker, runner, tool)


def click(name: str, effect: str = "none") -> dict[str, Any]:
    return {"steps": [{"action": "click", "effect": effect, "name": name}]}


def mark(number: int, effect: str = "none", name: str = ITS_LABEL) -> dict[str, Any]:
    """By default with the label of that number as its name: such a test is of the number."""
    return {"steps": [{"action": "click", "effect": effect, "mark": number, "name": name}]}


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
    assert "Sent: pressed '내보내기'" in out.content and NOTE in out.content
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
    await it.looker.look()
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
        ([{"action": "click", "mark": 2, "name": "공유"}], 2, 1.2),
        (
            [{"action": "click", "mark": 1, "name": "저장"}, {"action": "press", "text": "enter"}],
            1,
            1.0,
        ),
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
    it.driver.on["press"] = it.tool.owner_spoke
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
    assert out.content.startswith("Sent: pressed '내보내기'.") and out.images == ()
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
    assert it.driver.pressed == ["내보내기"]
    assert out.content.endswith(
        "The owner's request is not finished: 2 more steps waited for these pictures, so send "
        "them now, with what the pictures show."
    )
    assert "do nothing more" not in out.content


async def test_a_cut_batch_that_stopped_early_is_not_told_to_go_on():
    """The owner may have stopped it, or nothing the later steps rest on has happened."""
    it = rig("내보내기", "저장")
    it.driver.on["press"] = it.tool.owner_spoke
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
        it.driver.on["press"] = it.tool.owner_spoke
    elif when == "the settle":
        loop = asyncio.get_running_loop()
        it.driver.on["press"] = lambda: loop.call_soon_threadsafe(
            loop.call_later, 0.02, it.tool.owner_spoke
        )
    else:
        it.looker.on_look = it.tool.owner_spoke
    out = await it.tool.run({"steps": [*click("내보내기")["steps"], *click("저장")["steps"]]})
    assert it.driver.pressed == ["내보내기"]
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


def form(*names: str) -> Rig:
    """A window with a field, number 1, and buttons, from number 2 on, before any look."""
    it = rig("제목", *names)
    it.driver.found[0] = replace(it.driver.found[0], role="field")
    return it


def fill_in(*then: dict[str, Any]) -> dict[str, Any]:
    typed = {"action": "type", "effect": "none", "text": "회의록", "mark": 1, "name": "제목"}
    return {"steps": [typed, *then]}


async def test_a_waiting_click_is_made_on_the_same_control_in_the_fresh_look():
    it = form("공유", "저장")
    await it.tool.look_for_speech()
    out = await it.tool.run(fill_in(*mark(3)["steps"]))
    assert it.driver.pressed == ["제목", "저장"] and it.driver.count("type_text") == 1
    assert out.content.startswith(
        "Sent: pressed '제목'.\nSent: typed 3 characters.\nSent: pressed '저장'.\n"
    )
    assert "wait" not in out.content and "is not finished" not in out.content
    assert out.content.endswith("do nothing more.")
    assert it.looker.looks == [False, True, True] and out.images_in_result
    # The numbers of the look in the result are the live ones.
    assert "Sent: pressed '공유'" in (await it.tool.run(mark(8))).content


async def test_a_waiting_name_is_found_again_the_same_way():
    it = form("저장")
    await it.tool.look_for_speech()
    await it.tool.run(fill_in(*click("저장")["steps"], *keys("enter")["steps"]))
    assert it.driver.acts() == ["press", "type_text", "press", "chord"]


async def test_every_later_click_gets_a_look_of_its_own():
    it = form("굵게", "저장")
    await it.tool.look_for_speech()
    out = await it.tool.run(fill_in(*mark(2)["steps"], *mark(3)["steps"]))
    assert it.driver.pressed == ["제목", "굵게", "저장"]
    assert it.looker.looks == [False, True, True, True]
    assert out.content.count("Sent: ") == 4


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
ON_THE_BODY = {"x": 90, "y": 331}


def click_then_type(first: dict[str, Any], target: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"action": "click", "effect": "none", **first},
        {"action": "type", "effect": "none", "text": "회의록", **target},
    ]


@pytest.mark.parametrize(
    ("first", "target"),
    [
        ({"mark": 1, "name": "제목", "x": 5, "y": 5}, {"x": 5, "y": 5}),  # run 4: D2-18, D2-23
        ({"name": "제목", "x": 5, "y": 5}, {"x": 5, "y": 5}),
        ({"mark": 1, "name": "제목", **ON_THE_FIELD}, ON_THE_FIELD),
        ({"mark": 1, "name": "제목"}, ON_THE_FIELD),
        ({"name": "제목"}, ON_THE_FIELD),
        ({"mark": 1}, {"name": "제목"}),
        ({"name": "제목"}, {"mark": 1}),
        ({"mark": 1}, {"mark": 1, "name": "제목"}),
    ],
)
async def test_text_for_the_field_just_clicked_is_typed_at_once(first, target):
    """It was cut before the text, and the model sent the same batch again and again."""
    it = laid_out()
    await it.tool.look_for_speech()
    batch = {"steps": [*click_then_type(first, target), *mark(2)["steps"]]}
    assert it.tool.preview(batch).count("click") == 2
    out = await it.tool.run(batch)
    assert it.driver.acts() == ["press", "type_text", "press"]
    assert it.driver.pressed == ["제목", "저장"] and "is not finished" not in out.content


@pytest.mark.parametrize(
    ("first", "target"),
    [
        ({"mark": 1}, {"x": 90, "y": 220}),  # the button below
        ({"mark": 1}, {"x": 317, "y": 122}),  # the button inside the field
        ({"mark": 1}, {**ON_THE_FIELD, "display": 2}),
        ({"mark": 1}, {**ON_THE_FIELD, "name": "저장"}),
        ({"mark": 1}, {"mark": 2}),
        ({"mark": 9}, ON_THE_FIELD),
        ({"x": 90, "y": 220}, ON_THE_FIELD),
        ({"mark": 2, "x": 5, "y": 5}, {"x": 5, "y": 5}),  # a button takes no text
    ],
)
async def test_text_for_something_else_waits_for_a_click_there(first, target):
    it = laid_out()
    await it.tool.look_for_speech()
    batch = {"steps": click_then_type(first, target)}
    assert it.tool.preview(batch).count("click") == 2


@pytest.mark.parametrize(
    "first",
    [{"mark": 2, "name": "저장"}, {"name": "저장"}, {"mark": 1, "name": "제목"}, {"name": "제목"}],
)
async def test_text_is_not_typed_after_a_click_whose_own_point_was_on_another_field(first):
    """The name says one control and the point, given twice, another: the text went to
    whatever had the keyboard after 저장, or into 제목 instead of 본문."""
    it = laid_out()
    await it.tool.look_for_speech()
    out = await it.tool.run({"steps": click_then_type({**first, **ON_THE_BODY}, ON_THE_BODY)})
    assert it.driver.count("type_text") == 0
    # 제목 is too far from the point for the name alone to win, and the point is on 본문. With its
    # number it is pressed, and the text waits for a click where it is to go.
    refused = "Not sent: at (90, 331) the pictures show '본문' (field), not '제목'."
    assert (refused if first == {"name": "제목"} else "is not finished") in out.content


async def test_a_name_that_may_have_a_twin_among_the_unread_is_not_known_to_be_the_field():
    it = laid_out()
    it.driver.windows_unread = frozenset({(2, 9)})
    await it.tool.look_for_speech()
    named = {"steps": click_then_type({"name": "제목"}, ON_THE_FIELD)}
    assert it.tool.preview(named).count("click") == 2
    numbered = {"steps": click_then_type({"mark": 1}, ON_THE_FIELD)}
    assert it.tool.preview(numbered).count("click") == 1


async def test_a_point_where_another_window_shows_is_not_on_the_field_under_it():
    it = laid_out()
    it.driver.found[0] = replace(it.driver.found[0], shown=((300, 0, 400, 400),))
    await it.tool.look_for_speech()
    batch = {"steps": click_then_type({"mark": 1}, ON_THE_FIELD)}
    assert it.tool.preview(batch).count("click") == 2


def another_window(it: Rig) -> None:
    it.driver.window = Front(1, "Finder", 8)


def renamed(it: Rig) -> None:
    it.driver.found[1] = replace(it.driver.found[1], name="저장됨")


def twice(it: Rig) -> None:
    it.driver.found.append(replace(it.driver.found[1], ref=9))


def another_kind(it: Rig) -> None:
    it.driver.found[1] = replace(it.driver.found[1], role="menuitem")


def moved_to_another_window(it: Rig) -> None:
    it.driver.found[1] = replace(it.driver.found[1], window=8)


def elsewhere(it: Rig) -> None:
    it.driver.found[1] = replace(it.driver.found[1], ref=9, x=300, y=200)


def wider(it: Rig) -> None:
    it.driver.found[1] = replace(it.driver.found[1], ref=9, w=80)


def not_all_listed(it: Rig) -> None:
    it.driver.windows_unread = frozenset({(1, 7)})


@pytest.mark.parametrize("then", [mark(2), click("저장")], ids=["number", "name"])
@pytest.mark.parametrize(
    "change",
    [another_window, renamed, twice, another_kind, moved_to_another_window, elsewhere, wider,
     not_all_listed],
)
async def test_a_control_that_is_not_surely_the_same_is_left_to_the_model(change, then):
    """And the model is told why: "send it now" after a dialog had opened over the button made
    it press the dialog's one of that name (8 of 11 times)."""
    it = form("저장")
    await it.tool.look_for_speech()
    it.driver.on["type_text"] = lambda: change(it)
    out = await it.tool.run(fill_in(*then["steps"]))
    assert it.driver.pressed == ["제목"] and it.driver.count("raise_window") == 0
    if change is not_all_listed:  # nothing says that it changed
        assert out.content.endswith(
            "\nThe owner's request is not finished: 1 more step waited for these pictures, so send "
            "it now, with what the pictures show."
        )
        assert "The screen changed" not in out.content
    else:
        assert told_of_the_change(out.content, '1 more step, beginning with click "저장".')


def told_of_the_change(content: str, waited: str) -> bool:
    """And of nothing else: one ending, which does not send the model on."""
    return (
        f"\nNot sent yet: {waited} The screen changed: " in content
        and content.endswith("Press only if they plainly show what the owner asked for.")
        and "send" not in content
        and "do nothing more" not in content
    )


def pressed_where(it: Rig) -> list[tuple[str, int, int]]:
    return [(c[0].name, c[0].window, c[0].x) for name, c in it.driver.calls if name == "press"]


@pytest.mark.parametrize("then", [mark(3), click("확인")], ids=["number", "name"])
@pytest.mark.parametrize("asked", [False, True])
async def test_the_button_of_a_dialog_inside_the_same_window_is_never_pressed_here(asked, then):
    """It has the name of the one that waits, which is under it and no longer listed. A yes to
    the first press is none to what that press brings up."""
    it = form("삭제" if asked else "초기화", "확인")
    await it.tool.look_for_speech()

    def opens() -> None:
        it.driver.found[:] = [Control(70, "button", "확인", 300, 300, 40, 20, pid=1, window=7)]

    it.driver.on["press"] = opens
    batch = {"steps": [*mark(2)["steps"], *then["steps"]]}
    out = await it.tool.run(batch)
    if asked:
        assert it.driver.acts() == []
        out = await yes(it, batch)
    assert pressed_where(it) == [("삭제" if asked else "초기화", 7, 0)]
    assert told_of_the_change(out.content, '1 more step, beginning with click "확인".')


@pytest.mark.parametrize("then", [mark(2), click("저장")], ids=["number", "name"])
async def test_another_applications_button_of_that_name_is_never_pressed_here(then):
    it = form("저장")
    it.driver.found.append(Control(9, "button", "저장", 500, 500, 10, 10, pid=2, window=8))
    await it.tool.look_for_speech()
    it.driver.on["type_text"] = lambda: setattr(it.driver, "window", Front(2, "Other", 8))
    out = await it.tool.run(fill_in(*then["steps"]))
    assert pressed_where(it) == [("제목", 7, 0)] and it.driver.count("raise_window") == 0
    # A name that two windows had on the first look says of neither that it changed.
    assert ("The screen changed" in out.content) is ("mark" in then["steps"][0])
    assert ("is not finished" in out.content) is ("mark" not in then["steps"][0])


@pytest.mark.parametrize("then", [mark(2), click("인쇄")], ids=["number", "name"])
async def test_a_button_in_a_window_that_was_never_in_front_has_not_changed(then):
    it = form("인쇄")
    it.driver.found[1] = replace(it.driver.found[1], window=8)
    await it.tool.look_for_speech()
    out = await it.tool.run(fill_in(*then["steps"]))
    assert it.driver.pressed == ["제목"]
    assert "The screen changed" not in out.content and "is not finished" in out.content


@pytest.mark.parametrize("wait", [False, True])
async def test_a_dialog_over_a_window_the_batch_brought_forward_is_a_change(wait):
    """The window in front counts as the last step left it, not as the batch began."""
    it = form("인쇄", "확인")
    it.driver.window = Front(1, "Finder", 9)
    await it.tool.look_for_speech()
    it.driver.on["press"] = lambda: another_window(it)
    pause = [{"action": "wait", "effect": "none"}] if wait else []
    out = await it.tool.run({"steps": [*mark(2)["steps"], *pause, *mark(3)["steps"]]})
    assert it.driver.pressed == ["인쇄"] and it.driver.count("raise_window") == 1
    assert told_of_the_change(out.content, "1 more step, beginning with click \"확인\".")


async def test_a_window_that_was_not_all_listed_matters_only_to_what_is_in_it():
    it = form("저장")
    it.driver.windows_unread = frozenset({(2, 8)})
    await it.tool.look_for_speech()
    await it.tool.run(fill_in(*mark(2)["steps"]))
    assert it.driver.pressed == ["제목", "저장"]


async def test_a_name_that_may_have_been_in_a_window_not_all_listed_is_left_to_the_model():
    it = form("저장")
    it.driver.windows_unread = frozenset({(2, 8)})
    await it.tool.look_for_speech()
    it.driver.on["type_text"] = lambda: setattr(it.driver, "windows_unread", frozenset())
    await it.tool.run(fill_in(*click("저장")["steps"]))
    assert it.driver.pressed == ["제목"]


async def test_one_of_two_alike_is_left_to_the_model_even_when_the_other_goes():
    it = form("저장", "저장")
    await it.tool.look_for_speech()
    it.driver.on["type_text"] = lambda: it.driver.found.pop()
    await it.tool.run(fill_in(*mark(2)["steps"]))
    assert it.driver.pressed == ["제목"]


async def test_a_name_the_model_had_not_seen_is_left_to_it():
    """Such as the button of a dialog the batch itself opens."""
    it = form("저장")
    await it.tool.look_for_speech()
    it.driver.on["type_text"] = lambda: it.driver.found.append(
        Control(9, "button", "확인", 0, 0, 10, 10, pid=1, window=7)
    )
    await it.tool.run(fill_in(*click("확인")["steps"]))
    assert it.driver.pressed == ["제목"]


@pytest.mark.parametrize(
    "then",
    [mark(2), click("삭제"), mark(3, "delete"), mark(3, "pay"),
     {"steps": [*mark(3)["steps"], *keys("cmd+backspace")["steps"]]}],
    ids=["by its name", "named", "delete", "pay", "a chord after it"],
)
async def test_a_waiting_step_that_needs_a_yes_is_not_sent_here(then):
    it = form("삭제", "저장")
    await it.tool.look_for_speech()
    out = await it.tool.run(fill_in(*then["steps"]))
    assert it.driver.acts() == ["press", "type_text"]
    assert "is not finished" in out.content
    # Sent again on the new pictures it is held and asked about, as ever.
    again = {"steps": [{**each, "mark": each["mark"] + 3} if "mark" in each else each
                       for each in then["steps"]]}
    assert (await it.tool.run(again)).content.startswith("Not sent. This would ")
    assert it.driver.acts() == ["press", "type_text"]


async def test_the_yes_to_a_batch_is_none_to_a_later_step_that_needs_one():
    it = form("삭제", "저장", "휴지통")
    await it.tool.look_for_speech()
    batch = {"steps": [*mark(2)["steps"], *mark(3)["steps"], *mark(4)["steps"]]}
    await it.tool.run(batch)
    out = await yes(it, batch)
    assert it.driver.pressed == ["삭제", "저장"]
    assert "is not finished: 1 more step waited" in out.content


@pytest.mark.parametrize("when", ["the typing", "the look", "the next press"])
async def test_the_owner_speaking_stops_the_rest_of_a_batch_finished_here(when):
    it = form("굵게", "저장")
    await it.tool.look_for_speech()
    if when == "the look":
        it.looker.on_look = it.tool.owner_spoke
    else:
        method = "type_text" if when == "the typing" else "press"

        def speak() -> None:
            if when == "the typing" or it.driver.pressed == ["제목"]:
                it.tool.owner_spoke()

        it.driver.on[method] = speak
    out = await it.tool.run(fill_in(*mark(2)["steps"], *mark(3)["steps"]))
    assert it.driver.pressed == ["제목", "굵게"][: 1 + (when == "the next press")]
    assert out.content.endswith("do nothing more unless the owner asked for more.")
    assert "send" not in out.content


async def test_steps_that_had_all_gone_out_when_the_owner_spoke_are_said_to_have():
    """The daemon said that it stopped, and not that 저장 had been pressed (4 of 4 runs)."""
    it = form("저장")
    await it.tool.look_for_speech()

    def speak() -> None:
        if it.driver.pressed == ["제목"]:  # as 저장 is being pressed
            it.tool.owner_spoke()

    it.driver.on["press"] = speak
    out = await it.tool.run(fill_in(*mark(2)["steps"]))
    assert it.driver.pressed == ["제목", "저장"]
    assert out.content.startswith(
        "Sent: pressed '제목'.\nSent: typed 3 characters.\nSent: pressed '저장'.\n"
    )
    assert out.content.endswith(
        "\nThese are the owner's screens now. The owner spoke, but what is marked Sent had "
        "already gone out: tell them which steps those were, and do nothing more unless the "
        "owner asked for more."
    )
    assert out.content.count("These are the owner's screens now") == 1


async def test_words_just_before_a_waiting_click_stop_it():
    """Between the look and the press the window in front is read, twice."""
    it = form("저장")
    await it.tool.look_for_speech()
    it.looker.on_look = lambda: it.driver.on.update(front=it.tool.owner_spoke)
    out = await it.tool.run(fill_in(*mark(2)["steps"]))
    assert it.driver.pressed == ["제목"]
    assert "Stopped: the owner spoke. 2 of 3 steps were sent; 1 was not tried." in out.content
    assert out.content.endswith("do nothing more unless the owner asked for more.")


async def test_the_owner_typing_during_the_look_stops_the_waiting_click():
    it = form("저장")
    await it.tool.look_for_speech()

    def typed() -> None:
        it.driver.keys += 1

    it.looker.on_look = typed
    out = await it.tool.run(fill_in(*mark(2)["steps"]))
    assert it.driver.pressed == ["제목"] and "2 of 3 steps were sent" in out.content
    assert "The owner spoke" not in out.content
    assert out.content.endswith("do nothing more unless the owner asked for more.")


async def test_nothing_waiting_is_sent_after_a_step_that_was_not():
    it = form("저장")
    await it.tool.look_for_speech()

    def unknown() -> None:
        raise UnknownApp("없는앱")

    it.driver.on["open"] = unknown
    opened = {"action": "open", "effect": "none", "text": "없는앱"}
    out = await it.tool.run({"steps": [*mark(1)["steps"], opened, *mark(2)["steps"]]})
    assert it.driver.pressed == ["제목"] and "Not sent: nothing called" in out.content


async def test_nothing_is_looked_at_when_nothing_was_sent():
    it = rig("취소")
    out = await it.tool.run(click("저장"))
    assert out.content.startswith("Not sent:") and out.images == ()
    assert it.looker.looks == []


async def test_a_step_that_may_have_arrived_is_looked_at():
    it = rig("저장")

    def fail() -> None:
        raise RuntimeError("no answer")

    it.driver.on["press"] = fail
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
    assert it.driver.pressed == []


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
    assert it.driver.pressed == [] and it.tool.confirmation_pending()


async def test_a_number_on_a_delete_control_holds_and_the_question_names_it():
    it = rig("저장", "휴지통 비우기")
    await it.tool.look_for_speech()
    out = await it.tool.run(mark(2))
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert 'This would click #2 "휴지통 비우기". Ask' in out.content


async def test_a_confirmed_call_after_the_owner_spoke_runs_the_held_batch_once():
    it = rig("삭제")
    await it.tool.run(click("삭제", "delete"))
    out = await yes(it, click("삭제", "delete"))
    assert it.driver.pressed == ["삭제"]
    assert "Sent: pressed '삭제'" in out.content and NOTE in out.content
    assert [image.data for image in out.images] == [b"one", b"two"]
    assert not it.tool.confirmation_pending()
    again = await yes(it, click("삭제", "delete"))
    assert again.content.startswith("Not sent. This would") and it.driver.pressed == ["삭제"]


async def test_a_single_step_sent_flat_is_confirmed_the_same_way():
    it = rig("삭제")
    flat = click("삭제", "delete")["steps"][0]
    await it.tool.run(flat)
    assert "Sent: pressed '삭제'" in (await yes(it, flat)).content


async def test_a_confirmed_call_with_nothing_held_is_held_and_asked_about():
    it = rig("삭제")
    it.tool.new_request()
    out = await it.tool.run(confirmed(click("삭제", "delete")))
    assert out.content.startswith("Not sent. This would") and "confirmed set to true" in out.content
    assert it.driver.pressed == [] and it.tool.confirmation_pending()


async def test_the_model_cannot_confirm_its_own_question():
    """No new utterance since the ask-first result: it is held again, and asked again."""
    it = rig("삭제")
    call = click("삭제", "delete")
    await it.tool.run(call)
    for _ in range(2):
        out = await it.tool.run(confirmed(call))
        assert out.content.startswith("Not sent. This would")
        assert it.driver.pressed == [] and it.tool.confirmation_pending()
    assert "Sent: pressed '삭제'" in (await yes(it, call)).content


async def test_a_yes_that_does_not_count_is_asked_for_again_and_the_next_one_counts():
    """A sound was the first thing heard after the question. Told only what it had been told
    before the yes, the model said that something was broken (9 of 12)."""
    it = rig("삭제")
    call = click("삭제", "delete")
    asked = (await it.tool.run(call)).content
    it.tool.new_request()  # the sound
    out = await yes(it, call)
    assert out.content == f"{asked} {ASK_AGAIN}"
    assert it.driver.pressed == [] and it.tool.confirmation_pending()
    await yes(it, call)
    assert it.driver.pressed == ["삭제"]


async def test_the_utterance_that_asked_for_it_is_not_the_answer():
    """The request's own words began before the hold, so nothing marks it."""
    it = rig("삭제")
    call = click("삭제", "delete")
    it.tool.new_request()  # "이 파일 지워 줘"
    await it.tool.run(call)
    assert (await it.tool.run(confirmed(call))).content.startswith("Not sent. This would")
    assert it.driver.pressed == []


@pytest.mark.parametrize("began", ["before the call", "during the call"])
async def test_words_still_being_said_when_it_was_held_are_not_the_answer(began):
    """The conversation hands those words on as a new request once the result is out. They
    began before the question could be asked."""
    it = rig("삭제")
    call = click("삭제", "delete")
    if began == "before the call":
        it.tool.owner_spoke()
    else:
        it.driver.on["controls"] = it.tool.owner_spoke  # while the names are looked up
    await it.tool.run(call)
    it.driver.on.clear()
    it.tool.new_request()  # the rest of those words
    assert it.tool.confirmation_pending()
    assert (await it.tool.run(confirmed(call))).content.startswith("Not sent. This would")
    assert it.driver.pressed == []
    assert "Sent: pressed '삭제'" in (await yes(it, call)).content, "the next utterance is"


async def test_words_that_began_while_the_result_was_going_out_are_not_the_answer():
    it = rig("삭제")
    call = click("삭제", "delete")
    await it.tool.run(call)
    it.tool.owner_spoke()  # the conversation is still sending the result
    it.tool.new_request()
    assert (await it.tool.run(confirmed(call))).content.startswith("Not sent. This would")
    assert it.driver.pressed == []


async def test_an_answer_the_model_does_not_take_for_a_yes_runs_nothing_and_the_hold_lapses():
    now = Clock()
    it = rig("삭제", now=now)
    call = click("삭제", "delete")
    await it.tool.run(call)
    it.tool.new_request()  # "아니"
    assert it.driver.pressed == [] and it.tool.confirmation_pending()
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
    assert it.driver.pressed == []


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
    assert "Sent: pressed '삭제'" in (await it.tool.run(confirmed(call))).content


async def test_a_confirmed_call_after_a_minute_is_held_and_asked_about_again():
    now = Clock()
    it = rig("삭제", now=now)
    call = click("삭제", "delete")
    await it.tool.run(call)
    now.at += 61
    out = await yes(it, call)
    assert out.content.startswith("Not sent. This would") and it.driver.pressed == []
    assert it.tool.confirmation_pending()
    now.at += 59
    assert "Sent: pressed '삭제'" in (await yes(it, call)).content


async def test_a_confirmed_call_with_other_steps_is_a_new_hold_for_those_steps():
    it = rig("삭제", "휴지통 비우기")
    await it.tool.run(click("삭제", "delete"))
    out = await yes(it, click("휴지통 비우기", "delete"))
    assert 'This would click "휴지통 비우기" [delete]. Ask' in out.content
    assert it.driver.pressed == [] and it.tool.confirmation_pending()
    # The first is no longer held, and the owner has not spoken since the second was.
    assert (await it.tool.run(confirmed(click("삭제", "delete")))).content.startswith("Not sent.")
    assert it.driver.pressed == []
    await it.tool.run(click("휴지통 비우기", "delete"))
    await yes(it, click("휴지통 비우기", "delete"))
    assert it.driver.pressed == ["휴지통 비우기"]


@pytest.mark.parametrize(("asked", "again"), [("none", "delete"), ("delete", "none")])
async def test_a_yes_counts_when_the_model_changes_its_label(asked, again):
    """`effect` is what the model calls the step, not part of what would be done."""
    it = rig("삭제")
    await it.tool.look_for_speech()
    held = await it.tool.run(mark(1, asked))
    assert held.content.startswith("Not sent. This would")
    out = await yes(it, mark(1, again))
    assert "Sent: pressed '삭제'" in out.content and it.driver.pressed == ["삭제"]


@pytest.mark.parametrize("held", [True, False])
async def test_confirmed_on_a_batch_that_needs_no_yes_is_ignored(held):
    it = rig("삭제", "저장")
    if held:
        await it.tool.run(click("삭제", "delete"))
    out = await it.tool.run(confirmed(click("저장")))
    assert "Sent: pressed '저장'" in out.content and out.images
    assert it.driver.pressed == ["저장"] and not it.tool.confirmation_pending()


@pytest.mark.parametrize("value", ["true", 1, "yes", None, False])
async def test_only_true_confirms(value):
    it = rig("삭제")
    call = click("삭제", "delete")
    await it.tool.run(call)
    it.tool.new_request()
    out = await it.tool.run({**call, "confirmed": value})
    assert out.content.startswith("Not sent. This would") and it.driver.pressed == []


async def test_a_new_batch_while_one_is_held_drops_the_hold():
    it = rig("삭제", "저장")
    await it.tool.run(click("삭제", "delete"))
    it.tool.new_request()
    await it.tool.run(click("저장"))
    assert not it.tool.confirmation_pending()
    out = await it.tool.run(confirmed(click("삭제", "delete")))
    assert out.content.startswith("Not sent. This would")
    assert it.driver.pressed == ["저장"]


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


async def test_the_owner_starting_to_answer_does_not_make_the_held_number_old():
    it = rig("삭제")
    await it.tool.look_for_speech()
    await it.tool.run(mark(1, "delete"))
    it.tool.new_request()
    assert await it.tool.look_for_speech() is None
    out = await it.tool.run(confirmed(mark(1, "delete")))
    assert it.driver.pressed == ["삭제"] and "older picture" not in out.content


# --- numbers from an older picture --------------------------------------------


async def test_the_number_in_the_pictures_the_model_already_has_works_after_an_old_one():
    """It has them when it calls, and it answers the refusal from them, before any new ones
    could reach it. A look here would make that number old too."""
    it = rig("저장")
    await it.tool.look_for_speech()
    it.tool.look_given(await it.tool.look_for_speech())  # 1 is old now, 2 the same control
    it.looker.looks.clear()

    out = await it.tool.run(mark(1))
    assert out.content == (
        "Not sent: that number is from an older picture. Find it in the newest pictures you "
        "have and use the number drawn there with its name; if it has none, send its name with x "
        "and y."
    )
    assert out.images == () and it.looker.looks == []
    assert "Sent: pressed '저장'" in (await it.tool.run(mark(2))).content
    assert it.driver.pressed == ["저장"]


async def test_the_call_that_crosses_the_fresh_pictures_is_not_told_there_is_no_such_thing():
    """The model answers the second refusal from the pictures before it, as well."""
    it = rig("저장")
    await it.tool.look_for_speech()
    it.tool.look_given(await it.tool.look_for_speech())
    await it.tool.run(mark(1))
    assert (await it.tool.run(mark(1))).images  # 3 is on its way
    crossed = await it.tool.run(mark(2))
    assert "older picture" in crossed.content and "could not find" not in crossed.content
    assert "Sent: pressed '저장'" in (await it.tool.run(mark(3))).content


async def test_an_old_number_gets_one_fresh_look_and_then_the_owner_is_asked():
    it = rig("저장")
    await it.tool.look_for_speech()
    it.tool.look_given(await it.tool.look_for_speech())  # 1 is old now
    it.looker.looks.clear()

    assert (await it.tool.run(mark(1))).images == ()
    out = await it.tool.run(mark(1))
    assert out.content == (
        "Not sent: that number is from an older picture. These are the screens now. Use a "
        f"number drawn on them with its name; if what you want has none, send its name with x and "
        f"y.\n{NOTE}"
    )
    assert len(out.images) == 2 and it.looker.looks == [True]
    assert not out.images_in_result, "only the look after a batch was measured there"
    assert "do nothing more" not in out.content, "the step it was refused is still to be done"

    assert (await it.tool.run(mark(1))).images == ()
    again = await it.tool.run(mark(1))
    assert again.content == (
        "Not sent. Tell the owner you could not find it, and ask what to press."
    )
    assert again.images == () and it.looker.looks == [True]
    assert it.driver.acts() == []

    it.tool.new_request()
    assert "older picture" in (await it.tool.run(mark(1))).content


@pytest.mark.parametrize(
    "before", [[], [{"action": "move", "effect": "none", "x": 1, "y": 1}]]
)
async def test_an_old_number_on_a_delete_is_not_asked_about(before):
    """The question could not name what would go, and the yes could do nothing."""
    it = rig("저장")
    await it.tool.look_for_speech()
    await it.tool.look_for_speech()
    old = "Not sent: that number is from an older"
    for text in (old, old, old, "Not sent. Tell the owner"):
        out = await it.tool.run({"steps": [*before, *mark(1, "delete")["steps"]]})
        assert out.content.startswith(text)
        assert not it.tool.confirmation_pending() and it.driver.acts() == []


async def test_an_old_number_without_a_look_does_not_claim_pictures():
    it = rig("저장")
    it.looker.answers = False
    out = await it.tool.run(mark(1))
    assert out.images == () and "These are the screens now" not in out.content
    assert "No picture of the screens could be taken" in out.content


async def test_what_was_sent_before_an_old_number_is_still_reported():
    it = rig("저장")
    await it.tool.look_for_speech()
    # A look that was under way when the batch began.
    it.driver.on["move"] = it.looker._marks.reset
    move = {"action": "move", "effect": "none", "x": 1, "y": 1}
    out = await it.tool.run({"steps": [move, *mark(1)["steps"]]})
    assert out.content.startswith("Sent: moved the pointer to (1, 1).\nNot sent: that number")


# --- limits -------------------------------------------------------------------


async def test_the_same_batch_twice_in_a_row_is_skipped_once():
    it = rig("저장")
    await it.tool.run(click("저장"))
    skipped = await it.tool.run(click("저장"))
    assert it.driver.pressed == ["저장"] and skipped.images == ()
    assert skipped.content.startswith("Not sent: this is the batch that was just sent")
    await it.tool.run(click("저장"))
    assert it.driver.pressed == ["저장"] * 2
    it.tool.new_request()
    await it.tool.run(click("저장"))
    assert it.driver.pressed == ["저장"] * 3


async def test_an_old_number_in_between_ends_the_repeat():
    it = rig("저장")
    await it.tool.look_for_speech()
    await it.tool.run(click("저장"))  # its own look makes 1 old
    assert "older picture" in (await it.tool.run(mark(1))).content
    await it.tool.run(click("저장"))
    assert it.driver.pressed == ["저장"] * 2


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


async def test_a_new_voice_session_starts_from_1_with_nothing_held():
    it = rig("삭제")
    await it.tool.look_for_speech()
    await it.tool.run(mark(1))
    it.tool.new_session()
    assert it.looker.resets == 1 and not it.tool.confirmation_pending()
    await it.tool.look_for_speech()
    await it.tool.run(mark(1))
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
    tool = rig().tool
    assert isinstance(tool, Tool)
    assert tool.spec.name == DESKTOP_TOOL_NAME and tool.risk == "guarded"
    assert tool.preview({"steps": [*keys("cmd+s")["steps"], *click("저장", "send")["steps"]]}) == (
        'press "cmd+s"; click "저장" [send]'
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
    assert it.driver.pressed == ["삭제"]
    assert result.ok and result.images and result.name == DESKTOP_TOOL_NAME
    assert result.images_in_result
    assert len(rows) == 2 and all(row["tool"] == DESKTOP_TOOL_NAME for row in rows)
    ran = [row for row in rows if "Sent: pressed '삭제'" in (row["output_excerpt"] or "")]
    assert len(ran) == 1 and ran[0]["ran"] and ran[0]["preview"] == 'click "삭제" [delete]'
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
    it = form("저장")
    await it.tool.look_for_speech()
    async with audited(it, tmp_path) as (companion, store):
        call = ToolCall(id="1", name=DESKTOP_TOOL_NAME, arguments=fill_in(*mark(2)["steps"]))
        await companion.run_tools([call], **OWNER)
        (row,) = store.recent_tool_calls()
    assert row["preview"].endswith('click #2 "저장"')
    for sent in ("pressed '제목'", "typed 3 characters", "pressed '저장'"):
        assert f"Sent: {sent}." in row["output_excerpt"]


async def test_a_batch_cancelled_after_a_waiting_click_says_all_that_was_sent(tmp_path: Path):
    it = form("저장")
    await it.tool.look_for_speech()
    loop, pressed = asyncio.get_running_loop(), asyncio.Event()

    def press() -> None:
        if it.driver.pressed == ["제목"]:
            it.looker.settling = 30
            loop.call_soon_threadsafe(pressed.set)

    it.driver.on["press"] = press
    async with audited(it, tmp_path) as (companion, store):
        call = ToolCall(id="1", name=DESKTOP_TOOL_NAME, arguments=fill_in(*mark(2)["steps"]))
        running = asyncio.create_task(companion.run_tools([call], **OWNER))
        await asyncio.wait_for(pressed.wait(), 5)
        await asyncio.sleep(0.05)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        (row,) = store.recent_tool_calls()
    for sent in ("pressed '제목'", "typed 3 characters", "pressed '저장'"):
        assert f"Sent: {sent}." in row["output_excerpt"]


async def test_a_batch_cancelled_before_anything_was_sent_claims_nothing(tmp_path: Path):
    it = rig("저장")
    await it.tool.run(keys("z"))
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def hang() -> None:
        loop.call_soon_threadsafe(started.set)
        release.wait(5)

    it.driver.on["controls"] = hang  # while the names are looked up
    async with audited(it, tmp_path) as (companion, store):
        call = ToolCall(id="1", name=DESKTOP_TOOL_NAME, arguments=click("저장"))
        running = asyncio.create_task(companion.run_tools([call], **OWNER))
        await asyncio.wait_for(started.wait(), 5)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        release.set()
        (row,) = store.recent_tool_calls()
    assert "Sent" not in row["output_excerpt"] and it.driver.pressed == []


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
    assert not result.ok and it.driver.pressed == []

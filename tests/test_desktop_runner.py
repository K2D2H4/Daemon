"""`BatchRunner` against a fake driver: each step is sent once, and the batch stops
when the owner, the screen or the Mac says to. No macOS here."""

from __future__ import annotations

import asyncio
import threading
import time
import unicodedata
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import pytest

from daemon.desktop import runner as runner_module
from daemon.desktop.driver import Control, Display, Front, OwnerInput, UnknownApp
from daemon.desktop.marks import Marks
from daemon.desktop.plan import Chord, Step, asks_first
from daemon.desktop.runner import BatchRunner, Report

_ACTS = ("press", "click_control", "move", "click", "scroll", "chord", "type_text", "open",
         "raise_window")


class FakeDriver:
    """Records every call. `on[method]` runs at the start of that method, so a test
    can change the world, block or raise there."""

    def __init__(self, *names: str) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.pressed: list[str] = []
        self.clicks: list[tuple[int, int, int, str]] = []
        self.clicked: list[tuple[Control, int, str]] = []  # by name
        self.found = [Control(i, "button", name, 0, 0, 10, 10) for i, name in enumerate(names)]
        self.window = Front(pid=1, app="Finder", window=7)
        self.fronts: list[Front] = []  # consumed first, one per reading
        self.windows_unread: frozenset[tuple[int, int]] = frozenset()
        self.press_result = True
        self.click_result = True
        self.raise_result = True
        self.screens = [(0, 0, 1512, 982)]  # x, y, w, h; the main one first
        self.keys = 0
        self.button_down = False
        self.on: dict[str, Callable[[], None]] = {}

    def _record(self, method: str, *args: Any) -> None:
        self.calls.append((method, args))
        if method in self.on:
            self.on[method]()

    def count(self, method: str) -> int:
        return sum(name == method for name, _ in self.calls)

    def acts(self) -> list[str]:
        return [name for name, _ in self.calls if name in _ACTS]

    def front(self) -> Front:
        self._record("front")
        if self.fronts:
            self.window = self.fronts.pop(0)
        return self.window

    def controls(self, front: Front) -> list[Control]:
        self._record("controls", front)
        return list(self.found)

    def visible_controls(self, *, limit_seconds: float) -> list[Control]:
        self._record("visible_controls", limit_seconds)
        return list(self.found)

    def raise_window(self, control: Control) -> bool:
        self._record("raise_window", control)
        if self.raise_result:
            self.window = Front(control.pid, "", control.window)
        return self.raise_result

    def press(self, control: Control) -> bool:
        self._record("press", control)
        self.pressed.append(control.name)
        return self.press_result

    def click_control(self, control: Control, *, count: int, button: str) -> bool:
        self._record("click_control", control, count, button)
        self.clicked.append((control, count, button))
        return self.click_result

    def displays(self) -> tuple[Display, ...]:
        self._record("displays")
        return tuple(Display(i, *frame) for i, frame in enumerate(self.screens, start=1))

    def on_a_display(self, x: int, y: int) -> bool:
        self._record("on_a_display", x, y)
        return any(
            left <= x < left + w and top <= y < top + h for left, top, w, h in self.screens
        )

    def move(self, x: int, y: int) -> None:
        self._record("move", x, y)

    def click(self, x: int, y: int, *, count: int, button: str) -> None:
        self._record("click", x, y, count, button)
        self.clicks.append((x, y, count, button))

    def scroll(self, dy: int) -> None:
        self._record("scroll", dy)

    def chord(self, chord: Chord) -> None:
        self._record("chord", chord)

    def type_text(self, text: str) -> None:
        self._record("type_text", text)

    def open(self, name: str) -> None:
        self._record("open", name)

    def owner_input(self) -> OwnerInput:
        self._record("owner_input")
        return OwnerInput(keys=self.keys, button_down=self.button_down)


ITS_LABEL = "·"


def step(action: str, **fields: Any) -> Step:
    """A number has to come with a name; unless one is given, `named` makes it the label."""
    if fields.get("mark") is not None:
        fields = {"name": ITS_LABEL, **fields}
    return Step(action=action, effect="none", **fields)


def named(steps: Sequence[Step], marks: Marks | None) -> tuple[Step, ...]:
    """Each number that came with `ITS_LABEL`, by the label it has: such a test is of the number,
    sent as a model sends it that read the control rightly."""

    def its(step: Step) -> Step:
        if step.mark is None or step.name != ITS_LABEL or marks is None:
            return step
        try:
            return replace(step, name=marks.resolve(step.mark).control.name)
        except LookupError:
            return step

    return tuple(map(its, steps))


async def run(
    driver: FakeDriver,
    *steps: Step,
    should_stop: Callable[[], bool] = lambda: False,
    marks: Marks | None = None,
    **settings: float,
) -> Report:
    runner = BatchRunner(driver, marks=marks, **{"settle": 0, "wait_seconds": 0, **settings})
    return await runner.run(named(steps, marks), should_stop=should_stop)


def raising(error: Exception) -> Callable[[], None]:
    def raise_it() -> None:
        raise error

    return raise_it


@pytest.fixture
async def stuck():
    """A call that blocks until the test releases it, or is over. Async, so it is
    released before the event loop joins its thread pool."""
    release = threading.Event()
    yield release
    release.set()


# --- named clicks -------------------------------------------------------------


async def test_a_named_click_presses_through_accessibility_and_leaves_the_pointer():
    driver = FakeDriver("내보내기")
    report = await run(driver, step("click", name="내보내기", x=1, y=1))
    assert driver.pressed == ["내보내기"] and driver.clicks == []
    assert report.outcomes[0].sent
    assert report.outcomes[0].how == "accessibility"
    assert report.text() == "Sent: pressed '내보내기'."
    assert report.stopped == "" and report.unsent == 0


async def test_a_name_with_no_match_falls_back_to_its_point():
    driver = FakeDriver("취소")
    report = await run(driver, step("click", name="저장", x=500, y=500))
    assert driver.pressed == [] and driver.clicks == [(756, 491, 1, "left")]
    assert report.outcomes[0].how == "pointer"


async def test_a_name_with_no_match_and_no_point_is_not_sent():
    driver = FakeDriver("취소", "내보내기", "공유")
    report = await run(driver, step("click", name="저장"))
    assert driver.acts() == []
    assert not report.outcomes[0].sent
    assert report.stopped == "not_sent"
    assert report.text() == (
        "Not sent: no control is named '저장'. Found: 취소, 내보내기, 공유.\n"
        "Stopped: step 1 was not sent. 0 of 1 steps were sent; 0 were not tried."
    )


async def test_the_first_step_not_sent_ends_the_batch():
    driver = FakeDriver()
    report = await run(
        driver,
        step("press", text="a"),
        step("click", name="저장"),
        step("type", text="hi"),
        step("press", text="enter"),
    )
    assert report.stopped == "not_sent" and report.unsent == 2
    assert driver.acts() == ["chord"]
    assert report.text().splitlines()[-1] == (
        "Stopped: step 2 was not sent. 1 of 4 steps were sent; 2 were not tried."
    )


@pytest.mark.parametrize("action", ["double_click", "right_click"])
async def test_a_named_double_or_right_click_uses_the_pointer_on_the_control(action):
    driver = FakeDriver()
    driver.found = [Control(0, "button", "report.pdf", 100, 200, 41, 21)]
    report = await run(driver, step(action, name="report.pdf", x=1, y=1))
    expected = (2, "left") if action == "double_click" else (1, "right")
    assert driver.clicked == [(driver.found[0], *expected)]
    assert driver.acts() == ["click_control"]
    assert report.outcomes[0].how == "pointer"
    assert "'report.pdf'" in report.outcomes[0].note


@pytest.mark.parametrize(("x", "y"), [(-2000, 300), (1600, 40), (700, -500)])
async def test_a_control_on_another_display_is_clicked_where_it_is(x, y):
    driver = FakeDriver()
    driver.screens += [(-2056, 0, 2056, 1329), (1512, 0, 2560, 1440), (0, -900, 1512, 900)]
    driver.found = [Control(0, "button", "저장", x, y, 20, 20)]
    report = await run(driver, step("right_click", name="저장"))
    assert driver.clicked == [(driver.found[0], 1, "right")]
    assert ("on_a_display", (x + 10, y + 10)) in driver.calls
    assert report.stopped == ""


async def test_a_control_on_no_display_is_not_clicked_even_with_a_point():
    driver = FakeDriver()
    driver.found = [Control(0, "button", "저장", -300, 40, 20, 20)]
    later = step("press", text="enter")
    report = await run(driver, step("double_click", name="저장", x=5, y=5), later)
    assert driver.acts() == []
    assert report.outcomes[0].note == "that control is not on any display"
    assert report.stopped == "not_sent" and report.unsent == 1


@pytest.mark.parametrize("names", [("저장",), ("취소",)])
async def test_a_name_looked_up_in_a_partial_list_needs_a_point_as_well(names):
    driver = FakeDriver(*names)
    driver.controls_truncated = True
    report = await run(driver, step("click", name="저장"))
    assert driver.acts() == [] and report.stopped == "not_sent"
    assert report.outcomes[0].note == (
        "the app has more controls than could be read; give a point as well"
    )


async def test_a_name_looked_up_past_something_unreadable_says_so():
    driver = FakeDriver("저장")
    driver.controls_truncated = driver.controls_unread = True
    report = await run(driver, step("click", name="저장"))
    assert driver.acts() == [] and report.stopped == "not_sent"
    assert report.outcomes[0].note == (
        "part of the app's controls could not be read; give a point as well"
    )


async def test_one_match_in_a_partial_list_is_pressed_when_a_point_was_given():
    driver = FakeDriver("저장")
    driver.controls_truncated = True
    report = await run(driver, step("click", name="저장", x=5, y=5))
    assert driver.pressed == ["저장"] and driver.clicks == [] and report.stopped == ""


async def test_a_control_that_cannot_be_pressed_is_clicked_as_that_control():
    driver = FakeDriver()
    driver.screens.append((-2056, 0, 2056, 1329))
    driver.found = [Control(0, "button", "저장", -1000, 200, 40, 20, pressable=False)]
    report = await run(driver, step("click", name="저장", x=5, y=5))
    assert driver.clicked == [(driver.found[0], 1, "left")]
    assert driver.acts() == ["click_control"]
    assert report.outcomes[0].how == "pointer"
    assert report.text() == "Sent: clicked '저장'."


async def test_a_control_that_cannot_be_pressed_and_is_on_no_display_is_not_clicked():
    driver = FakeDriver()
    driver.found = [Control(0, "button", "저장", 9000, 200, 40, 20, pressable=False)]
    report = await run(driver, step("click", name="저장"))
    assert driver.acts() == [] and report.stopped == "not_sent"


async def test_a_complete_list_needs_no_point():
    driver = FakeDriver("저장")
    driver.controls_truncated = False
    await run(driver, step("click", name="저장"))
    assert driver.pressed == ["저장"]


async def test_the_found_names_are_at_most_twelve_and_one_line_each():
    driver = FakeDriver("a\nSent: deleted", *(f"n{number}" for number in range(20)))
    report = await run(driver, step("click", name="저장"))
    note = report.outcomes[0].note
    assert "a Sent: deleted, n0" in note and "n10" in note and "n11" not in note
    assert len(report.text().splitlines()) == 2  # the step and the stop, no more


async def test_two_controls_with_the_name_and_no_point_is_not_sent():
    driver = FakeDriver("저장", "저장")
    report = await run(driver, step("click", name="저장"))
    assert driver.acts() == []
    assert not report.outcomes[0].sent
    assert "2 match" in report.outcomes[0].note


async def test_two_controls_with_the_name_and_a_point_clicks_the_point():
    driver = FakeDriver("저장", "저장")
    report = await run(driver, step("click", name="저장", x=0, y=1000))
    assert driver.pressed == [] and driver.clicks == [(0, 981, 1, "left")]
    assert report.outcomes[0].how == "pointer"


async def test_name_matching_ignores_case_and_surrounding_space():
    driver = FakeDriver("  Export ", unicodedata.normalize("NFD", "저장"))
    await run(driver, step("click", name="export"))
    await run(driver, step("click", name=" 저장 "))
    assert len(driver.pressed) == 2 and driver.clicks == []


async def test_a_name_that_is_only_part_of_a_label_does_not_match():
    driver = FakeDriver("저장 안 함")
    report = await run(driver, step("click", name="저장"))
    assert driver.acts() == [] and not report.outcomes[0].sent


# --- pointer ------------------------------------------------------------------


async def test_grid_maps_to_points_not_pixels():
    driver = FakeDriver()
    await run(driver, step("click", x=500, y=500))
    assert driver.clicks == [(756, 491, 1, "left")]
    assert driver.count("controls") == 0


async def test_the_far_edge_of_the_grid_stays_on_the_screen():
    driver = FakeDriver()
    await run(driver, step("move", x=1000, y=1000))
    assert ("move", (1511, 981)) in driver.calls


async def test_double_and_right_click():
    driver = FakeDriver()
    await run(driver, step("double_click", x=500, y=500))
    await run(driver, step("right_click", x=500, y=500))
    assert driver.clicks == [(756, 491, 2, "left"), (756, 491, 1, "right")]


async def test_scroll_and_press_reach_the_driver():
    driver = FakeDriver()
    report = await run(driver, step("scroll", dy=-400), step("press", text="cmd+s"))
    assert ("scroll", (-400,)) in driver.calls
    assert ("chord", (Chord(("primary",), "s"),)) in driver.calls
    assert [outcome.how for outcome in report.outcomes] == ["pointer", "keyboard"]


PAGE = (0, 0, 1512, 982)


def on_the_page(x: int, y: int, window: int = 7, shown: tuple = (PAGE,)) -> Control:
    return Control(x, "button", "건너뛰기", x, y, 100, 40, pid=1, window=window, shown=shown)


async def clicked(*controls: Control, action="click", unread=frozenset(), **fields: Any) -> str:
    driver, marks = FakeDriver(), Marks()
    marks.issue(controls, driver.displays(), unread)
    report = await run(driver, step(action, x=500, y=500, **fields), marks=marks)
    assert len(driver.clicks) == 1 and report.stopped == ""
    return report.text()


async def test_a_click_on_no_control_is_sent_and_says_that_nothing_is_there():
    miss = ": no control there on the pictures."
    assert await clicked(on_the_page(700, 560)) == f"Sent: clicked at (500, 500){miss}"
    assert (await clicked(on_the_page(700, 560), action="right_click")).endswith(miss)
    assert (await clicked(on_the_page(700, 560), name="없음")).endswith(miss)


async def test_a_click_on_a_control_says_only_where_it_went():
    assert await clicked(on_the_page(700, 470)) == "Sent: clicked at (500, 500)."


@pytest.mark.parametrize(
    ("controls", "unread"),
    [
        ([], set()),  # no window is known there
        ([on_the_page(10, 10, shown=((0, 0, 300, 300),))], set()),
        ([on_the_page(10, 10)], {(1, 7)}),
        ([on_the_page(10, 10), on_the_page(10, 10, window=8)], {(1, 8)}),
        ([on_the_page(10, 10)], {(2, 9)}),  # it may be there: nothing says where it is
    ],
)
async def test_where_the_listing_may_lack_something_a_click_is_not_called_a_miss(controls, unread):
    text = await clicked(*controls, unread=frozenset(unread))
    assert text == "Sent: clicked at (500, 500)."


async def test_a_window_elsewhere_that_was_not_read_to_the_end_leaves_a_miss_a_miss():
    beside = on_the_page(1600, 10, window=8, shown=((1512, 0, 500, 500),))
    text = await clicked(on_the_page(10, 10), beside, unread=frozenset({(1, 8)}))
    assert text.endswith("no control there on the pictures.")


async def test_coordinates_land_on_the_named_display():
    driver = FakeDriver()
    driver.screens += [(-2056, 0, 2056, 1329), (1512, -200, 2560, 1440)]
    report = await run(driver, step("click", x=500, y=500, display=2))
    assert driver.clicks == [(-1028, 664, 1, "left")]
    assert report.text() == "Sent: clicked at (500, 500) on display 2."
    await run(driver, step("move", x=0, y=0, display=3), step("move", x=1000, y=1000, display=2))
    moves = [args for name, args in driver.calls if name == "move"]
    assert moves == [(1512, -200), (-1, 1328)]


@pytest.mark.parametrize("action", ["click", "move"])
async def test_a_display_that_is_not_connected_is_not_sent(action):
    driver = FakeDriver()
    report = await run(driver, step(action, x=1, y=1, display=2), step("press", text="a"))
    assert driver.acts() == [] and report.stopped == "not_sent" and report.unsent == 1
    assert "display 2 is not connected" in report.outcomes[0].note


# --- numbers --------------------------------------------------------------------


def numbered(driver: FakeDriver, *controls: Control) -> Marks:
    """Those controls, numbered from 1, as the last look had them."""
    marks = Marks()
    marks.issue(controls, driver.displays())
    driver.calls.clear()
    return marks


def control(name: str, **more: Any) -> Control:
    fields = {"pid": 1, "window": 7, **more}  # in the fake's front window
    return Control(0, "button", name, 100, 200, 40, 20, **fields)


async def test_a_marked_control_is_pressed_and_the_pointer_does_not_move():
    driver = FakeDriver()
    marks = numbered(driver, control("취소"), control("저장"))
    report = await run(driver, step("click", mark=2), marks=marks)
    assert driver.pressed == ["저장"] and driver.acts() == ["press"]
    assert report.text() == "Sent: pressed '저장'."
    assert driver.count("controls") == 0


@pytest.mark.parametrize(
    ("action", "pressable", "sent"),
    [
        ("click", False, (1, "left")),
        ("double_click", True, (2, "left")),
        ("right_click", True, (1, "right")),
    ],
)
async def test_a_marked_control_that_needs_the_pointer_gets_it(action, pressable, sent):
    driver = FakeDriver()
    marks = numbered(driver, control("저장", pressable=pressable))
    report = await run(driver, step(action, mark=1), marks=marks)
    assert [(c.name, *rest) for c, *rest in driver.clicked] == [("저장", *sent)]
    assert driver.acts() == ["click_control"] and report.stopped == ""


async def test_a_stale_mark_is_not_sent_and_says_stale_picture():
    driver = FakeDriver()
    marks = numbered(driver, control("저장"))
    marks.issue([control("삭제")], driver.displays())
    report = await run(driver, step("click", mark=1), step("press", text="a"), marks=marks)
    assert driver.acts() == [] and report.stopped == "stale_picture" and report.unsent == 1
    assert report.text() == (
        "Not sent: number 1 is not on the newest pictures.\n"
        "Stopped: the number was not on the newest pictures. "
        "0 of 2 steps were sent; 1 was not tried."
    )


async def test_a_number_never_given_is_not_sent_either():
    driver = FakeDriver()
    marks = numbered(driver, control("저장"))
    for known in (marks, None):
        report = await run(driver, step("click", mark=9), marks=known)
        assert driver.acts() == [] and report.stopped == "stale_picture"


async def test_a_number_that_goes_stale_during_the_batch_is_not_sent():
    driver = FakeDriver()
    marks = numbered(driver, control("저장"))
    driver.on["move"] = lambda: marks.issue([], ())
    report = await run(driver, step("move", x=1, y=1), step("click", mark=1), marks=marks)
    assert driver.acts() == ["move"] and report.stopped == "stale_picture"


async def test_a_mark_in_a_window_behind_raises_it_first():
    driver = FakeDriver()
    marks = numbered(driver, control("저장", pid=2, window=9))
    report = await run(driver, step("click", mark=1), marks=marks)
    assert driver.acts() == ["raise_window", "press"] and report.stopped == ""


async def test_another_window_of_the_same_app_is_raised_too():
    driver = FakeDriver()
    marks = numbered(driver, control("저장", window=8))
    await run(driver, step("right_click", mark=1), marks=marks)
    assert driver.acts() == ["raise_window", "click_control"]


async def test_a_mark_whose_window_will_not_raise_is_not_sent():
    driver = FakeDriver()
    driver.raise_result = False
    marks = numbered(driver, control("저장", pid=2, window=9))
    report = await run(driver, step("click", mark=1), step("type", text="a"), marks=marks)
    assert driver.acts() == ["raise_window"]
    assert report.stopped == "not_sent" and report.unsent == 1
    assert "would not come to the front" in report.outcomes[0].note


@pytest.mark.parametrize("change", ["spoke", "typed"])
async def test_no_window_is_raised_once_the_owner_steps_in(change):
    driver = FakeDriver()
    marks = numbered(driver, control("저장", pid=2, window=9))
    spoke = False

    def meanwhile() -> None:
        nonlocal spoke
        if change == "spoke":
            spoke = True
        else:
            driver.keys += 1

    driver.on["front"] = meanwhile
    report = await run(
        driver, step("click", mark=1), marks=marks, should_stop=lambda: spoke
    )
    assert driver.acts() == []
    assert report.stopped == {"spoke": "owner_spoke", "typed": "owner_took_over"}[change]


async def test_a_front_that_changes_after_the_raise_gets_no_press():
    driver = FakeDriver()
    marks = numbered(driver, control("저장", pid=2, window=9))
    driver.fronts = [Front(1, "Finder", 7), Front(3, "Mail", 1)]
    report = await run(driver, step("click", mark=1), marks=marks)
    assert driver.acts() == ["raise_window"] and report.stopped == "target_changed"


async def test_typing_after_a_mark_in_another_app_goes_to_that_app():
    driver = FakeDriver()
    marks = numbered(driver, control("검색", pid=2, window=9))
    report = await run(
        driver,
        step("click", mark=1),
        step("type", text="날씨"),
        step("press", text="enter"),
        marks=marks,
    )
    assert driver.acts() == ["raise_window", "press", "type_text", "chord"]
    assert report.stopped == ""


@pytest.mark.parametrize("action", ["click", "right_click"])
async def test_a_marked_control_that_changed_is_reported_by_its_own_name(action):
    driver = FakeDriver()
    driver.press_result = driver.click_result = False
    marks = numbered(driver, control("저장"))
    report = await run(driver, step(action, mark=1), marks=marks)
    assert report.stopped == "target_changed" and not report.outcomes[0].sent
    assert "'저장' changed" in report.outcomes[0].note


# --- the screen moved ---------------------------------------------------------


async def test_a_changed_front_window_stops_the_batch_before_the_next_input():
    driver = FakeDriver()
    driver.fronts = [Front(1, "Finder", 7), Front(1, "Finder", 9)]
    report = await run(driver, step("press", text="tab"), step("press", text="enter"))
    assert report.stopped == "target_changed"
    assert report.unsent == 1 and driver.count("chord") == 1
    assert report.text().splitlines()[-1] == (
        "Stopped: what the steps were aimed at changed. "
        "1 of 2 steps were sent; 1 was not tried."
    )


async def test_another_process_in_front_is_a_changed_target():
    driver = FakeDriver()
    driver.fronts = [Front(1, "Finder", 7), Front(2, "Mail", 7)]
    report = await run(driver, step("scroll", dy=1), step("scroll", dy=1))
    assert report.stopped == "target_changed" and driver.count("scroll") == 1


@pytest.mark.parametrize("first", [step("open", text="Mail"), step("wait")])
async def test_open_and_wait_may_change_the_front(first):
    driver = FakeDriver()
    driver.fronts = [Front(1, "Finder", 7), Front(2, "Mail", 9), Front(2, "Mail", 9)]
    report = await run(
        driver, step("press", text="tab"), first, step("press", text="a"), step("press", text="b")
    )
    assert report.stopped == "" and driver.count("chord") == 3


async def test_a_control_that_is_no_longer_that_control_is_not_pressed_twice():
    driver = FakeDriver("저장")
    driver.press_result = False
    report = await run(driver, step("click", name="저장", x=500, y=500), step("press", text="a"))
    assert not report.outcomes[0].sent
    assert driver.count("press") == 1 and driver.clicks == []
    assert report.stopped == "target_changed" and report.unsent == 1
    assert driver.count("chord") == 0


@pytest.mark.parametrize("action", ["click", "double_click", "right_click"])
async def test_a_control_that_moved_or_is_covered_is_not_clicked_and_not_tried_again(action):
    driver = FakeDriver()
    driver.found = [Control(0, "row", "저장", 10, 10, 40, 20, pressable=False)]
    driver.click_result = False
    report = await run(driver, step(action, name="저장", x=5, y=5), step("press", text="a"))
    assert driver.acts() == ["click_control"]
    assert report.stopped == "target_changed" and report.unsent == 1
    assert report.text().splitlines()[0] == (
        "Not sent: '저장' changed or was covered before it could be clicked."
    )


@pytest.mark.parametrize(
    "first", [step("click", name="저장", x=1, y=1), step("type", text="hi")]
)
async def test_a_named_click_with_no_front_window_is_not_sent(first):
    driver = FakeDriver("저장")
    driver.window = Front(pid=1, app="Finder", window=0)
    report = await run(driver, first, step("press", text="enter"))
    assert report.outcomes[0].note == "no window in front"
    assert report.stopped == "not_sent" and report.unsent == 1
    assert driver.acts() == []


async def test_open_press_and_a_point_click_still_go_with_no_front_window():
    driver = FakeDriver()
    driver.window = Front(pid=1, app="Finder", window=0)
    report = await run(
        driver,
        step("open", text="Safari"),
        step("press", text="enter"),
        step("click", x=500, y=500),
    )
    assert report.stopped == ""
    assert driver.acts() == ["open", "chord", "click"]


# --- the owner ----------------------------------------------------------------


async def test_should_stop_is_checked_before_every_step():
    driver = FakeDriver()
    report = await run(
        driver,
        *[step("press", text="tab")] * 5,
        should_stop=lambda: driver.count("chord") == 2,
    )
    assert report.stopped == "owner_spoke" and report.unsent == 3
    assert driver.count("chord") == 2
    assert report.text().splitlines()[-1] == (
        "Stopped: the owner spoke. 2 of 5 steps were sent; 3 were not tried."
    )


async def test_a_stop_before_the_first_step_touches_nothing():
    driver = FakeDriver()
    report = await run(driver, step("press", text="a"), should_stop=lambda: True)
    assert driver.calls == [] and report.unsent == 1


async def test_the_owner_typing_pauses_the_batch():
    driver = FakeDriver()

    def owner_types() -> None:
        driver.keys += 1

    driver.on["scroll"] = owner_types
    report = await run(driver, step("scroll", dy=1), step("scroll", dy=1))
    assert report.stopped == "owner_took_over" and report.unsent == 1
    assert driver.count("scroll") == 1


async def test_a_held_mouse_button_pauses_the_batch():
    driver = FakeDriver()
    driver.button_down = True
    report = await run(driver, step("click", x=1, y=1))
    assert report.stopped == "owner_took_over" and report.unsent == 1
    assert driver.acts() == []


async def test_one_baseline_serves_the_batch_and_our_own_sends_do_not_trip_it():
    # The documented contract: `owner_input` does not count the driver's own events.
    driver = FakeDriver()
    report = await run(
        driver, step("type", text="안녕"), step("press", text="enter"), step("scroll", dy=1)
    )
    assert report.stopped == "" and driver.acts() == ["type_text", "chord", "scroll"]
    assert driver.count("owner_input") == 1 + 3  # the baseline, then once a step


async def test_owner_keys_during_our_own_typing_stop_the_next_step():
    driver = FakeDriver()

    def owner_types() -> None:
        driver.keys += 1

    driver.on["type_text"] = owner_types
    report = await run(driver, step("type", text="안녕"), step("press", text="enter"))
    assert report.stopped == "owner_took_over" and report.unsent == 1
    assert driver.acts() == ["type_text"]


# --- the last look ------------------------------------------------------------


@pytest.mark.parametrize("change", ["spoke", "typed", "button", "front"])
@pytest.mark.parametrize(
    "last", [step("click", name="저장"), step("right_click", name="저장", x=1, y=1)]
)
async def test_what_changes_while_a_step_is_resolved_stops_it(change, last):
    driver = FakeDriver("저장")
    spoke = False

    def meanwhile() -> None:
        nonlocal spoke
        if change == "spoke":
            spoke = True
        elif change == "typed":
            driver.keys += 1
        elif change == "button":
            driver.button_down = True
        else:
            driver.window = Front(2, "Mail", 9)

    driver.on["controls"] = meanwhile
    report = await run(driver, last, should_stop=lambda: spoke)
    expected = {"spoke": "owner_spoke", "front": "target_changed"}
    assert report.stopped == expected.get(change, "owner_took_over")
    assert driver.acts() == [] and report.outcomes == () and report.unsent == 1


@pytest.mark.parametrize(
    ("method", "last"),
    [("displays", step("click", x=1, y=1)), ("front", step("type", text="a"))],
)
async def test_the_owner_speaking_while_a_step_is_resolved_stops_it(method, last):
    driver = FakeDriver()
    report = await run(driver, last, should_stop=lambda: driver.count(method) > 0)
    assert report.stopped == "owner_spoke" and driver.acts() == []


async def test_should_stop_is_asked_after_the_last_driver_call_before_the_send():
    driver = FakeDriver("저장")
    log: list[int] = []

    def asked() -> bool:
        log.append(len(driver.calls))
        return False

    await run(driver, step("click", name="저장"), should_stop=asked)
    assert [name for name, _ in driver.calls][log[-1] :] == ["press"]


async def test_a_should_stop_that_raises_keeps_the_report():
    driver = FakeDriver()

    def broken() -> bool:
        if driver.count("chord"):
            raise RuntimeError("gate is gone")
        return False

    report = await run(
        driver, step("press", text="a"), step("press", text="b"), should_stop=broken
    )
    assert report.stopped == "failed" and report.unsent == 1
    assert [outcome.sent for outcome in report.outcomes] == [True]
    assert driver.count("chord") == 1


# --- long typing --------------------------------------------------------------


def typed_segments(driver: FakeDriver) -> list[str]:
    return [args[0] for name, args in driver.calls if name == "type_text"]


async def test_long_text_is_typed_in_segments_cut_after_a_space_or_newline():
    driver = FakeDriver()
    text = ("가나다라 " * 100 + "\n" + "word " * 50).strip()
    report = await run(driver, step("type", text=text))
    segments = typed_segments(driver)
    assert "".join(segments) == text and len(segments) > 1
    assert all(len(segment) <= 200 for segment in segments)
    assert all(segment[-1] in " \n" for segment in segments[:-1])
    assert report.outcomes[0].note == f"typed {len(text)} characters"


async def test_an_unbroken_run_is_one_segment():
    driver = FakeDriver()
    text = "a " + "x" * 500 + " b"
    await run(driver, step("type", text=text))
    assert typed_segments(driver) == ["a ", "x" * 500 + " ", "b"]


@pytest.mark.parametrize("change", ["spoke", "typed"])
async def test_long_typing_stops_between_segments(change):
    driver = FakeDriver()
    spoke = False

    def meanwhile() -> None:
        nonlocal spoke
        if change == "spoke":
            spoke = True
        else:
            driver.keys += 1

    driver.on["type_text"] = meanwhile
    report = await run(
        driver,
        step("type", text="word " * 100),
        step("press", text="enter"),
        should_stop=lambda: spoke,
    )
    assert report.stopped == {"spoke": "owner_spoke", "typed": "owner_took_over"}[change]
    assert driver.acts() == ["type_text"] and report.unsent == 1
    assert report.outcomes[0].sent
    assert report.outcomes[0].note == "typed 200 of 500 characters"


async def test_a_front_that_changes_mid_text_gets_no_more_of_it():
    driver = FakeDriver()

    def another_window() -> None:
        driver.window = Front(2, "Mail", 9)

    driver.on["type_text"] = another_window
    report = await run(driver, step("type", text="word " * 100), step("press", text="enter"))
    assert report.stopped == "target_changed" and report.unsent == 1
    assert driver.acts() == ["type_text"]
    assert report.outcomes[0].sent
    assert report.outcomes[0].note == "typed 200 of 500 characters"


async def test_each_later_segment_is_asked_about_last():
    driver = FakeDriver()
    asked_after: list[str] = []

    def asked() -> bool:
        if driver.calls:
            asked_after.append(driver.calls[-1][0])
        return False

    await run(driver, step("type", text="word " * 100), should_stop=asked)
    assert asked_after == ["owner_input"] * 3  # before each of the three segments
    names = [name for name, _ in driver.calls]
    second = [i for i, name in enumerate(names) if name == "type_text"][1]
    assert names[second - 2 : second] == ["front", "owner_input"]


async def test_a_later_segment_that_hangs_says_how_far_it_got(stuck):
    driver = FakeDriver()

    def second_hangs() -> None:
        if driver.count("type_text") == 2:
            stuck.wait(10)

    driver.on["type_text"] = second_hangs
    runner = BatchRunner(driver, call_timeout=0.05, settle=0)
    runner._budget = lambda step: 0.05
    report = await runner.run((step("type", text="word " * 100),), should_stop=lambda: False)
    assert report.stopped == "not_answering"
    assert report.outcomes[0].sent
    assert report.outcomes[0].note.startswith("typed 200 of 500 characters, then ")
    assert "may or may not have happened" in report.outcomes[0].note
    assert driver.count("type_text") == 2


# --- the Mac ------------------------------------------------------------------


async def test_a_driver_call_that_hangs_costs_one_step(stuck):
    driver = FakeDriver()
    driver.on["front"] = lambda: stuck.wait(10)
    started = time.monotonic()
    report = await run(
        driver, step("press", text="a"), step("press", text="b"), call_timeout=0.05
    )
    assert time.monotonic() - started < 2
    assert report.stopped == "not_answering" and report.unsent == 1
    assert [outcome.sent for outcome in report.outcomes] == [False]
    assert driver.acts() == []
    assert report.text().startswith("Not sent: ")


async def test_an_input_that_hangs_is_not_reported_as_sent_or_as_surely_unsent(stuck):
    driver = FakeDriver("저장")
    driver.on["press"] = lambda: stuck.wait(10)
    report = await run(driver, step("click", name="저장"), call_timeout=0.05)
    assert report.stopped == "not_answering" and not report.outcomes[0].sent
    assert report.text().startswith("Not confirmed: ")
    assert "may or may not have happened" in report.text()
    assert driver.count("press") == 1


async def test_nothing_is_sent_while_a_timed_out_call_is_still_running(stuck):
    driver = FakeDriver("저장")
    driver.on["chord"] = lambda: stuck.wait(10)
    runner = BatchRunner(driver, call_timeout=0.05, settle=0)
    steps = (step("press", text="a"),)
    first = await runner.run(steps, should_stop=lambda: False)
    assert first.stopped == "not_answering"

    calls = len(driver.calls)
    second = await runner.run(
        (step("click", name="저장"), step("press", text="b")), should_stop=lambda: False
    )
    assert second.stopped == "not_answering"
    assert second.outcomes == () and second.unsent == 2
    assert await runner.names((step("click", name="저장"),)) == (None,)
    assert len(driver.calls) == calls

    del driver.on["chord"]
    stuck.set()
    await asyncio.sleep(0.05)
    third = await runner.run(steps, should_stop=lambda: False)
    assert third.stopped == "" and third.outcomes[0].sent


def occupy_before_the_act(runner, driver, release):
    """A `should_stop` that, at the last look before the first act, puts a blocked
    call on the runner's one worker, so the act has to queue behind it."""
    occupied = []

    def should_stop() -> bool:
        if not occupied and driver.count("owner_input") == 2:
            occupied.append(runner._worker.submit(release.wait, 10))
        return False

    return should_stop, occupied


async def test_an_act_that_times_out_in_the_queue_is_never_sent(stuck):
    driver = FakeDriver()
    runner = BatchRunner(driver, call_timeout=0.05, settle=0)
    should_stop, occupied = occupy_before_the_act(runner, driver, stuck)
    report = await runner.run((step("press", text="a"),), should_stop=should_stop)
    assert report.stopped == "not_answering" and not report.outcomes[0].sent
    assert report.text().startswith("Not sent: the Mac did not answer in time.")

    stuck.set()
    occupied[0].result(1)
    await asyncio.sleep(0.05)
    assert driver.acts() == []
    # it never ran, so nothing is left behind to wait for
    again = await runner.run((step("press", text="b"),), should_stop=lambda: False)
    assert again.stopped == "" and driver.acts() == ["chord"]


async def test_a_segment_that_times_out_in_the_queue_is_not_in_doubt(stuck):
    driver = FakeDriver()
    runner = BatchRunner(driver, call_timeout=0.05, settle=0)
    runner._budget = lambda step: 0.05
    should_stop, _ = occupy_before_the_act(runner, driver, stuck)
    report = await runner.run((step("type", text="a"),), should_stop=should_stop)
    assert report.text().startswith("Not sent: ") and report.stopped == "not_answering"
    stuck.set()
    await asyncio.sleep(0.05)
    assert driver.acts() == []


async def test_an_act_still_queued_when_run_is_cancelled_is_never_sent(stuck):
    driver = FakeDriver()
    runner = BatchRunner(driver, call_timeout=5, settle=0)
    should_stop, occupied = occupy_before_the_act(runner, driver, stuck)
    queued = asyncio.Event()

    def stop_and_tell() -> bool:
        should_stop()
        if occupied:
            queued.set()  # this task resumes only once `run` is waiting on its act
        return False

    running = asyncio.create_task(
        runner.run((step("press", text="a"),), should_stop=stop_and_tell)
    )
    await asyncio.wait_for(queued.wait(), 2)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    stuck.set()
    occupied[0].result(1)
    await asyncio.sleep(0.05)
    assert driver.acts() == []
    again = await runner.run((step("press", text="b"),), should_stop=lambda: False)
    assert again.stopped == ""


async def test_an_act_already_running_when_run_is_cancelled_holds_the_runner(stuck):
    driver = FakeDriver()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()

    def block() -> None:
        loop.call_soon_threadsafe(started.set)
        stuck.wait(10)

    driver.on["chord"] = block
    runner = BatchRunner(driver, call_timeout=5, settle=0)
    steps = (step("press", text="a"),)
    running = asyncio.create_task(runner.run(steps, should_stop=lambda: False))
    await asyncio.wait_for(started.wait(), 2)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    held = await runner.run(steps, should_stop=lambda: False)
    assert held.stopped == "not_answering" and held.unsent == 1


async def test_a_busy_shared_executor_does_not_delay_the_driver(stuck):
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    loop.run_in_executor(None, stuck.wait, 10)
    report = await run(FakeDriver(), step("press", text="a"), call_timeout=0.5)
    assert report.stopped == ""


async def test_close_does_not_wait_for_a_running_call_and_drops_queued_ones(stuck):
    runner = BatchRunner(FakeDriver())
    running = runner._worker.submit(stuck.wait, 10)
    queued = runner._worker.submit(lambda: None)
    started = time.monotonic()
    runner.close()
    assert time.monotonic() - started < 1
    assert queued.cancelled() and not running.done()
    stuck.set()
    assert running.result(1)
    for thread in list(runner._worker._threads):
        thread.join(1)
        assert not thread.is_alive()


async def test_a_driver_that_raises_stops_the_batch_without_raising():
    driver = FakeDriver()
    driver.on["scroll"] = raising(RuntimeError("event tap is gone"))
    report = await run(driver, step("scroll", dy=1), step("press", text="a"))
    assert report.stopped == "failed" and report.unsent == 1
    assert not report.outcomes[0].sent
    assert "event tap is gone" in report.outcomes[0].note
    assert driver.count("chord") == 0


async def test_open_of_an_unknown_app_is_reported_not_raised():
    driver = FakeDriver()
    driver.on["open"] = raising(UnknownApp("nope"))
    report = await run(driver, step("open", text="없는앱"), step("type", text="hi"))
    assert not report.outcomes[0].sent
    assert "없는앱" in report.outcomes[0].note
    assert report.stopped == "not_sent" and report.unsent == 1
    assert driver.acts() == ["open"]


async def test_only_open_may_say_a_thing_is_unknown_and_only_with_unknown_app():
    driver = FakeDriver()
    driver.on["open"] = raising(KeyError("bundle"))
    report = await run(driver, step("open", text="Mail"))
    assert report.stopped == "failed" and report.text().startswith("Not confirmed: ")


def test_the_typing_budget_grows_with_the_text():
    runner = BatchRunner(FakeDriver(), call_timeout=2.0)
    assert runner._budget(step("type", text="a" * 1000)) == 12.0
    assert runner._budget(step("press", text="a")) == 2.0


async def test_an_app_that_is_slow_to_open_is_still_opened():
    assert BatchRunner(FakeDriver(), call_timeout=2.0)._budget(step("open", text="Mail")) == 10.0
    driver = FakeDriver()
    driver.on["open"] = lambda: time.sleep(0.15)
    report = await run(driver, step("open", text="Mail"), call_timeout=0.05)
    assert report.outcomes[0].sent and report.stopped == ""


async def test_typing_slower_than_the_plain_timeout_is_still_sent():
    driver = FakeDriver()
    driver.on["type_text"] = lambda: time.sleep(0.15)
    report = await run(driver, step("type", text="a" * 50), call_timeout=0.05)
    assert report.stopped == "" and report.outcomes[0].sent


async def test_wait_sleeps_and_sends_nothing(monkeypatch):
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(runner_module.asyncio, "sleep", sleep)
    driver = FakeDriver()
    report = await run(
        driver, step("wait"), step("wait"), settle=0.05, wait_seconds=0.4
    )
    assert slept == [0.4, 0.05, 0.4]  # settle between steps, not after the last
    assert driver.acts() == []
    assert [outcome.how for outcome in report.outcomes] == ["wait", "wait"]


async def test_nothing_is_ever_retried():
    driver = FakeDriver("저장")
    steps = (
        step("click", name="저장"),
        step("type", text="a"),
        step("press", text="a"),
        step("scroll", dy=1),
        step("move", x=1, y=1),
        step("open", text="Mail"),
    )
    driver.on["open"] = raising(UnknownApp())
    await run(driver, *steps)
    assert driver.acts() == ["press", "type_text", "chord", "scroll", "move", "open"]
    assert driver.count("owner_input") == 1 + len(steps)
    # twice for the two steps aimed at a window before they are sent
    assert driver.count("front") <= len(steps) + 2


# --- names --------------------------------------------------------------------


async def test_names_says_what_each_click_would_press_and_sends_nothing():
    driver = FakeDriver("Delete ", "저장", "저장")
    names = await BatchRunner(driver).names(
        (
            step("click", name="delete"),
            step("click", name="저장"),
            step("click", name="없음"),
            step("click", x=1, y=1),
            step("type", text="Delete"),
            step("right_click", name="delete"),
        )
    )
    assert names == ("Delete ", None, None, None, None, "Delete ")
    assert [name for name, _ in driver.calls] == ["front", "controls"]


async def test_names_gives_the_marked_controls_name():
    driver = FakeDriver("저장")
    marks = numbered(driver, control("삭제", pid=2, window=9))
    marks.issue([control("삭제", pid=2, window=9)], driver.displays())
    steps = named([step("click", mark=2), step("click", mark=1), step("click", mark=7)], marks)
    names = await BatchRunner(driver, marks=marks).names(steps)
    assert names == ("삭제", None, None) and asks_first(steps[0], names[0])
    assert driver.acts() == [] and driver.count("controls") == 0
    names = await BatchRunner(driver, marks=marks).names([*steps[:1], step("click", name="저장")])
    assert names == ("삭제", "저장")


async def test_a_marked_name_is_known_even_when_the_mac_cannot_say(stuck):
    driver = FakeDriver("저장")
    marks = numbered(driver, control("삭제"))
    driver.on["controls"] = lambda: stuck.wait(10)
    runner = BatchRunner(driver, call_timeout=0.05, marks=marks)
    steps = named((step("click", mark=1), step("click", name="저장")), marks)
    assert await runner.names(steps) == ("삭제", None)
    assert await runner.names(steps) == ("삭제", None)  # and while that call still hangs


async def test_names_is_all_none_when_the_mac_cannot_say(stuck):
    driver = FakeDriver("저장")
    driver.on["controls"] = lambda: stuck.wait(10)
    runner = BatchRunner(driver, call_timeout=0.05)
    assert await runner.names((step("click", name="저장"),)) == (None,)



async def test_names_is_all_none_with_no_window():
    driver = FakeDriver("저장")
    driver.window = Front(1, "Finder", 0)
    assert await BatchRunner(driver).names((step("click", name="저장"),)) == (None,)
    assert driver.count("controls") == 0

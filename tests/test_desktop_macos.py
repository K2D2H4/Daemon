"""The macOS driver's pure parts. Nothing here touches accessibility, the pointer or the
keyboard; what only a real window can show is `evals/desktop_driver_live.py`."""

from __future__ import annotations

import contextlib
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from daemon.desktop import macos
from daemon.desktop.driver import Control, Front, UnknownApp
from daemon.desktop.macos import (
    MacDesktopDriver,
    control_from,
    control_kind,
    control_name,
    key_code,
    layout_key_code,
    typing_chunks,
)
from daemon.desktop.plan import KEYS, Chord


def _units(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def test_typing_chunks_never_split_a_grapheme():
    text = "안녕하세요 👍🏽 한글 조합 테스트" * 4
    chunks = typing_chunks(text)
    assert "".join(chunks) == text
    assert all(_units(c) <= 20 for c in chunks)
    assert not any(c.startswith("\U0001f3fd") for c in chunks)  # a skin-tone modifier never leads


@pytest.mark.parametrize(
    "grapheme",
    [
        "\u1112\u1161\u11ab",  # 한, decomposed
        "e\u0301",
        "👨\u200d👩\u200d👧",
        "🇰🇷",
        "❤\ufe0f",
        "\r\n",
    ],
)
def test_a_grapheme_stays_whole_wherever_the_cut_falls(grapheme):
    for lead in range(20):
        chunks = typing_chunks("a" * lead + grapheme * 9)
        assert "".join(chunks) == "a" * lead + grapheme * 9
        assert all(_units(c) <= 20 for c in chunks)
        assert all(c.lstrip("a").replace(grapheme, "") == "" for c in chunks)


def test_neighbouring_flags_are_cut_between_pairs():
    assert typing_chunks("🇰🇷" * 6) == ["🇰🇷" * 5, "🇰🇷"]


def test_a_single_grapheme_longer_than_the_limit_is_its_own_chunk():
    long = "e" + "\u0301" * 30
    assert typing_chunks("ab" + long + "cd") == ["ab", long, "cd"]


def test_nothing_to_type_is_no_chunks():
    assert typing_chunks("") == []


def test_key_codes_for_the_named_keys():
    named = {"enter": 36, "escape": 53, "tab": 48, "space": 49, "backspace": 51, "delete": 117}
    assert {key: key_code(key) for key in named} == named


def test_every_key_the_plan_accepts_has_its_own_code():
    assert len({key_code(key) for key in KEYS}) == len(KEYS)


def test_an_unknown_key_is_a_lookup_error():
    with pytest.raises(LookupError):
        key_code("hyper")


def test_a_letter_is_the_key_that_types_it_on_this_layout():
    dvorak = {8: "j", 34: "c"}  # the QWERTY c key types j; c is on the QWERTY i key
    assert layout_key_code("c", [dvorak]) == 34


def test_a_layout_that_types_no_latin_is_asked_with_command_and_then_ansi():
    hangul = {8: "ㅊ"}
    assert layout_key_code("c", [hangul, {8: "c"}]) == 8
    assert layout_key_code("c", [hangul]) == key_code("c")
    assert layout_key_code("c", []) == key_code("c")


def test_a_named_key_ignores_the_layout():
    assert layout_key_code("enter", [{0: "enter"}]) == 36


@pytest.mark.parametrize(
    ("role", "subrole", "kind"),
    [
        ("AXButton", None, "button"),
        ("AXLink", None, "link"),
        ("AXCheckBox", None, "checkbox"),
        ("AXCheckBox", "AXSwitch", "switch"),
        ("AXRadioButton", None, "radio"),
        ("AXRadioButton", "AXTabButton", "tab"),
        ("AXMenuItem", None, "menuitem"),
        ("AXTextField", None, None),
        ("AXTextField", "AXSecureTextField", None),
        ("AXGroup", None, None),
    ],
)
def test_which_elements_are_controls(role, subrole, kind):
    assert control_kind(role, subrole) == kind


def test_a_control_is_named_by_its_title_else_its_description():
    assert control_name("저장", "문서를 저장합니다") == "저장"
    assert control_name("  ", "닫기") == "닫기"
    assert control_name(None, None) == ""
    assert control_name(object(), "닫기") == "닫기"  # an attribute that failed to read


def test_a_frame_becomes_whole_points():
    assert control_from(3, "button", "저장", (10.4, 20.6), (112.0, 32.0)) == Control(
        ref=3, role="button", name="저장", x=10, y=21, w=112, h=32
    )


# --- what is posted, against a recording CoreGraphics ---------------------------

HOME = (-700.0, 40.0)  # the owner's pointer, on a display left of the main one
STALE = 0x100000  # the Command an event source remembers from the last chord


class FakeCG:
    """Constants are their own names, flags are bits. An event is a dict."""

    kCGEventFlagMaskCommand = 0x100000
    kCGEventFlagMaskShift = 0x20000
    kCGEventFlagMaskSecondaryFn = 0x800000
    kCGEventFlagMaskNumericPad = 0x200000

    def __init__(self) -> None:
        self.posted: list[dict[str, Any]] = []
        self.warps: list[tuple[float, float]] = []
        self.fail_on: Any = None  # raises after posting an event of this kind

    def __getattr__(self, name: str) -> str:
        if not name.startswith("kCG"):
            raise AttributeError(name)
        return name

    def CGEventCreate(self, source):
        return {}

    def CGEventGetLocation(self, event):
        return HOME

    def CGEventCreateMouseEvent(self, source, kind, point, button):
        return {"kind": kind, "at": point, "flags": STALE}

    def CGEventCreateKeyboardEvent(self, source, code, down):
        own = 0xA00000 if code == 126 else 0  # what an arrow carries by itself
        return {"kind": "down" if down else "up", "code": code, "flags": STALE | own}

    def CGEventCreateScrollWheelEvent(self, source, unit, wheels, amount):
        return {"kind": "scroll", "amount": amount, "flags": STALE}

    def CGEventSetIntegerValueField(self, event, field, value):
        event[field] = value

    def CGEventKeyboardSetUnicodeString(self, event, units, text):
        event["text"] = text

    def CGEventGetFlags(self, event):
        return event["flags"]

    def CGEventSetFlags(self, event, flags):
        event["flags"] = flags

    def CGEventPost(self, tap, event):
        self.posted.append({**event, "tap": tap})
        if event["kind"] == self.fail_on:
            raise OSError("the middle failed")

    def CGWarpMouseCursorPosition(self, point):
        self.warps.append(point)

    def kinds(self) -> list[str]:
        return [event["kind"] for event in self.posted]


@pytest.fixture
def driver(monkeypatch):
    """The driver without its `__init__`, which is what reaches macOS."""
    monkeypatch.setattr(macos.time, "sleep", lambda seconds: None)
    made = object.__new__(MacDesktopDriver)
    made._cg = FakeCG()
    made._source = None
    made._pool = contextlib.nullcontext
    made._layouts = lambda command: []
    made._flags = {"primary": 0x100000, "shift": 0x20000}
    return made


def test_a_double_click_is_two_counted_pairs_and_the_pointer_goes_home(driver):
    driver.click(-1000, 5, count=2, button="left")
    down, up = "kCGEventLeftMouseDown", "kCGEventLeftMouseUp"
    assert driver._cg.kinds() == [down, up, down, up]
    assert [event["kCGMouseEventClickState"] for event in driver._cg.posted] == [1, 1, 2, 2]
    assert {event["at"] for event in driver._cg.posted} == {(-1000, 5)}
    assert driver._cg.warps == [(-1000, 5), HOME]


def test_a_mouse_down_that_fails_still_gets_its_up_and_the_pointer_goes_home(driver):
    driver._cg.fail_on = "kCGEventRightMouseDown"
    with pytest.raises(OSError):
        driver.click(1, 2, count=1, button="right")
    assert driver._cg.kinds() == ["kCGEventRightMouseDown", "kCGEventRightMouseUp"]
    assert driver._cg.warps[-1] == HOME


@pytest.mark.parametrize(
    "act",
    [
        lambda driver: driver.type_text("가나다"),
        lambda driver: driver.chord(Chord(("primary",), "a")),
    ],
)
def test_a_key_down_that_fails_still_gets_its_up(driver, act):
    driver._cg.fail_on = "down"
    with pytest.raises(OSError):
        act(driver)
    assert driver._cg.kinds() == ["down", "up"]


def test_every_event_has_its_own_modifiers_and_never_the_remembered_ones(driver):
    driver.click(1, 2, count=1, button="left")
    driver.move(1, 2)
    driver.scroll(400)
    driver.type_text("한글 " * 10)
    assert {event["flags"] for event in driver._cg.posted} == {0}
    driver._cg.posted.clear()
    driver.chord(Chord(("shift",), "up"))
    assert {event["flags"] for event in driver._cg.posted} == {0xA00000 | 0x20000}


def test_everything_goes_to_the_tap_that_is_not_counted_as_the_owner(driver):
    driver.click(1, 2, count=1, button="left")
    driver.type_text("z")
    driver.chord(Chord(("primary",), "a"))
    assert {event["tap"] for event in driver._cg.posted} == {"kCGSessionEventTap"}


def test_a_positive_scroll_turns_the_wheel_down(driver):
    driver.scroll(400)
    assert [event["amount"] for event in driver._cg.posted] == [-400]


# --- open -----------------------------------------------------------------------


@pytest.fixture
def ran(monkeypatch):
    runs = SimpleNamespace(argv=[], code=0)

    def run(argv, **kwargs):
        runs.argv.append(argv)
        return subprocess.CompletedProcess(argv, runs.code)

    monkeypatch.setattr(macos.subprocess, "run", run)
    return runs


def test_open_passes_the_name_as_one_argument(driver, ran):
    driver.open("Google Chrome; rm -rf ~")
    assert ran.argv == [["/usr/bin/open", "-a", "Google Chrome; rm -rf ~"]]


def test_open_of_a_folder_word_opens_that_folder(driver, ran):
    driver.open(" Downloads ")
    assert ran.argv == [["/usr/bin/open", str(Path.home() / "Downloads")]]


@pytest.mark.parametrize("name", ["/etc/hosts", "../x.command", "~", "~/x", ".hidden", "a/b"])
def test_a_path_is_never_opened(driver, ran, name):
    with pytest.raises(UnknownApp):
        driver.open(name)
    assert ran.argv == []


def test_open_of_nothing_by_that_name_is_unknown(driver, ran):
    ran.code = 1
    with pytest.raises(UnknownApp):
        driver.open("없는앱")


# --- the walk, against a tree of plain data -------------------------------------


class FakeAX:
    """An element is a dict of attributes; "silent" is one whose reads time out."""

    AXValueRef = type("AXValueRef", (), {})
    kAXValueCGPointType, kAXValueCGSizeType = "point", "size"

    def __init__(self, window, *, settable: bool = False) -> None:
        self.app = {"AXFocusedWindow": window}
        self.settable = settable
        self.set: list[str] = []
        self.reads = 0

    def AXUIElementCreateApplication(self, pid):
        return self.app

    def AXUIElementCopyAttributeValue(self, element, name, _):
        value = element.get(name)
        return (0, value) if value is not None else (-25212, None)

    def AXUIElementCopyMultipleAttributeValues(self, element, names, options, _):
        self.reads += 1
        if element.get("silent"):
            return -25204, None
        return 0, [element.get(name) for name in names]

    def AXUIElementCopyActionNames(self, element, _):
        return 0, element.get("actions", ())

    def AXUIElementSetAttributeValue(self, element, name, value):
        self.set.append(name)
        return 0 if self.settable else -25205

    def AXValueGetValue(self, value, kind, _):
        a, b = value
        return True, SimpleNamespace(x=a, y=b, width=a, height=b)


def button(name: str, **more: Any) -> dict[str, Any]:
    place = {"AXPosition": (-1000, 5), "AXSize": (20, 10)}
    return {"AXRole": "AXButton", "AXTitle": name, "actions": ("AXPress",), **place, **more}


def walk(driver, *children, node_budget=100, control_budget=100, **settings):
    driver._ax = FakeAX({"AXRole": "AXWindow", "AXChildren": list(children)}, **settings)
    driver._node_budget, driver._control_budget = node_budget, control_budget
    driver._asked_for_tree = {}
    return [control.name for control in driver.controls(Front(1, "", 1))]


def test_a_whole_window_is_a_complete_list(driver):
    group = {"AXRole": "AXGroup", "AXChildren": [button("저장")]}
    assert walk(driver, button("취소"), group) == ["취소", "저장"]
    assert driver.controls_truncated is False
    assert driver._ax.set == []  # never asked of an application that answered


@pytest.mark.parametrize("budget", [{"node_budget": 2}, {"control_budget": 1}])
def test_a_budget_that_cuts_the_walk_short_is_said(driver, budget):
    assert walk(driver, button("취소"), button("저장"), **budget) == ["취소"]
    assert driver.controls_truncated is True


def test_time_running_out_inside_an_element_is_said_and_asks_nothing_more(driver, monkeypatch):
    clock = iter([0.0, 0.0, 9.0])  # the start, the first look, then after its role is read
    monkeypatch.setattr(macos.time, "monotonic", lambda: next(clock, 9.0))
    assert walk(driver, button("취소")) == []
    assert driver.controls_truncated is True
    assert driver._ax.reads == 1


def test_an_element_that_does_not_answer_leaves_the_list_partial(driver):
    assert walk(driver, {"silent": True}, button("저장")) == ["저장"]
    assert driver.controls_truncated is True


def test_a_window_that_only_times_out_is_not_an_empty_one(driver):
    with pytest.raises(TimeoutError):
        walk(driver, {"silent": True})


def test_a_control_that_does_not_answer_the_press_is_not_a_changed_control(driver):
    saved = button("저장")
    walk(driver, saved)
    (control,) = driver.controls(Front(1, "", 1))
    driver._press_timeout = 0.25
    driver._ax.AXUIElementSetMessagingTimeout = lambda element, seconds: 0
    saved["silent"] = True
    with pytest.raises(TimeoutError):
        driver.press(control)


def test_an_electron_app_is_asked_once_and_an_empty_list_is_partial_while_it_builds(
    driver, monkeypatch
):
    now = [100.0]
    monkeypatch.setattr(macos.time, "monotonic", lambda: now[0])
    unready = button("저장", actions=("AXShowMenu",))
    assert walk(driver, unready, settable=True) == []
    assert driver.controls_truncated is True
    now[0] += 2
    assert driver.controls(Front(1, "", 1)) == [] and driver.controls_truncated is True
    unready["actions"] = ("AXPress",)
    assert [control.name for control in driver.controls(Front(1, "", 1))] == ["저장"]
    assert driver.controls_truncated is False
    unready["actions"] = ()
    now[0] += 60
    assert driver.controls(Front(1, "", 1)) == [] and driver.controls_truncated is False
    assert driver._ax.set == ["AXManualAccessibility"]


def test_an_app_that_has_no_such_switch_really_is_empty(driver):
    assert walk(driver) == []
    assert driver.controls_truncated is False

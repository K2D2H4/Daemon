"""The macOS driver's pure parts. Nothing here touches accessibility, the pointer or the
keyboard; what only a real window can show is `evals/desktop_driver_live.py`."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from daemon.desktop import macos
from daemon.desktop.driver import Control, Display, Front, OwnerInput, UnknownApp
from daemon.desktop.macos import (
    MacDesktopDriver,
    control_from,
    control_kind,
    control_name,
    key_code,
    layout_key_code,
    typing_chunks,
)
from daemon.desktop.marks import MAX_MARKS_PER_DISPLAY, Marks
from daemon.desktop.plan import KEYS, Chord, Step
from daemon.desktop.runner import BatchRunner, Report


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
        ("AXTextField", None, "field"),
        ("AXTextArea", None, "field"),
        ("AXPopUpButton", None, "popup"),
        ("AXMenuBarItem", None, "menu"),
        ("AXRow", "AXOutlineRow", "row"),
        ("AXStaticText", None, "text"),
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


@pytest.mark.parametrize(
    "role",
    ["AXTextField", "AXTextArea", "AXSearchField", "AXComboBox", "AXSecureTextField", "AXRow"],
)
def test_only_a_label_that_cannot_be_edited_has_its_value_read(role):
    assert macos.may_read_value("AXStaticText", None, False)
    assert not macos.may_read_value("AXStaticText", None, True)
    assert not macos.may_read_value("AXStaticText", "AXSecureTextField", False)
    assert not macos.may_read_value(role, None, False)


def test_a_name_taken_from_text_is_one_short_line():
    assert macos.name_from_text(" 분기\n보고서\u2028초안 ") == "분기 보고서 초안"
    assert macos.name_from_text("가" * 200) == "가" * 80
    assert macos.name_from_text(None) == "" and macos.name_from_text(3) == ""


def test_only_electron_and_chromium_are_switched_on():
    assert macos.tree_switch("com.tinyspeck.slackmacgap", True) == "AXManualAccessibility"
    assert macos.tree_switch("com.google.Chrome", False) == "AXEnhancedUserInterface"
    assert macos.tree_switch("com.apple.finder", False) is None
    assert macos.tree_switch("com.apple.Safari", False) is None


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
    kCGWindowListOptionOnScreenOnly, kCGWindowListExcludeDesktopElements = 1, 16

    def __init__(self) -> None:
        self.posted: list[dict[str, Any]] = []
        self.warps: list[tuple[float, float]] = []
        self.fail_on: Any = None  # raises after posting an event of this kind
        self.windows: list[dict[str, int]] = []  # front to back

    def CGWindowListCopyWindowInfo(self, options, relative_to):
        return self.windows

    def CGGetActiveDisplayList(self, most, ids, count):
        return 0, (1, 2), 2

    def CGDisplayIsBuiltin(self, display):
        return int(display in getattr(self, "builtin", ()))

    def CGDisplayBounds(self, display):
        x, width = {1: (0, 1512), 2: (-2056, 2056)}[display]
        return SimpleNamespace(
            origin=SimpleNamespace(x=x, y=0), size=SimpleNamespace(width=width, height=982)
        )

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
    made._seen, made._deadline = {}, float("inf")
    made._named, made._marked = {}, {}
    made._kit, made._kit_knows = None, []
    made._walkers = ThreadPoolExecutor(4)
    made._flags = {"primary": 0x100000, "shift": 0x20000}
    yield made
    made._walkers.shutdown(wait=False)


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


@pytest.mark.parametrize(
    ("point", "shown"),
    [
        ((0, 0), True),
        ((1511, 981), True),
        ((-2056, 0), True),
        ((1512, 0), False),
        ((0, 982), False),
        ((-2057, 5), False),
    ],
)
def test_a_point_is_on_a_display_up_to_its_edge(driver, point, shown):
    assert driver.on_a_display(*point) is shown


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
    """An element is a dict of attributes. "silent" is how many of its reads time out,
    "broken" the error its reads answer, "pid" its process when not the application's.

    Like macOS, it hands out a new object for an element each time one is asked for by
    place or as a parent: only "id" says that two are the same."""

    AXValueRef = type("AXValueRef", (), {})
    kAXValueCGPointType, kAXValueCGSizeType = "point", "size"

    def __init__(self, window, menu_bar=None) -> None:
        self.app = {"AXFocusedWindow": window, "AXMenuBar": menu_bar}
        self.app |= {"AXRole": "AXApplication", "id": "application"}
        self.set: list[tuple[str, Any]] = []
        self.set_answer = 0
        self.performed: list[str] = []
        self.asked: list[str] = []  # every attribute read, of any element
        self.reads = 0
        self.valued: list[Any] = []  # the role of everything asked for its AXValue
        self.over: Any = None  # what covers every point; the tree decides when None

    def AXUIElementCreateApplication(self, pid):
        return self.app

    def AXUIElementSetMessagingTimeout(self, element, seconds):
        return 0

    def AXUIElementCopyAttributeValue(self, element, name, _):
        if element.get("silent"):
            element["silent"] -= 1
            return -25204, None
        value = element.get(name)
        return (0, value) if value is not None else (-25212, None)

    def AXUIElementCreateSystemWide(self):
        return {}

    def CFEqual(self, one, other):
        return one["id"] == other["id"]

    def AXUIElementGetPid(self, element, _):
        return 0, element.get("pid", 1)

    def AXUIElementCopyElementAtPosition(self, system, x, y, _):
        """The deepest element with the point in it, the last of siblings on top."""
        if self.over is not None:
            return 0, dict(self.over)

        def under(element):
            for child in reversed(element.get("AXChildren", ())):
                if (found := under(child)) is not None:
                    return found
            (left, top), (width, height) = element["AXPosition"], element["AXSize"]
            here = left <= x < left + width and top <= y < top + height
            return element if here else None

        found = under(self.app["AXFocusedWindow"])
        return (0, dict(found)) if found is not None else (-25200, None)

    def parent(self, child):
        if self.CFEqual(child, self.app["AXFocusedWindow"]):
            return self.app
        queue = [self.app["AXFocusedWindow"]]
        for each in queue:
            if any(self.CFEqual(child, one) for one in each.get("AXChildren", ())):
                return dict(each)
            queue += each.get("AXChildren", ())
        return None

    def AXUIElementCopyMultipleAttributeValues(self, element, names, options, _):
        self.reads += 1
        if element.get("silent"):
            element["silent"] -= 1
            return -25204, None
        if element.get("broken"):
            return element["broken"], None
        self.asked += names
        if "AXValue" in names:
            self.valued.append(element["AXRole"])
        if names == ("AXParent",):
            return 0, [self.parent(element)]
        return 0, [element.get(name) for name in names]

    def AXUIElementCopyActionNames(self, element, _):
        return 0, element.get("actions", ())

    def AXUIElementIsAttributeSettable(self, element, name, _):
        return 0, element.get("editable" if name == "AXValue" else "settable", False)

    def AXUIElementPerformAction(self, element, action):
        self.performed.append(action)
        return 0

    def AXUIElementSetAttributeValue(self, element, name, value):
        self.set.append((name, value))
        return self.set_answer

    def AXValueGetValue(self, value, kind, _):
        a, b = value
        return True, SimpleNamespace(x=a, y=b, width=a, height=b)


FOREVER = 10**6
FRONT = Front(1, "", 1)


_ids = itertools.count()


def element(role: str, at=(-1000, 5), size=(20, 10), **attributes: Any) -> dict[str, Any]:
    return {"id": next(_ids), "AXRole": role, "AXPosition": at, "AXSize": size, **attributes}


def button(name: str, **more: Any) -> dict[str, Any]:
    return element("AXButton", **{"AXTitle": name, "actions": ("AXPress",), **more})


def look(driver, *children, menu_bar=None, node_budget=100, control_budget=100) -> list[Control]:
    window = element("AXWindow", at=(-1100, 0), size=(1900, 600), AXChildren=list(children))
    driver._ax = FakeAX(window, menu_bar)
    driver._node_budget, driver._control_budget = node_budget, control_budget
    driver._press_timeout = 0.25
    return driver.controls(FRONT)


def on_screen(pid: int, number: int, frame: tuple[int, ...], **more: Any) -> dict[str, Any]:
    """An entry of the window server's list."""
    bounds = dict(zip(("X", "Y", "Width", "Height"), frame, strict=True))
    return {
        "kCGWindowOwnerPID": pid,
        "kCGWindowLayer": more.get("layer", 0),
        "kCGWindowAlpha": more.get("alpha", 1),
        "kCGWindowNumber": number,
        "kCGWindowBounds": bounds,
    }


def walk(driver, *children, **settings) -> list[str]:
    return [control.name for control in look(driver, *children, **settings)]


def test_a_whole_window_is_a_complete_list(driver):
    group = element("AXGroup", AXChildren=[button("저장")])
    assert walk(driver, button("취소"), group) == ["취소", "저장"]
    assert driver.controls_truncated is False


@pytest.mark.parametrize("budget", [{"node_budget": 2}, {"control_budget": 1}])
def test_a_budget_that_cuts_the_walk_short_is_said(driver, budget):
    assert walk(driver, button("취소"), button("저장"), **budget) == ["취소"]
    assert driver.controls_truncated is True


def test_time_running_out_inside_an_element_is_said_and_asks_nothing_more(driver, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(macos.time, "monotonic", lambda: now[0])
    slow = button("취소")
    get = FakeAX.AXUIElementCopyMultipleAttributeValues

    def late(ax, element, *args):
        if element is slow:
            now[0] = 9.0  # its role came, and that was the last of the time
        return get(ax, element, *args)

    monkeypatch.setattr(FakeAX, "AXUIElementCopyMultipleAttributeValues", late)
    assert walk(driver, slow, button("저장")) == []
    assert driver.controls_truncated is True
    assert driver._ax.reads == 3  # two of the window, one of the button
    assert driver._deadline == float("inf")  # or no later read would ever be in time


def test_an_element_that_stalls_once_is_asked_again(driver):
    assert walk(driver, button("취소", silent=1), button("저장")) == ["저장", "취소"]
    assert driver.controls_truncated is False


def test_an_element_that_never_answers_leaves_the_list_partial(driver):
    assert walk(driver, button("취소", silent=FOREVER), button("저장")) == ["저장"]
    assert driver.controls_truncated is True


@pytest.mark.parametrize("error", [-25200, -25202])
def test_an_element_that_cannot_be_read_leaves_the_list_partial(driver, error):
    assert walk(driver, button("취소", broken=error), button("저장")) == ["저장"]
    assert driver.controls_truncated is True and driver.controls_unread is True
    assert walk(driver, button("취소"), button("저장"), control_budget=1) == ["취소"]
    assert driver.controls_truncated is True and driver.controls_unread is False


def test_a_single_read_is_tried_twice_and_then_is_a_timeout(driver):
    driver._ax = FakeAX(None)
    driver._ax.app["silent"] = 1
    assert driver._read(driver._ax.app, "AXFocusedWindow") is None
    driver._ax.app["silent"] = 2
    with pytest.raises(TimeoutError):
        driver._read(driver._ax.app, "AXFocusedWindow")


def test_an_app_that_does_not_name_its_window_has_its_topmost_one_in_front(driver):
    driver._ax = FakeAX(None)
    driver._cg.windows = [
        on_screen(pid, number, (0, 0, 9, 9), layer=layer)
        for pid, layer, number in ((2, 0, 10), (1, 25, 11), (1, 0, 12), (1, 0, 13))
    ]
    driver._ax.app["silent"] = FOREVER
    assert driver._focused_window_number(1) == 12
    assert driver._focused_window_number(3) == 0


def test_a_window_that_only_times_out_is_not_an_empty_one(driver):
    with pytest.raises(TimeoutError):
        walk(driver, button("취소", silent=FOREVER))


def test_a_named_control_that_offers_no_press_is_listed_for_the_pointer(driver):
    (found,) = look(driver, button("저장", actions=("AXShowMenu",)))
    assert found.name == "저장" and found.pressable is False


@pytest.mark.parametrize("role", ["AXStaticText", "AXImage"])
def test_content_is_a_control_only_when_it_offers_a_press(driver, role):
    plain = element(role, AXTitle="보고서")
    assert walk(driver, plain) == []
    assert walk(driver, plain | {"actions": ("AXPress",)}) == ["보고서"]


def test_a_row_and_the_text_in_it_are_one_control(driver):
    text = element("AXStaticText", AXTitle="보고서", actions=("AXPress",))
    row = element("AXRow", AXTitle="보고서", actions=("AXPress",), AXChildren=[text])
    assert [control.role for control in look(driver, row)] == ["row"]


def finder_row(filename: str) -> dict[str, Any]:
    field = element("AXTextField", AXFilename=filename, AXValue="편집 중", editable=True)
    date = element("AXStaticText", AXValue="어제")
    icon = element("AXImage", AXDescription="문서")
    cells = [element("AXCell", AXChildren=[icon, field]), element("AXCell", AXChildren=[date])]
    return element("AXRow", AXSubrole="AXOutlineRow", AXChildren=cells)


def test_a_file_in_a_list_is_one_control_named_by_its_file_name(driver):
    (found,) = look(driver, finder_row("보고서.pdf"))
    assert (found.role, found.name, found.pressable) == ("row", "보고서.pdf", False)
    assert "AXTextField" not in driver._ax.valued


def test_a_row_is_named_by_the_first_label_in_it(driver):
    labels = [element("AXStaticText", AXValue=text) for text in ("민지", "내일 봐")]
    row = element("AXRow", AXChildren=[element("AXCell", AXChildren=labels)])
    assert walk(driver, row) == ["민지"]
    assert set(driver._ax.valued) == {"AXStaticText"}


@pytest.mark.parametrize("role", ["AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"])
def test_what_is_typed_in_a_row_never_names_it(driver, role):
    inner = element("AXStaticText", AXValue="비밀")  # as some applications expose the content
    typed = element(role, AXValue="비밀", editable=True, AXChildren=[inner])
    secret = element("AXTextField", AXSubrole="AXSecureTextField", AXFilename="비밀")
    label = element("AXStaticText", AXValue="비밀", editable=True)
    assert walk(driver, element("AXRow", AXChildren=[typed, secret, label])) == []
    assert driver._ax.valued == []


def test_what_is_typed_in_a_combo_box_never_names_a_control_in_it(driver):
    typed = element("AXStaticText", AXValue="비밀", actions=("AXPress",))
    label = element("AXStaticText", AXValue="비밀")
    row = element("AXRow", actions=("AXPress",), AXChildren=[label])
    wrapped = element("AXGroup", AXChildren=[typed, row])
    box = element("AXComboBox", AXTitle="받는 사람", actions=("AXPress",), AXChildren=[wrapped])
    assert walk(driver, box) == ["받는 사람"]
    assert driver._ax.valued == []
    typed["AXTitle"] = "민지"  # a choice with a title of its own
    assert walk(driver, box) == ["받는 사람", "민지"]


def test_a_label_that_may_be_editable_is_not_read(driver, monkeypatch):
    monkeypatch.setattr(
        FakeAX, "AXUIElementIsAttributeSettable", lambda ax, element, name, _: (-25200, None)
    )
    row = element("AXRow", AXChildren=[element("AXStaticText", AXValue="비밀")])
    assert walk(driver, row) == []
    assert driver._ax.valued == []


def test_a_row_does_not_take_the_name_of_a_link_in_it(driver):
    text = element("AXStaticText", AXValue="보고서", at=(-1000, 5), size=(60, 10))
    link = element(
        "AXLink", size=(60, 10), AXTitle="보고서", actions=("AXPress",), AXChildren=[text]
    )
    (found,) = look(driver, element("AXRow", size=(800, 20), AXChildren=[link]))
    assert (found.role, found.pressable, found.w) == ("link", True, 60)


def test_a_row_does_not_take_the_name_of_text_that_can_be_pressed_itself(driver):
    text = element("AXStaticText", AXValue="보고서", actions=("AXPress",))
    (found,) = look(driver, element("AXRow", size=(800, 20), AXChildren=[text]))
    assert (found.role, found.pressable) == ("text", True)


def test_a_control_that_can_be_pressed_is_not_hidden_by_a_row_that_cannot(driver):
    link = element("AXLink", AXTitle="보고서", actions=("AXPress",))
    row = element("AXRow", AXTitle="보고서", AXChildren=[link])
    assert [(c.role, c.pressable) for c in look(driver, row)] == [("row", False), ("link", True)]
    row["actions"] = ("AXPress",)
    assert [c.role for c in look(driver, row)] == ["row"]


def test_a_close_button_in_a_tab_is_a_control_of_its_own(driver):
    tab = element("AXTab", AXTitle="메일", actions=("AXPress",), AXChildren=[button("닫기")])
    assert walk(driver, tab) == ["메일", "닫기"]


def test_a_label_that_can_be_pressed_is_named_by_its_text(driver):
    label = element("AXStaticText", AXValue="더 보기")
    assert walk(driver, label) == []
    assert driver._ax.valued == []  # nothing to press, so nothing was read
    assert walk(driver, label | {"actions": ("AXPress",)}) == ["더 보기"]


@pytest.mark.parametrize(
    "gone",
    [
        {"AXEnabled": False},
        {"AXHidden": True},
        {"AXSize": (0, 0)},
        {"AXPosition": (5000, 5)},  # on no display
    ],
)
def test_a_duplicate_nobody_can_see_does_not_hide_the_one_that_can_be(driver, gone):
    (found,) = look(driver, button("저장") | gone, button("저장", at=(100, 5)))
    assert found.x == 100


def test_what_is_scrolled_out_of_view_is_not_listed(driver):
    area = element(
        "AXScrollArea",
        at=(0, 0),
        size=(300, 100),
        AXChildren=[button("저장", at=(10, 50)), button("취소", at=(10, 400))],
    )
    assert walk(driver, area) == ["저장"]


def test_what_lies_outside_the_window_is_not_listed_but_its_popover_is(driver):
    outside = button("삭제", at=(-1000, 700))
    popover = element("AXPopover", at=(-1000, 650), size=(200, 200), AXChildren=[outside])
    assert walk(driver, button("저장"), outside) == ["저장"]
    assert walk(driver, button("저장"), popover) == ["저장", "삭제"]


def test_a_wrapper_without_a_size_is_looked_into_but_a_closed_menu_is_not(driver):
    wrapper = element("AXGroup", size=(500, 0), AXChildren=[button("저장")])
    closed = element("AXMenu", size=(0, 0), AXChildren=[button("삭제")])
    popup = element(
        "AXPopUpButton", AXTitle="정렬", actions=("AXPress",), AXChildren=[closed]
    )
    assert walk(driver, wrapper, popup) == ["정렬", "저장"]
    closed["AXSize"] = (100, 200)
    assert walk(driver, wrapper, popup) == ["정렬", "저장", "삭제"]


def test_the_menu_bar_comes_after_the_window(driver):
    item = element("AXMenuBarItem", AXTitle="파일", actions=("AXPress",))
    bar = element("AXMenuBar", AXChildren=[item])
    assert walk(driver, button("저장"), menu_bar=bar) == ["저장", "파일"]


def test_what_names_a_control_in_order(driver):
    label = {"AXTitle": "이메일"}
    field = element("AXTextField", settable=True, AXPlaceholderValue="you@", AXIdentifier="id7")
    assert walk(driver, field) == ["you@"]
    assert walk(driver, field | {"AXHelp": "도움말"}) == ["도움말"]
    assert walk(driver, field | {"AXHelp": "도움말", "AXTitleUIElement": label}) == ["이메일"]
    del field["AXPlaceholderValue"]
    assert walk(driver, field) == []  # an identifier is not a name
    assert "AXValue" not in driver._ax.asked


def test_a_password_field_is_asked_nothing_but_its_role(driver):
    secret = element("AXTextField", AXSubrole="AXSecureTextField", AXTitle="암호", settable=True)
    assert walk(driver, secret) == []
    assert driver._ax.asked[-2:] == ["AXRole", "AXSubrole"]


def test_pressing_a_field_gives_it_the_keyboard(driver):
    (field,) = look(driver, element("AXTextField", AXTitle="검색", settable=True))
    assert field.role == "field" and field.pressable
    assert driver.press(field) is True
    assert driver._ax.set == [("AXFocused", True)] and driver._ax.performed == []


def test_pressing_a_button_presses_it_and_a_changed_one_is_left_alone(driver):
    saved = button("저장")
    (control,) = look(driver, saved)
    assert driver.press(control) is True
    saved["AXTitle"] = "삭제"
    assert driver.press(control) is False
    assert driver._ax.performed == ["AXPress"]


# --- a named click by pointer ---------------------------------------------------


def named_click(driver, control: Control) -> bool:
    return driver.click_control(control, count=1, button="left")


def pointer_only(name: str, **more: Any) -> dict[str, Any]:
    return button(name, actions=(), **more)


async def run_click(driver, name: str) -> Report:
    """Through the real runner, which is what decides what to say about it."""
    driver.front = lambda: FRONT
    driver.owner_input = lambda: OwnerInput(0, False)
    runner = BatchRunner(driver)
    try:
        return await runner.run([Step("click", "none", name=name)], should_stop=lambda: False)
    finally:
        runner.close()


async def test_a_control_that_moved_after_it_was_listed_is_not_clicked(driver):
    saved = pointer_only("저장")
    look(driver, saved)
    listed = driver.controls

    def then_moves(front):
        found = listed(front)
        saved["AXPosition"] = (-900, 300)
        return found

    driver.controls = then_moves
    report = await run_click(driver, "저장")
    assert driver._cg.posted == [] and driver._cg.warps == []
    assert report.stopped == "target_changed" and not report.outcomes[0].sent


async def test_a_control_under_something_else_is_not_clicked(driver):
    look(driver, pointer_only("저장"), element("AXGroup", size=(500, 500)))
    report = await run_click(driver, "저장")
    assert driver._cg.posted == [] and report.stopped == "target_changed"


async def test_a_control_with_nothing_over_it_is_clicked_at_its_centre(driver):
    look(driver, pointer_only("저장"))
    report = await run_click(driver, "저장")
    assert {event["at"] for event in driver._cg.posted} == {(-990, 10)}
    assert len(driver._cg.posted) == 2
    assert report.text() == "Sent: clicked '저장'."


def test_a_named_click_keeps_its_count_and_button(driver):
    (control,) = look(driver, pointer_only("저장"))
    assert driver.click_control(control, count=2, button="left") is True
    assert driver.click_control(control, count=1, button="right") is True
    kinds = ["kCGEventLeftMouseDown", "kCGEventLeftMouseUp"] * 2
    assert driver._cg.kinds() == [*kinds, "kCGEventRightMouseDown", "kCGEventRightMouseUp"]


def test_what_is_in_a_control_or_holds_it_counts_as_that_control(driver):
    wrapped = element("AXGroup", AXChildren=[element("AXImage")])
    (inner,) = look(driver, pointer_only("저장", AXChildren=[wrapped]))
    assert named_click(driver, inner) is True  # the hit is the image
    group = element("AXGroup", AXChildren=[pointer_only("저장")])
    (outer,) = look(driver, group)
    driver._ax.over = group
    assert named_click(driver, outer) is True


async def test_a_button_in_the_middle_of_a_row_is_not_the_row(driver):
    icon = element("AXImage")
    group = element("AXGroup", AXChildren=[button("삭제", AXChildren=[icon])])
    look(driver, element("AXRow", AXTitle="보고서", AXChildren=[group]))
    report = await run_click(driver, "보고서")
    assert driver._cg.posted == [] and report.stopped == "target_changed"


@pytest.mark.parametrize(
    ("inner", "clicked"),
    [
        (button("삭제", actions=()), False),  # only the pointer works on it, and would
        (element("AXTextField", AXTitle="메모", settable=True), False),
        (element("AXImage", AXDescription="삭제", actions=("AXPress",)), False),
        (button("보고서"), True),
        (button(""), True),
        (element("AXImage", AXDescription="문서"), True),
        (element("AXStaticText", AXValue="어제"), True),
        (element("AXCell", AXTitle="어제"), True),
    ],
)
def test_what_a_row_has_in_its_middle_decides_whether_it_is_clicked(driver, inner, clicked):
    row, *_ = look(driver, element("AXRow", AXTitle="보고서", AXChildren=[inner]))
    assert named_click(driver, row) is clicked
    assert bool(driver._cg.posted) is clicked


@pytest.mark.parametrize("role", ["AXComboBox", "AXTextArea"])
def test_what_is_typed_is_not_read_to_tell_what_is_in_the_middle(driver, role):
    typed = element("AXStaticText", AXValue="비밀", actions=("AXPress",))
    box = element(role, AXTitle="받는 사람", settable=True, AXChildren=[typed])
    (control,) = look(driver, box)
    assert named_click(driver, control) is True
    assert driver._ax.valued == []


def under_an_ancestor(driver, around: dict[str, Any]) -> Control:
    """The control "미리보기" with `around` as its parent and as what is hit."""
    around["AXChildren"] = [pointer_only("미리보기")]
    found = {control.name: control for control in look(driver, around)}
    driver._ax.over = around
    return found["미리보기"]


@pytest.mark.parametrize("which", ["window", "application"])
async def test_a_hit_on_the_window_or_the_application_is_not_the_control(driver, which):
    look(driver, pointer_only("저장"))
    app = driver._ax.app
    driver._ax.over = app if which == "application" else app["AXFocusedWindow"]
    report = await run_click(driver, "저장")
    assert driver._cg.posted == [] and report.stopped == "target_changed"


@pytest.mark.parametrize("role", ["AXWindow", "AXSheet", "AXDrawer", "AXApplication", "AXUnknown"])
def test_what_holds_everything_is_not_the_control(driver, role):
    assert named_click(driver, under_an_ancestor(driver, element(role))) is False
    assert driver._cg.posted == []


def test_a_hit_on_the_system_wide_element_is_not_the_control(driver):
    (control,) = look(driver, pointer_only("저장"))
    driver._ax.over = element("AXSystemWide")
    assert named_click(driver, control) is False
    assert driver._cg.posted == []


async def test_a_button_in_a_row_is_not_the_row_that_is_hit(driver):
    label = element("AXStaticText", AXValue="전체 삭제")
    row = element("AXRow", actions=("AXPress",))
    row["AXChildren"] = [label, pointer_only("미리보기")]
    look(driver, row)
    driver._ax.over = row
    report = await run_click(driver, "미리보기")
    assert driver._cg.posted == [] and report.stopped == "target_changed"


@pytest.mark.parametrize(
    ("around", "clicked"),
    [
        (element("AXRow", AXTitle="전체 삭제", actions=("AXPress",)), False),
        (element("AXRow", AXTitle="전체 삭제"), False),  # the click would choose the row
        (element("AXRow"), True),
        (element("AXGroup", AXTitle="도구"), True),
        (element("AXScrollArea"), True),
    ],
)
def test_what_is_hit_around_a_control_decides_whether_it_is_clicked(driver, around, clicked):
    assert named_click(driver, under_an_ancestor(driver, around)) is clicked
    assert bool(driver._cg.posted) is clicked


def test_something_in_the_middle_that_cannot_be_read_is_not_the_control(driver):
    inner = element("AXGroup", AXChildren=[element("AXImage")])
    (control,) = look(driver, pointer_only("저장", AXChildren=[inner]))
    inner["AXRole"] = None
    assert named_click(driver, control) is False
    assert driver._cg.posted == []


def test_the_last_thing_asked_before_the_click_is_what_is_there(driver, monkeypatch):
    calls = []
    for name, ask in list(vars(FakeAX).items()):
        if name.startswith("AXUIElement"):

            def noted(ax, *args, _name=name, _ask=ask):
                calls.append(_name)
                return _ask(ax, *args)

            monkeypatch.setattr(FakeAX, name, noted)
    (control,) = look(driver, pointer_only("저장", AXChildren=[element("AXImage")]))
    assert named_click(driver, control) is True
    assert calls[-1] == "AXUIElementCopyElementAtPosition"


@pytest.mark.parametrize("last", ["another", "nothing", "late"])
def test_what_appears_during_the_checks_gets_no_click(driver, monkeypatch, last):
    (control,) = look(driver, pointer_only("저장"))
    now, asked = [0.0], []
    monkeypatch.setattr(macos.time, "monotonic", lambda: now[0])
    hit = FakeAX.AXUIElementCopyElementAtPosition

    def then_changes(ax, *args):
        asked.append(1)
        if len(asked) == 1:
            return hit(ax, *args)
        if last == "late":
            now[0] += 1.5
            return hit(ax, *args)
        return (0, element("AXGroup")) if last == "another" else (-25200, None)

    monkeypatch.setattr(FakeAX, "AXUIElementCopyElementAtPosition", then_changes)
    with pytest.raises(TimeoutError) if last == "late" else contextlib.nullcontext():
        assert named_click(driver, control) is False
    assert len(asked) == 2 and driver._cg.posted == []


@pytest.mark.parametrize("role", ["AXComboBox", "AXTextArea"])
def test_no_text_is_read_when_the_middle_is_something_typed_in(driver, role):
    typed = element("AXStaticText", AXValue="비밀", at=(-1000, 5))
    label = element("AXStaticText", AXValue="받는 사람", at=(-800, 5))
    box = element(role, AXChildren=[typed])
    (row,) = look(driver, element("AXRow", AXChildren=[label, box]))
    driver._ax.valued.clear()
    # Its name was that text, so it cannot be checked again, and the middle is not it.
    assert named_click(driver, row) is False
    assert driver._ax.valued == [] and driver._cg.posted == []


@pytest.mark.parametrize("act", [MacDesktopDriver.press, named_click])
def test_a_choice_in_a_combo_box_that_loses_its_title_is_not_read(driver, act):
    choice = element("AXStaticText", AXTitle="민지", AXValue="비밀", actions=("AXPress",))
    box = element("AXComboBox", AXTitle="받는 사람", at=(-900, 5), AXChildren=[choice])
    _, control = look(driver, box)
    del choice["AXTitle"]
    assert act(driver, control) is False
    assert driver._ax.valued == []


@pytest.mark.parametrize("change", [{"AXTitle": "삭제"}, {"AXEnabled": False}, {"broken": -25202}])
def test_a_control_that_is_not_what_it_was_is_not_clicked(driver, change):
    saved = pointer_only("저장")
    (control,) = look(driver, saved)
    saved.update(change)
    assert named_click(driver, control) is False
    assert driver._cg.posted == []


def test_another_process_over_the_control_gets_no_click(driver):
    saved = pointer_only("저장")
    (control,) = look(driver, saved)
    driver._ax.over = element("AXGroup", pid=2)
    assert named_click(driver, control) is False
    # Even one that claims to be around it.
    around = element("AXGroup", pid=2, AXChildren=[saved])
    driver._ax.app["AXFocusedWindow"]["AXChildren"] = [around]
    driver._ax.over = around
    assert named_click(driver, control) is False
    assert driver._cg.posted == []


@pytest.mark.parametrize(("error", "raises"), [(-25200, False), (-25204, True)])
def test_a_hit_test_that_fails_sends_nothing(driver, monkeypatch, error, raises):
    (control,) = look(driver, pointer_only("저장"))
    monkeypatch.setattr(FakeAX, "AXUIElementCopyElementAtPosition", lambda *args: (error, None))
    with pytest.raises(TimeoutError) if raises else contextlib.nullcontext():
        assert named_click(driver, control) is False
    assert driver._cg.posted == []


@pytest.mark.parametrize("act", [MacDesktopDriver.press, named_click])
def test_an_act_whose_checks_take_too_long_is_never_sent(driver, monkeypatch, act):
    """Reviewer's probe 6: every read takes 0.1 s, and the row is named by its 12th
    element, so the checks end long after the runner has given up."""
    empty = [element("AXStaticText", AXValue="") for _ in range(11)]
    label = element("AXStaticText", AXValue="보고서")
    row = element("AXRow", actions=("AXPress",), AXChildren=[*empty, label])
    (control,) = look(driver, row)
    now = [0.0]
    monkeypatch.setattr(macos.time, "monotonic", lambda: now[0])
    get = FakeAX.AXUIElementCopyMultipleAttributeValues

    def slow(ax, element, *args):
        now[0] += 0.1
        return get(ax, element, *args)

    monkeypatch.setattr(FakeAX, "AXUIElementCopyMultipleAttributeValues", slow)
    with pytest.raises(TimeoutError):
        act(driver, control)
    assert driver._ax.performed == [] and driver._cg.posted == []
    assert now[0] < 1.5
    assert driver._deadline == float("inf")


@pytest.mark.parametrize("last", ["AXUIElementCopyActionNames", "AXUIElementCopyElementAtPosition"])
def test_the_clock_is_read_again_after_the_last_check(driver, monkeypatch, last):
    (control,) = look(driver, button("저장"))
    now = [0.0]
    monkeypatch.setattr(macos.time, "monotonic", lambda: now[0])
    ask = getattr(FakeAX, last)

    def slow(ax, *args):
        now[0] += 1.5
        return ask(ax, *args)

    monkeypatch.setattr(FakeAX, last, slow)
    act = driver.press if last == "AXUIElementCopyActionNames" else partial(named_click, driver)
    with pytest.raises(TimeoutError):
        act(control)
    assert driver._ax.performed == [] and driver._cg.posted == []


def test_a_control_that_does_not_answer_the_press_is_not_a_changed_control(driver):
    saved = button("저장")
    (control,) = look(driver, saved)
    saved["silent"] = FOREVER
    with pytest.raises(TimeoutError):
        driver.press(control)


# --- switching an application's tree on -----------------------------------------


@pytest.fixture
def electron(tmp_path):
    (tmp_path / "Contents/Frameworks/Electron Framework.framework").mkdir(parents=True)
    return SimpleNamespace(
        localizedName=lambda: "Slack",
        bundleIdentifier=lambda: "com.tinyspeck.slackmacgap",
        bundleURL=lambda: SimpleNamespace(path=lambda: str(tmp_path)),
    )


def test_an_electron_app_is_switched_on_when_first_seen_in_front_and_only_then(driver, electron):
    driver._ax = FakeAX(None)
    driver._front_pid = lambda: 1
    find = SimpleNamespace(runningApplicationWithProcessIdentifier_=lambda pid: electron)
    driver._running_app = find
    assert driver.front() == Front(1, "Slack", 0)
    driver.front()
    assert driver._ax.set == [("AXManualAccessibility", True)]


def test_an_app_too_busy_to_be_switched_on_is_asked_again(driver, electron):
    driver._ax = FakeAX(None)
    driver._ax.set_answer = -25204
    driver._ask_for_tree(1, electron)
    assert 1 not in driver._seen
    driver._ax.set_answer = -25208  # what Chrome says while doing it
    driver._ask_for_tree(1, electron)
    assert 1 in driver._seen


def test_any_list_is_partial_while_the_tree_is_being_built(
    driver, electron, monkeypatch
):
    now = [100.0]
    monkeypatch.setattr(macos.time, "monotonic", lambda: now[0])
    driver._ax = FakeAX(None)
    driver._ask_for_tree(1, electron)
    item = element("AXMenuBarItem", AXTitle="파일", actions=("AXPress",))
    bar = element("AXMenuBar", AXChildren=[item])  # there before the page is
    assert walk(driver, menu_bar=bar) == ["파일"] and driver.controls_truncated is True
    now[0] += 60
    assert walk(driver, menu_bar=bar) == ["파일"] and driver.controls_truncated is False


# --- every window on every display ------------------------------------------------


class Desk:
    """Applications with windows, front to back, for the driver's own calls."""

    def __init__(self, driver) -> None:
        self.driver, self.apps = driver, {}
        self.raised: list[int] = []
        self.obeys = True
        driver._ax = ax = FakeAX(None)
        driver._node_budget = driver._control_budget = 100
        driver._press_timeout = 0.25
        driver._window_number = lambda window, _: (0, window["number"])
        driver._running_app = SimpleNamespace(
            runningApplicationWithProcessIdentifier_=lambda pid: self.running(pid)
        )
        driver._front_pid = lambda: self.front
        ax.AXUIElementCreateApplication = lambda pid: self.apps[pid]
        ax.AXUIElementPerformAction = self.perform
        self.front = 1
        self.running = lambda pid: None

    def window(self, pid: int, number: int, frame, *children, role="AXWindow", **more) -> dict:
        """The next one behind those there are."""
        x, y, w, h = frame
        made = element(role, at=(x, y), size=(w, h), AXChildren=list(children), number=number)
        app = self.apps.setdefault(pid, {"id": f"app{pid}", "AXWindows": []})
        if more.pop("listed", True):
            app["AXWindows"].append(made)
        app.setdefault("AXFocusedWindow", made)
        self.driver._cg.windows.append(on_screen(pid, number, frame, **more))
        return made

    def perform(self, target, action) -> int:
        if action == "AXRaise" and self.obeys:
            self.raised.append(target["number"])
            for pid, app in self.apps.items():
                if target in app["AXWindows"]:
                    self.front, app["AXFocusedWindow"] = pid, target
        elif action != "AXRaise":
            self.driver._ax.performed.append(action)
        return 0

    def look(self, limit: float = 5.0) -> list[Control]:
        return self.driver.visible_controls(limit_seconds=limit)

    def names(self) -> list[str]:
        return [control.name for control in self.look()]


@pytest.fixture
def desk(driver):
    return Desk(driver)


HERE, THERE = (0, 0, 600, 400), (-2000, 0, 600, 400)  # on the main display and left of it


def test_displays_are_the_main_one_and_then_left_to_right(driver):
    assert driver.displays() == (Display(1, 0, 0, 1512, 982), Display(2, -2056, 0, 2056, 982))


def test_the_laptops_own_display_is_marked_whichever_number_it_has(driver):
    driver._cg.builtin = {2}  # the main one is an external display
    assert [each.builtin for each in driver.displays()] == [False, True]


def test_the_windows_of_every_application_are_listed_with_whose_they_are(desk):
    desk.window(1, 10, HERE, button("저장", at=(50, 50)))
    desk.window(2, 20, THERE, button("취소", at=(-1900, 50)))
    found = desk.look()
    assert [(c.name, c.pid, c.window) for c in found] == [("저장", 1, 10), ("취소", 2, 20)]


def test_a_control_under_another_window_is_left_out(desk):
    desk.window(1, 10, (0, 0, 300, 400), button("위", at=(50, 50)))
    desk.window(
        2, 20, HERE, button("가려짐", at=(100, 100)), button("보임", at=(400, 100))
    )
    assert desk.names() == ["위", "보임"]


def test_a_window_nobody_can_see_is_not_even_asked(desk):
    desk.window(1, 10, (0, 0, 300, 400), button("왼쪽", at=(50, 50)))
    desk.window(2, 20, (300, 0, 300, 400), button("오른쪽", at=(350, 50)))
    desk.window(3, 30, HERE, button("뒤", at=(100, 100)))
    asked = []
    desk.running = asked.append
    assert desk.names() == ["왼쪽", "오른쪽"]
    assert sorted(asked) == [1, 2]


@pytest.mark.parametrize("more", [{"alpha": 0}, {"layer": -1}])
def test_what_nobody_can_see_or_is_behind_everything_covers_nothing(desk, more):
    desk.window(2, 20, HERE, button("유령", at=(50, 50)), **more)
    desk.window(1, 10, HERE, button("저장", at=(50, 50)))
    assert desk.names() == ["저장"]


@pytest.mark.parametrize("layer", [3, 101, 103])
@pytest.mark.parametrize("pid", [1, 2])
def test_a_menu_or_a_floating_panel_covers_and_is_not_listed(desk, layer, pid):
    panel = button("패널", at=(120, 120))
    desk.window(pid, 20, (100, 100, 200, 200), panel, layer=layer)
    desk.window(1, 10, HERE, button("저장", at=(110, 110)), button("취소", at=(400, 50)))
    assert desk.names() == ["취소"]


def test_an_open_menu_keeps_its_items_and_hides_what_is_under_it(desk):
    menu = element(
        "AXMenu", at=(100, 100), size=(200, 200), AXChildren=[button("이름순", at=(110, 110))]
    )
    desk.window(1, 20, (100, 100, 200, 200), layer=101, listed=False)
    parent = desk.window(1, 10, HERE, button("삭제", at=(110, 110)), menu)
    desk.apps[1]["AXFocusedWindow"] = parent
    assert desk.names() == ["이름순"]


@pytest.mark.parametrize(
    ("bundle", "size", "listed"),
    [
        ("com.apple.dock", (1512, 982), ["저장"]),
        ("com.apple.notificationcenterui", (1512, 982), ["저장"]),
        ("com.apple.dock", (200, 200), []),  # its own menu does hide
        ("com.example.overlay", (1512, 982), []),
    ],
)
def test_only_a_system_window_over_a_whole_display_hides_nothing(desk, bundle, size, listed):
    desk.window(9, 90, (0, 0, *size), layer=20)
    desk.window(1, 10, HERE, button("저장", at=(50, 50)))
    owner = SimpleNamespace(bundleIdentifier=lambda: bundle, bundleURL=lambda: None)
    desk.running = lambda pid: owner if pid == 9 else None
    assert desk.names() == listed


def test_a_control_says_what_can_be_seen_of_its_window(desk):
    """The row starts under the window in front; its number must not be drawn there."""
    desk.window(1, 10, (0, 0, 400, 400))
    row = button("보고서", at=(300, 100), size=(600, 30))
    desk.window(2, 20, (200, 0, 800, 400), row)
    (control,) = desk.look()
    assert control.shown == ((400, 0, 600, 400),)
    assert control == dataclasses.replace(control, shown=())  # `press` compares


def test_a_control_scrolled_half_out_is_seen_only_inside_its_scroll_area(desk):
    half = button("위", at=(20, 85), size=(60, 40))
    whole = button("아래", at=(20, 150))
    area = element("AXScrollArea", at=(10, 100), size=(300, 200), AXChildren=[half, whole])
    desk.window(1, 10, HERE, area)
    assert [control.shown for control in desk.look()] == [((10, 100, 300, 200),), (HERE,)]


def test_an_application_that_fails_strangely_leaves_the_others_listed(desk):
    desk.window(1, 10, HERE, button("저장", at=(50, 50)))
    desk.window(2, 20, THERE, button("취소", at=(-1900, 50)))

    def running(pid):
        if pid == 1:
            raise KeyError("strange")

    desk.running = running
    assert desk.names() == ["취소"]


def test_the_front_window_comes_first_and_content_last_within_each(desk):
    row = element("AXRow", AXTitle="보고서", at=(60, 20), actions=("AXPress",))
    cell = element("AXCell", AXTitle="칸", at=(60, 60), actions=("AXPress",))
    plain = pointer_only("포인터", at=(60, 40))
    desk.window(2, 20, THERE, button("다른 앱", at=(-1900, 50)))
    desk.window(1, 10, HERE, cell, plain, row, button("저장", at=(50, 80)))
    assert desk.names() == ["보고서", "저장", "칸", "포인터", "다른 앱"]


def test_a_sheet_above_its_window_is_read_through_that_window(desk):
    """The window server lists it apart; accessibility has it only in its parent."""
    sheet = element(
        "AXSheet", at=(100, 0), size=(300, 200), AXChildren=[button("확인", at=(150, 50))]
    )
    desk.window(1, 11, (100, 0, 300, 200), listed=False)
    under, beside = button("아래", at=(200, 100)), button("옆", at=(500, 50))
    parent = desk.window(1, 10, HERE, under, beside, sheet)
    desk.apps[1]["AXFocusedWindow"] = parent
    found = desk.look()
    assert [(c.name, c.window) for c in found] == [("확인", 10), ("옆", 10)]


def browser(desk, *hanging) -> None:
    """A page behind 50 tabs and 20 toolbar buttons, as a real one was, and a window behind."""
    desk.driver._control_budget = desk.driver._node_budget = 500
    press = {"actions": ("AXPress",)}
    tabs = [
        element("AXRadioButton", AXSubrole="AXTabButton", AXTitle=f"탭{i}", at=(i * 10, 5), **press)
        for i in range(50)
    ]
    tools = [button(f"도구{i}", at=(i * 20, 30)) for i in range(20)]
    names = ["건너뛰기" if i in (7, 9) else f"쪽{i}" for i in range(30)]
    text = element("AXStaticText", AXTitle="글", at=(20, 70), **press)
    page_tab = element("AXTab", AXTitle="쪽 탭", at=(60, 70), **press)
    inside = [button(name, at=(20, 90 + i * 10)) for i, name in enumerate(names)]
    above, below = button("지나간 것", at=(20, 40)), button("아직 아닌 것", at=(20, 395))
    view = {"at": (0, 60), "size": (600, 330)}
    group = element("AXGroup", size=(0, 0), AXChildren=[above, *inside, below])
    page = element("AXWebArea", **view, AXChildren=[text, page_tab, group])
    area = element("AXScrollArea", **view, AXChildren=[page])
    around = element("AXGroup", at=(0, 0), size=(600, 400), AXChildren=[area])
    desk.window(1, 10, HERE, *tabs, *tools, around, *hanging)
    desk.window(2, 20, (700, 0, 300, 400), button("뒤", at=(750, 50)))


def test_what_is_in_a_page_gets_its_numbers_before_the_browser_around_it(desk):
    browser(desk)
    issued = Marks().issue(desk.look(), desk.driver.displays())
    names = [mark.control.name for mark in issued]
    assert len(names) == MAX_MARKS_PER_DISPLAY
    assert names[:7] == [f"쪽{i}" for i in range(7)] and names[29] == "쪽29"
    assert names[30:] == ["쪽 탭", "글", *(f"도구{i}" for i in range(8))]
    same = [mark for mark in issued if mark.control.name == "건너뛰기"]
    assert [mark.number for mark in same] == [8, 10]
    assert [mark.control.y for mark in same] == [160, 180]


def test_the_browser_around_a_page_has_its_tabs_last_and_the_window_behind_follows(desk):
    browser(desk)
    names = desk.names()
    assert names[32:] == [*(f"도구{i}" for i in range(20)), *(f"탭{i}" for i in range(50)), "뒤"]
    assert desk.driver.windows_unread == frozenset()


def test_what_opened_over_a_page_gets_its_numbers_before_the_page(desk):
    """A sheet is no part of the page, and nothing under it can be pressed."""
    ok = button("확인", at=(150, 100))
    browser(desk, element("AXSheet", at=(100, 80), size=(300, 200), AXChildren=[ok]))
    assert desk.names()[:2] == ["확인", "쪽0"]


def test_a_sheet_that_has_the_focus_is_a_window_and_listed_once(desk):
    """Then it is what `front()` answers with, and what its controls must belong to."""
    sheet = desk.window(
        1, 11, (100, 0, 300, 200), button("확인", at=(150, 50)), role="AXSheet", listed=False
    )
    desk.window(1, 10, HERE, button("옆", at=(500, 50)), sheet)
    assert [(c.name, c.window) for c in desk.look()] == [("확인", 11), ("옆", 10)]


def test_a_silent_application_costs_its_own_window_only(desk):
    desk.window(1, 10, HERE, button("저장", at=(50, 50)))
    desk.window(2, 20, THERE, button("취소", at=(-1900, 50)))
    desk.apps[1]["silent"] = FOREVER
    assert desk.names() == ["취소"]


def test_an_application_that_hangs_does_not_take_the_time_of_the_others(desk, monkeypatch):
    release = threading.Event()
    stuck = button("멈춤", at=(50, 50))
    desk.window(1, 10, HERE, stuck)
    desk.window(2, 20, THERE, button("취소", at=(-1900, 50)))
    get = FakeAX.AXUIElementCopyMultipleAttributeValues

    def hangs(ax, each, *args):
        if each is stuck:
            release.wait(10)
        return get(ax, each, *args)

    monkeypatch.setattr(FakeAX, "AXUIElementCopyMultipleAttributeValues", hangs)
    began = macos.time.monotonic()
    try:
        assert [control.name for control in desk.look(0.2)] == ["취소"]
        assert macos.time.monotonic() - began < 2
    finally:
        release.set()


def test_time_running_out_keeps_what_there_is(desk, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(macos.time, "monotonic", lambda: now[0])
    desk.window(1, 10, HERE, button("저장", at=(50, 50)))
    slow = button("취소", at=(-1900, 50))
    desk.window(2, 20, THERE, slow, button("다음", at=(-1800, 50)))
    get = FakeAX.AXUIElementCopyMultipleAttributeValues

    def late(ax, each, *args):
        if each is slow:
            now[0] = 9.0
        return get(ax, each, *args)

    monkeypatch.setattr(FakeAX, "AXUIElementCopyMultipleAttributeValues", late)
    assert [control.name for control in desk.look(0.35)] == ["저장"]
    assert desk.driver.windows_unread == {(2, 20)}
    assert desk.driver._deadline == float("inf")


def test_an_application_behind_is_switched_on_too_and_that_more_will_come_is_said(desk, electron):
    desk.window(1, 10, HERE, button("저장", at=(50, 50)))
    desk.window(2, 20, THERE)
    desk.running = lambda pid: electron if pid == 2 else None
    desk.look()
    assert desk.driver._ax.set == [("AXManualAccessibility", True)]
    assert desk.driver.controls_coming is True and desk.driver.windows_unread == {(2, 20)}
    desk.driver._seen[2] = 0.0
    desk.look()
    assert desk.driver.controls_coming is False and len(desk.driver._ax.set) == 1
    assert desk.driver.windows_unread == frozenset()


def test_a_window_with_more_controls_than_are_listed_is_said_to_be_unread(desk):
    desk.window(1, 10, HERE, *(button(f"{i}", at=(50, 50 + 20 * i)) for i in range(3)))
    desk.window(2, 20, THERE, button("취소", at=(-1900, 50)))
    desk.driver._control_budget = 2
    desk.look()
    assert desk.driver.windows_unread == {(1, 10)}


def test_a_look_for_a_name_leaves_the_numbered_controls_good_and_a_new_look_does_not(desk):
    desk.window(1, 10, HERE, button("저장", at=(50, 50)))
    (marked,) = desk.look()
    (named,) = desk.driver.controls(Front(1, "", 10))
    assert desk.driver.press(marked) is True and desk.driver.press(named) is True
    desk.look()
    assert desk.driver.press(marked) is False
    assert desk.driver.press(named) is True
    assert desk.driver._ax.performed == ["AXPress"] * 3


def test_a_looks_deadline_is_not_the_runners(desk):
    """The two are on threads of their own."""
    desk.driver._deadline = 0.0
    seen = []
    thread = threading.Thread(target=lambda: seen.append(desk.driver._deadline))
    thread.start()
    thread.join(5)
    assert seen == [float("inf")]
    desk.driver._deadline = float("inf")


def test_a_window_behind_is_raised_and_then_in_front(desk):
    desk.window(1, 10, HERE)
    desk.window(2, 20, THERE, button("취소", at=(-1900, 50)))
    (control,) = desk.look()
    assert desk.driver.raise_window(control) is True
    assert desk.raised == [20] and desk.front == 2
    assert ("AXFrontmost", True) in desk.driver._ax.set


def test_no_answer_while_the_front_changes_is_asked_again(desk):
    desk.window(1, 10, HERE)
    desk.window(2, 20, THERE, button("취소", at=(-1900, 50)))
    (control,) = desk.look()
    answers = [OSError("nobody is in front"), 1, 2]

    def front():
        answer = answers.pop(0)
        if isinstance(answer, OSError):
            raise answer
        return answer

    desk.driver._front_pid = front
    assert desk.driver.raise_window(control) is True and answers == []


def test_a_window_that_does_not_come_forward_is_said(desk, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(macos.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(macos.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    desk.window(1, 10, HERE)
    desk.window(2, 20, THERE, button("취소", at=(-1900, 50)))
    (control,) = desk.look()
    desk.obeys = False
    assert desk.driver.raise_window(control) is False
    assert 1.0 <= now[0] < 1.2 and desk.driver._deadline == float("inf")


def test_a_window_that_is_gone_is_not_raised(desk):
    desk.window(1, 10, HERE)
    desk.window(2, 20, THERE, button("취소", at=(-1900, 50)))
    (control,) = desk.look()
    desk.apps[2]["AXWindows"].clear()
    desk.apps[2]["AXFocusedWindow"] = None
    assert desk.driver.raise_window(control) is False
    assert desk.raised == [] and desk.driver._ax.set == []


@pytest.mark.parametrize(
    ("covers", "area"),
    [
        ([], 100),
        ([(0, 0, 10, 10)], 0),
        ([(2, 2, 3, 3)], 91),
        ([(0, 0, 5, 10), (5, 0, 5, 10)], 0),
        ([(0, 0, 5, 10), (4, 0, 5, 10)], 10),
        ([(20, 20, 5, 5)], 100),
        ([(-5, -5, 10, 10)], 75),
    ],
)
def test_what_shows_of_a_window(covers, area):
    parts = macos.shown_parts((0, 0, 10, 10), [(-50, -50, 100, 100)], covers)
    assert sum(w * h for _, _, w, h in parts) == area


def test_a_name_first_used_by_two_threads_at_once_is_found_by_both():
    """As pyobjc does it: the entry is taken out of a table by whoever is first."""

    class Lazy:
        table = {"AXPress": 7}

        def __getattr__(self, name):
            if name not in self.table:
                raise KeyError(name)
            macos.time.sleep(0.05)
            setattr(self, name, self.table.pop(name))
            return self.__dict__[name]

    module = macos._Looked(Lazy())
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda _: module.AXPress, range(4))) == [7] * 4


# --- the pictures -----------------------------------------------------------------


def test_every_display_is_captured_in_order_and_the_kit_is_asked_about_them_once(driver):
    asked, refreshed = [], []

    class Kit:
        def refresh(self):
            refreshed.append(1)

        def shoot(self, sizes):
            asked.append(sizes)
            if None in asked:
                raise OSError("gone")
            return list(sizes)

    driver._kit = Kit()
    driver._bitmap = lambda image: b"%d" % image
    assert driver.capture(1024) == (b"1", b"2")
    assert asked == [{1: (1024, 665), 2: (1024, 489)}]
    driver.capture(1024)
    assert len(refreshed) == 1
    asked.append(None)
    with pytest.raises(OSError):
        driver.capture(1024)
    asked.clear()
    driver.capture(1024)
    assert len(refreshed) == 2  # what it knew may have been the reason
    asked.clear()
    assert driver.capture_one(2, 1024) == b"2" and asked == [{2: (1024, 489)}]


def test_closing_ends_the_listing_threads(driver):
    driver.close()
    with pytest.raises(RuntimeError):
        driver._walkers.submit(int)

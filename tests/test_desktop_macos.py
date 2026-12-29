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

    def __init__(self) -> None:
        self.posted: list[dict[str, Any]] = []
        self.warps: list[tuple[float, float]] = []
        self.fail_on: Any = None  # raises after posting an event of this kind

    def CGGetActiveDisplayList(self, most, ids, count):
        return 0, (1, 2), 2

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
    """An element is a dict of attributes. "silent" is how many of its reads time out."""

    AXValueRef = type("AXValueRef", (), {})
    kAXValueCGPointType, kAXValueCGSizeType = "point", "size"

    def __init__(self, window, menu_bar=None) -> None:
        self.app = {"AXFocusedWindow": window, "AXMenuBar": menu_bar}
        self.set: list[tuple[str, Any]] = []
        self.set_answer = 0
        self.performed: list[str] = []
        self.asked: list[str] = []  # every attribute read, of any element
        self.reads = 0
        self.valued: list[Any] = []  # the role of everything asked for its AXValue

    def AXUIElementCreateApplication(self, pid):
        return self.app

    def AXUIElementSetMessagingTimeout(self, element, seconds):
        return 0

    def AXUIElementCopyAttributeValue(self, element, name, _):
        value = element.get(name)
        return (0, value) if value is not None else (-25212, None)

    def AXUIElementCopyMultipleAttributeValues(self, element, names, options, _):
        self.reads += 1
        if element.get("silent"):
            element["silent"] -= 1
            return -25204, None
        self.asked += names
        if "AXValue" in names:
            self.valued.append(element["AXRole"])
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


def element(role: str, at=(-1000, 5), size=(20, 10), **attributes: Any) -> dict[str, Any]:
    return {"AXRole": role, "AXPosition": at, "AXSize": size, **attributes}


def button(name: str, **more: Any) -> dict[str, Any]:
    return element("AXButton", **{"AXTitle": name, "actions": ("AXPress",), **more})


def look(driver, *children, menu_bar=None, node_budget=100, control_budget=100) -> list[Control]:
    window = element("AXWindow", at=(-1100, 0), size=(800, 600), AXChildren=list(children))
    driver._ax = FakeAX(window, menu_bar)
    driver._node_budget, driver._control_budget = node_budget, control_budget
    driver._press_timeout = 0.25
    return driver.controls(FRONT)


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
    typed = element(role, AXValue="비밀", editable=True)
    secret = element("AXTextField", AXSubrole="AXSecureTextField", AXFilename="비밀")
    label = element("AXStaticText", AXValue="비밀", editable=True)
    assert walk(driver, element("AXRow", AXChildren=[typed, secret, label])) == []
    assert driver._ax.valued == []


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


def test_an_empty_list_is_partial_only_while_the_tree_is_being_built(
    driver, electron, monkeypatch
):
    now = [100.0]
    monkeypatch.setattr(macos.time, "monotonic", lambda: now[0])
    driver._ax = FakeAX(None)
    driver._ask_for_tree(1, electron)
    assert walk(driver) == [] and driver.controls_truncated is True
    now[0] += 60
    assert walk(driver) == [] and driver.controls_truncated is False

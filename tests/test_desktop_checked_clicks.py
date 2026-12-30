"""A click by a point is checked before it is sent, against what the model was shown. The
driver and the looker are fakes; the runner and the tool are real."""

from __future__ import annotations

import io
import zlib
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
from PIL import Image, ImageDraw

from daemon.desktop.driver import Control, Display, Front
from daemon.desktop.stills import PATCH_SHARE, difference
from tests.test_desktop_runner import FakeDriver
from tests.test_desktop_tool import NOTE, Rig, confirmed, rig

PAGE = (0, 0, 1512, 982)  # the main display of the fake, and one window over all of it


def on_page(name: str, x: int, y: int, role: str = "button", **fields: Any) -> Control:
    fields = {"w": 100, "h": 40, "pid": 1, "window": 7, "shown": (PAGE,), **fields}
    return Control(x * 10_000 + y, role, name, x, y, **fields)


async def shown(*controls: Control) -> Rig:
    """After a look at those."""
    it = rig()
    it.driver.found = list(controls)
    await it.tool.look_for_speech()
    return it


def at(x: int, y: int, name: str | None = None, action: str = "click", **fields: Any) -> dict:
    """A click on a point of the fake's display, given in points."""
    step = {"action": action, "effect": "none", **fields}
    step |= {"x": round(x * 1000 / 1512), "y": round(y * 1000 / 982)}
    return {"steps": [step | ({"name": name} if name else {})]}


# --- A. a point that says what it is meant to press ---------------------------


@pytest.mark.parametrize("name", ["건너뛰기", "  건너뛰기 ", "건너", "건너뛰기 버튼"])
async def test_a_named_point_on_its_control_presses_that_control(name):
    it = await shown(on_page("건너뛰기", 700, 470), on_page("수락", 900, 470))
    out = await it.tool.run(at(720, 480, name))
    assert it.driver.pressed == ["건너뛰기"] and it.driver.clicks == []
    assert out.content.startswith("Sent: pressed '건너뛰기'.\n")


async def test_white_space_and_case_do_not_matter():
    it = await shown(on_page("Skip  This\nStep", 700, 470))
    await it.tool.run(at(720, 480, "skip this step"))
    assert it.driver.pressed == ["Skip  This\nStep"]


async def test_a_named_point_beside_its_control_presses_it_and_says_so():
    it = await shown(on_page("건너뛰기", 700, 470), on_page("수락", 900, 470))
    out = await it.tool.run(at(750, 560, "건너뛰기"))
    assert it.driver.pressed == ["건너뛰기"] and it.driver.clicks == []
    assert out.content.startswith("Sent: clicked '건너뛰기' (moved from (496, 570)).\n")


async def test_a_named_point_moves_only_so_far():
    it = await shown(on_page("건너뛰기", 700, 470))
    out = await it.tool.run(at(750, 680, "건너뛰기"))  # 170 below its lower edge
    assert it.driver.pressed == [] and len(it.driver.clicks) == 1
    assert "no control there on the pictures" in out.content


async def test_a_named_point_moves_only_within_the_window_it_is_on():
    behind = on_page("건너뛰기", 1010, 470, window=8, shown=((1000, 0, 512, 982),))
    front = on_page("수락", 100, 100, shown=((0, 0, 1000, 982),))
    it = await shown(front, behind)
    await it.tool.run(at(980, 480, "건너뛰기"))
    assert it.driver.pressed == [] and it.driver.count("raise_window") == 0
    assert len(it.driver.clicks) == 1


async def test_a_named_point_on_another_control_is_not_sent():
    it = await shown(on_page("삭제", 700, 470, role="link"), on_page("건너뛰기", 100, 100))
    out = await it.tool.run(at(720, 480, "건너뛰기"))
    assert it.driver.acts() == [] and it.looker.looks == [False]
    assert out.content.startswith(
        "Not sent: at (476, 489) the pictures show '삭제' (link), not '건너뛰기'. Choose again "
        "from the pictures.\nStopped: step 1 was not sent."
    )
    assert out.content.count("Choose again") == 1 and not out.images


async def test_what_is_refused_is_not_asked_about_first():
    """The owner's yes could not send it."""
    it = await shown(on_page("수락", 700, 470))
    out = await it.tool.run(at(720, 480, "삭제"))
    assert out.content.startswith("Not sent: at (476, 489) the pictures show '수락' (button)")
    assert not it.tool.confirmation_pending()


async def test_a_named_point_on_nothing_is_clicked_as_it_is():
    """A canvas, or a part of a page with no labels."""
    it = await shown(on_page("수락", 100, 100))
    out = await it.tool.run(at(720, 480, "파란 원"))
    assert it.driver.clicks == [(720, 480, 1, "left")]
    assert out.content.startswith(
        "Sent: clicked at (476, 489): no control there on the pictures."
    )


async def test_what_a_window_above_covers_is_not_under_the_point():
    covered = on_page("수락", 700, 470, window=8, shown=((0, 0, 100, 982),))
    it = await shown(on_page("닫기", 10, 10), covered)
    await it.tool.run(at(720, 480, "파란 원"))
    assert len(it.driver.clicks) == 1


async def test_two_that_fit_are_both_named_and_neither_is_pressed():
    it = await shown(on_page("건너뛰기", 600, 470), on_page("건너뛰기", 800, 470, role="link"))
    out = await it.tool.run(at(750, 490, "건너뛰기"))
    assert it.driver.acts() == []
    assert out.content.startswith(
        "Not sent: near (496, 499) more than one control fits '건너뛰기': '건너뛰기' (button), "
        "'건너뛰기' (link). Choose again from the pictures.\n"
    )


async def test_the_label_itself_goes_before_one_that_only_holds_it():
    it = await shown(on_page("저장", 700, 470), on_page("저장 안 함", 820, 470))
    await it.tool.run(at(760, 520, "저장"))
    assert it.driver.pressed == ["저장"]


async def test_a_point_on_a_longer_label_beside_the_very_label_is_not_guessed():
    """The point says 저장 안 함 and the name says 저장: one of them throws the work away."""
    it = await shown(on_page("저장", 700, 470), on_page("저장 안 함", 820, 470))
    out = await it.tool.run(at(830, 480, "저장"))
    assert it.driver.acts() == [] and "'저장' (button), '저장 안 함' (button)" in out.content


async def test_the_text_of_a_control_inside_it_is_that_control():
    row = on_page("보고서.pdf", 100, 470, role="row", w=900, pressable=False)
    link = on_page("보고서.pdf", 110, 475, role="link", h=20)
    label = on_page("보고서.pdf", 112, 477, role="text", w=60, h=16, pressable=False)
    it = await shown(row, link, label)
    await it.tool.run(at(120, 485, "보고서.pdf"))
    assert it.driver.pressed == ["보고서.pdf"]
    assert next(args[0].role for name, args in it.driver.calls if name == "press") == "link"


@pytest.mark.parametrize("point", [(720, 480), (720, 540)], ids=["on it", "beside it"])
async def test_a_delete_control_reached_by_a_point_is_asked_about_by_its_own_name(point):
    it = await shown(on_page("영구 삭제하기", 700, 470))
    call = at(*point, "영구")
    assert '"영구 삭제하기"' in it.tool.preview(call)
    out = await it.tool.run(call)
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert 'This would click "영구 삭제하기" at (' in out.content
    it.tool.new_request()
    await it.tool.run(confirmed(call))
    assert it.driver.pressed == ["영구 삭제하기"]


async def test_a_control_behind_is_raised_as_for_its_number():
    it = await shown(on_page("건너뛰기", 700, 470, pid=2, window=9))
    await it.tool.run(at(720, 480, "건너뛰기"))
    assert it.driver.acts() == ["raise_window", "press"]


@pytest.mark.parametrize("action", ["double_click", "right_click"])
async def test_the_other_clicks_are_checked_the_same_way(action):
    it = await shown(on_page("보고서.pdf", 700, 470), on_page("수락", 1100, 470))
    await it.tool.run(at(720, 480, "보고서", action))
    assert [control.name for control, _, _ in it.driver.clicked] == ["보고서.pdf"]
    assert (await it.tool.run(at(1120, 480, "보고서.pdf", action))).content.startswith("Not sent")


@pytest.mark.parametrize("moved", [False, True])
async def test_a_named_point_that_waits_goes_only_to_the_very_same_control(moved):
    field = on_page("제목", 100, 100, role="field")
    it = await shown(field, on_page("저장하기", 700, 470))
    if moved:
        it.driver.on["type_text"] = lambda: it.driver.found.__setitem__(
            1, replace(it.driver.found[1], y=530)
        )
    typed = {"action": "type", "effect": "none", "text": "회의록", "mark": 1}
    out = await it.tool.run({"steps": [typed, *at(720, 550, "저장")["steps"]]})
    assert it.driver.pressed == (["제목"] if moved else ["제목", "저장하기"])
    assert ("The screen changed" in out.content) is moved
    assert ("clicked '저장하기' (moved from (476, 560))" in out.content) is not moved


async def test_a_named_point_on_a_display_that_is_gone_is_not_sent():
    it = await shown(on_page("건너뛰기", 700, 470))
    out = await it.tool.run(at(720, 480, "건너뛰기", display=3))
    assert it.driver.acts() == [] and "display 3 is not connected" in out.content


async def test_without_a_look_a_name_is_looked_up_in_front_as_before():
    it = rig("건너뛰기")
    it.driver.window = Front(1, "Finder", 7)
    await it.tool.run(at(720, 480, "건너뛰기"))
    assert it.driver.pressed == ["건너뛰기"]


# --- C. a bare point on a picture that has changed ------------------------------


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


async def painted(*controls: Control) -> Rig:
    it = rig(driver=Painted())
    it.driver.found = list(controls)
    await it.tool.look_for_speech()
    return it


def requests() -> list[Control]:
    """Two alike in a list, each a card with a button, on a page that lists only the cards."""
    return [on_page(f"요청 {i}", 500, 200 + i * 200, w=500, h=120) for i in range(2)]


CHANGED = "is not what the pictures showed any more."
CHOOSE = f"\n{NOTE}\nChoose again from these pictures."


def removed(it: Rig) -> Callable[[], None]:
    """The first is gone, and the one under it takes its place."""

    def remove() -> None:
        it.driver.found[:] = [replace(it.driver.found[1], y=200)]

    return remove


async def test_a_point_where_the_list_has_moved_away_is_not_clicked():
    """As in real use: the first press lands, the look comes before the list has moved, and
    the next point is on what is empty by then."""
    it = await painted(*requests())
    assert "Sent: clicked" in (await it.tool.run(at(750, 230))).content
    removed(it)()
    it.looker.looks.clear()
    out = await it.tool.run(at(750, 430))
    assert it.driver.clicks == [(750, 230, 1, "left")]
    assert out.content == (
        f"Not sent: the screen at (496, 438) {CHANGED}\n"
        "Stopped: step 1 was not sent. 0 of 1 steps were sent; 0 were not tried."
        f"{CHOOSE}"
    )
    assert it.looker.looks == [True] and len(out.images) == 2 and out.images_in_result
    assert it.looker.settled[-1] == (1, 1.2)
    # On those pictures it goes where the model says.
    assert "Sent: clicked" in (await it.tool.run(at(750, 230))).content
    assert len(it.driver.clicks) == 2


async def test_a_change_elsewhere_on_the_display_does_not_matter():
    it = await painted(*requests())
    it.driver.ink[(1200, 800, 100, 100)] = (255, 0, 0)
    await it.tool.run(at(750, 230))
    assert len(it.driver.clicks) == 1


async def test_a_blinking_caret_is_no_change():
    it = await painted(*requests())
    it.driver.ink[(760, 220, 2, 20)] = (0, 0, 0)
    await it.tool.run(at(750, 230))
    assert len(it.driver.clicks) == 1


async def test_the_display_the_point_is_on_is_the_one_compared():
    it = rig(driver=Painted())
    it.driver.screens.append((1512, 0, 1000, 800))
    it.driver.found = requests()
    await it.tool.look_for_speech()
    it.driver.ink[(1512 + 480, 380, 40, 40)] = (255, 0, 0)
    there = {"action": "click", "effect": "none", "x": 500, "y": 500}
    out = await it.tool.run({"steps": [{**there, "display": 2}]})
    assert it.driver.clicks == [] and "(500, 500) on display 2 is not what" in out.content
    assert it.looker.settled == [(2, 1.2)]


async def test_an_area_that_never_stops_is_clicked_the_third_time():
    it = await painted(*requests())
    turn = iter(range(100))

    def flicker() -> None:
        it.driver.ink[(700, 200, 100, 60)] = (next(turn) * 40 % 256, 200, 0)

    it.driver.on["capture"] = flicker
    for _ in range(2):
        assert CHANGED in (await it.tool.run(at(750, 230))).content
    out = await it.tool.run(at(750, 230))
    assert len(it.driver.clicks) == 1
    assert out.content.startswith(
        "Sent: clicked at (496, 234); that part of the screen keeps changing"
    )
    assert CHANGED in (await it.tool.run(at(750, 240))).content, "in a row"
    it.tool.new_request()
    for _ in range(2):
        assert CHANGED in (await it.tool.run(at(750, 230))).content


async def test_a_named_point_on_nothing_listed_is_compared_too_and_a_control_is_not():
    it = await painted(*requests())
    it.driver.ink[(700, 600, 100, 100)] = (255, 0, 0)
    it.driver.ink[(550, 210, 100, 60)] = (255, 0, 0)
    assert CHANGED in (await it.tool.run(at(750, 650, "파란 원"))).content
    await it.tool.look_for_speech()
    it.driver.ink.clear()
    assert "Sent: pressed '요청 0'" in (await it.tool.run(at(600, 230, "요청 0"))).content


async def test_steps_before_the_point_are_reported_and_those_after_it_wait():
    it = await painted(*requests())
    it.driver.on["scroll"] = removed(it)
    move = {"action": "move", "effect": "none", "x": 1, "y": 1}
    it.driver.on["move"] = removed(it)
    out = await it.tool.run({"steps": [move, *at(750, 430)["steps"], *at(750, 230)["steps"]]})
    assert it.driver.clicks == [] and "Sent: moved the pointer" in out.content
    assert "1 more step waits for a fresh look" in out.content
    assert out.content.endswith(CHOOSE)


async def test_an_owner_who_speaks_meanwhile_is_not_talked_over():
    it = await painted(*requests())
    removed(it)()
    it.looker.on_look = it.tool.owner_spoke
    out = await it.tool.run(at(750, 430))
    assert out.content.endswith("do nothing more unless the owner asked for more.")
    assert "Choose again" not in out.content


async def test_a_screen_that_cannot_be_captured_again_does_not_stop_a_click():
    it = await painted(*requests())

    def fail() -> None:
        del it.driver.on["capture"]
        raise OSError("gone")

    it.driver.on["capture"] = fail
    await it.tool.run(at(750, 230))
    assert len(it.driver.clicks) == 1


def test_a_picture_of_another_size_is_another_picture():
    it = Painted()
    it.found = requests()
    (small,), (large,) = it.capture(200), it.capture(400)
    assert difference(small, small) == 0 and difference(small, large) == 1


def test_only_what_is_around_the_point_counts():
    it = Painted()
    (before,) = it.capture(1512)
    it.ink[(100, 100, 24, 10)] = (0, 0, 0)
    (after,) = it.capture(1512)
    display = Display(1, 0, 0, 1512, 982)
    assert difference(before, after, display, (110, 105)) > PATCH_SHARE
    assert difference(before, after, display, (400, 105)) == 0
    assert difference(before, after, display, (0, 0)) == 0
    assert 0 < difference(before, after) < 0.001

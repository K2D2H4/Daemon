"""A click by a point is checked before it is sent, against what the model was shown. The
driver and the looker are fakes; the runner and the tool are real."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from daemon.desktop.driver import Control, Front
from tests.test_desktop_tool import Rig, confirmed, rig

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

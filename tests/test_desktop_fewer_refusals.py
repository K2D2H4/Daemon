"""The name overrules a number or a point only when it is the name of ANOTHER listed control.
Real use (2026-12-30): 7 of 15 calls were refused, most for a label that is not the visible
words. The driver and the looker are fakes; the runner and the tool are real."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.test_desktop_checked_clicks import at, numbered, on_page, shown
from tests.test_desktop_runner import FakeDriver, run, step
from tests.test_desktop_tool import confirmed

# --- a number with a name that is not its label, and no point ---------------------------


@pytest.mark.parametrize(
    ("label", "name"),
    [("Skip invitation", "초대 건너뛰기"), ("운동", "운동 계획"), ("저장 안 함", "저장")],
)
async def test_a_number_is_trusted_when_no_listed_control_has_the_name(label, name):
    it = await shown(on_page(label, 700, 470), on_page("취소", 900, 470))
    out = await it.tool.run(numbered(1, name=name))
    assert it.driver.pressed == [label] and it.driver.clicks == []
    assert out.content.startswith(f"Sent: pressed '{label}'")  # what was pressed, by its label


@pytest.mark.parametrize("where", [(830, 470), (300, 800)])
async def test_the_one_other_control_of_that_name_is_pressed_and_never_the_numbered(where):
    """#1 "저장 안 함" sent as "저장", with a 저장 listed: 저장."""
    it = await shown(on_page("저장 안 함", 700, 470), on_page("저장", *where))
    out = await it.tool.run(numbered(1, name="저장"))
    assert it.driver.pressed == ["저장"] and out.content.startswith("Sent: pressed '저장'")


async def test_one_of_that_name_without_a_number_is_pressed_by_its_point():
    it = await shown(on_page("저장 안 함", 700, 470), on_page("저장", 300, 800))
    marks = it.looker._marks
    marks.seen = replace(marks.seen, numbered=marks.seen.numbered[:1])
    await it.tool.run(numbered(1, name="저장"))
    assert it.driver.pressed == ["저장"]


async def test_several_others_of_that_name_are_told_with_their_points():
    it = await shown(
        on_page("저장 안 함", 700, 470), on_page("저장", 300, 470), on_page("저장", 300, 800)
    )
    out = await it.tool.run(numbered(1, name="저장"))
    assert it.driver.acts() == []
    assert out.content.startswith("Not sent: more than one control fits '저장': '저장' at (")
    assert "Send the point of the one you mean, with its name" in out.content


async def test_a_trusted_number_that_asks_first_is_asked_about_by_its_label():
    it = await shown(on_page("영구 삭제", 700, 470))
    out = await it.tool.run(numbered(1, name="Remove forever"))
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert 'This would click #1 "영구 삭제"' in out.content
    it.tool.new_request()
    await it.tool.run(confirmed(numbered(1, name="Remove forever")))
    assert it.driver.pressed == ["영구 삭제"]


async def test_a_name_that_asks_first_is_asked_about_with_the_label_that_would_be_pressed():
    it = await shown(on_page("Directions", 700, 470))
    out = await it.tool.run(numbered(1, name="삭제"))
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert 'This would click #1 "Directions"' in out.content


@pytest.mark.parametrize(("label", "held"), [("김철수 요청", False), ("김철수 삭제", True)])
async def test_a_card_is_pressed_by_its_number_unless_it_asks_first(label, held):
    """Accepted: the 수락 inside it may not be listed, and without a point the card is what
    the number says."""
    it = await shown(on_page(label, 500, 200, role="link", w=500, h=120))
    out = await it.tool.run(numbered(1, name="수락"))
    assert it.driver.pressed == ([] if held else [label])
    assert it.tool.confirmation_pending() == held and (not held or label in out.content)


async def test_a_number_alone_is_still_refused():
    it = await shown(on_page("저장", 700, 470))
    out = await it.tool.run(numbered(1))
    assert out.content.startswith("Not sent: say what number 1 is") and it.driver.acts() == []


# --- a named point on a listed control with another label --------------------------------


@pytest.mark.parametrize("call", [at(720, 480, "회전"), numbered(2, 720, 480, name="회전")])
async def test_a_named_point_is_clicked_as_it_is_when_nothing_listed_has_the_name(call):
    it = await shown(on_page("Rotate", 700, 470), on_page("Cancel", 900, 470))
    out = await it.tool.run(call)
    assert it.driver.acts() == ["click"] and it.driver.clicks == [(720, 480, 1, "left")]
    assert out.content.startswith("Sent: clicked at (476, 489) on 'Rotate'")


async def test_a_named_point_is_still_refused_when_another_listed_control_has_the_name():
    it = await shown(on_page("Rotate", 700, 470), on_page("회전", 100, 900))
    out = await it.tool.run(at(720, 480, "회전"))
    assert it.driver.acts() == []
    assert "the pictures show 'Rotate' (button), not '회전'" in out.content


async def test_a_named_point_on_what_asks_first_is_asked_about_by_that_label():
    it = await shown(on_page("영구 삭제", 700, 470))
    out = await it.tool.run(at(720, 480, "회전"))
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert "영구 삭제" in out.content.split("This would ")[1].split(". Ask")[0]


# --- scroll at a point ----------------------------------------


async def test_a_scroll_with_a_point_moves_there_first():
    driver = FakeDriver()
    report = await run(driver, step("scroll", dy=300, x=500, y=500))
    assert driver.acts() == ["move", "scroll"]
    assert ("move", (756, 491)) in driver.calls and ("scroll", (300,)) in driver.calls
    assert "scrolled down by 300 at (500, 500)" in report.text()
    driver = FakeDriver()
    await run(driver, step("scroll", dy=-300))
    assert driver.acts() == ["scroll"]

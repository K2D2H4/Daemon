"""Whether the screen is still what the model pointed at: the control under the point is the
first proof, the pixels around it the fallback (run 12, 4e2330f: a field's focus outline handed
the button under it back 5 times in 16, and the model sent it 0 times in 5)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from daemon.desktop.stills import GUARD, PATCH
from tests.test_desktop_tool import _WHERE, click, fill_in, form, grid, sent

CHANGED = "is not what the pictures showed any more"
NOT_FINISHED = "The owner's request is not finished"


def above(name: str) -> tuple[int, int, int, int]:
    """A band right over that button: a focus outline, well inside the patch around its middle."""
    x, y = _WHERE[name]
    return x - 50, y - 26, 100, 4


async def test_a_focus_outline_beside_the_button_that_waits_does_not_hand_it_back():
    it = await form("저장")
    showed = it.driver.on["click"]

    def outlined() -> None:
        showed()
        it.driver.ink[above("저장")] = (30, 100, 235)

    it.driver.on["click"] = outlined
    out = await it.tool.run(fill_in(click("저장")))
    assert it.driver.landed == ["제목", "저장"], out.content
    assert NOT_FINISHED not in out.content and CHANGED not in out.content
    assert out.content.endswith("do nothing more.")


async def test_a_first_click_on_the_same_control_goes_whatever_the_pixels_around_it_did():
    it = await form("저장")
    it.driver.ink[above("저장")] = (30, 100, 235)  # since the look the model has
    out = await it.tool.run(click("저장"))
    assert it.driver.landed == ["저장"] and sent("저장") in out.content
    assert CHANGED not in out.content and "keeps changing" not in out.content


async def test_the_tree_is_read_again_only_when_the_pixels_differ():
    it = await form("저장")
    it.driver.calls.clear()
    await it.tool.run(click("저장"))
    before = [name for name, _ in it.driver.calls]
    assert "visible_controls" not in before[: before.index("click")]

    it = await form("저장")
    it.driver.ink[above("저장")] = (30, 100, 235)
    it.driver.calls.clear()
    await it.tool.run(click("저장"))
    before = [name for name, _ in it.driver.calls]
    assert before[: before.index("click")].count("visible_controls") == 1


def renamed(it: Any, name: str, to: str) -> None:
    """Another control where that one was, as after a list has moved up by a row."""
    at = next(i for i, each in enumerate(it.driver.found) if each.name == name)
    it.driver.found[at] = replace(it.driver.found[at], name=to)
    _WHERE[to] = _WHERE[name]


async def test_a_first_click_where_another_control_has_come_is_not_sent_and_both_are_named():
    """DL-2 of run 12: the list moved after the look, and the old point was on 열기."""
    it = await form("건너뛰기")
    renamed(it, "건너뛰기", "열기")
    out = await it.tool.run(click("건너뛰기"))
    assert it.driver.landed == [] and out.images_in_result
    assert CHANGED in out.content and "'건너뛰기'" in out.content and "'열기'" in out.content
    assert out.content.endswith("Choose again from these pictures.")
    # It is told as often as it sends that point for what was there: never "keeps changing".
    renamed(it, "열기", "닫기")
    again = await it.tool.run(click("닫기"))
    assert it.driver.landed == [] and "'닫기'" in again.content


async def test_a_click_that_waited_is_handed_back_when_another_control_is_at_its_point():
    """DL-1 of run 12: the first press moved the list, the daemon handed the second back with
    "send it now", and the model sent the old point, which was on 열기 by then."""
    it = await form("건너뛰기", "넘기기")
    showed = it.driver.on["click"]

    def moved() -> None:
        showed()
        if "열기" not in _WHERE:
            renamed(it, "넘기기", "열기")

    it.driver.on["click"] = moved
    both = {"steps": [*click("건너뛰기")["steps"], *click("넘기기")["steps"]]}
    out = await it.tool.run(both)
    assert it.driver.landed == ["건너뛰기"] and out.images_in_result
    assert NOT_FINISHED in out.content and "send it now" in out.content
    assert out.content.count("\n") == 2, "one line of what was sent, the displays, one ending"

    # The same point again: it was sent for 넘기기, and the pictures it now has show 열기.
    again = await it.tool.run(click("열기"))
    assert it.driver.landed == ["건너뛰기"], again.content
    assert CHANGED in again.content and "'넘기기'" in again.content and "'열기'" in again.content
    assert again.images_in_result
    # Said once. Sent a third time, the point is what the model means.
    third = await it.tool.run(click("열기"))
    assert it.driver.landed == ["건너뛰기", "열기"] and sent("열기") in third.content


async def test_the_same_control_at_a_handed_back_point_goes():
    it = await form("저장")
    showed = it.driver.on["click"]

    def another_in_front() -> None:
        showed()
        it.driver.window = replace(it.driver.window, window=it.driver.window.window + 1)

    it.driver.on["type_text"] = another_in_front
    out = await it.tool.run(fill_in(click("저장")))
    assert it.driver.landed == ["제목"] and NOT_FINISHED in out.content
    after = await it.tool.run(click("저장"))
    assert it.driver.landed == ["제목", "저장"] and CHANGED not in after.content


NOWHERE = (700, 600)  # of the fake's display, with no control near


def at(point: tuple[int, int]) -> dict[str, Any]:
    return {"steps": [{"action": "click", "effect": "none", **grid(*point)}]}


async def test_where_no_control_is_only_the_near_neighbourhood_is_compared():
    """The outlines of run 12 were 47 to 54.5 points from the point, inside the 108 that were
    compared. What is compared now ends 30 from it; a list row is 20 points high or more, and
    the one that came under the point is all of it."""
    assert GUARD == (120, 60) and GUARD[0] < PATCH[0] and GUARD[1] < PATCH[1]
    x, y = NOWHERE
    it = await form("저장")
    it.driver.ink[(x - 50, y - 50, 100, 6)] = (30, 100, 235)  # 44 to 50 points above
    out = await it.tool.run(at(NOWHERE))
    assert len(it.driver.clicks) == 1 and CHANGED not in out.content

    it = await form("저장")
    it.driver.ink[(x - 50, y - 10, 100, 20)] = (20, 20, 20)  # a row that came under it
    out = await it.tool.run(at(NOWHERE))
    assert it.driver.clicks == [] and CHANGED in out.content and out.images_in_result

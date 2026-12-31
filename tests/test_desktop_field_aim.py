"""A click that typing follows is for a place text can go: beside a field, it goes into the
field (`daemon/desktop/runner.py:_to_the_field`). The driver and the looker are fakes; the
runner and the tool are real.

The window is the owner's, 2026-12-31: a text line, a row of small buttons 28 points under it and
another above it. The model clicked the button under the line twice and nothing three times,
and typed."""

from __future__ import annotations

import re
from typing import Any

from daemon.desktop.driver import Control
from tests.test_desktop_checked_clicks import PAGE, at, on_page, painted
from tests.test_desktop_tool import Painted, Rig, rig

FIELD = (300, 800, 900, 24)  # x, y, w, h: the text line
WENT = re.compile(
    r"Sent: clicked at \(\d+, \d+\) on '메시지' \(field\); from \((\d+), (\d+)\) it went to the "
    r"text field '메시지' (\d+) pt away, since typing follows"
)


def composer(*more: Control) -> list[Control]:
    x, y, w, h = FIELD
    return [
        on_page("굵게", 600, y - 30, w=28, h=24),
        on_page("메시지", x, y, role="field", w=w, h=h),
        on_page("녹음", 600, y + 28, w=28, h=24),
        *more,
    ]


def then(call: dict[str, Any], *steps: tuple[str, str]) -> dict[str, Any]:
    """The call, and after it those steps: (action, text)."""
    more = [{"action": action, "effect": "none", "text": text} for action, text in steps]
    return {"steps": [*call["steps"], *more]}


def in_field(it: Rig) -> bool:
    x, y, w, h = FIELD
    return all(0 <= cx - x < w and 0 <= cy - y < h for cx, cy, _, _ in it.driver.clicks)


def typed(it: Rig) -> list[str]:
    return [args[0] for name, args in it.driver.calls if name == "type_text"]


async def test_a_click_on_the_button_under_a_field_goes_to_the_field_when_typing_follows():
    it = await painted(*composer())
    out = await it.tool.run(then(at(614, 840), ("type", "See you tomorrow")))
    assert it.driver.landed == ["메시지"] and in_field(it)
    assert it.driver.pressed == [] and typed(it) == ["See you tomorrow"]
    went = WENT.search(out.content)
    assert went is not None, out.content
    # The model is told its own point and how far off it was: 840 is 16 under the field's edge.
    assert went.groups() == ("406", "855", "16")
    # As near the model's point as the field reaches: straight above it.
    assert it.driver.clicks[0][0] == 614


async def test_a_point_on_nothing_between_two_rows_goes_to_the_field():
    it = await painted(*composer())
    out = await it.tool.run(then(at(900, 797), ("type", "회의록")))
    assert it.driver.landed == ["메시지"] and in_field(it) and typed(it) == ["회의록"]
    assert "since typing follows" in out.content


async def test_a_click_on_the_button_with_no_typing_after_it_presses_the_button():
    it = await painted(*composer())
    out = await it.tool.run(at(614, 840))
    assert it.driver.landed == ["녹음"] and "typing follows" not in out.content
    # Keys alone are not typing.
    it = await painted(*composer())
    await it.tool.run(then(at(614, 840), ("press", "enter")))
    assert it.driver.landed == ["녹음"]


async def test_keys_between_the_click_and_the_text_are_typing_all_the_same():
    it = await painted(*composer())
    steps = then(at(614, 840), ("press", "command+a"), ("wait", ""), ("type", "Hello"))
    steps["steps"][2].pop("text")
    out = await it.tool.run(steps)
    assert it.driver.acts() == ["click", "chord", "type_text"]
    assert it.driver.landed == ["메시지"] and "since typing follows" in out.content


async def test_a_text_with_the_point_of_the_button_goes_to_the_field():
    it = await painted(*composer())
    await it.tool.run(at(614, 840, action="type", text="Hello"))
    assert it.driver.landed == ["메시지"] and typed(it) == ["Hello"]


async def test_another_click_between_them_leaves_the_first_where_it_was():
    it = await painted(*composer())
    other = at(614, 782, action="type", text="a")
    await it.tool.run({"steps": [*at(614, 840)["steps"], *other["steps"]]})
    assert it.driver.landed[0] == "녹음"


async def test_a_click_on_the_field_is_left_as_it_is():
    it = await painted(*composer())
    out = await it.tool.run(then(at(1000, 812), ("type", "Hello")))
    assert it.driver.clicks == [(999, 812, 1, "left")] and "typing follows" not in out.content


async def test_of_two_fields_equally_near_neither_is_chosen():
    x, y, w, h = FIELD
    it = await painted(*composer(on_page("제목", x, y + 60, role="field", w=w, h=h)))
    # 842: 18 under the one and 18 above the other, and on nothing.
    out = await it.tool.run(then(at(900, 842), ("type", "Hello")))
    assert it.driver.landed == [""] and "typing follows" not in out.content
    # Far enough nearer to one, it is that one.
    it = await painted(*composer(on_page("제목", x, y + 60, role="field", w=w, h=h)))
    await it.tool.run(then(at(900, 828), ("type", "Hello")))
    assert it.driver.landed == ["메시지"]


async def test_a_field_on_another_display_is_not_what_the_click_is_for():
    it = rig(driver=Painted())
    it.driver.screens = [PAGE, (1512, 0, 1512, 982)]
    beside = ((1512, 0, 1512, 982),)
    it.driver.found = [on_page("메시지", 1530, 480, role="field", w=900, h=40, shown=beside)]
    it.tool.look_given(await it.tool.look_for_speech())
    out = await it.tool.run(then(at(1490, 500), ("type", "Hello")))  # 40 from it
    assert it.driver.clicks == [(1489, 500, 1, "left")] and "typing follows" not in out.content


async def test_a_field_in_a_window_that_is_not_in_front_is_not_what_the_click_is_for():
    x, y, w, h = FIELD
    behind = on_page("메시지", x, y, role="field", w=w, h=h, window=8)
    it = await painted(on_page("녹음", 600, y + 28, w=28, h=24), behind)
    await it.tool.run(then(at(614, 840), ("type", "Hello")))
    assert it.driver.landed == ["녹음"]


async def test_a_field_further_off_than_sixty_points_is_not_what_the_click_is_for():
    it = await painted(*composer())
    await it.tool.run(then(at(900, 890), ("type", "Hello")))  # 66 under it
    assert it.driver.landed == [""]


async def test_a_step_the_model_called_a_delete_is_asked_about_where_it_was_put():
    it = await painted(*composer())
    call = then(at(614, 840, effect="delete"), ("type", "Hello"))
    assert '"녹음" at (406, 855)' in it.tool.preview(call)
    out = await it.tool.run(call)
    assert it.driver.acts() == [] and 'would click "녹음" at (406, 855)' in out.content


async def test_the_question_before_a_delete_is_of_the_field_and_not_of_what_the_point_was_on():
    x, y, w, h = FIELD
    # The raw point is on a delete button: it is never pressed, so nothing is asked.
    it = await painted(
        on_page("메시지", x, y, role="field", w=w, h=h), on_page("삭제", 600, y + 28, w=28, h=24)
    )
    call = then(at(614, 840), ("type", "Hello"))
    assert '"메시지"' in it.tool.preview(call) and "삭제" not in it.tool.preview(call)
    await it.tool.run(call)
    assert it.driver.landed == ["메시지"] and not it.tool.confirmation_pending()
    # A field that deletes by its name is asked about, though the raw point was on nothing.
    it = await painted(on_page("삭제할 이름", x, y, role="field", w=w, h=h))
    out = await it.tool.run(then(at(900, 840), ("type", "Hello")))
    assert it.driver.acts() == [] and 'would click "삭제할 이름"' in out.content


async def test_a_field_without_a_name_is_gone_to_as_well():
    x, y, w, h = FIELD
    it = await painted(on_page("", x, y, role="field", w=w, h=h))
    out = await it.tool.run(then(at(900, 840), ("type", "Hello")))
    assert in_field(it)
    assert "it went to a text field 16 pt away, since typing follows" in out.content


async def test_the_same_batch_sent_again_is_the_same_batch():
    """The repeat rule compares what was clicked: twice the model's point is twice the field."""
    it = await painted(*composer())
    call = then(at(614, 840), ("type", "Hello"))
    await it.tool.run(call)
    again = await it.tool.run(call)
    assert again.content.startswith("Not sent: this is the batch that was just sent")
    assert typed(it) == ["Hello"]

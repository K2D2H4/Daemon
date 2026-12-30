"""The model sends points and nothing else: 0-1000 on the picture of a display. What the daemon
reads of the controls it keeps to itself, for the question before a delete, for what a click
is said to have landed on, and for going on with a batch (docs/adr/0026, 2026-12-30)."""

from __future__ import annotations

import json

import pytest

from daemon.companion import DESKTOP_CONTRACT
from daemon.desktop.driver import Display
from daemon.desktop.plan import NO_NUMBERS, PlanError, Step, desktop_parameters, parse_batch
from daemon.desktop.runner import _on_display
from tests.test_desktop_checked_clicks import at, changes, on_page, painted
from tests.test_desktop_tool import confirmed, rig, yes

# The owner's three, the second left of the main one.
THREE = (
    Display(1, 0, 0, 2560, 1440),
    Display(2, -2056, 0, 2056, 1329),
    Display(3, 2560, 0, 2560, 1440),
)


# --- what the model is offered -------------------------------------------------


def test_a_step_has_a_point_and_no_number_or_name():
    step = desktop_parameters()["properties"]["steps"]["items"]["properties"]
    assert set(step) == {"action", "effect", "x", "y", "display", "dy", "text"}
    assert "0-1000" in step["x"]["description"] and "1" in step["display"]["description"]


def test_the_contract_speaks_of_points_only_and_all_of_it_is_short():
    assert "number" not in DESKTOP_CONTRACT and "name" not in DESKTOP_CONTRACT
    it = rig()
    whole = (
        len(DESKTOP_CONTRACT)
        + len(it.tool.spec.description)
        + len(json.dumps(it.tool.spec.parameters, ensure_ascii=False))
    )
    assert whole < 2500, whole


# --- what it may still send ----------------------------------------------------


def one(**fields):
    return parse_batch({"steps": [{"effect": "none", **fields}]})


def test_a_name_is_ignored_and_a_number_beside_a_point_too():
    point = (Step("click", "none", x=500, y=300),)
    assert one(action="click", name="저장", x=500, y=300) == point
    assert one(action="click", mark=7, name="저장", x=500, y=300) == point
    assert one(action="click", text="저장", x=500, y=300) == point
    assert one(action="press", name="저장", text="enter") == (Step("press", "none", text="enter"),)


@pytest.mark.parametrize("action", ["click", "double_click", "right_click", "type"])
def test_a_number_without_a_point_is_refused_in_one_plain_sentence(action):
    with pytest.raises(PlanError) as refused:
        one(action=action, mark=7, name="저장", text="a")
    assert str(refused.value) == f"step 1: {NO_NUMBERS}"
    assert "x and y" in NO_NUMBERS and "0-1000" in NO_NUMBERS


def test_a_click_needs_a_point():
    with pytest.raises(PlanError, match="needs x and y"):
        one(action="click", name="저장")


# --- where a point is ----------------------------------------------------------


@pytest.mark.parametrize(
    ("display", "x", "y", "point"),
    [
        (1, 0, 0, (0, 0)),
        (1, 500, 500, (1280, 720)),
        (1, 1000, 1000, (2559, 1439)),
        (2, 0, 0, (-2056, 0)),
        (2, 500, 500, (-1028, 664)),
        (2, 1000, 1000, (-1, 1328)),
        (3, 0, 1000, (2560, 1439)),
        (3, 250, 100, (3200, 144)),
    ],
)
def test_a_point_is_a_share_of_its_displays_picture(display, x, y, point):
    assert _on_display(x, y, THREE[display - 1]) == point


async def test_a_click_goes_to_the_display_it_names_and_to_the_main_one_without():
    it = rig()
    it.driver.screens = [(d.x, d.y, d.w, d.h) for d in THREE]
    steps = [
        {"action": "click", "effect": "none", "x": 500, "y": 500, "display": 2},
        {"action": "move", "effect": "none", "x": 500, "y": 500},
    ]
    await it.tool.run({"steps": steps})
    assert it.driver.clicks == [(-1028, 664, 1, "left")]
    assert ("move", (1280, 720)) in it.driver.calls


# --- what the daemon reads for itself ------------------------------------------


async def test_a_click_is_said_to_have_landed_on_what_is_there():
    it = await painted(on_page("저장", 700, 470))
    out = await it.tool.run(at(750, 490))
    assert it.driver.clicks == [(750, 490, 1, "left")] and it.driver.pressed == []
    assert out.content.startswith("Sent: clicked at (496, 499) on '저장' (button)")
    assert it.tool.preview(at(750, 490)) == 'click "저장" at (496, 499)'


async def test_a_point_on_a_delete_control_is_asked_about_by_its_label():
    it = await painted(on_page("삭제", 700, 470))
    out = await it.tool.run(at(750, 490))
    assert it.driver.clicks == [] and 'would click "삭제" at (496, 499)' in out.content
    # The yes may come with a point a little off, as long as it is on the same control.
    assert "Sent: clicked at (496, 499) on '삭제'" in (await yes(it, at(760, 495))).content
    assert it.driver.clicks == [(750, 490, 1, "left")]


async def test_a_confirmed_call_that_points_elsewhere_is_a_new_request():
    it = await painted(on_page("삭제", 700, 470), on_page("모두 삭제", 700, 600))
    await it.tool.run(at(750, 490))
    out = await yes(it, at(750, 620))
    assert it.driver.clicks == [] and '"모두 삭제"' in out.content
    assert "Ask the owner" in out.content


async def test_a_number_from_an_older_call_is_refused_and_a_name_changes_nothing():
    it = await painted(on_page("저장", 700, 470))
    old = {"steps": [{"action": "click", "effect": "none", "mark": 1, "name": "저장"}]}
    with pytest.raises(Exception, match="numbers are not used"):
        await it.tool.run(old)
    named = at(750, 490)
    named["steps"][0]["name"] = "something else"
    assert "Sent: clicked at (496, 499) on '저장'" in (await it.tool.run(named)).content


# --- what waited for a look is sent from here ----------------------------------


def fill_in(then):
    """A text for the field at a point, and a click after it."""
    typed = at(400, 220, action="type", text="회의록")["steps"]
    return {"steps": [*typed, *then["steps"]]}


def field_and_button():
    return on_page("제목", 200, 200, role="field", w=400), on_page("저장", 200, 500)


async def test_a_click_that_waited_goes_when_the_screen_around_it_is_as_the_model_saw_it():
    it = await painted(*field_and_button())
    changes(it, "type_text", (210, 205, 60, 20))  # what was typed shows in the field
    it.driver.on["click"] = lambda: it.driver.ink.setdefault((200, 190, 400, 4), (0, 0, 200))
    out = await it.tool.run(fill_in(at(250, 520)))
    assert it.driver.acts() == ["click", "type_text", "click"]
    assert it.driver.landed == ["제목", "저장"]
    assert "not finished" not in out.content and out.content.count("Sent:") == 3


async def test_a_click_that_waited_is_handed_back_when_the_screen_there_has_changed():
    it = await painted(*field_and_button())
    field, _ = it.driver.found

    def covered() -> None:  # something came up over the button
        it.driver.found[:] = [field, on_page("취소", 200, 490, w=120, h=60)]

    it.driver.on["type_text"] = covered
    out = await it.tool.run(fill_in(at(250, 520)))
    assert it.driver.acts() == ["click", "type_text"]
    assert out.content.endswith(
        "The owner's request is not finished: 1 more step waited for these pictures, so send "
        "it now, with what the pictures show."
    )
    assert "Not sent" not in out.content and len(out.images) == 2


async def test_a_click_that_waited_is_handed_back_when_another_window_is_in_front():
    it = await painted(*field_and_button())
    changes(it, "type_text", (210, 205, 60, 20))

    def another() -> None:
        it.driver.window = replace_window(it.driver.window)

    it.driver.on["type_text"] = lambda: (changes_now(it), another())
    out = await it.tool.run(fill_in(at(250, 520)))
    assert it.driver.acts() == ["click", "type_text"] and "not finished" in out.content


async def test_a_delete_that_waited_is_handed_back_and_never_sent_from_here():
    it = await painted(on_page("제목", 200, 200, role="field", w=400), on_page("삭제", 200, 500))
    changes(it, "type_text", (210, 205, 60, 20))
    it.driver.on["click"] = lambda: it.driver.ink.setdefault((200, 190, 400, 4), (0, 0, 200))
    out = await it.tool.run(fill_in(at(250, 520)))
    assert it.driver.acts() == ["click", "type_text"] and "not finished" in out.content
    again = await it.tool.run(confirmed(at(250, 520)))
    assert "Ask the owner" in again.content and len(it.driver.clicks) == 1


def replace_window(front):
    from dataclasses import replace

    return replace(front, window=front.window + 1)


def changes_now(it) -> None:
    it.driver.ink[(210, 205, 60, 20)] = (200, 0, 0)

"""A batch chosen on pictures from before another window came in front is not sent: it gets
one refusal and fresh pictures, and sent again from those it goes.

In real use `open_path` brought the notes application forward and, two seconds later and
with no look since, `wait ; click ; press cmd+v` went out on the pictures from before. The
control under the click's point was the same on the old look and now, so nothing stopped it."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from daemon.desktop.driver import Front
from daemon.desktop.look import Look
from tests.test_desktop_tool import NOTE, Rig, click, confirmed, keys, rig, yes

REFUSED = (
    "Not sent: the window in front changed since the pictures you chose from.\n"
    f"{NOTE}\nChoose again from these pictures."
)
NOTES = Front(pid=2, app="Notes", window=9)


async def seeing(*names: str) -> Rig:
    """A rig whose looks say which window was in front, as the real looker's do, and whose
    model has been given one of them."""
    it = rig(*names)
    plain = it.looker.look

    async def look(*, force: bool = False) -> Look | None:
        taken = await plain(force=force)
        window = it.driver.window
        return taken and replace(taken, front=(window.pid, window.window))

    it.looker.look = look  # type: ignore[method-assign]
    it.tool.look_given(await it.looker.look(force=True))
    it.looker.looks.clear()
    return it


def paste(name: str) -> dict[str, Any]:
    """The batch of that day: a wait, a click and the keys."""
    return {
        "steps": [
            {"action": "wait", "effect": "none"},
            *click(name)["steps"],
            *keys("cmd+v")["steps"],
        ]
    }


async def test_a_batch_chosen_before_another_window_came_in_front_is_not_sent():
    it = await seeing("New page")
    # `open_path` did that, and nothing looked. Its window has a button at that very point.
    it.driver.window = NOTES
    theirs = {"pid": NOTES.pid, "window": NOTES.window}
    it.driver.found = [replace(each, **theirs) for each in it.driver.found]
    out = await it.tool.run(paste("New page"))
    assert it.driver.acts() == []
    assert out.content == REFUSED
    assert [image.data for image in out.images] == [b"one", b"two"] and out.images_in_result
    assert it.looker.looks == [True]
    # Those pictures are the ones it has now, and the same batch from them goes.
    out = await it.tool.run(paste("New page"))
    assert "Sent: clicked" in out.content and "Sent: pressed the keys cmd+v" in out.content
    assert "chord" in it.driver.acts()


async def test_the_same_window_in_front_changes_nothing():
    it = await seeing("New page")
    out = await it.tool.run(paste("New page"))
    assert "Sent: clicked" in out.content and "Sent: pressed the keys cmd+v" in out.content


@pytest.mark.parametrize(
    "first",
    [
        {"action": "click", "effect": "none", "x": 500, "y": 500},
        {"action": "double_click", "effect": "none", "x": 500, "y": 500},
        {"action": "right_click", "effect": "none", "x": 500, "y": 500},
        {"action": "press", "effect": "none", "text": "cmd+v"},
        {"action": "type", "effect": "none", "text": "hello"},
        {"action": "scroll", "effect": "none", "dy": -3},
    ],
)
async def test_every_act_in_the_window_in_front_is_held_back(first):
    it = await seeing("New page")
    it.driver.window = NOTES
    out = await it.tool.run({"steps": [first]})
    assert out.content == REFUSED and it.driver.acts() == []


@pytest.mark.parametrize(
    "steps",
    [
        [{"action": "open", "effect": "none", "text": "Notes"}],
        [
            {"action": "wait", "effect": "none"},
            {"action": "open", "effect": "none", "text": "Notes"},
        ],
        [{"action": "wait", "effect": "none"}],
    ],
)
async def test_a_batch_that_begins_by_opening_or_only_waits_is_not_refused(steps):
    it = await seeing("New page")
    it.driver.window = NOTES
    out = await it.tool.run({"steps": steps})
    assert not out.content.startswith("Not sent: the window in front changed")


async def test_a_look_that_did_not_say_what_was_in_front_refuses_nothing():
    it = rig("New page")  # its looks carry no window
    it.driver.window = NOTES
    assert "Sent: pressed the keys cmd+v" in (await it.tool.run(keys("cmd+v"))).content


async def test_a_front_that_cannot_be_read_now_refuses_nothing():
    it = await seeing("New page")

    def fail() -> None:
        raise OSError("no answer")

    it.driver.on["front"] = fail
    out = await it.tool.run({"steps": [{"action": "scroll", "effect": "none", "dy": -3}]})
    assert not out.content.startswith("Not sent: the window in front changed")
    assert it.looker.looks == []


@pytest.mark.parametrize(
    ("was", "now", "refused"),
    [
        (Front(1, "Finder", 0), Front(1, "Finder", 8), False),  # no window known then
        (Front(1, "Finder", 7), Front(1, "Finder", 0), False),  # none known now
        (Front(1, "Finder", 0), Front(2, "Notes", 0), True),  # another application
        (Front(1, "Finder", 7), Front(1, "Finder", 8), True),  # another of its windows
    ],
)
async def test_with_no_window_number_the_application_alone_is_compared(was, now, refused):
    it = rig("New page")
    it.driver.window = was
    look = await it.looker.look(force=True)
    it.tool.look_given(replace(look, front=(was.pid, was.window)))
    it.driver.window = now
    out = await it.tool.run({"steps": [{"action": "scroll", "effect": "none", "dy": -3}]})
    assert (out.content.split("\n")[0] == REFUSED.split("\n")[0]) is refused


async def test_a_window_its_own_batch_brought_forward_is_the_one_it_has_seen():
    """The look in that batch's result was taken with it in front."""
    it = await seeing("New page")
    it.driver.on["click"] = lambda: setattr(it.driver, "window", NOTES)
    first = await it.tool.run(click("New page"))
    assert "Sent: clicked" in first.content and first.images
    del it.driver.on["click"]
    out = await it.tool.run(keys("cmd+v"))
    assert "Sent: pressed the keys cmd+v" in out.content


async def test_a_batch_sent_before_is_told_of_the_window_and_not_of_the_repeat():
    it = await seeing("New page")
    assert "Sent" in (await it.tool.run(keys("cmd+v"))).content
    it.driver.window = NOTES
    assert (await it.tool.run(keys("cmd+v"))).content == REFUSED
    assert "Sent: pressed the keys cmd+v" in (await it.tool.run(keys("cmd+v"))).content


async def test_what_needs_a_yes_is_not_asked_about_on_pictures_from_before():
    it = await seeing("삭제")
    it.driver.window = NOTES
    out = await it.tool.run(click("삭제", "delete"))
    assert out.content == REFUSED and not it.tool.confirmation_pending()
    out = await it.tool.run(click("삭제", "delete"))
    assert out.content.startswith('Not sent. This would click "삭제"')


async def test_a_yes_keeps_its_own_rule_and_is_refused_once():
    it = await seeing()
    await it.tool.run(keys("cmd+backspace"))
    assert it.tool.confirmation_pending()
    it.driver.window = NOTES
    out = await yes(it, keys("cmd+backspace"))
    assert out.content == "Not done: the window in front changed while waiting. Nothing was sent."
    assert it.driver.acts() == [] and out.images == ()


async def test_a_yes_with_the_same_window_in_front_still_runs():
    it = await seeing()
    await it.tool.run(keys("cmd+backspace"))
    out = await it.tool.run(confirmed(keys("cmd+backspace")))  # the model's own yes: asked again
    assert it.tool.confirmation_pending() and it.driver.acts() == []
    out = await yes(it, keys("cmd+backspace"))
    assert "Sent: pressed the keys cmd+backspace" in out.content


async def test_a_new_session_has_seen_no_window():
    it = await seeing("New page")
    it.tool.new_session()
    it.driver.window = NOTES
    assert "Sent: pressed the keys a" in (await it.tool.run(keys("a"))).content


# --- after `open_path` (the voice conversation asks for it) ----------------------


async def test_what_open_path_opened_is_shown_and_the_batch_after_it_goes_first_time():
    it = await seeing("New page")
    theirs = {"pid": NOTES.pid, "window": NOTES.window}
    it.driver.window = NOTES  # `open_path` did that
    it.driver.found = [replace(each, **theirs) for each in it.driver.found]
    out = await it.tool.shown_after_open("opened Notes")
    assert out is not None
    assert out.content == (
        f"opened Notes\n{NOTE}\n"
        "These are the owner's screens now. If what the owner asked for is not done yet, send "
        "the next step from these pictures; if it is done, say what happened and do nothing "
        "more."
    )
    assert [image.data for image in out.images] == [b"one", b"two"] and out.images_in_result
    # At rest first, for as long as this tool's own `open` gets, and of every display.
    assert it.looker.settled == [(None, 2.0)] and it.looker.looks == [True]
    out = await it.tool.run(paste("New page"))
    assert "Sent: clicked" in out.content and "Sent: pressed the keys cmd+v" in out.content


async def test_without_that_look_the_same_batch_is_refused():
    it = await seeing("New page")
    it.driver.window = NOTES
    assert (await it.tool.run(paste("New page"))).content == REFUSED


async def test_no_pictures_after_open_path_while_a_batch_waits_for_a_yes_or_none_can_be_taken():
    it = await seeing()
    await it.tool.run(keys("cmd+backspace"))
    assert it.tool.confirmation_pending()
    assert await it.tool.shown_after_open("opened Notes") is None and it.looker.looks == []
    it = await seeing()
    it.looker.answers = False
    assert await it.tool.shown_after_open("opened Notes") is None

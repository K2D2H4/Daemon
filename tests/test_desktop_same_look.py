"""A look at screens that are as the model was last given them is told and not sent, where
that is switched on. The stills are painted and compared for real; the driver is a fake."""

from __future__ import annotations

import io
from dataclasses import replace
from typing import Any

import pytest
from PIL import Image

from daemon.desktop import look as look_module
from daemon.desktop.confirm import Confirmations
from daemon.desktop.look import NOTHING_NEW, Look, shows_nothing_new
from daemon.desktop.stills import REST_SHARE, difference, shows_the_same
from daemon.tools import desktop
from daemon.tools.desktop import DesktopTool
from tests.test_desktop_tool import FAR, FakeLooker, Painted, Rig, click, rig, sent

ON_THE_RIGHT = (2000, 500, 60, 60)  # a frame of the second display


class TrueLooker(FakeLooker):
    """Its pictures are the driver's own, one of each display, as the real one's are."""

    async def look(self, *, force: bool = False) -> Look | None:
        look = await super().look(force=force)
        if look is None:
            return None
        seen = look.seen
        return Look(seen.pictures, look_module._note(seen.displays), seen)


async def two_displays(*names: str, **settings: Any) -> Rig:
    """Two displays side by side, the buttons on the first, and a model that has been given
    this session's first look. A click shows on the first display, far from the buttons."""
    settings.setdefault("skip_same_look", True)
    if settings["skip_same_look"] is None:  # the tool as it is made with nothing said
        del settings["skip_same_look"]
    driver = Painted()
    driver.screens.append((1512, 0, 1512, 982))
    it = rig(*names, driver=driver)
    looker = TrueLooker(it.driver, it.looker._marks)
    tool = DesktopTool(it.runner, looker=looker, confirmations=Confirmations(), **settings)
    turn = iter(range(1, 100))
    driver.on["click"] = lambda: driver.ink.update({FAR: (next(turn) * 20, 200, 0)})
    tool.new_session()
    first = await tool.look_for_speech()
    assert first is not None and len(first.pictures) == 2
    tool.look_given(first)
    return Rig(driver, looker, it.runner, tool)


def grey(level: int, dot: tuple[int, int, int] | None = None) -> bytes:
    image = Image.new("RGB", (1536, 864), (level, level, level))
    if dot is not None:
        image.putpixel((700, 400), dot)
    out = io.BytesIO()
    image.save(out, format="BMP")
    return out.getvalue()


# --- what counts as the same -----------------------------------------------------


def test_one_pixel_is_enough_for_a_still_to_show_something_new():
    """Far under what counts as rest: a typed word is a few hundred pixels of 1.3 million."""
    one, other = grey(240), grey(240, dot=(0, 0, 0))
    assert 0 < difference(one, other) < REST_SHARE
    assert not shows_the_same(one, other)


def test_a_shade_no_eye_tells_apart_is_the_same():
    assert shows_the_same(grey(240), grey(240)) and shows_the_same(grey(240), grey(235))
    assert not shows_the_same(grey(240), grey(230))


def test_stills_of_another_size_do_not_show_the_same():
    small = io.BytesIO()
    Image.new("RGB", (1024, 576), (240, 240, 240)).save(small, format="BMP")
    assert not shows_the_same(grey(240), small.getvalue())


async def test_a_look_shows_nothing_new_only_when_every_display_is_as_it_was():
    it = await two_displays("저장")
    theirs = it.runner.seen().pictures
    again = await it.looker.look(force=True)
    assert again is not None and shows_nothing_new(again, theirs)
    it.driver.ink[ON_THE_RIGHT] = (200, 0, 0)
    other = await it.looker.look(force=True)
    assert other is not None and not shows_nothing_new(other, theirs)


async def test_a_look_that_cannot_be_compared_is_not_taken_for_the_same():
    it = await two_displays("저장")
    look = await it.looker.look(force=True)
    assert look is not None
    assert not shows_nothing_new(look, ())
    assert not shows_nothing_new(look, look.seen.pictures[:1])
    bare = replace(look, seen=replace(look.seen, pictures=()))
    assert not shows_nothing_new(bare, look.seen.pictures)
    assert not shows_nothing_new(bare, ())


# --- the tool -------------------------------------------------------------------


async def test_after_a_click_that_shows_on_one_display_every_display_is_pictured():
    """All or none: with only the display that changed, a press on another lost its aim."""
    it = await two_displays("저장")
    out = await it.tool.run(click("저장"))
    first, note, ending = out.content.split("\n")
    assert first.startswith(sent("저장"))
    assert note == (
        "Display 1 of 2 (main, on the left), display 2 of 2 (on the right), in that order."
    )
    assert ending.startswith("These are the owner's screens now. If what the owner asked for")
    assert [image.data for image in out.images] == list(it.runner.seen().pictures)
    assert out.images_in_result and it.tool.spared() == 0


async def test_a_result_on_screens_that_show_nothing_new_says_so_and_brings_no_picture():
    it = await two_displays("저장", "공유")
    del it.driver.on["click"]  # it shows nowhere
    out = await it.tool.run(click("저장"))
    assert out.images == () and out.images_in_result
    assert out.content.split("\n")[1:] == [
        "The screens are as in the last pictures you were given, so no new ones are sent.",
        "If they show that what the owner asked for is done, say what happened and do "
        "nothing more; if not, choose again from them.",
    ]
    assert "These are" not in out.content and "these pictures" not in out.content
    assert it.tool.spared() == 1
    # The look that was not sent is what the model has, so the next point is on it.
    it.driver.on["click"] = lambda: it.driver.ink.update({FAR: (20, 200, 0)})
    again = await it.tool.run(click("공유"))
    assert sent("공유") in again.content and len(again.images) == 2


async def test_the_first_look_of_a_session_is_sent_though_the_screens_are_as_before():
    it = await two_displays("저장")
    it.tool.look_given(replace(await it.tool.look_for_speech()))
    assert it.tool.spared() == 1
    it.tool.new_session()
    assert it.tool.spared() == 0
    look = await it.tool.look_for_speech()
    assert look is not None and len(look.pictures) == 2
    it.tool.look_given(look)
    assert it.tool.spared() == 0


async def test_a_look_for_the_owners_words_on_the_same_screens_has_nothing_to_send():
    it = await two_displays("저장")
    look = await it.tool.look_for_speech()
    assert look is not None and look.pictures == () and look.note == NOTHING_NEW
    assert it.tool.spared() == 0  # counted when it is given, and it may never be
    it.tool.look_given(look)
    assert it.tool.spared() == 1 and it.runner.seen() is look.seen


async def test_a_look_is_compared_with_what_was_sent_and_not_with_the_last_look():
    """A display that fades a little at every look: each is like the one before, and the
    third is not like the picture the model has."""
    it = await two_displays("저장")
    pictures = []
    for shade in (236, 233, 230, 227):  # of 240; the same is at most 8 away
        it.driver.ink[ON_THE_RIGHT] = (shade, shade, shade)
        look = await it.tool.look_for_speech()
        assert look is not None
        it.tool.look_given(look)
        pictures.append(len(look.pictures))
    assert pictures == [0, 0, 2, 0]


async def test_a_look_that_was_never_given_is_not_what_the_next_one_is_compared_with():
    it = await two_displays("저장")
    it.driver.ink[ON_THE_RIGHT] = (200, 0, 0)
    held = await it.tool.look_for_speech()  # and dropped: the model never had it
    assert held is not None and len(held.pictures) == 2
    again = await it.looker.look(force=True)
    assert again is not None
    assert len((await it.tool._shown("x", again)).images) == 2


async def test_other_displays_than_the_model_was_shown_are_pictured():
    it = await two_displays("저장")
    it.driver.screens.append((3024, 0, 1512, 982))
    look = await it.tool.look_for_speech()
    assert look is not None and len(look.pictures) == 3


async def test_a_screen_that_was_still_changing_is_pictured_though_this_instant_is_the_same():
    it = await two_displays("저장")
    del it.driver.on["click"]
    it.looker.rests = False
    out = await it.tool.run(click("저장"))
    assert len(out.images) == 2 and "still changing when these pictures were taken" in out.content


@pytest.mark.parametrize("asked", [None, False], ids=["unset", "off"])
async def test_unless_it_is_switched_on_the_pictures_go_with_every_look(asked: bool | None):
    it = await two_displays("저장", skip_same_look=asked)
    del it.driver.on["click"]
    out = await it.tool.run(click("저장"))
    assert len(out.images) == 2 and it.tool.spared() == 0
    look = await it.tool.look_for_speech()
    assert look is not None and len(look.pictures) == 2


async def test_a_refusal_on_screens_that_show_nothing_new_asks_to_choose_from_the_last_pictures():
    """A newer look than the model has was taken and never sent, so the delete is not asked
    about. The look this brings shows what the model has: it is told so, and from then on
    its point is on the newest look."""
    it = await two_displays("삭제")
    await it.looker.look(force=True)  # newer, and not given
    out = await it.tool.run(click("삭제", "delete"))
    assert out.images == () and out.content.split("\n") == [
        "Not sent: newer pictures of the screens were taken before this could be.",
        "The screens are as in the last pictures you were given, so no new ones are sent.",
        "Choose again from the last pictures.",
    ]
    asked = await it.tool.run(click("삭제", "delete"))
    assert asked.content.startswith("Not sent. This would click") and it.tool.confirmation_pending()


@pytest.mark.parametrize("waiting", [1, 2])
def test_steps_that_waited_for_a_look_with_nothing_new_are_sent_by_the_last_pictures(
    waiting: int,
):
    shown = desktop.ToolOutput("Sent.\n" + NOTHING_NEW)
    steps, them = ("1 more step", "it") if waiting == 1 else ("2 more steps", "them")
    out = desktop._ended(shown, desktop._NOT_FINISHED.format(steps=steps, them=them))
    assert out.content.endswith(
        f"The owner's request is not finished: {steps} waited for this look, so send {them} "
        "now, with what the last pictures show."
    )
    unsure = desktop._ended(shown, desktop._NOT_SURE.format(steps=steps, them=them))
    assert unsure.content.endswith(
        f"{steps} waited for this look. The last click shows no change: if the last pictures "
        f"show that it worked, send {them} now; if not, choose again from them."
    )


def test_every_ending_reads_without_pictures():
    """None points at pictures the result does not bring."""
    shown = desktop.ToolOutput("Sent.\n" + NOTHING_NEW)
    for ending in (
        desktop._AFTER_BATCH, desktop._AFTER_STOP, desktop._AFTER_SPEECH, desktop._NOT_FINISHED,
        desktop._NOT_SURE, desktop._CHOOSE_AGAIN, desktop._OR_CHOOSE_AGAIN,
    ):
        said = desktop._ended(shown, ending).content
        assert "these pictures" not in said and "These are" not in said
        assert "the pictures show" not in said

"""A click by a point is checked before it is sent, against what the model was shown. The
driver and the looker are fakes; the runner and the tool are real."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from daemon.desktop.driver import Control, Display
from daemon.desktop.look import NOTHING_NEW
from daemon.desktop.plan import Step
from daemon.desktop.stills import PATCH_SHARE, difference, patch
from tests.test_desktop_tool import NOTE, Painted, Rig, confirmed, keys, rig

PAGE = (0, 0, 1512, 982)  # the main display of the fake, and one window over all of it


def on_page(name: str, x: int, y: int, role: str = "button", **fields: Any) -> Control:
    fields = {"w": 100, "h": 40, "pid": 1, "window": 7, "shown": (PAGE,), **fields}
    return Control(x * 10_000 + y, role, name, x, y, **fields)


async def shown(*controls: Control, unread: bool = False) -> Rig:
    """After a look at those, of a window that may hold more when `unread`."""
    it = rig()
    it.driver.windows_unread = frozenset({(1, 7)} if unread else ())
    it.driver.found = list(controls)
    it.tool.look_given(await it.tool.look_for_speech())
    return it


def at(x: int, y: int, action: str = "click", **fields: Any) -> dict:
    """A click on a point of the fake's display, given in points."""
    step = {"action": action, "effect": "none", **fields}
    return {"steps": [step | {"x": round(x * 1000 / 1512), "y": round(y * 1000 / 982)}]}


# --- A. a point on what pays or deletes ---------------------------------------


@pytest.mark.parametrize("label", ["삭제", "결제하기"])
@pytest.mark.parametrize("role", ["button", "row"])
async def test_a_point_on_a_delete_control_is_asked_about_by_its_label(label, role):
    it = await shown(on_page(label, 700, 470, role=role))
    call = at(720, 480)
    assert f'"{label}"' in it.tool.preview(call)
    out = await it.tool.run(call)
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert f'This would click "{label}" at (476, 489). Ask the owner' in out.content
    it.tool.new_request()
    await it.tool.run(confirmed(call))
    assert it.driver.clicks == [(720, 480, 1, "left")]


@pytest.mark.parametrize("role", ["button", "link", "menuitem", "cell", "row"])
async def test_a_delete_control_that_offers_no_press_is_asked_about_too(role):
    it = await shown(on_page("삭제", 700, 470, role=role, pressable=False))
    out = await it.tool.run(at(720, 480))
    assert it.driver.acts() == [] and 'This would click "삭제"' in out.content


async def test_a_picture_in_a_row_does_not_hide_what_the_row_does():
    row = on_page("영구 삭제", 500, 200, role="row", w=500, h=120, pressable=False)
    it = await shown(row, on_page("휴지통", 510, 210, role="image", w=30, h=30))
    await it.tool.run(at(520, 220))
    assert it.driver.acts() == [] and it.tool.confirmation_pending()


async def test_only_what_the_point_would_press_is_asked_about():
    card = on_page("삭제한 글 되돌리기", 500, 200, role="link", w=500, h=120)
    it = await shown(
        card,
        on_page("닫기", 900, 260),  # inside the card
        on_page("삭제하면 되돌릴 수 없습니다", 500, 500, role="text", pressable=False),
        on_page("삭제", 900, 700),
    )
    for x, y in ((930, 280), (510, 510), (850, 720)):
        await it.tool.run(at(x, y))
        assert not it.tool.confirmation_pending()
    assert len(it.driver.clicks) == 3
    await it.tool.run(at(510, 210))
    assert it.tool.confirmation_pending() and len(it.driver.clicks) == 3


async def test_a_bare_point_on_a_delete_control_further_on_in_a_batch_goes_back_to_the_model():
    it = await shown(on_page("열기", 200, 200), on_page("삭제", 700, 470))
    out = await it.tool.run({"steps": [*at(220, 220)["steps"], *at(720, 480)["steps"]]})
    assert it.driver.acts() == ["click"] and "1 more step" in out.content


async def test_a_point_on_a_display_that_is_gone_is_not_sent():
    it = await shown(on_page("건너뛰기", 700, 470))
    out = await it.tool.run(at(720, 480, display=3))
    assert it.driver.acts() == [] and "display 3 is not connected" in out.content


def looked(it: Rig, *controls: Control, turn: int = 1) -> Callable[[], None]:
    """A look that began when the owner spoke is only finished at the `turn`th call of this."""
    turns = iter(range(1, 100))

    def land() -> None:
        if next(turns) == turn:
            it.driver.found = list(controls)
            it.looker._marks.issue(controls, (Display(1, *PAGE),))

    return land


@pytest.mark.parametrize("turn", [1, 2], ids=["before it is aimed", "just before it is sent"])
async def test_a_look_that_lands_in_the_middle_of_a_call_settles_nothing(turn):
    """보관하기 was what the call was judged on, and 삭제하기 is there by the new look."""
    it = await shown(on_page("영구 보관하기", 700, 470))
    it.driver.on["owner_input"] = looked(it, on_page("영구 삭제하기", 700, 470), turn=turn)
    out = await it.tool.run(at(720, 480))
    assert it.driver.acts() == []
    assert out.content == (
        "Not sent: newer pictures of the screens were taken before this could be.\n"
        "Stopped: step 1 was not sent. 0 of 1 steps were sent; 0 were not tried."
        f"\n{NOTE}\nChoose again from these pictures."
    )
    assert out.images


async def test_a_yes_is_not_for_what_a_later_look_found_at_the_point():
    it = await shown(on_page("영구 삭제하기", 700, 470))
    call = at(720, 480)
    assert "Ask the owner" in (await it.tool.run(call)).content
    looked(it, on_page("모두 영구 삭제하기", 700, 470))()
    it.tool.new_request()
    out = await it.tool.run(confirmed(call))
    assert it.driver.acts() == [] and "newer pictures of the screens" in out.content


async def test_what_a_click_is_on_is_judged_once_more_as_it_is_sent():
    it = await shown(on_page("삭제하기", 700, 470))
    step = Step("click", "none", x=476, y=489)
    report = await it.runner.run([step], should_stop=lambda: False)
    assert it.driver.acts() == [] and report.stopped == "picture_changed"
    assert "'삭제하기'" in report.text() and "has not been asked" in report.text()
    await it.runner.run([step], should_stop=lambda: False, asked=True)
    assert len(it.driver.acts()) == 1


# --- C. a point on a picture that has changed ------------------------------


async def painted(*controls: Control) -> Rig:
    it = rig(driver=Painted())
    it.driver.found = list(controls)
    it.tool.look_given(await it.tool.look_for_speech())
    return it


def requests() -> list[Control]:
    """Two alike in a list, each a card with a button, on a page that lists only the cards."""
    return [on_page(f"요청 {i}", 500, 200 + i * 200, w=500, h=120) for i in range(2)]


CHANGED = "is not what the pictures showed any more"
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
        f"Not sent: the screen at (496, 438) {CHANGED}: '요청 1' (button) was there, and "
        "nothing is now.\n"
        "Stopped: step 1 was not sent. 0 of 1 steps were sent; 0 were not tried."
        f"{CHOOSE}"
    )
    assert it.looker.looks == [True] and len(out.images) == 2 and out.images_in_result
    assert it.looker.settled[-1] == (1, 1.2)
    # On those pictures it goes where the model says.
    assert "Sent: clicked" in (await it.tool.run(at(750, 230))).content
    assert len(it.driver.clicks) == 2


@pytest.mark.parametrize("given", [False, True])
async def test_a_point_is_compared_with_the_pictures_the_model_was_given(given):
    """A voice session may hold a look back, and drop it: the model knows only the one before."""
    it = await painted(*requests())
    removed(it)()
    look = await it.tool.look_for_speech()
    if given:
        it.tool.look_given(look)
    out = await it.tool.run(at(750, 430))
    assert (CHANGED in out.content) is not given
    assert len(it.driver.clicks) == given


async def test_the_owner_is_asked_once_and_on_pictures_the_model_was_given():
    """It was asked about first, and refused for its pictures after the yes."""
    it = await painted(on_page("삭제", 700, 300), on_page("삭제", 700, 430))
    it.driver.found = [on_page("삭제", 700, 300)]
    await it.tool.look_for_speech()
    call = at(720, 320)
    out = await it.tool.run(call)
    assert not it.tool.confirmation_pending() and "Ask the owner" not in out.content
    assert out.content == (
        "Not sent: newer pictures of the screens were taken before this could be."
        f"\n{NOTE}\nChoose again from these pictures."
    )
    assert out.images and out.images_in_result and it.driver.acts() == []
    assert "Ask the owner" in (await it.tool.run(call)).content
    it.tool.new_request()
    await it.tool.run(confirmed(call))
    assert len(it.driver.acts()) == 1


async def test_nor_is_the_owner_asked_when_a_look_lands_while_the_front_is_read():
    it = rig(driver=Painted())
    it.driver.found = [on_page("삭제", 700, 470)]
    await it.tool.look_for_speech()  # and none was ever given
    it.driver.on["front"] = looked(it, on_page("모두 삭제", 700, 470))
    out = await it.tool.run(at(720, 480))
    assert not it.tool.confirmation_pending() and "newer pictures" in out.content


async def test_the_pictures_in_a_result_are_given_and_a_new_session_was_given_none():
    it = await painted(*requests())
    it.driver.on["chord"] = removed(it)
    await it.tool.run(keys("pagedown"))
    assert "Sent: clicked" in (await it.tool.run(at(750, 430))).content
    it.driver.found = requests()
    it.tool.new_session()
    assert "no picture of the screens yet" in (await it.tool.run(at(750, 430))).content
    assert "Sent: clicked" in (await it.tool.run(at(750, 430))).content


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
    it.tool.look_given(await it.tool.look_for_speech())
    it.driver.ink[(1512 + 480, 380, 40, 40)] = (255, 0, 0)
    there = {"action": "click", "effect": "none", "x": 500, "y": 500}
    out = await it.tool.run({"steps": [{**there, "display": 2}]})
    assert it.driver.clicks == [] and "(500, 500) on display 2 is not what" in out.content
    assert it.looker.settled == [(2, 1.2)]


async def test_an_area_that_never_stops_is_clicked_the_third_time():
    it = await painted(*requests())
    turn = iter(range(100))

    def flicker() -> None:
        it.driver.ink[(1100, 700, 100, 60)] = (next(turn) * 40 % 256, 200, 0)

    # Where no control is listed: on one, the control is the proof and the click goes at once.
    it.driver.on["capture"] = flicker
    for _ in range(2):
        assert CHANGED in (await it.tool.run(at(1150, 730))).content
    out = await it.tool.run(at(1150, 730))
    assert len(it.driver.clicks) == 1
    assert out.content.startswith(
        "Sent: clicked at (761, 743) (that part of the screen keeps changing)"
    )
    assert CHANGED in (await it.tool.run(at(1150, 740))).content, "in a row"
    it.tool.new_request()
    for _ in range(2):
        assert CHANGED in (await it.tool.run(at(1150, 730))).content


async def test_steps_before_the_point_are_reported_and_those_after_it_wait():
    it = await painted(*requests())
    it.driver.on["scroll"] = removed(it)
    move = {"action": "move", "effect": "none", "x": 1, "y": 1}
    it.driver.on["move"] = removed(it)
    out = await it.tool.run({"steps": [move, *at(750, 430)["steps"], *at(750, 230)["steps"]]})
    assert it.driver.clicks == [] and "Sent: moved the pointer" in out.content
    assert "Stopped: step 2 was not sent. 1 of 3 steps were sent; 1 was not tried." in out.content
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
    assert difference(before, after, display, patch((110, 105))) > PATCH_SHARE
    assert difference(before, after, display, patch((400, 105))) == 0
    assert difference(before, after, display, patch((0, 0))) == 0
    assert 0 < difference(before, after) < 0.001


# --- D. what a click did ----------------------------------------------------------


NOTHING = "no visible change on that display — do not assume it worked"
NOT_NEAR = "the screen changed, though not right around the click"
REPEATED = "Not sent: this click was just sent and changed nothing. Choose something else from the "
NOW = "These are the owner's screens now. "
OR_CHOOSE = (
    "These are the owner's screens now. If they show that what the owner asked for is done, say "
    "what happened and do nothing more; if not, choose again from them."
)


def changes(it: Rig, method: str, frame: tuple[int, int, int, int]) -> None:
    """From now on that input shows, there and more each time."""
    turn = iter(range(1, 100))
    it.driver.on[method] = lambda: it.driver.ink.update({frame: (next(turn) * 20, 200, 0)})


async def test_a_click_that_changed_nothing_says_so_and_is_not_repeated():
    it = await painted(*requests())
    out = await it.tool.run(at(750, 230))
    line, note, ending = out.content.split("\n")
    assert line.startswith("Sent: ") and line.endswith(f": {NOTHING}.")
    # Nothing anywhere: the screens are as the model has them, so no pictures come either.
    assert (note, ending) == (NOTHING_NEW, OR_CHOOSE.removeprefix(NOW)) and out.images_in_result
    assert out.images == ()
    # The same place: the same point of the 1000 across, or the one beside it.
    x, y = 750, 230
    sent = len(it.driver.acts())
    refused = await it.tool.run(at(x + 2, y - 1))
    assert refused.content.startswith(f"{REPEATED}pictures.\nStopped: step 1 was not sent.")
    assert len(it.driver.acts()) == sent and not refused.images
    assert "Sent: " in (await it.tool.run(at(x + 2, y - 1))).content, "refused once"


@pytest.mark.parametrize("off", [(6, 0), (0, -4), (-5, 4)])
async def test_a_corrected_point_beside_a_click_that_changed_nothing_is_a_new_click(off):
    """Run 12: after a click 4 points too high the model sent a point 2 to 4 of the 1000 away,
    was told to choose something else, and gave up (DP-2, DL-14)."""
    it = await painted(*requests())
    assert NOTHING in (await it.tool.run(at(750, 230))).content
    out = await it.tool.run(at(750 + off[0], 230 + off[1]))
    assert "Sent: clicked" in out.content and len(it.driver.clicks) == 2
    # And the one that did nothing is still not sent again as it was.
    assert REPEATED in (await it.tool.run(at(750, 230))).content


async def test_a_click_that_shows_says_nothing_of_it_and_may_be_repeated():
    it = await painted(*requests())
    changes(it, "click", (740, 240, 30, 10))
    for y in (230, 231):
        out = await it.tool.run(at(750, y))
        assert "no visible change" not in out.content
        assert out.content.endswith("say what happened and do nothing more.")
    assert len(it.driver.clicks) == 2


@pytest.mark.parametrize("size", [(100, 100), (5, 9)], ids=["a card", "a digit"])
async def test_a_change_far_from_the_click_is_not_one_near_it(size):
    it = await painted(*requests())
    changes(it, "click", (1300, 800, *size))
    for y in (230, 231):  # it may well be what the click did, so another is no repeat
        out = await it.tool.run(at(750, y))
        assert NOT_NEAR in out.content and "do not repeat" not in out.content
        # It worked, for all the daemon can tell: the ending is that of any batch.
        assert out.content.endswith("say what happened and do nothing more.")
        assert "send the next step from these pictures" in out.content
    assert len(it.driver.clicks) == 2


async def test_the_next_of_a_list_that_moved_up_is_no_repeat():
    """Three rows that look the same: the first goes, and where it was there is another."""
    it = await painted(*[on_page("닫기", 900, 200 + i * 100) for i in range(3)])
    it.driver.on["click"] = lambda: it.driver.found.pop()
    for left in (2, 1):
        assert "Sent: clicked at (628, 224) on '닫기'" in (await it.tool.run(at(950, 220))).content
        assert len(it.driver.found) == left


async def test_two_like_rows_of_which_the_second_comes_to_where_the_first_was():
    """As in run 7 (DL): the titles differ, and are too far from the buttons to be near them."""
    rows = [
        (on_page(f"글 {i}", 100, 300 + i * 110, role="text"),
         on_page("건너뛰기", 660, 300 + i * 110, w=170, h=50))
        for i in range(3)
    ]
    it = await painted(*(each for row in rows for each in row))

    def skip() -> None:
        titles = [each for each in it.driver.found if each.role == "text"][1:]
        buttons = [each for each in it.driver.found if each.role != "text"][:-1]
        it.driver.found[:] = [
            *(replace(each, y=300 + i * 110) for i, each in enumerate(titles)), *buttons
        ]

    it.driver.on["click"] = skip
    for left in (2, 1):  # the very same call: another row is there by now
        out = await it.tool.run(at(745, 325))
        assert out.content.startswith(
            f"Sent: clicked at (493, 331) on '건너뛰기' (button): {NOT_NEAR}.\n"
        )
        assert "no visible change" not in out.content
        assert len(it.driver.found) == left * 2


async def test_a_click_is_no_repeat_once_the_display_has_changed_anywhere():
    it = await painted(*requests())
    assert NOTHING in (await it.tool.run(at(750, 230))).content
    changes(it, "chord", (1300, 800, 5, 9))
    await it.tool.run(keys("pagedown"))
    assert "Sent: " in (await it.tool.run(at(750, 230))).content


async def test_a_miss_that_changed_nothing_is_said_in_one_go():
    it = await painted(*requests())
    out = await it.tool.run(at(200, 800))
    assert out.content.startswith(
        f"Sent: clicked at (132, 815): no control there on the pictures, and {NOTHING}.\n"
    )


async def test_another_place_another_kind_of_click_or_another_request_is_no_repeat():
    it = await painted(*requests())
    await it.tool.run(at(750, 230))
    for other in (at(750, 245), at(750, 230, action="double_click")):
        assert "Sent: " in (await it.tool.run(other)).content
    it.tool.new_request()
    assert "Sent: " in (await it.tool.run(at(750, 230))).content


@pytest.mark.parametrize("scrolled", [True, False])
async def test_the_same_place_is_another_thing_once_it_looks_different(scrolled):
    """The next of two alike comes to where the first was, and is not the one just clicked."""
    it = await painted(*requests())
    await it.tool.run(at(750, 230))
    if scrolled:
        it.driver.on["chord"] = removed(it)
    await it.tool.run(keys("pagedown"))
    assert ("Sent: " in (await it.tool.run(at(750, 230))).content) is scrolled


async def test_a_request_that_begins_while_a_click_is_judged_leaves_nothing_behind():
    it = await painted(*requests())
    compare = it.runner._is_as_before

    async def meanwhile(*args: Any) -> str:
        it.runner._is_as_before = compare
        same = await compare(*args)
        it.tool.new_request()
        return same

    it.runner._is_as_before = meanwhile
    for _ in range(2):
        assert "Sent: " in (await it.tool.run(at(750, 230))).content


async def test_the_very_same_batch_is_refused_once_and_not_twice():
    it = await painted(*requests())
    await it.tool.run(at(750, 230))
    assert "this is the batch that was just sent" in (await it.tool.run(at(750, 230))).content
    assert "Sent: " in (await it.tool.run(at(750, 230))).content


@pytest.mark.parametrize("late", [False, True], ids=["by the look", "after the look"])
async def test_the_very_same_batch_is_sent_when_the_display_has_changed_since(late):
    it = await painted(on_page("더하기", 700, 470))
    digit = {(1300, 800, 5, 9): (9, 9, 9)}
    if not late:
        it.driver.on["click"] = lambda: it.driver.ink.update(digit)
    call = at(750, 490)
    await it.tool.run(call)
    it.driver.ink.update(digit)
    assert "Sent: " in (await it.tool.run(call)).content
    assert it.driver.landed == ["더하기"] * 2


@pytest.mark.parametrize(
    ("step", "again"),
    [
        ({"action": "wait"}, True),
        ({"action": "type", "text": "회의록"}, False),
        ({"action": "press", "text": "enter"}, False),
        ({"action": "scroll", "dy": 300}, False),
        ({"action": "open", "text": "Safari"}, False),
        ({"action": "move", "x": 5, "y": 5}, False),
    ],
)
async def test_only_clicks_are_sent_again_because_the_display_has_changed(step, again):
    """A text that was typed has changed it as well, and is not to be typed twice."""
    it = await painted(on_page("더하기", 700, 470))
    changes(it, "click", (1300, 800, 100, 100))
    call = {"steps": [*at(750, 490)["steps"], {"effect": "none", **step}]}
    await it.tool.run(call)
    acts = len(it.driver.acts())
    out = await it.tool.run(call)
    assert ("Sent: " in out.content) is again
    assert again or ("that was just sent" in out.content and len(it.driver.acts()) == acts)
    if not again:
        assert "Sent: " in (await it.tool.run(call)).content, "refused once"


async def test_a_change_on_another_display_does_not_let_the_same_batch_through():
    it = rig(driver=Painted())
    it.driver.screens.append((1512, 0, 1000, 800))
    it.driver.found = [on_page("더하기", 700, 470)]
    it.tool.look_given(await it.tool.look_for_speech())
    await it.tool.run(at(750, 490))
    it.driver.ink[(1600, 100, 200, 200)] = (9, 9, 9)
    assert "that was just sent" in (await it.tool.run(at(750, 490))).content
    assert it.driver.landed == ["더하기"]


async def test_a_screen_that_cannot_be_compared_does_not_let_the_same_batch_through():
    it = await painted(on_page("더하기", 700, 470))
    await it.tool.run(at(750, 490))
    it.driver.capture = None
    assert "that was just sent" in (await it.tool.run(at(750, 490))).content


async def test_a_batch_that_waits_after_a_click_that_did_nothing_has_one_ending():
    """Live, "1 more step waits ... decide again" beside "if it is done ... do nothing more" was
    followed by the second press 5 times in 20, "is not finished ... send it now" 16 in 19."""
    it = await painted(*requests())
    steps = [*at(750, 230)["steps"], *at(750, 430)["steps"]]
    out = await it.tool.run({"steps": steps})
    assert len(it.driver.clicks) == 1 and NOTHING in out.content
    assert out.content.endswith(
        "\nThe owner's request is not finished: 1 more step waited for this look. The last "
        "click shows no change: if the last pictures show that it worked, send it now; if not, "
        "choose again from them."
    )
    assert "do nothing more" not in out.content and "fresh look" not in out.content


async def test_the_steps_that_waited_are_counted_with_those_that_were_not_tried():
    """It said "1 of 2 steps were sent; 1 was not tried", and then "2 more steps waited"."""
    it = await painted(on_page("저장", 700, 470), on_page("취소", 900, 470))
    it.driver.on["click"] = it.tool.owner_spoke
    steps = [at(750, 490), keys("tab"), at(950, 490), keys("tab")]
    out = await it.tool.run({"steps": [step for each in steps for step in each["steps"]]})
    assert it.driver.landed == ["저장"]
    assert "Stopped: the owner spoke. 1 of 4 steps were sent; 3 were not tried." in out.content
    assert "more step" not in out.content


async def test_a_click_that_showed_only_elsewhere_worked_and_what_waits_goes_too():
    """A count far from its button: the second click is on what the model saw there."""
    it = await painted(on_page("더하기", 700, 470), on_page("빼기", 700, 670))
    changes(it, "click", (1300, 100, 5, 9))
    out = await it.tool.run({"steps": [*at(750, 490)["steps"], *at(750, 690)["steps"]]})
    assert it.driver.landed == ["더하기", "빼기"] and out.content.count(NOT_NEAR) == 2
    assert out.content.endswith("say what happened and do nothing more.")


async def test_a_list_that_moved_under_the_next_point_is_left_to_the_model():
    """Two rows to dismiss, and the list moves up at once: where the second was is the third."""
    rows = [on_page(f"건너뛰기 {i}", 860, 200 + i * 110, w=170, h=50) for i in range(3)]
    it = await painted(*rows)

    def moves_up() -> None:
        it.driver.found[:] = [replace(row, y=row.y - 110) for row in it.driver.found[1:]]

    it.driver.on["click"] = moves_up
    out = await it.tool.run({"steps": [*at(900, 220)["steps"], *at(900, 330)["steps"]]})
    assert it.driver.landed == ["건너뛰기 0"]
    assert out.content.endswith(
        "\nThe owner's request is not finished: 1 more step waited for these pictures, so send "
        "it now, with what the pictures show."
    )
    assert "do nothing more" not in out.content and "fresh look" not in out.content


async def test_without_a_look_nothing_is_said_of_what_a_click_did():
    it = await painted(*requests())
    it.looker.answers = False
    assert "no visible change" not in (await it.tool.run(at(750, 230))).content


async def test_an_owner_who_spoke_is_answered_first():
    it = await painted(*requests())
    it.driver.on["click"] = it.tool.owner_spoke
    out = await it.tool.run(at(750, 230))
    assert NOTHING in out.content and "choose again" not in out.content
    assert out.content.endswith("do nothing more unless the owner asked for more.")

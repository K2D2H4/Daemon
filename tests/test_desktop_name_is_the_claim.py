"""The name is what a click claims to press; the point picks among controls of that name; a
number counts only when its label is the name. The driver and the looker are fakes; the runner
and the tool are real."""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any

import pytest

from daemon.desktop.driver import Front
from tests.test_desktop_checked_clicks import (
    Painted,
    at,
    numbered,
    on_page,
    on_the_second_display,
    shown,
)
from tests.test_desktop_tool import click, confirmed, rig

SEND_THE_NAME = "If you mean another, send its name with x and y, and no number."


# --- the number, the name and the point ---------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        numbered(1, name="저장"),
        numbered(1, name=" 저장 "),
        numbered(1, 720, 480, name="저장"),
        numbered(1, 720, 900, name="저장"),  # far off, and on nothing of that name
        numbered(1, 920, 480, name="저장"),  # on 취소
        numbered(1, 720, 480, name="저장", display=5),
        numbered(1, name="저장", x=5000, y="?"),  # no point at all
    ],
)
async def test_a_number_whose_label_is_the_name_is_pressed(call):
    it = await shown(on_page("저장", 700, 470), on_page("취소", 900, 470))
    assert "Sent: pressed '저장'" in (await it.tool.run(call)).content


@pytest.mark.parametrize(
    ("y", "pressed"),
    [(480, 470), (500, 470), (529, 470), (545, 470), (561, 580), (590, 580)],
)
async def test_a_point_on_or_twice_as_near_to_another_of_that_name_means_that_one(y, pressed):
    it = await shown(on_page("건너뛰기", 700, 470), on_page("건너뛰기", 700, 580))
    await it.tool.run(numbered(1, 750, y, name="건너뛰기"))
    assert [args[0].y for name, args in it.driver.calls if name == "press"] == [pressed]


@pytest.mark.parametrize(
    ("label", "name", "same"),
    [
        ("Skip  This\nStep", "skip this step", True),
        ("새로 고침", "새로고침", True),
        ("저장…", "저장...", True),
        ("Wi‑Fi", "wifi", True),
        ("저장", "저장하기", False),
        ("저장 안 함", "저장", False),
        ("김철수의 초대 건너뛰기", "건너뛰기", False),
        ("닫기", "×", False),
        ("+", "-", False),
        ("Skip invitation", "초대 건너뛰기", False),
    ],
)
async def test_the_label_is_the_name_whatever_the_case_the_spaces_and_the_signs(label, name, same):
    """What is not the label is the name of the other control that has it."""
    it = await shown(on_page(label, 700, 470), *([] if same else [on_page(name, 900, 470)]))
    await it.tool.run(numbered(1, name=name))
    assert it.driver.pressed == [label if same else name]


@pytest.mark.parametrize(
    ("label", "name"),
    [("A+", "A-"), ("1", "-1"), ("1.5", "15"), ("저장…", "저장")],
)
async def test_a_label_that_differs_by_a_sign_is_not_the_name_when_another_has_that_name(
    label, name
):
    """Sign-less the two are one, and the number of the one pressed the other."""
    one, other = on_page(label, 700, 470), on_page(name, 900, 470)
    it = await shown(one, other)
    await it.tool.run(numbered(1, name=name))  # the one other that has the name
    assert it.driver.pressed == [name]
    it = await shown(one, other)
    await it.tool.run(numbered(1, 920, 480, name=name))  # by the name and the point
    await it.tool.run(numbered(1, 720, 480, name=name))  # the point on the number's: neither
    assert it.driver.pressed == [name]
    # By its own label it is pressed, and alone on the screen the name is its label, as before.
    for found, called in (((one, other), label), ((one,), name)):
        again = await shown(*found)
        await again.tool.run(numbered(1, name=called))
        assert again.driver.pressed == [label]


async def test_a_number_with_another_name_is_forgotten_for_the_name_and_the_point():
    """#1 "저장 안 함" sent as "저장", with a 저장 beside it: never 저장 안 함."""
    for point, pressed in (((860, 480), ["저장"]), ((820, 480), ["저장"]), ((720, 480), [])):
        it = await shown(on_page("저장 안 함", 700, 470), on_page("저장", 830, 470))
        await it.tool.run(numbered(1, *point, name="저장"))
        assert it.driver.pressed == pressed and it.driver.clicks == []
    it = await shown(on_page("저장 안 함", 700, 470), on_page("저장", 830, 470))
    out = await it.tool.run(numbered(1, name="저장"))  # and without a point, the one 저장
    assert it.driver.pressed == ["저장"] and out.content.startswith("Sent: pressed '저장'.")


async def test_a_number_that_was_never_given_out_is_forgotten_too():
    """Live (run 9, DN-8): four such calls, each with the right name and point, pressed nothing."""
    it = await shown(on_page("저장", 700, 470))
    out = await it.tool.run(numbered(300, 720, 480, name="저장"))
    assert it.driver.pressed == ["저장"] and out.content.startswith("Sent: pressed '저장'.")
    # Without the point there is nothing to go by.
    assert "older picture" in (await it.tool.run(numbered(301, name="저장"))).content


async def test_an_old_number_is_an_old_number_whatever_came_with_it():
    it = await shown(on_page("저장", 700, 470))
    await it.tool.look_for_speech()
    out = await it.tool.run(numbered(1, 720, 480, name="저장"))
    assert "older picture" in out.content and it.driver.acts() == []


@pytest.mark.parametrize("point", [(), (720, 480), (920, 480)])
async def test_a_number_without_a_name_is_not_pressed_with_a_point_either(point):
    it = await shown(on_page("저장", 700, 470), on_page("삭제", 900, 470))
    out = await it.tool.run(numbered(1, *point))
    assert out.content.startswith("Not sent: say what number 1 is") and it.driver.acts() == []
    assert not it.tool.confirmation_pending()


async def test_the_question_is_never_about_the_number_when_the_name_is_another():
    """Live (run 9, DP-2): 98 was "운동", sent as "운동 계획"; the owner was asked about 운동."""
    row = on_page("운동 계획", 300, 400, role="row", w=500, h=50)
    found = (on_page("운동", 200, 100), row, on_page("삭제", 860, 400))
    it = await shown(*found)
    call = {"steps": [{"action": "click", "effect": "delete", "mark": 1, "name": "운동 계획"}]}
    out = await it.tool.run(call)
    assert 'This would click #2 "운동 계획" [delete]' in out.content and it.driver.acts() == []
    # With the point of the row it is the row that is asked about, too.
    it = await shown(*found)
    call["steps"][0] |= at(400, 420)["steps"][0] | {"effect": "delete"}
    out = await it.tool.run(call)
    assert 'This would click "운동 계획" at (' in out.content and it.driver.acts() == []


@pytest.mark.parametrize("role", ["link", "button"])
async def test_a_card_is_not_pressed_for_a_button_in_it_when_a_control_has_the_name(role):
    """Without its number, or with the name listed somewhere, the point on a card is refused."""
    card = on_page("김철수 요청", 500, 200, role=role, w=500, h=120)
    it = await shown(card, on_page("수락", 100, 800))
    for call in (numbered(1, 960, 280, name="수락"), at(960, 280, "수락")):
        out = await it.tool.run(call)
        assert out.content.startswith(
            f"Not sent: at (635, 285) the pictures show '김철수 요청' ({role}), not '수락'."
        )
        assert it.driver.acts() == [] and not it.tool.confirmation_pending()


@pytest.mark.parametrize(
    ("inner", "sent"),
    [("건너뛰기", "press"), ("초대 건너뛰기", "click"), ("Skip", "click")],
)
async def test_what_is_listed_inside_the_numbered_card_is_settled_as_without_the_number(
    inner, sent
):
    card = on_page("김철수", 500, 200, role="link", w=500, h=120)
    it = await shown(card, on_page(inner, 900, 260, w=80))
    out = await it.tool.run(numbered(1, 920, 280, name="건너뛰기"))
    assert it.driver.acts() == [sent] and "김철수" not in it.driver.pressed
    # No control has the name: the point in the card of that number is clicked, and is on Skip.
    assert inner != "Skip" or out.content.startswith("Sent: clicked at (")


@pytest.mark.parametrize("role", ["row", "cell", "text", "image", "link", "button"])
async def test_in_what_only_holds_others_the_point_is_where_the_model_put_it(role):
    """The button of that name in it may not be listed: the row itself is never pressed."""
    it = await shown(on_page("김철수 요청", 500, 200, role=role, w=500, h=120))
    await it.tool.run(numbered(1, 960, 280, name="수락"))
    assert it.driver.acts() == ["click"] and it.driver.clicks == [(960, 280, 1, "left")]
    it = await shown(on_page("김철수 요청", 500, 200, role=role, w=500, h=120))
    out = await it.tool.run(numbered(1, 960, 280, name="삭제"))
    assert it.driver.acts() == [] and 'This would click "삭제" at (635, 285)' in out.content


async def test_a_label_in_another_language_is_clicked_at_the_point_and_told():
    """No listed control has the name: the point is clicked, with or without the number."""
    it = await shown(on_page("Rotate", 700, 470))
    out = await it.tool.run(at(720, 480, "회전"))
    assert it.driver.acts() == ["click"]
    assert out.content.startswith("Sent: clicked at (476, 489) on 'Rotate'")
    it = await shown(on_page("Rotate", 700, 470))
    await it.tool.run(numbered(1, 720, 480, name="Rotate"))
    assert it.driver.pressed == ["Rotate"]


async def test_an_old_number_brings_the_pictures_at_once_when_the_model_has_not_the_newest():
    """It was told to find it in the newest pictures it has, and those were the old ones."""
    it = await shown(on_page("저장", 700, 470))
    await it.looker.look(force=True)  # as the owner spoke; the model never got it
    out = await it.tool.run(numbered(1, 720, 480, name="저장"))
    assert it.driver.acts() == [] and out.images
    assert out.content.startswith(
        "Not sent: that number is from an older picture. These are the screens now."
    )
    # With the newest in hand it is told to look there first, as before.
    it = await shown(on_page("저장", 700, 470))
    it.tool.look_given(await it.looker.look(force=True))
    out = await it.tool.run(numbered(1, 720, 480, name="저장"))
    assert out.images == () and "Find it in the newest pictures you have" in out.content


# --- the yes --------------------------------------------------------------------


@pytest.mark.parametrize("said", [{}, {"name": "삭제"}, {"name": " 삭제 "}])
async def test_a_yes_to_a_number_is_a_yes_with_its_name_or_without(said):
    it = await shown(on_page("삭제", 700, 470))
    await it.tool.run(numbered(1, name="삭제"))
    it.tool.new_request()
    await it.tool.run(confirmed(numbered(1, **said)))
    assert it.driver.pressed == ["삭제"]


@pytest.mark.parametrize("name", ["삭제 취소", "취소", "삭제 버튼"])
async def test_a_yes_that_calls_the_number_something_else_does_not_run_what_was_held(name):
    it = await shown(on_page("삭제", 700, 300), on_page("삭제 취소", 700, 430))
    await it.tool.run(numbered(1, name="삭제"))
    it.tool.new_request()
    out = await it.tool.run(confirmed(numbered(1, name=name)))
    assert out.content.startswith(f"Not sent: number 1 is '삭제' (button), not '{name}'.")
    assert it.driver.acts() == [] and not it.tool.confirmation_pending()
    # The yes is used up: the owner is asked again.
    out = await it.tool.run(confirmed(numbered(1, name="삭제")))
    assert out.content.startswith("Not sent. This would") and it.driver.acts() == []


@pytest.mark.parametrize("found", [("삭제",), ("삭제", "취소")])
async def test_a_yes_is_never_matched_to_its_hold_by_a_name_that_no_control_has(found):
    """A name of nothing listed lets an ordinary call go by its number; a yes it does not."""
    it = await shown(*(on_page(label, 700, 300 + 130 * i) for i, label in enumerate(found)))
    await it.tool.run(numbered(1, name="삭제"))
    it.tool.new_request()
    out = await it.tool.run(confirmed(numbered(1, name="취소")))
    assert out.content.startswith("Not sent: number 1 is '삭제' (button), not '취소'.")
    assert it.driver.acts() == [] and not it.tool.confirmation_pending()


async def test_a_yes_with_the_point_of_another_control_is_another_request():
    it = await shown(
        on_page("삭제", 700, 300), on_page("삭제", 700, 430), on_page("취소", 900, 430)
    )
    await it.tool.run(numbered(1, name="삭제"))
    it.tool.new_request()
    out = await it.tool.run(confirmed(numbered(1, 720, 450, name="삭제")))
    assert it.driver.acts() == [] and 'This would click "삭제" at (476, 458)' in out.content
    # And one that names what does not ask is that press, never the one that was held.
    it.tool.new_request()
    await it.tool.run(confirmed(numbered(1, 920, 450, name="취소")))
    assert it.driver.pressed == ["취소"]


@pytest.mark.parametrize("role", ["image", "text"])
@pytest.mark.parametrize("by_number", [False, True])
async def test_a_picture_inside_a_button_that_asks_is_held_and_told_as_that_button(role, by_number):
    """The pointer goes to the middle of 'xmark', and what it presses there is 삭제."""
    icon = on_page("xmark", 900, 215, role=role, w=30, h=30, pressable=False)
    it = await shown(on_page("삭제", 880, 210, w=80), icon)
    call = numbered(2, name="xmark") if by_number else at(910, 225, "xmark")
    out = await it.tool.run(call)
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert '"삭제"' in out.content.split(". ")[1]
    it.tool.new_request()
    out = await it.tool.run(confirmed(call))
    assert it.driver.acts() == ["click_control"]
    assert out.content.startswith("Sent: clicked '삭제'")


async def test_a_bare_name_of_a_picture_inside_a_button_that_asks_is_held_as_that_button():
    icon = on_page("xmark", 900, 215, role="image", w=30, h=30, pressable=False)
    it = await shown(on_page("삭제", 880, 210, w=80), icon)
    out = await it.tool.run(click("xmark"))
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert '"삭제"' in out.content
    it.tool.new_request()
    out = await it.tool.run(confirmed(click("xmark")))
    assert out.content.startswith("Sent: clicked '삭제'")


LONG = "분기별 실적 보고서와 첨부 자료를 모두 내려받을 수 있는 공유 폴더 링크 " * 3  # 120 long


async def test_the_label_as_the_refusal_showed_it_is_the_name_of_a_long_one():
    """A result quotes 80 characters of it, and the model can send no more than it was told."""
    it = await shown(on_page(LONG, 700, 470, role="link"))
    told = " ".join(LONG.split())[:80]
    await it.tool.run(numbered(1, name=told))
    assert it.driver.pressed == [LONG]


async def test_a_long_label_that_asks_only_after_the_cut_is_still_held_and_named():
    label = LONG + "영구 삭제"
    it = await shown(on_page(label, 700, 470, role="link"))
    out = await it.tool.run(numbered(1, name=" ".join(label.split())[:80]))
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert 'This would click #1 "분기별 실적 보고서와' in out.content  # by its label, cut


async def test_a_picture_inside_a_button_that_does_not_ask_is_clicked_as_itself():
    icon = on_page("xmark", 900, 215, role="image", w=30, h=30, pressable=False)
    it = await shown(on_page("닫기", 880, 210, w=80), icon)
    out = await it.tool.run(at(910, 225, "xmark"))
    assert out.content.startswith("Sent: clicked 'xmark'")


# --- the display of a named point --------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "pressed"),
    [
        ({"x": 750, "y": 775}, ["저장"]),  # only the second display has a 저장 near there
        ({"x": 750, "y": 775, "display": 2}, ["저장"]),
        ({"x": 750, "y": 775, "display": 1}, []),
        ({"x": 750, "y": 775, "mark": 900}, ["저장"]),
    ],
)
async def test_a_named_point_without_a_display_is_on_the_one_where_that_name_is(fields, pressed):
    """Live (run 9, DL-3): the display was left out, and on the first nothing is there."""
    it = await on_the_second_display()
    await it.tool.run({"steps": [{"action": "click", "effect": "none", "name": "저장", **fields}]})
    assert it.driver.pressed == pressed


async def test_a_name_that_is_near_the_point_on_two_displays_is_on_the_first_as_before():
    it = await on_the_second_display()
    first = on_page("저장", 1100, 760)
    it.driver.found.append(first)
    it.tool.look_given(await it.tool.look_for_speech())
    await it.tool.run({"steps": [{"action": "click", "effect": "none", "name": "저장",
                                  "x": 750, "y": 775}]})
    assert [args[0] for name, args in it.driver.calls if name == "press"] == [first]


SECOND, THIRD = (1512, 0, 1000, 800), (-1000, 0, 1000, 800)  # the third is left of the main
CLOSE = {  # a 닫기 on each display, where 750, 775 of that display is
    1: on_page("닫기", 1100, 745),
    2: on_page("닫기", 1512 + 720, 600, shown=(SECOND,)),
    3: on_page("닫기", -280, 600, shown=(THIRD,)),
}


@pytest.mark.parametrize(
    ("where", "display", "pressed"),
    [
        ((1,), None, 1),  # the number is of 저장 on the second: it does not lend its display
        ((3,), None, 3),
        ((2,), None, 2),
        ((), None, None),
        ((1, 2), None, 2),  # near on two: the one with the number
        ((1, 3), None, 1),  # near on two without the number: the first, as before
        ((1, 3), 3, 3),
        ((1,), 2, None),
    ],
)
async def test_a_number_of_another_name_does_not_lend_its_display(where, display, pressed):
    it = rig(driver=Painted())
    it.driver.screens += [SECOND, THIRD]
    save = on_page("저장", 1512 + 100, 100, shown=(SECOND,))
    it.driver.found = [save, *(CLOSE[each] for each in where)]
    it.tool.look_given(await it.tool.look_for_speech())
    number = next(mark.number for mark in it.runner.seen().numbered if mark.control == save)
    call = {"action": "click", "effect": "none", "mark": number, "name": "닫기", "x": 750, "y": 775}
    await it.tool.run({"steps": [call | ({"display": display} if display else {})]})
    assert [args[0] for name, args in it.driver.calls if name == "press"] == (
        [CLOSE[pressed]] if pressed else []
    )


# --- a name that nothing listed has: the number and the point are the evidence ----------


def presses(it: Any, *points: tuple[int, int]) -> list[Any]:
    """What went out, a click by that one of `points` it is on: the model's grid is coarser."""
    clicks = [
        next((each for each in points if abs(each[0] - x) < 2 and abs(each[1] - y) < 2), (x, y))
        for x, y, *_ in it.driver.clicks
    ]
    return [*it.driver.pressed, *clicks, *it.driver.clicked]


@pytest.mark.parametrize(
    ("x", "y", "sent"),
    [
        (699, 480, ["Directions"]),  # live, run 10: 1, 8, 11 and 13 points beside the button
        (687, 480, ["Directions"]),
        (750, 524, ["Directions"]),
        (683, 480, [(683, 480)]),  # further off: the point, as before
        (750, 550, [(750, 550)]),
        (720, 480, [(720, 480)]),  # on it: the point, for what is listed may hold what is not
    ],
)
async def test_a_number_with_a_name_in_another_language_and_a_point_beside_it(x, y, sent):
    it = await shown(on_page("Directions", 700, 470), on_page("Cancel", 900, 470))
    await it.tool.run(numbered(1, x, y, name="길 찾기"))
    assert presses(it, (x, y)) == sent


async def test_a_name_that_asks_first_is_still_asked_about_beside_a_label_that_does_not():
    it = await shown(on_page("Directions", 700, 470))
    out = await it.tool.run(numbered(1, 690, 480, name="삭제"))
    assert presses(it) == [] and 'This would click "삭제" at (' in out.content
    # And a label that asks is asked about by that label.
    it = await shown(on_page("영구 삭제", 700, 470))
    out = await it.tool.run(numbered(1, 690, 480, name="Remove"))
    assert presses(it) == [] and 'This would click #1 "영구 삭제"' in out.content
    it.tool.new_request()
    await it.tool.run(confirmed(numbered(1, 690, 480, name="Remove")))
    assert presses(it) == ["영구 삭제"]


async def test_not_when_another_control_is_nearer_to_the_point():
    it = await shown(on_page("Directions", 700, 470), on_page("Cancel", 812, 470))
    await it.tool.run(numbered(1, 808, 480, name="길 찾기"))
    assert presses(it, (808, 480)) == [(808, 480)]


@pytest.mark.parametrize("point", [(), (720, 480), (690, 480)])
async def test_not_when_a_listed_control_has_the_name(point):
    """The name picks one, or it is in the label of one: as it was."""
    for label in ("저장", "저장하기"):
        it = await shown(on_page("저장 안 함", 700, 470), on_page(label, 300, 470))
        await it.tool.run(numbered(1, *point, name="저장"))
        if not point:
            # The one that has the name; when none has it, the number says what is meant.
            assert presses(it) == ["저장" if label == "저장" else "저장 안 함"]
            continue
        assert it.driver.pressed == [] and it.driver.clicked == []
        assert presses(it, point) == [point]


@pytest.mark.parametrize("role", ["row", "link", "button"])
async def test_a_card_is_never_pressed_for_what_is_inside_it_and_has_no_number(role):
    card = on_page("김철수 친구 요청", 300, 200, role=role, w=700, h=60)
    it = await shown(card)
    await it.tool.run(numbered(1, 900, 230, name="수락"))
    assert presses(it, (900, 230)) == [(900, 230)]
    # And the owner is asked when the card is one that asks.
    it = await shown(replace(card, name="김철수 친구 삭제"))
    out = await it.tool.run(numbered(1, 900, 230, name="수락"))
    assert presses(it) == [] and it.tool.confirmation_pending()
    assert "김철수 친구 삭제" in out.content
    it.tool.new_request()
    await it.tool.run(confirmed(numbered(1, 900, 230, name="수락")))
    assert presses(it, (900, 230)) == [(900, 230)]


async def test_a_number_with_a_longer_name_and_no_point_is_pressed_and_told_by_its_label():
    it = await shown(on_page("운동", 700, 470))
    out = await it.tool.run(numbered(1, name="운동 계획"))
    assert presses(it) == ["운동"] and out.content.startswith("Sent: pressed '운동'")


# --- a click at the model's own point, and what follows it ---------------------------

ABOVE, BELOW = ((0, 0, 1512, 500),), ((0, 500, 1512, 482),)  # what shows of windows 7 and 8


def a_memo_behind() -> list[Any]:
    return [
        on_page("확인", 700, 100, shown=ABOVE),  # in the window in front
        on_page("제목", 300, 600, role="field", w=400, window=8, shown=BELOW),
        on_page("저장", 700, 700, window=8, shown=BELOW),
    ]


@pytest.mark.parametrize(
    ("first", "on"),
    [
        (at(350, 620, "제목 입력란"), "(231, 631)."),  # live, run 10 (D2-4)
        (numbered(2, 350, 620, name="제목 필드"), "(231, 631)."),  # D2-7
        (at(350, 620), "(231, 631)."),
        (at(1200, 900, "메모"), ": no control there on the pictures"),  # in that window too
    ],
)
async def test_a_text_after_a_click_at_a_point_goes_into_the_window_the_click_was_in(first, on):
    """The click brought the window forward, and the text stopped as "what the steps were aimed
    at changed": the batch was still aimed at the window that had been in front."""
    it = await shown(*a_memo_behind())
    it.driver.on["click"] = lambda: setattr(it.driver, "window", Front(1, "", 8))
    typed = {"action": "type", "effect": "none", "text": "회의록"}
    out = await it.tool.run({"steps": [*first["steps"], typed]})
    assert it.driver.acts() == ["click", "type_text"]
    assert out.content.split("\n")[0].startswith("Sent: clicked at (") and on in out.content
    assert "Stopped" not in out.content


async def test_but_not_into_a_window_that_nothing_is_known_of():
    it = await shown(*a_memo_behind())
    it.driver.found = [replace_shown(each) for each in it.driver.found]
    it.tool.look_given(await it.tool.look_for_speech())
    it.driver.on["click"] = lambda: setattr(it.driver, "window", Front(2, "", 9))
    typed = {"action": "type", "effect": "none", "text": "회의록"}
    out = await it.tool.run({"steps": [*at(1200, 900, "메모")["steps"], typed]})
    assert it.driver.acts() == ["click"]
    assert "Stopped: what the steps were aimed at changed." in out.content


def replace_shown(control: Any) -> Any:
    """With nothing of its window known to show below the fold."""
    return replace(control, shown=((0, 0, 1512, 800),) if control.window == 8 else ABOVE)


# --- the small ones ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("found", "why"),
    [
        ([on_page("저장", 700, 470)], "no control is named '휴지통 비우기'. Found: 저장."),
        ([on_page("휴지통 비우기", 700, 470), on_page("휴지통 비우기", 700, 600)],
         "2 match '휴지통 비우기', so which one is meant is not clear."),
    ],
)
async def test_a_bare_name_that_cannot_be_pressed_is_not_asked_about(found, why):
    it = await shown(*found)
    out = await it.tool.run(click("휴지통 비우기"))
    assert out.content == f"Not sent: {why}"
    assert it.driver.acts() == [] and not it.tool.confirmation_pending()


async def test_the_preview_of_a_number_says_what_it_would_press():
    it = await shown(on_page("Wi‑Fi", 700, 470))
    assert it.tool.preview(numbered(1, name="wifi")) == 'click #1 "Wi‑Fi"'
    # By its label too when the name is of nothing listed: the number is what is pressed.
    assert it.tool.preview(numbered(1, name="건너뛰기")) == 'click #1 "Wi‑Fi"'


async def test_a_named_point_on_the_same_control_in_a_look_that_was_not_given_is_pressed():
    it = await shown(on_page("저장", 700, 470))
    await it.looker.look(force=True)  # as the owner spoke; the model never got it
    await it.tool.run(at(720, 480, "저장"))
    assert it.driver.pressed == ["저장"]


async def test_but_not_when_it_is_somewhere_else_by_that_look():
    it = await shown(on_page("저장", 700, 470))
    it.driver.found = [on_page("저장", 700, 500)]
    await it.looker.look(force=True)
    out = await it.tool.run(at(720, 480, "저장"))
    assert it.driver.acts() == [] and "newer pictures of the screens" in out.content


# --- every form of a click, driven ------------------------------------------------------

TARGET, OTHER = (700, 470), (900, 470)
POINTS = {"-": None, "inside": (720, 480), "beside": (690, 480), "near": (750, 560),
          "far": (750, 900), "on other": (920, 480)}
NAMES = {"-": None, "equal": "{}", "contained": "{}하기", "unrelated": "공유", "others": "취소"}
# What a text that sends nothing tells the model to do; each has exactly one of these.
ORDERS = (
    "Choose again from the pictures",
    "Choose again from these pictures.",
    SEND_THE_NAME,
    "send its name with x and y.",
    "Send the point of the one you mean",
    "send it now",
    "send them now",
    "Ask the owner, in one short sentence",
    "Found: ",
    "a valid step is",
)


def letters(name: str) -> str:
    return "".join(filter(str.isalnum, name.casefold()))


async def driven(asks: bool, waits: bool, look: str, number: str, name: str, point: str):
    """One click on a page with two buttons: what was sent, and what the model was told."""
    label = "삭제" if asks else "저장"
    it = rig(driver=Painted())
    it.driver.found = [on_page(label, *TARGET), on_page("취소", *OTHER)]
    await it.tool.look_for_speech()  # numbers 1 and 2, old from here on
    given = await it.looker.look(force=True)  # 3 and 4
    if look != "none":
        it.tool.look_given(given)
    if look == "newer":
        await it.looker.look(force=True)  # 5 and 6, which the model does not have
    step: dict[str, Any] = {"action": "click", "effect": "none"}
    if number != "-":
        step["mark"] = {"given": 3, "old": 1, "never": 77}[number]
    if NAMES[name]:
        step["name"] = NAMES[name].format(label)
    if POINTS[point]:
        step = at(*POINTS[point])["steps"][0] | step
    steps = [{"action": "press", "effect": "none", "text": "tab"}, step] if waits else [step]
    try:
        text = (await it.tool.run({"steps": steps})).content
    except Exception as error:  # a batch that is not one
        text = str(error)
    return it, step, label, text


GRID = list(itertools.product(
    [False, True], [False, True], ["given", "newer", "none"],
    ["-", "given", "old", "never"], NAMES, POINTS,
))


async def test_no_form_of_a_click_presses_what_it_did_not_name_or_asks_too_late():
    for cell in GRID:
        it, step, label, text = await driven(*cell)
        asks, waits = cell[:2]
        driver, name = it.driver, step.get("name")
        on_a_control = [*driver.pressed, *(control.name for control, _, _ in driver.clicked)]
        # The name is of no listed control, so it overrules nothing: the number, when it is
        # that of the target, and the point are what there is to go by.
        unlisted = cell[4] in ("contained", "unrelated")
        by_number = cell[3] == "given" and unlisted
        # (i) A control is pressed only for its own name, or by its number when no control has
        # the name: for no point, or one just beside it.
        for pressed in on_a_control:
            assert name is not None, (cell, text)
            if letters(name) != letters(pressed):
                assert by_number and cell[5] in ("-", "beside") and pressed == label, (cell, text)
        # A point goes out as it is on a control only when that has the name, or holds it, or
        # no listed control has the name.
        for x, y, *_ in driver.clicks:
            under = [each.name for each in driver.found
                     if 0 <= x - each.x < each.w and 0 <= y - each.y < each.h]
            for there in under:
                if name is not None and letters(there) not in letters(name):
                    assert unlisted, (cell, text)
                # (ii) and never on what asks first.
                assert there != "삭제", (cell, text)
        # (ii) Nothing that asks first is pressed in the call that would have to ask.
        assert "삭제" not in on_a_control, (cell, text)
        # (iv) What was not reported as sent was not sent, and a refusal sends nothing.
        sent = sum(line.startswith("Sent: ") for line in text.split("\n"))
        assert len(driver.acts()) == sent, (cell, text)
        assert len(driver.acts()) <= int(waits) or not text.startswith("Not sent"), (cell, text)
        # (iii) One thing to do next, whenever the click did not go out.
        if len(driver.acts()) == int(waits):
            assert sum(text.count(order) for order in ORDERS) == 1, (cell, text)
            assert "do nothing more" not in text, (cell, text)
        if it.tool.confirmation_pending():
            what = text.split("This would ")[1].split(". Ask")[0]
            # By what would be pressed: a name that asks, of nothing listed, on the other one.
            on_other = unlisted and cell[5] == "on other" and "취소" in what
            assert asks and ("삭제" in what or on_other), (cell, text)

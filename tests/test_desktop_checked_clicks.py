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
from daemon.desktop.plan import Step
from daemon.desktop.stills import PATCH_SHARE, difference, patch
from tests.test_desktop_runner import FakeDriver
from tests.test_desktop_tool import NOTE, Rig, click, confirmed, fill_in, keys, mark, rig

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


def at(x: int, y: int, name: str | None = None, action: str = "click", **fields: Any) -> dict:
    """A click on a point of the fake's display, given in points."""
    step = {"action": action, "effect": "none", **fields}
    step |= {"x": round(x * 1000 / 1512), "y": round(y * 1000 / 982)}
    return {"steps": [step | ({"name": name} if name else {})]}


# --- A. a point that says what it is meant to press ---------------------------


@pytest.mark.parametrize("name", ["건너뛰기", "  건너뛰기 "])
async def test_a_named_point_on_its_control_presses_that_control(name):
    it = await shown(on_page("건너뛰기", 700, 470), on_page("수락", 900, 470))
    out = await it.tool.run(at(720, 480, name))
    assert it.driver.pressed == ["건너뛰기"] and it.driver.clicks == []
    assert out.content.startswith("Sent: pressed '건너뛰기'.\n")


@pytest.mark.parametrize(
    ("label", "name", "role"),
    [
        ("건너뛰기 안내", "건너뛰기", "button"),
        ("건너뛰기", "건너뛰기 버튼", "button"),
        ("김철수 요청 수락 건너뛰기", "건너뛰기", "link"),  # a card, its button not listed
        ("김철수 요청 수락 건너뛰기", "건너뛰기", "row"),
        ("김철수 요청", "건너뛰기", "row"),
        ("요청을 수락하면 되돌릴 수 없습니다", "수락", "text"),
        ("김철수 요청", "수락", "text"),
        ("요청 사진", "수락", "image"),
    ],
)
async def test_a_point_on_a_longer_label_or_in_a_container_stays_where_it_is(label, name, role):
    """Not to the middle of it, and it is not another control either."""
    it = await shown(on_page(label, 500, 200, role=role, w=500, h=120))
    out = await it.tool.run(at(960, 280, name))
    assert it.driver.acts() == ["click"] and it.driver.clicks == [(960, 280, 1, "left")]
    assert out.content.startswith("Sent: clicked at (635, 285).\n")


@pytest.mark.parametrize(
    ("label", "name"),
    [("저장 안 함", "저장"), ("Book", "OK"), ("Notifications", "No"), ("요청을 수락하면", "수락")],
)
async def test_a_named_point_never_moves_to_a_label_that_is_not_the_name(label, name):
    it = await shown(on_page(label, 700, 470))
    await it.tool.run(at(750, 560, name))
    assert it.driver.acts() == ["click"] and it.driver.clicks == [(750, 560, 1, "left")]


async def test_a_control_inside_a_card_that_carries_the_name_is_still_another_control():
    card = on_page("김철수 요청 수락 건너뛰기", 500, 200, role="link", w=500, h=120)
    it = await shown(card, on_page("수락", 900, 260))
    out = await it.tool.run(at(920, 280, "건너뛰기"))
    assert it.driver.acts() == [] and "the pictures show '수락' (button)" in out.content


async def test_a_text_that_carries_the_name_inside_a_card_is_where_the_model_points():
    card = on_page("김철수", 500, 200, role="link", w=500, h=120)
    it = await shown(card, on_page("수락하기", 900, 260, role="text"))
    await it.tool.run(at(930, 280, "수락"))
    assert it.driver.clicks == [(930, 280, 1, "left")]


async def test_a_card_that_lacks_its_own_button_does_not_lend_the_one_of_the_next():
    card = on_page("김철수 요청 수락", 500, 200, role="row", w=500, h=120)
    it = await shown(card, on_page("수락", 900, 380))
    out = await it.tool.run(at(920, 280, "수락"))
    assert it.driver.acts() == []
    assert "'수락' at (628, 407) on display 1, '김철수 요청 수락' at (496, 265)" in out.content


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


@pytest.mark.parametrize("point", [(750, 430), (720, 310)], ids=["beside it", "on it"])
async def test_a_named_point_does_not_move_where_its_own_control_may_not_be_listed(point):
    """A second 수락, 130 lower and not listed, is what the model pointed at."""
    it = await shown(on_page("수락", 700, 300), unread=True)
    await it.tool.run(at(*point, "수락"))
    beside = point == (750, 430)
    assert (it.driver.pressed, len(it.driver.clicks)) == (([], 1) if beside else (["수락"], 0))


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


async def test_where_the_control_of_that_name_is_instead_is_said():
    it = await shown(on_page("열기", 200, 200), on_page("저장", 700, 300))
    out = await it.tool.run(at(720, 900, "저장"))
    assert it.driver.clicks == [(720, 900, 1, "left")]
    assert out.content.startswith(
        "Sent: clicked at (476, 916): no control there on the pictures; '저장' is at number 2.\n"
    )
    it.looker._marks._live.clear()
    it.looker._marks.seen = replace(it.looker._marks.seen, numbered=())
    out = await it.tool.run(at(720, 901, "저장"))
    assert "; '저장' is at (496, 326) on display 1." in out.content
    near = await shown(on_page("저장", 700, 300), unread=True)
    out = await near.tool.run(at(720, 400, "저장"))
    assert "number" not in out.content.split("\n")[0], "the one meant may be the one not listed"


async def test_what_a_window_above_covers_is_not_under_the_point():
    covered = on_page("수락", 700, 470, window=8, shown=((0, 0, 100, 982),))
    it = await shown(on_page("닫기", 10, 10), covered)
    await it.tool.run(at(720, 480, "파란 원"))
    assert len(it.driver.clicks) == 1


async def test_two_that_fit_are_both_named_and_neither_is_pressed():
    it = await shown(on_page("건너뛰기", 600, 470), on_page("건너뛰기", 800, 470, role="link"))
    text = on_page("건너뛰기", 810, 480, role="text", w=60, h=20, pressable=False)
    it.driver.found.append(text)  # of the link, and no third one
    it.tool.look_given(await it.tool.look_for_speech())
    out = await it.tool.run(at(750, 490, "건너뛰기"))
    assert it.driver.acts() == []
    assert out.content.startswith(
        "Not sent: near (496, 499) more than one control fits '건너뛰기': '건너뛰기' at (430, 499) "
        "on display 1 and at (562, 499) on display 1. Send the point of the one you mean, with "
        "its name.\n"
    )
    # And that is what it takes.
    await it.tool.run(at(0, 0, "건너뛰기") | {"steps": [
        {"action": "click", "effect": "none", "name": "건너뛰기", "x": 562, "y": 499}]})
    assert [args[0].role for name, args in it.driver.calls if name == "press"] == ["link"]


@pytest.mark.parametrize(
    ("y", "pressed"),
    [
        (500, 470),  # on the first
        (529, 470),  # 20 below it, and 50 above the second
        (534, None),  # 25 and 45: no telling
        (545, None),
        (561, 580),
        (590, 580),
    ],
)
async def test_of_two_alike_the_one_that_is_twice_as_near_is_meant(y, pressed):
    """The two of a list, 110 apart, with the point between them: 0 of 3 got out of that live."""
    it = await shown(on_page("건너뛰기", 700, 470), on_page("건너뛰기", 700, 580))
    await it.tool.run(at(750, y, "건너뛰기"))
    where = [args[0].y for name, args in it.driver.calls if name == "press"]
    assert where == ([] if pressed is None else [pressed])


async def test_the_label_itself_goes_before_one_that_only_holds_it():
    it = await shown(on_page("저장", 700, 470), on_page("저장 안 함", 820, 470))
    await it.tool.run(at(760, 520, "저장"))
    assert it.driver.pressed == ["저장"]


async def test_a_point_on_a_longer_label_beside_the_very_label_is_not_guessed():
    """The point says 저장 안 함 and the name says 저장: one of them throws the work away."""
    it = await shown(on_page("저장", 700, 470), on_page("저장 안 함", 820, 470))
    out = await it.tool.run(at(830, 480, "저장"))
    assert it.driver.acts() == [] and "'저장' at (496, 499)" in out.content
    assert "'저장 안 함' at (575, 499)" in out.content


async def test_the_text_of_a_control_inside_it_is_that_control():
    row = on_page("보고서.pdf", 100, 470, role="row", w=900, pressable=False)
    link = on_page("보고서.pdf", 110, 475, role="link", h=20)
    label = on_page("보고서.pdf", 112, 477, role="text", w=60, h=16, pressable=False)
    it = await shown(row, link, label)
    await it.tool.run(at(120, 485, "보고서.pdf"))
    assert it.driver.pressed == ["보고서.pdf"]
    assert next(args[0].role for name, args in it.driver.calls if name == "press") == "link"


@pytest.mark.parametrize(
    ("point", "name"),
    [((720, 480), "영구 삭제하기"), ((720, 540), "영구 삭제하기"), ((720, 480), "영구")],
    ids=["on it", "beside it", "on it, by a part of its name"],
)
async def test_a_delete_control_reached_by_a_point_is_asked_about_by_its_own_name(point, name):
    it = await shown(on_page("영구 삭제하기", 700, 470))
    call = at(*point, name)
    assert '"영구 삭제하기"' in it.tool.preview(call)
    out = await it.tool.run(call)
    assert it.driver.acts() == [] and it.tool.confirmation_pending()
    assert 'This would click "영구 삭제하기" at (' in out.content
    it.tool.new_request()
    await it.tool.run(confirmed(call))
    assert it.driver.acts() == (["click"] if name == "영구" else ["press"])


@pytest.mark.parametrize("label", ["삭제", "결제하기"])
@pytest.mark.parametrize("name", [None, "빨간 단추"])
async def test_a_point_on_a_delete_control_is_asked_about_whatever_it_came_with(label, name):
    it = await shown(on_page(label, 700, 470, role="button" if name is None else "row"))
    call = at(720, 480, name)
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
    out = await it.tool.run({"steps": [*mark(1)["steps"], *at(720, 480)["steps"]]})
    assert it.driver.acts() == ["press"] and "1 more step" in out.content


async def test_a_control_behind_is_raised_as_for_its_number():
    it = await shown(on_page("건너뛰기", 700, 470, pid=2, window=9))
    await it.tool.run(at(720, 480, "건너뛰기"))
    assert it.driver.acts() == ["raise_window", "press"]


@pytest.mark.parametrize("action", ["double_click", "right_click"])
async def test_the_other_clicks_are_checked_the_same_way(action):
    it = await shown(on_page("보고서.pdf", 700, 470), on_page("수락", 1100, 470))
    await it.tool.run(at(720, 480, "보고서.PDF", action))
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
    typed = {"action": "type", "effect": "none", "text": "회의록", "mark": 1, "name": "제목"}
    out = await it.tool.run({"steps": [typed, *at(720, 550, "저장하기")["steps"]]})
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


def looked(it: Rig, *controls: Control, turn: int = 1) -> Callable[[], None]:
    """A look that began when the owner spoke is only finished at the `turn`th call of this."""
    turns = iter(range(1, 100))

    def land() -> None:
        if next(turns) == turn:
            it.driver.found = list(controls)
            it.looker._marks.issue(controls, (Display(1, *PAGE),))

    return land


@pytest.mark.parametrize("name", ["영구", "영구 보관하기", None])
@pytest.mark.parametrize("turn", [1, 2], ids=["before it is aimed", "just before it is sent"])
async def test_a_look_that_lands_in_the_middle_of_a_call_settles_nothing(name, turn):
    """보관하기 was what the call was judged on, and 삭제하기 is there by the new look."""
    it = await shown(on_page("영구 보관하기", 700, 470))
    it.driver.on["owner_input"] = looked(it, on_page("영구 삭제하기", 700, 470), turn=turn)
    out = await it.tool.run(at(720, 480, name))
    assert it.driver.acts() == []
    assert out.content == (
        "Not sent: newer pictures of the screens were taken before this could be.\n"
        "Stopped: step 1 was not sent. 0 of 1 steps were sent; 0 were not tried."
        f"\n{NOTE}\nChoose again from these pictures."
    )
    assert out.images


async def test_a_yes_is_not_for_what_a_later_look_found_at_the_point():
    it = await shown(on_page("영구 삭제하기", 700, 470))
    call = at(720, 480, "영구 삭제하기")
    assert "Ask the owner" in (await it.tool.run(call)).content
    looked(it, on_page("모두 영구 삭제하기", 700, 470))()
    it.tool.new_request()
    out = await it.tool.run(confirmed(call))
    assert it.driver.acts() == [] and "newer pictures of the screens" in out.content


@pytest.mark.parametrize("name", ["삭제하기", "삭제"])
async def test_what_a_click_is_on_is_judged_once_more_as_it_is_sent(name):
    it = await shown(on_page("삭제하기", 700, 470))
    step = Step("click", "none", name=name, x=476, y=489)
    report = await it.runner.run([step], should_stop=lambda: False)
    assert it.driver.acts() == [] and report.stopped == "picture_changed"
    assert "'삭제하기'" in report.text() and "has not been asked" in report.text()
    await it.runner.run([step], should_stop=lambda: False, asked=True)
    assert len(it.driver.acts()) == 1


def numbered(number: int, *point: int, **fields: Any) -> dict:
    """A click by a number that came with a point, with a name or with both."""
    step = at(*point)["steps"][0] if point else {}
    step |= {"action": "click", "effect": "none", "mark": number, **fields}
    return {"steps": [step]}


NOT_CALLED = (
    " If you mean number 1, send it with the name '{label}'. If not, send the name with its point "
    "and no number. Choose again from the pictures."
)
NOT_THAT = (
    " If you mean number 1, send it with its name '{label}' and no point. If the target has no "
    "number on the pictures, send the point with its name and no number. Choose again from the "
    "pictures."
)


@pytest.mark.parametrize(
    ("call", "why"),
    [
        (numbered(1, 720, 680), "but the point (476, 692) is somewhere else."),
        (numbered(1, 720, 480, display=2), "but the point (476, 489) on display 2 is somewhere"),
        (numbered(1, 720, 480, display=5), "but the point (476, 489) on display 5 is somewhere"),
        (numbered(1, 850, 480, name="신고"), "not '신고'."),
        (numbered(1, name="신고"), "not '신고'."),
        (numbered(1, 720, 670, name="신고", effect="delete"), "not '신고'."),
    ],
)
@pytest.mark.parametrize("label", ["날씨", "삭제"])
async def test_a_number_that_is_on_something_else_is_not_pressed(call, why, label):
    """Live (run 7) all 52 wrong presses came from a number made up for a target without one."""
    it = await shown(on_page(label, 700, 470))
    for _ in range(2):
        out = await it.tool.run(call)
        assert out.content.startswith(f"Not sent: number 1 is '{label}' (button), {why}")
        ending = NOT_THAT if "point" in why else NOT_CALLED
        assert out.content.split("\n")[0].endswith(ending.format(label=label))
        assert it.driver.acts() == [] and not it.tool.confirmation_pending()
        assert "send it now" not in out.content and "just sent" not in out.content


@pytest.mark.parametrize("name", ["저장", " 저장 "])
async def test_a_number_does_not_win_over_a_name_and_a_point_that_mean_its_neighbour(name):
    it = await shown(on_page("저장 안 함", 700, 470), on_page("저장", 830, 470))
    out = await it.tool.run(numbered(1, 860, 480, name=name))
    assert it.driver.acts() == []
    assert out.content.startswith(
        "Not sent: number 1 is '저장 안 함' (button), but the point (569, 489) is on '저장'."
    )
    # On its own label, or on nothing of that very name, the number is good.
    for point in ((720, 480), (820, 480)):
        fresh = await shown(on_page("저장 안 함", 700, 470), on_page("저장", 830, 470))
        await fresh.tool.run(numbered(1, *point, name=name))
        assert fresh.driver.pressed == ["저장 안 함"]


@pytest.mark.parametrize(
    "call",
    [
        numbered(1, 720, 480),
        numbered(1, 720, 660),  # 150 below it
        numbered(1, 720, 480, name="저장하기"),
        numbered(1, name="저장"),
        numbered(1, name=" 문서  저장하기 단추"),
        numbered(1, name="저장", x=5000, y="?"),
    ],
)
async def test_a_number_that_agrees_with_what_came_with_it_is_pressed(call):
    it = await shown(on_page("저장하기", 700, 470))
    assert "Sent: pressed '저장하기'" in (await it.tool.run(call)).content


NAMELESS = (
    "Not sent: say what number 1 is — send its name with it. If the control you mean has no "
    "number, send its name with x and y."
)


@pytest.mark.parametrize("effect", ["none", "delete"])
async def test_a_number_alone_is_not_pressed_and_not_asked_about(effect):
    """Live (run 8) all 23 wrong presses were a number alone, of some other control."""
    it = await shown(on_page("요리", 700, 470))
    for _ in range(2):
        out = await it.tool.run(numbered(1, effect=effect))
        assert out.content.startswith(NAMELESS) and out.images == ()
        assert it.driver.acts() == [] and not it.tool.confirmation_pending()
    # The pictures are still those it chose from.
    assert "Sent: pressed '요리'" in (await it.tool.run(numbered(1, name="요리"))).content


async def test_a_text_for_a_number_alone_is_not_typed():
    it = await shown(on_page("제목", 200, 200, role="field", w=400))
    typed = {"action": "type", "effect": "none", "text": "회의록", "mark": 1}
    out = await it.tool.run({"steps": [typed]})
    assert out.content.startswith(NAMELESS) and it.driver.acts() == []


@pytest.mark.parametrize(
    "said", [{"mark": 1, "name": "제목"}, {"name": "제목"}, {"x": 200, "y": 224}]
)
async def test_a_text_may_say_what_the_number_just_clicked_is(said):
    it = await shown(on_page("제목", 200, 200, role="field", w=400))
    typed = {"action": "type", "effect": "none", "text": "회의록", **said}
    await it.tool.run({"steps": [*numbered(1)["steps"], typed]})
    assert it.driver.acts() == ["press", "type_text"]


async def test_a_number_alone_that_waited_is_not_pressed_either():
    it = await shown(on_page("열기", 200, 200), on_page("날씨", 700, 470))
    out = await it.tool.run({"steps": [*mark(1)["steps"], *numbered(2)["steps"]]})
    assert it.driver.pressed == ["열기"] and out.images
    assert (
        "\nNot sent: number 2 came without the name of its control. A number always goes with its "
        "name.\n"
    ) in out.content


async def test_an_old_number_alone_is_an_old_number_first():
    it = await shown(on_page("날씨", 700, 470))
    await it.tool.look_for_speech()
    assert "older picture" in (await it.tool.run(numbered(1))).content


@pytest.mark.parametrize(
    ("label", "name", "fits"),
    [
        ("김철수의 초대 건너뛰기", "건너뛰기", True),
        ("새로 고침", "새로고침", True),
        ("저장…", "저장...", True),
        ("Wi‑Fi", "wifi", True),
        ("닫기", "×", True),  # an icon and what it is called: no telling
        ("×", "닫기", True),
        ("+", "-", False),
        ("Skip invitation", "초대 건너뛰기", False),
        ("메뉴 버튼", "건너뛰기 버튼", False),
    ],
)
async def test_how_much_of_a_label_the_name_beside_a_number_has_to_have(label, name, fits):
    it = await shown(on_page(label, 700, 470))
    await it.tool.run(numbered(1, name=name))
    assert it.driver.pressed == ([label] if fits else [])


async def test_a_label_in_another_language_is_pressed_by_its_number_when_the_point_is_on_it():
    it = await shown(on_page("Skip invitation", 700, 470))
    await it.tool.run(numbered(1, 720, 480, name="초대 건너뛰기"))
    assert it.driver.pressed == ["Skip invitation"]


@pytest.mark.parametrize("label", ["좋아요 12", "Like"])
@pytest.mark.parametrize("role", ["text", "image"])
async def test_the_words_on_the_numbered_control_are_no_other_control(label, role):
    inner = on_page("좋아요", 710, 475, role=role, w=60, h=20, pressable=False)
    it = await shown(on_page(label, 700, 470), inner)
    await it.tool.run(numbered(1, 720, 480, name="좋아요"))
    assert it.driver.pressed == [label]
    # Beside it they are where the model points.
    it = await shown(on_page(label, 700, 470), replace(inner, x=810))
    await it.tool.run(numbered(1, 820, 480, name="좋아요"))
    assert it.driver.acts() == []


async def test_or_by_the_label_that_the_refusal_told():
    it = await shown(on_page("Skip invitation", 700, 470))
    out = await it.tool.run(numbered(1, name="초대 건너뛰기"))
    assert "send it with the name 'Skip invitation'." in out.content
    await it.tool.run(numbered(1, name="Skip invitation"))
    assert it.driver.pressed == ["Skip invitation"]


@pytest.mark.parametrize("inner", ["건너뛰기", "초대 건너뛰기", "Skip"])
async def test_a_point_on_a_control_inside_the_numbered_one_does_not_speak_for_the_number(inner):
    card = on_page("김철수", 500, 200, role="link", w=500, h=120)
    it = await shown(card, on_page(inner, 900, 260, w=80))
    out = await it.tool.run(numbered(1, 920, 280, name="건너뛰기"))
    assert it.driver.acts() == [] and "is '김철수' (link), not '건너뛰기'." in out.content


async def test_a_point_that_speaks_for_a_number_does_not_spare_the_question():
    it = await shown(on_page("Delete", 700, 470))
    out = await it.tool.run(numbered(1, 720, 480, name="쓰레기통"))
    assert 'This would click #1 "Delete"' in out.content and it.driver.acts() == []


@pytest.mark.parametrize("said", [{}, {"name": "삭제 버튼"}, {"name": "삭제"}])
async def test_a_yes_to_a_number_is_a_yes_however_it_is_called(said):
    it = await shown(on_page("삭제", 700, 470))
    await it.tool.run(numbered(1, name="삭제"))
    it.tool.new_request()
    await it.tool.run(confirmed(numbered(1, **said)))
    assert it.driver.pressed == ["삭제"]


@pytest.mark.parametrize(
    "said",
    [
        numbered(1, name="취소"),
        numbered(1, 720, 450, name="취소"),
        numbered(1, 720, 600),
        numbered(1, 100, 900, name="삭제"),
    ],
    ids=["another name", "and its point", "a far point", "the name and a far point"],
)
async def test_a_yes_that_says_the_number_is_something_else_presses_nothing(said):
    it = await shown(on_page("삭제", 700, 300), on_page("취소", 700, 430))
    await it.tool.run(numbered(1, name="삭제"))
    it.tool.new_request()
    out = await it.tool.run(confirmed(said))
    assert out.content.startswith("Not sent: number 1 is '삭제' (button), ")
    assert it.driver.acts() == [] and not it.tool.confirmation_pending()
    # The yes is used up: the owner is asked again.
    out = await it.tool.run(confirmed(numbered(1, name="삭제")))
    assert out.content.startswith("Not sent. This would") and it.driver.acts() == []


async def test_a_yes_with_a_point_on_another_control_of_that_very_name_presses_nothing():
    it = await shown(on_page("모두 삭제", 700, 300), on_page("삭제", 700, 400))
    await it.tool.run(numbered(1, name="삭제"))
    it.tool.new_request()
    out = await it.tool.run(confirmed(numbered(1, 720, 420, name="삭제")))
    assert it.driver.acts() == [] and "is on '삭제'" in out.content


@pytest.mark.parametrize(
    "said",
    [
        numbered(1),
        numbered(1, name="쓰레기통"),
        numbered(1, 722, 481, name="쓰레기통"),
        numbered(1, name="Delete"),
        numbered(1, 720, 480),
    ],
)
async def test_a_yes_need_not_prove_again_what_a_point_proved_before_the_question(said):
    it = await shown(on_page("Delete", 700, 470))
    await it.tool.run(numbered(1, 720, 480, name="쓰레기통"))
    it.tool.new_request()
    await it.tool.run(confirmed(said))
    assert it.driver.pressed == ["Delete"]


@pytest.mark.parametrize("role", ["row", "cell", "text", "image"])
@pytest.mark.parametrize("name", ["수락", "삭제"])
async def test_a_point_in_a_container_does_not_speak_for_its_number(role, name):
    """The button of that name in it may not be listed."""
    it = await shown(on_page("김철수 요청", 500, 200, role=role, w=500, h=120))
    out = await it.tool.run(numbered(1, 960, 280, name=name))
    assert out.content.startswith(f"Not sent: number 1 is '김철수 요청' ({role}), not '{name}'.")
    assert it.driver.acts() == [] and not it.tool.confirmation_pending()


@pytest.mark.parametrize("before", [{"action": "wait"}, {"action": "move", "x": 1, "y": 1}])
@pytest.mark.parametrize("wrong", [numbered(1), numbered(1, name="신고"), numbered(1, 100, 900)])
async def test_a_number_is_not_offered_again_beside_new_pictures(before, wrong):
    it = await shown(on_page("날씨", 700, 470))
    out = await it.tool.run({"steps": [{"effect": "none", **before}, *wrong["steps"]]})
    assert out.images and "\nNot sent: number 1 " in out.content and it.driver.pressed == []
    assert "If you mean" not in out.content and "say what number" not in out.content


async def on_the_second_display() -> Rig:
    it = rig(driver=Painted())
    it.driver.screens.append((1512, 0, 1000, 800))
    it.driver.found = [
        on_page("저장", 1512 + 700, 600, shown=((1512, 0, 1000, 800),)),
        on_page("제목", 1512 + 100, 100, role="field", w=400, shown=((1512, 0, 1000, 800),)),
        on_page("검색", 160, 110, role="field", w=400),  # where 제목 is, on the first
    ]
    it.tool.look_given(await it.tool.look_for_speech())
    return it


@pytest.mark.parametrize(
    ("point", "sent"),
    [
        ({"x": 750, "y": 775}, True),
        ({"x": 750, "y": 775, "display": 2}, True),
        ({"x": 750, "y": 775, "display": 1}, False),
        ({"x": 100, "y": 100}, False),
    ],
)
async def test_a_point_beside_a_number_is_on_the_display_of_that_number(point, sent):
    """As in run 7 (D2-8): both times the number was right."""
    it = await on_the_second_display()
    out = await it.tool.run(numbered(1, **point))
    assert it.driver.pressed == (["저장"] if sent else [])
    assert sent or "is somewhere else" in out.content


async def test_a_text_for_that_same_point_is_for_the_control_with_the_number():
    it = await on_the_second_display()
    point = {"x": 200, "y": 150}
    typed = {"action": "type", "effect": "none", "text": "회의록", **point}
    await it.tool.run({"steps": [*numbered(2, **point)["steps"], typed]})
    assert it.driver.acts() == ["press", "type_text"] and it.driver.pressed == ["제목"]


async def test_a_number_that_agrees_is_still_asked_about():
    it = await shown(on_page("영구 삭제", 700, 470))
    call = numbered(1, 720, 480, name="영구")
    assert 'This would click #1 "영구 삭제"' in (await it.tool.run(call)).content
    it.tool.new_request()
    # The yes is to the same step, though its point is given a little off, or not at all.
    await it.tool.run(confirmed(numbered(1, 722, 481, name="영구")))
    assert it.driver.pressed == ["영구 삭제"]


@pytest.mark.parametrize("wrong", [numbered(2, 100, 900), numbered(2, name="신고")])
@pytest.mark.parametrize("label", ["날씨", "삭제"])
async def test_a_wrong_number_that_waited_for_a_look_is_not_pressed_either(wrong, label):
    it = await shown(on_page("열기", 200, 200), on_page(label, 700, 470))
    out = await it.tool.run({"steps": [*mark(1)["steps"], *wrong["steps"], *keys("a")["steps"]]})
    assert it.driver.pressed == ["열기"] and it.driver.acts() == ["press"]
    assert f"\nNot sent: number 2 is '{label}' (button), " in out.content
    assert "Stopped: step 2 was not sent. 1 of 3 steps were sent; 1 was not tried." in out.content
    assert out.images and out.content.endswith("\nChoose again from these pictures.")
    # There are new pictures, and number 2 is an old one.
    assert "If you mean number" not in out.content and "Choose again from the p" not in out.content


async def test_a_text_for_a_number_that_is_on_something_else_is_not_typed():
    """Its click is dropped as made already, and what came with it is checked all the same."""
    it = await shown(on_page("제목", 200, 200, role="field", w=400))
    typed = {"action": "type", "effect": "none", "text": "회의록"}
    wrong = {**numbered(1, 720, 800)["steps"][0], **typed}
    out = await it.tool.run({"steps": [*mark(1)["steps"], wrong]})
    assert it.driver.acts() == [] and "number 1 is '제목' (field), but" in out.content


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
    it.tool.look_given(await it.tool.look_for_speech())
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


async def test_a_name_and_a_point_are_not_settled_on_pictures_the_model_was_not_given():
    """The first request went, and the second 수락 is where the first was."""
    it = await shown(on_page("수락", 700, 300), on_page("수락", 700, 430))
    it.driver.found = [on_page("수락", 700, 300)]
    await it.tool.look_for_speech()
    out = await it.tool.run(at(720, 320, "수락"))
    assert it.driver.acts() == [] and "newer pictures of the screens" in out.content
    assert out.images and out.content.endswith("Choose again from these pictures.")
    assert "Sent: pressed '수락'" in (await it.tool.run(at(720, 320, "수락"))).content


async def test_a_named_point_that_waited_is_not_settled_on_such_pictures_either():
    it = await shown(on_page("수락", 700, 300), on_page("수락", 700, 430))
    it.driver.found = [on_page("수락", 700, 300)]
    await it.tool.look_for_speech()
    out = await it.tool.run(
        {"steps": [*keys("escape")["steps"], *at(720, 320, "수락")["steps"]]}
    )
    assert it.driver.acts() == ["chord"] and out.images
    assert "1 more step waited for these pictures" in out.content


@pytest.mark.parametrize("name", ["삭제", None])
async def test_the_owner_is_asked_once_and_on_pictures_the_model_was_given(name):
    """It was asked about first, and refused for its pictures after the yes."""
    it = await painted(on_page("삭제", 700, 300), on_page("삭제", 700, 430))
    it.driver.found = [on_page("삭제", 700, 300)]
    await it.tool.look_for_speech()
    call = at(720, 320, name)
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
        it.driver.ink[(700, 200, 100, 60)] = (next(turn) * 40 % 256, 200, 0)

    it.driver.on["capture"] = flicker
    for _ in range(2):
        assert CHANGED in (await it.tool.run(at(750, 230))).content
    out = await it.tool.run(at(750, 230))
    assert len(it.driver.clicks) == 1
    assert out.content.startswith(
        "Sent: clicked at (496, 234) (that part of the screen keeps changing)"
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
    it.tool.look_given(await it.tool.look_for_speech())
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
    assert difference(before, after, display, patch((110, 105))) > PATCH_SHARE
    assert difference(before, after, display, patch((400, 105))) == 0
    assert difference(before, after, display, patch((0, 0))) == 0
    assert 0 < difference(before, after) < 0.001


# --- D. what a click did ----------------------------------------------------------


NOTHING = "no visible change on that display — do not repeat it or assume it worked"
NOT_NEAR = "the screen changed, though not right around the click"
REPEATED = "Not sent: this click was just sent and changed nothing. Choose something else from the "
OR_CHOOSE = (
    "These are the owner's screens now. If they show that what the owner asked for is done, say "
    "what happened and do nothing more; if not, choose again from them."
)


def changes(it: Rig, method: str, frame: tuple[int, int, int, int]) -> None:
    """From now on that input shows, there and more each time."""
    turn = iter(range(1, 100))
    it.driver.on[method] = lambda: it.driver.ink.update({frame: (next(turn) * 20, 200, 0)})


@pytest.mark.parametrize("call", [at(750, 230), at(600, 230, "요청 0"), mark(1)],
                         ids=["point", "named point", "number"])
async def test_a_click_that_changed_nothing_says_so_and_is_not_repeated(call):
    it = await painted(*requests())
    out = await it.tool.run(call)
    line, note, ending = out.content.split("\n")
    assert line.startswith("Sent: ") and line.endswith(f": {NOTHING}.")
    assert (note, ending) == (NOTE, OR_CHOOSE) and out.images_in_result
    # The same place, a little off and by a point this time.
    x, y = (750, 230) if line.startswith("Sent: clicked at") else (750, 260)
    sent = len(it.driver.acts())
    refused = await it.tool.run(at(x + 4, y - 3))
    assert refused.content.startswith(f"{REPEATED}pictures.\nStopped: step 1 was not sent.")
    assert len(it.driver.acts()) == sent and not refused.images
    assert "Sent: " in (await it.tool.run(at(x + 4, y - 3))).content, "refused once"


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
        assert out.content.endswith(OR_CHOOSE)
    assert len(it.driver.clicks) == 2


async def test_the_next_of_a_list_that_moved_up_is_no_repeat():
    """Three rows that look the same: the first goes, and where it was there is another."""
    it = await painted(*[on_page("닫기", 900, 200 + i * 100) for i in range(3)])
    it.driver.on["press"] = lambda: it.driver.found.pop()
    for left in (2, 1):
        first = min(each.number for each in it.runner.seen().numbered)
        assert "Sent: pressed '닫기'" in (await it.tool.run(mark(first))).content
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

    it.driver.on["press"] = skip
    for left in (2, 1):  # the very same call: another row is there by now
        out = await it.tool.run(at(745, 325, "건너뛰기"))
        assert out.content.startswith(f"Sent: pressed '건너뛰기': {NOT_NEAR}.\n")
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
    out = await it.tool.run(at(1200, 800, "요청 1"))
    assert f": no control there on the pictures; '요청 1' is at number 4, and {NOTHING}." in (
        out.content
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
        it.driver.on["press"] = lambda: it.driver.ink.update(digit)
    call = click("더하기")
    await it.tool.run(call)
    it.driver.ink.update(digit)
    assert "Sent: " in (await it.tool.run(call)).content
    assert it.driver.pressed == ["더하기"] * 2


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
    changes(it, "press", (1300, 800, 100, 100))
    call = {"steps": [*click("더하기")["steps"], {"effect": "none", **step}]}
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
    await it.tool.run(click("더하기"))
    it.driver.ink[(1600, 100, 200, 200)] = (9, 9, 9)
    assert "that was just sent" in (await it.tool.run(click("더하기"))).content
    assert it.driver.pressed == ["더하기"]


async def test_a_screen_that_cannot_be_compared_does_not_let_the_same_batch_through():
    it = await painted(on_page("더하기", 700, 470))
    await it.tool.run(click("더하기"))
    it.driver.capture = None
    assert "that was just sent" in (await it.tool.run(click("더하기"))).content


async def test_a_batch_that_waits_after_a_click_that_did_nothing_is_not_told_to_go_on():
    it = await painted(*requests())
    steps = [*at(750, 230)["steps"], *at(750, 430)["steps"]]
    out = await it.tool.run({"steps": steps})
    assert len(it.driver.clicks) == 1 and "is not finished" not in out.content
    assert "1 more step waits for a fresh look" in out.content
    assert out.content.endswith(OR_CHOOSE)


async def test_two_presses_of_one_button_in_one_batch_both_go():
    """What counts as repeated is what the model has been told of."""
    it = await painted(on_page("더하기", 700, 470))
    out = await it.tool.run({"steps": [*mark(1)["steps"], *mark(1)["steps"]]})
    assert it.driver.pressed == ["더하기"] * 2 and out.content.count(NOTHING) == 2


async def test_a_field_a_text_and_a_button_go_as_before():
    field = on_page("제목", 200, 200, role="field", w=400)
    it = await painted(field, on_page("저장", 200, 500))
    changes(it, "type_text", (210, 205, 60, 20))

    def press() -> None:
        if it.driver.pressed == ["제목"]:
            it.driver.ink[(200, 545, 60, 10)] = (0, 120, 0)

    it.driver.on["press"] = press
    out = await it.tool.run(fill_in(*mark(2)["steps"]))
    assert it.driver.acts() == ["press", "type_text", "press"]
    assert out.content.startswith(
        "Sent: pressed '제목'.\nSent: typed 3 characters.\nSent: pressed '저장'.\n"
    )
    assert out.content.endswith("say what happened and do nothing more.")
    assert it.driver.count("capture") == 3, "one a look and none for the clicks"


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

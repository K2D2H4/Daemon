"""The `desktop` batch contract: validated whole, cut at a stale click, asked before loss."""

from __future__ import annotations

import unicodedata

import pytest

from daemon.desktop.plan import (
    ACTIONS,
    EFFECTS,
    Chord,
    PlanError,
    Step,
    asks_first,
    cut_for_fresh_look,
    describe,
    desktop_parameters,
    parse_batch,
    parse_chord,
)
from daemon.llm.gemini_schema import gemini_schema
from daemon.tools.schema import DESKTOP_TOOL_NAME, is_flat_schema


def _one(**step: object) -> Step:
    (parsed,) = parse_batch({"steps": [{"effect": "none", **step}]})
    return parsed


def _rejected(**step: object) -> str:
    with pytest.raises(PlanError) as caught:
        _one(**step)
    return str(caught.value)


def test_a_whole_batch_is_rejected_for_one_bad_step():
    with pytest.raises(PlanError) as caught:
        parse_batch(
            {
                "steps": [
                    {"action": "scroll", "effect": "none", "dy": 200},
                    {"action": "fly", "effect": "none"},
                ]
            }
        )
    message = str(caught.value)
    assert "step 2" in message and "fly" in message and "scroll" in message


@pytest.mark.parametrize("steps", [[], [{"action": "wait", "effect": "none"}] * 9])
def test_one_to_eight_steps(steps):
    with pytest.raises(PlanError):
        parse_batch({"steps": steps})


def test_eight_steps_are_allowed():
    assert len(parse_batch({"steps": [{"action": "wait", "effect": "none"}] * 8})) == 8


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"steps": "wait"},
        {"steps": ["wait"]},
        {"steps": [{"action": "wait", "effect": "none"}], "force": True},
    ],
)
def test_arguments_that_are_not_a_batch_are_rejected(arguments):
    with pytest.raises(PlanError):
        parse_batch(arguments)


def test_effect_is_required_and_must_be_known():
    with pytest.raises(PlanError):
        parse_batch({"steps": [{"action": "wait"}]})
    _rejected(action="wait", effect="nuke")


@pytest.mark.parametrize("x", [1001, -1, 12.5, True, "630", None])
def test_coordinates_are_integers_from_0_to_1000(x):
    _rejected(action="click", x=x, y=10)
    _rejected(action="move", x=10, y=x)


def test_the_corners_are_inside_the_picture():
    assert (_one(action="click", x=0, y=1000).x, _one(action="click", x=0, y=1000).y) == (0, 1000)


def test_a_click_needs_a_name_or_a_point():
    for action in ("click", "double_click", "right_click"):
        _rejected(action=action)
    _rejected(action="click", x=1)
    _rejected(action="click", name="저장", y=1)
    _rejected(action="click", name="  ")


def test_a_click_may_carry_both_name_and_point():
    step = _one(action="click", name="내보내기", x=630, y=700)
    assert step == Step("click", "none", name="내보내기", x=630, y=700)


def test_a_click_with_only_a_mark_is_valid():
    for action in ("click", "double_click", "right_click"):
        assert _one(action=action, mark=7) == Step(action, "none", mark=7)


def test_the_model_is_told_not_to_make_up_a_number():
    from daemon.companion import DESKTOP_CONTRACT

    step = desktop_parameters()["properties"]["steps"]["items"]["properties"]
    for text in (step["mark"]["description"], DESKTOP_CONTRACT):
        assert "Many controls have no number" in text and "never guess" in text
        assert "lways with" in text and "name" in text


def test_what_comes_with_a_mark_neither_rejects_nor_moves_the_click():
    step = _one(action="click", mark=7, name="삭제", x=5000, y=1)
    assert (step.mark, step.x, step.y) == (7, None, None)
    assert asks_first(step, "확인")  # the name still counts there
    assert _one(action="click", mark=7, name=" ").name is None


@pytest.mark.parametrize("mark", [0, -1, 1.5, True, "7", None])
def test_a_mark_is_a_number_from_one(mark):
    _rejected(action="click", mark=mark, name="저장")


@pytest.mark.parametrize("display", [0, 9, 1.5, True, "2", None])
def test_display_out_of_range_rejects_the_batch(display):
    _rejected(action="click", x=1, y=1, display=display)
    _rejected(action="move", x=1, y=1, display=display)
    _rejected(action="click", mark=1, display=display)


def test_display_goes_with_clicks_move_and_scroll_only():
    assert _one(action="move", x=1, y=1, display=8).display == 8
    assert _one(action="right_click", x=1, y=1, display=1).display == 1
    assert _one(action="click", x=1, y=1).display is None
    assert _one(action="scroll", dy=1, x=1, y=1, display=2).display == 2
    _rejected(action="move", x=1, y=1, mark=2)


def test_scroll_takes_a_point_and_its_display():
    assert _one(action="scroll", dy=300, x=500, y=400, display=2) == Step(
        "scroll", "none", dy=300, x=500, y=400, display=2
    )
    assert _one(action="scroll", dy=300, display=2).x is None
    _rejected(action="scroll", dy=300, x=500)
    _rejected(action="scroll", dy=300, mark=3)


def test_wait_and_open_drop_what_says_nothing():
    """A refusal costs the owner a round, and the step is the same without these."""
    assert _one(action="wait", x=1, y=2, display=2, text="x", name="저장") == Step("wait", "none")
    assert _one(action="open", text="메모", display=2, x=1, y=1) == Step(
        "open", "none", text="메모"
    )
    _rejected(action="open", text="메모", name="메모")


def _batch(*steps: dict[str, object]) -> tuple[Step, ...]:
    return parse_batch({"steps": [{"effect": "none", **step} for step in steps]})


@pytest.mark.parametrize(
    ("target", "click"),
    [
        ({"mark": 7}, Step("click", "none", mark=7)),
        ({"mark": 7, "x": 491, "y": 142, "display": 1}, Step("click", "none", mark=7)),
        ({"name": "주소창"}, Step("click", "none", name="주소창")),
        (
            {"x": 5, "y": 6, "display": 2},
            Step("click", "none", x=5, y=6, display=2),
        ),
    ],
)
def test_type_with_a_target_clicks_it_first(target, click):
    typed = Step("type", "send", text="회의록")
    assert _batch({"action": "type", "effect": "send", "text": "회의록", **target}) == (
        click,
        typed,
    )


def test_type_on_the_control_just_clicked_does_not_click_it_again():
    """A second click would wait for a new picture, and the text with it."""
    click = {"action": "click", "mark": 7, "x": 1, "y": 2}
    typed = {"action": "type", "text": "회의록", "mark": 7}
    steps = _batch(click, typed)
    assert steps == (Step("click", "none", mark=7), Step("type", "none", text="회의록"))
    assert cut_for_fresh_look(steps) == (steps, 0)
    # Another control, or something in between, and it is clicked.
    assert len(_batch(click, {**typed, "mark": 8})) == 3
    # A name the click did not have is not lost: it is judged like that of any click.
    (_, named, _) = _batch(click, {**typed, "name": "삭제"})
    assert asks_first(named, None)
    assert len(_batch({**click, "name": "제목"}, {**typed, "name": "제목"})) == 2
    assert len(_batch(click, {"action": "press", "text": "tab"}, typed)) == 4


def test_type_at_the_point_the_click_before_it_gave_does_not_click_it_again():
    """The point beside a number is dropped from the click, and need not be on the control:
    in run 4 it was in 1 of 5. Whether the text can go to that control is for
    `same_control` to say, which is told that the point is the same."""
    at = {"x": 80, "y": 140, "display": 3}
    typed = {"action": "type", "text": "회의록", **at}

    def count(click, text, same=lambda click, target, same_point: same_point):
        steps = [{"effect": "none", **step} for step in (click, text)]
        return len(parse_batch({"steps": steps}, same))

    for target in ({"mark": 144}, {"name": "제목"}):
        clicked = {"action": "click", **target, **at}
        assert count(clicked, typed) == 2
        assert count(clicked, typed, lambda *_: False) == 3
    clicked = {"action": "click", "mark": 144, **at}
    assert count(clicked, {**typed, "x": 81}) == 3
    assert count(clicked, {**typed, "display": 2}) == 3
    assert count(clicked, {**typed, "name": "삭제"}) == 3
    assert count({**clicked, "action": "right_click"}, typed) == 3
    main = {"action": "click", "mark": 144, "x": 80, "y": 140}
    assert count(main, {**typed, "display": 1}) == 2
    # A click on nothing but that point needs no look to say so.
    bare = {"action": "click", "x": 80, "y": 140}
    assert count(bare, {**typed, "display": 1}, lambda *_: False) == 2


def test_a_target_of_type_is_checked_like_that_of_a_click():
    for wrong in ({"mark": 0}, {"name": " "}, {"x": 1}, {"x": 1, "y": 1001}):
        assert "step 1" in _rejected(action="type", text="x", **wrong)


def test_a_target_of_type_named_like_delete_asks():
    assert asks_first(_batch({"action": "type", "text": "x", "name": "삭제"})[0], None)


@pytest.mark.parametrize("action", ["type", "press"])
def test_a_display_without_a_target_changes_nothing(action):
    """The model puts the display of the click before it on these too."""
    step = {"action": action, "text": "a"}
    assert _batch({**step, "display": 2}) == _batch(step)


def test_the_same_display_on_every_step_is_one_batch():
    steps = _batch(
        {"action": "click", "mark": 108, "x": 835, "y": 153, "display": 1},
        {"action": "type", "text": "회의록", "display": 1},
        {"action": "click", "mark": 111, "x": 905, "y": 207, "display": 1},
    )
    assert cut_for_fresh_look(steps) == (steps[:2], 1)


def test_a_flat_step_is_a_batch_of_one():
    assert parse_batch({"action": "click", "effect": "none", "mark": 7})[0].mark == 7
    with pytest.raises(PlanError):
        parse_batch({"action": "click", "mark": 7})  # as strict as any other step
    with pytest.raises(PlanError):
        parse_batch({"steps": [{"action": "wait", "effect": "none"}], "action": "wait"})


def test_move_needs_a_point():
    _rejected(action="move")
    _rejected(action="move", x=5)
    assert _one(action="move", x=5, y=6) == Step("move", "none", x=5, y=6)


@pytest.mark.parametrize("dy", [3001, -3001, 0.5, False, None])
def test_scroll_dy_is_an_integer_within_3000(dy):
    _rejected(action="scroll", dy=dy)


def test_scroll_takes_the_whole_range_and_needs_dy():
    assert _one(action="scroll", dy=-3000).dy == -3000
    assert _one(action="scroll", dy=3000).dy == 3000
    _rejected(action="scroll")


def test_type_text_is_1_to_5000_chars():
    _rejected(action="type")
    _rejected(action="type", text="")
    _rejected(action="type", text="a" * 5001)
    _rejected(action="type", text=7)
    assert _one(action="type", text="가" * 5000).text == "가" * 5000
    assert _one(action="type", text="  줄\n").text == "  줄\n"


@pytest.mark.parametrize("action", ["label", "box", "line", "copy_region", "record"])
def test_marks_and_capture_actions_are_unknown_in_phase_1(action):
    assert "unknown action" in _rejected(action=action)


def test_open_needs_text():
    _rejected(action="open")
    _rejected(action="open", text="")
    _rejected(action="open", text="  ")
    _rejected(action="open", name="메모")
    assert _one(action="open", text="메모").text == "메모"
    assert describe(_one(action="open", text="메모")) == 'open "메모"'


def test_press_needs_a_chord_that_parses():
    _rejected(action="press")
    assert "step 1" in _rejected(action="press", text="cmd+a+b")
    assert _one(action="press", text="cmd+s").text == "cmd+s"


@pytest.mark.parametrize(
    "step",
    [
        {"action": "wait", "button": "left"},
        {"action": "press", "text": "enter", "mark": 3},
        {"action": "scroll", "dy": 1, "mark": 3},
        {"action": "open", "text": "메모", "name": "메모"},
        {"action": "click", "name": "저장", "button": "left"},
        {"action": "click", "name": "저장", "text": "저장"},
        {"action": "click", "mark": 3, "text": "저장", "dy": 1},
    ],
)
def test_a_field_the_action_does_not_take_is_rejected(step):
    _rejected(**step)


@pytest.mark.parametrize("action", ["click", "double_click", "right_click"])
@pytest.mark.parametrize("at", [{"mark": 3}, {"x": 1, "y": 2}, {}])
def test_the_text_of_a_click_is_the_name_of_its_control(action, at):
    """8 of 76 live sessions put it there, and the call was refused."""
    assert _one(action=action, text="저장", **at) == _one(action=action, name="저장", **at)
    _rejected(action=action, text=" ", x=1, y=2)


def test_chord_aliases():
    assert parse_chord("cmd+shift+t") == Chord(("primary", "shift"), "t")
    assert parse_chord("Esc") == Chord((), "escape")
    assert parse_chord("Option + Return") == Chord(("alt",), "enter")
    assert parse_chord("command+Page Down") == Chord(("primary",), "pagedown")
    assert parse_chord("ctrl+arrowleft") == Chord(("ctrl",), "left")
    assert parse_chord("F12") == Chord((), "f12")
    assert parse_chord("cmd+,") == Chord(("primary",), ",")
    assert parse_chord("cmd+=") == Chord(("primary",), "=")
    assert parse_chord("cmd+-") == Chord(("primary",), "-")


@pytest.mark.parametrize("key", [",", ".", "/", ";", "'", "[", "]", "\\", "-", "=", "`"])
def test_punctuation_keys_parse(key):
    assert parse_chord(f"cmd+{key}") == Chord(("primary",), key)


@pytest.mark.parametrize(
    "text",
    [
        "cmd+a+b",
        "cmd+",
        "cmd++",
        "",
        "+a",
        "cmd",
        "a+cmd",
        "cmd+primary+a",
        "f13",
        "hello",
        "primary+한",
    ],
)
def test_chord_takes_exactly_one_key(text):
    with pytest.raises(PlanError):
        parse_chord(text)


def _steps(*actions: str) -> tuple[Step, ...]:
    return tuple(Step(action, "none") for action in actions)


def test_a_click_after_an_input_waits_for_a_fresh_look():
    steps = parse_batch(
        {
            "steps": [
                {"action": "click", "effect": "none", "name": "파일"},
                {"action": "click", "effect": "none", "name": "저장"},
                {"action": "type", "effect": "none", "text": "x"},
            ]
        }
    )
    assert cut_for_fresh_look(steps) == (steps[:1], 2)


@pytest.mark.parametrize(
    "before", ["click", "double_click", "right_click", "type", "press", "scroll", "open"]
)
@pytest.mark.parametrize("click", ["click", "double_click", "right_click"])
def test_every_input_makes_a_later_click_stale(before, click):
    steps = _steps(before, "wait", click)
    assert cut_for_fresh_look(steps) == (steps[:2], 1)


def test_wait_and_move_do_not_force_a_fresh_look():
    steps = _steps("move", "wait", "click")
    assert cut_for_fresh_look(steps) == (steps, 0)


def test_type_then_press_is_not_cut():
    steps = _steps("click", "type", "press")
    assert cut_for_fresh_look(steps) == (steps, 0)


ASKING_EFFECTS = ["pay", "delete"]
QUIET_EFFECTS = ["none", "send", "move", "run", "agree"]


@pytest.mark.parametrize("effect", ASKING_EFFECTS)
def test_pay_and_delete_ask_first(effect):
    assert asks_first(Step("click", effect, name="x"), "확인") is True
    assert asks_first(Step("press", effect, text="enter"), None) is True


@pytest.mark.parametrize("effect", QUIET_EFFECTS)
def test_other_effects_do_not_ask(effect):
    assert asks_first(Step("click", effect, name="확인"), "확인") is False


def test_the_effects_are_covered_by_the_two_lists():
    assert sorted(ASKING_EFFECTS + QUIET_EFFECTS) == sorted(EFFECTS)


@pytest.mark.parametrize(
    "name",
    [
        "삭제",
        "휴지통으로 이동",
        "결제하기",
        "Delete",
        "Move to Trash",
        "Buy now",
        "지우기",
        "바로 구매",
        "주문 확정",
        "항목 제거",
        "Remove",
        "Pay $12",
        "Purchase",
        "Place order",
        "DELETE항목",
        "삭제 취소",
        unicodedata.normalize("NFD", "삭제"),
        "비우기",
        "휴지통 비우기",
        "비워 두기",
        "Empty Bin",
        "Empty",
        "Emptying",
        "Move to Bin",
        "Bin",
        "Deleting",
        "Deleted",
        "Removing",
        "Removed",
        "Erase",
        "Erasing",
        "Discard",
        "Discarded",
        "Undelete",
        "지움",
        "지웠음",
        "지울 항목",
        "지우기",
        "제거",
        "영구 삭제",
        "송금",
        "이체하기",
        "납부",
        "구매",
        "주문하기",
        "Checkout",
        "Pay",
        "Paying",
        "Payments",
        "Purchasing",
        "Ordered",
    ],
)
def test_a_control_named_like_delete_or_pay_asks_whatever_the_effect(name):
    assert asks_first(Step("click", "none", name="x"), name) is True


def test_the_requested_name_is_judged_when_no_control_was_resolved():
    assert asks_first(Step("click", "none", name="삭제"), None) is True
    assert asks_first(Step("click", "none", x=1, y=1), None) is False


@pytest.mark.parametrize(
    "chord",
    [
        "cmd+backspace",
        "cmd+delete",
        "cmd+shift+backspace",
        "shift+cmd+backspace",
        "cmd+option+backspace",
        "cmd+option+shift+backspace",
        "cmd+option+delete",
        "ctrl+cmd+backspace",
        "win+backspace",
        "meta+shift+delete",
        "shift+delete",
    ],
)
def test_a_deleting_chord_asks(chord):
    assert asks_first(Step("press", "none", text=chord), None) is True


@pytest.mark.parametrize(
    "chord",
    [
        "backspace",
        "delete",
        "alt+backspace",
        "alt+delete",
        "ctrl+backspace",
        "shift+backspace",
        "cmd+s",
        "shift+enter",
        "enter",
    ],
)
def test_editing_chords_do_not_ask(chord):
    assert asks_first(Step("press", "none", text=chord), None) is False


@pytest.mark.parametrize(
    "name",
    [
        "저장",
        "Export",
        "취소",
        "Display",
        "Border",
        "Payload",
        "Binary",
        "Cabin",
        "Robin",
        "Emptiness",
        "Paypal",
        "비밀번호",
    ],
)
def test_ordinary_names_do_not_ask(name):
    assert asks_first(Step("click", "none", name=name), name) is False


@pytest.mark.parametrize("control_name", ["", "확인"])
def test_the_requested_name_is_judged_beside_the_resolved_control(control_name):
    assert asks_first(Step("click", "none", name="삭제"), control_name) is True


def test_the_resolved_control_is_judged_beside_the_requested_name():
    assert asks_first(Step("click", "none", name="확인"), "삭제") is True


@pytest.mark.parametrize("arguments", [None, "steps", [], [{"action": "wait"}], 3])
def test_arguments_that_are_not_an_object_are_a_plan_error(arguments):
    with pytest.raises(PlanError):
        parse_batch(arguments)


@pytest.mark.parametrize("action", ["type", "open"])
def test_text_that_cannot_be_utf8_is_rejected(action):
    assert "step 1" in _rejected(action=action, text="a\ud800b")


def test_describe_escapes_quotes_and_backslashes():
    assert describe(Step("type", "none", text='a "b" \\n')) == 'type "a \\"b\\" \\\\n"'
    assert describe(Step("click", "none", name='x" [delete]')) == 'click "x\\" [delete]"'


def test_describe_truncates_long_text_to_80_chars():
    assert describe(Step("type", "none", text="가" * 80)) == f'type "{"가" * 80}"'
    assert describe(Step("type", "none", text="가" * 5000)) == f'type "{"가" * 79}…"'
    assert describe(Step("click", "delete", name="n" * 200)) == f'click "{"n" * 79}…" [delete]'


def test_typed_words_are_not_a_control_name():
    assert asks_first(Step("type", "none", text="삭제해 줘"), None) is False


def test_describe_is_one_line_that_says_what_and_where():
    assert describe(Step("click", "delete", name="삭제", x=630, y=700)) == (
        'click "삭제" at (630, 700) [delete]'
    )
    assert describe(Step("click", "pay", mark=12)) == "click #12 [pay]"
    assert describe(Step("move", "none", x=1, y=2, display=3)) == "move at (1, 2) on display 3"
    assert describe(Step("scroll", "none", dy=-200)) == "scroll dy=-200"
    assert describe(Step("wait", "none")) == "wait"
    typed = describe(Step("type", "none", text="첫 줄\n둘째 줄\u2028끝"))
    assert typed == 'type "첫 줄\\n둘째 줄\\n끝"'
    assert len(typed.splitlines()) == 1


def test_the_schema_says_what_the_parser_accepts():
    schema = desktop_parameters()
    assert schema["required"] == ["steps"]
    steps = schema["properties"]["steps"]
    assert (steps["type"], steps["minItems"], steps["maxItems"]) == ("array", 1, 8)
    item = steps["items"]
    assert item["required"] == ["action", "effect"]
    assert item["properties"]["action"]["enum"] == list(ACTIONS)
    assert item["properties"]["effect"]["enum"] == list(EFFECTS)
    assert set(item["properties"]) == {
        *("action", "effect", "mark", "name", "x", "y", "display", "dy", "text")
    }
    assert not is_flat_schema(schema), "nested: Task 6 admits it to voice by name"


def test_confirmed_is_an_optional_flag_beside_the_steps_and_no_business_of_the_parser():
    schema = desktop_parameters()
    assert set(schema["properties"]) == {"steps", "confirmed"}
    assert schema["properties"]["confirmed"]["type"] == "boolean"
    assert "confirmed" in gemini_schema(schema)["properties"]
    step = {"action": "wait", "effect": "none"}
    for arguments in ({"steps": [step], "confirmed": True}, {**step, "confirmed": True}):
        with pytest.raises(PlanError):
            parse_batch(arguments)


def test_mark_and_display_are_in_the_schema():
    fields = gemini_schema(desktop_parameters())["properties"]["steps"]["items"]["properties"]
    mark, display = fields["mark"], fields["display"]
    assert (mark["type"], mark["minimum"]) == ("integer", 1)
    assert (display["type"], display["minimum"], display["maximum"]) == ("integer", 1, 8)


def test_the_tool_is_named_once():
    assert DESKTOP_TOOL_NAME == "desktop"

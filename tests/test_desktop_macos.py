"""The macOS driver's pure parts. Nothing here touches accessibility, the pointer or the
keyboard; what only a real window can show is `evals/desktop_driver_live.py`."""

from __future__ import annotations

import pytest

from daemon.desktop.driver import Control
from daemon.desktop.macos import (
    control_from,
    control_kind,
    control_name,
    key_code,
    layout_key_code,
    typing_chunks,
)
from daemon.desktop.plan import KEYS


def _units(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def test_typing_chunks_never_split_a_grapheme():
    text = "안녕하세요 👍🏽 한글 조합 테스트" * 4
    chunks = typing_chunks(text)
    assert "".join(chunks) == text
    assert all(_units(c) <= 20 for c in chunks)
    assert not any(c.startswith("\U0001f3fd") for c in chunks)  # a skin-tone modifier never leads


@pytest.mark.parametrize(
    "grapheme",
    [
        "\u1112\u1161\u11ab",  # 한, decomposed
        "e\u0301",
        "👨\u200d👩\u200d👧",
        "🇰🇷",
        "❤\ufe0f",
        "\r\n",
    ],
)
def test_a_grapheme_stays_whole_wherever_the_cut_falls(grapheme):
    for lead in range(20):
        chunks = typing_chunks("a" * lead + grapheme * 9)
        assert "".join(chunks) == "a" * lead + grapheme * 9
        assert all(_units(c) <= 20 for c in chunks)
        assert all(c.lstrip("a").replace(grapheme, "") == "" for c in chunks)


def test_neighbouring_flags_are_cut_between_pairs():
    assert typing_chunks("🇰🇷" * 6) == ["🇰🇷" * 5, "🇰🇷"]


def test_a_single_grapheme_longer_than_the_limit_is_its_own_chunk():
    long = "e" + "\u0301" * 30
    assert typing_chunks("ab" + long + "cd") == ["ab", long, "cd"]


def test_nothing_to_type_is_no_chunks():
    assert typing_chunks("") == []


def test_key_codes_for_the_named_keys():
    named = {"enter": 36, "escape": 53, "tab": 48, "space": 49, "backspace": 51, "delete": 117}
    assert {key: key_code(key) for key in named} == named


def test_every_key_the_plan_accepts_has_its_own_code():
    assert len({key_code(key) for key in KEYS}) == len(KEYS)


def test_an_unknown_key_is_a_lookup_error():
    with pytest.raises(LookupError):
        key_code("hyper")


def test_a_letter_is_the_key_that_types_it_on_this_layout():
    dvorak = {8: "j", 34: "c"}  # the QWERTY c key types j; c is on the QWERTY i key
    assert layout_key_code("c", [dvorak]) == 34


def test_a_layout_that_types_no_latin_is_asked_with_command_and_then_ansi():
    hangul = {8: "ㅊ"}
    assert layout_key_code("c", [hangul, {8: "c"}]) == 8
    assert layout_key_code("c", [hangul]) == key_code("c")
    assert layout_key_code("c", []) == key_code("c")


def test_a_named_key_ignores_the_layout():
    assert layout_key_code("enter", [{0: "enter"}]) == 36


@pytest.mark.parametrize(
    ("role", "subrole", "kind"),
    [
        ("AXButton", None, "button"),
        ("AXLink", None, "link"),
        ("AXCheckBox", None, "checkbox"),
        ("AXCheckBox", "AXSwitch", "switch"),
        ("AXRadioButton", None, "radio"),
        ("AXRadioButton", "AXTabButton", "tab"),
        ("AXMenuItem", None, "menuitem"),
        ("AXTextField", None, None),
        ("AXTextField", "AXSecureTextField", None),
        ("AXGroup", None, None),
    ],
)
def test_which_elements_are_controls(role, subrole, kind):
    assert control_kind(role, subrole) == kind


def test_a_control_is_named_by_its_title_else_its_description():
    assert control_name("저장", "문서를 저장합니다") == "저장"
    assert control_name("  ", "닫기") == "닫기"
    assert control_name(None, None) == ""
    assert control_name(object(), "닫기") == "닫기"  # an attribute that failed to read


def test_a_frame_becomes_whole_points():
    assert control_from(3, "button", "저장", (10.4, 20.6), (112.0, 32.0)) == Control(
        ref=3, role="button", name="저장", x=10, y=21, w=112, h=32
    )

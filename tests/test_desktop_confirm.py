"""A held batch waits for the owner's own yes, for a minute, and for nothing looser."""

from __future__ import annotations

import unicodedata

import pytest

from daemon.desktop.confirm import CONFIRM_TTL_SECONDS, Confirmations, is_no, is_yes
from daemon.desktop.plan import Step

DELETE = (Step("click", "delete", name="삭제"),)
PAY = (Step("click", "pay", name="결제"),)


class Clock:
    def __init__(self) -> None:
        self.at = 1000.0

    def __call__(self) -> float:
        return self.at


@pytest.mark.parametrize(
    "said",
    [
        *("응", "웅", "예", "그래", "네", "응, 지워", "yes", "Yeah do it", "yep"),
        *("어, 지워", "어 그래", "어어 해 줘", "Sure, go ahead."),
        *("응.", " 네 ", "응 지워 줘", "그래 그래", "그래 지워", "네 해 주세요", "yes, go ahead."),
        *("응응", "네네", "응 삭제해 주세요", "네, 결제해 주세요", "yes please"),
        unicodedata.normalize("NFD", "응 지워"),
    ],
)
def test_yes(said):
    assert is_yes(said)


@pytest.mark.parametrize(
    "said",
    [
        *("아니", "잠깐", "응 아니", "하지 마", "no", "", "그거 말고 다른 거"),
        *("응?", "어？", "지우지 마", "안 지워", "yes but not that one", "...", "어 잠깐"),
        *("어...", "어…", "please", "그래 그만"),
        *("응 하지 마", "네 안 지워"),
        # Each is what is left of a refusal that lost its first syllable: "안 해", "don't".
        *("해", "지워", "해 줘", "지워 줘", "좋아", "돼", "맞아", "오케이", "삭제해 줘"),
        *("결제해 주세요", "진행해 주세요", "do it", "delete it", "go ahead", "ok", "Okay."),
        *("지워 응", "OK, go ahead."),
        # And of "싫어", "됐어" and "not sure".
        *("어", "어.", "어어", "어 어", "sure", "Sure.", "sure, please"),
        # A request, not an answer: its own transcript arrives after the hold it caused.
        "이 파일 지워 줘",
    ],
)
def test_not_yes(said):
    assert not is_yes(said)


@pytest.mark.parametrize(
    "said",
    [
        *("아니", "아니요.", "응 아니", "안 해", "안 지워", "지우지 마", "하지 마", "잠깐"),
        *("그거 말고", "싫어", "그만", "취소해", "no", "Nope", "don't", "yes but not that one"),
        unicodedata.normalize("NFD", "아니"),
    ],
)
def test_a_clear_no(said):
    assert is_no(said) and not is_yes(said)


@pytest.mark.parametrize("said", ["해", "지워", "", "...", "ok", "응", "날씨 어때", "안녕", "know"])
def test_not_a_clear_no(said):
    assert not is_no(said)


def test_a_yes_gives_the_held_steps_once():
    held = Confirmations()
    held.hold(DELETE, "click 삭제")
    assert held.pending().steps == DELETE and held.pending().what == "click 삭제"
    assert held.answer("응") == DELETE
    assert held.pending() is None and held.answer("응") is None


def test_a_hold_expires_after_a_minute():
    now = Clock()
    held = Confirmations(now=now)
    held.hold(DELETE, "")
    now.at += CONFIRM_TTL_SECONDS - 1
    assert held.pending() is not None
    now.at += 2
    assert held.pending() is None
    assert held.answer("응") is None


def test_any_answer_clears_the_hold():
    held = Confirmations()
    held.hold(DELETE, "")
    assert held.answer("아니") is None
    assert held.answer("응") is None


def test_a_new_hold_replaces_the_old_one():
    held = Confirmations()
    held.hold(DELETE, "")
    held.hold(PAY, "")
    assert held.answer("응") == PAY
    assert held.answer("응") is None

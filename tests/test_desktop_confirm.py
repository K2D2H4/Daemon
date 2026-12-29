"""A held batch waits for a minute, one at a time, and judges no words."""

from __future__ import annotations

import daemon.desktop.confirm as confirm
from daemon.desktop.confirm import CONFIRM_TTL_SECONDS, Confirmations
from daemon.desktop.plan import Step

DELETE = (Step("click", "delete", name="삭제"),)
PAY = (Step("click", "pay", name="결제"),)
FRONT = (1, 7)


class Clock:
    def __init__(self) -> None:
        self.at = 1000.0

    def __call__(self) -> float:
        return self.at


def test_a_hold_keeps_the_steps_the_window_and_that_nobody_has_spoken_yet():
    held = Confirmations()
    held.hold(DELETE, "click 삭제", FRONT)
    pending = held.pending()
    assert pending.steps == DELETE and pending.what == "click 삭제"
    assert pending.front == FRONT and pending.spoken_since is False


def test_taking_the_hold_leaves_nothing_held():
    held = Confirmations()
    held.hold(DELETE, "", FRONT)
    assert held.take().steps == DELETE
    assert held.pending() is None and held.take() is None


def test_a_hold_expires_after_a_minute():
    now = Clock()
    held = Confirmations(now=now)
    held.hold(DELETE, "", FRONT)
    now.at += CONFIRM_TTL_SECONDS - 1
    assert held.pending() is not None
    now.at += 2
    assert held.pending() is None
    assert held.take() is None


def test_a_new_hold_replaces_the_old_one():
    held = Confirmations()
    held.hold(DELETE, "", FRONT)
    held.pending().spoken_since = True
    held.hold(PAY, "", FRONT)
    assert held.pending().spoken_since is False, "that was said to another question"
    assert held.take().steps == PAY
    assert held.take() is None


def test_no_word_of_the_owners_is_judged_here():
    assert not hasattr(confirm, "is_yes") and not hasattr(confirm, "is_no")
    assert not hasattr(Confirmations, "answer")

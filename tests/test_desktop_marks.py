"""The numbers on the pictures: never used twice, and only the newest are good."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from daemon.desktop.driver import Control, Display
from daemon.desktop.marks import MAX_MARKS_PER_DISPLAY, Marks, StaleMark, UnknownMark

DISPLAYS = (Display(1, 0, 0, 2560, 1440), Display(2, -2056, 0, 2056, 1329))


def control(x: int = 10, y: int = 10, name: str = "저장", w: int = 40) -> Control:
    return Control(0, "button", name, x, y, w, 20)


def test_numbers_are_never_reused_across_looks():
    marks = Marks()
    first = marks.issue([control(), control(-500)], DISPLAYS)
    second = marks.issue([control()], DISPLAYS)
    assert [mark.number for mark in first] == [1, 2]
    assert [mark.number for mark in second] == [3]
    marks.issue([], DISPLAYS)
    assert marks.issue([control()], DISPLAYS)[0].number == 4


def test_an_old_number_is_stale_and_a_new_one_resolves():
    marks = Marks()
    marks.issue([control(name="취소")], DISPLAYS)
    (new,) = marks.issue([control(name="저장")], DISPLAYS)
    assert marks.resolve(2) is new and new.control.name == "저장"
    with pytest.raises(StaleMark):
        marks.resolve(1)


@pytest.mark.parametrize("number", [2, 0, -1])
def test_a_number_never_issued_is_unknown(number):
    marks = Marks()
    marks.issue([control()], DISPLAYS)
    with pytest.raises(UnknownMark):
        marks.resolve(number)


def test_forty_per_display_in_the_order_given():
    marks = Marks()
    many = [control(-2000 + i, name=f"n{i}") for i in range(50)]
    issued = marks.issue([*many, control(name="저장")], DISPLAYS)
    second = [mark for mark in issued if mark.display == 2]
    assert MAX_MARKS_PER_DISPLAY == 40
    assert [mark.control for mark in second] == many[:40]
    # A full display takes no room, and no number, from another.
    assert [(m.number, m.display, m.control.name) for m in issued[40:]] == [(41, 1, "저장")]


@pytest.mark.parametrize(
    ("x", "display"),
    [(0, 1), (-40, 2), (-21, 2), (-20, 1), (2539, 1), (-2076, 2)],  # 40 wide
)
def test_a_control_belongs_to_the_display_holding_its_centre(x, display):
    (mark,) = Marks().issue([control(x)], DISPLAYS)
    assert mark.display == display


def test_a_control_on_no_display_has_no_number():
    assert Marks().issue([control(2540), control(-2077), control(y=1430)], DISPLAYS) == ()


def test_reset_starts_again_from_one():
    marks = Marks()
    marks.issue([control(), control()], DISPLAYS)
    marks.reset()
    with pytest.raises(UnknownMark):
        marks.resolve(1)
    assert marks.issue([control()], DISPLAYS)[0].number == 1


def test_the_contract_and_the_numbers_import_nothing_from_macos_or_pillow():
    code = (
        "import sys, daemon.desktop.plan, daemon.desktop.marks, daemon.desktop.look;"
        "print([m for m in ('PIL', 'objc', 'Quartz') if m in sys.modules])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        **{"capture_output": True, "text": True, "timeout": 60},
        cwd=Path(__file__).parents[1],
    )
    assert done.stdout.strip() == "[]", done.stderr

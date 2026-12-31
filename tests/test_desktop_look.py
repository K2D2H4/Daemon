"""A look: a numbered still of every display, or nothing when nothing changed. The driver
is a fake; the drawing is real."""

from __future__ import annotations

import asyncio
import io
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
from PIL import Image, ImageDraw

from daemon.desktop.driver import Control, Display, Front
from daemon.desktop.look import Look, Looker
from daemon.desktop.marks import Marks, StaleMark, UnknownMark

YELLOW, GREY = (255, 221, 0), (90, 90, 90)
MAIN, LEFT, RIGHT = (
    Display(1, 0, 0, 2560, 1440),
    Display(2, -2056, 0, 2056, 1329),
    Display(3, 2560, 0, 2560, 1440),
)


def picture(display: Display, long_edge: int, colour: tuple[int, int, int]) -> bytes:
    out = io.BytesIO()
    size = long_edge, round(display.h * long_edge / display.w)
    Image.new("RGB", size, colour).save(out, format="BMP")
    return out.getvalue()


class FakeDriver:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.on: dict[str, Callable[[], None]] = {}
        self.screens = (MAIN, LEFT, RIGHT)
        self.colour = GREY
        self.found = [
            Control(0, "button", "저장", 1000, 700, 80, 30, pid=1, window=1),
            Control(1, "button", "취소", -1000, 600, 80, 30, pid=2, window=2),
        ]
        self.limits: list[float] = []
        self.closed = 0

    def _record(self, method: str) -> None:
        self.calls.append(method)
        if method in self.on:
            self.on[method]()

    def displays(self) -> tuple[Display, ...]:
        self._record("displays")
        return self.screens

    def capture(self, long_edge: int) -> tuple[bytes, ...]:
        self._record("capture")
        return tuple(picture(display, long_edge, self.colour) for display in self.screens)

    def visible_controls(self, *, limit_seconds: float) -> list[Control]:
        self._record("visible_controls")
        self.limits.append(limit_seconds)
        return list(self.found)

    def close(self) -> None:
        self.closed += 1


def looker(driver: FakeDriver, marks: Marks | None = None, **settings: Any) -> Looker:
    settings = {"long_edge": 1024, **settings}
    return Looker(driver, marks if marks is not None else Marks(), **settings)


def pixels(jpeg: bytes) -> Any:
    image = Image.open(io.BytesIO(jpeg))
    assert image.format == "JPEG"
    return image.convert("RGB")


def yellow_box(image: Any) -> tuple[int, int, int, int] | None:
    """Around everything as yellow as a tag, the black-and-yellow label aside."""
    mask = Image.new("1", image.size)
    for y in range(60, image.height):
        for x in range(image.width):
            r, g, b = image.getpixel((x, y))
            if r > 190 and g > 160 and b < 120:
                mask.putpixel((x, y), 1)
    return mask.getbbox()


@pytest.fixture
async def stuck():
    release = threading.Event()
    yield release
    release.set()


async def test_a_look_has_one_picture_per_display_and_a_note_in_order():
    look = await looker(FakeDriver()).look()
    assert isinstance(look, Look)
    assert [pixels(jpeg).size for jpeg in look.pictures] == [(1024, 576), (1024, 662), (1024, 576)]
    assert look.note == (
        "Display 1 of 3 (main, in the middle), display 2 of 3 (on the left), display 3 of 3 "
        "(on the right), in that order."
    )


async def note_of(*screens: Display) -> str:
    driver = FakeDriver()
    driver.screens = screens
    driver.found = []
    look = await looker(driver).look()
    assert look is not None
    return look.note


async def test_the_note_says_which_display_is_the_laptops_own_and_where_each_stands():
    """The owner's three: the main one is an external in the middle, the laptop is left of it."""
    assert await note_of(MAIN, replace(LEFT, builtin=True), RIGHT) == (
        "Display 1 of 3 (main, in the middle), display 2 of 3 (the laptop's built-in screen, on "
        "the left), display 3 of 3 (on the right), in that order."
    )


async def test_the_note_of_two_displays_beside_or_over_each_other():
    assert await note_of(replace(MAIN, builtin=True), Display(2, 2560, 0, 1920, 1080)) == (
        "Display 1 of 2 (main, the laptop's built-in screen, on the left), display 2 of 2 (on "
        "the right), in that order."
    )
    assert await note_of(MAIN, Display(2, 300, -1080, 1920, 1080)) == (
        "Display 1 of 2 (main, below), display 2 of 2 (above), in that order."
    )


async def test_the_note_of_one_display_says_nothing_more():
    assert await note_of(replace(MAIN, builtin=True)) == "Display 1 of 1 (main), in that order."


async def test_a_display_that_is_neither_beside_nor_between_the_others_gets_no_place():
    # Two side by side and one over both of them.
    over = Display(3, 1000, -1080, 1920, 1080)
    assert await note_of(MAIN, Display(2, 2560, 0, 1920, 1080), over) == (
        "Display 1 of 3 (main), display 2 of 3, display 3 of 3 (above), in that order."
    )


async def test_no_number_is_drawn_on_what_can_be_pressed():
    """The model points by itself, as Opensky has it: the pictures show the screen and the
    label of the display, and nothing else."""
    for long_edge in (1024, 2048):
        look = await looker(FakeDriver(), long_edge=long_edge).look()
        assert [yellow_box(pixels(jpeg)) for jpeg in look.pictures] == [None, None, None]
        assert len(look.seen.controls) == len(FakeDriver().found)  # read all the same


async def test_every_picture_carries_its_displays_label():
    look = await looker(FakeDriver()).look()
    for jpeg in look.pictures:
        assert max(pixels(jpeg).getpixel((2, 2))) < 40  # black, on a grey screen


async def test_an_unchanged_screen_gives_no_look_and_keeps_the_numbers_live():
    driver, marks = FakeDriver(), Marks()
    look = looker(driver, marks)
    assert await look.look() is not None
    assert await look.look() is None
    assert marks.resolve(1).control.name == "저장"
    # Listing again would end what the live numbers stand for.
    assert driver.calls.count("visible_controls") == 1


async def test_a_changed_screen_gives_new_numbers():
    driver, marks = FakeDriver(), Marks()
    look = looker(driver, marks)
    await look.look()
    driver.colour = (91, 90, 90)  # in every picture, by one step of one channel
    assert await look.look() is not None
    assert marks.resolve(3).control.name == "저장"
    with pytest.raises(StaleMark):
        marks.resolve(1)


async def test_force_gives_a_look_even_when_nothing_changed():
    driver, marks = FakeDriver(), Marks()
    look = looker(driver, marks)
    await look.look()
    assert await look.look(force=True) is not None
    assert marks.resolve(3) and driver.calls.count("visible_controls") == 2


async def test_a_look_says_which_window_was_in_front_and_is_not_lost_when_the_mac_does_not():
    class Fronted(FakeDriver):
        window: Front | None = Front(pid=4, app="Notes", window=9)

        def front(self) -> Front:
            if self.window is None:
                raise OSError("no answer")
            return self.window

    driver = Fronted()
    look = await looker(driver).look()
    assert look is not None and look.front == (4, 9)
    driver.window = None
    look = await looker(driver).look()
    assert look is not None and look.front is None and look.pictures
    # A driver that cannot say at all.
    look = await looker(FakeDriver()).look()
    assert look is not None and look.front is None


async def test_a_new_voice_session_gets_its_pictures_though_nothing_changed():
    driver, marks = FakeDriver(), Marks()
    look = looker(driver, marks)
    await look.look()
    marks.reset()
    assert await look.look() is not None
    assert marks.resolve(1)


async def test_a_session_that_begins_during_a_look_keeps_its_first_numbers():
    driver, marks = FakeDriver(), Marks()
    look = looker(driver, marks)
    driver.on["visible_controls"] = marks.reset
    assert await look.look() is None
    del driver.on["visible_controls"]
    assert await look.look() is not None
    assert marks.resolve(1)


async def test_controls_still_on_their_way_are_looked_for_again():
    driver, marks = FakeDriver(), Marks()
    look = looker(driver, marks)
    driver.controls_coming = True
    await look.look()
    driver.controls_coming = False
    assert await look.look() is not None
    assert await look.look() is None


async def test_the_windows_that_were_not_all_listed_are_kept_with_what_was_seen():
    driver, marks = FakeDriver(), Marks()
    look = looker(driver, marks)
    await look.look()
    assert marks.seen.unread == frozenset()
    driver.windows_unread = frozenset({(1, 7)})
    await look.look(force=True)
    assert marks.seen.unread == {(1, 7)}


async def test_the_listing_gets_the_time_it_was_given():
    driver = FakeDriver()
    await looker(driver, list_seconds=0.2).look()
    await looker(driver).look()
    assert driver.limits == [0.2, 0.35]


async def test_a_capture_that_hangs_gives_no_look_within_the_timeout(stuck):
    driver, marks = FakeDriver(), Marks()
    driver.on["capture"] = lambda: stuck.wait(10)
    look = looker(driver, marks, timeout=0.1)
    started = time.monotonic()
    assert await look.look() is None
    assert await look.look() is None  # nor is a second one asked for on top of it
    assert time.monotonic() - started < 1
    assert driver.calls == ["displays", "capture"]
    stuck.set()
    await asyncio.sleep(0.05)
    del driver.on["capture"]
    assert await looker(driver, marks).look() is not None


async def test_a_listing_that_hangs_issues_no_numbers_when_it_comes_back(stuck):
    driver, marks = FakeDriver(), Marks()
    look = looker(driver, marks, timeout=0.3)
    await look.look()
    driver.colour = (0, 0, 0)
    driver.on["visible_controls"] = lambda: stuck.wait(10)
    assert await look.look() is None
    stuck.set()
    await asyncio.sleep(0.05)
    assert marks.resolve(1)
    del driver.on["visible_controls"]
    driver.colour = GREY  # as the last look returned, but that listing is gone
    assert await look.look() is not None


async def test_two_looks_at_once_are_one_after_the_other():
    driver = FakeDriver()
    look = looker(driver)
    first, second = await asyncio.gather(look.look(), look.look())
    assert first is not None and second is None


async def test_a_mac_that_will_not_be_captured_gives_no_look():
    driver = FakeDriver()

    def refused() -> None:
        raise OSError("not allowed")

    driver.on["capture"] = refused
    assert await looker(driver).look() is None


async def test_a_display_that_comes_between_the_count_and_the_capture_gives_no_look():
    driver = FakeDriver()

    def unplugged() -> None:
        driver.screens = (MAIN,)

    driver.on["capture"] = unplugged
    assert await looker(driver).look() is None


async def test_after_a_reset_the_same_screens_are_numbered_from_1_again():
    driver, marks = FakeDriver(), Marks()
    look = looker(driver, marks)
    await look.look()
    assert await look.look() is None
    look.reset()
    assert await look.look() is not None
    assert marks.resolve(1).number == 1
    with pytest.raises(UnknownMark):
        marks.resolve(3)


async def test_a_closed_looker_ends_the_drivers_threads_too_and_gives_no_look():
    driver = FakeDriver()
    look = looker(driver)
    await look.look()
    look.close()
    assert driver.closed == 1
    assert await look.look() is None


# --- waiting for the screen to come to rest -----------------------------------


class Moving(FakeDriver):
    """Display `where` shows `frames` one after the other, one a capture, and then stays."""

    def __init__(self, *frames: tuple[int, int, int], where: int = 1) -> None:
        super().__init__()
        self.frames, self.where = list(frames), where
        self.now = GREY
        self.asked: list[int] = []

    def capture(self, long_edge: int) -> tuple[bytes, ...]:
        self._record("capture")
        return tuple(self._shot(display.index, long_edge) for display in self.screens)

    def capture_one(self, display: int, long_edge: int) -> bytes:
        self.asked.append(display)
        return self._shot(display, long_edge)

    def _shot(self, display: int, long_edge: int) -> bytes:
        colour = GREY
        if display == self.where:
            if self.frames:
                self.now = self.frames.pop(0)
            colour = self.now
        return picture(self.screens[display - 1], long_edge, colour)


def reds(count: int) -> list[tuple[int, int, int]]:
    return [(20 + i * 10, 0, 0) for i in range(count)]


async def settled(driver: Any, display: int | None = 1, ceiling: float = 1.2, **more: Any):
    """(did it come to rest, how long that took), after a look."""
    it = looker(driver, long_edge=256, **more)
    await it.look()
    began = asyncio.get_running_loop().time()
    rest = await it.settle(display, ceiling)
    return rest, asyncio.get_running_loop().time() - began


@pytest.mark.parametrize("colours", [(), (GREY, (200, 0, 0))], ids=["unchanged", "changed"])
async def test_a_calm_screen_gets_the_wait_it_always_had(colours):
    """An answer that is late would otherwise be missed more often than before; and what has
    changed at once may be the highlight of what was pressed."""
    driver = Moving(*colours)
    rest, took = await settled(driver)
    assert rest and 0.34 <= took < 0.42
    assert driver.asked == [1, 1]


async def test_the_look_waits_until_two_pictures_in_a_row_are_alike():
    driver = Moving(GREY, *reds(4))
    rest, took = await settled(driver)
    assert rest and len(driver.asked) == 5 and 0.54 <= took < 0.75


async def test_a_screen_that_never_rests_is_looked_at_when_the_time_is_up():
    rest, took = await settled(Moving(GREY, *reds(20)), ceiling=0.6)
    assert not rest and 0.45 <= took < 0.72


@pytest.mark.parametrize("spoke_at", [0.1, 0.4])
async def test_the_wait_ends_when_the_owner_speaks(spoke_at):
    """Nor is a screen said to be changing that has been captured once at most."""
    it = looker(Moving(GREY, *reds(20)), long_edge=256)
    await it.look()
    clock = asyncio.get_running_loop().time
    began = clock()
    rest = await it.settle(1, 1.2, should_stop=lambda: clock() - began > spoke_at)
    assert spoke_at <= clock() - began < spoke_at + 0.2
    assert rest is (spoke_at == 0.1)


async def test_a_video_on_another_display_does_not_hold_the_look_back():
    driver = Moving(*reds(20), where=3)
    rest, took = await settled(driver, display=1)
    assert rest and took < 0.42 and set(driver.asked) == {1}


async def test_with_no_one_display_to_watch_all_are():
    rest, _ = await settled(Moving(*reds(20), where=3), display=None, ceiling=0.5)
    assert not rest


async def test_a_driver_that_captures_only_all_of_them_is_enough():
    rest, took = await settled(FakeDriver())
    assert rest and took < 0.45


async def test_a_spinner_is_rest():
    """It never stops, and is a few hundred of a display's pixels."""

    class Spinner(FakeDriver):
        turn = 0

        def capture(self, long_edge: int) -> tuple[bytes, ...]:
            self.turn += 1
            image = Image.new("RGB", (1536, 864), GREY)
            image.paste((255, 255, 255 * (self.turn % 2)), (700, 400, 716, 416))
            out = io.BytesIO()
            image.save(out, format="BMP")
            return (out.getvalue(),) * len(self.screens)

    rest, took = await settled(Spinner())
    assert rest and took < 0.5


@pytest.mark.parametrize("width", [1280, 2560])
async def test_a_caret_that_blinks_where_a_text_was_typed_is_rest(width):
    """At its worst: another at every poll, on a small display as on a large one."""

    class Typed(FakeDriver):
        polls = 0

        def capture_one(self, display: int, long_edge: int) -> bytes:
            self.polls += 1
            image = Image.new("RGB", (long_edge, long_edge * 9 // 16), GREY)
            if self.polls % 2:
                scale = long_edge / width
                box = [400 * scale, 300 * scale, 402 * scale, 320 * scale]
                ImageDraw.Draw(image).rectangle(box, fill=(0, 0, 0))
            out = io.BytesIO()
            image.save(out, format="BMP")
            return out.getvalue()

    driver = Typed()
    it = looker(driver, long_edge=1536)
    await it.look()
    began = asyncio.get_running_loop().time()
    assert await it.settle(1, 1.0) and driver.polls == 2
    assert asyncio.get_running_loop().time() - began < 0.42


async def test_screens_that_cannot_be_captured_get_the_plain_wait_and_no_claim():
    driver = FakeDriver()
    it = looker(driver)

    def fail() -> None:
        raise OSError("gone")

    driver.on["capture"] = fail
    began = asyncio.get_running_loop().time()
    assert await it.settle(1, 1.2)
    assert 0.34 <= asyncio.get_running_loop().time() - began < 0.6


async def test_a_capture_that_hangs_does_not_hold_the_look_past_its_time():
    driver, over = Moving(), threading.Event()
    it = looker(driver, long_edge=256)
    await it.look()
    driver.capture_one = lambda *_: over.wait(5) and b""
    began = asyncio.get_running_loop().time()
    try:
        assert await it.settle(1, 0.6), "nothing is known of the screen, and nothing said"
        assert 0.55 <= asyncio.get_running_loop().time() - began < 0.75
    finally:
        over.set()


async def test_the_pictures_of_the_newest_look_are_kept_without_their_numbers():
    marks, driver = Marks(), FakeDriver()
    it = looker(driver, marks)
    look = await it.look()
    assert marks.seen.pictures == driver.capture(1024) and look.seen is marks.seen
    driver.colour = (1, 2, 3)
    await it.look()
    assert marks.seen.pictures == driver.capture(1024), "one look, not all of them"
    it.reset()
    assert marks.seen.pictures == ()

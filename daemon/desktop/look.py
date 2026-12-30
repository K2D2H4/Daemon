"""One look at the desktop: a still of every display, with a number on what can be pressed.
docs/superpowers/specs/2026-12-29-desktop-control-design.md §3; how it is drawn is what
`evals/voice_multi_display_spike.py` measured (its `marks` arm)."""

from __future__ import annotations

import asyncio
import io
import logging
import math
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from daemon.desktop.driver import DesktopDriver, Display
from daemon.desktop.marks import Mark, Marks
from daemon.desktop.stills import REST_SHARE, difference, one_picture

log = logging.getLogger(__name__)

_FONT_PATH = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
_JPEG_QUALITY = 85
# In pixels of a picture whose long edge is `_MEASURED_PX`, and larger with a larger one.
_MEASURED_PX = 1024
_MARK_FONT, _MARK_HEIGHT, _LABEL_FONT = 13, 14, 26
_FIRST_POLL, _BETWEEN_POLLS = 0.15, 0.1  # seconds after the last input, and from one to the next
_UNCHANGED = 0.35  # what a screen gets on which nothing has changed: the answer may be late


@dataclass(frozen=True, slots=True)
class Look:
    pictures: tuple[bytes, ...]  # one JPEG per display, the numbers drawn on
    note: str  # which picture is which display


class Looker:
    def __init__(
        self,
        driver: DesktopDriver,
        marks: Marks,
        *,
        long_edge: int,
        list_seconds: float = 0.35,
        timeout: float = 2.0,
    ) -> None:
        self._driver = driver
        self._marks = marks
        self._long_edge = long_edge
        self._list_seconds = list_seconds
        self._timeout = timeout
        # What the last look returned was made from, and `marks.changes` just after it.
        self._last: tuple[tuple[Display, ...], tuple[bytes, ...], int] | None = None
        self._one_at_a_time = asyncio.Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="desktop-look")
        self._abandoned: Future[Any] | None = None  # a call that overran

    def reset(self) -> None:
        """For a new voice session: numbers from 1, and nothing seen yet."""
        self._marks.reset()

    def close(self) -> None:
        """Ends the look's thread and the driver's, without waiting for a call still
        running."""
        self._worker.shutdown(wait=False, cancel_futures=True)
        self._driver.close()

    async def look(self, *, force: bool = False) -> Look | None:
        """None when the screens are what the last look returned showed, whose numbers then
        stay live; `force` looks anyway. Also None, never an exception, when the Mac does
        not give one within `timeout`."""
        try:
            async with asyncio.timeout(self._timeout), self._one_at_a_time:
                return await self._look(force)
        except TimeoutError:
            log.warning("desktop: no look within %.1f s", self._timeout)
        except Exception:
            log.warning("desktop: the look failed", exc_info=True)
        return None

    async def settle(
        self,
        display: int | None,
        ceiling: float,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> bool:
        """Waits, from the last input on, until two pictures in a row of that display (None:
        of all of them) are alike; at most `ceiling` seconds, and no longer once `should_stop`.
        False when it was seen to go on changing until then."""
        clock = asyncio.get_running_loop().time
        began, changing = clock(), False
        try:
            async with asyncio.timeout(ceiling + self._timeout), self._one_at_a_time:
                seen = self._marks.seen.pictures
                before = seen if display is None else seen[display - 1 : display]
                await asyncio.sleep(_FIRST_POLL)
                last, polled = None, began
                while True:
                    await asyncio.sleep(polled + _BETWEEN_POLLS - clock())
                    polled = clock()
                    if polled - began > ceiling or should_stop():
                        return not changing
                    now = await self._call(self._shots, display)
                    changing = last is not None and not await self._call(_at_rest, last, now)
                    if last is not None and not changing:
                        break
                    last = now
                if before and not await self._call(_at_rest, before, now):
                    return True
        except Exception:  # nothing is known of the screen, so nothing is said of it
            log.warning("desktop: could not watch the screen settle", exc_info=True)
        await asyncio.sleep(began + _UNCHANGED - clock())
        return True

    def _shots(self, display: int | None) -> tuple[bytes, ...]:
        if display is None:
            return self._driver.capture(self._long_edge)
        return (one_picture(self._driver, display, self._long_edge),)

    async def _look(self, force: bool) -> Look | None:
        before = self._marks.changes
        displays = await self._call(self._driver.displays)
        pictures = await self._call(self._driver.capture, self._long_edge)
        if len(pictures) != len(displays):
            raise RuntimeError(f"{len(pictures)} pictures of {len(displays)} displays")
        if not force and self._last == (displays, pictures, self._marks.changes):
            return None
        # Compared before the listing, not after: a new one ends the old numbers' controls.
        self._last = None
        controls = await self._call(
            self._driver.visible_controls, limit_seconds=self._list_seconds
        )
        coming = getattr(self._driver, "controls_coming", False)
        unread = getattr(self._driver, "windows_unread", frozenset())
        if self._marks.changes != before:
            return None  # a new session began meanwhile, and 1 is for its own first look
        # Here and not on the thread: a call given up on must not issue numbers later.
        marks = self._marks.issue(controls, displays, unread, pictures)
        changes = self._marks.changes
        drawn = await self._call(_draw_all, pictures, displays, marks)
        if not coming:  # or the controls on their way would wait for the screen to change
            self._last = (displays, pictures, changes)
        return Look(drawn, _note(displays))

    async def _call(self, method: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Off the event loop. One that is still running when the look is given up cannot
        be stopped, and nothing else is asked until it returns."""
        if self._abandoned is not None and not self._abandoned.done():
            raise RuntimeError("an earlier look is still running")
        job = self._worker.submit(method, *args, **kwargs)
        try:
            return await asyncio.wrap_future(job)
        finally:
            if not job.done() and not job.cancel():
                self._abandoned = job


def _at_rest(one: Sequence[bytes], other: Sequence[bytes]) -> bool:
    return len(one) == len(other) and all(
        difference(*each) <= REST_SHARE for each in zip(one, other, strict=True)
    )


def _note(displays: Sequence[Display]) -> str:
    total = len(displays)
    names = [
        f"display {display.index} of {total}{' (main)' if display.index == 1 else ''}"
        for display in displays
    ]
    return f"D{', '.join(names)[1:]}, in that order."


def _draw_all(
    pictures: Sequence[bytes], displays: Sequence[Display], marks: Sequence[Mark]
) -> tuple[bytes, ...]:
    return tuple(
        _draw(picture, display, [mark for mark in marks if mark.display == display.index])
        for picture, display in zip(pictures, displays, strict=True)
    )


def _draw(picture: bytes, display: Display, marks: Sequence[Mark]) -> bytes:
    """The display's label in the top left corner and a yellow tag on every marked
    control with room for one."""
    from PIL import Image, ImageDraw

    image = Image.open(io.BytesIO(picture)).convert("RGB")
    draw = ImageDraw.Draw(image)
    size = max(image.size) / _MEASURED_PX

    label = f"DISPLAY {display.index}{' · MAIN' if display.index == 1 else ''}"
    font = _font(_LABEL_FONT * size)
    right = draw.textlength(label, font=font) + 16 * size
    draw.rectangle((0, 0, right, (_LABEL_FONT + 10) * size), fill=(0, 0, 0))
    draw.text((8 * size, 4 * size), label, font=font, fill=(255, 255, 0))

    scale = image.width / display.w
    font, height = _font(_MARK_FONT * size), round(_MARK_HEIGHT * size)
    for mark in marks:
        text = str(mark.number)
        width = round(draw.textlength(text, font=font)) + round(5 * size)
        spot = _spot(mark, display, scale, size, (width, height))
        if spot is None:
            continue  # too little of it shows, and a number beside it would be another's
        x, y = spot
        draw.rounded_rectangle(
            (x, y, x + width, y + height),
            radius=3 * size,
            fill=(255, 221, 0),
            outline=(0, 0, 0),
        )
        # Centred on the digits' own ink: the font's line box is taller than its digits.
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        at = (x + (width - left - right) / 2, y + (height - top - bottom) / 2)
        draw.text(at, text, font=font, fill=(0, 0, 0))

    out = io.BytesIO()
    image.save(out, format="JPEG", quality=_JPEG_QUALITY)
    return out.getvalue()


def _spot(
    mark: Mark, display: Display, scale: float, size: float, tag: tuple[int, int]
) -> tuple[int, int] | None:
    """The top left of the tag, in pixels: its bottom left meets the control's top left, as
    it was measured, unless part of the tag would then be outside `Control.shown`. Then the
    nearest place against an edge that is inside and still on the control, if any."""
    control = mark.control
    x = max(0, round((control.x - display.x) * scale) - round(5 * size))
    y = max(0, round((control.y - display.y) * scale) - round(10 * size))
    # Pixels, and the drawn rectangle includes its last one.
    across, down = tag[0] + 1, tag[1] + 1
    whole = _in_pixels((control.x, control.y, control.w, control.h), display, scale)
    parts = [_in_pixels(part, display, scale) for part in control.shown]

    def on_it(x: int, y: int) -> float:
        return _shared((x, y, across, down), whole)

    def is_inside(x: int, y: int) -> bool:
        shared = sum(_shared((x, y, across, down), part) for part in parts)
        return shared > across * down - 0.01

    if not parts or is_inside(x, y):
        return x, y
    # Level with where it was, or against an edge of what shows or of the control itself.
    columns, rows = {x}, {y}
    for left, top, w, h in (*parts, whole):
        columns |= {math.ceil(left), math.floor(left + w) - across}
        rows |= {math.ceil(top), math.floor(top + h) - down}
    enough = on_it(x, y) / 2
    places = sorted(
        ((left, top) for left in columns for top in rows if on_it(left, top) >= enough),
        key=lambda place: (place[0] - x) ** 2 + (place[1] - y) ** 2,
    )
    return next((place for place in places if is_inside(*place)), None)


def _in_pixels(frame: Sequence[float], display: Display, scale: float) -> tuple[float, ...]:
    x, y, w, h = frame
    return (x - display.x) * scale, (y - display.y) * scale, w * scale, h * scale


def _shared(one: Sequence[float], other: Sequence[float]) -> float:
    """The area two rectangles have in common."""
    across = min(one[0] + one[2], other[0] + other[2]) - max(one[0], other[0])
    down = min(one[1] + one[3], other[1] + other[3]) - max(one[1], other[1])
    return max(across, 0) * max(down, 0)


def _font(size: float) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.truetype(_FONT_PATH, round(size))
    except OSError:  # not a Mac
        return ImageFont.load_default(round(size))

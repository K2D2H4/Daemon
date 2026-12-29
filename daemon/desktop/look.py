"""One look at the desktop: a still of every display, with a number on what can be pressed.
docs/superpowers/specs/2026-12-29-desktop-control-design.md §3; how it is drawn is what
`evals/voice_multi_display_spike.py` measured (its `marks` arm)."""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from daemon.desktop.driver import DesktopDriver, Display
from daemon.desktop.marks import Mark, Marks

log = logging.getLogger(__name__)

_FONT_PATH = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
_JPEG_QUALITY = 85
# In pixels of a picture whose long edge is `_MEASURED_PX`, and larger with a larger one.
_MEASURED_PX = 1024
_MARK_FONT, _MARK_HEIGHT, _LABEL_FONT = 13, 14, 26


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

    async def _look(self, force: bool) -> Look | None:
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
        # Here and not on the thread: a call given up on must not issue numbers later.
        marks = self._marks.issue(controls, displays)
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
    """The display's label in the top left corner and, on every marked control, a yellow
    tag whose bottom left meets the control's top left."""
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
        x = max(0, round((mark.control.x - display.x) * scale) - round(5 * size))
        y = max(0, round((mark.control.y - display.y) * scale) - round(10 * size))
        text = str(mark.number)
        width = round(draw.textlength(text, font=font)) + round(5 * size)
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


def _font(size: float) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.truetype(_FONT_PATH, round(size))
    except OSError:  # not a Mac
        return ImageFont.load_default(round(size))

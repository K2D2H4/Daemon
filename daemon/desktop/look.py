"""One look at the desktop: a still of every display for the model, and beside them, for the
daemon alone, what can be pressed on them.
docs/superpowers/specs/2026-12-29-desktop-control-design.md §3."""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from daemon.desktop.driver import DesktopDriver, Display
from daemon.desktop.marks import Marks, Seen
from daemon.desktop.stills import REST_SHARE, difference, one_picture, shows_the_same

log = logging.getLogger(__name__)

_FONT_PATH = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
_JPEG_QUALITY = 85
# In pixels of a picture whose long edge is `_MEASURED_PX`, and larger with a larger one.
_MEASURED_PX = 1024
_LABEL_FONT = 26
_FIRST_POLL, _BETWEEN_POLLS = 0.15, 0.1  # seconds after the last input, and from one to the next
_AT_LEAST = 0.35  # a calm screen gets this too: the answer may be late, or a highlight first


@dataclass(frozen=True, slots=True)
class Look:
    # One JPEG per display, its label drawn on. Empty where the screens are as the model
    # has them (`NOTHING_NEW`): then there is nothing to send, and it is given as it is.
    pictures: tuple[bytes, ...]
    note: str  # which picture is which display
    seen: Seen = Seen()  # what it found, and the pictures as they were captured
    front: tuple[int, int] | None = None  # (pid, window) in front as they were; None: not said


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
        """For a new voice session: nothing seen yet."""
        self._marks.reset()

    def close(self) -> None:
        """Ends the look's thread and the driver's, without waiting for a call still
        running."""
        self._worker.shutdown(wait=False, cancel_futures=True)
        self._driver.close()

    async def look(self, *, force: bool = False) -> Look | None:
        """None when the screens are what the last look returned showed, and what it found
        stays what is known; `force` looks anyway. Also None, never an exception, when the Mac does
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
            async with asyncio.timeout(ceiling), self._one_at_a_time:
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
        except TimeoutError:
            log.warning("desktop: a capture outlasted the wait for a calm screen")
        except Exception:  # nothing is known of the screen, so nothing is said of it
            log.warning("desktop: could not watch the screen settle", exc_info=True)
        await asyncio.sleep(began + _AT_LEAST - clock())
        return not changing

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
        # Compared before the listing, not after: a new one replaces what the old one found.
        self._last = None
        front = await self._front()
        controls = await self._call(
            self._driver.visible_controls, limit_seconds=self._list_seconds
        )
        coming = getattr(self._driver, "controls_coming", False)
        unread = getattr(self._driver, "windows_unread", frozenset())
        if self._marks.changes != before:
            return None  # a new session began meanwhile, and 1 is for its own first look
        # Here and not on the thread: a call given up on must not replace what was seen later.
        self._marks.issue(controls, displays, unread, pictures)
        changes, seen = self._marks.changes, self._marks.seen
        drawn = await self._call(_draw_all, pictures, displays)
        if not coming:  # or the controls on their way would wait for the screen to change
            self._last = (displays, pictures, changes)
        return Look(drawn, _note(displays), seen, front)

    async def _front(self) -> tuple[int, int] | None:
        """The window in front as the pictures were taken, for `BatchRunner.front_moved`. A
        look is not lost to it: None when the Mac does not say."""
        try:
            front = await self._call(self._driver.front)
        except Exception:
            log.warning("desktop: could not read what is in front", exc_info=True)
            return None
        return front.pid, front.window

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


NOTHING_NEW = "The screens are as in the last pictures you were given, so no new ones are sent."


def shows_nothing_new(look: Look, theirs: Sequence[bytes]) -> bool:
    """Whether every display shows in `look` what it does in `theirs`: the stills the model
    was last given, one of each display in the same order, as captured. All of them or none:
    with only the display that had changed sent, a press on another was right 12 times in 27
    (daemon/MEASURED.md). False when the two cannot be compared."""
    fresh = look.seen.pictures
    return bool(fresh) and len(theirs) == len(fresh) and all(map(shows_the_same, theirs, fresh))


def _note(displays: Sequence[Display]) -> str:
    """Which picture is which display, and with more than one where each stands and which is
    the laptop's own: asked which screen is which, the model took the laptop's for the main one."""
    total = len(displays)
    names = []
    for display in displays:
        said = ["main"] if display.index == 1 else []
        if total > 1:
            said += ["the laptop's built-in screen"] if display.builtin else []
            said += filter(None, [_place(display, displays)])
        names.append(f"display {display.index} of {total}{f' ({", ".join(said)})' if said else ''}")
    return f"D{', '.join(names)[1:]}, in that order."


def _place(display: Display, displays: Sequence[Display]) -> str:
    """Where it stands among the others, by the frames: beside them, or over or under them.
    "" when it is neither wholly to one side of all the others nor between them."""
    others = [each for each in displays if each is not display]
    for start, size, first, last in (("x", "w", "on the left", "on the right"),
                                     ("y", "h", "above", "below")):
        low, high = getattr(display, start), getattr(display, start) + getattr(display, size)
        before = [getattr(each, start) + getattr(each, size) <= low for each in others]
        after = [getattr(each, start) >= high for each in others]
        if all(after):
            return first
        if all(before):
            return last
        if any(before) and any(after) and all(map(bool.__or__, before, after)):
            return "in the middle"
    return ""


def _draw_all(pictures: Sequence[bytes], displays: Sequence[Display]) -> tuple[bytes, ...]:
    return tuple(map(_draw, pictures, displays))


def _draw(picture: bytes, display: Display) -> bytes:
    """The display's label in the top left corner, and nothing on the controls: a point is a
    share of this picture, and the model finds it by itself."""
    from PIL import Image, ImageDraw

    image = Image.open(io.BytesIO(picture)).convert("RGB")
    draw = ImageDraw.Draw(image)
    size = max(image.size) / _MEASURED_PX

    label = f"DISPLAY {display.index}{' · MAIN' if display.index == 1 else ''}"
    font = _font(_LABEL_FONT * size)
    right = draw.textlength(label, font=font) + 16 * size
    draw.rectangle((0, 0, right, (_LABEL_FONT + 10) * size), fill=(0, 0, 0))
    draw.text((8 * size, 4 * size), label, font=font, fill=(255, 255, 0))

    out = io.BytesIO()
    image.save(out, format="JPEG", quality=_JPEG_QUALITY)
    return out.getvalue()
def _font(size: float) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.truetype(_FONT_PATH, round(size))
    except OSError:  # not a Mac
        return ImageFont.load_default(round(size))

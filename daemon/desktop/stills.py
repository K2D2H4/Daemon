"""How much of one still differs from another of the same display, and of the patch around a
point. Pure code over the pictures `DesktopDriver.capture` gives; every number here is
measured in daemon/MEASURED.md ("Checked clicks")."""

from __future__ import annotations

import io
from typing import Any

from daemon.desktop.driver import DesktopDriver, Display

Frame = tuple[float, float, float, float]  # x, y, w, h

PATCH = (240, 108)
"""Points across and down, as Opensky's guard compares."""
PATCH_SHARE = 0.003
"""More of a patch than this and it is not what the model saw. A blinking caret is less."""
GUARD = (120, 60)
"""Points across and down that are compared before a click where no control is known: what
is under the point and beside it. A list row is 20 points high or more and is all inside when
it has moved under the point; the focus outline of a field over the button that waits is 47
points and more from the point (run 12, 4e2330f: 5 of 16 handed back with 108 down), and
outside."""
GUARD_SHARE = PATCH_SHARE * (PATCH[0] * PATCH[1]) / (GUARD[0] * GUARD[1])
"""As many pixels as `PATCH_SHARE` is of a patch: a blinking caret is still less."""
REST_SHARE = 0.001
"""Less of a display than this between two polls and it is at rest: a spinner in a terminal
never stops, and is a sixth of it."""
_LEVEL = 8  # of 255, in the channel that differs most


def shows_the_same(one: bytes, other: bytes) -> bool:
    """Whether two stills of a display show the same: not one pixel differs by more than
    `_LEVEL`. For leaving a picture out of what the model is sent, where `REST_SHARE` is far
    too much: of a 1536 by 864 still it is 1,327 pixels, and a typed "장보기 목록" is 429 of
    them, one letter 66, a tick in a checkbox 45 (painted and compared, daemon/MEASURED.md).
    A caret that has blinked is 19 and does bring the picture again: no share tells it from
    a letter. 8 ms a display at that size, 21 ms at 2560."""
    return difference(one, other) == 0.0


def one_picture(driver: DesktopDriver, display: int, long_edge: int) -> bytes:
    """Of the display with that index alone where the driver can: half the time."""
    alone = getattr(driver, "capture_one", None)
    if alone is not None:
        return alone(display, long_edge)
    return driver.capture(long_edge)[display - 1]


def long_edge(picture: bytes) -> int:
    from PIL import Image

    return max(Image.open(io.BytesIO(picture)).size)


def patch(point: tuple[int, int]) -> Frame:
    """The area around it."""
    across, down = PATCH
    return point[0] - across / 2, point[1] - down / 2, across, down


def guard(point: tuple[int, int]) -> Frame:
    """The neighbourhood of it that has to be as it was for a click on no known control."""
    across, down = GUARD
    return point[0] - across / 2, point[1] - down / 2, across, down


def difference(
    one: bytes, other: bytes, display: Display | None = None, area: Frame | None = None
) -> float:
    """The share of pixels that differ, 0 to 1; with an area, in points, only of what of it is
    on `display`."""
    if one == other:
        return 0.0
    from PIL import Image, ImageChops

    first, second = (Image.open(io.BytesIO(picture)) for picture in (one, other))
    if first.size != second.size:
        return 1.0
    if display is not None and area is not None:
        box = _box(first, display, area)
        first, second = first.crop(box), second.crop(box)
    red, green, blue = ImageChops.difference(first.convert("RGB"), second.convert("RGB")).split()
    counts = ImageChops.lighter(ImageChops.lighter(red, green), blue).histogram()
    return sum(counts[_LEVEL + 1 :]) / sum(counts)


def _box(image: Any, display: Display, area: Frame) -> tuple[int, int, int, int]:
    scale = image.width / display.w
    x, y, w, h = area
    left, top = x - display.x, y - display.y
    return (
        max(0, round(left * scale)),
        max(0, round(top * scale)),
        min(image.width, round((left + w) * scale)),
        min(image.height, round((top + h) * scale)),
    )

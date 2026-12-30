"""How much of one still differs from another of the same display, and of the patch around a
point. Pure code over the pictures `DesktopDriver.capture` gives; every number here is
measured in daemon/MEASURED.md ("Checked clicks")."""

from __future__ import annotations

import io
from typing import Any

from daemon.desktop.driver import DesktopDriver, Display

PATCH = (240, 108)
"""Points across and down, as Opensky's guard compares."""
PATCH_SHARE = 0.003
"""More of a patch than this and it is not what the model saw. A blinking caret is less."""
REST_SHARE = 0.001
"""Less of a display than this between two polls and it is at rest: a spinner in a terminal
never stops, and is a sixth of it."""
_LEVEL = 8  # of 255, in the channel that differs most


def one_picture(driver: DesktopDriver, display: int, long_edge: int) -> bytes:
    """Of the display with that index alone where the driver can: half the time."""
    alone = getattr(driver, "capture_one", None)
    if alone is not None:
        return alone(display, long_edge)
    return driver.capture(long_edge)[display - 1]


def long_edge(picture: bytes) -> int:
    from PIL import Image

    return max(Image.open(io.BytesIO(picture)).size)


def difference(
    one: bytes, other: bytes, display: Display | None = None, point: tuple[int, int] | None = None
) -> float:
    """The share of pixels that differ, 0 to 1; with a point, in points on `display`, only of
    the patch around it."""
    if one == other:
        return 0.0
    from PIL import Image, ImageChops

    first, second = (Image.open(io.BytesIO(picture)) for picture in (one, other))
    if first.size != second.size:
        return 1.0
    if display is not None and point is not None:
        box = _patch(first, display, point)
        first, second = first.crop(box), second.crop(box)
    red, green, blue = ImageChops.difference(first.convert("RGB"), second.convert("RGB")).split()
    counts = ImageChops.lighter(ImageChops.lighter(red, green), blue).histogram()
    return sum(counts[_LEVEL + 1 :]) / sum(counts)


def _patch(image: Any, display: Display, point: tuple[int, int]) -> tuple[int, int, int, int]:
    scale = image.width / display.w
    x, y = (point[0] - display.x) * scale, (point[1] - display.y) * scale
    across, down = PATCH[0] * scale / 2, PATCH[1] * scale / 2
    return (
        max(0, round(x - across)),
        max(0, round(y - down)),
        min(image.width, round(x + across)),
        min(image.height, round(y + down)),
    )

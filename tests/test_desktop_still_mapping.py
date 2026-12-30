"""0-1000 on a still is the display and nothing else: no strip, no border, no other shape.

Run 12 (4e2330f): on the display of another shape (2056 x 1329) the model's points were up to
29 points too high. This is the daemon's half of that question, answered here: a still made as
the looker makes it, a known pixel of it read back as the model would send it, and the point
that comes out, on three displays of different sizes and shapes."""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw

from daemon.desktop.driver import Control, Display
from daemon.desktop.look import Looker
from daemon.desktop.marks import Marks
from daemon.desktop.plan import GRID
from daemon.desktop.runner import _on_display

DISPLAYS = (
    Display(1, 0, 0, 2560, 1440),
    Display(2, -2056, 0, 2056, 1329),  # the owner's left one: another shape, a negative origin
    Display(3, 2560, -300, 1080, 1920),  # on its side
)
SPOT, SCREEN = (255, 0, 255), (90, 90, 90)
SHARES = [(0.25, 0.3), (0.5, 0.5), (0.31, 0.63), (0.9, 0.92), (0.06, 0.97)]


class Spotted:
    """A driver whose pictures are sized as `MacDesktopDriver._capture` sizes them, grey, with
    one spot where `at` says, in points of the whole desktop."""

    def __init__(self, at: tuple[float, float]) -> None:
        self.at = at
        self.sizes: list[tuple[int, int]] = []
        self.middle = at  # of the spot as it was painted, in points

    def displays(self) -> tuple[Display, ...]:
        return DISPLAYS

    def capture(self, long_edge: int) -> tuple[bytes, ...]:
        return tuple(self._shot(display, long_edge) for display in DISPLAYS)

    def _shot(self, display: Display, long_edge: int) -> bytes:
        scale = long_edge / max(display.w, display.h)
        size = round(display.w * scale), round(display.h * scale)
        self.sizes.append(size)
        image = Image.new("RGB", size, SCREEN)
        # Whole pixels, 13 across and down: its middle is the middle of the pixel (x, y).
        x, y = int((self.at[0] - display.x) * scale), int((self.at[1] - display.y) * scale)
        ImageDraw.Draw(image).rectangle((x - 6, y - 6, x + 6, y + 6), fill=SPOT)
        if 0 <= x < size[0] and 0 <= y < size[1]:
            self.middle = display.x + (x + 0.5) / scale, display.y + (y + 0.5) / scale
        out = io.BytesIO()
        image.save(out, format="BMP")
        return out.getvalue()

    def visible_controls(self, *, limit_seconds: float) -> list[Control]:
        return []

    def close(self) -> None: ...


def spot(still: Image.Image) -> tuple[float, float]:
    """The middle of the spot, in pixels of the still the model gets."""
    found = [
        (x, y)
        for x in range(still.width)
        for y in range(still.height)
        if (lambda r, g, b: r > 200 and g < 80 and b > 200)(*still.getpixel((x, y)))
    ]
    assert found, "the spot is on the still"
    across, down = [x + 0.5 for x, _ in found], [y + 0.5 for _, y in found]
    return sum(across) / len(found), sum(down) / len(found)


@pytest.mark.parametrize("long_edge", [1024, 1536])
@pytest.mark.parametrize("display", DISPLAYS, ids=["main", "left", "on its side"])
async def test_a_pixel_of_the_still_is_that_point_of_its_display(display, long_edge):
    for across, down in SHARES:
        at = display.x + across * display.w, display.y + down * display.h
        driver = Spotted(at)
        look = await Looker(driver, Marks(), long_edge=long_edge).look()
        still = Image.open(io.BytesIO(look.pictures[display.index - 1])).convert("RGB")
        # The still is the capture: nothing added around it, and the display's own shape.
        assert still.size == driver.sizes[display.index - 1]
        assert abs(still.height / still.width - display.h / display.w) * still.width < 1
        x, y = spot(still)
        sent = round(x * GRID / still.width), round(y * GRID / still.height)
        point = _on_display(*sent, display)
        # To half of one of the 1000, which is the rounding, and a pixel of the still, which
        # the JPEG smears: 3.8 points at the most here. The points of run 12 were up to 29 off.
        at, pixel = driver.middle, display.w / still.width
        assert abs(point[0] - at[0]) <= display.w / GRID / 2 + pixel, (sent, point, at)
        assert abs(point[1] - at[1]) <= display.h / GRID / 2 + pixel, (sent, point, at)


def test_the_corners_of_the_grid_are_the_corners_of_the_display():
    for display in DISPLAYS:
        assert _on_display(0, 0, display) == (display.x, display.y)
        assert _on_display(GRID, GRID, display) == (
            display.x + display.w - 1,
            display.y + display.h - 1,
        )

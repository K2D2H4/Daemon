"""How long does one look at this Mac's real desktop take, and does the listing finish?

    python3 -m evals.desktop_look_timing

Needs a Mac with Accessibility and Screen Recording granted to whatever launches it. It
only reads: no input, no focus change, no window raised. (Listing an Electron or Chromium
window asks that application to describe its content, as the product does.) It prints
counts, roles and times, never a control's name or a window's title, writes no picture to
disk and sends nothing anywhere.

  (a) `visible_controls` under a 0.35 s and a 1.0 s limit
  (b) `capture`: every display through ScreenCaptureKit, at `screen_max_px`
  (c) 40 numbers drawn on every picture, and the JPEGs
  and a whole `Looker.look(force=True)`, which is the three in turn

**Measured 2026-12-29** (Apple M4 Max, macOS 27, three displays, the owner's own desktop
in use: 15-16 windows on the screens, 4 of them not wholly covered). Medians of 10 after 2
warm-ups, ms, with the range. The machine was also busy with other work, and the desktop
was not the same from one run to the next.

  Before it was built: a prototype walking every on-screen window in turn on one thread,
  capture and drawing by the spike's own code, load average 90-100.
    (a) 0.35 s limit   399 (350-536)     208 controls (158-208), 10 of 15 windows cut
    (a) 1.0 s limit   1065 (1000-1243)   208 controls, 9 cut
    (b)                103 (99-114)
    (c)                 22 (21-24)       sum of medians 524
  The windows it never reached were wholly covered ones, several of them silent.

  The product, which skips what nobody can see but still took applications in turn, two
  runs: sums 754 (load 66) and 338 (load 58). In both, some 0.35 s listings came back with
  5 controls or none: one slow application used up everybody's time.

  The product as it is, each application on a thread of its own, four runs, load 22-33:
    (a) 0.35 s limit   280-339           medians 268-282 controls, lowest single one 173
    (a) 1.0 s limit    201-329           282 controls
    (b)                111-150
    (c)                 22-28            JPEGs of about 170 + 95 + 174 kB
    sums of medians    419, 517, 431, 497
    a whole look       415, 591, 575, 567 (340-672)

Not measured: a slower Mac, one display, or a first look at an Electron or Chromium
application, whose content takes seconds to appear and is not in that look.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from daemon.config import Settings
from daemon.desktop import look as looking
from daemon.desktop.driver import Control, Display
from daemon.desktop.macos import MacDesktopDriver, shown_parts
from daemon.desktop.marks import MAX_MARKS_PER_DISPLAY, Marks

WARM_UPS = 2


def timed(name: str, once: Callable[[], Any], repeats: int) -> tuple[float, list[Any]]:
    times, answers = [], []
    for index in range(repeats + WARM_UPS):
        began = time.perf_counter()
        answer = once()
        if index >= WARM_UPS:
            times.append((time.perf_counter() - began) * 1000)
            answers.append(answer)
    median = statistics.median(times)
    print(f"{name:34} {median:6.0f} ms  ({min(times):.0f}-{max(times):.0f})")
    return median, answers


class Counted(MacDesktopDriver):
    """The product's driver, counting the windows a listing gets to."""

    def visible_controls(self, *, limit_seconds: float) -> list[Control]:
        self.whole: list[bool] = []  # appended to from several threads
        return super().visible_controls(limit_seconds=limit_seconds)

    def _walk(self, *args: Any, **kwargs: Any) -> bool:
        truncated = super()._walk(*args, **kwargs)
        if not truncated:
            self.whole.append(True)
        return truncated

    def seen_windows(self) -> tuple[int, int]:
        """(on the screens, of which any part can be seen)."""
        windows, screens = self._windows(), self._displays()
        frames = [window.frame for window in windows]
        shown = [bool(shown_parts(f, screens, frames[:i])) for i, f in enumerate(frames)]
        return len(windows), sum(shown)


def listing(driver: Counted, limit: float, repeats: int) -> tuple[float, float]:
    def once() -> tuple[list[Control], int, int]:
        _, shown = driver.seen_windows()
        controls = driver.visible_controls(limit_seconds=limit)
        return controls, shown, shown - len(driver.whole)

    median, answers = timed(f"(a) list, {limit:.2f} s limit", once, repeats)
    counts = [len(controls) for controls, _, _ in answers]
    controls, shown, _ = answers[-1]
    per = [
        sum(
            0 <= control.centre[0] - d.x < d.w and 0 <= control.centre[1] - d.y < d.h
            for control in controls
        )
        for d in driver.displays()
    ]
    cut = [left for _, _, left in answers]
    print(f"    controls {statistics.median(counts):.0f} ({min(counts)}-{max(counts)}), "
          f"by display {per}; windows seen {shown}, not finished {min(cut)}-{max(cut)}")
    print(f"    roles {dict(Counter(control.role for control in controls).most_common())}")
    return median, statistics.median(counts)


def spread(display: Display) -> list[Control]:
    """As many made-up controls as a display is given numbers for."""
    places = [(40 + i % 8 * 200, 80 + i // 8 * 120) for i in range(MAX_MARKS_PER_DISPLAY)]
    return [Control(0, "button", "", display.x + x, display.y + y, 80, 30) for x, y in places]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    edge = Settings.model_fields["screen_max_px"].default
    driver = Counted()
    displays = driver.displays()
    print(f"displays {[(d.w, d.h) for d in displays]}  pictures {edge} px  "
          f"load {os.getloadavg()[0]:.0f}  windows (on screen, seen) {driver.seen_windows()}")

    short, few = listing(driver, 0.35, args.repeats)
    _, many = listing(driver, 1.0, args.repeats)
    capture, shots = timed("(b) capture every display", lambda: driver.capture(edge), args.repeats)
    marks = Marks().issue([c for d in displays for c in spread(d)], displays)
    draw, drawn = timed(
        "(c) 40 numbers each, and JPEG",
        lambda: looking._draw_all(shots[-1], displays, marks),
        args.repeats,
    )
    print(f"    JPEG kB {[len(jpeg) // 1000 for jpeg in drawn[-1]]}")
    print(f"(a)+(b)+(c) medians: {short + capture + draw:.0f} ms (stop at 600); "
          f"0.35 s lists {few:.0f} of the 1.0 s walk's {many:.0f}")

    async def looks() -> None:
        looker = looking.Looker(driver, Marks(), long_edge=edge)
        times, failed = [], 0
        for index in range(args.repeats + WARM_UPS):
            began = time.perf_counter()
            failed += await looker.look(force=True) is None
            if index >= WARM_UPS:
                times.append((time.perf_counter() - began) * 1000)
        print(f"{'a whole look, forced':34} {statistics.median(times):6.0f} ms  "
              f"({min(times):.0f}-{max(times):.0f}), {failed} gave none")

    asyncio.run(looks())


if __name__ == "__main__":
    main()

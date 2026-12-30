"""How long does one look at this Mac's real desktop take, and does the listing finish?

    python3 -m evals.desktop_look_timing
    python3 -m evals.desktop_look_timing --rest   # only: how soon is the screen at rest?
    python3 -m evals.desktop_look_timing --patch  # only: would a click be refused for nothing?

Needs a Mac with Accessibility and Screen Recording granted to whatever launches it. It
only reads: no input, no focus change, no window raised. (Listing an Electron or Chromium
window asks that application to describe its content, as the product does.) It prints
counts, roles and times, never a control's name or a window's title, writes no picture to
disk and sends nothing anywhere.

  (a) `visible_controls` under a 0.35 s and a 1.0 s limit
  (b) `capture`: every display through ScreenCaptureKit, at `screen_max_px`
  (c) 40 numbers drawn on every picture, and the JPEGs
  and a whole `Looker.look(force=True)`, which is the three in turn

Then, for every number of ten real looks, it asks the window list which window is topmost
at the control's centre and at the tag's middle and four corners, and counts the numbers
for which all of them are the control's own window. The pictures are thrown away unseen.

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

  With windows above the ordinary ones covering too, and tags kept on their own window, two
  runs, load 49-55:
    (a) 0.35 s limit   204-217           286 controls, as with 1.0 s
    sums of medians    354, 344
    a whole look       421, 416 (364-953)
    numbers wholly on their own window   2280 of 2280 in 19 looks. With every tag at the
                       place first measured: 461 of 593.
  With a tag moved only when part of that place is not its own window, later that day on
  another arrangement of windows, two runs:
    sums of medians    516, 615; a whole look 551, 470 (416-755)
    numbers wholly on their own window   2400 of 2400; 961 moved, by 15 px in the median and
                       23 at most, of 1536. In three more looks all 142 of 360 that moved
                       had to: tabs and buttons at the very top of a window, mostly.
  With a notification banner on the screen: 240 of 240, and the main display kept its 153
  controls. When only the Dock's window was left out it had none.

The last check cannot see a tag drawn on the banner itself: the window server gives one clear
window over the whole display and not the banner's place.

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
from dataclasses import replace
from typing import Any
from unittest import mock

from daemon.config import Settings
from daemon.desktop import look as looking
from daemon.desktop.driver import Control, Display
from daemon.desktop.macos import MacDesktopDriver, _is_content, shown_parts
from daemon.desktop.marks import MAX_MARKS_PER_DISPLAY, Marks
from daemon.desktop.stills import PATCH_SHARE, REST_SHARE, difference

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
        ordinary = [i for i, window in enumerate(windows) if not window.layer]
        shown = [bool(shown_parts(frames[i], screens, frames[:i])) for i in ordinary]
        return len(ordinary), sum(shown)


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


def page_numbers(driver: Counted) -> None:
    """How many controls of the front window's web page get a number, and how many did when
    they were handed out in tree order. Counts only."""
    controls, displays = driver.visible_controls(limit_seconds=1.0), driver.displays()
    if not controls:
        return
    front = (controls[0].pid, controls[0].window)
    page = {
        ref for ref, held in driver._marked.items()
        if held.page and (held.control.pid, held.control.window) == front
    }
    windows = list(dict.fromkeys((each.pid, each.window) for each in controls))
    # A window's refs are given out as its tree is walked.
    before = sorted(controls, key=lambda each: (
        windows.index((each.pid, each.window)), _is_content(each), each.ref))
    then, now = (
        sum(mark.control.ref in page for mark in Marks().issue(order, displays))
        for order in (before, controls)
    )
    print(f"front window: {len(page)} controls in a web page, numbered {now}; "
          f"in tree order {then}")


def topmost(point: tuple[float, float], windows: list[dict[str, Any]], clear: set[int]) -> int:
    """The number of the frontmost window there, read from the raw list and not through the
    driver, whose own idea of what covers what is being checked."""
    x, y = point
    for window in windows:
        b = window["kCGWindowBounds"]
        if (
            window["kCGWindowLayer"] >= 0
            and window.get("kCGWindowAlpha", 1) > 0
            and window["kCGWindowNumber"] not in clear
            and b["X"] <= x < b["X"] + b["Width"]
            and b["Y"] <= y < b["Y"] + b["Height"]
        ):
            return int(window["kCGWindowNumber"])
    return 0


def window_list() -> tuple[list[dict[str, Any]], set[int]]:
    """Front to back, and the numbers of the clear ones as large as a display, which the
    Dock always has and Notification Center has while it shows a banner."""
    import Quartz
    from AppKit import NSRunningApplication

    windows = list(Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly, 0))
    _, ids, _ = Quartz.CGGetActiveDisplayList(16, None, None)
    sizes = [Quartz.CGDisplayBounds(each).size for each in ids]
    clear = set()
    for window in windows:
        b = window["kCGWindowBounds"]
        if window["kCGWindowLayer"] > 0 and any(
            (b["Width"], b["Height"]) == (size.width, size.height) for size in sizes
        ):
            owner = NSRunningApplication.runningApplicationWithProcessIdentifier_(
                window["kCGWindowOwnerPID"]
            )
            if owner is not None and owner.bundleIdentifier() in (
                "com.apple.dock",
                "com.apple.notificationcenterui",
            ):
                clear.add(int(window["kCGWindowNumber"]))
    return windows, clear


async def consistency(driver: Counted, edge: int, looks: int) -> None:
    """Counts only."""
    looker = looking.Looker(driver, Marks(), long_edge=edge, timeout=5.0)
    total, good, wrong = Counter(), Counter(), Counter()
    moves: list[int] = []  # picture pixels, the longer of across and down
    skipped = asked = undrawn = 0
    place = looking._spot
    for _ in range(looks):
        tags: list[tuple[Any, list[tuple[float, float]]]] = []

        def noted(mark, display, scale, size, tag, tags=tags):
            nonlocal asked, undrawn
            asked += 1
            spot = place(mark, display, scale, size, tag)
            if spot is None:
                undrawn += 1
                return None
            x, y = spot
            bare = replace(mark, control=replace(mark.control, shown=()))
            was = place(bare, display, scale, size, tag)
            if (x, y) != was:
                moves.append(max(abs(x - was[0]), abs(y - was[1])))
            across, down = (x, x + tag[0]), (y, y + tag[1])
            points = [(px, py) for px in across for py in down]
            points.append((sum(across) / 2, sum(down) / 2))
            tags.append(
                (mark, [(display.x + (a + 0.5) / scale, display.y + (b + 0.5) / scale)
                        for a, b in points])
            )
            return x, y

        before, _ = window_list()
        with mock.patch.object(looking, "_spot", noted):
            done = await looker.look(force=True)
        windows, clear = window_list()
        same = [[(w["kCGWindowNumber"], dict(w["kCGWindowBounds"])) for w in listing]
                for listing in (before, windows)]
        if done is None or same[0] != same[1]:
            skipped += 1  # nothing to compare, or the desktop changed meanwhile
            continue
        for mark, points in tags:
            total[mark.display] += 1
            own = mark.control.window
            centre = topmost(mark.control.centre, windows, clear) == own
            tag = [topmost(point, windows, clear) == own for point in points]
            good[mark.display] += centre and all(tag)
            wrong["centre"] += not centre
            wrong["tag's middle"] += not tag[-1]
            wrong["a corner of the tag"] += not all(tag[:-1])
    per = {f"display {d}": f"{good[d]} of {total[d]}" for d in sorted(total)}
    print(f"numbers wholly on their own window: {good.total()} of {total.total()}  {per}  "
          f"not on it: {dict(wrong)}  of {asked} no room for {undrawn}, moved from the "
          f"measured place {len(moves)}, by "
          f"{statistics.median(moves or [0]):.0f} px, at most {max(moves, default=0)}  "
          f"looks {looks - skipped}, left out because the desktop changed or none came {skipped}")


def spread(display: Display) -> list[Control]:
    """As many made-up controls as a display is given numbers for."""
    places = [(40 + i % 8 * 200, 80 + i // 8 * 120) for i in range(MAX_MARKS_PER_DISPLAY)]
    return [Control(0, "button", "", display.x + x, display.y + y, 80, 30) for x, y in places]


async def rest(driver: Counted, edge: int, repeats: int) -> None:
    """What `Looker.settle` costs on each display as it is, with nothing sent, and how much of
    a display differs from one poll to the next."""
    looker = looking.Looker(driver, Marks(), long_edge=edge)
    await looker.look(force=True)
    for display in driver.displays():
        number = display.index
        timed(f"one picture, display {number}", lambda n=number: driver.capture_one(n, edge),
              repeats)
        shares, times, calm = [], [], 0
        last = driver.capture_one(number, edge)
        for _ in range(repeats * 2):
            await asyncio.sleep(0.1)
            now = driver.capture_one(number, edge)
            shares.append(difference(last, now) * 100)
            last = now
        for _ in range(repeats):
            began = time.perf_counter()
            calm += await looker.settle(number, 1.2)
            times.append((time.perf_counter() - began) * 1000)
        print(f"    differs from the poll before by {statistics.median(shares):.3f} % "
              f"(at most {max(shares):.3f}, rest is {REST_SHARE * 100} or less); settled in "
              f"{statistics.median(times):.0f} ms ({min(times):.0f}-{max(times):.0f}), "
              f"at rest {calm} of {repeats}")


def patches(driver: Counted, edge: int, repeats: int) -> None:
    """How often the patch around a point is not what it was a moment ago, though nobody
    clicked: each of those would be a click not sent. 160 points on each display."""
    limits = (0.001, PATCH_SHARE, 0.005, 0.01)
    for wait in (0.5, 2.0, 5.0):
        over = {display.index: Counter() for display in driver.displays()}
        for _ in range(repeats):
            before = driver.capture(edge)
            time.sleep(wait)
            after = driver.capture(edge)
            for display, one, other in zip(driver.displays(), before, after, strict=True):
                for i in range(160):
                    point = (display.x + (i % 16 * 2 + 1) * display.w // 32,
                             display.y + (i // 16 * 2 + 1) * display.h // 20)
                    share = difference(one, other, display, point)
                    over[display.index].update(limit for limit in limits if share > limit)
        print(f"{wait} s apart, of {160 * repeats} points a display, more than " + "; ".join(
            f"display {number}: " + ", ".join(f"{limit:.1%} {counts[limit]}" for limit in limits)
            for number, counts in over.items()))
    shown = driver.capture(edge)[0]
    display = driver.displays()[0]
    timed("compare one point, with its capture", lambda: difference(
        shown, driver.capture_one(1, edge), display, display_centre(display)), repeats)


def display_centre(display: Display) -> tuple[int, int]:
    return display.x + display.w // 2, display.y + display.h // 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--rest", action="store_true", help="only how soon it is at rest")
    parser.add_argument("--patch", action="store_true", help="only refusals for nothing")
    args = parser.parse_args()
    edge = Settings.model_fields["screen_max_px"].default
    driver = Counted()
    displays = driver.displays()
    print(f"displays {[(d.w, d.h) for d in displays]}  pictures {edge} px  "
          f"load {os.getloadavg()[0]:.0f}  windows (on screen, seen) {driver.seen_windows()}")

    if args.rest:
        asyncio.run(rest(driver, edge, args.repeats))
        return
    if args.patch:
        patches(driver, edge, args.repeats)
        return
    short, few = listing(driver, 0.35, args.repeats)
    _, many = listing(driver, 1.0, args.repeats)
    page_numbers(driver)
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
    asyncio.run(consistency(driver, edge, args.repeats))


if __name__ == "__main__":
    main()

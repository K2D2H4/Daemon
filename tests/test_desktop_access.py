"""The Accessibility probe. No test here asks the real OS: `probe=` is injected."""

from __future__ import annotations

import pytest

from daemon.desktop import access
from daemon.desktop.access import accessibility_trusted


def test_untrusted_when_the_probe_says_no() -> None:
    assert accessibility_trusted(probe=lambda: False) is False


def test_trusted_when_the_probe_says_yes() -> None:
    assert accessibility_trusted(probe=lambda: True) is True


def test_a_probe_that_raises_reads_as_untrusted() -> None:
    def boom() -> bool:
        raise OSError("no framework")

    assert accessibility_trusted(probe=boom) is False


def test_untrusted_off_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(access.sys, "platform", "linux")

    assert accessibility_trusted() is False

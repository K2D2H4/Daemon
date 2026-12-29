"""Whether macOS lets this process drive the desktop (the Accessibility grant)."""

from __future__ import annotations

import sys
from collections.abc import Callable


def accessibility_trusted(*, probe: Callable[[], bool] | None = None) -> bool:
    """False off macOS and on any failure. Never prompts, never raises."""
    try:
        return bool((probe or _ax_is_process_trusted)())
    except Exception:  # an unanswerable question is not a grant
        return False


def _ax_is_process_trusted() -> bool:
    if sys.platform != "darwin":
        return False
    # Inside the function so this module imports on Linux. `AXIsProcessTrusted`
    # only reads; the `...WithOptions` variant is the one that opens a dialog.
    from ApplicationServices import AXIsProcessTrusted

    return AXIsProcessTrusted()

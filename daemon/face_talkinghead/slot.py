"""The latest finished frame, and nothing older.

A slot rather than a queue on purpose: a page that falls behind should be shown the
frame that is current, not work through the ones it missed.
"""

from __future__ import annotations

import threading


class Slot:
    """One frame, latest wins. Never queues."""

    __slots__ = ("_lock", "_value")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: bytes | None = None

    def put(self, frame: bytes) -> None:
        with self._lock:
            self._value = frame

    def get(self) -> bytes | None:
        with self._lock:
            return self._value

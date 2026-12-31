"""What a launcher is: a file the system starts when it is opened, and that is meant
to outlive the call that started it (docs/adr/0028, corrections of 2027-01-01, R6).

Here and not in `builtin.py` because two places need the same answer: `run_command`
refuses a bare launcher and points at `open_path`, and `Companion` turns a remembered
`run_command` of one into the `open_path` it is to be followed with. The second must
not import a tool implementation (only `app.py` does).

The owner's guitar site was the case: `start.command` backgrounds a browser open and
`exec`s a server that never exits. Run with `run_command` it was stopped at the
timeout - the page opened and was dead 20 seconds later. Opened, the system runs it
the way a double-click does and nothing here owns the process.
"""

from __future__ import annotations

import shlex

LAUNCHER_SUFFIXES = (".command", ".app")
"""What the system starts when it is opened, and that is meant to outlive the call."""


def bare_launcher(raw: str) -> str | None:
    """The path, when a command line is one launcher's path and nothing else."""
    try:
        words = shlex.split(raw)
    except ValueError:
        return None
    if len(words) != 1 or not words[0].rstrip("/").lower().endswith(LAUNCHER_SUFFIXES):
        return None
    return words[0]

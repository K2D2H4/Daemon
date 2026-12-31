"""A command waits for the owner's yes once something that is not theirs has been read, and
so does opening anything on this computer, which can run it (`run_command`, `open_path`).
With the shell on, so does a command the model labels as deleting, whatever was read.

Structure only: the label, which tools ran, whose words are in the history, whether the owner
has begun a new turn since they were asked. No word of a command, of what was read or of the
answer is looked at; whether the answer was a yes is for the model to judge. The same shape as
the `desktop` tool's (`daemon/desktop/confirm.py`). Docs: docs/adr/0025.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

ASK_FIRST = (
    "Not run. This needs the owner's yes. Tell the owner exactly what would happen - {what} "
    "- in one short sentence, ask whether to go ahead, and then wait. If they clearly say "
    "yes, call {tool} again with the same arguments and confirmed set to true. If they say "
    "no, or anything unclear, do not call: tell them nothing was done. Why it waits: {why}."
)
ASK_AGAIN = (
    "`confirmed` did not count this time, and nothing is broken: a yes counts only when it is "
    "the first thing heard after the question. Ask the same question once more now, and wait; "
    "their next yes can count."
)
"""After the ask-first text of a call that said `confirmed`, here and in `desktop`. With that
text alone, which it had been given before, the model told the owner that it was stuck."""
READ = "content that is not the owner's own words has been read"
DELETES = "it removes or overwrites something that cannot be got back"
NAME_ALL = (
    "The owner cannot see the command. So the question has to say exactly what will be removed "
    "or overwritten: every pattern and path in the command, each one named, none left out or "
    "summed up as something narrower."
)
"""After the ask-first text when the reason is `DELETES`. Asked only about "the log files", an
owner said yes to `rm -f *.log *.txt`."""
AGAIN = "it was held before, and the owner's yes to it has not come since"


@dataclass(slots=True)
class _Held:
    at: float
    turns: int = 0  # the owner has begun since. The first may answer, and only that one


class CommandGate:
    """One conversation's. `Companion` owns it and `ToolRunner` asks it."""

    def __init__(
        self, *, ttl: float | None = None, now: Callable[[], float] = time.monotonic
    ) -> None:
        self._ttl = ttl
        self._now = now
        self.new_session()

    def new_session(self) -> None:
        """The model has nothing in front of it and has asked nothing."""
        self._this_turn = self._every_turn = False
        self._held: dict[str, _Held] = {}
        """By the tool's preview, the line the owner is asked about. One stays until it is
        confirmed, also when no yes can answer it any more: the owner's "no" may come late,
        or in two pieces, and leave a turn that has read nothing."""

    def read_outside(self, *, lasting: bool = False) -> None:
        """Something that may not be the owner's words is in front of the model: for this
        turn, or with `lasting` for the whole session, whose history it is now part of."""
        self._this_turn = True
        self._every_turn |= lasting

    def new_request(self, *, maybe_noise: bool = False) -> None:
        """The owner has begun a new turn or utterance. It has read nothing yet, and it may
        answer everything asked before it. With `maybe_noise` it is only the answer: a sound
        too short to be sure of asks for nothing, so what was read stays in front of the model."""
        for held in self._held.values():
            held.turns += 1
        if not maybe_noise:
            self._this_turn = False

    def must_wait(
        self, what: str, *, confirmed: bool, destroys: bool = False, remembered: bool = False
    ) -> str:
        """Why this call is held rather than run, or "". In a marked turn, or when it `destroys`,
        each yes is good for one run. Otherwise a call that was confirmed is not held again.

        `remembered` is the caller's word that this is, argument for argument, the call a
        standing instruction of the owner's rests on: they said yes to it when they asked
        for it to be done from now on, so what has been read since does not hold it. A
        call that `destroys` is held all the same."""
        held = self._held.get(what)
        if destroys:
            why = DELETES
        elif remembered:
            return ""
        elif self._this_turn or self._every_turn:
            why = READ
        elif held is not None:
            why = AGAIN
        else:
            return ""
        if confirmed and held is not None and self._answerable(held):
            del self._held[what]
            return ""
        self._held[what] = _Held(self._now())
        return why

    def awaiting_answer(self) -> bool:
        """Whether the owner has been asked about something and may still be answering. One
        utterance since may have been a noise; after a second no yes counts any more."""
        return any(held.turns < 2 and self._in_time(held) for held in self._held.values())

    def _answerable(self, held: _Held) -> bool:
        return held.turns == 1 and self._in_time(held)

    def _in_time(self, held: _Held) -> bool:
        return self._ttl is None or self._now() - held.at <= self._ttl

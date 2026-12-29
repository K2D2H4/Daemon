"""The batch that waits for the owner's yes, and what counts as one. Pure code, no model:
docs/superpowers/specs/2026-12-29-desktop-control-design.md §5."""

from __future__ import annotations

import re
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from daemon.desktop.plan import Step

CONFIRM_TTL_SECONDS = 60.0

# A yes starts with one of these. Never with a verb or an adjective: "안 해" that lost its
# first syllable on the way here is "해", and nothing in the word tells the two apart.
_AGREES = (
    r"응|응응|웅|어|어어|그래|그래요|네|네네|넵|예"
    r"|yes|yeah|yep|yup|sure"
)
# These start one but are not one: "싫어" and "not sure" can lose their start as well.
_NOT_ALONE = r"어|어어|sure|please"
# All of the utterance must be made of those and these. One word that is not here - "아니",
# "말고", "but", the name of a file - makes it something other than a plain yes.
_YES = re.compile(
    rf"(?!(?:(?:{_NOT_ALONE})(?: |$))+$)"
    rf"(?:{_AGREES})(?: |$)"
    rf"(?:(?:{_AGREES}"
    r"|맞아|맞아요|좋아|좋아요|오케이"
    r"|해|해요|해 ?줘|해 ?줘요|해 ?주세요|진행해|진행해 ?줘|진행해 ?주세요"
    r"|지워|지워요|지워 ?줘|지워 ?주세요|삭제해|삭제해 ?줘|삭제해 ?주세요"
    r"|결제해|결제해 ?줘|결제해 ?주세요"
    r"|ok|okay|do it|go ahead|delete it"
    r")(?: |$))*(?:please)?"
)
# Only decides what the owner is told: whatever is not a yes sends nothing.
_NO = re.compile(
    r"(?:^| )(?:아니\S*|안|하지|말고|마|말아\S*|싫\S*|그만\S*|취소\S*|됐어\S*|잠깐\S*"
    r"|no|nope|not|don t|never|stop|cancel|wait)(?: |$)"
)


@dataclass(frozen=True, slots=True)
class Held:
    steps: tuple[Step, ...]
    what: str  # the line the model was told to ask about
    at: float


def is_no(utterance: str) -> bool:
    """A clear refusal, and not merely something other than a yes."""
    return _NO.search(_words(unicodedata.normalize("NFKC", utterance).casefold())) is not None


def is_yes(utterance: str) -> bool:
    text = unicodedata.normalize("NFKC", utterance).casefold()
    # "응?" is "what?", and "어..." is somebody still thinking.
    if "?" in text or text.rstrip().endswith(".."):
        return False
    return _YES.fullmatch(_words(text)) is not None


def _words(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


class Confirmations:
    """At most one held batch."""

    def __init__(self, *, now: Callable[[], float] = time.monotonic) -> None:
        self._now = now
        self._held: Held | None = None

    def hold(self, steps: Sequence[Step], what: str) -> None:
        """Replaces any earlier hold."""
        self._held = Held(tuple(steps), what, self._now())

    def pending(self) -> Held | None:
        """None once `CONFIRM_TTL_SECONDS` have passed."""
        if self._held is not None and self._now() - self._held.at > CONFIRM_TTL_SECONDS:
            self._held = None
        return self._held

    def answer(self, utterance: str) -> tuple[Step, ...] | None:
        """The held steps on a yes. Whatever was said, nothing is held afterwards."""
        held = self.pending()
        self._held = None
        return held.steps if held is not None and is_yes(utterance) else None

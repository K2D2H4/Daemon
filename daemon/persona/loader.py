"""Persona assembly: `persona/seed.md` (human-owned) + `persona/learned.md` (AI-owned).

This is the read half of docs/PLAN.md 5.1's file-ownership split. The write halves
live elsewhere on purpose. `learned.md` is written only by
`daemon/persona/rules.py`. `seed.md` is written only from text a person typed -
`daemon/setup.py` (the wizard, which never overwrites an existing file) and
`daemon/admin/seed_io.py` (the admin form) - and never from anything a model
produced, which is the whole of docs/CONTRACTS.md non-negotiable 5 as restated by
docs/adr/0019-the-seed-is-authored-not-unreachable.md. This module never writes
either file.

Read on every turn, not once at startup - this is `daemon/loop.py`'s current
`_read_seed` behaviour, kept exactly: `seed.md` is edited by hand, and an edit
has to take effect on the very next message with no restart. `learned.md`
changes weekly (or on a `daemon persona forget`), so the same freshness applies
there for the same reason.

Errors are swallowed to an empty string rather than raised: a conversation turn
must not die because a persona file has a permission problem, and a missing
seed is exactly what a fresh install looks like before `daemon setup` runs.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

SEED_FILE = Path("persona") / "seed.md"
LEARNED_FILE = Path("persona") / "learned.md"

LEARNED_PREFIX = (
    "What I've worked out about dealing with you specifically, from our own "
    "conversations (not who I am - that part never changes):"
)
"""Marks the learned block as separate from the seed. The split in
docs/CONTRACTS.md non-negotiable 5 only works as an anchor if the model can tell
which part is the fixed anchor and which part is what it accumulated - otherwise
a learned rule reads with the same authority as the identity above it."""


PROACTIVE_HEADING = "## 먼저 말 걸 때"
"""The heading in `learned.md` over the rules about when and how much she speaks
first (`persona_rules.scope = 'proactive'`). Written by `rules.render`, which
re-exports it; defined here because this module is the one that reads it back."""

_BULLET_RE = re.compile(r"^- (?P<body>.+)$")


def seed_path(data_dir: Path) -> Path:
    return data_dir / SEED_FILE


def learned_path(data_dir: Path) -> Path:
    return data_dir / LEARNED_FILE


async def read_file(path: Path) -> str:
    """A persona file's text, or "" if it is absent or unreadable.

    Shared by `load_persona` (seed + learned) and `daemon/persona/evolve.py`
    (seed alone, for the weekly prompt), so the one policy - missing is normal,
    unreadable is logged, neither raises - lives in one place.
    """
    try:
        return (await asyncio.to_thread(path.read_text, encoding="utf-8")).strip()
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeDecodeError):
        # UnicodeDecodeError is a ValueError, not an OSError, so it would escape a
        # bare `except OSError` and raise straight through `load_persona` - which the
        # module docstring above promises never happens. It is a live case here, not
        # a hypothetical: `seed.md` is hand-edited by the owner, and a Korean owner's
        # editor saving it in CP949/EUC-KR produces exactly this. A persona that
        # cannot be decoded is treated the same as one that cannot be read.
        logger.exception("persona: could not read %s", path)
        return ""


def rule_bodies(text: str) -> list[str]:
    """The rule bullets in `learned.md`, without the file's header.

    The two persona files are not symmetrical here. `seed.md` goes into the
    prompt whole because every line of it was written to *be* prompt - "How I
    talk", "I do not simply agree". `learned.md` opens with a notice addressed
    to the person reading the file: who owns it, that hand edits do not survive
    a rewrite, and how to ask for a rule to be dropped. Injected verbatim - as
    it was when this was first measured - that put `daemon persona forget <id>`
    in the model's system prompt and repeated `LEARNED_PREFIX`'s own sentence
    straight back at it.

    The file is AI-owned and `rules.render` writes one bullet per rule, so the
    bullets are the whole content and anything else in the file is furniture.
    """
    bodies = []
    for line in text.splitlines():
        match = _BULLET_RE.match(line.strip())
        if match:
            bodies.append(match.group("body").strip())
    return bodies


def rule_sections(text: str) -> tuple[list[str], list[str]]:
    """The same bullets as `rule_bodies`, split into (persona, proactive) by the
    heading each sits under.

    A bullet belongs to `PROACTIVE_HEADING` from that line until the next heading
    of any kind; every other bullet is a persona rule. The heading is the only
    thing in the file that says which is which, and it is what `rules.rebuild`
    restores `persona_rules.scope` from.
    """
    persona: list[str] = []
    proactive: list[str] = []
    current = persona
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            current = proactive if stripped == PROACTIVE_HEADING else persona
            continue
        match = _BULLET_RE.match(stripped)
        if match:
            current.append(match.group("body").strip())
    return persona, proactive


def load_proactive_rules(data_dir: Path) -> list[str]:
    """What she has learned about when and how much to speak first - the bullets
    under `PROACTIVE_HEADING` and nothing else. Read by a wake, never by a
    conversation turn.

    Empty when the file is absent or unreadable, for `read_file`'s reason: a wake
    must not die on a persona file.
    """
    path = learned_path(data_dir)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError):
        logger.exception("persona: could not read %s", path)
        return []
    return rule_sections(text)[1]


async def load_persona(data_dir: Path) -> str:
    """The persona system message: seed verbatim, then the learned rules under a
    header that marks them as separate from the anchor.

    Seed goes in unmodified - it is the anchor, and whatever the user wrote
    stays exactly as written. Learned rules get `LEARNED_PREFIX` so the model
    can distinguish "who I am" (fixed) from "what I've learned about dealing
    with this person" (accumulated, and the whole point of M4).

    Empty when both files are empty or absent, so the caller adds no system
    message at all rather than an empty one - matching what `_read_seed` did
    before this replaced it.
    """
    seed = await read_file(seed_path(data_dir))
    learned = await read_file(learned_path(data_dir))

    parts = []
    if seed:
        parts.append(seed)
    # Persona-scope only: when she speaks first is a wake's business
    # (`load_proactive_rules`), not part of how she answers.
    bodies, _ = rule_sections(learned)
    if bodies:
        rules = "\n".join(f"- {body}" for body in bodies)
        parts.append(f"{LEARNED_PREFIX}\n{rules}")
    return "\n\n".join(parts)

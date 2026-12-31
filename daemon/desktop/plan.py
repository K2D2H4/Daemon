"""The `desktop` tool's contract: parse a batch of steps, refuse it whole, cut it
where the model would be clicking blind, and say which step needs the owner's yes.

Pure code, no macOS and no I/O. The rules are ported from Opensky's
`app/commands.js`; docs/superpowers/specs/2026-12-29-desktop-control-design.md §2
and §5 are the authority. `PlanError` messages are read by the model.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

ACTIONS = (
    "open",
    "move",
    "click",
    "double_click",
    "right_click",
    "scroll",
    "press",
    "type",
    "wait",
)
EFFECTS = ("none", "pay", "delete", "send", "move", "run", "agree")
MAX_STEPS, MAX_TYPE_CHARS, SCROLL_LIMIT, GRID = 8, 5000, 3000, 1000
MAX_DISPLAYS = 8
_SHOWN_CHARS = 80

_CLICKS = frozenset({"click", "double_click", "right_click"})
_INPUTS = _CLICKS | {"type", "press", "scroll", "open"}
"""What can change the screen, so that a later click needs a new picture."""
_TARGET = ("x", "y")
# What the model was once told to send (docs/adr/0026). A call that still carries one is not
# malformed: a name says nothing, and a number says nothing beside a point.
_NOT_USED = ("mark", "name")
NO_NUMBERS = "numbers are not used; send x and y, 0-1000 on the display's picture"

_FIELDS: dict[str, frozenset[str]] = {
    "open": frozenset({"text"}),
    "move": frozenset({"x", "y", "display"}),
    "click": frozenset({"x", "y", "display"}),
    "double_click": frozenset({"x", "y", "display"}),
    "right_click": frozenset({"x", "y", "display"}),
    "scroll": frozenset({"dy", "x", "y", "display"}),
    "press": frozenset({"text"}),
    "type": frozenset({"text"}),
    "wait": frozenset(),
}

# What is left out and not refused: the step is the same without it, and a refusal costs the
# owner a round. `wait` only waits, and `open` goes by its text alone.
_SAYS_NOTHING: dict[str, frozenset[str]] = {
    "wait": frozenset({*_TARGET, "display", "dy", "text"}),
    "open": frozenset({"x", "y", "display"}),
    # The model puts the words on a control there (8 of 76 sessions).
    "click": frozenset({"text"}),
    "double_click": frozenset({"text"}),
    "right_click": frozenset({"text"}),
}

_EXAMPLES = {
    "open": '{"action": "open", "effect": "none", "text": "Safari"}',
    "move": '{"action": "move", "effect": "none", "x": 500, "y": 20}',
    "click": '{"action": "click", "effect": "none", "x": 500, "y": 300}',
    "double_click": '{"action": "double_click", "effect": "none", "x": 200, "y": 300}',
    "right_click": '{"action": "right_click", "effect": "none", "x": 200, "y": 300}',
    "scroll": '{"action": "scroll", "effect": "none", "dy": 400}',
    "press": '{"action": "press", "effect": "none", "text": "cmd+s"}',
    "type": '{"action": "type", "effect": "none", "text": "hello"}',
    "wait": '{"action": "wait", "effect": "none"}',
}

_MODIFIERS = ("primary", "ctrl", "alt", "shift", "meta")
# "+" separates the parts, so the plus key is not addressable: zoom-in is cmd+=.
KEYS = frozenset(
    (
        *"abcdefghijklmnopqrstuvwxyz0123456789",
        *",./;'[]\\-=`",
        *("enter", "escape", "tab", "space", "backspace", "delete"),
        *("up", "down", "left", "right", "home", "end", "pageup", "pagedown"),
        *(f"f{number}" for number in range(1, 13)),
    )
)
_ALIASES = {
    "control": "ctrl",
    "ctl": "ctrl",
    "cmd": "primary",
    "command": "primary",
    "win": "meta",
    "windows": "meta",
    "super": "meta",
    "os": "meta",
    "gui": "meta",
    "option": "alt",
    "opt": "alt",
    "return": "enter",
    "cr": "enter",
    "esc": "escape",
    "del": "delete",
    "bs": "backspace",
    "spacebar": "space",
    "space bar": "space",
    "arrowup": "up",
    "arrow_up": "up",
    "arrow up": "up",
    "arrowdown": "down",
    "arrow_down": "down",
    "arrow down": "down",
    "arrowleft": "left",
    "arrow_left": "left",
    "arrow left": "left",
    "arrowright": "right",
    "arrow_right": "right",
    "arrow right": "right",
    "pgup": "pageup",
    "page_up": "pageup",
    "page up": "pageup",
    "prior": "pageup",
    "pgdn": "pagedown",
    "page_down": "pagedown",
    "page down": "pagedown",
    "next": "pagedown",
}

# One-sided on purpose: a false "ask" costs a question, a false "run" deletes
# something - so "삭제 취소" and "Undelete" ask. English matches a whole word by its
# stem and inflections ("Payload" and "Binary" do not ask); Korean matches the
# stem, which carries its endings ("결제하기").
_PAY_OR_DELETE = re.compile(
    r"(?<![a-z])(?:"
    r"(?:un)?delet(?:e|es|ed|ing)"
    r"|(?:remov|eras|purchas)(?:e|es|ed|ing)"
    r"|(?:trash|discard|order|checkout)(?:s|es|ed|ing)?"
    r"|empt(?:y|ies|ied|ying)"
    r"|bins?"
    r"|pay(?:s|ing|ments?)?|paid"
    r"|buy(?:s|ing)?"
    r")(?![a-z])"
    r"|삭제|지우|지워|지운|지움|지웠|지울|비우|비워|비움|비웠|비울|휴지통|제거"
    r"|결제|구매|주문|송금|이체|납부",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Step:
    action: str
    effect: str
    # Never the model's: the label of what a click's point is on, put there by the daemon to
    # say what it is (`describe`). Compared like the rest, so the tool leaves it out of a yes.
    name: str | None = None
    x: int | None = None  # 0-1000 across the picture of `display`, as is y down
    y: int | None = None
    dy: int | None = None
    text: str | None = None
    # Not set since 2026-12-30, when numbers went (docs/adr/0026); the runner still reads it.
    mark: int | None = None
    display: int | None = None  # the one x and y are on, from 1; None means 1
    within: int | None = field(default=None, compare=False)  # as `mark`
    # Never the model's either: what the daemon says of a click that it sent to a field near the
    # model's point (`BatchRunner.for_typing`).
    moved: str | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class Chord:
    modifiers: tuple[str, ...]
    key: str


class PlanError(ValueError):
    """A batch that must not be sent. The message is written for the model."""


def desktop_parameters() -> dict[str, Any]:
    """The JSON schema of the `desktop` tool."""
    step = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(ACTIONS),
                "description": "wait pauses 400 ms.",
            },
            "effect": {
                "type": "string",
                "enum": list(EFFECTS),
                "description": "What this step does to the owner's data.",
            },
            "x": {
                "type": "integer",
                "description": "With y: 0-1000 from the left edge of that display's newest "
                "picture. With type: the field, clicked first.",
            },
            "y": {
                "type": "integer",
                "description": "0-1000 from its top edge.",
            },
            "display": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_DISPLAYS,
                "description": "The picture x and y are on, as labelled; 1, the main, when "
                "left out.",
            },
            "dy": {
                "type": "integer",
                "description": "scroll: -3000 to 3000, positive down.",
            },
            "text": {
                "type": "string",
                "description": "open: the app or folder. type: the text. press: one chord, "
                "such as cmd+s or enter.",
            },
        },
        "required": ["action", "effect"],
    }
    return {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_STEPS,
                "items": step,
                "description": "In order.",
            },
            "confirmed": {
                "type": "boolean",
                "description": "true only after a result told you to ask the owner, and they "
                "clearly said yes to exactly these steps.",
            },
        },
        "required": ["steps"],
    }


def parse_batch(
    arguments: Mapping[str, Any],
    same_control: Callable[[Step, Step], bool] = lambda click, target: False,
) -> tuple[Step, ...]:
    """Every step, or `PlanError` - one bad step means nothing is sent. A step sent
    flat, without "steps" around it, is a batch of one: the model does that sometimes.
    `type` with a point becomes a click there and then the typing, but only the typing
    right after a click on the same thing; `same_control` says whether two points are on
    one control. A display that comes with `type` or `press` and no point says nothing
    and is dropped."""
    if isinstance(arguments, Mapping) and "action" in arguments and "steps" not in arguments:
        arguments = {"steps": [arguments]}
    steps = arguments.get("steps") if isinstance(arguments, Mapping) else None
    if not isinstance(steps, list) or set(arguments) != {"steps"}:
        raise PlanError(f'send only "steps", a list such as [{_EXAMPLES["click"]}]')
    if not 1 <= len(steps) <= MAX_STEPS:
        raise PlanError(f"send 1 to {MAX_STEPS} steps, not {len(steps)}")
    parsed: list[Step] = []
    for number, raw in enumerate(steps, start=1):
        if isinstance(raw, Mapping):
            raw = _as_sent_now(raw, number)
        if isinstance(raw, Mapping) and raw.get("action") in ("type", "press"):
            raw = dict(raw)
            takes = _TARGET if raw["action"] == "type" else ()
            target = {key: raw.pop(key) for key in takes if key in raw}
            display = {"display": raw.pop("display")} if "display" in raw else {}
            if target:
                click = {"action": "click", "effect": "none", **target, **display}
                first = _parse_step(click, number)
                before = parsed[-1] if parsed and parsed[-1].action == "click" else None
                # Already clicked by the step before: once more would wait for a new picture.
                if before is None or not (
                    _same_point(before, first) or same_control(before, first)
                ):
                    parsed.append(first)
        parsed.append(_parse_step(raw, number))
    return tuple(parsed)


def _as_sent_now(raw: Mapping[str, Any], number: int) -> Mapping[str, Any]:
    """Without the name and the number of a control, which are not used any more. A number
    with no point beside it is refused, in one sentence: there is nowhere to click."""
    if not any(key in raw for key in _NOT_USED):
        return raw
    points = raw.get("action") in (*_CLICKS, "type")
    if "mark" in raw and points and not ("x" in raw and "y" in raw):
        raise PlanError(f"step {number}: {NO_NUMBERS}")
    return {key: value for key, value in raw.items() if key not in _NOT_USED}


def _same_point(before: Step, click: Step) -> bool:
    there = (click.x, click.y, click.display or 1)
    return (before.x, before.y, before.display or 1) == there


def _parse_step(raw: Any, number: int) -> Step:
    action = raw.get("action") if isinstance(raw, Mapping) else None
    if not isinstance(action, str) or action not in ACTIONS:
        raise PlanError(
            f"step {number}: unknown action {action!r}; use one of {', '.join(ACTIONS)}, "
            f"such as {_EXAMPLES['scroll']}"
        )

    def refuse(problem: str) -> PlanError:
        return PlanError(f"step {number}: {problem}; a valid step is {_EXAMPLES[action]}")

    if action in _SAYS_NOTHING:
        raw = {key: value for key, value in raw.items() if key not in _SAYS_NOTHING[action]}
    extra = set(raw) - _FIELDS[action] - {"action", "effect"}
    if extra:
        raise refuse(f"{action} does not take {', '.join(sorted(map(str, extra)))}")
    effect = raw.get("effect")
    if not isinstance(effect, str) or effect not in EFFECTS:
        raise refuse(f"effect must be one of {', '.join(EFFECTS)}")

    if "display" in raw and not _is_int_within(raw["display"], 1, MAX_DISPLAYS):
        raise refuse(f"display must be an integer from 1 to {MAX_DISPLAYS}")
    for axis in ("x", "y"):
        if axis in raw and not _is_int_within(raw[axis], 0, GRID):
            raise refuse(f"{axis} must be an integer from 0 to {GRID}")
    if ("x" in raw) != ("y" in raw):
        raise refuse("x and y go together")

    if action in ("type", "open") and isinstance(raw.get("text"), str):
        try:
            raw["text"].encode("utf-8")
        except UnicodeEncodeError as error:
            raise refuse("text holds a lone surrogate, which cannot be typed") from error
    if action == "open" and not (isinstance(raw.get("text"), str) and raw["text"].strip()):
        raise refuse("open needs text: the name of an app or folder")
    if action in ("move", *_CLICKS) and "x" not in raw:
        raise refuse(f"{action} needs x and y")
    if action == "scroll" and not _is_int_within(raw.get("dy"), -SCROLL_LIMIT, SCROLL_LIMIT):
        raise refuse(f"dy must be an integer from -{SCROLL_LIMIT} to {SCROLL_LIMIT}")
    if action in ("type", "press"):
        text = raw.get("text")
        if not isinstance(text, str) or not 1 <= len(text) <= MAX_TYPE_CHARS:
            raise refuse(f"text must be 1 to {MAX_TYPE_CHARS} characters")
        if action == "press":
            try:
                parse_chord(text)
            except PlanError as error:
                raise refuse(str(error)) from error

    return Step(**raw)


def _is_int_within(value: Any, low: int, high: int) -> bool:
    # `bool` is an `int` to Python and is not a coordinate.
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def cut_for_fresh_look(steps: Sequence[Step]) -> tuple[tuple[Step, ...], int]:
    """(steps to run, how many were dropped). A click that follows an input in the
    same batch was aimed at a picture that input may have changed."""
    changed = False
    for index, step in enumerate(steps):
        if changed and step.action in _CLICKS:
            return tuple(steps[:index]), len(steps) - index
        changed = changed or step.action in _INPUTS
    return tuple(steps), 0


def parse_chord(text: str) -> Chord:
    """"cmd+shift+t" -> modifiers and exactly one key."""
    parts = [" ".join(part.split()) for part in text.lower().split("+")]
    *modifiers, key = [_ALIASES.get(part, part) for part in parts]
    if (
        key not in KEYS
        or any(modifier not in _MODIFIERS for modifier in modifiers)
        or len(set(modifiers)) != len(modifiers)
    ):
        raise PlanError(
            f"{text!r} is not one chord: modifiers (cmd, ctrl, alt, shift, meta) plus exactly "
            "one key (a letter, a digit, enter, escape, tab, space, backspace, delete, an "
            "arrow, home, end, pageup, pagedown, f1-f12, punctuation), such as cmd+shift+t"
        )
    return Chord(tuple(modifiers), key)


def asks_first(step: Step, control_name: str | None) -> bool:
    """Whether this step needs the owner's yes. The model's `effect` can add a
    question and can never remove one.

    Both `control_name`, the control the step resolved to, and the name the model
    asked for are judged.
    """
    if step.effect in ("pay", "delete"):
        return True
    for name in (control_name, step.name):
        # macOS hands out decomposed Hangul (file names), which the stems would miss.
        if name and _PAY_OR_DELETE.search(unicodedata.normalize("NFC", name)):
            return True
    if step.action == "press" and step.text is not None:
        return _deletes(parse_chord(step.text))
    return False


def _deletes(chord: Chord) -> bool:
    """Command (or meta) with either delete key, and shift+delete. A rule, not a
    list: cmd+alt+shift+backspace empties the Trash without asking."""
    if chord.key not in ("backspace", "delete"):
        return False
    if {"primary", "meta"} & set(chord.modifiers):
        return True
    return chord.key == "delete" and "shift" in chord.modifiers


def describe(step: Step) -> str:
    """One line, for the audit preview and the tool result."""
    parts = [step.action]
    if step.mark is not None:
        parts.append(f"#{step.mark}")
    if step.name is not None:
        parts.append(_quoted(step.name))
    if step.text is not None:
        parts.append(_quoted(step.text))
    if step.x is not None:
        parts.append(f"at ({step.x}, {step.y})")
        if step.display is not None:
            parts.append(f"on display {step.display}")
    if step.dy is not None:
        parts.append(f"dy={step.dy}")
    if step.effect != "none":
        parts.append(f"[{step.effect}]")
    return " ".join(parts)


def _quoted(value: str) -> str:
    # Cut before escaping, so the cut cannot split an escape.
    if len(value) > _SHOWN_CHARS:
        value = value[: _SHOWN_CHARS - 1] + "…"
    value = value.replace("\\", "\\\\").replace('"', '\\"')
    # `splitlines` also breaks on U+2028 and friends, which would split the row.
    return '"' + "\\n".join(value.splitlines()) + '"'

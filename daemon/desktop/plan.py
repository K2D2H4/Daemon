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
from dataclasses import dataclass, field, replace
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
_TARGET = ("mark", "name", "x", "y")

_FIELDS: dict[str, frozenset[str]] = {
    "open": frozenset({"text"}),
    "move": frozenset({"x", "y", "display"}),
    "click": frozenset({"mark", "name", "x", "y", "display"}),
    "double_click": frozenset({"mark", "name", "x", "y", "display"}),
    "right_click": frozenset({"mark", "name", "x", "y", "display"}),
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
}

_EXAMPLES = {
    "open": '{"action": "open", "effect": "none", "text": "Safari"}',
    "move": '{"action": "move", "effect": "none", "x": 500, "y": 20}',
    "click": '{"action": "click", "effect": "none", "mark": 12, "name": "Save"}',
    "double_click": '{"action": "double_click", "effect": "none", "x": 200, "y": 300}',
    "right_click": '{"action": "right_click", "effect": "none", "name": "report.pdf"}',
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
    name: str | None = None
    x: int | None = None
    y: int | None = None
    dy: int | None = None
    text: str | None = None
    mark: int | None = None  # a number drawn on the newest pictures
    display: int | None = None  # the one x and y are on, from 1; None means 1
    # The x, y and display that came beside a mark: where the name is to be looked for when the
    # mark is not on a control of that name (`BatchRunner.read`). With another of these it is the
    # same step.
    beside: tuple[int, int, int | None] | None = field(default=None, compare=False)
    # The number a point came with that is inside that number's control, when no control has
    # the name it came with: the point is clicked, and that control is judged with it.
    within: int | None = field(default=None, compare=False)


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
                "description": "What to do. wait pauses 400 ms.",
            },
            "effect": {
                "type": "string",
                "enum": list(EFFECTS),
                "description": "What this step does to the owner's data: pay, delete, send, "
                "move, run, agree, or none.",
            },
            "mark": {
                "type": "integer",
                "minimum": 1,
                "description": "Clicks, and type, which then clicks it first: the number on "
                "the control's own yellow tag in the newest pictures. Always with name. Many "
                "controls have no number: never guess one or use another control's, leave mark "
                "out and send name, x and y.",
            },
            "name": {
                "type": "string",
                "description": "The words you read on the control; without mark also those right "
                "beside it. Required with mark, and with x and y when the target has any text: "
                "it says what is pressed.",
            },
            "x": {
                "type": "integer",
                "description": "Only when the target has no number: 0-1000 across the newest "
                "picture of that display, from the left. Always with y.",
            },
            "y": {
                "type": "integer",
                "description": "As x: 0-1000 down, from the top.",
            },
            "display": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_DISPLAYS,
                "description": "The one x and y are on, as labelled in the pictures; 1, the main, "
                "when left out.",
            },
            "dy": {
                "type": "integer",
                "description": "scroll: -3000 to 3000, positive down; at x, y if sent.",
            },
            "text": {
                "type": "string",
                "description": "open: the app or folder. type: the text, up to 5000 "
                "characters. press: one chord, modifiers plus exactly one key, such as "
                "cmd+s or enter.",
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
                "description": "1 to 8 steps, in order. A click after an input waits for a new "
                "picture, so end the batch before it.",
            },
            "confirmed": {
                "type": "boolean",
                "description": "true only when a result told you to ask the owner first, "
                "and they have since clearly said yes to exactly these steps.",
            },
        },
        "required": ["steps"],
    }


def parse_batch(
    arguments: Mapping[str, Any],
    same_control: Callable[[Step, Step, bool], bool] = lambda click, target, same_point: False,
) -> tuple[Step, ...]:
    """Every step, or `PlanError` - one bad step means nothing is sent. A step sent
    flat, without "steps" around it, is a batch of one: the model does that sometimes.
    `type` with a target becomes a click on it and then the typing, but only the typing
    right after a click on the same thing; `same_control` says whether two clicks that
    name it differently are that, and is told when both came with one point. A display
    that comes with `type` or `press` and no target says nothing and is dropped."""
    if isinstance(arguments, Mapping) and "action" in arguments and "steps" not in arguments:
        arguments = {"steps": [arguments]}
    steps = arguments.get("steps") if isinstance(arguments, Mapping) else None
    if not isinstance(steps, list) or set(arguments) != {"steps"}:
        raise PlanError(f'send only "steps", a list such as [{_EXAMPLES["click"]}]')
    if not 1 <= len(steps) <= MAX_STEPS:
        raise PlanError(f"send 1 to {MAX_STEPS} steps, not {len(steps)}")
    parsed: list[Step] = []
    for number, raw in enumerate(steps, start=1):
        if isinstance(raw, Mapping) and raw.get("action") in ("type", "press"):
            raw = dict(raw)
            takes = _TARGET if raw["action"] == "type" else ()
            target = {key: raw.pop(key) for key in takes if key in raw}
            display = {"display": raw.pop("display")} if "display" in raw else {}
            if target:
                click = {"action": "click", "effect": "none", **target, **display}
                first = _parse_step(click, number)
                # Already clicked by the step before: once more would wait for a new picture.
                again = False
                if parsed and parsed[-1].action == "click":
                    before = parsed[-1]
                    same_point = _same_point(steps[number - 2], first)
                    bare = before.mark is None and before.name is None
                    again = (
                        _same_click(before, first)
                        or (same_point and bare)
                        or same_control(before, first, same_point)
                    )
                if not again:
                    parsed.append(first)
                elif parsed[-1].mark is not None:
                    # Whatever says what the number is may have come with the text.
                    before = parsed[-1]
                    point = None if first.x is None else (first.x, first.y, first.display)
                    parsed[-1] = replace(
                        before,
                        name=before.name or first.name,
                        beside=before.beside or first.beside or point,
                    )
        parsed.append(_parse_step(raw, number))
    return tuple(parsed)


def _same_click(before: Step, click: Step) -> bool:
    if click.mark is not None:
        return before.mark == click.mark and click.name in (None, before.name)
    return replace(before, effect="none") == click


def _same_point(before: Mapping[str, Any], click: Step) -> bool:
    """`before` as the model sent it: the point it gave beside a number is not in the step."""
    if click.mark is not None or click.name is not None:
        return False
    there = (before.get("x"), before.get("y"), before.get("display", 1))
    return there == (click.x, click.y, click.display or 1)


def _parse_step(raw: Any, number: int) -> Step:
    action = raw.get("action") if isinstance(raw, Mapping) else None
    if not isinstance(action, str) or action not in ACTIONS:
        raise PlanError(
            f"step {number}: unknown action {action!r}; use one of {', '.join(ACTIONS)}, "
            f"such as {_EXAMPLES['scroll']}"
        )

    def refuse(problem: str) -> PlanError:
        return PlanError(f"step {number}: {problem}; a valid step is {_EXAMPLES[action]}")

    if action in _CLICKS and "text" in raw and "name" not in raw:
        # The model puts the words on a control there too (8 of 76 sessions).
        raw = {"name" if key == "text" else key: value for key, value in raw.items()}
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
    if "mark" in raw:
        mark = raw["mark"]
        if not isinstance(mark, int) or isinstance(mark, bool) or mark < 1:
            raise refuse("mark must be a number drawn on the newest pictures")
        # What came with a mark says what it is meant to press, which the runner settles; so what is
        # unusable of that is dropped here and not refused.
        name = raw.get("name")
        named = isinstance(name, str) and name.strip()
        x, y = raw.get("x"), raw.get("y")
        point = _is_int_within(x, 0, GRID) and _is_int_within(y, 0, GRID)
        beside = (x, y, raw.get("display")) if point else None
        return Step(action, effect, name=name if named else None, mark=mark, beside=beside)

    if "name" in raw and not (isinstance(raw["name"], str) and raw["name"].strip()):
        raise refuse("name must be non-empty text")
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
    if action == "move" and "x" not in raw:
        raise refuse("move needs x and y")
    if action in _CLICKS and "name" not in raw and "x" not in raw:
        raise refuse(f"{action} needs a mark with its name, or a name, or x and y")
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

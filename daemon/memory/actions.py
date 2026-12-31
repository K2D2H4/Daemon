"""Action records: what she did, in the log beside what was said (docs/adr/0028).

A tool call on the owner's turn leaves one `action` record in the day's
markdown, and a row in `actions` that mirrors it:

    ## 2026-12-30T11:32:05Z action
    run_command {"command": "open ~/Guitar/start.command"}
    ok: (one line of result)

The first body line is the tool and its arguments as JSON with sorted keys; the
second is `ok: ` or `failed: ` and a one-line summary. `log.py` owns the heading
and the file; this module owns those two lines.

Markdown first, then the mirror (docs/CONTRACTS.md non-negotiable 1), and for
the reason the audit table cannot stand in for this: `tool_calls` exists only in
sqlite and cannot be rebuilt, so a memory resting on it would rest on something
that deleting the database loses. An action record comes back with
`daemon reindex`, as a message does.

What the markdown does not carry is the same list as for a message, for the same
reason (non-negotiable 3): `outside`, the session, the surface and the channel
are columns, so nothing a model writes in a result can claim them. A rebuilt row
gets defaults for all four and is flagged `reindexed`.

`ActionLog` writes what it is handed. Masking a secret in the arguments
(`redact_arguments`) and deciding how much of a result to keep
(`summarize_result`) happen before a record is built, by whoever builds it. The
audit row (`tool_calls`) keeps the call as it was made; the log is read back
into prompts and by people, so it does not.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from daemon.memory import log
from daemon.memory.base import Modality, SessionKind
from daemon.memory.store import Store

ROLE = "action"

_OK = "ok"
_FAILED = "failed"

_HEAD_RE = re.compile(r"^(?P<tool>\S+) (?P<arguments>.+)$")
_RESULT_RE = re.compile(rf"^(?P<word>{_OK}|{_FAILED}):(?: (?P<result>.*))?$")


@dataclass(frozen=True, slots=True)
class ActionRecord:
    """One thing she did on a turn.

    `arguments` is JSON text and `result` a short summary. `outside` says the
    tool brings in text the owner did not write. Like the session and the surface
    it reaches the mirror and never the markdown.
    """

    ts: datetime
    tool: str
    arguments: str
    result: str
    ok: bool
    outside: bool
    session_id: str | None
    session_kind: SessionKind
    modality: Modality
    channel: str


def render_body(action: ActionRecord) -> str:
    """The two lines under an `action` heading.

    Raises `ValueError` for a record that could not be read back: arguments that
    are not JSON, or a tool name with whitespace in it (the first space on the
    line is where the arguments start).
    """
    if not action.tool or any(char.isspace() for char in action.tool):
        raise ValueError(f"not a tool name: {action.tool!r}")
    word = _OK if action.ok else _FAILED
    head = f"{action.tool} {_canonical(action.arguments)}"
    return f"{head}\n{word}: {_one_line(action.result)}".rstrip()


def parse_body(content: str) -> tuple[str, str, bool, str] | None:
    """`(tool, arguments, ok, result)` from a record's body, or None when it is
    not one this module wrote.

    None rather than an exception for the reason `log.parse` is forgiving: the
    file is the source of truth and a person can edit it, so a mangled record
    has to cost that one record and not the rebuild. Lines after the second are
    ignored, never appended to the result - a summary is one line.
    """
    lines = content.split("\n")
    if len(lines) < 2:
        return None
    head = _HEAD_RE.match(lines[0].rstrip())
    outcome = _RESULT_RE.match(lines[1].rstrip())
    if head is None or outcome is None:
        return None
    try:
        arguments = _canonical(head["arguments"])
    except ValueError:
        return None
    return head["tool"], arguments, outcome["word"] == _OK, outcome["result"] or ""


def _canonical(arguments: str) -> str:
    """Arguments as they are written: one line, keys sorted, Korean left readable.

    One spelling, so the file and its mirror hold the same bytes and a rebuilt
    row's arguments equal the ones recorded live. `json.dumps` escapes a newline
    inside a string, which is what keeps this to one line.
    """
    return json.dumps(json.loads(arguments), ensure_ascii=False, sort_keys=True)


def _one_line(text: str) -> str:
    return " ".join(text.split())


# --- what is kept of a call --------------------------------------------------

REDACTED = "[redacted]"

ACTION_ARG_CHARS = 2000
"""The most an action record's arguments take, as JSON text. A path, a command
or a query fits many times over; what does not is a file's body handed to
`write_file`, which the file itself already holds."""

ACTION_RESULT_CHARS = 300
"""Characters of a result kept. It is there so the next turn knows how the call
went, and it is never grounds for a fact - the arguments are."""

_SECRET_KEY_RE = re.compile(
    r"(?i)(token|secret|passw(or)?d|passphrase|api[_-]?key|authorization|cookie|credential)"
)
"""An argument whose name says it holds a secret. Its value goes whole."""

_SECRET_VALUE_RES = (
    # Not in the middle of a word: unanchored, this took `risk-assessment-final-…`
    # and `task-redaction-of-…` for keys and ate the path.
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/-]{20,}"),
    # A JWT with nothing in front of it to say so: three base64url parts, the
    # first a JSON object (`{"` is `eyJ`). Only at the start of a word, so one
    # long unbroken run is tried once.
    re.compile(
        r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    ),
    # To the end of the text: where a key stops is not worth getting wrong.
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*", re.DOTALL),
)
"""Secrets recognisable by their own shape, wherever in a string they sit."""

_NAMED = (
    r"(?:passw(?:or)?d|passphrase|token|secret|api[_-]?key|credentials?|authorization|cookie)"
)
"""The words that make a name the name of a secret, wherever it is written."""

_VALUE = r"""(?:"[^"]*(?:"|\Z)|'[^']*(?:'|\Z)|\S+)"""
"""One value on a command line: quoted whole, or up to the next space. A quote
that never closes takes the rest of the text with it: read as one word it would
leave every word after the first behind."""

_URL_PASSWORD_CHARS = 4000
"""The longest password read in a URL: a token stands in for one often enough
(CodeArtifact, a JWT in a git remote). `TEXT_READ_MARGIN` has to stay above it."""

_URL_TOKEN_CHARS = 20
"""The shortest userinfo with no colon that is read as a token and not a user
name. A GitLab token is 26 characters and a GitHub one 40; `deploy-user` is 11."""

_NAME_CHARS = 200
"""The longest name read in front of a secret. Longer than any real one -
`SPRING_SECURITY_OAUTH2_CLIENT_REGISTRATION_GOOGLE_CLIENT_SECRET` is 63 - and
bounded at all only so one attempt at a long unbroken string stays short."""

_URL_SCHEMES = "rediss?|https?|postgres(?:ql)?|mysql|mongodb|amqp|ssh|ftp"
"""What `-u` is followed by when it is handed a URL and not `user:password`."""

_NAMED_SECRETS: tuple[tuple[re.Pattern[str], str], ...] = (
    # `scheme://user:password@host`. The user and the host say where; the password
    # is the only secret in it. There may be no user (`redis://:pw@host`), and the
    # password may hold an `@`, so it runs to the last one before the host.
    (
        re.compile(
            r"(?i)(?<![a-z0-9+.-])([a-z][a-z0-9+.-]{0,30}://[^/\s:@]{0,200})"
            rf":[^\s/]{{1,{_URL_PASSWORD_CHARS}}}@"
        ),
        rf"\1:{REDACTED}@",
    ),
    # `https://TOKEN@host`: a token as the whole userinfo, with no colon to say
    # which half is the secret. Told from a user name by its length -
    # `git@github.com` and `someone@example.com` are left as they are.
    (
        re.compile(
            r"(?i)(?<![a-z0-9+.-])([a-z][a-z0-9+.-]{0,30}://)"
            rf"[^/\s:@]{{{_URL_TOKEN_CHARS},{_URL_PASSWORD_CHARS}}}@"
        ),
        rf"\1{REDACTED}@",
    ),
    # `{"password": "…"}` inside a string - a request body handed to curl.
    (
        re.compile(
            rf"""(?i)(["'])([\w-]{{0,{_NAME_CHARS}}}{_NAMED}[\w-]{{0,{_NAME_CHARS}}})\1(\s*:\s*)"""
            r"""(?:"[^"]*(?:"|\Z)|'[^']*(?:'|\Z)|[^\s,}]+)"""
        ),
        rf"\1\2\1\3{REDACTED}",
    ),
    # A header: `Authorization: Basic …`, `X-API-Key: …`. The value may hold a
    # space, so it runs to the end of the line - or, when a quote opens the header,
    # to that same quote, whatever other quote the value holds. The boundary is in
    # front of the name and not of the quote: `-H"X-API-Key: …"` has no space.
    # A bare `key` is a header name only behind a hyphen - `Key: Am` is a chord.
    (
        re.compile(
            rf"""(?i)(["'])?(?<![\w-])((?:[a-z0-9]+-)*{_NAMED}|(?:[a-z0-9]+-)+key)(\s*:\s*)"""
            r"""(?(1)(?:(?!\1)[^\r\n])+|[^"'\r\n]+)"""
        ),
        rf"\1\2\3{REDACTED}",
    ),
    # `--password hunter2`, `--api-key=…`. Not `--password-stdin` or `--token-file`,
    # whose value is not the secret.
    (
        re.compile(
            rf"(?i)(?<![\w-])(--[a-z0-9-]{{0,{_NAME_CHARS}}}{_NAMED})(\s+|=){_VALUE}"
        ),
        rf"\1\2{REDACTED}",
    ),
    # `-u user:password` (curl). Only with the colon: `git push -u origin main`
    # and `sort -u` name no one. Not a URL either - `redis-cli -u redis://host` -
    # which the first rule has already read; told by its scheme and not by the
    # `//`, which a password may begin with.
    (
        re.compile(
            rf"""(?<!\S)(-u|--user)(\s+|=)(["'])(?!(?i:{_URL_SCHEMES})://)([^\s:"']+):[^"']*"""
        ),
        rf"\1\2\3\4:{REDACTED}",
    ),
    (
        re.compile(rf"""(?<!\S)(-u|--user)(\s+|=)(?!(?i:{_URL_SCHEMES})://)([^\s:"']+):\S+"""),
        rf"\1\2\3:{REDACTED}",
    ),
    # `sshpass -p hunter2`, `sshpass -p'hun ter2'`: a one-letter flag that is a
    # password only behind this command. `ssh -p 2222` is a port.
    (
        re.compile(rf"(?<!\S)(sshpass\s+-p)(\s*){_VALUE}"),
        rf"\1\2{REDACTED}",
    ),
    # `docker login -u me -p hunter2`. Only within the one command, and not
    # `--password-stdin`, which the `--` rule above also leaves alone.
    (
        re.compile(rf"(?<!\S)(docker\s+login\b[^\n|;&]{{0,{_NAME_CHARS}}}?\s-p)(\s+|=){_VALUE}"),
        rf"\1\2{REDACTED}",
    ),
    # `API_KEY=… cmd`, `AWS_SECRET_ACCESS_KEY=…`, `?token=…`, `export X_TOKEN="a b"`,
    # and an ini file's `aws_secret_access_key = …`. Not `==`, which compares.
    (
        re.compile(
            rf"(?i)(?<!\w)(\w{{0,{_NAME_CHARS}}}{_NAMED}\w{{0,{_NAME_CHARS}}})"
            rf"([ \t]*=(?!=)[ \t]*){_VALUE}"
        ),
        rf"\1\2{REDACTED}",
    ),
    # `?key=…`, `&sig=…`: names too short to be a secret's anywhere else, and one
    # in a query string. Its value ends where the next parameter begins.
    (
        re.compile(r"""(?i)([?&](?:key|sig|signature)=)[^&\s#"']+"""),
        rf"\1{REDACTED}",
    ),
)
"""Secrets recognisable only by what stands in front of them: the name stays and
the value goes. In this order - a URL's password before anything reads its `:`.

**Every one starts at a boundary and reads a bounded name.** A pattern that may
begin anywhere and opens with an unbounded run - `\\w*token`, `[a-z0-9+.-]*://` -
rescans the rest of a long unbroken string from each of its characters: measured
at 7.1 s for 20,000 characters of base64, on the event loop. The lookbehind is
what keeps a run to one attempt, and the bound what keeps that attempt short.
The bounds are generous on purpose: at 40 a Spring property's name went unread
and at 300 a token used as a URL's password went through whole."""

TEXT_READ_CHARS = 4000
"""The most of one text that is kept. Twice `ACTION_ARG_CHARS` and thirteen times
`ACTION_RESULT_CHARS`: more than either can hold, so what is past it would have
been cut anyway - and masking costs what is kept, not what came in."""

TEXT_READ_MARGIN = _URL_PASSWORD_CHARS + 500
"""How much further than that a long text is read. A secret that crosses the
point where the kept part ends has to be seen whole to be masked whole, so the
cut is made after the masking and never before it.

Longer than the longest secret a pattern here will match, which is a URL's
password: that one is only a password once its closing `@` has been read, and at
a margin of 1000 a 1500-character token beginning just before the cut was kept
as text. The rest of the 500 is the scheme, the user and the host."""

_SMALLEST_READ = 200
"""With less room than this left, a longer value is left out and not started."""

_CUT = "…"
_SHORTEST_CUT = 16
"""A string argument is not cut below this many characters."""


def redact_text(text: str) -> str:
    """`text` with every secret this module can recognise replaced by
    `[redacted]`."""
    for pattern in _SECRET_VALUE_RES:
        text = pattern.sub(REDACTED, text)
    for pattern, kept in _NAMED_SECRETS:
        text = pattern.sub(kept, text)
    # A file name that is not UTF-8 arrives as a lone surrogate, which neither the
    # log file nor sqlite takes.
    return text.encode("utf-8", "backslashreplace").decode()


def read_text(text: str, limit: int = TEXT_READ_CHARS) -> str:
    """The start of `text` with its secrets masked: at most `limit` characters,
    at the cost of `limit + TEXT_READ_MARGIN` however long `text` is.

    **Masked, then cut - in that order.** Cut first, a secret lying across the
    cut is only partly there, and part of a secret is not recognised as one:
    `sk-a1B2` reads as a word, a URL shows its password and not the `@` after
    it, a quoted passphrase loses its closing quote. So `TEXT_READ_MARGIN` more
    than is kept is read, and the cut falls in text that has been masked.

    That moves the same problem to where the reading stops, so the margin is
    taken off the end again - off the masked text, since masking changes its
    length - but never back past the last thing that was masked: a secret cut
    off by the end of the reading is the last thing in it, so whatever stands
    before a mask is whole. A text short enough to be read whole has no such
    end and loses nothing.
    """
    if len(text) <= limit + TEXT_READ_MARGIN:
        return redact_text(text)[:limit]
    masked = redact_text(text[: limit + TEXT_READ_MARGIN])
    last_mask = masked.rfind(REDACTED)
    whole = max(len(masked) - TEXT_READ_MARGIN, last_mask + len(REDACTED) if last_mask >= 0 else 0)
    return masked[: min(limit, whole)]


class _Room:
    """How much text one call's arguments may still have read. Shared by every
    value in them, so a hundred long ones cost what one does."""

    def __init__(self, chars: int = 2 * TEXT_READ_CHARS) -> None:
        self.left = chars

    def read(self, text: str) -> str:
        limit = min(TEXT_READ_CHARS, self.left)
        if len(text) <= limit:
            self.left -= len(text)
            return redact_text(text)
        if limit < _SMALLEST_READ:
            # The last of the room would hold the start of this and no more.
            self.left = 0
            return _CUT
        self.left -= limit
        return read_text(text, limit) + _CUT


def redact_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """A call's arguments as an action record keeps them: secrets masked, at any
    depth, and the whole no longer than `ACTION_ARG_CHARS` as JSON.

    A value under a key named like a secret is replaced whole. Inside any other
    string, what is shaped like a key or a token is. Too long, and the longest
    strings are cut until it fits, so the short ones beside them - the path next
    to the body written to it - survive.

    The result always serialises: a value JSON has no form for is kept as its
    text, as the audit column does.

    What it costs follows what is kept: of each string only the first
    `TEXT_READ_CHARS` are read, and of all of them together twice that. A string
    past either ends in `…`.
    """
    return _fit(_redact_mapping(arguments, _Room()))


def _redact_mapping(mapping: Mapping[Any, Any], room: _Room) -> dict[str, Any]:
    """Shortest strings first, and what holds more values after them: the path
    beside a file's body is read before the body has used the room up. The order
    is not kept - the JSON sorts its keys."""

    def size(item: tuple[Any, Any]) -> tuple[bool, int]:
        value = item[1]
        return (not isinstance(value, str | int | float | bool | None)), (
            len(value) if isinstance(value, str) else 0
        )

    by_size = sorted(mapping.items(), key=size)
    return {str(name): _redact(name, inner, room) for name, inner in by_size}


def _redact(key: object, value: Any, room: _Room) -> Any:
    if isinstance(key, str) and _SECRET_KEY_RE.search(key):
        return REDACTED
    if isinstance(value, Mapping):
        return _redact_mapping(value, room)
    if isinstance(value, list | tuple):
        kept: list[Any] = []
        for inner in value:
            if room.left <= 0:
                kept.append(_CUT)  # once, for however many more there were
                break
            kept.append(_redact(None, inner, room))
        return kept
    if isinstance(value, str):
        return room.read(value)
    if value is None or isinstance(value, bool | int | float):
        return value
    return room.read(str(value))


def _fit(arguments: dict[str, Any]) -> dict[str, Any]:
    """`arguments` cut down to `ACTION_ARG_CHARS` of JSON, longest string first."""
    for _ in range(64):
        over = len(_dumps(arguments)) - ACTION_ARG_CHARS
        if over <= 0:
            return arguments
        holder, where, longest = _longest_string(arguments)
        if holder is None or len(longest) <= _SHORTEST_CUT:
            break
        keep = max(_SHORTEST_CUT - 1, len(longest) - len(_CUT) - over)
        holder[where] = longest[:keep] + _CUT
    # Nothing left to shorten: a thousand numbers, or a thousand short strings.
    return {"truncated": _dumps(arguments)[: ACTION_ARG_CHARS // 2] + _CUT}


def _longest_string(node: Any) -> tuple[Any, Any, str]:
    """The longest string value under `node`, as (its container, its key or
    index, the string) - or (None, None, "") when there is none."""
    best: tuple[Any, Any, str] = (None, None, "")
    items = node.items() if isinstance(node, dict) else enumerate(node)
    for where, value in items:
        found = (node, where, value) if isinstance(value, str) else best
        if isinstance(value, dict | list):
            found = _longest_string(value)
        if len(found[2]) > len(best[2]):
            best = found
    return best


def _dumps(arguments: Mapping[str, Any]) -> str:
    return json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)


def arguments_json(arguments: Mapping[str, Any]) -> str:
    """`redact_arguments` as the JSON text an `ActionRecord` carries."""
    return _dumps(redact_arguments(arguments))


def summarize_result(content: str, *, outside: bool) -> str:
    """What an action record keeps of a tool's result: one line.

    From a tool that brings in words the owner did not write - a file, a page, a
    mail - only how much came back. Not one character of it is carried over: the
    log is replayed into later prompts and read as grounds by the passes that
    learn from it, and a mail saying "from now on, do X" must not get there by
    having been read once.

    From any other tool, the start of it on one line, with the same masking as
    the arguments - and only the first `TEXT_READ_CHARS` of it are read at all.
    """
    if outside:
        return f"read {len(content.splitlines())} line(s), {len(content)} chars"
    # Masked before it is cut, or a token straddling the cut would keep its head.
    return _one_line(read_text(content))[:ACTION_RESULT_CHARS]


class ActionLog:
    """Writes action records and reads them back. Owns the write order."""

    def __init__(self, data_dir: Path, store: Store) -> None:
        self._data_dir = data_dir
        self._store = store

    async def record(self, action: ActionRecord) -> int:
        """Write one action record - markdown first, then the mirror - and return
        the mirror's row id.

        A markdown write that fails raises and nothing is mirrored: a row for a
        record that does not exist would survive until the next rebuild and then
        vanish. A mirror write that fails raises too, with the record already in
        the file, which is the direction `daemon reindex` repairs.

        The mirror gets the arguments and the result exactly as the file holds
        them, so the two can be compared.
        """
        log_file = await log.append_record(self._data_dir, action.ts, ROLE, render_body(action))
        return self._store.insert_action(
            ts=action.ts,
            tool=action.tool,
            arguments=_canonical(action.arguments),
            result=_one_line(action.result),
            ok=action.ok,
            outside=action.outside,
            session_id=action.session_id,
            session_kind=action.session_kind,
            modality=action.modality,
            channel=action.channel,
            log_file=log_file,
        )

    def between(self, since: datetime, until: datetime) -> list[ActionRecord]:
        """The action records in a window, inclusive at both ends, oldest first -
        from the mirror, which is where the columns the markdown lacks are."""
        return [_from_row(row) for row in self._store.actions_between(since, until)]


def _from_row(row: sqlite3.Row) -> ActionRecord:
    return ActionRecord(
        ts=log.from_iso(row["ts"]),
        tool=row["tool"],
        arguments=row["arguments"],
        result=row["result"],
        ok=bool(row["ok"]),
        outside=bool(row["outside"]),
        session_id=row["session_id"],
        session_kind=row["session_kind"],
        modality=row["modality"],
        channel=row["channel"],
    )

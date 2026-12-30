"""Can the voice model fill a list-of-strings argument, or does it still fake it?

`daemon/tools/schema.py` withholds any tool with an argument that is not a scalar
from a voice session, because the native-audio model faked nested calls instead of
making them (evals/voice_write_nudge_spike.py). Slack's hosted MCP server puts its
search terms in `keywords: array<string>`, so all four Slack searches were withheld
and a spoken "오늘 슬랙에서 내 이름 멘션된 것 찾아줘" got "슬랙 연동 기능이 없어요"
(2026-12-30). A list of strings is not the structure that wall was measured on -
it is one value the model writes as `["a", "b"]` - and the voice model is newer.
This asks the live model, over the audio path, before the gate is relaxed.

Two cells, same crowded voice set (the voice-filtered padding plus every Slack tool
that passes today's gate), same Korean TTS utterances:

  1. SHIPPED      -> today's gate: the four searches are withheld. Expect 0 search
                     calls (a non-zero here means the harness is lying).
  2. WITH SEARCH  -> the four searches added with Slack's real schemas, untouched.

Two utterances, because the searches can be filled two ways:

  - mention: a filter-only search (`filters: to:<@me>`), `keywords` may be [] or absent
  - topic:   a subject search, which needs `keywords` filled with the word

A call counts as **well formed** only if `keywords`, when present, is a real list of
strings (not a string that looks like one), and at least one of `keywords` /
`filters` carries something. For the topic utterance it must also carry the subject
word, so a hollow call does not pass on name alone.

    python3 -m evals.voice_array_args_spike             # N=20 with, 4 shipped, per utterance
    python3 -m evals.voice_array_args_spike --runs 10 --control-runs 2

**What it found (2026-12-30, `gemini-live-1`, 104/108 tools):** shipped **0/4** and
**0/4** (the harness is honest). With the searches: topic **20/20** called, **20/20**
well formed, every one `keywords: ["예산"]`. Mention **11/20** called, **11/20** well
formed. **Every one of the 31 calls that carried `keywords` filled it as a real list
of strings; none faked it.**

The 9 mention misses are not that wall, and the number under-reads production. Each
one called `slack_read_user_profile` first (it wanted the owner's own id, a sensible
first step), and this harness answers every non-search call with `{"ok": true}`, so
it got no id and stopped. Read the mention cell as "reaches for a search when it has
what it needs", not as an 11/20 ceiling.

Needs GEMINI_API_KEY and DAEMON_GEMINI_LIVE_MODEL (read from ./.env). Nothing reaches
Slack: every call is answered with a fabricated result, and only the call and its
arguments are recorded. The Slack schemas are a snapshot in
evals/fixtures/slack_mcp_tools.json (the owner's user id replaced by Slack's own
example id). Not a test - it needs a key and the network (tests/CLAUDE.md).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from evals.m0_voice_spike import RECOMMENDED_MODEL, _load_env
from evals.voice_write_nudge_spike import (
    MAX_TURNS,
    TURN_BUDGET_S,
    _feed,
    _seed,
    _tts_pcm,
    _voice_filtered_specs,
)

FIXTURE = Path(__file__).parent / "fixtures" / "slack_mcp_tools.json"
SERVER = "slack"
SEARCHES = (
    "slack_search_public",
    "slack_search_public_and_private",
    "slack_search_channels",
    "slack_search_users",
)

UTTERANCES = {
    "mention": ("오늘 슬랙에서 내 이름 멘션된 것들 좀 찾아줄래?", ()),
    "topic": ("슬랙에서 예산 얘기 나온 거 찾아줘.", ("예산", "budget")),
}
"""(what is said, subject words a topic call must carry). Plain Korean, no acronym:
macOS TTS mangles those and a mangled transcript reads as a refusal."""


def _slack_specs() -> tuple[list[Any], list[Any]]:
    """(the Slack tools today's gate lets through, the four searches) as the bridge
    would register them - `slack__` prefix, Slack's own schema forwarded untouched."""
    from daemon.llm.base import ToolSpec
    from daemon.tools.mcp import NAME_SEPARATOR
    from daemon.tools.schema import is_flat_schema

    tools = json.loads(FIXTURE.read_text(encoding="utf-8"))
    flat: list[Any] = []
    searches: list[Any] = []
    for name, tool in tools.items():
        spec = ToolSpec(
            name=f"{SERVER}{NAME_SEPARATOR}{name}",
            description=tool["description"],
            parameters=tool["inputSchema"],
        )
        if name in SEARCHES:
            searches.append(spec)
        elif is_flat_schema(spec.parameters):
            flat.append(spec)
    assert len(searches) == len(SEARCHES), "the fixture lost a search tool"
    return flat, searches


def _answer(name: str) -> str:
    if "search" in name:
        return json.dumps(
            {
                "results": [
                    {
                        "channel": "#general",
                        "user": "동료",
                        "text": "회의 자료 확인 부탁드려요",
                        "ts": "1798600000.000100",
                    }
                ]
            },
            ensure_ascii=False,
        )
    return '{"ok": true}'


def _well_formed(args: dict[str, Any], subject: tuple[str, ...]) -> tuple[bool, str]:
    keywords = args.get("keywords")
    filters = str(args.get("filters") or "").strip()
    query = str(args.get("query") or "").strip()  # slack_search_users/channels use `query`
    if keywords is not None:
        if not isinstance(keywords, list) or not all(isinstance(k, str) for k in keywords):
            return False, f"keywords is {type(keywords).__name__}, not a list of strings"
    carried = bool(keywords) or bool(filters) or bool(query)
    if not carried:
        return False, "no keywords, filters or query"
    if subject:
        text = " ".join(
            [*(keywords or []), filters, query, str(args.get("natural_language_query") or "")]
        )
        if not any(word in text.lower() for word in subject):
            return False, "subject word missing"
    return True, ""


async def _run_once(
    api_key: str, model: str, system_instruction: str, specs: list[Any], pcm: bytes
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    from daemon.llm.base import ToolCall
    from daemon.tools.base import ToolResult
    from daemon.voice.base import Transcript
    from daemon.voice.gemini_live import GeminiLiveSession

    called: list[str] = []
    search_args: list[dict[str, Any]] = []
    said: list[str] = []
    session = GeminiLiveSession(
        api_key=api_key,
        model=model,
        system_instruction=system_instruction,
        tools=specs,
        start_sensitivity="high",
        end_sensitivity="high",
    )
    async with session:
        await _feed(session, pcm)
        for _ in range(MAX_TURNS):
            got = False
            try:
                async with asyncio.timeout(TURN_BUDGET_S):
                    async for event in session.receive():
                        got = True
                        if isinstance(event, ToolCall):
                            called.append(event.name)
                            if event.name.split("__", 1)[-1] in SEARCHES:
                                search_args.append(dict(event.arguments))
                            await session.send_tool_response(
                                [
                                    ToolResult(
                                        call_id=event.id,
                                        name=event.name,
                                        content=_answer(event.name),
                                    )
                                ]
                            )
                        elif isinstance(event, Transcript) and event.role == "assistant":
                            said.append(event.text)
            except TimeoutError:
                break
            if not got or search_args:
                break
    return called, search_args, said


async def _cell(
    api_key: str,
    model: str,
    label: str,
    system_instruction: str,
    specs: list[Any],
    pcm: bytes,
    subject: tuple[str, ...],
    runs: int,
) -> tuple[int, int, int]:
    """Returns (runs that completed, search calls, well-formed search calls)."""
    done = hits = good = 0
    print(f"\n=== {label} ===")
    for n in range(1, runs + 1):
        try:
            called, search_args, said = await _run_once(
                api_key, model, system_instruction, specs, pcm
            )
        except Exception as exc:  # noqa: BLE001 - a spike reports rather than raises
            print(
                f"  run {n}: ERROR {type(exc).__name__}: {exc}  (key leaked: {api_key in str(exc)})"
            )
            continue
        done += 1
        hit = bool(search_args)
        hits += hit
        ok, why = _well_formed(search_args[0], subject) if hit else (False, "")
        good += ok
        tail = (said[-1][:50] + "…") if said else "(no transcript)"
        verdict = "OK" if ok else ("BAD " + why if hit else "no search")
        shown = json.dumps(search_args[0], ensure_ascii=False)[:160] if hit else "-"
        print(
            f"  run {n}: {verdict:32} | tools={called or '[]'} | args={shown} | said={tail!r}"
        )
    print(f"  --> {hits}/{done} searched, {good}/{done} well formed")
    return done, hits, good


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=20, help="sessions per utterance, with search")
    parser.add_argument(
        "--control-runs", type=int, default=4, help="sessions per utterance, shipped"
    )
    parser.add_argument("--crowd", type=int, default=80, help="padding tool declarations")
    args = parser.parse_args()

    _load_env()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY is not set. Put it in .env and run again.")
        return 1
    model = os.environ.get("DAEMON_GEMINI_LIVE_MODEL", "").strip() or RECOMMENDED_MODEL

    from daemon.companion import TOOL_CONTRACT

    system_instruction = f"{_seed()}\n\n{TOOL_CONTRACT}"
    flat_slack, searches = _slack_specs()
    shipped = [*_voice_filtered_specs(args.crowd), *flat_slack]
    with_search = [*shipped, *searches]
    print(f"key: ...{api_key[-4:]}   model: {model}")
    print(f"tools: {len(shipped)} shipped / {len(with_search)} with the four searches")

    rows = []
    for key, (utterance, subject) in UTTERANCES.items():
        pcm = _tts_pcm(utterance)
        print(f"\n##### {key}: {utterance!r}")
        c = await _cell(
            api_key,
            model,
            f"{key} 1. SHIPPED (expect 0)",
            system_instruction,
            shipped,
            pcm,
            subject,
            args.control_runs,
        )
        w = await _cell(
            api_key,
            model,
            f"{key} 2. WITH SEARCH",
            system_instruction,
            with_search,
            pcm,
            subject,
            args.runs,
        )
        rows.append((key, c, w))

    print("\n================ verdict ================")
    for key, c, w in rows:
        print(
            f"{key:8} shipped: {c[1]}/{c[0]} searched   |   with search: "
            f"{w[1]}/{w[0]} searched, {w[2]}/{w[0]} well formed"
        )
    if any(c[1] for _, c, _ in rows):
        print("=> A withheld tool was called. The harness is lying; fix it first.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

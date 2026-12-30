"""`web_search`: she looks something up, and code runs the search.

One tool name on two kinds of turn. This module holds what both share - the result
shape, the `Searcher` protocol, the bounds on a query - and the owner-turn tool. The
wake's tool is `proactivity/wake_tools.py:WebSearch`, which adds the wake's ids,
journal and nonce.

The search itself is a `Searcher` handed in by `app.py`: today a separate Gemini
request with Google Search grounding (`llm/providers/gemini_search.py`), never a
built-in tool mixed into her own turn. What leaves the machine is one short query
string; what comes back is text other people wrote, so it reaches her inside a fence
and `daemon/reflection.py` does not let it become a remembered fact.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

from daemon.llm.base import ToolSpec
from daemon.proactivity.judge import has_url
from daemon.tools import turn
from daemon.tools.base import Risk, ToolError
from daemon.tools.browser import fence

NAME = "web_search"

MAX_QUERY_CHARS = 80
MAX_RESULTS = 5
MAX_TITLE_CHARS = 80
MAX_SNIPPET_CHARS = 200

MAX_SEARCHES_PER_TURN = 5
"""Searches in one owner turn. A question that compares two things needs two or
three; five leaves room for a retry and still bounds what one message can spend. A
wake has its own, smaller cap (`wake_tools.MAX_SEARCHES_PER_WAKE`)."""

_PREVIEW_CHARS = 120


@dataclass(frozen=True, slots=True)
class SearchResult:
    title: str
    url: str
    """The page's own address, or "" when it could not be established."""
    snippet: str


class SearchUnavailable(Exception):
    """The search could not run: refused (a quota included), unreachable, too slow.

    Distinct from an empty list, which means it ran and found nothing. The message is
    a short reason for the log, never the query or an upstream body.
    """


class Searcher(Protocol):
    async def search(self, query: str) -> list[SearchResult]:
        """Results for `query`; `[]` when the search ran and found nothing.

        Raises `SearchUnavailable`, and nothing else, when it could not run. Never
        logs the query: it is the model's wording and may quote the owner."""
        ...


GROUNDING_REDIRECT_HOST = "vertexaisearch.cloud.google.com"


def is_grounding_redirect(url: str) -> bool:
    """Whether `url` is one of grounding's redirect addresses rather than a page's."""
    try:
        host = (urlsplit(url).hostname or "").rstrip(".").lower()
    except ValueError:
        return False
    return host == GROUNDING_REDIRECT_HOST or host.endswith("." + GROUNDING_REDIRECT_HOST)


def page_address(url: str) -> str:
    """`url`, or "" for a grounding redirect address. Both tools pass every result
    through this, so that no redirect address is shown, stored or sent whichever
    `Searcher` produced it."""
    return "" if is_grounding_redirect(url) else url


UNAVAILABLE = (
    "Search is unavailable right now, so nothing was looked up. Say that you could "
    "not check, rather than guessing; do not retry in this turn."
)


def checked_query(arguments: Mapping[str, Any]) -> str:
    """The query, whitespace collapsed, or a `ToolError` saying what to send instead.

    The query is the one thing a search sends off the machine, so it is what is
    bounded: a few words, never an address.
    """
    value = arguments.get("query")
    if not isinstance(value, str):
        raise ToolError("`query` must be a string.")
    query = " ".join(value.split())
    if not query:
        raise ToolError("`query` is empty. Write a few words to search for.")
    if len(query) > MAX_QUERY_CHARS:
        raise ToolError(
            f"The query is {len(query)} characters; at most {MAX_QUERY_CHARS}. "
            "Search for a few words, not a sentence."
        )
    if has_url(query):
        raise ToolError(
            "The query looks like an address. Search for words; a link, a domain "
            "or a handle is never sent."
        )
    return query


def result_line(result: SearchResult) -> str:
    parts = (result.snippet, page_address(result.url))
    tail = "".join(f" | {part}" for part in parts if part)
    return f"{result.title}{tail}"


class WebSearch:
    """The owner-turn tool. `safe` like `fetch_page`: it reads, and changes nothing."""

    risk: Risk = "safe"
    brings_outside_content = True
    spec = ToolSpec(
        name=NAME,
        description=(
            "Search the web with a short query you write (at most 80 characters, no "
            "addresses). Use it instead of guessing when the answer depends on recent "
            "events or on a fact you are not sure of: news, prices, releases, "
            "schedules, anything that may have changed since you were trained. Do not "
            "search for what you plainly know. Each result is a title, a short "
            f"excerpt and the page's address. At most {MAX_SEARCHES_PER_TURN} searches "
            "per turn."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A few words to search for."}
            },
            "required": ["query"],
        },
    )

    def __init__(self, searcher: Searcher) -> None:
        self._searcher = searcher

    def preview(self, arguments: Mapping[str, Any]) -> str:
        query = " ".join(str(arguments.get("query", "")).split())
        return f"{NAME}: {query[:_PREVIEW_CHARS]}"

    async def run(self, arguments: Mapping[str, Any]) -> str:
        query = checked_query(arguments)
        if turn.count(NAME) >= MAX_SEARCHES_PER_TURN:
            raise ToolError(
                f"Already searched {MAX_SEARCHES_PER_TURN} times in this turn. "
                "Answer with what you have."
            )
        # Counted before the call: a search that fails has still left the machine.
        turn.add(NAME)
        try:
            results = (await self._searcher.search(query))[:MAX_RESULTS]
        except SearchUnavailable:
            # A `ToolError`, so the audit row says the call failed and the admin's
            # count of searches leaves it out.
            raise ToolError(UNAVAILABLE) from None
        if not results:
            return "(No results: the search ran and found nothing. Say so rather than guessing.)"
        lines = "\n".join(f"- {result_line(result)}" for result in results)
        return fence(
            "Search results, one per line: title | excerpt | address.\n" + lines,
            source="web search",
        )

    async def aclose(self) -> None:
        closer = getattr(self._searcher, "aclose", None)
        if closer is not None:
            await closer()

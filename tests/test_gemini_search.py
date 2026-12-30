"""The grounded search: one Gemini request with `google_search`, and real addresses.

No network: `httpx.MockTransport` answers both the API and the redirects.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from daemon.llm.providers import gemini_search
from daemon.llm.providers.gemini_search import GeminiSearch
from daemon.tools.web_search import SearchResult

KEY = "AIza-test-key"
REDIRECT = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/"


def grounded(*chunks: tuple[str, str], supports: tuple[tuple[str, tuple[int, ...]], ...] = ()):
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": "요약"}]},
                "groundingMetadata": {
                    "webSearchQueries": ["q1", "q2"],
                    "groundingChunks": [{"web": {"uri": u, "title": t}} for t, u in chunks],
                    "groundingSupports": [
                        {"segment": {"text": text}, "groundingChunkIndices": list(indices)}
                        for text, indices in supports
                    ],
                },
            }
        ]
    }


class Web:
    """The API and every other host, as one transport that records what was asked."""

    def __init__(
        self,
        reply: Any,
        *,
        hops: dict[str, str] | None = None,
        status: int = 200,
        other: Callable[[httpx.Request], httpx.Response] | None = None,
    ) -> None:
        self.reply = reply
        self.hops = hops or {}
        self.status = status
        self.other = other
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(self.status, json=self.reply)
        url = str(request.url)
        if url in self.hops:
            return httpx.Response(302, headers={"location": self.hops[url]})
        if self.other is not None:
            return self.other(request)
        return httpx.Response(200)

    @property
    def api(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.host == "generativelanguage.googleapis.com"]

    @property
    def elsewhere(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.host != "generativelanguage.googleapis.com"]


class Unread(httpx.AsyncByteStream):
    async def __aiter__(self):
        raise AssertionError("the body was read")
        yield b""


def searcher(web: Web, **kwargs: Any) -> GeminiSearch:
    client = httpx.AsyncClient(transport=httpx.MockTransport(web))
    return GeminiSearch(KEY, model="gemini-3.8-flash", client=client, **kwargs)


async def test_one_separate_request_with_google_search_and_nothing_else() -> None:
    web = Web(grounded())

    await searcher(web, thinking_level="low").search("MuseTalk 립싱크")

    (request,) = web.api
    assert request.url.path.endswith("/models/gemini-3.8-flash:generateContent")
    assert request.headers["x-goog-api-key"] == KEY
    assert KEY not in str(request.url)
    payload = json.loads(request.content)
    assert payload["tools"] == [{"google_search": {}}], "no function declarations beside it"
    assert payload["contents"] == [{"role": "user", "parts": [{"text": "MuseTalk 립싱크"}]}]
    assert payload["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}


async def test_chunks_become_results_with_resolved_addresses_and_snippets() -> None:
    web = Web(
        grounded(
            ("reuters.com", REDIRECT + "aaa"),
            ("연합뉴스", REDIRECT + "bbb"),
            supports=(
                ("MuseTalk 1.6이 공개됐다.", (0,)),
                ("실시간 립싱크가 빨라졌다.", (0, 1)),
            ),
        ),
        hops={
            REDIRECT + "aaa": "https://www.reuters.com/tech/musetalk",
            REDIRECT + "bbb": "https://www.yna.co.kr/view/1",
        },
    )

    results = await searcher(web).search("MuseTalk")

    assert results == [
        SearchResult(
            "reuters.com",
            "https://www.reuters.com/tech/musetalk",
            "MuseTalk 1.6이 공개됐다. 실시간 립싱크가 빨라졌다.",
        ),
        SearchResult("연합뉴스", "https://www.yna.co.kr/view/1", "실시간 립싱크가 빨라졌다."),
    ]
    assert all(r.method == "HEAD" for r in web.elsewhere)
    assert all("x-goog-api-key" not in r.headers for r in web.elsewhere), (
        "the key goes to the API and to nobody else"
    )


async def test_a_redirect_that_cannot_be_resolved_keeps_the_result_and_drops_the_address() -> None:
    def refuses(request: httpx.Request) -> httpx.Response:
        if request.url.host == "vertexaisearch.cloud.google.com":
            raise httpx.ConnectTimeout("slow", request=request)
        return httpx.Response(200)

    web = Web(
        grounded(("reuters.com", REDIRECT + "aaa"), supports=(("새 소식", (0,)),)), other=refuses
    )

    results = await searcher(web).search("MuseTalk")

    assert results == [SearchResult("reuters.com", "", "새 소식")]


async def test_no_redirect_address_ever_comes_back() -> None:
    """Whatever goes wrong on the way: a loop, a dead end on the redirector, a hop to
    another redirect address."""
    web = Web(
        grounded(
            ("loop", REDIRECT + "loop"),
            ("dead", REDIRECT + "dead"),
            ("chain", REDIRECT + "chain"),
        ),
        hops={
            REDIRECT + "loop": REDIRECT + "loop",
            REDIRECT + "chain": "https://vertexaisearch.cloud.google.com/other",
        },
    )

    results = await searcher(web).search("MuseTalk")

    assert [r.title for r in results] == ["loop", "dead", "chain"]
    assert all(r.url == "" for r in results)


async def test_get_is_the_fallback_when_head_is_refused_and_the_body_is_not_read() -> None:
    def no_head(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(405)
        if str(request.url) == REDIRECT + "aaa":
            return httpx.Response(302, headers={"location": "https://example.com/article"})

        return httpx.Response(200, stream=Unread())

    web = Web(grounded(("제목", REDIRECT + "aaa")), other=no_head)

    (result,) = await searcher(web).search("MuseTalk")

    assert result.url == "https://example.com/article"
    assert [r.method for r in web.elsewhere][:2] == ["HEAD", "GET"]


async def test_hops_are_capped_and_the_last_real_address_reached_is_kept() -> None:
    hops = {REDIRECT + "aaa": "https://example.com/0"}
    hops |= {f"https://example.com/{n}": f"https://example.com/{n + 1}" for n in range(20)}
    web = Web(grounded(("제목", REDIRECT + "aaa")), hops=hops)

    (result,) = await searcher(web).search("MuseTalk")

    assert len(web.elsewhere) == gemini_search.MAX_HOPS
    assert result.url == f"https://example.com/{gemini_search.MAX_HOPS - 2}"


@pytest.mark.parametrize(
    "target",
    [
        "ftp://example.com/file",
        "file:///etc/passwd",
        "http://127.0.0.1:18787/admin",
        "http://localhost/x",
        "http://192.168.0.1/router",
        "http://[::1]/x",
        "javascript:alert(1)",
    ],
)
async def test_only_public_http_addresses_are_followed_or_kept(target: str) -> None:
    web = Web(grounded(("제목", REDIRECT + "aaa")), hops={REDIRECT + "aaa": target})

    (result,) = await searcher(web).search("MuseTalk")

    assert result.url == ""
    assert len(web.elsewhere) == 1, "the hop that led there, and nothing sent to it"


async def test_a_hop_off_the_public_web_keeps_the_article_it_came_from() -> None:
    web = Web(
        grounded(("제목", REDIRECT + "aaa")),
        hops={
            REDIRECT + "aaa": "https://example.com/article",
            "https://example.com/article": "http://127.0.0.1:18787/admin",
        },
    )

    (result,) = await searcher(web).search("MuseTalk")

    assert result.url == "https://example.com/article"


async def test_an_address_that_is_already_real_is_kept_without_a_request() -> None:
    web = Web(grounded(("제목", "https://example.com/direct")))

    (result,) = await searcher(web).search("MuseTalk")

    assert result.url == "https://example.com/direct"
    assert web.elsewhere == []


async def test_results_are_capped_one_line_each_and_untitled_ones_dropped() -> None:
    chunks = [("제\n목" + "가" * 200, f"https://example.com/{n}") for n in range(8)]
    chunks.insert(0, ("  ", "https://example.com/untitled"))
    web = Web(grounded(*chunks, supports=(("줄1\n줄2" + "나" * 500, (1,)),)))

    results = await searcher(web).search("MuseTalk")

    assert len(results) == 5
    assert all(len(r.title) == 80 and "\n" not in r.title for r in results)
    assert len(results[0].snippet) == 200 and "\n" not in results[0].snippet
    assert results[0].url == "https://example.com/0"


async def test_a_long_reply_does_not_fan_out_into_a_request_per_chunk() -> None:
    chunks = [(f"제목 {n}", REDIRECT + str(n)) for n in range(30)]
    hops = {REDIRECT + str(n): f"https://example.com/{n}" for n in range(30)}
    web = Web(grounded(*chunks), hops=hops)

    results = await searcher(web).search("MuseTalk")

    assert len(results) == 5
    assert len(web.elsewhere) <= 10 * 2, "ten addresses followed, two requests each"


async def test_two_chunks_for_one_article_are_one_result() -> None:
    web = Web(
        grounded(("a", REDIRECT + "1"), ("b", REDIRECT + "2")),
        hops={
            REDIRECT + "1": "https://example.com/article",
            REDIRECT + "2": "https://example.com/article",
        },
    )

    results = await searcher(web).search("MuseTalk")

    assert [r.title for r in results] == ["a"]


@pytest.mark.parametrize(
    "reply",
    [
        {},
        {"candidates": []},
        {"candidates": [{"content": {"parts": [{"text": "검색 안 함"}]}}]},
        {"candidates": [{"groundingMetadata": {"groundingChunks": "nope"}}]},
        {"candidates": [{"groundingMetadata": {"groundingChunks": [3, {"web": None}]}}]},
        ["not", "an", "object"],
    ],
)
async def test_a_reply_with_nothing_usable_is_no_results(reply: Any) -> None:
    assert await searcher(Web(reply)).search("MuseTalk") == []


@pytest.mark.parametrize("status", [400, 403, 429, 500])
async def test_a_refused_request_is_no_results_and_the_key_is_not_logged(
    status: int, caplog: pytest.LogCaptureFixture
) -> None:
    web = Web({"error": {"message": f"bad key {KEY}"}}, status=status)

    with caplog.at_level(logging.DEBUG, logger="daemon"):
        assert await searcher(web).search("주인의 비밀 질문") == []

    assert KEY not in caplog.text
    assert "주인의 비밀 질문" not in caplog.text


async def test_an_unreachable_api_is_no_results() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(down))

    assert await GeminiSearch(KEY, model="m", client=client).search("MuseTalk") == []


async def test_the_query_is_not_logged_but_the_count_is(caplog: pytest.LogCaptureFixture) -> None:
    web = Web(grounded(("제목", "https://example.com/a")))

    with caplog.at_level(logging.INFO, logger="daemon"):
        await searcher(web).search("주인의 비밀 질문")

    assert "주인의 비밀 질문" not in caplog.text
    assert "2 grounding queries" in caplog.text, "what grounding bills is the queries the model ran"


def test_no_key_is_refused_at_construction() -> None:
    with pytest.raises(ValueError):
        GeminiSearch("", model="gemini-3.8-flash")

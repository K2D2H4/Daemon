"""The grounded search: one Gemini request with `google_search`, and real addresses.

No network: `httpx.MockTransport` answers both the API and the redirects, and a
fake resolver answers DNS.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from daemon.llm.providers import gemini_search
from daemon.llm.providers.gemini_search import GeminiSearch
from daemon.tools.web_search import SearchResult, SearchUnavailable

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


PUBLIC = "93.184.216.34"


def dns(**names: str | list[str]):
    """A resolver that knows `names` (dots written as `__`) and calls every other
    name public. Records what it was asked."""
    table = {name.replace("__", "."): value for name, value in names.items()}
    asked: list[str] = []

    async def resolve(host: str) -> list[str]:
        asked.append(host)
        value = table.get(host, PUBLIC)
        if value == "":
            raise OSError("no such host")
        return [value] if isinstance(value, str) else list(value)

    resolve.asked = asked  # type: ignore[attr-defined]
    return resolve


def searcher(web: Any, **kwargs: Any) -> GeminiSearch:
    client = httpx.AsyncClient(transport=httpx.MockTransport(web))
    kwargs.setdefault("resolver", dns())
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
    """The search ran. That it found nothing is an answer, not a failure."""
    assert await searcher(Web(reply)).search("MuseTalk") == []


@pytest.mark.parametrize("status", [400, 403, 429, 500])
async def test_a_refused_request_is_unavailable_not_empty_and_the_key_is_not_logged(
    status: int, caplog: pytest.LogCaptureFixture
) -> None:
    """429 is the quota running out. Read as "no results", she would tell the owner
    there was no news."""
    web = Web({"error": {"message": f"bad key {KEY}"}}, status=status)

    with caplog.at_level(logging.DEBUG, logger="daemon"), pytest.raises(SearchUnavailable) as why:
        await searcher(web).search("주인의 비밀 질문")

    assert str(why.value) == f"HTTP {status}"
    assert KEY not in caplog.text and KEY not in str(why.value)
    assert "주인의 비밀 질문" not in caplog.text


async def test_an_unreachable_api_is_unavailable() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    with pytest.raises(SearchUnavailable):
        await searcher(down).search("MuseTalk")


async def test_a_reply_that_is_not_json_is_unavailable() -> None:
    def garbled(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>proxy</html>")

    with pytest.raises(SearchUnavailable):
        await searcher(garbled).search("MuseTalk")


async def test_an_api_that_never_answers_is_unavailable_within_the_search_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gemini_search, "SEARCH_TIMEOUT", 0.2)

    async def silent(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(30)
        return httpx.Response(200, json={})

    started = time.perf_counter()
    with pytest.raises(SearchUnavailable):
        await searcher(silent).search("MuseTalk")

    assert time.perf_counter() - started < 2


# --- the clock bounds a chain, not the far end --------------------------------


class Trickle(httpx.AsyncByteStream):
    """A body that never ends, like the headers a slow server never finishes."""

    async def __aiter__(self):
        while True:
            await asyncio.sleep(0.05)
            yield b"."


def stalling(reply: Any, stall: str):
    """The API answers; any request to host `stall` takes 30 seconds to start
    answering, which is what httpx's per-read timeout does not bound."""

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(200, json=reply)
        if request.url.host == stall:
            await asyncio.sleep(30)
        if str(request.url).startswith(REDIRECT):
            return httpx.Response(302, headers={"location": "https://example.com/article"})
        return httpx.Response(200, stream=Trickle())

    return handler


async def test_a_redirector_that_never_answers_costs_one_hop_not_the_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gemini_search, "HOP_TIMEOUT", 0.2)
    monkeypatch.setattr(gemini_search, "RESOLVE_BUDGET", 0.5)
    reply = grounded(("느린 것", REDIRECT + "a"), ("또 느린 것", REDIRECT + "b"))

    started = time.perf_counter()
    results = await searcher(stalling(reply, "vertexaisearch.cloud.google.com")).search("x")
    elapsed = time.perf_counter() - started

    assert [(r.title, r.url) for r in results] == [("느린 것", ""), ("또 느린 것", "")]
    assert elapsed < 1.5, f"both chains share one budget, not 30s each: {elapsed:.1f}s"


async def test_a_slow_article_keeps_the_address_already_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The redirect answered and named the article; the article's own server then
    hangs. The address is already known, so it is kept - and the wait is bounded."""
    monkeypatch.setattr(gemini_search, "HOP_TIMEOUT", 0.2)
    monkeypatch.setattr(gemini_search, "RESOLVE_BUDGET", 0.5)
    reply = grounded(("제목", REDIRECT + "a"))

    started = time.perf_counter()
    (result,) = await searcher(stalling(reply, "example.com")).search("x")

    assert result.url == "https://example.com/article"
    assert time.perf_counter() - started < 1.5


async def test_head_and_its_get_fallback_share_one_hop_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # HEAD answers 405 just inside the hop, then the GET fallback hangs. One shared
    # budget ends the hop at ~1.0s; a fresh budget for the GET would take ~1.8s.
    # Half a second of slack either side, for a loaded CI runner.
    monkeypatch.setattr(gemini_search, "HOP_TIMEOUT", 1.0)
    monkeypatch.setattr(gemini_search, "RESOLVE_BUDGET", 5.0)
    methods: list[str] = []

    async def slow_head_then_slow_get(request: httpx.Request) -> httpx.Response:
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(200, json=grounded(("제목", REDIRECT + "a")))
        methods.append(request.method)
        await asyncio.sleep(0.8 if request.method == "HEAD" else 5.0)
        return httpx.Response(405)

    started = time.perf_counter()
    (result,) = await searcher(slow_head_then_slow_get).search("x")
    elapsed = time.perf_counter() - started

    assert result.url == ""
    assert methods == ["HEAD", "GET"]
    assert elapsed < 1.5, f"one hop is 1.0s for both requests, not 1.8s: {elapsed:.2f}s"


async def test_a_resolver_that_hangs_is_inside_the_budget_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gemini_search, "HOP_TIMEOUT", 0.2)

    async def hangs(host: str) -> list[str]:
        await asyncio.sleep(30)
        return [PUBLIC]

    web = Web(grounded(("제목", REDIRECT + "a")))
    started = time.perf_counter()
    (result,) = await searcher(web, resolver=hangs).search("x")

    assert result.url == "" and web.elsewhere == []
    assert time.perf_counter() - started < 1.5


# --- public hosts only, by what a name resolves to ----------------------------


@pytest.mark.parametrize(
    "address",
    [
        "192.168.0.1",
        "127.0.0.1",
        "10.0.0.5",
        "169.254.169.254",
        "100.64.0.1",
        "::1",
        "fe80::1",
        "::ffff:127.0.0.1",
        "0.0.0.0",
        [PUBLIC, "192.168.0.1"],
        [],
        "",
    ],
)
async def test_a_name_that_resolves_off_the_public_web_is_not_requested(
    address: str | list[str],
) -> None:
    """`router.lan`, `localtest.me`: a name is judged by where it points. One private
    address among public ones is enough, and a name that does not resolve is not
    followed either."""
    web = Web(
        grounded(("제목", REDIRECT + "aaa")),
        hops={REDIRECT + "aaa": "http://intranet.example/admin"},
    )

    (result,) = await searcher(web, resolver=dns(intranet__example=address)).search("x")

    assert result.url == ""
    assert [r.url.host for r in web.elsewhere] == ["vertexaisearch.cloud.google.com"]


@pytest.mark.parametrize(
    "target",
    [
        "http://127.1/admin",
        "http://0x7f.1/admin",
        "http://2130706433/admin",
        "http://127.0.0.1./admin",
        "http://localhost./admin",
        "http://LOCALHOST/admin",
        "http://localtest.me/admin",
        "http://router.lan/admin",
    ],
)
async def test_every_spelling_of_this_machine_or_the_lan_is_refused(target: str) -> None:
    """With the resolver answering as the system one does for each spelling."""
    resolver = dns(
        **{
            "127__1": "127.0.0.1",
            "0x7f__1": "127.0.0.1",
            "2130706433": "127.0.0.1",
            "localhost": "127.0.0.1",
            "localtest__me": "127.0.0.1",
            "router__lan": "192.168.0.1",
        }
    )
    web = Web(grounded(("제목", REDIRECT + "aaa")), hops={REDIRECT + "aaa": target})

    (result,) = await searcher(web, resolver=resolver).search("x")

    assert result.url == ""
    assert len(web.elsewhere) == 1, "the redirect, and nothing sent where it pointed"


@pytest.mark.parametrize("host", ["127.1", "0x7f.1", "2130706433", "localhost"])
async def test_the_system_resolver_reads_the_shorthands_as_loopback(host: str) -> None:
    """What the fake above assumes. These are parsed or read from the hosts file, so
    nothing here is a network lookup."""
    addresses = await gemini_search._system_resolver(host)

    assert addresses
    assert all(gemini_search._address(a).is_loopback for a in addresses)  # type: ignore[union-attr]


async def test_a_public_name_is_resolved_then_followed() -> None:
    resolver = dns(www__reuters__com="23.45.67.89")
    web = Web(
        grounded(("reuters.com", REDIRECT + "aaa")),
        hops={REDIRECT + "aaa": "https://www.reuters.com/tech/musetalk"},
    )

    (result,) = await searcher(web, resolver=resolver).search("x")

    assert result.url == "https://www.reuters.com/tech/musetalk"
    assert resolver.asked == ["vertexaisearch.cloud.google.com", "www.reuters.com"]
    assert [r.url.host for r in web.elsewhere] == [
        "vertexaisearch.cloud.google.com",
        "www.reuters.com",
    ]


async def test_a_public_ip_literal_needs_no_lookup() -> None:
    resolver = dns()
    web = Web(grounded(("제목", "https://93.184.216.34/page")))

    (result,) = await searcher(web, resolver=resolver).search("x")

    assert result.url == "https://93.184.216.34/page"
    assert resolver.asked == []


# --- no cookie is kept --------------------------------------------------------


async def test_a_cookie_one_host_sets_is_not_kept_or_sent_again() -> None:
    def sets_cookies(request: httpx.Request) -> httpx.Response:
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(
                200,
                json=grounded(("a", REDIRECT + "1"), ("b", REDIRECT + "2")),
                headers={"set-cookie": "api=1; Path=/"},
            )
        seen.append(request.headers.get("cookie"))
        return httpx.Response(
            302,
            headers={
                "location": f"https://example.com{request.url.path}",
                "set-cookie": "track=abc; Path=/; Domain=example.com",
            },
        )

    seen: list[str | None] = []
    search = searcher(sets_cookies)

    await search.search("x")
    await search.search("y")

    assert len(seen) >= 6
    assert set(seen) == {None}, "no request carried a cookie an earlier response set"
    assert len(search._client.cookies.jar) == 0


async def test_the_query_is_not_logged_but_the_count_is(caplog: pytest.LogCaptureFixture) -> None:
    web = Web(grounded(("제목", "https://example.com/a")))

    with caplog.at_level(logging.INFO, logger="daemon"):
        await searcher(web).search("주인의 비밀 질문")

    assert "주인의 비밀 질문" not in caplog.text
    assert "2 grounding queries" in caplog.text, "what grounding bills is the queries the model ran"


def test_no_key_is_refused_at_construction() -> None:
    with pytest.raises(ValueError):
        GeminiSearch("", model="gemini-3.8-flash")

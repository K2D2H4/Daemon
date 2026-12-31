"""What the server of a live session says it counted (daemon/voice/usage.py), and that the
two sessions hand it over."""

from __future__ import annotations

import json
from typing import Any

from daemon.voice.gemini_live import GeminiLiveSession
from daemon.voice.openai_realtime import OpenAIRealtimeSession
from daemon.voice.usage import Usage

# As the Live reference gives it: counts, and the prompt by modality.
_FIRST = {
    "promptTokenCount": 19936,
    "responseTokenCount": 120,
    "totalTokenCount": 20056,
    "promptTokensDetails": [
        {"modality": "IMAGE", "tokenCount": 13256},
        {"modality": "AUDIO", "tokenCount": 180},
        {"modality": "TEXT", "tokenCount": 6500},
    ],
    "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 120}],
}
_SECOND = {
    "promptTokenCount": 34833,
    "responseTokenCount": 90,
    "cachedContentTokenCount": 1000,
    "thoughtsTokenCount": 7,
    "toolUsePromptTokenCount": 3,
    "promptTokensDetails": [
        {"modality": "IMAGE", "tokenCount": 20172},
        {"modality": "TEXT", "tokenCount": 14661},
    ],
}


def test_the_totals_and_the_largest_report() -> None:
    usage = Usage()
    usage.add_gemini(_FIRST)
    usage.add_gemini(_SECOND)
    assert (usage.reports, usage.prompt, usage.response) == (2, 54769, 210)
    assert usage.by_kind == {"image": 33428, "audio": 180, "text": 21161}
    assert (usage.cached, usage.other) == (1000, 10)
    assert usage.largest == 34833 and usage.last == 34833
    assert usage.describe() == (
        "prompt 54769 tokens (image 33428, audio 180, text 21161), response 210, "
        "cached 1000, tool use and thoughts 10, largest prompt in one of 2 report(s) 34833"
    )


def test_a_smaller_report_after_a_larger_one_is_the_last_and_not_the_largest() -> None:
    usage = Usage()
    usage.add_gemini(_SECOND)
    usage.add_gemini(_FIRST)
    assert usage.largest == 34833 and usage.last == 19936


def test_no_report_is_said_and_not_shown_as_zeros() -> None:
    assert Usage().describe() == "the server reported no usage"
    assert Usage().last is None


def test_a_report_without_the_split_says_so() -> None:
    usage = Usage()
    usage.add_gemini({"promptTokenCount": 40, "responseTokenCount": 2})
    assert usage.describe() == (
        "prompt 40 tokens (not said by kind), response 2, "
        "largest prompt in one of 1 report(s) 40"
    )


def test_a_modality_nobody_expected_is_shown_under_its_own_name() -> None:
    usage = Usage()
    usage.add_gemini({
        "promptTokenCount": "70",  # an int64 may come as a string
        "promptTokensDetails": [
            {"modality": "VIDEO", "tokenCount": 60},
            {"modality": "TEXT", "tokenCount": "10"},
            {"tokenCount": 0},
        ],
    })
    assert usage.prompt == 70 and usage.by_kind == {"video": 60, "text": 10}
    assert "(text 10, video 60)" in usage.describe()


def test_what_cannot_be_read_is_not_counted_and_never_raises() -> None:
    usage = Usage()
    for junk in (None, "usage", 7, [], {"promptTokenCount": True}, {"promptTokensDetails": "x"}):
        usage.add_gemini(junk)
        usage.add_openai(junk)
    usage.add_gemini({"promptTokenCount": -5, "promptTokensDetails": [None, 3, {"modality": 4}]})
    assert usage.prompt == 0 and usage.largest == 0
    assert usage.reports == 5, "a mapping is a report, whatever it holds"


def test_the_realtime_shape() -> None:
    usage = Usage()
    usage.add_openai({
        "total_tokens": 5300, "input_tokens": 5000, "output_tokens": 300,
        "input_token_details": {
            "text_tokens": 900, "audio_tokens": 100, "image_tokens": 4000, "cached_tokens": 4096,
            "cached_tokens_details": {"text_tokens": 96, "image_tokens": 4000},
        },
        "output_token_details": {"text_tokens": 40, "audio_tokens": 260},
    })
    assert usage.describe() == (
        "prompt 5000 tokens (image 4000, audio 100, text 900), response 300, "
        "cached 4096, largest prompt in one of 1 report(s) 5000"
    )


class _Wire:
    """A socket that says what it is given, then ends."""

    def __init__(self, *messages: dict[str, Any]) -> None:
        self._messages = [json.dumps(message) for message in messages]
        self.sent: list[dict[str, Any]] = []

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    async def close(self) -> None:
        return None

    def __aiter__(self) -> _Wire:
        return self

    async def __anext__(self) -> str:
        if not self._messages:
            raise StopAsyncIteration
        return self._messages.pop(0)


def _connect(wire: _Wire) -> Any:
    async def connect(*_: Any, **__: Any) -> _Wire:
        return wire

    return connect


async def test_a_gemini_session_counts_usage_beside_any_message() -> None:
    wire = _Wire(
        {"setupComplete": {}},
        # Alone, beside content, and beside a tool call.
        {"usageMetadata": _FIRST},
        {"serverContent": {"outputTranscription": {"text": "네"}}, "usageMetadata": _SECOND},
        {"toolCall": {"functionCalls": []}, "usageMetadata": {"promptTokenCount": 5}},
        {"serverContent": {"turnComplete": True}},
    )
    async with GeminiLiveSession("key", "gemini-live-1", connect=_connect(wire)) as live:
        assert live.usage.reports == 0
        said = [item async for item in live.receive()]
    assert [item.text for item in said] == ["네"], "the turn is as it was"
    assert (live.usage.reports, live.usage.prompt, live.usage.largest) == (3, 54774, 34833)


async def test_a_realtime_session_counts_the_usage_of_each_response() -> None:
    wire = _Wire(
        {"type": "session.updated"},
        {"type": "response.done", "response": {"usage": {
            "input_tokens": 800, "output_tokens": 50,
            "input_token_details": {"audio_tokens": 300, "text_tokens": 500}}}},
        {"type": "response.done"},
        {"type": "response.done", "response": "gone"},
    )
    async with OpenAIRealtimeSession("key", "gpt-realtime", connect=_connect(wire)) as live:
        for _ in range(3):
            [item async for item in live.receive()]
    assert (live.usage.reports, live.usage.prompt, live.usage.response) == (1, 800, 50)
    assert live.usage.by_kind == {"audio": 300, "text": 500}

"""The door: speech that is not the owner talking to the daemon is labelled.

docs/design/2026-12-29-memory-foundation-design.md section 1. Three things are
pinned here, each because getting it wrong is silent:

  * **what is labelled** - and, more importantly, what is not. The owner mixes
    English into Korean all day ("Kubernetes 배포 어때?"); a rule that reads that
    as foreign-language noise drops real speech and raises nothing.
  * **what a label does** - a labelled row stays in the log and the mirror and
    stops being evidence: reflection does not read it, recall does not return it.
  * **that a label survives** - the classifier cannot be re-run on a rebuilt
    mirror (every rebuilt row is `interactive`/`text`), and an owner's flip is
    something the owner did. Both come back from `memory/quality.jsonl`.

The sessions below are shaped like the four real ones the rules were tuned on
(a client demo, a kick-off, a call the wake word fired in the middle of); the
words are invented.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from daemon.companion import Companion
from daemon.memory.base import LoggedMessage
from daemon.memory.quality import (
    QualityDoor,
    QualitySidecar,
    classify_session,
    classify_utterance,
    label_backfill,
)
from daemon.memory.reindex import reindex
from daemon.memory.store import Store
from daemon.memory.writer import FileMemoryWriter

T0 = datetime(2026, 8, 3, 3, 0, 0, tzinfo=UTC)
ALIASES = ("연락", "벨라")


@pytest.fixture(autouse=True)
def _seoul(seoul: None) -> None:
    """One local day for every row below, whatever machine runs the suite."""


def _voice(text: str, *, role: str = "user", at: int = 0) -> LoggedMessage:
    return LoggedMessage(
        ts=T0 + timedelta(seconds=at),
        role=role,  # type: ignore[arg-type]
        content=text,
        origin="owner" if role == "user" else "agent",
        session_kind="voice",
        modality="voice",
        channel="voice",
    )


def _text(text: str, *, at: int = 0) -> LoggedMessage:
    return LoggedMessage(
        ts=T0 + timedelta(seconds=at),
        role="user",
        content=text,
        origin="owner",
        session_kind="interactive",
        modality="text",
        channel="telegram",
    )


@pytest.fixture
def store(data_dir: Path):
    opened = Store.open(data_dir / "daemon.sqlite3")
    yield opened
    opened.close()


def _companion(data_dir: Path, store: Store) -> tuple[Companion, FileMemoryWriter]:
    writer = FileMemoryWriter(data_dir, store)
    companion = Companion(
        writer,
        data_dir=data_dir,
        resolve_id=lambda _text: getattr(writer, "last_inserted_id", None),
        labels=QualityDoor(store, QualitySidecar(data_dir), wake_aliases=ALIASES),
    )
    return companion, writer


def _delete_database(data_dir: Path) -> None:
    """The mirror and its WAL, gone - what `daemon reindex` exists to survive."""
    for leftover in data_dir.glob("daemon.sqlite3*"):
        leftover.unlink()


def _labels(store: Store) -> list[tuple[str, str, str | None, str]]:
    return [
        (row["content"], row["quality"], row["quality_reason"], row["quality_by"])
        for row in store.conn.execute("SELECT * FROM messages ORDER BY ts, id")
    ]


# --- one utterance -----------------------------------------------------------


def test_hindi_chant_is_noise() -> None:
    assert classify_utterance("अल्लाह अल्लाह") == ("noise", "no_hangul")


@pytest.mark.parametrize(
    "text",
    [
        "いつ の", "есть 100", "เย่ ๆ ๆ", "अल्लाह", "कनेक्शन x ^ 6Y", "我 接 出 来 。",
        "ça", "¿Ah?", "Sí.",
    ],
)
def test_another_script_is_noise(text: str) -> None:
    """Real rows, each one Korean or a television heard as another language.
    Nobody speaks to this daemon in kana, Thai, Cyrillic or Devanagari - and an
    accented scrap with no plain word beside it is not English either."""
    assert classify_utterance(text) == ("noise", "no_hangul")


@pytest.mark.parametrize(
    "text", ["I love that café.", "Let me send my résumé.", "That was naïve of me."]
)
def test_english_with_an_accented_word_is_ok(text: str) -> None:
    """One accent does not make a sentence foreign."""
    assert classify_utterance(text) == ("ok", None)


@pytest.mark.parametrize("text", ["AI?", "TV", "PR", "OK", "QA."])
def test_a_two_letter_content_word_is_ok(text: str) -> None:
    assert classify_utterance(text) == ("ok", None)


@pytest.mark.parametrize(
    "text", ["Give me a lap.", "Thank you.", "OK.", "No, no.", "Hello. Hello.", "Yep."]
)
def test_short_english_is_ok(text: str) -> None:
    """The owner practises English interviews with the daemon, and a short English
    sentence is what that sounds like. "Give me a lap." is almost certainly a
    mis-hearing and nothing in the text says so - so it is kept, and whether it is
    evidence of anything is verification's question, not the door's."""
    assert classify_utterance(text) == ("ok", None)


@pytest.mark.parametrize("text", ["Bella.", "Esto, yo soy yo soy un", "what 2 3 4"])
def test_latin_letters_that_could_be_words_are_kept(text: str) -> None:
    """The price of the rule above, pinned so it is a decision and not a surprise:
    the wake word spelled the way the transcriber heard it, and unaccented Spanish,
    are indistinguishable from English without a dictionary."""
    assert classify_utterance(text) == ("ok", None)


@pytest.mark.parametrize(
    "text", ["la", "la la", "un", "Za", "de la", "e", "k x ^ 6Y", "{UNINTELLIGIBLE}", "2 3 4"]
)
def test_a_scrap_with_no_word_in_it_is_too_short(text: str) -> None:
    """A Korean syllable spelled out in Latin letters, or the transcriber saying
    in braces that it heard nothing."""
    assert classify_utterance(text) == ("noise", "too_short")


@pytest.mark.parametrize("text", ["Kubernetes 배포 어때?", "OK 고마워"])
def test_mixed_korean_english_is_ok(text: str) -> None:
    """Review Focus 1. One Hangul syllable is enough: this owner's ordinary
    sentence is Korean grammar around English nouns."""
    assert classify_utterance(text) == ("ok", None)


@pytest.mark.parametrize(
    "text",
    ["Can you see the screen right now?", "I want to speak about your body shape.",
     "How is your breath size?"],
)
def test_a_real_english_sentence_is_ok(text: str) -> None:
    """The owner did hold one conversation in English (08-31, ten turns)."""
    assert classify_utterance(text) == ("ok", None)


@pytest.mark.parametrize("text", ["음.", "흠", "으음..."])
def test_a_bare_hesitation_is_too_short(text: str) -> None:
    assert classify_utterance(text) == ("noise", "too_short")


@pytest.mark.parametrize("text", ["응.", "네.", "어", "아니", "벨라", "싸"])
def test_a_short_answer_is_not_noise(text: str) -> None:
    """The failure this guards: "내일 병원 가?" - "응." loses its only user row.
    Short is not the same as empty, and the door errs toward keeping."""
    assert classify_utterance(text) == ("ok", None)


# --- one session -------------------------------------------------------------

MEETING = [
    "네, 그러면 호반건설 킥오프 미팅 시작하도록 하겠습니다.",
    "오늘 안건은 크게 세 가지고요, 일정하고 범위하고 그다음에 담당자 지정입니다.",
    "저희 쪽에서는 지난주에 보내드린 제안서 기준으로 일단 범위를 잡아 봤는데요, "
    "현장 검증까지 포함해서 대략 석 달 정도로 보고 있습니다.",
    "네, 맞습니다.",
    "그 부분은 실무 쪽에서 한 번 더 확인하고 말씀드리는 게 맞을 것 같아요.",
    "혹시 도면 데이터는 어떤 형식으로 받을 수 있을까요? 저희가 지금 준비한 파이프라인은 "
    "PDF 기준이라서 원본 캐드 파일이 있으면 정확도가 훨씬 올라가거든요.",
    "아, 그렇군요. 그러면 다음 주까지 샘플 몇 개만 먼저 공유 부탁드리겠습니다.",
    "보안 검토는 저희가 따로 문서 드릴게요.",
    "일정은 12월 둘째 주 착수로 하고, 중간 보고는 1월 말에 한 번 하는 걸로 정리하겠습니다. "
    "혹시 이견 있으시면 지금 말씀해 주세요.",
    "네, 알겠습니다.",
    "담당자는 저희 쪽은 제가 하고요, 호반 쪽은 박 차장님이 맡아 주시는 걸로 알고 있습니다.",
    "그럼 오늘은 여기까지 하겠습니다. 감사합니다.",
]


def _session(users: list[str], *, replies: bool = True) -> list[tuple[int, str, str]]:
    turns: list[tuple[int, str, str]] = []
    for text in users:
        turns.append((len(turns) + 1, "user", text))
        if replies:
            turns.append((len(turns) + 1, "assistant", "네, 그렇군요."))
    return turns


def test_meeting_session_is_ambient() -> None:
    turns = _session(MEETING)
    labels = classify_session(turns, wake_aliases=ALIASES)
    # Every row, the daemon's replies included: "네, 호반건설 킥오프 일정을 정리해
    # 드릴게요" restates the meeting in the daemon's own voice, and that row would
    # otherwise still be recalled and reflected on.
    assert set(labels) == {message_id for message_id, _, _ in turns}
    assert set(labels.values()) == {("ambient", "meeting_session")}


def test_session_addressing_bella_stays_ok() -> None:
    """The same twelve turns, and once the owner turns to the daemon. A session
    the owner is in is the owner's; the door does not split it."""
    users = [*MEETING[:6], "벨라, 방금 얘기한 일정 캘린더에 넣어 줘.", *MEETING[6:]]
    assert classify_session(_session(users), wake_aliases=ALIASES) == {}


def test_second_person_banmal_counts_as_addressing() -> None:
    users = [*MEETING[:6], "너 지금 듣고 있어?", *MEETING[6:]]
    assert classify_session(_session(users), wake_aliases=ALIASES) == {}


def test_a_polite_owner_giving_short_commands_stays_ok() -> None:
    """Register alone must not be the rule: plenty of people speak 존댓말 to an
    assistant. Without the shape of a meeting - long turns, or a run nobody
    answered - polite speech is just polite speech."""
    users = [
        "오늘 일정 좀 알려 주세요.", "네, 고마워요.", "내일 날씨는 어때요?", "알겠습니다.",
        "메일 온 거 있어요?", "그거 읽어 주세요.", "네.", "답장은 제가 할게요.", "고마워요.",
    ]
    assert classify_session(_session(users), wake_aliases=ALIASES) == {}


def test_a_long_banmal_monologue_to_the_daemon_stays_ok() -> None:
    """Shape alone must not be the rule either: the owner thinks out loud at
    length. Nothing here is said to a third person."""
    users = [
        "오늘 인터뷰 얘기 좀 할게. 오전에 본 건 생각보다 괜찮았는데 마지막 질문에서 "
        "시스템 설계를 너무 길게 말한 것 같아서 좀 걸려." for _ in range(9)
    ]
    assert classify_session(_session(users), wake_aliases=ALIASES) == {}


def test_a_short_exchange_is_never_a_meeting() -> None:
    assert classify_session(_session(MEETING[:5]), wake_aliases=ALIASES) == {}


def test_wake_mismatch_session_is_ambient() -> None:
    """The 11-27 shape: `연락` is a wake alias and somebody on a call said
    "연락 드렸어요". The wake word sits in the middle of the first transcript, so
    nobody called the daemon - and the session is short and ordinary enough that
    nothing else would notice."""
    turns = _session(["까 해가지고 연락 드렸어요.", "알겠습니다. 네.", "네."])
    labels = classify_session(turns, wake_aliases=ALIASES)
    assert set(labels) == {message_id for message_id, _, _ in turns}
    assert set(labels.values()) == {("ambient", "wake_mismatch")}


@pytest.mark.parametrize(
    "first",
    [
        "내일 김 대리한테 연락해야 하는 거 알려줘",
        "오늘 엄마한테 연락 왔었어?",
        "그 사람 번호 연락처에 저장해 줘",
    ],
)
def test_the_wake_alias_as_an_ordinary_word_is_not_a_mismatch(first: str) -> None:
    """`연락` is a wake alias and also just a word. The owner asking the daemon
    about a call, a contact, a reminder is the owner talking to the daemon - and
    each of these once came back with the whole session set aside."""
    turns = _session([first, "응 그거.", "고마워.", "그래."])
    assert classify_session(turns, wake_aliases=ALIASES) == {}


def test_a_single_polite_turn_is_never_a_wake_mismatch() -> None:
    """An owner who speaks 존댓말, one question, session over. Everything about
    the sentence matches the overheard call except that there is no call."""
    turns = _session(["오늘 엄마한테 연락 왔었어요?"])
    assert classify_session(turns, wake_aliases=ALIASES) == {}


def test_one_polite_sentence_does_not_make_a_wake_mismatch() -> None:
    """The first transcript alone is not enough, even when it is polite and holds
    the alias: the conversation that followed was plainly with the daemon."""
    turns = _session(
        ["어제 그분한테 연락 드렸어요.", "아니 그게 아니고.", "일정 다시 알려 줘.", "응.", "그래."]
    )
    assert classify_session(turns, wake_aliases=ALIASES) == {}


@pytest.mark.parametrize(
    "first",
    [
        "벨라", "연락", "벨라야 뭐 해?", "야 벨라 듣고 있어?", "뭐 하고 있었어?",
        "오늘 일정 좀 알려 줄래? 벨라",
    ],
)
def test_a_session_the_owner_opened_is_not_a_wake_mismatch(first: str) -> None:
    """A called name, at the head or as the last word - and the commonest real
    opening of all, which holds no wake word: the gate consumed it and the first
    transcript is the question that followed."""
    assert classify_session(_session([first, "응.", "그래."]), wake_aliases=ALIASES) == {}


def test_wake_mismatch_needs_a_wake_word_to_be_configured() -> None:
    turns = _session(["까 해가지고 연락 드렸어요.", "알겠습니다. 네."])
    assert classify_session(turns) == {}


def test_a_mismatched_wake_the_owner_then_takes_over_stays_ok() -> None:
    turns = _session(["까 해가지고 연락 드렸어요.", "아 벨라 미안, 잘못 불렀어."])
    assert classify_session(turns, wake_aliases=ALIASES) == {}


# --- the store ---------------------------------------------------------------


def test_owner_flip_is_sticky(store: Store) -> None:
    row_id = store.insert_message(_voice("Give me a lap."), log_file="memory/log/2026-08-03.md")
    assert store.set_message_quality(row_id, "noise", "no_hangul", by="classifier")
    assert store.set_message_quality(row_id, "ok", "owner", by="owner")

    assert store.set_message_quality(row_id, "noise", "no_hangul", by="classifier") is False

    row = store.messages_by_ids([row_id])[row_id]
    assert (row["quality"], row["quality_reason"], row["quality_by"]) == ("ok", "owner", "owner")
    # The owner can still change their own mind.
    assert store.set_message_quality(row_id, "ambient", "owner", by="owner")


def test_labelling_a_missing_row_reports_it(store: Store) -> None:
    assert store.set_message_quality(999, "noise", "no_hangul", by="classifier") is False


def test_an_unknown_label_is_refused_by_the_schema(store: Store) -> None:
    import sqlite3

    row_id = store.insert_message(_voice("안녕"), log_file="memory/log/2026-08-03.md")
    with pytest.raises(sqlite3.IntegrityError):
        store.set_message_quality(row_id, "quarantined", None, by="classifier")


def test_reflection_input_excludes_ambient(store: Store) -> None:
    log_file = "memory/log/2026-08-03.md"
    kept = store.insert_message(_voice("내일 병원 가야 해", at=0), log_file=log_file)
    overheard = store.insert_message(_voice(MEETING[1], at=1), log_file=log_file)
    garbled = store.insert_message(_voice("अल्लाह", at=2), log_file=log_file)
    store.set_message_quality(overheard, "ambient", "meeting_session", by="classifier")
    store.set_message_quality(garbled, "noise", "no_hangul", by="classifier")

    assert [int(row["id"]) for row in store.messages_for_day("2026-08-03")] == [kept]
    # Labelled, not deleted: the mirror still holds all three.
    assert store.count_for_log_file(log_file) == 3


def test_keyword_search_skips_what_was_set_aside(store: Store) -> None:
    """In SQL, before the LIMIT: a pool of five must not be spent on five rows
    recall would then throw away."""
    log_file = "memory/log/2026-08-03.md"
    kept = store.insert_message(_voice("김치찌개 먹었어", at=0), log_file=log_file)
    for second in range(1, 6):
        row = _voice("김치찌개 김치찌개 김치찌개", at=second)
        aside = store.insert_message(row, log_file=log_file)
        store.set_message_quality(aside, "ambient", "meeting_session", by="classifier")

    hits = store.search_fts('"김치찌개"', 5)

    assert [int(row["id"]) for row, _ in hits] == [kept]


# --- at capture --------------------------------------------------------------


async def test_a_voice_utterance_is_labelled_as_it_is_recorded(
    data_dir: Path, store: Store
) -> None:
    companion, _ = _companion(data_dir, store)
    await companion.record(_voice("Kubernetes 배포 어때?", at=0))
    await companion.record(_voice("अल्लाह अल्लाह", at=1))
    await companion.record(_voice("그래, 고마워.", role="assistant", at=2))

    assert _labels(store) == [
        ("Kubernetes 배포 어때?", "ok", None, "classifier"),
        ("अल्लाह अल्लाह", "noise", "no_hangul", "classifier"),
        ("그래, 고마워.", "ok", None, "classifier"),
    ]
    # The markdown is untouched by the label: the words are all still there, and
    # the label is not in the prose a model reads.
    body = (data_dir / "memory/log/2026-08-03.md").read_text(encoding="utf-8")
    assert "अल्लाह अल्लाह" in body and "noise" not in body
    # Only the non-ok label reached the sidecar.
    lines = (data_dir / "memory/quality.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["quality"] for line in lines] == ["noise"]


async def test_typed_text_is_never_classified(data_dir: Path, store: Store) -> None:
    """A typed "Give me a lap." is something the owner typed. Only a transcript
    can be a mis-hearing."""
    companion, _ = _companion(data_dir, store)
    await companion.record(_text("Give me a lap."))

    assert _labels(store) == [("Give me a lap.", "ok", None, "classifier")]
    assert not (data_dir / "memory/quality.jsonl").exists()


async def test_a_door_that_fails_does_not_cost_the_turn(data_dir: Path, store: Store) -> None:
    """The words are already in the markdown and the mirror. A sidecar that
    cannot be written must lose the label, not the conversation."""

    class Broken:
        def label(self, *_a: object, **_k: object) -> bool:
            raise OSError("disk full")

        def label_session(self, _since: datetime) -> int:
            raise OSError("disk full")

    writer = FileMemoryWriter(data_dir, store)
    companion = Companion(
        writer,
        data_dir=data_dir,
        resolve_id=lambda _text: getattr(writer, "last_inserted_id", None),
        labels=Broken(),
    )
    await companion.record(_voice("अल्लाह"))

    assert await companion.label_voice_session(T0) == 0
    assert _labels(store) == [("अल्लाह", "ok", None, "classifier")]


async def test_a_companion_without_a_door_labels_nothing(data_dir: Path, store: Store) -> None:
    companion = Companion(FileMemoryWriter(data_dir, store), data_dir=data_dir)
    await companion.record(_voice("अल्लाह"))

    assert await companion.label_voice_session(T0) == 0
    assert _labels(store) == [("अल्लाह", "ok", None, "classifier")]


# --- at session end ----------------------------------------------------------


async def test_label_voice_session_marks_the_whole_meeting(data_dir: Path, store: Store) -> None:
    companion, _ = _companion(data_dir, store)
    # Before the session: the owner's own words, which must not be swept up.
    await companion.record(_voice("오늘 저녁은 김치찌개 먹을 거야.", at=-600))
    opened = T0
    for index, text in enumerate(MEETING):
        await companion.record(_voice(text, at=index * 10))
        await companion.record(_voice("네, 그렇군요.", role="assistant", at=index * 10 + 1))

    assert await companion.label_voice_session(opened) == len(MEETING) * 2

    labels = _labels(store)
    assert labels[0] == ("오늘 저녁은 김치찌개 먹을 거야.", "ok", None, "classifier")
    assert {(quality, reason) for _, quality, reason, _ in labels[1:]} == {
        ("ambient", "meeting_session")
    }
    # Idempotent: a second pass over the same session relabels nothing.
    assert await companion.label_voice_session(opened) == 0


async def test_session_labelling_leaves_noise_and_owner_rulings_alone(
    data_dir: Path, store: Store
) -> None:
    companion, writer = _companion(data_dir, store)
    door = QualityDoor(store, QualitySidecar(data_dir), wake_aliases=ALIASES)
    kept_id = None
    for index, text in enumerate(MEETING):
        await companion.record(_voice(text, at=index * 10))
        if index == 3:
            kept_id = writer.last_inserted_id
    await companion.record(_voice("เย่ ๆ ๆ", at=500))
    assert kept_id is not None
    assert door.label(kept_id, "ok", "owner", by="owner")

    await companion.label_voice_session(T0)

    by_text = {content: (quality, reason, by) for content, quality, reason, by in _labels(store)}
    assert by_text[MEETING[3]] == ("ok", "owner", "owner")
    # The more specific label stays: this row was never speech at all.
    assert by_text["เย่ ๆ ๆ"] == ("noise", "no_hangul", "classifier")
    assert by_text[MEETING[0]] == ("ambient", "meeting_session", "classifier")


# --- the sidecar -------------------------------------------------------------


def test_sidecar_is_private_and_keyed_by_file_time_and_content(data_dir: Path) -> None:
    sidecar = QualitySidecar(data_dir)
    sidecar.record(
        "memory/log/2026-08-03.md", "2026-08-03T03:00:00Z", "अल्लाह", "noise", "no_hangul",
        "classifier",
    )

    path = data_dir / "memory/quality.jsonl"
    assert path.stat().st_mode & 0o777 == 0o600
    key = QualitySidecar.key("memory/log/2026-08-03.md", "2026-08-03T03:00:00Z", "अल्लाह")
    assert key.startswith("memory/log/2026-08-03.md|2026-08-03T03:00:00Z|")
    assert sidecar.load() == {key: ("noise", "no_hangul", "classifier")}
    # The words themselves are not copied into a second file.
    assert "अल्लाह" not in path.read_text(encoding="utf-8")


def test_sidecar_last_line_wins_but_never_over_the_owner(data_dir: Path) -> None:
    sidecar = QualitySidecar(data_dir)
    args = ("memory/log/2026-08-03.md", "2026-08-03T03:00:00Z", "Give me a lap.")
    sidecar.record(*args, "noise", "no_hangul", "classifier")
    sidecar.record(*args, "ok", "owner", "owner")
    # A line that should never be written, and is harmless if it is.
    sidecar.record(*args, "noise", "no_hangul", "classifier")

    assert sidecar.load() == {QualitySidecar.key(*args): ("ok", "owner", "owner")}


def test_sidecar_survives_a_torn_tail_and_a_hand_edit(data_dir: Path) -> None:
    sidecar = QualitySidecar(data_dir)
    args = ("memory/log/2026-08-03.md", "2026-08-03T03:00:00Z", "अल्लाह")
    sidecar.record(*args, "noise", "no_hangul", "classifier")
    path = data_dir / "memory/quality.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "x", "quality": "deleted", "reason": null, "by": "owner"}\n')
        handle.write("not json at all\n")
        handle.write('{"key": "memory/log/2026-08-03.md|2026-08-03T03:0')

    assert sidecar.load() == {QualitySidecar.key(*args): ("noise", "no_hangul", "classifier")}


def test_a_missing_sidecar_is_no_labels(data_dir: Path) -> None:
    assert QualitySidecar(data_dir).load() == {}


def test_the_label_is_refused_before_the_sidecar_is_written(data_dir: Path, store: Store) -> None:
    """Sidecar first, then the row - so the sticky check has to come before both,
    or a refused relabel is still written down and wins the next rebuild."""
    door = QualityDoor(store, QualitySidecar(data_dir), wake_aliases=ALIASES)
    row_id = store.insert_message(_voice("Give me a lap."), log_file="memory/log/2026-08-03.md")
    assert door.label(row_id, "ok", "owner", by="owner")
    before = (data_dir / "memory/quality.jsonl").read_text(encoding="utf-8")

    assert door.label(row_id, "noise", "no_hangul") is False
    assert door.label(999, "noise", "no_hangul") is False

    assert (data_dir / "memory/quality.jsonl").read_text(encoding="utf-8") == before


# --- surviving a rebuild -----------------------------------------------------


async def test_reindex_restores_labels_and_owner_flips(data_dir: Path) -> None:
    """Review Focus 2. Two labels and one owner flip, the database deleted, and
    `reindex` must hand back the same three - with the same `quality_by`, because
    a flip that comes back as the classifier's is one the next pass may undo."""
    path = data_dir / "daemon.sqlite3"
    store = Store.open(path)
    companion, writer = _companion(data_dir, store)
    door = QualityDoor(store, QualitySidecar(data_dir), wake_aliases=ALIASES)

    await companion.record(_voice("내일 병원 가야 해.", at=0))
    await companion.record(_voice("अल्लाह अल्लाह", at=1))  # labelled at capture
    await companion.record(_voice("la la", at=2))  # labelled, then flipped
    flipped = writer.last_inserted_id
    await companion.record(_voice(MEETING[2], at=3))
    overheard = writer.last_inserted_id
    await companion.record(_voice("그래.", role="assistant", at=4))
    assert door.label(overheard, "ambient", "meeting_session")
    assert door.label(flipped, "ok", "owner", by="owner")

    before = _labels(store)
    assert [(quality, by) for _, quality, _, by in before] == [
        ("ok", "classifier"), ("noise", "classifier"), ("ok", "owner"),
        ("ambient", "classifier"), ("ok", "classifier"),
    ]
    store.close()
    _delete_database(data_dir)

    rebuilt = Store.open(path)
    try:
        assert reindex(data_dir, rebuilt) == 5
        assert _labels(rebuilt) == before
        # And what the labels are for still holds on the rebuilt mirror. Asked of the
        # keyword lane: reflection reads no rebuilt row at all, whatever its label
        # (`Store.messages_for_day`).
        assert [row["content"] for row, _ in rebuilt.search_fts('"병원"', 5)] == [
            "내일 병원 가야 해."
        ]
        assert [row["content"] for row, _ in rebuilt.search_fts('"la"', 5)] == ["la la"]
        assert rebuilt.search_fts('"अल्लाह"', 5) == []
        assert rebuilt.messages_for_day("2026-08-03") == []
        # Running it again changes nothing.
        assert reindex(data_dir, rebuilt) == 0
        assert _labels(rebuilt) == before
    finally:
        rebuilt.close()


async def test_reindex_finishes_a_label_the_mirror_never_got(data_dir: Path, store: Store) -> None:
    """Sidecar first, then the row: a crash between the two leaves a label on
    disk and an `ok` row. The next start has to close that, or the order protects
    nothing."""
    companion, _ = _companion(data_dir, store)
    await companion.record(_voice("내일 병원 가야 해.", at=0))
    QualitySidecar(data_dir).record(
        "memory/log/2026-08-03.md", "2026-08-03T03:00:00Z", "내일 병원 가야 해.",
        "ambient", "meeting_session", "classifier",
    )

    assert reindex(data_dir, store) == 0

    assert _labels(store) == [("내일 병원 가야 해.", "ambient", "meeting_session", "classifier")]


# --- the one-time backfill ---------------------------------------------------


async def test_label_backfill_labels_an_unlabelled_log(data_dir: Path, store: Store) -> None:
    """What `daemon memory review` will run over a log written before the door
    existed: same rules, sessions cut where the room went quiet."""
    writer = FileMemoryWriter(data_dir, store)
    await writer.record(_voice("벨라", at=0))
    await writer.record(_voice("오늘 일정 알려 줘.", at=5))
    await writer.record(_voice("la la", at=9))
    await writer.record(_text("Give me a lap.", at=20))
    # An hour later, a meeting nobody invited the daemon to.
    for index, text in enumerate(MEETING):
        await writer.record(_voice(text, at=3600 + index * 10))
    sidecar = QualitySidecar(data_dir)

    counts = label_backfill(store, sidecar, wake_aliases=ALIASES)

    assert counts == {"ok": 2, "ambient": len(MEETING), "noise": 1}
    by_text = {content: (quality, reason) for content, quality, reason, _ in _labels(store)}
    assert by_text["오늘 일정 알려 줘."] == ("ok", None)
    assert by_text["la la"] == ("noise", "too_short")
    assert by_text["Give me a lap."] == ("ok", None)  # typed, not transcribed
    assert by_text[MEETING[0]] == ("ambient", "meeting_session")
    assert len(sidecar.load()) == len(MEETING) + 1
    # A second run finds nothing left to do and writes nothing more.
    size = (data_dir / "memory/quality.jsonl").stat().st_size
    assert label_backfill(store, sidecar, wake_aliases=ALIASES) == {
        "ok": 2, "ambient": 0, "noise": 0,
    }
    assert (data_dir / "memory/quality.jsonl").stat().st_size == size

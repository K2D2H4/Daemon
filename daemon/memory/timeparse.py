"""Time words, read by code: which days a question is about, and which day a
sentence meant.

Two readers, two directions, one set of patterns.

`date_range` reads a *question* - "어제 뭐 얘기했지?", "지난주에 말한 식당", "12월 말" -
and answers with the local days it points back at, so recall can favour them or
keep to them (`daemon/memory/recall.py`: `search` lifts, `lookup` filters). It
runs inside Lane 1, on every turn including spoken ones, so it is regular
expressions and arithmetic and nothing that thinks (docs/CONTRACTS.md 2).

`absolutize` rewrites a *sentence* - "내일 치과" - with the dates its relative words
meant on the day it was said, so that what is remembered still reads right a week
later.

The patterns `daemon/reflection.py:_stated_dates` checks an end date against live
here too, under the names it imports, so the two readers cannot drift apart in what
counts as a date.

What neither reads: a weekday alone ("금요일" said on a Friday is today or a week
out), "주말", a holiday, a Korean number word ("사흘 전"). An expression that is not
read costs a narrower search or an unrewritten word; one that is read wrong hides
the answer or stores the wrong day.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

# --- shared with daemon/reflection.py ----------------------------------------

WEEKDAYS = "월화수목금토일"
YMD_RE = re.compile(r"(\d{4})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일")
ISO_IN_TEXT_RE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
MD_RE = re.compile(r"(?<!\d)(\d{1,2})\s*월\s*(\d{1,2})\s*일")
WEEKDAY_RE = re.compile(
    r"(다다음\s*주|다음\s*주|이번\s*주|지난\s*주)?\s*([월화수목금토일])요일"
)
"""A weekday, with the week it was said of when one was named. `지난 주` is here for
`absolutize`; `_stated_dates` reads a weekday of last week as it always did, as one
with no week named."""
AFTER_RE = re.compile(r"(?<!\d)(\d{1,3})\s*(일|주)\s*(?:뒤|후)")
MONTH_END_RE = re.compile(r"(다음\s*달|이번\s*달|이달)\s*말")
YEAR_END_RE = re.compile(r"연말|올해\s*말")

# --- a question's days -------------------------------------------------------

_YEAR_MONTH_RE = re.compile(
    r"(?<!\d)(\d{4})\s*년\s*(\d{1,2})\s*월(?!\s*요일)(?:\s*(초|중순|말(?!고)))?"
)
"""`YYYY년 M월`, with a part of it or not. Read after `YMD_RE`, so a day in it has
already been taken, and before `_MONTH_RE`, which would guess the year."""

_MONTH_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s*월(?!\s*요일)(?:\s*(\d{1,2})\s*일)?(?:\s*(초|중순|말(?!고)))?"
)
"""`M월`, `M월 D일`, `M월 초/중순/말`. Digits are required, so "월요일" and "3개월" are
not months, and "말고" is not the end of one."""

_AGO_RE = re.compile(r"(?<!\d)(\d{1,3})\s*(일|주|달|개월)\s*전")
_AGO_EN_RE = re.compile(r"\b(\d{1,3})\s*(day|week|month)s?\s+ago\b", re.IGNORECASE)

_DAYS_BACK: tuple[tuple[re.Pattern[str], int], ...] = (
    # "오늘날" is an era and "그제야" is "only then"; neither is a day.
    (re.compile(r"엊그제|그저께|그제(?!야|서야)"), 2),
    (re.compile(r"어제|\byesterday\b", re.IGNORECASE), 1),
    (re.compile(r"오늘(?!날)|\btoday\b", re.IGNORECASE), 0),
)

_WEEKS_BACK: tuple[tuple[re.Pattern[str], int], ...] = (
    # Longest first: "지지난주" contains "지난주". "주제" is a topic, not a week.
    (re.compile(r"지지난\s*주(?!제)"), 2),
    (re.compile(r"지난\s*주(?!제)|\blast\s+week\b", re.IGNORECASE), 1),
    (re.compile(r"이번\s*주(?!제)"), 0),
)

_MONTHS_BACK: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"지난\s*달|\blast\s+month\b", re.IGNORECASE), 1),
    (re.compile(r"이번\s*달"), 0),
)

_MONTH_PARTS = {"초": (1, 10), "중순": (11, 20), "말": (21, 31)}


def date_range(text: str, now: datetime) -> tuple[date, date] | None:
    """The local days `text` asks about, both ends included, or None.

    `now` is read in the zone it carries: hand it the owner's local time
    (`daemon.clock.local`), because "어제" at 00:30 in Seoul is a day UTC has not
    finished yet.

    One expression is read, the most specific one present: a written date, then a
    month, then a count back ("3일 전"), then a named day, week, month. A written
    date that is not a real one ("2월 30일") answers None rather than falling
    through to something looser the owner did not say.

    A month or a day with no year is the latest one that has begun. A question
    looks back, so "12월" asked in August is last December - the opposite of
    `reflection._stated_dates`, which reads an end date and takes the next one.
    """
    today = now.date()

    if match := ISO_IN_TEXT_RE.search(text):
        day = _date(int(match[1]), int(match[2]), int(match[3]))
        return None if day is None else (day, day)

    if match := YMD_RE.search(text):
        day = _date(int(match[1]), int(match[2]), int(match[3]))
        return None if day is None else (day, day)

    if match := _YEAR_MONTH_RE.search(text):
        return _year_month(int(match[1]), int(match[2]), match[3])

    if match := _MONTH_RE.search(text):
        return _month_range(int(match[1]), match[2], match[3], today)

    if match := _AGO_RE.search(text) or _AGO_EN_RE.search(text):
        return _ago(int(match[1]), match[2].lower(), today)

    for pattern, back in _DAYS_BACK:
        if pattern.search(text):
            day = today - timedelta(days=back)
            return day, day
    for pattern, back in _WEEKS_BACK:
        if pattern.search(text):
            return _week(today - timedelta(days=7 * back))
    for pattern, back in _MONTHS_BACK:
        if pattern.search(text):
            return _month(*_months_before(today, back))
    return None


def _date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _week(day: date) -> tuple[date, date]:
    """Monday to Sunday of the week `day` is in."""
    monday = day - timedelta(days=day.weekday())
    return monday, monday + timedelta(days=6)


def _month(year: int, month: int) -> tuple[date, date]:
    first = date(year, month, 1)
    following = date(year + month // 12, month % 12 + 1, 1)
    return first, following - timedelta(days=1)


def _months_before(today: date, back: int) -> tuple[int, int]:
    index = today.year * 12 + today.month - 1 - back
    return index // 12, index % 12 + 1


def _ago(count: int, unit: str, today: date) -> tuple[date, date]:
    if unit in ("일", "day"):
        day = today - timedelta(days=count)
        return day, day
    if unit in ("주", "week"):
        return _week(today - timedelta(days=7 * count))
    return _month(*_months_before(today, count))


def _month_range(
    month: int, day: str | None, part: str | None, today: date
) -> tuple[date, date] | None:
    if not 1 <= month <= 12:
        return None
    if day is not None:
        for year in (today.year, today.year - 1):
            found = _date(year, month, int(day))
            if found is not None and found <= today:
                return found, found
        return None
    year = today.year if month <= today.month else today.year - 1
    return _year_month(year, month, part)


def _year_month(year: int, month: int, part: str | None) -> tuple[date, date] | None:
    if not 1 <= month <= 12 or not 1 <= year <= 9998:
        return None
    first, last = _month(year, month)
    if part is None:
        return first, last
    start, end = _MONTH_PARTS[part]
    return first.replace(day=start), first.replace(day=min(end, last.day))


# --- a sentence's days --------------------------------------------------------

_DAY_WORD_RE = re.compile(r"내일모레|엊그제|그저께|모레|내일|오늘(?!날)|어제|그제(?!야|서야)")
"""Longest first, so the "내일" inside "내일모레" is not read as tomorrow."""

_HANGUL_RUN_RE = re.compile(r"[가-힣]*")

_PARTICLES = (
    "부터|까지|에는|에도|에서|에|엔|은|는|이나|이랑|이|가|을|를|도|만|과|와|랑|쯤|께|로|보다"
)
_DAY_TAIL_RE = re.compile(
    rf"(?:밤|아침|저녁|오전|오후|새벽|낮|점심)?(?:{_PARTICLES})*"
    r"(?:이야|이다|이에요|이예요|입니다|이고|인데|이라서|이라|이었다|이었어|이네|이네요"
    r"|이지|이지만|이니까|이면|이죠)?"
)
"""What may be written straight onto a day word that still names a day: a time
of day ("오늘밤"), particles ("내일부터", "어제는"), the copula ("내일이야"). Anything
else glued on makes another word of it - "내일배움카드", "오늘따라", "어제자".

`의` is left out on purpose. "오늘의집" is an app and "오늘의 운세" a column, and
"내일의 회의" left as it was said costs less than either rewritten."""

_HABIT_RE = re.compile(
    r"(?:^|[^가-힣])(?:매일|매주|매달|매월|매년|매번|맨날|항상|언제나|늘|[가-힣]*마다)"
    r"(?:\s+(?:아침|저녁|밤|오전|오후|새벽|점심)(?:에|마다)?)?\s+$"
)
"""The word before a day word that makes it every day's: "매일 오늘 할 일을",
"날마다 어제 쓴 일기를". Read against the text up to the day word."""


def _names_a_day(text: str, start: int, end: int) -> bool:
    """Does the day word at `text[start:end]` stand as a word of its own, and of
    one day. Not when it is the middle or the end of a longer word, not when
    what follows it is more than a particle, and not after a habit word."""
    if start and "가" <= text[start - 1] <= "힣":
        return False
    tail = _HANGUL_RUN_RE.match(text, end)
    if tail is not None and _DAY_TAIL_RE.fullmatch(tail[0]) is None:
        return False
    return _HABIT_RE.search(text[:start]) is None

_DAY_WORD_OFFSETS = {
    "내일모레": 2,
    "모레": 2,
    "내일": 1,
    "오늘": 0,
    "어제": -1,
    "그제": -2,
    "그저께": -2,
    "엊그제": -2,
}

_WEEK_OFFSETS = {"이번주": 0, "다음주": 7, "다다음주": 14, "지난주": -7}


def absolutize(text: str, said: date) -> str:
    """`text` with its relative days written as `M월 D일`, for a sentence said on
    local day `said`.

    What is rewritten is what names exactly one day: 오늘·내일·모레·어제·그제, a
    weekday of a named week ("다음 주 금요일"), and a count ahead ("3일 뒤"). A weekday
    with no week, "다음 달" and a duration ("3일 동안") are left as they were said: a
    guess written out as a date reads as a fact.

    A day word is only one when it stands alone (`_names_a_day`): "오늘의집 앱",
    "내일배움카드" and "매일 오늘 할 일을" are left as they were said.

    The year is written when it is not the year of `said`: "내일" on the 31st of
    December is next year's 1월 1일, and read back in March it would be taken for
    the one already past. Within the year it is left out, as it is said.
    """
    return _absolutize(text, said, scoped=False)


SCOPE_PARTICLES = ("부터", "까지", "만")
"""What makes a day word in a standing instruction the instruction's own span -
"내일부터 요체로", "금요일까지 반말로", "오늘만" - rather than words the owner will
say ("'오늘 일정' 하면")."""


def absolutize_scoped(text: str, said: date) -> str:
    """`absolutize` for a standing instruction: only a day word that is the
    instruction's span (`SCOPE_PARTICLES` straight after it) is written as a date.

    An instruction is read on every later day, so "내일부터 요체로" left as it was
    said means "from tomorrow" forever. Its trigger words are left alone: "'오늘
    일정' 하면 캘린더를 연다" is about what the owner will say, on whatever day
    (docs/adr/0028, corrections of 2027-01-01, R8)."""
    return _absolutize(text, said, scoped=True)


def _absolutize(text: str, said: date, *, scoped: bool) -> str:
    def keep(end: int) -> bool:
        if not scoped:
            return True
        rest = text[end:]
        return rest.startswith(SCOPE_PARTICLES) and not rest.startswith("만큼")

    monday = said - timedelta(days=said.weekday())
    found: list[tuple[int, int, date]] = []
    for match in WEEKDAY_RE.finditer(text):
        if match[1] is not None and keep(match.end()):
            week = _WEEK_OFFSETS["".join(match[1].split())]
            day = monday + timedelta(days=week + WEEKDAYS.index(match[2]))
            found.append((match.start(), match.end(), day))
    for match in AFTER_RE.finditer(text):
        if not keep(match.end()):
            continue
        days = int(match[1]) * (7 if match[2] == "주" else 1)
        found.append((match.start(), match.end(), said + timedelta(days=days)))
    words = list(_DAY_WORD_RE.finditer(text))
    for index, match in enumerate(words):
        # Two day words with nothing between them are one word that names no day:
        # "어제오늘" is "lately", "오늘내일" is "any day now". Each half rewritten
        # gave two dates glued together.
        if (index and words[index - 1].end() == match.start()) or (
            index + 1 < len(words) and words[index + 1].start() == match.end()
        ):
            continue
        if not _names_a_day(text, match.start(), match.end()) or not keep(match.end()):
            continue
        offset = _DAY_WORD_OFFSETS[match[0]]
        found.append((match.start(), match.end(), said + timedelta(days=offset)))

    # Every pattern is matched against what was said and the pieces are put
    # together once, so a date written in is never read again as a count
    # ("다음 주 수요일 후보" must not become "12일 후").
    out: list[str] = []
    at = 0
    for start, end, day in sorted(found):
        if start < at:
            continue
        out.append(text[at:start])
        year = "" if day.year == said.year else f"{day.year}년 "
        out.append(f"{year}{day.month}월 {day.day}일")
        at = end
        # "어제는" must not become "8월 2일는": the word replaced ended in a vowel
        # and "일" does not, and the particle written straight after it follows that.
        if _ends_in_vowel(text[end - 1]) and text[end : end + 1] in _AFTER_CONSONANT:
            out.append(_AFTER_CONSONANT[text[end]])
            at = end + 1
    out.append(text[at:])
    return "".join(out)


_AFTER_CONSONANT = {"는": "은", "가": "이", "를": "을", "와": "과", "랑": "이랑"}


def _ends_in_vowel(syllable: str) -> bool:
    return "가" <= syllable <= "힣" and (ord(syllable) - ord("가")) % 28 == 0

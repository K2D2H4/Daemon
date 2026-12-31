"""Time expressions in a question, as local date ranges; and relative days in a
sentence, as the dates they meant on the day it was said.

Korean first, as everywhere in recall: "어제", "지난주" and "12월 말" are how the owner
asks, and they are attached to particles ("어제는", "지난주에") a tokenizer would miss.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from daemon.memory.timeparse import absolutize, date_range

KST = timezone(timedelta(hours=9))
NOW = datetime(2026, 8, 3, 10, 0, tzinfo=KST)  # a Monday
"""Ten in the morning in Seoul is still the day before in UTC's evening only by an
hour's margin the other way: 01:00Z on the 3rd. The local day is the one that counts."""


def day(month: int, dom: int, year: int = 2026) -> date:
    return date(year, month, dom)


# --- date_range --------------------------------------------------------------


def test_yesterday_is_the_local_day_before() -> None:
    assert date_range("어제 뭐 얘기했지?", NOW) == (day(8, 2), day(8, 2))
    # Just after local midnight, UTC is still on the day before; the answer is not.
    early = datetime(2026, 8, 3, 0, 30, tzinfo=KST)
    assert date_range("어제는 뭐 했어", early) == (day(8, 2), day(8, 2))
    assert date_range("yesterday", NOW) == (day(8, 2), day(8, 2))


def test_today_and_the_days_before_yesterday() -> None:
    assert date_range("오늘 아침에 한 말", NOW) == (day(8, 3), day(8, 3))
    assert date_range("today", NOW) == (day(8, 3), day(8, 3))
    for said in ("그제", "그저께", "엊그제"):
        assert date_range(f"{said} 얘기", NOW) == (day(8, 1), day(8, 1)), said


def test_last_week_is_monday_to_sunday() -> None:
    assert date_range("지난주에 말한 식당", NOW) == (day(7, 27), day(8, 2))
    assert date_range("지난 주", NOW) == (day(7, 27), day(8, 2))
    assert date_range("last week", NOW) == (day(7, 27), day(8, 2))
    # Asked on a Sunday, last week is still the one before this Monday.
    sunday = datetime(2026, 8, 9, 23, 0, tzinfo=KST)
    assert date_range("지난주", sunday) == (day(7, 27), day(8, 2))


def test_this_week_and_the_week_before_last() -> None:
    assert date_range("이번 주에 뭐 했지", NOW) == (day(8, 3), day(8, 9))
    assert date_range("지지난주 회의", NOW) == (day(7, 20), day(7, 26))


def test_months() -> None:
    assert date_range("이번 달", NOW) == (day(8, 1), day(8, 31))
    assert date_range("지난달에 산 것", NOW) == (day(7, 1), day(7, 31))
    assert date_range("last month", NOW) == (day(7, 1), day(7, 31))
    january = datetime(2026, 1, 15, 9, 0, tzinfo=KST)
    assert date_range("지난달", january) == (day(12, 1, 2025), day(12, 31, 2025))


def test_counted_back() -> None:
    assert date_range("3일 전에 한 얘기", NOW) == (day(7, 31), day(7, 31))
    assert date_range("2주 전", NOW) == (day(7, 20), day(7, 26))
    assert date_range("2달 전", NOW) == (day(6, 1), day(6, 30))
    assert date_range("3 days ago", NOW) == (day(7, 31), day(7, 31))
    assert date_range("1 week ago", NOW) == (day(7, 27), day(8, 2))
    assert date_range("2 months ago", NOW) == (day(6, 1), day(6, 30))


def test_month_end_range() -> None:
    december = datetime(2026, 12, 31, 13, 0, tzinfo=KST)
    assert date_range("12월 말에 얘기한 기타 사이트", december) == (day(12, 21), day(12, 31))
    assert date_range("12월 초", december) == (day(12, 1), day(12, 10))
    assert date_range("12월 중순", december) == (day(12, 11), day(12, 20))
    assert date_range("2월 말", december) == (day(2, 21), day(2, 28))


def test_a_month_or_a_day_with_no_year_is_the_latest_one_that_has_begun() -> None:
    """A question looks back. Asked in August, "12월" is last December - the opposite
    of reading an end date, where the next one is meant."""
    assert date_range("7월에 뭐 했지", NOW) == (day(7, 1), day(7, 31))
    assert date_range("8월", NOW) == (day(8, 1), day(8, 31))
    assert date_range("12월 얘기", NOW) == (day(12, 1, 2025), day(12, 31, 2025))
    assert date_range("7월 30일에 한 말", NOW) == (day(7, 30), day(7, 30))
    assert date_range("12월 30일", NOW) == (day(12, 30, 2025), day(12, 30, 2025))


def test_an_iso_date_is_that_day() -> None:
    assert date_range("2026-12-30", NOW) == (day(12, 30), day(12, 30))
    assert date_range("2026-12-30에 한 얘기", NOW) == (day(12, 30), day(12, 30))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "기타 연습 페이지 열어 줘",
        "내일 치과 가야 해",  # the future is not somewhere to look
        "3개월 동안 다닌 학원",  # a duration
        "월요일에 회의",  # a weekday alone names no one day
        "13월",
        "2월 30일",
        "2026-13-40",
        "오늘날의 음악",
    ],
)
def test_unreadable_time_is_none(text: str) -> None:
    assert date_range(text, NOW) is None


def test_the_more_specific_expression_wins() -> None:
    assert date_range("지난달 말고 7월 30일", NOW) == (day(7, 30), day(7, 30))
    assert date_range("12월 30일", datetime(2026, 12, 31, tzinfo=KST)) == (
        day(12, 30),
        day(12, 30),
    )


def test_a_month_with_its_year_is_that_years_month() -> None:
    """The year is said, so nothing is guessed - not even that the question looks back."""
    assert date_range("2025년 3월에 뭐 했지", NOW) == (day(3, 1, 2025), day(3, 31, 2025))
    assert date_range("2024년 2월 말", NOW) == (day(2, 21, 2024), day(2, 29, 2024))
    assert date_range("2025년 11월 초 얘기", NOW) == (day(11, 1, 2025), day(11, 10, 2025))
    assert date_range("2027년 1월", NOW) == (day(1, 1, 2027), day(1, 31, 2027))
    assert date_range("2025년 13월", NOW) is None
    # A day in it is still the day.
    assert date_range("2025년 3월 5일", NOW) == (day(3, 5, 2025), day(3, 5, 2025))


# --- absolutize --------------------------------------------------------------

SAID = date(2026, 8, 3)  # a Monday


def test_absolutize_replaces_tomorrow() -> None:
    assert absolutize("내일 치과", SAID) == "8월 4일 치과"


def test_absolutize_replaces_each_relative_day() -> None:
    assert absolutize("오늘 발표", SAID) == "8월 3일 발표"
    assert absolutize("모레 이사", SAID) == "8월 5일 이사"
    assert absolutize("내일모레 이사", SAID) == "8월 5일 이사"
    assert absolutize("어제 병원 다녀왔어", SAID) == "8월 2일 병원 다녀왔어"
    assert absolutize("그제 만났어", SAID) == "8월 1일 만났어"
    assert absolutize("어제는 쉬고 내일은 출근", SAID) == "8월 2일은 쉬고 8월 4일은 출근"


def test_absolutize_replaces_a_weekday_of_a_named_week() -> None:
    assert absolutize("이번 주 금요일에 회의", SAID) == "8월 7일에 회의"
    assert absolutize("다음주 수요일 출장", SAID) == "8월 12일 출장"
    assert absolutize("지난 주 토요일에 봤어", SAID) == "8월 1일에 봤어"


def test_absolutize_replaces_a_count_of_days_ahead() -> None:
    assert absolutize("3일 뒤 시험", SAID) == "8월 6일 시험"
    assert absolutize("10일 후에 마감", SAID) == "8월 13일에 마감"


def test_absolutize_leaves_what_names_no_one_day() -> None:
    for text in ("금요일에 회의", "다음 달에 이사", "오늘날의 음악", "3일 동안 출장", "치과 예약"):
        assert absolutize(text, SAID) == text


def test_absolutize_leaves_two_day_words_run_together() -> None:
    """ "어제오늘" is "lately" and "오늘내일" is "any day now": neither names a day,
    and rewriting each half glued two dates together."""
    assert absolutize("어제오늘 계속 비가 왔다", SAID) == "어제오늘 계속 비가 왔다"
    assert absolutize("오늘내일 하는 일", SAID) == "오늘내일 하는 일"
    # Apart, each is still a day.
    assert absolutize("어제 오늘 이틀 쉬었다", SAID) == "8월 2일 8월 3일 이틀 쉬었다"


@pytest.mark.parametrize(
    "text",
    [
        "오늘의집 앱에서 소파를 봤다",
        "내일배움카드를 신청했다",
        "매일 오늘 할 일을 정리한다",
        "매주 내일 일정을 미리 본다",
        "날마다 어제 쓴 일기를 읽는다",
        "어제자 신문을 읽는다",
        "오늘따라 피곤하다",
        "내일신문을 구독한다",
        "오늘의 운세를 본다",
    ],
)
def test_absolutize_leaves_a_day_word_that_is_part_of_a_name_or_a_habit(text: str) -> None:
    """ "오늘의집" is an app and "내일배움카드" a card; "매일 오늘 할 일을" is every
    day's today. None of them is one day, and a date written into them reads as a
    fact nobody stated."""
    assert absolutize(text, SAID) == text


def test_absolutize_still_reads_a_day_word_that_stands_alone() -> None:
    assert absolutize("내일, 치과", SAID) == "8월 4일, 치과"
    assert absolutize("회의는 내일.", SAID) == "회의는 8월 4일."
    assert absolutize("내일부터 휴가", SAID) == "8월 4일부터 휴가"
    assert absolutize("오늘까지 제출", SAID) == "8월 3일까지 제출"
    assert absolutize("내일도 출근", SAID) == "8월 4일도 출근"
    assert absolutize("모레에 이사", SAID) == "8월 5일에 이사"
    assert absolutize("오늘 밤에 통화", SAID) == "8월 3일 밤에 통화"
    assert absolutize("발표가 내일이다", SAID) == "발표가 8월 4일이다"
    # A habit word further off in the sentence is about something else.
    assert absolutize("매일 운동한다. 내일 치과", SAID) == "매일 운동한다. 8월 4일 치과"


def test_absolutize_writes_the_year_when_the_day_is_in_another_one() -> None:
    new_years_eve = date(2026, 12, 31)
    assert absolutize("내일 치과", new_years_eve) == "2027년 1월 1일 치과"
    assert absolutize("오늘 발표", new_years_eve) == "12월 31일 발표"
    assert absolutize("3일 뒤 시험", new_years_eve) == "2027년 1월 3일 시험"
    assert absolutize("다음 주 금요일에 회의", new_years_eve) == "2027년 1월 8일에 회의"
    assert absolutize("어제 병원", date(2027, 1, 1)) == "2026년 12월 31일 병원"

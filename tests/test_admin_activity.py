"""M5 admin, the decision log — the three read-only endpoints and what feeds them.

The feature exists because the daemon was already writing down every gate verdict,
tool call and reflection pass and showing none of them. So the properties worth
testing are about what stays *visible*, not about rendering:

  a. a tick records a round even when it did nothing, and `daemon proactive`'s
     hand-run tick records one too.
  b. a reflection pass that could not reach the model is recorded - the artifact
     file cannot say so, because a failed pass writes no artifact.
  c. empty rounds stay out of the log (288 a day would bury the real events) and
     stay in the timeline, where they are the whole point.
  d. a refused tool call is its own kind, reachable by its own filter.

Loopback `base_url` for the same reason as `test_admin.py`: the router refuses any
Host that is not loopback, which is what defeats DNS-rebinding.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from daemon.admin.activity import activity_payload, today_payload, wakes_payload
from daemon.app import create_app
from daemon.clock import now as clock_now
from daemon.config import Settings
from daemon.memory.store import Store
from daemon.proactivity.base import Reading
from daemon.proactivity.journal import Held, Journal, Quiet, Sent, WakeEntry
from daemon.proactivity.tick import ProactiveTick

LOOPBACK = "http://127.0.0.1"


def _settings(tmp_path: Path, **kw: object) -> Settings:
    return Settings(_env_file=None, provider="ollama", data_dir=tmp_path, **kw)


@pytest.fixture
def store(tmp_path: Path) -> Store:
    store = Store.open(tmp_path / "daemon.sqlite3")
    yield store
    store.close()


class StillPresence:
    """A `Presence` that reads the same every time - the tick needs one, and what
    it says does not matter to anything under test here."""

    async def read(self) -> Reading:
        return Reading(at=clock_now())


# --- a. every round is recorded ---------------------------------------------


@pytest.mark.asyncio
async def test_a_tick_records_a_round_even_when_it_did_nothing(
    tmp_path: Path, store: Store
) -> None:
    settings = _settings(tmp_path, proactive_enabled=True)
    tick = ProactiveTick(store, settings, StillPresence())

    await tick.run()

    rounds = store.proactive_rounds_since(since=clock_now() - timedelta(minutes=1))
    assert len(rounds) == 1, (
        "a round that considered nothing left no trace, which is exactly the state "
        "that is indistinguishable from a loop that stopped running"
    )
    assert rounds[0]["considered"] == 0
    assert rounds[0]["spoke"] == 0


@pytest.mark.asyncio
async def test_a_disabled_proactivity_records_nothing(tmp_path: Path, store: Store) -> None:
    """The scheduler does not register the job when proactivity is off, so a row
    here would be the CLI's alone and would read as a round the daemon ran."""
    settings = _settings(tmp_path, proactive_enabled=False)

    await ProactiveTick(store, settings, StillPresence()).run()

    assert store.proactive_rounds_since(since=clock_now() - timedelta(minutes=1)) == []


# --- b. a reflection that failed is still recorded ---------------------------


def test_b_a_failed_pass_is_recorded_where_the_artifact_cannot_say_so(
    tmp_path: Path, store: Store
) -> None:
    store.record_reflection_run(
        date="2026-08-09",
        status="unavailable",
        messages_read=0,
        facts=0,
        entities=0,
        observations=0,
        detail="ollama refused the connection",
        now=clock_now(),
    )

    rows = activity_payload(store, kind="reflect")["items"]

    assert len(rows) == 1
    assert rows[0]["verdict"] == "unavailable", (
        "a night the model was unreachable must not read as a night with nothing "
        "to say - on disk the two are identical, which is why the row exists"
    )
    assert "ollama refused" in rows[0]["text"]


# --- c. empty rounds: out of the log, into the timeline ----------------------


def test_c_empty_rounds_stay_out_of_the_log_and_in_the_timeline(
    tmp_path: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pin "now" to midday, not the live clock: the rounds span 55 minutes back and
    # `today_payload` counts only those on the current *local* day (`local_day_start`),
    # so a live clock within an hour of local midnight drops the older rounds into
    # yesterday and the count comes up short. CI caught this at 00:16 UTC (5 != 13).
    now = datetime(2026, 8, 3, 12, 0, tzinfo=UTC)
    monkeypatch.setattr("daemon.admin.activity.clock_now", lambda: now)
    for minutes in range(0, 60, 5):
        store.record_proactive_round(
            generated=0,
            expired=0,
            considered=0,
            spoke=0,
            declined=0,
            blocked_by="{}",
            now=now - timedelta(minutes=minutes),
        )
    store.record_proactive_round(
        generated=1,
        expired=0,
        considered=1,
        spoke=0,
        declined=0,
        blocked_by=json.dumps({"cooldown": 1}),
        now=now - timedelta(minutes=2),
    )

    rows = activity_payload(store, kind="proact")["items"]
    assert len(rows) == 1, "twelve empty rounds would have buried the one real event"
    assert rows[0]["verdict"] == "blocked"
    assert rows[0]["rule"] == "cooldown", "a block that does not name its rule is not a readout"

    today = today_payload(store, _settings(tmp_path))
    assert today["rounds"] == 13, "the day's count includes the rounds the log leaves out"
    assert today["blocked_by"] == {"cooldown": 1}
    covered = [mark for mark in today["marks"] if mark["kind"] == "round"]
    assert len(covered) == 13, (
        "every round is a segment of the timeline's coverage strip - a gap there is "
        "the only way 'the daemon was not running at 3pm' is visible"
    )
    blocked = [mark for mark in today["marks"] if mark["kind"] == "blocked"]
    assert len(blocked) == 1, "a round the gate refused is an event, not just a heartbeat"


# --- d. refusals are their own kind -----------------------------------------


def test_d_a_refused_call_is_its_own_kind(tmp_path: Path, store: Store) -> None:
    now = clock_now()
    store.record_tool_call(
        tool="read_file",
        arguments='{"path": "/etc/hosts"}',
        preview="read_file /etc/hosts",
        verdict="allow",
        mode="full",
        reason="",
        origin="owner",
        channel="telegram",
        sender_id="1",
        ran=True,
        ok=True,
        now=now,
    )
    store.record_tool_call(
        tool="run_command",
        arguments='{"command": "rm -rf /"}',
        preview="run_command rm -rf /",
        verdict="deny",
        mode="full",
        reason="not on the allowlist",
        origin="untrusted",
        channel="telegram",
        sender_id="1",
        now=now,
    )

    refused = activity_payload(store, kind="refused")["items"]
    assert [row["text"] for row in refused] == ["run_command rm -rf /"]
    assert refused[0]["rule"] == "not on the allowlist", (
        "a refusal that does not say what stopped it cannot be acted on"
    )
    # `tool` admits refusals too: "what did it try to run" includes the call a rule
    # stopped, and that is the most interesting one on the page.
    tools = activity_payload(store, kind="tool")["items"]
    assert {row["text"] for row in tools} == {
        "read_file /etc/hosts",
        "run_command rm -rf /",
    }


def test_d_a_filter_reaches_past_the_page_limit(tmp_path: Path, store: Store) -> None:
    """The `kind` filter is applied before `limit` truncates. Applied after, a page
    of sixty allowed calls hid the refusal underneath them and `?kind=refused` came
    back empty while the row was in the table."""
    now = clock_now()
    store.record_tool_call(
        tool="write_file",
        arguments="{}",
        preview="write_file /etc/hosts",
        verdict="deny",
        mode="full",
        reason="outside the allowed roots",
        origin="owner",
        channel="cli",
        sender_id=None,
        now=now - timedelta(hours=2),
    )
    for i in range(60):
        store.record_tool_call(
            tool="read_file",
            arguments="{}",
            preview=f"read_file {i}",
            verdict="allow",
            mode="full",
            reason="",
            origin="owner",
            channel="cli",
            sender_id=None,
            ran=True,
            ok=True,
            now=now,
        )

    refused = activity_payload(store, kind="refused", limit=60)["items"]

    assert [row["text"] for row in refused] == ["write_file /etc/hosts"]


# --- the endpoints themselves ------------------------------------------------


def test_endpoints_serve_the_payloads_over_loopback(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    app = create_app(settings)
    client = TestClient(app, base_url=LOOPBACK)

    for path in ("/admin/api/activity", "/admin/api/proactive/today", "/admin/api/tools/log"):
        response = client.get(path)
        assert response.status_code == 200, f"{path} -> {response.text}"

    today = client.get("/admin/api/proactive/today").json()
    assert today["budget"]["total"] == settings.proactive_daily_budget
    assert today["cooldown_minutes"] == settings.proactive_cooldown_minutes


def test_limit_is_clamped(tmp_path: Path) -> None:
    """A hand-typed `?limit=` must not make the admin read the whole audit."""
    app = create_app(_settings(tmp_path))
    client = TestClient(app, base_url=LOOPBACK)

    assert client.get("/admin/api/activity?limit=100000").status_code == 200
    assert client.get("/admin/api/tools/log?limit=-5").status_code == 200


def test_a_run_whose_end_was_never_recorded_is_neither_ok_nor_failed(store: Store) -> None:
    store.record_tool_call(
        tool="run_command",
        arguments="{}",
        preview="run `kill -9 $PPID`",
        verdict="allow",
        mode="full",
        reason="",
        origin="owner",
        channel="telegram",
        sender_id="1",
        ran=True,
        output_excerpt="started; how it ended was not recorded",
    )
    (row,) = [
        row
        for row in activity_payload(store, limit=10)["items"]
        if "kill -9" in row["text"]
    ]
    assert row["verdict"] == "started"
    assert row["rule"] == "running, or how it ended was not recorded"


# --- the Proactive view: what a wake did (docs/adr/0024) ----------------------

# Mid-afternoon local, so a wake a few hours earlier is still the same day.
WAKE_NOW = datetime(2026, 12, 30, 15, 0).astimezone()


def _wake(hours_ago: float, **kw: object) -> WakeEntry:
    return WakeEntry(at=WAKE_NOW - timedelta(hours=hours_ago), trigger="scheduled", **kw)


def _wakes(tmp_path: Path, store: Store, **kw: object) -> dict:
    settings = _settings(tmp_path, **kw)
    return wakes_payload(store, Journal(tmp_path), Quiet(tmp_path), settings, WAKE_NOW)


def test_wakes_payload_lists_todays_wakes_from_the_journal(
    tmp_path: Path, store: Store
) -> None:
    journal = Journal(tmp_path)
    journal.append(_wake(30, looked=("yesterday",)))
    held = Held("h:1", "ask about the trip", ("m:1",), WAKE_NOW + timedelta(days=1))
    journal.append(_wake(3, looked=("notes",), held=(held,), quiet_why="busy"))
    journal.append(
        _wake(
            1,
            sent=(Sent("u1", "say", "telegram", "안녕", "she asked", ("m:2",)),),
            refused=("say: no ground: <b>hi</b>",),
            next_wake_at=WAKE_NOW + timedelta(hours=1),
            next_why="after lunch",
            failed="timeout",
        )
    )

    payload = _wakes(tmp_path, store, proactive_mode="wake")

    assert payload["mode"] == "wake"
    newest, older = payload["wakes"]
    assert set(newest) == {
        "at", "trigger", "looked", "sent", "held", "refused",
        "quiet_why", "next_wake_at", "next_why", "failed",
    }
    assert newest["sent"][0]["text"] == "안녕"
    assert newest["refused"] == ["say: no ground: <b>hi</b>"]
    assert newest["next_why"] == "after lunch"
    assert newest["next_wake_at"].endswith("Z")
    assert newest["failed"] == "timeout"
    assert older["looked"] == ["notes"]
    assert older["held"][0]["text"] == "ask about the trip"
    assert older["quiet_why"] == "busy"
    assert older["next_wake_at"] is None
    assert [item["text"] for item in payload["later"]] == ["ask about the trip"]
    json.dumps(payload)


def test_payload_carries_both_fuse_counts(tmp_path: Path, store: Store) -> None:
    Journal(tmp_path).append(_wake(2))
    Journal(tmp_path).append(_wake(1))
    store.insert_utterance(
        utterance_id="u1",
        candidate_id=None,
        kind="say",
        text="hi",
        route="telegram",
        gate_snapshot="{}",
        now=WAKE_NOW - timedelta(hours=1),
    )

    fuses = _wakes(tmp_path, store)["fuses"]

    assert fuses == {"messages": {"used": 1, "max": 30}, "wakes": {"used": 2, "max": 100}}


def test_cost_is_null_without_a_price_and_computed_with_one(
    tmp_path: Path, store: Store
) -> None:
    Journal(tmp_path).append(_wake(2, input_tokens=600_000, output_tokens=200_000))
    Journal(tmp_path).append(_wake(1, input_tokens=400_000, output_tokens=300_000))

    free = _wakes(tmp_path, store)["usage"]
    priced = _wakes(
        tmp_path, store, proactive_price_in=0.30, proactive_price_out=2.50
    )["usage"]

    assert free == {"input_tokens": 1_000_000, "output_tokens": 500_000, "cost_usd": None}
    assert priced["cost_usd"] == pytest.approx(1.55)


def _searched(store: Store, at: datetime, *, channel: str = "telegram", ok: bool = True) -> None:
    store.record_tool_call(
        tool="web_search",
        arguments='{"query": "MuseTalk"}',
        preview="web_search: MuseTalk",
        verdict="allow",
        mode="full",
        reason="",
        origin="owner" if channel == "telegram" else "agent",
        channel=channel,
        sender_id=None,
        ran=True,
        ok=ok,
        now=at,
    )


def test_web_searches_are_counted_for_today_and_the_month(
    tmp_path: Path, store: Store
) -> None:
    """Grounding is billed per search, with a free monthly allowance: the count
    sits beside the model usage, read off the audit rows every search already leaves
    - the owner's turns and her wakes alike."""
    _searched(store, WAKE_NOW - timedelta(hours=1))
    _searched(store, WAKE_NOW - timedelta(hours=2), channel="proactive_wake")
    _searched(store, WAKE_NOW - timedelta(days=3))
    _searched(store, WAKE_NOW - timedelta(days=40))
    # Refused before anything left the machine: a bad query, or the cap.
    _searched(store, WAKE_NOW - timedelta(minutes=5), ok=False)
    store.record_tool_call(
        tool="web_search", arguments="{}", preview="", verdict="deny", mode="full",
        reason="origin", origin="untrusted", channel="telegram", sender_id=None,
        now=WAKE_NOW - timedelta(minutes=1),
    )
    store.record_tool_call(
        tool="read_file", arguments="{}", preview="", verdict="allow", mode="full",
        reason="", origin="owner", channel="telegram", sender_id=None, ran=True, ok=True,
        now=WAKE_NOW - timedelta(minutes=1),
    )

    searches = _wakes(tmp_path, store)["searches"]

    assert searches == {"today": 2, "month": 3, "free_per_month": 5000}


def test_payload_lists_proactive_rules_with_their_origin(
    tmp_path: Path, store: Store
) -> None:
    for body, scope, origin in (
        ("speak less at night", "proactive", "owner"),
        ("mornings are fine", "proactive", "agent"),
        ("answers stay short", "persona", "agent"),
    ):
        store.insert_persona_rule(
            body=body, created_at=WAKE_NOW, evidence=(), scope=scope, origin=origin
        )

    rules = _wakes(tmp_path, store)["rules"]

    assert [(r["body"], r["origin"]) for r in rules] == [
        ("speak less at night", "owner"),
        ("mornings are fine", "agent"),
    ]
    assert all(isinstance(r["id"], int) for r in rules)


def test_an_unreadable_hold_is_reported_as_a_hold(
    tmp_path: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Quiet, now: datetime) -> None:
        raise PermissionError("no")

    monkeypatch.setattr(Quiet, "current", refuse)

    quiet = _wakes(tmp_path, store)["quiet"]

    assert quiet["until"] is None
    assert "could not be read" in quiet["why"]


@pytest.mark.parametrize(
    ("mode", "budget"),
    [("wake", {"used": 1, "total": 30}), ("pipeline", {"used": 2, "total": 5})],
)
def test_todays_budget_counts_what_the_mode_is_limited_by(
    tmp_path: Path, store: Store, mode: str, budget: dict
) -> None:
    """A wake's fuse counts `say`/`offer` out of 30; the pipeline's budget is
    unchanged and counts every utterance."""
    for utterance_id, kind in (("u1", "say"), ("u2", "silence")):
        store.insert_utterance(
            utterance_id=utterance_id,
            candidate_id=None,
            kind=kind,
            text="hi",
            route="telegram",
            gate_snapshot="{}",
            now=clock_now(),
        )

    settings = _settings(tmp_path, proactive_mode=mode, proactive_daily_budget=5)

    assert today_payload(store, settings)["budget"] == budget


# --- the Overview in wake mode --------------------------------------------------


def _sent(text: str = "MuseTalk 1.5가 나왔어요") -> Sent:
    return Sent("u1", "say", "telegram", text, "새 버전", ("s:2026-08-03:1",))


def test_the_overview_in_pipeline_mode_has_no_wake_block(tmp_path: Path, store: Store) -> None:
    today = today_payload(store, _settings(tmp_path, proactive_quiet_hours="23:00-09:00"))

    assert today["mode"] == "pipeline"
    assert today["wake"] is None
    assert today["quiet_hours"]["label"] == "23:00-09:00"


def test_the_overview_in_wake_mode_shows_what_a_wake_is_limited_by(
    tmp_path: Path, store: Store
) -> None:
    """The pipeline's quiet hours, cooldown and gate do not apply to a wake; its
    last wake, its two fuses and the owner's hold do."""
    now = clock_now().replace(microsecond=0)
    journal = Journal(tmp_path)
    journal.append(WakeEntry(at=now - timedelta(seconds=2), trigger="scheduled", quiet_why="x"))
    journal.append(
        WakeEntry(at=now - timedelta(seconds=1), trigger="owner_returned", sent=(_sent(),))
    )
    store.insert_utterance(
        utterance_id="u1", candidate_id=None, kind="say", text="hi", route="telegram",
        gate_snapshot="{}", now=now - timedelta(seconds=1),
    )
    Quiet(tmp_path).set(now + timedelta(hours=2), by="owner", why="회의 중", now=now)
    settings = _settings(tmp_path, proactive_mode="wake", proactive_quiet_hours="23:00-09:00")

    today = today_payload(store, settings)

    assert today["mode"] == "wake"
    assert today["quiet_hours"] is None, "the pipeline's window is not drawn over a wake's day"
    wake = today["wake"]
    assert wake["last"]["trigger"] == "owner_returned"
    assert wake["last"]["outcome"] == "sent 1 message"
    assert datetime.fromisoformat(wake["last"]["at"]) == now - timedelta(seconds=1)
    assert wake["fuses"] == {
        "messages": {"used": 1, "max": 30},
        "wakes": {"used": 2, "max": 100},
    }
    assert wake["quiet"]["by"] == "owner" and wake["quiet"]["why"] == "회의 중"


@pytest.mark.parametrize(
    ("fields", "outcome"),
    [
        ({"quiet_why": "찾아봤는데 없었다"}, "stayed quiet"),
        ({"held": (Held("h:1", "나중에", ("f:1",), datetime(2030, 1, 1, tzinfo=UTC)),)},
         "held 1 for later"),
        ({"sent": (_sent(), _sent())}, "sent 2 messages"),
        ({"sent": (_sent(),), "failed": "ProviderError: 503"}, "sent 1 message, then failed"),
        ({"failed": "ProviderError: 503"}, "failed"),
    ],
)
def test_the_last_wakes_outcome_is_one_plain_phrase(
    tmp_path: Path, store: Store, fields: dict, outcome: str
) -> None:
    Journal(tmp_path).append(WakeEntry(at=clock_now(), trigger="scheduled", **fields))

    wake = today_payload(store, _settings(tmp_path, proactive_mode="wake"))["wake"]

    assert wake["last"]["outcome"] == outcome


def test_the_overview_before_the_first_wake_says_there_was_none(
    tmp_path: Path, store: Store
) -> None:
    wake = today_payload(store, _settings(tmp_path, proactive_mode="wake"))["wake"]

    assert wake["last"] is None
    assert wake["quiet"] is None


def test_the_page_draws_the_wake_overview_in_english() -> None:
    page = (Path(__file__).resolve().parents[1] / "daemon/admin/static/index.html").read_text(
        encoding="utf-8"
    )

    start = page.index("function renderWakeOverview(")
    body = page[start : page.index("\n}\n", start)]
    for label in ("mode", "last wake", "messages today", "wakes today", "quiet hold"):
        assert f"'{label}'" in body
    assert not any("\uac00" <= char <= "\ud7a3" for char in body), "English copy only"
    assert "if(t.wake)" in page, "the pipeline's rows are not drawn in wake mode"
    assert "EXPLAIN_WAKE" in page

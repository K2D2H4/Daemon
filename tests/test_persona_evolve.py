"""The weekly persona-evolution pass.

The model is a fake here, same stance as `test_reflection.py`: what matters is
everything around it - which gates cost a model call and which do not, what a
malformed reply costs, and whether the same evidence can revive a retired
rule.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeProvider

from daemon.config import Route
from daemon.llm.gateway import LLMGateway
from daemon.memory.store import Store
from daemon.persona.evolve import PersonaEvolution, _week_start
from daemon.persona.loader import learned_path, load_persona, seed_path
from daemon.persona.rules import LearnedFileDiverged, LearnedRules, Proposal
from daemon.persona.rules import rebuild as rebuild_persona_rules
from daemon.persona.rules import render as render_learned
from daemon.tasks import Task

NOW = datetime(2026, 8, 3, 7, 14, tzinfo=UTC)  # a Monday
WEEK = "2026-08-03"

FULL_REPLY = json.dumps(
    {
        "rules": [
            {"body": "아침엔 인사만 짧게 한다", "evidence": [1, 2], "key": "morning"},
        ]
    },
    ensure_ascii=False,
)


def gateway_for(provider: Any) -> LLMGateway:
    return LLMGateway({provider.name: provider}, {Task.PERSONA_RULE: Route(provider.name, "m")})


@pytest.fixture
def store(db: Any) -> Store:
    return Store(db)


def add_observations(store: Store, n: int, *, start: int = 1) -> list[int]:
    return [
        store.insert_observation(
            body=f"관찰 {i}", observed_from="2026-08-01/2026-08-02", now=NOW
        )
        for i in range(start, start + n)
    ]


def pass_for(
    data_dir: Path, store: Store, reply: str = FULL_REPLY, **kwargs: Any
) -> PersonaEvolution:
    return PersonaEvolution(data_dir, store, gateway_for(FakeProvider(reply)), **kwargs)


# --- the three zero-model-call gates ----------------------------------------


async def test_not_enough_observations_makes_no_model_call(
    data_dir: Path, store: Store
) -> None:
    add_observations(store, 2)
    provider = FakeProvider(FULL_REPLY)
    evolution = PersonaEvolution(data_dir, store, gateway_for(provider), min_observations=5)

    result = await evolution.run(now=NOW)

    assert result.skipped.startswith("not enough observations")
    assert provider.calls == []
    assert not evolution.diary_path(WEEK).exists()


async def test_an_existing_diary_this_week_makes_no_model_call(
    data_dir: Path, store: Store
) -> None:
    add_observations(store, 10)
    evolution = pass_for(data_dir, store, min_observations=5)
    evolution.diary_path(WEEK).parent.mkdir(parents=True, exist_ok=True)
    evolution.diary_path(WEEK).write_text("already ran", encoding="utf-8")

    provider = FakeProvider(FULL_REPLY)
    evolution2 = PersonaEvolution(data_dir, store, gateway_for(provider), min_observations=5)
    result = await evolution2.run(now=NOW)

    assert result.skipped == "already run this week"
    assert provider.calls == []


async def test_force_ignores_the_diary_and_runs_again(data_dir: Path, store: Store) -> None:
    add_observations(store, 10)
    evolution = pass_for(data_dir, store, min_observations=5)
    evolution.diary_path(WEEK).parent.mkdir(parents=True, exist_ok=True)
    evolution.diary_path(WEEK).write_text("already ran", encoding="utf-8")

    result = await evolution.run(now=NOW, force=True)

    assert result.skipped == ""


async def test_a_full_rule_budget_makes_no_model_call(data_dir: Path, store: Store) -> None:
    add_observations(store, 10)
    for n in range(2):
        store.insert_persona_rule(body=f"규칙 {n}", created_at=NOW, evidence=[])

    provider = FakeProvider(FULL_REPLY)
    evolution = PersonaEvolution(
        data_dir,
        store,
        gateway_for(provider),
        min_observations=5,
        max_active=2,
        proactive_max_active=0,
    )
    result = await evolution.run(now=NOW)

    assert result.skipped.startswith("rule budget full")
    assert provider.calls == []


# --- two budgets: who she is, and when she speaks first -----------------------


def _scoped_reply(persona: int, proactive: int) -> str:
    rules = [{"body": f"성격 규칙 {n}", "evidence": [], "scope": "persona"} for n in range(persona)]
    rules += [
        {"body": f"말 거는 규칙 {n}", "evidence": [], "scope": "proactive"}
        for n in range(proactive)
    ]
    return json.dumps({"rules": rules}, ensure_ascii=False)


def _scopes(store: Store) -> dict[str, list[str]]:
    return {
        scope: [row["body"] for row in store.active_persona_rules(scope)]
        for scope in ("persona", "proactive")
    }


async def test_proactive_proposals_have_their_own_cap(data_dir: Path, store: Store) -> None:
    add_observations(store, 10)
    evolution = pass_for(data_dir, store, _scoped_reply(3, 3), min_observations=5, max_new=3)

    result = await evolution.run(now=NOW)

    assert result.proposed == 6
    assert result.added == 5
    assert _scopes(store) == {
        "persona": ["성격 규칙 0", "성격 규칙 1", "성격 규칙 2"],
        "proactive": ["말 거는 규칙 0", "말 거는 규칙 1"],
    }
    assert any("dropped" in problem and "proactive" in problem for problem in result.problems)
    text = learned_path(data_dir).read_text(encoding="utf-8")
    heading = text.index("## 먼저 말 걸 때")
    assert text.index("- 성격 규칙 2") < heading < text.index("- 말 거는 규칙 0")


async def test_owner_rules_do_not_spend_either_cap(data_dir: Path, store: Store) -> None:
    """What the owner said in words is theirs: it takes no room from what she may
    work out herself, in either budget."""
    add_observations(store, 10)
    await LearnedRules(data_dir, store).add(
        [
            Proposal(body=f"주인이 한 말 {n}", evidence=(), scope=scope, origin="owner")
            for n, scope in enumerate(["persona", "persona", "proactive", "proactive"])
        ],
        now=NOW,
    )
    evolution = pass_for(
        data_dir,
        store,
        _scoped_reply(1, 1),
        min_observations=5,
        max_active=1,
        proactive_max_active=1,
    )

    result = await evolution.run(now=NOW)

    assert result.skipped == ""
    assert result.added == 2
    assert result.problems == ()
    assert store.count_active_persona_rules(origin="agent") == 2
    assert store.count_active_persona_rules(origin="owner") == 4


async def test_unknown_scope_falls_back_to_persona(data_dir: Path, store: Store) -> None:
    add_observations(store, 10)
    reply = json.dumps(
        {
            "rules": [
                {"body": "범위가 이상한 규칙", "evidence": [], "scope": "everything"},
                {"body": "범위가 없는 규칙", "evidence": []},
                {"body": "범위가 숫자인 규칙", "evidence": [], "scope": 7},
            ]
        },
        ensure_ascii=False,
    )

    await pass_for(data_dir, store, reply, min_observations=5).run(now=NOW)

    assert _scopes(store) == {
        "persona": ["범위가 이상한 규칙", "범위가 없는 규칙", "범위가 숫자인 규칙"],
        "proactive": [],
    }


async def test_full_persona_budget_does_not_block_a_proactive_rule(
    data_dir: Path, store: Store
) -> None:
    add_observations(store, 10)
    await LearnedRules(data_dir, store).add(
        [Proposal(body=f"규칙 {n}", evidence=()) for n in range(2)], now=NOW
    )
    provider = FakeProvider(_scoped_reply(1, 1))
    evolution = PersonaEvolution(
        data_dir, store, gateway_for(provider), min_observations=5, max_active=2
    )

    result = await evolution.run(now=NOW)

    assert len(provider.calls) == 1
    assert result.skipped == ""
    assert result.added == 1
    assert _scopes(store) == {
        "persona": ["규칙 0", "규칙 1"],
        "proactive": ["말 거는 규칙 0"],
    }
    assert any("dropped" in problem and "persona" in problem for problem in result.problems)


async def test_a_full_proactive_budget_does_not_block_a_persona_rule(
    data_dir: Path, store: Store
) -> None:
    add_observations(store, 10)
    await LearnedRules(data_dir, store).add(
        [Proposal(body="말 거는 규칙", evidence=(), scope="proactive")], now=NOW
    )
    evolution = pass_for(
        data_dir, store, _scoped_reply(1, 1), min_observations=5, proactive_max_active=1
    )

    result = await evolution.run(now=NOW)

    assert result.added == 1
    assert _scopes(store) == {"persona": ["성격 규칙 0"], "proactive": ["말 거는 규칙"]}


# --- pipeline mode keeps one scope ---------------------------------------------


async def test_pipeline_mode_writes_a_proactive_proposal_as_a_persona_rule(
    data_dir: Path, store: Store
) -> None:
    """No wake exists in pipeline mode to read `## 먼저 말 걸 때`, and
    `load_persona` drops that section - a rule filed there would reach nobody."""
    add_observations(store, 10)
    evolution = pass_for(
        data_dir, store, _scoped_reply(0, 1), min_observations=5, proactive_scope=False
    )

    result = await evolution.run(now=NOW)

    assert result.added == 1
    assert _scopes(store) == {"persona": ["말 거는 규칙 0"], "proactive": []}
    assert "## 먼저 말 걸 때" not in learned_path(data_dir).read_text(encoding="utf-8")
    assert "- 말 거는 규칙 0" in await load_persona(data_dir)


async def test_pipeline_mode_applies_only_the_persona_cap(data_dir: Path, store: Store) -> None:
    add_observations(store, 10)
    evolution = pass_for(
        data_dir, store, _scoped_reply(3, 3), min_observations=5, max_new=3, proactive_scope=False
    )

    result = await evolution.run(now=NOW)

    assert result.proposed == 6
    assert result.added == 3, "3 a week, as before the wake - not 3+2"
    assert _scopes(store)["proactive"] == []
    assert any("3 persona proposal(s) dropped" in problem for problem in result.problems)


async def test_pipeline_mode_with_a_full_persona_budget_makes_no_model_call(
    data_dir: Path, store: Store
) -> None:
    add_observations(store, 10)
    for n in range(2):
        store.insert_persona_rule(body=f"규칙 {n}", created_at=NOW, evidence=[])
    provider = FakeProvider(FULL_REPLY)
    evolution = PersonaEvolution(
        data_dir,
        store,
        gateway_for(provider),
        min_observations=5,
        max_active=2,
        proactive_scope=False,
    )

    result = await evolution.run(now=NOW)

    assert result.skipped == "rule budget full (2/2)"
    assert provider.calls == []


async def test_wake_mode_still_files_a_proactive_proposal_under_its_own_heading(
    data_dir: Path, store: Store
) -> None:
    add_observations(store, 10)
    evolution = pass_for(
        data_dir, store, _scoped_reply(0, 1), min_observations=5, proactive_scope=True
    )

    await evolution.run(now=NOW)

    assert _scopes(store) == {"persona": [], "proactive": ["말 거는 규칙 0"]}
    assert "- 말 거는 규칙 0" not in await load_persona(data_dir)


def test_the_prompt_says_what_a_proactive_rule_is() -> None:
    from daemon.persona.evolve import SYSTEM

    assert '"scope"' in SYSTEM
    assert "proactive" in SYSTEM and "persona" in SYSTEM
    assert "먼저 말" in SYSTEM


@pytest.mark.parametrize("scoped", [True, False])
async def test_the_prompt_asks_for_a_scope_only_where_one_is_kept(
    data_dir: Path, store: Store, scoped: bool
) -> None:
    """In pipeline mode every proposal becomes a persona rule, so asking the model
    to sort them is asking for a label that is thrown away."""
    from daemon.persona.evolve import SYSTEM

    add_observations(store, 10)
    provider = FakeProvider(FULL_REPLY)
    evolution = PersonaEvolution(
        data_dir, store, gateway_for(provider), min_observations=5, proactive_scope=scoped
    )

    await evolution.run(now=NOW)

    system = provider.calls[0][0].content
    assert (system == SYSTEM) is scoped
    assert ("scope" in system) is scoped
    assert ("proactive" in system) is scoped
    assert "같은 key 는 이전 규칙을 대체한다." in system
    assert '"key": null' in system


async def test_an_owner_rule_is_not_retired_by_a_proposal_with_its_key(
    data_dir: Path, store: Store
) -> None:
    """The owner's word wins: what they said in words stands until they say
    otherwise, whatever key the weekly pass happens to choose."""
    add_observations(store, 10)
    [owner_id] = await LearnedRules(data_dir, store).add(
        [
            Proposal(
                body="아침엔 말 걸지 않는다",
                evidence=(),
                supersession_key="morning",
                scope="proactive",
                origin="owner",
            )
        ],
        now=NOW,
    )
    reply = json.dumps(
        {
            "rules": [
                {
                    "body": "아침에 말 걸면 답이 빠르다",
                    "evidence": [1, 2],
                    "key": "Morning",
                    "scope": "proactive",
                },
                {"body": "기술 소식엔 반응이 좋다", "evidence": [3], "scope": "proactive"},
                # Same key in the other scope is another rule altogether.
                {"body": "아침엔 짧게 말한다", "evidence": [4], "key": "morning"},
            ]
        },
        ensure_ascii=False,
    )

    result = await pass_for(data_dir, store, reply, min_observations=5).run(now=NOW)

    assert result.proposed == 3
    assert result.added == 2
    assert result.retired == 0
    assert any("'morning'" in problem and "owner" in problem for problem in result.problems)
    assert store.retired_persona_rules() == []
    assert [(int(row["id"]), row["body"]) for row in store.active_persona_rules("proactive")] == [
        (owner_id, "아침엔 말 걸지 않는다"),
        (owner_id + 1, "기술 소식엔 반응이 좋다"),
    ]
    assert "아침에 말 걸면 답이 빠르다" not in learned_path(data_dir).read_text(encoding="utf-8")
    # Its evidence was not spent on a rule that never landed.
    assert {int(row["id"]) for row in store.unconsumed_observations()} >= {1, 2}


# --- the happy path -----------------------------------------------------


async def test_a_full_pass_adds_a_rule_and_writes_a_diary(data_dir: Path, store: Store) -> None:
    ids = add_observations(store, 10)
    evolution = pass_for(data_dir, store, min_observations=5)

    result = await evolution.run(now=NOW)

    assert result.skipped == ""
    assert result.added == 1
    assert [row["body"] for row in store.active_persona_rules()] == ["아침엔 인사만 짧게 한다"]
    assert "아침엔 인사만 짧게 한다" in learned_path(data_dir).read_text(encoding="utf-8")

    diary = evolution.diary_path(WEEK).read_text(encoding="utf-8")
    assert "아침엔 인사만 짧게 한다" in diary
    assert store.conn.execute(
        "SELECT consumed_by FROM observations WHERE id = ?", (ids[0],)
    ).fetchone()["consumed_by"] is not None


async def test_the_prompt_carries_seed_active_rules_and_observations(
    data_dir: Path, store: Store
) -> None:
    seed_path(data_dir).write_text("나는 다정하다.", encoding="utf-8")
    store.insert_persona_rule(body="기존 활성 규칙", created_at=NOW, evidence=[])
    add_observations(store, 10)

    provider = FakeProvider(FULL_REPLY)
    evolution = PersonaEvolution(data_dir, store, gateway_for(provider), min_observations=5)
    await evolution.run(now=NOW)

    prompt = provider.calls[0][-1].content
    assert "나는 다정하다." in prompt
    assert "기존 활성 규칙" in prompt
    assert "관찰 1" in prompt


async def test_it_routes_as_persona_rule_not_reflection(data_dir: Path, store: Store) -> None:
    add_observations(store, 10)
    provider = FakeProvider(FULL_REPLY)
    gateway = LLMGateway(
        {provider.name: provider}, {Task.PERSONA_RULE: Route(provider.name, "persona-model")}
    )
    await PersonaEvolution(data_dir, store, gateway, min_observations=5).run(now=NOW)

    assert provider.models == ["persona-model"]


# --- seed.md is never touched -----------------------------------------------


async def test_seed_md_is_never_written_to(data_dir: Path, store: Store) -> None:
    path = seed_path(data_dir)
    path.write_text("나는 다정하다.", encoding="utf-8")
    before_mtime = path.stat().st_mtime_ns
    before_text = path.read_text(encoding="utf-8")

    add_observations(store, 10)
    await pass_for(data_dir, store, min_observations=5).run(now=NOW)

    assert path.stat().st_mtime_ns == before_mtime
    assert path.read_text(encoding="utf-8") == before_text


# --- rate limiting and reporting --------------------------------------------


async def test_more_new_rules_than_the_weekly_cap_are_truncated_and_reported(
    data_dir: Path, store: Store
) -> None:
    add_observations(store, 10)
    reply = json.dumps(
        {
            "rules": [
                {"body": f"규칙 {n}", "evidence": [], "key": None}
                for n in range(5)
            ]
        },
        ensure_ascii=False,
    )
    evolution = pass_for(data_dir, store, reply, min_observations=5, max_new=2)

    result = await evolution.run(now=NOW)

    assert result.proposed == 5
    assert result.added == 2
    assert any("dropped" in problem for problem in result.problems)


async def test_a_proposal_duplicating_an_existing_active_rule_is_dropped(
    data_dir: Path, store: Store
) -> None:
    store.insert_persona_rule(body="아침엔 인사만 짧게 한다", created_at=NOW, evidence=[])
    add_observations(store, 10)

    result = await pass_for(data_dir, store, min_observations=5).run(now=NOW)

    assert result.added == 0
    assert any("duplicates an existing active rule" in problem for problem in result.problems)


async def test_two_proposals_with_one_key_in_one_batch_are_resolved_and_reported(
    data_dir: Path, store: Store
) -> None:
    add_observations(store, 10)
    reply = json.dumps(
        {
            "rules": [
                {"body": "첫 번째", "evidence": [], "key": "same"},
                {"body": "두 번째", "evidence": [], "key": "same"},
            ]
        },
        ensure_ascii=False,
    )

    result = await pass_for(data_dir, store, reply, min_observations=5).run(now=NOW)

    assert result.added == 1
    assert [row["body"] for row in store.active_persona_rules()] == ["첫 번째"]
    assert any("kept the earlier one" in problem for problem in result.problems)


# --- evidence is narrowed to what was actually offered ----------------------


async def test_evidence_ids_not_in_the_prompt_are_dropped(data_dir: Path, store: Store) -> None:
    ids = add_observations(store, 10)
    fabricated_id = max(ids) + 1000
    reply = json.dumps(
        {"rules": [{"body": "규칙", "evidence": [ids[0], fabricated_id], "key": None}]}
    )

    result = await pass_for(data_dir, store, reply, min_observations=5).run(now=NOW)

    row = store.conn.execute(
        "SELECT evidence FROM persona_rules WHERE body = '규칙'"
    ).fetchone()
    assert json.loads(row["evidence"]) == [ids[0]]
    # A model inventing evidence must be visible in the diary, not just
    # silently narrowed away.
    assert any(str(fabricated_id) in problem for problem in result.problems)


async def test_two_proposals_citing_the_same_observation_only_the_first_keeps_it(
    data_dir: Path, store: Store
) -> None:
    """`consume_observations`'s `consumed_by IS NULL` guard already lets only
    the first proposal actually claim a shared id - but until this is fixed,
    the second proposal's own `evidence` column still lists it too, so
    `daemon persona`'s "N observation(s)" overstates what that specific rule
    was built from."""
    ids = add_observations(store, 10)
    shared = ids[0]
    reply = json.dumps(
        {
            "rules": [
                {"body": "첫 번째 규칙", "evidence": [shared], "key": None},
                {"body": "두 번째 규칙", "evidence": [shared], "key": None},
            ]
        }
    )

    result = await pass_for(data_dir, store, reply, min_observations=5).run(now=NOW)

    assert result.added == 2
    rows = {
        row["body"]: json.loads(row["evidence"])
        for row in store.conn.execute("SELECT body, evidence FROM persona_rules").fetchall()
    }
    assert rows["첫 번째 규칙"] == [shared]
    assert rows["두 번째 규칙"] == [], "the second proposal must not overstate its own evidence"
    assert any(str(shared) in problem for problem in result.problems)

    first_id = next(
        int(row["id"]) for row in store.active_persona_rules() if row["body"] == "첫 번째 규칙"
    )
    consumed_by = store.conn.execute(
        "SELECT consumed_by FROM observations WHERE id = ?", (shared,)
    ).fetchone()["consumed_by"]
    assert consumed_by == first_id, "the mirror and the reported evidence must agree"


# --- a model that misbehaves -------------------------------------------------


async def test_no_json_at_all_writes_no_diary(data_dir: Path, store: Store) -> None:
    add_observations(store, 10)
    evolution = pass_for(data_dir, store, "죄송해요, 잘 모르겠어요", min_observations=5)

    result = await evolution.run(now=NOW)

    assert result.skipped == ""
    assert result.added == 0
    assert any("did not return a JSON object" in problem for problem in result.problems)
    assert not evolution.diary_path(WEEK).exists()
    assert store.active_persona_rules() == []


async def test_an_unreachable_model_writes_no_diary(data_dir: Path, store: Store) -> None:
    add_observations(store, 10)
    provider = FakeProvider(fail=True)
    evolution = PersonaEvolution(data_dir, store, gateway_for(provider), min_observations=5)

    result = await evolution.run(now=NOW)

    assert result.skipped == ""
    assert any("model unavailable" in problem for problem in result.problems)
    assert not evolution.diary_path(WEEK).exists()


async def test_an_empty_rules_list_is_a_completed_pass_not_a_skip(
    data_dir: Path, store: Store
) -> None:
    add_observations(store, 10)
    evolution = pass_for(data_dir, store, '{"rules": []}', min_observations=5)

    result = await evolution.run(now=NOW)

    assert result.skipped == ""
    assert result.added == 0
    assert evolution.diary_path(WEEK).exists()


# --- a diverged learned.md -----------------------------------------------
#
# The same data-loss defect as test_persona_rules.py's divergence tests, seen
# from the weekly pass: a pass that cannot write must not look like a pass
# that decided there was nothing to add.


async def test_run_refuses_on_a_diverged_file_and_writes_no_diary(
    data_dir: Path, store: Store
) -> None:
    add_observations(store, 10)
    # The mirror is still empty (no persona rules inserted at all), but
    # learned.md already has a rule - the state `rm daemon.sqlite3` leaves.
    learned_path(data_dir).write_text(render_learned(["손으로 있던 규칙"]), encoding="utf-8")

    provider = FakeProvider(FULL_REPLY)
    evolution = PersonaEvolution(data_dir, store, gateway_for(provider), min_observations=5)
    result = await evolution.run(now=NOW)

    # Named in `skipped`, because it is a gate like the other three: with it
    # empty the CLI headline read "ran (10 read -> 0 proposed)", which is what a
    # pass that reached the model and found nothing looks like.
    assert "mirror does not know about" in result.skipped
    assert result.added == 0
    assert any("mirror does not know" in problem for problem in result.problems)
    assert not evolution.diary_path(WEEK).exists()
    # Caught before the model call - it is a zero-cost deterministic gate,
    # same as the other three.
    assert provider.calls == []
    # Nothing was concluded: every observation is still unconsumed.
    assert len(store.unconsumed_observations()) == 10


async def test_rerunning_after_a_reindex_succeeds(data_dir: Path, store: Store) -> None:
    add_observations(store, 10)
    learned_path(data_dir).write_text(render_learned(["손으로 있던 규칙"]), encoding="utf-8")

    evolution = pass_for(data_dir, store, FULL_REPLY, min_observations=5)
    first = await evolution.run(now=NOW)
    assert "mirror does not know about" in first.skipped
    assert any("mirror does not know" in problem for problem in first.problems)
    assert not evolution.diary_path(WEEK).exists()

    restored = rebuild_persona_rules(data_dir, store)
    assert restored == 1

    # No `force` needed: the first attempt never wrote a diary, so the week
    # is still open.
    second = await pass_for(data_dir, store, FULL_REPLY, min_observations=5).run(now=NOW)

    assert second.skipped == ""
    assert second.added == 1
    # `rebuild_persona_rules` stamps its row with the real clock, not `NOW`
    # (same as `curated.rebuild`), so order between the two is not asserted.
    assert sorted(row["body"] for row in store.active_persona_rules()) == sorted(
        ["손으로 있던 규칙", "아침엔 인사만 짧게 한다"]
    )
    assert evolution.diary_path(WEEK).exists()


async def test_run_treats_add_raising_diverged_as_a_backstop_not_a_crash(
    data_dir: Path, store: Store
) -> None:
    """Gate 4 closes the normal case deterministically before the model is
    ever called, so this simulates the race it cannot close: `learned.md`
    diverges in the moment between gate 4's read and `add()`'s own write
    attempt. `add()` is the one method that can actually raise
    `LearnedFileDiverged`, and `run()` must turn that into a reported problem
    - `daemon persona evolve` is an operator command, and an uncaught
    exception there is a traceback where a diagnosis should be.
    """
    add_observations(store, 10)

    class RacingRules(LearnedRules):
        async def add(self, proposals: list[Any], *, now: Any = None) -> list[int]:
            raise LearnedFileDiverged(["어디선가 몰래 추가된 규칙"])

    evolution = PersonaEvolution(
        data_dir,
        store,
        gateway_for(FakeProvider(FULL_REPLY)),
        min_observations=5,
        rules=RacingRules(data_dir, store),
    )

    result = await evolution.run(now=NOW)

    assert result.skipped == ""
    assert result.added == 0
    assert any("어디선가 몰래 추가된 규칙" in problem for problem in result.problems)
    assert not evolution.diary_path(WEEK).exists()


# --- the week -----------------------------------------------------------


def test_week_start_is_the_monday_regardless_of_which_day_it_is() -> None:
    wednesday = datetime(2026, 8, 5, 3, 0, tzinfo=UTC)
    assert _week_start(wednesday) == _week_start(NOW)


# --- retire, at the evolve level --------------------------------------------


async def test_retiring_a_rule_does_not_let_next_weeks_pass_revive_it(
    data_dir: Path, store: Store
) -> None:
    """docs/design/2026-08-05-m4-persona-design.md: `consumed_by` only ever
    moves forward, so a delete request stays honoured because the evidence
    that produced the rule cannot be handed to the model again."""
    ids = add_observations(store, 10)
    # Cite every observation as evidence, so retiring leaves none unconsumed -
    # otherwise the leftover 8 would legitimately support a *new* proposal,
    # which would not be testing revival from the same evidence at all.
    reply = json.dumps(
        {"rules": [{"body": "아침엔 인사만 짧게 한다", "evidence": ids, "key": "morning"}]}
    )
    evolution = pass_for(data_dir, store, reply, min_observations=5)
    await evolution.run(now=NOW)
    [rule_id] = [int(row["id"]) for row in store.active_persona_rules()]
    assert store.unconsumed_observations() == []

    learned = LearnedRules(data_dir, store)
    await learned.retire(rule_id, why="싫다", now=NOW)

    # A second week, same fake reply: with every observation already consumed,
    # there is nothing left to justify the same rule reappearing.
    next_week = datetime(2026, 8, 10, 7, 14, tzinfo=UTC)
    second = await pass_for(data_dir, store, reply, min_observations=5).run(now=next_week)

    assert second.skipped.startswith("not enough observations")
    assert store.active_persona_rules() == []


# --- standing instructions (docs/adr/0027) -----------------------------------


async def test_evolve_prompt_lists_standing_instructions(data_dir: Path, store: Store) -> None:
    """What the owner asked for directly is shown beside the rules, so the pass
    neither restates it as a rule of its own nor infers one against it."""
    add_observations(store, 10)
    asked: list[str] = []

    def instructions() -> list[str]:
        asked.append("read")
        return ["해요체로 말한다", "설정은 관리 화면에서 바꾼다"]

    provider = FakeProvider(FULL_REPLY)
    evolution = PersonaEvolution(
        data_dir, store, gateway_for(provider), min_observations=5, instructions=instructions
    )
    await evolution.run(now=NOW)

    prompt = provider.calls[0][-1].content
    heading = "# 사장님이 직접 준 상시 지시 (이와 겹치거나 어긋나는 규칙은 만들지 않는다)"
    assert f"{heading}\n- 해요체로 말한다\n- 설정은 관리 화면에서 바꾼다\n" in prompt
    # After the rules and before the observations, which stay last.
    assert prompt.index("# 지금 활성인 규칙") < prompt.index(heading)
    assert prompt.index(heading) < prompt.index("# 아직 규칙으로 정리되지 않은 관찰")
    assert asked == ["read"]


async def test_no_standing_instruction_adds_no_heading_and_a_skipped_pass_reads_none(
    data_dir: Path, store: Store
) -> None:
    add_observations(store, 10)
    provider = FakeProvider(FULL_REPLY)
    await PersonaEvolution(
        data_dir, store, gateway_for(provider), min_observations=5, instructions=lambda: []
    ).run(now=NOW)
    assert "상시 지시" not in provider.calls[0][-1].content

    def never() -> list[str]:
        raise AssertionError("a pass that makes no call must not read the instructions")

    skipped = await PersonaEvolution(
        data_dir, store, gateway_for(FakeProvider(FULL_REPLY)), instructions=never
    ).run(now=NOW)
    assert skipped.skipped == "already run this week"


async def test_the_write_lock_is_free_during_the_model_call_and_held_for_the_write(
    data_dir: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A correction made while the model is out must not be refused, and one made
    while `learned.md` is being written must wait rather than meet a locked
    database - so the lock is taken for the write and for nothing else."""
    import asyncio

    add_observations(store, 10)
    lock = asyncio.Lock()
    seen: dict[str, bool] = {}

    class Watching(FakeProvider):
        async def complete(self, messages: Any, **kwargs: Any) -> Any:
            seen["model call"] = lock.locked()
            return await super().complete(messages, **kwargs)

    rules = LearnedRules(data_dir, store)
    real_add = rules.add

    async def watched_add(*args: Any, **kwargs: Any) -> Any:
        seen["write"] = lock.locked()
        return await real_add(*args, **kwargs)

    monkeypatch.setattr(rules, "add", watched_add)
    evolution = PersonaEvolution(
        data_dir, store, gateway_for(Watching(FULL_REPLY)),
        min_observations=5, rules=rules, write_lock=lock,
    )
    result = await asyncio.wait_for(evolution.run(now=NOW), timeout=5)

    assert result.added == 1
    assert seen == {"model call": False, "write": True}
    assert not lock.locked()


async def test_a_write_that_fails_lets_go_of_the_write_lock(
    data_dir: Path, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    add_observations(store, 10)
    lock = asyncio.Lock()
    rules = LearnedRules(data_dir, store)

    async def diverged(*args: Any, **kwargs: Any) -> Any:
        raise LearnedFileDiverged(["손으로 쓴 규칙"])

    monkeypatch.setattr(rules, "add", diverged)
    evolution = PersonaEvolution(
        data_dir, store, gateway_for(FakeProvider(FULL_REPLY)),
        min_observations=5, rules=rules, write_lock=lock,
    )
    result = await asyncio.wait_for(evolution.run(now=NOW), timeout=5)

    assert result.added == 0 and result.problems
    assert not lock.locked()

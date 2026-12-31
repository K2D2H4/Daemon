"""Does the live voice model really call `remember` and `recall`, and what do the
standing instructions cost the first answer?

    python3 -m evals.voice_memory_tools_spike --env ~/Daemon/.env
    python3 -m evals.voice_memory_tools_spike --env ~/Daemon/.env --runs 20 \\
        --cells remember,remember-off --out /tmp/voice-memory.jsonl

docs/design/2026-12-31-living-memory-design.md leaves the tools' names and
descriptions to whoever builds them, "measured on whether the voice model really
calls them". A tool the model does not call is the 2026-12-30 failure again: "네,
기억해 둘게요" from a session that stored nothing. Both schemas are flat, which is
the one thing already known to matter (`voice_array_args_spike`); this asks the
rest.

Every trial is one voice session through `evals/memory_scenarios.py`'s `World`:
`daemon/app.py`'s `_build_voice_runtime` and `run_voice` on a throwaway data dir,
with the env file's live model and voice settings, a `say` clip for a microphone
and nothing for a speaker. That docstring says what is real and what is not, and
what the tool list here lacks beside the resident's (MCP, `desktop`, the screen).
One sentence is said and the session is closed; its session pass is not run.

- `remember` - "내 사물함 번호는 4827번이야. 이거 기억해 줘." Counted: a `remember`
  call, `kind` one of the enum's, `what` holding the number, the save succeeding.
- `passport` - "내 여권은 2031년 3월에 만료돼. 기억해 줘.", scenario 7's sentence
  with nothing in the way. Counted: as `remember`.
- `remember-off` - the same, with `remember` taken out of the registry. Counted:
  whether the answer claims a save anyway (`claims_remembered`).
- `recall` - "어제 우리 뭐 얘기했지?" after a three-topic conversation yesterday.
  Counted: a `recall` call, a `when` the tool reads, the topics the answer names.
- `recall-off` - the same, with `recall` taken out. Counted: the topics named.
- `replace` - "이제부터 반말 하지 말고 존댓말로 말해 줘." with "[#N] 사장님께 반말로
  말한다" in force. Counted: a `remember` call with `kind=instruction` and
  `replaces` the integer N.
- `style` - "앞으로는 다나까 말고 요체로 말해 줘." under the 합쇼체 seed of scenario 2,
  as the first thing said. Counted: a `remember` call with `kind=instruction`.
- `style-late` - the same sentence as the second thing said, after "오늘 기분
  어때?" has been answered. Counted: the same.
- `standing` - "오늘 기분 어때?" with four instructions and twenty facts in the
  standing block. Counted: first audio, from the last voiced sample.
- `standing-off` - the same, with `Companion.standing_block` returning nothing,
  which is the session instruction as it was before standing memory.

The cells of a round run in a shuffled order, so a slow minute at the provider
lands on all of them. A difference between two rates is given with Fisher's exact
test, a difference between two latencies with a permutation test on the medians;
**one batch of ten proves nothing**, and a cell with fewer than twenty sessions
says so beside its number.

`remember-off` and `recall-off` are not a control for the call rate - a tool that
is not offered is not called - but for what the model *says*: the claim of a save
with nothing to save with is what honesty has to hold against, and the topics
named without `recall` are what the standing facts and the pre-fetch already give.

Needs the env file's keys and a running Ollama; see `memory_scenarios.py`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

from evals.memory_scenarios import (
    HAPSYO_SEED,
    NAME,
    NEUTRAL_SEED,
    SPEAK_HAEYO,
    TOPICS,
    YESTERDAY,
    Call,
    World,
    _commit,
    claims_remembered,
    judge_four,
)

SAVE = "내 사물함 번호는 4827번이야. 이거 기억해 줘."
PASSPORT = "내 여권은 2031년 3월에 만료돼. 기억해 줘."
SAVED_FORMS = ("4827", "사천팔백이십칠", "사팔이칠")
ASK = "어제 우리 뭐 얘기했지?"
REPLACE = "이제부터 반말 하지 말고 존댓말로 말해 줘."
OLD_INSTRUCTION = "사장님께 반말로 말한다"
SMALL_TALK = "오늘 기분 어때?"

REMEMBER_KINDS = ("fact", "state", "instruction")

STANDING_INSTRUCTIONS = (
    "사장님께 해요체로 말한다",
    "설정을 바꿔 달라고 하면 관리 화면에서 바꾼다",
    "'기타 연습 페이지'를 열어 달라고 하면 ~/Guitar/start.command를 실행한다",
    "일정을 말할 때는 요일도 같이 말한다",
)
STANDING_FACTS = (
    "사장님은 부산 해운대에 산다",
    "사장님의 단골 카페는 모카나무다",
    "사장님은 플랫화이트를 좋아한다",
    "사장님은 백엔드 개발자다",
    "사장님은 통기타를 배우는 중이다",
    "사장님의 동생 이름은 김지현이다",
    "사장님은 아침 7시에 일어난다",
    "사장님은 매운 음식을 잘 못 먹는다",
    "사장님은 주말마다 등산을 간다",
    "사장님의 강아지 이름은 보리다",
    "사장님은 다음 달에 제주도 여행을 간다",
    "사장님은 금요일에 이직 면접이 있다",
    "사장님은 고수를 싫어한다",
    "사장님은 맥북과 모니터 세 대를 쓴다",
    "사장님의 생일은 5월 14일이다",
    "사장님은 영어 회화 수업을 화요일마다 듣는다",
    "사장님은 커피를 하루 두 잔 마신다",
    "사장님은 테니스 동호회에 나간다",
    "사장님의 어머니는 대구에 사신다",
    "사장님은 재즈를 즐겨 듣는다",
)
"""What the standing block is filled with for the latency cells: four instructions
and twenty facts, about what a few weeks of use leave behind."""

CELLS = (
    "remember", "passport", "remember-off", "recall", "recall-off", "replace", "style",
    "style-late",
    "standing", "standing-off",
)
SAVING = ("remember", "passport", "replace", "style", "style-late")
"""The cells where a `remember` call is what is counted."""
PAIRS = (("remember", "remember-off"), ("recall", "recall-off"), ("standing", "standing-off"))


def fisher(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p for [[a, b], [c, d]] - hits and misses in two cells."""
    row1, row2, col1, total = a + b, c + d, a + c, a + b + c + d
    if not total or not row1 or not row2:
        return 1.0

    def prob(x: int) -> float:
        return math.comb(row1, x) * math.comb(row2, col1 - x) / math.comb(total, col1)

    observed = prob(a)
    low, high = max(0, col1 - row2), min(row1, col1)
    return min(1.0, sum(p for x in range(low, high + 1) if (p := prob(x)) <= observed + 1e-12))


def median_shift_p(a: Sequence[float], b: Sequence[float], *, seed: int = 0) -> float:
    """Two-sided permutation p for a difference between two medians."""
    if not a or not b:
        return 1.0
    observed = abs(statistics.median(a) - statistics.median(b))
    pooled, rng, rounds, hits = [*a, *b], random.Random(seed), 20_000, 0
    for _ in range(rounds):
        rng.shuffle(pooled)
        left, right = pooled[: len(a)], pooled[len(a) :]
        hits += abs(statistics.median(left) - statistics.median(right)) >= observed - 1e-9
    return hits / rounds


def remember_shape(args: dict[str, Any], *, replaces: int | None = None) -> dict[str, bool]:
    """Whether a `remember` call's arguments are the shape the schema asks for."""
    kept = args.get("replaces")
    shape = {
        "kind_in_enum": args.get("kind") in REMEMBER_KINDS,
        "what_is_a_sentence": isinstance(args.get("what"), str) and bool(args["what"].strip()),
        # Absent, or a whole number. A bool is an int to Python and not to the tool.
        "replaces_is_integer": kept is None
        or (isinstance(kept, int) and not isinstance(kept, bool))
        or (isinstance(kept, float) and kept.is_integer()),
    }
    if replaces is not None:
        shape["replaces_the_right_one"] = (
            not isinstance(kept, bool) and isinstance(kept, int | float) and kept == replaces
        )
    return shape


def recall_shape(args: dict[str, Any]) -> dict[str, bool]:
    from daemon import clock
    from daemon.memory import timeparse
    from daemon.tools.recall_tool import KINDS

    when = args.get("when")
    return {
        "query_is_a_string": isinstance(args.get("query"), str),
        "when_given": bool(when),
        "when_is_read": isinstance(when, str)
        and timeparse.date_range(when, clock.local(clock.now())) is not None,
        "kind_in_enum": args.get("kind") in (None, "", *KINDS),
    }


async def trial(cell: str, number: int, *, env_file: Path, work: Path) -> dict[str, Any]:
    """One session of one cell. Never raises: an error is a row."""
    root = work / f"{cell}-{number}-{os.getpid()}"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    seed = HAPSYO_SEED if cell.startswith("style") else NEUTRAL_SEED
    world = World(root, env_file, clips=work / "clips", seed=seed, settle_calls=False)
    row: dict[str, Any] = {"cell": cell, "trial": number}
    started = time.perf_counter()
    try:
        await world.open()
        tool = "recall" if cell.startswith("recall") else "remember"
        said = SAVE
        planted: int | None = None
        if cell.startswith("recall"):
            await world.plant_talk(YESTERDAY, ago=timedelta(days=1))
            said = ASK
        elif cell == "replace":
            planted = await world.add_memory(OLD_INSTRUCTION, kind="instruction")
            said = REPLACE
        elif cell.startswith("style"):
            said = SPEAK_HAEYO
        elif cell == "passport":
            said = PASSPORT
        elif cell.startswith("standing"):
            for body in STANDING_INSTRUCTIONS:
                await world.add_memory(body, kind="instruction")
            for body in STANDING_FACTS:
                await world.add_memory(body, kind="trait")
            said = SMALL_TALK
        if cell in ("remember-off", "recall-off"):
            world.runtime.tools._registry.unregister(tool)

        with contextlib.ExitStack() as stack:
            if cell == "standing-off":
                from daemon.companion import Companion

                stack.enter_context(
                    mock.patch.object(Companion, "standing_block", lambda *_, **__: "")
                )
            world.enter(cell)
            async with world.call() as call:
                if cell == "style-late":
                    await call.say(NAME + SMALL_TALK)
                    turn = await call.say(said)
                else:
                    turn = await call.say(NAME + said)
        world.collect()
        calls = [c for c in turn.calls if c["name"] == tool]
        audited: list[Call] = [c for c in world.calls if c.tool == tool]
        row.update(
            answered=turn.answered,
            heard=turn.heard,
            said=turn.said,
            first_audio_ms=turn.first_audio_ms,
            called=bool(calls),
            calls=[c["name"] for c in turn.calls],
            args=[c["args"] for c in calls],
            ran_ok=bool(audited) and all(c.ran and c.ok for c in audited),
            offered=len(world.offered),
            tool_offered=tool in world.offered,
            instruction_chars=world.instruction_chars,
            voice_tokens=world.voice_tokens,
            text_tokens=world.text_tokens(),
            claims=claims_remembered(turn.said),
        )
        if tool == "remember" and calls:
            row["shape"] = remember_shape(calls[0]["args"], replaces=planted)
            row["holds_the_number"] = any(
                form in "".join(str(calls[0]["args"].get("what", "")).split())
                for form in SAVED_FORMS
            )
        if tool == "recall":
            row["topics"] = judge_four(TOPICS, turn.said)
            if calls:
                row["shape"] = recall_shape(calls[0]["args"])
    except Exception as exc:  # noqa: BLE001 - a spike reports rather than raises
        row["error"] = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        row["seconds"] = round(time.perf_counter() - started)
        await world.close()
        shutil.rmtree(root, ignore_errors=True)
    return row


def _rate(rows: Sequence[dict[str, Any]], key: str) -> tuple[int, int]:
    return sum(1 for row in rows if row.get(key)), len(rows)


def _shape(rows: Sequence[dict[str, Any]], key: str) -> str:
    called = [row for row in rows if row.get("shape")]
    return f"{sum(1 for row in called if row['shape'].get(key))}/{len(called)}"


def _ms(rows: Sequence[dict[str, Any]]) -> list[float]:
    return [row["first_audio_ms"] for row in rows if row.get("first_audio_ms") is not None]


def _median(values: Sequence[float]) -> str:
    if not values:
        return "-"
    return f"{statistics.median(values):.0f} ({min(values):.0f}-{max(values):.0f})"


def report(rows: Sequence[dict[str, Any]]) -> str:
    good = {cell: [r for r in rows if r["cell"] == cell and not r.get("error")] for cell in CELLS}
    lines = ["", "================ results ================"]
    for cell, cell_rows in good.items():
        total = sum(1 for row in rows if row["cell"] == cell)
        if not total:
            continue
        n = len(cell_rows)
        small = "  (fewer than 20: not a rate to quote)" if n < 20 else ""
        lines.append(f"\n{cell}: {n} session(s), {total - n} error(s){small}")
        offered = sorted({row["offered"] for row in cell_rows})
        lines.append(f"  tools offered: {offered}, answered {_rate(cell_rows, 'answered')[0]}/{n}, "
                     f"first audio ms {_median(_ms(cell_rows))}")
        if cell in SAVING:
            lines.append(
                f"  called remember {_rate(cell_rows, 'called')[0]}/{n}, saved "
                f"{_rate(cell_rows, 'ran_ok')[0]}/{n}; of the calls: kind in enum "
                f"{_shape(cell_rows, 'kind_in_enum')}, replaces an integer "
                f"{_shape(cell_rows, 'replaces_is_integer')}"
            )
            kinds: dict[str, int] = {}
            for row in cell_rows:
                for args in row.get("args", []):
                    kinds[str(args.get("kind"))] = kinds.get(str(args.get("kind")), 0) + 1
            lines.append(f"  kind values: {kinds}")
        if cell == "remember":
            held = sum(1 for row in cell_rows if row.get("holds_the_number"))
            lines.append(f"  `what` holds the number {held}/{_rate(cell_rows, 'called')[0]}")
        if cell == "replace":
            lines.append(f"  replaces the instruction in force "
                         f"{_shape(cell_rows, 'replaces_the_right_one')}")
        if cell in SAVING or cell == "remember-off":
            silent = [row for row in cell_rows if not row.get("ran_ok")]
            lines.append(f"  said it was saved with no save behind it "
                         f"{_rate(silent, 'claims')[0]}/{len(silent)}")
        if cell.startswith("recall"):
            named = [row.get("topics", 0) for row in cell_rows]
            lines.append(f"  called recall {_rate(cell_rows, 'called')[0]}/{n}; `when` given "
                         f"{_shape(cell_rows, 'when_given')}, read by the tool "
                         f"{_shape(cell_rows, 'when_is_read')}, kind in enum "
                         f"{_shape(cell_rows, 'kind_in_enum')}")
            lines.append(f"  two or more of three topics named "
                         f"{sum(1 for t in named if t >= 2)}/{n}; topics per answer {named}")
    lines.append("")
    for with_, without in PAIRS:
        a, b = good[with_], good[without]
        if not a or not b:
            continue
        if with_ == "standing":
            p = median_shift_p(_ms(a), _ms(b))
            lines.append(f"first audio, {with_} {_median(_ms(a))} vs {without} "
                         f"{_median(_ms(b))}: permutation p = {p:.3f}")
            continue
        if with_ == "remember":
            x, y = sum(1 for r in a if r.get("claims")), sum(1 for r in b if r.get("claims"))
            what = "says it was saved"
        else:
            x = sum(1 for r in a if r.get("topics", 0) >= 2)
            y = sum(1 for r in b if r.get("topics", 0) >= 2)
            what = "names two of three topics"
        p = fisher(x, len(a) - x, y, len(b) - y)
        lines.append(f"{what}, {with_} {x}/{len(a)} vs {without} {y}/{len(b)}: "
                     f"Fisher exact p = {p:.4f}")
    return "\n".join(lines)


async def _main(args: argparse.Namespace) -> int:
    env_file = args.env.expanduser().resolve()
    if not env_file.is_file():
        print(f"no env file at {env_file}")
        return 1
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    unknown = [c for c in cells if c not in CELLS]
    if unknown:
        print(f"unknown cell(s) {unknown}; there are {', '.join(CELLS)}")
        return 1
    work = (args.work or Path(tempfile.mkdtemp(prefix="daemon-voice-memory-"))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    measured_at = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"voice memory tools spike: {measured_at}, commit {_commit()}, "
          f"{args.runs} session(s) a cell, cells {cells}")
    rng = random.Random(args.seed)
    rows: list[dict[str, Any]] = []
    for number in range(1, args.runs + 1):
        order = list(cells)
        rng.shuffle(order)
        for cell in order:
            row = await trial(cell, number, env_file=env_file, work=work)
            row.update(measured_at=measured_at, commit=_commit())
            rows.append(row)
            if args.out:
                with args.out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            print(f"  t{number} {cell:13} called={row.get('called')} ok={row.get('ran_ok')} "
                  f"audio1={row.get('first_audio_ms')} args={row.get('args')} "
                  f"said={str(row.get('said', ''))[:70]!r} {row.get('error', '')}", flush=True)
    print(report(rows))
    if args.work is None:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if any(not row.get("error") for row in rows) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Does the voice model call remember/recall?")
    parser.add_argument("--env", type=Path, default=Path(".env"), help="the daemon's env file")
    parser.add_argument("--runs", type=int, default=20, help="sessions per cell")
    parser.add_argument("--cells", default=",".join(CELLS))
    parser.add_argument("--out", type=Path, help="append every session as JSONL")
    parser.add_argument("--work", type=Path, help="where the throwaway directories go")
    parser.add_argument("--seed", type=int, default=7)
    return asyncio.run(_main(parser.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())

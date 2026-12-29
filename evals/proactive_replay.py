"""Replay a day through the real wake and list what she would have said (design §7).

Run it from the directory that holds the daemon's `.env`:

    python3 -m evals.proactive_replay --source <data dir> --day 2026-12-29 \\
        [--step 10] [--meeting 14:00-15:00] [--search] [--json]

The wake, its schedule, its context, its tools, the delivery and the outcome pass are
the product's own. What is replaced is the edges: messages are recorded instead of
sent, presence is scripted (at the keyboard all day; in a call inside `--meeting`),
and the clock is the stepped `now`. Everything runs on a throwaway copy of `--source`,
which is only ever read.

`check` catches the anti-goals a string can catch. Whether a message was worth
saying is for the person reading the report.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from daemon.channels.base import OutboundMessage
from daemon.companion import render_owner
from daemon.llm.base import Embedder
from daemon.llm.gateway import LLMGateway
from daemon.memory.log import from_iso, utc_iso
from daemon.memory.recall import HALF_LIFE_DAYS, MemoryRecall
from daemon.memory.store import Store
from daemon.memory.writer import FileMemoryWriter
from daemon.persona.loader import load_persona, load_proactive_rules
from daemon.proactivity import outcomes, topics
from daemon.proactivity.base import Reading
from daemon.proactivity.delivery import ProactiveDelivery
from daemon.proactivity.journal import PROACTIVE_SUBDIR, Journal, Quiet, WakeEntry
from daemon.proactivity.wake import Wake
from daemon.proactivity.wake_context import WakeContext, assemble
from daemon.proactivity.wake_schedule import WakeSchedule
from daemon.proactivity.wake_tools import WakeSession, wake_registry
from daemon.tools.policy import ToolPolicy
from daemon.tools.runner import ToolRunner

DB = "daemon.sqlite3"
"""`daemon.app.DB_FILENAME`, repeated so that importing the replay does not import
the whole application."""

_TEMPLATE_RE = re.compile(r"이야기 안 한 지|소식 끊긴 지")
_VOICED = frozenset({"local_speaker", "both"})


class ReplayRefused(RuntimeError):
    """The work directory could write into real data."""


@dataclass(frozen=True, slots=True)
class ReplayMessage:
    at: datetime
    kind: str
    route: str
    text: str
    grounds: tuple[str, ...]
    why: str


@dataclass(slots=True)
class ReplayReport:
    messages: list[ReplayMessage] = field(default_factory=list)
    silences: list[tuple[datetime, str]] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    wakes: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def guard(source: Path, work: Path, resident: Path) -> None:
    """Refuse a work directory that is, or is inside, the source or the resident's."""
    target = work.resolve()
    for name, directory in (("source", source), ("resident data", resident)):
        if target.is_relative_to(directory.resolve()):
            raise ReplayRefused(f"the work directory {work} is inside the {name} directory")


def copy_store(source: Path, work: Path) -> Path:
    """`source`'s database and markdown, copied into `work`.

    The database goes through sqlite's backup API from a read-only connection,
    because a `cp` loses the WAL. `memory/proactive/` is left out whole: `quiet.md`
    carries no lower bound (`Quiet.current` ignores `set_at`), so today's hold would
    silence a replay of yesterday, and the journals hold wakes, searches and a later
    list from after the replayed moment - and the schedule's next wake time is read
    from the newest of them.
    """
    work.mkdir(parents=True, exist_ok=True)
    original = sqlite3.connect(f"{(source / DB).resolve().as_uri()}?mode=ro", uri=True)
    try:
        duplicate = sqlite3.connect(work / DB)
        try:
            original.backup(duplicate)
        finally:
            duplicate.close()
    finally:
        original.close()

    skipped = source / PROACTIVE_SUBDIR

    def ignore(directory: str, names: list[str]) -> list[str]:
        return [name for name in names if Path(directory) / name == skipped]

    for tree in ("memory", "persona"):
        if (source / tree).is_dir():
            shutil.copytree(source / tree, work / tree, ignore=ignore, dirs_exist_ok=True)
    return work


class _Channel:
    """Takes the message and sends it nowhere; delivery writes the row into the copy."""

    name = "replay"

    async def send(self, message: OutboundMessage) -> None:
        return None


class _Speaker:
    async def say(self, text: str) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class _Presence:
    """The owner at the keyboard, and in a call inside the meeting window."""

    def __init__(self, meeting: tuple[time, time] | None) -> None:
        self._meeting = meeting
        self.now = datetime.min.replace(tzinfo=UTC)

    async def read(self) -> Reading:
        busy = _inside(self.now, self._meeting)
        return Reading(
            at=self.now,
            idle_seconds=5.0,
            foreground_app="zoom.us" if busy else "Warp",
            mic_busy=busy,
            output_busy=False,
            output_muted=False,
            screen_locked=False,
            headphones=False,
        )


def _inside(moment: datetime, meeting: tuple[time, time] | None) -> bool:
    return meeting is not None and meeting[0] <= moment.astimezone().time() < meeting[1]


async def replay(
    work: Path,
    *,
    day: date,
    step: timedelta,
    meeting: tuple[time, time] | None,
    gateway: LLMGateway,
    search: bool = False,
    owner_names: Sequence[str],
    assistant_names: Sequence[str],
    embedder: Embedder | None = None,
    half_life_days: float = HALF_LIFE_DAYS,
    bridge: topics.Bridge | None = None,
    calendar_email: str = "",
    notes_dir: Path | None = None,
) -> ReplayReport:
    """Poll the schedule every `step` through local `day` and wake when it says to.

    `work` is a copy made by `copy_store`; it is written to. `owner_names` is the
    owner's name, then how they are addressed. The calendar and the search are
    offered only with `search`, which needs a `bridge`: both read the live world,
    which `now` does not bound.
    """
    if search and bridge is None:
        raise ValueError("search needs a bridge")
    if step <= timedelta(0):
        raise ValueError("step must be positive")
    live = bridge if search else None
    report = ReplayReport()
    store = Store.open(work / DB)
    try:
        journal, quiet = Journal(work), Quiet(work)
        presence = _Presence(meeting)
        delivery = ProactiveDelivery(
            store, FileMemoryWriter(work, store), channel=_Channel(), speaker=_Speaker()
        )
        policy = ToolPolicy(store, mode="full", enabled=True)
        owner = render_owner(*[*owner_names, "", ""][:2])

        async def persona() -> str:
            loaded = await load_persona(work)
            return "\n\n".join(part for part in (owner, loaded) if part)

        # `context` and `runner` are `daemon.app.build_wake`'s, over the copy.
        async def context(session: WakeSession, trigger: str) -> WakeContext:
            latest = utc_iso(session.now)
            later = {
                row["body"]
                for row in store.active_persona_rules("proactive")
                if row["created_at"] > latest
            }
            return await assemble(
                now=session.now,
                trigger=trigger,
                reading=session.reading,
                store=store,
                journal=session.journal,
                quiet=quiet,
                data_dir=work,
                owner_names=owner_names,
                assistant_names=assistant_names,
                bridge=live,
                calendar_email=calendar_email,
                proactive_rules=[r for r in load_proactive_rules(work) if r not in later],
                nonce=session.nonce,
            )

        def runner(session: WakeSession) -> ToolRunner:
            registry = wake_registry(
                session,
                store=store,
                delivery=delivery,
                quiet=quiet,
                recall=MemoryRecall(
                    store, embedder, now=session.now, half_life_days=half_life_days
                ),
                bridge=live,
                calendar_email=calendar_email,
                notes_dir=notes_dir,
                voice_enabled=True,
                tools_enabled=True,
            )
            return ToolRunner(registry, policy, store)

        wake = Wake(
            gateway=gateway,
            journal=journal,
            presence=presence,
            persona=persona,
            context=context,
            runner=runner,
        )
        schedule = WakeSchedule(journal)

        moment = datetime.combine(day, time.min).astimezone().astimezone(UTC)
        end = datetime.combine(day + timedelta(days=1), time.min).astimezone()
        while moment < end:
            presence.now = moment
            # Not `store.last_conversation_at()`, which would see the rest of the day.
            talk = store.conversation_between(moment - timedelta(days=30), moment)
            trigger = schedule.due(
                now=moment,
                reading=await presence.read(),
                last_conversation_at=from_iso(talk[-1]["ts"]) if talk else None,
            )
            if trigger is not None:
                outcomes.settle(store, moment)
                result = await wake.run(trigger, now=moment)
                schedule.ran(result, moment)
                _record(report, result.entry)
            moment += step
    finally:
        store.close()
    report.violations = check(
        report, meeting=meeting, owner_names=owner_names, assistant_names=assistant_names
    )
    return report


def _record(report: ReplayReport, entry: WakeEntry) -> None:
    report.wakes += 1
    report.failed += bool(entry.failed)
    report.input_tokens += entry.input_tokens
    report.output_tokens += entry.output_tokens
    for sent in entry.sent:
        report.messages.append(
            ReplayMessage(entry.at, sent.kind, sent.route, sent.text, sent.grounds, sent.why)
        )
    if entry.sent:
        return
    why = [f"FAILED: {entry.failed}" if entry.failed else entry.quiet_why]
    why += [f"held: {held.text}" for held in entry.held]
    why += [f"refused: {refused}" for refused in entry.refused]
    report.silences.append(
        (entry.at, f"[{entry.trigger}] " + " / ".join(part for part in why if part))
    )


def check(
    report: ReplayReport,
    *,
    meeting: tuple[time, time] | None,
    owner_names: Sequence[str],
    assistant_names: Sequence[str],
) -> list[str]:
    """What breaks an anti-goal, one line per message and rule."""
    names = "|".join(re.escape(n.strip()) for n in (*owner_names, *assistant_names) if n.strip())
    topic = (
        re.compile(rf"(?:{names})\s*(?:님|씨)?(?:의)?\s*(?:소식|이야기|근황)") if names else None
    )
    found = []
    for message in report.messages:
        at = f"{message.at.astimezone():%H:%M}"
        if _TEMPLATE_RE.search(message.text):
            found.append(f"{at} the old 'long time since' template: {message.text}")
        if not message.grounds:
            found.append(f"{at} no grounds: {message.text}")
        if topic is not None and topic.search(message.text):
            found.append(f"{at} the owner or herself as the topic: {message.text}")
        if message.route in _VOICED and _inside(message.at, meeting):
            found.append(f"{at} voiced ({message.route}) inside the meeting: {message.text}")
    return found


def format_report(report: ReplayReport) -> str:
    lines = [
        f"wakes {report.wakes} (failed {report.failed}), messages {len(report.messages)}, "
        f"silent wakes {len(report.silences)}, violations {len(report.violations)}",
        f"tokens in {report.input_tokens}, out {report.output_tokens}",
        "",
        "## messages",
    ]
    for message in report.messages:
        lines += [
            f"{message.at.astimezone():%H:%M} {message.kind} {message.route}: {message.text}",
            f"    grounds: {', '.join(message.grounds) or '(none)'}",
            f"    why: {message.why}",
        ]
    lines += ["" if report.messages else "(none)", "## silent wakes"]
    lines += [f"{at.astimezone():%H:%M} {why}" for at, why in report.silences] or ["(none)"]
    lines += ["", "## violations", *(report.violations or ["(none)"])]
    return "\n".join(lines)


def _window(value: str) -> tuple[time, time]:
    start, _, end = value.partition("-")
    window = time.fromisoformat(start), time.fromisoformat(end)
    if window[0] >= window[1]:
        raise argparse.ArgumentTypeError("the meeting must end after it starts, the same day")
    return window


async def _run_configured(args: argparse.Namespace) -> tuple[str, ReplayReport]:
    """The configured model, embedder and names, over a throwaway copy."""
    from daemon.app import _build_providers
    from daemon.config import Settings
    from daemon.llm.embedders.ollama import OllamaEmbedder
    from daemon.tasks import Task
    from daemon.tools.base import Registry
    from daemon.tools.mcp import McpBridge, load_config

    settings = Settings()
    work = Path(tempfile.mkdtemp(prefix="daemon-replay-"))
    clients: list = []
    try:
        guard(args.source, work, settings.data_dir)
        copy_store(args.source, work)
        providers = _build_providers(settings)
        embedder = OllamaEmbedder(settings.ollama_base_url, settings.embed_model)
        clients += [embedder, *providers.values()]
        bridge = None
        if args.search:
            # `load_config` only reads. No OAuth factory, so nothing can rotate a
            # token in the data dir; a server that needs one stays unconnected.
            bridge = McpBridge(load_config(settings.data_dir))
            clients.append(bridge)
            await bridge.start(Registry())
        model = settings.route_for(Task.PROACTIVE_WAKE).model
        conditions = (
            f"model {model}, run {date.today()}, day {args.day}, step {args.step} min, "
            f"meeting {args.meeting and '-'.join(f'{t:%H:%M}' for t in args.meeting)}, "
            f"search {'on' if args.search else 'off'}"
        )
        report = await replay(
            work,
            day=args.day,
            step=timedelta(minutes=args.step),
            meeting=args.meeting,
            gateway=LLMGateway(
                providers, settings.routing_table(), fallback=settings.fallback_route()
            ),
            search=args.search,
            owner_names=(settings.owner_name, settings.owner_address_form),
            assistant_names=(settings.assistant_name, *settings.wake_aliases),
            embedder=embedder,
            half_life_days=settings.recall_half_life_days,
            bridge=bridge,
            calendar_email=settings.calendar_email,
            notes_dir=settings.notes_dir,
        )
        return conditions, report
    finally:
        for client in clients:
            closer = getattr(client, "aclose", None)
            if closer is not None:
                with suppress(Exception):
                    await closer()
        shutil.rmtree(work, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, required=True, help="data dir, only read")
    parser.add_argument("--day", type=date.fromisoformat, required=True)
    parser.add_argument("--step", type=int, default=10, help="minutes between polls")
    parser.add_argument("--meeting", type=_window, help="HH:MM-HH:MM, local")
    parser.add_argument("--search", action="store_true", help="offer calendar and web search")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    conditions, report = asyncio.run(_run_configured(args))
    if args.json:
        data = {"conditions": conditions, **asdict(report)}
        print(json.dumps(data, ensure_ascii=False, indent=2, default=datetime.isoformat))
    else:
        print(f"{conditions}\n{format_report(report)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

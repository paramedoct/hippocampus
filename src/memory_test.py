from __future__ import annotations

import json
import random
import re
import secrets
import subprocess
import sys
from dataclasses import asdict, dataclass
from itertools import cycle, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import Any

from .chat import RECENT_TURNS
from .episodes import BATCH_SIZE
from .memory import MemoryStore
from .ollama import Ollama
from .trace import Trace

CONTROL = "How do I boil rice?"
FILLER = (
    "Thanks for chatting.",
    "It looks cloudy outside.",
    "The window is open.",
    "Good to see you.",
    "It is quiet here now.",
)


@dataclass(frozen=True)
class MemoryCase:
    kind: str
    statement: str
    question: str
    expected: str


def memory_cases() -> list[MemoryCase]:
    cases = [
        MemoryCase(
            "preference",
            f"I prefer {tea} tea to coffee.",
            "What do I prefer to drink instead of coffee?",
            f"{tea} tea",
        )
        for tea in ("jasmine", "peppermint", "hibiscus", "rooibos")
    ]
    cases.extend(
        MemoryCase(
            "preference",
            f"My favorite music genre is {genre}.",
            "What music genre do I usually prefer?",
            genre,
        )
        for genre in ("bluegrass", "synthwave", "chamber pop", "bossa nova")
    )
    cases.extend(
        MemoryCase(
            "event",
            f"I have a pottery workshop at {venue} on Thursday.",
            "Where is the pottery workshop I mentioned before?",
            venue,
        )
        for venue in ("Cedar Studio", "Maple Hall", "Oak Workshop", "Birch Arts Center")
    )
    return cases


def trace_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    # Ignore the last line until the writer has finished appending it.
    complete = path.read_bytes().rpartition(b"\n")[0]
    return [json.loads(line) for line in complete.splitlines()]


def show_event(console: Trace, row: dict[str, Any]) -> None:
    detail = row.get("context")
    event = row["event"]
    if detail is not None and event == "context.selected":
        print(f"› {detail['current']}", file=sys.stderr, flush=True)
    if detail is not None and event == "turn.finished":
        reply = detail["reply"]
        if row.get("output_limit_reached"):
            reply += "\n\n[Output limit reached]"
        console.answer(reply, stream=sys.stderr)
    fields = {
        key: value
        for key, value in row.items()
        if key not in {"at", "session", "scope", "turn", "event", "context"}
    }
    console.emit(event, scope=row["scope"], turn=row["turn"], detail=detail, **fields)


def run_chat_process(
    command: list[str],
    root: Path,
    phase: str,
    messages: tuple[str, ...],
    timeout: float,
    console: Trace,
    *,
    wait_for_review: bool = False,
) -> list[dict[str, Any]]:
    trace = root / f"{phase}.jsonl"
    print(f"\n[{phase.upper()}]", file=sys.stderr, flush=True)
    with (
        (root / f"{phase}.stderr").open("w+", encoding="utf-8") as errors,
        subprocess.Popen(
            [*command, "--debug-context", "--trace-file", str(trace)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=errors,
            text=True,
        ) as process,
    ):
        try:
            assert process.stdin is not None
            process.stdin.write("\n".join(messages) + "\n")
            process.stdin.flush()
            deadline = monotonic() + timeout * (len(messages) + 2)
            shown = 0
            while True:
                records = trace_records(trace)
                for record in records[shown:]:
                    show_event(console, record)
                shown = len(records)
                if process.poll() is not None:
                    break
                review_done = any(row["event"] == "episode.finished" for row in records)
                if not process.stdin.closed and (not wait_for_review or review_done):
                    process.stdin.write("/quit\n")
                    process.stdin.close()
                if monotonic() >= deadline:
                    raise TimeoutError(
                        f"{phase} timed out waiting for the chat process"
                    )
                sleep(0.2)
            for record in trace_records(trace)[shown:]:
                show_event(console, record)
            if process.returncode != 0:
                errors.seek(0)
                error = next(
                    (
                        line.strip()
                        for line in reversed(errors.readlines())
                        if line.startswith("Error:")
                    ),
                    "",
                )
                raise RuntimeError(
                    f"{phase} exited with code {process.returncode}. {error}".rstrip()
                )
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    return trace_records(trace)


def contains(text: str, expected: str) -> bool:
    return (
        re.search(rf"(?<!\w){re.escape(expected)}(?!\w)", text, re.IGNORECASE)
        is not None
    )


def score_recall(events: list[dict[str, Any]], expected: str) -> dict[str, object]:
    answer = ""
    control_answer = ""
    retrieved = False
    control_lookup = False
    outside_recent_context = False
    lookup_decision: str | None = None
    recall_ms: float | None = None
    for row in events:
        turn = row.get("turn")
        event = row["event"]
        context = row.get("context", {})
        if event == "context.restored":
            outside_recent_context = not any(
                contains(message["content"], expected) for message in context["history"]
            )
        if event == "ollama.request" and turn == 1:
            sent = context["request"].get("messages", [])
            retrieved |= any(
                message.get("role") == "tool"
                and contains(message.get("content", ""), expected)
                for message in sent
            )
        if event in ("memory.lookup", "memory.search") and turn == 2:
            control_lookup = True
        if event == "memory.lookup" and turn == 1:
            lookup_decision = "profile_found" if row["found"] else "profile_missing"
        if event == "memory.search" and turn == 1:
            lookup_decision = row["decision"]
        if event == "turn.finished" and turn == 1:
            answer = context["reply"]
            recall_ms = row.get("elapsed_ms")
        if event == "turn.finished" and turn == 2:
            control_answer = context["reply"]
    return {
        "outside_recent_context": outside_recent_context,
        "retrieved": retrieved,
        "lookup_decision": lookup_decision,
        "recall_ms": recall_ms,
        "answer_contains_expected": contains(answer, expected),
        "control_clean": bool(control_answer)
        and not control_lookup
        and not contains(control_answer, expected),
        "answer": answer,
        "control_answer": control_answer,
    }


def run_memory_trial(
    ollama: Ollama, case: MemoryCase, min_score: float, min_gap: float, console: Trace
) -> dict[str, object]:
    with TemporaryDirectory(prefix="hippocampus-memory-test-") as directory:
        root = Path(directory)
        db = root / "memory.sqlite3"
        command = [
            sys.executable,
            "-m",
            "src.main",
            "--db",
            str(db),
            "--url",
            ollama.url,
            "--chat-model",
            ollama.chat_model,
            "--embedding-model",
            ollama.embedding_model,
            "--timeout",
            str(ollama.timeout),
            "chat",
            "--min-score",
            str(min_score),
            "--min-gap",
            str(min_gap),
        ]
        filler_count = RECENT_TURNS + BATCH_SIZE - 1
        inputs = (case.statement, *islice(cycle(FILLER), filler_count))
        store_events = run_chat_process(
            command,
            root,
            "store",
            inputs,
            ollama.timeout,
            console,
            wait_for_review=True,
        )
        review = next(
            (row for row in store_events if row["event"] == "episode.finished"), {}
        )
        store = MemoryStore(db)
        saved = any(
            contains(text, case.expected)
            for text in (
                *store.profile_facts().values(),
                *(event.text for event in store.recent_episodes()),
            )
        )
        events = run_chat_process(
            command, root, "recall", (case.question, CONTROL), ollama.timeout, console
        )
        result = score_recall(events, case.expected)
        passed = saved and all(
            result[key]
            for key in (
                "outside_recent_context",
                "retrieved",
                "answer_contains_expected",
                "control_clean",
            )
        )
        return {
            "saved": saved,
            "curation_action": review.get("action"),
            "curation_ms": review.get("elapsed_ms"),
            "passed": passed,
            **result,
        }


def run_memory_tests(
    ollama: Ollama,
    runs: int,
    seed: int | None,
    min_score: float,
    min_gap: float,
    *,
    debug_context: bool = False,
) -> int:
    if runs < 1:
        raise ValueError("Use at least one memory test run")
    actual_seed = seed if seed is not None else secrets.randbits(32)
    rng = random.Random(actual_seed)
    console = Trace(terminal=True, path=None, context=debug_context)
    cases = memory_cases()
    passed = 0
    for index in range(runs):
        if index % len(cases) == 0:
            rng.shuffle(cases)
        case = cases[index % len(cases)]
        print(
            f"Memory test {index + 1}/{runs} ({case.kind}, seed {actual_seed})",
            file=sys.stderr,
            flush=True,
        )
        try:
            result = run_memory_trial(ollama, case, min_score, min_gap, console)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            result = {"passed": False, "error": str(error)}
        passed += int(bool(result["passed"]))
        print(
            json.dumps(
                {"run": index + 1, "seed": actual_seed, **asdict(case), **result}
            ),
            flush=True,
        )
    print(f"Memory tests: {passed}/{runs} passed", file=sys.stderr)
    return int(passed != runs)

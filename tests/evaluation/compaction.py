"""Local replay with synthetic conversations only."""

import argparse
import json
import resource
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import config
from conversation.context import DEFAULT_SYSTEM_PROMPT
from events import Trace
from memory.extraction import consolidate_conversation
from memory.recall.retrieval import respond_with_retrieval
from memory.store import MemoryStore
from ollama_client import Message, Ollama, Reply

CASES = [
    {
        "dialogue": [
            "나는 도예를 배워. 저녁 수업이 좋아.",
            "친구 지현은 부산으로 이사할 예정이고 나는 수원에 계속 살아.",
        ],
        "questions": [
            "내가 선호하는 수업 시간은 언제야?",
            "지현은 어디로 이사해?",
            "난 어디 살아?",
            "안녕!",
        ],
    },
    {
        "dialogue": [
            "오늘 무릎이 아파서 병원에 갔어. 과사용일 수도 있대.",
            "물리치료만 받았어. 약이나 주사는 안 받았어.",
        ],
        "questions": [
            "나 병원에서 어떤 치료를 받았지?",
            "원인이 확정됐다고 했나?",
            "구름은 왜 하얘?",
        ],
    },
    {
        "dialogue": [
            "독서 모임은 은하서점에서 내일 오후 세 시야.",
            "아, 오후 다섯 시로 바뀌었어. 장소는 그대로야.",
        ],
        "questions": ["우리 독서 모임 언제 어디서 하기로 했지?"],
    },
    {
        "dialogue": [
            "첫 전시를 열면 너한테 먼저 알려주기로 하자. 기획은 동생이 맡았어."
        ],
        "questions": ["드디어 전시 날짜 잡혔어!", "전시 기획은 누가 맡았지?"],
    },
]


Record = dict[str, Any]


def run_case(case: Record, model: str) -> Record:
    events: list[Record] = []
    trace = Trace(listener=events.append, context=True)
    o = Ollama(
        config.OLLAMA_URL, model, config.EMBEDDING_MODEL, timeout=300, trace=trace
    )
    report: Record = {
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip(),
        "model": model,
        "min_score": 0.20,
        "initial_memories": [],
        "embedding": o.embedding_model,
        "prompt": DEFAULT_SYSTEM_PROMPT,
        "turns": len(case["dialogue"]),
        "events": events,
        "answers": [],
    }
    with TemporaryDirectory() as d:
        db = MemoryStore(Path(d) / "case.db")
        history: list[Message] = []

        def ask(q: str, h: list[Message]) -> Reply:
            start = time.monotonic()
            answer = respond_with_retrieval(
                o, db, h, q, min_score=0.20, system_prompt=DEFAULT_SYSTEM_PROMPT
            )
            report["answers"].append((q, answer.text, time.monotonic() - start))
            return answer

        for q in case["dialogue"]:
            start_index = len(history)
            a = ask(q, history)
            db.save_turn(
                q,
                a.text,
                assistant_used_memory=a.used_memory,
                recalled_context=history[start_index:],
                recalled_ids=a.recalled_ids,
            )
            history.extend(
                [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a.text},
                ]
            )
        if history:
            db.start_conversation()
            turns, _ = db.pending_conversation()
            start = time.monotonic()
            version = db.memory_version()
            edits = consolidate_conversation(o, turns, db)
            if not db.finish_passages([t for t, _ in turns], version, edits):
                raise RuntimeError("Unexpected snapshot conflict")
            report["seconds"] = time.monotonic() - start
            report["notes"] = db.memory_records()
        for q in case["questions"]:
            ask(q, [])
    report["peak_client_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return report


def compare_runs(baseline: Record, candidate: Record) -> Record:
    def metrics(run: Record) -> Record:
        events = run.get("events", [])
        searches = [e for e in events if e["event"] == "memory.search"]
        return {
            "searches": len(searches),
            "delivered": sum(bool(e.get("included")) for e in searches),
            "latency": [round(t, 2) for _, _, t in run.get("answers", [])],
            "seconds": run.get("seconds"),
            "calls": sum(e["event"] == "ollama.request" for e in events),
            "tokens": [
                (e.get("prompt_tokens"), e.get("output_tokens"))
                for e in events
                if e["event"] == "ollama.response"
            ],
        }

    return {
        "baseline": metrics(baseline),
        "candidate": metrics(candidate),
        "first_drift": next(
            (i for i, r in enumerate(candidate.get("rounds", []), 1) if r.get("drift")),
            None,
        ),
    }


def repeat_merge() -> Iterator[Record]:
    """Exercise recall followed by one summary per conversation."""

    with TemporaryDirectory() as directory:
        store = MemoryStore(Path(directory) / "repeat.db")
        yield from _repeat(store)


def _repeat(store: MemoryStore) -> Iterator[Record]:
    o = Ollama(
        config.OLLAMA_URL, config.CHAT_MODEL, config.EMBEDDING_MODEL, timeout=300
    )
    old = "사용자는 친구 민지와 매주 토요일 숲길을 걷는다. 비가 오면 쉬기로 했다."
    store.remember(o, "user", "2026-12-01T00:00:00Z", old)
    for i in range(1, 11):
        fresh = (
            f"민지와 걷는 토요일 숲길 산책의 출발 시각을 오전 {i + 6}시로 변경했다."
            if i < 6
            else f"민지와 걷는 토요일 숲길 산책의 출발 시각을 오후 {i - 5}시로 변경했다."
        )
        start = time.monotonic()
        history: list[Message] = []
        answer = respond_with_retrieval(
            o, store, history, fresh, min_score=config.MIN_SCORE, system_prompt=DEFAULT_SYSTEM_PROMPT
        )
        store.save_turn(
            fresh,
            answer.text,
            assistant_used_memory=answer.used_memory,
            recalled_context=history,
            recalled_ids=answer.recalled_ids,
        )
        store.start_conversation()
        turns, _ = store.pending_conversation()
        turn = turns[0][0]
        version = store.memory_version()
        edits = consolidate_conversation(o, turns, store)
        if not store.finish_passages([turn], version, edits):
            raise RuntimeError("Snapshot changed")
        output = [note.text for note in store.notes()]
        yield {
            "step": i,
            "selected": bool(turn.recalled_context),
            "fresh": fresh,
            "result": output,
            "seconds": time.monotonic() - start,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase", choices=["baseline", "candidate", "repeat"], required=True
    )
    phase = parser.parse_args().phase
    if phase == "repeat":
        for row in repeat_merge():
            print(json.dumps(row, ensure_ascii=False), flush=True)
    else:
        for case in CASES:
            print(
                json.dumps(
                    dict(phase=phase, **run_case(case, config.CHAT_MODEL)),
                    ensure_ascii=False,
                    default=str,
                ),
                flush=True,
            )

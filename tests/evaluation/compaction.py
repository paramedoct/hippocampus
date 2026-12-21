"""Local replay with synthetic conversations only."""
import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import config
from conversation.context import DEFAULT_SYSTEM_PROMPT
from memory.extraction import consolidate_conversation
from memory.recall.retrieval import respond_with_retrieval
from memory.store import MemoryStore
from ollama_client import Ollama

CASES = [
    dict(dialogue=["나는 도예를 배워. 저녁 수업이 좋아.", "친구 지현은 부산으로 이사할 예정이고 나는 수원에 계속 살아."],
         questions=["내가 선호하는 수업 시간은 언제야?", "지현은 어디로 이사해?", "난 어디 살아?", "안녕!"]),
    dict(dialogue=["오늘 무릎이 아파서 병원에 갔어. 과사용일 수도 있대.", "물리치료만 받았어. 약이나 주사는 안 받았어."],
         questions=["나 병원에서 어떤 치료를 받았지?", "원인이 확정됐다고 했나?", "구름은 왜 하얘?"]),
    dict(dialogue=["독서 모임은 은하서점에서 내일 오후 세 시야.", "아, 오후 다섯 시로 바뀌었어. 장소는 그대로야."],
         questions=["우리 독서 모임 언제 어디서 하기로 했지?"]),
    dict(dialogue=["첫 전시를 열면 너한테 먼저 알려주기로 하자. 기획은 동생이 맡았어."],
         questions=["드디어 전시 날짜 잡혔어!", "전시 기획은 누가 맡았지?"]),
]


class Log:
    context = True
    def __init__(self):
        self.events = []

    def emit(self, event, **fields):
        self.events.append(dict(event=event, **fields))


def run_case(case: dict, model: str) -> dict:
    trace = Log()
    o = Ollama(config.OLLAMA_URL, model, config.EMBEDDING_MODEL, timeout=180, trace=trace)
    report = dict(model=model, embedding=o.embedding_model, prompt=DEFAULT_SYSTEM_PROMPT,
                  turns=len(case["dialogue"]), events=trace.events, answers=[])
    with TemporaryDirectory() as d:
        db = MemoryStore(Path(d) / "case.db")
        history = []
        def ask(q, h):
            start = time.monotonic()
            answer = respond_with_retrieval(o, db, h, q, min_score=0.20, system_prompt=DEFAULT_SYSTEM_PROMPT)
            report["answers"].append((q, answer.text, time.monotonic()-start))
            return answer.text

        for q in case["dialogue"]:
            a = ask(q, history)
            db.save_turn(q,a)
            history.extend([dict(role="user",content=q),dict(role="assistant",content=a)])
        if history:
            db.start_conversation()
            turns,_ = db.pending_conversation()
            start = time.monotonic()
            edits = consolidate_conversation(o,turns,[],db.zone)
            assert db.finish_turns([t for t,_ in turns],[],edits)
            report["seconds"] = time.monotonic()-start
            report["notes"] = db.memory_records()
        for q in case["questions"]:
            ask(q,[])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["baseline","candidate"], required=True)
    phase = parser.parse_args().phase
    for case in CASES:
        print(json.dumps(dict(phase=phase, **run_case(case,config.CHAT_MODEL)), ensure_ascii=False, default=str), flush=True)

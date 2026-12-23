"""Plan memory additions and candidate-based consolidation."""

import json
import os
from dataclasses import dataclass
from collections.abc import Sequence

from memory.store import MemoryStore
from memory.types import Memory, MemoryEdit
from ollama_client import Ollama, OllamaError


@dataclass(frozen=True)
class MemoryGroup:
    source_ids: tuple[int, ...]
    text: str


_FORMAT = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source_ids": {"type": "array", "items": {"type": "integer"}},
                    "text": {"type": "string"},
                },
                "required": ["source_ids", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["groups"],
    "additionalProperties": False,
}
_PROMPT = """한국어 기억을 통합한다. 기존 기억과 새 요약을 비교해 현재 상태를 작성한다.
같은 경험, 상태, 계획에 속한 내용은 하나의 기억으로 합친다. 서로 독립된 내용은 여러 기억으로 분리한다.
기존 기억의 사실은 새 요약에서 명시적으로 바뀌지 않는 한 보존한다. 각 결과에는 사용한 기존 기억 ID를 source_ids로 적는다.
무관한 기억은 결과에서 생략한다. 하나의 기억을 분리하면 각 결과에 같은 번호를 반복한다. 실제 인물과 주어를 명시한다. 새 내용만 남으면 source_ids는 빈 배열이다. 기억에 없는 설명이나 추측은 추가하지 않는다."""


def _consolidate(
    ollama: Ollama, fresh: Sequence[str], candidates: Sequence[Memory]
) -> list[MemoryGroup]:
    payload = json.dumps(
        {
            "new_summary": fresh,
            "existing_memories": [{"id": n.id, "text": n.text} for n in candidates],
        },
        ensure_ascii=False,
    )
    reply = ollama.chat(
        [{"role": "system", "content": _PROMPT}, {"role": "user", "content": payload}],
        temperature=0,
        response_format=_FORMAT,
        max_tokens=2048,
        context_tokens=max(4096, len((_PROMPT + payload).encode()) + 2048),
    )
    if reply.done_reason == "length":
        raise OllamaError("Incomplete memory consolidation")
    try:
        result = json.loads(reply.text)
    except ValueError as error:
        raise OllamaError("Invalid memory consolidation") from error
    groups = result.get("groups") if isinstance(result, dict) else None
    if not isinstance(groups, list) or not groups or set(result) != {"groups"}:
        raise OllamaError("Invalid memory groups")
    known = {n.id for n in candidates}
    output = []
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"source_ids", "text"}:
            raise OllamaError("Invalid memory group")
        ids, text = group["source_ids"], group["text"]
        if (
            not isinstance(ids, list)
            or not all(type(i) is int and i in known for i in ids)
            or len(set(ids)) != len(ids)
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise OllamaError("Invalid memory group")
        output.append(MemoryGroup(tuple(ids), text.strip()))
    return output


def plan_passages(
    ollama: Ollama, store: MemoryStore, passages: Sequence[str], turn_id: int
) -> list[MemoryEdit]:
    notes = store.notes()
    original = {n.id: n for n in notes}
    existing = {n.text for n in notes}
    fresh = [p for p in dict.fromkeys(passages) if p not in existing]
    if not fresh:
        return []
    threshold = float(os.getenv("HIPPOCAMPUS_CONSOLIDATION_MIN_SCORE", "0.2"))
    ranked = {}
    pending = []
    additions = []
    for text in fresh:
        scores = (
            store.score_passages(ollama, text, [(n, n.text) for n in notes])
            if notes
            else []
        )
        hits = sorted(
            [
                (score, n.id)
                for n, score in zip(notes, scores, strict=True)
                if score >= threshold
            ],
            reverse=True,
        )[:4]
        if hits:
            pending.append(text)
            for score, key in hits:
                ranked[key] = max(score, ranked.get(key, score))
        else:
            additions.append(text)
        ollama.debug(
            "memory.consolidation_candidates",
            detail={
                "query": text,
                "candidates": [{"id": key, "score": score} for score, key in hits],
            },
        )
    edits = [MemoryEdit("add", turn_id, text=t) for t in additions]
    if not pending:
        return edits
    candidates = [
        original[k] for k in sorted(ranked, key=ranked.__getitem__, reverse=True)
    ]
    groups = _consolidate(ollama, pending, candidates)
    # Assign each old row at most once. Further outputs of a split get new rows.
    consumed = set()
    for group in groups:
        ids = tuple(i for i in group.source_ids if i not in consumed)
        consumed.update(ids)
        if not ids:
            if group.text not in additions:
                edits.append(MemoryEdit("add", turn_id, text=group.text))
                additions.append(group.text)
        elif len(ids) > 1 or original[ids[0]].text != group.text:
            edits.append(
                MemoryEdit("replace", turn_id, ids[0], group.text, replaced_ids=ids)
            )
    return edits

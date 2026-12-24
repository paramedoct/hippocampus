"""Plan memory additions and candidate-based consolidation."""

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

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
무관한 기억은 결과에서 생략한다. 하나의 기억을 분리하면 각 결과에 같은 번호를 반복한다. 실제 인물과 주어를 명시한다. 새 내용만 남으면 source_ids는 빈 배열이다. 기억에 없는 설명이나 추측은 추가하지 않는다.
text는 Markdown 없는 자연스러운 한국어 한 문단으로만 작성한다. 제목, 목록, 번호, 표, 화살표, 강조 표시, 메타 설명을 사용하지 않는다."""


def _is_plain_memory(text: str) -> bool:
    stripped = text.strip()
    if not stripped or "\n" in stripped or "\r" in stripped:
        return False
    if stripped.startswith(("#", "- ", "* ", "+ ", "> ")):
        return False
    if "**" in stripped or "__" in stripped or "`" in stripped:
        return False
    if "|" in stripped or "→" in stripped or "->" in stripped:
        return False
    first = stripped.split(".", 1)[0]
    return not (first.isdigit() and "." in stripped)


def _consolidate(
    ollama: Ollama,
    fresh: Sequence[str],
    candidates: Sequence[Memory],
    forget: Sequence[str],
    removable: set[int],
) -> tuple[list[MemoryGroup], list[int]]:
    schema = dict(_FORMAT)
    prompt = _PROMPT
    if removable:
        schema["properties"] = {
            **_FORMAT["properties"],
            "remove_ids": {
                "type": "array",
                "items": {"type": "integer", "enum": sorted(removable)},
            },
        }
        schema["required"] = ["groups", "remove_ids"]
        prompt += " 명시적으로 삭제 요청한 기억 전체만 remove_ids에 넣고 나머지는 보존한다. 일부만 지우면 나머지를 groups에 작성한다."
    payload = json.dumps(
        {
            "new_summary": fresh,
            "삭제요청": forget,
            "existing_memories": [{"id": n.id, "text": n.text} for n in candidates],
        },
        ensure_ascii=False,
    )
    reply = ollama.chat(
        [{"role": "system", "content": prompt}, {"role": "user", "content": payload}],
        temperature=0,
        response_format=schema,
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
    removed = result.get("remove_ids", []) if isinstance(result, dict) else []
    if isinstance(removed, list):
        # Deleting the same memory twice has the same effect as deleting it once.
        # Small local models occasionally repeat an ID in structured output.
        unique_removed = []
        for target in removed:
            if target not in unique_removed:
                unique_removed.append(target)
        removed = unique_removed
    if (
        not isinstance(removed, list)
        or not all(type(i) is int and i in removable for i in removed)
    ):
        raise OllamaError("Invalid removal targets")
    if (
        not isinstance(groups, list)
        or not (groups or removed)
        or (fresh and not groups)
        or set(result) != set(schema["required"])
    ):
        raise OllamaError("Invalid memory groups")
    known = {n.id for n in candidates} - set(removed)
    output = []
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"source_ids", "text"}:
            raise OllamaError("Invalid memory group")
        ids, text = group["source_ids"], group["text"]
        if (
            not isinstance(ids, list)
            or not all(type(i) is int for i in ids)
            or len(set(ids)) != len(ids)
            or not isinstance(text, str)
            or not text.strip()
            or not _is_plain_memory(text)
        ):
            raise OllamaError("Invalid memory group")
        for key in ids:
            if key not in known:
                raise OllamaError(f"Invalid memory group: unavailable candidate #{key}")
        output.append(MemoryGroup(tuple(ids), text.strip()))
    return output, removed


def plan_passages(
    ollama: Ollama,
    store: MemoryStore,
    passages: Sequence[str],
    turn_id: int,
    *,
    forget: Sequence[str] = (),
) -> list[MemoryEdit]:
    notes = store.notes()
    original = {n.id: n for n in notes}
    existing = {n.text for n in notes}
    fresh = [p for p in dict.fromkeys(passages) if p not in existing]
    if not fresh and not forget:
        return []
    threshold = float(os.getenv("HIPPOCAMPUS_CONSOLIDATION_MIN_SCORE", "0.2"))
    ranked = {}
    pending = []
    additions = []
    removable: set[int] = set()
    for text in [*fresh, *forget]:
        scores = (
            store.score_passages(ollama, text, [(n, n.text) for n in notes])
            if notes
            else []
        )
        scores_ranked = sorted(
            [
                (score, n.id)
                for n, score in zip(notes, scores, strict=True)
                if isfinite(score)
            ],
            reverse=True,
        )
        hits = [(score, key) for score, key in scores_ranked[:4] if score >= threshold]
        if hits:
            if text in forget:
                removable.update(key for _, key in hits)
            else:
                pending.append(text)
            for score, key in hits:
                ranked[key] = max(score, ranked.get(key, score))
        elif text not in forget:
            additions.append(text)
        ollama.debug(
            "memory.consolidation_candidates",
            detail={
                "query": text,
                "removal": text in forget,
                "threshold": threshold,
                "candidates": [
                    {
                        "id": key,
                        "score": score,
                        "text": original[key].text,
                        "selected": index < len(hits),
                    }
                    for index, (score, key) in enumerate(scores_ranked[:5])
                ],
            },
        )
    edits = [MemoryEdit("add", turn_id, text=t) for t in additions]
    if not pending and not removable:
        return edits
    candidates = [
        original[k] for k in sorted(ranked, key=ranked.__getitem__, reverse=True)
    ]
    groups, removed = _consolidate(ollama, pending, candidates, forget, removable)
    edits.extend(MemoryEdit("remove", turn_id, key) for key in removed)
    # Assign each old row at most once. Further outputs of a split get new rows.
    preserved = {
        g.source_ids[0]
        for g in groups
        if len(g.source_ids) == 1 and original[g.source_ids[0]].text == g.text
    }
    consumed = preserved.copy()
    targeted = {i for group in groups for i in group.source_ids}
    retained = {n.text for n in notes if n.id in preserved or n.id not in targeted}
    for group in groups:
        ids = tuple(i for i in group.source_ids if i not in consumed)
        consumed.update(ids)
        if not ids:
            if group.text not in additions and group.text not in retained:
                edits.append(
                    MemoryEdit(
                        "add", turn_id, text=group.text, source_ids=group.source_ids
                    )
                )
                additions.append(group.text)
        elif len(ids) > 1 or original[ids[0]].text != group.text:
            edits.append(
                MemoryEdit(
                    "replace",
                    turn_id,
                    ids[0],
                    group.text,
                    replaced_ids=ids,
                    source_ids=group.source_ids,
                )
            )
    return edits

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from memory.types import SourceTurn
from ollama_client import Ollama

PROFILE_KIND = "profile"
PROFILE_BATCH_SIZE = 4
SUBJECT_KINDS = ("person", "device", "place", "topic", "other")

_INSTRUCTIONS = """Save new facts and corrections stated in new_turns.
A message can state a fact or correction and then ask a question. Save the
statement and ignore the question itself. Include what a tool is used for.
Use previous notes to resolve context and avoid repeating saved information.
Save the speaker's work, projects, preferences, and other lasting details in
one profile per subject, including when no previous summary exists.

Set subject_name on every change. Use "user" for facts about the speaker.
Use the actual name for facts about another person or a named device, even
when that name has no saved profile yet. One change describes one subject.
For example, "I use Python. John is an officer. My friend CKC is a mechanical
engineer." gives three changes: user uses Python, John is an officer, and
CKC is a mechanical engineer. Keep each person's occupation in their own card.
Write each new detail as standalone prose in the user's language, without
turn numbers.
Add new information. For an explicit correction use replace. For a request to
forget a topic, use remove for each relevant saved phrase or sentence.
Only for a specific occurrence or plan, use episode and include its position
in new_turns as turn_index, starting at 1.
Skip greetings and messages that only ask a question."""

_FORMAT: dict[str, object] = {
    "type": "object",
    "properties": {
        "changes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "subject_name": {"type": "string"},
                    "subject_kind": {"type": "string", "enum": list(SUBJECT_KINDS)},
                    "action": {
                        "type": "string",
                        "enum": ["add", "replace", "remove", "episode"],
                    },
                    "target": {"type": "string"},
                    "turn_index": {"type": "integer"},
                },
                "required": ["text", "subject_name"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["changes"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class MemorySubject:
    id: int
    name: str
    kind: str


USER_SUBJECT = MemorySubject(1, "user", "person")


def mentions_subject(text: str, name: str) -> bool:
    suffix = r"(?:에게서|으로|에서|에게|와|과|은|는|이|가|을|를|의|에|도|만|랑|로)?"
    return bool(
        re.search(
            r"(?<!\w)" + re.escape(name.casefold()) + suffix + r"(?!\w)",
            text.casefold(),
        )
    )


@dataclass(frozen=True)
class ProfileMemory:
    kind: str
    text: str
    subject_id: int = USER_SUBJECT.id


@dataclass(frozen=True)
class ProfileChange:
    action: Literal["set", "remove"]
    memory: ProfileMemory
    new_subject: MemorySubject | None = None


@dataclass(frozen=True)
class SourceReview:
    changes: list[ProfileChange]
    events: list[SourceTurn]
    consumed_turn_ids: frozenset[int] = frozenset()


_NOTE_BREAK = re.compile(r"(?<=[.!?。！？])\s+|\n+")
_TURN_LABEL = re.compile(
    r"\bturn[\s_-]*id\b|\bturn\s+#\d+|^id\s*[:#=]\s*\d+", re.IGNORECASE
)


def note_parts(text: str) -> list[str]:
    return [part.strip() for part in _NOTE_BREAK.split(text.strip()) if part.strip()]


def note_key(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


def apply_profile_edit(
    current: str, action: str, text: str, target: object
) -> str | None:
    parts = note_parts(text)
    if action in ("add", "set"):
        existing_keys = {note_key(part) for part in note_parts(current)}
        additions = []
        for part in parts:
            key = note_key(part)
            if key not in existing_keys:
                existing_keys.add(key)
                additions.append(part)
        return "\n".join(filter(None, (current, *additions)))
    if not isinstance(target, str):
        return None
    target = target.strip()
    if not target:
        return None
    old_parts = note_parts(current)
    matches = [index for index, part in enumerate(old_parts) if target in part]
    if len(matches) != 1:
        return None
    index = matches[0]
    if old_parts[index].count(target) != 1:
        return None
    replacement = " ".join(parts) if action == "replace" else ""
    old_parts[index] = old_parts[index].replace(target, replacement, 1).strip()
    return "\n".join(filter(None, old_parts))


_FIRST_PERSON = re.compile(
    r"^(?:I(?:\b|['’])|my\b|나는\s|내가\s|저는\s|제가\s)", re.IGNORECASE
)
_SINGLE_PROFILE_FORMAT: dict[str, object] = {
    "type": "object",
    "properties": {"profile": {"type": "string"}},
    "required": ["profile"],
    "additionalProperties": False,
}

_POLISH_FORMAT: dict[str, object] = {
    "type": "object",
    "properties": {"profiles": {"type": "array", "items": {"type": "string"}}},
    "required": ["profiles"],
    "additionalProperties": False,
}


def is_raw_profile(text: str, excerpts: set[tuple[str, ...]]) -> bool:
    return any(
        _FIRST_PERSON.match(part) or note_key(part) in excerpts
        for part in note_parts(text)
    )


def polish_profiles(
    ollama: Ollama,
    drafts: Sequence[str],
    subjects: Sequence[str],
    *,
    korean: bool = False,
) -> list[str | None]:
    if not drafts:
        return []
    single = len(drafts) == 1
    instructions = (
        "Rewrite the profile in the same language, in your own words. Keep every "
        "distinct detail, use third person, and merge repetitions. Do not change "
        "who a detail describes, add facts, or reintroduce removed information. "
        "Each draft belongs to its named subject. Keep drafts separate."
    )
    if korean:
        instructions += " Write the entire profile in Korean and keep the spelling of product names."
    if single:
        instructions += " Return the complete profile as one string."
    else:
        instructions += " Return one complete profile per draft, in the same order."
    reply = ollama.chat(
        [
            {"role": "system", "content": instructions},
            {
                "role": "user",
                "content": json.dumps(
                    {"subject": subjects[0], "draft": drafts[0]}
                    if single
                    else {"subjects": subjects, "drafts": drafts},
                    ensure_ascii=False,
                ),
            },
        ],
        temperature=0,
        max_tokens=1536,
        response_format=_SINGLE_PROFILE_FORMAT if single else _POLISH_FORMAT,
    )
    try:
        data = json.loads(reply.text)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return [None] * len(drafts)
    profiles = data.get("profiles")
    if single and isinstance(data.get("profile"), str):
        profiles = [data["profile"]]
    elif (
        single
        and isinstance(profiles, list)
        and all(
            isinstance(part, str) and not _TURN_LABEL.search(part) for part in profiles
        )
    ):
        # Some models split one profile into fragments despite the response schema.
        sentences: dict[tuple[str, ...], str] = {}
        for fragment in profiles:
            for sentence in note_parts(fragment):
                sentences.setdefault(note_key(sentence), sentence)
        profiles = [" ".join(sentences.values())]
    if not isinstance(profiles, list) or len(profiles) != len(drafts):
        return [None] * len(drafts)
    return [
        profile.strip()
        if isinstance(profile, str)
        and profile.strip()
        and not _TURN_LABEL.search(profile)
        and (not korean or re.search(r"[가-힣]", profile))
        else None
        for profile in profiles
    ]


def consolidate_profile(
    ollama: Ollama,
    existing: Sequence[ProfileMemory],
    recent: Sequence[SourceTurn],
    batch: Sequence[SourceTurn],
    subjects: Sequence[MemorySubject] = (USER_SUBJECT,),
) -> SourceReview:
    subjects_by_id = {subject.id: subject for subject in subjects}
    summaries = "\n\n".join(
        f"{subjects_by_id[memory.subject_id].name} ({subjects_by_id[memory.subject_id].kind})"
        f"\n{memory.text}"
        for memory in existing
        if memory.subject_id in subjects_by_id
    )
    payload: dict[str, object] = {}
    if summaries:
        payload["existing_summaries"] = summaries
    if recent:
        payload["earlier_turns"] = [turn.text for turn in recent]
    payload["new_turns"] = [turn.text for turn in batch]
    reply = ollama.chat(
        [
            {"role": "system", "content": _INSTRUCTIONS},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0,
        max_tokens=1536,
        response_format=_FORMAT,
    )
    try:
        data = json.loads(reply.text)
    except ValueError:
        return SourceReview([], [])
    if not isinstance(data, dict):
        return SourceReview([], [])

    by_id = {turn.id: turn for turn in batch}
    events: dict[int, SourceTurn] = {}
    if isinstance(data.get("events"), list):
        for item in data["events"]:
            turn_id = item.get("turn_id") if isinstance(item, dict) else None
            if type(turn_id) is int and turn_id in by_id:
                events[turn_id] = by_id[turn_id]

    known = {(subject.name.casefold(), subject.kind): subject for subject in subjects}
    saved = {memory.subject_id: memory.text for memory in existing}
    edits: dict[tuple[str, str], ProfileChange] = {}
    rewrites: set[tuple[str, str]] = set()
    incomplete = False
    applied = False
    items = data.get("changes")
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                incomplete = True
                continue
            action = item.get("action", "add")
            subject_kind = item.get("subject_kind")
            if action == "episode" or item.get("kind") == "episode":
                index = item.get("turn_index")
                if type(index) is int and 1 <= index <= len(batch):
                    turn = batch[index - 1]
                    events[turn.id] = turn
                else:
                    turn_id = item.get(
                        "turn_id", batch[0].id if len(batch) == 1 else None
                    )
                    if type(turn_id) is int and turn_id in by_id:
                        events[turn_id] = by_id[turn_id]
                continue
            name, text = item.get("subject_name"), item.get("text")
            if (
                action not in ("add", "set", "replace", "remove")
                or not isinstance(name, str)
                or not name.strip()
                or len(name.strip().encode()) > 120
                or not isinstance(text, str)
            ):
                incomplete = True
                continue
            name = name.strip()
            if name.casefold() == "user" or name == "사용자":
                name, subject_kind = USER_SUBJECT.name, USER_SUBJECT.kind
            if subject_kind is None:
                kinds = [key[1] for key in known if key[0] == name.casefold()]
                subject_kind = kinds[0] if len(kinds) == 1 else "person"
            if subject_kind not in SUBJECT_KINDS:
                incomplete = True
                continue
            # A model can echo the question that followed a saved statement.
            parts = note_parts(text)
            prose = [
                part
                for part in parts
                if not _TURN_LABEL.search(part) and not part.endswith(("?", "？"))
            ]
            if len(prose) != len(parts):
                incomplete = True
            if action != "remove" and not prose:
                incomplete = True
                continue
            clean_text = " ".join(prose)
            subject = known.get((name.casefold(), subject_kind))
            subject_id = subject.id if subject else 0
            key = (name.casefold(), subject_kind)
            original = saved.get(subject_id, "")
            current = edits[key].memory.text if key in edits else original
            updated = apply_profile_edit(
                current, action, clean_text, item.get("target")
            )
            if updated is None:
                incomplete = True
                continue
            applied = True
            if action != "remove" and updated != current:
                rewrites.add(key)
            if updated == original:
                edits.pop(key, None)
                continue
            edits[key] = ProfileChange(
                "set" if updated else "remove",
                ProfileMemory(PROFILE_KIND, updated, subject_id),
                None if subject else MemorySubject(0, name, subject_kind),
            )

    excerpts = {
        note_key(part) for turn in (*recent, *batch) for part in note_parts(turn.text)
    }
    to_polish = [
        key
        for key, change in edits.items()
        if change.action == "set"
        and key in rewrites
        and (
            change.memory.subject_id in saved
            or is_raw_profile(change.memory.text, excerpts)
        )
    ]
    if to_polish:
        polished = polish_profiles(
            ollama,
            [edits[key].memory.text for key in to_polish],
            [
                (
                    edits[key].new_subject
                    or subjects_by_id[edits[key].memory.subject_id]
                ).name
                for key in to_polish
            ],
            korean=bool(batch)
            and all(re.search(r"[가-힣]", turn.text) for turn in batch),
        )
        for key, text in zip(to_polish, polished, strict=True):
            if text is None or is_raw_profile(text, excerpts):
                incomplete = True
                edits.pop(key)
                continue
            change = edits[key]
            edits[key] = replace(change, memory=replace(change.memory, text=text))

    consumed = data.get("consumed_turn_ids")
    consumed_ids = (
        frozenset(
            turn_id
            for turn_id in consumed
            if type(turn_id) is int and turn_id in by_id and turn_id not in events
        )
        if applied and not incomplete and isinstance(consumed, list)
        else frozenset()
    )
    return SourceReview(list(edits.values()), list(events.values()), consumed_ids)

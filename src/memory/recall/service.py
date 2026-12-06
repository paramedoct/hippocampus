from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime
from time import perf_counter

from conversation.context import MAX_MESSAGE_BYTES, build_messages
from memory import Memory, MemoryStore
from memory.profile import (
    USER_SUBJECT,
    MemorySubject,
    ProfileMemory,
    clause_owner,
    mentions_subject,
    source_clauses,
)
from memory.recall.routing import (
    RecallRouter,
    allows_recall,
    recall_messages,
    route_with_tools,
)
from memory.recall.selection import RecallSelector, ScoreSelector, choose_memory
from memory.temporal import (
    DATE_PATTERN,
    PREVIOUS_VALUE,
    SPOKEN_DATE,
    DateFilter,
    date_from_match,
    event_time_from_excerpt,
    explicit_date,
    mentioned_weekdays,
)
from ollama_client import Message, Ollama, OllamaError, Reply, ToolCall

_EXPLICIT_SUBJECT = re.compile(
    r"(?i:^(?:what (?:do you remember|do you recall|did i (?:tell you|say)|have i told you) about)\s+)"
    r"(?P<name>[A-Z][\w-]*(?: [A-Z][\w-]*)*)[?!.]?\s*$"
)


def matches_recall_date(memory: Memory, date_filter: DateFilter | None) -> bool:
    if date_filter is None:
        return True
    if date_filter.basis == "spoken":
        return (
            datetime.fromisoformat(memory.spoken_at).astimezone(date_filter.zone).date()
            == date_filter.day
        )
    event_date = (
        memory.event_date
        or event_time_from_excerpt(
            memory.text, memory.spoken_at, date_filter.zone
        ).event_date
    )
    return event_date == date_filter.day.isoformat()


def respond_with_memory(
    ollama: Ollama,
    store: MemoryStore,
    history: list[Message],
    current: str,
    min_score: float,
    min_gap: float,
    *,
    router: RecallRouter | None = None,
    selector: RecallSelector | None = None,
) -> tuple[Reply, bool]:
    today = datetime.now(store.zone).date()
    messages = build_messages(history, current)
    explicit_subject = _EXPLICIT_SUBJECT.fullmatch(current.strip())
    if router is None and explicit_subject:
        name = explicit_subject["name"]
        call: ToolCall | None = ToolCall(
            "search_memories", {"query": name, "subject": name, "evidence": current}
        )
        reply = None
    elif router is None and allows_recall(current):
        reply = route_with_tools(ollama, recall_messages(messages, today, store.zone))
        call = reply.tool_call
    elif router is not None:
        lookup = router(history, current)
        reply = None
        call = lookup.tool_call() if lookup is not None else None
    else:
        reply = None
        call = None
    if call is None:
        ollama.debug("tool.none")
        ollama.debug("memory.skipped", reason="no_lookup_requested")
        if reply is None:
            reply = ollama.chat(messages, temperature=0)
        return reply, False
    ollama.debug(
        "tool.requested",
        tool=call.name if call.name == "search_memories" else "unknown",
        source="explicit_subject" if router is None and explicit_subject else "model",
        detail={"name": call.name, "arguments": call.arguments},
    )

    query = call.arguments.get("query")
    evidence = call.arguments.get("evidence")
    if (
        call.name != "search_memories"
        or not isinstance(evidence, str)
        or not evidence.strip()
        or evidence.casefold() not in current.casefold()
    ):
        ollama.debug(
            "tool.rejected",
            reason="unknown_tool_or_missing_current_evidence",
            followup=reply is None or not bool(reply.text),
        )
        if reply is not None and reply.text:
            return reply, False
        return ollama.chat(messages, temperature=0), False

    when = call.arguments.get("when")
    basis = call.arguments.get("date_basis")
    version = call.arguments.get("version")
    if version == "previous" or PREVIOUS_VALUE.search(current):
        ollama.debug("memory.skipped", reason="superseded_value_unavailable")
        unavailable = json.dumps(
            {
                "past_excerpt": None,
                "status": "only_current_value_available",
            }
        )
        return continue_with_memory(
            ollama, messages, call, unavailable, found=False
        ), True
    profile = store.profile_memories()
    subjects = store.memory_subjects()
    named = [
        subject.name
        for subject in subjects
        if subject.id != USER_SUBJECT.id and mentions_subject(current, subject.name)
    ]
    if explicit_subject:
        named = [explicit_subject["name"]]
    requested_subject = call.arguments.get("subject")
    if not named and isinstance(requested_subject, str):
        candidate = requested_subject.strip()
        if candidate and (
            candidate.casefold() == USER_SUBJECT.name
            or mentions_subject(current, candidate)
        ):
            named = [candidate]
    if (
        not named
        and isinstance(query, str)
        and re.fullmatch(r"[A-Z][\w-]*(?: [A-Z][\w-]*)*", query.strip())
    ):
        candidate = query.strip()
        if mentions_subject(current, candidate):
            named = [candidate]
    requested_day = explicit_date(current, today)
    date_filter = None
    valid_temporal = version is None
    spoken_date = SPOKEN_DATE.search(current) is not None
    if requested_day is None and not DATE_PATTERN.search(current):
        when = basis = None
    elif (
        when is None
        and requested_day is not None
        and (basis is not None or spoken_date)
    ):
        when = requested_day.isoformat()
    if basis is None and when is not None and spoken_date:
        basis = "spoken"
    if when is not None or basis is not None:
        matched_date = (
            DATE_PATTERN.fullmatch(when.strip()) if isinstance(when, str) else None
        )
        day = date_from_match(matched_date, today) if matched_date else None
        if (
            day is not None
            and day == requested_day
            and basis in (None, "event", "spoken")
        ):
            date_filter = DateFilter(
                "spoken" if basis == "spoken" else "event", day, store.zone
            )
        else:
            valid_temporal = False
    weekdays = mentioned_weekdays(current) if date_filter is None else set()
    if named:
        if requested_day is not None and date_filter is None and valid_temporal:
            date_filter = DateFilter(
                "spoken" if spoken_date else "event", requested_day, store.zone
            )
        scoped = []
        known_names = [
            subject.name for subject in subjects if subject.id != USER_SUBJECT.id
        ]
        raw_sources = None
        for name in dict.fromkeys(named):
            matching = [
                subject
                for subject in subjects
                if subject.name.casefold() == name.casefold()
            ]
            if (
                valid_temporal
                and requested_day is None
                and not weekdays
                and date_filter is None
                and len(matching) == 1
            ):
                summary = subject_summary(matching[0], profile)
                if summary:
                    scoped.append(summary)
                    continue
            if not valid_temporal:
                continue
            if len(matching) == 1 and (date_filter is not None or weekdays):
                episodes = [
                    episode.text
                    for episode in store.subject_episodes(matching[0].id)
                    if matches_recall_date(episode, date_filter)
                    and (not weekdays or weekdays & mentioned_weekdays(episode.text))
                ]
                if episodes:
                    scoped.append(
                        f"{name}\nSaved episodes:\n" + "\n".join(episodes[:6])
                    )
                    continue
            if raw_sources is None:
                raw_sources = store.recent_sources()
            clauses = []
            for raw in raw_sources:
                if allows_recall(raw.text):
                    continue
                if not matches_recall_date(raw, date_filter):
                    continue
                for clause in source_clauses(raw.text):
                    owner = clause_owner(clause, [name, *known_names])
                    if owner is None or owner.casefold() != name.casefold():
                        continue
                    if weekdays and not weekdays & mentioned_weekdays(clause):
                        continue
                    if clause not in clauses:
                        clauses.append(clause)
                if len(clauses) >= 6:
                    break
            if clauses:
                quoted = "\n".join(clauses[:6])
                scoped.append(f"{name}\nVerbatim user statements:\n{quoted}")
        if not scoped:
            ollama.debug("memory.skipped", reason="no_matching_subject_evidence")
            return Reply(
                f"I do not have matching saved information about {', '.join(named)}.",
                None,
            ), True
        return continue_with_memory(
            ollama, messages, call, "\n\n".join(scoped), found=True
        ), True
    if weekdays:
        query = current
    matches = []
    excluded_ids: list[int] = []
    started = perf_counter()
    search_status = "invalid_query" if valid_temporal else "invalid_temporal_filter"
    if (
        valid_temporal
        and isinstance(query, str)
        and query.strip()
        and len(query.encode()) <= MAX_MESSAGE_BYTES
    ):
        try:
            matches = (
                store.search(ollama, query.strip(), date_filter=date_filter)
                if date_filter is not None
                else store.search(ollama, query.strip(), include_profile=not weekdays)
            )
            if weekdays:
                eligible = []
                for match in matches:
                    if weekdays & mentioned_weekdays(match.memory.text):
                        eligible.append(match)
                    else:
                        excluded_ids.append(match.memory.id)
                matches = eligible
            search_status = "completed"
        except OllamaError:
            search_status = "error"
    search_query = query.strip() if isinstance(query, str) else ""
    select = selector if selector is not None else ScoreSelector(min_score, min_gap)
    # Categories from one subject contribute to one recall result.
    subject_ids: set[int] = set()
    candidates = []
    for match in matches:
        if match.subject_id is not None:
            if match.subject_id in subject_ids:
                continue
            subject_ids.add(match.subject_id)
        candidates.append(match)
    memory, decision = choose_memory(current, search_query, candidates, select)
    source_result = False
    if search_status == "completed" and decision in (
        "no_candidates",
        "below_min_score",
    ):
        try:
            sources_by_text = {
                match.memory.text.strip().casefold(): match
                for match in store.search(
                    ollama, search_query, date_filter=date_filter, sources_only=True
                )
                if not allows_recall(match.memory.text)
                and (not weekdays or weekdays & mentioned_weekdays(match.memory.text))
            }
            source_matches = list(sources_by_text.values())
            source_memory, source_decision = choose_memory(
                current, search_query, source_matches, select
            )
            if source_memory is not None:
                memory, decision, matches = (
                    source_memory,
                    source_decision,
                    source_matches,
                )
                source_result = True
        except OllamaError:
            ollama.debug("memory.source_search_failed")
    excerpt: dict[str, object] | None = asdict(memory) if memory else None
    selected_id = memory.id if memory is not None and excerpt is not None else None
    selected_match = next(
        (match for match in matches if match.memory.id == selected_id), None
    )
    selected_reference = selected_match.reference if selected_match else None
    if excerpt is not None and selected_reference is not None:
        excerpt["reference"] = selected_reference
    if excerpt is not None and source_result:
        excerpt["source"] = "user_message"
    ollama.debug(
        "memory.search",
        min_score=min_score,
        min_gap=min_gap,
        status=search_status,
        decision=decision,
        selected=selected_id,
        candidates=[
            {
                "id": match.memory.id,
                "score": round(match.score, 4),
                **(
                    {"reference": match.reference}
                    if match.reference is not None
                    else {}
                ),
            }
            for match in matches[:3]
        ],
        candidate_count=len(matches),
        excluded_weekday_ids=excluded_ids,
        elapsed_ms=round((perf_counter() - started) * 1000, 1),
        date_basis=date_filter.basis if date_filter else None,
        date=date_filter.day.isoformat() if date_filter else None,
        detail={"query": query, "selected_excerpt": excerpt},
    )
    if selected_match is not None and selected_match.subject_id is not None:
        selected_subject = next(
            (
                subject
                for subject in subjects
                if subject.id == selected_match.subject_id
            ),
            None,
        )
        if selected_subject is not None:
            summary = subject_summary(selected_subject, profile)
            if summary:
                return continue_with_memory(
                    ollama, messages, call, summary, found=True
                ), True
    result: dict[str, object] = {"past_excerpt": excerpt}
    if date_filter is not None:
        result["date_filter"] = {
            "basis": date_filter.basis,
            "date": date_filter.day.isoformat(),
        }
    if not valid_temporal:
        result["error"] = "Invalid time filter. Ask for a supported date or date basis."
    return continue_with_memory(
        ollama,
        messages,
        call,
        json.dumps(result, ensure_ascii=False),
        found=excerpt is not None,
    ), True


def subject_summary(subject: MemorySubject, profile: list[ProfileMemory]) -> str:
    sections = [
        f"{memory.kind.capitalize()}\n{memory.text}"
        for memory in profile
        if memory.subject_id == subject.id
    ]
    if not sections:
        return ""
    return f"{subject.name} ({subject.kind})\n\n" + "\n\n".join(sections)


def continue_with_memory(
    ollama: Ollama, messages: list[Message], call: ToolCall, result: str, *, found: bool
) -> Reply:
    ollama.debug("tool.followup", tool=call.name, memory_included=found)
    guidance = (
        "Answer directly using the conversation and any relevant result. An empty "
        "result leaves ordinary conversation and general questions unchanged. "
        "If the user directly asks for a past fact and a detail is still needed, "
        "ask briefly for that detail. Treat a raw user_message as a quotation of "
        "what the user said and use only facts they explicitly stated. "
        "For named subjects, use only statements assigned to that subject. "
        "Treat impressions as tentative and respect the latest correction. "
        "Avoid any stock memory disclaimer or search status."
    )
    system = messages[0]["content"]
    return ollama.chat(
        [{"role": "system", "content": f"{system}\n\n{guidance}"}, *messages[1:]],
        temperature=0,
        tool_result=(call, result),
    )

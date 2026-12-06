from __future__ import annotations

import json
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from memory import MemoryStore
from memory.profile import consolidate_profile
from memory.recall.service import respond_with_memory
from ollama_client import Message, Ollama, Reply, ToolCall

ProfileFixture = tuple[str, str, tuple[str, ...], str]

PROFILES: tuple[ProfileFixture, ...] = (
    (
        "Mira",
        "person",
        ("Bristol", "vet", "ceramics"),
        "Mira lives in Bristol, works as a vet, and likes ceramics.",
    ),
    (
        "Felix",
        "person",
        ("York", "photographer", "hiking"),
        "Felix lives in York, works as a photographer, and likes hiking.",
    ),
    (
        "Hana",
        "person",
        ("Bath", "baker", "swimming"),
        "Hana lives in Bath, works as a baker, and likes swimming.",
    ),
    (
        "Orchid",
        "device",
        ("ThinkPad X13", "32GB", "silver"),
        "Orchid is a silver ThinkPad X13 with 32GB of memory.",
    ),
    (
        "Cedar",
        "device",
        ("Pixel 8a", "128GB", "green"),
        "Cedar is a green Pixel 8a with 128GB of storage.",
    ),
    (
        "Harbor",
        "device",
        ("Galaxy Tab S9", "256GB", "gray"),
        "Harbor is a gray Galaxy Tab S9 with 256GB of storage.",
    ),
)


def score(
    text: str, expected: tuple[str, ...], foreign: set[str]
) -> tuple[set[str], set[str]]:
    def contains(value: str) -> bool:
        pattern = re.escape(value).replace(r"\ ", r"\s+")
        pattern = re.sub(r"(?<=\d)(?=(?:GB|TB)$)", r"\\s*", pattern)
        return (
            re.search(r"(?<!\w)" + pattern + r"(?!\w)", text, re.IGNORECASE) is not None
        )

    return (
        {value for value in expected if not contains(value)},
        {value for value in foreign if contains(value)},
    )


def output(
    name: str, kind: str, text: str, turn_id: int, excerpt: str
) -> dict[str, object]:
    return {
        "action": "set",
        "kind": "fact",
        "text": text,
        "subject_name": name,
        "subject_kind": kind,
        "evidence": [{"turn_id": turn_id, "excerpt": excerpt}],
    }


class GroundedMemoryTest(unittest.TestCase):
    def test_six_subjects_score_omissions_and_foreign_details(self) -> None:
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            for group in (PROFILES[:3], PROFILES[3:]):
                store.save_turn("\n".join(item[3] for item in group), "Understood.")
                cursor, recent, batch = store.pending_profile_batch()
                turn = batch[0]

                paraphrases = {
                    "Mira": "Mira likes ceramics, lives in Bristol, and works as a vet.",
                    "Felix": "Felix likes hiking, lives in York, and works as a photographer.",
                    "Hana": "Hana likes swimming, lives in Bath, and works as a baker.",
                    "Orchid": "With 32GB of memory, Orchid is a silver ThinkPad X13.",
                    "Cedar": "With 128GB of storage, Cedar is a green Pixel 8a.",
                    "Harbor": "With 256GB of storage, Harbor is a gray Galaxy Tab S9.",
                }

                def extract(
                    messages: list[Message],
                    group: tuple[ProfileFixture, ...] = group,
                    paraphrases: dict[str, str] = paraphrases,
                    turn_id: int = turn.id,
                    **_: object,
                ) -> Reply:
                    raw = json.loads(messages[-1]["content"])["new_turns"][0]["text"]
                    first, second = group[:2]
                    if "\n" in raw:
                        # The model attaches the second subject's evidence to the first.
                        mixed = output(
                            first[0],
                            first[1],
                            second[3],
                            turn_id,
                            first[3] if first[1] == "device" else second[3],
                        )
                        return Reply(json.dumps({"changes": [mixed]}), None)
                    item = next(profile for profile in group if profile[3] == raw)
                    return Reply(
                        json.dumps(
                            {
                                "changes": [
                                    output(
                                        item[0],
                                        item[1],
                                        paraphrases[item[0]],
                                        turn_id,
                                        raw,
                                    )
                                ]
                            }
                        ),
                        None,
                    )

                existing = store.profile_memories()
                with patch.object(Ollama, "chat", side_effect=extract):
                    review = consolidate_profile(
                        ollama,
                        existing,
                        recent,
                        batch,
                        store.memory_subjects(),
                        retry_rejected=True,
                    )
                self.assertEqual(review.consumed_turn_ids, {turn.id})
                self.assertTrue(
                    store.finish_profile_batch(
                        cursor,
                        turn,
                        existing,
                        review.changes,
                        review.events,
                        consumed_turn_ids=review.consumed_turn_ids,
                    )
                )

            store = MemoryStore(database)
            self.assertEqual(store.memory_inventory(), {"fact": 6})
            with closing(sqlite3.connect(database)) as connection:
                self.assertEqual(
                    connection.execute(
                        "SELECT count(*) FROM profile_evidence"
                    ).fetchone(),
                    (6,),
                )
            rows = {row["subject"]: row for row in store.memory_records()}
            for name, kind, expected, _ in PROFILES:
                with self.subTest(subject=name):
                    foreign = {
                        value
                        for other, _, fields, _ in PROFILES
                        if other != name
                        for value in fields
                    }
                    self.assertEqual(rows[name]["subject_kind"], kind)
                    self.assertEqual(
                        score(str(rows[name]["text"]), expected, foreign),
                        (set(), set()),
                    )
                    store.start_conversation()
                    question = f"What do you remember about {name}?"
                    route = Reply(
                        "",
                        None,
                        ToolCall(
                            "search_memories",
                            {
                                "subject": name,
                                "query": name,
                                "evidence": question,
                            },
                        ),
                    )

                    def recall(
                        _: list[Message], route: Reply = route, **options: object
                    ) -> Reply:
                        result = options.get("tool_result")
                        if result is None:
                            return route
                        assert isinstance(result, tuple)
                        return Reply(str(result[1]), None)

                    with (
                        patch.object(Ollama, "chat", side_effect=recall),
                        patch.object(MemoryStore, "search") as search,
                    ):
                        answer, recalled = respond_with_memory(
                            ollama, store, [], question, 0.55, 0.04
                        )
                    search.assert_not_called()
                    self.assertTrue(recalled)
                    self.assertEqual(
                        score(answer.text, expected, foreign), (set(), set())
                    )

    def test_partial_source_stays_and_scoped_recall_never_uses_other_owner(
        self,
    ) -> None:
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            raw = "Mira lives in Bristol and works as a vet; Felix lives in York and likes hiking."
            store.save_turn(raw, "Understood.")
            cursor, recent, batch = store.pending_profile_batch()
            turn = batch[0]
            proposal = output(
                "Mira",
                "person",
                "Mira lives in Bristol.",
                turn.id,
                raw.split(";")[0],
            )
            with patch.object(
                Ollama,
                "chat",
                return_value=Reply(json.dumps({"changes": [proposal]}), None),
            ):
                review = consolidate_profile(ollama, [], recent, batch)
            self.assertFalse(review.consumed_turn_ids)
            self.assertTrue(
                store.finish_profile_batch(
                    cursor,
                    turn,
                    [],
                    review.changes,
                    review.events,
                    consumed_turn_ids=review.consumed_turn_ids,
                )
            )
            self.assertEqual(store.recent_sources()[0].text, raw)

            for subject, expected in (("Felix", ("York", "hiking")), ("Nora", ())):
                question = f"What do you remember about {subject}?"
                tool = ToolCall(
                    "search_memories",
                    {"query": subject, "subject": subject, "evidence": question},
                )

                def retrieve(
                    _: list[Message], tool: ToolCall = tool, **options: object
                ) -> Reply:
                    result = options.get("tool_result")
                    if result is None:
                        return Reply("", None, tool)
                    assert isinstance(result, tuple)
                    return Reply(str(result[1]), None)

                with (
                    patch.object(Ollama, "chat", side_effect=retrieve),
                    patch.object(MemoryStore, "search") as search,
                ):
                    answer, _ = respond_with_memory(
                        ollama, store, [], question, 0.55, 0.04
                    )
                search.assert_not_called()
                self.assertEqual(
                    score(answer.text, expected, {"Bristol", "vet"}), (set(), set())
                )
                if not expected:
                    self.assertEqual(
                        answer.text,
                        "I do not have matching saved information about Nora.",
                    )

    def test_rephrases_reinforces_and_extends_one_summary(self) -> None:
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)

            def learn(raw: str, prose: str, supersedes: tuple[str, ...] = ()) -> None:
                store.save_turn(raw, "Understood.")
                cursor, recent, batch = store.pending_profile_batch()
                proposal = output("Mira", "person", prose, batch[-1].id, raw)
                proposal["supersedes"] = list(supersedes)
                existing = store.profile_memories()
                with patch.object(
                    Ollama,
                    "chat",
                    return_value=Reply(json.dumps({"changes": [proposal]}), None),
                ):
                    review = consolidate_profile(
                        ollama, existing, recent, batch, store.memory_subjects()
                    )
                self.assertTrue(
                    store.finish_profile_batch(
                        cursor,
                        batch[-1],
                        existing,
                        review.changes,
                        review.events,
                        consumed_turn_ids=review.consumed_turn_ids,
                    )
                )

            first = "Bath is where Mira lives."
            learn("Mira lives in Bath.", first)
            (record,) = store.memory_records()
            learn("Mira lives in Bath.", first)
            self.assertEqual(store.memory_records(), [record])
            with closing(sqlite3.connect(database)) as connection:
                self.assertEqual(
                    connection.execute(
                        "SELECT count(*) FROM profile_evidence"
                    ).fetchone(),
                    (2,),
                )

            learn("Mira works as a baker.", "Mira is a baker.")
            (extended,) = store.memory_records()
            self.assertEqual(extended["id"], record["id"])
            self.assertEqual(extended["text"], f"{first}\nMira is a baker.")

            learn(
                "Correction: Mira moved to York from Bath.",
                "Mira now lives in York.",
                (first,),
            )
            (corrected,) = [
                row for row in store.memory_records() if row["kind"] == "fact"
            ]
            self.assertEqual(corrected["id"], record["id"])
            self.assertEqual(
                corrected["text"], "Mira is a baker.\nMira now lives in York."
            )

            learn("Mira likes chess.", "Mira likes chess.")
            self.assertEqual(store.profile_memories()[0].text, corrected["text"])
            self.assertEqual(store.recent_sources()[0].text, "Mira likes chess.")

    def test_korean_profile_is_rewritten_without_a_model_validation_round_trip(
        self,
    ) -> None:
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            raw = "나는 위성개발을 지원하는 프로그램을 만들어."
            rewritten = "이 사람은 위성 개발을 지원하는 프로그램을 만들고 있습니다."
            store.save_turn(raw, "Understood.")
            cursor, recent, batch = store.pending_profile_batch()
            proposal = output("user", "person", raw, batch[0].id, raw)
            with patch.object(
                Ollama,
                "chat",
                side_effect=[
                    Reply(json.dumps({"changes": [proposal]}), None),
                    Reply(json.dumps({"summary": rewritten}), None),
                ],
            ) as chat:
                review = consolidate_profile(
                    ollama, [], recent, batch, retry_rejected=True
                )
            self.assertEqual(chat.call_count, 2)
            self.assertTrue(
                store.finish_profile_batch(
                    cursor,
                    batch[0],
                    [],
                    review.changes,
                    review.events,
                    consumed_turn_ids=review.consumed_turn_ids,
                )
            )
            self.assertEqual(
                [memory.text for memory in store.profile_memories()], [rewritten]
            )

    def test_regression_score_distinguishes_omission_from_contamination(self) -> None:
        self.assertEqual(
            score(
                "Mira lives in Bristol and likes hiking.",
                ("Bristol", "vet", "ceramics"),
                {"York", "hiking"},
            ),
            ({"vet", "ceramics"}, {"hiking"}),
        )

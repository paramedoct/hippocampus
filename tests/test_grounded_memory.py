from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memory import MemoryStore
from memory.profile import consolidate_profile
from memory.recall.service import respond_with_memory
from ollama_client import Message, Ollama, Reply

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


def output(name: str, kind: str, text: str) -> dict[str, object]:
    return {
        "action": "set",
        "text": text,
        "subject_name": name,
        "subject_kind": kind,
    }


class GroundedMemoryTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = MemoryStore(Path(folder.name) / "memory.sqlite3")
        self.ollama = Ollama("http://localhost", "chat", "embed", 1)

    def learn(
        self,
        text: str,
        changes: list[dict[str, object]],
        *,
        consumed: bool = True,
        polish: tuple[list[str], list[str]] | None = None,
    ) -> None:
        self.store.save_turn(text, "Understood.")
        cursor, recent, batch = self.store.pending_profile_batch()
        previous = self.store.profile_memories()
        response = {
            "changes": changes,
            "events": [],
            "consumed_turn_ids": [batch[-1].id] if consumed else [],
        }
        replies = [Reply(json.dumps(response), None)]
        if polish:
            refined = (
                {"profile": polish[1][0]}
                if len(polish[0]) == 1
                else {"profiles": polish[1]}
            )
            replies.append(Reply(json.dumps(refined), None))
        with patch.object(Ollama, "chat", side_effect=replies) as model:
            review = consolidate_profile(
                self.ollama, previous, recent, batch, self.store.memory_subjects()
            )
        self.assertEqual(model.call_count, len(replies))
        if polish:
            request = json.loads(model.call_args_list[1].args[0][-1]["content"])
            if len(polish[0]) == 1:
                self.assertEqual(request["draft"], polish[0][0])
                self.assertIn(
                    request["subject"], [item.get("subject_name") for item in changes]
                )
            else:
                self.assertEqual(request["drafts"], polish[0])
                self.assertEqual(
                    request["subjects"], [item.get("subject_name") for item in changes]
                )
        request = json.loads(model.call_args_list[0].args[0][-1]["content"])
        for memory in previous:
            self.assertIn(memory.text, request["existing_summaries"])
        self.assertTrue(
            self.store.finish_profile_batch(
                cursor,
                batch[-1],
                previous,
                review.changes,
                review.events,
                consumed_turn_ids=review.consumed_turn_ids,
            )
        )

    def test_six_subjects_score_omissions_and_foreign_details(self) -> None:
        for group in (PROFILES[:3], PROFILES[3:]):
            self.learn(
                "\n".join(item[3] for item in group),
                [output(name, kind, text) for name, kind, _, text in group],
                polish=(
                    [item[3] for item in group],
                    [
                        f"{name} works as a {fields[1]} in {fields[0]} and enjoys {fields[2]}."
                        if kind == "person"
                        else f"{name} has a {fields[2]} finish, is a {fields[0]}, and has {fields[1]} of capacity."
                        for name, kind, fields, _ in group
                    ],
                ),
            )
        self.assertEqual(self.store.memory_inventory(), {"profile": 6})
        rows = {row["subject"]: row for row in self.store.memory_records()}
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
                    score(str(rows[name]["text"]), expected, foreign), (set(), set())
                )
                self.store.start_conversation()

                def answer(_: list[Message], **options: object) -> Reply:
                    result = options["tool_result"]
                    assert isinstance(result, tuple)
                    return Reply(str(result[1]), None)

                with (
                    patch.object(Ollama, "chat", side_effect=answer),
                    patch.object(MemoryStore, "search") as search,
                ):
                    reply, recalled = respond_with_memory(
                        self.ollama,
                        self.store,
                        [],
                        f"What do you remember about {name}?",
                        0.55,
                        0.04,
                    )
                search.assert_not_called()
                self.assertTrue(recalled)
                self.assertEqual(score(reply.text, expected, foreign), (set(), set()))

    def test_model_decides_how_to_use_partial_sources(self) -> None:
        raw = "Mira lives in Bristol and works as a vet; Felix lives in York and likes hiking."
        self.learn(
            raw, [output("Mira", "person", "Mira lives in Bristol.")], consumed=False
        )
        self.assertEqual(self.store.recent_sources()[0].text, raw)

        def answer(_: list[Message], **options: object) -> Reply:
            result = options["tool_result"]
            assert isinstance(result, tuple)
            self.assertIn(raw, str(result[1]))
            return Reply("Felix lives in York and likes hiking.", None)

        with patch.object(Ollama, "chat", side_effect=answer) as model:
            answer_felix, _ = respond_with_memory(
                self.ollama,
                self.store,
                [],
                "What do you remember about Felix?",
                0.55,
                0.04,
            )
            answer_nora, _ = respond_with_memory(
                self.ollama,
                self.store,
                [],
                "What do you remember about Nora?",
                0.55,
                0.04,
            )
        model.assert_called_once()
        self.assertEqual(
            score(answer_felix.text, ("York", "hiking"), {"Bristol", "vet"}),
            (set(), set()),
        )
        self.assertEqual(
            answer_nora.text, "I do not have matching saved information about Nora."
        )

    def test_new_people_get_their_own_cards_and_unaddressed_changes_are_ignored(
        self,
    ) -> None:
        expected = {
            "user": "The user's main programming language is Python.",
            "John": "John serves as an officer in the military.",
            "CKC": "CKC works in mechanical engineering.",
        }
        self.learn(
            "I mainly use Python. John is a military officer. My friend CKC is a mechanical engineer.",
            [
                {"text": "John is an officer and works in Python with CKC."},
                *[output(name, "person", text) for name, text in expected.items()],
            ],
        )
        names = {subject.id: subject.name for subject in self.store.memory_subjects()}
        self.assertEqual(
            {
                names[memory.subject_id]: memory.text
                for memory in self.store.profile_memories()
            },
            expected,
        )

    def test_job_statement_creates_one_profile_without_a_category(self) -> None:
        self.learn(
            "나는 소프트웨어 엔지니어야",
            [
                output("user", "person", "사용자는 소프트웨어 엔지니어로 일한다."),
                output("user", "person", "id: 121"),
            ],
        )
        (memory,) = self.store.profile_memories()
        self.assertEqual(
            (memory.kind, memory.text),
            ("profile", "사용자는 소프트웨어 엔지니어로 일한다."),
        )

    def test_same_profile_can_be_reinforced_extended_and_corrected(self) -> None:
        first = "Bath is where Mira lives."
        self.learn("Mira lives in Bath.", [output("Mira", "person", first)])
        (record,) = self.store.memory_records()
        self.learn("Mira lives in Bath.", [output("Mira", "person", first)])
        self.assertEqual(self.store.memory_records(), [record])

        extended = f"{first}\nMira works as a baker."
        self.learn(
            "Mira works as a baker.",
            [output("Mira", "person", extended)],
            polish=([extended], ["Mira is a baker based in Bath."]),
        )
        (row,) = self.store.memory_records()
        self.assertEqual(
            (row["id"], row["text"]), (record["id"], "Mira is a baker based in Bath.")
        )

        corrected = {
            **output("Mira", "person", "York"),
            "action": "replace",
            "target": "Bath",
        }
        self.learn(
            "Mira moved to York from Bath.",
            [corrected],
            polish=(
                ["Mira is a baker based in York."],
                ["Mira lives in York and works as a baker."],
            ),
        )
        (row,) = self.store.memory_records()
        self.assertEqual(
            (row["id"], row["text"]),
            (record["id"], "Mira lives in York and works as a baker."),
        )

    def test_multisentence_continuation_is_saved_without_evidence_checks(self) -> None:
        earlier = "나는 위성개발을 지원하는 프로그램을 만들어"
        self.learn(
            earlier,
            [output("user", "person", "사용자는 위성 개발 지원 프로그램을 만든다.")],
        )
        continuation = "주로 임무설계에 대한 부분을 지원하지. 예를들면 에너지 수지 분석 기능을 제공하고 있어."
        summary = "사용자는 위성 임무 설계를 지원하는 프로그램을 만들며, 에너지 수지 분석 기능을 제공한다."
        change = output("user", "person", summary)
        # Old model replies can include evidence from a previous turn or a multisentence quote.
        change["evidence"] = [
            {"turn_id": 1, "excerpt": earlier},
            {"turn_id": 2, "excerpt": continuation},
        ]
        self.learn(
            continuation,
            [change],
            polish=(
                [f"사용자는 위성 개발 지원 프로그램을 만든다.\n{summary}"],
                [summary],
            ),
        )
        self.assertEqual(
            [memory.text for memory in self.store.profile_memories()], [summary]
        )
        self.assertEqual(self.store.recent_sources(), [])

    def test_same_card_merges_all_facts_and_drops_model_turn_labels(self) -> None:
        program = "The user is creating a program to support satellite development."
        energy = "The program provides energy-budget analysis."
        self.learn(
            "Mira lives in Bath.",
            [output("Mira", "person", "Bath is where Mira lives.")],
        )
        self.learn(
            "I build satellite software with energy-budget analysis.",
            [
                output("user", "person", f"{program} {energy}"),
            ],
        )
        design = "The program mainly supports mission design."
        malformed = output(
            "user", "person", "Turn ID 118: The user said the program supports design."
        )
        del malformed["subject_kind"]
        malformed["sTurn ID 118: ubject_kind"] = "person"
        self.learn(
            "It mainly supports mission design.",
            [
                output("user", "person", program),
                output("user", "person", design),
                malformed,
                output("user", "person", "id: 121"),
            ],
            polish=(
                [f"{program}\n{energy}\n{design}"],
                [f"{program}\n{energy}\n{design}"],
            ),
        )
        memory = next(
            item for item in self.store.profile_memories() if item.subject_id == 1
        )
        self.assertEqual(memory.text, f"{program}\n{energy}\n{design}")
        self.assertEqual(len(self.store.recent_sources()), 1)

    def test_unmatched_edit_cannot_replace_the_entire_card(self) -> None:
        original = "Mira lives in Bath. She works as a baker."
        self.learn(
            "Mira lives in Bath and is a baker.", [output("Mira", "person", original)]
        )
        self.learn(
            "Mira moved to York.",
            [
                {
                    **output("Mira", "person", "Mira lives in York."),
                    "action": "replace",
                    "target": original,
                },
            ],
        )
        self.assertEqual(
            self.store.profile_memories()[0].text,
            "Mira lives in Bath.\nShe works as a baker.",
        )

    def test_raw_sentence_is_rewritten_with_the_entire_profile(self) -> None:
        original = "The user builds software for satellite mission design."
        self.learn(
            "I make satellite mission-design software.",
            [output("user", "person", original)],
        )
        raw = "I am a software engineer."
        final = "The user is a software engineer developing satellite mission-design software."
        self.learn(
            raw,
            [output("user", "person", raw)],
            polish=([f"{original}\n{raw}"], [final]),
        )
        self.assertEqual(self.store.profile_memories()[0].text, final)

    def test_single_profile_accepts_split_model_response_without_a_retry(self) -> None:
        self.learn(
            "I develop satellite mission-design software.",
            [
                output(
                    "user",
                    "person",
                    "The user develops satellite mission-design software.",
                )
            ],
        )
        source = "I use TypeScript to build the front end."
        self.store.save_turn(source, "Understood.")
        cursor, recent, batch = self.store.pending_profile_batch()
        existing = self.store.profile_memories()
        old = existing[0].text
        new = "The user builds front ends in TypeScript."
        reply = [
            Reply(json.dumps({"changes": [output("user", "person", new)]}), None),
            Reply(json.dumps({"profiles": [old, old, new]}), None),
        ]
        with patch.object(Ollama, "chat", side_effect=reply) as model:
            review = consolidate_profile(self.ollama, existing, recent, batch)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(
            model.call_args.kwargs["response_format"]["required"], ["profile"]
        )
        (change,) = review.changes
        self.assertEqual(change.memory.text, f"{old} {new}")
        self.assertTrue(
            self.store.finish_profile_batch(cursor, batch[-1], existing, review.changes)
        )
        self.assertEqual(self.store.profile_memories()[0].text, f"{old} {new}")

    def test_correction_before_question_is_saved_in_korean(self) -> None:
        original = "The user is a software engineer and uses TypeScript."
        self.learn(
            "I am a software engineer and use TypeScript.",
            [output("user", "person", original)],
        )
        raw = "TypeScript를 프론트엔드에 쓴다고. 백엔드라는 얘기는 어디서 나온 거야?"
        addition = "TypeScript를 프론트엔드에 쓴다고."
        draft = f"{original}\n{addition}"
        korean = (
            "사용자는 소프트웨어 엔지니어로, 프론트엔드 개발에 TypeScript를 사용한다."
        )
        self.learn(raw, [output("user", "person", raw)], polish=([draft], [korean]))
        self.assertEqual(self.store.profile_memories()[0].text, korean)

    def test_forgetting_a_topic_does_not_send_it_back_to_the_rewriter(self) -> None:
        occupation = "The user is a software engineer."
        language = "The user uses TypeScript for front-end development."
        self.learn(
            "I am a software engineer and use TypeScript for frontend work.",
            [output("user", "person", f"{occupation} {language}")],
        )
        self.learn(
            "Forget my TypeScript usage.",
            [
                {
                    "action": "remove",
                    "subject_name": "user",
                    "text": "",
                    "target": language,
                }
            ],
        )
        self.assertEqual(self.store.profile_memories()[0].text, occupation)

    def test_rewrite_cannot_replace_korean_with_english(self) -> None:
        original = "사용자는 위성 임무 설계 소프트웨어를 개발한다."
        self.learn(
            "나는 위성 임무설계 소프트웨어를 만들고 있어.",
            [output("user", "person", original)],
        )
        raw = "TypeScript를 프론트엔드에 쓴다고. 어디서 백엔드라고 들었어?"
        addition = "TypeScript는 프론트엔드 개발에 사용한다."
        self.learn(
            raw,
            [output("user", "person", addition)],
            polish=(
                [f"{original}\n{addition}"],
                [
                    "The user develops satellite software and uses TypeScript for front ends."
                ],
            ),
        )
        self.assertEqual(self.store.profile_memories()[0].text, original)
        self.assertEqual([record.text for record in self.store.recent_sources()], [raw])

    def test_copying_again_leaves_the_previous_profile_intact(self) -> None:
        original = "The user builds software for satellite mission design."
        self.learn(
            "I make satellite mission-design software.",
            [output("user", "person", original)],
        )
        raw = "I am a software engineer."
        draft = f"{original}\n{raw}"
        self.learn(raw, [output("user", "person", raw)], polish=([draft], [draft]))
        self.assertEqual(self.store.profile_memories()[0].text, original)
        self.assertEqual([row.text for row in self.store.recent_sources()], [raw])

    def test_regression_score_distinguishes_omission_from_contamination(self) -> None:
        self.assertEqual(
            score(
                "Mira lives in Bristol and likes hiking.",
                ("Bristol", "vet", "ceramics"),
                {"York", "hiking"},
            ),
            ({"vet", "ceramics"}, {"hiking"}),
        )

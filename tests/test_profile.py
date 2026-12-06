import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from events import Trace
from memory import MemoryStore, SourceTurn
from memory.episodes.classifier import EpisodeDecision
from memory.episodes.worker import MemoryWorker
from memory.profile import (
    MemorySubject,
    ProfileChange,
    ProfileMemory,
    consolidate_profile,
)
from memory.recall.service import respond_with_memory
from ollama_client import Message, Ollama, Reply, ToolCall


class ProfileMemoryTest(unittest.TestCase):
    def test_only_explicit_event_candidates_enter_episode_processing(self) -> None:
        description = "Mistral is an archivist."
        device_description = "Sparrow has a bronze case."
        occurrence = "Mistral unlocked the reading room yesterday."
        person_summary = "An archivist is Mistral."
        device_summary = "Sparrow's case is bronze."
        episode_summary = "Yesterday, Mistral unlocked the reading room."
        changes = {
            "changes": [
                {
                    "subject_name": "Mistral",
                    "subject_kind": "person",
                    "action": "set",
                    "kind": "fact",
                    "text": person_summary,
                    "turn_ids": [1],
                },
                {
                    "subject_name": "Sparrow",
                    "subject_kind": "device",
                    "action": "set",
                    "kind": "fact",
                    "text": device_summary,
                    "turn_ids": [2],
                },
            ],
            "consumed_turn_ids": [1, 2],
            "events": [{"turn_id": 3, "excerpt": occurrence}],
        }
        finished = Event()

        def trace(record: dict[str, object]) -> None:
            if record["event"] == "episode.finished" and record["action"] == "saved":
                finished.set()

        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            store.save_turn(description, "Okay.")
            store.save_turn(device_description, "Okay.")
            store.save_turn(occurrence, "Okay.")
            ollama = Ollama(
                "http://localhost", "chat", "embed", 1, trace=Trace(listener=trace)
            )
            with (
                patch.object(
                    Ollama, "chat", return_value=Reply(json.dumps(changes), None)
                ),
                patch.object(Ollama, "embed", return_value=(1.0,)),
            ):
                classifier = Mock(
                    return_value=EpisodeDecision(
                        "add", turn_id=1, summary=episode_summary, consume_source=True
                    )
                )
                worker = MemoryWorker(
                    store,
                    ollama,
                    classifier=classifier,
                )
                try:
                    worker.resume()
                    self.assertTrue(finished.wait(6))
                    classifier.assert_called_once()
                    self.assertEqual(classifier.call_args.args[0][1].text, occurrence)
                    (person,) = [
                        subject
                        for subject in store.memory_subjects()
                        if subject.name == "Mistral"
                    ]
                    self.assertEqual(
                        [source.text for source in store.subject_sources(person.id)],
                        [],
                    )
                    self.assertEqual(
                        [episode.text for episode in store.subject_episodes(person.id)],
                        [episode_summary],
                    )
                    self.assertEqual(
                        {
                            (memory.kind, memory.text)
                            for memory in store.profile_memories()
                        },
                        {("profile", person_summary), ("profile", device_summary)},
                    )
                finally:
                    worker.close()

    def test_source_is_linked_to_an_existing_subject_without_a_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            turn = SourceTurn(1, "I know Lark.", "2025-04-09T12:00:00Z")
            self.assertTrue(
                store.finish_profile_batch(
                    0,
                    turn,
                    [],
                    [
                        ProfileChange(
                            "set",
                            ProfileMemory("profile", "Lark enjoys weaving.", 0),
                            MemorySubject(0, "Lark", "person"),
                        )
                    ],
                )
            )
            store.save_turn("Lark repairs harps.", "Okay.")
            store.save_turn("A meadowlark is a bird.", "Okay.")
            store = MemoryStore(database)
            subject = next(
                subject for subject in store.memory_subjects() if subject.name == "Lark"
            )
            (source,) = store.subject_sources(subject.id)
            self.assertEqual(source.text, "Lark repairs harps.")
            record = next(
                record for record in store.memory_records() if record["id"] == source.id
            )
            self.assertNotIn("mentioned_subjects", record)
            self.assertTrue(store.delete_memory(source.id))
            self.assertEqual(store.subject_sources(subject.id), [])

    def test_raw_source_survives_empty_extraction_and_can_answer_a_later_question(
        self,
    ) -> None:
        source = "Indigo restores antique clocks."
        question = "What does Indigo restore?"
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            store.save_turn(source, "Interesting.")
            cursor, recent, turns = store.pending_profile_batch()
            with patch.object(
                Ollama, "chat", return_value=Reply('{"changes": []}', None)
            ):
                changes = consolidate_profile(ollama, [], recent, turns).changes
            self.assertTrue(store.finish_profile_batch(cursor, turns[-1], [], changes))
            store.start_conversation()
            reopened = MemoryStore(database)
            self.assertEqual(reopened.load_recent_messages(5), [])
            (record,) = reopened.memory_records()
            self.assertEqual((record["kind"], record["text"]), ("source", source))

            lookup = ToolCall(
                "search_memories", {"query": "Indigo restores", "evidence": question}
            )
            with (
                patch.object(
                    Ollama,
                    "chat",
                    side_effect=[
                        Reply("", None, lookup),
                        Reply("Antique clocks.", None),
                    ],
                ) as chat,
                patch.object(Ollama, "embed", return_value=(1.0,)),
            ):
                reply, recalled = respond_with_memory(
                    ollama, reopened, [], question, 0.55, 0.04
                )
            self.assertTrue(recalled)
            self.assertEqual(reply.text, "Antique clocks.")
            _, payload = chat.call_args.kwargs["tool_result"]
            excerpt = json.loads(payload)["past_excerpt"]
            self.assertEqual(
                (excerpt["source"], excerpt["text"]), ("user_message", source)
            )

    def test_first_location_creates_subject_by_name(self) -> None:
        turn = SourceTurn(1, "Aster lives in Mapleford.", "2025-04-09T12:00:00Z")
        reply = Reply(
            json.dumps(
                {
                    "changes": [
                        {
                            "action": "set",
                            "subject_kind": "person",
                            "kind": "fact",
                            "text": "Mapleford is where Aster lives.",
                            "subject_name": "Aster",
                        }
                    ]
                }
            ),
            None,
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Ollama, "chat", return_value=reply) as chat,
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            changes = consolidate_profile(
                ollama, [], [], [turn], store.memory_subjects()
            ).changes
            self.assertTrue(store.finish_profile_batch(0, turn, [], changes))
            (record,) = store.memory_records()
            self.assertEqual(
                (
                    record["subject"],
                    record["kind"],
                    record["text"],
                ),
                ("Aster", "profile", "Mapleford is where Aster lives."),
            )
            self.assertEqual(chat.call_count, 1)
            messages = chat.call_args.args[0]
            data = json.loads(messages[1]["content"])
            self.assertEqual(data, {"new_turns": [turn.text]})
            self.assertNotIn(
                "subject_id", json.dumps(chat.call_args.kwargs["response_format"])
            )

    def test_untargeted_removal_cannot_delete_a_profile(self) -> None:
        user = MemorySubject(1, "user", "person")
        morgan = MemorySubject(2, "Morgan", "person")
        existing = [ProfileMemory("profile", "Morgan lives in Birchwood.", morgan.id)]
        valid = {
            "action": "set",
            "kind": "fact",
            "text": "Morgan teaches music.",
            "subject_name": "Morgan",
            "subject_kind": "person",
        }
        duplicate = {**valid, "action": "remove", "text": ""}
        turn = SourceTurn(1, "Morgan teaches music.", "2025-04-09T12:00:00Z")
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        reply = Reply(json.dumps({"changes": [valid, duplicate]}), None)
        summary = "Morgan lives in Birchwood and teaches music."
        with patch.object(
            Ollama,
            "chat",
            side_effect=[reply, Reply(json.dumps({"profiles": [summary]}), None)],
        ):
            changes = consolidate_profile(
                ollama, existing, [], [turn], [user, morgan]
            ).changes
        self.assertEqual(
            changes,
            [
                ProfileChange(
                    "set",
                    ProfileMemory(
                        "profile",
                        summary,
                        2,
                    ),
                )
            ],
        )

    def test_pending_profile_batches_stay_within_each_conversation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            for number in range(6):
                store.save_turn(f"First conversation, turn {number}.", "Okay.")
            store.start_conversation()
            store.save_turn("Second conversation.", "Okay.")
            store.start_conversation()
            store.save_turn("Third conversation.", "Okay.")

            store = MemoryStore(database)
            for expected_recent, expected_batch in (
                ([], [1, 2, 3, 4]),
                ([2, 3, 4], [5, 6]),
                ([], [7]),
                ([], [8]),
            ):
                cursor, recent, batch = store.pending_profile_batch()
                self.assertEqual([turn.id for turn in recent], expected_recent)
                self.assertEqual([turn.id for turn in batch], expected_batch)
                self.assertTrue(store.finish_profile_batch(cursor, batch[-1], [], []))

    def test_invalid_profile_response_does_not_block_later_batches(self) -> None:
        rejected = {
            "action": "set",
            "subject_name": "",
            "subject_kind": "device",
            "text": "A relationship with the same subject at both ends.",
        }
        valid = {
            "action": "set",
            "subject_name": "사용자",
            "subject_kind": "person",
            "kind": "preference",
            "text": "The user enjoys woodworking.",
        }
        summary = "The user enjoys woodworking.\nThe user likes mint tea."
        later = {**valid, "action": "add", "text": "The user likes mint tea."}
        mixed = Reply(json.dumps({"changes": [rejected, valid]}), None)
        finished = Event()

        def trace(record: dict[str, object]) -> None:
            if record[
                "event"
            ] == "profile.consolidated" and store.profile_memories() == [
                ProfileMemory("profile", summary)
            ]:
                finished.set()

        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            ollama = Ollama(
                "http://localhost", "chat", "embed", 1, trace=Trace(listener=trace)
            )
            for text in (
                "Hi.",
                "I enjoy woodworking.",
                "I made a shelf.",
                "It turned out well.",
                "I like mint tea.",
            ):
                store.save_turn(text, "Okay.")

            def respond(messages: list[Message], **_: object) -> Reply:
                data = json.loads(messages[-1]["content"])
                if "drafts" in data:
                    self.assertEqual(data["drafts"], [summary])
                    return Reply(json.dumps({"profiles": [summary]}), None)
                turns = data["new_turns"]
                if len(turns) == 4:
                    return mixed
                if turns[0] == "I like mint tea.":
                    return Reply(json.dumps({"changes": [later]}), None)
                return Reply('{"changes":[]}', None)

            with patch.object(Ollama, "chat", side_effect=respond) as chat:
                worker = MemoryWorker(
                    store, ollama, classifier=lambda *_: EpisodeDecision("skip")
                )
                try:
                    worker.resume()
                    self.assertTrue(finished.wait(6))
                    self.assertEqual(chat.call_count, 3)
                    self.assertEqual(store.pending_profile_batch(), (5, [], []))
                finally:
                    worker.close()

    def test_relationship_and_location_share_one_fact_summary(self) -> None:
        turn = SourceTurn(1, "My friend Rowan lives in Dublin.", "2026-12-06T09:44:04Z")
        summary = "Rowan is the user's friend and lives in Dublin."
        reply = Reply(
            json.dumps(
                {
                    "changes": [
                        {
                            "action": "set",
                            "kind": "fact",
                            "text": summary,
                            "subject_name": "Rowan",
                            "subject_kind": "person",
                        }
                    ]
                }
            ),
            None,
        )
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Ollama, "chat", return_value=reply) as chat,
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            changes = consolidate_profile(ollama, [], [], [turn]).changes
            chat.assert_called_once()
            self.assertTrue(store.finish_profile_batch(0, turn, [], changes))
            (record,) = store.memory_records()
            self.assertEqual(
                (record["reference"], record["text"]), ("Rowan.profile", summary)
            )

    def test_accepts_the_subject_name_resolved_by_the_model(self) -> None:
        turn = SourceTurn(1, "Hazel lives in Fairhaven.", "2025-04-09T12:00:00Z")
        reply = Reply(
            json.dumps(
                {
                    "changes": [
                        {
                            "action": "set",
                            "subject_name": "Hazle",
                            "subject_kind": "person",
                            "kind": "fact",
                            "text": "Fairhaven",
                        }
                    ]
                }
            ),
            None,
        )
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with patch.object(Ollama, "chat", return_value=reply) as chat:
            (change,) = consolidate_profile(ollama, [], [], [turn]).changes
            self.assertEqual(change.new_subject, MemorySubject(0, "Hazle", "person"))
            chat.assert_called_once()

    def test_existing_profile_keys_are_migrated_to_the_user(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute("""
                    CREATE TABLE memories (
                        id INTEGER PRIMARY KEY, speaker TEXT, spoken_at TEXT, text TEXT,
                        embedding_model TEXT, embedding TEXT, kind TEXT, profile_key TEXT
                    )
                    """)
                connection.execute("""
                    CREATE UNIQUE INDEX memory_profile_key ON memories(profile_key)
                    WHERE profile_key IS NOT NULL
                    """)
                connection.execute("""
                    INSERT INTO memories VALUES (
                        9, 'user', '2026-12-01', 'Giheung', '', '[]', 'fact', 'friend_location'
                    )
                    """)
                connection.execute("""
                    INSERT INTO memories VALUES (
                        8, 'user', '2026-11-30', 'Archivist', '', '[]', 'fact', 'occupation'
                    )
                    """)
            store = MemoryStore(database)
            self.assertEqual(
                MemoryStore(database).profile_memories(),
                [
                    ProfileMemory(
                        "profile", "Friend location: Giheung\nOccupation: Archivist"
                    )
                ],
            )
            (record,) = store.memory_records()
            self.assertEqual((record["id"], record["subject"]), (9, "user"))

    def test_category_migration_keeps_all_notes_in_one_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            MemoryStore(database)
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute(
                    "INSERT INTO memory_subjects VALUES (2, 'Atlas', 'atlas', 'device')"
                )
                connection.executemany(
                    """
                    INSERT INTO memories (id,speaker,spoken_at,text,embedding_model,embedding,kind,profile_subject_id)
                    VALUES (?, 'user', '2026-12-01', ?, 'embed', '[1]', ?, ?)
                    """,
                    [
                        (1, "The user engineers software.", "fact", 1),
                        (2, "The user likes tea.", "preference", 1),
                        (3, "The user often works late.", "impression", 1),
                        (4, "Atlas has a black case.", "fact", 2),
                    ],
                )
                connection.execute(
                    "INSERT INTO memory_vectors VALUES (1, 'embed', '[1]')"
                )
            store = MemoryStore(database)
            self.assertEqual(
                {memory.subject_id: memory.text for memory in store.profile_memories()},
                {
                    1: "The user engineers software.\nThe user likes tea.\nThe user often works late.",
                    2: "Atlas has a black case.",
                },
            )
            self.assertEqual(MemoryStore(database).memory_inventory(), {"profile": 2})
            with closing(sqlite3.connect(database)) as connection:
                self.assertEqual(
                    connection.execute("SELECT * FROM memory_vectors").fetchall(), []
                )

    def test_opening_migrated_database_updates_summary_separators(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            MemoryStore(database)
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute(
                    """
                    INSERT INTO memories (id, speaker, spoken_at, kind, text, embedding_model, embedding)
                    VALUES (1, 'user', '2026-12-01', 'fact', ?, 'embed', '[1]')
                    """,
                    (
                        "Occupation — Archivist, often working late — especially on Mondays.",
                    ),
                )
                connection.execute(
                    "INSERT INTO memory_vectors VALUES (1, 'embed', '[1]')"
                )
            self.assertEqual(
                MemoryStore(database).profile_memories(),
                [
                    ProfileMemory(
                        "profile",
                        "Occupation: Archivist, often working late — especially on Mondays.",
                    )
                ],
            )
            with closing(sqlite3.connect(database)) as connection:
                self.assertEqual(
                    connection.execute("SELECT * FROM memory_vectors").fetchall(), []
                )
                self.assertEqual(
                    connection.execute(
                        "SELECT embedding_model FROM memories"
                    ).fetchone(),
                    ("",),
                )

    def test_subject_recall_returns_every_category_even_without_subject_argument(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            date = "2026-12-01T12:00:00+00:00"
            text = "Mina brought the Atlas laptop to my studio."
            turn = SourceTurn(1, text, date)
            with patch.object(Ollama, "embed", return_value=(1.0,)):
                self.assertTrue(
                    store.finish_episode_batch(ollama, 0, 1, turn, text, None)
                )
            changes = [
                {
                    "action": "set",
                    "kind": "fact",
                    "text": location,
                    "subject_name": name,
                    "subject_kind": kind,
                }
                for name, kind, location in (
                    ("Mina", "person", "Giheung"),
                    ("Atlas", "device", "Studio"),
                )
            ]
            with patch.object(
                Ollama,
                "chat",
                return_value=Reply(json.dumps({"changes": changes}), None),
            ):
                parsed = consolidate_profile(
                    ollama,
                    [],
                    [],
                    [SourceTurn(1, "Mina lives in Giheung. Atlas is in Studio.", date)],
                ).changes
            assert parsed is not None
            self.assertTrue(store.finish_profile_batch(0, turn, [], parsed))

            store = MemoryStore(database)
            subjects = {subject.name: subject.id for subject in store.memory_subjects()}
            mina, atlas = subjects["Mina"], subjects["Atlas"]
            self.assertEqual(
                store.subject_episodes(mina), store.subject_episodes(atlas)
            )
            self.assertEqual(
                [memory.text for memory in store.subject_episodes(mina)], [text]
            )
            bulk = [
                ProfileChange(
                    "set",
                    ProfileMemory(
                        "profile",
                        "Mina is my friend and lives in Suwon.\nMina prefers mint tea.",
                        mina,
                    ),
                )
            ]
            self.assertTrue(
                store.finish_profile_batch(
                    1,
                    SourceTurn(2, "Mina moved to Suwon.", date),
                    store.profile_memories(),
                    bulk,
                )
            )
            references = {
                record["reference"]
                for record in store.memory_records()
                if record["subject_id"] is not None
            }
            self.assertEqual(references, {"Mina.profile", "Atlas.profile"})
            with patch.object(Ollama, "embed", return_value=(1.0,)):
                matches = store.search(ollama, "location", include_profile=True)
            self.assertTrue(references <= {match.reference for match in matches})
            for question, query, subject in (
                ("What do you remember about Mina?", "Mina profile", "Mina"),
                ("What do you remember about Mina?", "profile", None),
                ("Where does my friend live?", "friend location", None),
            ):
                with self.subTest(question=question, query=query, subject=subject):
                    arguments: dict[str, object] = {
                        "query": query,
                        "evidence": question,
                    }
                    if subject is not None:
                        arguments["subject"] = subject
                    route = Reply("", None, ToolCall("search_memories", arguments))
                    mina_matches = [
                        match for match in matches if match.subject_id == mina
                    ]

                    def answer(
                        _: list[Message], route: Reply = route, **options: object
                    ) -> Reply:
                        return route if "tools" in options else Reply("Overview", None)

                    with (
                        patch.object(Ollama, "chat", side_effect=answer) as chat,
                        patch.object(store, "search", return_value=mina_matches),
                    ):
                        reply, recalled = respond_with_memory(
                            ollama, store, [], question, 0.5, 0.05
                        )
                    self.assertTrue(recalled)
                    self.assertEqual(reply.text, "Overview")
                    routing_prompt = chat.call_args_list[0].args[0][0]["content"]
                    self.assertNotIn("Mina prefers mint tea", routing_prompt)
                    _, overview = chat.call_args.kwargs["tool_result"]
                    self.assertEqual(
                        overview,
                        "Mina (person)\n\nMina is my friend and lives in Suwon.\nMina prefers mint tea.",
                    )

    def test_profile_survives_reset_and_is_rewritten_after_correction(self) -> None:
        consolidated = Event()

        def trace(record: dict[str, object]) -> None:
            if record["event"] == "profile.consolidated":
                consolidated.set()

        def change(kind: str, text: str, action: str = "set") -> dict[str, str]:
            return {
                "action": action,
                "subject_name": "user",
                "subject_kind": "person",
                "kind": kind,
                "text": text,
            }

        initial = {
            "changes": [
                change(
                    "fact",
                    "The user's name is Noname. Their friend lives in Suwon. The user is an archivist.",
                ),
                change("impression", "They often take riverside walks after work."),
            ]
        }
        correction_text = (
            "My name changed to Noma, but call me No. Forget my riverside walks. "
            "My friend moved to Giheung."
        )
        correction = {
            "changes": [
                {**change("fact", "Noma", "replace"), "target": "Noname"},
                {**change("fact", "Giheung", "replace"), "target": "Suwon"},
                change("preference", "The user prefers to be called No.", "add"),
                {
                    **change("impression", "", "remove"),
                    "target": "They often take riverside walks after work.",
                },
            ]
        }

        def chat(messages: list[Message], **options: object) -> Reply:
            if options.get("response_format"):
                data = json.loads(messages[-1]["content"])
                self.assertNotIn("memories", data)
                if "drafts" in data:
                    (draft,) = data["drafts"]
                    self.assertIn("archivist", draft)
                    self.assertIn("Giheung", draft)
                    return Reply(json.dumps({"profiles": [draft]}), None)
                if data["new_turns"][0] == correction_text:
                    self.assertIn("Noname", data["existing_summaries"])
                    self.assertIn("archivist", data["existing_summaries"])
                    return Reply(json.dumps(correction), None)
                if len(data["new_turns"]) == 2:
                    return Reply(json.dumps(initial), None)
                return Reply('{"changes":[]}', None)
            prompt = messages[0]["content"]
            self.assertNotIn("Noma", prompt)
            self.assertNotIn("Noname", prompt)
            self.assertNotIn("prefers to be called No", prompt)
            self.assertNotIn("riverside walks", prompt)
            return Reply("Hey!", None)

        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            ollama = Ollama(
                "http://localhost", "chat", "embed", 1, trace=Trace(listener=trace)
            )
            store.save_turn(
                "My name is Noname. I am an archivist. My friend lives in Suwon.",
                "Hi!",
            )
            store.save_turn("I often take riverside walks after work.", "Nice.")
            with patch.object(Ollama, "chat", side_effect=chat):
                worker = MemoryWorker(
                    store, ollama, classifier=lambda *_: EpisodeDecision("skip")
                )
                try:
                    worker.resume()
                    self.assertTrue(consolidated.wait(3))
                    records = store.memory_records()
                    self.assertEqual(
                        {record["kind"] for record in records},
                        {"profile", "source"},
                    )
                    name_id = next(
                        record["id"]
                        for record in records
                        if record["kind"] == "profile"
                    )
                    consolidated.clear()
                    store.start_conversation()
                    store.save_turn(correction_text, "Okay.")
                    worker.resume()
                    self.assertTrue(consolidated.wait(3))
                finally:
                    worker.close()

                reopened = MemoryStore(database)
                reopened.start_conversation()
                reply, recalled = respond_with_memory(
                    ollama, reopened, [], "Hey!", 0.5, 0.05
                )
                self.assertEqual(reply.text, "Hey!")
                self.assertEqual(
                    next(
                        record["id"]
                        for record in reopened.memory_records()
                        if record["kind"] == "profile"
                    ),
                    name_id,
                )
                self.assertFalse(recalled)
                self.assertEqual(
                    {
                        record["kind"]: record["text"]
                        for record in reopened.memory_records()
                        if record["subject_id"] is not None
                    },
                    {
                        "profile": "The user's name is Noma.\nTheir friend lives in Giheung.\nThe user is an archivist.\nThe user prefers to be called No.",
                    },
                )
                self.assertEqual(
                    reopened.memory_inventory(),
                    {"profile": 1, "source": 3},
                )

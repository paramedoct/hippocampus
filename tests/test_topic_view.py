import json
import tempfile
import unittest
from http.client import HTTPConnection
from ipaddress import IPv4Address
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from memory.topics import Entry
from ollama_client import Ollama, Reply
from web.topics import Monitor, TopicServer


class TopicViewTest(unittest.TestCase):
    def test_entries_are_paged_by_topic_and_original_compaction_after_merge(self) -> None:
        client = Ollama("http://localhost", "chat", "embed", 1)
        with tempfile.TemporaryDirectory() as directory:
            monitor = Monitor(Path(directory) / "journal.db", client, 0.5)
            entries = [Entry(str(i), i, "boot", "wifi", f"log {i}") for i in range(51)]
            entries.append(Entry("other", 51, "boot", "disk", "disk full"))
            with (
                patch.object(Ollama, "embed_many", return_value=[(1, 0)] * 51 + [(0, 1)]),
                patch.object(Ollama, "chat", return_value=Reply('{"summary":"status"}', 1)),
            ):
                monitor.store.process_entries(client, entries, 0.5)
            with TopicServer(IPv4Address("127.0.0.1"), 0, monitor) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                connection = HTTPConnection("127.0.0.1", server.server_port)
                try:
                    def get(path: str, status: int = 200) -> dict:
                        connection.request("GET", path)
                        response = connection.getresponse()
                        self.assertEqual(response.status, status)
                        return json.loads(response.read())

                    snapshot = get("/api/topics")
                    self.assertNotIn("disk full", json.dumps(snapshot))
                    page = get("/api/topics/1/entries")
                    self.assertEqual(page["total"], 51)
                    self.assertEqual(len(page["entries"]), 50)
                    self.assertEqual(page["entries"][0], {
                        "timestamp": 50, "source": "wifi", "message": "log 50",
                    })
                    older = get(f"/api/topics/1/entries?before={page['before']}")
                    self.assertEqual([e["message"] for e in older["entries"]], ["log 0"])
                    self.assertIsNone(older["before"])
                    self.assertEqual(monitor.store.merge_similar_topics(0), 1)
                    self.assertEqual(get("/api/topics/1/entries")["entries"][0]["source"], "disk")
                    batch = snapshot["compactions"][0]["id"]
                    logs = get(f"/api/compactions/{batch}/entries")
                    self.assertEqual([e["message"] for e in logs["entries"]], ["disk full"])
                    get("/api/topics/2/entries", 404)
                    get("/api/topics/1/entries?before=-1", 400)
                finally:
                    connection.close()
                    server.shutdown()
                    thread.join()

    def test_dashboard(self) -> None:
        try:
            from playwright.sync_api import expect, sync_playwright
        except ModuleNotFoundError:
            self.skipTest("Install Playwright and Chromium for browser tests")

        client = Ollama("http://localhost", "chat", "embed", 1)
        with (
            tempfile.TemporaryDirectory() as directory,
            sync_playwright() as playwright,
        ):
            database = Path(directory) / "journal.db"
            monitor = Monitor(database, client, 0.5)
            monitor.store.enqueue([Entry("a", 1234567, "boot", "wifi", "<b>lost</b>")])
            with (
                patch.object(Ollama, "embed_many", return_value=[(1.0,)]),
                patch.object(
                    Ollama,
                    "chat",
                    return_value=Reply('{"summary":"Offline"}', 1),
                ),
            ):
                monitor.store.assign(client, 0.5)
                monitor.store.summarize(client)

            with TopicServer(IPv4Address("127.0.0.1"), 0, monitor) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    browser = playwright.chromium.launch()
                    page = browser.new_page()
                    page.goto(f"http://127.0.0.1:{server.server_port}/")
                    expect(page.locator("#view-memory")).to_be_visible()
                    expect(page.locator("#memory-search")).to_be_visible()
                    expect(page.locator("#view-chat, [role=tablist], [role=tab]")).to_have_count(0)
                    expect(page.locator(".topic-row")).to_contain_text("Offline")
                    expect(page.locator("#topic-inspector-summary")).to_have_text("Offline")
                    expect(page.locator("#topic-detail")).to_contain_text("Embedding neighbors")
                    expect(page.locator("#topic-detail")).to_contain_text("Recent compactions")
                    expect(page.locator("#topic-compactions")).to_contain_text("Offline")
                    entries = page.locator("#entries-dialog")
                    page.locator(".topic-row").get_by_role("button", name="1 entry").click()
                    expect(entries).to_contain_text("wifi")
                    expect(entries).to_contain_text("<b>lost</b>")
                    expect(entries.locator("b")).to_have_count(0)
                    page.keyboard.press("Escape")
                    page.locator("#topic-compactions button").click()
                    expect(entries).to_contain_text("<b>lost</b>")
                    entries.get_by_role("button", name="Close").click()
                    expect(page.locator("#evidence")).to_have_count(0)
                    expect(page.locator("#model")).to_have_text("chat")
                    expect(page.locator("#minimum")).to_have_value("0.5")
                    page.click(".recall-tuning summary")
                    page.fill("#minimum", "0.8")
                    page.click("#threshold button")
                    expect(page.locator("#feedback")).to_have_text("Saved")
                    self.assertEqual(Monitor(database, client, 0.5).minimum, 0.8)
                    page.set_viewport_size({"width": 360, "height": 780})
                    page.click(".topic-row .memory-summary")
                    page.click("#topic-entry-count")
                    expect(entries).to_contain_text("<b>lost</b>")
                    entries.get_by_role("button", name="Close").click()
                    page.click("#close-memory")
                    self.assertTrue(
                        page.evaluate("document.body.scrollWidth <= innerWidth")
                    )
                    page.fill("#memory-search", "other")
                    expect(page.locator(".topic-row")).to_have_count(0)
                    page.fill("#memory-search", "")
                    page.click("#memory-order")
                    expect(page.locator("#memory-order")).to_have_attribute("aria-pressed", "true")
                    expect(page.locator(".topic-row")).to_be_visible()
                    browser.close()
                finally:
                    server.shutdown()
                    thread.join()

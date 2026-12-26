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
            wifi = [
                Entry(str(i), i * 1_000_000, "boot", "wifi", f"<b>lost</b> {i}")
                for i in range(51)
            ]
            disk = Entry("disk", 200_000_000_000, "boot", "disk", "disk full")
            with (
                patch.object(Ollama, "embed_many", side_effect=[[(1, 0)] * 51, [(0, 1)]]),
                patch.object(Ollama, "chat", side_effect=[
                    Reply('{"summary":"Offline"}', 1),
                    Reply('{"summary":"Low space"}', 1),
                ]),
            ):
                monitor.store.process_entries(client, wifi, 0.5)
                monitor.store.process_entries(client, [disk], 0.5)

            with TopicServer(IPv4Address("127.0.0.1"), 0, monitor) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    browser = playwright.chromium.launch()
                    page = browser.new_page(timezone_id="UTC")
                    page.goto(f"http://127.0.0.1:{server.server_port}/")
                    expect(page).to_have_title("vigreux")
                    expect(page.locator("#settings")).to_be_enabled()
                    self.assertEqual(
                        page.locator(".vitals b").evaluate_all("xs => xs.map(x => x.id)"),
                        ["pending", "host-ram", "host-sd", "host-temp", "host-pmic"],
                    )
                    page.click("#monitor")
                    expect(page.locator("#model")).to_have_text("chat")
                    expect(page.locator("#embedding-model")).to_have_text("embed")
                    page.click("#monitor")

                    rows = page.locator("#feed summary .text")
                    expect(rows).to_have_text(["Low space", "Offline"])
                    expect(page.locator("#feed .group")).to_have_count(2)
                    page.click("#sort")
                    expect(rows).to_have_text(["Offline", "Low space"])
                    page.click("#search")
                    query = page.get_by_role("searchbox")
                    query.fill("other")
                    expect(rows).to_have_count(0)
                    query.fill("OFF")
                    expect(rows).to_have_text(["Offline"])
                    query.press("Escape")
                    expect(rows).to_have_count(2)

                    entries = page.locator("#entries-dialog")
                    page.locator(".logs").first.click()
                    lines = entries.locator("li")
                    expect(lines).to_have_count(50)
                    expect(lines.first).to_have_text("Jan 01 00:00:01 wifi: <b>lost</b> 1")
                    expect(lines.last).to_have_text("Jan 01 00:00:50 wifi: <b>lost</b> 50")
                    expect(lines.last).to_be_in_viewport()
                    expect(entries.locator("b")).to_have_count(0)
                    expect(entries.locator("h2")).to_have_count(0)
                    expect(entries).to_have_css("border-radius", "0px")
                    content = entries.locator("#entries-content")
                    self.assertTrue(content.evaluate(
                        "el => el.clientHeight === el.parentElement.clientHeight"
                    ))
                    page.evaluate("""() => {
                        navigator.clipboard.writeText = async text => { window.copied = text; };
                    }""")
                    copy = entries.locator("#entries-copy")
                    position = content.evaluate("el => el.scrollTop")
                    copy.click()
                    expect(copy.locator(".check")).to_be_visible()
                    self.assertEqual(page.evaluate("window.copied").splitlines(), [
                        f"Jan 01 00:00:{i:02d} wifi: <b>lost</b> {i}" for i in range(51)
                    ])
                    self.assertEqual(content.evaluate("el => el.scrollTop"), position)
                    expect(lines).to_have_count(50)
                    page.click("#entries-more")
                    expect(lines).to_have_count(51)
                    expect(lines.first).to_have_text("Jan 01 00:00:00 wifi: <b>lost</b> 0")
                    expect(lines.first).to_be_in_viewport()
                    expect(lines.last).to_contain_text("<b>lost</b> 50")
                    expect(page.locator("#entries-more")).to_be_hidden()
                    page.keyboard.press("Escape")
                    expect(page.locator("#feed details[open]")).to_have_count(0)
                    rows.first.click()
                    detail = page.locator("details[open] .extra")
                    expect(detail).to_contain_text("Low space")
                    expect(detail).to_contain_text("Offline")
                    detail.locator("h3 button").click()
                    expect(entries).to_contain_text("<b>lost</b> 50")
                    entries.locator(".close").click()

                    page.click("#settings")
                    expect(page.locator("#minimum")).to_have_value("0.5")
                    page.fill("#minimum", "1.2")
                    page.click("#save")
                    self.assertEqual(monitor.minimum, 0.5)
                    page.fill("#minimum", "0.8")
                    with page.expect_response("**/api/topics", timeout=6000):
                        pass
                    expect(page.locator("#minimum")).to_have_value("0.8")
                    with page.expect_response("**/api/recall/settings") as saved:
                        page.click("#save")
                    self.assertEqual(saved.value.status, 200)
                    self.assertEqual(Monitor(database, client, 0.5).minimum, 0.8)
                    page.keyboard.press("Escape")

                    page.set_viewport_size({"width": 320, "height": 780})
                    detail.locator("p button").click()
                    expect(entries).to_contain_text("<b>lost</b>")
                    self.assertTrue(content.evaluate(
                        "el => el.clientHeight === el.parentElement.clientHeight"
                        " && el.scrollWidth === el.clientWidth"
                    ))
                    self.assertTrue(copy.evaluate(
                        "button => button.getBoundingClientRect().right <="
                        " button.nextElementSibling.getBoundingClientRect().left"
                    ))
                    entries.locator(".close").click()
                    self.assertTrue(page.evaluate("document.body.scrollWidth <= innerWidth"))

                    monitor.store.enqueue([Entry("new", 52_000_000, "boot", "wifi", "reconnecting")])
                    with patch.object(Ollama, "embed_many", return_value=[(1, 0)]):
                        monitor.store.assign(client, monitor.minimum)
                    page.click("#search")
                    query.fill("space")
                    expect(rows).to_have_text(["Low space"])
                    page.click("#monitor")
                    queued = page.locator("#consolidation-queue button")
                    expect(queued).to_contain_text("Offline", timeout=6500)
                    expect(page.locator("#pending")).to_contain_text("1")
                    queued.click()
                    expect(page.locator("details[open] summary")).to_contain_text("Offline")
                    expect(query).to_be_hidden()
                    browser.close()
                finally:
                    server.shutdown()
                    thread.join()

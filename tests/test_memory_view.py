"""Browser integration test. Requires Playwright with Chromium."""

import tempfile
import unittest
from ipaddress import IPv4Address
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from ollama_client import Ollama, Reply
from web.server import WebServer
from web.session import WebSession


class MemoryViewTest(unittest.TestCase):
    def test_consolidation_details(self) -> None:
        try:
            from playwright.sync_api import expect, sync_playwright
        except ModuleNotFoundError:
            self.skipTest("Install Playwright and Chromium for browser tests")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Ollama, "embed", return_value=(1.0,)),
            patch.object(
                Ollama, "embed_many", side_effect=lambda xs: [(1.0,)] * len(xs)
            ),
            patch.object(
                Ollama,
                "chat",
                side_effect=[
                    Reply('{"기억":["Friday meeting","Film"]}', None),
                    Reply(
                        '{"groups":[{"source_ids":[1,2],"text":"Friday meeting"},{"source_ids":[1],"text":"Film"}]}',
                        None,
                    ),
                ],
            ),
            sync_playwright() as playwright,
        ):
            client = Ollama("http://localhost", "chat", "embed", 1)
            session = WebSession(Path(directory) / "test.db", client)
            for text in ["Monday meeting and film", "Meeting time"]:
                session.store.remember(
                    client, "user", "2026-12-22T15:00:00Z", text, entities=(text,)
                )
            session.store.save_turn("Friday instead", "Okay")
            session.store.start_conversation()
            session.thread.start()
            with WebServer(IPv4Address("127.0.0.1"), 0, session) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    browser = playwright.chromium.launch()
                    page = browser.new_page()
                    page.goto(f"http://127.0.0.1:{server.server_port}/")
                    page.click("#tab-consolidation")
                    job = page.locator(".consolidation-job").first
                    expect(job).to_contain_text("Merged #1, #2 → #1")
                    expect(job.locator("details[open]")).to_have_count(0)
                    for title, text in [
                        ("Original conversation", "Okay"),
                        ("Compact conversation", "Friday meeting"),
                        ("Consolidate memory candidates", "#2 · 1.0000 · Used"),
                        ("Save passages", "#2 was removed as a separate passage."),
                    ]:
                        job.get_by_text(title, exact=True).click()
                        expect(job.locator("details[open]")).to_contain_text(text)
                        job.get_by_text(title, exact=True).click()
                    child = next(n for n in session.store.notes() if n.text == "Film")
                    expect(job).to_contain_text(f"Split #1 → #{child.id}")
                    page.set_viewport_size({"width": 390, "height": 844})
                    job.get_by_text("Save passages", exact=True).click()
                    self.assertTrue(
                        job.evaluate("el => el.scrollWidth <= el.clientWidth")
                    )
                    browser.close()
                finally:
                    session.close()
                    server.shutdown()
                    thread.join()

    def test_passage_management(self) -> None:
        try:
            from playwright.sync_api import expect, sync_playwright
        except ModuleNotFoundError:
            self.skipTest("Install Playwright and Chromium for browser tests")

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Ollama, "embed", return_value=(1.0,)),
            sync_playwright() as playwright,
        ):
            client = Ollama("http://localhost", "chat", "embed", 1)
            session = WebSession(Path(directory) / "memory.sqlite3", client)
            for time, text in [
                ("14:59", "Tea before midnight"),
                ("15:00", "Tea at midnight"),
                ("15:10", "Coffee " + "x" * 180 + "\n\n~~~\n" + "y" * 180 + "\n~~~"),
            ]:
                session.store.remember(
                    client, "user", f"2026-12-22T{time}:00Z", text, entities=(time,)
                )
            with WebServer(IPv4Address("127.0.0.1"), 0, session) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    browser = playwright.chromium.launch()
                    page = browser.new_page(timezone_id="Asia/Seoul")
                    page.goto(f"http://127.0.0.1:{server.server_port}/")
                    expect(page.locator("#view-chat")).to_be_visible()
                    page.click("#tab-memory")
                    days = page.locator("#memory-list h3")
                    times = page.locator("#memory-list time")
                    expect(days).to_have_text(["2026-12-23", "2026-12-22"])
                    expect(times).to_have_text(["00:10", "00:00", "23:59"])
                    page.set_viewport_size({"width": 390, "height": 844})
                    self.assertTrue(
                        page.locator("#view-memory").evaluate(
                            "el => el.scrollWidth <= el.clientWidth"
                        )
                    )
                    page.fill("#memory-search", "  tEA ")
                    order = page.locator("#memory-order")
                    order.press("Enter")
                    expect(times).to_have_text(["23:59", "00:00"])
                    page.click("#tab-chat")
                    expect(page.locator("#memory-title")).to_be_hidden()
                    page.click("#tab-memory")
                    expect(times).to_have_text(["23:59", "00:00"])
                    order.press("Space")
                    expect(times).to_have_text(["00:00", "23:59"])
                    edit = page.locator(".memory-edit").first
                    edit.click()
                    page.fill("#memory-edit-text", "discard")
                    page.click("#memory-edit-cancel")
                    edit.click()
                    expect(page.locator("#memory-edit-text")).to_have_value(
                        "Tea at midnight"
                    )
                    page.fill("#memory-edit-text", "Water")
                    page.click("#memory-edit-save")
                    expect(days).to_have_text(["2026-12-22"])
                    page.once("dialog", lambda dialog: dialog.accept())
                    page.click(".memory-delete")
                    expect(page.locator("#memory-list")).to_have_text(
                        "No matching passages."
                    )
                    page.fill("#memory-search", "")
                    expect(days).to_have_text(["2026-12-23"])
                    expect(page.locator("#memory-list")).to_contain_text("Water")
                    self.assertEqual(len(session.store.memory_records()), 2)
                    page.route(
                        "**/api/memories", lambda route: route.fulfill(status=500)
                    )
                    page.click("#tab-chat")
                    page.click("#tab-memory")
                    listing = page.locator("#memory-list")
                    expect(listing).to_have_text("Unable to read the memory.")
                    page.fill("#memory-search", "Water")
                    expect(listing).to_have_text(
                        "Unable to read the memory.", timeout=500
                    )
                    browser.close()
                finally:
                    server.shutdown()
                    thread.join()

"""Browser integration test. Requires Playwright with Chromium."""

import tempfile
import unittest
from ipaddress import IPv4Address
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from ollama_client import Ollama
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
            patch("web.server.host_metrics", return_value={
                "ram_used_bytes": 2**30, "ram_total_bytes": 8 * 2**30,
                "sd_used_bytes": 45 * 2**29, "sd_total_bytes": 29 * 2**30,
                "cpu_temp_c": 34.5, "pmic_temp_c": 35.1,
            }),
            patch.object(Ollama, "embed", return_value=(1.0,)),
            patch.object(
                Ollama,
                "_request_stream",
                return_value={
                    "message": {"content": '{"summary":"Friday meeting. Film"}'}
                },
            ),
            sync_playwright() as playwright,
        ):
            client = Ollama(
                "http://localhost",
                "hf.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF:Q4_K_M",
                "embed",
                1,
            )
            session = WebSession(Path(directory) / "test.db", client)
            for text in ["Monday meeting and film", "Meeting time"]:
                session.store.remember(
                    client, "user", "2026-12-22T15:00:00Z", text, entities=(text,)
                )
            session.store.save_turn("Leave this conversation alone", "Okay")
            session.store.start_conversation()
            session.store.save_turn(
                "Friday instead",
                "Okay",
                recalled_context=[
                    {
                        "role": "system",
                        "content": "[recalled memory]\nMonday meeting and film",
                    }
                ],
            )
            session.events.append({"event": "context.selected", "turn": 7})
            session.thread.start()
            with WebServer(IPv4Address("127.0.0.1"), 0, session) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    browser = playwright.chromium.launch()
                    page = browser.new_page()
                    page.goto(f"http://127.0.0.1:{server.server_port}/")
                    header = page.locator(".hud-heading")
                    expect(header.locator("#selection")).to_have_text("#7")
                    expect(header.locator("#connection")).to_have_text("Ready")
                    chat_header = header.screenshot()
                    page.click("#tab-memory")
                    expect(header.locator("#selection")).to_be_visible()
                    self.assertTrue(header.screenshot() == chat_header, "HUD changed across tabs")
                    expect(page.locator("#tab-consolidation")).to_have_count(0)
                    queue = page.locator("#consolidation-queue")
                    expect(queue).to_contain_text("Current chat")
                    expect(queue).to_contain_text("Friday instead")
                    expect(page.locator("#memory-detail")).to_contain_text("Ready to run")
                    expect(page.locator("#memory-detail .memory-edit")).to_be_hidden()
                    expect(page.locator("#memory-detail .memory-delete")).to_be_hidden()
                    expect(page.locator("#connection")).to_have_text("Ready")
                    expect(page.locator("#model")).to_have_text("EXAONE4.0:1.2B")
                    expect(page.locator("#embedding-model")).to_have_text("embed")
                    expect(page.locator(".hud-models")).to_have_text(
                        "EXAONE4.0:1.2B embed", use_inner_text=True
                    )
                    self.assertTrue(page.locator(".hud-heading").evaluate(
                        """el => {
                            const rect = id => el.querySelector(id).getBoundingClientRect();
                            const title = rect('#inspect-heading');
                            const status = rect('#connection');
                            const chat = rect('#model');
                            const embed = rect('#embedding-model');
                            return status.left >= title.right && status.top < title.bottom
                                && chat.top >= status.bottom && embed.top >= chat.bottom;
                        }"""
                    ))
                    expect(header.locator("#host-ram")).to_have_text("1.0 / 8.0 GiB")
                    expect(header.locator("#host-sd")).to_have_text("22.5 / 29.0 GiB")
                    expect(header.locator("#host-temp")).to_have_text("34.5 °C")
                    expect(header.locator("#host-pmic")).to_have_text("35.1 °C")
                    expect(header.locator(".host-metrics meter")).to_have_count(0)
                    self.assertTrue(header.evaluate(
                        """el => {
                            const [ram, sd, cpu, pmic] = [...el.querySelectorAll('.host-metrics dd')]
                                .map(row => row.getBoundingClientRect());
                            const [used, total, sdUsed, sdTotal] = [...el.querySelectorAll('.capacity span')]
                                .map(value => value.getBoundingClientRect().right);
                            return used === sdUsed && total === sdTotal
                                && ram.left === sd.left && sd.left === cpu.left && cpu.left === pmic.left
                                && ram.bottom <= sd.top && sd.bottom <= cpu.top && cpu.bottom <= pmic.top;
                        }"""
                    ))
                    expect(page.locator("#memory-detail #consolidation-run")).to_have_text("Run now")
                    expect(page.locator("#memory-title, .saved-heading")).to_have_count(0)
                    expect(page.locator(".queue-row").first).to_have_css("border-radius", "0px")
                    page.click("#new-conversation")
                    page.click("#tab-memory")
                    rows = page.locator(".queue-row")
                    expect(rows).to_contain_text(["Waiting", "Waiting"])
                    rows.filter(has_text="Friday instead").click()
                    expect(page.locator("#consolidation-run")).to_be_enabled()
                    page.click("#consolidation-run")
                    expect(rows).to_have_count(1)
                    expect(rows).to_contain_text("Leave this conversation alone")
                    expect(page.locator(".memory-record.selected")).to_contain_text(
                        "Friday meeting. Film"
                    )
                    detail = page.locator("#memory-detail")
                    expect(detail.locator(".memory-workflow, .memory-badge")).to_have_count(0)
                    expect(detail).not_to_contain_text("Saved memory")
                    source = detail.locator("details")
                    expect(source.locator(".source-preview")).to_be_hidden()
                    source.locator("summary").click()
                    expect(source.locator(".source-preview")).to_contain_text("Friday instead")
                    expect(page.locator("#memory-detail .memory-edit")).to_be_visible()
                    expect(page.locator("#memory-detail .memory-delete")).to_be_visible()
                    expect(page.locator("#memory-detail")).not_to_contain_text("Edit memory")
                    page.click("#recent-runs")
                    job = page.locator(".consolidation-job").first
                    expect(job.locator(".consolidation-status")).to_have_text("Saved")
                    expect(job.locator(".compaction-output")).to_have_text(
                        "Friday meeting. Film"
                    )
                    for name, label, text in [
                        ("context", "Context · 1 turn", "Friday instead"),
                        ("recall", "Recall · 1 message", "Monday meeting and film"),
                    ]:
                        section = job.locator(f".compaction-{name}")
                        expect(section.locator("summary")).to_have_text(label)
                        section.locator("summary").click()
                        expect(section.get_by_text(text, exact=False)).to_be_visible()
                    expect(job.locator(".prompt-sequence-event")).not_to_have_count(0)
                    expect(job).to_contain_text("과거 대화를 회상하는 기록자다")
                    expect(job).to_contain_text("Friday meeting")
                    expect(job).to_contain_text("Film")
                    page.set_viewport_size({"width": 390, "height": 844})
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
            client = Ollama(
                "http://localhost",
                "hf.co/LiquidAI/LFM3-1.8B-GGUF:Q4_K_M",
                "hf.co/LiquidAI/LFM2.5-Embedding-350M-GGUF:Q8_0",
                1,
            )
            session = WebSession(Path(directory) / "memory.sqlite3", client)
            for time, text in [
                ("14:59", "Tea before midnight"),
                ("15:00", "Tea at midnight"),
                ("15:10", "Coffee " + "x" * 180 + "\n\n~~~\n" + "y" * 180 + "\n~~~"),
            ]:
                session.store.remember(
                    client, "user", f"2026-12-22T{time}:00Z", text, entities=(time,)
                )
            key = session.store.save_turn("Earlier trip", "Reply")
            session.store.start_conversation()
            session.store.hold_conversation(key)
            session.store.save_turn("Current trip", "Reply")
            history = session.store.load_recent_messages(3)
            with WebServer(IPv4Address("127.0.0.1"), 0, session) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    browser = playwright.chromium.launch()
                    page = browser.new_page(timezone_id="Asia/Seoul")
                    page.goto(f"http://127.0.0.1:{server.server_port}/")
                    expect(page.locator("#view-chat")).to_be_visible()
                    page.click("#tab-memory")
                    rows = page.locator(".queue-row")
                    expect(rows).to_have_count(2)
                    rows.filter(has_text="Earlier trip").click()
                    run = page.locator("#consolidation-run")
                    expect(run).to_have_accessible_name("Retry")
                    run.click()
                    expect(rows).to_contain_text(["Current chat", "Queued"])
                    rows.filter(has_text="Current trip").click()
                    page.once("dialog", lambda dialog: dialog.accept())
                    page.click("#consolidation-discard")
                    expect(rows).to_have_count(1)
                    expect(rows).to_contain_text("Earlier trip")
                    self.assertEqual(session.store.load_recent_messages(3), history)
                    days = page.locator("#memory-list h3")
                    times = page.locator("#memory-list time")
                    expect(days).to_have_text(["Dec 23, 2026", "Dec 22, 2026"])
                    expect(times).to_have_text(["00:10", "00:00", "23:59"])
                    page.set_viewport_size({"width": 390, "height": 844})
                    self.assertTrue(
                        page.locator("#view-memory").evaluate(
                            "el => el.scrollWidth <= el.clientWidth"
                        )
                    )
                    search = page.locator("#memory-search")
                    self.assertTrue(search.evaluate(
                        """el => {
                            const input = el.getBoundingClientRect();
                            const tabs = document.querySelector('.overlay').getBoundingClientRect();
                            return input.right <= tabs.left && input.top < tabs.bottom;
                        }"""
                    ))
                    expect(page.locator("#memory-list .memory-edit, #memory-list .memory-delete")).to_have_count(0)
                    card = page.locator(".memory-record").first
                    expect(card).to_have_css("border-radius", "0px")
                    card.locator("time").click()
                    expect(page.locator("#memory-dialog")).to_be_visible()
                    models = page.locator("#memory-dialog .hud-models")
                    expect(models.locator("#model")).to_have_text("LFM3:1.8B")
                    expect(models.locator("#embedding-model")).to_have_text("LFM2.5-Embedding:350M")
                    expect(models.locator("[title]")).to_have_count(0)
                    detail = page.locator("#memory-detail")
                    expect(detail).to_contain_text("Coffee")
                    expect(detail.locator("details, .memory-badge")).to_have_count(0)
                    expect(detail).not_to_contain_text("Saved memory")
                    meta = detail.locator("#record-actions .memory-meta")
                    expect(meta).to_contain_text("Dec 23, 2026 · 00:10")
                    self.assertTrue(meta.evaluate(
                        """el => {
                            const info = el.getBoundingClientRect();
                            const edit = document.querySelector('.memory-edit').getBoundingClientRect();
                            return info.right <= edit.left && info.bottom > edit.top && info.top < edit.bottom;
                        }"""
                    ))
                    expect(page.locator("#consolidation-run")).to_be_hidden()
                    page.keyboard.press("Escape")
                    expect(page.locator("#memory-dialog")).to_be_hidden()
                    search.fill("  tEA ")
                    order = page.locator("#memory-order")
                    order.press("Enter")
                    expect(times).to_have_text(["23:59", "00:00"])
                    page.click("#tab-chat")
                    expect(page.locator("#memory-search")).to_be_hidden()
                    page.click("#tab-memory")
                    expect(times).to_have_text(["23:59", "00:00"])
                    order.press("Space")
                    expect(times).to_have_text(["00:00", "23:59"])
                    card.click()
                    edit = page.locator("#memory-detail .memory-edit")
                    expect(edit).to_have_accessible_name("Edit memory passage")
                    expect(edit).to_have_text("")
                    edit.click()
                    page.fill("#memory-edit-text", "discard")
                    page.click("#memory-edit-cancel")
                    edit.click()
                    expect(page.locator("#memory-edit-text")).to_have_value(
                        "Tea at midnight"
                    )
                    page.fill("#memory-edit-text", "Water")
                    page.click("#memory-edit-save")
                    expect(days).to_have_text(["Dec 22, 2026"])
                    expect(page.locator("#memory-dialog")).to_be_hidden()
                    card.click()
                    remove = page.locator("#memory-detail .memory-delete")
                    expect(remove).to_have_accessible_name("Delete memory passage")
                    expect(remove).to_have_text("")
                    page.once("dialog", lambda dialog: dialog.accept())
                    remove.click()
                    expect(page.locator("#memory-dialog")).to_be_hidden()
                    expect(page.locator("#memory-list")).to_have_text(
                        "No matching passages."
                    )
                    page.fill("#memory-search", "")
                    expect(days).to_have_text(["Dec 23, 2026"])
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

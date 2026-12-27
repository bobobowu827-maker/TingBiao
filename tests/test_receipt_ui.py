"""E21/E22. Drive an actual dashboard against a loopback bot losing its reply."""
from contextlib import ExitStack, closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import sqlite3
import threading

import pytest
from playwright.sync_api import expect, sync_playwright
from scripts.verify_input_latency import prepare_service


@pytest.mark.skipif(not Path("/Applications/Google Chrome.app").exists(), reason="Desktop Chrome required")
def test_ack_lost_and_pinned_config_cleanup_in_browser(tmp_path):
    accepted = []
    first_received = threading.Event()
    release_reply = threading.Event()
    token, secret = secrets.token_hex(16), secrets.token_hex(20)

    class Bot(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            accepted.append(bool(self.path.endswith("/" + token) and body.get("sign")))
            if len(accepted) == 1:
                first_received.set()
                release_reply.wait(5)
                self.close_connection = True
                return  # The recipient has the message, but drops the HTTP response.
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"code":0}')

    with ExitStack() as stack:
        server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Bot))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stack.callback(server.shutdown)
        stack.callback(release_reply.set)
        target = f"http://127.0.0.1:{server.server_port}/open-apis/bot/v2/hook/{token}"
        client = prepare_service(stack, tmp_path, target, secret, None)
        p = stack.enter_context(sync_playwright())
        browser = p.chromium.launch(channel="chrome", headless=True)
        stack.callback(browser.close)
        page = browser.new_page(viewport={"width": 1150, "height": 820})
        page.set_default_timeout(8000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(str(client.base_url))
        page.click("#btn-feishu-status")
        test_button = page.locator("#btn-feishu-test")
        feedback = page.locator("#feishu-form-feedback")
        test_button.click()
        assert first_received.wait(3)
        expect(test_button).to_be_disabled()
        release_reply.set()
        expect(feedback).to_contain_text("送达待确认")
        expect(feedback).to_contain_text("不再自动重发")
        expect(test_button).to_be_enabled()
        assert accepted == [True]
        notices = client.get("/api/notifications").json()["notifications"]
        assert [(n["status"], n["attempts"]) for n in notices] == [("uncertain", 1)]
        test_button.click()
        expect(feedback).to_contain_text("测试消息发送成功")
        assert accepted == [True, True]
        db_path = tmp_path / "data" / "tingbiao.db"
        assert db_path.is_file()
        with closing(sqlite3.connect(db_path)) as reader:
            reader.execute("BEGIN")
            assert reader.execute("SELECT count(*) FROM feishu_config").fetchone()[0] == 1
            page.fill("#feishu-secret", "unsaved-test-value")
            page.click("#btn-feishu-clear")
            expect(feedback).to_contain_text("仍在清理")
            expect(page.locator("#feishu-secret")).to_have_value("")
            expect(page.locator("#diag-pending-cleanup")).to_be_visible()
            assert token not in page.content() and secret not in page.content()
        expect(page.locator("#diag-pending-cleanup")).to_be_hidden(timeout=10000)
        assert not client.get("/api/health").json()["storage"]["privacy_cleanup_pending"]
        for file in db_path.parent.glob("tingbiao.db*"):
            raw = file.read_bytes()
            assert token.encode() not in raw and secret.encode() not in raw
        assert errors == []

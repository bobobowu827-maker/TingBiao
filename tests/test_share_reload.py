"""Open, cancel and accept a real Chrome beforeunload prompt on a native audio share."""
from contextlib import ExitStack
from pathlib import Path
import secrets
import time

import pytest
from playwright.sync_api import sync_playwright
from scripts.verify_input_latency import delivery, ext, prepare_service


@pytest.mark.skipif(not Path("/Applications/Google Chrome.app").exists(), reason="Desktop Chrome required")
def test_only_the_sharing_dashboard_asks_before_reloading(tmp_path):
    sample = ext.FIXTURE_A_WAV.read_bytes()
    title = "TingbiaoGuard" + secrets.token_hex(12)
    secret = secrets.token_hex(16)
    with ExitStack() as stack:
        bot = delivery.LocalFeishuStandIn("/hook/" + secrets.token_hex(16), secret)
        url = bot.start()
        stack.callback(bot.stop)
        bot.set_input_start_mono(time.monotonic())
        client = prepare_service(stack, tmp_path, url, secret, None)
        media = ext.LocalMediaServers(sample, sample, tab_a_loop=True, source_title=title)
        stack.callback(media.stop)
        media.start()
        pw = stack.enter_context(sync_playwright())
        browser = pw.chromium.launch(
            channel="chrome", headless=True,
            args=["--disable-audio-output", "--autoplay-policy=no-user-gesture-required",
                  f"--auto-select-tab-capture-source-by-title={title}",
                  "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost"],
            ignore_default_args=ext.build_chrome_ignore_default_args(normal_background=True),
        )
        stack.callback(browser.close)
        ctx = browser.new_context()
        ctx.set_default_timeout(8000)
        source = ctx.new_page()
        source.goto(f"http://127.0.0.1:{media.port_a}/tab-a")
        source.wait_for_function("() => document.querySelector('audio').readyState>=2")
        workbench = ctx.new_page()
        workbench.goto(str(client.base_url))
        workbench.click("#mode-tab")
        workbench.click("#btn-start-tab")
        live = ext.wait_live_state(client, lambda s: s.get("duration_ms", 0) >= 300)
        assert live.get("active")
        sid = live["session_id"]
        source.evaluate("() => window.__startPlayback()")
        prompts = []

        def handle(page_name, dialog):
            prompts.append((page_name, dialog.type))
            if len(prompts) > 1:
                dialog.accept()
            else:
                dialog.dismiss()

        observer = ctx.new_page()
        observer.on("dialog", lambda dialog: handle("observer", dialog))
        observer.goto(str(client.base_url))
        observer.click("#btn-storage-status")
        observer.keyboard.press("Escape")
        observer.reload(wait_until="domcontentloaded")
        assert not prompts
        workbench.bring_to_front()
        workbench.on("dialog", lambda dialog: handle("owner", dialog))
        workbench.evaluate("() => { window.guardTest = true; setTimeout(() => location.reload(), 30) }")
        # A real browser-initiated event exercises sticky user activation, unlike
        # dispatching a synthetic cancelable Event in the window.
        for _ in range(40):
            workbench.wait_for_timeout(50)
            if prompts:
                break
        assert prompts == [("owner", "beforeunload")]
        assert workbench.evaluate("() => window.guardTest") is True
        after = ext.wait_live_state(client, lambda s: s.get("duration_ms", 0) >= 6000)
        assert after["session_id"] == sid and after["duration_ms"] >= 6000
        source.evaluate("() => window.__pausePlayback()")
        workbench.reload(wait_until="domcontentloaded")
        assert prompts == [("owner", "beforeunload")] * 2
        assert not workbench.evaluate("() => Boolean(window.guardTest)")
        detail = ext.wait_session_finalized(client, sid)
        assert detail["session"]["status"] == "completed"
        assert detail["session"]["duration_ms"] >= 6000
        assert detail["segments"]
        assert not client.get("/api/health").json()["live"]["active"]
        workbench.reload(wait_until="domcontentloaded")
        assert len(prompts) == 2

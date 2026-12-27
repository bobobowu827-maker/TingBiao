"""Tests for E09: Real headless Chrome UI verification (desktop & narrow, layout, flows, keyboard)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from playwright.sync_api import sync_playwright

from tingbiao.config import PROJECT_ROOT


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(url: str, timeout: float = 25.0) -> None:
    deadline = time.monotonic() + timeout
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        while time.monotonic() < deadline:
            try:
                r = client.get(f"{url}/api/health")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.3)
    raise RuntimeError("Server did not start in time")


@pytest.mark.skipif(
    not Path("/Applications/Google Chrome.app").exists(),
    reason="Requires local Google Chrome for real browser UI verification",
)
def test_e09_browser_ui_desktop_narrow_keywords_feishu_and_zero_overflow(tmp_path: Path):
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    data_dir = tmp_path / "ui_data"

    env = os.environ.copy()
    env["TINGBIAO_DATA_DIR"] = str(data_dir)
    env["TINGBIAO_PORT"] = str(port)
    env["NO_PROXY"] = "127.0.0.1,localhost"

    proc = subprocess.Popen(
        [sys.executable, "-m", "tingbiao", "--port", str(port), "--data-dir", str(data_dir), "--log-level", "warning"],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        _wait_ready(base_url)

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            context = browser.new_context(viewport={"width": 1280, "height": 840})
            page = context.new_page()

            console_errors: list[str] = []
            page.on("pageerror", lambda err: console_errors.append(str(err)))

            page.goto(base_url, wait_until="networkidle")

            # 1. Empty state visible, engine ready, zero fabricated transcripts
            assert "听标" in page.title()
            page.wait_for_selector("#txt-engine")
            assert "本地识别已就绪" in page.locator("#txt-engine").inner_text()
            assert "飞书：未配置" in page.locator("#txt-feishu").inner_text()
            assert page.locator("#empty-state").is_visible()

            # 2. Desktop viewport has ZERO horizontal overflow
            overflow_desktop = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
            assert overflow_desktop is False

            # 3. Add a silent keyword & a notify keyword -> verify Feishu unconfigured warning appears
            page.fill("#kw-input", "发布会")
            page.click('#kw-add-form button[type="submit"]')
            page.wait_for_selector('#kw-list .kw-term:has-text("发布会")')
            assert not page.locator("#feishu-unconfig-warn").is_visible()

            page.fill("#kw-input", "价格")
            page.check('input[name="kw-notify"][value="1"]')
            page.click('#kw-add-form button[type="submit"]')
            page.wait_for_selector('#kw-list .kw-term:has-text("价格")')
            assert page.locator("#feishu-unconfig-warn").is_visible()

            # 4. Duplicate keyword rejected with visible Chinese error message
            page.fill("#kw-input", "价 格")
            page.click('#kw-add-form button[type="submit"]')
            page.wait_for_selector("#kw-error:not(.hidden)")
            assert "等价" in page.locator("#kw-error").inner_text()

            # 5. Bilibili invalid URL keeps user input and shows actionable error
            page.fill("#bili-input", "https://example.com/bad")
            page.click("#btn-bili-resolve")
            page.wait_for_selector("#bili-room-card:not(.hidden)")
            assert page.locator("#bili-input").input_value() == "https://example.com/bad"
            assert "live.bilibili.com" in page.locator("#bili-room-card").inner_text()

            # 6. Switch to Chrome Tab Audio mode
            page.click("#mode-tab")
            assert page.locator("#panel-tab").is_visible()

            # 7. Open Settings modal, test Escape keyboard dismissal
            page.click("#btn-feishu-status")
            assert page.locator("#modal-settings").is_visible()
            page.keyboard.press("Escape")
            assert not page.locator("#modal-settings").is_visible()

            # 8. Narrow window (415px) layout has ZERO horizontal overflow & quick-nav in first fold (R3)
            page.set_viewport_size({"width": 415, "height": 840})
            page.wait_for_timeout(150)
            overflow_narrow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
            assert overflow_narrow is False
            qnav_box = page.locator("#mobile-quick-nav").bounding_box()
            assert qnav_box is not None and qnav_box["y"] + qnav_box["height"] < 840

            assert console_errors == [], f"Browser JS page errors: {console_errors}"
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

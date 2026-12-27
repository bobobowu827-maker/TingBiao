"""Standalone headless Chrome regression tests for R15 dense timeline aggregation & safe seeking.

Covers:
1. Dense 4-hour session (2,520 hits) at 1280px: width-aware non-overlapping clusters, zero heavy shadows,
   bounded Tab stops, zero data loss, concise dense guidance.
2. Safe seeking: clicking blank track when paused ONLY seeks (never auto-plays); clicking cluster opens
   detail drawer (never auto-plays); Escape closes drawer & restores focus; selecting an exact hit
   pre-rolls ~2s and highlights transcript segment (still respects no-autoplay while live recording).
3. Responsive resize to 415px narrow viewport: re-aggregates clusters cleanly with zero overlap and zero
   horizontal overflow; cluster detail drawer stays usable.
4. Sparse short session: retains original single-point `.timeline-pin` markers and exact ~2s pre-roll.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest
from playwright.sync_api import sync_playwright

from tingbiao.config import PROJECT_ROOT
from tingbiao.db import Database
from tingbiao.keywords import MatchedHit, SegmentSpan

CHROME_ARGS = [
    "--mute-audio",
    "--autoplay-policy=no-user-gesture-required",
]

WS_SPY_SCRIPT = r"""
(() => {
  const OrigWS = window.WebSocket;
  window.__tbTestWs = [];
  window.WebSocket = function(url, protocols) {
    const ws = protocols !== undefined ? new OrigWS(url, protocols) : new OrigWS(url);
    window.__tbTestWs.push({ url: String(url), ws });
    return ws;
  };
  window.WebSocket.prototype = OrigWS.prototype;
  window.WebSocket.CONNECTING = OrigWS.CONNECTING;
  window.WebSocket.OPEN = OrigWS.OPEN;
  window.WebSocket.CLOSING = OrigWS.CLOSING;
  window.WebSocket.CLOSED = OrigWS.CLOSED;
})();
"""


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


def _write_silent_wav(path: Path, seconds: int = 30) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000 * seconds, dtype="<i2").tobytes())


def _seed_r15_sessions(data_dir: Path) -> tuple[str, str]:
    recordings_dir = data_dir / "recordings"
    exports_dir = data_dir / "exports"
    recordings_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)

    db = Database(data_dir / "tingbiao.db", recordings_dir, exports_dir)
    kw_price = db.create_keyword("价格", notify=True)
    kw_launch = db.create_keyword("发布会", notify=False)

    # ------------------------------------------------------------------
    # Session A: Sparse 30s session with 3 well-spaced hits (6s, 15s, 24s)
    # ------------------------------------------------------------------
    sparse_sid = "s_20261227_r15sparse"
    sparse_wav = recordings_dir / f"{sparse_sid}.wav"
    _write_silent_wav(sparse_wav, seconds=30)
    db.create_session(
        session_id=sparse_sid,
        source_type="tab_audio",
        source_label="短时稀疏会话",
        audio_path=sparse_wav,
        status="completed",
        status_message="已完成收听并保存",
    )
    sparse_hits: list[MatchedHit] = []
    for seq, (t_ms, term, notify) in enumerate(
        [(6000, "发布会", False), (15000, "价格", True), (24000, "发布会", False)], start=1
    ):
        text = f"稀疏段落{seq}提到{term}说明"
        seg = db.add_segment(session_id=sparse_sid, seq=seq, text=text, start_ms=t_ms, end_ms=t_ms + 2500)
        seg_id = int(seg["id"])
        pos = text.index(term)
        sparse_hits.append(
            MatchedHit(
                keyword_id=int(kw_price["id"] if notify else kw_launch["id"]),
                keyword_term=term,
                notify=notify,
                start_segment_id=seg_id,
                end_segment_id=seg_id,
                start_char_idx=pos,
                end_char_idx=pos + len(term),
                audio_ms=t_ms,
                matched_text=term,
                snippet=text,
                cross_segment=False,
                spans=(SegmentSpan(segment_id=seg_id, raw_start=pos, raw_end=pos + len(term)),),
            )
        )
    db.add_hits(sparse_sid, sparse_hits)
    db.update_session(sparse_sid, status="completed", duration_ms=30_000, ended=True)

    # ------------------------------------------------------------------
    # Session B: Dense 4-hour session with 2,520 hits (starts at 10s so WAV seek pre-roll is measurable)
    # ------------------------------------------------------------------
    dense_sid = "s_20261227_r15dense"
    dense_wav = recordings_dir / f"{dense_sid}.wav"
    _write_silent_wav(dense_wav, seconds=30)
    db.create_session(
        session_id=dense_sid,
        source_type="tab_audio",
        source_label="4小时密集实录2520命中",
        audio_path=dense_wav,
        status="completed",
        status_message="已完成收听并保存",
    )

    total_hits = 2520
    duration_ms = 14_400_000  # 04:00:00
    # 252 segments x 10 distinct char offsets per segment = exact 2,520 unique hits
    dense_hits: list[MatchedHit] = []
    seg_count = 252
    text = " ".join(["价格 发布会"] * 5)
    for s_idx in range(seg_count):
        base_ms = 10_000 + int(round(s_idx * (duration_ms - 20_000) / max(1, seg_count - 1)))
        seg = db.add_segment(
            session_id=dense_sid,
            seq=s_idx + 1,
            text=text,
            start_ms=base_ms,
            end_ms=base_ms + 5000,
        )
        seg_id = int(seg["id"])
        for h_i in range(10):
            pair_idx = h_i // 2
            is_price = h_i % 2 == 0
            term = "价格" if is_price else "发布会"
            pos = pair_idx * 7 + (0 if is_price else 3)
            # First segment hits spaced at 10.0s, 11.5s, ... within 30s WAV for exact pre-roll verification
            t_ms = base_ms + h_i * 500 if s_idx > 0 else 10_000 + h_i * 1500
            dense_hits.append(
                MatchedHit(
                    keyword_id=int(kw_price["id"] if is_price else kw_launch["id"]),
                    keyword_term=term,
                    notify=is_price,
                    start_segment_id=seg_id,
                    end_segment_id=seg_id,
                    start_char_idx=pos,
                    end_char_idx=pos + len(term),
                    audio_ms=t_ms,
                    matched_text=term,
                    snippet=f"第{s_idx * 10 + h_i + 1}处：{text}",
                    cross_segment=False,
                    spans=(SegmentSpan(segment_id=seg_id, raw_start=pos, raw_end=pos + len(term)),),
                )
            )
    inserted_dense = db.add_hits(dense_sid, dense_hits)
    assert len(inserted_dense) == total_hits, f"Expected {total_hits} unique hits, inserted {len(inserted_dense)}"
    db.update_session(dense_sid, status="completed", duration_ms=duration_ms, ended=True)
    db._conn.close()
    return dense_sid, sparse_sid


@pytest.mark.skipif(
    not Path("/Applications/Google Chrome.app").exists(),
    reason="Requires local Google Chrome for headless browser regression tests",
)
def test_r15_dense_2520_sparse_resize_415px_no_autoplay_and_exact_seek(tmp_path: Path):
    """Verify R15 dense timeline aggregation (2,520 hits), sparse pins, 415px layout, no-autoplay, and exact seek."""
    data_dir = tmp_path / "r15_data"
    dense_sid, sparse_sid = _seed_r15_sessions(data_dir)

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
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
            browser = p.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
            context = browser.new_context(viewport={"width": 1280, "height": 860})
            context.add_init_script(WS_SPY_SCRIPT)
            page = context.new_page()

            page_errors: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(base_url, wait_until="networkidle")
            page.wait_for_selector("#player-card:not(.hidden)", timeout=8000)

            # Ensure dense session is selected
            page.click("#tab-history")
            page.click(f'#history-list .hist-item[data-session-id="{dense_sid}"]')
            page.wait_for_selector("#timeline-stage.is-dense", timeout=5000)

            # --------------------------------------------------------------
            # 1. Dense 2,520-hit session at 1280px: clean non-overlapping clusters, bounded Tab stops, no data loss
            # --------------------------------------------------------------
            dense_metrics = page.evaluate(
                """() => {
                    const pins = document.querySelectorAll('#timeline-markers .timeline-pin').length;
                    const clusters = Array.from(document.querySelectorAll('#timeline-markers .timeline-cluster'));
                    const rects = clusters.map(el => el.getBoundingClientRect());
                    let overlaps = 0;
                    for (let i = 1; i < rects.length; i++) {
                        if (rects[i - 1].right > rects[i].left + 0.5) overlaps++;
                    }
                    const heavyShadows = clusters.filter(el => getComputedStyle(el).boxShadow !== 'none').length;
                    const totalCount = clusters.reduce((acc, el) => acc + Number(el.dataset.hitCount || 0), 0);
                    const tabStops = Array.from(
                        document.querySelectorAll('#timeline-stage button, #timeline-track[tabindex="0"]')
                    ).filter(el => el.offsetParent !== null).length;
                    const legend = document.querySelector('#timeline-legend-text')?.innerText || '';
                    return {
                        pins,
                        clusterCount: clusters.length,
                        overlaps,
                        heavyShadows,
                        totalCount,
                        tabStops,
                        legend,
                        overflow: document.documentElement.scrollWidth > window.innerWidth,
                    };
                }"""
            )
            assert dense_metrics["pins"] == 0
            assert 6 <= dense_metrics["clusterCount"] <= 24
            assert dense_metrics["overlaps"] == 0, f"Clusters overlapped: {dense_metrics}"
            assert dense_metrics["heavyShadows"] == 0
            assert dense_metrics["totalCount"] == 2520
            assert dense_metrics["tabStops"] <= 30
            assert "2520" in dense_metrics["legend"] and "不自动播音" in dense_metrics["legend"]
            assert dense_metrics["overflow"] is False

            # --------------------------------------------------------------
            # 2. Clicking blank timeline track while paused ONLY seeks — NEVER auto-plays
            # --------------------------------------------------------------
            track_box = page.locator("#timeline-track").bounding_box()
            assert track_box is not None
            page.mouse.click(track_box["x"] + track_box["width"] * 0.4, track_box["y"] + track_box["height"] / 2)
            page.wait_for_timeout(180)
            assert page.evaluate("() => document.querySelector('#audio-el').paused") is True
            assert page.evaluate("() => document.querySelector('#audio-el').currentTime") > 0

            # Reset audio time to 0 and keep paused
            page.evaluate("() => { const a = document.querySelector('#audio-el'); a.pause(); a.currentTime = 0; }")

            # --------------------------------------------------------------
            # 3. Clicking a cluster expands detail drawer — NEVER auto-plays; Escape closes & restores focus
            # --------------------------------------------------------------
            first_cluster = page.locator("#timeline-markers .timeline-cluster").first
            first_cluster.click()
            page.wait_for_selector("#timeline-cluster-panel:not(.hidden)")
            assert page.evaluate("() => document.querySelector('#audio-el').paused") is True
            assert page.evaluate("() => document.querySelector('#audio-el').currentTime") == 0

            panel_text = page.locator("#timeline-cluster-panel").inner_text()
            assert "处命中" in panel_text
            assert "价格" in panel_text and "发布会" in panel_text
            assert page.locator("#cluster-panel-list .cluster-hit-item").count() >= 10

            # Escape closes panel and restores focus to cluster trigger
            page.keyboard.press("Escape")
            assert not page.locator("#timeline-cluster-panel").is_visible()
            assert page.evaluate("() => document.activeElement?.dataset?.clusterIdx") == "0"

            # Re-open cluster via keyboard Enter, then click the 2nd hit (11.5s -> pre-roll ~2s -> ~9.5s)
            page.keyboard.press("Enter")
            page.wait_for_selector("#timeline-cluster-panel:not(.hidden)")
            second_hit = page.locator("#cluster-panel-list .cluster-hit-item").nth(1)
            hit_ms = int(second_hit.get_attribute("data-seek-ms") or "0")
            assert hit_ms == 11500
            second_hit.click()
            page.wait_for_timeout(200)
            cur_time = page.evaluate("() => document.querySelector('#audio-el').currentTime")
            assert 8.5 <= cur_time <= 10.5, f"Expected ~2s pre-roll around 9.5s, got {cur_time}"
            page.evaluate("() => document.querySelector('#audio-el').pause()")

            # --------------------------------------------------------------
            # 4. Live recording rule preserved: start a REAL active session on backend, view dense history, click cluster hit -> MUST NOT auto-play
            # --------------------------------------------------------------
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                r_live = client.post(f"{base_url}/api/sessions/tab/start", json={"source_label": "进行中的另一场实录"})
                assert r_live.status_code == 200
                live_sid = r_live.json()["session"]["id"]

            # Wait for live state to arrive, then switch History view back to dense_sid while live_sid stays genuinely active
            page.wait_for_selector("#btn-stop-tab:not(.hidden)", timeout=8000)
            page.click("#tab-history")
            page.click(f'#history-list .hist-item[data-session-id="{dense_sid}"]')
            page.wait_for_selector("#timeline-stage.is-dense", timeout=8000)
            page.locator("#timeline-markers .timeline-cluster").first.click()
            page.wait_for_selector("#timeline-cluster-panel:not(.hidden)")

            page.locator("#cluster-panel-list .cluster-hit-item").first.click()
            page.wait_for_timeout(150)
            assert page.evaluate("() => document.querySelector('#audio-el').paused") is True

            # Cleanly stop the real live session and return to dense_sid for narrow resize check
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                r_stop = client.post(f"{base_url}/api/sessions/stop", params={"session_id": live_sid})
                assert r_stop.status_code == 200
            page.wait_for_selector("#btn-start-tab:not(.hidden)", timeout=8000)
            page.click("#tab-history")
            page.click(f'#history-list .hist-item[data-session-id="{dense_sid}"]')
            page.wait_for_selector("#timeline-stage.is-dense", timeout=8000)

            # --------------------------------------------------------------
            # 5. Resize to 415px narrow viewport: re-aggregates clusters, zero overlap, zero horizontal overflow
            # --------------------------------------------------------------
            page.set_viewport_size({"width": 415, "height": 840})
            page.wait_for_timeout(260)
            narrow_metrics = page.evaluate(
                """() => {
                    const clusters = Array.from(document.querySelectorAll('#timeline-markers .timeline-cluster'));
                    const rects = clusters.map(el => el.getBoundingClientRect());
                    let overlaps = 0;
                    for (let i = 1; i < rects.length; i++) {
                        if (rects[i - 1].right > rects[i].left + 0.5) overlaps++;
                    }
                    const totalCount = clusters.reduce((acc, el) => acc + Number(el.dataset.hitCount || 0), 0);
                    return {
                        clusterCount: clusters.length,
                        overlaps,
                        totalCount,
                        overflow: document.documentElement.scrollWidth > window.innerWidth,
                    };
                }"""
            )
            assert narrow_metrics["clusterCount"] < dense_metrics["clusterCount"]
            assert narrow_metrics["overlaps"] == 0
            assert narrow_metrics["totalCount"] == 2520
            assert narrow_metrics["overflow"] is False

            # Cluster panel opens cleanly at 415px without horizontal overflow or autoplay
            page.locator("#timeline-markers .timeline-cluster").first.click()
            page.wait_for_selector("#timeline-cluster-panel:not(.hidden)")
            assert page.evaluate("() => document.documentElement.scrollWidth > window.innerWidth") is False
            assert page.evaluate("() => document.querySelector('#audio-el').paused") is True
            page.click("#btn-close-cluster-panel")
            assert not page.locator("#timeline-cluster-panel").is_visible()

            # --------------------------------------------------------------
            # 6. Sparse short session retains original single-point `.timeline-pin` markers & safe track scrub
            # --------------------------------------------------------------
            page.set_viewport_size({"width": 1280, "height": 860})
            page.wait_for_timeout(200)
            page.click("#tab-history")
            page.click(f'#history-list .hist-item[data-session-id="{sparse_sid}"]')
            page.wait_for_selector("#timeline-markers .timeline-pin", timeout=5000)

            assert not page.locator("#timeline-stage").evaluate("el => el.classList.contains('is-dense')")
            assert page.locator("#timeline-markers .timeline-pin").count() == 3
            assert page.locator("#timeline-markers .timeline-cluster").count() == 0

            # Clicking blank area on sparse track while paused does NOT auto-play
            sparse_track = page.locator("#timeline-track").bounding_box()
            assert sparse_track is not None
            page.mouse.click(sparse_track["x"] + sparse_track["width"] * 0.35, sparse_track["y"] + sparse_track["height"] / 2)
            page.wait_for_timeout(150)
            assert page.evaluate("() => document.querySelector('#audio-el').paused") is True

            # Clicking 2nd sparse pin (15s) seeks to ~13s (~2s pre-roll)
            page.locator("#timeline-markers .timeline-pin").nth(1).click()
            page.wait_for_timeout(200)
            sparse_cur = page.evaluate("() => document.querySelector('#audio-el').currentTime")
            assert 12.0 <= sparse_cur <= 14.0, f"Expected ~13s pre-roll on sparse pin, got {sparse_cur}"
            page.evaluate("() => document.querySelector('#audio-el').pause()")

            # --------------------------------------------------------------
            # 7. Late & invalid/deleted WS events: zero uncaught errors & stale response must NEVER overwrite newer view
            # --------------------------------------------------------------
            # 7a. Inject stale state & session_finished for already-deleted sessions -> zero pageerror, keeps sparse_sid
            page.evaluate(
                """() => {
                    const evWs = [...window.__tbTestWs].reverse().find(x => x.url.includes('/ws/events'));
                    if (evWs && evWs.ws.onmessage) {
                        evWs.ws.onmessage({ data: JSON.stringify({
                            type: 'state',
                            data: { active: true, session_id: 's_deleted_ghost_01', status: 'recording', source_type: 'tab_audio', source_label: '已删除会话', duration_ms: 1000, audio_level: 0, audio_receiving: false }
                        }) });
                        evWs.ws.onmessage({ data: JSON.stringify({
                            type: 'session_finished',
                            data: { session: { id: 's_deleted_ghost_01', status: 'completed' } }
                        }) });
                        evWs.ws.onmessage({ data: JSON.stringify({
                            type: 'state',
                            data: { active: false, session_id: null, status: 'idle', source_type: null, duration_ms: 0, audio_level: 0, audio_receiving: false }
                        }) });
                    }
                }"""
            )
            page.wait_for_timeout(450)
            assert page.locator("#player-session-title").inner_text() == "短时稀疏会话"
            assert page_errors == [], f"Unexpected pageerror on invalid/deleted WS events: {page_errors}"

            # 7b. Out-of-order late detail response for dense_sid must NOT overwrite newer sparse_sid selection
            page.evaluate(
                """(targetSid) => {
                    const origFetch = window.fetch.bind(window);
                    let delayed = false;
                    window.__tbRestoreFetch = () => { window.fetch = origFetch; };
                    window.fetch = function(url, opts) {
                        if (!delayed && String(url).includes('/api/sessions/' + targetSid)) {
                            delayed = true;
                            return new Promise((resolve, reject) => {
                                setTimeout(() => origFetch(url, opts).then(resolve, reject), 300);
                            });
                        }
                        return origFetch(url, opts);
                    };
                }""",
                dense_sid,
            )
            page.click("#tab-history")
            page.click(f'#history-list .hist-item[data-session-id="{dense_sid}"]')
            page.wait_for_timeout(40)
            page.click(f'#history-list .hist-item[data-session-id="{sparse_sid}"]')
            page.wait_for_timeout(500)
            page.evaluate("() => { if (window.__tbRestoreFetch) window.__tbRestoreFetch(); }")
            assert page.locator("#player-session-title").inner_text() == "短时稀疏会话"

            assert page_errors == [], f"JS page errors: {page_errors}"
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

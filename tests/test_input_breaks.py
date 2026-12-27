"""An interruption must not join unrelated sentences or move WAV markers."""
from contextlib import ExitStack
import io
from pathlib import Path
import secrets
import time
from types import SimpleNamespace
import wave

import numpy as np
import pytest
from playwright.sync_api import expect, sync_playwright
from websockets.sync.client import connect

from scripts.verify_input_latency import delivery, ext, inputs, prepare_service
from tingbiao.asr_engine import FinalSegmentResult
from tingbiao.config import load_settings
from tingbiao.db import Database
from tingbiao.exporter import build_markers_json, build_transcript_txt
from tingbiao.feishu import FeishuNotifier
from tingbiao.keywords import ActiveKeyword, CrossSegmentMatcher
from tingbiao.session_manager import EventBroadcaster, SessionManager


@pytest.mark.parametrize("interval_ms,expected", [(0, 1), (800, 1), (10_000, 0), (120_000, 0)])
def test_contiguous_word_only(interval_ms, expected):
    matcher = CrossSegmentMatcher()
    keywords = [ActiveKeyword(1, "发布会", "发布会", True)]
    assert not matcher.match_segment(segment_id=1, raw_text="最新消息刚刚发布",
                                     start_ms=1000, end_ms=3200, keywords=keywords)
    hits = matcher.match_segment(segment_id=2, raw_text="会有很多观众提问",
                                 start_ms=3200+interval_ms, end_ms=5000+interval_ms, keywords=keywords)
    assert len(hits) == expected
    if hits:
        assert hits[0].cross_segment and hits[0].notify and hits[0].audio_ms < 3200


def test_broken_context_preserves_seen_hits():
    matcher = CrossSegmentMatcher()
    kw = ActiveKeyword(1, "价格", "价格", True)
    row = dict(segment_id=7, raw_text="价格", start_ms=0, end_ms=800, keywords=[kw])
    assert len(matcher.match_segment(**row)) == 1
    matcher.break_continuity()
    assert not matcher.match_segment(**row)


class DelayedTail:
    def __init__(self):
        self.pending = False
        self.calls = []

    def accept_pcm_int16(self, pcm):
        self.calls.append("pcm")
        if len(self.calls) == 1:
            self.pending = True
            return None, []
        return None, [FinalSegmentResult("会有新价格", 100, 200)]

    def flush_tail(self):
        self.calls.append("flush")
        if not self.pending:
            return []
        self.pending = False
        return [FinalSegmentResult("消息刚刚发布", 0, 100)]


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["reconnected", "resumed", "ended"])
async def test_queued_break_flushes_tail_in_order_without_shifting_audio(tmp_path, reason):
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    cfg.ensure_dirs()
    db = Database(cfg.db_path, cfg.recordings_dir, cfg.exports_dir)
    for word in ("发布会", "价格"):
        db.create_keyword(word, notify=True)
    decoder = DelayedTail()
    manager = SessionManager(cfg, db, SimpleNamespace(create_session_stream=lambda: decoder),
                             FeishuNotifier(db), EventBroadcaster())
    try:
        sid = (await manager.start_tab_audio_session())["id"]
        ctx = manager._active
        first = np.zeros(1600, dtype="<i2")
        await manager._enqueue_pcm_16k(ctx, first)
        if reason == "reconnected":
            ctx.status = "reconnecting"
        else:
            ctx.last_audio_wall -= 15
        if reason != "ended":
            await manager._enqueue_pcm_16k(ctx, first)
        summary = await manager.stop_active_session()
        assert summary["break_count"] == db.list_sessions()[0]["break_count"] == 1
        assert summary["duration_ms"] == (100 if reason == "ended" else 200)
        detail = db.get_session_detail(sid)
        record, = detail["input_breaks"]
        assert record["audio_ms"] == 100 and record["reason"] == reason
        assert record["interval_ms"] >= (0 if reason == "reconnected" else 15000)
        assert build_markers_json(detail)["input_breaks"][0]["reason"] == reason
        assert "音频中断记录" in build_transcript_txt(detail)
        assert detail["segments"][0]["text"] == "消息刚刚发布"
        if reason != "ended":
            assert decoder.calls == ["pcm", "flush", "pcm", "flush"]
            assert [h["keyword_term"] for h in detail["hits"]] == ["价格"]
            assert 100 <= detail["hits"][0]["audio_ms"] <= 200
            assert len(detail["notifications"]) == 1
        else:
            assert decoder.calls == ["pcm", "flush"] and not detail["hits"]
        assert db.delete_session(sid)
        assert not db._conn.execute("SELECT 1 FROM input_breaks").fetchall()
    finally:
        await manager.shutdown()
        db.close()


@pytest.mark.skipif(not Path("/Applications/Google Chrome.app").exists(), reason="Desktop Chrome required")
def test_real_packet_pause_survives_reload_and_exports_without_filling_wav(tmp_path):
    pcm, _ = inputs(2)
    blocks = [pcm[i*32000:(i+6)*32000] for i in (0, 33)]
    with ExitStack() as stack:
        secret = secrets.token_hex(24)
        receiver = delivery.LocalFeishuStandIn("/open-apis/bot/v2/hook/" + secrets.token_hex(16), secret)
        url = receiver.start()
        stack.callback(receiver.stop)
        receiver.set_input_start_mono(time.monotonic())
        client = prepare_service(stack, tmp_path, url, secret, None)
        browser = stack.enter_context(sync_playwright()).chromium.launch(channel="chrome", headless=True)
        stack.callback(browser.close)
        page = browser.new_page(viewport={"width": 734, "height": 790})
        page.set_default_timeout(8000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        origin = str(client.base_url).rstrip("/")
        sid = client.post("/api/sessions/tab/start", json={"source_label": "间隔复核"}).json()["session"]["id"]
        ws = origin.replace("http:", "ws:") + f"/ws/tab-audio?session_id={sid}&sample_rate=16000&fmt=int16"
        with connect(ws, origin=origin, proxy=None) as socket:
            page.goto(origin)
            for i, block in enumerate(blocks):
                for j in range(0, len(block), 3200):
                    socket.send(block[j:j+3200])
                if i == 0:
                    ext.wait_live_state(client, lambda live: live.get("duration_ms", 0) >= 6000)
                    expect(page.locator("#input-breaks")).to_be_hidden()
                    time.sleep(10.25)
            expect(page.locator("#input-breaks-summary")).to_contain_text("中断 1 次")
            socket.send('{"type":"stop"}')
        ext.wait_session_finalized(client, sid)
        detail = ext.wait_notifications_settled(client, sid)
        gap, = detail["input_breaks"]
        assert gap["audio_ms"] == 6000 and gap["interval_ms"] >= 10000
        assert detail["session"]["duration_ms"] == 12000
        assert [h["keyword_term"] for h in detail["hits"]] == ["发布会", "价格"]
        assert 6000 <= detail["hits"][1]["audio_ms"] < 12000
        assert len(receiver.snapshot_received()) == 2
        root = f"/api/sessions/{sid}"
        with wave.open(io.BytesIO(client.get(root + "/audio").content)) as wav:
            assert wav.readframes(wav.getnframes()) == b"".join(blocks)
        assert client.get(root + "/export/json").json()["input_breaks"][0]["audio_ms"] == 6000
        assert "音频中断记录" in client.get(root + "/export/txt").text
        page.reload()
        page.click("#input-breaks-summary")
        expect(page.locator("#input-breaks-list")).to_contain_text("00:06")
        expect(page.locator("#input-breaks-list")).to_contain_text("重新收到音频")
        assert page.locator("#input-breaks").evaluate("e => e.scrollWidth <= e.clientWidth")
        assert not errors
        assert client.delete(root).is_success
        page.reload()
        expect(page.locator("#input-breaks")).to_be_hidden()

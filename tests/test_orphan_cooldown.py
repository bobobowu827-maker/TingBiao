"""Tests for Feishu cooldown=0 persistence/delivery, orphan tab_audio watchdog, and guarded stop."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tingbiao.asr_engine import EngineStatus
from tingbiao.bilibili import BilibiliRoomInfo
from tingbiao.config import PROJECT_ROOT, load_settings
from tingbiao.db import Database
from tingbiao.extension_bridge import (
    EXTENSION_SOURCE_LABEL,
    EXTENSION_WS_PATH,
    compute_auth_client_proof,
    compute_auth_server_proof,
    compute_pair_client_proof,
    compute_pair_server_proof,
    derive_binding_token,
)
from tingbiao.feishu import FeishuNotifier
from tingbiao.keywords import CrossSegmentMatcher
from tingbiao.server import create_app
from tingbiao.session_manager import EventBroadcaster, SessionManager


class _StubASRProcessor:
    """Fast deterministic ASR processor stub that avoids loading ONNX weights in unit tests."""

    def accept_pcm_int16(self, pcm_i16: np.ndarray):
        return None, []

    def flush_tail(self):
        return []


class _StubASREngine:
    def load(self) -> EngineStatus:
        return self.status()

    def status(self) -> EngineStatus:
        return EngineStatus(
            ready=True,
            model_name="stub-model",
            model_dir=None,
            variant="fp32",
            error=None,
        )

    def create_session_stream(self) -> _StubASRProcessor:
        return _StubASRProcessor()


def _wait_until(predicate, *, timeout: float = 2.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _make_settings(tmp_path: Path, *, allow_test_webhook_loopback: bool = False):
    cfg = load_settings(
        data_dir=tmp_path / "data",
        models_dir=PROJECT_ROOT / "models",
        port=8765,
    )
    if allow_test_webhook_loopback:
        from dataclasses import replace

        cfg = replace(cfg, allow_test_webhook_loopback=True)
    return cfg


# ------------------------------------------------------------------
# 1. Feishu cooldown_sec = 0 persistence (PUT -> GET / health -> reopen) & consecutive local send
# ------------------------------------------------------------------
def test_feishu_cooldown_zero_e2e_put_get_health_and_reopen(tmp_path: Path):
    cfg = _make_settings(tmp_path)

    app1 = create_app(settings=cfg, asr_engine=_StubASREngine(), preload_model=False)
    with TestClient(app1, base_url="http://127.0.0.1:8765") as client:
        # Fresh DB defaults to 60 when no row exists
        r_init = client.get("/api/feishu/config")
        assert r_init.status_code == 200
        assert r_init.json()["feishu"]["cooldown_sec"] == 60
        assert client.get("/api/health").json()["feishu"]["cooldown_sec"] == 60

        # PUT cooldown_sec=0
        r_put = client.put("/api/feishu/config", json={"cooldown_sec": 0})
        assert r_put.status_code == 200
        assert r_put.json()["feishu"]["cooldown_sec"] == 0

        # Verify raw SQLite stores 0
        conn = sqlite3.connect(str(cfg.db_path))
        try:
            row = conn.execute("SELECT cooldown_sec FROM feishu_config WHERE id = 1").fetchone()
            assert row is not None and row[0] == 0
        finally:
            conn.close()

        # GET /api/feishu/config and /api/health both return 0
        assert client.get("/api/feishu/config").json()["feishu"]["cooldown_sec"] == 0
        assert client.get("/api/health").json()["feishu"]["cooldown_sec"] == 0

        # Partial PUT (updating secret without specifying cooldown_sec) must preserve 0
        r_put2 = client.put("/api/feishu/config", json={"secret": "local_test_secret"})
        assert r_put2.status_code == 200
        assert r_put2.json()["feishu"]["cooldown_sec"] == 0
        assert client.get("/api/feishu/config").json()["feishu"]["cooldown_sec"] == 0

    # Reopen brand-new app instance against the same SQLite DB (simulating process restart)
    app2 = create_app(settings=cfg, asr_engine=_StubASREngine(), preload_model=False)
    with TestClient(app2, base_url="http://127.0.0.1:8765") as client2:
        assert app2.state.db.get_feishu_config_raw()["cooldown_sec"] == 0
        assert client2.get("/api/feishu/config").json()["feishu"]["cooldown_sec"] == 0
        assert client2.get("/api/health").json()["feishu"]["cooldown_sec"] == 0

        # Empty string in DB should fall back to 60, whereas explicit 0 stays 0
        with app2.state.db._lock:
            app2.state.db._conn.execute("UPDATE feishu_config SET cooldown_sec = '' WHERE id = 1")
            app2.state.db._conn.commit()
        assert app2.state.db.get_feishu_config_raw()["cooldown_sec"] == 60
        assert client2.get("/api/feishu/config").json()["feishu"]["cooldown_sec"] == 60


async def test_feishu_cooldown_zero_allows_consecutive_local_notifications_same_keyword(
    tmp_path: Path,
    mock_feishu_server,
):
    cfg = _make_settings(tmp_path, allow_test_webhook_loopback=True)
    cfg.ensure_dirs()
    db = Database(cfg.db_path, cfg.recordings_dir, exports_dir=cfg.exports_dir)
    notifier = FeishuNotifier(db, allow_test_loopback=True, retry_delays_sec=(0.05,))
    await notifier.start()
    try:
        db.save_feishu_config(
            webhook_url=mock_feishu_server.url,
            secret=mock_feishu_server.secret,
            cooldown_sec=0,
        )
        assert db.get_feishu_config_raw()["cooldown_sec"] == 0

        db.create_keyword("抽奖", notify=True, enabled=True)
        active_kws = db.get_active_keywords()
        sid = "s_20261227_000001_cdzero"
        db.create_session(
            session_id=sid,
            source_type="tab_audio",
            source_label="本机冷却测试",
            audio_path=cfg.recordings_dir / f"{sid}.wav",
            status="recording",
        )

        matcher = CrossSegmentMatcher()

        # First finalized segment hits "抽奖"
        seg1 = db.add_segment(session_id=sid, seq=1, text="第一句提到了抽奖活动", start_ms=0, end_ms=1200)
        hits1 = db.add_hits(
            sid,
            matcher.match_segment(
                segment_id=int(seg1["id"]),
                raw_text=seg1["text"],
                start_ms=0,
                end_ms=1200,
                keywords=active_kws,
            ),
        )
        recs1 = await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="本机冷却测试",
            source_url=None,
            segment_text=seg1["text"],
            hits=hits1,
        )
        assert len(recs1) == 1 and recs1[0]["status"] == "pending"

        # Immediately follow with a second distinct finalized segment hitting the same keyword "抽奖"
        seg2 = db.add_segment(session_id=sid, seq=2, text="第二句紧接着又说抽奖名单", start_ms=1300, end_ms=2500)
        hits2 = db.add_hits(
            sid,
            matcher.match_segment(
                segment_id=int(seg2["id"]),
                raw_text=seg2["text"],
                start_ms=1300,
                end_ms=2500,
                keywords=active_kws,
            ),
        )
        recs2 = await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="本机冷却测试",
            source_url=None,
            segment_text=seg2["text"],
            hits=hits2,
        )
        assert len(recs2) == 1 and recs2[0]["status"] == "pending"

        await notifier.wait_idle(timeout=3.0)

        assert len(mock_feishu_server.requests) == 2
        assert all(req["sign_ok"] for req in mock_feishu_server.requests)
        notifs = db.list_notifications(session_id=sid)
        assert len(notifs) == 2
        assert all(n["status"] == "sent" for n in notifs)

        # Contrast check: switching cooldown back to 60 cools down the second hit
        db.save_feishu_config(cooldown_sec=60)
        notifier.reset_cooldowns()
        seg3 = db.add_segment(session_id=sid, seq=3, text="第三句再来一次抽奖", start_ms=3000, end_ms=4000)
        hits3 = db.add_hits(
            sid,
            matcher.match_segment(
                segment_id=int(seg3["id"]),
                raw_text=seg3["text"],
                start_ms=3000,
                end_ms=4000,
                keywords=active_kws,
            ),
        )
        await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="本机冷却测试",
            source_url=None,
            segment_text=seg3["text"],
            hits=hits3,
        )
        seg4 = db.add_segment(session_id=sid, seq=4, text="第四句立即再次抽奖", start_ms=4100, end_ms=5000)
        hits4 = db.add_hits(
            sid,
            matcher.match_segment(
                segment_id=int(seg4["id"]),
                raw_text=seg4["text"],
                start_ms=4100,
                end_ms=5000,
                keywords=active_kws,
            ),
        )
        recs4 = await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="本机冷却测试",
            source_url=None,
            segment_text=seg4["text"],
            hits=hits4,
        )
        await notifier.wait_idle(timeout=3.0)
        assert len(recs4) == 1 and recs4[0]["status"] == "cooled_down"
        assert len(mock_feishu_server.requests) == 3
    finally:
        await notifier.stop()
        db.close()


# ------------------------------------------------------------------
# 2. Orphan tab_audio attach watchdog
# ------------------------------------------------------------------
def test_orphan_tab_audio_watchdog_times_out_and_releases_session(tmp_path: Path, monkeypatch):
    assert 8.0 <= SessionManager.TAB_AUDIO_ATTACH_TIMEOUT_SEC <= 15.0
    monkeypatch.setattr(SessionManager, "TAB_AUDIO_ATTACH_TIMEOUT_SEC", 0.15)

    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, asr_engine=_StubASREngine(), preload_model=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        r_start = client.post("/api/sessions/tab/start", json={"source_label": "孤儿标签页"})
        assert r_start.status_code == 200
        sid1 = r_start.json()["session"]["id"]
        assert r_start.json()["session"]["status"] == "connecting"

        # Never open /ws/tab-audio; watchdog must fail and release the single session slot
        released = _wait_until(
            lambda: not client.get("/api/health").json()["live"]["active"],
            timeout=2.0,
        )
        assert released, "Orphan tab_audio session was not released by watchdog"

        live = client.get("/api/health").json()["live"]
        assert live["active"] is False
        assert live["status"] == "idle"
        assert live["session_id"] is None

        detail = client.get(f"/api/sessions/{sid1}").json()["session"]
        assert detail["status"] == "failed"
        assert detail["ended_at"] is not None
        assert detail["duration_ms"] == 0
        assert "超时" in detail["status_message"]

        # Slot is genuinely released: a new session can start immediately
        r_start2 = client.post("/api/sessions/tab/start", json={"source_label": "恢复后新会话"})
        assert r_start2.status_code == 200
        sid2 = r_start2.json()["session"]["id"]
        assert sid2 != sid1
        r_stop2 = client.post("/api/sessions/stop", params={"session_id": sid2})
        assert r_stop2.status_code == 200
        assert r_stop2.json()["stopped"] is True


def test_attached_tab_audio_survives_no_frames_and_digital_silence(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(SessionManager, "TAB_AUDIO_ATTACH_TIMEOUT_SEC", 0.12)

    cfg = _make_settings(tmp_path)
    host = f"127.0.0.1:{cfg.port}"
    app = create_app(settings=cfg, asr_engine=_StubASREngine(), preload_model=False)
    with TestClient(app, base_url=f"http://{host}") as client:
        r_start = client.post("/api/sessions/tab/start", json={"source_label": "静音标签页"})
        assert r_start.status_code == 200
        sid = r_start.json()["session"]["id"]

        with client.websocket_connect(
            f"/ws/tab-audio?session_id={sid}&sample_rate=16000&fmt=int16",
            headers={"Host": host, "Origin": f"http://{host}"},
        ) as ws:
            # 1) Stay attached with zero frames well past watchdog timeout
            time.sleep(0.28)
            live_before_audio = client.get("/api/health").json()["live"]
            assert live_before_audio["active"] is True
            assert live_before_audio["session_id"] == sid

            # 2) Stream pure digital silence (all zeros) well past watchdog timeout
            silence_100ms = bytes(3200)
            for _ in range(5):
                ws.send_bytes(silence_100ms)
                time.sleep(0.06)

            assert _wait_until(
                lambda: client.get("/api/health").json()["live"]["duration_ms"] >= 400,
                timeout=1.5,
            )
            live_silent = client.get("/api/health").json()["live"]
            assert live_silent["active"] is True
            assert live_silent["session_id"] == sid
            assert live_silent["status"] == "recording"
            assert live_silent["duration_ms"] >= 400

            ws.send_json({"type": "stop", "reason": "静音会话正常结束"})

        assert _wait_until(
            lambda: not client.get("/api/health").json()["live"]["active"],
            timeout=2.0,
        )
        detail = client.get(f"/api/sessions/{sid}").json()["session"]
        assert detail["status"] == "completed"


def test_tab_audio_manual_stop_before_timeout_not_overwritten_by_watchdog(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(SessionManager, "TAB_AUDIO_ATTACH_TIMEOUT_SEC", 0.2)

    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, asr_engine=_StubASREngine(), preload_model=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        sid = client.post("/api/sessions/tab/start", json={"source_label": "提前手动停"}).json()[
            "session"
        ]["id"]
        r_stop = client.post("/api/sessions/stop", params={"session_id": sid})
        assert r_stop.status_code == 200
        assert r_stop.json()["stopped"] is True
        assert r_stop.json()["session"]["status"] == "completed"

        # Wait past original watchdog deadline
        time.sleep(0.35)
        detail = client.get(f"/api/sessions/{sid}").json()["session"]
        assert detail["status"] == "completed"
        assert client.get("/api/health").json()["live"]["active"] is False


async def test_superseded_session_old_watchdog_cannot_affect_new_session(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(SessionManager, "TAB_AUDIO_ATTACH_TIMEOUT_SEC", 0.12)

    cfg = _make_settings(tmp_path)
    cfg.ensure_dirs()
    db = Database(cfg.db_path, cfg.recordings_dir, exports_dir=cfg.exports_dir)
    notifier = FeishuNotifier(db, allow_test_loopback=False)
    broadcaster = EventBroadcaster()
    mgr = SessionManager(cfg, db, _StubASREngine(), notifier, broadcaster)
    try:
        # Start session 1, capture ctx1, then stop S1 and start S2
        s1 = await mgr.start_tab_audio_session("旧会话1")
        ctx1 = mgr._active
        assert ctx1 is not None and ctx1.session_id == s1["id"]

        await mgr.stop_active_session("停止旧会话1", expected_session_id=s1["id"])

        s2 = await mgr.start_tab_audio_session("新会话2")
        ctx2 = mgr._active
        assert ctx2 is not None and ctx2.session_id == s2["id"]
        mgr.attach_tab_audio_stream(s2["id"])

        # Even if an old watchdog invocation for ctx1 fires late (and even if ctx1 were unfinalized),
        # it MUST NOT touch ctx2 because self._active is not ctx1.
        await mgr._tab_attach_watchdog(ctx1, 0.01)
        ctx1_fake_unfinalized = ctx1
        ctx1_fake_unfinalized.finalized = False
        ctx1_fake_unfinalized.stop_event.clear()
        await mgr._tab_attach_watchdog(ctx1_fake_unfinalized, 0.01)

        await asyncio.sleep(0.22)
        assert mgr._active is ctx2
        assert ctx2.finalized is False
        assert ctx2.stop_event.is_set() is False

        await mgr.stop_active_session("清理新会话2", expected_session_id=s2["id"])
    finally:
        await mgr.shutdown()
        db.close()


def test_extension_session_not_stopped_by_orphan_watchdog(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(SessionManager, "TAB_AUDIO_ATTACH_TIMEOUT_SEC", 0.12)

    cfg = _make_settings(tmp_path)
    host = f"127.0.0.1:{cfg.port}"
    app = create_app(settings=cfg, asr_engine=_StubASREngine(), preload_model=False)
    ext_id = "a" * 32
    ext_headers = {"Origin": f"chrome-extension://{ext_id}", "Host": host}

    with TestClient(app, base_url=f"http://{host}") as client:
        # 1. Pair extension via real API + WS handshake
        pair_resp = client.post(
            "/api/extension/pair-code",
            headers={"Origin": f"http://{host}", "Sec-Fetch-Site": "same-origin"},
        )
        assert pair_resp.status_code == 200
        prefix, pair_id, pair_secret = pair_resp.json()["pair_code"].split(".")
        assert prefix == "TB1"

        with client.websocket_connect(EXTENSION_WS_PATH, headers=ext_headers) as ws_pair:
            hello = ws_pair.receive_json()
            assert hello["type"] == "hello"
            assert hello["protocol"] == 1
            c_nonce = "1" * 32
            c_proof = compute_pair_client_proof(
                pair_secret,
                server_id=hello["server_id"],
                server_nonce=hello["server_nonce"],
                client_nonce=c_nonce,
                extension_id=ext_id,
                pair_id=pair_id,
            )
            ws_pair.send_json(
                {
                    "type": "pair_request",
                    "pair_id": pair_id,
                    "client_nonce": c_nonce,
                    "client_proof": c_proof,
                }
            )
            pair_ok = ws_pair.receive_json()
            assert pair_ok["type"] == "pair_ok"
            binding_id = pair_ok["binding_id"]
            expected_pair_srv = compute_pair_server_proof(
                pair_secret,
                server_id=hello["server_id"],
                binding_id=binding_id,
                extension_id=ext_id,
                server_nonce=hello["server_nonce"],
                client_nonce=c_nonce,
            )
            assert pair_ok["server_proof"] == expected_pair_srv
            token = derive_binding_token(
                pair_secret,
                server_id=hello["server_id"],
                binding_id=binding_id,
                extension_id=ext_id,
                server_nonce=hello["server_nonce"],
                client_nonce=c_nonce,
            )

        # 2. Authenticate and start extension capture session
        with client.websocket_connect(EXTENSION_WS_PATH, headers=ext_headers) as ws_cap:
            hello2 = ws_cap.receive_json()
            assert hello2["type"] == "hello"
            assert hello2["protocol"] == 1
            c_nonce2 = "2" * 32
            auth_proof = compute_auth_client_proof(
                token,
                server_id=hello2["server_id"],
                binding_id=binding_id,
                extension_id=ext_id,
                server_nonce=hello2["server_nonce"],
                client_nonce=c_nonce2,
                action="capture",
            )
            ws_cap.send_json(
                {
                    "type": "auth",
                    "action": "capture",
                    "binding_id": binding_id,
                    "client_nonce": c_nonce2,
                    "client_proof": auth_proof,
                    "sample_rate": 16000,
                    "fmt": "int16",
                }
            )
            ready = ws_cap.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["source_label"] == EXTENSION_SOURCE_LABEL
            expected_auth_srv = compute_auth_server_proof(
                token,
                server_id=hello2["server_id"],
                binding_id=binding_id,
                extension_id=ext_id,
                server_nonce=hello2["server_nonce"],
                client_nonce=c_nonce2,
                action="capture",
            )
            assert ready["server_proof"] == expected_auth_srv
            ext_sid = ready["session_id"]

            # Stay connected without frames well past watchdog timeout, then stream digital silence
            time.sleep(0.25)
            live_before_audio = client.get("/api/health").json()["live"]
            assert live_before_audio["active"] is True
            assert live_before_audio["session_id"] == ext_sid

            ws_cap.send_bytes(bytes(3200))
            assert _wait_until(
                lambda: client.get("/api/health").json()["live"]["status"] == "recording",
                timeout=1.5,
            )

            live = client.get("/api/health").json()["live"]
            assert live["active"] is True
            assert live["session_id"] == ext_sid
            assert live["status"] == "recording"

            ws_cap.send_json({"type": "stop", "reason_code": "manual"})
            ack = ws_cap.receive_json()
            while ack["type"] == "backpressure":
                ack = ws_cap.receive_json()
            assert ack["type"] == "stop_ack"

        assert _wait_until(
            lambda: not client.get("/api/health").json()["live"]["active"],
            timeout=2.0,
        )
        detail = client.get(f"/api/sessions/{ext_sid}").json()["session"]
        assert detail["status"] == "completed"


async def test_public_bilibili_session_not_stopped_by_orphan_watchdog(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(SessionManager, "TAB_AUDIO_ATTACH_TIMEOUT_SEC", 0.1)

    release_ffmpeg = asyncio.Event()

    class _SlowStdout:
        async def read(self, _n: int) -> bytes:
            await release_ffmpeg.wait()
            return b""

    class _FakeProc:
        stdout = _SlowStdout()
        returncode: int | None = None

    async def _fake_resolve(_raw_input: str, *, fetch_stream: bool = True) -> BilibiliRoomInfo:
        return BilibiliRoomInfo(
            input_room_id="123456",
            room_id="123456",
            short_id=0,
            uid=1,
            title="公开测试间",
            uname="测试主播",
            area_name="测试区",
            live_status=1,
            public_url="https://live.bilibili.com/123456",
            playable=True,
            status_text="直播中",
            next_step="可收听",
            stream_url="https://example.invalid/live.flv",
        )

    async def _fake_spawn(_stream_url: str):
        return _FakeProc()

    async def _fake_terminate(_proc: Any):
        release_ffmpeg.set()

    monkeypatch.setattr("tingbiao.session_manager.resolve_bilibili_room", _fake_resolve)
    monkeypatch.setattr("tingbiao.session_manager.spawn_ffmpeg_audio_stream", _fake_spawn)
    monkeypatch.setattr("tingbiao.session_manager.terminate_process_group", _fake_terminate)

    cfg = _make_settings(tmp_path)
    cfg.ensure_dirs()
    db = Database(cfg.db_path, cfg.recordings_dir, exports_dir=cfg.exports_dir)
    notifier = FeishuNotifier(db, allow_test_loopback=False)
    broadcaster = EventBroadcaster()
    mgr = SessionManager(cfg, db, _StubASREngine(), notifier, broadcaster)
    try:
        summary = await mgr.start_bilibili_session("123456")
        sid = summary["id"]
        assert mgr._active is not None
        assert mgr._active.source_type == "bilibili"
        assert mgr._active.attach_watchdog_task is None

        # Wait well past TAB_AUDIO_ATTACH_TIMEOUT_SEC while still connecting with no audio yet
        await asyncio.sleep(0.28)
        assert mgr._active is not None
        assert mgr._active.session_id == sid
        assert mgr._active.status == "connecting"
        assert mgr._active.finalized is False

        stopped = await mgr.stop_active_session("手动停止公开会话", expected_session_id=sid)
        assert stopped is not None
        assert stopped["status"] == "completed"
    finally:
        release_ffmpeg.set()
        await mgr.shutdown()
        db.close()


# ------------------------------------------------------------------
# 3. R11 Guarded /api/sessions/stop?session_id=... (no stale stop of next session)
# ------------------------------------------------------------------
def test_stop_endpoint_stale_session_id_does_not_stop_next_session(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, asr_engine=_StubASREngine(), preload_model=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        # Start session A
        sid_a = client.post("/api/sessions/tab/start", json={"source_label": "会话A"}).json()[
            "session"
        ]["id"]

        # Stop session A with matching session_id
        r_stop_a = client.post("/api/sessions/stop", params={"session_id": sid_a})
        assert r_stop_a.status_code == 200
        assert r_stop_a.json()["stopped"] is True
        assert r_stop_a.json()["session"]["id"] == sid_a

        # Duplicate stale stop when idle returns stopped=False
        r_stop_a_idle = client.post("/api/sessions/stop", params={"session_id": sid_a})
        assert r_stop_a_idle.status_code == 200
        assert r_stop_a_idle.json() == {"session": None, "stopped": False}

        # Start session B
        sid_b = client.post("/api/sessions/tab/start", json={"source_label": "会话B"}).json()[
            "session"
        ]["id"]
        assert sid_b != sid_a

        # Stale POST /api/sessions/stop?session_id=A MUST NOT stop B (returns 409)
        r_stale = client.post("/api/sessions/stop", params={"session_id": sid_a})
        assert r_stale.status_code == 409

        # B must remain active and untouched
        live = client.get("/api/health").json()["live"]
        assert live["active"] is True
        assert live["session_id"] == sid_b

        # Invalid session_id format returns 400 and does NOT stop B
        r_bad = client.post("/api/sessions/stop", params={"session_id": "../evil"})
        assert r_bad.status_code == 400
        assert client.get("/api/health").json()["live"]["session_id"] == sid_b

        # Matching session_id=B stops B cleanly
        r_stop_b = client.post("/api/sessions/stop", params={"session_id": sid_b})
        assert r_stop_b.status_code == 200
        assert r_stop_b.json()["stopped"] is True
        assert r_stop_b.json()["session"]["id"] == sid_b
        assert client.get("/api/health").json()["live"]["active"] is False


def test_stop_endpoint_without_session_id_remains_backward_compatible(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, asr_engine=_StubASREngine(), preload_model=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        sid = client.post("/api/sessions/tab/start", json={"source_label": "兼容老客户端"}).json()[
            "session"
        ]["id"]

        r_stop = client.post("/api/sessions/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["stopped"] is True
        assert r_stop.json()["session"]["id"] == sid

        r_stop_idle = client.post("/api/sessions/stop")
        assert r_stop_idle.status_code == 200
        assert r_stop_idle.json() == {"session": None, "stopped": False}


async def test_stop_active_session_validates_and_starts_finalize_without_intermediate_await(
    tmp_path: Path,
):
    cfg = _make_settings(tmp_path)
    cfg.ensure_dirs()
    db = Database(cfg.db_path, cfg.recordings_dir, exports_dir=cfg.exports_dir)
    notifier = FeishuNotifier(db, allow_test_loopback=False)
    broadcaster = EventBroadcaster()
    mgr = SessionManager(cfg, db, _StubASREngine(), notifier, broadcaster)
    try:
        s_a = await mgr.start_tab_audio_session("原子校验A")
        sid_a = s_a["id"]
        ctx_a = mgr._active
        assert ctx_a is not None

        # Mismatch fails synchronously on the very first step (before any await)
        mismatch_coro = mgr.stop_active_session("stale", expected_session_id="s_20261227_000000_other")
        with pytest.raises(ValueError):
            mismatch_coro.send(None)
        mismatch_coro.close()
        assert mgr._active is ctx_a
        assert ctx_a.finalized is False

        # Matching stop enters _finalize_session and locks/marks ctx_a.finalized synchronously
        # before any yield point, so a concurrent task scheduled right after sees ctx_a already
        # captured and finalized without any intermediate await window.
        captured_ctxs: list[Any] = []
        orig_finalize = mgr._finalize_session

        def _spy_finalize(ctx, **kwargs):
            captured_ctxs.append(ctx)
            return orig_finalize(ctx, **kwargs)

        mgr._finalize_session = _spy_finalize  # type: ignore[method-assign]
        probe_observations: dict[str, Any] = {}

        async def _probe() -> None:
            probe_observations["captured"] = list(captured_ctxs)
            probe_observations["finalized"] = ctx_a.finalized
            probe_observations["stop_set"] = ctx_a.stop_event.is_set()

        stop_task = asyncio.create_task(
            mgr.stop_active_session("match", expected_session_id=sid_a)
        )
        probe_task = asyncio.create_task(_probe())
        summary, _ = await asyncio.gather(stop_task, probe_task)

        assert probe_observations["captured"] == [ctx_a]
        assert probe_observations["finalized"] is True
        assert probe_observations["stop_set"] is True
        assert summary is not None and summary["id"] == sid_a
    finally:
        await mgr.shutdown()
        db.close()

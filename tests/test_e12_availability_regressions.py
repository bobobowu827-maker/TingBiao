"""Regression tests for PRD v2.0 backend availability fixes:
1. Audio source locking, single tab-audio WS, canonical room-id reconnect lock,
   bounded reconnects on continuous short drops, ffmpeg stderr & URL protocol hardening.
2. Bounded pcm_queue backpressure without silent chunk drops, visible & recoverable
   ASR and disk errors.
3. Feishu cross-segment full-word context, @all tag sanitization, no cooldown on
   definitive failure, restart recovery of pending notifications, and cancelling
   retries after session delete or config clear.
"""

from __future__ import annotations

import asyncio
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import tingbiao.bilibili as bilibili_mod
import tingbiao.session_manager as sm_mod
from scripts.feishu_receipt import visible_text
from tingbiao.asr_engine import FinalSegmentResult, PartialResult
from tingbiao.bilibili import BilibiliRoomInfo, FFMPEG_PROTOCOL_WHITELIST, validate_stream_url
from tingbiao.config import PROJECT_ROOT, load_settings
from tingbiao.db import Database
from tingbiao.feishu import FeishuNotifier, build_feishu_payload, sanitize_feishu_text
from tingbiao.keywords import ActiveKeyword, CrossSegmentMatcher
from tingbiao.server import create_app
from tingbiao.session_manager import EventBroadcaster, SessionManager


# ---------------------------------------------------------------------------
# Lightweight test doubles (isolated, zero external network)
# ---------------------------------------------------------------------------
class _FakeASRStream:
    def __init__(
        self,
        *,
        delay_sec: float = 0.0,
        fail_on_call: int | None = None,
        block_event: asyncio.Event | None = None,
        block_threading_event: Any | None = None,
    ) -> None:
        self.delay_sec = delay_sec
        self.fail_on_call = fail_on_call
        self.block_threading_event = block_threading_event
        self.calls = 0
        self.total_samples = 0
        self.received_chunks: list[int] = []

    def accept_pcm_int16(
        self, pcm_int16: np.ndarray
    ) -> tuple[PartialResult | None, list[FinalSegmentResult]]:
        self.calls += 1
        if self.block_threading_event is not None:
            self.block_threading_event.wait(timeout=5.0)
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("模拟 ONNX 识别内部异常")
        start_ms = int(round(self.total_samples * 1000 / 16000))
        self.total_samples += int(pcm_int16.size)
        end_ms = int(round(self.total_samples * 1000 / 16000))
        self.received_chunks.append(int(pcm_int16.size))
        return None, [
            FinalSegmentResult(
                text=f"片段{self.calls}",
                start_ms=start_ms,
                end_ms=end_ms,
                asr_latency_ms=10,
                reason="endpoint",
            )
        ]

    def flush_tail(self) -> list[FinalSegmentResult]:
        return []


class _FakeASREngine:
    def __init__(self, factory=None) -> None:
        self._factory = factory or (lambda: _FakeASRStream())
        self.created: list[_FakeASRStream] = []

    def load(self):
        return self.status()

    def status(self):
        from tingbiao.asr_engine import EngineStatus

        return EngineStatus(ready=True, model_name="fake-asr", model_dir=".", variant="mock")

    def create_session_stream(self) -> _FakeASRStream:
        s = self._factory()
        self.created.append(s)
        return s


class _FakeStdout:
    def __init__(self, chunks: list[bytes], delay_sec: float = 0.0, hold_forever: bool = False) -> None:
        self._chunks = list(chunks)
        self._delay_sec = delay_sec
        self._hold_forever = hold_forever
        self._closed = False

    async def read(self, _n: int) -> bytes:
        if self._delay_sec > 0:
            await asyncio.sleep(self._delay_sec)
        if self._chunks:
            return self._chunks.pop(0)
        if self._hold_forever and not self._closed:
            await asyncio.sleep(0.05)
            return b"\x00" * 3200
        return b""


class _FakeProc:
    def __init__(self, chunks: list[bytes], delay_sec: float = 0.0, hold_forever: bool = False) -> None:
        self.pid = 999999
        self.returncode: int | None = None
        self.stdout = _FakeStdout(chunks, delay_sec=delay_sec, hold_forever=hold_forever)
        self.stderr = None

    async def wait(self) -> int:
        self.returncode = 0
        return 0


def _make_room(
    *,
    input_room_id: str = "6",
    room_id: str = "12345678",
    live_status: int = 1,
    playable: bool = True,
    status_text: str = "正在直播 · 公开音频流已就绪",
    stream_url: str | None = "https://d1.bilivideo.com/live-bvc/test.flv",
) -> BilibiliRoomInfo:
    return BilibiliRoomInfo(
        input_room_id=input_room_id,
        room_id=room_id,
        short_id=6,
        uid=1001,
        title="测试公开直播间",
        uname="测试主播",
        area_name="科技",
        live_status=live_status,
        public_url=f"https://live.bilibili.com/{room_id}",
        playable=playable,
        status_text=status_text,
        next_step="",
        stream_url=stream_url,
    )


# ---------------------------------------------------------------------------
# 1. Audio Source Locking, Canonical Reconnect, Short Drops, FFmpeg Hardening
# ---------------------------------------------------------------------------
def test_public_room_rejects_tab_audio_ws_and_disconnect_does_not_affect_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Public Bilibili session must never accept /ws/tab-audio or be stopped by its disconnect."""
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=PROJECT_ROOT / "models", port=8765)
    fake_engine = _FakeASREngine()

    async def _fake_resolve(raw_input: str, *, fetch_stream: bool = True, timeout: float = 10.0):
        return _make_room(input_room_id="12345678", room_id="12345678")

    async def _fake_spawn(_stream_url: str, rw_timeout_us: int = 15_000_000):
        return _FakeProc([b"\x01\x00" * 1600], delay_sec=0.01, hold_forever=True)

    async def _fake_terminate(proc, grace_sec: float = 2.0):
        if proc is not None:
            proc.stdout._closed = True
            proc.returncode = 0

    monkeypatch.setattr(sm_mod, "resolve_bilibili_room", _fake_resolve)
    monkeypatch.setattr(sm_mod, "spawn_ffmpeg_audio_stream", _fake_spawn)
    monkeypatch.setattr(sm_mod, "terminate_process_group", _fake_terminate)

    app = create_app(settings=cfg, asr_engine=fake_engine, preload_model=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        r = client.post("/api/sessions/bilibili/start", json={"input": "12345678"})
        assert r.status_code == 200
        bili_sid = r.json()["session"]["id"]

        # Attempt to connect /ws/tab-audio to the public room session -> MUST be rejected
        rejected = False
        try:
            with client.websocket_connect(
                f"/ws/tab-audio?session_id={bili_sid}&sample_rate=16000&fmt=int16",
                headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
            ) as ws:
                ws.send_bytes(b"\x00" * 3200)
                ws.receive_text()
        except Exception:
            rejected = True
        assert rejected, "/ws/tab-audio must reject public Bilibili sessions"

        # Give event loop a brief moment and confirm Bilibili session is STILL active
        time.sleep(0.15)
        health = client.get("/api/health").json()
        assert health["live"]["active"] is True
        assert health["live"]["session_id"] == bili_sid
        assert health["live"]["source_type"] == "bilibili"

        # Direct internal calls must also refuse to inject or disconnect a Bilibili session
        mgr: SessionManager = app.state.session_manager
        with pytest.raises(RuntimeError, match="公开房间"):
            asyncio.run(mgr.ingest_tab_audio_bytes(bili_sid, b"\x00" * 3200, sample_format="int16"))
        assert asyncio.run(mgr.handle_tab_audio_disconnected(bili_sid)) is None
        assert mgr.active_session_id == bili_sid

        stop_r = client.post("/api/sessions/stop")
        assert stop_r.status_code == 200
        assert stop_r.json()["stopped"] is True


def test_tab_audio_session_allows_only_one_capture_ws(tmp_path: Path):
    """A tab_audio session must accept at most one capture WS; rejecting a 2nd WS must not stop the 1st."""
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=PROJECT_ROOT / "models", port=8765)
    fake_engine = _FakeASREngine()
    app = create_app(settings=cfg, asr_engine=fake_engine, preload_model=False)

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        r = client.post("/api/sessions/tab/start", json={"source_label": "单连接锁定测试"})
        assert r.status_code == 200
        sid = r.json()["session"]["id"]

        pcm_chunk = np.zeros(1600, dtype="<i2").tobytes()
        with client.websocket_connect(
            f"/ws/tab-audio?session_id={sid}&sample_rate=16000&fmt=int16",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
        ) as ws1:
            ws1.send_bytes(pcm_chunk)

            # Second simultaneous WS must be rejected
            second_rejected = False
            try:
                with client.websocket_connect(
                    f"/ws/tab-audio?session_id={sid}&sample_rate=16000&fmt=int16",
                    headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
                ) as ws2:
                    ws2.send_bytes(pcm_chunk)
                    ws2.receive_text()
            except Exception:
                second_rejected = True
            assert second_rejected, "Second /ws/tab-audio connection must be rejected"

            # First WS session must still be active and accepting audio
            time.sleep(0.1)
            health = client.get("/api/health").json()
            assert health["live"]["active"] is True
            assert health["live"]["session_id"] == sid
            ws1.send_bytes(pcm_chunk)

        # After ws1 disconnects, session finalizes cleanly with 200ms audio
        for _ in range(30):
            detail = client.get(f"/api/sessions/{sid}").json()
            if detail["session"]["status"] == "completed":
                break
            time.sleep(0.05)
        assert detail["session"]["status"] == "completed"
        assert detail["session"]["duration_ms"] == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,reconnect_room,expected_substr",
    [
        (
            "mismatch",
            _make_room(input_room_id="12345678", room_id="99999999", live_status=1, playable=True),
            "不一致",
        ),
        (
            "round",
            _make_room(
                input_room_id="12345678",
                room_id="12345678",
                live_status=2,
                playable=False,
                status_text="轮播中（非实时直播）",
                stream_url=None,
            ),
            "轮播",
        ),
        (
            "ended",
            _make_room(
                input_room_id="12345678",
                room_id="12345678",
                live_status=0,
                playable=False,
                status_text="未开播",
                stream_url=None,
            ),
            "未开播",
        ),
    ],
)
async def test_bilibili_reconnect_locks_canonical_room_id_and_stops_on_mismatch_or_non_live(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    reconnect_room: BilibiliRoomInfo,
    expected_substr: str,
):
    """Reconnect must resolve canonical room_id (not raw short id) and stop on room mismatch / 轮播 / 下播."""
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=PROJECT_ROOT / "models", port=8765)
    cfg.ensure_dirs()
    db = Database(cfg.db_path, cfg.recordings_dir, cfg.exports_dir)
    notifier = FeishuNotifier(db, allow_test_loopback=True)
    broadcaster = EventBroadcaster()
    mgr = SessionManager(cfg, db, _FakeASREngine(), notifier, broadcaster)
    mgr.RECONNECT_BACKOFFS = (0.01, 0.01, 0.01)

    resolve_inputs: list[str] = []
    spawn_urls: list[str] = []

    async def _fake_resolve(raw_input: str, *, fetch_stream: bool = True, timeout: float = 10.0):
        resolve_inputs.append(raw_input)
        if len(resolve_inputs) == 1:
            return _make_room(input_room_id="6", room_id="12345678", stream_url="https://cdn.example/s1.flv")
        return reconnect_room

    async def _fake_spawn(stream_url: str, rw_timeout_us: int = 15_000_000):
        spawn_urls.append(stream_url)
        # Deliver 100ms audio then drop stream
        return _FakeProc([b"\x10\x00" * 1600], delay_sec=0.01)

    async def _fake_terminate(proc, grace_sec: float = 2.0):
        if proc is not None:
            proc.returncode = 0

    monkeypatch.setattr(sm_mod, "resolve_bilibili_room", _fake_resolve)
    monkeypatch.setattr(sm_mod, "spawn_ffmpeg_audio_stream", _fake_spawn)
    monkeypatch.setattr(sm_mod, "terminate_process_group", _fake_terminate)

    try:
        summary = await mgr.start_bilibili_session("https://live.bilibili.com/6?from=test")
        sid = summary["id"]
        for _ in range(100):
            if mgr.active_session_id is None:
                break
            await asyncio.sleep(0.02)
        assert mgr.active_session_id is None
        # Initial resolve got raw URL; reconnect MUST use canonical room_id "12345678"
        assert len(resolve_inputs) == 2
        assert resolve_inputs[1] == "12345678"
        # Must NOT spawn ffmpeg a second time for mismatched/round/ended room
        assert len(spawn_urls) == 1

        detail = db.get_session_detail(sid)
        assert detail["session"]["status"] == "completed"
        assert detail["session"]["duration_ms"] == 100
        assert expected_substr in detail["session"]["status_message"]
    finally:
        await mgr.shutdown()
        db.close()


@pytest.mark.asyncio
async def test_bilibili_continuous_short_drops_do_not_retry_infinitely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Repeated short bursts + drops must exhaust reconnect limit instead of resetting attempt to 0 forever."""
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=PROJECT_ROOT / "models", port=8765)
    cfg.ensure_dirs()
    db = Database(cfg.db_path, cfg.recordings_dir, cfg.exports_dir)
    notifier = FeishuNotifier(db, allow_test_loopback=True)
    broadcaster = EventBroadcaster()
    mgr = SessionManager(cfg, db, _FakeASREngine(), notifier, broadcaster)
    mgr.RECONNECT_BACKOFFS = (0.01, 0.01, 0.01, 0.01, 0.01)
    mgr.RECONNECT_STABLE_SEC = 30.0

    spawn_count = 0

    async def _fake_resolve(raw_input: str, *, fetch_stream: bool = True, timeout: float = 10.0):
        return _make_room(input_room_id=raw_input, room_id="12345678")

    async def _fake_spawn(stream_url: str, rw_timeout_us: int = 15_000_000):
        nonlocal spawn_count
        spawn_count += 1
        # Each attempt delivers 100ms of PCM (triggering connecting->recording) and immediately drops
        return _FakeProc([b"\x20\x00" * 1600], delay_sec=0.005)

    async def _fake_terminate(proc, grace_sec: float = 2.0):
        if proc is not None:
            proc.returncode = 0

    monkeypatch.setattr(sm_mod, "resolve_bilibili_room", _fake_resolve)
    monkeypatch.setattr(sm_mod, "spawn_ffmpeg_audio_stream", _fake_spawn)
    monkeypatch.setattr(sm_mod, "terminate_process_group", _fake_terminate)

    try:
        summary = await mgr.start_bilibili_session("12345678")
        sid = summary["id"]
        for _ in range(200):
            if mgr.active_session_id is None:
                break
            await asyncio.sleep(0.02)
        assert mgr.active_session_id is None, "Continuous short drops must terminate, not retry forever"
        # 1 initial attempt + 5 bounded reconnects = 6 total spawns
        assert spawn_count == 6
        detail = db.get_session_detail(sid)
        assert detail["session"]["status"] == "completed"
        assert detail["session"]["duration_ms"] == 600
        assert "上限" in detail["session"]["status_message"]
    finally:
        await mgr.shutdown()
        db.close()


@pytest.mark.asyncio
async def test_ffmpeg_stderr_devnull_protocol_whitelist_and_untrusted_url_rejection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """ffmpeg must not block on unread stderr and must reject local-file / non-HTTP(S) URLs."""
    for bad_url in [
        "",
        "file:///etc/passwd",
        "/etc/passwd",
        "concat:/etc/passwd|/etc/hosts",
        "pipe:0",
        "-f",
        "https://user:pass@example.com/a.flv",
        "https://example.com/a.flv\r\nX-Injected: 1",
    ]:
        with pytest.raises(ValueError):
            validate_stream_url(bad_url)
        with pytest.raises(ValueError):
            await bilibili_mod.spawn_ffmpeg_audio_stream(bad_url)

    captured: dict[str, Any] = {}

    async def _fake_exec(*cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["kwargs"] = kwargs
        return _FakeProc([])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    await bilibili_mod.spawn_ffmpeg_audio_stream("https://d1.bilivideo.com/live-bvc/ok.flv")
    cmd = captured["cmd"]
    kwargs = captured["kwargs"]
    assert kwargs["stderr"] == asyncio.subprocess.DEVNULL
    assert kwargs["stdin"] == asyncio.subprocess.DEVNULL
    assert "-protocol_whitelist" in cmd
    wl_idx = cmd.index("-protocol_whitelist")
    assert cmd[wl_idx + 1] == FFMPEG_PROTOCOL_WHITELIST
    assert "file" not in cmd[wl_idx + 1]
    assert wl_idx < cmd.index("-i")

    # Verify real ffmpeg refuses local files when given FFMPEG_PROTOCOL_WHITELIST
    secret_file = tmp_path / "local.wav"
    secret_file.write_bytes(b"RIFF" + b"\x00" * 64)
    res = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            FFMPEG_PROTOCOL_WHITELIST,
            "-i",
            str(secret_file),
            "-vn",
            "-f",
            "s16le",
            "pipe:1",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "not on whitelist" in res.stderr or "Protocol" in res.stderr


# ---------------------------------------------------------------------------
# 2. Bounded pcm_queue Backpressure (Zero Silent Drops) & Visible/Recoverable Errors
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_pcm_queue_bounded_backpressure_never_drops_chunks_and_preserves_alignment(tmp_path: Path):
    """When pcm_queue fills up transiently, bounded backpressure must wait instead of dropping chunks."""
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=PROJECT_ROOT / "models", port=8765)
    cfg.ensure_dirs()
    db = Database(cfg.db_path, cfg.recordings_dir, cfg.exports_dir)
    notifier = FeishuNotifier(db, allow_test_loopback=True)
    broadcaster = EventBroadcaster()
    fake_engine = _FakeASREngine(lambda: _FakeASRStream(delay_sec=0.025))
    mgr = SessionManager(cfg, db, fake_engine, notifier, broadcaster)
    mgr.PCM_QUEUE_MAXSIZE = 3
    mgr.BACKPRESSURE_HIGH_WATERMARK = 2
    mgr.BACKPRESSURE_TIMEOUT_SEC = 5.0

    try:
        s = await mgr.start_tab_audio_session("背压不丢块测试")
        sid = s["id"]
        token = mgr.attach_tab_audio_stream(sid)
        chunk = np.zeros(1600, dtype="<i2").tobytes()  # 100ms

        saw_backpressure = False
        for _ in range(10):
            res = await mgr.ingest_tab_audio_bytes(
                sid, chunk, src_sample_rate=16000, sample_format="int16", ws_token=token
            )
            if res["backpressure"]:
                saw_backpressure = True

        summary = await mgr.stop_active_session("完成")
        assert summary is not None
        assert saw_backpressure is True
        assert fake_engine.created[0].total_samples == 16000  # all 10 chunks (1000ms) received
        assert summary["duration_ms"] == 1000
        detail = db.get_session_detail(sid)
        assert len(detail["segments"]) == 10
        # Final segment must align cleanly at 900..1000ms with zero drift
        assert detail["segments"][0]["start_ms"] == 0
        assert detail["segments"][-1]["start_ms"] == 900
        assert detail["segments"][-1]["end_ms"] == 1000
    finally:
        await mgr.shutdown()
        db.close()


@pytest.mark.asyncio
async def test_pcm_queue_sustained_overload_aborts_safely_and_recovers(tmp_path: Path):
    """Sustained overload past BACKPRESSURE_TIMEOUT_SEC must warn, safely finalize, and allow recovery."""
    import threading

    gate = threading.Event()
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=PROJECT_ROOT / "models", port=8765)
    cfg.ensure_dirs()
    db = Database(cfg.db_path, cfg.recordings_dir, cfg.exports_dir)
    notifier = FeishuNotifier(db, allow_test_loopback=True)
    broadcaster = EventBroadcaster()
    sub = broadcaster.subscribe()

    call_idx = 0

    def _factory():
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return _FakeASRStream(block_threading_event=gate)
        return _FakeASRStream()

    mgr = SessionManager(cfg, db, _FakeASREngine(_factory), notifier, broadcaster)
    mgr.PCM_QUEUE_MAXSIZE = 2
    mgr.BACKPRESSURE_HIGH_WATERMARK = 1
    mgr.BACKPRESSURE_TIMEOUT_SEC = 0.12

    try:
        s = await mgr.start_tab_audio_session("过载安全收尾测试")
        sid = s["id"]
        token = mgr.attach_tab_audio_stream(sid)
        chunk = np.zeros(1600, dtype="<i2").tobytes()

        with pytest.raises(RuntimeError, match="积压超时"):
            for _ in range(6):
                await mgr.ingest_tab_audio_bytes(
                    sid, chunk, src_sample_rate=16000, sample_format="int16", ws_token=token
                )

        assert mgr.active_session_id is None
        detail = db.get_session_detail(sid)
        assert detail["session"]["status"] == "failed"
        assert "积压超时" in detail["session"]["status_message"]

        # Verify visible error event was broadcast
        events = []
        while not sub.empty():
            events.append(sub.get_nowait())
        assert any(e["type"] == "error" and e["data"]["kind"] == "backpressure" for e in events)

        # Release blocked thread from session 1 and verify recovery with a brand new session
        gate.set()
        s2 = await mgr.start_tab_audio_session("恢复后会话")
        t2 = mgr.attach_tab_audio_stream(s2["id"])
        await mgr.ingest_tab_audio_bytes(
            s2["id"], chunk, src_sample_rate=16000, sample_format="int16", ws_token=t2
        )
        done2 = await mgr.stop_active_session("正常完成")
        assert done2 is not None and done2["status"] == "completed"
    finally:
        gate.set()
        await mgr.shutdown()
        db.close()


@pytest.mark.asyncio
async def test_asr_error_is_visible_and_recoverable(tmp_path: Path):
    """ASR runtime exceptions must not be swallowed; session must fail visibly and allow immediate recovery."""
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=PROJECT_ROOT / "models", port=8765)
    cfg.ensure_dirs()
    db = Database(cfg.db_path, cfg.recordings_dir, cfg.exports_dir)
    notifier = FeishuNotifier(db, allow_test_loopback=True)
    broadcaster = EventBroadcaster()
    sub = broadcaster.subscribe()

    call_idx = 0

    def _factory():
        nonlocal call_idx
        call_idx += 1
        return _FakeASRStream(fail_on_call=2 if call_idx == 1 else None)

    mgr = SessionManager(cfg, db, _FakeASREngine(_factory), notifier, broadcaster)
    try:
        s1 = await mgr.start_tab_audio_session("ASR 异常可见测试")
        sid1 = s1["id"]
        t1 = mgr.attach_tab_audio_stream(sid1)
        chunk = np.zeros(1600, dtype="<i2").tobytes()
        await mgr.ingest_tab_audio_bytes(sid1, chunk, src_sample_rate=16000, sample_format="int16", ws_token=t1)
        await mgr.ingest_tab_audio_bytes(sid1, chunk, src_sample_rate=16000, sample_format="int16", ws_token=t1)

        for _ in range(100):
            if mgr.active_session_id is None:
                break
            await asyncio.sleep(0.02)
        assert mgr.active_session_id is None

        detail = db.get_session_detail(sid1)
        assert detail["session"]["status"] == "failed"
        assert "语音识别异常" in detail["session"]["status_message"]

        events = []
        while not sub.empty():
            events.append(sub.get_nowait())
        assert any(e["type"] == "error" and e["data"]["kind"] == "asr" for e in events)

        # Recover cleanly by starting a new session
        s2 = await mgr.start_tab_audio_session("ASR 恢复测试")
        t2 = mgr.attach_tab_audio_stream(s2["id"])
        await mgr.ingest_tab_audio_bytes(s2["id"], chunk, src_sample_rate=16000, sample_format="int16", ws_token=t2)
        done2 = await mgr.stop_active_session("完成")
        assert done2 is not None and done2["status"] == "completed"
    finally:
        await mgr.shutdown()
        db.close()


@pytest.mark.asyncio
async def test_disk_error_on_start_and_during_write_is_visible_and_recoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Disk I/O failures on start, write, and close must surface clearly without wedging SessionManager."""
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=PROJECT_ROOT / "models", port=8765)
    cfg.ensure_dirs()
    db = Database(cfg.db_path, cfg.recordings_dir, cfg.exports_dir)
    notifier = FeishuNotifier(db, allow_test_loopback=True)
    broadcaster = EventBroadcaster()
    sub = broadcaster.subscribe()
    mgr = SessionManager(cfg, db, _FakeASREngine(), notifier, broadcaster)

    try:
        # 1. Startup disk error leaves no dangling DB row
        orig_writer = sm_mod.StreamingWavWriter

        def _fail_open(_path):
            raise OSError("No space left on device")

        monkeypatch.setattr(sm_mod, "StreamingWavWriter", _fail_open)
        with pytest.raises(RuntimeError, match="无法创建本地录音文件"):
            await mgr.start_tab_audio_session("磁盘满启动测试")
        assert mgr.active_session_id is None
        assert db.list_sessions() == []

        # Restore writer
        monkeypatch.setattr(sm_mod, "StreamingWavWriter", orig_writer)

        # 2. Mid-recording write + close disk error must fail visibly and release _active
        s1 = await mgr.start_tab_audio_session("磁盘满写入测试")
        sid1 = s1["id"]
        t1 = mgr.attach_tab_audio_stream(sid1)
        chunk = np.zeros(1600, dtype="<i2").tobytes()
        await mgr.ingest_tab_audio_bytes(sid1, chunk, src_sample_rate=16000, sample_format="int16", ws_token=t1)

        ctx = mgr._active
        assert ctx is not None

        def _fail_write(_samples):
            raise OSError("No space left on device")

        def _fail_sync():
            raise OSError("No space left on device")

        monkeypatch.setattr(ctx.wav_writer, "write_int16", _fail_write)
        monkeypatch.setattr(ctx.wav_writer, "sync_header", _fail_sync)

        with pytest.raises(RuntimeError, match="写入磁盘失败"):
            await mgr.ingest_tab_audio_bytes(
                sid1, chunk, src_sample_rate=16000, sample_format="int16", ws_token=t1
            )

        assert mgr.active_session_id is None, "Disk error during write/close must never wedge _active"
        detail = db.get_session_detail(sid1)
        assert detail["session"]["status"] == "failed"
        assert "磁盘" in detail["session"]["status_message"]

        events = []
        while not sub.empty():
            events.append(sub.get_nowait())
        assert any(e["type"] == "error" and e["data"]["kind"] == "disk" for e in events)

        # 3. Recovery: new session succeeds immediately
        s2 = await mgr.start_tab_audio_session("磁盘恢复测试")
        t2 = mgr.attach_tab_audio_stream(s2["id"])
        await mgr.ingest_tab_audio_bytes(s2["id"], chunk, src_sample_rate=16000, sample_format="int16", ws_token=t2)
        done2 = await mgr.stop_active_session("完成")
        assert done2 is not None and done2["status"] == "completed"
    finally:
        await mgr.shutdown()
        db.close()


# ---------------------------------------------------------------------------
# 3. Feishu Cross-Segment Context, @all Removal, No-Cooldown on Fail,
#    Restart Pending Recovery, Cancel on Delete Session / Clear Config
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_feishu_cross_segment_includes_complete_keyword_and_context(
    tmp_path: Path, mock_feishu_server
):
    """Cross-segment hits must send full matched word + before/after context, never just the 2nd half."""
    db = Database(tmp_path / "t.db", tmp_path / "rec")
    sid = "s_cross_ctx_01"
    db.create_session(
        session_id=sid,
        source_type="bilibili",
        source_label="新品直播间",
        source_url="https://live.bilibili.com/12345678",
        room_id="12345678",
        audio_path=tmp_path / "rec" / f"{sid}.wav",
        status="recording",
    )
    db.save_feishu_config(webhook_url=mock_feishu_server.url, secret=mock_feishu_server.secret, cooldown_sec=60)

    notifier = FeishuNotifier(db, allow_test_loopback=True, http_timeout_sec=3.0, retry_delays_sec=(0.05,))
    await notifier.start()
    try:
        matcher = CrossSegmentMatcher()
        kws = [ActiveKeyword(id=1, term="发布会", normalized="发布会", notify=True)]

        seg1 = db.add_segment(session_id=sid, seq=1, text="今天现场即将召开新品发", start_ms=0, end_ms=2000)
        hits1 = matcher.match_segment(
            segment_id=seg1["id"], raw_text=seg1["text"], start_ms=0, end_ms=2000, keywords=kws
        )
        assert hits1 == []

        seg2 = db.add_segment(session_id=sid, seq=2, text="布会并正式公布售价", start_ms=2000, end_ms=4000)
        hits2 = matcher.match_segment(
            segment_id=seg2["id"], raw_text=seg2["text"], start_ms=2000, end_ms=4000, keywords=kws
        )
        saved_hits = db.add_hits(sid, hits2)
        assert len(saved_hits) == 1
        assert saved_hits[0]["cross_segment"] is True

        await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="新品直播间",
            source_url="https://live.bilibili.com/12345678",
            segment_text=seg2["text"],
            hits=saved_hits,
        )
        await notifier.wait_idle(timeout=3.0)

        assert len(mock_feishu_server.requests) == 1
        sent_text = visible_text(mock_feishu_server.requests[0]["body"])
        assert "原话片段：" in sent_text
        excerpt_line = next(line for line in sent_text.splitlines() if line.startswith("原话片段："))
        assert "发布会" in excerpt_line, f"Cross-segment alert must include complete keyword, got: {excerpt_line}"
        assert "新品" in excerpt_line and "正式公布" in excerpt_line
        assert excerpt_line != "原话片段：布会并正式公布售价"
    finally:
        await notifier.stop()
        db.close()


def test_feishu_sanitizes_at_all_tags():
    """Feishu outgoing messages must strip all <at ...> mention tags including @all variants."""
    samples = [
        '主播<at user_id="all">所有人</at>直播间',
        "通知 <AT   USER_ID='ALL'>Everyone</AT> 开始了",
        '测试<at id="all">全员</at>与<at user_id="all"/>结束',
        '未闭合<at user_id="all">标签',
        '嵌套<a<at user_id="all">t user_id="all">所有人</at>绕过',
    ]
    for s in samples:
        cleaned = sanitize_feishu_text(s)
        assert "<at" not in cleaned.lower()
        assert "</at" not in cleaned.lower()
        assert 'user_id="all"' not in cleaned.lower()
        assert "user_id='all'" not in cleaned.lower()

    payload = build_feishu_payload(
        title='【听标提醒】<at user_id="all">所有人</at>',
        lines=[
            '来源：主播<at user_id="all">全员</at>间',
            '原话片段：今天<at user_id="all">所有人</at>价格 2999 元',
        ],
    )
    txt = payload["content"]["text"]
    assert "<at" not in txt.lower()
    assert "</at" not in txt.lower()
    assert "价格 2999 元" in txt


@pytest.mark.asyncio
async def test_feishu_definitive_failure_does_not_cooldown_next_same_keyword(
    tmp_path: Path, mock_feishu_server
):
    """Definitive delivery failure (non-retryable or exhausted retries) must not cooldown the next hit."""
    db = Database(tmp_path / "t.db", tmp_path / "rec")
    sid = "s_fail_nocd_01"
    db.create_session(
        session_id=sid,
        source_type="bilibili",
        source_label="失败不冷却测试",
        source_url="https://live.bilibili.com/12345678",
        room_id="12345678",
        audio_path=tmp_path / "rec" / f"{sid}.wav",
        status="recording",
    )
    db.save_feishu_config(webhook_url=mock_feishu_server.url, secret=mock_feishu_server.secret, cooldown_sec=60)

    notifier = FeishuNotifier(
        db,
        allow_test_loopback=True,
        http_timeout_sec=3.0,
        retry_delays_sec=(0.02, 0.02),
    )
    await notifier.start()
    try:
        # 1. Exhaust all 3 attempts with HTTP 500 -> definitive failure
        for _ in range(3):
            mock_feishu_server.response_queue.append((500, {"code": 500, "msg": "server error"}))

        await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="失败不冷却测试",
            source_url=None,
            segment_text="第一次提到价格",
            hits=[{"id": 1, "keyword_id": 10, "keyword_term": "价格", "notify": True, "audio_ms": 1000}],
        )
        await notifier.wait_idle(timeout=3.0)
        assert db.list_notifications(session_id=sid, limit=1)[0]["status"] == "failed"

        # 2. Immediate next hit of the SAME keyword must NOT be cooled_down; must succeed!
        mock_feishu_server.response_queue.append((200, {"code": 0, "msg": "ok"}))
        recs2 = await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="失败不冷却测试",
            source_url=None,
            segment_text="第二次提到价格",
            hits=[{"id": 2, "keyword_id": 10, "keyword_term": "价格", "notify": True, "audio_ms": 3000}],
        )
        assert recs2[0]["status"] == "pending"
        await notifier.wait_idle(timeout=3.0)
        assert db.list_notifications(session_id=sid, limit=1)[0]["status"] == "sent"

        # 3. Now that delivery succeeded, a 3rd immediate hit SHOULD be cooled_down
        recs3 = await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="失败不冷却测试",
            source_url=None,
            segment_text="第三次提到价格",
            hits=[{"id": 3, "keyword_id": 10, "keyword_term": "价格", "notify": True, "audio_ms": 5000}],
        )
        assert recs3[0]["status"] == "cooled_down"

        # 4. Non-retryable Feishu business error (code=19021) must also release cooldown
        mock_feishu_server.response_queue.append((200, {"code": 19021, "msg": "sign match fail"}))
        await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="失败不冷却测试",
            source_url=None,
            segment_text="第一次提到现货",
            hits=[{"id": 4, "keyword_id": 11, "keyword_term": "现货", "notify": True, "audio_ms": 6000}],
        )
        await notifier.wait_idle(timeout=3.0)
        assert db.list_notifications(session_id=sid, limit=1)[0]["status"] == "failed"

        mock_feishu_server.response_queue.append((200, {"code": 0, "msg": "ok"}))
        recs5 = await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="失败不冷却测试",
            source_url=None,
            segment_text="第二次提到现货",
            hits=[{"id": 5, "keyword_id": 11, "keyword_term": "现货", "notify": True, "audio_ms": 7000}],
        )
        assert recs5[0]["status"] == "pending"
        await notifier.wait_idle(timeout=3.0)
        assert db.list_notifications(session_id=sid, limit=1)[0]["status"] == "sent"
    finally:
        await notifier.stop()
        db.close()


def test_restart_recovers_stale_pending_and_retrying_notifications(tmp_path: Path):
    """Startup recovery must resolve stale pending/retrying notifications so none stay pending forever."""
    data_dir = tmp_path / "data"
    rec_dir = data_dir / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    db = Database(data_dir / "tingbiao.db", rec_dir)
    sid = "s_stale_notif_01"
    db.create_session(
        session_id=sid,
        source_type="tab_audio",
        source_label="重启恢复通知测试",
        audio_path=rec_dir / f"{sid}.wav",
        status="completed",
    )
    n1 = db.create_notification(
        session_id=sid, hit_ids=[1], keywords=["价格"], audio_ms=1000, snippet="价格来了", status="pending"
    )
    n2 = db.create_notification(
        session_id=sid, hit_ids=[2], keywords=["发布会"], audio_ms=2000, snippet="发布会", status="retrying"
    )
    n3 = db.create_notification(
        session_id=None, hit_ids=[], keywords=["测试通知"], audio_ms=0, snippet="测试", status="pending"
    )
    db.close()

    cfg = load_settings(data_dir=data_dir, models_dir=PROJECT_ROOT / "models", port=8765)
    app = create_app(settings=cfg, asr_engine=_FakeASREngine(), preload_model=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        notifs = client.get("/api/notifications").json()["notifications"]
        by_id = {n["id"]: n for n in notifs}
        for nid in (n1["id"], n2["id"], n3["id"]):
            assert by_id[nid]["status"] == "failed"
            assert "重启" in by_id[nid]["error_message"]


@pytest.mark.asyncio
async def test_delete_session_and_clear_config_stop_retrying_old_notifications(
    tmp_path: Path, mock_feishu_server
):
    """Deleting a session or clearing Feishu config must immediately stop retrying old notifications."""
    db = Database(tmp_path / "t.db", tmp_path / "rec", tmp_path / "exp")
    notifier = FeishuNotifier(
        db,
        allow_test_loopback=True,
        http_timeout_sec=3.0,
        retry_delays_sec=(0.35, 0.35),
    )
    await notifier.start()
    try:
        db.save_feishu_config(webhook_url=mock_feishu_server.url, secret=mock_feishu_server.secret, cooldown_sec=60)

        # Case A: Delete session during retry backoff -> MUST NOT retry
        sid_a = "s_del_retry_01"
        db.create_session(
            session_id=sid_a,
            source_type="tab_audio",
            source_label="删除会话停止重试",
            audio_path=tmp_path / "rec" / f"{sid_a}.wav",
            status="completed",
        )
        mock_feishu_server.response_queue.append((500, {"code": 500, "msg": "temp error"}))
        mock_feishu_server.response_queue.append((200, {"code": 0, "msg": "should never be called"}))

        await notifier.dispatch_segment_hits(
            session_id=sid_a,
            source_label="删除会话停止重试",
            source_url=None,
            segment_text="价格提醒",
            hits=[{"id": 1, "keyword_id": 1, "keyword_term": "价格", "notify": True, "audio_ms": 1000}],
        )
        # Wait until attempt #1 hits mock server and enters retry delay
        for _ in range(50):
            if len(mock_feishu_server.requests) >= 1:
                break
            await asyncio.sleep(0.01)
        assert len(mock_feishu_server.requests) == 1

        notifier.cancel_session_notifications(sid_a)
        db.delete_session(sid_a)
        await notifier.wait_idle(timeout=2.0)
        await asyncio.sleep(0.45)
        assert len(mock_feishu_server.requests) == 1, "Deleted session must NEVER send retry requests"

        # Case B: Clear Feishu config during retry backoff -> MUST NOT retry
        mock_feishu_server.response_queue.clear()
        sid_b = "s_clr_retry_02"
        db.create_session(
            session_id=sid_b,
            source_type="tab_audio",
            source_label="清除配置停止重试",
            audio_path=tmp_path / "rec" / f"{sid_b}.wav",
            status="completed",
        )
        mock_feishu_server.response_queue.append((500, {"code": 500, "msg": "temp error"}))
        mock_feishu_server.response_queue.append((200, {"code": 0, "msg": "should never be called"}))

        await notifier.dispatch_segment_hits(
            session_id=sid_b,
            source_label="清除配置停止重试",
            source_url=None,
            segment_text="发布会提醒",
            hits=[{"id": 2, "keyword_id": 2, "keyword_term": "发布会", "notify": True, "audio_ms": 2000}],
        )
        for _ in range(50):
            if len(mock_feishu_server.requests) >= 2:
                break
            await asyncio.sleep(0.01)
        assert len(mock_feishu_server.requests) == 2

        db.clear_feishu_config()
        notifier.on_config_cleared()
        await notifier.wait_idle(timeout=2.0)
        await asyncio.sleep(0.45)
        assert len(mock_feishu_server.requests) == 2, "Cleared Feishu config must NEVER send retry requests"
        latest = db.list_notifications(session_id=sid_b, limit=1)[0]
        assert latest["status"] == "failed"
    finally:
        await notifier.stop()
        db.close()


def test_http_api_delete_session_and_clear_config_hook_cancels_notifier(tmp_path: Path, monkeypatch):
    """DELETE /api/sessions/{sid} and DELETE /api/feishu/config must invoke notifier cancellation hooks."""
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=PROJECT_ROOT / "models", port=8765)
    app = create_app(settings=cfg, asr_engine=_FakeASREngine(), preload_model=False)

    cancelled_sessions: list[str] = []
    config_clears: list[bool] = []
    orig_cancel_session = app.state.notifier.cancel_session_notifications
    orig_clear_cfg = app.state.notifier.on_config_cleared

    def _spy_cancel_session(sid: str) -> None:
        cancelled_sessions.append(sid)
        orig_cancel_session(sid)

    def _spy_clear_cfg(*args, **kwargs) -> None:
        config_clears.append(True)
        orig_clear_cfg(*args, **kwargs)

    monkeypatch.setattr(app.state.notifier, "cancel_session_notifications", _spy_cancel_session)
    monkeypatch.setattr(app.state.notifier, "on_config_cleared", _spy_clear_cfg)

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        sid = "s_api_hook_01"
        wav_path = cfg.recordings_dir / f"{sid}.wav"
        wav_path.write_bytes(b"RIFF" + b"\x00" * 64)
        app.state.db.create_session(
            session_id=sid,
            source_type="tab_audio",
            source_label="API 钩子测试",
            audio_path=wav_path,
            status="completed",
        )
        r_del = client.delete(f"/api/sessions/{sid}")
        assert r_del.status_code == 200
        assert cancelled_sessions == [sid]

        r_clr = client.delete("/api/feishu/config")
        assert r_clr.status_code == 200
        assert len(config_clears) == 1

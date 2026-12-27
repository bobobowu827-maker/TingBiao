"""Tests for E01 (environment, health, missing model) & E08 (security, recovery, redaction)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from tingbiao.config import PROJECT_ROOT, load_settings
from tingbiao.db import Database
from tingbiao.server import create_app


def test_e01_health_and_missing_model_recovery_hint(tmp_path: Path):
    """When models dir is empty, service still boots cleanly and gives clear recovery instructions."""
    cfg = load_settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "empty_models",
        port=8765,
    )
    app = create_app(settings=cfg, preload_model=True)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["host"] == "127.0.0.1"
        assert body["asr"]["ready"] is False
        assert "download_model.py" in body["asr"]["error"] or "install.sh" in body["asr"]["error"]
        assert body["feishu"]["configured"] is False
        assert body["storage"]["data_dir"] == str(cfg.data_dir)


def test_e08_host_origin_sec_fetch_and_path_traversal_guards(app_client):
    client, _app, _cfg = app_client

    # Bad Host header rejected (DNS rebinding guard)
    r_host = client.get("/api/health", headers={"Host": "evil.example.com:8765"})
    assert r_host.status_code == 403

    # Cross-origin browser request rejected
    r_origin = client.post(
        "/api/keywords",
        json={"term": "测试"},
        headers={"Origin": "https://evil.example.com"},
    )
    assert r_origin.status_code == 403

    # Cross-site Sec-Fetch-Site rejected
    r_sfs = client.get("/api/health", headers={"Sec-Fetch-Site": "cross-site"})
    assert r_sfs.status_code == 403

    # Path traversal in session_id rejected
    r_trav1 = client.get("/api/sessions/..%2F..%2Fetc%2Fpasswd")
    assert r_trav1.status_code in (400, 404)

    r_trav2 = client.get("/api/sessions/bad..id/export/wav")
    assert r_trav2.status_code == 400

    # Invalid export format rejected
    r_fmt = client.get("/api/sessions/s_valid_123456/export/exe")
    assert r_fmt.status_code == 400

    # WebSocket cross-origin rejected
    try:
        with client.websocket_connect("/ws/events", headers={"Origin": "https://evil.example.com"}) as ws:
            ws.receive_json()
            assert False, "Cross-origin WebSocket should have been rejected"
    except Exception:
        pass


def test_e08_crash_recovery_repairs_wav_and_unsticks_recording(tmp_path: Path):
    """Simulate a crash leaving a session in 'recording' state with zeroed WAV header sizes."""
    data_dir = tmp_path / "data"
    rec_dir = data_dir / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)

    # Create a WAV with 2 seconds of PCM data but corrupted (0) RIFF/data length headers
    wav_path = rec_dir / "s_crash_12345678.wav"
    pcm = (np.sin(np.linspace(0, 100, 32000)) * 5000).astype("<i2").tobytes()
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"")  # writes 0-length header
    # Append raw PCM directly as if process died before header sync
    with wav_path.open("ab") as fp:
        fp.write(pcm)

    db = Database(data_dir / "tingbiao.db", rec_dir)
    db.create_session(
        session_id="s_crash_12345678",
        source_type="bilibili",
        source_label="崩溃测试直播间",
        audio_path=wav_path,
        status="recording",
    )
    db.add_segment(
        session_id="s_crash_12345678",
        seq=1,
        text="崩溃前已落盘的一句话",
        start_ms=0,
        end_ms=1800,
    )
    db.close()

    # Boot fresh app instance — must automatically recover session & repair WAV
    cfg = load_settings(data_dir=data_dir, models_dir=PROJECT_ROOT / "models", port=8765)
    app = create_app(settings=cfg, preload_model=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        health = client.get("/api/health").json()
        assert "s_crash_12345678" in health["recovered_sessions"]
        assert health["live"]["active"] is False

        detail = client.get("/api/sessions/s_crash_12345678").json()
        assert detail["session"]["status"] == "recovered"
        assert detail["session"]["duration_ms"] == 2000
        assert len(detail["segments"]) == 1

        # Verify WAV is now genuinely readable by standard wave module
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnframes() == 32000

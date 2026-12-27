"""Tests for E03: Chrome tab audio WebSocket ingest, 48kHz->16kHz resampling, backpressure, stop."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from tingbiao.audio_utils import resample_float32_to_16k
from tingbiao.config import PROJECT_ROOT


def test_e03_resampling_48k_to_16k_preserves_duration_and_signal():
    # 1.0 second 440Hz sine wave at 48kHz
    t = np.linspace(0.0, 1.0, 48000, endpoint=False, dtype=np.float32)
    sig_48k = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    sig_16k = resample_float32_to_16k(sig_48k, 48000, 16000)
    assert len(sig_16k) == 16000
    assert float(np.max(np.abs(sig_16k))) > 0.35


def test_e03_tab_audio_ws_48k_ingest_and_disconnect_saves_cleanly(app_client):
    client, app, _cfg = app_client
    fixture_wav = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.wav"
    assert fixture_wav.is_file(), "Run scripts/generate_test_audio.py first"

    # Add a keyword
    client.post("/api/keywords", json={"term": "发布会", "notify": False})

    # Start tab audio session
    r = client.post("/api/sessions/tab/start", json={"source_label": "Chrome 标签页 48kHz 实测"})
    assert r.status_code == 200
    sid = r.json()["session"]["id"]

    # Read first 8 seconds of Tingting audio (16kHz) and upsample to 48kHz float32 (simulating Chrome AudioWorklet)
    with wave.open(str(fixture_wav), "rb") as wf:
        pcm_16k = np.frombuffer(wf.readframes(16000 * 8), dtype="<i2").astype(np.float32) / 32768.0
    pcm_48k = np.interp(
        np.linspace(0, len(pcm_16k) - 1, len(pcm_16k) * 3),
        np.arange(len(pcm_16k)),
        pcm_16k,
    ).astype("<f4")

    # Stream 100ms chunks (4800 float32 samples) over /ws/tab-audio
    with client.websocket_connect(
        f"/ws/tab-audio?session_id={sid}&sample_rate=48000&fmt=float32",
        headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
    ) as ws:
        step = 4800
        for pos in range(0, len(pcm_48k), step):
            ws.send_bytes(pcm_48k[pos : pos + step].tobytes())
        # Simulate Chrome "Stop sharing" abrupt disconnect (without sending stop json)

    # After WS disconnect, session MUST auto-finalize cleanly and preserve WAV + transcript + hits
    import time

    detail = None
    for _ in range(50):
        detail = client.get(f"/api/sessions/{sid}").json()
        if detail["session"]["status"] == "completed":
            break
        time.sleep(0.1)
    assert detail is not None
    assert detail["session"]["status"] == "completed"
    assert 7500 <= detail["session"]["duration_ms"] <= 8500
    full_text = "".join(s["text"] for s in detail["segments"])
    assert "发布会" in full_text
    assert any(h["keyword_term"] == "发布会" for h in detail["hits"])

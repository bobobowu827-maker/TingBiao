"""Regression tests for R1, R2, R3, R4, and E11 (silent background isolation)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from tingbiao.config import PROJECT_ROOT
from tingbiao.db import Database
from tingbiao.feishu import FeishuNotifier
from tingbiao.keywords import ActiveKeyword, CrossSegmentMatcher, validate_keyword_term


def test_r1_continuous_monologue_commits_early_under_6s_without_dropping_words(shared_asr_engine):
    """R1: 16s+ continuous speech with zero pauses must finalize early keywords within 6s."""
    wav_path = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.wav"
    manifest_path = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with wave.open(str(wav_path), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")

    # Concatenate all speech items back-to-back with ZERO silence (~25s continuous speech)
    slices = [
        pcm[int(it["start_ms"] * 16) : int(it["end_ms"] * 16)]
        for it in manifest["items"]
        if it["type"] == "speech"
    ]
    continuous = np.concatenate(slices)

    proc = shared_asr_engine.create_session_stream()
    kws = []
    for idx, term in enumerate(["发布会", "价格", "优惠码"], start=1):
        d, n = validate_keyword_term(term)
        kws.append(ActiveKeyword(id=idx, term=d, normalized=n, notify=True))
    matcher = CrossSegmentMatcher()

    first_fabuhui_commit_audio_ms = None
    first_fabuhui_spoken_ms = None
    all_finals = []
    all_hits = []
    seg_id = 0

    for pos in range(0, len(continuous), 1600):
        _p, finals = proc.accept_pcm_int16(continuous[pos : pos + 1600])
        for f in finals:
            seg_id += 1
            all_finals.append(f)
            hits = matcher.match_segment(
                segment_id=seg_id,
                raw_text=f.text,
                start_ms=f.start_ms,
                end_ms=f.end_ms,
                keywords=kws,
                token_timestamps_ms=f.token_timestamps_ms,
            )
            all_hits.extend(hits)
            for h in hits:
                if h.keyword_term == "发布会" and first_fabuhui_commit_audio_ms is None:
                    first_fabuhui_commit_audio_ms = proc.current_audio_ms
                    first_fabuhui_spoken_ms = h.audio_ms

    for f in proc.flush_tail():
        seg_id += 1
        all_finals.append(f)
        all_hits.extend(
            matcher.match_segment(
                segment_id=seg_id,
                raw_text=f.text,
                start_ms=f.start_ms,
                end_ms=f.end_ms,
                keywords=kws,
                token_timestamps_ms=f.token_timestamps_ms,
            )
        )

    assert len(all_finals) >= 3, "Continuous speech must incrementally commit multiple segments"
    assert first_fabuhui_commit_audio_ms is not None and first_fabuhui_spoken_ms is not None
    commit_lag_ms = first_fabuhui_commit_audio_ms - first_fabuhui_spoken_ms
    assert commit_lag_ms <= 6000, f"Continuous speech finalization lag too high: {commit_lag_ms}ms"
    combined = "".join(f.text for f in all_finals)
    assert "发布会" in combined and "价格" in combined and "优惠码" in combined


@pytest.mark.asyncio
async def test_r2_webhook_never_appears_in_logs(tmp_path: Path, mock_feishu_server, caplog):
    """R2: Neither official nor test webhook URLs or secrets may appear in logs."""
    db = Database(tmp_path / "t.db", tmp_path / "rec", tmp_path / "exp")
    db.save_feishu_config(webhook_url=mock_feishu_server.url, secret=mock_feishu_server.secret, cooldown_sec=60)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    notifier = FeishuNotifier(db, allow_test_loopback=True, http_timeout_sec=3.0)
    await notifier.start()
    try:
        with caplog.at_level(logging.INFO):
            rec = await notifier.send_test_message()
            assert rec["status"] == "sent"
        log_blob = "\n".join(r.getMessage() for r in caplog.records)
        assert mock_feishu_server.url not in log_blob
        assert mock_feishu_server.secret not in log_blob
    finally:
        await notifier.stop()
        db.close()


def test_r2_delete_session_cleans_exports_and_supports_206_range(app_client):
    """R2 + E06: Deleting session removes exported WAV/JSON/TXT/SRT/ZIP directory; Range returns 206."""
    client, app, cfg = app_client
    db = app.state.db
    sid = "s_r2_delete_clean"
    wav_path = cfg.recordings_dir / f"{sid}.wav"

    # Write 2s valid WAV
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(32000, dtype="<i2").tobytes())

    db.create_session(
        session_id=sid,
        source_type="bilibili",
        source_label="清理回归测试",
        audio_path=wav_path,
        status="completed",
    )
    db.update_session(sid, duration_ms=2000)
    db.add_segment(session_id=sid, seq=1, text="测试导出清理", start_ms=0, end_ms=1500)

    # HTTP Range request on audio returns 206 Partial Content
    r_range = client.get(f"/api/sessions/{sid}/audio", headers={"Range": "bytes=0-1023"})
    assert r_range.status_code == 206
    assert len(r_range.content) == 1024

    # Trigger exports so internal exports/<sid>/ directory is populated
    assert client.get(f"/api/sessions/{sid}/export/wav").status_code == 200
    assert client.get(f"/api/sessions/{sid}/export/zip").status_code == 200
    export_dir = cfg.exports_dir / sid
    assert export_dir.is_dir() and any(export_dir.iterdir())

    # Delete session -> BOTH recording WAV AND internal exports/<sid>/ MUST be gone
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert not wav_path.exists()
    assert not export_dir.exists()


def test_r4_stop_script_refuses_to_kill_stale_unrelated_pid(tmp_path: Path):
    """R4: Stale PID file pointing to an unrelated running process must NOT be killed."""
    # Spawn a harmless unrelated sleep process
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        runtime_dir = tmp_path / ".runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        port = 19876
        pid_file = runtime_dir / f"tingbiao_{port}.pid"
        pid_file.write_text(str(sleeper.pid), encoding="utf-8")

        env = os.environ.copy()
        env["TINGBIAO_PORT"] = str(port)
        env["TINGBIAO_DATA_DIR"] = str(tmp_path)
        res = subprocess.run(
            [str(PROJECT_ROOT / "scripts" / "stop.sh")],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        # Unrelated process MUST still be alive and stale PID file MUST be cleaned up
        assert sleeper.poll() is None, "stop.sh must NOT kill an unrelated process PID"
        assert not pid_file.exists(), "Stale PID file should be removed safely"
        assert "拒绝误杀" in res.stdout or "其他进程" in res.stdout
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)

"""Tests for E06: Audio timeline, embedded WAV RIFF cue/labl markers, JSON/TXT/SRT/ZIP exports, delete."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from tingbiao.audio_utils import StreamingWavWriter, parse_wav_cue_markers
from tingbiao.keywords import ActiveKeyword, CrossSegmentMatcher


def test_e06_portable_exports_and_embedded_wav_markers(app_client, tmp_path: Path):
    client, app, cfg = app_client
    db = app.state.db

    sid = "s_export_verify_01"
    wav_path = cfg.recordings_dir / f"{sid}.wav"
    writer = StreamingWavWriter(wav_path)
    # Write 5.0 seconds of deterministic 16kHz PCM
    t = np.linspace(0, 5.0, 80000, endpoint=False)
    tone = (np.sin(2 * np.pi * 440.0 * t) * 6000).astype(np.int16)
    writer.write_int16(tone)
    dur_ms = writer.close()
    assert dur_ms == 5000

    db.create_session(
        session_id=sid,
        source_type="bilibili",
        source_label="导出核验测试间",
        source_url="https://live.bilibili.com/12345678",
        room_id="12345678",
        audio_path=wav_path,
        status="completed",
    )
    db.update_session(sid, duration_ms=dur_ms)
    seg = db.add_segment(
        session_id=sid,
        seq=1,
        text="今天发布会公布了最新价格方案",
        start_ms=1000,
        end_ms=4200,
    )
    matcher = CrossSegmentMatcher()
    kws = [
        ActiveKeyword(id=1, term="发布会", normalized="发布会", notify=True),
        ActiveKeyword(id=2, term="价格", normalized="价格", notify=False),
    ]
    hits = matcher.match_segment(
        segment_id=seg["id"],
        raw_text=seg["text"],
        start_ms=1000,
        end_ms=4200,
        keywords=kws,
    )
    db.add_hits(sid, hits)

    # 1. Audio playback endpoint
    r_audio = client.get(f"/api/sessions/{sid}/audio")
    assert r_audio.status_code == 200
    assert r_audio.headers["content-type"] == "audio/wav"

    # 2. Marked WAV export & independent RIFF cue/labl verification
    r_wav = client.get(f"/api/sessions/{sid}/export/wav")
    assert r_wav.status_code == 200
    exp_wav = tmp_path / "exported_marked.wav"
    exp_wav.write_bytes(r_wav.content)
    sr, parsed_dur_ms, markers = parse_wav_cue_markers(exp_wav)
    assert sr == 16000
    assert parsed_dur_ms == 5000
    assert len(markers) == 2
    assert "[发布会]" in markers[0].label
    assert "[价格]" in markers[1].label
    assert 1000 <= markers[0].sample_offset * 1000 / sr <= 4200
    assert markers[0].sample_offset < markers[1].sample_offset

    # 3. JSON export
    r_json = client.get(f"/api/sessions/{sid}/export/json")
    assert r_json.status_code == 200
    jdata = json.loads(r_json.content.decode("utf-8"))
    assert jdata["schema_version"] == "tingbiao.export.v1"
    assert len(jdata["markers"]) == 2
    assert len(jdata["segments"]) == 1

    # 4. TXT & SRT exports
    r_txt = client.get(f"/api/sessions/{sid}/export/txt")
    assert r_txt.status_code == 200
    assert "发布会" in r_txt.text and "价格" in r_txt.text

    r_srt = client.get(f"/api/sessions/{sid}/export/srt")
    assert r_srt.status_code == 200
    assert "00:00:01,000 --> 00:00:04,200" in r_srt.text

    # 5. ZIP portable bundle
    r_zip = client.get(f"/api/sessions/{sid}/export/zip")
    assert r_zip.status_code == 200
    zpath = tmp_path / "bundle.zip"
    zpath.write_bytes(r_zip.content)
    with zipfile.ZipFile(zpath, "r") as zf:
        names = zf.namelist()
        assert any(n.endswith("_marked.wav") for n in names)
        assert any(n.endswith("_markers.json") for n in names)
        assert any(n.endswith(".txt") for n in names)
        assert any(n.endswith(".srt") for n in names)

    # 6. Delete removes DB record and recording file on disk
    r_del = client.delete(f"/api/sessions/{sid}")
    assert r_del.status_code == 200
    assert not wav_path.exists()
    assert client.get(f"/api/sessions/{sid}").status_code == 404

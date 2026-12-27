"""Privacy, retention, permissions, symlink-safety, and chunked export regression tests."""

from __future__ import annotations

import asyncio
import logging
import os
import stat
import time
import tracemalloc
import wave
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tingbiao.audio_utils import (
    StreamingWavWriter,
    WavCueMarker,
    parse_wav_cue_markers,
    write_wav_with_cue_markers,
)
from tingbiao.config import PROJECT_ROOT, load_settings
from tingbiao.db import Database
from tingbiao.exporter import export_session_file
from tingbiao.keywords import ActiveKeyword, CrossSegmentMatcher
from tingbiao.security import (
    NOISY_HTTP_LOGGERS,
    configure_secure_logging,
    redact_secrets,
    register_sensitive_value,
    write_private_text,
)
from tingbiao.server import create_app


def _make_wav_file(path: Path, duration_sec: float = 2.0) -> int:
    writer = StreamingWavWriter(path)
    total_samples = int(round(16000 * duration_sec))
    chunk = 16000
    written = 0
    while written < total_samples:
        n = min(chunk, total_samples - written)
        t = np.linspace(written / 16000.0, (written + n) / 16000.0, n, endpoint=False)
        samples = (np.sin(2 * np.pi * 440.0 * t) * 5000).astype(np.int16)
        writer.write_int16(samples)
        written += n
    return writer.close()


def _seed_session_with_hit(
    db: Database,
    recordings_dir: Path,
    session_id: str,
    *,
    duration_sec: float = 2.0,
    audio_path_override: Path | None = None,
) -> Path:
    wav_path = audio_path_override or (recordings_dir / f"{session_id}.wav")
    if audio_path_override is None:
        dur_ms = _make_wav_file(wav_path, duration_sec=duration_sec)
    else:
        dur_ms = int(round(duration_sec * 1000))

    db.create_session(
        session_id=session_id,
        source_type="tab_audio",
        source_label=f"测试会话 {session_id}",
        audio_path=wav_path,
        status="completed",
    )
    db.update_session(session_id, duration_ms=dur_ms)
    seg = db.add_segment(
        session_id=session_id,
        seq=1,
        text="今天发布会正式公布了新价格",
        start_ms=200,
        end_ms=1800,
    )
    matcher = CrossSegmentMatcher()
    kws = [
        ActiveKeyword(id=1, term="发布会", normalized="发布会", notify=True),
        ActiveKeyword(id=2, term="价格", normalized="价格", notify=True),
    ]
    hits = matcher.match_segment(
        segment_id=seg["id"],
        raw_text=seg["text"],
        start_ms=200,
        end_ms=1800,
        keywords=kws,
    )
    saved_hits = db.add_hits(session_id, hits)
    db.create_notification(
        session_id=session_id,
        hit_ids=[saved_hits[0]["id"]],
        keywords=["发布会"],
        audio_ms=saved_hits[0]["audio_ms"],
        snippet=seg["text"],
        status="sent",
    )
    return wav_path


@pytest.mark.asyncio
async def test_logging_redaction_default_and_debug_httpx_httpcore(mock_feishu_server):
    """Default and DEBUG logs must never leak webhooks, signing secrets, or stream auth strings."""
    fake_token = "fakehook_privacy_tok_987654321"
    fake_secret = "fakesecret_privacy_key_abcdef123"
    fake_stream_sig = "bili_stream_sig_super_secret_777"
    fake_stream_sk = "bili_stream_sk_token_888"
    fake_official_hook = f"https://open.feishu.cn/open-apis/bot/v2/hook/{fake_token}"
    fake_local_hook = f"http://127.0.0.1:{mock_feishu_server.port}/open-apis/bot/v2/hook/{fake_token}"
    fake_stream_url = (
        f"https://d1--cn-gotcha04.bilivideo.com/live-bvc/123456/live_999.flv"
        f"?expires=1799999999&sign={fake_stream_sig}&sk={fake_stream_sk}&trid=abcd1234"
    )

    register_sensitive_value(fake_official_hook)
    register_sensitive_value(fake_local_hook)
    register_sensitive_value(fake_secret)

    records: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(self.format(record))

    handler = _ListHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    root = logging.getLogger()
    old_root_level = root.level
    old_http_levels = {name: logging.getLogger(name).level for name in NOISY_HTTP_LOGGERS}

    root.addHandler(handler)
    try:
        # 1. Even when root is DEBUG, configure_secure_logging clamps httpx/httpcore to WARNING
        root.setLevel(logging.DEBUG)
        configure_secure_logging()
        for name in NOISY_HTTP_LOGGERS:
            assert logging.getLogger(name).level >= logging.WARNING

        async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
            resp = await client.post(
                fake_local_hook,
                json={"msg_type": "text", "content": {"text": "hi"}, "sign": fake_secret},
            )
            assert resp.status_code == 200

        # 2. Even if someone forcefully enables DEBUG on httpx & httpcore, redaction must still scrub!
        logging.getLogger("httpx").setLevel(logging.DEBUG)
        logging.getLogger("httpcore").setLevel(logging.DEBUG)
        logging.getLogger("httpcore.http11").setLevel(logging.DEBUG)
        logging.getLogger("httpcore.connection").setLevel(logging.DEBUG)

        async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
            resp2 = await client.post(
                fake_local_hook,
                json={"msg_type": "text", "content": {"text": "debug"}, "sign": fake_secret},
            )
            assert resp2.status_code == 200

        # 3. Also test direct debug/error/exception logging of official hook, secret, and stream URL
        test_logger = logging.getLogger("tingbiao.test_privacy")
        test_logger.debug("Posting to %s with secret=%s", fake_official_hook, fake_secret)
        test_logger.warning("Stream failed: %s", fake_stream_url)
        try:
            raise RuntimeError(f"boom {fake_official_hook} {fake_secret} {fake_stream_url}")
        except RuntimeError:
            test_logger.exception("Caught error while sending")

        combined_logs = "\n".join(records)
        assert combined_logs  # Ensure logs were actually captured
        for forbidden in (
            fake_token,
            fake_secret,
            fake_official_hook,
            fake_local_hook,
            fake_stream_sig,
            fake_stream_sk,
        ):
            assert forbidden not in combined_logs, f"Leaked {forbidden!r} in logs:\n{combined_logs}"

        # Direct redact_secrets unit assertions for httpcore target bytes & JSON/header payloads
        httpcore_repr = (
            f"send_request_headers.started request=<Request [b'POST'] "
            f"URL(scheme=b'https', host=b'open.feishu.cn', port=None, "
            f"target=b'/open-apis/bot/v2/hook/other_tok_123456')> "
            f"headers=[(b'authorization', b'Bearer secret_hdr_999')] "
            f"body=b'{{\"sign\": \"hmac_sig_val_999\"}}' "
            f"target=b'/live-bvc/111/live_222.flv?expires=123&sign=xyz987&sk=abc654'"
        )
        scrubbed = redact_secrets(httpcore_repr)
        for forbidden in ("other_tok_123456", "secret_hdr_999", "hmac_sig_val_999", "xyz987", "abc654"):
            assert forbidden not in scrubbed
    finally:
        root.removeHandler(handler)
        root.setLevel(old_root_level)
        for name, lvl in old_http_levels.items():
            logging.getLogger(name).setLevel(lvl)


def test_fastapi_validation_error_never_echoes_sensitive_input(app_client):
    """FastAPI 422 validation errors must never echo webhook_url, secret, or stream auth input."""
    client, _app, _cfg = app_client
    fake_tok = "valerr_secret_hook_token_12345"
    fake_url = f"https://open.feishu.cn/open-apis/bot/v2/hook/{fake_tok}"
    fake_secret = "valerr_hmac_secret_key_99999"
    fake_stream_sig = "valerr_stream_auth_sig_88888"

    # Case 1: invalid cooldown_sec alongside real-looking webhook_url & secret
    r1 = client.put(
        "/api/feishu/config",
        json={
            "webhook_url": fake_url,
            "secret": fake_secret,
            "cooldown_sec": "not-an-integer",
        },
    )
    assert r1.status_code == 422
    assert fake_tok not in r1.text
    assert fake_url not in r1.text
    assert fake_secret not in r1.text
    for err in r1.json()["detail"]:
        assert "input" not in err

    # Case 2: wrong types on webhook_url and secret fields directly (normally echoed as "input")
    r2 = client.put(
        "/api/feishu/config",
        json={
            "webhook_url": [fake_url],
            "secret": {"raw": fake_secret},
        },
    )
    assert r2.status_code == 422
    assert fake_tok not in r2.text
    assert fake_secret not in r2.text
    for err in r2.json()["detail"]:
        assert "input" not in err

    # Case 3: malformed JSON body containing secret & webhook
    r3 = client.put(
        "/api/feishu/config",
        content=f'{{"webhook_url": "{fake_url}", "secret": "{fake_secret}", bad_json}}',
        headers={"Content-Type": "application/json"},
    )
    assert r3.status_code == 422
    assert fake_tok not in r3.text
    assert fake_secret not in r3.text

    # Case 4: Bilibili resolve validation error with stream auth query string
    r4 = client.post(
        "/api/sources/bilibili/resolve",
        json={"input": [f"https://d1.bilivideo.com/live.flv?sign={fake_stream_sig}"]},
    )
    assert r4.status_code == 422
    assert fake_stream_sig not in r4.text


def test_persistence_db_wal_shm_and_sensitive_files_permissions(tmp_path: Path):
    """DB, WAL, SHM, credential/data dirs, and newly created sensitive files must be owner-only."""
    # External file outside data_dir must remain untouched
    external_file = tmp_path / "external_fixture.wav"
    external_file.write_bytes(b"external-readonly-fixture")
    os.chmod(external_file, 0o644)
    before_ext_mode = stat.S_IMODE(os.lstat(external_file).st_mode)

    cfg = load_settings(
        data_dir=tmp_path / "data",
        models_dir=PROJECT_ROOT / "models",
        port=8765,
    )
    app = create_app(settings=cfg, preload_model=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        # Write credentials to materialize WAL/SHM files
        r = client.put(
            "/api/feishu/config",
            json={
                "webhook_url": "https://open.feishu.cn/open-apis/bot/v2/hook/perm_test_token_123456",
                "secret": "perm_test_secret_123456",
                "cooldown_sec": 60,
            },
        )
        assert r.status_code == 200

        # Check private directories (0o700)
        for d in (cfg.data_dir, cfg.recordings_dir, cfg.exports_dir, cfg.runtime_dir):
            mode = stat.S_IMODE(os.lstat(d).st_mode)
            assert mode == 0o700, f"Expected 0o700 on {d}, got {oct(mode)}"

        # Check DB + WAL + SHM (0o600) while connection is open
        wal_path = Path(f"{cfg.db_path}-wal")
        shm_path = Path(f"{cfg.db_path}-shm")
        assert cfg.db_path.is_file()
        assert wal_path.is_file()
        assert shm_path.is_file()
        for f in (cfg.db_path, wal_path, shm_path):
            mode = stat.S_IMODE(os.lstat(f).st_mode)
            assert mode == 0o600, f"Expected 0o600 on {f}, got {oct(mode)}"

        # Check newly created recording, exports (wav/json/txt/srt/zip), and PID file (0o600)
        sid = "s_perm_check_01"
        wav_path = _seed_session_with_hit(app.state.db, cfg.recordings_dir, sid)
        assert stat.S_IMODE(os.lstat(wav_path).st_mode) == 0o600

        for fmt in ("wav", "json", "txt", "srt", "zip"):
            resp = client.get(f"/api/sessions/{sid}/export/{fmt}")
            assert resp.status_code == 200

        session_export_dir = cfg.exports_dir / sid
        assert stat.S_IMODE(os.lstat(session_export_dir).st_mode) == 0o700
        exported_files = list(session_export_dir.iterdir())
        assert len(exported_files) >= 5
        for ef in exported_files:
            mode = stat.S_IMODE(os.lstat(ef).st_mode)
            assert mode == 0o600, f"Expected 0o600 on {ef}, got {oct(mode)}"

        pid_file = cfg.runtime_dir / "tingbiao_8765.pid"
        write_private_text(pid_file, "12345")
        assert stat.S_IMODE(os.lstat(pid_file).st_mode) == 0o600

    # External file untouched
    assert stat.S_IMODE(os.lstat(external_file).st_mode) == before_ext_mode
    assert external_file.read_bytes() == b"external-readonly-fixture"


def test_delete_session_cleans_only_target_and_never_follows_symlinks(app_client, tmp_path: Path):
    """DELETE must remove only the target session's DB rows, recording, and export cache without following symlinks."""
    client, app, cfg = app_client
    db: Database = app.state.db

    # Simulated user downloads outside app data_dir
    user_downloads = tmp_path / "user_downloads"
    user_downloads.mkdir(parents=True)
    user_wav_copy = user_downloads / "user_downloaded_marked.wav"
    user_wav_copy.write_bytes(b"user-downloaded-copy-must-survive")
    user_folder = user_downloads / "my_archive"
    user_folder.mkdir()
    user_folder_file = user_folder / "important.txt"
    user_folder_file.write_text("keep-me", encoding="utf-8")

    linked_export_target = user_downloads / "linked_export_target"
    linked_export_target.mkdir()
    linked_export_file = linked_export_target / "do_not_delete.txt"
    linked_export_file.write_text("must-stay", encoding="utf-8")

    external_audio_target = user_downloads / "external_audio.wav"
    external_audio_target.write_bytes(b"external-audio-must-survive")

    outside_audio = user_downloads / "outside_direct.wav"
    outside_audio.write_bytes(b"outside-direct-must-survive")

    # 1. Seed two normal sessions: one to delete, one to keep
    sid_del = "s_delete_target_01"
    sid_keep = "s_keep_intact_02"
    wav_del = _seed_session_with_hit(db, cfg.recordings_dir, sid_del)
    wav_keep = _seed_session_with_hit(db, cfg.recordings_dir, sid_keep)

    # Export both sessions to populate internal export caches
    for sid in (sid_del, sid_keep):
        assert client.get(f"/api/sessions/{sid}/export/wav").status_code == 200
        assert client.get(f"/api/sessions/{sid}/export/zip").status_code == 200

    # Plant symlinks INSIDE sid_del's export directory pointing to user downloads
    (cfg.exports_dir / sid_del / "link_to_user_wav.wav").symlink_to(user_wav_copy)
    (cfg.exports_dir / sid_del / "link_to_user_folder").symlink_to(user_folder)

    # 2. Seed a session whose export dir itself and recording file are symlinks to user downloads
    sid_symlink = "s_symlink_trap_03"
    rec_symlink = cfg.recordings_dir / f"{sid_symlink}.wav"
    rec_symlink.symlink_to(external_audio_target)
    _seed_session_with_hit(db, cfg.recordings_dir, sid_symlink, audio_path_override=rec_symlink)
    (cfg.exports_dir / sid_symlink).symlink_to(linked_export_target)

    # 3. Seed a session whose stored audio_path points outside recordings_dir
    sid_outside = "s_outside_path_04"
    _seed_session_with_hit(db, cfg.recordings_dir, sid_outside, audio_path_override=outside_audio)

    # Execute DELETE on the 3 target sessions
    for sid in (sid_del, sid_symlink, sid_outside):
        r = client.delete(f"/api/sessions/{sid}")
        assert r.status_code == 200
        assert r.json()["deleted"] is True
        assert client.get(f"/api/sessions/{sid}").status_code == 404

    # Verify target DB rows (sessions, segments, hits, notifications) are all removed
    for sid in (sid_del, sid_symlink, sid_outside):
        for table, col in (
            ("sessions", "id"),
            ("segments", "session_id"),
            ("hits", "session_id"),
            ("notifications", "session_id"),
        ):
            cnt = db._conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {col} = ?", (sid,)).fetchone()[0]
            assert cnt == 0, f"Residual row in {table} for {sid}"

    # Verify target recordings & internal export caches are completely gone
    assert not wav_del.exists() and not wav_del.is_symlink()
    assert not (cfg.exports_dir / sid_del).exists() and not (cfg.exports_dir / sid_del).is_symlink()
    assert not rec_symlink.exists() and not rec_symlink.is_symlink()
    assert not (cfg.exports_dir / sid_symlink).exists() and not (cfg.exports_dir / sid_symlink).is_symlink()

    # Verify unrelated session (sid_keep) is 100% untouched (DB, recording, export cache)
    assert client.get(f"/api/sessions/{sid_keep}").status_code == 200
    assert wav_keep.is_file()
    assert (cfg.exports_dir / sid_keep).is_dir()
    assert any((cfg.exports_dir / sid_keep).iterdir())

    # Verify ALL user downloaded copies and external symlink targets are 100% untouched
    assert user_wav_copy.read_bytes() == b"user-downloaded-copy-must-survive"
    assert user_folder_file.read_text(encoding="utf-8") == "keep-me"
    assert linked_export_file.read_text(encoding="utf-8") == "must-stay"
    assert external_audio_target.read_bytes() == b"external-audio-must-survive"
    assert outside_audio.read_bytes() == b"outside-direct-must-survive"


def test_chunked_wav_export_bounded_memory_and_zip_compatibility(app_client, tmp_path: Path):
    """Marked WAV export must stream in chunks (bounded memory) while preserving cue/labl & ZIP compatibility."""
    client, app, cfg = app_client
    db: Database = app.state.db

    # Create an ~8 MB WAV (~256 seconds @ 16kHz s16le) to verify O(1) streaming memory
    sid = "s_large_chunked_01"
    src_wav = cfg.recordings_dir / f"{sid}.wav"
    total_bytes = 8 * 1024 * 1024  # 8 MiB PCM = 4,194,304 samples = 262.144 sec
    block = (np.arange(32768, dtype=np.int16) % 4000).astype("<i2").tobytes()  # 64 KiB
    writer = StreamingWavWriter(src_wav, header_sync_bytes=total_bytes + 1)
    for _ in range(total_bytes // len(block)):
        writer.write_pcm_bytes(block)
    dur_ms = writer.close()
    assert src_wav.stat().st_size == 44 + total_bytes

    dst_wav = tmp_path / "chunked_marked.wav"
    markers = [
        WavCueMarker(cue_id=1, sample_offset=16000, label="[发布会] 第1秒命中"),
        WavCueMarker(cue_id=2, sample_offset=16000 * 120, label="[价格] 第120秒命中"),
        WavCueMarker(cue_id=3, sample_offset=16000 * 250, label="[人工智能] 第250秒命中"),
    ]

    tracemalloc.start()
    try:
        write_wav_with_cue_markers(src_wav, dst_wav, markers, chunk_size=64 * 1024)
        _cur_mem, peak_mem = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Peak Python heap allocation must be far smaller than the 8 MiB WAV file size
    assert peak_mem < 1_500_000, f"Chunked WAV export allocated too much memory: {peak_mem} bytes"

    # Verify standard wave module + independent cue/labl parser read it cleanly
    with wave.open(str(dst_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == total_bytes // 2

    sr, parsed_dur_ms, parsed_markers = parse_wav_cue_markers(dst_wav)
    assert sr == 16000
    assert parsed_dur_ms == dur_ms
    assert len(parsed_markers) == 3
    assert [m.sample_offset for m in parsed_markers] == [16000, 16000 * 120, 16000 * 250]
    assert "[发布会]" in parsed_markers[0].label
    assert "[价格]" in parsed_markers[1].label
    assert "[人工智能]" in parsed_markers[2].label

    # Verify ZIP export compatibility through the HTTP API
    db.create_session(
        session_id=sid,
        source_type="tab_audio",
        source_label="长录音分块导出测试",
        audio_path=src_wav,
        status="completed",
    )
    db.update_session(sid, duration_ms=dur_ms)
    seg = db.add_segment(
        session_id=sid,
        seq=1,
        text="发布会公布了人工智能价格",
        start_ms=1000,
        end_ms=4000,
    )
    matcher = CrossSegmentMatcher()
    hits = matcher.match_segment(
        segment_id=seg["id"],
        raw_text=seg["text"],
        start_ms=1000,
        end_ms=4000,
        keywords=[ActiveKeyword(id=1, term="发布会", normalized="发布会", notify=True)],
    )
    db.add_hits(sid, hits)

    r_zip = client.get(f"/api/sessions/{sid}/export/zip")
    assert r_zip.status_code == 200
    zip_out = tmp_path / "large_bundle.zip"
    zip_out.write_bytes(r_zip.content)
    with zipfile.ZipFile(zip_out, "r") as zf:
        names = set(zf.namelist())
        assert f"tingbiao_{sid}_marked.wav" in names
        assert f"tingbiao_{sid}_markers.json" in names
        assert f"tingbiao_{sid}.txt" in names
        assert f"tingbiao_{sid}.srt" in names
        # Extract WAV from zip and verify cue markers survive intact
        extracted_wav = tmp_path / "from_zip.wav"
        extracted_wav.write_bytes(zf.read(f"tingbiao_{sid}_marked.wav"))
        z_sr, z_dur, z_markers = parse_wav_cue_markers(extracted_wav)
        assert z_sr == 16000
        assert z_dur == dur_ms
        assert len(z_markers) == 1
        assert "[发布会]" in z_markers[0].label


@pytest.mark.asyncio
async def test_slow_export_does_not_block_event_loop(tmp_path: Path, monkeypatch):
    """Slow export I/O runs off the asyncio event loop so concurrent API calls stay responsive."""
    cfg = load_settings(
        data_dir=tmp_path / "data",
        models_dir=PROJECT_ROOT / "models",
        port=8765,
    )
    app = create_app(settings=cfg, preload_model=False)
    sid = "s_nonblocking_01"
    _seed_session_with_hit(app.state.db, cfg.recordings_dir, sid)

    import tingbiao.server as server_mod

    started = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _slow_export(db, exports_dir, session_id, fmt):
        loop.call_soon_threadsafe(started.set)
        time.sleep(0.35)
        return export_session_file(db, exports_dir, session_id, fmt)

    monkeypatch.setattr(server_mod, "export_session_file", _slow_export)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
        export_task = asyncio.create_task(client.get(f"/api/sessions/{sid}/export/wav"))
        await asyncio.wait_for(started.wait(), timeout=2.0)

        t0 = time.monotonic()
        health_resp = await client.get("/api/health")
        health_elapsed = time.monotonic() - t0

        assert health_resp.status_code == 200
        assert health_elapsed < 0.2, f"Event loop was blocked during export ({health_elapsed:.3f}s)"

        export_resp = await export_task
        assert export_resp.status_code == 200
        assert export_resp.headers["content-type"] == "audio/wav"

    app.state.db.close()

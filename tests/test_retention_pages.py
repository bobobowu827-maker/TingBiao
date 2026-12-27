"""R19. A removed row must not survive in the files of an open SQLite store."""
from __future__ import annotations

import secrets
import sqlite3
import time
from pathlib import Path

from tingbiao.db import Database


def _store(root: Path) -> Database:
    return Database(root / "qa.db", root / "audio", root / "exports")


def _files(db: Database) -> list[bytes]:
    return [p.read_bytes() for p in db.db_path.parent.glob(db.db_path.name + "*") if p.is_file()]


def _assert_absent(db: Database, *tokens: str) -> None:
    for data in _files(db):
        for marker in tokens:
            assert marker.encode() not in data


def _marker() -> str:
    return "synthetic_" + secrets.token_hex(15)


def test_delete_cascades_including_overflow_pages_and_keeps_other_record(tmp_path):
    db = _store(tmp_path)
    text, snippet, keep = _marker(), _marker(), _marker()
    try:
        for sid, val in (("old_session", text), ("keep_session", keep)):
            db.create_session(session_id=sid, source_type="tab_audio", source_label=sid,
                              audio_path=db.recordings_dir / f"{sid}.wav", status="completed")
            db.add_segment(session_id=sid, seq=1, text=("中文" * 2500) + val * 400,
                           start_ms=0, end_ms=1500)
        db.create_notification(session_id="old_session", hit_ids=[], keywords=["test"],
                               audio_ms=10, snippet=snippet, status="pending")
        db._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        for marker in (text, snippet, keep):
            assert marker.encode() in db.db_path.read_bytes()
        db.add_segment(session_id="old_session", seq=2, text=text, start_ms=1500, end_ms=2500)
        assert text.encode() in Path(f"{db.db_path}-wal").read_bytes()
        assert db.delete_session("old_session")
        _assert_absent(db, text, snippet)
        assert not db.privacy_cleanup_pending
        assert db._conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        db.close()
    _assert_absent(db, text, snippet)
    again = _store(tmp_path)
    try:
        _assert_absent(again, text, snippet)
        assert again.session_exists("keep_session") and not again.session_exists("old_session")
        assert keep.encode() in b"".join(_files(again))
    finally:
        again.close()


def test_rotating_then_clearing_config_cleans_old_values_immediately(tmp_path):
    db = _store(tmp_path)
    url, secret, replacement, replacement_url = (_marker() for _ in range(4))
    try:
        db.save_feishu_config(webhook_url=url, secret=secret)
        db._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        assert secret.encode() in db.db_path.read_bytes()
        db.save_feishu_config(webhook_url=replacement_url, secret=replacement)
        _assert_absent(db, secret, url)
        assert db.get_feishu_config_raw()["secret"] == replacement
        db.save_feishu_config(clear_secret=True)
        _assert_absent(db, replacement)
        assert db.get_feishu_config_raw()["webhook_url"] == replacement_url
        db.clear_feishu_config()
        _assert_absent(db, url, secret, replacement, replacement_url)
    finally:
        db.close()
    _assert_absent(db, url, secret, replacement, replacement_url)


def test_renaming_and_deleting_keyword_cleans_only_the_dictionary(tmp_path):
    db = _store(tmp_path)
    first, second = _marker(), _marker()
    try:
        kw = db.create_keyword(first)
        db.update_keyword(kw["id"], term=second)
        _assert_absent(db, first)
        assert db.get_keyword(kw["id"])["term"] == second
        assert db.delete_keyword(kw["id"])
        _assert_absent(db, second)
    finally:
        db.close()


def test_other_reader_defers_checkpoint_without_blocking_or_losing_deletion(tmp_path):
    db = _store(tmp_path)
    other = sqlite3.connect(db.db_path)
    key = _marker()
    try:
        db.save_feishu_config(webhook_url="fake", secret=key)
        other.execute("BEGIN")
        assert other.execute("SELECT secret FROM feishu_config").fetchone()[0] == key
        timeout = db._conn.execute("PRAGMA busy_timeout").fetchone()[0]
        t0 = time.monotonic()
        db.clear_feishu_config()
        assert time.monotonic() - t0 < 0.5
        assert db.privacy_cleanup_pending
        assert not db.get_feishu_config_public()["configured"]
        assert db._conn.execute("PRAGMA busy_timeout").fetchone()[0] == timeout
        other.rollback()
        db.retry_privacy_cleanup()
        assert not db.privacy_cleanup_pending
        _assert_absent(db, key)
    finally:
        other.close()
        db.close()


def test_server_retries_in_background_without_needing_an_open_dashboard(app_client):
    client, app, cfg = app_client
    db = app.state.db
    key = _marker()
    db.save_feishu_config(webhook_url="fake", secret=key)
    other = sqlite3.connect(cfg.db_path)
    try:
        other.execute("BEGIN")
        assert other.execute("SELECT secret FROM feishu_config").fetchone()[0] == key
        assert client.delete("/api/feishu/config").status_code == 200
        status = client.get("/api/health").json()
        assert not status["feishu"]["configured"]
        assert status["storage"]["privacy_cleanup_pending"]
        assert key not in str(status)
    finally:
        other.close()
    # No more HTTP requests until the database proves it is clean.
    deadline = time.monotonic() + 6
    while db.privacy_cleanup_pending and time.monotonic() < deadline:
        time.sleep(0.05)
    _assert_absent(db, key)
    assert not client.get("/api/health").json()["storage"]["privacy_cleanup_pending"]


def test_restart_after_external_read_lock_cleans_uncheckpointed_deletion(tmp_path):
    db = _store(tmp_path)
    key = _marker()
    db.save_feishu_config(webhook_url="fake", secret=key)
    reader = sqlite3.connect(db.db_path)
    try:
        reader.execute("BEGIN")
        assert reader.execute("SELECT secret FROM feishu_config").fetchone()[0] == key
        db.clear_feishu_config()
        assert db.privacy_cleanup_pending
        db.close()
        reader.rollback()
        assert key.encode() in b"".join(_files(db))
        fresh = _store(tmp_path)
        try:
            assert not fresh.privacy_cleanup_pending
            _assert_absent(fresh, key)
        finally:
            fresh.close()
    finally:
        reader.close()

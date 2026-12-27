"""SQLite persistence layer (WAL mode) for TingBiao (听标)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tingbiao.audio_utils import repair_wav_file
from tingbiao.keywords import ActiveKeyword, MatchedHit, validate_keyword_term
from tingbiao.security import (
    PRIVATE_FILE_MODE,
    ensure_private_dir,
    ensure_private_file,
    mask_webhook_url,
    register_sensitive_value,
    safe_remove_child_tree,
    safe_unlink_within_dir,
    validate_safe_id,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class Database:
    """Thread-safe SQLite repository with WAL mode and startup crash recovery."""

    def __init__(self, db_path: Path, recordings_dir: Path, exports_dir: Path | None = None) -> None:
        self.db_path = db_path
        self.recordings_dir = recordings_dir
        self.exports_dir = exports_dir if exports_dir is not None else (db_path.parent / "exports")
        self._lock = threading.RLock()
        self._cleanup_pending = False
        ensure_private_dir(self.db_path.parent)
        ensure_private_dir(self.recordings_dir)
        if exports_dir is not None:
            ensure_private_dir(self.exports_dir)

        if self.db_path.is_symlink():
            raise ValueError("拒绝打开符号链接作为持久化数据库文件")
        # Pre-create DB file with 0o600 BEFORE sqlite3.connect so WAL/SHM inherit 0o600 too
        if not self.db_path.exists():
            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            try:
                fd = os.open(str(self.db_path), flags, PRIVATE_FILE_MODE)
                try:
                    os.fchmod(fd, PRIVATE_FILE_MODE)
                except OSError:
                    pass
                os.close(fd)
            except FileExistsError:
                ensure_private_file(self.db_path)
        else:
            ensure_private_file(self.db_path)

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()
        self._enforce_db_permissions()
        self._register_stored_feishu_secrets()

    def _enforce_db_permissions(self) -> None:
        """Restrict DB file and SQLite WAL/SHM/journal sidecars to owner-only (0o600)."""
        base = str(self.db_path)
        for p in (
            self.db_path,
            Path(f"{base}-wal"),
            Path(f"{base}-shm"),
            Path(f"{base}-journal"),
        ):
            ensure_private_file(p)

    def _register_stored_feishu_secrets(self) -> None:
        raw = self.get_feishu_config_raw()
        if raw["webhook_url"]:
            register_sensitive_value(raw["webhook_url"])
        if raw["secret"]:
            register_sensitive_value(raw["secret"])

    def _init_db(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            # Do not rely on a particular Python distribution's SQLite defaults.
            cur.execute("PRAGMA secure_delete=ON;")
            if cur.fetchone()[0] != 1:
                raise RuntimeError("当前 SQLite 无法清理删除记录占用的数据库页。")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS keywords (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    term TEXT NOT NULL,
                    normalized TEXT NOT NULL UNIQUE,
                    notify INTEGER NOT NULL DEFAULT 0,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    source_label TEXT NOT NULL,
                    source_url TEXT,
                    room_id TEXT,
                    status TEXT NOT NULL,
                    status_message TEXT DEFAULT '',
                    audio_path TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT NOT NULL,
                    ended_at TEXT
                );

                CREATE TABLE IF NOT EXISTS input_breaks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    audio_ms INTEGER NOT NULL,
                    interval_ms INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    detected_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_input_breaks_session ON input_breaks(session_id, id);

                CREATE TABLE IF NOT EXISTS segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL,
                    asr_latency_ms INTEGER NOT NULL DEFAULT 0,
                    reason TEXT NOT NULL DEFAULT 'endpoint',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_segments_session_seq ON segments(session_id, seq);

                CREATE TABLE IF NOT EXISTS hits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    keyword_id INTEGER NOT NULL,
                    keyword_term TEXT NOT NULL,
                    notify INTEGER NOT NULL DEFAULT 0,
                    start_segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
                    end_segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
                    start_char_idx INTEGER NOT NULL,
                    end_char_idx INTEGER NOT NULL,
                    audio_ms INTEGER NOT NULL,
                    matched_text TEXT NOT NULL,
                    snippet TEXT NOT NULL,
                    cross_segment INTEGER NOT NULL DEFAULT 0,
                    spans_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(session_id, keyword_id, start_segment_id, start_char_idx)
                );
                CREATE INDEX IF NOT EXISTS idx_hits_session_audio ON hits(session_id, audio_ms);

                CREATE TABLE IF NOT EXISTS feishu_config (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    webhook_url TEXT NOT NULL DEFAULT '',
                    secret TEXT NOT NULL DEFAULT '',
                    cooldown_sec INTEGER NOT NULL DEFAULT 60,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
                    hit_ids_json TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    audio_ms INTEGER NOT NULL DEFAULT 0,
                    snippet TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    http_status INTEGER,
                    feishu_code INTEGER,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    asr_latency_ms INTEGER NOT NULL DEFAULT 0,
                    delivery_latency_ms INTEGER,
                    error_message TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_notifications_session ON notifications(session_id, created_at);
                """
            )
            self._conn.commit()
            # A previous process may have exited after committing a deletion.
            self._checkpoint_private_pages()

    @property
    def privacy_cleanup_pending(self) -> bool:
        with self._lock:
            return self._cleanup_pending

    def _checkpoint_private_pages(self) -> None:
        """Call under the connection lock, after a committed removal or replacement.

        secure_delete cleans current table pages. An older page may still be in
        the database or in the write-ahead log. Let SQLite copy back clean pages
        and truncate its own log. Never wait on another reader during recording,
        and never unlink a live SQLite sidecar.
        """
        self._cleanup_pending = True
        try:
            previous = self._conn.execute("PRAGMA busy_timeout").fetchone()[0]
            try:
                self._conn.execute("PRAGMA busy_timeout=0").fetchall()
                result = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                self._cleanup_pending = result is None or result[0] != 0
            finally:
                self._conn.execute(f"PRAGMA busy_timeout={int(previous)}").fetchall()
        except sqlite3.OperationalError:
            # The commit already succeeded. Allow audio/export cleanup to run
            # and surface outstanding database cleanup separately.
            self._cleanup_pending = True

    def retry_privacy_cleanup(self) -> None:
        with self._lock:
            if self._cleanup_pending and not self._conn.in_transaction:
                self._checkpoint_private_pages()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Startup crash recovery
    # ------------------------------------------------------------------
    def recover_interrupted_sessions(self) -> list[str]:
        """Mark stale in-progress sessions as recovered and repair their WAV files."""
        recovered_ids: list[str] = []
        active_states = ("connecting", "recording", "reconnecting", "finalizing")
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, audio_path, duration_ms FROM sessions WHERE status IN (?, ?, ?, ?)",
                active_states,
            ).fetchall()
            now = utc_now_iso()
            for row in rows:
                sid = row["id"]
                audio_path = Path(row["audio_path"])
                duration_ms = int(row["duration_ms"] or 0)
                if audio_path.is_file():
                    repaired_ms = repair_wav_file(audio_path)
                    if repaired_ms > 0:
                        duration_ms = repaired_ms
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET status = 'recovered',
                        status_message = '上次运行异常中断，已自动恢复已落盘的录音与转写记录',
                        duration_ms = ?,
                        ended_at = COALESCE(ended_at, ?)
                    WHERE id = ?
                    """,
                    (duration_ms, now, sid),
                )
                recovered_ids.append(sid)
            if recovered_ids:
                self._conn.commit()
        self.recover_stale_notifications()
        return recovered_ids

    def recover_stale_notifications(
        self,
        reason: str = "服务重启或异常中断，未完成的提醒未继续发送",
    ) -> int:
        """Mark stale pending/retrying notifications as failed so restart never leaves permanent pending."""
        return self.fail_pending_notifications(reason=reason)

    def fail_pending_notifications(
        self,
        *,
        session_id: str | None = None,
        reason: str = "提醒已中止",
    ) -> int:
        """Transition matching pending/retrying notifications to failed."""
        now = utc_now_iso()
        with self._lock:
            if session_id is not None:
                cur = self._conn.execute(
                    """
                    UPDATE notifications
                    SET status = 'failed',
                        error_message = CASE
                            WHEN error_message IS NULL OR error_message = '' THEN ?
                            ELSE error_message || '（' || ? || '）'
                        END,
                        updated_at = ?
                    WHERE session_id = ? AND status IN ('pending', 'retrying')
                    """,
                    (reason, reason, now, session_id),
                )
            else:
                cur = self._conn.execute(
                    """
                    UPDATE notifications
                    SET status = 'failed',
                        error_message = CASE
                            WHEN error_message IS NULL OR error_message = '' THEN ?
                            ELSE error_message || '（' || ? || '）'
                        END,
                        updated_at = ?
                    WHERE status IN ('pending', 'retrying')
                    """,
                    (reason, reason, now),
                )
            self._conn.commit()
            return int(cur.rowcount)

    def session_exists(self, session_id: str) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return row is not None

    def notification_exists(self, notification_id: int) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM notifications WHERE id = ?", (notification_id,)).fetchone()
            return row is not None

    # ------------------------------------------------------------------
    # Keywords CRUD
    # ------------------------------------------------------------------
    def list_keywords(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, term, normalized, notify, enabled, created_at, updated_at "
                "FROM keywords ORDER BY id ASC"
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "term": r["term"],
                    "normalized": r["normalized"],
                    "notify": bool(r["notify"]),
                    "enabled": bool(r["enabled"]),
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]

    def get_active_keywords(self) -> list[ActiveKeyword]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, term, normalized, notify, enabled FROM keywords WHERE enabled = 1 ORDER BY id ASC"
            ).fetchall()
            return [
                ActiveKeyword(
                    id=int(r["id"]),
                    term=str(r["term"]),
                    normalized=str(r["normalized"]),
                    notify=bool(r["notify"]),
                    enabled=bool(r["enabled"]),
                )
                for r in rows
            ]

    def create_keyword(self, raw_term: str, *, notify: bool = False, enabled: bool = True) -> dict[str, Any]:
        display, norm = validate_keyword_term(raw_term)
        now = utc_now_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT term FROM keywords WHERE normalized = ?", (norm,)
            ).fetchone()
            if existing:
                raise ValueError(f"已存在等价关键词「{existing['term']}」")
            cur = self._conn.execute(
                """
                INSERT INTO keywords(term, normalized, notify, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (display, norm, 1 if notify else 0, 1 if enabled else 0, now, now),
            )
            self._conn.commit()
            kid = int(cur.lastrowid)
        return self.get_keyword(kid)

    def get_keyword(self, keyword_id: int) -> dict[str, Any]:
        with self._lock:
            r = self._conn.execute(
                "SELECT id, term, normalized, notify, enabled, created_at, updated_at FROM keywords WHERE id = ?",
                (keyword_id,),
            ).fetchone()
            if not r:
                raise KeyError(f"关键词不存在: {keyword_id}")
            return {
                "id": r["id"],
                "term": r["term"],
                "normalized": r["normalized"],
                "notify": bool(r["notify"]),
                "enabled": bool(r["enabled"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }

    def update_keyword(
        self,
        keyword_id: int,
        *,
        term: str | None = None,
        notify: bool | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            current = self.get_keyword(keyword_id)
            new_term = current["term"]
            new_norm = current["normalized"]
            if term is not None:
                new_term, new_norm = validate_keyword_term(term)
                dup = self._conn.execute(
                    "SELECT id, term FROM keywords WHERE normalized = ? AND id != ?",
                    (new_norm, keyword_id),
                ).fetchone()
                if dup:
                    raise ValueError(f"已存在等价关键词「{dup['term']}」")

            new_notify = current["notify"] if notify is None else bool(notify)
            new_enabled = current["enabled"] if enabled is None else bool(enabled)
            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE keywords
                SET term = ?, normalized = ?, notify = ?, enabled = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_term, new_norm, 1 if new_notify else 0, 1 if new_enabled else 0, now, keyword_id),
            )
            self._conn.commit()
            if new_term != current["term"] or new_norm != current["normalized"]:
                self._checkpoint_private_pages()
        return self.get_keyword(keyword_id)

    def delete_keyword(self, keyword_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM keywords WHERE id = ?", (keyword_id,))
            self._conn.commit()
            if cur.rowcount:
                self._checkpoint_private_pages()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Sessions, Segments, Hits
    # ------------------------------------------------------------------
    def create_session(
        self,
        *,
        session_id: str,
        source_type: str,
        source_label: str,
        audio_path: Path,
        source_url: str | None = None,
        room_id: str | None = None,
        status: str = "connecting",
        status_message: str = "",
    ) -> dict[str, Any]:
        validate_safe_id(session_id, "session_id")
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions(
                    id, source_type, source_label, source_url, room_id,
                    status, status_message, audio_path, duration_ms, started_at, ended_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, NULL)
                """,
                (
                    session_id,
                    source_type,
                    source_label,
                    source_url,
                    room_id,
                    status,
                    status_message,
                    str(audio_path),
                    now,
                ),
            )
            self._conn.commit()
        return self.get_session_summary(session_id)

    def update_session(
        self,
        session_id: str,
        *,
        status: str | None = None,
        status_message: str | None = None,
        duration_ms: int | None = None,
        source_label: str | None = None,
        room_id: str | None = None,
        ended: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            fields: list[str] = []
            vals: list[Any] = []
            if status is not None:
                fields.append("status = ?")
                vals.append(status)
            if status_message is not None:
                fields.append("status_message = ?")
                vals.append(status_message)
            if duration_ms is not None:
                fields.append("duration_ms = ?")
                vals.append(int(duration_ms))
            if source_label is not None:
                fields.append("source_label = ?")
                vals.append(source_label)
            if room_id is not None:
                fields.extend(["room_id = ?", "source_url = ?"])
                vals.extend([room_id, f"https://live.bilibili.com/{room_id}"])
            if ended:
                fields.append("ended_at = ?")
                vals.append(utc_now_iso())
            if fields:
                vals.append(session_id)
                self._conn.execute(f"UPDATE sessions SET {', '.join(fields)} WHERE id = ?", vals)
                self._conn.commit()
        return self.get_session_summary(session_id)

    def get_session_summary(self, session_id: str) -> dict[str, Any]:
        validate_safe_id(session_id, "session_id")
        with self._lock:
            r = self._conn.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM input_breaks b WHERE b.session_id = s.id) AS break_count,
                       (SELECT COUNT(*) FROM segments seg WHERE seg.session_id = s.id) AS segment_count,
                       (SELECT COUNT(*) FROM hits h WHERE h.session_id = s.id) AS hit_count
                FROM sessions s
                WHERE s.id = ?
                """,
                (session_id,),
            ).fetchone()
            if not r:
                raise KeyError(f"会话不存在: {session_id}")
            audio_path = Path(r["audio_path"])
            audio_size = audio_path.stat().st_size if audio_path.is_file() else 0
            return {
                "id": r["id"],
                "source_type": r["source_type"],
                "source_label": r["source_label"],
                "source_url": r["source_url"],
                "room_id": r["room_id"],
                "status": r["status"],
                "status_message": r["status_message"] or "",
                "audio_exists": audio_path.is_file() and audio_size > 44,
                "audio_size_bytes": audio_size,
                "duration_ms": int(r["duration_ms"] or 0),
                "segment_count": int(r["segment_count"] or 0),
                "break_count": int(r["break_count"] or 0),
                "hit_count": int(r["hit_count"] or 0),
                "started_at": r["started_at"],
                "ended_at": r["ended_at"],
            }

    def get_session_audio_path(self, session_id: str) -> Path:
        validate_safe_id(session_id, "session_id")
        with self._lock:
            r = self._conn.execute(
                "SELECT audio_path FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if not r:
                raise KeyError(f"会话不存在: {session_id}")
            return Path(r["audio_path"])

    def list_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM input_breaks b WHERE b.session_id = s.id) AS break_count,
                       (SELECT COUNT(*) FROM segments seg WHERE seg.session_id = s.id) AS segment_count,
                       (SELECT COUNT(*) FROM hits h WHERE h.session_id = s.id) AS hit_count
                FROM sessions s
                ORDER BY s.started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                audio_path = Path(r["audio_path"])
                audio_size = audio_path.stat().st_size if audio_path.is_file() else 0
                out.append(
                    {
                        "id": r["id"],
                        "source_type": r["source_type"],
                        "source_label": r["source_label"],
                        "source_url": r["source_url"],
                        "room_id": r["room_id"],
                        "status": r["status"],
                        "status_message": r["status_message"] or "",
                        "audio_exists": audio_path.is_file() and audio_size > 44,
                        "audio_size_bytes": audio_size,
                        "duration_ms": int(r["duration_ms"] or 0),
                        "segment_count": int(r["segment_count"] or 0),
                        "break_count": int(r["break_count"] or 0),
                        "hit_count": int(r["hit_count"] or 0),
                        "started_at": r["started_at"],
                        "ended_at": r["ended_at"],
                    }
                )
            return out

    def add_input_break(
        self, session_id: str, *, audio_ms: int, interval_ms: int, reason: str,
    ) -> dict[str, Any]:
        """An observed delivery interval, never an estimate of missing samples."""
        if reason not in {"reconnected", "resumed", "ended"}:
            raise ValueError("Unknown audio interruption reason")
        record = {
            "session_id": session_id, "audio_ms": audio_ms,
            "interval_ms": interval_ms, "reason": reason, "detected_at": utc_now_iso(),
        }
        with self._lock, self._conn:
            cur = self._conn.execute(
                """INSERT INTO input_breaks(session_id, audio_ms, interval_ms, reason, detected_at)
                   VALUES(:session_id, :audio_ms, :interval_ms, :reason, :detected_at)""",
                record,
            )
            return {"id": cur.lastrowid, **record}

    def add_segment(
        self,
        *,
        session_id: str,
        seq: int,
        text: str,
        start_ms: int,
        end_ms: int,
        asr_latency_ms: int = 0,
        reason: str = "endpoint",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO segments(session_id, seq, text, start_ms, end_ms, asr_latency_ms, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, seq, text, int(start_ms), int(end_ms), int(asr_latency_ms), reason, now),
            )
            self._conn.commit()
            seg_id = int(cur.lastrowid)
        return {
            "id": seg_id,
            "session_id": session_id,
            "seq": seq,
            "text": text,
            "start_ms": int(start_ms),
            "end_ms": int(end_ms),
            "asr_latency_ms": int(asr_latency_ms),
            "reason": reason,
            "created_at": now,
        }

    def add_hits(self, session_id: str, hits: list[MatchedHit]) -> list[dict[str, Any]]:
        if not hits:
            return []
        now = utc_now_iso()
        inserted: list[dict[str, Any]] = []
        with self._lock:
            for h in hits:
                spans_list = [
                    {"segment_id": sp.segment_id, "raw_start": sp.raw_start, "raw_end": sp.raw_end}
                    for sp in h.spans
                ]
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO hits(
                        session_id, keyword_id, keyword_term, notify,
                        start_segment_id, end_segment_id, start_char_idx, end_char_idx,
                        audio_ms, matched_text, snippet, cross_segment, spans_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        h.keyword_id,
                        h.keyword_term,
                        1 if h.notify else 0,
                        h.start_segment_id,
                        h.end_segment_id,
                        h.start_char_idx,
                        h.end_char_idx,
                        int(h.audio_ms),
                        h.matched_text,
                        h.snippet,
                        1 if h.cross_segment else 0,
                        json.dumps(spans_list, ensure_ascii=False),
                        now,
                    ),
                )
                if cur.rowcount > 0:
                    inserted.append(
                        {
                            "id": int(cur.lastrowid),
                            "session_id": session_id,
                            "keyword_id": h.keyword_id,
                            "keyword_term": h.keyword_term,
                            "notify": h.notify,
                            "start_segment_id": h.start_segment_id,
                            "end_segment_id": h.end_segment_id,
                            "start_char_idx": h.start_char_idx,
                            "end_char_idx": h.end_char_idx,
                            "audio_ms": int(h.audio_ms),
                            "matched_text": h.matched_text,
                            "snippet": h.snippet,
                            "cross_segment": h.cross_segment,
                            "spans": spans_list,
                            "created_at": now,
                        }
                    )
            self._conn.commit()
        return inserted

    def get_session_detail(self, session_id: str) -> dict[str, Any]:
        summary = self.get_session_summary(session_id)
        with self._lock:
            input_breaks = self._conn.execute(
                "SELECT * FROM input_breaks WHERE session_id = ? ORDER BY id", (session_id,)
            ).fetchall()
            seg_rows = self._conn.execute(
                """
                SELECT id, session_id, seq, text, start_ms, end_ms, asr_latency_ms, reason, created_at
                FROM segments
                WHERE session_id = ?
                ORDER BY seq ASC, id ASC
                """,
                (session_id,),
            ).fetchall()
            hit_rows = self._conn.execute(
                """
                SELECT id, session_id, keyword_id, keyword_term, notify,
                       start_segment_id, end_segment_id, start_char_idx, end_char_idx,
                       audio_ms, matched_text, snippet, cross_segment, spans_json, created_at
                FROM hits
                WHERE session_id = ?
                ORDER BY audio_ms ASC, id ASC
                """,
                (session_id,),
            ).fetchall()
            notif_rows = self._conn.execute(
                """
                SELECT id, session_id, hit_ids_json, keywords_json, audio_ms, snippet,
                       status, http_status, feishu_code, attempts, asr_latency_ms,
                       delivery_latency_ms, error_message, created_at, updated_at
                FROM notifications
                WHERE session_id = ?
                ORDER BY id DESC
                """,
                (session_id,),
            ).fetchall()

        segments = [dict(r) for r in seg_rows]
        hits = [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "keyword_id": r["keyword_id"],
                "keyword_term": r["keyword_term"],
                "notify": bool(r["notify"]),
                "start_segment_id": r["start_segment_id"],
                "end_segment_id": r["end_segment_id"],
                "start_char_idx": r["start_char_idx"],
                "end_char_idx": r["end_char_idx"],
                "audio_ms": int(r["audio_ms"]),
                "matched_text": r["matched_text"],
                "snippet": r["snippet"],
                "cross_segment": bool(r["cross_segment"]),
                "spans": json.loads(r["spans_json"]),
                "created_at": r["created_at"],
            }
            for r in hit_rows
        ]
        notifications = [self._row_to_notification(r) for r in notif_rows]
        return {
            "session": summary,
            "input_breaks": [dict(row) for row in input_breaks],
            "segments": segments,
            "hits": hits,
            "notifications": notifications,
        }

    def delete_session(self, session_id: str) -> bool:
        validate_safe_id(session_id, "session_id")
        with self._lock:
            row = self._conn.execute(
                "SELECT audio_path FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if not row:
                return False
            audio_path = Path(row["audio_path"])
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._conn.commit()
            self._checkpoint_private_pages()
            self._enforce_db_permissions()

        # Remove recording file and internal export cache safely without following symlinks
        safe_unlink_within_dir(self.recordings_dir, audio_path)
        safe_remove_child_tree(self.exports_dir, session_id)
        return True

    # ------------------------------------------------------------------
    # Feishu config (secret NEVER echoed back by public DTO)
    # ------------------------------------------------------------------
    def get_feishu_config_raw(self) -> dict[str, Any]:
        with self._lock:
            r = self._conn.execute(
                "SELECT webhook_url, secret, cooldown_sec, updated_at FROM feishu_config WHERE id = 1"
            ).fetchone()
            if not r:
                return {
                    "webhook_url": "",
                    "secret": "",
                    "cooldown_sec": 60,
                    "updated_at": None,
                }
            webhook_url = r["webhook_url"] or ""
            secret = r["secret"] or ""
            if webhook_url:
                register_sensitive_value(webhook_url)
            if secret:
                register_sensitive_value(secret)
            raw_cooldown = r["cooldown_sec"]
            cooldown_sec = 60 if raw_cooldown is None or raw_cooldown == "" else int(raw_cooldown)
            return {
                "webhook_url": webhook_url,
                "secret": secret,
                "cooldown_sec": cooldown_sec,
                "updated_at": r["updated_at"],
            }

    def get_feishu_config_public(self) -> dict[str, Any]:
        raw = self.get_feishu_config_raw()
        configured = bool(raw["webhook_url"])
        return {
            "configured": configured,
            "has_secret": bool(raw["secret"]),
            "webhook_masked": mask_webhook_url(raw["webhook_url"]) if configured else "",
            "cooldown_sec": raw["cooldown_sec"],
            "updated_at": raw["updated_at"],
        }

    def save_feishu_config(
        self,
        *,
        webhook_url: str | None = None,
        secret: str | None = None,
        clear_secret: bool = False,
        cooldown_sec: int | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            cur_cfg = self.get_feishu_config_raw()
            new_url = cur_cfg["webhook_url"] if webhook_url is None else webhook_url
            if clear_secret:
                new_secret = ""
            elif secret is not None:
                new_secret = secret
            else:
                new_secret = cur_cfg["secret"]
            new_cd = cur_cfg["cooldown_sec"] if cooldown_sec is None else max(0, min(3600, int(cooldown_sec)))
            if new_url:
                register_sensitive_value(new_url)
            if new_secret:
                register_sensitive_value(new_secret)
            self._conn.execute(
                """
                INSERT INTO feishu_config(id, webhook_url, secret, cooldown_sec, updated_at)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    webhook_url = excluded.webhook_url,
                    secret = excluded.secret,
                    cooldown_sec = excluded.cooldown_sec,
                    updated_at = excluded.updated_at
                """,
                (new_url, new_secret, new_cd, now),
            )
            self._conn.commit()
            if ((cur_cfg["webhook_url"] and cur_cfg["webhook_url"] != new_url)
                    or (cur_cfg["secret"] and cur_cfg["secret"] != new_secret)):
                self._checkpoint_private_pages()
            self._enforce_db_permissions()
        return self.get_feishu_config_public()

    def clear_feishu_config(self) -> dict[str, Any]:
        with self._lock:
            self._conn.execute("DELETE FROM feishu_config WHERE id = 1")
            self._conn.commit()
            self._checkpoint_private_pages()
            self._enforce_db_permissions()
        return self.get_feishu_config_public()

    # ------------------------------------------------------------------
    # Notifications log
    # ------------------------------------------------------------------
    def _row_to_notification(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["id"],
            "session_id": r["session_id"],
            "hit_ids": json.loads(r["hit_ids_json"]),
            "keywords": json.loads(r["keywords_json"]),
            "audio_ms": int(r["audio_ms"] or 0),
            "snippet": r["snippet"] or "",
            "status": r["status"],
            "http_status": r["http_status"],
            "feishu_code": r["feishu_code"],
            "attempts": int(r["attempts"] or 0),
            "asr_latency_ms": int(r["asr_latency_ms"] or 0),
            "delivery_latency_ms": r["delivery_latency_ms"],
            "error_message": r["error_message"] or "",
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }

    def create_notification(
        self,
        *,
        session_id: str | None,
        hit_ids: list[int],
        keywords: list[str],
        audio_ms: int,
        snippet: str,
        status: str,
        asr_latency_ms: int = 0,
        error_message: str = "",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO notifications(
                    session_id, hit_ids_json, keywords_json, audio_ms, snippet,
                    status, attempts, asr_latency_ms, error_message, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    json.dumps(hit_ids),
                    json.dumps(keywords, ensure_ascii=False),
                    int(audio_ms),
                    snippet,
                    status,
                    int(asr_latency_ms),
                    error_message,
                    now,
                    now,
                ),
            )
            self._conn.commit()
            nid = int(cur.lastrowid)
            row = self._conn.execute("SELECT * FROM notifications WHERE id = ?", (nid,)).fetchone()
            return self._row_to_notification(row)

    def update_notification(
        self,
        notification_id: int,
        *,
        status: str,
        http_status: int | None = None,
        feishu_code: int | None = None,
        attempts: int | None = None,
        delivery_latency_ms: int | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self._lock:
            fields = ["status = ?", "updated_at = ?"]
            vals: list[Any] = [status, now]
            if http_status is not None or status == "uncertain":
                fields.append("http_status = ?")
                vals.append(http_status)
            if feishu_code is not None or status == "uncertain":
                fields.append("feishu_code = ?")
                vals.append(feishu_code)
            if attempts is not None:
                fields.append("attempts = ?")
                vals.append(attempts)
            if delivery_latency_ms is not None:
                fields.append("delivery_latency_ms = ?")
                vals.append(delivery_latency_ms)
            if error_message is not None:
                fields.append("error_message = ?")
                vals.append(error_message)
            vals.append(notification_id)
            self._conn.execute(f"UPDATE notifications SET {', '.join(fields)} WHERE id = ?", vals)
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM notifications WHERE id = ?", (notification_id,)).fetchone()
            if row is None:
                return None
            return self._row_to_notification(row)

    def list_notifications(self, session_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            if session_id:
                rows = self._conn.execute(
                    "SELECT * FROM notifications WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM notifications ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_notification(r) for r in rows]


def compute_storage_stats(data_dir: Path) -> dict[str, Any]:
    """Compute local storage usage for transparency in the UI."""
    total_bytes = 0
    recording_bytes = 0
    if data_dir.exists() and not data_dir.is_symlink():
        for root, _dirs, files in os.walk(data_dir, followlinks=False):
            for name in files:
                p = Path(root) / name
                try:
                    st = p.lstat()
                    if p.is_symlink():
                        continue
                    sz = st.st_size
                except OSError:
                    continue
                total_bytes += sz
                if "recordings" in p.parts:
                    recording_bytes += sz
    # 16kHz * 2 bytes = 32000 bytes/sec ≈ 1.83 MB/min ≈ 110 MB/hour
    return {
        "data_dir": str(data_dir),
        "total_bytes": total_bytes,
        "recording_bytes": recording_bytes,
        "estimate_mb_per_hour": 110,
    }

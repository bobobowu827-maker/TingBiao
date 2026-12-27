"""Secure local pairing and audio bridge for the optional TingBiao Chrome MV3 extension.

Design guarantees:
- Strict loopback Host (`127.0.0.1:<port>`) + strict `chrome-extension://[a-p]{32}` Origin
  validation on `/ws/extension-audio` ONLY; normal REST/WS origin policies remain untouched.
- Zero secrets in URLs, query parameters, logs, exports, status endpoints, or event broadcasts.
- Short-lived, single-use pairing code with mutual HMAC-SHA256 proof and derived 256-bit
  persistent binding token stored owner-only (0o600) in `runtime_dir`.
- Extension cannot read any user data (sessions, transcripts, keywords, Feishu config); it can
  only identify a Bilibili room by number, stream audio and stop its own session.
- Revoking pairing or stopping from the workbench immediately halts the active extension stream
  without ever disturbing unrelated sessions.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from tingbiao.config import Settings
from tingbiao.security import (
    ensure_private_dir,
    ensure_private_file,
    redact_secrets,
    register_sensitive_value,
    write_private_text,
)
from tingbiao.session_manager import SessionManager

logger = logging.getLogger("tingbiao.extension")

PROTOCOL_VERSION = 1
EXTENSION_SOURCE_LABEL = "扩展收听 · 指定标签页"
EXTENSION_WS_PATH = "/ws/extension-audio"

PAIR_TTL_SEC = 180
MAX_PAIR_ATTEMPTS = 5
HANDSHAKE_TIMEOUT_SEC = 5.0
GRACEFUL_STOP_TIMEOUT_SEC = 2.0
MAX_AUDIO_FRAME_BYTES = 262_144  # 256 KiB per WS binary frame

EXTENSION_STOP_REASONS: dict[str, str] = {
    "manual": "扩展已手动停止并保存",
    "workbench_stop": "已从工作台正常停止并保存（已完成扩展尾段音频刷新）",
    "navigation": "检测到目标标签页发生地址变化或跳转，已自动停止并保存",
    "reload": "检测到目标标签页重新加载，已自动停止并保存",
    "tab_closed": "目标标签页已关闭，已自动停止并保存",
    "tab_replaced": "目标标签页已被替换，已自动停止并保存",
    "track_ended": "浏览器已结束标签页音频采集，已自动停止并保存",
    "capture_failed": "扩展未能获取标签页音频轨，已停止收听",
}

CHROME_EXTENSION_ORIGIN_RE = re.compile(r"^chrome-extension://([a-p]{32})$")
NONCE_HEX_RE = re.compile(r"^[0-9a-f]{32,128}$")
PAIR_ID_RE = re.compile(r"^[0-9a-f]{16}$")
BINDING_ID_RE = re.compile(r"^ext_[0-9a-f]{16}$")
PROOF_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _hmac_hex(secret_key: str, message: str) -> str:
    return hmac.new(
        secret_key.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def compute_pair_client_proof(
    pair_secret: str,
    *,
    server_id: str,
    server_nonce: str,
    client_nonce: str,
    extension_id: str,
    pair_id: str,
) -> str:
    msg = (
        f"tingbiao-pair-client|{PROTOCOL_VERSION}|{server_id}|{server_nonce}|"
        f"{client_nonce}|{extension_id}|{pair_id}"
    )
    return _hmac_hex(pair_secret, msg)


def compute_pair_server_proof(
    pair_secret: str,
    *,
    server_id: str,
    binding_id: str,
    extension_id: str,
    server_nonce: str,
    client_nonce: str,
) -> str:
    msg = (
        f"tingbiao-pair-server|{PROTOCOL_VERSION}|{server_id}|{binding_id}|"
        f"{extension_id}|{server_nonce}|{client_nonce}"
    )
    return _hmac_hex(pair_secret, msg)


def derive_binding_token(
    pair_secret: str,
    *,
    server_id: str,
    binding_id: str,
    extension_id: str,
    server_nonce: str,
    client_nonce: str,
) -> str:
    msg = (
        f"tingbiao-derive-token|{PROTOCOL_VERSION}|{server_id}|{binding_id}|"
        f"{extension_id}|{server_nonce}|{client_nonce}"
    )
    return _hmac_hex(pair_secret, msg)


def compute_auth_client_proof(
    token: str,
    *,
    server_id: str,
    binding_id: str,
    extension_id: str,
    server_nonce: str,
    client_nonce: str,
    action: str,
) -> str:
    msg = (
        f"tingbiao-auth-client|{PROTOCOL_VERSION}|{server_id}|{binding_id}|"
        f"{extension_id}|{server_nonce}|{client_nonce}|{action}"
    )
    return _hmac_hex(token, msg)


def compute_auth_server_proof(
    token: str,
    *,
    server_id: str,
    binding_id: str,
    extension_id: str,
    server_nonce: str,
    client_nonce: str,
    action: str,
) -> str:
    msg = (
        f"tingbiao-auth-server|{PROTOCOL_VERSION}|{server_id}|{binding_id}|"
        f"{extension_id}|{server_nonce}|{client_nonce}|{action}"
    )
    return _hmac_hex(token, msg)


def parse_extension_origin(origin_header: str | None) -> str | None:
    """Strictly validate chrome-extension://[a-p]{32} Origin and return extension_id."""
    if not origin_header:
        return None
    match = CHROME_EXTENSION_ORIGIN_RE.match(origin_header.strip())
    if not match:
        return None
    return match.group(1)


def is_allowed_extension_host(host_header: str | None, port: int) -> bool:
    """Strictly allow 127.0.0.1:<port> (and bare 127.0.0.1 only when port == 80)."""
    if not host_header:
        return False
    h = host_header.strip().lower()
    if h == f"127.0.0.1:{port}":
        return True
    if port == 80 and h == "127.0.0.1":
        return True
    return False


def mask_extension_id(extension_id: str | None) -> str | None:
    if not extension_id or len(extension_id) < 8:
        return None
    return f"{extension_id[:4]}…{extension_id[-4:]}"


@dataclass
class PendingPairCode:
    pair_id: str
    pair_secret: str
    created_mono: float
    expires_mono: float
    expires_at_iso: str
    attempts: int = 0
    consumed: bool = False


@dataclass
class ExtensionBinding:
    binding_id: str
    extension_id: str
    token: str
    paired_at: str
    last_seen_at: str


@dataclass
class ActiveExtensionConnection:
    ws: WebSocket
    binding_id: str
    session_id: str
    ws_token: str
    revoke_event: asyncio.Event = field(default_factory=asyncio.Event)
    revoke_reason: str = "扩展配对已在本机撤销，已立即停止收听"
    graceful_stop_requested: bool = False
    graceful_stop_done: asyncio.Event = field(default_factory=asyncio.Event)
    graceful_stop_completed_cleanly: bool = False
    graceful_stop_tail_discarded: bool = False
    graceful_stop_reason_code: str = ""
    forced_stop_reason: str = ""
    finalized_summary: dict[str, Any] | None = None


class ExtensionBridge:
    """Manages extension pairing state, mutual authentication, and active stream lifecycle."""

    def __init__(
        self,
        settings: Settings,
        session_manager: SessionManager,
        *,
        graceful_stop_timeout_sec: float = GRACEFUL_STOP_TIMEOUT_SEC,
    ) -> None:
        self.settings = settings
        self.session_manager = session_manager
        self.graceful_stop_timeout_sec = max(0.05, float(graceful_stop_timeout_sec))
        self._state_path: Path = settings.runtime_dir / "extension_pairing.json"
        self._lock = asyncio.Lock()
        self._server_id: str = ""
        self._binding: ExtensionBinding | None = None
        self._pending_pair: PendingPairCode | None = None
        self._active_conn: ActiveExtensionConnection | None = None
        self._load_or_init_state()

    @property
    def server_id(self) -> str:
        return self._server_id

    @property
    def state_path(self) -> Path:
        return self._state_path

    def _load_or_init_state(self) -> None:
        ensure_private_dir(self.settings.runtime_dir)
        loaded = False
        if self._state_path.exists():
            if self._state_path.is_symlink():
                raise ValueError("拒绝读取符号链接配对状态文件")
            ensure_private_file(self._state_path)
            try:
                raw = json.loads(self._state_path.read_text(encoding="utf-8"))
                srv_id = raw.get("server_id")
                if isinstance(srv_id, str) and re.match(r"^tb_srv_[0-9a-f]{32}$", srv_id):
                    self._server_id = srv_id
                    b = raw.get("binding")
                    if isinstance(b, dict):
                        bid = b.get("binding_id")
                        eid = b.get("extension_id")
                        tok = b.get("token")
                        paired_at = b.get("paired_at")
                        last_seen = b.get("last_seen_at")
                        if (
                            isinstance(bid, str)
                            and BINDING_ID_RE.match(bid)
                            and isinstance(eid, str)
                            and re.match(r"^[a-p]{32}$", eid)
                            and isinstance(tok, str)
                            and PROOF_HEX_RE.match(tok)
                        ):
                            self._binding = ExtensionBinding(
                                binding_id=bid,
                                extension_id=eid,
                                token=tok,
                                paired_at=str(paired_at or _utc_now_iso()),
                                last_seen_at=str(last_seen or _utc_now_iso()),
                            )
                            register_sensitive_value(tok)
                    loaded = True
            except Exception:
                logger.warning("Corrupted extension pairing state detected; resetting cleanly")

        if not loaded:
            self._server_id = f"tb_srv_{secrets.token_hex(16)}"
            self._binding = None
            self._persist_state()

    def _persist_state(self) -> None:
        ensure_private_dir(self.settings.runtime_dir)
        payload: dict[str, Any] = {
            "version": PROTOCOL_VERSION,
            "server_id": self._server_id,
            "binding": (
                {
                    "binding_id": self._binding.binding_id,
                    "extension_id": self._binding.extension_id,
                    "token": self._binding.token,
                    "paired_at": self._binding.paired_at,
                    "last_seen_at": self._binding.last_seen_at,
                }
                if self._binding is not None
                else None
            ),
        }
        write_private_text(
            self._state_path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )

    def _clear_expired_pair_code_unlocked(self) -> None:
        if self._pending_pair is None:
            return
        if (
            self._pending_pair.consumed
            or self._pending_pair.attempts >= MAX_PAIR_ATTEMPTS
            or time.monotonic() >= self._pending_pair.expires_mono
        ):
            self._pending_pair = None

    def get_public_status(self) -> dict[str, Any]:
        """Return non-sensitive pairing and bridge status for the local guidance page."""
        self._clear_expired_pair_code_unlocked()
        pending = self._pending_pair
        pending_remaining = (
            max(0, int(round(pending.expires_mono - time.monotonic())))
            if pending is not None
            else 0
        )
        active = self._active_conn
        active_sid = (
            active.session_id
            if active is not None and self.session_manager.active_session_id == active.session_id
            else None
        )
        return {
            "paired": self._binding is not None,
            "binding_id": self._binding.binding_id if self._binding else None,
            "extension_id_masked": (
                mask_extension_id(self._binding.extension_id) if self._binding else None
            ),
            "paired_at": self._binding.paired_at if self._binding else None,
            "last_seen_at": self._binding.last_seen_at if self._binding else None,
            "has_pending_pair_code": pending is not None and pending_remaining > 0,
            "pending_pair_expires_in_sec": pending_remaining,
            "active_extension_session_id": active_sid,
            "port": self.settings.port,
            "ws_endpoint": f"ws://127.0.0.1:{self.settings.port}{EXTENSION_WS_PATH}",
        }

    async def create_pair_code(self, *, ttl_sec: int = PAIR_TTL_SEC) -> dict[str, Any]:
        """Generate a single-use short-lived pairing code (returned once, never logged)."""
        bounded_ttl = max(30, min(600, int(ttl_sec)))
        async with self._lock:
            pair_id = secrets.token_hex(8)
            pair_secret = secrets.token_hex(24)
            pair_code = f"TB1.{pair_id}.{pair_secret}"
            register_sensitive_value(pair_secret)
            register_sensitive_value(pair_code)

            now_mono = time.monotonic()
            expires_at = datetime.fromtimestamp(
                time.time() + bounded_ttl, tz=timezone.utc
            ).replace(microsecond=0).isoformat()
            self._pending_pair = PendingPairCode(
                pair_id=pair_id,
                pair_secret=pair_secret,
                created_mono=now_mono,
                expires_mono=now_mono + bounded_ttl,
                expires_at_iso=expires_at,
            )
            return {
                "pair_code": pair_code,
                "expires_in_sec": bounded_ttl,
                "expires_at": expires_at,
                "port": self.settings.port,
                "status": self.get_public_status(),
            }

    async def revoke_pairing(
        self,
        *,
        reason: str = "扩展配对已在本机撤销，已立即停止并保存已录内容",
    ) -> dict[str, Any]:
        """Revoke persisted pairing immediately and halt only an active extension-owned session."""
        active_to_stop: ActiveExtensionConnection | None = None
        was_paired = False
        async with self._lock:
            was_paired = self._binding is not None
            self._binding = None
            self._pending_pair = None
            self._persist_state()
            active_to_stop = self._active_conn
            if active_to_stop is not None:
                active_to_stop.revoke_reason = reason
                active_to_stop.revoke_event.set()

        stopped_session_id: str | None = None
        if active_to_stop is not None:
            stopped_session_id = active_to_stop.session_id
            try:
                await active_to_stop.ws.send_json(
                    {
                        "type": "revoked",
                        "code": "pairing_revoked",
                        "reason": reason,
                    }
                )
            except Exception:
                pass
            try:
                await active_to_stop.ws.close(code=1008, reason="pairing_revoked")
            except Exception:
                pass
            summary = await self.session_manager.handle_tab_audio_disconnected(
                active_to_stop.session_id,
                reason=reason,
                ws_token=active_to_stop.ws_token,
            )
            if summary is not None:
                active_to_stop.finalized_summary = summary
            active_to_stop.graceful_stop_completed_cleanly = False
            active_to_stop.graceful_stop_tail_discarded = True
            active_to_stop.graceful_stop_done.set()

        return {
            "revoked": True,
            "was_paired": was_paired,
            "stopped_session_id": stopped_session_id,
            "status": self.get_public_status(),
        }

    async def _finalize_conn_and_signal(
        self,
        conn: ActiveExtensionConnection,
        *,
        reason: str,
        clean_stop: bool,
        tail_discarded: bool,
        reason_code: str,
    ) -> None:
        """Finalize the exact extension session outside the dying WS task and wake any stopper."""
        try:
            summary = await self.session_manager.handle_tab_audio_disconnected(
                conn.session_id,
                reason=reason,
                ws_token=conn.ws_token,
            )
            if summary is not None:
                conn.finalized_summary = summary
            conn.graceful_stop_reason_code = reason_code
            conn.graceful_stop_tail_discarded = tail_discarded
            conn.graceful_stop_completed_cleanly = (
                clean_stop
                and not tail_discarded
                and not conn.revoke_event.is_set()
                and summary is not None
            )
        finally:
            conn.graceful_stop_done.set()

    async def stop_matching_session(
        self,
        *,
        expected_session_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Coordinate a bounded graceful stop when `/api/sessions/stop` targets the active extension.

        - If no session is active, or `expected_session_id` does not match the active session,
          or the active session is not owned by the connected extension, returns None so caller
          keeps standard `stop_active_session` (including 409 mismatch checks).
        - Pins `target_sid` before waiting and re-verifies `target_sid` after waiting so a stale
          stop request can NEVER stop a newer session.
        """
        active_sid = self.session_manager.active_session_id
        if active_sid is None:
            return None
        if expected_session_id is not None and active_sid != expected_session_id:
            return None

        send_request = False
        async with self._lock:
            conn = self._active_conn
            if conn is None or conn.session_id != active_sid:
                return None
            target_conn = conn
            if not conn.revoke_event.is_set() and not conn.graceful_stop_requested:
                conn.graceful_stop_requested = True
                send_request = True

        target_sid = target_conn.session_id
        send_failed = False
        if send_request:
            try:
                await target_conn.ws.send_json(
                    {
                        "type": "stop_request",
                        "session_id": target_sid,
                        "reason_code": "workbench_stop",
                        "flush_tail": True,
                        "reason": "听标工作台请求正常停止并保存，请确认原标签页后尝试静音并刷新尾段音频",
                    }
                )
            except Exception:
                send_failed = True

        timed_out = False
        if not send_failed:
            try:
                await asyncio.wait_for(
                    target_conn.graceful_stop_done.wait(),
                    timeout=self.graceful_stop_timeout_sec,
                )
            except asyncio.TimeoutError:
                timed_out = True

        # Re-check strictly for target_sid only; NEVER disturb any newer session.
        if target_conn.graceful_stop_done.is_set():
            summary = target_conn.finalized_summary
            if summary is None:
                try:
                    summary = self.session_manager.db.get_session_summary(target_sid)
                except Exception:
                    summary = None
            if target_conn.revoke_event.is_set():
                return {
                    "session": summary,
                    "stopped": summary is not None,
                    "graceful_stop": False,
                    "tail_may_be_truncated": True,
                    "warning": "收尾期间扩展配对已撤销，已立即停止并保存此前落盘内容，未刷新撤销后的尾段。",
                }
            if target_conn.graceful_stop_completed_cleanly:
                return {
                    "session": summary,
                    "stopped": summary is not None,
                    "graceful_stop": True,
                    "tail_may_be_truncated": False,
                }
            if target_conn.graceful_stop_tail_discarded and target_conn.graceful_stop_reason_code in {
                "navigation",
                "reload",
                "tab_replaced",
            }:
                return {
                    "session": summary,
                    "stopped": summary is not None,
                    "graceful_stop": False,
                    "tail_may_be_truncated": True,
                    "warning": "收尾前检测到目标标签页已发生跳转、刷新或替换，已舍弃尾部缓冲并保存此前内容，未对变更后的页面执行静音。",
                }
            return {
                "session": summary,
                "stopped": summary is not None,
                "graceful_stop": False,
                "tail_may_be_truncated": True,
                "warning": "扩展在收尾期间提前断开或未完成尾段刷新，已保存已落盘内容，最后约 0.8 秒尾段可能缺失。",
            }

        # Bounded timeout or send failure fallback: force-stop ONLY target_sid.
        fallback_reason = (
            "已从工作台超时降级停止并保存（扩展未在限定时间内完成尾段刷新，最后约 0.8 秒音频可能缺失，请手动检查原标签页播放与静音状态）"
            if timed_out
            else "已从工作台强制停止并保存（向扩展发送收尾请求失败，最后约 0.8 秒音频可能缺失，请手动检查原标签页播放与静音状态）"
        )
        warning_text = (
            "扩展未在限定时间内响应正常收尾，已超时降级停止并保存；最后约 0.8 秒尾段音频可能缺失，请手动检查原标签页播放与静音状态。"
            if timed_out
            else "向扩展发送正常收尾请求失败，已降级停止并保存；最后约 0.8 秒尾段音频可能缺失，请手动检查原标签页播放与静音状态。"
        )

        target_conn.forced_stop_reason = fallback_reason
        summary = None
        if self.session_manager.active_session_id == target_sid:
            try:
                summary = await self.session_manager.stop_active_session(
                    fallback_reason,
                    expected_session_id=target_sid,
                )
            except ValueError:
                # target_sid already ended and a different session is active; NEVER stop the new one.
                summary = None

        if not target_conn.graceful_stop_done.is_set():
            try:
                await asyncio.wait_for(target_conn.graceful_stop_done.wait(), timeout=0.3)
            except asyncio.TimeoutError:
                pass

        if summary is None:
            summary = target_conn.finalized_summary
            if summary is None:
                try:
                    summary = self.session_manager.db.get_session_summary(target_sid)
                except Exception:
                    summary = None

        async with self._lock:
            if self._active_conn is target_conn:
                self._active_conn = None

        try:
            await target_conn.ws.close(code=1000, reason="stop_timeout")
        except Exception:
            pass

        return {
            "session": summary,
            "stopped": summary is not None,
            "graceful_stop": False,
            "tail_may_be_truncated": True,
            "warning": warning_text,
        }

    async def shutdown(self) -> None:
        """Notify any connected extension on server shutdown."""
        async with self._lock:
            conn = self._active_conn
        if conn is not None:
            try:
                await conn.ws.send_json(
                    {
                        "type": "stopped",
                        "code": "server_shutdown",
                        "reason": "本机听标服务正在关闭，已保存已录内容",
                    }
                )
            except Exception:
                pass
            try:
                await conn.ws.close(code=1001, reason="server_shutdown")
            except Exception:
                pass

    async def _complete_pairing(
        self,
        *,
        extension_id: str,
        server_nonce: str,
        pair_id: str,
        client_nonce: str,
        client_proof: str,
    ) -> tuple[bool, dict[str, Any], ActiveExtensionConnection | None]:
        """Validate one-time pair proof and issue persistent binding."""
        old_conn_to_stop: ActiveExtensionConnection | None = None
        async with self._lock:
            self._clear_expired_pair_code_unlocked()
            pending = self._pending_pair
            if pending is None:
                return (
                    False,
                    {
                        "code": "pair_expired",
                        "message": "配对串不存在或已过期，请在本机引导页重新点击生成",
                    },
                    None,
                )

            if not (
                isinstance(pair_id, str)
                and PAIR_ID_RE.match(pair_id)
                and isinstance(client_nonce, str)
                and NONCE_HEX_RE.match(client_nonce)
                and isinstance(client_proof, str)
                and PROOF_HEX_RE.match(client_proof)
            ):
                pending.attempts += 1
                self._clear_expired_pair_code_unlocked()
                return (
                    False,
                    {
                        "code": "pair_invalid",
                        "message": "配对请求格式无效，请检查粘贴的配对串是否完整",
                    },
                    None,
                )

            id_ok = hmac.compare_digest(pending.pair_id, pair_id)
            expected_proof = compute_pair_client_proof(
                pending.pair_secret,
                server_id=self._server_id,
                server_nonce=server_nonce,
                client_nonce=client_nonce,
                extension_id=extension_id,
                pair_id=pending.pair_id,
            )
            proof_ok = hmac.compare_digest(expected_proof, client_proof)
            if not (id_ok and proof_ok):
                pending.attempts += 1
                self._clear_expired_pair_code_unlocked()
                return (
                    False,
                    {
                        "code": "pair_invalid",
                        "message": "配对串校验未通过或已失效，请重新生成配对串",
                    },
                    None,
                )

            # Strictly consume one-time pairing code immediately
            pending.consumed = True
            self._pending_pair = None

            binding_id = f"ext_{secrets.token_hex(8)}"
            derived_token = derive_binding_token(
                pending.pair_secret,
                server_id=self._server_id,
                binding_id=binding_id,
                extension_id=extension_id,
                server_nonce=server_nonce,
                client_nonce=client_nonce,
            )
            register_sensitive_value(derived_token)
            server_proof = compute_pair_server_proof(
                pending.pair_secret,
                server_id=self._server_id,
                binding_id=binding_id,
                extension_id=extension_id,
                server_nonce=server_nonce,
                client_nonce=client_nonce,
            )

            now_iso = _utc_now_iso()
            self._binding = ExtensionBinding(
                binding_id=binding_id,
                extension_id=extension_id,
                token=derived_token,
                paired_at=now_iso,
                last_seen_at=now_iso,
            )
            self._persist_state()

            if self._active_conn is not None:
                old_conn_to_stop = self._active_conn
                old_conn_to_stop.revoke_reason = "扩展已重新配对，旧连接已自动停止并保存"
                old_conn_to_stop.revoke_event.set()

            return (
                True,
                {
                    "type": "pair_ok",
                    "binding_id": binding_id,
                    "server_id": self._server_id,
                    "server_proof": server_proof,
                },
                old_conn_to_stop,
            )

    async def _verify_auth(
        self,
        *,
        extension_id: str,
        server_nonce: str,
        binding_id: str,
        client_nonce: str,
        client_proof: str,
        action: str,
    ) -> tuple[bool, str | None, str]:
        """Verify persistent binding + extension_id + HMAC proof.

        Returns (ok, server_proof_or_none, error_message).
        """
        async with self._lock:
            binding = self._binding
            if binding is None:
                return False, None, "扩展尚未配对或配对已撤销，请先在本机引导页完成配对"
            if action not in {"capture", "verify"}:
                return False, None, "不支持的认证操作类型"
            if not (
                isinstance(binding_id, str)
                and BINDING_ID_RE.match(binding_id)
                and isinstance(client_nonce, str)
                and NONCE_HEX_RE.match(client_nonce)
                and isinstance(client_proof, str)
                and PROOF_HEX_RE.match(client_proof)
            ):
                return False, None, "认证参数格式无效，请重新配对"

            bid_ok = hmac.compare_digest(binding.binding_id, binding_id)
            eid_ok = hmac.compare_digest(binding.extension_id, extension_id)
            expected_proof = compute_auth_client_proof(
                binding.token,
                server_id=self._server_id,
                binding_id=binding.binding_id,
                extension_id=binding.extension_id,
                server_nonce=server_nonce,
                client_nonce=client_nonce,
                action=action,
            )
            proof_ok = hmac.compare_digest(expected_proof, client_proof)
            if not (bid_ok and eid_ok and proof_ok):
                return False, None, "扩展身份或配对凭据校验失败，请在本机引导页重新配对"

            binding.last_seen_at = _utc_now_iso()
            self._persist_state()
            server_proof = compute_auth_server_proof(
                binding.token,
                server_id=self._server_id,
                binding_id=binding.binding_id,
                extension_id=binding.extension_id,
                server_nonce=server_nonce,
                client_nonce=client_nonce,
                action=action,
            )
            return True, server_proof, ""

    async def handle_ws(self, ws: WebSocket) -> None:
        """Handle `/ws/extension-audio` connections with strict Origin/Host and mutual auth."""
        # 1. Strict Host + chrome-extension://[a-p]{32} Origin + forbid query strings (no secrets in URL)
        if ws.query_params:
            await ws.close(code=1008, reason="Query parameters are not allowed")
            return
        if not is_allowed_extension_host(ws.headers.get("host"), self.settings.port):
            await ws.close(code=1008, reason="Forbidden host")
            return
        extension_id = parse_extension_origin(ws.headers.get("origin"))
        if extension_id is None:
            await ws.close(code=1008, reason="Forbidden origin")
            return

        await ws.accept()
        server_nonce = secrets.token_hex(32)
        try:
            await ws.send_json(
                {
                    "type": "hello",
                    "protocol": PROTOCOL_VERSION,
                    "server_id": self._server_id,
                    "server_nonce": server_nonce,
                }
            )
            raw_handshake = await asyncio.wait_for(ws.receive_text(), timeout=HANDSHAKE_TIMEOUT_SEC)
            msg = json.loads(raw_handshake)
            if not isinstance(msg, dict):
                raise ValueError("Invalid handshake payload")
        except (WebSocketDisconnect, asyncio.TimeoutError, ValueError, json.JSONDecodeError):
            try:
                await ws.close(code=1008, reason="Invalid or timed out handshake")
            except Exception:
                pass
            return

        msg_type = msg.get("type")

        # 2. One-time pairing flow
        if msg_type == "pair_request":
            ok, resp, old_conn = await self._complete_pairing(
                extension_id=extension_id,
                server_nonce=server_nonce,
                pair_id=str(msg.get("pair_id") or ""),
                client_nonce=str(msg.get("client_nonce") or ""),
                client_proof=str(msg.get("client_proof") or ""),
            )
            if old_conn is not None:
                try:
                    await old_conn.ws.send_json(
                        {
                            "type": "revoked",
                            "code": "repaired",
                            "reason": old_conn.revoke_reason,
                        }
                    )
                except Exception:
                    pass
                try:
                    await old_conn.ws.close(code=1008, reason="repaired")
                except Exception:
                    pass
                await self.session_manager.handle_tab_audio_disconnected(
                    old_conn.session_id,
                    reason=old_conn.revoke_reason,
                    ws_token=old_conn.ws_token,
                )

            if not ok:
                try:
                    await ws.send_json({"type": "error", **resp})
                    await ws.close(code=1008, reason=str(resp.get("code", "pair_invalid")))
                except Exception:
                    pass
                return

            try:
                await ws.send_json(resp)
                await ws.close(code=1000, reason="paired")
            except Exception:
                pass
            return

        # 3. Authenticated verify or audio capture flow
        if msg_type != "auth":
            try:
                await ws.send_json(
                    {
                        "type": "error",
                        "code": "unsupported_message",
                        "message": "握手协议错误，仅支持 pair_request 或 auth",
                    }
                )
                await ws.close(code=1008, reason="Unsupported handshake")
            except Exception:
                pass
            return

        action = str(msg.get("action") or "capture")
        binding_id = str(msg.get("binding_id") or "")
        ok, server_proof, err_msg = await self._verify_auth(
            extension_id=extension_id,
            server_nonce=server_nonce,
            binding_id=binding_id,
            client_nonce=str(msg.get("client_nonce") or ""),
            client_proof=str(msg.get("client_proof") or ""),
            action=action,
        )
        if not ok or server_proof is None:
            try:
                await ws.send_json(
                    {
                        "type": "error",
                        "code": "auth_failed",
                        "message": err_msg,
                    }
                )
                await ws.close(code=1008, reason="auth_failed")
            except Exception:
                pass
            return

        if action == "verify":
            try:
                await ws.send_json(
                    {
                        "type": "auth_ok",
                        "server_id": self._server_id,
                        "binding_id": binding_id,
                        "server_proof": server_proof,
                        "busy": self.session_manager.active_session_id is not None,
                    }
                )
                await ws.close(code=1000, reason="verified")
            except Exception:
                pass
            return

        # Validate audio stream parameters
        raw_sr = msg.get("sample_rate", 16000)
        try:
            sample_rate = int(raw_sr)
        except (TypeError, ValueError):
            sample_rate = 0
        fmt = str(msg.get("fmt") or "int16")
        if not (8000 <= sample_rate <= 192000) or fmt not in {"int16", "float32"}:
            try:
                await ws.send_json(
                    {
                        "type": "error",
                        "code": "invalid_audio_format",
                        "message": "音频采样率或格式不受支持",
                    }
                )
                await ws.close(code=1008, reason="invalid_audio_format")
            except Exception:
                pass
            return

        # Start real tab_audio session only when server is idle; NEVER disturb an existing session on failure.
        session_id: str | None = None
        ws_token: str | None = None
        conn: ActiveExtensionConnection | None = None
        try:
            summary = await self.session_manager.start_tab_audio_session(EXTENSION_SOURCE_LABEL)
            session_id = str(summary["id"])
            ws_token = self.session_manager.attach_tab_audio_stream(session_id)
        except RuntimeError as exc:
            err_text = redact_secrets(str(exc))
            code = "busy" if "正在进行" in err_text else "engine_unavailable"
            if session_id is not None and ws_token is None:
                # Defensive cleanup if attach ever failed after start
                await self.session_manager.handle_tab_audio_disconnected(
                    session_id,
                    reason="扩展音频流绑定失败，已释放会话",
                )
            try:
                await ws.send_json({"type": "error", "code": code, "message": err_text})
                await ws.close(code=1008, reason=code)
            except Exception:
                pass
            return

        stop_event = self.session_manager.get_tab_audio_stop_event(session_id, ws_token)
        if stop_event is None:
            await self.session_manager.handle_tab_audio_disconnected(
                session_id,
                reason="会话状态异常，已释放",
                ws_token=ws_token,
            )
            try:
                await ws.close(code=1011, reason="session_state_error")
            except Exception:
                pass
            return

        conn = ActiveExtensionConnection(
            ws=ws,
            binding_id=binding_id,
            session_id=session_id,
            ws_token=ws_token,
        )
        async with self._lock:
            # Verify binding wasn't revoked during session startup
            if self._binding is None or not hmac.compare_digest(self._binding.binding_id, binding_id):
                revoked_during_start = True
            else:
                revoked_during_start = False
                self._active_conn = conn

        if revoked_during_start:
            await self.session_manager.handle_tab_audio_disconnected(
                session_id,
                reason="扩展配对已撤销，已阻止启动收听",
                ws_token=ws_token,
            )
            try:
                await ws.send_json(
                    {
                        "type": "revoked",
                        "code": "pairing_revoked",
                        "reason": "扩展配对已撤销，已阻止启动收听",
                    }
                )
                await ws.close(code=1008, reason="pairing_revoked")
            except Exception:
                pass
            return

        stop_reason = "扩展连接已断开，已保存已录内容"
        received_client_stop = False
        client_tail_discarded = False
        client_reason_code = ""
        first_frame = True
        try:
            await ws.send_json(
                {
                    "type": "session_ready",
                    "session_id": session_id,
                    "server_id": self._server_id,
                    "server_proof": server_proof,
                    "source_label": EXTENSION_SOURCE_LABEL,
                }
            )

            while True:
                recv_task = asyncio.create_task(ws.receive())
                stop_task = asyncio.create_task(stop_event.wait())
                revoke_task = asyncio.create_task(conn.revoke_event.wait())
                done, pending_tasks = await asyncio.wait(
                    {recv_task, stop_task, revoke_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending_tasks:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass

                if revoke_task in done:
                    stop_reason = conn.revoke_reason
                    client_tail_discarded = True
                    break

                if stop_task in done:
                    stop_reason = conn.forced_stop_reason or "工作台或服务端已停止本次收听"
                    stop_code = "stop_timeout" if conn.forced_stop_reason else "session_stopped"
                    client_tail_discarded = True
                    try:
                        await ws.send_json(
                            {
                                "type": "stopped",
                                "code": stop_code,
                                "reason": stop_reason,
                            }
                        )
                        await ws.close(code=1000, reason=stop_code)
                    except Exception:
                        pass
                    break

                frame = recv_task.result()
                is_first_frame, first_frame = first_frame, False
                frame_type = frame.get("type")
                if frame_type == "websocket.disconnect":
                    break

                if conn.revoke_event.is_set():
                    stop_reason = conn.revoke_reason
                    client_tail_discarded = True
                    break

                raw_bytes = frame.get("bytes")
                if raw_bytes:
                    if len(raw_bytes) > MAX_AUDIO_FRAME_BYTES:
                        stop_reason = "扩展音频帧超出大小限制，已停止并保存已录内容"
                        try:
                            await ws.send_json(
                                {
                                    "type": "error",
                                    "code": "frame_too_large",
                                    "message": stop_reason,
                                }
                            )
                            await ws.close(code=1009, reason="frame_too_large")
                        except Exception:
                            pass
                        break
                    try:
                        res = await self.session_manager.ingest_tab_audio_bytes(
                            session_id,
                            raw_bytes,
                            src_sample_rate=sample_rate,
                            sample_format=fmt,
                            ws_token=ws_token,
                        )
                    except RuntimeError as exc:
                        stop_reason = redact_secrets(str(exc))
                        try:
                            await ws.send_json(
                                {
                                    "type": "error",
                                    "code": "ingest_stopped",
                                    "message": stop_reason,
                                }
                            )
                        except Exception:
                            pass
                        break
                    if res["backpressure"]:
                        await ws.send_json({"type": "backpressure", "data": res})
                elif frame.get("text"):
                    try:
                        ctrl = json.loads(frame["text"])
                    except Exception:
                        continue
                    if not isinstance(ctrl, dict):
                        continue
                    ctype = ctrl.get("type")
                    if ctype == "bilibili_room":
                        # Optional on older clients. Never accept a later relabel,
                        # page text, source URL, cookies, or other client metadata.
                        if is_first_frame and ctrl.keys() == {"type", "room_id"}:
                            await self.session_manager.bind_extension_room(
                                session_id, ws_token, ctrl["room_id"]
                            )
                    elif ctype == "stop":
                        reason_code = str(ctrl.get("reason_code") or "manual").strip()
                        client_reason_code = reason_code
                        client_tail_discarded = bool(ctrl.get("discard_tail", False))
                        received_client_stop = True
                        stop_reason = EXTENSION_STOP_REASONS.get(
                            reason_code,
                            "扩展已停止收听并保存",
                        )
                        try:
                            await ws.send_json(
                                {
                                    "type": "stop_ack",
                                    "session_id": session_id,
                                    "reason": stop_reason,
                                }
                            )
                            await ws.close(code=1000, reason="stopped")
                        except Exception:
                            pass
                        break
                    elif ctype == "ping":
                        await ws.send_json({"type": "pong"})
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("Extension WS closed: %s", redact_secrets(str(exc)))
        finally:
            async with self._lock:
                if self._active_conn is conn:
                    self._active_conn = None
            # Finalize outside the dying WS task so disconnect cancellation cannot abort flush/save
            asyncio.create_task(
                self._finalize_conn_and_signal(
                    conn,
                    reason=stop_reason,
                    clean_stop=received_client_stop,
                    tail_discarded=client_tail_discarded,
                    reason_code=client_reason_code,
                ),
                name=f"finalize-ext-{session_id}",
            )


def register_extension_routes(app: FastAPI, bridge: ExtensionBridge) -> None:
    """Attach same-origin pairing management APIs and dedicated extension audio WebSocket."""

    @app.get("/api/extension/status")
    async def api_extension_status() -> JSONResponse:
        return JSONResponse(
            content=bridge.get_public_status(),
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/extension/pair-code")
    async def api_extension_create_pair_code() -> JSONResponse:
        payload = await bridge.create_pair_code()
        return JSONResponse(
            content=payload,
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/extension/revoke")
    async def api_extension_revoke() -> JSONResponse:
        payload = await bridge.revoke_pairing()
        return JSONResponse(
            content=payload,
            headers={"Cache-Control": "no-store"},
        )

    @app.websocket(EXTENSION_WS_PATH)
    async def ws_extension_audio(ws: WebSocket) -> None:
        await bridge.handle_ws(ws)

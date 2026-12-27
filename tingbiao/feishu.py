"""Feishu custom bot webhook notifier with HMAC-SHA256 signing, cooldown, merge, and async queue."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Literal

import httpx

from tingbiao.db import Database
from tingbiao.security import redact_secrets, validate_feishu_webhook_url

logger = logging.getLogger("tingbiao.feishu")

# Feishu rate-limit business codes (e.g. 11232 frequency limit, 9499 rate limit)
RATE_LIMIT_CODES = frozenset({11232, 9499, 99991400})

_FEISHU_AT_PAIR_RE = re.compile(r"<\s*at\b[^>]*>.*?<\s*/\s*at\s*>", re.IGNORECASE | re.DOTALL)
_FEISHU_AT_SINGLE_RE = re.compile(r"<\s*/?\s*at\b[^>]*>", re.IGNORECASE)


def sanitize_feishu_text(text: str) -> str:
    """Strip Feishu <at ...> mention tags (including @all) so untrusted text cannot ping everyone."""
    if not text:
        return ""
    cleaned = text
    for _ in range(5):
        updated = _FEISHU_AT_PAIR_RE.sub("", cleaned)
        updated = _FEISHU_AT_SINGLE_RE.sub("", updated)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


def _build_notification_excerpt(
    segment_text: str,
    hits: list[dict[str, Any]],
    *,
    max_len: int = 160,
) -> str:
    """Build a complete notification excerpt preserving full cross-segment keyword context."""
    cross_parts: list[str] = []
    seen_parts: set[str] = set()

    for h in hits:
        if h.get("cross_segment"):
            snip = str(h.get("snippet") or "").strip()
            if snip and snip not in seen_parts:
                seen_parts.add(snip)
                cross_parts.append(snip)

    if cross_parts:
        combined = " / ".join(cross_parts)
        for h in hits:
            if not h.get("cross_segment"):
                needle = str(h.get("matched_text") or h.get("keyword_term") or "").strip()
                if needle and needle not in combined:
                    extra = str(h.get("snippet") or segment_text or "").strip()
                    if extra and extra not in seen_parts:
                        seen_parts.add(extra)
                        combined = f"{combined} / {extra}"
        excerpt = combined
    else:
        excerpt = (segment_text or "").strip()
        if not excerpt:
            for h in hits:
                snip = str(h.get("snippet") or "").strip()
                if snip:
                    excerpt = snip
                    break

    excerpt = sanitize_feishu_text(excerpt).strip()
    if len(excerpt) > max_len:
        excerpt = excerpt[:max_len] + "…"
    return excerpt


def format_audio_ms(ms: int) -> str:
    total_sec = max(0, int(ms // 1000))
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    seconds = total_sec % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def compute_feishu_sign(timestamp_sec: str, secret: str) -> str:
    """Compute Feishu Custom Bot v2 HMAC-SHA256 signature.

    Per Feishu official documentation:
    string_to_sign = f"{timestamp}\\n{secret}"
    hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    sign = base64.b64encode(hmac_code).decode("utf-8")
    """
    string_to_sign = f"{timestamp_sec}\n{secret}"
    hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


@dataclass(frozen=True)
class BilibiliRoomLink:
    """Public, immutable snapshot for a single delivery, including its retries."""

    room_id: str
    anchor: str = ""
    title: str = ""

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[1-9][0-9]{0,11}", self.room_id):
            raise ValueError("直播间编号无效")

    @classmethod
    def from_source(
        cls, url: str | None, anchor: str = "", title: str = ""
    ) -> BilibiliRoomLink | None:
        # Never forward an arbitrary URL, a playback address, or its query.
        match = re.fullmatch(r"https://live\.bilibili\.com/([1-9][0-9]{0,11})", url or "")
        return cls(match[1], anchor, title) if match else None

    @property
    def url(self) -> str:
        return f"https://live.bilibili.com/{self.room_id}"


def _room_text(text: str, limit: int) -> str:
    # Room names and titles are untrusted. Never interpolate them into markup.
    plain = re.sub(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]", " ", text)
    return " ".join(sanitize_feishu_text(plain).split())[:limit]


def build_feishu_payload(
    *,
    title: str,
    lines: list[str],
    secret: str = "",
    timestamp_sec: int | None = None,
    room: BilibiliRoomLink | None = None,
) -> dict[str, Any]:
    safe_title = sanitize_feishu_text(title)
    safe_lines = [sanitize_feishu_text(line) for line in lines]
    if room is not None:
        anchor = _room_text(room.anchor, 64)
        room_title = _room_text(room.title, 160)
        heading = anchor or f"B 站直播间 {room.room_id}"
        link_text = f"{room_title}  ·  进入直播间 →" if room_title else "进入直播间 →"
        paragraphs = [
            [{"tag": "a", "text": link_text, "href": room.url}],
            *[[{"tag": "text", "text": line}] for line in safe_lines],
        ]
        payload: dict[str, Any] = {
            "msg_type": "post",
            "content": {"post": {"zh_cn": {"title": safe_title + heading, "content": paragraphs}}},
        }
    else:
        payload = {"msg_type": "text", "content": {"text": "\n".join([safe_title, *safe_lines])}}
    if secret:
        ts = str(int(time.time()) if timestamp_sec is None else int(timestamp_sec))
        payload["timestamp"] = ts
        payload["sign"] = compute_feishu_sign(ts, secret)
    return payload


_AttemptResult = tuple[Literal["sent", "failed", "uncertain"], int | None, int | None, str]
_UNCONFIRMED = "消息可能已经送达。为避免重复，本次不再自动重发，请在飞书群里核对。"


@dataclass
class _DeliveryTask:
    notification_id: int
    session_id: str | None
    webhook_url: str
    secret: str
    title: str
    lines: list[str]
    enqueued_mono: float
    room: BilibiliRoomLink | None = None
    keyword_ids: tuple[int, ...] = ()
    config_generation: int = 0


@dataclass
class _ActiveDelivery:
    task: _DeliveryTask
    cancel_event: asyncio.Event
    request_task: asyncio.Task[_AttemptResult] | None = None
    cancel_reason: str | None = None
    finalized: bool = False


class FeishuNotifier:
    """Asynchronous, non-blocking Feishu delivery worker with bounded concurrency, cooldown & retry."""

    MAX_ATTEMPTS = 3
    RETRY_DELAYS_SEC = (1.0, 2.5)
    MAX_QUEUE_SIZE = 200
    MAX_CONCURRENCY = 4
    MAX_DELIVERY_AGE_SEC = 60.0

    def __init__(
        self,
        db: Database,
        *,
        allow_test_loopback: bool = False,
        on_notification_update: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        http_timeout_sec: float = 8.0,
        retry_delays_sec: tuple[float, ...] | None = None,
        max_concurrency: int | None = None,
        max_queue_size: int | None = None,
        max_delivery_age_sec: float | None = None,
    ) -> None:
        self.db = db
        self.allow_test_loopback = allow_test_loopback
        self._on_update = on_notification_update
        self._http_timeout = http_timeout_sec
        self._retry_delays = retry_delays_sec if retry_delays_sec is not None else self.RETRY_DELAYS_SEC
        self._max_concurrency = max(
            1, int(self.MAX_CONCURRENCY if max_concurrency is None else max_concurrency)
        )
        self._max_queue_size = max(
            1, int(self.MAX_QUEUE_SIZE if max_queue_size is None else max_queue_size)
        )
        self._max_delivery_age_sec = (
            float(self.MAX_DELIVERY_AGE_SEC)
            if max_delivery_age_sec is None
            else max(0.0, float(max_delivery_age_sec))
        )
        self._queue: asyncio.Queue[_DeliveryTask] = asyncio.Queue(maxsize=self._max_queue_size)
        self._worker_tasks: list[asyncio.Task[None]] = []
        # Per-keyword cooldown map: keyword_id -> cooldown_until_mono / owning notification_id
        self._cooldown_until: dict[int, float] = {}
        self._cooldown_owner: dict[int, int] = {}
        self._config_generation: int = 0
        self._cancelled_sessions: set[str] = set()
        self._active_deliveries: dict[int, _ActiveDelivery] = {}
        self._rate_limit_until: float = 0.0
        self._stopping: bool = False
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        self._stopping = False
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._http_timeout,
                trust_env=not self.allow_test_loopback,
            )
        self._worker_tasks = [t for t in self._worker_tasks if not t.done()]
        while len(self._worker_tasks) < self._max_concurrency:
            idx = len(self._worker_tasks) + 1
            self._worker_tasks.append(
                asyncio.create_task(self._worker_loop(), name=f"feishu-notifier-{idx}")
            )

    async def stop(self) -> None:
        self._stopping = True
        active_entries = list(self._active_deliveries.values())
        for active in active_entries:
            active.cancel_event.set()
            if active.request_task is not None and not active.request_task.done():
                active.request_task.cancel()

        workers = [w for w in self._worker_tasks if not w.done()]
        for w in workers:
            w.cancel()
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        self._worker_tasks.clear()
        self._active_deliveries.clear()

        # Mark any uncompleted queued/active tasks failed so restart never sees permanent pending
        unfinished: list[_DeliveryTask] = [
            active.task
            for active in active_entries
            if not active.finalized and not active.cancel_reason
        ]
        while True:
            try:
                t = self._queue.get_nowait()
                self._queue.task_done()
                unfinished.append(t)
            except asyncio.QueueEmpty:
                break
        for t in unfinished:
            self._release_cooldown_for_task(t)
            try:
                if self.db.notification_exists(t.notification_id):
                    self.db.update_notification(
                        t.notification_id,
                        status="failed",
                        error_message="服务已停止，未发送的提醒已中止",
                    )
            except Exception:
                pass

        self._rate_limit_until = 0.0
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._stopping = False

    def reset_cooldowns(self) -> None:
        self._cooldown_until.clear()
        self._cooldown_owner.clear()

    def _release_cooldown_for_task(self, task: _DeliveryTask) -> None:
        for kid in task.keyword_ids:
            if self._cooldown_owner.get(kid) == task.notification_id:
                self._cooldown_until.pop(kid, None)
                self._cooldown_owner.pop(kid, None)

    def _cancel_active_delivery(self, active: _ActiveDelivery, *, reason: str | None = None) -> None:
        if reason is not None:
            active.cancel_reason = reason
        active.cancel_event.set()
        if active.request_task is not None and not active.request_task.done():
            active.request_task.cancel()
        self._release_cooldown_for_task(active.task)

    def _drain_matching_tasks(self, predicate: Callable[[_DeliveryTask], bool]) -> list[_DeliveryTask]:
        removed: list[_DeliveryTask] = []
        kept: list[_DeliveryTask] = []
        while True:
            try:
                t = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if predicate(t):
                removed.append(t)
            else:
                kept.append(t)
        for t in kept:
            try:
                self._queue.put_nowait(t)
                self._queue.task_done()
            except asyncio.QueueFull:
                removed.append(t)
        for _ in removed:
            self._queue.task_done()
        return removed

    def cancel_session_notifications(self, session_id: str) -> None:
        """Stop all queued or in-flight/retrying deliveries belonging to a deleted/cancelled session."""
        if not session_id:
            return
        self._cancelled_sessions.add(session_id)
        if len(self._cancelled_sessions) > 512:
            # Keep memory bounded; DB existence check remains the final source of truth
            self._cancelled_sessions.clear()
            self._cancelled_sessions.add(session_id)

        for active in list(self._active_deliveries.values()):
            if active.task.session_id == session_id:
                self._cancel_active_delivery(active)

        removed = self._drain_matching_tasks(lambda t: t.session_id == session_id)
        for t in removed:
            self._release_cooldown_for_task(t)
        try:
            self.db.fail_pending_notifications(
                session_id=session_id,
                reason="会话已取消或删除，提醒已中止",
            )
        except Exception:
            pass

    def on_config_cleared(
        self,
        reason: str = "飞书配置已清除或变更，已取消待发与重试通知",
    ) -> None:
        """Cancel all pending/in-flight/retrying deliveries when Feishu config is cleared or replaced."""
        self._config_generation += 1
        self._rate_limit_until = 0.0
        self.reset_cooldowns()
        for active in list(self._active_deliveries.values()):
            self._cancel_active_delivery(active, reason=reason)
        removed = self._drain_matching_tasks(lambda _t: True)
        for t in removed:
            try:
                self.db.update_notification(
                    t.notification_id,
                    status="failed",
                    error_message=reason,
                )
            except Exception:
                pass
        try:
            self.db.fail_pending_notifications(reason=reason)
        except Exception:
            pass

    async def _emit(self, record: dict[str, Any] | None) -> None:
        if record is None:
            return
        if self._on_update is not None:
            try:
                await self._on_update(record)
            except Exception:
                logger.exception("Notification update callback failed")

    async def dispatch_segment_hits(
        self,
        *,
        session_id: str,
        source_label: str,
        source_url: str | None,
        segment_text: str,
        hits: list[dict[str, Any]],
        asr_latency_ms: int = 0,
        room_anchor: str = "",
        room_title: str = "",
    ) -> list[dict[str, Any]]:
        """Evaluate finalized segment hits for Feishu alerts (merge + per-keyword cooldown)."""
        alert_hits = [h for h in hits if h.get("notify")]
        if not alert_hits:
            return []

        cfg = self.db.get_feishu_config_raw()
        webhook_url = cfg["webhook_url"]
        secret = cfg["secret"]
        cooldown_sec = int(cfg["cooldown_sec"])

        records: list[dict[str, Any]] = []
        now_mono = time.monotonic()
        all_excerpt = _build_notification_excerpt(segment_text, alert_hits, max_len=180)

        # If unconfigured, log clearly and return without erroring ASR
        if not webhook_url:
            kw_terms = list(dict.fromkeys(h["keyword_term"] for h in alert_hits))
            rec = self.db.create_notification(
                session_id=session_id,
                hit_ids=[int(h["id"]) for h in alert_hits],
                keywords=kw_terms,
                audio_ms=int(alert_hits[0]["audio_ms"]),
                snippet=all_excerpt,
                status="unconfigured",
                asr_latency_ms=asr_latency_ms,
                error_message="飞书机器人尚未配置，命中仅保留在本地记录",
            )
            await self._emit(rec)
            return [rec]

        # Validate webhook URL defensively before sending
        try:
            validate_feishu_webhook_url(webhook_url, allow_test_loopback=self.allow_test_loopback)
        except ValueError as exc:
            kw_terms = list(dict.fromkeys(h["keyword_term"] for h in alert_hits))
            rec = self.db.create_notification(
                session_id=session_id,
                hit_ids=[int(h["id"]) for h in alert_hits],
                keywords=kw_terms,
                audio_ms=int(alert_hits[0]["audio_ms"]),
                snippet=all_excerpt,
                status="failed",
                asr_latency_ms=asr_latency_ms,
                error_message=str(exc),
            )
            await self._emit(rec)
            return [rec]

        # Partition hits into cooled_down vs eligible (per keyword_id)
        to_send: list[dict[str, Any]] = []
        cooled_hits: list[dict[str, Any]] = []
        seen_kw_in_batch: set[int] = set()

        for h in alert_hits:
            kid = int(h["keyword_id"])
            if kid in seen_kw_in_batch:
                # Same keyword hit twice in the same finalized segment: include in same merged alert
                if any(int(x["keyword_id"]) == kid for x in to_send):
                    to_send.append(h)
                else:
                    cooled_hits.append(h)
                continue
            seen_kw_in_batch.add(kid)
            until = self._cooldown_until.get(kid, 0.0)
            if cooldown_sec > 0 and now_mono < until:
                cooled_hits.append(h)
            else:
                to_send.append(h)

        if cooled_hits:
            cooled_terms = list(dict.fromkeys(h["keyword_term"] for h in cooled_hits))
            cooled_excerpt = _build_notification_excerpt(segment_text, cooled_hits, max_len=180)
            rec = self.db.create_notification(
                session_id=session_id,
                hit_ids=[int(h["id"]) for h in cooled_hits],
                keywords=cooled_terms,
                audio_ms=int(cooled_hits[0]["audio_ms"]),
                snippet=cooled_excerpt,
                status="cooled_down",
                asr_latency_ms=asr_latency_ms,
                error_message=f"冷却中（{cooldown_sec} 秒内不重复提醒）",
            )
            records.append(rec)
            await self._emit(rec)

        if to_send:
            kw_terms = list(dict.fromkeys(h["keyword_term"] for h in to_send))
            kw_ids = tuple(dict.fromkeys(int(h["keyword_id"]) for h in to_send))
            first_audio_ms = int(to_send[0]["audio_ms"])
            wall_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            excerpt = _build_notification_excerpt(segment_text, to_send, max_len=160)
            room = BilibiliRoomLink.from_source(source_url, room_anchor, room_title)
            lines = [
                f"命中词：{'、'.join(kw_terms)}",
                f"原话片段：{excerpt}",
                f"录音位置：{format_audio_ms(first_audio_ms)}",
                f"发生时间：{wall_time}",
            ]
            if room is None:
                lines.insert(0, f"来源：{sanitize_feishu_text(source_label)}")

            rec = self.db.create_notification(
                session_id=session_id,
                hit_ids=[int(h["id"]) for h in to_send],
                keywords=kw_terms,
                audio_ms=first_audio_ms,
                snippet=excerpt,
                status="pending",
                asr_latency_ms=asr_latency_ms,
            )
            records.append(rec)
            await self._emit(rec)

            notif_id = int(rec["id"])
            task = _DeliveryTask(
                notification_id=notif_id,
                session_id=session_id,
                webhook_url=webhook_url,
                secret=secret,
                title="【听标提醒】" if room else "【听标提醒】命中关注词",
                room=room,
                lines=lines,
                enqueued_mono=time.monotonic(),
                keyword_ids=kw_ids,
                config_generation=self._config_generation,
            )
            try:
                self._queue.put_nowait(task)
            except asyncio.QueueFull:
                # Delivery failed immediately: do NOT set cooldown for these keywords
                updated = self.db.update_notification(
                    notif_id,
                    status="failed",
                    error_message="提醒队列已满，已丢弃以避免阻塞转写",
                )
                await self._emit(updated)
            else:
                # Hold in-flight cooldown; released automatically if delivery definitively fails
                for kid in kw_ids:
                    self._cooldown_until[kid] = now_mono + cooldown_sec
                    self._cooldown_owner[kid] = notif_id

        return records

    async def send_test_message(self, *, room: BilibiliRoomLink | None = None) -> dict[str, Any]:
        """Send a synchronous test message using currently saved Feishu configuration."""
        cfg = self.db.get_feishu_config_raw()
        webhook_url = cfg["webhook_url"]
        secret = cfg["secret"]
        if not webhook_url:
            raise ValueError("尚未配置飞书 Webhook 地址")
        validate_feishu_webhook_url(webhook_url, allow_test_loopback=self.allow_test_loopback)

        wall_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        rec = self.db.create_notification(
            session_id=None,
            hit_ids=[],
            keywords=["测试通知"],
            audio_ms=0,
            snippet="听标直播间跳转测试" if room else "听标本地飞书提醒连通性测试",
            status="pending",
        )
        t0 = time.monotonic()
        outcome, http_status, feishu_code, err = await self._send_once(
            webhook_url=webhook_url,
            secret=secret,
            title="【听标测试】" if room else "【听标测试】飞书机器人配置连通",
            room=room,
            lines=["示例词：发布会"] if room else [
                "来源：听标本机工作台",
                "说明：这是一条测试消息，表明飞书自定义机器人已可正常接收提醒。",
                f"发送时间：{wall_time}",
            ],
        )
        latency_ms = max(0, int(round((time.monotonic() - t0) * 1000)))
        updated = self.db.update_notification(
            int(rec["id"]),
            status=outcome,
            http_status=http_status,
            feishu_code=feishu_code,
            attempts=1,
            delivery_latency_ms=latency_ms,
            error_message=err,
        )
        await self._emit(updated)
        return updated or rec

    async def _send_once(
        self,
        *,
        webhook_url: str,
        secret: str,
        title: str,
        lines: list[str],
        room: BilibiliRoomLink | None = None,
    ) -> _AttemptResult:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._http_timeout,
                trust_env=not self.allow_test_loopback,
            )

        payload = build_feishu_payload(title=title, lines=lines, secret=secret, room=room)
        extras = [secret, webhook_url]
        try:
            resp = await self._client.post(webhook_url, json=payload)
            http_status = resp.status_code
            feishu_code: int | None = None
            feishu_msg = ""
            try:
                body = resp.json()
                if isinstance(body, dict):
                    key, msg_key = ("code", "msg") if "code" in body else ("StatusCode", "StatusMessage")
                    code = body.get(key)
                    # int(False) and int(0.9) are both zero. Neither is a valid receipt.
                    if type(code) is int or (isinstance(code, str) and re.fullmatch(r"-?[0-9]{1,12}", code)):
                        feishu_code = int(code)
                        feishu_msg = str(body.get(msg_key, ""))
            except Exception:
                body = None

            if http_status == 200 and feishu_code == 0:
                return "sent", http_status, feishu_code, ""

            if http_status == 429 or (feishu_code is not None and feishu_code in RATE_LIMIT_CODES):
                return (
                    "failed",
                    http_status,
                    feishu_code,
                    redact_secrets(f"飞书限流 (HTTP {http_status}, code={feishu_code})", extras),
                )

            if 200 <= http_status < 300 and feishu_code is None:
                return "uncertain", http_status, None, "飞书响应缺少有效的业务状态码。" + _UNCONFIRMED

            if http_status != 200:
                return (
                    "failed",
                    http_status,
                    feishu_code,
                    redact_secrets(f"飞书返回 HTTP {http_status}", extras),
                )

            return (
                "failed",
                http_status,
                feishu_code,
                redact_secrets(f"飞书业务错误 (code={feishu_code}: {feishu_msg[:80]})", extras),
            )
        except (httpx.PoolTimeout, httpx.ConnectTimeout):
            return "failed", None, None, "连接飞书超时"
        except (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError, httpx.DecodingError):
            return "uncertain", None, None, "没有收到完整的飞书回执。" + _UNCONFIRMED
        except (httpx.WriteError, httpx.WriteTimeout, httpx.TimeoutException):
            return "uncertain", None, None, "飞书请求途中断开或超时。" + _UNCONFIRMED
        except Exception as exc:
            safe_err = redact_secrets(str(exc), extras)
            return "failed", None, None, f"飞书网络请求失败: {safe_err[:120]}"

    def _is_rate_limited(self, http_status: int | None, feishu_code: int | None) -> bool:
        return http_status == 429 or (feishu_code is not None and feishu_code in RATE_LIMIT_CODES)

    def _should_retry(self, http_status: int | None, feishu_code: int | None) -> bool:
        if http_status is None:
            return True  # Network / timeout
        if http_status == 429 or http_status >= 500:
            return True
        if feishu_code is not None and feishu_code in RATE_LIMIT_CODES:
            return True
        return False

    def _retry_delay_for_attempt(self, attempt: int) -> float:
        if not self._retry_delays:
            return 0.0
        return float(self._retry_delays[min(max(0, attempt - 1), len(self._retry_delays) - 1)])

    def _set_rate_limit_backoff(self, delay_sec: float, *, config_generation: int) -> None:
        if delay_sec <= 0 or config_generation != self._config_generation:
            return
        deadline = time.monotonic() + delay_sec
        if deadline > self._rate_limit_until:
            self._rate_limit_until = deadline

    def _task_age_sec(self, task: _DeliveryTask) -> float:
        return max(0.0, time.monotonic() - task.enqueued_mono)

    def _is_task_expired(self, task: _DeliveryTask, *, extra_wait_sec: float = 0.0) -> bool:
        if self._max_delivery_age_sec <= 0:
            return False
        return (self._task_age_sec(task) + max(0.0, extra_wait_sec)) > self._max_delivery_age_sec

    def _is_task_cancelled(self, task: _DeliveryTask) -> tuple[bool, str | None]:
        """Verify before every attempt that the session and Feishu config are still valid."""
        if task.config_generation != self._config_generation:
            return True, "飞书配置已清除或变更，已中止继续投递"
        if task.session_id is not None:
            if task.session_id in self._cancelled_sessions:
                return True, None
            if not self.db.session_exists(task.session_id):
                return True, None
        if not self.db.notification_exists(task.notification_id):
            return True, None
        cur_cfg = self.db.get_feishu_config_raw()
        if not cur_cfg["webhook_url"] or cur_cfg["webhook_url"] != task.webhook_url:
            return True, "飞书配置已清除或变更，已中止继续投递"
        return False, None

    async def _worker_loop(self) -> None:
        while True:
            task = await self._queue.get()
            active = _ActiveDelivery(task=task, cancel_event=asyncio.Event())
            self._active_deliveries[task.notification_id] = active
            try:
                await self._execute_task(active)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Unhandled error in Feishu delivery worker")
                self._release_cooldown_for_task(task)
                if not active.finalized:
                    try:
                        if self.db.notification_exists(task.notification_id):
                            safe_err = redact_secrets(
                                f"飞书投递内部异常: {str(exc)[:120]}",
                                [task.secret, task.webhook_url],
                            )
                            updated = self.db.update_notification(
                                task.notification_id,
                                status="failed",
                                error_message=safe_err,
                            )
                            await self._emit(updated)
                    except Exception:
                        logger.exception("Failed to mark errored Feishu notification as failed")
                    active.finalized = True
            finally:
                self._active_deliveries.pop(task.notification_id, None)
                self._queue.task_done()

    async def _finalize_cancelled(
        self,
        active: _ActiveDelivery,
        *,
        cancel_reason: str | None,
        http_status: int | None,
        feishu_code: int | None,
        attempts: int,
        delivery_latency_ms: int | None,
    ) -> None:
        task = active.task
        self._release_cooldown_for_task(task)
        effective_reason = active.cancel_reason or cancel_reason
        if effective_reason and self.db.notification_exists(task.notification_id):
            updated = self.db.update_notification(
                task.notification_id,
                status="failed",
                http_status=http_status,
                feishu_code=feishu_code,
                attempts=attempts,
                delivery_latency_ms=delivery_latency_ms,
                error_message=effective_reason,
            )
            await self._emit(updated)
        active.finalized = True

    async def _finalize_expired(
        self,
        active: _ActiveDelivery,
        *,
        http_status: int | None,
        feishu_code: int | None,
        attempts: int,
        delivery_latency_ms: int | None,
        last_err: str,
    ) -> None:
        task = active.task
        age_sec = self._task_age_sec(task)
        self._release_cooldown_for_task(task)
        if self.db.notification_exists(task.notification_id):
            if attempts > 0 and last_err:
                msg = f"{last_err}（已等待 {age_sec:.1f}s，超过时效上限已放弃重试）"
            else:
                msg = f"提醒排队等待超时（已积压 {age_sec:.1f}s），已放弃发送以避免补发陈旧提醒"
            updated = self.db.update_notification(
                task.notification_id,
                status="failed",
                http_status=http_status,
                feishu_code=feishu_code,
                attempts=attempts,
                delivery_latency_ms=delivery_latency_ms,
                error_message=msg,
            )
            await self._emit(updated)
        active.finalized = True

    async def _wait_with_cancel(self, cancel_event: asyncio.Event, delay_sec: float) -> bool:
        """Sleep up to delay_sec, returning True if woken by cancel_event."""
        if delay_sec <= 0:
            return cancel_event.is_set()
        if cancel_event.is_set():
            return True
        try:
            await asyncio.wait_for(cancel_event.wait(), timeout=delay_sec)
            return True
        except asyncio.TimeoutError:
            return cancel_event.is_set()

    async def _execute_task(self, active: _ActiveDelivery) -> None:
        task = active.task
        cancel_event = active.cancel_event
        last_http: int | None = None
        last_code: int | None = None
        last_err = ""
        first_delivery_ms: int | None = None
        attempts_made = 0

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            cancelled, cancel_reason = self._is_task_cancelled(task)
            if cancelled or cancel_event.is_set():
                await self._finalize_cancelled(
                    active,
                    cancel_reason=cancel_reason,
                    http_status=last_http,
                    feishu_code=last_code,
                    attempts=attempts_made,
                    delivery_latency_ms=first_delivery_ms,
                )
                return

            if self._is_task_expired(task):
                await self._finalize_expired(
                    active,
                    http_status=last_http,
                    feishu_code=last_code,
                    attempts=attempts_made,
                    delivery_latency_ms=first_delivery_ms,
                    last_err=last_err,
                )
                return

            # Honor global Feishu rate-limit backoff (429 / RATE_LIMIT_CODES)
            while task.config_generation == self._config_generation:
                rl_wait = self._rate_limit_until - time.monotonic()
                if rl_wait <= 0:
                    break
                if self._is_task_expired(task, extra_wait_sec=rl_wait):
                    await self._finalize_expired(
                        active,
                        http_status=last_http,
                        feishu_code=last_code,
                        attempts=attempts_made,
                        delivery_latency_ms=first_delivery_ms,
                        last_err=last_err,
                    )
                    return
                if await self._wait_with_cancel(cancel_event, rl_wait):
                    break

            cancelled, cancel_reason = self._is_task_cancelled(task)
            if cancelled or cancel_event.is_set():
                await self._finalize_cancelled(
                    active,
                    cancel_reason=cancel_reason,
                    http_status=last_http,
                    feishu_code=last_code,
                    attempts=attempts_made,
                    delivery_latency_ms=first_delivery_ms,
                )
                return

            if self._is_task_expired(task):
                await self._finalize_expired(
                    active,
                    http_status=last_http,
                    feishu_code=last_code,
                    attempts=attempts_made,
                    delivery_latency_ms=first_delivery_ms,
                    last_err=last_err,
                )
                return

            attempts_made = attempt
            req_task = asyncio.create_task(
                self._send_once(
                    webhook_url=task.webhook_url,
                    secret=task.secret,
                    title=task.title,
                    lines=task.lines,
                    room=task.room,
                ),
                name=f"feishu-req-{task.notification_id}-{attempt}",
            )
            active.request_task = req_task
            try:
                outcome, http_status, feishu_code, err = await req_task
            except asyncio.CancelledError:
                if not req_task.done():
                    req_task.cancel()
                    try:
                        await req_task
                    except asyncio.CancelledError:
                        pass
                cur_task = asyncio.current_task()
                worker_cancelling = self._stopping or (
                    cur_task is not None and cur_task.cancelling() > 0
                )
                if not worker_cancelling and cancel_event.is_set():
                    _, post_cancel_reason = self._is_task_cancelled(task)
                    await self._finalize_cancelled(
                        active,
                        cancel_reason=post_cancel_reason,
                        http_status=last_http,
                        feishu_code=last_code,
                        attempts=attempts_made,
                        delivery_latency_ms=first_delivery_ms,
                    )
                    return
                raise
            finally:
                active.request_task = None

            now_latency = max(0, int(round((time.monotonic() - task.enqueued_mono) * 1000)))
            if first_delivery_ms is None:
                first_delivery_ms = now_latency

            last_http, last_code, last_err = http_status, feishu_code, err
            if outcome in {"sent", "uncertain"}:
                if outcome == "uncertain":
                    # Never replay this possibly accepted event. A new mention
                    # still has a chance to reach the user.
                    self._release_cooldown_for_task(task)
                if self.db.notification_exists(task.notification_id):
                    updated = self.db.update_notification(
                        task.notification_id,
                        status=outcome,
                        http_status=http_status,
                        feishu_code=feishu_code,
                        attempts=attempt,
                        delivery_latency_ms=now_latency,
                        error_message=err,
                    )
                    await self._emit(updated)
                active.finalized = True
                return

            delay = self._retry_delay_for_attempt(attempt)
            if self._is_rate_limited(http_status, feishu_code):
                self._set_rate_limit_backoff(delay, config_generation=task.config_generation)

            cancelled, cancel_reason = self._is_task_cancelled(task)
            if cancelled or cancel_event.is_set():
                await self._finalize_cancelled(
                    active,
                    cancel_reason=cancel_reason,
                    http_status=last_http,
                    feishu_code=last_code,
                    attempts=attempts_made,
                    delivery_latency_ms=first_delivery_ms,
                )
                return

            if attempt < self.MAX_ATTEMPTS and self._should_retry(http_status, feishu_code):
                if self._is_task_expired(task, extra_wait_sec=delay):
                    await self._finalize_expired(
                        active,
                        http_status=last_http,
                        feishu_code=last_code,
                        attempts=attempts_made,
                        delivery_latency_ms=first_delivery_ms,
                        last_err=last_err,
                    )
                    return

                updated = self.db.update_notification(
                    task.notification_id,
                    status="retrying",
                    http_status=http_status,
                    feishu_code=feishu_code,
                    attempts=attempt,
                    delivery_latency_ms=first_delivery_ms,
                    error_message=f"{err}（第 {attempt} 次失败，{delay:.1f}s 后重试）",
                )
                await self._emit(updated)
                await self._wait_with_cancel(cancel_event, delay)
            else:
                break

        # Definitive failure: clear cooldown so the next hit of the same keyword is NOT blocked
        self._release_cooldown_for_task(task)
        if self.db.notification_exists(task.notification_id):
            updated = self.db.update_notification(
                task.notification_id,
                status="failed",
                http_status=last_http,
                feishu_code=last_code,
                attempts=min(self.MAX_ATTEMPTS, max(1, attempts_made)),
                delivery_latency_ms=first_delivery_ms,
                error_message=last_err,
            )
            await self._emit(updated)
        active.finalized = True

    async def wait_idle(self, timeout: float = 5.0) -> None:
        """Wait for queued notifications to drain (helpful in tests and graceful shutdown)."""
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

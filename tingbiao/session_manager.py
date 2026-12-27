"""Session lifecycle manager coordinating audio capture, WAV recording, ASR, keywords, and Feishu."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from tingbiao.asr_engine import ASRStreamProcessor, FinalSegmentResult, PartialResult, StreamingASREngine
from tingbiao.audio_utils import (
    SAMPLE_RATE,
    StreamingWavWriter,
    compute_rms_and_dbfs,
    float32_to_int16,
    resample_float32_to_16k,
)
from tingbiao.bilibili import (
    BilibiliRoomInfo,
    resolve_bilibili_room,
    spawn_ffmpeg_audio_stream,
    terminate_process_group,
)
from tingbiao.config import Settings
from tingbiao.db import Database
from tingbiao.feishu import FeishuNotifier
from tingbiao.keywords import LONG_PAUSE_MS, CrossSegmentMatcher
from tingbiao.security import BILIBILI_ROOM_ID_RE

logger = logging.getLogger("tingbiao.session")


class EventBroadcaster:
    """Fan-out broadcaster for live WebSocket UI clients."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        msg = {"type": event_type, "data": payload}
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in list(self._subscribers):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                # Drop oldest event for slow UI consumer rather than stalling pipeline
                try:
                    q.get_nowait()
                    q.put_nowait(msg)
                except Exception:
                    dead.append(q)
        for q in dead:
            self._subscribers.discard(q)


@dataclass
class ActiveSessionContext:
    session_id: str
    source_type: str  # "bilibili" | "tab_audio"
    source_label: str
    source_url: str | None
    room_id: str | None
    audio_path: Path
    wav_writer: StreamingWavWriter
    asr_processor: ASRStreamProcessor
    matcher: CrossSegmentMatcher
    room_anchor: str = ""
    room_title: str = ""
    status: str = "connecting"
    status_message: str = ""
    seq_counter: int = 0
    partial_text: str = ""
    partial_start_ms: int = 0
    partial_end_ms: int = 0
    audio_level: float = 0.0
    audio_dbfs: float = -96.0
    last_audio_mono: float = 0.0
    last_audio_wall: float | None = None
    started_mono: float = field(default_factory=time.monotonic)
    reconnect_attempt: int = 0
    max_reconnects: int = 5
    reconnect_timestamps: list[float] = field(default_factory=list)
    dropped_chunks: int = 0
    backpressure_active: bool = False
    backpressure_timed_out: bool = False
    error_message: str | None = None
    disk_error: str | None = None
    asr_error_count: int = 0
    asr_compute_sec: float = 0.0
    asr_audio_sec: float = 0.0
    asr_latencies_ms: list[int] = field(default_factory=list)
    first_partial_wall_ms: int | None = None
    first_speech_mono: float | None = None
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    queue_space_event: asyncio.Event = field(default_factory=asyncio.Event)
    # The boundary travels with the first post-break chunk, in strict PCM order.
    pcm_queue: asyncio.Queue[tuple[np.ndarray, bool] | None] = field(
        default_factory=lambda: asyncio.Queue(maxsize=120)
    )
    tab_ws_token: str | None = None
    tab_ws_attached: bool = False
    worker_task: asyncio.Task[None] | None = None
    source_task: asyncio.Task[None] | None = None
    attach_watchdog_task: asyncio.Task[None] | None = None
    ffmpeg_proc: asyncio.subprocess.Process | None = None
    finalize_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    finalized: bool = False


class SessionManager:
    """Manages the single active listening session and coordinates all subsystems."""

    RECONNECT_BACKOFFS = (2.0, 4.0, 8.0, 12.0, 15.0)
    RECONNECT_STABLE_SEC = 30.0
    RECONNECT_WINDOW_SEC = 600.0
    MAX_RECONNECTS_PER_WINDOW = 8
    PCM_QUEUE_MAXSIZE = 120
    BACKPRESSURE_HIGH_WATERMARK = 80
    BACKPRESSURE_TIMEOUT_SEC = 15.0
    FFMPEG_READ_TIMEOUT_SEC = 15.0
    TAB_AUDIO_ATTACH_TIMEOUT_SEC = 10.0

    def __init__(
        self,
        settings: Settings,
        db: Database,
        asr_engine: StreamingASREngine,
        notifier: FeishuNotifier,
        broadcaster: EventBroadcaster,
    ) -> None:
        self.settings = settings
        self.db = db
        self.asr_engine = asr_engine
        self.notifier = notifier
        self.broadcaster = broadcaster
        self._active: ActiveSessionContext | None = None
        self._start_lock = asyncio.Lock()
        self._asr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tingbiao-asr")
        self._last_meter_broadcast = 0.0
        self._process = psutil.Process()

    @property
    def active_session_id(self) -> str | None:
        return self._active.session_id if self._active else None

    def get_live_state(self) -> dict[str, Any]:
        ctx = self._active
        if ctx is None:
            return {
                "active": False,
                "session_id": None,
                "source_type": None,
                "source_label": "",
                "source_url": None,
                "room_id": None,
                "status": "idle",
                "status_message": "待命",
                "duration_ms": 0,
                "audio_level": 0.0,
                "audio_dbfs": -96.0,
                "audio_receiving": False,
                "partial": None,
                "reconnect_attempt": 0,
                "max_reconnects": 5,
                "queue_depth": 0,
                "dropped_chunks": 0,
                "backpressure_active": False,
                "last_error": None,
                "asr_error_count": 0,
            }
        now = time.monotonic()
        receiving = ctx.last_audio_mono > 0 and (now - ctx.last_audio_mono) < 2.5
        return {
            "active": True,
            "session_id": ctx.session_id,
            "source_type": ctx.source_type,
            "source_label": ctx.source_label,
            "source_url": ctx.source_url,
            "room_id": ctx.room_id,
            "status": ctx.status,
            "status_message": ctx.status_message,
            "duration_ms": ctx.wav_writer.duration_ms,
            "audio_level": round(ctx.audio_level, 4),
            "audio_dbfs": round(ctx.audio_dbfs, 1),
            "audio_receiving": receiving,
            "partial": (
                {
                    "text": ctx.partial_text,
                    "start_ms": ctx.partial_start_ms,
                    "end_ms": ctx.partial_end_ms,
                }
                if ctx.partial_text
                else None
            ),
            "reconnect_attempt": ctx.reconnect_attempt,
            "max_reconnects": ctx.max_reconnects,
            "queue_depth": ctx.pcm_queue.qsize(),
            "dropped_chunks": ctx.dropped_chunks,
            "backpressure_active": ctx.backpressure_active,
            "last_error": ctx.error_message,
            "asr_error_count": ctx.asr_error_count,
        }

    def get_metrics(self) -> dict[str, Any]:
        mem = self._process.memory_info()
        ctx = self._active
        latencies = list(ctx.asr_latencies_ms[-200:]) if ctx else []
        lat_sorted = sorted(latencies)
        p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0
        p95 = lat_sorted[int(len(lat_sorted) * 0.95)] if lat_sorted else 0
        rtf = (
            round(ctx.asr_compute_sec / ctx.asr_audio_sec, 4)
            if ctx and ctx.asr_audio_sec > 0
            else 0.0
        )
        return {
            "rss_mb": round(mem.rss / (1024 * 1024), 2),
            "cpu_percent": round(self._process.cpu_percent(interval=None), 2),
            "active_session_id": ctx.session_id if ctx else None,
            "status": ctx.status if ctx else "idle",
            "audio_duration_ms": ctx.wav_writer.duration_ms if ctx else 0,
            "queue_depth": ctx.pcm_queue.qsize() if ctx else 0,
            "dropped_chunks": ctx.dropped_chunks if ctx else 0,
            "backpressure_active": ctx.backpressure_active if ctx else False,
            "asr_rtf": rtf,
            "asr_latency_count": len(latencies),
            "asr_latency_p50_ms": p50,
            "asr_latency_p95_ms": p95,
            "asr_latency_max_ms": max(latencies) if latencies else 0,
            "first_partial_wall_ms": ctx.first_partial_wall_ms if ctx else None,
            "asr_error_count": ctx.asr_error_count if ctx else 0,
            "last_error": ctx.error_message if ctx else None,
        }

    async def _broadcast_state(self) -> None:
        await self.broadcaster.broadcast("state", self.get_live_state())

    def _new_session_id(self) -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        return f"s_{ts}_{uuid.uuid4().hex[:8]}"

    # ------------------------------------------------------------------
    # Start sessions
    # ------------------------------------------------------------------
    async def start_bilibili_session(self, raw_input: str) -> dict[str, Any]:
        async with self._start_lock:
            if self._active is not None:
                raise RuntimeError("当前已有正在进行的收听会话，请先停止后再开启新会话")

            asr_stream = self.asr_engine.create_session_stream()
            room: BilibiliRoomInfo = await resolve_bilibili_room(raw_input, fetch_stream=True)
            if room.live_status != 1 or not room.playable or not room.stream_url:
                raise ValueError(f"{room.status_text}。{room.next_step}")

            locked_room_id = str(room.room_id).strip()
            if not locked_room_id:
                raise ValueError("未能解析出有效的规范直播间房间号")

            sid = self._new_session_id()
            audio_path = self.settings.recordings_dir / f"{sid}.wav"
            label_parts = [p for p in [room.uname, room.title] if p]
            source_label = " · ".join(label_parts) if label_parts else f"B 站直播间 {locked_room_id}"

            try:
                wav_writer = StreamingWavWriter(audio_path)
            except OSError as exc:
                raise RuntimeError(f"无法创建本地录音文件（{exc}），请检查磁盘空间或目录权限") from exc

            try:
                self.db.create_session(
                    session_id=sid,
                    source_type="bilibili",
                    source_label=source_label,
                    audio_path=audio_path,
                    source_url=room.public_url,
                    room_id=locked_room_id,
                    status="connecting",
                    status_message=f"正在连接 B 站直播间 {locked_room_id} 音频流…",
                )
            except (OSError, sqlite3.Error) as exc:
                try:
                    wav_writer.close()
                except OSError:
                    pass
                try:
                    audio_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise RuntimeError(f"无法写入本地会话记录（{exc}），请检查磁盘空间或权限") from exc

            self.notifier.reset_cooldowns()

            ctx = ActiveSessionContext(
                session_id=sid,
                source_type="bilibili",
                source_label=source_label,
                source_url=room.public_url,
                room_id=locked_room_id,
                room_anchor=room.uname,
                room_title=room.title,
                audio_path=audio_path,
                wav_writer=wav_writer,
                asr_processor=asr_stream,
                matcher=CrossSegmentMatcher(),
                status="connecting",
                status_message=f"正在连接 B 站直播间 {locked_room_id} 音频流…",
                pcm_queue=asyncio.Queue(maxsize=self.PCM_QUEUE_MAXSIZE),
            )
            self._active = ctx
            ctx.worker_task = asyncio.create_task(self._asr_worker_loop(ctx), name=f"asr-{sid}")
            ctx.source_task = asyncio.create_task(
                self._bilibili_capture_loop(ctx, locked_room_id, room.stream_url),
                name=f"bili-{sid}",
            )
            await self._broadcast_state()
            return self.db.get_session_summary(sid)

    async def start_tab_audio_session(self, source_label: str = "Chrome 标签页音频") -> dict[str, Any]:
        async with self._start_lock:
            if self._active is not None:
                raise RuntimeError("当前已有正在进行的收听会话，请先停止后再开启新会话")

            asr_stream = self.asr_engine.create_session_stream()
            sid = self._new_session_id()
            audio_path = self.settings.recordings_dir / f"{sid}.wav"
            clean_label = (source_label or "Chrome 标签页音频").strip()[:80] or "Chrome 标签页音频"

            try:
                wav_writer = StreamingWavWriter(audio_path)
            except OSError as exc:
                raise RuntimeError(f"无法创建本地录音文件（{exc}），请检查磁盘空间或目录权限") from exc

            try:
                self.db.create_session(
                    session_id=sid,
                    source_type="tab_audio",
                    source_label=clean_label,
                    audio_path=audio_path,
                    source_url=None,
                    room_id=None,
                    status="connecting",
                    status_message="等待浏览器标签页音频接入…",
                )
            except (OSError, sqlite3.Error) as exc:
                try:
                    wav_writer.close()
                except OSError:
                    pass
                try:
                    audio_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise RuntimeError(f"无法写入本地会话记录（{exc}），请检查磁盘空间或权限") from exc

            self.notifier.reset_cooldowns()

            ctx = ActiveSessionContext(
                session_id=sid,
                source_type="tab_audio",
                source_label=clean_label,
                source_url=None,
                room_id=None,
                audio_path=audio_path,
                wav_writer=wav_writer,
                asr_processor=asr_stream,
                matcher=CrossSegmentMatcher(),
                status="connecting",
                status_message="等待浏览器标签页音频接入…",
                pcm_queue=asyncio.Queue(maxsize=self.PCM_QUEUE_MAXSIZE),
            )
            self._active = ctx
            ctx.worker_task = asyncio.create_task(self._asr_worker_loop(ctx), name=f"asr-{sid}")
            timeout_sec = float(self.TAB_AUDIO_ATTACH_TIMEOUT_SEC)
            if timeout_sec > 0:
                ctx.attach_watchdog_task = asyncio.create_task(
                    self._tab_attach_watchdog(ctx, timeout_sec),
                    name=f"tab-attach-watchdog-{sid}",
                )
            await self._broadcast_state()
            return self.db.get_session_summary(sid)

    def _cancel_attach_watchdog(self, ctx: ActiveSessionContext) -> None:
        task = ctx.attach_watchdog_task
        if task is not None and not task.done():
            task.cancel()

    async def _tab_attach_watchdog(self, ctx: ActiveSessionContext, timeout_sec: float) -> None:
        """Auto-fail and release an orphan tab_audio session if no WS stream attaches in time."""
        try:
            await asyncio.wait_for(ctx.stop_event.wait(), timeout=timeout_sec)
            return
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            return

        if (
            self._active is not ctx
            or ctx.source_type != "tab_audio"
            or ctx.finalized
            or ctx.stop_event.is_set()
            or ctx.tab_ws_attached
            or ctx.tab_ws_token is not None
            or ctx.last_audio_mono > 0.0
            or ctx.wav_writer.duration_ms > 0
        ):
            return

        msg = "等待浏览器标签页音频连接超时（未建立采集流），已自动结束并释放会话，请重新开始收听"
        logger.warning(
            "Orphan tab_audio session %s timed out after %.2fs without WS attach",
            ctx.session_id,
            timeout_sec,
        )
        await self._abort_session_with_error(ctx, kind="tab_attach_timeout", message=msg)

    # ------------------------------------------------------------------
    # Audio ingestion (shared by Bilibili ffmpeg & Chrome Tab Audio WS)
    # ------------------------------------------------------------------
    def attach_tab_audio_stream(self, session_id: str) -> str:
        """Bind the single allowed tab-audio capture WebSocket to an active tab_audio session."""
        ctx = self._active
        if ctx is None or ctx.session_id != session_id or ctx.stop_event.is_set() or ctx.finalized:
            raise RuntimeError("Session not active")
        if ctx.source_type != "tab_audio":
            raise RuntimeError("Public room session does not accept tab-audio")
        if ctx.tab_ws_token is not None:
            raise RuntimeError("Tab-audio stream already connected")
        token = uuid.uuid4().hex
        ctx.tab_ws_token = token
        ctx.tab_ws_attached = True
        self._cancel_attach_watchdog(ctx)
        return token

    def get_tab_audio_stop_event(self, session_id: str, ws_token: str) -> asyncio.Event | None:
        """Return the stop_event for the active tab_audio stream matching session_id and ws_token."""
        ctx = self._active
        if (
            ctx is None
            or ctx.session_id != session_id
            or ctx.source_type != "tab_audio"
            or ctx.tab_ws_token != ws_token
        ):
            return None
        return ctx.stop_event

    async def bind_extension_room(self, session_id: str, ws_token: str, room_id: object) -> None:
        """Bind the first post-auth control frame to this capture, never to the foreground tab."""
        ctx = self._active
        if (
            not isinstance(room_id, str)
            or not BILIBILI_ROOM_ID_RE.fullmatch(room_id)
            or room_id.startswith("0")
            or ctx is None
            or self.get_tab_audio_stop_event(session_id, ws_token) is None
            or not ws_token or ctx.room_id or ctx.finalized or ctx.stop_event.is_set()
        ):
            return
        ctx.room_id = room_id
        ctx.source_url = f"https://live.bilibili.com/{room_id}"
        ctx.source_label = f"扩展收听 · B 站直播间 {room_id}"
        await self._publish_extension_room(ctx)
        # Tab capture has no ffmpeg task. Reuse its lifecycle so a stop cancels
        # the pending lookup, without delaying the PCM reader or ASR worker.
        ctx.source_task = asyncio.create_task(
            self._resolve_extension_room(ctx, room_id), name=f"room-info-{session_id}"
        )

    async def _publish_extension_room(self, ctx: ActiveSessionContext) -> None:
        try:
            self.db.update_session(ctx.session_id, source_label=ctx.source_label, room_id=ctx.room_id)
        except (OSError, sqlite3.Error):
            logger.warning("Could not store public room metadata for %s", ctx.session_id)
        await self._broadcast_state()

    async def _resolve_extension_room(self, ctx: ActiveSessionContext, room_id: str) -> None:
        """Look up public names only. Never request a playback URL for a captured tab."""
        for delay in (0, 15):
            if delay:
                await asyncio.sleep(delay)
            try:
                async with asyncio.timeout(4):
                    room = await resolve_bilibili_room(room_id, fetch_stream=False, timeout=2)
            except (ValueError, RuntimeError, TimeoutError, TypeError, KeyError, AttributeError):
                continue  # The numeric link remains usable even if public APIs fail.
            if self._active is not ctx or ctx.finalized or ctx.stop_event.is_set():
                return
            if room_id not in (str(room.room_id), str(room.short_id)):
                return
            # Keep the original verified link, including short room IDs. Do not use
            # a returned address or split a label that may itself contain " · ".
            if room.uname:
                ctx.room_anchor = room.uname[:64]
            if room.title and room.title != f"B 站直播间 {room.room_id}":
                ctx.room_title = room.title[:160]
            parts = [part for part in (ctx.room_anchor, ctx.room_title) if part]
            if parts:
                ctx.source_label = "扩展收听 · " + " · ".join(parts)
                await self._publish_extension_room(ctx)
            if ctx.room_anchor and ctx.room_title:
                return

    async def ingest_tab_audio_bytes(
        self,
        session_id: str,
        raw_bytes: bytes,
        *,
        src_sample_rate: int = SAMPLE_RATE,
        sample_format: str = "float32",
        ws_token: str | None = None,
    ) -> dict[str, Any]:
        """Receive PCM audio chunk from Chrome AudioWorklet (or local real-time test harness)."""
        ctx = self._active
        if ctx is None or ctx.session_id != session_id or ctx.stop_event.is_set():
            raise RuntimeError("该会话未在收听中")
        if ctx.source_type != "tab_audio":
            raise RuntimeError("公开房间会话不接受标签页音频输入")
        if ws_token is not None and ctx.tab_ws_token != ws_token:
            raise RuntimeError("标签页音频采集连接未授权或已失效")

        if not raw_bytes:
            return {"backpressure": ctx.backpressure_active, "queue_depth": ctx.pcm_queue.qsize()}

        if sample_format == "int16":
            usable = len(raw_bytes) - (len(raw_bytes) % 2)
            if usable <= 0:
                return {"backpressure": ctx.backpressure_active, "queue_depth": ctx.pcm_queue.qsize()}
            pcm_i16 = np.frombuffer(raw_bytes[:usable], dtype="<i2").copy()
            if src_sample_rate != SAMPLE_RATE:
                f32 = pcm_i16.astype(np.float32) / 32768.0
                pcm_i16 = float32_to_int16(resample_float32_to_16k(f32, src_sample_rate))
        else:
            usable = len(raw_bytes) - (len(raw_bytes) % 4)
            if usable <= 0:
                return {"backpressure": ctx.backpressure_active, "queue_depth": ctx.pcm_queue.qsize()}
            f32 = np.frombuffer(raw_bytes[:usable], dtype="<f4").copy()
            if src_sample_rate != SAMPLE_RATE:
                f32 = resample_float32_to_16k(f32, src_sample_rate)
            pcm_i16 = float32_to_int16(f32)

        await self._enqueue_pcm_16k(ctx, pcm_i16)
        return {"backpressure": ctx.backpressure_active, "queue_depth": ctx.pcm_queue.qsize()}

    async def _abort_session_with_error(
        self,
        ctx: ActiveSessionContext,
        *,
        kind: str,
        message: str,
    ) -> None:
        """Surface a visible error and safely finalize the session so recovery is immediate."""
        ctx.error_message = message
        if kind == "disk":
            ctx.disk_error = message
        ctx.stop_event.set()
        await self.broadcaster.broadcast(
            "error",
            {
                "session_id": ctx.session_id,
                "kind": kind,
                "message": message,
            },
        )
        await self._finalize_session(ctx, final_status="failed", final_message=message)

    def _observe_input_break(
        self, ctx: ActiveSessionContext, at_wall: float, *, ending: bool = False,
    ) -> dict[str, Any] | None:
        if ctx.last_audio_wall is None:
            return None
        # Wall time includes Mac sleep. Report only observed packet intervals,
        # never expand the sample-based WAV timeline to fill a suspected gap.
        interval_ms = max(0, round((at_wall - ctx.last_audio_wall) * 1000))
        reconnected = ctx.status == "reconnecting" and not ending
        if interval_ms < LONG_PAUSE_MS and not reconnected:
            return None
        return self.db.add_input_break(
            ctx.session_id, audio_ms=ctx.wav_writer.duration_ms, interval_ms=interval_ms,
            reason="ended" if ending else "reconnected" if reconnected else "resumed",
        )

    async def _enqueue_pcm_16k(self, ctx: ActiveSessionContext, pcm_i16: np.ndarray) -> None:
        if pcm_i16.size == 0 or ctx.stop_event.is_set():
            return
        received_at = time.time()

        # 1. Bounded backpressure BEFORE writing WAV so WAV and ASR stay strictly 1:1 aligned
        #    with ZERO silent chunk drops and ZERO subsequent marker drift.
        high_watermark = min(self.BACKPRESSURE_HIGH_WATERMARK, max(1, ctx.pcm_queue.maxsize - 1))
        if ctx.pcm_queue.full():
            deadline = time.monotonic() + self.BACKPRESSURE_TIMEOUT_SEC
            while ctx.pcm_queue.full() and not ctx.stop_event.is_set():
                if not ctx.backpressure_active:
                    ctx.backpressure_active = True
                    ctx.status_message = "本地识别处理积压，正在背压缓冲（不丢弃音频）…"
                    await self._broadcast_state()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    ctx.backpressure_timed_out = True
                    msg = "本地识别持续积压超时，为避免音频与标记错位已安全停止并保存已录内容"
                    await self._abort_session_with_error(ctx, kind="backpressure", message=msg)
                    raise RuntimeError(msg)
                ctx.queue_space_event.clear()
                if not ctx.pcm_queue.full():
                    break
                space_task = asyncio.create_task(ctx.queue_space_event.wait())
                stop_task = asyncio.create_task(ctx.stop_event.wait())
                try:
                    await asyncio.wait(
                        {space_task, stop_task},
                        timeout=remaining,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for t in (space_task, stop_task):
                        if not t.done():
                            t.cancel()
                            try:
                                await t
                            except asyncio.CancelledError:
                                pass

        if ctx.stop_event.is_set():
            return

        # 2. Write gapless PCM to disk WAV (surfacing any disk I/O errors cleanly)
        try:
            boundary = self._observe_input_break(ctx, received_at)
            ctx.last_audio_wall = received_at
            ctx.wav_writer.write_int16(pcm_i16)
        except (OSError, sqlite3.Error) as exc:
            msg = f"录音写入磁盘失败（{exc}），已安全停止并保留此前落盘内容，请检查磁盘空间或权限后重试"
            await self._abort_session_with_error(ctx, kind="disk", message=msg)
            raise RuntimeError(msg) from exc

        now = time.monotonic()
        ctx.last_audio_mono = now
        self._cancel_attach_watchdog(ctx)
        rms, dbfs, meter = compute_rms_and_dbfs(pcm_i16)
        ctx.audio_level = meter
        ctx.audio_dbfs = dbfs
        if rms >= 0.0025 and ctx.first_speech_mono is None:
            ctx.first_speech_mono = now

        if ctx.status in ("connecting", "reconnecting"):
            ctx.status = "recording"
            ctx.status_message = "正在收听并实时转写"
            try:
                self.db.update_session(
                    ctx.session_id,
                    status="recording",
                    status_message=ctx.status_message,
                    duration_ms=ctx.wav_writer.duration_ms,
                )
            except (OSError, sqlite3.Error) as exc:
                msg = f"写入会话状态到磁盘失败（{exc}），已安全停止收听，请检查磁盘空间后重试"
                await self._abort_session_with_error(ctx, kind="disk", message=msg)
                raise RuntimeError(msg) from exc
            await self._broadcast_state()

        # 3. Enqueue for ASR worker without ever dropping queued chunks
        ctx.pcm_queue.put_nowait((pcm_i16, boundary is not None))
        if boundary is not None:
            await self.broadcaster.broadcast("input_break", boundary)
        qsize = ctx.pcm_queue.qsize()
        if qsize >= high_watermark:
            if not ctx.backpressure_active:
                ctx.backpressure_active = True
                if ctx.status == "recording":
                    ctx.status_message = "本地识别处理负载较高，正在背压缓冲（不丢弃音频）…"
                await self._broadcast_state()
        elif ctx.backpressure_active and qsize <= max(0, high_watermark // 2):
            ctx.backpressure_active = False
            if ctx.status == "recording":
                ctx.status_message = "正在收听并实时转写"
            await self._broadcast_state()

        # 4. Throttled state/meter update (~5 Hz)
        if now - self._last_meter_broadcast >= 0.2:
            self._last_meter_broadcast = now
            await self._broadcast_state()

    # ------------------------------------------------------------------
    # Bilibili ffmpeg capture + canonical-room-locked bounded reconnect loop
    # ------------------------------------------------------------------
    async def _bilibili_capture_loop(
        self,
        ctx: ActiveSessionContext,
        locked_room_id: str,
        initial_stream_url: str,
    ) -> None:
        stream_url = initial_stream_url
        need_resolve = False
        chunk_bytes = 3200  # 100ms of 16kHz mono s16le
        final_status = "completed"
        final_msg = "已完成收听并保存"

        try:
            while not ctx.stop_event.is_set():
                if need_resolve:
                    room: BilibiliRoomInfo | None = None
                    try:
                        room = await resolve_bilibili_room(locked_room_id, fetch_stream=True)
                    except ValueError as exc:
                        final_status = "completed" if ctx.wav_writer.duration_ms > 0 else "failed"
                        final_msg = f"重连校验直播间失败（{exc}），已自动收尾保存已录内容"
                        break
                    except Exception as exc:
                        logger.warning("Reconnect room resolve failed on %s: %s", locked_room_id, exc)
                        room = None

                    if room is not None:
                        if str(room.room_id) != locked_room_id:
                            final_status = "completed" if ctx.wav_writer.duration_ms > 0 else "failed"
                            final_msg = (
                                f"重连校验失败：返回房间号（{room.room_id}）与初始锁定房间（{locked_room_id}）不一致，"
                                "已停止收听并保存已录内容"
                            )
                            break
                        if room.live_status != 1 or not room.playable or not room.stream_url:
                            final_status = "completed" if ctx.wav_writer.duration_ms > 0 else "failed"
                            final_msg = f"直播间状态变更为「{room.status_text}」，已自动收尾保存已录内容"
                            break
                        ctx.room_anchor = room.uname or ctx.room_anchor
                        ctx.room_title = room.title or ctx.room_title
                        stream_url = room.stream_url
                        need_resolve = False

                if not need_resolve:
                    proc = await spawn_ffmpeg_audio_stream(stream_url)
                    ctx.ffmpeg_proc = proc
                    assert proc.stdout is not None
                    attempt_started_mono = time.monotonic()
                    attempt_start_wav_ms = ctx.wav_writer.duration_ms

                    try:
                        while not ctx.stop_event.is_set():
                            try:
                                data = await asyncio.wait_for(
                                    proc.stdout.read(chunk_bytes),
                                    timeout=self.FFMPEG_READ_TIMEOUT_SEC,
                                )
                            except asyncio.TimeoutError:
                                logger.warning("Bilibili ffmpeg read timeout on session %s", ctx.session_id)
                                break
                            if not data:
                                break
                            usable = len(data) - (len(data) % 2)
                            if usable > 0:
                                pcm_i16 = np.frombuffer(data[:usable], dtype="<i2").copy()
                                await self._enqueue_pcm_16k(ctx, pcm_i16)
                                # Only reset consecutive reconnect counter after sustained stable streaming
                                if ctx.reconnect_attempt > 0:
                                    elapsed_wall = time.monotonic() - attempt_started_mono
                                    elapsed_audio_ms = ctx.wav_writer.duration_ms - attempt_start_wav_ms
                                    if (
                                        elapsed_wall >= self.RECONNECT_STABLE_SEC
                                        and elapsed_audio_ms >= int(self.RECONNECT_STABLE_SEC * 500)
                                    ):
                                        ctx.reconnect_attempt = 0
                    finally:
                        await terminate_process_group(proc)
                        ctx.ffmpeg_proc = None

                    need_resolve = True

                if ctx.stop_event.is_set():
                    break

                # Stream dropped or resolve failed — enforce strict consecutive AND windowed bounds
                if ctx.reconnect_attempt >= ctx.max_reconnects:
                    final_status = "failed" if ctx.wav_writer.duration_ms == 0 else "completed"
                    final_msg = "直播流持续中断且重连次数已达上限，已保存之前录制的内容"
                    break

                now_mono = time.monotonic()
                cutoff = now_mono - self.RECONNECT_WINDOW_SEC
                ctx.reconnect_timestamps = [t for t in ctx.reconnect_timestamps if t >= cutoff]
                if len(ctx.reconnect_timestamps) >= self.MAX_RECONNECTS_PER_WINDOW:
                    final_status = "failed" if ctx.wav_writer.duration_ms == 0 else "completed"
                    final_msg = "直播流在短时间内频繁断流，已达重连上限并保存之前录制的内容"
                    break

                ctx.reconnect_attempt += 1
                ctx.reconnect_timestamps.append(now_mono)

                backoff = self.RECONNECT_BACKOFFS[
                    min(ctx.reconnect_attempt - 1, len(self.RECONNECT_BACKOFFS) - 1)
                ]
                ctx.status = "reconnecting"
                ctx.status_message = (
                    f"直播流已断开，正在第 {ctx.reconnect_attempt}/{ctx.max_reconnects} 次重连"
                    f"（锁定房间 {locked_room_id}，{backoff:.0f}s 后重试）…"
                )
                try:
                    self.db.update_session(
                        ctx.session_id,
                        status="reconnecting",
                        status_message=ctx.status_message,
                        duration_ms=ctx.wav_writer.duration_ms,
                    )
                except (OSError, sqlite3.Error) as exc:
                    await self._abort_session_with_error(
                        ctx,
                        kind="disk",
                        message=f"写入重连状态到磁盘失败（{exc}），已安全停止收听",
                    )
                    return
                await self._broadcast_state()

                try:
                    await asyncio.wait_for(ctx.stop_event.wait(), timeout=backoff)
                    break
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Bilibili capture loop error")
            final_status = "failed" if ctx.wav_writer.duration_ms == 0 else "completed"
            final_msg = f"拉流异常中止（{exc}），已保留已落盘内容"
        finally:
            if not ctx.finalized and not ctx.stop_event.is_set():
                await self._finalize_session(ctx, final_status=final_status, final_message=final_msg)

    # ------------------------------------------------------------------
    # ASR Worker Loop
    # ------------------------------------------------------------------
    async def _asr_worker_loop(self, ctx: ActiveSessionContext) -> None:
        loop = asyncio.get_running_loop()
        while True:
            item = await ctx.pcm_queue.get()
            ctx.queue_space_event.set()
            try:
                if item is None or item[1]:
                    # Preserve final speech before stop or a transport break.
                    # flush_tail recreates the decoder at the same sample offset.
                    finals = await loop.run_in_executor(self._asr_executor, ctx.asr_processor.flush_tail)
                    for seg_res in finals:
                        await self._handle_final_segment(ctx, seg_res)
                    ctx.partial_text = ""
                    if item is None:
                        return
                    ctx.matcher.break_continuity()

                chunk, _ = item
                t0 = time.monotonic()
                partial, finals = await loop.run_in_executor(
                    self._asr_executor, ctx.asr_processor.accept_pcm_int16, chunk
                )
                elapsed = time.monotonic() - t0
                ctx.asr_compute_sec += elapsed
                ctx.asr_audio_sec += len(chunk) / SAMPLE_RATE

                if finals:
                    ctx.partial_text = ""
                    for seg_res in finals:
                        await self._handle_final_segment(ctx, seg_res)
                elif partial is not None:
                    ctx.partial_text = partial.text
                    ctx.partial_start_ms = partial.start_ms
                    ctx.partial_end_ms = partial.end_ms
                    if ctx.first_partial_wall_ms is None and ctx.first_speech_mono is not None:
                        ctx.first_partial_wall_ms = max(
                            0, int(round((time.monotonic() - ctx.first_speech_mono) * 1000))
                        )
                    await self.broadcaster.broadcast(
                        "partial",
                        {
                            "session_id": ctx.session_id,
                            "text": partial.text,
                            "start_ms": partial.start_ms,
                            "end_ms": partial.end_ms,
                        },
                    )
            except asyncio.CancelledError:
                raise
            except (OSError, sqlite3.Error) as exc:
                logger.exception("Disk/DB error in ASR worker on session %s", ctx.session_id)
                msg = f"保存转写记录到磁盘失败（{exc}），已安全停止收听，请检查磁盘空间后重试"
                await self._abort_session_with_error(ctx, kind="disk", message=msg)
                return
            except Exception as exc:
                logger.exception("ASR worker error on session %s", ctx.session_id)
                ctx.asr_error_count += 1
                msg = f"本地语音识别异常（{exc}），已安全停止并保存已录内容，请检查识别引擎或重新开始"
                await self._abort_session_with_error(ctx, kind="asr", message=msg)
                return
            finally:
                ctx.pcm_queue.task_done()

    async def _handle_final_segment(self, ctx: ActiveSessionContext, seg_res: FinalSegmentResult) -> None:
        if not seg_res.text.strip():
            return
        ctx.seq_counter += 1
        ctx.asr_latencies_ms.append(seg_res.asr_latency_ms)
        if len(ctx.asr_latencies_ms) > 1000:
            ctx.asr_latencies_ms = ctx.asr_latencies_ms[-500:]

        seg_row = self.db.add_segment(
            session_id=ctx.session_id,
            seq=ctx.seq_counter,
            text=seg_res.text,
            start_ms=seg_res.start_ms,
            end_ms=seg_res.end_ms,
            asr_latency_ms=seg_res.asr_latency_ms,
            reason=seg_res.reason,
        )
        # Update persisted duration incrementally for crash resilience
        self.db.update_session(ctx.session_id, duration_ms=ctx.wav_writer.duration_ms)

        # Fetch latest active keywords right now so online edits apply immediately to next segment
        active_keywords = self.db.get_active_keywords()
        matched_hits = ctx.matcher.match_segment(
            segment_id=int(seg_row["id"]),
            raw_text=seg_res.text,
            start_ms=seg_res.start_ms,
            end_ms=seg_res.end_ms,
            keywords=active_keywords,
            token_timestamps_ms=seg_res.token_timestamps_ms,
        )
        saved_hits = self.db.add_hits(ctx.session_id, matched_hits)

        await self.broadcaster.broadcast(
            "segment",
            {
                "session_id": ctx.session_id,
                "segment": seg_row,
                "hits": saved_hits,
            },
        )

        if saved_hits:
            await self.notifier.dispatch_segment_hits(
                session_id=ctx.session_id,
                source_label=ctx.source_label,
                source_url=ctx.source_url,
                room_anchor=ctx.room_anchor,
                room_title=ctx.room_title,
                segment_text=seg_res.text,
                hits=saved_hits,
                asr_latency_ms=seg_res.asr_latency_ms,
            )

    # ------------------------------------------------------------------
    # Graceful Stop & Cleanup
    # ------------------------------------------------------------------
    async def stop_active_session(
        self,
        reason: str = "已手动停止并保存",
        *,
        expected_session_id: str | None = None,
    ) -> dict[str, Any] | None:
        ctx = self._active
        if ctx is None:
            return None
        if expected_session_id is not None and ctx.session_id != expected_session_id:
            raise ValueError(
                f"当前活跃会话（{ctx.session_id}）与请求停止的会话（{expected_session_id}）不匹配，已忽略过期停止请求"
            )
        return await self._finalize_session(ctx, final_status="completed", final_message=reason)

    async def handle_tab_audio_disconnected(
        self,
        session_id: str,
        reason: str = "标签页共享已结束，已保存已录内容",
        *,
        ws_token: str | None = None,
    ) -> dict[str, Any] | None:
        ctx = self._active
        if ctx is None or ctx.session_id != session_id:
            return None
        if ctx.source_type != "tab_audio":
            return None
        if ws_token is not None and ctx.tab_ws_token != ws_token:
            return None
        ctx.tab_ws_token = None
        return await self._finalize_session(ctx, final_status="completed", final_message=reason)

    async def _finalize_session(
        self,
        ctx: ActiveSessionContext,
        *,
        final_status: str = "completed",
        final_message: str = "已完成收听并保存",
    ) -> dict[str, Any]:
        async with ctx.finalize_lock:
            if ctx.finalized:
                try:
                    return self.db.get_session_summary(ctx.session_id)
                except Exception:
                    return {
                        "id": ctx.session_id,
                        "status": ctx.status,
                        "status_message": ctx.status_message,
                        "duration_ms": ctx.wav_writer.duration_ms,
                    }
            ctx.finalized = True
            ctx.stop_event.set()
            ctx.queue_space_event.set()
            ctx.tab_ws_token = None
            try:
                self._observe_input_break(ctx, time.time(), ending=True)
            except (OSError, sqlite3.Error):
                logger.warning("Failed to persist final audio interval for session %s", ctx.session_id)
            ctx.status = "finalizing"
            ctx.status_message = "正在收尾并保存最后一句与录音…"
            try:
                self.db.update_session(ctx.session_id, status="finalizing", status_message=ctx.status_message)
            except Exception:
                logger.warning("Failed to persist finalizing status for session %s", ctx.session_id)
            await self._broadcast_state()

            summary: dict[str, Any] | None = None
            try:
                # 1. Stop ffmpeg / source task if running (avoid awaiting self if called from source_task)
                if ctx.ffmpeg_proc is not None:
                    await terminate_process_group(ctx.ffmpeg_proc)
                    ctx.ffmpeg_proc = None

                current_task = asyncio.current_task()
                if (
                    ctx.attach_watchdog_task is not None
                    and ctx.attach_watchdog_task is not current_task
                    and not ctx.attach_watchdog_task.done()
                ):
                    ctx.attach_watchdog_task.cancel()
                    try:
                        await asyncio.wait_for(ctx.attach_watchdog_task, timeout=2.0)
                    except (asyncio.CancelledError, asyncio.TimeoutError):
                        pass

                if ctx.source_task is not None and ctx.source_task is not current_task and not ctx.source_task.done():
                    ctx.source_task.cancel()
                    try:
                        await asyncio.wait_for(ctx.source_task, timeout=4.0)
                    except (asyncio.CancelledError, asyncio.TimeoutError):
                        pass

                # 2. Drain ASR queue & flush final tail sentence (skip draining if worker errored/timed out)
                if ctx.worker_task is not None and ctx.worker_task is not current_task and not ctx.worker_task.done():
                    if ctx.asr_error_count > 0 or ctx.backpressure_timed_out or ctx.disk_error is not None:
                        ctx.worker_task.cancel()
                        try:
                            await asyncio.wait_for(ctx.worker_task, timeout=2.0)
                        except (asyncio.CancelledError, asyncio.TimeoutError):
                            pass
                    else:
                        try:
                            await asyncio.wait_for(ctx.pcm_queue.put(None), timeout=10.0)
                            await asyncio.wait_for(ctx.worker_task, timeout=20.0)
                        except asyncio.TimeoutError:
                            logger.warning("ASR worker flush timed out on session %s", ctx.session_id)
                            ctx.worker_task.cancel()
                            try:
                                await asyncio.wait_for(ctx.worker_task, timeout=2.0)
                            except (asyncio.CancelledError, asyncio.TimeoutError):
                                pass

                # 3. Close WAV writer & commit final session summary (never leave _active stuck on disk error)
                try:
                    duration_ms = ctx.wav_writer.close()
                except OSError as exc:
                    logger.exception("Failed to close WAV writer cleanly on session %s", ctx.session_id)
                    duration_ms = ctx.wav_writer.duration_ms
                    final_status = "failed"
                    disk_note = f"关闭录音文件失败（{exc}）"
                    final_message = f"{final_message}；{disk_note}" if disk_note not in final_message else final_message

                ctx.status = final_status
                ctx.status_message = final_message
                try:
                    summary = self.db.update_session(
                        ctx.session_id,
                        status=final_status,
                        status_message=final_message,
                        duration_ms=duration_ms,
                        ended=True,
                    )
                except Exception as exc:
                    logger.exception("Failed to update final session record on session %s", ctx.session_id)
                    summary = {
                        "id": ctx.session_id,
                        "source_type": ctx.source_type,
                        "source_label": ctx.source_label,
                        "source_url": ctx.source_url,
                        "room_id": ctx.room_id,
                        "status": "failed",
                        "status_message": f"{final_message}（数据库更新失败: {exc}）",
                        "duration_ms": duration_ms,
                    }
            finally:
                if self._active is ctx:
                    self._active = None

            await self._broadcast_state()
            await self.broadcaster.broadcast("session_finished", {"session": summary})
            return summary

    async def shutdown(self) -> None:
        if self._active is not None:
            await self.stop_active_session("服务正在关闭，已保存已录内容")
        self._asr_executor.shutdown(wait=False)

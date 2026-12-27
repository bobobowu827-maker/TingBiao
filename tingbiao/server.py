"""FastAPI application and HTTP/WebSocket endpoints for TingBiao (听标)."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tingbiao import __version__
from tingbiao.asr_engine import StreamingASREngine
from tingbiao.bilibili import resolve_bilibili_room
from tingbiao.config import Settings, load_settings
from tingbiao.db import Database, compute_storage_stats
from tingbiao.exporter import export_session_file
from tingbiao.extension_bridge import ExtensionBridge, register_extension_routes
from tingbiao.feishu import FeishuNotifier
from tingbiao.security import (
    configure_secure_logging,
    ensure_private_dir,
    ensure_within_dir,
    is_allowed_host,
    is_allowed_origin,
    is_cross_site_fetch,
    redact_secrets,
    validate_feishu_webhook_url,
    validate_safe_id,
)
from tingbiao.session_manager import EventBroadcaster, SessionManager

logger = logging.getLogger("tingbiao.server")
STATIC_DIR = Path(__file__).resolve().parent / "static"


# ------------------------------------------------------------------
# Request schemas
# ------------------------------------------------------------------
class KeywordCreateReq(BaseModel):
    term: str
    notify: bool = False
    enabled: bool = True


class KeywordUpdateReq(BaseModel):
    term: str | None = None
    notify: bool | None = None
    enabled: bool | None = None


class BilibiliResolveReq(BaseModel):
    input: str = Field(..., min_length=1, max_length=512)


class BilibiliStartReq(BaseModel):
    input: str = Field(..., min_length=1, max_length=512)


class TabStartReq(BaseModel):
    source_label: str = "Chrome 标签页音频"


class FeishuConfigReq(BaseModel):
    webhook_url: str | None = None
    secret: str | None = None
    clear_secret: bool = False
    cooldown_sec: int | None = None


def create_app(
    settings: Settings | None = None,
    *,
    asr_engine: StreamingASREngine | None = None,
    preload_model: bool = True,
) -> FastAPI:
    configure_secure_logging()
    cfg = settings or load_settings()
    cfg.ensure_dirs()
    ensure_private_dir(cfg.data_dir)
    ensure_private_dir(cfg.recordings_dir)
    ensure_private_dir(cfg.exports_dir)
    ensure_private_dir(cfg.runtime_dir)

    db = Database(cfg.db_path, cfg.recordings_dir, exports_dir=cfg.exports_dir)
    recovered_sessions = db.recover_interrupted_sessions()
    if recovered_sessions:
        logger.info("Recovered interrupted sessions on startup: %s", recovered_sessions)

    engine = asr_engine or StreamingASREngine(cfg)
    if preload_model:
        engine.load()

    broadcaster = EventBroadcaster()

    async def _on_notif_update(record: dict[str, Any]) -> None:
        await broadcaster.broadcast("notification", {"notification": record})

    notifier = FeishuNotifier(
        db,
        allow_test_loopback=cfg.allow_test_webhook_loopback,
        on_notification_update=_on_notif_update,
    )
    session_mgr = SessionManager(cfg, db, engine, notifier, broadcaster)
    extension_bridge = ExtensionBridge(cfg, session_mgr)
    session_io_locks: dict[str, asyncio.Lock] = {}
    cleanup_requested = asyncio.Event()

    async def run_deferred_cleanup() -> None:
        while True:
            await cleanup_requested.wait()
            cleanup_requested.clear()
            while db.privacy_cleanup_pending:
                await asyncio.sleep(3)
                await asyncio.to_thread(db.retry_privacy_cleanup)

    def _get_session_io_lock(session_id: str) -> asyncio.Lock:
        lock = session_io_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            session_io_locks[session_id] = lock
        return lock

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        configure_secure_logging()
        await notifier.start()
        if db.privacy_cleanup_pending:
            cleanup_requested.set()
        cleanup = asyncio.create_task(run_deferred_cleanup(), name="pending-db-cleanup")
        try:
            yield
        finally:
            cleanup.cancel()
            await asyncio.gather(cleanup, return_exceptions=True)
            await extension_bridge.shutdown()
            await session_mgr.shutdown()
            await notifier.wait_idle(timeout=3.0)
            await notifier.stop()
            db.close()

    app = FastAPI(title="听标 · 直播听记", version=__version__, lifespan=lifespan)
    app.state.settings = cfg
    app.state.db = db
    app.state.asr_engine = engine
    app.state.notifier = notifier
    app.state.session_manager = session_mgr
    app.state.extension_bridge = extension_bridge
    app.state.broadcaster = broadcaster
    app.state.recovered_sessions = recovered_sessions

    @app.exception_handler(RequestValidationError)
    async def request_validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors: list[dict[str, Any]] = []
        for err in exc.errors():
            sanitized_errors.append(
                {
                    "type": err.get("type", "validation_error"),
                    "loc": list(err.get("loc", ())),
                    "msg": redact_secrets(str(err.get("msg", "请求参数校验失败"))),
                }
            )
        return JSONResponse(status_code=422, content={"detail": sanitized_errors})

    # ------------------------------------------------------------------
    # Localhost security middleware: Host, Origin, Sec-Fetch-Site
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def loopback_security_guard(request: Request, call_next):
        host = request.headers.get("host")
        if not is_allowed_host(host, cfg.port):
            return JSONResponse(
                status_code=403,
                content={"detail": "仅允许从本机回环地址（127.0.0.1 / localhost）访问"},
            )

        origin = request.headers.get("origin")
        if origin and not is_allowed_origin(origin, cfg.port, require_present=True):
            return JSONResponse(
                status_code=403,
                content={"detail": "拒绝跨源请求（Origin 不受信任）"},
            )

        sec_fetch_site = request.headers.get("sec-fetch-site")
        if is_cross_site_fetch(sec_fetch_site):
            return JSONResponse(
                status_code=403,
                content={"detail": "拒绝跨站请求（Sec-Fetch-Site 校验未通过）"},
            )

        response = await call_next(request)
        if request.method in {"PATCH", "DELETE", "PUT"} and db.privacy_cleanup_pending:
            cleanup_requested.set()
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "connect-src 'self' ws://127.0.0.1:* ws://localhost:*; "
            "media-src 'self' blob:; "
            "img-src 'self' data:; "
            "font-src 'self'; "
            "object-src 'none'; "
            "base-uri 'self'; "
            "frame-ancestors 'none'"
        )
        return response

    # ------------------------------------------------------------------
    # Health, Status, Metrics
    # ------------------------------------------------------------------
    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        eng_st = engine.status()
        feishu_pub = db.get_feishu_config_public()
        storage = compute_storage_stats(cfg.data_dir)
        storage["privacy_cleanup_pending"] = db.privacy_cleanup_pending
        return {
            "ok": True,
            "version": __version__,
            "host": cfg.host,
            "port": cfg.port,
            "asr": {
                "ready": eng_st.ready,
                "model_name": eng_st.model_name,
                "model_dir": eng_st.model_dir,
                "variant": eng_st.variant,
                "error": eng_st.error,
            },
            "feishu": feishu_pub,
            "storage": storage,
            "recovered_sessions": recovered_sessions,
            "live": session_mgr.get_live_state(),
        }

    @app.post("/api/engine/reload")
    async def api_reload_engine() -> dict[str, Any]:
        eng_st = engine.load()
        return {
            "ready": eng_st.ready,
            "model_name": eng_st.model_name,
            "model_dir": eng_st.model_dir,
            "variant": eng_st.variant,
            "error": eng_st.error,
        }

    @app.get("/api/metrics")
    async def api_metrics() -> dict[str, Any]:
        return session_mgr.get_metrics()

    # ------------------------------------------------------------------
    # Keywords CRUD
    # ------------------------------------------------------------------
    @app.get("/api/keywords")
    async def api_list_keywords() -> dict[str, Any]:
        return {"keywords": db.list_keywords()}

    @app.post("/api/keywords", status_code=201)
    async def api_create_keyword(req: KeywordCreateReq) -> dict[str, Any]:
        try:
            kw = db.create_keyword(req.term, notify=req.notify, enabled=req.enabled)
            return {"keyword": kw}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/keywords/{keyword_id}")
    async def api_update_keyword(keyword_id: int, req: KeywordUpdateReq) -> dict[str, Any]:
        try:
            kw = db.update_keyword(
                keyword_id,
                term=req.term,
                notify=req.notify,
                enabled=req.enabled,
            )
            return {"keyword": kw}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/keywords/{keyword_id}")
    async def api_delete_keyword(keyword_id: int) -> dict[str, Any]:
        deleted = db.delete_keyword(keyword_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="关键词不存在")
        return {"deleted": True, "id": keyword_id}

    # ------------------------------------------------------------------
    # Bilibili public room resolve & sessions control
    # ------------------------------------------------------------------
    @app.post("/api/sources/bilibili/resolve")
    async def api_resolve_bilibili(req: BilibiliResolveReq) -> dict[str, Any]:
        try:
            info = await resolve_bilibili_room(req.input, fetch_stream=True)
            return {"room": info.to_dict(include_stream_url=False)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=redact_secrets(str(exc))) from exc

    @app.post("/api/sessions/bilibili/start")
    async def api_start_bilibili(req: BilibiliStartReq) -> dict[str, Any]:
        try:
            summary = await session_mgr.start_bilibili_session(req.input)
            return {"session": summary}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc
        except RuntimeError as exc:
            status = 409 if "正在进行" in str(exc) else 503
            raise HTTPException(status_code=status, detail=redact_secrets(str(exc))) from exc

    @app.post("/api/sessions/tab/start")
    async def api_start_tab(req: TabStartReq) -> dict[str, Any]:
        try:
            summary = await session_mgr.start_tab_audio_session(req.source_label)
            return {"session": summary}
        except RuntimeError as exc:
            status = 409 if "正在进行" in str(exc) else 503
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.post("/api/sessions/stop")
    async def api_stop_session(
        session_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        if session_id is not None:
            try:
                validate_safe_id(session_id, "session_id")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        ext_stop = await extension_bridge.stop_matching_session(
            expected_session_id=session_id,
        )
        if ext_stop is not None:
            return ext_stop
        try:
            summary = await session_mgr.stop_active_session(
                "已手动停止并保存",
                expected_session_id=session_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"session": summary, "stopped": summary is not None}

    # ------------------------------------------------------------------
    # Sessions History, Detail, Audio Playback, Export, Delete
    # ------------------------------------------------------------------
    @app.get("/api/sessions")
    async def api_list_sessions(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        return {"sessions": db.list_sessions(limit=limit)}

    @app.get("/api/sessions/{session_id}")
    async def api_get_session(session_id: str) -> dict[str, Any]:
        try:
            validate_safe_id(session_id, "session_id")
            return db.get_session_detail(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/audio")
    async def api_get_session_audio(session_id: str):
        try:
            validate_safe_id(session_id, "session_id")
            audio_path = db.get_session_audio_path(session_id)
            if audio_path.is_symlink():
                raise ValueError("非法录音文件路径")
            safe_path = ensure_within_dir(cfg.recordings_dir, audio_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if not safe_path.is_file() or safe_path.stat().st_size <= 44:
            raise HTTPException(status_code=404, detail="该会话暂无可播放的录音文件")
        return FileResponse(path=safe_path, media_type="audio/wav", filename=safe_path.name)

    @app.get("/api/sessions/{session_id}/export/{fmt}")
    async def api_export_session(session_id: str, fmt: str):
        try:
            validate_safe_id(session_id, "session_id")
            async with _get_session_io_lock(session_id):
                path, media_type, filename = await asyncio.to_thread(
                    export_session_file, db, cfg.exports_dir, session_id, fmt
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(path=path, media_type=media_type, filename=filename)

    @app.delete("/api/sessions/{session_id}")
    async def api_delete_session(session_id: str) -> dict[str, Any]:
        try:
            validate_safe_id(session_id, "session_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if session_mgr.active_session_id == session_id:
            raise HTTPException(status_code=409, detail="无法删除正在录制的会话，请先停止收听")

        async with _get_session_io_lock(session_id):
            if session_mgr.active_session_id == session_id:
                raise HTTPException(status_code=409, detail="无法删除正在录制的会话，请先停止收听")
            notifier.cancel_session_notifications(session_id)
            deleted = await asyncio.to_thread(db.delete_session, session_id)

        lock = session_io_locks.get(session_id)
        if lock is not None and not lock.locked():
            session_io_locks.pop(session_id, None)

        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return {"deleted": True, "session_id": session_id}

    # ------------------------------------------------------------------
    # Feishu Config & Notifications Log
    # ------------------------------------------------------------------
    @app.get("/api/feishu/config")
    async def api_get_feishu_config() -> dict[str, Any]:
        return {"feishu": db.get_feishu_config_public()}

    @app.put("/api/feishu/config")
    async def api_save_feishu_config(req: FeishuConfigReq) -> dict[str, Any]:
        validated_url: str | None = None
        extras = [v for v in (req.webhook_url, req.secret) if v]
        if req.webhook_url is not None:
            trimmed = req.webhook_url.strip()
            if trimmed:
                try:
                    validated_url = validate_feishu_webhook_url(
                        trimmed, allow_test_loopback=cfg.allow_test_webhook_loopback
                    )
                except ValueError as exc:
                    raise HTTPException(
                        status_code=400, detail=redact_secrets(str(exc), extras)
                    ) from exc
            else:
                validated_url = ""

        secret_val = req.secret.strip() if req.secret is not None else None
        if secret_val == "":
            # Empty string in form means "keep existing secret unless clear_secret=true"
            secret_val = None

        prev_url = db.get_feishu_config_raw()["webhook_url"]
        public_cfg = db.save_feishu_config(
            webhook_url=validated_url,
            secret=secret_val,
            clear_secret=req.clear_secret,
            cooldown_sec=req.cooldown_sec,
        )
        if validated_url is not None and prev_url and validated_url != prev_url:
            notifier.on_config_cleared()
        return {"feishu": public_cfg}

    @app.delete("/api/feishu/config")
    async def api_clear_feishu_config() -> dict[str, Any]:
        public_cfg = db.clear_feishu_config()
        notifier.on_config_cleared()
        return {"feishu": public_cfg}

    @app.post("/api/feishu/test")
    async def api_test_feishu() -> dict[str, Any]:
        try:
            record = await notifier.send_test_message()
            return {"notification": record, "ok": record["status"] == "sent"}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc

    @app.get("/api/notifications")
    async def api_list_notifications(
        session_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        if session_id:
            try:
                validate_safe_id(session_id, "session_id")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"notifications": db.list_notifications(session_id=session_id, limit=limit)}

    # ------------------------------------------------------------------
    # WebSocket: Live events & Chrome Tab Audio ingest
    # ------------------------------------------------------------------
    def _validate_ws_headers(ws: WebSocket) -> bool:
        host = ws.headers.get("host")
        if not is_allowed_host(host, cfg.port):
            return False
        origin = ws.headers.get("origin")
        if origin and not is_allowed_origin(origin, cfg.port, require_present=True):
            return False
        if is_cross_site_fetch(ws.headers.get("sec-fetch-site")):
            return False
        return True

    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket):
        if not _validate_ws_headers(ws):
            await ws.close(code=1008, reason="Forbidden origin")
            return
        await ws.accept()
        queue = broadcaster.subscribe()

        async def _send_loop() -> None:
            # Send initial state snapshot immediately on connect
            await ws.send_json({"type": "state", "data": session_mgr.get_live_state()})
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=20.0)
                    await ws.send_json(msg)
                except asyncio.TimeoutError:
                    await ws.send_json({"type": "ping", "data": {}})

        async def _recv_loop() -> None:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    return

        send_task = asyncio.create_task(_send_loop(), name="ws-events-send")
        recv_task = asyncio.create_task(_recv_loop(), name="ws-events-recv")
        try:
            done, pending = await asyncio.wait(
                {send_task, recv_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                if task.cancelled():
                    continue
                exc = task.exception()
                if exc is not None:
                    raise exc
        except (WebSocketDisconnect, ConnectionError):
            logger.debug("WS events client disconnected")
        except OSError as exc:
            if type(exc).__name__ == "ClientDisconnected":
                logger.debug("WS events client disconnected")
            else:
                raise
        except RuntimeError as exc:
            msg_lower = str(exc).lower()
            if "disconnect" in msg_lower or "close" in msg_lower:
                logger.debug("WS events closed during send/receive: %s", exc)
            else:
                raise
        finally:
            broadcaster.unsubscribe(queue)
            for task in (send_task, recv_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(send_task, recv_task, return_exceptions=True)

    @app.websocket("/ws/tab-audio")
    async def ws_tab_audio(
        ws: WebSocket,
        session_id: str = Query(...),
        sample_rate: int = Query(default=48000, ge=8000, le=192000),
        fmt: str = Query(default="float32"),
    ):
        if not _validate_ws_headers(ws):
            await ws.close(code=1008, reason="Forbidden origin")
            return
        try:
            validate_safe_id(session_id, "session_id")
        except ValueError:
            await ws.close(code=1008, reason="Invalid session_id")
            return

        if fmt not in {"float32", "int16"}:
            await ws.close(code=1008, reason="Invalid sample format")
            return

        try:
            ws_token = session_mgr.attach_tab_audio_stream(session_id)
        except RuntimeError as exc:
            await ws.close(code=1008, reason=str(exc)[:120])
            return

        await ws.accept()
        stop_reason = "标签页共享已中止，已保存已录内容"
        try:
            while True:
                msg = await ws.receive()
                msg_type = msg.get("type")
                if msg_type == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    try:
                        res = await session_mgr.ingest_tab_audio_bytes(
                            session_id,
                            msg["bytes"],
                            src_sample_rate=sample_rate,
                            sample_format=fmt,
                            ws_token=ws_token,
                        )
                    except RuntimeError as exc:
                        stop_reason = str(exc)
                        try:
                            await ws.send_json({"type": "error", "data": {"message": stop_reason}})
                        except Exception:
                            pass
                        break
                    if res["backpressure"]:
                        await ws.send_json({"type": "backpressure", "data": res})
                elif msg.get("text"):
                    try:
                        ctrl = json.loads(msg["text"])
                    except Exception:
                        continue
                    if ctrl.get("type") == "stop":
                        stop_reason = str(ctrl.get("reason") or "已手动停止并保存")
                        break
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("WS tab-audio closed: %s", exc)
        finally:
            # Schedule finalization outside the dying WebSocket task so disconnect cancellation
            # can NEVER abort ASR tail flush or WAV closing.
            asyncio.create_task(
                session_mgr.handle_tab_audio_disconnected(
                    session_id,
                    reason=stop_reason,
                    ws_token=ws_token,
                ),
                name=f"finalize-{session_id}",
            )

    register_extension_routes(app, extension_bridge)

    # ------------------------------------------------------------------
    # Static UI
    # ------------------------------------------------------------------
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index_page():
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            return JSONResponse({"ok": True, "message": "TingBiao API ready (UI not built yet)"})
        return FileResponse(index_file)

    return app

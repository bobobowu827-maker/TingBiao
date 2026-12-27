"""Regression tests for R18: /ws/events disconnect detection, cleanup, and fast server shutdown."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.client import connect as ws_connect

from tingbiao.asr_engine import EngineStatus
from tingbiao.config import PROJECT_ROOT, load_settings
from tingbiao.server import create_app


class _StubASRProcessor:
    def accept_pcm_int16(self, pcm_i16: np.ndarray):
        return None, []

    def flush_tail(self):
        return []


class _StubASREngine:
    def load(self) -> EngineStatus:
        return self.status()

    def status(self) -> EngineStatus:
        return EngineStatus(
            ready=True,
            model_name="stub-model",
            model_dir=None,
            variant="fp32",
            error=None,
        )

    def create_session_stream(self) -> _StubASRProcessor:
        return _StubASRProcessor()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_ws_events_scope(port: int, *, host: str | None = None, origin: str | None = None) -> dict[str, Any]:
    resolved_host = host or f"127.0.0.1:{port}"
    resolved_origin = origin or f"http://127.0.0.1:{port}"
    return {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "ws",
        "path": "/ws/events",
        "raw_path": b"/ws/events",
        "query_string": b"",
        "headers": [
            (b"host", resolved_host.encode("ascii")),
            (b"origin", resolved_origin.encode("ascii")),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", port),
        "subprotocols": [],
    }


class _ASGIWebSocketPeer:
    """Deterministic in-process ASGI WebSocket client for /ws/events without TestClient CancelScope races."""

    def __init__(self, app, scope: dict[str, Any]) -> None:
        self._app = app
        self._scope = scope
        self._in_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._out_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.task: asyncio.Task[None] | None = None

    async def connect(self) -> None:
        await self._in_q.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(self._app(self._scope, self._receive, self._send))
        accepted = await asyncio.wait_for(self._out_q.get(), timeout=2.0)
        assert accepted["type"] == "websocket.accept"

    async def _receive(self) -> dict[str, Any]:
        return await self._in_q.get()

    async def _send(self, message: dict[str, Any]) -> None:
        await self._out_q.put(message)

    async def recv_json(self, *, timeout: float = 2.0) -> dict[str, Any]:
        msg = await asyncio.wait_for(self._out_q.get(), timeout=timeout)
        assert msg["type"] == "websocket.send", f"Unexpected ASGI frame: {msg}"
        return json.loads(msg["text"])

    async def recv_until(self, predicate, *, timeout: float = 2.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError("Timed out waiting for expected /ws/events message")
            payload = await self.recv_json(timeout=remaining)
            if predicate(payload):
                return payload

    async def disconnect(self, code: int = 1000, *, timeout: float = 1.5) -> None:
        await self._in_q.put({"type": "websocket.disconnect", "code": code})
        assert self.task is not None
        await asyncio.wait_for(self.task, timeout=timeout)


_TEMP_SERVER_BOOTSTRAP = """
import sys
from pathlib import Path
import uvicorn
from tingbiao.asr_engine import EngineStatus
from tingbiao.config import PROJECT_ROOT, load_settings
from tingbiao.server import create_app

class _StubProc:
    def accept_pcm_int16(self, pcm):
        return None, []
    def flush_tail(self):
        return []

class _StubEngine:
    def load(self):
        return self.status()
    def status(self):
        return EngineStatus(
            ready=True,
            model_name="stub-model",
            model_dir=None,
            variant="fp32",
            error=None,
        )
    def create_session_stream(self):
        return _StubProc()

data_dir = Path(sys.argv[1])
port = int(sys.argv[2])
cfg = load_settings(data_dir=data_dir, models_dir=PROJECT_ROOT / "models", port=port)
app = create_app(settings=cfg, asr_engine=_StubEngine(), preload_model=False)
config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info", access_log=False)
uvicorn.Server(config).run()
"""


async def _start_isolated_temp_server(tmp_path: Path):
    """Spawn a strictly isolated temporary TingBiao server on an ephemeral loopback port."""
    port = _find_free_port()
    data_dir = tmp_path / "isolated_data"
    log_path = tmp_path / "temp_server.log"
    log_fp = log_path.open("w+", encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("TINGBIAO_PORT", None)
    env.pop("TINGBIAO_DATA_DIR", None)
    env.pop("TINGBIAO_RUNTIME_DIR", None)

    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _TEMP_SERVER_BOOTSTRAP,
        str(data_dir),
        str(port),
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=log_fp,
        stderr=log_fp,
    )

    base_url = f"http://127.0.0.1:{port}"
    async with httpx.AsyncClient(base_url=base_url, trust_env=False, timeout=1.0) as client:
        deadline = time.monotonic() + 8.0
        ready = False
        while time.monotonic() < deadline:
            if proc.returncode is not None:
                log_fp.flush()
                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                log_fp.close()
                raise RuntimeError(
                    f"Isolated temp server exited prematurely (rc={proc.returncode}):\n{log_text}"
                )
            try:
                resp = await client.get("/api/health")
                if resp.status_code == 200 and resp.json().get("ok") is True:
                    ready = True
                    break
            except Exception:
                pass
            await asyncio.sleep(0.05)

    if not ready:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        log_fp.flush()
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        log_fp.close()
        raise RuntimeError(f"Isolated temp server failed to become healthy:\n{log_text}")

    return proc, port, log_fp, log_path


async def _cleanup_temp_server(proc, log_fp) -> None:
    try:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    finally:
        log_fp.close()


async def _recv_until(ws, predicate, *, timeout: float = 2.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError("Timed out waiting for expected /ws/events message")
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        msg = json.loads(raw)
        if predicate(msg):
            return msg


def _assert_clean_temp_server_exit(rc: int, elapsed: float, log_text: str) -> None:
    """Assert fast, graceful uvicorn shutdown with explicit completion logs and zero errors.

    Uvicorn's `Server.capture_signals()` intentionally re-raises the captured `SIGTERM`
    after completing lifespan shutdown and logging `Finished server process`, which yields
    `rc == -signal.SIGTERM` (-15). Thus only `rc == 0` or `rc == -signal.SIGTERM` backed
    by complete shutdown logs and clean stderr is accepted.
    """
    assert elapsed < 3.0, f"Temp server took {elapsed:.2f}s to exit:\n{log_text}"
    assert "Application shutdown complete." in log_text, (
        f"Missing 'Application shutdown complete.' (rc={rc}):\n{log_text}"
    )
    assert "Finished server process" in log_text, (
        f"Missing 'Finished server process' (rc={rc}):\n{log_text}"
    )
    assert "Traceback" not in log_text, f"Unexpected traceback during shutdown:\n{log_text}"
    assert "Exception in ASGI application" not in log_text, (
        f"Unexpected ASGI exception during shutdown:\n{log_text}"
    )
    assert "timeout graceful shutdown exceeded" not in log_text, (
        f"Graceful shutdown timed out:\n{log_text}"
    )
    assert "ERROR" not in log_text, f"Unexpected ERROR log during shutdown:\n{log_text}"
    assert rc in (0, -signal.SIGTERM), f"Unexpected temp server returncode rc={rc}:\n{log_text}"


# ------------------------------------------------------------------
# 1. Security checks (Host / Origin / Sec-Fetch-Site)
# ------------------------------------------------------------------
def test_ws_events_security_headers_rejected(tmp_path: Path):
    port = _find_free_port()
    host = f"127.0.0.1:{port}"
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=PROJECT_ROOT / "models", port=port)
    app = create_app(settings=cfg, asr_engine=_StubASREngine(), preload_model=False)

    with TestClient(app, base_url=f"http://{host}") as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                "/ws/events",
                headers={"Host": "evil.example:8765", "Origin": f"http://{host}"},
            ):
                pass
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                "/ws/events",
                headers={"Host": host, "Origin": "https://evil.example"},
            ):
                pass
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                "/ws/events",
                headers={"Host": host, "Origin": f"http://{host}", "Sec-Fetch-Site": "cross-site"},
            ):
                pass


# ------------------------------------------------------------------
# 2. Dual-workbench isolation, immediate unsubscribe, zero subtask leak & error propagation
# ------------------------------------------------------------------
async def test_ws_events_dual_workbench_isolation_no_leak_and_error_propagates(
    tmp_path: Path, monkeypatch
):
    port = _find_free_port()
    host = f"127.0.0.1:{port}"
    cfg = load_settings(data_dir=tmp_path / "data", models_dir=PROJECT_ROOT / "models", port=port)
    app = create_app(settings=cfg, asr_engine=_StubASREngine(), preload_model=False)
    scope = _make_ws_events_scope(port)

    try:
        # Part A: Two independent workbenches connect and both receive initial state
        ws2 = _ASGIWebSocketPeer(app, scope)
        ws1 = _ASGIWebSocketPeer(app, scope)
        await ws2.connect()
        init2 = await ws2.recv_json()
        assert init2["type"] == "state"
        assert init2["data"]["active"] is False
        assert init2["data"]["status"] == "idle"

        await ws1.connect()
        init1 = await ws1.recv_json()
        assert init1["type"] == "state"
        assert init1["data"]["active"] is False
        assert len(app.state.broadcaster._subscribers) == 2

        # Disconnect ws1: handler MUST finish immediately (not after 20s) and leave 1 subscriber & 2 subtasks (ws2 only)
        await ws1.disconnect(code=1000, timeout=1.5)
        assert len(app.state.broadcaster._subscribers) == 1
        remaining_tasks = [t for t in asyncio.all_tasks() if t.get_name().startswith("ws-events-")]
        assert len(remaining_tasks) == 2

        # ws2 MUST still receive live session state & finish events undisturbed
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url=f"http://{host}",
            headers={"Host": host, "Origin": f"http://{host}"},
        ) as client:
            r_start = await client.post("/api/sessions/tab/start", json={"source_label": "双工作台验证"})
            assert r_start.status_code == 200
            sid = r_start.json()["session"]["id"]

            ev_start = await ws2.recv_until(
                lambda m: m.get("type") == "state"
                and m.get("data", {}).get("active") is True
                and m.get("data", {}).get("session_id") == sid
            )
            assert ev_start["data"]["session_id"] == sid

            r_stop = await client.post("/api/sessions/stop", params={"session_id": sid})
            assert r_stop.status_code == 200
            assert r_stop.json()["stopped"] is True

            ev_fin = await ws2.recv_until(
                lambda m: m.get("type") == "session_finished"
                and m.get("data", {}).get("session", {}).get("id") == sid
            )
            assert ev_fin["data"]["session"]["status"] == "completed"

        # Disconnect ws2 too: zero subscribers and zero leaked ws-events-* subtasks remain
        await ws2.disconnect(code=1000, timeout=1.5)
        assert len(app.state.broadcaster._subscribers) == 0
        leaked = [t for t in asyncio.all_tasks() if t.get_name().startswith("ws-events-")]
        assert leaked == []

        # Part B: Unexpected bug inside _send_loop MUST NOT be silently swallowed
        def _boom():
            raise ValueError("simulated state bug")

        monkeypatch.setattr(app.state.session_manager, "get_live_state", _boom)
        in_q2: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        await in_q2.put({"type": "websocket.connect"})

        async def _receive2():
            return await in_q2.get()

        async def _send2(_message: dict[str, Any]):
            return None

        with pytest.raises(ValueError, match="simulated state bug"):
            await asyncio.wait_for(app(scope, _receive2, _send2), timeout=2.0)

        assert len(app.state.broadcaster._subscribers) == 0
        leaked_after_err = [
            t for t in asyncio.all_tasks() if t.get_name().startswith("ws-events-")
        ]
        assert leaked_after_err == []
    finally:
        await app.state.extension_bridge.shutdown()
        await app.state.session_manager.shutdown()
        app.state.db.close()


# ------------------------------------------------------------------
# 3. Real isolated temporary server integration regressions (SIGTERM < 3s)
# ------------------------------------------------------------------
async def test_temp_server_shutdown_fast_with_idle_connected_workbench_and_second_peer_receives_state(
    tmp_path: Path,
):
    """Isolated temp server with idle connected workbench exits cleanly within <3s on SIGTERM,
    and closing one workbench does not disrupt another workbench's state updates."""
    proc, port, log_fp, log_path = await _start_isolated_temp_server(tmp_path)
    ws_url = f"ws://127.0.0.1:{port}/ws/events"
    origin = f"http://127.0.0.1:{port}"
    ws1 = None
    ws2 = None
    try:
        ws1 = await ws_connect(ws_url, origin=origin, proxy=None, open_timeout=3.0)
        ws2 = await ws_connect(ws_url, origin=origin, proxy=None, open_timeout=3.0)

        init1 = json.loads(await asyncio.wait_for(ws1.recv(), timeout=2.0))
        init2 = json.loads(await asyncio.wait_for(ws2.recv(), timeout=2.0))
        assert init1["type"] == "state" and init1["data"]["status"] == "idle"
        assert init2["type"] == "state" and init2["data"]["status"] == "idle"

        # Disconnect workbench 1; workbench 2 MUST keep receiving state transitions
        await ws1.close()
        ws1 = None

        async with httpx.AsyncClient(
            base_url=origin,
            trust_env=False,
            timeout=3.0,
        ) as client:
            r_start = await client.post("/api/sessions/tab/start", json={"source_label": "临时回归会话"})
            assert r_start.status_code == 200
            sid = r_start.json()["session"]["id"]

            started_ev = await _recv_until(
                ws2,
                lambda m: m.get("type") == "state"
                and m.get("data", {}).get("active") is True
                and m.get("data", {}).get("session_id") == sid,
            )
            assert started_ev["data"]["session_id"] == sid

            r_stop = await client.post("/api/sessions/stop", params={"session_id": sid})
            assert r_stop.status_code == 200
            assert r_stop.json()["stopped"] is True

            await _recv_until(
                ws2,
                lambda m: m.get("type") == "session_finished"
                and m.get("data", {}).get("session", {}).get("id") == sid,
            )

        # Now keep ws2 connected and completely idle, then send SIGTERM to our temp server
        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        rc = await asyncio.wait_for(proc.wait(), timeout=5.0)
        elapsed = time.monotonic() - t0

        log_fp.flush()
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        _assert_clean_temp_server_exit(rc, elapsed, log_text)
    finally:
        for ws in (ws1, ws2):
            if ws is not None:
                try:
                    await ws.close()
                except Exception:
                    pass
        await _cleanup_temp_server(proc, log_fp)


async def test_temp_server_shutdown_fast_right_after_workbench_disconnects(tmp_path: Path):
    """Isolated temp server stops cleanly within <3s immediately after an idle workbench closes."""
    proc, port, log_fp, log_path = await _start_isolated_temp_server(tmp_path)
    ws_url = f"ws://127.0.0.1:{port}/ws/events"
    origin = f"http://127.0.0.1:{port}"
    ws = None
    try:
        ws = await ws_connect(ws_url, origin=origin, proxy=None, open_timeout=3.0)
        init_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
        assert init_msg["type"] == "state"
        assert init_msg["data"]["status"] == "idle"

        # Client actively closes the idle workbench, then server receives SIGTERM immediately
        await ws.close()
        ws = None
        await asyncio.sleep(0.05)

        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        rc = await asyncio.wait_for(proc.wait(), timeout=5.0)
        elapsed = time.monotonic() - t0

        log_fp.flush()
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        _assert_clean_temp_server_exit(rc, elapsed, log_text)
    finally:
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
        await _cleanup_temp_server(proc, log_fp)

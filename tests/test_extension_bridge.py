"""Isolated unit & security tests for the optional TingBiao Chrome extension bridge."""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from tingbiao.asr_engine import StreamingASREngine
from tingbiao.config import PROJECT_ROOT, load_settings
from tingbiao.extension_bridge import (
    EXTENSION_SOURCE_LABEL,
    EXTENSION_WS_PATH,
    ExtensionBridge,
    compute_auth_client_proof,
    compute_auth_server_proof,
    compute_pair_client_proof,
    compute_pair_server_proof,
    derive_binding_token,
)
from tingbiao.server import create_app

EXT_ID_A = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
EXT_ID_B = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
EXT_ORIGIN_A = f"chrome-extension://{EXT_ID_A}"
EXT_ORIGIN_B = f"chrome-extension://{EXT_ID_B}"
FIXTURE_A_WAV = PROJECT_ROOT / "test_artifacts" / "fixtures" / "isolation_source_a.wav"


def _pair_extension(
    client: TestClient,
    *,
    extension_id: str = EXT_ID_A,
    host: str = "127.0.0.1:8765",
) -> dict[str, str]:
    """Run the full same-origin pair-code generation + mutual-proof WS pairing flow."""
    resp = client.post(
        "/api/extension/pair-code",
        headers={"Origin": f"http://{host}", "Sec-Fetch-Site": "same-origin"},
    )
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "no-store"
    data = resp.json()
    pair_code = data["pair_code"]
    prefix, pair_id, pair_secret = pair_code.split(".")
    assert prefix == "TB1"

    origin = f"chrome-extension://{extension_id}"
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": origin, "Host": host},
    ) as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        assert hello["protocol"] == 1
        server_id = hello["server_id"]
        server_nonce = hello["server_nonce"]

        client_nonce = secrets.token_hex(32)
        client_proof = compute_pair_client_proof(
            pair_secret,
            server_id=server_id,
            server_nonce=server_nonce,
            client_nonce=client_nonce,
            extension_id=extension_id,
            pair_id=pair_id,
        )
        ws.send_json(
            {
                "type": "pair_request",
                "pair_id": pair_id,
                "client_nonce": client_nonce,
                "client_proof": client_proof,
            }
        )
        pair_ok = ws.receive_json()
        assert pair_ok["type"] == "pair_ok"
        binding_id = pair_ok["binding_id"]
        expected_server_proof = compute_pair_server_proof(
            pair_secret,
            server_id=server_id,
            binding_id=binding_id,
            extension_id=extension_id,
            server_nonce=server_nonce,
            client_nonce=client_nonce,
        )
        assert pair_ok["server_proof"] == expected_server_proof

        derived_token = derive_binding_token(
            pair_secret,
            server_id=server_id,
            binding_id=binding_id,
            extension_id=extension_id,
            server_nonce=server_nonce,
            client_nonce=client_nonce,
        )

    return {
        "pair_code": pair_code,
        "pair_id": pair_id,
        "pair_secret": pair_secret,
        "server_id": server_id,
        "binding_id": binding_id,
        "token": derived_token,
        "extension_id": extension_id,
        "origin": origin,
    }


def _wait_session_finalized(client: TestClient, session_id: str, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        detail_resp = client.get(f"/api/sessions/{session_id}")
        if detail_resp.status_code == 200:
            detail = detail_resp.json()
            if detail["session"]["status"] in {"completed", "failed"}:
                return detail
        time.sleep(0.05)
    raise AssertionError(f"Session {session_id} did not finalize within {timeout}s")


def test_extension_manifest_and_static_hygiene(app_client):
    client, _app, _cfg = app_client
    ext_dir = PROJECT_ROOT / "chrome-extension"
    manifest = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["manifest_version"] == 3
    assert set(manifest["permissions"]) == {"activeTab", "tabCapture", "offscreen", "storage"}
    assert "host_permissions" not in manifest
    assert "optional_permissions" not in manifest
    assert "content_scripts" not in manifest
    assert "externally_connectable" not in manifest
    assert "default_popup" not in manifest.get("action", {})
    assert manifest["options_page"] == "options.html"
    assert manifest["commands"]["_execute_action"]["suggested_key"]["mac"] == "MacCtrl+Shift+U"

    # Ensure zero hardcoded user paths, zero auto-unmute via tabs.update, and strict loopback WS only
    for path in sorted(ext_dir.glob("*.js")):
        src = path.read_text(encoding="utf-8")
        assert "/Users/" not in src
        assert "experiments/tabcapture" not in src
        assert not re.search(r"tabs\.update\([^)]*muted\s*:\s*false", src)

    # Audit chrome.tabs.update usage: strictly one verified-target-only mute call, never on abnormal stops
    bg_src = (ext_dir / "background.js").read_text(encoding="utf-8")
    off_src = (ext_dir / "offscreen.js").read_text(encoding="utf-8")
    tabs_update_calls = re.findall(r"chrome\.tabs\.update\([^)]*\)", bg_src)
    assert len(tabs_update_calls) == 1
    assert "targetTabId" in tabs_update_calls[0]
    assert "muted: true" in tabs_update_calls[0]
    assert "chrome.tabs.update" not in off_src
    assert 'type: "offscreen:stopRequest"' in off_src
    assert 'type: "offscreen:forcedStop"' in off_src
    # Abnormal stop handlers must NEVER quiet-mute or flush suspicious/revoked tail
    for abnormal_reason in ("navigation", "reload", "tab_replaced", "forced_stop", "revoked", "disconnected"):
        assert re.search(
            rf'reasonCode:\s*"{abnormal_reason}"[^}}]*discardTail:\s*true[^}}]*tryQuietMute:\s*false',
            bg_src,
            re.DOTALL,
        ), f"Abnormal stop {abnormal_reason} must discard tail and never mute tabs"
    # Stopped state clears action badge cleanly
    assert 'uiStatus.status === "stopped"' in bg_src
    assert 'text = "";' in bg_src

    # Local pairing guidance page and assets are served cleanly with CSP
    for static_path in ("/static/extension.html", "/static/extension.js", "/static/extension.css"):
        r = client.get(static_path)
        assert r.status_code == 200
        assert "Content-Security-Policy" in r.headers

    html = client.get("/static/extension.html").text
    assert "<script src=\"/static/extension.js\" defer></script>" in html
    assert "chrome://extensions/" in html
    assert "自动连播" in html
    assert "取消静音" in html


def test_normal_routes_never_relaxed_and_ws_rejects_bad_origin_host_query(app_client):
    client, _app, _cfg = app_client

    # Normal REST endpoints MUST continue rejecting chrome-extension:// origins
    for method, path in (
        ("GET", "/api/health"),
        ("GET", "/api/sessions"),
        ("GET", "/api/extension/status"),
        ("POST", "/api/extension/pair-code"),
        ("POST", "/api/extension/revoke"),
    ):
        resp = client.request(method, path, headers={"Origin": EXT_ORIGIN_A})
        assert resp.status_code == 403

    # Normal WebSockets MUST continue rejecting chrome-extension:// origins
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/events", headers={"Origin": EXT_ORIGIN_A}):
            pass

    # Dedicated extension WS rejects invalid origins, hosts, and any query string
    bad_origins = [
        None,
        "",
        "http://127.0.0.1:8765",
        "https://evil.example",
        "chrome-extension://short",
        "chrome-extension://zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
        "chrome-extension://AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        f"{EXT_ORIGIN_A}/extra",
    ]
    for bad_origin in bad_origins:
        headers = {"Host": "127.0.0.1:8765"}
        if bad_origin is not None:
            headers["Origin"] = bad_origin
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(EXTENSION_WS_PATH, headers=headers):
                pass

    for bad_host in ("evil.example:8765", "127.0.0.1:9999", "localhost:8765"):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                EXTENSION_WS_PATH,
                headers={"Origin": EXT_ORIGIN_A, "Host": bad_host},
            ):
                pass

    # Forbid passing secrets or parameters via URL query string
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            f"{EXTENSION_WS_PATH}?token=secret123",
            headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
        ):
            pass


def test_unpaired_rejected_and_pair_code_is_strictly_one_time_and_bound(app_client):
    client, _app, cfg = app_client

    # 1. Unpaired extension auth is rejected cleanly
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        ws.send_json(
            {
                "type": "auth",
                "action": "capture",
                "binding_id": "ext_0000000000000000",
                "client_nonce": secrets.token_hex(32),
                "client_proof": "0" * 64,
                "sample_rate": 16000,
                "fmt": "int16",
            }
        )
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "auth_failed"

    # 2. Pair once and confirm status NEVER echoes secrets
    paired = _pair_extension(client, extension_id=EXT_ID_A)
    st = client.get("/api/extension/status").json()
    assert st["paired"] is True
    assert st["binding_id"] == paired["binding_id"]
    assert st["has_pending_pair_code"] is False
    st_dump = json.dumps(st, ensure_ascii=False)
    assert paired["pair_code"] not in st_dump
    assert paired["pair_secret"] not in st_dump
    assert paired["token"] not in st_dump

    # Persisted pairing state file must be owner-only 0o600
    state_file = cfg.runtime_dir / "extension_pairing.json"
    assert state_file.is_file()
    assert stat.S_IMODE(os.stat(state_file).st_mode) == 0o600

    # 3. Reusing the same one-time pair code MUST fail
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws:
        hello = ws.receive_json()
        cn = secrets.token_hex(32)
        proof = compute_pair_client_proof(
            paired["pair_secret"],
            server_id=hello["server_id"],
            server_nonce=hello["server_nonce"],
            client_nonce=cn,
            extension_id=EXT_ID_A,
            pair_id=paired["pair_id"],
        )
        ws.send_json(
            {
                "type": "pair_request",
                "pair_id": paired["pair_id"],
                "client_nonce": cn,
                "client_proof": proof,
            }
        )
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "pair_expired"

    # 4. Different extension ID trying to use Extension A's binding + token MUST fail
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_B, "Host": "127.0.0.1:8765"},
    ) as ws:
        hello = ws.receive_json()
        cn = secrets.token_hex(32)
        proof = compute_auth_client_proof(
            paired["token"],
            server_id=hello["server_id"],
            binding_id=paired["binding_id"],
            extension_id=EXT_ID_B,
            server_nonce=hello["server_nonce"],
            client_nonce=cn,
            action="verify",
        )
        ws.send_json(
            {
                "type": "auth",
                "action": "verify",
                "binding_id": paired["binding_id"],
                "client_nonce": cn,
                "client_proof": proof,
            }
        )
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "auth_failed"

    # 5. Legitimate Extension A verify succeeds with valid mutual server_proof
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws:
        hello = ws.receive_json()
        cn = secrets.token_hex(32)
        proof = compute_auth_client_proof(
            paired["token"],
            server_id=hello["server_id"],
            binding_id=paired["binding_id"],
            extension_id=EXT_ID_A,
            server_nonce=hello["server_nonce"],
            client_nonce=cn,
            action="verify",
        )
        ws.send_json(
            {
                "type": "auth",
                "action": "verify",
                "binding_id": paired["binding_id"],
                "client_nonce": cn,
                "client_proof": proof,
            }
        )
        ok = ws.receive_json()
        assert ok["type"] == "auth_ok"
        assert ok["busy"] is False
        expected_srv = compute_auth_server_proof(
            paired["token"],
            server_id=hello["server_id"],
            binding_id=paired["binding_id"],
            extension_id=EXT_ID_A,
            server_nonce=hello["server_nonce"],
            client_nonce=cn,
            action="verify",
        )
        assert ok["server_proof"] == expected_srv


def _connect_and_start_capture(
    ws,
    paired: dict[str, str],
    *,
    extension_id: str = EXT_ID_A,
    sample_rate: int = 16000,
    fmt: str = "int16",
) -> dict[str, Any]:
    """Authenticate an extension WS for audio capture and verify mutual server proof."""
    hello = ws.receive_json()
    assert hello["type"] == "hello"
    cn = secrets.token_hex(32)
    client_proof = compute_auth_client_proof(
        paired["token"],
        server_id=hello["server_id"],
        binding_id=paired["binding_id"],
        extension_id=extension_id,
        server_nonce=hello["server_nonce"],
        client_nonce=cn,
        action="capture",
    )
    ws.send_json(
        {
            "type": "auth",
            "action": "capture",
            "binding_id": paired["binding_id"],
            "client_nonce": cn,
            "client_proof": client_proof,
            "sample_rate": sample_rate,
            "fmt": fmt,
        }
    )
    ready = ws.receive_json()
    assert ready["type"] == "session_ready"
    assert ready["source_label"] == EXTENSION_SOURCE_LABEL
    expected_srv = compute_auth_server_proof(
        paired["token"],
        server_id=hello["server_id"],
        binding_id=paired["binding_id"],
        extension_id=extension_id,
        server_nonce=hello["server_nonce"],
        client_nonce=cn,
        action="capture",
    )
    assert ready["server_proof"] == expected_srv
    return ready


def _receive_non_backpressure(ws) -> dict[str, Any]:
    msg = ws.receive_json()
    while msg.get("type") == "backpressure":
        msg = ws.receive_json()
    return msg


@pytest.mark.parametrize("mode", ["success", "timeout", "different", "slow"])
def test_room_link_from_extension_to_signed_feishu(
    app_client, mock_feishu_server, monkeypatch, mode,
):
    """Real auth, ASR, keyword and signed webhook. Only public Bilibili metadata is stubbed."""
    client, app, _ = app_client
    seen = []
    cancelled = threading.Event()

    async def resolve(room_id, *, fetch_stream, timeout):
        seen.append((room_id, fetch_stream))
        if mode == "timeout":
            raise TimeoutError
        if mode == "slow":
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()
        return SimpleNamespace(
            room_id="1234567890", short_id=9 if mode == "different" else 6,
            uname="主播 · 甲", title="新作 & 问答", playable=False,
            public_url="https://example.invalid/?private=neverForward",
        )

    monkeypatch.setattr("tingbiao.session_manager.resolve_bilibili_room", resolve)
    app.state.notifier.allow_test_loopback = True
    app.state.db.save_feishu_config(
        webhook_url=mock_feishu_server.url, secret=mock_feishu_server.secret, cooldown_sec=60
    )
    app.state.db.create_keyword("发布会", notify=True)
    paired = _pair_extension(client)
    with client.websocket_connect(
        EXTENSION_WS_PATH, headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"}
    ) as ws:
        sid = _connect_and_start_capture(ws, paired)["session_id"]
        ws.send_json({"type": "bilibili_room", "room_id": "6"})
        ws.send_json({"type": "bilibili_room", "room_id": "1234567"})
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
        with wave.open(str(FIXTURE_A_WAV), "rb") as wav:
            pcm = wav.readframes(16000 * 10)
        for offset in range(0, len(pcm), 3200):
            ws.send_bytes(pcm[offset:offset+3200])
        ws.send_json({"type": "stop", "reason_code": "manual"})
        assert _receive_non_backpressure(ws)["type"] == "stop_ack"

    summary = _wait_session_finalized(client, sid, timeout=15)["session"]
    assert seen == [("6", False)]
    assert summary["room_id"] == "6"
    assert summary["source_url"] == "https://live.bilibili.com/6"
    assert summary["duration_ms"] == 10000
    client.portal.call(app.state.notifier.wait_idle)
    assert len(mock_feishu_server.requests) == 1
    message = mock_feishu_server.requests[0]
    assert message["sign_ok"]
    post = message["body"]["content"]["post"]["zh_cn"]
    assert post["content"][0][0]["href"] == summary["source_url"]
    assert post["content"][1][0]["text"] == "命中词：发布会"
    assert "neverForward" not in json.dumps(post)
    if mode == "success":
        assert summary["source_label"] == "扩展收听 · 主播 · 甲 · 新作 & 问答"
        assert post["title"] == "【听标提醒】主播 · 甲"
        assert "新作 & 问答" in post["content"][0][0]["text"]
    else:
        assert summary["source_label"] == "扩展收听 · B 站直播间 6"
        assert post["title"] == "【听标提醒】B 站直播间 6"
        assert post["content"][0][0]["text"] == "进入直播间 →"
    if mode == "slow":
        assert cancelled.is_set()


@pytest.mark.parametrize("first", [
    {"type": "bilibili_room", "room_id": "1?token=bad"},
    {"type": "bilibili_room", "room_id": "0"},
    {"type": "bilibili_room", "room_id": "００６"},
    {"type": "bilibili_room", "room_id": ["6"]},
    {"type": "bilibili_room", "room_id": "6", "title": "fake"},
    None,
])
def test_room_identity_cannot_be_injected_after_first_frame(app_client, monkeypatch, first):
    client, _, _ = app_client
    queries = []

    async def resolve(*args, **kwargs):
        queries.append(args)
        raise ValueError

    monkeypatch.setattr("tingbiao.session_manager.resolve_bilibili_room", resolve)
    paired = _pair_extension(client)
    with client.websocket_connect(
        EXTENSION_WS_PATH, headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"}
    ) as ws:
        sid = _connect_and_start_capture(ws, paired)["session_id"]
        if first is not None:
            ws.send_json(first)
        ws.send_bytes(bytes(3200))
        ws.send_json({"type": "bilibili_room", "room_id": "6"})
        ws.send_json({"type": "stop"})
        assert _receive_non_backpressure(ws)["type"] == "stop_ack"
    summary = _wait_session_finalized(client, sid)["session"]
    assert not queries
    assert summary["source_url"] is None and summary["room_id"] is None
    assert summary["source_label"] == EXTENSION_SOURCE_LABEL


def test_real_audio_asr_keyword_and_navigation_stop(
    tmp_path: Path,
    shared_asr_engine: StreamingASREngine,
):
    """Connect paired extension to real SessionManager + real ASR + keywords (no Feishu dispatch)."""
    assert FIXTURE_A_WAV.is_file(), "Missing isolation_source_a.wav fixture"
    cfg = load_settings(
        data_dir=tmp_path / "data",
        models_dir=PROJECT_ROOT / "models",
        port=18765,
    )
    app = create_app(settings=cfg, asr_engine=shared_asr_engine, preload_model=False)

    with TestClient(app, base_url="http://127.0.0.1:18765") as client:
        # Configure silent keyword (notify=False; never sends Feishu)
        kw_resp = client.post("/api/keywords", json={"term": "发布会", "notify": False, "enabled": True})
        assert kw_resp.status_code == 201

        # Pair on custom local port 18765
        paired = _pair_extension(client, extension_id=EXT_ID_A, host="127.0.0.1:18765")

        with wave.open(str(FIXTURE_A_WAV), "rb") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            pcm_bytes = wf.readframes(wf.getnframes())

        # Stream real audio via authenticated /ws/extension-audio
        with client.websocket_connect(
            EXTENSION_WS_PATH,
            headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:18765"},
        ) as ws:
            ready = _connect_and_start_capture(ws, paired, extension_id=EXT_ID_A)
            sid = ready["session_id"]

            # Send 100ms chunks (3200 bytes) + 0.5s trailing silence
            chunk_size = 3200
            for offset in range(0, len(pcm_bytes), chunk_size):
                ws.send_bytes(pcm_bytes[offset : offset + chunk_size])
            ws.send_bytes(b"\x00" * (16000))

            ws.send_json({"type": "stop", "reason_code": "navigation", "discard_tail": True})
            ack = _receive_non_backpressure(ws)
            assert ack["type"] == "stop_ack"
            assert "地址变化或跳转" in ack["reason"]

        detail = _wait_session_finalized(client, sid, timeout=15.0)
        sess = detail["session"]
        assert sess["status"] == "completed"
        assert sess["source_type"] == "tab_audio"
        assert sess["source_label"] == EXTENSION_SOURCE_LABEL
        assert sess["source_url"] is None
        assert "地址变化或跳转" in sess["status_message"]
        assert sess["duration_ms"] >= 5000
        assert len(detail["segments"]) >= 1
        assert any(h["keyword_term"] == "发布会" for h in detail["hits"])

        # Confirm zero secrets leaked into session detail
        dumped = json.dumps(detail, ensure_ascii=False)
        assert paired["token"] not in dumped
        assert paired["pair_code"] not in dumped


def test_busy_and_failed_start_never_disturb_existing_session(app_client):
    client, _app, _cfg = app_client
    paired = _pair_extension(client, extension_id=EXT_ID_A)

    # Start an existing workbench tab_audio session first
    start_resp = client.post("/api/sessions/tab/start", json={"source_label": "现有工作台会话"})
    assert start_resp.status_code == 200
    existing_sid = start_resp.json()["session"]["id"]

    # 1. Paired extension trying to start capture while busy MUST be rejected with "busy"
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws:
        hello = ws.receive_json()
        cn = secrets.token_hex(32)
        proof = compute_auth_client_proof(
            paired["token"],
            server_id=hello["server_id"],
            binding_id=paired["binding_id"],
            extension_id=EXT_ID_A,
            server_nonce=hello["server_nonce"],
            client_nonce=cn,
            action="capture",
        )
        ws.send_json(
            {
                "type": "auth",
                "action": "capture",
                "binding_id": paired["binding_id"],
                "client_nonce": cn,
                "client_proof": proof,
                "sample_rate": 16000,
                "fmt": "int16",
            }
        )
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "busy"

    # 2. Revoking extension pairing MUST NOT stop the unrelated workbench session
    rev = client.post("/api/extension/revoke")
    assert rev.status_code == 200
    assert rev.json()["stopped_session_id"] is None

    # Existing workbench session is STILL active!
    health = client.get("/api/health").json()
    assert health["live"]["active"] is True
    assert health["live"]["session_id"] == existing_sid

    # Clean up existing session
    stop_resp = client.post("/api/sessions/stop")
    assert stop_resp.status_code == 200
    assert stop_resp.json()["stopped"] is True


def test_workbench_graceful_stop_flushes_tail_and_preserves_duration(app_client):
    """Workbench /api/sessions/stop requests graceful stop so extension flushes its ~800ms tail."""
    client, app, _cfg = app_client
    paired = _pair_extension(client, extension_id=EXT_ID_A)
    chunk_100ms = b"\x01\x00" * 1600  # 100ms @ 16kHz int16 = 3200 bytes

    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws:
        ready = _connect_and_start_capture(ws, paired, extension_id=EXT_ID_A)
        sid = ready["session_id"]

        # Stream 1.0s of audio (10 chunks) while holding 0.8s (8 chunks) in client tail buffer
        for _ in range(10):
            ws.send_bytes(chunk_100ms)

        stop_holder: dict[str, Any] = {}

        def _stop_from_workbench():
            time.sleep(0.05)
            r = client.post(f"/api/sessions/stop?session_id={sid}")
            stop_holder["status_code"] = r.status_code
            stop_holder["body"] = r.json()

        t = threading.Thread(target=_stop_from_workbench)
        t.start()

        # Cooperating extension receives stop_request BEFORE stop_event finalizes WAV
        req = _receive_non_backpressure(ws)
        assert req["type"] == "stop_request"
        assert req["session_id"] == sid
        assert req["reason_code"] == "workbench_stop"
        assert req["flush_tail"] is True

        # Flush the ~800ms buffered tail, then send normal stop
        for _ in range(8):
            ws.send_bytes(chunk_100ms)
        ws.send_json({"type": "stop", "reason_code": "workbench_stop", "discard_tail": False})

        ack = _receive_non_backpressure(ws)
        assert ack["type"] == "stop_ack"
        assert ack["session_id"] == sid
        t.join(timeout=5.0)

    assert stop_holder["status_code"] == 200
    body = stop_holder["body"]
    assert body["stopped"] is True
    assert body["graceful_stop"] is True
    assert body["tail_may_be_truncated"] is False
    assert body["session"]["id"] == sid
    assert body["session"]["status"] == "completed"
    # Full 1000ms + 800ms flushed tail MUST be present in saved WAV
    assert body["session"]["duration_ms"] >= 1800
    assert app.state.extension_bridge._active_conn is None


def test_workbench_stop_uncooperative_double_times_out_cleanly_with_warning(app_client):
    """When a loopback test double ignores stop_request, /api/sessions/stop degrades cleanly in bounded time."""
    client, app, _cfg = app_client
    app.state.extension_bridge.graceful_stop_timeout_sec = 0.25
    paired = _pair_extension(client, extension_id=EXT_ID_A)
    chunk_100ms = b"\x01\x00" * 1600

    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws:
        ready = _connect_and_start_capture(ws, paired, extension_id=EXT_ID_A)
        sid = ready["session_id"]
        for _ in range(3):
            ws.send_bytes(chunk_100ms)

        stop_holder: dict[str, Any] = {}

        def _stop_from_workbench():
            t0 = time.monotonic()
            r = client.post(f"/api/sessions/stop?session_id={sid}")
            stop_holder["elapsed"] = time.monotonic() - t0
            stop_holder["status_code"] = r.status_code
            stop_holder["body"] = r.json()

        t = threading.Thread(target=_stop_from_workbench)
        t.start()

        # Uncooperative double receives stop_request and deliberately does NOT reply with stop
        req = _receive_non_backpressure(ws)
        assert req["type"] == "stop_request"
        assert req["session_id"] == sid

        # After bounded timeout, backend force-stops and sends fallback `stopped`
        forced = _receive_non_backpressure(ws)
        assert forced["type"] == "stopped"
        assert forced["code"] == "stop_timeout"
        t.join(timeout=5.0)

    assert stop_holder["status_code"] == 200
    assert stop_holder["elapsed"] < 2.0
    body = stop_holder["body"]
    assert body["stopped"] is True
    assert body["graceful_stop"] is False
    assert body["tail_may_be_truncated"] is True
    assert "超时" in body["warning"]
    assert "0.8" in body["warning"]
    assert "超时" in body["session"]["status_message"]
    assert body["session"]["id"] == sid
    assert body["session"]["status"] == "completed"
    assert app.state.extension_bridge._active_conn is None


def test_stale_session_id_and_wait_race_never_stop_new_session(app_client):
    """Stale session_id returns 409; waiting on an ending old session never stops a newly started one."""
    client, app, _cfg = app_client
    app.state.extension_bridge.graceful_stop_timeout_sec = 0.6
    paired = _pair_extension(client, extension_id=EXT_ID_A)
    chunk_100ms = b"\x01\x00" * 1600

    # Part A: Explicit stale session_id returns 409 and leaves active extension untouched
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws_old:
        sid_old = _connect_and_start_capture(ws_old, paired)["session_id"]
        ws_old.send_json({"type": "stop", "reason_code": "manual", "discard_tail": False})
        assert _receive_non_backpressure(ws_old)["type"] == "stop_ack"
    _wait_session_finalized(client, sid_old)

    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws_new:
        sid_new = _connect_and_start_capture(ws_new, paired)["session_id"]
        ws_new.send_bytes(chunk_100ms)

        stale_resp = client.post(f"/api/sessions/stop?session_id={sid_old}")
        assert stale_resp.status_code == 409

        # Active session sid_new must still be alive and responsive (no stop_request sent to it)
        ws_new.send_json({"type": "ping"})
        pong = _receive_non_backpressure(ws_new)
        assert pong["type"] == "pong"

        ws_new.send_json({"type": "stop", "reason_code": "manual", "discard_tail": False})
        assert _receive_non_backpressure(ws_new)["type"] == "stop_ack"
    _wait_session_finalized(client, sid_new)

    # Part B: Wait-race — stop request pins sid_1; sid_1 disconnects and sid_2 starts immediately;
    # the stop request MUST finish with sid_1 and NEVER disturb sid_2!
    stop_holder: dict[str, Any] = {}
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws1:
        sid_1 = _connect_and_start_capture(ws1, paired)["session_id"]
        ws1.send_bytes(chunk_100ms)

        def _stop_sid1():
            r = client.post("/api/sessions/stop")
            stop_holder["status_code"] = r.status_code
            stop_holder["body"] = r.json()

        t = threading.Thread(target=_stop_sid1)
        t.start()

        req = _receive_non_backpressure(ws1)
        assert req["type"] == "stop_request"
        assert req["session_id"] == sid_1
        # Disconnect ws1 abruptly without sending `stop`

    _wait_session_finalized(client, sid_1)

    # Immediately launch brand-new extension session sid_2
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws2:
        sid_2 = _connect_and_start_capture(ws2, paired)["session_id"]
        assert sid_2 != sid_1
        ws2.send_bytes(chunk_100ms)

        t.join(timeout=5.0)
        assert stop_holder["status_code"] == 200
        assert stop_holder["body"]["session"]["id"] == sid_1
        assert stop_holder["body"]["tail_may_be_truncated"] is True

        # sid_2 MUST remain active and completely untouched!
        health = client.get("/api/health").json()
        assert health["live"]["active"] is True
        assert health["live"]["session_id"] == sid_2
        ws2.send_json({"type": "ping"})
        assert _receive_non_backpressure(ws2)["type"] == "pong"

        ws2.send_json({"type": "stop", "reason_code": "manual", "discard_tail": False})
        assert _receive_non_backpressure(ws2)["type"] == "stop_ack"
    _wait_session_finalized(client, sid_2)


def test_navigation_during_workbench_stop_and_revoke_never_flush_tail(app_client):
    """Navigation during stop_request and revocation both discard tail and never leak suspicious audio."""
    client, app, _cfg = app_client
    paired = _pair_extension(client, extension_id=EXT_ID_A)
    chunk_100ms = b"\x01\x00" * 1600

    # Part A: Target tab navigated right before workbench stop -> extension discards tail & reports navigation
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws:
        sid_a = _connect_and_start_capture(ws, paired)["session_id"]
        for _ in range(4):
            ws.send_bytes(chunk_100ms)

        stop_holder: dict[str, Any] = {}

        def _stop_wb():
            r = client.post(f"/api/sessions/stop?session_id={sid_a}")
            stop_holder["status_code"] = r.status_code
            stop_holder["body"] = r.json()

        t = threading.Thread(target=_stop_wb)
        t.start()

        req = _receive_non_backpressure(ws)
        assert req["type"] == "stop_request"
        # Extension detects navigation: discards tail (does NOT send tail bytes) and stops with navigation
        ws.send_json({"type": "stop", "reason_code": "navigation", "discard_tail": True})
        ack = _receive_non_backpressure(ws)
        assert ack["type"] == "stop_ack"
        t.join(timeout=5.0)

    assert stop_holder["status_code"] == 200
    body_a = stop_holder["body"]
    assert body_a["stopped"] is True
    assert body_a["graceful_stop"] is False
    assert body_a["tail_may_be_truncated"] is True
    assert "跳转" in body_a["warning"]
    assert body_a["session"]["duration_ms"] == 400
    assert app.state.extension_bridge._active_conn is None

    # Part B: Revoking pairing while streaming immediately stops extension session & rejects reuse
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws:
        sid_b = _connect_and_start_capture(ws, paired)["session_id"]
        ws.send_bytes(chunk_100ms)

        revoke_result: dict[str, Any] = {}

        def _revoke():
            time.sleep(0.05)
            r = client.post("/api/extension/revoke")
            assert r.status_code == 200
            revoke_result.update(r.json())

        t2 = threading.Thread(target=_revoke)
        t2.start()
        revoked_msg = _receive_non_backpressure(ws)
        t2.join(timeout=5.0)
        assert revoked_msg["type"] == "revoked"
        assert revoked_msg["code"] == "pairing_revoked"
        assert revoke_result["stopped_session_id"] == sid_b

    detail_b = _wait_session_finalized(client, sid_b)
    assert detail_b["session"]["status"] == "completed"
    assert "撤销" in detail_b["session"]["status_message"]
    assert app.state.extension_bridge._active_conn is None

    # After revocation, previous token is permanently rejected
    with client.websocket_connect(
        EXTENSION_WS_PATH,
        headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
    ) as ws:
        hello = ws.receive_json()
        cn = secrets.token_hex(32)
        proof = compute_auth_client_proof(
            paired["token"],
            server_id=hello["server_id"],
            binding_id=paired["binding_id"],
            extension_id=EXT_ID_A,
            server_nonce=hello["server_nonce"],
            client_nonce=cn,
            action="capture",
        )
        ws.send_json(
            {
                "type": "auth",
                "action": "capture",
                "binding_id": paired["binding_id"],
                "client_nonce": cn,
                "client_proof": proof,
                "sample_rate": 16000,
                "fmt": "int16",
            }
        )
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "auth_failed"


def test_pairing_persists_across_restart_and_recovers_from_corruption(
    tmp_path: Path,
    shared_asr_engine: StreamingASREngine,
):
    cfg = load_settings(
        data_dir=tmp_path / "data",
        models_dir=PROJECT_ROOT / "models",
        port=8765,
    )
    app1 = create_app(settings=cfg, asr_engine=shared_asr_engine, preload_model=False)
    with TestClient(app1, base_url="http://127.0.0.1:8765") as client1:
        paired = _pair_extension(client1, extension_id=EXT_ID_A)

    # Restart app on same data_dir -> pairing & server_id persist automatically
    app2 = create_app(settings=cfg, asr_engine=shared_asr_engine, preload_model=False)
    with TestClient(app2, base_url="http://127.0.0.1:8765") as client2:
        st = client2.get("/api/extension/status").json()
        assert st["paired"] is True
        assert st["binding_id"] == paired["binding_id"]

        with client2.websocket_connect(
            EXTENSION_WS_PATH,
            headers={"Origin": EXT_ORIGIN_A, "Host": "127.0.0.1:8765"},
        ) as ws:
            hello = ws.receive_json()
            assert hello["server_id"] == paired["server_id"]
            cn = secrets.token_hex(32)
            proof = compute_auth_client_proof(
                paired["token"],
                server_id=hello["server_id"],
                binding_id=paired["binding_id"],
                extension_id=EXT_ID_A,
                server_nonce=hello["server_nonce"],
                client_nonce=cn,
                action="verify",
            )
            ws.send_json(
                {
                    "type": "auth",
                    "action": "verify",
                    "binding_id": paired["binding_id"],
                    "client_nonce": cn,
                    "client_proof": proof,
                }
            )
            ok = ws.receive_json()
            assert ok["type"] == "auth_ok"

    # Corrupt state file -> server recovers cleanly to unpaired state without crashing
    state_file = cfg.runtime_dir / "extension_pairing.json"
    state_file.write_text("{corrupt-json", encoding="utf-8")
    bridge = ExtensionBridge(cfg, app2.state.session_manager)
    assert bridge.get_public_status()["paired"] is False
    assert bridge.server_id.startswith("tb_srv_")


def test_js_protocol_matches_python_hmac_vectors():
    """Verify chrome-extension/protocol.js WebCrypto HMAC vectors match Python byte-for-byte."""
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not available in PATH")

    pair_secret = "a1b2c3d4" * 6
    server_id = "tb_srv_" + "01234567" * 4
    server_nonce = "11" * 32
    client_nonce = "22" * 32
    pair_id = "fedcba9876543210"
    binding_id = "ext_0123456789abcdef"

    script = f"""
const fs = require('fs');
const vm = require('vm');
const crypto = require('crypto');
const sandbox = {{
  crypto: crypto.webcrypto,
  TextEncoder,
  console,
  setTimeout,
  clearTimeout,
}};
sandbox.self = sandbox;
vm.runInNewContext(fs.readFileSync({json.dumps(str(PROJECT_ROOT / "chrome-extension" / "protocol.js"))}, 'utf8'), sandbox);
const P = sandbox.TingBiaoProtocol;
(async () => {{
  const out = {{
    wsUrl: P.buildWsUrl(18765),
    pairClient: await P.computePairClientProof({{
      pairSecret: {json.dumps(pair_secret)},
      serverId: {json.dumps(server_id)},
      serverNonce: {json.dumps(server_nonce)},
      clientNonce: {json.dumps(client_nonce)},
      extensionId: {json.dumps(EXT_ID_A)},
      pairId: {json.dumps(pair_id)},
    }}),
    pairServer: await P.computePairServerProof({{
      pairSecret: {json.dumps(pair_secret)},
      serverId: {json.dumps(server_id)},
      bindingId: {json.dumps(binding_id)},
      extensionId: {json.dumps(EXT_ID_A)},
      serverNonce: {json.dumps(server_nonce)},
      clientNonce: {json.dumps(client_nonce)},
    }}),
    derivedToken: await P.deriveBindingToken({{
      pairSecret: {json.dumps(pair_secret)},
      serverId: {json.dumps(server_id)},
      bindingId: {json.dumps(binding_id)},
      extensionId: {json.dumps(EXT_ID_A)},
      serverNonce: {json.dumps(server_nonce)},
      clientNonce: {json.dumps(client_nonce)},
    }}),
  }};
  out.authClient = await P.computeAuthClientProof({{
    token: out.derivedToken,
    serverId: {json.dumps(server_id)},
    bindingId: {json.dumps(binding_id)},
    extensionId: {json.dumps(EXT_ID_A)},
    serverNonce: {json.dumps(server_nonce)},
    clientNonce: {json.dumps(client_nonce)},
    action: 'capture',
  }});
  out.authServer = await P.computeAuthServerProof({{
    token: out.derivedToken,
    serverId: {json.dumps(server_id)},
    bindingId: {json.dumps(binding_id)},
    extensionId: {json.dumps(EXT_ID_A)},
    serverNonce: {json.dumps(server_nonce)},
    clientNonce: {json.dumps(client_nonce)},
    action: 'capture',
  }});
  console.log(JSON.stringify(out));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
    proc = subprocess.run([node_bin, "-e", script], capture_output=True, text=True, check=True)
    js_out = json.loads(proc.stdout.strip())

    assert js_out["wsUrl"] == "ws://127.0.0.1:18765/ws/extension-audio"
    assert js_out["pairClient"] == compute_pair_client_proof(
        pair_secret,
        server_id=server_id,
        server_nonce=server_nonce,
        client_nonce=client_nonce,
        extension_id=EXT_ID_A,
        pair_id=pair_id,
    )
    assert js_out["pairServer"] == compute_pair_server_proof(
        pair_secret,
        server_id=server_id,
        binding_id=binding_id,
        extension_id=EXT_ID_A,
        server_nonce=server_nonce,
        client_nonce=client_nonce,
    )
    py_token = derive_binding_token(
        pair_secret,
        server_id=server_id,
        binding_id=binding_id,
        extension_id=EXT_ID_A,
        server_nonce=server_nonce,
        client_nonce=client_nonce,
    )
    assert js_out["derivedToken"] == py_token
    assert js_out["authClient"] == compute_auth_client_proof(
        py_token,
        server_id=server_id,
        binding_id=binding_id,
        extension_id=EXT_ID_A,
        server_nonce=server_nonce,
        client_nonce=client_nonce,
        action="capture",
    )
    assert js_out["authServer"] == compute_auth_server_proof(
        py_token,
        server_id=server_id,
        binding_id=binding_id,
        extension_id=EXT_ID_A,
        server_nonce=server_nonce,
        client_nonce=client_nonce,
        action="capture",
    )

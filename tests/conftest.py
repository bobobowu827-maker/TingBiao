"""Shared pytest fixtures: isolated temp data dir, TestClient, mock Feishu HTTP server."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tingbiao.asr_engine import StreamingASREngine
from tingbiao.config import PROJECT_ROOT, load_settings
from tingbiao.feishu import compute_feishu_sign
from tingbiao.server import create_app


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="session")
def shared_asr_engine() -> StreamingASREngine:
    """Load the real sherpa-onnx model once per test session for fast, authentic tests."""
    settings = load_settings(models_dir=PROJECT_ROOT / "models")
    engine = StreamingASREngine(settings)
    engine.load()
    return engine


@pytest.fixture()
def isolated_settings(tmp_path: Path):
    port = 8765
    cfg = load_settings(
        data_dir=tmp_path / "data",
        models_dir=PROJECT_ROOT / "models",
        port=port,
    )
    return cfg


@pytest.fixture()
def app_client(tmp_path: Path, shared_asr_engine: StreamingASREngine):
    cfg = load_settings(
        data_dir=tmp_path / "data",
        models_dir=PROJECT_ROOT / "models",
        port=8765,
    )
    app = create_app(settings=cfg, asr_engine=shared_asr_engine, preload_model=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        yield client, app, cfg


class LocalMockFeishu:
    """Configurable local HTTP server simulating Feishu responses (success, code!=0, 429, 500)."""

    def __init__(self, secret: str = "") -> None:
        self.secret = secret
        self.port = find_free_port()
        self.requests: list[dict[str, Any]] = []
        self.response_queue: list[tuple[int, dict[str, Any]]] = []
        self.default_response: tuple[int, dict[str, Any]] = (200, {"code": 0, "msg": "ok"})
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                sign_ok = True
                if parent.secret:
                    expected = compute_feishu_sign(str(body.get("timestamp", "")), parent.secret)
                    sign_ok = body.get("sign") == expected
                with parent._lock:
                    parent.requests.append({"path": self.path, "body": body, "sign_ok": sign_ok})
                    if parent.response_queue:
                        status, resp_obj = parent.response_queue.pop(0)
                    else:
                        status, resp_obj = parent.default_response
                encoded = json.dumps(resp_obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format, *args):
                return

        self._httpd = HTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/hook/test"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture()
def mock_feishu_server():
    srv = LocalMockFeishu(secret="test_hmac_secret_123")
    try:
        yield srv
    finally:
        srv.close()

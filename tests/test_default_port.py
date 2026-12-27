"""Tests verifying the unified default port (18761) and explicit port overrides."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import tingbiao.__main__ as cli_main
from tingbiao.config import DEFAULT_PORT, PROJECT_ROOT, load_settings
from tingbiao.server import create_app


def test_config_default_port_and_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TINGBIAO_PORT", raising=False)
    monkeypatch.delenv("TINGBIAO_RUNTIME_DIR", raising=False)

    assert DEFAULT_PORT == 18761

    cfg_default = load_settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    assert cfg_default.host == "127.0.0.1"
    assert cfg_default.port == 18761
    assert cfg_default.base_url == "http://127.0.0.1:18761"

    monkeypatch.setenv("TINGBIAO_PORT", "   ")
    cfg_blank_env = load_settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    assert cfg_blank_env.port == 18761

    monkeypatch.setenv("TINGBIAO_PORT", "19123")
    cfg_env = load_settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    assert cfg_env.port == 19123
    assert cfg_env.base_url == "http://127.0.0.1:19123"

    # Explicit port parameter must override both environment variable and default.
    cfg_explicit = load_settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        port=19456,
    )
    assert cfg_explicit.port == 19456

    # Explicit 8765 override remains supported (e.g., existing TestClient fixtures).
    cfg_legacy = load_settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        port=8765,
    )
    assert cfg_legacy.port == 8765


def test_cli_help_shows_default_port_18761(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    old_umask = os.umask(0o077)
    os.umask(old_umask)
    monkeypatch.setattr(sys, "argv", ["tingbiao", "--help"])
    try:
        with pytest.raises(SystemExit) as exc_info:
            cli_main.main()
        assert exc_info.value.code == 0
    finally:
        os.umask(old_umask)

    out = capsys.readouterr().out
    assert "18761" in out
    assert "8765" not in out


@pytest.mark.parametrize(
    ("env_port", "cli_args", "expected_port"),
    [
        (None, [], 18761),
        ("19200", [], 19200),
        ("19200", ["--port", "19300"], 19300),
        (None, ["--port", "19400"], 19400),
    ],
)
def test_cli_main_port_precedence_without_binding_real_socket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_port: str | None,
    cli_args: list[str],
    expected_port: int,
) -> None:
    if env_port is None:
        monkeypatch.delenv("TINGBIAO_PORT", raising=False)
    else:
        monkeypatch.setenv("TINGBIAO_PORT", env_port)
    monkeypatch.delenv("TINGBIAO_RUNTIME_DIR", raising=False)

    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    recorded: dict[str, object] = {}

    class DummySocket:
        def __init__(self, port: int) -> None:
            self.port = port
            self.closed = False

        def close(self) -> None:
            self.closed = True

    def fake_bind(port: int) -> DummySocket:
        recorded["bound_port"] = port
        sock = DummySocket(port)
        recorded["sock"] = sock
        return sock

    def fake_create_app(*, settings, preload_model: bool = True):
        recorded["settings_port"] = settings.port
        return object()

    class DummyServer:
        def __init__(self, config) -> None:
            recorded["config_host"] = config.host
            recorded["config_port"] = config.port

        def run(self, sockets=None) -> None:
            recorded["run_sockets"] = sockets
            pid_file = data_dir / ".runtime" / f"tingbiao_{expected_port}.pid"
            meta_file = data_dir / ".runtime" / "instance.json"
            assert pid_file.is_file()
            assert meta_file.is_file()
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            assert meta["port"] == expected_port
            assert meta["host"] == "127.0.0.1"

    monkeypatch.setattr(cli_main, "_bind_loopback_socket", fake_bind)
    monkeypatch.setattr(cli_main, "create_app", fake_create_app)
    monkeypatch.setattr(cli_main.uvicorn, "Server", DummyServer)
    monkeypatch.setattr(
        sys,
        "argv",
        ["tingbiao", "--data-dir", str(data_dir), "--models-dir", str(models_dir), *cli_args],
    )

    old_umask = os.umask(0o077)
    os.umask(old_umask)
    try:
        rc = cli_main.main()
    finally:
        os.umask(old_umask)

    assert rc == 0
    assert recorded["bound_port"] == expected_port
    assert recorded["settings_port"] == expected_port
    assert recorded["config_host"] == "127.0.0.1"
    assert recorded["config_port"] == expected_port
    assert isinstance(recorded["sock"], DummySocket)
    assert recorded["sock"].closed is True
    assert not (data_dir / ".runtime" / f"tingbiao_{expected_port}.pid").exists()
    assert not (data_dir / ".runtime" / "instance.json").exists()


def test_app_reports_default_and_overridden_port_via_testclient(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TINGBIAO_PORT", raising=False)
    monkeypatch.delenv("TINGBIAO_RUNTIME_DIR", raising=False)

    cfg_default = load_settings(data_dir=tmp_path / "d1", models_dir=tmp_path / "m1")
    app_default = create_app(settings=cfg_default, preload_model=False)
    with TestClient(app_default, base_url="http://127.0.0.1:18761") as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["host"] == "127.0.0.1"
        assert body["port"] == 18761

        ext = client.get("/api/extension/status")
        assert ext.status_code == 200
        ext_body = ext.json()
        assert ext_body["port"] == 18761
        assert ext_body["ws_endpoint"] == "ws://127.0.0.1:18761/ws/extension-audio"

    cfg_override = load_settings(data_dir=tmp_path / "d2", models_dir=tmp_path / "m2", port=19876)
    app_override = create_app(settings=cfg_override, preload_model=False)
    with TestClient(app_override, base_url="http://127.0.0.1:19876") as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["port"] == 19876

        ext = client.get("/api/extension/status")
        assert ext.status_code == 200
        assert ext.json()["port"] == 19876
        assert ext.json()["ws_endpoint"] == "ws://127.0.0.1:19876/ws/extension-audio"


def test_runtime_scripts_and_ui_defaults_use_18761() -> None:
    start_sh = (PROJECT_ROOT / "scripts" / "start.sh").read_text(encoding="utf-8")
    assert 'PORT="${TINGBIAO_PORT:-18761}"' in start_sh
    assert 'else 18761)' in start_sh
    assert "8765" not in start_sh
    assert "REUSE_HEALTHY" in start_sh
    assert "PORT_OCCUPIED_FOREIGN" in start_sh
    assert "scripts/install.sh" in start_sh

    stop_sh = (PROJECT_ROOT / "scripts" / "stop.sh").read_text(encoding="utf-8")
    assert 'PORT="${TINGBIAO_PORT:-18761}"' in stop_sh
    assert 'else 18761)' in stop_sh
    assert "8765" not in stop_sh
    assert "PORT_OCCUPIED_FOREIGN" in stop_sh
    assert "STALE_MISMATCH_PID" in stop_sh

    protocol_js = (PROJECT_ROOT / "chrome-extension" / "protocol.js").read_text(encoding="utf-8")
    assert "const DEFAULT_PORT = 18761;" in protocol_js
    assert "8765" not in protocol_js

    options_html = (PROJECT_ROOT / "chrome-extension" / "options.html").read_text(encoding="utf-8")
    assert "ws://127.0.0.1:18761/ws/extension-audio" in options_html
    assert 'id="input-port" type="number" min="1" max="65535" value="18761"' in options_html
    assert "8765" not in options_html

    extension_html = (PROJECT_ROOT / "tingbiao" / "static" / "extension.html").read_text(encoding="utf-8")
    assert '<strong id="hint-port" class="mono">18761</strong>' in extension_html
    assert "8765" not in extension_html

    extension_js = (PROJECT_ROOT / "tingbiao" / "static" / "extension.js").read_text(encoding="utf-8")
    assert "String(data.port || 18761)" in extension_js
    assert "8765" not in extension_js

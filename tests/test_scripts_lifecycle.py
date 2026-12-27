"""Isolated lifecycle self-tests for scripts/start.sh, scripts/stop.sh, scripts/install.sh, and tingbiao/__main__.py.

All tests use temporary data directories and ephemeral loopback ports,
never touching default ./data, existing processes, real browsers, or models.
"""

from __future__ import annotations

import http.server
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tingbiao.config import DEFAULT_MODEL_NAME, PROJECT_ROOT

START_SH = PROJECT_ROOT / "scripts" / "start.sh"
STOP_SH = PROJECT_ROOT / "scripts" / "stop.sh"
INSTALL_SH = PROJECT_ROOT / "scripts" / "install.sh"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_open_spy(bin_dir: Path, marker_file: Path) -> None:
    """Place a harmless `open` spy in bin_dir so real macOS browser is never launched."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    spy = bin_dir / "open"
    spy.write_text(
        f"#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> {str(marker_file)!r}\nexit 0\n",
        encoding="utf-8",
    )
    spy.chmod(0o755)


def _start_foreign_health_server(port: int, payload: dict) -> tuple[http.server.ThreadingHTTPServer, list[tuple[str, str]], threading.Thread]:
    """Start an unrelated HTTP server on 127.0.0.1:<port> returning 200 on /api/health."""
    recorded: list[tuple[str, str]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            recorded.append(("GET", self.path))
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            recorded.append(("POST", self.path))
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, recorded, th


def test_foreign_service_200_health_rejected_without_browser_writes_or_signals(tmp_path: Path):
    """Foreign server returning 200 on /api/health (even spoofed JSON) must be rejected cleanly."""
    port = _free_port()
    data_dir = tmp_path / "data_foreign"
    spy_bin = tmp_path / "spy_bin"
    open_marker = tmp_path / "open_called.txt"
    _make_open_spy(spy_bin, open_marker)

    # Even if a stranger spoofs the exact TingBiao /api/health schema, process cross-check must reject it
    spoofed_payload = {
        "ok": True,
        "version": "0.1.0",
        "host": "127.0.0.1",
        "port": port,
        "asr": {"ready": True, "model_name": DEFAULT_MODEL_NAME},
        "feishu": {},
        "live": {},
        "storage": {"data_dir": str(data_dir.resolve())},
    }
    srv, recorded, _th = _start_foreign_health_server(port, spoofed_payload)

    # Also spawn an unrelated process whose command line contains the substring "tingbiao"
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", "tingbiao", "--port", str(port)]
    )
    try:
        env = os.environ.copy()
        env["PATH"] = f"{spy_bin}:/usr/bin:/bin"
        env["TINGBIAO_PORT"] = str(port)
        env["TINGBIAO_DATA_DIR"] = str(data_dir)
        # Deliberately omit TINGBIAO_NO_BROWSER (protected by spy `open`) to verify start.sh never opens browser
        env.pop("TINGBIAO_NO_BROWSER", None)

        res_start = subprocess.run([str(START_SH)], env=env, capture_output=True, text=True, timeout=15)
        assert res_start.returncode != 0, f"start.sh must fail on foreign port, got stdout={res_start.stdout}"
        assert "非听标" in res_start.stderr or "占用" in res_start.stderr
        assert not open_marker.exists(), "start.sh must NEVER open browser for a foreign service"
        assert not any(m == "POST" for m, _p in recorded), "start.sh must NEVER write to a foreign service"

        # stop.sh without PID file must refuse to touch foreign service
        res_stop_no_pid = subprocess.run([str(STOP_SH)], env=env, capture_output=True, text=True, timeout=15)
        assert res_stop_no_pid.returncode != 0
        assert not any(m == "POST" for m, _p in recorded), "stop.sh must NEVER POST to a foreign service"

        # stop.sh with stale PID pointing to unrelated process containing 'tingbiao' in cmdline
        runtime_dir = data_dir / ".runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        pid_file = runtime_dir / f"tingbiao_{port}.pid"
        pid_file.write_text(str(unrelated.pid), encoding="utf-8")

        res_stop_stale = subprocess.run([str(STOP_SH)], env=env, capture_output=True, text=True, timeout=15)
        assert res_stop_stale.returncode != 0  # foreign service is still occupying port
        assert unrelated.poll() is None, "stop.sh must NOT signal unrelated process containing 'tingbiao'"
        assert not pid_file.exists(), "stale mismatched PID file should be removed"
        assert not any(m == "POST" for m, _p in recorded), "stop.sh must NEVER POST to foreign service"
    finally:
        srv.shutdown()
        srv.server_close()
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_cross_instance_isolation_umask_and_graceful_stop(tmp_path: Path):
    """Real instance verifies umask 077, blocks same-data/other-port & other-data/same-port, and stops cleanly."""
    port_a = _free_port()
    port_b = _free_port()
    while port_b == port_a:
        port_b = _free_port()

    data_a = tmp_path / "data_a"
    data_b = tmp_path / "data_b"
    spy_bin = tmp_path / "spy_bin"
    open_marker = tmp_path / "open_called.txt"
    _make_open_spy(spy_bin, open_marker)

    base_env = os.environ.copy()
    base_env["TINGBIAO_NO_BROWSER"] = "1"

    env_a = base_env.copy()
    env_a["TINGBIAO_PORT"] = str(port_a)
    env_a["TINGBIAO_DATA_DIR"] = str(data_a)

    try:
        res = subprocess.run([str(START_SH)], env=env_a, capture_output=True, text=True, timeout=45)
        assert res.returncode == 0, f"start failed: stdout={res.stdout}\nstderr={res.stderr}"

        runtime_a = data_a / ".runtime"
        pid_file_a = runtime_a / f"tingbiao_{port_a}.pid"
        meta_file_a = runtime_a / "instance.json"
        log_file_a = runtime_a / f"server_{port_a}.log"

        assert pid_file_a.is_file()
        assert meta_file_a.is_file()
        pid_a = int(pid_file_a.read_text(encoding="utf-8").strip())

        # Check umask 077 permissions (owner-only)
        assert stat.S_IMODE(os.lstat(data_a).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(runtime_a).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(pid_file_a).st_mode) == 0o600
        assert stat.S_IMODE(os.lstat(meta_file_a).st_mode) == 0o600
        assert stat.S_IMODE(os.lstat(log_file_a).st_mode) == 0o600

        # 1) Same data_dir on a DIFFERENT port -> must fail and NOT overwrite PID
        env_same_data_diff_port = base_env.copy()
        env_same_data_diff_port["PATH"] = f"{spy_bin}:/usr/bin:/bin"
        env_same_data_diff_port.pop("TINGBIAO_NO_BROWSER", None)
        env_same_data_diff_port["TINGBIAO_PORT"] = str(port_b)
        env_same_data_diff_port["TINGBIAO_DATA_DIR"] = str(data_a)
        res_diff_port = subprocess.run(
            [str(START_SH)], env=env_same_data_diff_port, capture_output=True, text=True, timeout=15
        )
        assert res_diff_port.returncode != 0
        assert not open_marker.exists()
        assert int(pid_file_a.read_text(encoding="utf-8").strip()) == pid_a

        # 2) Different data_dir on the SAME port -> must fail and NOT open browser
        env_diff_data_same_port = base_env.copy()
        env_diff_data_same_port["PATH"] = f"{spy_bin}:/usr/bin:/bin"
        env_diff_data_same_port.pop("TINGBIAO_NO_BROWSER", None)
        env_diff_data_same_port["TINGBIAO_PORT"] = str(port_a)
        env_diff_data_same_port["TINGBIAO_DATA_DIR"] = str(data_b)
        res_diff_data = subprocess.run(
            [str(START_SH)], env=env_diff_data_same_port, capture_output=True, text=True, timeout=15
        )
        assert res_diff_data.returncode != 0
        assert not open_marker.exists()

        # 3) stop.sh targeting port_b with a forged PID pointing to port_a's real TingBiao PID -> must refuse!
        forged_pid_file = runtime_a / f"tingbiao_{port_b}.pid"
        forged_pid_file.write_text(str(pid_a), encoding="utf-8")
        env_stop_wrong_port = base_env.copy()
        env_stop_wrong_port["TINGBIAO_PORT"] = str(port_b)
        env_stop_wrong_port["TINGBIAO_DATA_DIR"] = str(data_a)
        res_wrong_stop = subprocess.run(
            [str(STOP_SH)], env=env_stop_wrong_port, capture_output=True, text=True, timeout=15
        )
        assert res_wrong_stop.returncode == 0
        assert "拒绝误杀" in res_wrong_stop.stdout
        assert not forged_pid_file.exists()
        # Real instance on port_a MUST still be alive!
        os.kill(pid_a, 0)

        # 4) Graceful stop on the real (data_a, port_a) instance
        res_stop = subprocess.run([str(STOP_SH)], env=env_a, capture_output=True, text=True, timeout=25)
        assert res_stop.returncode == 0, f"stop failed: {res_stop.stdout}\n{res_stop.stderr}"
        assert not pid_file_a.exists()
        assert not meta_file_a.exists()
        with pytest.raises(ProcessLookupError):
            os.kill(pid_a, 0)
    finally:
        subprocess.run([str(STOP_SH)], env=env_a, capture_output=True, text=True, timeout=20)


def test_rapid_concurrent_starts_reuse_single_instance(tmp_path: Path):
    """Two simultaneous start.sh launches (with minimal Finder PATH) serialize and reuse one PID."""
    port = _free_port()
    data_dir = tmp_path / "data_concurrent"

    env = os.environ.copy()
    env["PATH"] = "/usr/bin:/bin"  # Simulate minimal Finder .command PATH
    env["TINGBIAO_NO_BROWSER"] = "1"
    env["TINGBIAO_PORT"] = str(port)
    env["TINGBIAO_DATA_DIR"] = str(data_dir)

    try:
        p1 = subprocess.Popen([str(START_SH)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p2 = subprocess.Popen([str(START_SH)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out1, err1 = p1.communicate(timeout=50)
        out2, err2 = p2.communicate(timeout=50)

        assert p1.returncode == 0, f"p1 failed: {out1}\n{err1}"
        assert p2.returncode == 0, f"p2 failed: {out2}\n{err2}"

        pid_file = data_dir / ".runtime" / f"tingbiao_{port}.pid"
        meta_file = data_dir / ".runtime" / "instance.json"
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        assert meta["pid"] == pid
        assert meta["port"] == port

        # Exactly one started and one reused the same PID
        combined = out1 + "\n" + out2
        assert f"PID={pid}" in out1 and f"PID={pid}" in out2
        assert "直接复用" in combined or "复用" in combined

        # Third repeated start reuses immediately with identical PID
        res3 = subprocess.run([str(START_SH)], env=env, capture_output=True, text=True, timeout=15)
        assert res3.returncode == 0
        assert f"PID={pid}" in res3.stdout
        assert int(pid_file.read_text(encoding="utf-8").strip()) == pid
    finally:
        subprocess.run([str(STOP_SH)], env=env, capture_output=True, text=True, timeout=20)


def test_stop_timeout_never_sigkills(tmp_path: Path):
    """stop.sh must never actively SIGKILL a slow-exiting verified TingBiao instance."""
    stop_src = STOP_SH.read_text(encoding="utf-8")
    assert "kill -KILL" not in stop_src
    assert "kill -9" not in stop_src

    port = _free_port()
    data_dir = tmp_path / "data_slow_stop"
    runtime_dir = data_dir / ".runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    events_file = tmp_path / "events.log"

    # Minimal mock `python -m tingbiao` package in tmp_path that ignores SIGTERM
    pkg_dir = tmp_path / "mock_pkg" / "tingbiao"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "__main__.py").write_text(
        f"""
import argparse, http.server, json, os, signal, time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--data-dir", required=True)
args = parser.parse_args()

events = Path({str(events_file)!r})
def on_term(_sig, _frame):
    with events.open("a", encoding="utf-8") as f:
        f.write("SIGTERM\\n")

signal.signal(signal.SIGTERM, on_term)

data_dir = os.path.realpath(args.data_dir)
runtime_dir = Path(data_dir) / ".runtime"
runtime_dir.mkdir(parents=True, exist_ok=True)
(runtime_dir / f"tingbiao_{{args.port}}.pid").write_text(str(os.getpid()), encoding="utf-8")
(runtime_dir / "instance.json").write_text(json.dumps({{
    "app": "tingbiao", "pid": os.getpid(), "port": args.port, "data_dir": data_dir
}}), encoding="utf-8")

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps({{
            "ok": True, "version": "0.1.0", "host": "127.0.0.1", "port": args.port,
            "asr": {{"ready": True, "model_name": "mock"}}, "feishu": {{}}, "live": {{}},
            "storage": {{"data_dir": data_dir}}
        }}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        with events.open("a", encoding="utf-8") as f:
            f.write(f"POST {{self.path}}\\n")
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{{}}")

srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), H)
srv.serve_forever()
""",
        encoding="utf-8",
    )

    mock_env = os.environ.copy()
    mock_env["PYTHONPATH"] = str(tmp_path / "mock_pkg")
    proc = subprocess.Popen(
        [sys.executable, "-m", "tingbiao", "--port", str(port), "--data-dir", str(data_dir)],
        cwd=str(tmp_path / "mock_pkg"),
        env=mock_env,
    )
    try:
        # Wait until mock server is listening
        deadline = time.time() + 5
        while time.time() < deadline:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.05)

        stop_env = os.environ.copy()
        stop_env["TINGBIAO_PORT"] = str(port)
        stop_env["TINGBIAO_DATA_DIR"] = str(data_dir)
        stop_env["TINGBIAO_STOP_TIMEOUT_SEC"] = "1"

        res = subprocess.run([str(STOP_SH)], env=stop_env, capture_output=True, text=True, timeout=10)
        assert res.returncode != 0
        assert "未执行强制结束" in res.stderr or "SIGKILL" in res.stderr
        # Process MUST still be alive (no SIGKILL!) and PID file preserved
        assert proc.poll() is None, "stop.sh must NOT SIGKILL on graceful timeout"
        assert (runtime_dir / f"tingbiao_{port}.pid").is_file()
        ev = events_file.read_text(encoding="utf-8")
        assert "POST /api/sessions/stop" in ev
        assert "SIGTERM" in ev
    finally:
        proc.kill()
        proc.wait(timeout=5)


def test_start_missing_and_incomplete_model_gives_actionable_repair_hint(tmp_path: Path):
    """start.sh must fail fast with actionable repair hints when model is missing or incomplete."""
    port = _free_port()
    data_dir = tmp_path / "data_model_check"
    spy_bin = tmp_path / "spy_bin"
    open_marker = tmp_path / "open_called.txt"
    _make_open_spy(spy_bin, open_marker)

    env = os.environ.copy()
    env["PATH"] = f"{spy_bin}:/usr/bin:/bin"
    env["TINGBIAO_PORT"] = str(port)
    env["TINGBIAO_DATA_DIR"] = str(data_dir)
    env.pop("TINGBIAO_NO_BROWSER", None)

    # 1) Missing model directory
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    env["TINGBIAO_MODELS_DIR"] = str(empty_models)
    res_missing = subprocess.run([str(START_SH)], env=env, capture_output=True, text=True, timeout=15)
    assert res_missing.returncode != 0
    assert "download_model.py" in res_missing.stderr and "install.sh" in res_missing.stderr
    assert not open_marker.exists()

    # 2) Incomplete/corrupted 0-byte model files
    broken_dir = empty_models / DEFAULT_MODEL_NAME
    broken_dir.mkdir()
    (broken_dir / "tokens.txt").write_bytes(b"")
    (broken_dir / "encoder-epoch-99-avg-1.onnx").write_bytes(b"")
    (broken_dir / "decoder-epoch-99-avg-1.onnx").write_bytes(b"")
    (broken_dir / "joiner-epoch-99-avg-1.onnx").write_bytes(b"")

    res_broken = subprocess.run([str(START_SH)], env=env, capture_output=True, text=True, timeout=15)
    assert res_broken.returncode != 0
    assert "不完整" in res_broken.stderr
    assert "--force" in res_broken.stderr
    assert not open_marker.exists()


def test_install_script_checks_writable_dir_umask_path_and_locked_sync(tmp_path: Path):
    """install.sh enforces writable target, umask 077, Homebrew PATH, and `uv sync --locked`."""
    # 1) Read-only models directory must fail cleanly before invoking uv
    ro_models = tmp_path / "ro_models"
    ro_models.mkdir()
    ro_models.chmod(0o500)
    try:
        env_ro = os.environ.copy()
        env_ro["TINGBIAO_MODELS_DIR"] = str(ro_models)
        res_ro = subprocess.run([str(INSTALL_SH)], env=env_ro, capture_output=True, text=True, timeout=15)
        assert res_ro.returncode != 0
        assert "不可写" in res_ro.stderr
    finally:
        ro_models.chmod(0o700)

    # 2) Fake `uv` shim captures args, umask, and PATH without running real installation
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    capture_file = tmp_path / "uv_capture.txt"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        f"""#!/usr/bin/env bash
printf 'ARGS=%s\\n' "$*" > {str(capture_file)!r}
printf 'UMASK=%s\\n' "$(umask)" >> {str(capture_file)!r}
printf 'PATH=%s\\n' "$PATH" >> {str(capture_file)!r}
exit 42
""",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    writable_models = tmp_path / "writable_models"
    writable_models.mkdir()
    env_shim = os.environ.copy()
    env_shim["PATH"] = f"{fake_bin}:/usr/bin:/bin"
    env_shim["TINGBIAO_MODELS_DIR"] = str(writable_models)

    res_shim = subprocess.run([str(INSTALL_SH)], env=env_shim, capture_output=True, text=True, timeout=15)
    assert res_shim.returncode == 42, f"unexpected rc={res_shim.returncode}, stderr={res_shim.stderr}"
    captured = capture_file.read_text(encoding="utf-8")
    assert "ARGS=sync --locked --python 3.12 --extra dev" in captured
    assert "UMASK=0077" in captured
    if Path("/opt/homebrew/bin").is_dir():
        assert "/opt/homebrew/bin" in captured

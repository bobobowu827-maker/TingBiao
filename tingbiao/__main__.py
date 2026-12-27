"""CLI entry point for running the TingBiao local server (`python -m tingbiao`)."""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import logging
import os
import socket
import sys
import time
from pathlib import Path

import uvicorn

from tingbiao.config import DEFAULT_PORT, PROJECT_ROOT, load_settings
from tingbiao.security import (
    PRIVATE_FILE_MODE,
    configure_secure_logging,
    ensure_private_dir,
    write_private_text,
)
from tingbiao.server import create_app


def _process_create_time(pid: int) -> float | None:
    try:
        import psutil

        return float(psutil.Process(pid).create_time())
    except Exception:
        return None


def _acquire_instance_lock(lock_file: Path) -> int | None:
    """Acquire a non-blocking exclusive lock for this data/runtime directory."""
    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, PRIVATE_FILE_MODE)
    try:
        os.fchmod(fd, PRIVATE_FILE_MODE)
    except OSError:
        pass
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.EACCES, errno.EAGAIN):
            return None
        raise
    return fd


def _bind_loopback_socket(port: int) -> socket.socket:
    """Ensure 127.0.0.1:<port> is free and bind a dedicated loopback listening socket."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.settimeout(0.25)
    try:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise OSError(errno.EADDRINUSE, f"127.0.0.1:{port} is already accepting connections")
    finally:
        probe.close()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
        sock.listen(128)
        sock.set_inheritable(False)
    except OSError:
        sock.close()
        raise
    return sock


def _read_existing_meta(meta_file: Path) -> dict[str, object]:
    try:
        if meta_file.is_file():
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def main() -> int:
    os.umask(0o077)

    parser = argparse.ArgumentParser(description="启动听标本机服务（严格绑定 127.0.0.1）")
    parser.add_argument("--port", type=int, default=None, help=f"监听端口（默认 {DEFAULT_PORT}）")
    parser.add_argument("--data-dir", type=Path, default=None, help="数据目录（默认 ./data）")
    parser.add_argument("--models-dir", type=Path, default=None, help="模型目录（默认 ./models）")
    parser.add_argument("--log-level", default="info", help="日志级别")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    configure_secure_logging()

    settings = load_settings(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        port=args.port,
    )
    settings.ensure_dirs()
    ensure_private_dir(settings.data_dir)
    ensure_private_dir(settings.recordings_dir)
    ensure_private_dir(settings.exports_dir)
    ensure_private_dir(settings.runtime_dir)

    lock_file = settings.runtime_dir / "instance.lock"
    meta_file = settings.runtime_dir / "instance.json"
    pid_file = settings.runtime_dir / f"tingbiao_{settings.port}.pid"

    lock_fd = _acquire_instance_lock(lock_file)
    if lock_fd is None:
        existing = _read_existing_meta(meta_file)
        existing_pid = existing.get("pid", "未知")
        existing_port = existing.get("port", "未知")
        print(
            f"错误：数据目录 {settings.data_dir} 已被另一听标实例占用"
            f"（PID={existing_pid}，端口={existing_port}），拒绝重复启动。",
            file=sys.stderr,
        )
        return 1

    my_pid = os.getpid()
    sock: socket.socket | None = None
    wrote_identity = False

    def _cleanup_identity() -> None:
        if not wrote_identity:
            return
        try:
            if pid_file.is_file() and pid_file.read_text(encoding="utf-8").strip() == str(my_pid):
                pid_file.unlink()
        except OSError:
            pass
        try:
            if meta_file.is_file():
                meta = _read_existing_meta(meta_file)
                if meta.get("pid") == my_pid:
                    meta_file.unlink()
        except OSError:
            pass

    try:
        try:
            sock = _bind_loopback_socket(settings.port)
        except OSError as exc:
            print(
                f"错误：本机端口 127.0.0.1:{settings.port} 已被占用或无法绑定（{exc}），拒绝启动。",
                file=sys.stderr,
            )
            return 1

        meta_payload = {
            "app": "tingbiao",
            "pid": my_pid,
            "port": settings.port,
            "host": "127.0.0.1",
            "data_dir": str(settings.data_dir.resolve()),
            "runtime_dir": str(settings.runtime_dir.resolve()),
            "project_root": str(PROJECT_ROOT.resolve()),
            "started_at": time.time(),
            "create_time": _process_create_time(my_pid),
        }
        write_private_text(pid_file, str(my_pid), encoding="utf-8")
        write_private_text(
            meta_file,
            json.dumps(meta_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        wrote_identity = True

        app = create_app(settings=settings, preload_model=True)
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=settings.port,
            log_level=args.log_level.lower(),
            access_log=False,
        )
        server = uvicorn.Server(config)
        server.run(sockets=[sock])
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        _cleanup_identity()
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(lock_fd)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

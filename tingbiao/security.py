"""Security guards: loopback enforcement, Host/Origin checks, URL allowlists, redaction, safe FS."""

from __future__ import annotations

import logging
import os
import re
import stat
import threading
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
BILIBILI_ROOM_ID_RE = re.compile(r"^[0-9]{1,12}$")
BILIBILI_PATH_RE = re.compile(r"^/(?:h5/)?([0-9]{1,12})/?$")

OFFICIAL_FEISHU_HOSTS = frozenset({"open.feishu.cn", "open.larksuite.com"})
FEISHU_WEBHOOK_PATH_RE = re.compile(r"^/open-apis/bot/v2/hook/[A-Za-z0-9_-]{8,128}$")

REDACT_WEBHOOK_RE = re.compile(
    r"(https?://(?:open\.feishu\.cn|open\.larksuite\.com)/open-apis/bot/v2/hook/)([A-Za-z0-9_.-]+)"
)
REDACT_HOOK_PATH_RE = re.compile(r"(/open-apis/bot/v2/hook/)([A-Za-z0-9_.-]+)")
REDACT_TEST_WEBHOOK_RE = re.compile(r"(http://127\.0\.0\.1:\d+/[^\s\"'<>)\]]+)")
REDACT_LOCALHOST_HOOK_RE = re.compile(
    r"(http://localhost:\d+/(?:open-apis/bot/v2/hook/|hook/)[^\s\"'<>)\]]+)"
)
REDACT_BARE_TEST_HOOK_PATH_RE = re.compile(r"(/hook/)([A-Za-z0-9_.-]+)")
REDACT_STREAM_EXT_QUERY_RE = re.compile(
    r"((?:https?://[^\s\"'<>)\]?]+|/[A-Za-z0-9_./-]+)\.(?:flv|m3u8|mpd|ts|m4s|aac|mp4)\?)([^\s\"'<>)\]]+)",
    re.IGNORECASE,
)
REDACT_STREAM_HOST_QUERY_RE = re.compile(
    r"(https?://[^\s\"'<>)\]?]*(?:bilivideo\.com|bilivideo\.cn|acgvideo\.com|hdslb\.com|/live-bvc/)[^\s\"'<>)\]?]*\?)([^\s\"'<>)\]]+)",
    re.IGNORECASE,
)
REDACT_LIVE_BVC_PATH_RE = re.compile(
    r"(/live-bvc/[^\s\"'<>)\]?]*\?)([^\s\"'<>)\]]+)",
    re.IGNORECASE,
)
REDACT_QUERY_AUTH_RE = re.compile(
    r"([?&](?:sign|signature|sig|sigparams|token|access_token|auth|auth_key|key|secret|sk|wssecret|txsecret|expires|oi|trid|cookie|sessdata|bili_jct|ticket|password|pwd|webhook_url)=)([^&\s\"'<>)\]]+)",
    re.IGNORECASE,
)
REDACT_JSON_SECRET_RE = re.compile(
    r"""((?:\\?["'])(?:secret|sign|signature|webhook_url|authorization|cookie|set-cookie|x-api-key|access_token)(?:\\?["'])\s*:\s*)(?:\\?["'])([^"'\\]+)(?:\\?["'])""",
    re.IGNORECASE,
)
REDACT_HEADER_TUPLE_RE = re.compile(
    r"""(\(b['"](?:authorization|cookie|set-cookie|x-api-key)['"],\s*b['"])([^'"]+)(['"]\))""",
    re.IGNORECASE,
)
REDACT_HEADER_LINE_RE = re.compile(
    r"(\b(?:Authorization|Cookie|Set-Cookie|X-Api-Key)\s*:\s*)([^\r\n\"']+)",
    re.IGNORECASE,
)
REDACT_KV_SECRET_RE = re.compile(
    r"(\b(?:secret|sign|signature|webhook_url|auth_key|wssecret|txsecret|access_token)=)([^&\s\"'<>)\],;]+)",
    re.IGNORECASE,
)

PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600

NOISY_HTTP_LOGGERS = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
    "hpack",
    "urllib3",
)

_PROTECTED_LOGGERS = NOISY_HTTP_LOGGERS + (
    "tingbiao",
    "tingbiao.server",
    "tingbiao.feishu",
    "tingbiao.bilibili",
    "tingbiao.session",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
    "fastapi",
)

_SENSITIVE_LOCK = threading.Lock()
_REGISTERED_SECRETS: list[str] = []
_MAX_REGISTERED_SECRETS = 64
_LOG_FACTORY_INSTALLED = False

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _push_sensitive_token(token: str) -> None:
    cleaned = token.strip()
    if len(cleaned) < 4:
        return
    with _SENSITIVE_LOCK:
        if cleaned in _REGISTERED_SECRETS:
            return
        _REGISTERED_SECRETS.append(cleaned)
        if len(_REGISTERED_SECRETS) > _MAX_REGISTERED_SECRETS:
            del _REGISTERED_SECRETS[:-_MAX_REGISTERED_SECRETS]


def register_sensitive_value(value: str | None) -> None:
    """Register an active secret/webhook/token in memory for process-wide log redaction."""
    if not value:
        return
    cleaned = value.strip()
    if len(cleaned) < 4:
        return
    _push_sensitive_token(cleaned)
    # If it looks like a URL, also register its path token and query string
    if "://" in cleaned:
        parsed = urlparse(cleaned)
        parts = [p for p in (parsed.path or "").split("/") if p]
        if parts and len(parts[-1]) >= 6:
            _push_sensitive_token(parts[-1])
        if parsed.query and len(parsed.query) >= 4:
            _push_sensitive_token(parsed.query)


def clear_registered_sensitive_values() -> None:
    """Clear in-memory registered secrets (intended for isolated unit tests)."""
    with _SENSITIVE_LOCK:
        _REGISTERED_SECRETS.clear()


def _snapshot_registered_secrets() -> list[str]:
    with _SENSITIVE_LOCK:
        return list(_REGISTERED_SECRETS)


def is_allowed_host(host_header: str | None, port: int) -> bool:
    """Only accept requests targeting 127.0.0.1:<port> or localhost:<port>."""
    if not host_header:
        return False
    h = host_header.strip().lower()
    allowed = {
        f"127.0.0.1:{port}",
        f"localhost:{port}",
        "127.0.0.1",
        "localhost",
    }
    return h in allowed


def is_allowed_origin(origin_header: str | None, port: int, *, require_present: bool = False) -> bool:
    """Validate HTTP Origin / WebSocket Origin against local loopback server."""
    if not origin_header:
        return not require_present
    o = origin_header.strip().lower().rstrip("/")
    allowed = {
        f"http://127.0.0.1:{port}",
        f"http://localhost:{port}",
    }
    return o in allowed


def is_cross_site_fetch(sec_fetch_site: str | None) -> bool:
    """Reject cross-site browser requests via Sec-Fetch-Site header."""
    if not sec_fetch_site:
        return False
    val = sec_fetch_site.strip().lower()
    return val not in {"same-origin", "same-site", "none"}


def validate_safe_id(value: str, label: str = "id") -> str:
    if not value or not SAFE_ID_RE.match(value):
        raise ValueError(f"非法 {label} 格式")
    return value


def ensure_within_dir(base_dir: Path, target_path: Path) -> Path:
    base = base_dir.resolve()
    target = target_path.resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError("非法路径访问") from exc
    return target


def parse_bilibili_room_input(raw_input: str) -> tuple[str, str]:
    """Parse a Bilibili live room number or public live.bilibili.com URL.

    Returns (room_id_str, canonical_public_url).
    Rejects arbitrary URLs to prevent SSRF / arbitrary URL proxying.
    """
    text = (raw_input or "").strip()
    if not text:
        raise ValueError("请输入 B 站直播间链接或房间号")

    if BILIBILI_ROOM_ID_RE.match(text):
        room_id = str(int(text))
        if room_id == "0":
            raise ValueError("房间号无效")
        return room_id, f"https://live.bilibili.com/{room_id}"

    # Support pasting without scheme like live.bilibili.com/12345678?foo=bar
    candidate = text
    if candidate.startswith("live.bilibili.com/"):
        candidate = "https://" + candidate

    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("仅支持 B 站公开直播间链接（https://live.bilibili.com/房间号）或纯数字房间号")

    hostname = (parsed.hostname or "").lower()
    if hostname != "live.bilibili.com":
        raise ValueError("仅允许解析 live.bilibili.com 公开直播间链接，不支持其他网址")

    if parsed.username or parsed.password:
        raise ValueError("链接不能包含认证凭据")

    match = BILIBILI_PATH_RE.match(parsed.path or "")
    if not match:
        raise ValueError("无法从链接中识别有效的 B 站直播间房间号")

    room_id = str(int(match.group(1)))
    if room_id == "0":
        raise ValueError("房间号无效")
    return room_id, f"https://live.bilibili.com/{room_id}"


def validate_feishu_webhook_url(url: str, *, allow_test_loopback: bool = False) -> str:
    """Validate that a webhook URL is strictly an official Feishu/Lark HTTPS bot hook.

    In isolated automated test mode (allow_test_loopback=True), also allows
    http://127.0.0.1:<port>/... for local mock verification without external traffic.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("Webhook 地址不能为空")

    parsed = urlparse(cleaned)
    if parsed.username or parsed.password:
        raise ValueError("Webhook 地址不能包含认证信息")

    host = (parsed.hostname or "").lower()

    if allow_test_loopback and parsed.scheme == "http" and host == "127.0.0.1" and parsed.port:
        return cleaned

    if parsed.scheme != "https":
        raise ValueError("仅允许使用 HTTPS 协议的飞书官方自定义机器人 Webhook 地址")

    if host not in OFFICIAL_FEISHU_HOSTS:
        raise ValueError("仅允许飞书官方机器人域名（open.feishu.cn / open.larksuite.com）")

    if not FEISHU_WEBHOOK_PATH_RE.match(parsed.path or ""):
        raise ValueError("飞书自定义机器人 Webhook 路径格式不正确")

    if parsed.query or parsed.fragment:
        raise ValueError("飞书 Webhook 地址不应包含额外查询参数")

    return cleaned


def mask_webhook_url(url: str) -> str:
    """Return a masked display string hiding the webhook token."""
    if not url:
        return ""
    parsed = urlparse(url)
    parts = [p for p in (parsed.path or "").split("/") if p]
    if parts:
        token = parts[-1]
        tail = token[-4:] if len(token) > 4 else "****"
        masked_path = "/" + "/".join(parts[:-1] + [f"****{tail}"])
    else:
        masked_path = "/****"
    netloc = parsed.hostname or ""
    if parsed.port:
        netloc = f"{netloc}:{parsed.port}"
    return f"{parsed.scheme}://{netloc}{masked_path}"


def redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Remove webhook tokens, signing secrets, stream auth queries, or test hook URLs from logs/errors."""
    if not text:
        return ""
    out = REDACT_WEBHOOK_RE.sub(r"\1[REDACTED]", text)
    out = REDACT_HOOK_PATH_RE.sub(r"\1[REDACTED]", out)
    out = REDACT_TEST_WEBHOOK_RE.sub("[REDACTED_LOCAL_HOOK]", out)
    out = REDACT_LOCALHOST_HOOK_RE.sub("[REDACTED_LOCAL_HOOK]", out)
    out = REDACT_BARE_TEST_HOOK_PATH_RE.sub(r"\1[REDACTED]", out)
    out = REDACT_STREAM_EXT_QUERY_RE.sub(r"\1[REDACTED_STREAM_AUTH]", out)
    out = REDACT_STREAM_HOST_QUERY_RE.sub(r"\1[REDACTED_STREAM_AUTH]", out)
    out = REDACT_LIVE_BVC_PATH_RE.sub(r"\1[REDACTED_STREAM_AUTH]", out)
    out = REDACT_QUERY_AUTH_RE.sub(r"\1[REDACTED]", out)
    out = REDACT_JSON_SECRET_RE.sub(r'\1"[REDACTED]"', out)
    out = REDACT_HEADER_TUPLE_RE.sub(r"\1[REDACTED]\3", out)
    out = REDACT_HEADER_LINE_RE.sub(r"\1[REDACTED]", out)
    out = REDACT_KV_SECRET_RE.sub(r"\1[REDACTED]", out)

    combined: list[str] = _snapshot_registered_secrets()
    if extra_secrets:
        combined.extend(s for s in extra_secrets if s and len(s) >= 4)
    if combined:
        # Replace longest secrets first to avoid partial leftover fragments
        for secret in sorted(set(combined), key=len, reverse=True):
            if len(secret) >= 4:
                out = out.replace(secret, "[REDACTED]")
    return out


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs webhooks, signing secrets, and stream auth strings."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            raw_msg = record.getMessage()
        except Exception:
            raw_msg = str(record.msg)
        record.msg = redact_secrets(raw_msg)
        record.args = ()
        if record.exc_info and record.exc_info != (None, None, None):
            if not record.exc_text:
                record.exc_text = logging.Formatter().formatException(record.exc_info)
            record.exc_text = redact_secrets(record.exc_text)
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        if record.stack_info:
            record.stack_info = redact_secrets(record.stack_info)
        return True


_REDACT_FILTER = SecretRedactingFilter()


def _install_redacting_log_record_factory() -> None:
    global _LOG_FACTORY_INSTALLED
    if _LOG_FACTORY_INSTALLED:
        return
    prev_factory = logging.getLogRecordFactory()

    def _factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = prev_factory(*args, **kwargs)
        orig_get_message = record.getMessage

        def _redacted_get_message() -> str:
            return redact_secrets(orig_get_message())

        record.getMessage = _redacted_get_message  # type: ignore[method-assign]
        return record

    logging.setLogRecordFactory(_factory)
    _LOG_FACTORY_INSTALLED = True


def _attach_filter_once(target: logging.Logger | logging.Handler) -> None:
    if _REDACT_FILTER not in target.filters:
        target.addFilter(_REDACT_FILTER)


def configure_secure_logging(*, suppress_http_clients: bool = True) -> None:
    """Install log redaction globally and clamp noisy httpx/httpcore loggers."""
    _install_redacting_log_record_factory()

    root_logger = logging.getLogger()
    _attach_filter_once(root_logger)
    for handler in root_logger.handlers:
        _attach_filter_once(handler)

    for name in _PROTECTED_LOGGERS:
        lgr = logging.getLogger(name)
        _attach_filter_once(lgr)
        for handler in lgr.handlers:
            _attach_filter_once(handler)

    if suppress_http_clients:
        for name in NOISY_HTTP_LOGGERS:
            lgr = logging.getLogger(name)
            if lgr.level == logging.NOTSET or lgr.level < logging.WARNING:
                lgr.setLevel(logging.WARNING)


def _is_safe_private_dir_target(path: Path) -> bool:
    """Return True only when `path` is an owned non-system, non-symlink directory."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return False
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return False
    if st.st_mode & stat.S_ISVTX:
        return False
    resolved = path.resolve()
    protected = {
        Path("/"),
        Path("/tmp"),
        Path("/private/tmp"),
        Path("/var/tmp"),
        Path("/private/var/tmp"),
        Path.home().resolve(),
        _PROJECT_ROOT,
    }
    return resolved not in protected


def ensure_private_dir(path: Path) -> Path:
    """Ensure a directory exists (refusing symlinks) and is owner-only (0o700)."""
    if path.is_symlink():
        raise ValueError(f"拒绝使用符号链接作为私有目录: {path.name}")
    path.mkdir(parents=True, exist_ok=True)
    if _is_safe_private_dir_target(path):
        try:
            os.chmod(path, PRIVATE_DIR_MODE)
        except OSError:
            pass
    return path


def ensure_private_file(path: Path) -> None:
    """Restrict an existing owned regular file to owner-only (0o600), never following symlinks."""
    try:
        st = os.lstat(path)
    except OSError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return
    try:
        os.chmod(path, PRIVATE_FILE_MODE)
    except OSError:
        pass


def open_private_binary_write(path: Path):
    """Open a binary file for writing with mode 0o600 without following symlinks."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(path), flags, PRIVATE_FILE_MODE)
    try:
        os.fchmod(fd, PRIVATE_FILE_MODE)
    except OSError:
        pass
    return os.fdopen(fd, "wb")


def write_private_text(path: Path, content: str, encoding: str = "utf-8") -> Path:
    """Atomically write text to a 0o600 file without following symlinks."""
    if path.is_symlink():
        raise ValueError(f"拒绝写入符号链接文件: {path.name}")
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(tmp_path), flags, PRIVATE_FILE_MODE)
    try:
        try:
            os.fchmod(fd, PRIVATE_FILE_MODE)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding=encoding) as fp:
            fp.write(content)
            fp.flush()
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    return path


def _open_dir_nofollow(path: str | Path, *, dir_fd: int | None = None) -> int:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if dir_fd is None:
        return os.open(str(path), flags)
    return os.open(str(path), flags, dir_fd=dir_fd)


def safe_unlink_within_dir(base_dir: Path, target_path: Path) -> bool:
    """Unlink a single file (or symlink itself) strictly inside `base_dir`, never following symlinks."""
    rel: Path | None = None
    for candidate_base in (base_dir, base_dir.resolve()):
        try:
            rel = target_path.relative_to(candidate_base)
            break
        except ValueError:
            continue
    if rel is None or not rel.parts:
        return False
    if any(part in ("", ".", "..") for part in rel.parts):
        return False

    try:
        cur_fd = _open_dir_nofollow(base_dir)
    except OSError:
        return False

    try:
        for part in rel.parts[:-1]:
            next_fd = _open_dir_nofollow(part, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd

        leaf = rel.parts[-1]
        st = os.lstat(leaf, dir_fd=cur_fd)
        if stat.S_ISDIR(st.st_mode):
            return False
        if stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):
            os.unlink(leaf, dir_fd=cur_fd)
            return True
        return False
    except OSError:
        return False
    finally:
        try:
            os.close(cur_fd)
        except OSError:
            pass


def _clear_dir_fd_nofollow(parent_fd: int, name: str) -> None:
    sub_fd = _open_dir_nofollow(name, dir_fd=parent_fd)
    try:
        for entry_name in os.listdir(sub_fd):
            st = os.lstat(entry_name, dir_fd=sub_fd)
            if stat.S_ISDIR(st.st_mode):
                _clear_dir_fd_nofollow(sub_fd, entry_name)
            else:
                os.unlink(entry_name, dir_fd=sub_fd)
    finally:
        os.close(sub_fd)
    os.rmdir(name, dir_fd=parent_fd)


def safe_remove_child_tree(base_dir: Path, child_name: str) -> bool:
    """Safely remove a direct child file/symlink/directory tree under `base_dir` without following symlinks."""
    if not child_name or child_name in (".", "..") or "/" in child_name or "\\" in child_name:
        return False

    try:
        base_fd = _open_dir_nofollow(base_dir)
    except OSError:
        return False

    try:
        st = os.lstat(child_name, dir_fd=base_fd)
        if stat.S_ISLNK(st.st_mode) or stat.S_ISREG(st.st_mode):
            os.unlink(child_name, dir_fd=base_fd)
            return True
        if stat.S_ISDIR(st.st_mode):
            _clear_dir_fd_nofollow(base_fd, child_name)
            return True
        return False
    except OSError:
        return False
    finally:
        try:
            os.close(base_fd)
        except OSError:
            pass

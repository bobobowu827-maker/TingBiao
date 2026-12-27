#!/usr/bin/env python3
"""Standalone end-to-end delivery acceptance CLI for TingBiao (听标).

Launches a real TingBiao local server in an isolated temporary directory on a
random loopback port, runs an in-process 127.0.0.1 Feishu webhook stand-in in a
background thread with independent official-spec HMAC-SHA256 signature
verification, feeds a 16kHz Chinese WAV at 1x real-time via `/ws/tab-audio`,
and produces a comprehensive JSON acceptance report.

Strictly isolated:
- Never writes to the project's formal `data/` directory.
- Never makes outbound network calls outside `127.0.0.1`.
- Never imports or calls the system-under-test Feishu signing function.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16000

FIXED_KEYWORDS = (
    {"term": "人工智能", "notify": False, "enabled": True},
    {"term": "发布会", "notify": True, "enabled": True},
    {"term": "价格", "notify": True, "enabled": True},
)
FIXED_COOLDOWN_SEC = 60


# ---------------------------------------------------------------------------
# Independent Feishu Custom Bot v2 signature verifier (per official docs)
# ---------------------------------------------------------------------------
def independent_verify_feishu_v2_sign(
    timestamp: Any,
    sign: Any,
    secret: str,
    *,
    max_skew_sec: int = 3600,
) -> tuple[bool, str]:
    """Verify Feishu Custom Bot v2 HMAC-SHA256 signature independently.

    Official Feishu spec:
      string_to_sign = f"{timestamp}\\n{secret}"
      hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
      expected_sign = base64.b64encode(hmac_code).decode("utf-8")
    """
    if not isinstance(timestamp, str) or not timestamp.strip():
        return False, "missing_timestamp"
    if not isinstance(sign, str) or not sign.strip():
        return False, "missing_sign"
    try:
        ts_int = int(timestamp)
    except ValueError:
        return False, "invalid_timestamp"

    now_sec = int(time.time())
    if abs(now_sec - ts_int) > max_skew_sec:
        return False, f"timestamp_skew_exceeded({now_sec - ts_int}s)"

    string_to_sign = f"{timestamp}\n{secret}"
    digest = hmac.new(
        string_to_sign.encode("utf-8"),
        msg=b"",
        digestmod=hashlib.sha256,
    ).digest()
    expected_sign = base64.b64encode(digest).decode("utf-8")
    if hmac.compare_digest(sign, expected_sign):
        return True, "ok"
    return False, "signature_mismatch"


# ---------------------------------------------------------------------------
# Independent WAV reading & RIFF cue/labl inspection (no tingbiao imports)
# ---------------------------------------------------------------------------
def load_wav_16k_mono_int16(wav_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load WAV file to 16kHz mono int16 PCM independently."""
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV 文件不存在: {wav_path}")

    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        sample_width = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sample_width != 2:
        raise ValueError(f"当前仅支持 16-bit PCM WAV，收到 {sample_width * 8}-bit")

    usable = len(raw_bytes) - (len(raw_bytes) % (channels * sample_width))
    pcm = np.frombuffer(raw_bytes[:usable], dtype="<i2").copy()
    if channels > 1:
        pcm = pcm.reshape(-1, channels).astype(np.float32).mean(axis=1)
        pcm = np.clip(pcm, -32768.0, 32767.0).astype(np.int16)

    resampled = False
    if sample_rate != SAMPLE_RATE:
        f32 = pcm.astype(np.float32) / 32768.0
        dst_len = max(1, int(round(f32.size * SAMPLE_RATE / sample_rate)))
        src_pos = np.linspace(0.0, float(f32.size - 1), num=dst_len, dtype=np.float64)
        out = np.interp(src_pos, np.arange(f32.size, dtype=np.float64), f32)
        pcm = np.clip(out * 32767.0, -32768.0, 32767.0).astype(np.int16)
        resampled = True

    meta = {
        "path": str(wav_path.resolve()),
        "file_size_bytes": wav_path.stat().st_size,
        "original_channels": channels,
        "original_sample_rate": sample_rate,
        "original_sample_width_bytes": sample_width,
        "resampled_to_16k": resampled,
        "pcm_samples_16k": int(pcm.size),
        "duration_ms": int(round(pcm.size * 1000 / SAMPLE_RATE)),
        "duration_sec": round(pcm.size / SAMPLE_RATE, 3),
    }
    return pcm, meta


def independent_parse_riff_cue_markers(wav_path: Path) -> dict[str, Any]:
    """Independently inspect RIFF chunks ('fmt ', 'data', 'cue ', 'LIST'/'adtl'/'labl')."""
    raw = wav_path.read_bytes()
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return {"valid_riff": False, "error": "not RIFF WAVE", "markers": []}

    pos = 12
    sample_rate = 0
    block_align = 2
    data_bytes = 0
    chunks_seen: list[str] = []
    cue_order: list[int] = []
    cue_offsets: dict[int, int] = {}
    labels: dict[int, str] = {}

    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csize = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        payload = raw[pos + 8 : pos + 8 + csize]
        pos += 8 + csize + (csize & 1)
        cid_str = cid.decode("ascii", errors="replace")
        chunks_seen.append(cid_str)

        if cid == b"fmt " and len(payload) >= 16:
            _, _, sample_rate, _, block_align, _ = struct.unpack("<HHIIHH", payload[:16])
        elif cid == b"data":
            data_bytes = len(payload)
        elif cid == b"cue " and len(payload) >= 4:
            count = struct.unpack("<I", payload[:4])[0]
            off = 4
            for _ in range(count):
                if off + 24 > len(payload):
                    break
                cue_id, _dw_pos, _fcc, _cs, _bs, sample_offset = struct.unpack(
                    "<II4sIII", payload[off : off + 24]
                )
                cue_order.append(cue_id)
                cue_offsets[cue_id] = sample_offset
                off += 24
        elif cid == b"LIST" and len(payload) >= 4 and payload[:4] == b"adtl":
            subpos = 4
            while subpos + 8 <= len(payload):
                scid = payload[subpos : subpos + 4]
                scsize = struct.unpack("<I", payload[subpos + 4 : subpos + 8])[0]
                spayload = payload[subpos + 8 : subpos + 8 + scsize]
                subpos += 8 + scsize + (scsize & 1)
                if scid == b"labl" and len(spayload) >= 4:
                    cue_id = struct.unpack("<I", spayload[:4])[0]
                    lbl = spayload[4:].rstrip(b"\x00").decode("utf-8", errors="replace")
                    labels[cue_id] = lbl

    total_samples = data_bytes // max(1, block_align)
    duration_ms = int(round(total_samples * 1000 / max(1, sample_rate))) if sample_rate else 0
    markers = [
        {
            "cue_id": cid,
            "sample_offset": cue_offsets[cid],
            "audio_ms": int(round(cue_offsets[cid] * 1000 / max(1, sample_rate))) if sample_rate else 0,
            "label": labels.get(cid, ""),
        }
        for cid in cue_order
    ]
    return {
        "valid_riff": True,
        "chunks_seen": chunks_seen,
        "sample_rate": sample_rate,
        "total_samples": total_samples,
        "duration_ms": duration_ms,
        "marker_count": len(markers),
        "markers": markers,
    }


def probe_wav_with_ffprobe(wav_path: Path) -> dict[str, Any]:
    """Independently inspect exported WAV using ffprobe (format, streams, chapters)."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-show_chapters",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {
            "ok": False,
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip(),
            "chapters": [],
        }

    data = json.loads(proc.stdout or "{}")
    fmt = data.get("format", {})
    streams = data.get("streams", [])
    chapters = data.get("chapters", [])
    s0 = streams[0] if streams else {}
    return {
        "ok": True,
        "format_name": fmt.get("format_name"),
        "duration_sec": float(fmt["duration"]) if fmt.get("duration") is not None else None,
        "size_bytes": int(fmt["size"]) if fmt.get("size") is not None else None,
        "format_tags": fmt.get("tags", {}),
        "stream": {
            "codec_name": s0.get("codec_name"),
            "sample_rate": int(s0["sample_rate"]) if s0.get("sample_rate") else None,
            "channels": s0.get("channels"),
            "bits_per_sample": s0.get("bits_per_sample"),
            "duration_ts": s0.get("duration_ts"),
        },
        "chapters_count": len(chapters),
        "chapters": [
            {
                "id": ch.get("id"),
                "start_time": float(ch["start_time"]) if ch.get("start_time") is not None else None,
                "end_time": float(ch["end_time"]) if ch.get("end_time") is not None else None,
                "start_ms": (
                    int(round(float(ch["start_time"]) * 1000))
                    if ch.get("start_time") is not None
                    else None
                ),
                "tags": ch.get("tags", {}),
            }
            for ch in chapters
        ],
    }


# ---------------------------------------------------------------------------
# Local 127.0.0.1 Feishu webhook stand-in (runs in dedicated background thread)
# ---------------------------------------------------------------------------
class LocalFeishuStandIn:
    """Thread-safe 127.0.0.1 HTTP stand-in receiving Feishu bot webhooks."""

    def __init__(self, expected_path: str, secret: str) -> None:
        self.expected_path = expected_path
        self.secret = secret
        self._lock = threading.Lock()
        self._input_start_mono: float | None = None
        self.received: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def set_input_start_mono(self, mono_ts: float) -> None:
        with self._lock:
            self._input_start_mono = mono_ts

    def start(self) -> str:
        standin = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                # Silence BaseHTTPRequestHandler stderr logging
                return

            def do_POST(self) -> None:  # noqa: N802
                recv_mono = time.monotonic()
                recv_iso = datetime.now(timezone.utc).isoformat()
                content_len = int(self.headers.get("Content-Length", "0") or "0")
                raw_body = self.rfile.read(content_len) if content_len > 0 else b""
                try:
                    payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    payload = {"_raw_parse_error": True}

                path_matched = self.path == standin.expected_path
                sig_ok, sig_reason = independent_verify_feishu_v2_sign(
                    payload.get("timestamp") if isinstance(payload, dict) else None,
                    payload.get("sign") if isinstance(payload, dict) else None,
                    standin.secret,
                )

                # Strip signature from recorded request body
                if isinstance(payload, dict):
                    body_no_sign = {k: v for k, v in payload.items() if k != "sign"}
                else:
                    body_no_sign = {"value": payload}

                with standin._lock:
                    start_m = standin._input_start_mono
                    rel_ms = (
                        round((recv_mono - start_m) * 1000.0, 2)
                        if start_m is not None
                        else None
                    )
                    standin.received.append(
                        {
                            "index": len(standin.received) + 1,
                            "path_matched": path_matched,
                            "received_at": recv_iso,
                            "received_mono": recv_mono,
                            "received_rel_ms": rel_ms,
                            "signature_valid": sig_ok,
                            "signature_reason": sig_reason,
                            "has_sign_field": isinstance(payload, dict) and bool(payload.get("sign")),
                            "body_without_sign": body_no_sign,
                        }
                    )

                if path_matched and sig_ok:
                    resp_obj = {"code": 0, "msg": "success", "data": {}}
                    status = 200
                elif not path_matched:
                    resp_obj = {"code": 19001, "msg": "invalid hook path"}
                    status = 404
                else:
                    resp_obj = {"code": 19021, "msg": f"sign match fail: {sig_reason}"}
                    status = 200

                resp_bytes = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="feishu-local-standin",
            daemon=True,
        )
        self._thread.start()
        return f"http://127.0.0.1:{self.port}{self.expected_path}"

    def snapshot_received(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            start_m = self._input_start_mono
            for item in self.received:
                rec = dict(item)
                if rec["received_rel_ms"] is None and start_m is not None:
                    rec["received_rel_ms"] = round((rec["received_mono"] - start_m) * 1000.0, 2)
                rec.pop("received_mono", None)
                out.append(rec)
            return out

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def allocate_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def assert_not_formal_data_dir(out_path: Path) -> None:
    resolved_out = out_path.resolve()
    formal_data_dir = (PROJECT_ROOT / "data").resolve()
    if resolved_out == formal_data_dir or formal_data_dir in resolved_out.parents:
        raise ValueError(
            f"禁止将验收输出写入正式数据目录 ({formal_data_dir})，请改用 /tmp 等临时路径。"
        )


def list_relative_files(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file()
    )


def scan_for_secret_leaks(
    *,
    fake_secret: str,
    mock_url: str,
    fake_token: str,
    api_responses: list[dict[str, Any]],
    ws_events: list[dict[str, Any]],
    server_logs: list[str],
) -> dict[str, Any]:
    """Scan all HTTP responses, WS events, and server logs for fake secret / URL leaks."""
    needles = [
        ("fake_secret", fake_secret),
        ("fake_webhook_url", mock_url),
        ("fake_webhook_token", fake_token),
    ]

    def _redact(text: str) -> str:
        out = text
        for label, needle in needles:
            if needle:
                out = out.replace(needle, f"<LEAKED_{label.upper()}>")
        return out

    def _find_hits(text: str) -> list[str]:
        return [label for label, needle in needles if needle and needle in text]

    api_leaks: list[dict[str, Any]] = []
    for resp in api_responses:
        haystack = resp.get("body_text", "") + "\n" + json.dumps(resp.get("headers", {}), ensure_ascii=False)
        found = _find_hits(haystack)
        if found:
            api_leaks.append(
                {
                    "endpoint": resp["endpoint"],
                    "status_code": resp["status_code"],
                    "leaked_kinds": found,
                    "excerpt_redacted": _redact(resp.get("body_text", ""))[:240],
                }
            )

    ws_leaks: list[dict[str, Any]] = []
    for idx, ev in enumerate(ws_events):
        serialized = json.dumps(ev, ensure_ascii=False)
        found = _find_hits(serialized)
        if found:
            ws_leaks.append(
                {
                    "event_index": idx,
                    "type": ev.get("type"),
                    "leaked_kinds": found,
                    "excerpt_redacted": _redact(serialized)[:240],
                }
            )

    log_leaks: list[dict[str, Any]] = []
    for line_no, line in enumerate(server_logs, start=1):
        found = _find_hits(line)
        if found:
            log_leaks.append(
                {
                    "line_no": line_no,
                    "leaked_kinds": found,
                    "line_redacted": _redact(line)[:260],
                }
            )

    total_leaks = len(api_leaks) + len(ws_leaks) + len(log_leaks)
    return {
        "passed": total_leaks == 0,
        "total_leak_occurrences": total_leaks,
        "api_response_leaks_count": len(api_leaks),
        "ws_event_leaks_count": len(ws_leaks),
        "server_log_leaks_count": len(log_leaks),
        "api_response_leaks": api_leaks,
        "ws_event_leaks": ws_leaks,
        "server_log_leaks": log_leaks,
        "scanned_counts": {
            "api_responses": len(api_responses),
            "ws_events": len(ws_events),
            "server_log_lines": len(server_logs),
        },
    }


# ---------------------------------------------------------------------------
# Main async end-to-end delivery runner
# ---------------------------------------------------------------------------
async def run_delivery_verification(args: argparse.Namespace) -> dict[str, Any]:
    if args.out is not None:
        assert_not_formal_data_dir(args.out)

    pcm, wav_meta = load_wav_16k_mono_int16(args.wav)
    models_dir = (args.models_dir or (PROJECT_ROOT / "models")).resolve()
    if not models_dir.is_dir():
        raise FileNotFoundError(f"本地模型目录不存在: {models_dir}")

    started_at_iso = datetime.now(timezone.utc).isoformat()
    fake_token = f"fakehook_{uuid.uuid4().hex}"
    fake_secret = f"fakesecret_{uuid.uuid4().hex}"
    expected_hook_path = f"/open-apis/bot/v2/hook/{fake_token}"

    standin = LocalFeishuStandIn(expected_path=expected_hook_path, secret=fake_secret)
    mock_webhook_url = standin.start()

    server_port = allocate_free_loopback_port()
    base_url = f"http://127.0.0.1:{server_port}"
    ws_base_url = f"ws://127.0.0.1:{server_port}"

    server_logs: list[str] = []
    server_logs_lock = threading.Lock()
    api_responses_log: list[dict[str, Any]] = []
    ws_events_log: list[dict[str, Any]] = []

    def _record_http(method: str, path: str, resp: httpx.Response, is_binary: bool = False) -> None:
        api_responses_log.append(
            {
                "endpoint": f"{method} {path}",
                "status_code": resp.status_code,
                "headers": dict(resp.headers),
                "body_text": "<binary>" if is_binary else resp.text,
            }
        )

    server_proc: subprocess.Popen[str] | None = None
    log_reader_thread: threading.Thread | None = None

    with tempfile.TemporaryDirectory(prefix="tingbiao_verify_delivery_") as tmp_root_str:
        tmp_root = Path(tmp_root_str).resolve()
        temp_data_dir = tmp_root / "data"
        temp_data_dir.mkdir(parents=True, exist_ok=True)
        exported_wav_copy = tmp_root / "exported_marked_copy.wav"

        # Build strictly isolated subprocess environment (no proxy, no formal data)
        sub_env = {
            k: v
            for k, v in os.environ.items()
            if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
        }
        sub_env["NO_PROXY"] = "127.0.0.1,localhost"
        sub_env["no_proxy"] = "127.0.0.1,localhost"
        sub_env["TINGBIAO_TEST_WEBHOOK_ALLOWLIST"] = "127.0.0.1"
        sub_env["TINGBIAO_DATA_DIR"] = str(temp_data_dir)
        sub_env["TINGBIAO_MODELS_DIR"] = str(models_dir)
        sub_env["PYTHONUNBUFFERED"] = "1"

        server_cmd = [
            sys.executable,
            "-m",
            "tingbiao",
            "--port",
            str(server_port),
            "--data-dir",
            str(temp_data_dir),
            "--models-dir",
            str(models_dir),
            "--log-level",
            "info",
        ]

        server_start_t0 = time.monotonic()
        server_proc = subprocess.Popen(
            server_cmd,
            cwd=str(PROJECT_ROOT),
            env=sub_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def _drain_logs() -> None:
            assert server_proc is not None and server_proc.stdout is not None
            for line in server_proc.stdout:
                with server_logs_lock:
                    server_logs.append(line.rstrip("\r\n"))

        log_reader_thread = threading.Thread(
            target=_drain_logs, name="tingbiao-server-log-drain", daemon=True
        )
        log_reader_thread.start()

        try:
            async with httpx.AsyncClient(base_url=base_url, timeout=15.0, trust_env=False) as client:
                # 1. Wait for real server & ASR engine readiness
                health_data: dict[str, Any] | None = None
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline:
                    if server_proc.poll() is not None:
                        raise RuntimeError(
                            f"听标服务提前退出 (code={server_proc.returncode})，日志:\n"
                            + "\n".join(server_logs[-30:])
                        )
                    try:
                        r = await client.get("/api/health")
                        if r.status_code == 200:
                            data = r.json()
                            if data.get("ok") and data.get("asr", {}).get("ready"):
                                health_data = data
                                _record_http("GET", "/api/health", r)
                                break
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(0.15)

                if health_data is None:
                    raise TimeoutError(
                        "等待听标服务及本地 ASR 模型就绪超时，日志:\n" + "\n".join(server_logs[-30:])
                    )
                server_ready_ms = round((time.monotonic() - server_start_t0) * 1000.0, 2)

                # 2. Configure Feishu webhook (127.0.0.1 stand-in) with 60s cooldown
                r = await client.put(
                    "/api/feishu/config",
                    json={
                        "webhook_url": mock_webhook_url,
                        "secret": fake_secret,
                        "cooldown_sec": FIXED_COOLDOWN_SEC,
                    },
                )
                _record_http("PUT", "/api/feishu/config", r)
                r.raise_for_status()
                feishu_cfg_put = r.json()["feishu"]

                r = await client.get("/api/feishu/config")
                _record_http("GET", "/api/feishu/config", r)
                r.raise_for_status()
                feishu_cfg_get = r.json()["feishu"]

                r = await client.get("/api/health")
                _record_http("GET", "/api/health (post-config)", r)
                r.raise_for_status()

                # 3. Create fixed keywords
                created_keywords: list[dict[str, Any]] = []
                for kw_spec in FIXED_KEYWORDS:
                    r = await client.post("/api/keywords", json=kw_spec)
                    _record_http("POST", "/api/keywords", r)
                    r.raise_for_status()
                    created_keywords.append(r.json()["keyword"])

                r = await client.get("/api/keywords")
                _record_http("GET", "/api/keywords", r)
                r.raise_for_status()

                # 4. Start tab audio session
                r = await client.post(
                    "/api/sessions/tab/start",
                    json={"source_label": f"验收音频 · {args.wav.name}"},
                )
                _record_http("POST", "/api/sessions/tab/start", r)
                r.raise_for_status()
                session_id = str(r.json()["session"]["id"])

                # 5. Connect /ws/events listener before feeding audio
                input_start_mono: float | None = None
                ws_events_ready = asyncio.Event()
                session_finished_ev = asyncio.Event()
                first_partial_event: dict[str, Any] | None = None
                first_final_event: dict[str, Any] | None = None
                ws_segment_times: dict[int, float] = {}
                ws_notification_events: list[dict[str, Any]] = []

                async def _listen_events() -> None:
                    nonlocal first_partial_event, first_final_event
                    ws_url = f"{ws_base_url}/ws/events"
                    async with websockets.connect(
                        ws_url,
                        origin=base_url,
                        proxy=None,
                    ) as ws:
                        while True:
                            raw = await ws.recv()
                            recv_mono = time.monotonic()
                            msg = json.loads(raw)
                            ev_type = msg.get("type")
                            ev_data = msg.get("data", {})
                            rel_ms = (
                                round((recv_mono - input_start_mono) * 1000.0, 2)
                                if input_start_mono is not None
                                else None
                            )
                            ws_events_log.append(
                                {
                                    "type": ev_type,
                                    "rel_ms": rel_ms,
                                    "data": ev_data,
                                }
                            )
                            if ev_type == "state" and not ws_events_ready.is_set():
                                ws_events_ready.set()
                            elif ev_type == "partial" and ev_data.get("session_id") == session_id:
                                if first_partial_event is None:
                                    first_partial_event = {
                                        "rel_ms": rel_ms,
                                        "text": ev_data.get("text", ""),
                                        "start_ms": ev_data.get("start_ms"),
                                        "end_ms": ev_data.get("end_ms"),
                                    }
                            elif ev_type == "segment" and ev_data.get("session_id") == session_id:
                                seg_obj = ev_data.get("segment", {})
                                seg_id_int = seg_obj.get("id")
                                if seg_id_int is not None and rel_ms is not None:
                                    ws_segment_times[int(seg_id_int)] = rel_ms
                                if first_final_event is None:
                                    first_final_event = {
                                        "rel_ms": rel_ms,
                                        "segment_id": seg_id_int,
                                        "text": seg_obj.get("text", ""),
                                        "start_ms": seg_obj.get("start_ms"),
                                        "end_ms": seg_obj.get("end_ms"),
                                    }
                            elif ev_type == "notification":
                                notif = ev_data.get("notification", {})
                                if notif.get("session_id") == session_id:
                                    ws_notification_events.append(
                                        {
                                            "rel_ms": rel_ms,
                                            "id": notif.get("id"),
                                            "status": notif.get("status"),
                                            "keywords": notif.get("keywords"),
                                            "audio_ms": notif.get("audio_ms"),
                                        }
                                    )
                            elif ev_type == "session_finished":
                                finished_sid = ev_data.get("session", {}).get("id")
                                if finished_sid == session_id:
                                    session_finished_ev.set()

                events_task = asyncio.create_task(_listen_events(), name="ws-events-listener")
                await asyncio.wait_for(ws_events_ready.wait(), timeout=5.0)

                # 6. Feed WAV at 1x real-time over actual /ws/tab-audio
                chunk_samples = max(1, int(round(SAMPLE_RATE * args.chunk_ms / 1000.0)))
                tab_ws_url = (
                    f"{ws_base_url}/ws/tab-audio"
                    f"?session_id={session_id}&sample_rate={SAMPLE_RATE}&fmt=int16"
                )
                pacing_drifts_ms: list[float] = []
                chunks_sent = 0

                async with websockets.connect(
                    tab_ws_url,
                    origin=base_url,
                    proxy=None,
                    max_size=None,
                ) as tab_ws:
                    input_start_mono = time.monotonic()
                    standin.set_input_start_mono(input_start_mono)

                    fed_samples = 0
                    total_samples = int(pcm.size)
                    while fed_samples < total_samples:
                        end_idx = min(total_samples, fed_samples + chunk_samples)
                        chunk = pcm[fed_samples:end_idx]
                        fed_samples = end_idx

                        # Drift-free absolute 1x monotonic schedule
                        target_wall = input_start_mono + (fed_samples / SAMPLE_RATE)
                        sleep_sec = target_wall - time.monotonic()
                        if sleep_sec > 0:
                            await asyncio.sleep(sleep_sec)
                        send_mono = time.monotonic()
                        pacing_drifts_ms.append((send_mono - target_wall) * 1000.0)

                        await tab_ws.send(np.ascontiguousarray(chunk, dtype="<i2").tobytes())
                        chunks_sent += 1

                    input_end_rel_ms = round((time.monotonic() - input_start_mono) * 1000.0, 2)
                    await tab_ws.send(json.dumps({"type": "stop", "reason": "验收音频喂入结束"}))

                # 7. Wait for session finalization & tail flush
                try:
                    await asyncio.wait_for(session_finished_ev.wait(), timeout=20.0)
                except asyncio.TimeoutError:
                    # Fallback poll
                    poll_end = time.monotonic() + 10.0
                    while time.monotonic() < poll_end:
                        r = await client.get(f"/api/sessions/{session_id}")
                        if r.status_code == 200 and r.json()["session"]["status"] in ("completed", "failed"):
                            break
                        await asyncio.sleep(0.2)

                session_finished_rel_ms = round((time.monotonic() - input_start_mono) * 1000.0, 2)

                # 8. Wait for all queued notifications to finish settling
                notif_deadline = time.monotonic() + 15.0
                notifications_api: list[dict[str, Any]] = []
                while time.monotonic() < notif_deadline:
                    r = await client.get("/api/notifications", params={"session_id": session_id})
                    r.raise_for_status()
                    notifications_api = r.json()["notifications"]
                    in_flight = [
                        n for n in notifications_api if n.get("status") in ("pending", "retrying")
                    ]
                    if not in_flight:
                        # Small settle wait to ensure any final WS event is also observed
                        await asyncio.sleep(0.3)
                        r = await client.get("/api/notifications", params={"session_id": session_id})
                        _record_http("GET", f"/api/notifications?session_id={session_id}", r)
                        r.raise_for_status()
                        notifications_api = r.json()["notifications"]
                        break
                    await asyncio.sleep(0.15)

                # Cancel WS events listener cleanly
                events_task.cancel()
                try:
                    await events_task
                except (asyncio.CancelledError, Exception):
                    pass

                # 9. Fetch complete session detail & metrics
                r = await client.get(f"/api/sessions/{session_id}")
                _record_http("GET", f"/api/sessions/{session_id}", r)
                r.raise_for_status()
                session_detail = r.json()

                r = await client.get("/api/metrics")
                _record_http("GET", "/api/metrics", r)
                r.raise_for_status()
                metrics_data = r.json()

                # 10. Export WAV (creating internal export cache under temp_data_dir/exports/<sid>)
                r = await client.get(f"/api/sessions/{session_id}/export/wav")
                _record_http("GET", f"/api/sessions/{session_id}/export/wav", r, is_binary=True)
                r.raise_for_status()
                exported_wav_size_bytes = len(r.content)
                exported_wav_copy.write_bytes(r.content)

                # Also inspect ffprobe + independent RIFF cue markers on exported WAV
                ffprobe_result = probe_wav_with_ffprobe(exported_wav_copy)
                riff_result = independent_parse_riff_cue_markers(exported_wav_copy)

                # Record disk state BEFORE deleting session
                recordings_dir = temp_data_dir / "recordings"
                exports_dir = temp_data_dir / "exports"
                recordings_before_delete = list_relative_files(recordings_dir)
                exports_before_delete = list_relative_files(exports_dir)

                # 11. Delete session & check whether internal export cache still remains
                r = await client.delete(f"/api/sessions/{session_id}")
                _record_http("DELETE", f"/api/sessions/{session_id}", r)
                r.raise_for_status()
                delete_resp = r.json()

                r_after = await client.get(f"/api/sessions/{session_id}")
                _record_http("GET", f"/api/sessions/{session_id} (post-delete)", r_after)
                post_delete_get_status = r_after.status_code

                recordings_after_delete = list_relative_files(recordings_dir)
                exports_after_delete = list_relative_files(exports_dir)

                delete_cleanup_check = {
                    "delete_api_response": delete_resp,
                    "post_delete_get_status": post_delete_get_status,
                    "recordings_before_delete": recordings_before_delete,
                    "recordings_after_delete": recordings_after_delete,
                    "recordings_cleaned": len(recordings_after_delete) == 0,
                    "export_cache_before_delete": exports_before_delete,
                    "export_cache_after_delete": exports_after_delete,
                    "export_cache_cleaned": len(exports_after_delete) == 0,
                }

        finally:
            # Stop server gracefully to flush all stdout/stderr logs
            if server_proc is not None and server_proc.poll() is None:
                server_proc.send_signal(signal.SIGTERM)
                try:
                    server_proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    server_proc.kill()
                    server_proc.wait(timeout=3.0)
            if log_reader_thread is not None:
                log_reader_thread.join(timeout=3.0)
            standin.stop()

    with server_logs_lock:
        captured_logs = list(server_logs)

    # 12. Scan logs, API responses, and WS events for secret/URL leakage
    leak_check = scan_for_secret_leaks(
        fake_secret=fake_secret,
        mock_url=mock_webhook_url,
        fake_token=fake_token,
        api_responses=api_responses_log,
        ws_events=ws_events_log,
        server_logs=captured_logs,
    )

    # 13. Assemble keyword hit <-> notification status mapping
    notif_by_hit_id: dict[int, list[dict[str, Any]]] = {}
    for n in notifications_api:
        for hid in n.get("hit_ids", []):
            notif_by_hit_id.setdefault(int(hid), []).append(n)

    segments_report: list[dict[str, Any]] = []
    for seg in session_detail.get("segments", []):
        sid_int = int(seg["id"])
        segments_report.append(
            {
                "id": sid_int,
                "seq": seg["seq"],
                "start_ms": seg["start_ms"],
                "end_ms": seg["end_ms"],
                "asr_latency_ms": seg["asr_latency_ms"],
                "reason": seg["reason"],
                "ws_received_rel_ms": ws_segment_times.get(sid_int),
                "text": seg["text"],
            }
        )

    hits_report: list[dict[str, Any]] = []
    for h in session_detail.get("hits", []):
        hid = int(h["id"])
        linked_notifs = notif_by_hit_id.get(hid, [])
        if not h["notify"]:
            notif_status = "mark_only"
        elif linked_notifs:
            notif_status = linked_notifs[0]["status"]
        else:
            notif_status = "missing_notification"

        hits_report.append(
            {
                "id": hid,
                "keyword": h["keyword_term"],
                "notify_enabled": bool(h["notify"]),
                "audio_ms": h["audio_ms"],
                "audio_sec": round(h["audio_ms"] / 1000.0, 3),
                "matched_text": h["matched_text"],
                "snippet": h["snippet"],
                "cross_segment": bool(h["cross_segment"]),
                "start_segment_id": h["start_segment_id"],
                "end_segment_id": h["end_segment_id"],
                "notification_status": notif_status,
                "notifications": [
                    {
                        "id": n["id"],
                        "status": n["status"],
                        "http_status": n["http_status"],
                        "feishu_code": n["feishu_code"],
                        "attempts": n["attempts"],
                        "delivery_latency_ms": n["delivery_latency_ms"],
                        "error_message": n["error_message"],
                    }
                    for n in linked_notifs
                ],
            }
        )

    received_webhooks = standin.snapshot_received()

    # Determine earliest subtitle time (partial or final)
    first_subtitle: dict[str, Any] | None = None
    candidates: list[tuple[float, str, dict[str, Any]]] = []
    if first_partial_event and first_partial_event.get("rel_ms") is not None:
        candidates.append((float(first_partial_event["rel_ms"]), "partial", first_partial_event))
    if first_final_event and first_final_event.get("rel_ms") is not None:
        candidates.append((float(first_final_event["rel_ms"]), "final", first_final_event))
    if candidates:
        candidates.sort(key=lambda x: x[0])
        rel, kind, ev = candidates[0]
        first_subtitle = {
            "kind": kind,
            "rel_ms": rel,
            "text": ev.get("text", ""),
            "start_ms": ev.get("start_ms"),
            "end_ms": ev.get("end_ms"),
        }

    # Compare exported WAV markers (ffprobe + RIFF) against DB hits
    hit_audio_ms_list = [int(h["audio_ms"]) for h in session_detail.get("hits", [])]
    riff_audio_ms_list = [int(m["audio_ms"]) for m in riff_result.get("markers", [])]
    ffprobe_chapter_ms_list = [
        int(ch["start_ms"])
        for ch in ffprobe_result.get("chapters", [])
        if ch.get("start_ms") is not None
    ]

    export_wav_verification = {
        "exported_wav_size_bytes": exported_wav_size_bytes,
        "expected_marker_count_from_hits": len(hit_audio_ms_list),
        "ffprobe": ffprobe_result,
        "riff_cue_independent": riff_result,
        "ffprobe_sees_all_markers": (
            ffprobe_result.get("ok") is True
            and ffprobe_result.get("chapters_count") == len(hit_audio_ms_list)
        ),
        "riff_cue_matches_hits_count": len(riff_audio_ms_list) == len(hit_audio_ms_list),
        "riff_cue_max_offset_diff_ms": (
            max(abs(a - b) for a, b in zip(hit_audio_ms_list, riff_audio_ms_list))
            if len(hit_audio_ms_list) == len(riff_audio_ms_list) and hit_audio_ms_list
            else None
        ),
        "ffprobe_chapter_max_offset_diff_ms": (
            max(abs(a - b) for a, b in zip(hit_audio_ms_list, ffprobe_chapter_ms_list))
            if len(hit_audio_ms_list) == len(ffprobe_chapter_ms_list) and hit_audio_ms_list
            else None
        ),
    }

    # Collect objective defects automatically discovered during this run
    defects: list[dict[str, Any]] = []
    if not delete_cleanup_check["export_cache_cleaned"]:
        defects.append(
            {
                "code": "EXPORT_CACHE_NOT_CLEANED_ON_DELETE",
                "severity": "medium",
                "summary": "删除会话后，服务内部 exports 缓存目录中仍残留该会话导出文件",
                "details": {
                    "remaining_files": delete_cleanup_check["export_cache_after_delete"],
                },
            }
        )
    if not delete_cleanup_check["recordings_cleaned"]:
        defects.append(
            {
                "code": "RECORDING_NOT_CLEANED_ON_DELETE",
                "severity": "high",
                "summary": "删除会话后，recordings 目录仍残留录音文件",
                "details": {
                    "remaining_files": delete_cleanup_check["recordings_after_delete"],
                },
            }
        )
    if not leak_check["passed"]:
        defects.append(
            {
                "code": "SECRET_OR_WEBHOOK_URL_LEAKED",
                "severity": "high",
                "summary": "检测到假密钥或完整假机器人 URL 泄漏到日志或响应中",
                "details": {
                    "api_response_leaks_count": leak_check["api_response_leaks_count"],
                    "ws_event_leaks_count": leak_check["ws_event_leaks_count"],
                    "server_log_leaks_count": leak_check["server_log_leaks_count"],
                },
            }
        )
    invalid_sigs = [w for w in received_webhooks if not w["signature_valid"] or not w["path_matched"]]
    if invalid_sigs:
        defects.append(
            {
                "code": "FEISHU_SIGNATURE_OR_PATH_INVALID",
                "severity": "high",
                "summary": "飞书替身收到验签未通过或路径不匹配的请求",
                "details": {"invalid_count": len(invalid_sigs)},
            }
        )
    if not export_wav_verification["riff_cue_matches_hits_count"]:
        defects.append(
            {
                "code": "EXPORT_WAV_CUE_COUNT_MISMATCH",
                "severity": "high",
                "summary": "导出 WAV 的 RIFF cue 标记数量与会话命中数量不一致",
                "details": {
                    "expected": len(hit_audio_ms_list),
                    "actual": len(riff_audio_ms_list),
                },
            }
        )
    if len(hit_audio_ms_list) > 0 and not export_wav_verification["ffprobe_sees_all_markers"]:
        defects.append(
            {
                "code": "FFPROBE_CHAPTERS_MISSING_OR_MISMATCH",
                "severity": "info",
                "summary": "ffprobe -show_chapters 未检出全部 RIFF cue 标记（需核对 ffprobe 对 cue/labl 的解析支持或标记封装方式）",
                "details": {
                    "expected_hits": len(hit_audio_ms_list),
                    "ffprobe_chapters_count": ffprobe_result.get("chapters_count"),
                    "riff_cue_count": riff_result.get("marker_count"),
                },
            }
        )

    sent_notifs = [n for n in notifications_api if n.get("status") == "sent"]
    cooled_notifs = [n for n in notifications_api if n.get("status") == "cooled_down"]
    failed_notifs = [n for n in notifications_api if n.get("status") == "failed"]

    finished_at_iso = datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {
        "tool": "tingbiao.verify_delivery",
        "started_at": started_at_iso,
        "finished_at": finished_at_iso,
        "input_wav": wav_meta,
        "server": {
            "host": "127.0.0.1",
            "port": server_port,
            "startup_ready_ms": server_ready_ms,
            "asr": health_data.get("asr", {}),
            "feishu_config_public_put": feishu_cfg_put,
            "feishu_config_public_get": feishu_cfg_get,
            "metrics_after_session": metrics_data,
        },
        "test_config": {
            "keywords": list(FIXED_KEYWORDS),
            "cooldown_sec": FIXED_COOLDOWN_SEC,
            "chunk_ms": args.chunk_ms,
            "realtime_1x": True,
        },
        "session": {
            "id": session_id,
            "status": session_detail["session"]["status"],
            "status_message": session_detail["session"]["status_message"],
            "recorded_duration_ms": session_detail["session"]["duration_ms"],
            "chunks_sent": chunks_sent,
            "input_feed_duration_ms": input_end_rel_ms,
            "session_finished_rel_ms": session_finished_rel_ms,
            "pacing_drift_ms": {
                "avg": round(sum(pacing_drifts_ms) / len(pacing_drifts_ms), 3) if pacing_drifts_ms else None,
                "max_abs": round(max(abs(x) for x in pacing_drifts_ms), 3) if pacing_drifts_ms else None,
            },
        },
        "first_subtitle": first_subtitle,
        "first_partial": first_partial_event,
        "first_final": first_final_event,
        "segments": segments_report,
        "hits": hits_report,
        "notifications_api": notifications_api,
        "ws_notification_events": ws_notification_events,
        "feishu_standin": {
            "received_count": len(received_webhooks),
            "all_signatures_valid": all(
                w["signature_valid"] and w["path_matched"] for w in received_webhooks
            ),
            "requests": received_webhooks,
        },
        "export_wav_verification": export_wav_verification,
        "delete_cleanup_check": delete_cleanup_check,
        "leak_check": leak_check,
        "summary": {
            "input_duration_sec": wav_meta["duration_sec"],
            "recorded_duration_sec": round(session_detail["session"]["duration_ms"] / 1000.0, 3),
            "first_subtitle_rel_ms": first_subtitle["rel_ms"] if first_subtitle else None,
            "segments_count": len(segments_report),
            "hits_count": len(hits_report),
            "notifications_sent_count": len(sent_notifs),
            "notifications_cooled_down_count": len(cooled_notifs),
            "notifications_failed_count": len(failed_notifs),
            "standin_received_count": len(received_webhooks),
            "standin_all_signatures_valid": all(
                w["signature_valid"] and w["path_matched"] for w in received_webhooks
            ),
            "leak_check_passed": leak_check["passed"],
            "export_cache_cleaned_after_delete": delete_cleanup_check["export_cache_cleaned"],
            "recordings_cleaned_after_delete": delete_cleanup_check["recordings_cleaned"],
            "export_wav_riff_cue_count": riff_result.get("marker_count", 0),
            "export_wav_ffprobe_chapters_count": ffprobe_result.get("chapters_count", 0),
            "defects_count": len(defects),
        },
        "defects": defects,
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["summary"]
    print(
        "\n=== DELIVERY VERIFY SUMMARY ===\n"
        f"WAV:           {wav_meta['path']} ({s['input_duration_sec']:.3f}s -> recorded {s['recorded_duration_sec']:.3f}s)\n"
        f"First Sub:     {s['first_subtitle_rel_ms']} ms ({first_subtitle['kind'] if first_subtitle else 'none'}: "
        f"{first_subtitle['text'] if first_subtitle else ''})\n"
        f"Segments/Hits: segments={s['segments_count']}, hits={s['hits_count']}\n"
        f"Notifications: sent={s['notifications_sent_count']}, cooled_down={s['notifications_cooled_down_count']}, "
        f"failed={s['notifications_failed_count']} | standin_received={s['standin_received_count']} "
        f"(all_sig_valid={s['standin_all_signatures_valid']})\n"
        f"Export WAV:    ffprobe_chapters={s['export_wav_ffprobe_chapters_count']}, "
        f"riff_cue={s['export_wav_riff_cue_count']} (expected={s['hits_count']})\n"
        f"Delete Clean:  recordings_cleaned={s['recordings_cleaned_after_delete']}, "
        f"export_cache_cleaned={s['export_cache_cleaned_after_delete']}\n"
        f"Leak Check:    passed={s['leak_check_passed']} "
        f"(api={leak_check['api_response_leaks_count']}, ws={leak_check['ws_event_leaks_count']}, "
        f"logs={leak_check['server_log_leaks_count']})\n"
        f"Defects:       {s['defects_count']} {[d['code'] for d in defects]}"
        + (f"\nJSON Out:      {args.out.resolve()}" if args.out is not None else ""),
        flush=True,
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="听标 (TingBiao) 独立端到端投递验收工具（真实服务 + 127.0.0.1 飞书替身 + 独立验签 + ffprobe 核验）",
    )
    parser.add_argument("wav", type=Path, help="待喂入的 16k 中文 WAV 文件路径（只读输入）")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="JSON_PATH",
        help="输出结构化 JSON 验收报告路径（不得指向正式 data/ 目录）",
    )
    parser.add_argument(
        "--chunk-ms",
        type=int,
        default=100,
        help="通过 /ws/tab-audio 实时喂入的音频块大小（毫秒，默认 100）",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="本地模型目录（默认 ./models）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        asyncio.run(run_delivery_verification(args))
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

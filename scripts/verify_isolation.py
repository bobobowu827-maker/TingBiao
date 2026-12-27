#!/usr/bin/env python3
"""Independent background silent-listening & cross-talk isolation verification for TingBiao (听标).

Verifies PRD v1.1 & E11 requirements end-to-end without modifying any production code:
1. Synthesizes two distinct non-music Mandarin speech fixtures via macOS `say -v Tingting`:
   - Target Source A: contains 「发布会」「价格」
   - Control Source B: contains 「香蕉」「动物园」 (plus other unique vocabulary)
2. Pre-verifies Source B directly against TingBiao's real local streaming ASR model
   to prove B's keywords ARE reliably recognized by the real model (ruling out false negatives).
3. Runs an isolated temporary local QA helper server (127.0.0.1 only, isolated temp data dir,
   zero outbound network traffic, no arbitrary URL endpoint introduced — real
   `parse_bilibili_room_input` still rejects arbitrary URLs, and only the resolved stream URL
   for the test room ID is pointed at a local 1x-paced HTTP audio stream serving Source A).
4. Exercises the REAL product pipeline for Source A:
   Bilibili room resolve & direct start -> real `ffmpeg` audio-only pull -> WAV recording ->
   real sherpa-onnx streaming ASR -> keyword matching -> HMAC-SHA256 Feishu delivery to
   a local 127.0.0.1 stand-in -> stop & tail flush & ffmpeg cleanup.
5. Concurrently plays Source B continuously in a separate temporary headless Chrome browser
   with `--mute-audio` (silent test browser output; never modifies macOS system mute/volume,
   never touches the user's real Chrome profile/devices, never captures other real audio),
   verifying B's playback progress and decoded audio waveform RMS continuously advance.
6. Closes the TingBiao workbench page completely while A is recording, waits for continuous
   background recording and speech capture, reopens the workbench page, confirms ongoing
   recording and continued duration growth, then stops via the reopened workbench.
7. Forensically compares the recorded WAV PCM against Source A and Source B (proving no
   audio mixing), verifies zero B-unique markers/transcript/Feishu alerts while A succeeds,
   records the exact audio output boundary, verifies all temp processes exit cleanly, and
   writes machine-readable JSON + Markdown reports into `test_artifacts/reports/`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import math
import os
import re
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
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.feishu_receipt import visible_text

SAMPLE_RATE = 16000
TEST_ROOM_ID = "1234567"
TEST_ROOM_INPUT = f"https://live.bilibili.com/{TEST_ROOM_ID}?from=isolation_test"

BROWSER_CHOICE_CFT = "chrome-for-testing"
BROWSER_CHOICE_CHROME = "chrome"
DEFAULT_CHROME_FOR_TESTING = (
    Path.home()
    / "Library/Caches/ms-playwright/chromium-1208/chrome-mac-arm64"
    / "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
)

SOURCE_A_KEYWORDS = ("发布会", "价格")
SOURCE_B_KEYWORDS = ("香蕉", "动物园")
SOURCE_B_EXTENDED_WORDS = ("香蕉", "动物园", "大熊猫", "长颈鹿", "草莓", "西瓜")

SOURCE_A_SCRIPT: list[dict[str, Any]] = [
    {"id": "a_lead", "type": "silence", "duration_sec": 1.0},
    {
        "id": "a_utt_1",
        "phase": "workbench_open",
        "type": "speech",
        "text": "大家好，欢迎来到今天的科技直播间，秋季发布会马上正式开始。",
        "keywords": ["发布会"],
        "rate": 185,
    },
    {"id": "a_pause_1", "type": "silence", "duration_sec": 1.8},
    {
        "id": "a_utt_2",
        "phase": "workbench_open",
        "type": "speech",
        "text": "大家最关心的新品价格方案已经确定，标准版非常有诚意。",
        "keywords": ["价格"],
        "rate": 185,
    },
    {"id": "a_pause_2", "type": "silence", "duration_sec": 2.0},
    {
        "id": "a_utt_3",
        "phase": "workbench_closed",
        "type": "speech",
        "text": "现在进入核心参数演示阶段，本次发布会重点介绍芯片与续航。",
        "keywords": ["发布会"],
        "rate": 185,
    },
    {"id": "a_pause_3", "type": "silence", "duration_sec": 2.0},
    {
        "id": "a_utt_4",
        "phase": "workbench_closed",
        "type": "speech",
        "text": "接下来正式揭晓专业版价格以及首批发货安排。",
        "keywords": ["价格"],
        "rate": 185,
    },
    {"id": "a_pause_4", "type": "silence", "duration_sec": 2.0},
    {
        "id": "a_utt_5",
        "phase": "workbench_reopened",
        "type": "speech",
        "text": "最后总结今天发布会的全部亮点，以及最终确认的官方价格。",
        "keywords": ["发布会", "价格"],
        "rate": 185,
    },
    {"id": "a_pause_5", "type": "silence", "duration_sec": 2.0},
    {
        "id": "a_utt_6",
        "phase": "workbench_reopened",
        "type": "speech",
        "text": "感谢各位观众收看本次科技直播，我们下期再见。",
        "keywords": [],
        "rate": 185,
    },
    # Extra trailing silence buffer so manual stop after reopen never races with stream EOF
    {"id": "a_tail_buffer", "type": "silence", "duration_sec": 16.0},
]

SOURCE_B_SCRIPT: list[dict[str, Any]] = [
    {"id": "b_lead", "type": "silence", "duration_sec": 0.8},
    {
        "id": "b_utt_1",
        "type": "speech",
        "text": "今天天气非常晴朗，我们一起去动物园看大熊猫和长颈鹿。",
        "keywords": ["动物园"],
        "rate": 185,
    },
    {"id": "b_pause_1", "type": "silence", "duration_sec": 1.8},
    {
        "id": "b_utt_2",
        "type": "speech",
        "text": "果篮里面装满了香甜的香蕉，还有新鲜的草莓和西瓜。",
        "keywords": ["香蕉"],
        "rate": 185,
    },
    {"id": "b_pause_2", "type": "silence", "duration_sec": 1.8},
    {
        "id": "b_utt_3",
        "type": "speech",
        "text": "小朋友拿着一根大香蕉，开心地在动物园门口拍照留念。",
        "keywords": ["香蕉", "动物园"],
        "rate": 185,
    },
    {"id": "b_tail", "type": "silence", "duration_sec": 1.0},
]


# ---------------------------------------------------------------------------
# Internal Local QA Server Helper Mode (`--qa-server`)
# ---------------------------------------------------------------------------
def run_qa_helper_server(
    *,
    port: int,
    data_dir: Path,
    models_dir: Path,
    mock_room_id: str,
    mock_stream_url: str,
) -> int:
    """Run TingBiao's real FastAPI app on 127.0.0.1 with ONLY Bilibili URL resolution substituted.

    - Production code is untouched.
    - Real `parse_bilibili_room_input` runs verbatim, so arbitrary URLs are still rejected (HTTP 400).
    - Zero outbound network requests are made.
    - Everything after `resolve_bilibili_room` (ffmpeg audio-only pull, WAV recording, sherpa-onnx ASR,
      keyword matching, Feishu async delivery, session finalization) executes real product code.
    """
    import logging
    import uvicorn

    import tingbiao.bilibili as bili_mod
    import tingbiao.server as server_mod
    import tingbiao.session_manager as sm_mod
    from tingbiao.bilibili import BilibiliRoomInfo
    from tingbiao.config import load_settings
    from tingbiao.security import parse_bilibili_room_input

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Validate that mock_stream_url is strictly local loopback
    if not mock_stream_url.startswith("http://127.0.0.1:"):
        raise ValueError("QA helper server only allows http://127.0.0.1 loopback fixture streams")

    async def _qa_resolve_bilibili_room(
        raw_input: str,
        *,
        fetch_stream: bool = True,
        timeout: float = 10.0,
    ) -> BilibiliRoomInfo:
        # Strictly run real production parser so arbitrary URLs / injections are rejected identically
        input_room_id, canonical_url = parse_bilibili_room_input(raw_input)
        if input_room_id != mock_room_id:
            raise ValueError(
                f"隔离测试 QA 服务仅允许解析测试房间 {mock_room_id}（禁止连接外部网络）"
            )
        return BilibiliRoomInfo(
            input_room_id=input_room_id,
            room_id=mock_room_id,
            short_id=0,
            uid=100001,
            title="隔离测试目标直播间 A",
            uname="隔离测试主播A",
            area_name="本机隔离实测",
            live_status=1,
            public_url=canonical_url,
            playable=True,
            status_text="正在直播 · 本机模拟公开音频流已就绪",
            next_step="点击「开始收听」即可边听边记。",
            stream_url=mock_stream_url if fetch_stream else None,
        )

    bili_mod.resolve_bilibili_room = _qa_resolve_bilibili_room  # type: ignore[assignment]
    sm_mod.resolve_bilibili_room = _qa_resolve_bilibili_room  # type: ignore[assignment]
    server_mod.resolve_bilibili_room = _qa_resolve_bilibili_room  # type: ignore[assignment]

    settings = load_settings(
        data_dir=data_dir,
        models_dir=models_dir,
        port=port,
    )
    settings.ensure_dirs()
    app = server_mod.create_app(settings=settings, preload_model=True)
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    return 0


# ---------------------------------------------------------------------------
# General Helpers
# ---------------------------------------------------------------------------
def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def read_macos_volume_settings_readonly() -> dict[str, Any]:
    """Read macOS system output volume & mute state without modifying anything."""
    try:
        proc = subprocess.run(
            ["osascript", "-e", "get volume settings"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return {"readable": False, "raw": proc.stderr.strip()}
        raw = proc.stdout.strip()
        out_vol = re.search(r"output volume:(\d+)", raw)
        out_muted = re.search(r"output muted:(true|false)", raw, re.IGNORECASE)
        in_vol = re.search(r"input volume:(\d+)", raw)
        return {
            "readable": True,
            "raw": raw,
            "output_volume": int(out_vol.group(1)) if out_vol else None,
            "output_muted": (out_muted.group(1).lower() == "true") if out_muted else None,
            "input_volume": int(in_vol.group(1)) if in_vol else None,
        }
    except Exception as exc:
        return {"readable": False, "error": str(exc)}


def independent_verify_feishu_v2_sign(
    timestamp: Any,
    sign: Any,
    secret: str,
    *,
    max_skew_sec: int = 3600,
) -> tuple[bool, str]:
    """Verify Feishu Custom Bot v2 HMAC-SHA256 signature independently."""
    if not isinstance(timestamp, str) or not timestamp.strip():
        return False, "missing_timestamp"
    if not isinstance(sign, str) or not sign.strip():
        return False, "missing_sign"
    try:
        ts_int = int(timestamp)
    except ValueError:
        return False, "invalid_timestamp"
    if abs(int(time.time()) - ts_int) > max_skew_sec:
        return False, "timestamp_skew_exceeded"

    string_to_sign = f"{timestamp}\n{secret}"
    digest = hmac.new(string_to_sign.encode("utf-8"), msg=b"", digestmod=hashlib.sha256).digest()
    expected = base64.b64encode(digest).decode("utf-8")
    return (True, "ok") if hmac.compare_digest(sign, expected) else (False, "signature_mismatch")


def independent_parse_riff_cue_markers(wav_path: Path) -> dict[str, Any]:
    """Independently inspect RIFF WAV cue & adtl/labl marker chunks."""
    raw = wav_path.read_bytes()
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return {"valid_riff": False, "markers": [], "marker_count": 0}

    pos = 12
    sample_rate = 0
    block_align = 2
    data_bytes = 0
    cue_order: list[int] = []
    cue_offsets: dict[int, int] = {}
    labels: dict[int, str] = {}

    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csize = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        payload = raw[pos + 8 : pos + 8 + csize]
        pos += 8 + csize + (csize & 1)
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
                cue_id, _, _, _, _, sample_offset = struct.unpack("<II4sIII", payload[off : off + 24])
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
                    labels[cue_id] = spayload[4:].rstrip(b"\x00").decode("utf-8", errors="replace")

    total_samples = data_bytes // max(1, block_align)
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
        "sample_rate": sample_rate,
        "total_samples": total_samples,
        "duration_ms": int(round(total_samples * 1000 / max(1, sample_rate))) if sample_rate else 0,
        "marker_count": len(markers),
        "markers": markers,
    }


def load_wav_16k_mono_int16(wav_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if ch != 1 or sr != SAMPLE_RATE or sw != 2:
        raise ValueError(f"Expected 16kHz mono 16-bit WAV, got ch={ch} sr={sr} sw={sw} ({wav_path})")
    pcm = np.frombuffer(raw, dtype="<i2").copy()
    return pcm, {
        "path": str(wav_path.resolve()),
        "file_size_bytes": wav_path.stat().st_size,
        "sample_rate": sr,
        "channels": ch,
        "samples": int(pcm.size),
        "duration_ms": int(round(pcm.size * 1000 / sr)),
        "duration_sec": round(pcm.size / sr, 3),
    }


# ---------------------------------------------------------------------------
# Step 1: Synthesize Mandarin Speech Fixtures via macOS `say -v Tingting`
# ---------------------------------------------------------------------------
def synthesize_tingting_pcm(text: str, voice: str = "Tingting", rate: int = 185) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="tingbiao_iso_tts_") as tmp:
        aiff_path = Path(tmp) / "utt.aiff"
        wav_path = Path(tmp) / "utt.wav"
        subprocess.run(
            ["say", "-v", voice, "-r", str(rate), "-o", str(aiff_path), text],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(aiff_path),
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-sample_fmt",
                "s16",
                str(wav_path),
            ],
            check=True,
        )
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
        pcm = np.frombuffer(frames, dtype="<i2").copy()
        rms = float(np.sqrt(np.mean((pcm.astype(np.float64) / 32768.0) ** 2))) if pcm.size else 0.0
        if pcm.size < SAMPLE_RATE // 4 or rms < 0.003:
            raise RuntimeError(
                f"macOS say -v {voice} 合成音频无效（samples={pcm.size}, rms={rms:.5f}），"
                "请确认未在阻止 speechsynthesisd 的受限环境中运行，且 Tingting 语音包可用。"
            )
        return pcm


def generate_speech_fixture(
    output_dir: Path,
    name: str,
    script: list[dict[str, Any]],
) -> tuple[Path, Path, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[np.ndarray] = []
    manifest_items: list[dict[str, Any]] = []
    cursor_samples = 0

    for item in script:
        if item["type"] == "silence":
            n_samples = int(round(float(item["duration_sec"]) * SAMPLE_RATE))
            pcm = np.zeros(n_samples, dtype="<i2")
        else:
            pcm = synthesize_tingting_pcm(
                item["text"],
                voice=item.get("voice", "Tingting"),
                rate=int(item.get("rate", 185)),
            )
            n_samples = int(pcm.size)

        start_ms = int(round(cursor_samples * 1000 / SAMPLE_RATE))
        cursor_samples += n_samples
        end_ms = int(round(cursor_samples * 1000 / SAMPLE_RATE))
        chunks.append(pcm)
        entry = dict(item)
        entry["start_ms"] = start_ms
        entry["end_ms"] = end_ms
        entry["duration_ms"] = end_ms - start_ms
        manifest_items.append(entry)

    full_pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype="<i2")
    wav_path = output_dir / f"{name}.wav"
    manifest_path = output_dir / f"{name}.json"

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(full_pcm.tobytes())

    manifest = {
        "name": name,
        "voice": "Tingting",
        "sample_rate": SAMPLE_RATE,
        "total_samples": int(full_pcm.size),
        "total_duration_ms": int(round(full_pcm.size * 1000 / SAMPLE_RATE)),
        "wav_path": str(wav_path.resolve()),
        "items": manifest_items,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return wav_path, manifest_path, manifest


# ---------------------------------------------------------------------------
# Step 2: Standalone Real ASR Pre-Verification of Control Source B
# ---------------------------------------------------------------------------
def preverify_source_b_with_real_asr(wav_b_path: Path) -> dict[str, Any]:
    """Run Source B through TingBiao's REAL local sherpa-onnx ASR engine + keyword matcher."""
    from tingbiao.asr_engine import StreamingASREngine
    from tingbiao.config import load_settings
    from tingbiao.keywords import ActiveKeyword, CrossSegmentMatcher, normalize_for_matching

    pcm_b, meta_b = load_wav_16k_mono_int16(wav_b_path)
    with tempfile.TemporaryDirectory(prefix="tingbiao_iso_preverify_b_") as tmp_dir:
        settings = load_settings(
            data_dir=Path(tmp_dir),
            models_dir=PROJECT_ROOT / "models",
        )
        engine = StreamingASREngine(settings)
        status = engine.load()
        if not status.ready:
            raise RuntimeError(f"本地真实 ASR 模型未就绪，无法预检源 B: {status.error}")

        stream = engine.create_session_stream()
        matcher = CrossSegmentMatcher()
        keywords = [
            ActiveKeyword(
                id=idx + 1,
                term=term,
                normalized=normalize_for_matching(term),
                notify=True,
                enabled=True,
            )
            for idx, term in enumerate(SOURCE_B_KEYWORDS)
        ]

        segments: list[dict[str, Any]] = []
        matched_hits: list[Any] = []
        seg_id = 0
        chunk_samples = 1600  # 100ms

        t0 = time.monotonic()
        for off in range(0, pcm_b.size, chunk_samples):
            chunk = pcm_b[off : off + chunk_samples]
            _partial, finals = stream.accept_pcm_int16(chunk)
            for f in finals:
                seg_id += 1
                segments.append(
                    {
                        "seq": seg_id,
                        "text": f.text,
                        "start_ms": f.start_ms,
                        "end_ms": f.end_ms,
                        "reason": f.reason,
                    }
                )
                hits = matcher.match_segment(
                    segment_id=seg_id,
                    raw_text=f.text,
                    start_ms=f.start_ms,
                    end_ms=f.end_ms,
                    keywords=keywords,
                    token_timestamps_ms=f.token_timestamps_ms,
                )
                matched_hits.extend(hits)

        for f in stream.flush_tail():
            seg_id += 1
            segments.append(
                {
                    "seq": seg_id,
                    "text": f.text,
                    "start_ms": f.start_ms,
                    "end_ms": f.end_ms,
                    "reason": f.reason,
                }
            )
            hits = matcher.match_segment(
                segment_id=seg_id,
                raw_text=f.text,
                start_ms=f.start_ms,
                end_ms=f.end_ms,
                keywords=keywords,
                token_timestamps_ms=f.token_timestamps_ms,
            )
            matched_hits.extend(hits)

        elapsed_sec = round(time.monotonic() - t0, 3)

    full_text = " ".join(s["text"] for s in segments)
    kw_hit_counts = {
        term: sum(1 for h in matched_hits if h.keyword_term == term)
        for term in SOURCE_B_KEYWORDS
    }
    kw_text_counts = {term: full_text.count(term) for term in SOURCE_B_KEYWORDS}
    extended_text_counts = {w: full_text.count(w) for w in SOURCE_B_EXTENDED_WORDS}
    recognized_ok = all(kw_hit_counts[t] >= 1 and kw_text_counts[t] >= 1 for t in SOURCE_B_KEYWORDS)

    return {
        "passed": recognized_ok,
        "model_name": status.model_name,
        "model_variant": status.variant,
        "audio_meta": meta_b,
        "elapsed_sec": elapsed_sec,
        "segment_count": len(segments),
        "segments": segments,
        "full_transcript": full_text,
        "keyword_hit_counts": kw_hit_counts,
        "keyword_text_counts": kw_text_counts,
        "extended_word_text_counts": extended_text_counts,
    }


# ---------------------------------------------------------------------------
# Local Loopback Servers (Source A HTTP Live Stream, Source B Browser Media, Feishu Stand-in)
# ---------------------------------------------------------------------------
def build_wav_header_bytes(data_size: int, sample_rate: int = SAMPLE_RATE, channels: int = 1) -> bytes:
    bits_per_sample = 16
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )


class LocalLiveAudioStreamServer:
    """127.0.0.1 HTTP server simulating a public live audio endpoint streaming Source A at 1.0x speed."""

    def __init__(self, pcm_a: np.ndarray, *, chunk_ms: int = 100) -> None:
        self.pcm_bytes = pcm_a.astype("<i2").tobytes()
        self.wav_header = build_wav_header_bytes(len(self.pcm_bytes))
        self.chunk_ms = chunk_ms
        self.chunk_bytes = int(SAMPLE_RATE * 2 * chunk_ms / 1000)
        # Optional clock observer for E20. Only the test source sees these
        # timestamps. The decoder still receives a plain streaming WAV.
        self.on_chunk_sent = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0
        self.requests: list[dict[str, Any]] = []

    def start(self) -> str:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_HEAD(self) -> None:  # noqa: N802
                if self.path != "/live/room_a.wav":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                total_len = len(outer.wav_header) + len(outer.pcm_bytes)
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(total_len))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                if self.path != "/live/room_a.wav":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return

                rec: dict[str, Any] = {
                    "path": self.path,
                    "user_agent": self.headers.get("User-Agent", ""),
                    "referer": self.headers.get("Referer", ""),
                    "origin": self.headers.get("Origin", ""),
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "pcm_bytes_sent": 0,
                    "audio_ms_sent": 0,
                    "wall_elapsed_sec": 0.0,
                    "ended_reason": "streaming",
                }
                with outer._lock:
                    outer.requests.append(rec)

                total_len = len(outer.wav_header) + len(outer.pcm_bytes)
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(total_len))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()

                start_mono = time.monotonic()
                sent_pcm = 0
                try:
                    self.wfile.write(outer.wav_header)
                    self.wfile.flush()

                    n_bytes = len(outer.pcm_bytes)
                    chunk_idx = 0
                    off = 0
                    while off < n_bytes and not outer._stop_event.is_set():
                        chunk = outer.pcm_bytes[off : off + outer.chunk_bytes]
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        off += len(chunk)
                        sent_pcm += len(chunk)
                        chunk_idx += 1
                        if outer.on_chunk_sent is not None:
                            outer.on_chunk_sent(sent_pcm // 2, time.monotonic())

                        with outer._lock:
                            rec["pcm_bytes_sent"] = sent_pcm
                            rec["audio_ms_sent"] = int(round((sent_pcm / 2) * 1000 / SAMPLE_RATE))
                            rec["wall_elapsed_sec"] = round(time.monotonic() - start_mono, 3)

                        target = start_mono + (chunk_idx * outer.chunk_ms / 1000.0)
                        sleep_for = target - time.monotonic()
                        if sleep_for > 0:
                            outer._stop_event.wait(timeout=sleep_for)

                    with outer._lock:
                        rec["ended_reason"] = "stopped_by_server" if outer._stop_event.is_set() else "eof"
                except (BrokenPipeError, ConnectionResetError, OSError):
                    with outer._lock:
                        rec["ended_reason"] = "client_disconnected"
                finally:
                    with outer._lock:
                        rec["pcm_bytes_sent"] = sent_pcm
                        rec["audio_ms_sent"] = int(round((sent_pcm / 2) * 1000 / SAMPLE_RATE))
                        rec["wall_elapsed_sec"] = round(time.monotonic() - start_mono, 3)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._server.block_on_close = False
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="stream-a-http")
        self._thread.start()
        return f"http://127.0.0.1:{self.port}/live/room_a.wav"

    def stop(self) -> None:
        self._stop_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class LocalBrowserMediaServer:
    """Separate 127.0.0.1 server hosting Source B's looped HTML5 audio player page."""

    PLAYER_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>对照音源 B 模拟播放页</title></head>
<body>
  <audio id="audio-b" src="/audio_b.wav" loop preload="auto"></audio>
  <script>
    (() => {
      const el = document.getElementById("audio-b");
      let audioCtx = null;
      let analyser = null;
      let timeData = null;
      let lastTime = 0;
      let totalPlayedSec = 0;
      let loopCount = 0;
      let currentRms = 0;
      let maxRms = 0;
      let nonZeroRmsSamples = 0;
      let totalRmsSamples = 0;
      let startedAtMs = 0;
      let playError = null;

      function sampleLoop() {
        if (!el.paused && !el.ended) {
          const cur = el.currentTime || 0;
          if (cur + 0.5 < lastTime) {
            loopCount += 1;
            const dur = Number.isFinite(el.duration) ? el.duration : lastTime;
            const rem = Math.max(0, dur - lastTime);
            totalPlayedSec += rem + cur;
          } else if (cur > lastTime) {
            totalPlayedSec += (cur - lastTime);
          }
          lastTime = cur;
        }
        if (analyser && timeData) {
          analyser.getFloatTimeDomainData(timeData);
          let sumSq = 0;
          for (let i = 0; i < timeData.length; i++) {
            sumSq += timeData[i] * timeData[i];
          }
          currentRms = Math.sqrt(sumSq / timeData.length);
          totalRmsSamples += 1;
          if (currentRms > maxRms) maxRms = currentRms;
          if (currentRms > 0.002) nonZeroRmsSamples += 1;
        }
      }

      const timerId = setInterval(sampleLoop, 50);

      window.__stopPlayback = async () => {
        try { clearInterval(timerId); } catch {}
        try {
          el.pause();
          el.removeAttribute("src");
          el.load();
        } catch {}
        if (audioCtx) {
          try { await audioCtx.close(); } catch {}
          audioCtx = null;
        }
        return { ok: true };
      };

      window.__startPlayback = async () => {
        try {
          audioCtx = new (window.AudioContext || window.webkitAudioContext)();
          const src = audioCtx.createMediaElementSource(el);
          analyser = audioCtx.createAnalyser();
          analyser.fftSize = 1024;
          timeData = new Float32Array(analyser.fftSize);
          src.connect(analyser);
          analyser.connect(audioCtx.destination);
          if (audioCtx.state === "suspended") {
            await audioCtx.resume();
          }
          el.muted = false;
          el.volume = 1.0;
          await el.play();
          startedAtMs = Date.now();
          lastTime = el.currentTime || 0;
          return { ok: true, audioCtxState: audioCtx.state };
        } catch (err) {
          playError = String(err);
          return { ok: false, error: playError };
        }
      };

      window.__bPlayerStats = () => {
        sampleLoop();
        return {
          paused: el.paused,
          ended: el.ended,
          muted: el.muted,
          volume: el.volume,
          readyState: el.readyState,
          networkState: el.networkState,
          currentTime: Number((el.currentTime || 0).toFixed(3)),
          duration: Number.isFinite(el.duration) ? Number(el.duration.toFixed(3)) : null,
          loopCount,
          totalPlayedSec: Number(totalPlayedSec.toFixed(3)),
          currentRms: Number(currentRms.toFixed(5)),
          maxRms: Number(maxRms.toFixed(5)),
          nonZeroRmsSamples,
          totalRmsSamples,
          audioCtxState: audioCtx ? audioCtx.state : "none",
          wallSinceStartSec: startedAtMs ? Number(((Date.now() - startedAtMs) / 1000).toFixed(3)) : 0,
          playError,
        };
      };
    })();
  </script>
</body>
</html>
"""

    def __init__(self, wav_b_path: Path) -> None:
        self.wav_b_bytes = wav_b_path.read_bytes()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0
        self.audio_requests: int = 0

    def start(self) -> str:
        outer = self
        html_bytes = self.PLAYER_HTML.encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/player_b.html":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(html_bytes)
                    return

                if self.path == "/audio_b.wav":
                    outer.audio_requests += 1
                    total = len(outer.wav_b_bytes)
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        spec = rng[len("bytes=") :].split(",")[0].strip()
                        start_s, _, end_s = spec.partition("-")
                        start = int(start_s) if start_s else 0
                        end = int(end_s) if end_s else total - 1
                        end = min(end, total - 1)
                        start = max(0, min(start, end))
                        chunk = outer.wav_b_bytes[start : end + 1]
                        self.send_response(206)
                        self.send_header("Content-Type", "audio/wav")
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        return

                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(total))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        self.wfile.write(outer.wav_b_bytes)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._server.block_on_close = False
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="media-b-http")
        self._thread.start()
        return f"http://127.0.0.1:{self.port}/player_b.html"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class LocalFeishuStandIn:
    """Thread-safe 127.0.0.1 Feishu webhook stand-in with independent HMAC-SHA256 verification."""

    def __init__(self, expected_path: str, secret: str) -> None:
        self.expected_path = expected_path
        self.secret = secret
        self._lock = threading.Lock()
        self.received: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> str:
        standin = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception:
                    payload = {}

                if self.path != standin.expected_path:
                    body = json.dumps({"code": 404, "msg": "path_mismatch"}).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                sig_ok, sig_reason = independent_verify_feishu_v2_sign(
                    payload.get("timestamp"),
                    payload.get("sign"),
                    standin.secret,
                )
                text = visible_text(payload)
                record = {
                    "received_utc": datetime.now(timezone.utc).isoformat(),
                    "signature_valid": sig_ok,
                    "signature_reason": sig_reason,
                    "msg_type": payload.get("msg_type"),
                    "text": text,
                }
                with standin._lock:
                    standin.received.append(record)

                if sig_ok:
                    resp = {"StatusCode": 0, "StatusMessage": "success", "code": 0, "msg": "ok"}
                    code = 200
                else:
                    resp = {"code": 19021, "msg": f"sign_error:{sig_reason}"}
                    code = 200
                body = json.dumps(resp).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._server.block_on_close = False
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="feishu-standin")
        self._thread.start()
        return f"http://127.0.0.1:{self.port}{self.expected_path}"

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.received]

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


# ---------------------------------------------------------------------------
# Forensic PCM Comparison (Recorded WAV vs Source A and Source B)
# ---------------------------------------------------------------------------
def _max_sliding_norm_xcorr(haystack: np.ndarray, needle: np.ndarray) -> float:
    """Compute maximum absolute normalized cross-correlation between `needle` and `haystack`."""
    h = haystack.astype(np.float64)
    n = needle.astype(np.float64)
    if h.size < n.size:
        h, n = n, h
    if n.size == 0:
        return 0.0
    n = n - np.mean(n)
    n_energy = float(np.dot(n, n))
    if n_energy <= 1e-12:
        return 0.0

    # FFT valid cross-correlation
    L = h.size
    M = n.size
    fft_len = 1 << (L + M - 1).bit_length()
    H = np.fft.rfft(h, n=fft_len)
    N = np.fft.rfft(n[::-1], n=fft_len)
    conv = np.fft.irfft(H * N, n=fft_len)
    valid_corr = conv[M - 1 : L]

    # Local window energy of h via cumulative sum
    csum = np.concatenate(([0.0], np.cumsum(h)))
    csum2 = np.concatenate(([0.0], np.cumsum(h * h)))
    win_sum = csum[M : L + 1] - csum[0 : L - M + 1]
    win_sum2 = csum2[M : L + 1] - csum2[0 : L - M + 1]
    win_var = np.maximum(0.0, win_sum2 - (win_sum * win_sum) / M)

    denom = np.sqrt(win_var * n_energy)
    valid_mask = win_var > 1e-6 * M
    if not np.any(valid_mask):
        return 0.0
    norm_corr = np.abs(valid_corr[valid_mask]) / denom[valid_mask]
    return float(np.max(norm_corr))


def compare_recorded_pcm_with_sources(
    recorded_wav: Path,
    source_a_wav: Path,
    source_b_wav: Path,
) -> dict[str, Any]:
    """Compare real recorded WAV PCM against Source A and Source B to prove zero mixing."""
    rec_i16, rec_meta = load_wav_16k_mono_int16(recorded_wav)
    src_a_i16, src_a_meta = load_wav_16k_mono_int16(source_a_wav)
    src_b_i16, src_b_meta = load_wav_16k_mono_int16(source_b_wav)

    # Search best lag in [-4000, +4000] samples (±250ms) around prefix alignment
    max_lag = min(4000, rec_i16.size // 4, src_a_i16.size // 4)
    # Fast check at lag=0 first, then verify over full window via FFT
    best_lag = 0
    best_corr = -1.0

    # Use first min(rec, src_a, 160000) samples for lag estimation
    probe_len = min(rec_i16.size - max_lag, src_a_i16.size - max_lag, 160000)
    if probe_len > 1600:
        r_probe = rec_i16[:probe_len].astype(np.float64)
        a_probe = src_a_i16[: probe_len + max_lag].astype(np.float64)
        # Positive lag: rec starts at src_a[lag:]
        fft_len = 1 << (a_probe.size + r_probe.size).bit_length()
        xcorr_pos = np.fft.irfft(
            np.fft.rfft(a_probe, n=fft_len) * np.conj(np.fft.rfft(r_probe, n=fft_len)),
            n=fft_len,
        )
        pos_slice = xcorr_pos[: max_lag + 1]
        neg_slice = xcorr_pos[fft_len - max_lag :]

        best_pos_lag = int(np.argmax(pos_slice))
        best_neg_idx = int(np.argmax(neg_slice))
        best_neg_lag = best_neg_idx - max_lag

        candidate_lags = [0, best_pos_lag, best_neg_lag]
        for lag in candidate_lags:
            if lag >= 0:
                ov = min(rec_i16.size, src_a_i16.size - lag)
                if ov <= 0:
                    continue
                x = rec_i16[:ov].astype(np.float64)
                y = src_a_i16[lag : lag + ov].astype(np.float64)
            else:
                ov = min(rec_i16.size + lag, src_a_i16.size)
                if ov <= 0:
                    continue
                x = rec_i16[-lag : -lag + ov].astype(np.float64)
                y = src_a_i16[:ov].astype(np.float64)
            denom = float(np.linalg.norm(x) * np.linalg.norm(y))
            c = float(np.dot(x, y) / denom) if denom > 1e-12 else 0.0
            if c > best_corr:
                best_corr = c
                best_lag = lag

    if best_lag >= 0:
        overlap = min(rec_i16.size, src_a_i16.size - best_lag)
        rec_aligned = rec_i16[:overlap]
        a_aligned = src_a_i16[best_lag : best_lag + overlap]
    else:
        overlap = min(rec_i16.size + best_lag, src_a_i16.size)
        rec_aligned = rec_i16[-best_lag : -best_lag + overlap]
        a_aligned = src_a_i16[:overlap]

    rec_f = rec_aligned.astype(np.float64) / 32768.0
    a_f = a_aligned.astype(np.float64) / 32768.0
    residual_f = rec_f - a_f

    rec_rms = float(np.sqrt(np.mean(rec_f * rec_f))) if rec_f.size else 0.0
    a_rms = float(np.sqrt(np.mean(a_f * a_f))) if a_f.size else 0.0
    residual_rms = float(np.sqrt(np.mean(residual_f * residual_f))) if residual_f.size else 0.0
    residual_rms_ratio = residual_rms / max(a_rms, 1e-12)

    rec_c = rec_f - np.mean(rec_f)
    a_c = a_f - np.mean(a_f)
    denom_a = float(np.linalg.norm(rec_c) * np.linalg.norm(a_c))
    pearson_a = float(np.dot(rec_c, a_c) / denom_a) if denom_a > 1e-12 else 0.0

    exact_match_ratio = float(np.mean(rec_aligned == a_aligned)) if overlap > 0 else 0.0
    max_abs_diff = int(np.max(np.abs(rec_aligned.astype(np.int32) - a_aligned.astype(np.int32)))) if overlap > 0 else 0
    snr_db = float("inf") if residual_rms == 0.0 else float(20.0 * math.log10(max(a_rms, 1e-12) / residual_rms))

    # Compare against Source B (using a speech-active 3s slice of B and full B)
    b_f = src_b_i16.astype(np.float64) / 32768.0
    max_xcorr_rec_vs_b = _max_sliding_norm_xcorr(rec_f, b_f)
    max_xcorr_res_vs_b = 0.0 if residual_rms < 1e-9 else _max_sliding_norm_xcorr(residual_f, b_f)

    # Also verify fixtures A and B themselves are distinct
    a_full_f = src_a_i16.astype(np.float64) / 32768.0
    max_xcorr_a_vs_b = _max_sliding_norm_xcorr(a_full_f, b_f)

    pcm_matches_a_no_mix = (
        overlap >= int(20.0 * SAMPLE_RATE)
        and pearson_a >= 0.999
        and residual_rms_ratio <= 0.01
        and max_xcorr_res_vs_b <= 0.05
        and max_xcorr_rec_vs_b <= 0.15
    )

    return {
        "passed": pcm_matches_a_no_mix,
        "recorded_meta": rec_meta,
        "source_a_meta": src_a_meta,
        "source_b_meta": src_b_meta,
        "best_lag_samples": int(best_lag),
        "best_lag_ms": round(best_lag * 1000.0 / SAMPLE_RATE, 3),
        "aligned_overlap_samples": int(overlap),
        "aligned_overlap_sec": round(overlap / SAMPLE_RATE, 3),
        "pearson_corr_recorded_vs_a": round(pearson_a, 6),
        "exact_sample_match_ratio": round(exact_match_ratio, 6),
        "max_abs_sample_diff_int16": max_abs_diff,
        "recorded_rms": round(rec_rms, 6),
        "source_a_rms": round(a_rms, 6),
        "residual_rms": round(residual_rms, 8),
        "residual_rms_ratio": round(residual_rms_ratio, 8),
        "snr_db": "inf" if math.isinf(snr_db) else round(snr_db, 2),
        "max_sliding_xcorr_recorded_vs_b": round(max_xcorr_rec_vs_b, 6),
        "max_sliding_xcorr_residual_vs_b": round(max_xcorr_res_vs_b, 6),
        "fixture_a_vs_b_max_xcorr": round(max_xcorr_a_vs_b, 6),
    }


# ---------------------------------------------------------------------------
# Process & Server Utilities
# ---------------------------------------------------------------------------
def wait_server_ready(base_url: str, timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        while time.monotonic() < deadline:
            try:
                r = client.get(f"{base_url}/api/health")
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
            time.sleep(0.25)
    raise RuntimeError(f"QA TingBiao server did not become ready within {timeout}s")


def terminate_subprocess_group(proc: subprocess.Popen[Any] | None, grace_sec: float = 5.0) -> dict[str, Any]:
    if proc is None:
        return {"exited": True, "pid": None, "returncode": None}
    pid = proc.pid
    if proc.poll() is None:
        try:
            pgid = os.getpgid(pid)
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=grace_sec)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass
    return {
        "exited": proc.poll() is not None,
        "pid": pid,
        "returncode": proc.returncode,
    }


def list_ffmpeg_children(parent_pid: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        parent = psutil.Process(parent_pid)
        for child in parent.children(recursive=True):
            try:
                name = (child.name() or "").lower()
                cmdline = child.cmdline()
                if "ffmpeg" in name or any("ffmpeg" in str(x).lower() for x in cmdline[:1]):
                    out.append(
                        {
                            "pid": child.pid,
                            "name": child.name(),
                            "status": child.status(),
                            "cmdline": cmdline,
                        }
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return out


def _find_local_chrome_for_testing(
    *,
    explicit_path: Path | None = None,
    default_path: Path = DEFAULT_CHROME_FOR_TESTING,
) -> Path | None:
    """Locate pre-installed local Chrome for Testing executable without downloading anything."""
    if explicit_path is not None:
        candidate = explicit_path.expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(
                "指定的本机 Chrome for Testing 可执行文件不存在（本脚本禁止自动下载）"
            )
        return candidate
    if default_path.is_file():
        return default_path
    env_browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
    if env_browsers:
        env_candidate = (
            Path(env_browsers).expanduser()
            / "chromium-1208/chrome-mac-arm64"
            / "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
        )
        if env_candidate.is_file():
            return env_candidate
    return None


def resolve_isolation_browser_launch(
    *,
    browser_choice: str = BROWSER_CHOICE_CFT,
    chrome_path: Path | None = None,
    default_cft_path: Path = DEFAULT_CHROME_FOR_TESTING,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve E11 Playwright launch kwargs and path-free browser metadata.

    - Default (`chrome-for-testing`): prefers the same local Chrome for Testing binary
      as E15 (Playwright bundled Mac Chromium 1208), falling back to `channel="chrome"`
      if absent. Never downloads anything.
    - Optional (`chrome`): explicitly selects installed stable Chrome via `channel="chrome"`
      for comparison.
    - Metadata intentionally never records any absolute filesystem paths.
    """
    if browser_choice not in {BROWSER_CHOICE_CFT, BROWSER_CHOICE_CHROME}:
        raise ValueError(f"Unsupported browser choice: {browser_choice!r}")
    if browser_choice == BROWSER_CHOICE_CHROME and chrome_path is not None:
        raise ValueError("--chrome-path 不能与 --browser chrome 同时使用")

    if browser_choice == BROWSER_CHOICE_CHROME:
        return (
            {"channel": "chrome"},
            {
                "requested_browser": BROWSER_CHOICE_CHROME,
                "selected_channel": "chrome",
                "launch_mode": "channel",
                "browser_brand": "Google Chrome",
                "fallback_used": False,
                "fallback_reason": None,
                "custom_executable_override": False,
            },
        )

    cft_exe = _find_local_chrome_for_testing(
        explicit_path=chrome_path,
        default_path=default_cft_path,
    )
    if cft_exe is not None:
        return (
            {"executable_path": str(cft_exe)},
            {
                "requested_browser": BROWSER_CHOICE_CFT,
                "selected_channel": "chrome-for-testing",
                "launch_mode": "executable_path",
                "browser_brand": cft_exe.name,
                "fallback_used": False,
                "fallback_reason": None,
                "custom_executable_override": chrome_path is not None,
            },
        )

    return (
        {"channel": "chrome"},
        {
            "requested_browser": BROWSER_CHOICE_CFT,
            "selected_channel": "chrome",
            "launch_mode": "channel",
            "browser_brand": "Google Chrome",
            "fallback_used": True,
            "fallback_reason": "local_chrome_for_testing_not_found",
            "custom_executable_override": False,
        },
    )


def summarize_browser_teardown_for_report(raw_teardown: dict[str, Any]) -> dict[str, Any]:
    """Attach explicit cleanup-degradation fields and strip absolute paths from browser teardown."""
    bt = dict(raw_teardown or {})
    cleanup_proven = bool(bt.get("cleanup_proven", False))
    timeout_triggered = bool(bt.get("timeout_triggered", False))
    forced_cleanup_used = bool(bt.get("forced_cleanup_used", False))
    cleanup_degraded = bool((not cleanup_proven) or timeout_triggered or forced_cleanup_used)

    if not cleanup_proven:
        cleanup_status = "failed_unproven"
    elif cleanup_degraded:
        cleanup_status = "degraded_proven"
    else:
        cleanup_status = "clean"

    degradation_reasons: list[str] = []
    for ev in bt.get("timeout_events") or []:
        stage = ev.get("stage", "unknown")
        label = ev.get("label", "unknown")
        elapsed = ev.get("elapsed_sec")
        extra = ""
        if ev.get("chrome_already_exited_at_timeout") is True:
            extra = ", chrome_already_exited=True"
        degradation_reasons.append(f"timeout:{stage}:{label}({elapsed}s{extra})")
    for act in bt.get("forced_terminations") or []:
        sig = act.get("signal")
        if sig in {"SIGTERM", "SIGKILL", "REFUSED"}:
            degradation_reasons.append(
                f"forced:{act.get('role', 'proc')}:{act.get('label', 'unknown')}:{sig}(pid={act.get('pid')})"
            )
    for reason in bt.get("unproven_reasons") or []:
        degradation_reasons.append(f"unproven:{reason}")

    # Strip absolute paths from per-browser profile fields (keep only temp profile basename)
    sanitized_browsers: list[dict[str, Any]] = []
    for item in bt.get("browsers") or []:
        entry = dict(item)
        for key in ("expected_user_data_dir", "resolved_user_data_dir"):
            val = entry.pop(key, None)
            if isinstance(val, str) and val.strip():
                entry[f"{key}_name"] = Path(val).name
        sanitized_browsers.append(entry)
    bt["browsers"] = sanitized_browsers

    bt["cleanup_degraded"] = cleanup_degraded
    bt["cleanup_status"] = cleanup_status
    bt["degradation_reasons"] = degradation_reasons
    if cleanup_degraded and cleanup_proven:
        orig_summary = str(bt.get("diagnostic_summary") or "").strip()
        if "清理降级" not in orig_summary:
            bt["diagnostic_summary"] = f"清理降级（已证实清理完成）：{orig_summary}" if orig_summary else (
                f"清理降级（已证实清理完成）：{'; '.join(degradation_reasons)}"
            )
    return bt


# ---------------------------------------------------------------------------
# Main End-to-End Isolation Verification Orchestrator
# ---------------------------------------------------------------------------
def run_isolation_verification(
    *,
    fixtures_dir: Path,
    report_json_path: Path,
    report_md_path: Path,
    reuse_fixtures: bool = False,
    browser_choice: str = BROWSER_CHOICE_CFT,
    chrome_path: Path | None = None,
) -> dict[str, Any]:
    from scripts.qa_playwright_teardown import (
        IsolatedPlaywrightSession,
        run_playwright_call_with_timeout,
    )

    browser_launch_kwargs, browser_runtime = resolve_isolation_browser_launch(
        browser_choice=browser_choice,
        chrome_path=chrome_path,
    )
    browser_runtime["browser_b_version"] = None
    browser_runtime["browser_ui_version"] = None
    browser_runtime["browser_user_agent"] = None

    run_started_utc = datetime.now(timezone.utc).isoformat()
    run_t0 = time.monotonic()

    # 1. Generate (or reuse) Mandarin TTS fixtures A & B via macOS `say -v Tingting`
    wav_a_path = fixtures_dir / "isolation_source_a.wav"
    manifest_a_path = fixtures_dir / "isolation_source_a.json"
    wav_b_path = fixtures_dir / "isolation_source_b.wav"
    manifest_b_path = fixtures_dir / "isolation_source_b.json"

    if reuse_fixtures and wav_a_path.is_file() and manifest_a_path.is_file() and wav_b_path.is_file() and manifest_b_path.is_file():
        manifest_a = json.loads(manifest_a_path.read_text(encoding="utf-8"))
        manifest_b = json.loads(manifest_b_path.read_text(encoding="utf-8"))
    else:
        wav_a_path, manifest_a_path, manifest_a = generate_speech_fixture(
            fixtures_dir, "isolation_source_a", SOURCE_A_SCRIPT
        )
        wav_b_path, manifest_b_path, manifest_b = generate_speech_fixture(
            fixtures_dir, "isolation_source_b", SOURCE_B_SCRIPT
        )

    pcm_a, _ = load_wav_16k_mono_int16(wav_a_path)

    # 2. Pre-verify Control Source B can be recognized by TingBiao's REAL local ASR model
    b_preverify = preverify_source_b_with_real_asr(wav_b_path)
    if not b_preverify["passed"]:
        raise RuntimeError(
            f"对照源 B 未能被真实本地 ASR 模型稳定识别（hits={b_preverify['keyword_hit_counts']}, "
            f"transcript={b_preverify['full_transcript']!r}），终止隔离测试以避免假阴性。"
        )

    # 3. Read-only snapshot of macOS audio settings BEFORE test (never modified!)
    macos_audio_before = read_macos_volume_settings_readonly()

    # 4. Start isolated local loopback servers (Source A HTTP stream, Source B media player, Feishu stand-in)
    stream_a_server = LocalLiveAudioStreamServer(pcm_a, chunk_ms=100)
    media_b_server = LocalBrowserMediaServer(wav_b_path)
    feishu_secret = f"iso_secret_{uuid.uuid4().hex[:12]}"
    feishu_path = f"/open-apis/bot/v2/hook/iso_{uuid.uuid4().hex[:12]}"
    feishu_standin = LocalFeishuStandIn(expected_path=feishu_path, secret=feishu_secret)

    qa_proc: subprocess.Popen[Any] | None = None
    observed_ffmpeg_pids: set[int] = set()
    observed_ffmpeg_cmdlines: list[list[str]] = []

    with tempfile.TemporaryDirectory(prefix="tingbiao_isolation_data_") as tmp_data_str:
        tmp_data_dir = Path(tmp_data_str).resolve()
        stream_a_url = stream_a_server.start()
        player_b_url = media_b_server.start()
        feishu_webhook_url = feishu_standin.start()
        qa_port = find_free_port()
        qa_base_url = f"http://127.0.0.1:{qa_port}"

        env = os.environ.copy()
        env["TINGBIAO_DATA_DIR"] = str(tmp_data_dir)
        env["TINGBIAO_MODELS_DIR"] = str((PROJECT_ROOT / "models").resolve())
        env["TINGBIAO_PORT"] = str(qa_port)
        env["TINGBIAO_TEST_WEBHOOK_ALLOWLIST"] = "127.0.0.1"
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"

        pw_session: IsolatedPlaywrightSession | None = None
        browser_teardown: dict[str, Any] = {}
        qa_stderr_path = tmp_data_dir / "qa_server.stderr.log"
        qa_stderr_file = qa_stderr_path.open("wb")

        try:
            qa_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--qa-server",
                    "--port",
                    str(qa_port),
                    "--data-dir",
                    str(tmp_data_dir),
                    "--models-dir",
                    str((PROJECT_ROOT / "models").resolve()),
                    "--mock-room-id",
                    TEST_ROOM_ID,
                    "--mock-stream-url",
                    stream_a_url,
                ],
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=qa_stderr_file,
                start_new_session=True,
            )

            health_init = wait_server_ready(qa_base_url, timeout=30.0)
            if not health_init.get("asr", {}).get("ready"):
                raise RuntimeError(f"QA server ASR not ready: {health_init}")

            with httpx.Client(base_url=qa_base_url, timeout=15.0, trust_env=False) as client:
                # 4a. Confirm arbitrary URLs are STILL rejected (no arbitrary URL endpoint in product)
                r_bad_resolve = client.post(
                    "/api/sources/bilibili/resolve",
                    json={"input": stream_a_url},
                )
                r_bad_start = client.post(
                    "/api/sessions/bilibili/start",
                    json={"input": "https://example.com/live.flv"},
                )
                arbitrary_url_guard = {
                    "passed": r_bad_resolve.status_code == 400 and r_bad_start.status_code == 400,
                    "resolve_local_stream_url_status": r_bad_resolve.status_code,
                    "start_arbitrary_https_status": r_bad_start.status_code,
                }

                # 4b. Configure local Feishu webhook stand-in (test-only loopback allowlist)
                r_fcfg = client.put(
                    "/api/feishu/config",
                    json={
                        "webhook_url": feishu_webhook_url,
                        "secret": feishu_secret,
                        "cooldown_sec": 60,
                    },
                )
                r_fcfg.raise_for_status()

                # 4c. Configure BOTH Source A target keywords and Source B control keywords (all notify=True)
                configured_keywords: list[dict[str, Any]] = []
                for term in (*SOURCE_A_KEYWORDS, *SOURCE_B_KEYWORDS):
                    rk = client.post(
                        "/api/keywords",
                        json={"term": term, "notify": True, "enabled": True},
                    )
                    rk.raise_for_status()
                    configured_keywords.append(rk.json()["keyword"])

                # 5. Launch two separate temporary headless Chrome instances (B player vs TingBiao UI)
                pw_session = IsolatedPlaywrightSession(session_name="e11_isolation")
                with pw_session:
                    p = pw_session.playwright
                    chrome_b_args = [
                        "--mute-audio",
                        "--autoplay-policy=no-user-gesture-required",
                        "--no-first-run",
                        "--no-default-browser-check",
                    ]
                    chrome_ui_args = [
                        "--mute-audio",
                        "--no-first-run",
                        "--no-default-browser-check",
                    ]

                    before_b_pids = pw_session.snapshot_driver_descendants()
                    browser_b = p.chromium.launch(
                        headless=True,
                        args=chrome_b_args,
                        **browser_launch_kwargs,
                    )
                    browser_runtime["browser_b_version"] = str(getattr(browser_b, "version", "") or "")
                    pw_session.track_browser(
                        "browser_b",
                        browser_b,
                        before_pids=before_b_pids,
                        kind="browser",
                    )
                    ctx_b = browser_b.new_context()
                    page_b = ctx_b.new_page()
                    browser_runtime["browser_user_agent"] = str(
                        page_b.evaluate("() => navigator.userAgent") or ""
                    )
                    pw_session.register_pre_close_hook(
                        "stop_source_b_playback",
                        lambda: run_playwright_call_with_timeout(
                            page_b,
                            "evaluate",
                            "() => window.__stopPlayback()",
                            timeout_sec=pw_session.timeouts.hook_sec,
                        ),
                    )
                    page_b.goto(player_b_url, wait_until="load")
                    start_b_res = page_b.evaluate("() => window.__startPlayback()")
                    if not start_b_res or not start_b_res.get("ok"):
                        raise RuntimeError(f"独立无头 Chrome 启动对照源 B 播放失败: {start_b_res}")

                    # Verify B is genuinely playing & decoding audio before starting A
                    time.sleep(1.5)
                    b_stats_before_a = page_b.evaluate("() => window.__bPlayerStats()")
                    if b_stats_before_a["paused"] or b_stats_before_a["totalPlayedSec"] < 0.8:
                        raise RuntimeError(f"对照源 B 播放进度未正常推进: {b_stats_before_a}")

                    # Open TingBiao workbench in a SEPARATE headless Chrome browser
                    before_ui_pids = pw_session.snapshot_driver_descendants()
                    browser_ui = p.chromium.launch(
                        headless=True,
                        args=chrome_ui_args,
                        **browser_launch_kwargs,
                    )
                    browser_runtime["browser_ui_version"] = str(getattr(browser_ui, "version", "") or "")
                    pw_session.track_browser(
                        "browser_ui",
                        browser_ui,
                        before_pids=before_ui_pids,
                        kind="browser",
                    )
                    ctx_ui_1 = browser_ui.new_context(viewport={"width": 1280, "height": 800})
                    page_ui_1 = ctx_ui_1.new_page()
                    page_ui_1.goto(qa_base_url, wait_until="networkidle")
                    page_ui_1.wait_for_selector("#bili-input")

                    # Resolve & start Source A through the real workbench UI -> real Bilibili direct endpoints
                    page_ui_1.fill("#bili-input", TEST_ROOM_INPUT)
                    page_ui_1.click("#btn-bili-resolve")
                    page_ui_1.wait_for_function(
                        "() => { const el = document.getElementById('bili-room-card'); "
                        "return el && el.textContent && el.textContent.includes('1234567'); }",
                        timeout=10000,
                    )
                    page_ui_1.click("#btn-start-bili")

                    # Wait until live session is actively recording and ffmpeg is spawned
                    session_id: str | None = None
                    deadline = time.monotonic() + 15.0
                    while time.monotonic() < deadline:
                        h = client.get("/api/health").json()
                        live = h.get("live") or {}
                        if live.get("active") and live.get("status") == "recording" and live.get("duration_ms", 0) >= 500:
                            session_id = str(live["session_id"])
                            break
                        time.sleep(0.2)
                    if not session_id:
                        raise RuntimeError("目标房间 A 未能通过真实直连进入 recording 状态")

                    # Inspect real ffmpeg child process of QA server
                    ffmpeg_procs = list_ffmpeg_children(qa_proc.pid)
                    for fp in ffmpeg_procs:
                        observed_ffmpeg_pids.add(int(fp["pid"]))
                        observed_ffmpeg_cmdlines.append(list(fp["cmdline"]))

                    # Phase 1 (Workbench OPEN): wait until duration_ms >= 9500 (covers a_utt_1 & into a_utt_2)
                    p1_deadline = time.monotonic() + 25.0
                    while time.monotonic() < p1_deadline:
                        live = client.get("/api/health").json()["live"]
                        if not live.get("active"):
                            raise RuntimeError(f"Phase 1 会话意外提前结束: {live}")
                        if int(live.get("duration_ms", 0)) >= 9500:
                            break
                        time.sleep(0.3)

                    ui1_audio_state = page_ui_1.evaluate(
                        "() => { const a = document.getElementById('audio-el'); "
                        "return { paused: a ? a.paused : true, currentTime: a ? a.currentTime : 0, src: a ? a.currentSrc : '' }; }"
                    )
                    live_before_close = client.get("/api/health").json()["live"]
                    detail_before_close = client.get(f"/api/sessions/{session_id}").json()
                    b_stats_before_close = page_b.evaluate("() => window.__bPlayerStats()")

                    # Phase 2 (Workbench CLOSED): close workbench page & context completely while A & B run
                    page_ui_1.close()
                    ctx_ui_1.close()
                    workbench_closed_mono = time.monotonic()

                    closed_samples: list[dict[str, Any]] = []
                    p2_deadline = time.monotonic() + 30.0
                    while time.monotonic() < p2_deadline:
                        live = client.get("/api/health").json()["live"]
                        b_now = page_b.evaluate("() => window.__bPlayerStats()")
                        closed_samples.append(
                            {
                                "elapsed_closed_sec": round(time.monotonic() - workbench_closed_mono, 2),
                                "a_active": bool(live.get("active")),
                                "a_status": live.get("status"),
                                "a_duration_ms": int(live.get("duration_ms", 0)),
                                "b_paused": bool(b_now["paused"]),
                                "b_total_played_sec": b_now["totalPlayedSec"],
                                "b_loop_count": b_now["loopCount"],
                            }
                        )
                        if not live.get("active"):
                            raise RuntimeError(f"关闭工作台后会话 A 意外中断: {live}")
                        if int(live.get("duration_ms", 0)) >= 23500:
                            break
                        time.sleep(1.2)

                    live_end_of_closed = client.get("/api/health").json()["live"]
                    detail_end_of_closed = client.get(f"/api/sessions/{session_id}").json()
                    b_stats_end_of_closed = page_b.evaluate("() => window.__bPlayerStats()")

                    # Phase 3 (Workbench REOPENED): reopen workbench in a brand-new context
                    ctx_ui_2 = browser_ui.new_context(viewport={"width": 1280, "height": 800})
                    page_ui_2 = ctx_ui_2.new_page()
                    page_ui_2.goto(qa_base_url, wait_until="networkidle")
                    page_ui_2.wait_for_function(
                        "() => { const st = document.getElementById('session-state-text'); "
                        "const btn = document.getElementById('btn-stop-live'); "
                        "return st && st.textContent && st.textContent.includes('收听中') "
                        "&& btn && !btn.classList.contains('hidden'); }",
                        timeout=10000,
                    )
                    reopened_state_text = page_ui_2.locator("#session-state-text").inner_text()
                    reopened_timer_initial = page_ui_2.locator("#session-timer").inner_text()
                    live_right_after_reopen = client.get("/api/health").json()["live"]

                    # Continue recording while reopened until duration_ms >= 31500 (covers a_utt_5!)
                    p3_deadline = time.monotonic() + 25.0
                    while time.monotonic() < p3_deadline:
                        live = client.get("/api/health").json()["live"]
                        if not live.get("active"):
                            raise RuntimeError(f"重开工作台后会话 A 意外提前结束: {live}")
                        if int(live.get("duration_ms", 0)) >= 31500:
                            break
                        time.sleep(0.3)

                    reopened_timer_before_stop = page_ui_2.locator("#session-timer").inner_text()
                    ui2_audio_state = page_ui_2.evaluate(
                        "() => { const a = document.getElementById('audio-el'); "
                        "return { paused: a ? a.paused : true, currentTime: a ? a.currentTime : 0, src: a ? a.currentSrc : '' }; }"
                    )
                    live_before_stop = client.get("/api/health").json()["live"]
                    b_stats_before_stop = page_b.evaluate("() => window.__bPlayerStats()")

                    # Stop session via the reopened workbench Stop button
                    page_ui_2.click("#btn-stop-live")

                    stop_deadline = time.monotonic() + 20.0
                    final_detail: dict[str, Any] | None = None
                    while time.monotonic() < stop_deadline:
                        h = client.get("/api/health").json()
                        if not (h.get("live") or {}).get("active"):
                            det = client.get(f"/api/sessions/{session_id}").json()
                            if det["session"]["status"] == "completed":
                                final_detail = det
                                break
                        time.sleep(0.25)
                    if final_detail is None:
                        raise RuntimeError("点击停止后会话未在预期时间内完成收尾")

                    # Wait briefly for any async Feishu delivery to complete
                    time.sleep(1.5)
                    final_detail = client.get(f"/api/sessions/{session_id}").json()
                    notifications_db = client.get(
                        "/api/notifications", params={"session_id": session_id}
                    ).json()["notifications"]
                    feishu_received = feishu_standin.snapshot()
                    b_stats_after_stop = page_b.evaluate("() => window.__bPlayerStats()")

                    # Check zero remaining ffmpeg processes under QA server after stop
                    ffmpeg_after_stop = list_ffmpeg_children(qa_proc.pid)

                    # Export WAV with embedded RIFF cue markers and inspect independently
                    export_wav_resp = client.get(f"/api/sessions/{session_id}/export/wav")
                    export_wav_resp.raise_for_status()
                    exported_wav_path = tmp_data_dir / f"{session_id}_exported.wav"
                    exported_wav_path.write_bytes(export_wav_resp.content)
                    exported_wav_cues = independent_parse_riff_cue_markers(exported_wav_path)

                    # Copy recorded WAV path (still inside tmp_data_dir) for forensic PCM comparison
                    recorded_wav_path = tmp_data_dir / "recordings" / f"{session_id}.wav"
                    pcm_comparison = compare_recorded_pcm_with_sources(
                        recorded_wav=recorded_wav_path,
                        source_a_wav=wav_a_path,
                        source_b_wav=wav_b_path,
                    )

                    # Teardown of temporary pages, contexts, both isolated browsers, and Playwright driver
                    # runs automatically on `with pw_session:` exit with bounded timeouts and identity checks.
                browser_teardown = pw_session.teardown_report()
        finally:
            if pw_session is not None and not browser_teardown:
                browser_teardown = pw_session.teardown_report()
                if not browser_teardown.get("cleanup_proven", False):
                    print(
                        f"[FAIL] E11 异常退出时隔离浏览器/驱动收尾未证实清理：{browser_teardown.get('diagnostic_summary')}",
                        file=sys.stderr,
                    )
            stream_a_server.stop()
            media_b_server.stop()
            feishu_standin.stop()
            qa_exit_info = terminate_subprocess_group(qa_proc, grace_sec=5.0)
            qa_stderr_file.close()

    # Check all observed ffmpeg PIDs & QA server PID are completely gone
    ffmpeg_still_alive = [pid for pid in observed_ffmpeg_pids if psutil.pid_exists(pid)]
    qa_still_alive = bool(qa_exit_info["pid"] and psutil.pid_exists(qa_exit_info["pid"]))
    macos_audio_after = read_macos_volume_settings_readonly()

    # ------------------------------------------------------------------
    # 6. Evaluate All Assertions (Zero B Leakage, A Normal, Lifecycle, PCM, Boundary)
    # ------------------------------------------------------------------
    segments = final_detail["segments"]
    hits = final_detail["hits"]
    full_transcript = " ".join(s["text"] for s in segments)

    # B-leakage checks across markers (DB + exported WAV cues), transcript text, and Feishu alerts
    b_hits_in_db = [h for h in hits if h["keyword_term"] in SOURCE_B_KEYWORDS]
    b_markers_in_wav = [
        m for m in exported_wav_cues["markers"] if any(w in m.get("label", "") for w in SOURCE_B_EXTENDED_WORDS)
    ]
    b_words_in_transcript = {w: full_transcript.count(w) for w in SOURCE_B_EXTENDED_WORDS}
    b_feishu_in_db = [
        n
        for n in notifications_db
        if any(w in (n.get("keywords") or []) for w in SOURCE_B_KEYWORDS)
        or any(w in (n.get("snippet") or "") for w in SOURCE_B_EXTENDED_WORDS)
    ]
    b_feishu_received = [
        r for r in feishu_received if any(w in (r.get("text") or "") for w in SOURCE_B_EXTENDED_WORDS)
    ]
    b_zero_leakage = {
        "passed": (
            len(b_hits_in_db) == 0
            and len(b_markers_in_wav) == 0
            and sum(b_words_in_transcript.values()) == 0
            and len(b_feishu_in_db) == 0
            and len(b_feishu_received) == 0
        ),
        "b_hit_markers_db_count": len(b_hits_in_db),
        "b_hit_markers_wav_count": len(b_markers_in_wav),
        "b_transcript_word_counts": b_words_in_transcript,
        "b_transcript_total_occurrences": sum(b_words_in_transcript.values()),
        "b_feishu_notifications_db_count": len(b_feishu_in_db),
        "b_feishu_standin_received_count": len(b_feishu_received),
    }

    # Source A completeness checks
    a_hit_counts = {
        term: sum(1 for h in hits if h["keyword_term"] == term) for term in SOURCE_A_KEYWORDS
    }
    a_feishu_sent_db = [n for n in notifications_db if n.get("status") == "sent"]
    a_feishu_valid_received = [r for r in feishu_received if r.get("signature_valid")]
    a_feishu_terms_received = {
        term: sum(1 for r in a_feishu_valid_received if term in (r.get("text") or ""))
        for term in SOURCE_A_KEYWORDS
    }
    a_feishu_has_room_url = all(
        f"https://live.bilibili.com/{TEST_ROOM_ID}" in (r.get("text") or "")
        for r in a_feishu_valid_received
    ) and len(a_feishu_valid_received) >= 1

    # Segments/hits across lifecycle phases
    dur_before_close = int(live_before_close["duration_ms"])
    dur_end_closed = int(live_end_of_closed["duration_ms"])
    dur_after_reopen = int(live_right_after_reopen["duration_ms"])
    dur_before_stop = int(live_before_stop["duration_ms"])
    final_duration_ms = int(final_detail["session"]["duration_ms"])

    segs_before_close = len(detail_before_close["segments"])
    segs_end_closed = len(detail_end_of_closed["segments"])
    segs_final = len(segments)
    hits_before_close = len(detail_before_close["hits"])
    hits_end_closed = len(detail_end_of_closed["hits"])
    hits_final = len(hits)

    # Check ffmpeg command line used audio-only HTTP pull (never microphone/avfoundation)
    ffmpeg_audio_only_ok = (
        len(observed_ffmpeg_cmdlines) >= 1
        and all(
            "-vn" in cmd
            and "-f" in cmd
            and "s16le" in cmd
            and "pipe:1" in cmd
            and "avfoundation" not in " ".join(cmd).lower()
            and stream_a_url in cmd
            for cmd in observed_ffmpeg_cmdlines
        )
    )

    # Workbench lifecycle assertions
    workbench_lifecycle_ok = (
        dur_before_close >= 9000
        and (dur_end_closed - dur_before_close) >= 10000
        and dur_after_reopen >= dur_end_closed
        and (dur_before_stop - dur_after_reopen) >= 5000
        and final_duration_ms >= dur_before_stop
        and segs_end_closed > segs_before_close
        and segs_final > segs_end_closed
        and ("收听中" in reopened_state_text)
        and ui1_audio_state["paused"] is True
        and ui2_audio_state["paused"] is True
        and ui1_audio_state["currentTime"] == 0
        and ui2_audio_state["currentTime"] == 0
    )

    # Source B continuous playback progress assertions
    b_played_during_a = round(b_stats_before_stop["totalPlayedSec"] - b_stats_before_a["totalPlayedSec"], 3)
    b_playback_ok = (
        b_stats_before_a["paused"] is False
        and b_stats_before_close["paused"] is False
        and b_stats_end_of_closed["paused"] is False
        and b_stats_before_stop["paused"] is False
        and b_stats_after_stop["paused"] is False
        and b_stats_before_stop["audioCtxState"] == "running"
        and b_played_during_a >= 20.0
        and b_stats_before_stop["loopCount"] >= 1
        and b_stats_before_stop["maxRms"] >= 0.01
        and b_stats_before_stop["nonZeroRmsSamples"] >= 50
    )

    # Source A completeness assertions
    source_a_ok = (
        final_detail["session"]["status"] == "completed"
        and final_detail["session"]["source_type"] == "bilibili"
        and final_detail["session"]["room_id"] == TEST_ROOM_ID
        and all(a_hit_counts[t] >= 2 for t in SOURCE_A_KEYWORDS)
        and all(a_feishu_terms_received[t] >= 1 for t in SOURCE_A_KEYWORDS)
        and len(a_feishu_valid_received) == len(feishu_received)
        and len(a_feishu_valid_received) >= 2
        and a_feishu_has_room_url
        and exported_wav_cues["valid_riff"] is True
        and exported_wav_cues["marker_count"] == len(hits)
    )

    # System audio unchanged assertion (if readable)
    macos_audio_unchanged = (
        (not macos_audio_before.get("readable") or not macos_audio_after.get("readable"))
        or (
            macos_audio_before.get("output_volume") == macos_audio_after.get("output_volume")
            and macos_audio_before.get("output_muted") == macos_audio_after.get("output_muted")
        )
    )

    # Process cleanup assertion (including verifiable isolated browser + Playwright driver teardown)
    browser_teardown_report = summarize_browser_teardown_for_report(browser_teardown)
    browser_teardown_ok = bool(browser_teardown_report.get("cleanup_proven", False))
    cleanup_ok = (
        len(ffmpeg_after_stop) == 0
        and len(ffmpeg_still_alive) == 0
        and qa_exit_info["exited"] is True
        and not qa_still_alive
        and browser_teardown_ok
    )

    checks = {
        "source_b_standalone_asr_recognized": b_preverify["passed"],
        "arbitrary_url_rejected": arbitrary_url_guard["passed"],
        "ffmpeg_real_audio_only_direct_pull": ffmpeg_audio_only_ok,
        "source_b_headless_chrome_playback_progress": b_playback_ok,
        "workbench_close_reopen_continuous_recording_and_silent_ui": workbench_lifecycle_ok,
        "pcm_matches_source_a_no_mixing": pcm_comparison["passed"],
        "source_b_zero_markers_transcript_and_feishu": b_zero_leakage["passed"],
        "source_a_asr_keywords_feishu_and_export_normal": source_a_ok,
        "macos_system_audio_unchanged": macos_audio_unchanged,
        "all_temp_processes_exited_cleanly": cleanup_ok,
    }
    overall_passed = all(checks.values())

    repro_cmd = ".venv/bin/python scripts/verify_isolation.py"
    if browser_choice == BROWSER_CHOICE_CHROME:
        repro_cmd += " --browser chrome"
    elif chrome_path is not None:
        repro_cmd += " --chrome-path <local_chrome_for_testing_executable>"

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "test_name": "tingbiao_background_silent_isolation_e11",
        "started_utc": run_started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_sec": round(time.monotonic() - run_t0, 2),
        "passed": overall_passed,
        "repro_command": repro_cmd,
        "browser_runtime": browser_runtime,
        "checks": checks,
        "audio_output_boundary": {
            "real_speaker_audio_output": False,
            "test_browser_b_audio_mode": "isolated_headless_chrome_with_--mute-audio",
            "test_browser_ui_audio_mode": "isolated_headless_chrome_with_--mute-audio",
            "virtual_audio_device_used": False,
            "system_mute_or_volume_modified": False,
            "user_real_chrome_profile_touched": False,
            "external_network_traffic": False,
            "macos_volume_snapshot_before": macos_audio_before,
            "macos_volume_snapshot_after": macos_audio_after,
            "boundary_statement": (
                "本次自动化实测未向物理扬声器/耳机输出可闻声音，也未安装或切换虚拟音频设备、未更改 macOS 系统静音或音量、"
                "未触碰用户真实 Chrome 配置或任何真实音频采集设备。对照源 B 在独立的临时无头 Chrome（--mute-audio + "
                "--autoplay-policy=no-user-gesture-required）内以页内 unmuted <audio loop> + Web Audio AnalyserNode "
                "持续解码推进播放进度；目标源 A 走产品真实的 B 站房间直连与 ffmpeg 仅音频拉流（pipe:1），工作台页面本身"
                "<audio> 始终处于暂停未播放状态。由此证实软件与管线层的完全隔离（不占播放、不采麦克风或系统混音、PCM 与源 A 一致、"
                "B 零串音）；若需在真实扬声器出声条件下复核，同一软件管线因不打开麦克风或系统回环设备同样不存在串音路径。"
            ),
        },
        "fixtures": {
            "source_a": {
                "wav_path": str(wav_a_path.resolve()),
                "manifest_path": str(manifest_a_path.resolve()),
                "duration_ms": manifest_a["total_duration_ms"],
                "target_keywords": list(SOURCE_A_KEYWORDS),
            },
            "source_b": {
                "wav_path": str(wav_b_path.resolve()),
                "manifest_path": str(manifest_b_path.resolve()),
                "duration_ms": manifest_b["total_duration_ms"],
                "control_keywords": list(SOURCE_B_KEYWORDS),
                "extended_unique_words": list(SOURCE_B_EXTENDED_WORDS),
            },
        },
        "step_b_standalone_asr": b_preverify,
        "arbitrary_url_guard": arbitrary_url_guard,
        "local_http_stream_a": {
            "endpoint_type": "local_loopback_1x_realtime_http_wav",
            "room_input_used": TEST_ROOM_INPUT,
            "requests": stream_a_server.requests,
        },
        "ffmpeg_capture_verification": {
            "passed": ffmpeg_audio_only_ok,
            "observed_pids": sorted(observed_ffmpeg_pids),
            "observed_cmdlines": observed_ffmpeg_cmdlines,
            "remaining_after_stop": ffmpeg_after_stop,
        },
        "source_b_browser_playback": {
            "passed": b_playback_ok,
            "media_audio_http_requests": media_b_server.audio_requests,
            "played_sec_during_a": b_played_during_a,
            "stats_before_a": b_stats_before_a,
            "stats_before_workbench_close": b_stats_before_close,
            "stats_end_of_workbench_closed": b_stats_end_of_closed,
            "stats_before_a_stop": b_stats_before_stop,
            "stats_after_a_stop": b_stats_after_stop,
        },
        "workbench_lifecycle": {
            "passed": workbench_lifecycle_ok,
            "session_id": session_id,
            "duration_before_close_ms": dur_before_close,
            "duration_end_of_closed_ms": dur_end_closed,
            "duration_gained_while_closed_ms": dur_end_closed - dur_before_close,
            "duration_right_after_reopen_ms": dur_after_reopen,
            "duration_before_stop_ms": dur_before_stop,
            "duration_gained_after_reopen_ms": dur_before_stop - dur_after_reopen,
            "final_duration_ms": final_duration_ms,
            "segments_before_close": segs_before_close,
            "segments_end_of_closed": segs_end_closed,
            "segments_final": segs_final,
            "hits_before_close": hits_before_close,
            "hits_end_of_closed": hits_end_closed,
            "hits_final": hits_final,
            "reopened_state_text": reopened_state_text,
            "reopened_timer_initial": reopened_timer_initial,
            "reopened_timer_before_stop": reopened_timer_before_stop,
            "ui_audio_element_before_close": ui1_audio_state,
            "ui_audio_element_after_reopen": ui2_audio_state,
            "closed_window_poll_samples": closed_samples,
        },
        "pcm_comparison": pcm_comparison,
        "source_b_zero_leakage": b_zero_leakage,
        "source_a_results": {
            "passed": source_a_ok,
            "session": final_detail["session"],
            "segment_count": len(segments),
            "segments": segments,
            "hit_count": len(hits),
            "keyword_hit_counts": a_hit_counts,
            "hits": hits,
            "notifications_db": notifications_db,
            "feishu_standin_received_count": len(feishu_received),
            "feishu_standin_valid_count": len(a_feishu_valid_received),
            "feishu_standin_terms_received": a_feishu_terms_received,
            "feishu_standin_has_room_url": a_feishu_has_room_url,
            "feishu_standin_received": feishu_received,
            "exported_wav_cues": exported_wav_cues,
        },
        "process_cleanup": {
            "passed": cleanup_ok,
            "cleanup_degraded": browser_teardown_report["cleanup_degraded"],
            "cleanup_status": browser_teardown_report["cleanup_status"],
            "degradation_reasons": browser_teardown_report["degradation_reasons"],
            "qa_server": qa_exit_info,
            "qa_server_still_alive": qa_still_alive,
            "ffmpeg_still_alive_pids": ffmpeg_still_alive,
            "browser_teardown": browser_teardown_report,
        },
    }

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = render_markdown_report(report, report_json_path)
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text(md, encoding="utf-8")
    return report


def render_markdown_report(report: dict[str, Any], json_path: Path) -> str:
    status_badge = "PASS" if report["passed"] else "FAIL"
    b_pre = report["step_b_standalone_asr"]
    pcm = report["pcm_comparison"]
    wb = report["workbench_lifecycle"]
    bp = report["source_b_browser_playback"]
    leak = report["source_b_zero_leakage"]
    ares = report["source_a_results"]
    bnd = report["audio_output_boundary"]
    cln = report["process_cleanup"]
    br = report.get("browser_runtime") or {}
    bt = cln.get("browser_teardown") or {}
    try:
        json_display = str(json_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        json_display = json_path.name

    lines = [
        f"# 听标后台静默收听与防串音隔离实测报告（E11） — `{status_badge}`",
        "",
        f"- 执行时间（UTC）：`{report['started_utc']}` -> `{report['completed_utc']}`（总耗时 `{report['total_wall_sec']}s`）",
        f"- 可复现命令：`{report['repro_command']}`",
        f"- 选中浏览器通道与版本：channel=`{br.get('selected_channel')}`（requested=`{br.get('requested_browser')}`, fallback=`{br.get('fallback_used')}`, brand=`{br.get('browser_brand')}`），version(B=`{br.get('browser_b_version')}`, UI=`{br.get('browser_ui_version')}`)",
        f"- 浏览器/驱动收尾状态：`{cln.get('cleanup_status')}`（`cleanup_proven={bt.get('cleanup_proven')}`, `cleanup_degraded={cln.get('cleanup_degraded')}`）",
        f"- 机器可读报告：`{json_display}`",
        *(
            [
                "",
                f"> **清理降级提示**：本次收尾触发了有界超时或强制回收（`cleanup_status={cln.get('cleanup_status')}`），详情见第 6 节：`{bt.get('diagnostic_summary', '')}`",
            ]
            if cln.get("cleanup_degraded")
            else []
        ),
        "",
        "## 1. 验收项总览",
        "",
        "| 检查项 | 结果 |",
        "| --- | --- |",
    ]
    for k, v in report["checks"].items():
        lines.append(f"| `{k}` | {'PASS' if v else 'FAIL'} |")

    lines.extend(
        [
            "",
            "## 2. 对照源 B 独立真实模型预检（排除假阴性）",
            "",
            f"- 模型：`{b_pre['model_name']}`（`{b_pre['model_variant']}`）",
            f"- 源 B 时长：`{b_pre['audio_meta']['duration_sec']}s`，分段数：`{b_pre['segment_count']}`",
            f"- 真实识别文本：`{b_pre['full_transcript']}`",
            f"- 关键词命中计数：`{json.dumps(b_pre['keyword_hit_counts'], ensure_ascii=False)}`",
            "",
            "## 3. 并发隔离与工作台关闭/重开生命周期",
            "",
            f"- 房间输入：`{report['local_http_stream_a']['room_input_used']}`（任意 URL 拦截：resolve=`{report['arbitrary_url_guard']['resolve_local_stream_url_status']}`, start=`{report['arbitrary_url_guard']['start_arbitrary_https_status']}`）",
            f"- 关闭工作台前时长：`{wb['duration_before_close_ms']} ms`（分段 `{wb['segments_before_close']}`，命中 `{wb['hits_before_close']}`）",
            f"- 关闭工作台期间持续录制后时长：`{wb['duration_end_of_closed_ms']} ms`（闭页期间增长 `+{wb['duration_gained_while_closed_ms']} ms`，分段增至 `{wb['segments_end_of_closed']}`，命中增至 `{wb['hits_end_of_closed']}`）",
            f"- 重开工作台后识别状态：`{wb['reopened_state_text']}`，初始计时 `{wb['reopened_timer_initial']}` -> 停录前 `{wb['reopened_timer_before_stop']}`（重开后增长 `+{wb['duration_gained_after_reopen_ms']} ms`）",
            f"- 最终完成时长：`{wb['final_duration_ms']} ms`（总分段 `{wb['segments_final']}`，总命中 `{wb['hits_final']}`）",
            f"- 工作台 `<audio>` 状态：关闭前 `paused={wb['ui_audio_element_before_close']['paused']}`，重开后 `paused={wb['ui_audio_element_after_reopen']['paused']}`（不占播放）",
            f"- 独立无头 Chrome 持续播放 B：A 期间累计推进 `{bp['played_sec_during_a']}s`（循环 `{bp['stats_before_a_stop']['loopCount']}` 次，始终 `paused=False`，Web Audio 解码峰值 RMS `{bp['stats_before_a_stop']['maxRms']}`）",
            "",
            "## 4. 真实录音 PCM 与源 A / 源 B 对比（证明无混音）",
            "",
            f"- 对齐重叠时长：`{pcm['aligned_overlap_sec']}s`（滞后偏移 `{pcm['best_lag_samples']}` samples / `{pcm['best_lag_ms']} ms`）",
            f"- 录音 vs 源 A Pearson 相关系数：`{pcm['pearson_corr_recorded_vs_a']}`",
            f"- 逐样本完全一致率：`{pcm['exact_sample_match_ratio']}`，最大样本绝对差：`{pcm['max_abs_sample_diff_int16']}`",
            f"- 残差 RMS 比值：`{pcm['residual_rms_ratio']}`（SNR: `{pcm['snr_db']} dB`）",
            f"- 录音 vs 源 B 最大滑动归一化互相关：`{pcm['max_sliding_xcorr_recorded_vs_b']}`；残差 vs 源 B：`{pcm['max_sliding_xcorr_residual_vs_b']}`",
            "",
            "## 5. B 独有词零泄露与 A 完整结果",
            "",
            f"- B 独有词数据库命中标记数：`{leak['b_hit_markers_db_count']}`",
            f"- B 独有词导出 WAV 内嵌标记数：`{leak['b_hit_markers_wav_count']}`",
            f"- B 独有词转写文本出现次数：`{leak['b_transcript_total_occurrences']}`（明细：`{json.dumps(leak['b_transcript_word_counts'], ensure_ascii=False)}`）",
            f"- B 独有词飞书提醒数：DB=`{leak['b_feishu_notifications_db_count']}`，模拟接收端=`{leak['b_feishu_standin_received_count']}`",
            f"- A 关键词命中计数：`{json.dumps(ares['keyword_hit_counts'], ensure_ascii=False)}`",
            f"- A 模拟飞书收到并验签通过：`{ares['feishu_standin_valid_count']}/{ares['feishu_standin_received_count']}`（各词：`{json.dumps(ares['feishu_standin_terms_received'], ensure_ascii=False)}`，含房间链接=`{ares['feishu_standin_has_room_url']}`）",
            f"- A 导出 WAV RIFF 内嵌标记数：`{ares['exported_wav_cues']['marker_count']}`",
            "",
            "## 6. 音频输出边界与进程清理",
            "",
            f"- 是否向真实物理扬声器输出音频：`{bnd['real_speaker_audio_output']}`（测试浏览器使用 `--mute-audio`）",
            f"- 是否修改系统静音/音量：`{bnd['system_mute_or_volume_modified']}`（前：`{bnd['macos_volume_snapshot_before'].get('raw', 'N/A')}`；后：`{bnd['macos_volume_snapshot_after'].get('raw', 'N/A')}`）",
            f"- 是否触碰真实用户 Chrome 配置或外发网络：`user_profile={bnd['user_real_chrome_profile_touched']}`, `external_net={bnd['external_network_traffic']}`",
            f"- 边界说明：{bnd['boundary_statement']}",
            f"- 临时进程退出：QA 服务已退出=`{cln['qa_server']['exited']}`，残留 ffmpeg=`{len(cln['ffmpeg_still_alive_pids'])}`，隔离浏览器/驱动可证明清理=`{bt.get('cleanup_proven')}`（收尾状态=`{cln.get('cleanup_status')}`，清理降级=`{cln.get('cleanup_degraded')}`，超时触发=`{bt.get('timeout_triggered')}`，强制回收=`{bt.get('forced_cleanup_used')}`）",
            f"- 浏览器/驱动收尾诊断：{bt.get('diagnostic_summary', 'N/A')}",
            *(
                [f"- 清理降级明细：`{json.dumps(cln.get('degradation_reasons') or [], ensure_ascii=False)}`"]
                if cln.get("cleanup_degraded")
                else []
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="听标 E11 后台静默收听与防串音独立隔离实测")
    parser.add_argument("--qa-server", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--data-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--models-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--mock-room-id", default=TEST_ROOM_ID, help=argparse.SUPPRESS)
    parser.add_argument("--mock-stream-url", default="", help=argparse.SUPPRESS)

    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=PROJECT_ROOT / "test_artifacts" / "fixtures",
        help="夹具输出目录（默认 test_artifacts/fixtures）",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=PROJECT_ROOT / "test_artifacts" / "reports" / "isolation_report.json",
        help="机器可读 JSON 报告路径",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=PROJECT_ROOT / "test_artifacts" / "reports" / "isolation_report.md",
        help="可读 Markdown 报告路径",
    )
    parser.add_argument(
        "--reuse-fixtures",
        action="store_true",
        help="若夹具已存在则复用（默认使用 say -v Tingting 重新生成）",
    )
    parser.add_argument(
        "--browser",
        choices=(BROWSER_CHOICE_CFT, BROWSER_CHOICE_CHROME),
        default=BROWSER_CHOICE_CFT,
        help=(
            "测试浏览器选择（均使用隔离临时 Profile 且禁止下载）："
            "chrome-for-testing（默认，优先复用与 E15 相同的本机 Playwright Chrome for Testing，"
            "缺少时自动退回桌面 chrome）或 chrome（显式使用已安装稳定版桌面 Chrome 作对照）"
        ),
    )
    parser.add_argument(
        "--chrome-path",
        type=Path,
        default=None,
        help="可选：当本机 Chrome for Testing 缓存路径不同时手动指定可执行文件路径（报告不记录绝对路径）",
    )
    args = parser.parse_args()

    if args.qa_server:
        if not args.port or not args.data_dir or not args.models_dir or not args.mock_stream_url:
            raise SystemExit("--qa-server requires --port, --data-dir, --models-dir, --mock-stream-url")
        return run_qa_helper_server(
            port=args.port,
            data_dir=args.data_dir,
            models_dir=args.models_dir,
            mock_room_id=args.mock_room_id,
            mock_stream_url=args.mock_stream_url,
        )

    if args.browser == BROWSER_CHOICE_CHROME and args.chrome_path is not None:
        parser.error("--chrome-path 仅用于 --browser chrome-for-testing，不能与 --browser chrome 同时使用")

    report = run_isolation_verification(
        fixtures_dir=args.fixtures_dir.resolve(),
        report_json_path=args.report_json.resolve(),
        report_md_path=args.report_md.resolve(),
        reuse_fixtures=args.reuse_fixtures,
        browser_choice=args.browser,
        chrome_path=args.chrome_path,
    )
    cln = report.get("process_cleanup") or {}
    bt = cln.get("browser_teardown") or {}
    br = report.get("browser_runtime") or {}
    summary = {
        "passed": report["passed"],
        "checks": report["checks"],
        "browser_runtime": {
            "requested_browser": br.get("requested_browser"),
            "selected_channel": br.get("selected_channel"),
            "launch_mode": br.get("launch_mode"),
            "browser_brand": br.get("browser_brand"),
            "fallback_used": br.get("fallback_used"),
            "fallback_reason": br.get("fallback_reason"),
            "browser_b_version": br.get("browser_b_version"),
            "browser_ui_version": br.get("browser_ui_version"),
        },
        "pcm_pearson_vs_a": report["pcm_comparison"]["pearson_corr_recorded_vs_a"],
        "pcm_exact_match_ratio": report["pcm_comparison"]["exact_sample_match_ratio"],
        "b_zero_leakage": report["source_b_zero_leakage"],
        "a_keyword_hits": report["source_a_results"]["keyword_hit_counts"],
        "a_feishu_valid_received": report["source_a_results"]["feishu_standin_valid_count"],
        "browser_teardown": {
            "cleanup_proven": bt.get("cleanup_proven"),
            "cleanup_degraded": bt.get("cleanup_degraded"),
            "cleanup_status": bt.get("cleanup_status"),
            "timeout_triggered": bt.get("timeout_triggered"),
            "forced_cleanup_used": bt.get("forced_cleanup_used"),
            "degradation_reasons": bt.get("degradation_reasons"),
            "diagnostic_summary": bt.get("diagnostic_summary"),
            "unproven_reasons": bt.get("unproven_reasons"),
        },
        "report_json": str(args.report_json),
        "report_md": str(args.report_md),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not bt.get("cleanup_proven", False):
        print(
            f"[FAIL] E11 隔离浏览器/驱动收尾未证实清理，已判验收失败：{bt.get('diagnostic_summary')}",
            file=sys.stderr,
        )
    elif bt.get("cleanup_degraded"):
        print(
            f"[WARN] E11 隔离浏览器/驱动收尾发生清理降级（已证实清理，但触发有界超时或强制回收）：{bt.get('diagnostic_summary')}",
            file=sys.stderr,
        )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Production Chrome MV3 extension end-to-end acceptance verifier for PRD v2.1 E14/E15.

Strictly verifies the REAL production stack:
- Loads production `chrome-extension/` (unmodified MV3 manifest, background SW, offscreen, options).
- Connects to a REAL production `python -m tingbiao` server (FastAPI + WebSocket + StreamingWavWriter
  + sherpa-onnx local ASR + CrossSegmentMatcher + FeishuNotifier + Exporter) backed by a temporary
  data directory and a loopback-only MockFeishuServer (zero outbound network, zero real Feishu calls).
- Uses a fresh temporary Chrome for Testing (Chromium 1208) profile with `--headless=new` and
  `--disable-audio-output`, explicitly excluding Playwright's default `--mute-audio` flag.
- Never changes macOS system volume, never captures real microphone or screen, never touches user
  Chrome profile/accounts/clipboard/personal files, and never uses fake authorization flags.
- Triggers extension capture strictly through the real `_execute_action` shortcut (Control+Shift+U).
- Writes a structured JSON acceptance report (default `test_artifacts/reports/extension_e15.json`)
  containing per-stage measurements, failure points, and untested items, with strict secret-leak
  redaction guaranteeing no pairing code, auth token, signing secret, or private URL is written.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
import numpy as np
import psutil
import uvicorn
import websockets
from fastapi import FastAPI, Response
from playwright.sync_api import Page, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tingbiao.audio_utils import parse_wav_cue_markers  # noqa: E402
from tingbiao.feishu import compute_feishu_sign  # noqa: E402
from scripts.feishu_receipt import visible_text  # noqa: E402

EXT_DIR = PROJECT_ROOT / "chrome-extension"
FIXTURE_A_WAV = PROJECT_ROOT / "test_artifacts" / "fixtures" / "isolation_source_a.wav"
FIXTURE_B_WAV = PROJECT_ROOT / "test_artifacts" / "fixtures" / "isolation_source_b.wav"
DEFAULT_CHROME = (
    Path.home()
    / "Library/Caches/ms-playwright/chromium-1208/chrome-mac-arm64"
    / "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
)
DEFAULT_REPORT_JSON = PROJECT_ROOT / "test_artifacts" / "reports" / "extension_e15.json"

SAMPLE_RATE = 16000
B_TONE_HZ = 4871.0
B_TONE_AMP = 0.14
B_MED_WIN_SEC = 4.0
B_MED_HOP_SEC = 2.0
B_MED_SIG_BAND_HZ = 3.0
B_MED_SNR_ALARM_DB = 15.0
B_MED_ABS_ALARM_DBFS = -66.0
B_SHORT_WIN_MS = 100.0
B_SHORT_HOP_MS = 25.0
B_SHORT_SIG_BAND_HZ = 12.0
B_SHORT_SNR_ALARM_DB = 15.0
B_SHORT_ABS_ALARM_DBFS = -46.0
B_LOW_RATIO_CONT_GAIN = 0.01  # 1% continuous B leak positive control
B_LOW_RATIO_BURST_GAIN = 0.10  # 10% localized 100ms B leak positive control
B_LOW_RATIO_BURST_MS = 100.0
B_POS_RELATIVE_MARGIN_DB = 20.0
STREAM_CHUNK_SEC = 20.0
NAV_TONE_AMP = 0.22
NAV_TONE_DITHER_RMS = 2.0e-4  # ~-73.98 dBFS reproducible TPDF dither (removes int16 spurs without masking leaks)
NAV_TONE_DITHER_DBFS = round(20.0 * math.log10(NAV_TONE_DITHER_RMS), 2)
SHORT_WIN_MS = 20.0
SHORT_HOP_MS = 5.0
SHORT_WIN_DETECT_THRESHOLD_DBFS = -40.0
SHORT_WIN_POS_CTRL_MIN_DBFS = -24.0
TAIL_POS_CTRL_MS = 20.0
MIN_CLOSED_SEC = 16.2
NORMAL_BACKGROUND_EXCLUDED_FLAGS = (
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
)
PW_FOCUS_EMULATION_TARGET = (
    "      if (this._isMainFrame()) promises.push(this._client.send('Emulation.setFocusEmulationEnabled', {\n"
    "        enabled: true\n"
    "      }));"
)
PW_FOCUS_EMULATION_REPLACEMENT = "      /* Tingbiao QA uses the browser's actual tab focus. */"
NAV_START_TONE_HZ = 1531.0
NAV_SPA_TONE_HZ = 2111.0
NAV_RELOAD_TONE_HZ = 2333.0
NAV_SAME_ORIGIN_TONE_HZ = 2633.0
NAV_CROSS_ORIGIN_TONE_HZ = 3571.0

A_KEYWORDS = ("发布会", "价格")
B_KEYWORDS = ("香蕉", "动物园")
B_EXTENDED_WORDS = ("香蕉", "动物园", "大熊猫", "长颈鹿", "草莓", "西瓜")
ALLOWED_PERMISSIONS = {"activeTab", "tabCapture", "offscreen", "storage"}

PAIR_CODE_RE = re.compile(r"^TB1\.[0-9a-f]{16}\.[0-9a-f]{48}$")
PAIR_CODE_SEARCH_RE = re.compile(r"TB1\.[0-9a-f]{16}\.[0-9a-f]{48}")
FEISHU_REAL_HOOK_RE = re.compile(r"https?://open\.feishu\.cn/open-apis/bot/v2/hook/\S+", re.I)

UNTESTED_ITEMS = [
    "真实桌面 Chrome 图形界面鼠标点击工具栏图标与系统剪贴板复制（本脚本通过真实 _execute_action 快捷键与 DOM 读取验证，严格不触碰系统剪贴板与用户 Chrome 配置）",
    "真实公网直播页面（需登录/DRM 播放器）与真实外网飞书群投递（本脚本严格限制在 127.0.0.1 回环页面与本机 MockFeishuServer，零外发）",
    "物理扬声器真实声学声压测量（本脚本使用 --disable-audio-output 静音槽，通过 tabCapture 静默机制、零增益离屏链路、标签页静音状态及 macOS 系统音量前后一致验证）",
    "无头浏览器未覆盖物理音频设备、系统休眠、息屏/合盖、App Nap 或全部操作系统级节电策略场景",
    "同一 URL 内部自动连播或页面内播放器自动换源（PRD 已知边界，Chrome tabs.onUpdated 无法识别）",
    "异常断电或强制 kill -9 浏览器后的静音保证（PRD 已知边界）",
]


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[verify_ext_e15 {ts}] {msg}", flush=True)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def read_wav_float32(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit WAV at {path}, got sample width {sw}")
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return sr, arr


def wav_bytes_to_float32(wav_bytes: bytes) -> tuple[int, np.ndarray]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit WAV bytes, got sample width {sw}")
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return sr, arr


def encode_wav_bytes(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    arr64 = np.asarray(samples, dtype=np.float64)
    clipped = np.clip(arr64, -1.0, 1.0)
    pcm16 = np.rint(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def make_tone_wav(
    freq_hz: float,
    duration_sec: float,
    amp: float = NAV_TONE_AMP,
    sr: int = SAMPLE_RATE,
    *,
    dither_rms: float = NAV_TONE_DITHER_RMS,
    seed: int | None = None,
) -> bytes:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    wave_arr = float(amp) * np.sin(2.0 * math.pi * float(freq_hz) * t)
    if dither_rms > 0.0:
        rng_seed = int(round(float(freq_hz) * 1000.0)) if seed is None else int(seed)
        rng = np.random.default_rng(rng_seed)
        # Sum of two Uniform(-h, h) has TPDF distribution with exact RMS = h * sqrt(2/3)
        half_span = float(dither_rms) * math.sqrt(1.5)
        dither = rng.uniform(-half_span, half_span, size=n) + rng.uniform(-half_span, half_span, size=n)
        wave_arr = wave_arr + dither
    return encode_wav_bytes(wave_arr, sr)


def mix_speech_and_tone(speech: np.ndarray, freq_hz: float, amp: float, sr: int = SAMPLE_RATE) -> bytes:
    speech64 = np.asarray(speech, dtype=np.float64)
    t = np.arange(len(speech64), dtype=np.float64) / float(sr)
    tone = float(amp) * np.sin(2.0 * math.pi * float(freq_hz) * t)
    mixed = 0.82 * speech64 + tone
    peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return encode_wav_bytes(mixed, sr)


def _ensure_finite_pcm_1d(pcm: np.ndarray, fn_name: str) -> np.ndarray:
    arr64 = np.asarray(pcm, dtype=np.float64)
    if arr64.ndim != 1:
        raise ValueError(f"{fn_name}: expected 1D PCM array, got shape {arr64.shape}")
    if arr64.size > 0 and not bool(np.all(np.isfinite(arr64))):
        raise ValueError(f"{fn_name}: non-finite sample detected in PCM input")
    return arr64


def _ensure_finite_scalars(fn_name: str, **values: float) -> None:
    bad = [k for k, v in values.items() if not (isinstance(v, (int, float)) and math.isfinite(float(v)))]
    if bad:
        raise ValueError(f"{fn_name}: non-finite measurement value(s): {', '.join(bad)}")


def analyze_narrowband_tone(pcm_f32: np.ndarray, target_hz: float, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Measure narrowband spectral peak and SNR around target_hz vs neighboring noise floor."""
    arr64 = _ensure_finite_pcm_1d(pcm_f32, "analyze_narrowband_tone")
    _ensure_finite_scalars("analyze_narrowband_tone", target_hz=target_hz, sr=sr)
    if sr <= 0:
        raise ValueError(f"analyze_narrowband_tone: invalid sample rate {sr}")
    n = len(arr64)
    if n < 1024:
        return {
            "target_hz": float(target_hz),
            "samples": n,
            "peak_mag": 0.0,
            "neighbor_mean_mag": 0.0,
            "snr_ratio": 0.0,
            "snr_db": -120.0,
            "tone_dbfs": -120.0,
            "rms": 0.0,
            "dbfs": -120.0,
        }
    window = np.hanning(n).astype(np.float64)
    win_scale = float(np.sum(window, dtype=np.float64)) / 2.0
    spec = np.abs(np.fft.rfft(arr64 * window))
    if not bool(np.all(np.isfinite(spec))):
        raise ValueError("analyze_narrowband_tone: non-finite FFT spectrum output")
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))

    sig_mask = (freqs >= target_hz - 12.0) & (freqs <= target_hz + 12.0)
    nbr_mask = ((freqs >= target_hz - 140.0) & (freqs <= target_hz - 30.0)) | (
        (freqs >= target_hz + 30.0) & (freqs <= target_hz + 140.0)
    )
    peak_mag = float(np.max(spec[sig_mask])) if np.any(sig_mask) else 0.0
    nbr_mean = float(np.mean(spec[nbr_mask], dtype=np.float64)) if np.any(nbr_mask) else 0.0
    snr_ratio = peak_mag / (nbr_mean + 1e-12)
    snr_db = 20.0 * math.log10(max(snr_ratio, 1e-12))
    amp_est = peak_mag / max(win_scale, 1e-12)
    tone_dbfs = 20.0 * math.log10(max(amp_est / math.sqrt(2.0), 1e-12))
    rms = math.sqrt(float(np.mean(arr64 * arr64, dtype=np.float64)))
    dbfs = 20.0 * math.log10(max(rms, 1e-6))
    _ensure_finite_scalars(
        "analyze_narrowband_tone",
        peak_mag=peak_mag,
        nbr_mean=nbr_mean,
        snr_ratio=snr_ratio,
        snr_db=snr_db,
        tone_dbfs=tone_dbfs,
        rms=rms,
        dbfs=dbfs,
    )
    return {
        "target_hz": float(target_hz),
        "samples": n,
        "peak_mag": round(peak_mag, 4),
        "neighbor_mean_mag": round(nbr_mean, 4),
        "snr_ratio": round(snr_ratio, 3),
        "snr_db": round(snr_db, 2),
        "tone_dbfs": round(tone_dbfs, 2),
        "rms": round(rms, 6),
        "dbfs": round(dbfs, 2),
    }


def analyze_short_window_tone(
    pcm_f32: np.ndarray,
    target_hz: float,
    *,
    sr: int = SAMPLE_RATE,
    win_ms: float = SHORT_WIN_MS,
    hop_ms: float = SHORT_HOP_MS,
    tail_sec: float = 1.0,
    detect_threshold_dbfs: float = SHORT_WIN_DETECT_THRESHOLD_DBFS,
) -> dict[str, Any]:
    """Sliding/tail short-window exact-frequency Blackman DFT detector for tail-leakage sensitivity."""
    arr64 = _ensure_finite_pcm_1d(pcm_f32, "analyze_short_window_tone")
    _ensure_finite_scalars(
        "analyze_short_window_tone",
        target_hz=target_hz,
        sr=sr,
        win_ms=win_ms,
        hop_ms=hop_ms,
        tail_sec=tail_sec,
        detect_threshold_dbfs=detect_threshold_dbfs,
    )
    if sr <= 0 or win_ms <= 0 or hop_ms <= 0 or tail_sec < 0:
        raise ValueError("analyze_short_window_tone: invalid non-positive window/rate parameter")
    n = len(arr64)
    win_samples = max(32, int(round(float(sr) * float(win_ms) / 1000.0)))
    hop_samples = max(1, int(round(float(sr) * float(hop_ms) / 1000.0)))
    if n < win_samples:
        return {
            "target_hz": float(target_hz),
            "win_ms": float(win_ms),
            "hop_ms": float(hop_ms),
            "tail_sec": float(tail_sec),
            "detect_threshold_dbfs": float(detect_threshold_dbfs),
            "window_count": 0,
            "max_tone_dbfs": -120.0,
            "max_window_start_ms": 0.0,
            "tail_max_tone_dbfs": -120.0,
            "final_20ms_tone_dbfs": -120.0,
            "detected": False,
        }

    window = np.blackman(win_samples).astype(np.float64)
    win_scale = float(np.sum(window, dtype=np.float64)) / 2.0
    n_idx = np.arange(win_samples, dtype=np.float64)
    angles = 2.0 * math.pi * float(target_hz) * n_idx / float(sr)
    cos_basis = window * np.cos(angles)
    sin_basis = window * np.sin(angles)

    starts = list(range(0, n - win_samples + 1, hop_samples))
    final_start = n - win_samples
    if not starts or starts[-1] != final_start:
        starts.append(final_start)

    starts_arr = np.asarray(starts, dtype=np.int64)
    frames = np.ascontiguousarray(
        np.lib.stride_tricks.sliding_window_view(arr64, win_samples)[starts_arr],
        dtype=np.float64,
    )
    # Use non-BLAS float64 einsum(optimize=False) to avoid macOS Accelerate matmul spurious FPE warnings
    re = np.einsum("ij,j->i", frames, cos_basis, optimize=False)
    im = np.einsum("ij,j->i", frames, sin_basis, optimize=False)
    if not (bool(np.all(np.isfinite(re))) and bool(np.all(np.isfinite(im)))):
        raise ValueError("analyze_short_window_tone: non-finite DFT projection output")
    mags = np.hypot(re, im)
    amps = mags / max(win_scale, 1e-12)
    dbfs_vals = 20.0 * np.log10(np.maximum(amps / math.sqrt(2.0), 1e-12))
    if not (bool(np.all(np.isfinite(mags))) and bool(np.all(np.isfinite(dbfs_vals)))):
        raise ValueError("analyze_short_window_tone: non-finite magnitude/dBFS output")

    max_idx = int(np.argmax(dbfs_vals))
    max_dbfs = float(dbfs_vals[max_idx])
    max_start_ms = float(starts_arr[max_idx]) * 1000.0 / float(sr)

    tail_start_sample = max(0, n - int(round(float(tail_sec) * float(sr))))
    tail_mask = (starts_arr + win_samples) > tail_start_sample
    tail_max_dbfs = float(np.max(dbfs_vals[tail_mask])) if np.any(tail_mask) else max_dbfs
    final_dbfs = float(dbfs_vals[-1])
    _ensure_finite_scalars(
        "analyze_short_window_tone",
        max_dbfs=max_dbfs,
        max_start_ms=max_start_ms,
        tail_max_dbfs=tail_max_dbfs,
        final_dbfs=final_dbfs,
    )

    return {
        "target_hz": float(target_hz),
        "win_ms": float(win_ms),
        "hop_ms": float(hop_ms),
        "tail_sec": float(tail_sec),
        "detect_threshold_dbfs": float(detect_threshold_dbfs),
        "window_count": int(len(starts_arr)),
        "max_tone_dbfs": round(max_dbfs, 2),
        "max_window_start_ms": round(max_start_ms, 1),
        "tail_max_tone_dbfs": round(tail_max_dbfs, 2),
        "final_20ms_tone_dbfs": round(final_dbfs, 2),
        "detected": bool(max_dbfs >= float(detect_threshold_dbfs)),
    }


def inject_tail_tone_positive_control(
    pcm_f32: np.ndarray,
    new_tone_hz: float,
    *,
    duration_ms: float = TAIL_POS_CTRL_MS,
    amp: float = NAV_TONE_AMP,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a >=20ms burst of new_tone_hz at original amplitude mixed into the exact tail of pcm_f32."""
    out = _ensure_finite_pcm_1d(pcm_f32, "inject_tail_tone_positive_control").copy()
    _ensure_finite_scalars(
        "inject_tail_tone_positive_control",
        new_tone_hz=new_tone_hz,
        duration_ms=duration_ms,
        amp=amp,
        sr=sr,
    )
    if sr <= 0 or duration_ms <= 0:
        raise ValueError("inject_tail_tone_positive_control: invalid sr or duration_ms")
    n_tail = max(1, int(round(float(sr) * float(duration_ms) / 1000.0)))
    if len(out) < n_tail:
        padded = np.zeros(n_tail, dtype=np.float64)
        padded[-len(out) :] = out
        out = padded
    t = np.arange(n_tail, dtype=np.float64) / float(sr)
    burst = float(amp) * np.sin(2.0 * math.pi * float(new_tone_hz) * t)
    out[-n_tail:] = np.clip(out[-n_tail:] + burst, -1.0, 1.0)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("inject_tail_tone_positive_control: non-finite synthesized output")
    return out.astype(np.float32)


def evaluate_nav_tone_controls(
    captured_pcm: np.ndarray,
    baseline_ref_pcm: np.ndarray,
    new_tone_hz: float,
    *,
    sr: int = SAMPLE_RATE,
    amp: float = NAV_TONE_AMP,
    tail_ms: float = TAIL_POS_CTRL_MS,
    full_fft_snr_limit_db: float = 12.0,
    short_win_detect_threshold_dbfs: float = SHORT_WIN_DETECT_THRESHOLD_DBFS,
    short_win_pos_ctrl_min_dbfs: float = SHORT_WIN_POS_CTRL_MIN_DBFS,
) -> dict[str, Any]:
    """Run all 3 independent signal controls for a navigation round:
    1) Raw generated baseline negative control (proves baseline generator has no spurs at new_tone_hz)
    2) Real captured old WAV (full-WAV Hann SNR<12dB + 20ms sliding/tail short-window absolute magnitude)
    3) Tail-injected >=20ms positive control on the SAME real captured WAV (must be detected every time)
    """
    _ensure_finite_pcm_1d(captured_pcm, "evaluate_nav_tone_controls(captured_pcm)")
    _ensure_finite_pcm_1d(baseline_ref_pcm, "evaluate_nav_tone_controls(baseline_ref_pcm)")
    _ensure_finite_scalars(
        "evaluate_nav_tone_controls",
        new_tone_hz=new_tone_hz,
        sr=sr,
        amp=amp,
        tail_ms=tail_ms,
        full_fft_snr_limit_db=full_fft_snr_limit_db,
        short_win_detect_threshold_dbfs=short_win_detect_threshold_dbfs,
        short_win_pos_ctrl_min_dbfs=short_win_pos_ctrl_min_dbfs,
    )
    ref_len = min(len(baseline_ref_pcm), max(len(captured_pcm), int(round(3.0 * sr))))
    ref_slice = baseline_ref_pcm[:ref_len]

    neg_fft = analyze_narrowband_tone(ref_slice, new_tone_hz, sr=sr)
    neg_sw = analyze_short_window_tone(
        ref_slice,
        new_tone_hz,
        sr=sr,
        detect_threshold_dbfs=short_win_detect_threshold_dbfs,
    )
    real_fft = analyze_narrowband_tone(captured_pcm, new_tone_hz, sr=sr)
    real_sw = analyze_short_window_tone(
        captured_pcm,
        new_tone_hz,
        sr=sr,
        detect_threshold_dbfs=short_win_detect_threshold_dbfs,
    )
    pos_pcm = inject_tail_tone_positive_control(
        captured_pcm,
        new_tone_hz,
        duration_ms=tail_ms,
        amp=amp,
        sr=sr,
    )
    pos_sw = analyze_short_window_tone(
        pos_pcm,
        new_tone_hz,
        sr=sr,
        detect_threshold_dbfs=short_win_detect_threshold_dbfs,
    )
    pos_fft = analyze_narrowband_tone(pos_pcm, new_tone_hz, sr=sr)

    # Guard against any non-finite metric outputs so NaN/Inf can never silently evaluate to "no leak"
    _ensure_finite_scalars(
        "evaluate_nav_tone_controls(outputs)",
        neg_fft_snr_db=neg_fft["snr_db"],
        neg_fft_tone_dbfs=neg_fft["tone_dbfs"],
        neg_sw_max_tone_dbfs=neg_sw["max_tone_dbfs"],
        neg_sw_tail_max_tone_dbfs=neg_sw["tail_max_tone_dbfs"],
        neg_sw_final_20ms_tone_dbfs=neg_sw["final_20ms_tone_dbfs"],
        real_fft_snr_db=real_fft["snr_db"],
        real_fft_tone_dbfs=real_fft["tone_dbfs"],
        real_sw_max_tone_dbfs=real_sw["max_tone_dbfs"],
        real_sw_tail_max_tone_dbfs=real_sw["tail_max_tone_dbfs"],
        real_sw_final_20ms_tone_dbfs=real_sw["final_20ms_tone_dbfs"],
        pos_fft_snr_db=pos_fft["snr_db"],
        pos_fft_tone_dbfs=pos_fft["tone_dbfs"],
        pos_sw_max_tone_dbfs=pos_sw["max_tone_dbfs"],
        pos_sw_tail_max_tone_dbfs=pos_sw["tail_max_tone_dbfs"],
        pos_sw_final_20ms_tone_dbfs=pos_sw["final_20ms_tone_dbfs"],
    )

    baseline_negative_ok = bool(
        neg_fft["snr_db"] < full_fft_snr_limit_db
        and neg_sw["max_tone_dbfs"] < short_win_detect_threshold_dbfs
        and not neg_sw["detected"]
    )
    real_full_fft_absent_ok = bool(real_fft["snr_db"] < full_fft_snr_limit_db)
    real_short_window_absent_ok = bool(
        real_sw["max_tone_dbfs"] < short_win_detect_threshold_dbfs and not real_sw["detected"]
    )
    tail_positive_control_ok = bool(
        pos_sw["detected"] and pos_sw["final_20ms_tone_dbfs"] >= short_win_pos_ctrl_min_dbfs
    )

    return {
        "new_tone_hz": float(new_tone_hz),
        "dither_rms": NAV_TONE_DITHER_RMS,
        "dither_dbfs": NAV_TONE_DITHER_DBFS,
        "baseline_negative_control": {
            "pass": baseline_negative_ok,
            "full_fft": neg_fft,
            "short_window": neg_sw,
        },
        "real_old_wav": {
            "pass": real_full_fft_absent_ok and real_short_window_absent_ok,
            "full_fft": real_fft,
            "short_window": real_sw,
        },
        "tail_20ms_positive_control": {
            "pass": tail_positive_control_ok,
            "injected_ms": float(tail_ms),
            "injected_amp": float(amp),
            "short_window": pos_sw,
            "full_fft_reference": pos_fft,
        },
        "checks": {
            "baseline_negative_ok": baseline_negative_ok,
            "real_full_fft_absent_ok": real_full_fft_absent_ok,
            "real_short_window_absent_ok": real_short_window_absent_ok,
            "tail_positive_control_ok": tail_positive_control_ok,
        },
        "all_controls_pass": bool(
            baseline_negative_ok
            and real_full_fft_absent_ok
            and real_short_window_absent_ok
            and tail_positive_control_ok
        ),
    }


def _exact_centered_pearson(sa: np.ndarray, sb: np.ndarray) -> float:
    if len(sa) == 0 or len(sa) != len(sb):
        return 0.0
    ca = sa - float(np.mean(sa, dtype=np.float64))
    cb = sb - float(np.mean(sb, dtype=np.float64))
    na = math.sqrt(float(np.sum(ca * ca, dtype=np.float64)))
    nb = math.sqrt(float(np.sum(cb * cb, dtype=np.float64)))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    val = abs(float(np.sum(ca * cb, dtype=np.float64))) / (na * nb)
    return min(1.0, val)


def _xcorr_block_best(
    blk: np.ndarray,
    b0: np.ndarray,
    b_raw: np.ndarray,
    norm_b0: float,
    *,
    offset: int,
    total_a_len: int,
    min_ov: int,
    include_neg_lags: bool,
    include_trailing_lags: bool,
) -> tuple[float, int, bool]:
    """Compute exact best valid-lag normalized Pearson correlation on one downsampled block."""
    m = len(blk)
    nb = len(b0)
    if m < min_ov or nb < min_ov:
        return 0.0, 0, False

    n_fft = 1 << int(math.ceil(math.log2(m + nb)))
    cc = np.fft.irfft(np.fft.rfft(blk, n=n_fft) * np.conj(np.fft.rfft(b0, n=n_fft)), n=n_fft)
    if not bool(np.all(np.isfinite(cc))):
        raise ValueError("max_norm_xcorr: non-finite cross-correlation output")

    best_r = 0.0
    best_lag = 0
    found_valid = False

    # 1. Full-contained positive lags: 0 <= k <= m - nb (overlap == nb)
    if m >= nb:
        n_full = m - nb + 1
        cs1 = np.empty(m + 1, dtype=np.float64)
        cs2 = np.empty(m + 1, dtype=np.float64)
        cs1[0] = 0.0
        cs2[0] = 0.0
        np.cumsum(blk, dtype=np.float64, out=cs1[1:])
        np.cumsum(blk * blk, dtype=np.float64, out=cs2[1:])
        seg_sum = cs1[nb : nb + n_full] - cs1[:n_full]
        seg_sq = cs2[nb : nb + n_full] - cs2[:n_full]
        var_sum = np.maximum(seg_sq - (seg_sum * seg_sum) / float(nb), 0.0)
        valid_mask = var_sum > 1e-12
        if np.any(valid_mask):
            denom = np.sqrt(var_sum[valid_mask]) * norm_b0
            corr_vals = np.abs(cc[:n_full][valid_mask]) / denom
            local_best = int(np.argmax(corr_vals))
            k_best = int(np.flatnonzero(valid_mask)[local_best])
            # Re-evaluate exact centered Pearson on the winning lag to eliminate cumsum drift
            r_exact = _exact_centered_pearson(blk[k_best : k_best + nb], b_raw)
            best_r = r_exact
            best_lag = offset + k_best
            found_valid = True

    # 2. Negative lags at start of signal: -(nb - min_ov) <= lag <= -1
    #    Valid negative lags live strictly at indices [n_fft - (nb - min_ov), n_fft - 1]
    if include_neg_lags and nb > min_ov:
        neg_start_idx = n_fft - (nb - min_ov)
        neg_slice = np.abs(cc[neg_start_idx:n_fft])
        if neg_slice.size > 0:
            # Check top candidate negative lag (and exact overlap slice)
            rel_idx = int(np.argmax(neg_slice))
            fft_idx = neg_start_idx + rel_idx
            lag = fft_idx - n_fft  # strictly in [-(nb - min_ov), -1]
            shift = -lag
            ov = min(m, nb - shift)
            if ov >= min_ov:
                r_neg = _exact_centered_pearson(blk[:ov], b_raw[shift : shift + ov])
                if (not found_valid) or r_neg > best_r:
                    best_r = r_neg
                    best_lag = lag
                    found_valid = True

    # 3. Trailing partial-overlap positive lags at end of signal:
    #    max(0, m - nb + 1) <= k <= m - min_ov (indices strictly < m, never n_fft // 2)
    if include_trailing_lags:
        k_start = max(0, m - nb + 1)
        k_end = m - min_ov  # inclusive
        if k_end >= k_start:
            pos_slice = np.abs(cc[k_start : k_end + 1])
            if pos_slice.size > 0:
                rel_idx = int(np.argmax(pos_slice))
                k = k_start + rel_idx
                ov = min(m - k, nb)
                if ov >= min_ov:
                    r_pos = _exact_centered_pearson(blk[k : k + ov], b_raw[:ov])
                    if (not found_valid) or r_pos > best_r:
                        best_r = r_pos
                        best_lag = offset + k
                        found_valid = True

    if found_valid:
        min_valid_lag = -(nb - min_ov)
        max_valid_lag = total_a_len - min_ov
        if best_lag < min_valid_lag or best_lag > max_valid_lag:
            raise ValueError(
                f"max_norm_xcorr: computed out-of-range lag {best_lag} not in [{min_valid_lag}, {max_valid_lag}]"
            )
    return best_r, best_lag, found_valid


def max_norm_xcorr(captured: np.ndarray, ref: np.ndarray, sr: int = SAMPLE_RATE, ds: int = 8) -> dict[str, float]:
    """Compute exact valid-lag chunked normalized cross-correlation peak (bounded memory, valid lag bounds)."""
    cap64 = _ensure_finite_pcm_1d(captured, "max_norm_xcorr(captured)")
    ref64 = _ensure_finite_pcm_1d(ref, "max_norm_xcorr(ref)")
    _ensure_finite_scalars("max_norm_xcorr", sr=sr, ds=ds)
    if sr <= 0 or ds <= 0:
        raise ValueError("max_norm_xcorr: invalid sr or ds")
    if len(cap64) < sr or len(ref64) < sr:
        return {"peak_corr": 0.0, "best_lag_sec": 0.0}

    a = cap64[::ds]
    b = ref64[::ds]
    na = len(a)
    nb = len(b)
    min_ov = max(1, sr // ds)
    if na < min_ov or nb < min_ov:
        return {"peak_corr": 0.0, "best_lag_sec": 0.0}

    b0 = b - float(np.mean(b, dtype=np.float64))
    norm_b0 = math.sqrt(float(np.sum(b0 * b0, dtype=np.float64)))
    if norm_b0 < 1e-9:
        return {"peak_corr": 0.0, "best_lag_sec": 0.0}

    step = max(nb * 2, 120_000)
    best_r = 0.0
    best_lag = 0
    found_any = False

    for offset in range(0, na, step):
        end = min(na, offset + step + nb - 1)
        blk = a[offset:end]
        if len(blk) < min_ov:
            break
        r_blk, lag_blk, ok_blk = _xcorr_block_best(
            blk,
            b0,
            b,
            norm_b0,
            offset=offset,
            total_a_len=na,
            min_ov=min_ov,
            include_neg_lags=(offset == 0),
            include_trailing_lags=(end == na),
        )
        if ok_blk and ((not found_any) or r_blk > best_r):
            best_r = r_blk
            best_lag = lag_blk
            found_any = True
        if end == na:
            break

    best_lag_sec = best_lag * ds / float(sr)
    _ensure_finite_scalars("max_norm_xcorr", pearson=best_r, best_lag_sec=best_lag_sec)
    if found_any:
        min_lag_sec = -(nb - min_ov) * ds / float(sr) - 1e-6
        max_lag_sec = (na - min_ov) * ds / float(sr) + 1e-6
        if best_lag_sec < min_lag_sec or best_lag_sec > max_lag_sec:
            raise ValueError(f"max_norm_xcorr: lag_sec {best_lag_sec} out of valid bounds")
    return {
        "peak_corr": round(best_r, 4),
        "best_lag_sec": round(best_lag_sec, 3),
    }


def iter_wav_chunks(
    wav_path: Path,
    *,
    chunk_samples: int = int(STREAM_CHUNK_SEC * SAMPLE_RATE),
) -> Iterator[np.ndarray]:
    """Stream mono float32 chunks from a 16-bit WAV file on disk in constant O(1) RAM."""
    with wave.open(str(wav_path), "rb") as w:
        ch = w.getnchannels()
        sw = w.getsampwidth()
        if sw != 2:
            raise ValueError(f"Expected 16-bit WAV at {wav_path}, got sample width {sw}")
        while True:
            raw = w.readframes(chunk_samples)
            if not raw:
                break
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            if ch > 1:
                arr = arr.reshape(-1, ch).mean(axis=1)
            yield arr


def read_wav_prefix_float32(wav_path: Path, max_samples: int) -> tuple[int, np.ndarray]:
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        if sw != 2:
            raise ValueError(f"Expected 16-bit WAV at {wav_path}, got sample width {sw}")
        raw = w.readframes(max(0, int(max_samples)))
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return sr, arr


def compute_wav_stats_streaming(wav_path: Path) -> dict[str, Any]:
    """Compute sample_rate, total_samples, duration_sec, RMS, and dBFS via chunked streaming."""
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
    total_samples = 0
    sum_sq = 0.0
    for chunk in iter_wav_chunks(wav_path):
        c64 = _ensure_finite_pcm_1d(chunk, "compute_wav_stats_streaming")
        total_samples += len(c64)
        sum_sq += float(np.sum(c64 * c64, dtype=np.float64))
    rms = math.sqrt(sum_sq / max(1, total_samples)) if total_samples > 0 else 0.0
    dbfs = 20.0 * math.log10(max(rms, 1e-6))
    _ensure_finite_scalars("compute_wav_stats_streaming", rms=rms, dbfs=dbfs)
    return {
        "sample_rate": sr,
        "total_samples": total_samples,
        "duration_sec": round(total_samples / float(sr), 3) if sr > 0 else 0.0,
        "rms": round(rms, 6),
        "dbfs": round(dbfs, 2),
    }


def max_norm_xcorr_wav(
    wav_path: Path,
    ref: np.ndarray,
    *,
    sr: int = SAMPLE_RATE,
    ds: int = 8,
) -> dict[str, float]:
    """Bounded-memory streaming normalized cross-correlation over a potentially long WAV file (up to >=1800s)."""
    ref64 = _ensure_finite_pcm_1d(ref, "max_norm_xcorr_wav(ref)")
    _ensure_finite_scalars("max_norm_xcorr_wav", sr=sr, ds=ds)
    if sr <= 0 or ds <= 0:
        raise ValueError("max_norm_xcorr_wav: invalid sr or ds")
    with wave.open(str(wav_path), "rb") as w:
        wav_sr = w.getframerate()
        total_frames = w.getnframes()
    if wav_sr != sr:
        raise ValueError(f"max_norm_xcorr_wav: sample rate mismatch {wav_sr} != {sr}")
    if total_frames < sr or len(ref64) < sr:
        return {"peak_corr": 0.0, "best_lag_sec": 0.0}

    b = ref64[::ds]
    nb = len(b)
    na = (total_frames + ds - 1) // ds
    min_ov = max(1, sr // ds)
    if na < min_ov or nb < min_ov:
        return {"peak_corr": 0.0, "best_lag_sec": 0.0}

    b0 = b - float(np.mean(b, dtype=np.float64))
    norm_b0 = math.sqrt(float(np.sum(b0 * b0, dtype=np.float64)))
    if norm_b0 < 1e-9:
        return {"peak_corr": 0.0, "best_lag_sec": 0.0}

    # Read raw WAV in multiples of `ds` so downsampling phase stays exact across chunk boundaries
    step_ds = max(nb * 2, 120_000)
    read_frames = 320_000 - (320_000 % ds)  # 20s per read
    ds_buf = np.zeros(0, dtype=np.float64)
    buf_offset = 0
    best_r = 0.0
    best_lag = 0
    found_any = False

    for raw_chunk in iter_wav_chunks(wav_path, chunk_samples=read_frames):
        c64 = _ensure_finite_pcm_1d(raw_chunk, "max_norm_xcorr_wav(chunk)")
        ds_chunk = c64[::ds]
        ds_buf = np.concatenate((ds_buf, ds_chunk)) if ds_buf.size else ds_chunk
        while len(ds_buf) >= step_ds + nb - 1:
            blk = ds_buf[: step_ds + nb - 1]
            r_blk, lag_blk, ok_blk = _xcorr_block_best(
                blk,
                b0,
                b,
                norm_b0,
                offset=buf_offset,
                total_a_len=na,
                min_ov=min_ov,
                include_neg_lags=(buf_offset == 0),
                include_trailing_lags=False,
            )
            if ok_blk and ((not found_any) or r_blk > best_r):
                best_r = r_blk
                best_lag = lag_blk
                found_any = True
            ds_buf = ds_buf[step_ds:]
            buf_offset += step_ds

    if len(ds_buf) >= min_ov:
        r_blk, lag_blk, ok_blk = _xcorr_block_best(
            ds_buf,
            b0,
            b,
            norm_b0,
            offset=buf_offset,
            total_a_len=na,
            min_ov=min_ov,
            include_neg_lags=(buf_offset == 0),
            include_trailing_lags=True,
        )
        if ok_blk and ((not found_any) or r_blk > best_r):
            best_r = r_blk
            best_lag = lag_blk
            found_any = True

    best_lag_sec = best_lag * ds / float(sr)
    _ensure_finite_scalars("max_norm_xcorr_wav", pearson=best_r, best_lag_sec=best_lag_sec)
    if found_any:
        min_lag_sec = -(nb - min_ov) * ds / float(sr) - 1e-6
        max_lag_sec = (na - min_ov) * ds / float(sr) + 1e-6
        if best_lag_sec < min_lag_sec or best_lag_sec > max_lag_sec:
            raise ValueError(f"max_norm_xcorr_wav: lag_sec {best_lag_sec} out of valid bounds")
    return {
        "peak_corr": round(best_r, 4),
        "best_lag_sec": round(best_lag_sec, 3),
    }


def iter_looped_pcm_chunks(
    unit_pcm: np.ndarray,
    total_samples: int,
    *,
    chunk_samples: int = int(STREAM_CHUNK_SEC * SAMPLE_RATE),
) -> Iterator[np.ndarray]:
    """Yield looped chunks of unit_pcm totaling total_samples without materializing the full signal."""
    u = _ensure_finite_pcm_1d(unit_pcm, "iter_looped_pcm_chunks").astype(np.float32)
    if len(u) == 0 or total_samples <= 0:
        return
    produced = 0
    pos = 0
    u_len = len(u)
    while produced < total_samples:
        want = min(chunk_samples, total_samples - produced)
        out = np.empty(want, dtype=np.float32)
        filled = 0
        while filled < want:
            take = min(want - filled, u_len - pos)
            out[filled : filled + take] = u[pos : pos + take]
            filled += take
            pos = (pos + take) % u_len
        produced += want
        yield out


def iter_mixed_overlay_chunks(
    base_chunks: Iterator[np.ndarray],
    overlay_unit: np.ndarray,
    *,
    continuous_gain: float = 0.0,
    burst_start_sample: int | None = None,
    burst_samples: int = 0,
    burst_gain: float = 0.0,
) -> Iterator[np.ndarray]:
    """Stream-mix a continuous low-ratio overlay and/or localized burst onto base_chunks in O(1) RAM."""
    ov = _ensure_finite_pcm_1d(overlay_unit, "iter_mixed_overlay_chunks")
    _ensure_finite_scalars(
        "iter_mixed_overlay_chunks",
        continuous_gain=continuous_gain,
        burst_gain=burst_gain,
    )
    ov_len = len(ov)
    cursor = 0
    for chunk in base_chunks:
        c64 = _ensure_finite_pcm_1d(chunk, "iter_mixed_overlay_chunks(base)").copy()
        n = len(c64)
        if n == 0:
            continue
        if continuous_gain != 0.0 and ov_len > 0:
            idx = (np.arange(cursor, cursor + n, dtype=np.int64)) % ov_len
            c64 = c64 + float(continuous_gain) * ov[idx]
        if burst_start_sample is not None and burst_samples > 0 and burst_gain != 0.0 and ov_len > 0:
            b_end = burst_start_sample + burst_samples
            ov_start = max(cursor, burst_start_sample)
            ov_end = min(cursor + n, b_end)
            if ov_end > ov_start:
                local_s = ov_start - cursor
                local_e = ov_end - cursor
                b_idx = (np.arange(ov_start - burst_start_sample, ov_end - burst_start_sample, dtype=np.int64)) % ov_len
                c64[local_s:local_e] = c64[local_s:local_e] + float(burst_gain) * ov[b_idx]
        cursor += n
        yield np.clip(c64, -1.0, 1.0).astype(np.float32)


def analyze_windowed_beacon_chunks(
    chunk_iter: Iterator[np.ndarray],
    target_hz: float = B_TONE_HZ,
    *,
    sr: int = SAMPLE_RATE,
    med_win_sec: float = B_MED_WIN_SEC,
    med_hop_sec: float = B_MED_HOP_SEC,
    med_sig_band_hz: float = B_MED_SIG_BAND_HZ,
    med_snr_alarm_db: float = B_MED_SNR_ALARM_DB,
    med_abs_alarm_dbfs: float = B_MED_ABS_ALARM_DBFS,
    short_win_ms: float = B_SHORT_WIN_MS,
    short_hop_ms: float = B_SHORT_HOP_MS,
    short_sig_band_hz: float = B_SHORT_SIG_BAND_HZ,
    short_snr_alarm_db: float = B_SHORT_SNR_ALARM_DB,
    short_abs_alarm_dbfs: float = B_SHORT_ABS_ALARM_DBFS,
) -> dict[str, Any]:
    """Duration-invariant chunked two-scale fixed-window beacon detector (constant O(1) RAM).

    - Medium fixed Hann window (default 4.0s, hop 2.0s): detects sustained/continuous leaks down to <=1% B
      without periodic-loop comb artifacts regardless of total duration (57s, 345s, 1800s+).
    - Short fixed Hann window (default 100ms, hop 25ms): detects localized 100ms bursts down to <=10% B.
    - Validates all inputs and outputs are finite (never silently treats NaN/Inf as clean).
    """
    _ensure_finite_scalars(
        "analyze_windowed_beacon_chunks",
        target_hz=target_hz,
        sr=sr,
        med_win_sec=med_win_sec,
        med_hop_sec=med_hop_sec,
        med_sig_band_hz=med_sig_band_hz,
        med_snr_alarm_db=med_snr_alarm_db,
        med_abs_alarm_dbfs=med_abs_alarm_dbfs,
        short_win_ms=short_win_ms,
        short_hop_ms=short_hop_ms,
        short_sig_band_hz=short_sig_band_hz,
        short_snr_alarm_db=short_snr_alarm_db,
        short_abs_alarm_dbfs=short_abs_alarm_dbfs,
    )
    if sr <= 0 or med_win_sec <= 0 or med_hop_sec <= 0 or short_win_ms <= 0 or short_hop_ms <= 0:
        raise ValueError("analyze_windowed_beacon_chunks: invalid positive parameter")

    med_win = max(1024, int(round(sr * med_win_sec)))
    med_hop = max(256, int(round(sr * med_hop_sec)))
    med_window = np.hanning(med_win).astype(np.float64)
    med_scale = float(np.sum(med_window, dtype=np.float64)) / 2.0
    med_freqs = np.fft.rfftfreq(med_win, d=1.0 / float(sr))
    med_sig_mask = (med_freqs >= target_hz - med_sig_band_hz) & (med_freqs <= target_hz + med_sig_band_hz)
    med_nbr_mask = ((med_freqs >= target_hz - 140.0) & (med_freqs <= target_hz - 30.0)) | (
        (med_freqs >= target_hz + 30.0) & (med_freqs <= target_hz + 140.0)
    )

    short_win = max(256, int(round(sr * short_win_ms / 1000.0)))
    short_hop = max(64, int(round(sr * short_hop_ms / 1000.0)))
    short_window = np.hanning(short_win).astype(np.float64)
    short_scale = float(np.sum(short_window, dtype=np.float64)) / 2.0
    short_freqs = np.fft.rfftfreq(short_win, d=1.0 / float(sr))
    short_sig_mask = (short_freqs >= target_hz - short_sig_band_hz) & (short_freqs <= target_hz + short_sig_band_hz)
    short_nbr_mask = ((short_freqs >= target_hz - 200.0) & (short_freqs <= target_hz - 40.0)) | (
        (short_freqs >= target_hz + 40.0) & (short_freqs <= target_hz + 200.0)
    )

    med_buf = np.zeros(0, dtype=np.float64)
    med_offset = 0
    short_buf = np.zeros(0, dtype=np.float64)
    short_offset = 0
    total_samples = 0

    med_count = 0
    med_alarm_count = 0
    med_worst_snr_db = -120.0
    med_worst_snr_dbfs = -120.0
    med_worst_snr_sec = 0.0
    med_worst_dbfs = -120.0
    med_worst_dbfs_snr = -120.0
    med_worst_dbfs_sec = 0.0
    med_alarm_worst_dbfs = -120.0
    med_alarm_worst_snr = -120.0

    short_count = 0
    short_alarm_count = 0
    short_worst_snr_db = -120.0
    short_worst_snr_dbfs = -120.0
    short_worst_snr_sec = 0.0
    short_worst_dbfs = -120.0
    short_worst_dbfs_snr = -120.0
    short_worst_dbfs_sec = 0.0
    short_alarm_worst_dbfs = -120.0
    short_alarm_worst_snr = -120.0

    def _process_med_frame(frame: np.ndarray, start_sample: int) -> None:
        nonlocal med_count, med_alarm_count
        nonlocal med_worst_snr_db, med_worst_snr_dbfs, med_worst_snr_sec
        nonlocal med_worst_dbfs, med_worst_dbfs_snr, med_worst_dbfs_sec
        nonlocal med_alarm_worst_dbfs, med_alarm_worst_snr
        spec = np.abs(np.fft.rfft(frame * med_window))
        if not bool(np.all(np.isfinite(spec))):
            raise ValueError("analyze_windowed_beacon_chunks: non-finite medium-window spectrum")
        peak = float(np.max(spec[med_sig_mask]))
        nbr = float(np.mean(spec[med_nbr_mask], dtype=np.float64))
        snr_ratio = peak / (nbr + 1e-12)
        snr_db = 20.0 * math.log10(max(snr_ratio, 1e-12))
        amp_est = peak / max(med_scale, 1e-12)
        tone_dbfs = 20.0 * math.log10(max(amp_est / math.sqrt(2.0), 1e-12))
        _ensure_finite_scalars("analyze_windowed_beacon_chunks(med)", snr_db=snr_db, tone_dbfs=tone_dbfs)
        start_sec = start_sample / float(sr)
        if med_count == 0 or snr_db > med_worst_snr_db:
            med_worst_snr_db = snr_db
            med_worst_snr_dbfs = tone_dbfs
            med_worst_snr_sec = start_sec
        if med_count == 0 or tone_dbfs > med_worst_dbfs:
            med_worst_dbfs = tone_dbfs
            med_worst_dbfs_snr = snr_db
            med_worst_dbfs_sec = start_sec
        med_count += 1
        if snr_db >= med_snr_alarm_db and tone_dbfs >= med_abs_alarm_dbfs:
            med_alarm_count += 1
            if tone_dbfs > med_alarm_worst_dbfs:
                med_alarm_worst_dbfs = tone_dbfs
            if snr_db > med_alarm_worst_snr:
                med_alarm_worst_snr = snr_db

    def _process_short_batch(buf: np.ndarray, buf_start: int, starts: list[int]) -> None:
        nonlocal short_count, short_alarm_count
        nonlocal short_worst_snr_db, short_worst_snr_dbfs, short_worst_snr_sec
        nonlocal short_worst_dbfs, short_worst_dbfs_snr, short_worst_dbfs_sec
        nonlocal short_alarm_worst_dbfs, short_alarm_worst_snr
        if not starts:
            return
        starts_arr = np.asarray(starts, dtype=np.int64)
        frames = np.lib.stride_tricks.sliding_window_view(buf, short_win)[starts_arr]
        specs = np.abs(np.fft.rfft(frames * short_window, axis=1))
        if not bool(np.all(np.isfinite(specs))):
            raise ValueError("analyze_windowed_beacon_chunks: non-finite short-window spectrum")
        peaks = np.max(specs[:, short_sig_mask], axis=1)
        nbrs = np.mean(specs[:, short_nbr_mask], axis=1, dtype=np.float64)
        snr_ratios = peaks / (nbrs + 1e-12)
        snr_dbs = 20.0 * np.log10(np.maximum(snr_ratios, 1e-12))
        amps = peaks / max(short_scale, 1e-12)
        dbfs_vals = 20.0 * np.log10(np.maximum(amps / math.sqrt(2.0), 1e-12))
        if not (bool(np.all(np.isfinite(snr_dbs))) and bool(np.all(np.isfinite(dbfs_vals)))):
            raise ValueError("analyze_windowed_beacon_chunks: non-finite short-window metrics")

        idx_max_snr = int(np.argmax(snr_dbs))
        cand_snr = float(snr_dbs[idx_max_snr])
        cand_snr_dbfs = float(dbfs_vals[idx_max_snr])
        cand_snr_sec = (buf_start + int(starts_arr[idx_max_snr])) / float(sr)
        if short_count == 0 or cand_snr > short_worst_snr_db:
            short_worst_snr_db = cand_snr
            short_worst_snr_dbfs = cand_snr_dbfs
            short_worst_snr_sec = cand_snr_sec

        idx_max_dbfs = int(np.argmax(dbfs_vals))
        cand_dbfs = float(dbfs_vals[idx_max_dbfs])
        cand_dbfs_snr = float(snr_dbs[idx_max_dbfs])
        cand_dbfs_sec = (buf_start + int(starts_arr[idx_max_dbfs])) / float(sr)
        if short_count == 0 or cand_dbfs > short_worst_dbfs:
            short_worst_dbfs = cand_dbfs
            short_worst_dbfs_snr = cand_dbfs_snr
            short_worst_dbfs_sec = cand_dbfs_sec

        alarm_mask = (snr_dbs >= short_snr_alarm_db) & (dbfs_vals >= short_abs_alarm_dbfs)
        n_alarms = int(np.sum(alarm_mask))
        if n_alarms > 0:
            short_alarm_count += n_alarms
            short_alarm_worst_dbfs = max(short_alarm_worst_dbfs, float(np.max(dbfs_vals[alarm_mask])))
            short_alarm_worst_snr = max(short_alarm_worst_snr, float(np.max(snr_dbs[alarm_mask])))
        short_count += len(starts_arr)

    for chunk in chunk_iter:
        c64 = _ensure_finite_pcm_1d(chunk, "analyze_windowed_beacon_chunks(chunk)")
        if c64.size == 0:
            continue
        total_samples += len(c64)

        # Medium window stream
        med_buf = np.concatenate((med_buf, c64)) if med_buf.size else c64
        pos = 0
        while pos + med_win <= len(med_buf):
            _process_med_frame(med_buf[pos : pos + med_win], med_offset + pos)
            pos += med_hop
        if pos > 0:
            med_buf = med_buf[pos:]
            med_offset += pos

        # Short window stream
        short_buf = np.concatenate((short_buf, c64)) if short_buf.size else c64
        if len(short_buf) >= short_win:
            s_starts = list(range(0, len(short_buf) - short_win + 1, short_hop))
            _process_short_batch(short_buf, short_offset, s_starts)
            consume = s_starts[-1] + short_hop
            short_buf = short_buf[consume:]
            short_offset += consume

    # Include final tail-aligned window if residual samples remained
    if len(med_buf) >= med_win:
        _process_med_frame(med_buf[-med_win:], med_offset + len(med_buf) - med_win)
    if len(short_buf) >= short_win:
        _process_short_batch(short_buf, short_offset, [len(short_buf) - short_win])

    med_alarmed = med_alarm_count > 0
    short_alarmed = short_alarm_count > 0
    alarmed = bool(med_alarmed or short_alarmed)
    return {
        "target_hz": float(target_hz),
        "total_samples": int(total_samples),
        "duration_sec": round(total_samples / float(sr), 3),
        "alarmed": alarmed,
        "medium_window": {
            "win_sec": float(med_win_sec),
            "hop_sec": float(med_hop_sec),
            "sig_band_hz": float(med_sig_band_hz),
            "snr_alarm_db": float(med_snr_alarm_db),
            "abs_alarm_dbfs": float(med_abs_alarm_dbfs),
            "window_count": med_count,
            "alarm_window_count": med_alarm_count,
            "alarmed": med_alarmed,
            "worst_snr_db": round(med_worst_snr_db, 2),
            "worst_snr_tone_dbfs": round(med_worst_snr_dbfs, 2),
            "worst_snr_window_start_sec": round(med_worst_snr_sec, 2),
            "worst_tone_dbfs": round(med_worst_dbfs, 2),
            "worst_tone_snr_db": round(med_worst_dbfs_snr, 2),
            "worst_tone_window_start_sec": round(med_worst_dbfs_sec, 2),
            "alarm_worst_tone_dbfs": round(med_alarm_worst_dbfs, 2) if med_alarmed else None,
            "alarm_worst_snr_db": round(med_alarm_worst_snr, 2) if med_alarmed else None,
        },
        "short_window": {
            "win_ms": float(short_win_ms),
            "hop_ms": float(short_hop_ms),
            "sig_band_hz": float(short_sig_band_hz),
            "snr_alarm_db": float(short_snr_alarm_db),
            "abs_alarm_dbfs": float(short_abs_alarm_dbfs),
            "window_count": short_count,
            "alarm_window_count": short_alarm_count,
            "alarmed": short_alarmed,
            "worst_snr_db": round(short_worst_snr_db, 2),
            "worst_snr_tone_dbfs": round(short_worst_snr_dbfs, 2),
            "worst_snr_window_start_sec": round(short_worst_snr_sec, 2),
            "worst_tone_dbfs": round(short_worst_dbfs, 2),
            "worst_tone_snr_db": round(short_worst_dbfs_snr, 2),
            "worst_tone_window_start_sec": round(short_worst_dbfs_sec, 2),
            "alarm_worst_tone_dbfs": round(short_alarm_worst_dbfs, 2) if short_alarmed else None,
            "alarm_worst_snr_db": round(short_alarm_worst_snr, 2) if short_alarmed else None,
        },
    }


def evaluate_b_beacon_windowed_controls(
    *,
    real_chunks_factory: Callable[[], Iterator[np.ndarray]],
    pos_b_chunks_factory: Callable[[], Iterator[np.ndarray]],
    pure_a_loop_unit: np.ndarray,
    b_tone_unit: np.ndarray,
    total_samples: int,
    target_hz: float = B_TONE_HZ,
    sr: int = SAMPLE_RATE,
    cont_gain: float = B_LOW_RATIO_CONT_GAIN,
    burst_gain: float = B_LOW_RATIO_BURST_GAIN,
    burst_ms: float = B_LOW_RATIO_BURST_MS,
    pos_relative_margin_db: float = B_POS_RELATIVE_MARGIN_DB,
) -> dict[str, Any]:
    """Run all 5 chunked duration-invariant B-beacon evaluations and controls in constant RAM:
    1) Pure A equal-length loop negative control -> MUST NOT alarm
    2) Real captured Tab A WAV -> MUST NOT alarm
    3) Real Stage 2a Tab B positive control -> MUST alarm and beat real A by >= 20 dB
    4) Low-ratio continuous 1% B mixed into real A -> MUST alarm
    5) Low-ratio localized 100ms 10% B burst mixed into real A -> MUST alarm
    """
    _ensure_finite_pcm_1d(pure_a_loop_unit, "evaluate_b_beacon_windowed_controls(pure_a_loop_unit)")
    _ensure_finite_pcm_1d(b_tone_unit, "evaluate_b_beacon_windowed_controls(b_tone_unit)")
    if total_samples <= 0:
        raise ValueError("evaluate_b_beacon_windowed_controls: total_samples must be positive")

    pure_a_neg = analyze_windowed_beacon_chunks(
        iter_looped_pcm_chunks(pure_a_loop_unit, total_samples),
        target_hz=target_hz,
        sr=sr,
    )
    real_eval = analyze_windowed_beacon_chunks(
        real_chunks_factory(),
        target_hz=target_hz,
        sr=sr,
    )
    pos_b_eval = analyze_windowed_beacon_chunks(
        pos_b_chunks_factory(),
        target_hz=target_hz,
        sr=sr,
    )
    low_1pct_cont = analyze_windowed_beacon_chunks(
        iter_mixed_overlay_chunks(
            real_chunks_factory(),
            b_tone_unit,
            continuous_gain=cont_gain,
        ),
        target_hz=target_hz,
        sr=sr,
    )
    burst_samples = max(1, int(round(sr * burst_ms / 1000.0)))
    burst_start = max(0, min(total_samples - burst_samples, int(round(total_samples * 0.55))))
    low_100ms_10pct = analyze_windowed_beacon_chunks(
        iter_mixed_overlay_chunks(
            real_chunks_factory(),
            b_tone_unit,
            burst_start_sample=burst_start,
            burst_samples=burst_samples,
            burst_gain=burst_gain,
        ),
        target_hz=target_hz,
        sr=sr,
    )

    pos_med_dbfs_delta = round(
        pos_b_eval["medium_window"]["worst_tone_dbfs"] - real_eval["medium_window"]["worst_tone_dbfs"], 2
    )
    pos_short_dbfs_delta = round(
        pos_b_eval["short_window"]["worst_tone_dbfs"] - real_eval["short_window"]["worst_tone_dbfs"], 2
    )
    pos_med_snr_delta = round(
        pos_b_eval["medium_window"]["worst_snr_db"] - real_eval["medium_window"]["worst_snr_db"], 2
    )
    _ensure_finite_scalars(
        "evaluate_b_beacon_windowed_controls(deltas)",
        pos_med_dbfs_delta=pos_med_dbfs_delta,
        pos_short_dbfs_delta=pos_short_dbfs_delta,
        pos_med_snr_delta=pos_med_snr_delta,
    )

    pure_a_neg_ok = not bool(pure_a_neg["alarmed"])
    real_no_alarm_ok = not bool(real_eval["alarmed"])
    pos_b_alarm_ok = bool(pos_b_eval["medium_window"]["alarmed"] and pos_b_eval["short_window"]["alarmed"])
    pos_relative_margin_ok = bool(
        pos_med_dbfs_delta >= pos_relative_margin_db
        and pos_short_dbfs_delta >= pos_relative_margin_db
        and pos_med_snr_delta >= pos_relative_margin_db
    )
    low_1pct_cont_alarm_ok = bool(low_1pct_cont["alarmed"] and low_1pct_cont["medium_window"]["alarmed"])
    low_100ms_10pct_alarm_ok = bool(low_100ms_10pct["alarmed"] and low_100ms_10pct["short_window"]["alarmed"])

    all_controls_pass = bool(
        pure_a_neg_ok
        and real_no_alarm_ok
        and pos_b_alarm_ok
        and pos_relative_margin_ok
        and low_1pct_cont_alarm_ok
        and low_100ms_10pct_alarm_ok
    )
    return {
        "target_hz": float(target_hz),
        "total_samples": int(total_samples),
        "duration_sec": round(total_samples / float(sr), 3),
        "relative_deltas_vs_pos_b_db": {
            "medium_worst_tone_dbfs_delta": pos_med_dbfs_delta,
            "short_worst_tone_dbfs_delta": pos_short_dbfs_delta,
            "medium_worst_snr_db_delta": pos_med_snr_delta,
            "required_min_delta_db": float(pos_relative_margin_db),
        },
        "pure_a_loop_negative_control": pure_a_neg,
        "real_captured_wav": real_eval,
        "tab_b_positive_control": pos_b_eval,
        "low_ratio_1pct_continuous_b_positive_control": {
            "gain": float(cont_gain),
            **low_1pct_cont,
        },
        "low_ratio_100ms_10pct_b_positive_control": {
            "gain": float(burst_gain),
            "burst_ms": float(burst_ms),
            "burst_start_sec": round(burst_start / float(sr), 2),
            **low_100ms_10pct,
        },
        "checks": {
            "pure_a_loop_negative_no_alarm": pure_a_neg_ok,
            "real_captured_no_alarm": real_no_alarm_ok,
            "tab_b_positive_alarmed": pos_b_alarm_ok,
            "positive_relative_margin_ge_20db": pos_relative_margin_ok,
            "low_ratio_1pct_continuous_b_alarmed": low_1pct_cont_alarm_ok,
            "low_ratio_100ms_10pct_b_alarmed": low_100ms_10pct_alarm_ok,
        },
        "all_controls_pass": all_controls_pass,
    }


def read_macos_volume() -> str | None:
    try:
        res = subprocess.run(
            ["osascript", "-e", "get volume settings"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return None


def find_profile_processes(profile_dir: str) -> list[dict[str, Any]]:
    found = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = " ".join(proc.info.get("cmdline") or [])
            if profile_dir in cmd:
                found.append({"pid": proc.info["pid"], "name": proc.info["name"]})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def build_chrome_ignore_default_args(*, normal_background: bool) -> list[str]:
    """Build Playwright ignore_default_args (always exclude --mute-audio; exclude background overrides when enabled)."""
    ignored = ["--mute-audio"]
    if normal_background:
        ignored.extend(NORMAL_BACKGROUND_EXCLUDED_FLAGS)
    return ignored


def parse_chrome_cmdline_audit(cmdline: list[str], profile_dir: str) -> dict[str, bool]:
    """Audit Chrome main-process argv strictly as booleans (never leaks paths or raw argv)."""
    has_type_flag = any(arg.startswith("--type=") for arg in cmdline)
    target_real = os.path.realpath(profile_dir)
    matches_profile = False
    for i, arg in enumerate(cmdline):
        if arg.startswith("--user-data-dir="):
            val = arg.split("=", 1)[1]
            if val == profile_dir or os.path.realpath(val) == target_real:
                matches_profile = True
                break
        elif arg == "--user-data-dir" and i + 1 < len(cmdline):
            val = cmdline[i + 1]
            if val == profile_dir or os.path.realpath(val) == target_real:
                matches_profile = True
                break
    is_main_for_profile = bool(matches_profile and not has_type_flag)
    return {
        "found_browser_process": is_main_for_profile,
        "matches_temp_profile": matches_profile,
        "has_headless_new": "--headless=new" in cmdline,
        "has_disable_audio_output": "--disable-audio-output" in cmdline,
        "has_mute_audio": "--mute-audio" in cmdline,
        "has_load_extension": any(arg.startswith("--load-extension=") for arg in cmdline),
        "has_disable_background_timer_throttling": "--disable-background-timer-throttling" in cmdline,
        "has_disable_backgrounding_occluded_windows": "--disable-backgrounding-occluded-windows" in cmdline,
        "has_disable_renderer_backgrounding": "--disable-renderer-backgrounding" in cmdline,
    }


def audit_chrome_cmdline(profile_dir: str) -> dict[str, bool]:
    """Inspect launched Chrome for Testing main-process argv for temp profile & flag compliance (booleans only)."""
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmdline = proc.info.get("cmdline") or []
            if not cmdline:
                continue
            audit = parse_chrome_cmdline_audit(cmdline, profile_dir)
            if audit["found_browser_process"]:
                return audit
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return parse_chrome_cmdline_audit([], profile_dir)


class MockFeishuServer:
    """Local loopback mock Feishu server verifying HMAC-SHA256 signatures and recording payloads."""

    def __init__(self, secret: str) -> None:
        self.secret = secret
        self.port = find_free_port()
        self.received: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                recv_mono = time.monotonic()
                body = json.loads(raw.decode("utf-8"))
                ts = str(body.get("timestamp", ""))
                sign = str(body.get("sign", ""))
                expected_sign = compute_feishu_sign(ts, parent.secret) if parent.secret else ""
                sign_ok = (sign == expected_sign) if parent.secret else True
                content_text = visible_text(body)
                with parent._lock:
                    parent.received.append(
                        {
                            "received_mono": recv_mono,
                            "sign_ok": sign_ok,
                            "text": content_text,
                        }
                    )
                resp = json.dumps({"code": 0, "msg": "success"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format, *args):
                return

        self._httpd = HTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mock-feishu-hook"

    def snapshot_received(self, start_idx: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.received[start_idx:])

    def count(self) -> int:
        with self._lock:
            return len(self.received)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


class LocalMediaServers:
    """Two loopback-only HTTP media servers (Origin A and Origin B) serving test pages & WAV audio."""

    def __init__(self, wav_a: bytes, wav_b_tone: bytes, *, tab_a_loop: bool = False,
                 source_title: str = "Tab A (Target Mandarin Speech)") -> None:
        if not re.fullmatch(r"[A-Za-z0-9 ()_-]{1,90}", source_title):
            raise ValueError("Expected a plain ASCII test title")
        self.source_title = source_title
        self.port_a = find_free_port()
        self.port_b = find_free_port()
        self.wav_a = wav_a
        self.wav_b_tone = wav_b_tone
        self.tab_a_loop = bool(tab_a_loop)
        self.wav_nav_start = make_tone_wav(NAV_START_TONE_HZ, 15.0)
        self.wav_nav_spa = make_tone_wav(NAV_SPA_TONE_HZ, 15.0)
        self.wav_nav_reload = make_tone_wav(NAV_RELOAD_TONE_HZ, 15.0)
        self.wav_nav_same = make_tone_wav(NAV_SAME_ORIGIN_TONE_HZ, 15.0)
        self.wav_nav_cross = make_tone_wav(NAV_CROSS_ORIGIN_TONE_HZ, 15.0)

        self._lock = threading.Lock()
        self._reload_hits = 0
        self._srv_a: uvicorn.Server | None = None
        self._srv_b: uvicorn.Server | None = None
        self._th_a: threading.Thread | None = None
        self._th_b: threading.Thread | None = None

    def reset_reload_counter(self) -> None:
        with self._lock:
            self._reload_hits = 0

    def _next_reload_hit(self) -> int:
        with self._lock:
            cur = self._reload_hits
            self._reload_hits += 1
            return cur

    @staticmethod
    def _player_html(
        title: str,
        src: str,
        *,
        loop: bool,
        autoplay: bool = False,
        spa_swap_src: str | None = None,
    ) -> str:
        loop_attr = "loop" if loop else ""
        auto_js = "window.__startPlayback().catch(() => {});" if autoplay else ""
        swap_js = (
            f"""
            window.__spaSwap = async () => {{
              history.pushState({{ step: 'spa' }}, '', '/nav-spa-route');
              const au = document.getElementById('au');
              au.src = '{spa_swap_src}';
              au.currentTime = 0;
              await au.play();
              return {{ href: location.href, src: au.src }};
            }};
            """
            if spa_swap_src
            else ""
        )
        return f"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>{title}</title></head>
<body>
  <h1>{title}</h1>
  <audio id="au" src="{src}" {loop_attr} preload="auto"></audio>
  <button id="playBtn">Play</button>
  <script>
    let _ac = null, _analyser = null, _buf = null;
    window.__startPlayback = async (seekSec = 0) => {{
      const au = document.getElementById('au');
      if (!_ac) {{
        _ac = new AudioContext();
        const src = _ac.createMediaElementSource(au);
        _analyser = _ac.createAnalyser();
        _analyser.fftSize = 1024;
        _buf = new Float32Array(_analyser.fftSize);
        src.connect(_analyser);
        _analyser.connect(_ac.destination);
      }}
      if (_ac.state === 'suspended') await _ac.resume();
      au.currentTime = seekSec;
      await au.play();
      return {{ paused: au.paused, currentTime: au.currentTime }};
    }};
    window.__pausePlayback = () => {{
      const au = document.getElementById('au');
      au.pause();
      return {{ paused: au.paused, currentTime: au.currentTime }};
    }};
    window.__playbackStatus = () => {{
      const au = document.getElementById('au');
      let rms = 0;
      if (_analyser && _buf) {{
        _analyser.getFloatTimeDomainData(_buf);
        let s = 0;
        for (let i = 0; i < _buf.length; i++) s += _buf[i] * _buf[i];
        rms = Math.sqrt(s / _buf.length);
      }}
      return {{ paused: au.paused, currentTime: au.currentTime, ended: au.ended, rms, href: location.href }};
    }};
    document.getElementById('playBtn').addEventListener('click', () => window.__startPlayback());
    {swap_js}
    {auto_js}
  </script>
</body>
</html>"""

    def _build_app_a(self) -> FastAPI:
        app = FastAPI()

        @app.get("/health")
        def health() -> dict[str, Any]:
            return {"ok": True, "origin": "A", "port": self.port_a}

        @app.get("/audio/a.wav")
        def audio_a() -> Response:
            return Response(content=self.wav_a, media_type="audio/wav")

        @app.get("/audio/b_tone.wav")
        def audio_b_tone() -> Response:
            return Response(content=self.wav_b_tone, media_type="audio/wav")

        @app.get("/audio/nav_start.wav")
        def audio_nav_start() -> Response:
            return Response(content=self.wav_nav_start, media_type="audio/wav")

        @app.get("/audio/nav_spa.wav")
        def audio_nav_spa() -> Response:
            return Response(content=self.wav_nav_spa, media_type="audio/wav")

        @app.get("/audio/nav_reload.wav")
        def audio_nav_reload() -> Response:
            return Response(content=self.wav_nav_reload, media_type="audio/wav")

        @app.get("/audio/nav_same.wav")
        def audio_nav_same() -> Response:
            return Response(content=self.wav_nav_same, media_type="audio/wav")

        @app.get("/tab-a")
        def page_tab_a() -> Response:
            return Response(
                content=self._player_html(
                    self.source_title, "/audio/a.wav", loop=self.tab_a_loop
                ),
                media_type="text/html",
                headers={"Cache-Control": "no-store"},
            )

        @app.get("/tab-b")
        def page_tab_b() -> Response:
            return Response(
                content=self._player_html(
                    "Tab B (Same-Origin Speech + 4871Hz Tone)", "/audio/b_tone.wav", loop=True
                ),
                media_type="text/html",
                headers={"Cache-Control": "no-store"},
            )

        @app.get("/nav-start")
        def page_nav_start() -> Response:
            return Response(
                content=self._player_html(
                    "Tab A Nav Start (1531Hz)",
                    "/audio/nav_start.wav",
                    loop=True,
                    autoplay=True,
                    spa_swap_src="/audio/nav_spa.wav",
                ),
                media_type="text/html",
                headers={"Cache-Control": "no-store"},
            )

        @app.get("/nav-reload")
        def page_nav_reload() -> Response:
            hit = self._next_reload_hit()
            if hit == 0:
                html = self._player_html(
                    "Tab A Reload Initial (1531Hz)",
                    "/audio/nav_start.wav",
                    loop=True,
                    autoplay=True,
                )
            else:
                html = self._player_html(
                    "Tab A Reloaded (2333Hz)",
                    "/audio/nav_reload.wav",
                    loop=True,
                    autoplay=True,
                )
            return Response(
                content=html,
                media_type="text/html",
                headers={"Cache-Control": "no-store"},
            )

        @app.get("/nav-same-origin")
        def page_nav_same() -> Response:
            return Response(
                content=self._player_html(
                    "Tab A Same-Origin Nav (2633Hz)",
                    "/audio/nav_same.wav",
                    loop=True,
                    autoplay=True,
                ),
                media_type="text/html",
                headers={"Cache-Control": "no-store"},
            )

        return app

    def _build_app_b(self) -> FastAPI:
        app = FastAPI()

        @app.get("/health")
        def health() -> dict[str, Any]:
            return {"ok": True, "origin": "B", "port": self.port_b}

        @app.get("/audio/nav_cross.wav")
        def audio_nav_cross() -> Response:
            return Response(content=self.wav_nav_cross, media_type="audio/wav")

        @app.get("/nav-cross-origin")
        def page_nav_cross() -> Response:
            return Response(
                content=self._player_html(
                    "Tab A Cross-Origin Nav (3571Hz)",
                    "/audio/nav_cross.wav",
                    loop=True,
                    autoplay=True,
                ),
                media_type="text/html",
                headers={"Cache-Control": "no-store"},
            )

        return app

    def start(self) -> None:
        cfg_a = uvicorn.Config(self._build_app_a(), host="127.0.0.1", port=self.port_a, log_level="error")
        cfg_b = uvicorn.Config(self._build_app_b(), host="127.0.0.1", port=self.port_b, log_level="error")
        self._srv_a = uvicorn.Server(cfg_a)
        self._srv_b = uvicorn.Server(cfg_b)
        self._th_a = threading.Thread(target=self._srv_a.run, daemon=True)
        self._th_b = threading.Thread(target=self._srv_b.run, daemon=True)
        self._th_a.start()
        self._th_b.start()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if self._srv_a.started and self._srv_b.started:
                return
            time.sleep(0.05)
        raise RuntimeError("Local media test servers did not start in time")

    def stop(self) -> None:
        if self._srv_a:
            self._srv_a.should_exit = True
        if self._srv_b:
            self._srv_b.should_exit = True
        if self._th_a:
            self._th_a.join(timeout=3.0)
        if self._th_b:
            self._th_b.join(timeout=3.0)


class DummyTabAudioFeeder:
    """Holds an unrelated active non-extension tab_audio session to test extension busy rejection."""

    def __init__(self, base_url: str, ws_base: str, source_label: str = "占用对照-非扩展会话") -> None:
        self.base_url = base_url
        self.ws_base = ws_base
        self.source_label = source_label
        self.session_id: str | None = None
        self.chunks_sent = 0
        self.closed_unexpectedly = False
        self.error: str | None = None
        self._stop_ev = threading.Event()
        self._ready_ev = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, timeout: float = 8.0) -> str:
        self._thread = threading.Thread(target=self._run_thread, daemon=True)
        self._thread.start()
        if not self._ready_ev.wait(timeout=timeout):
            raise RuntimeError("DummyTabAudioFeeder failed to connect in time")
        if self.error or not self.session_id:
            raise RuntimeError(f"DummyTabAudioFeeder start error: {self.error}")
        return self.session_id

    def stop(self, timeout: float = 6.0) -> None:
        self._stop_ev.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    def _run_thread(self) -> None:
        try:
            asyncio.run(self._async_run())
        except Exception as exc:
            self.error = str(exc)
            self._ready_ev.set()

    async def _async_run(self) -> None:
        async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0, trust_env=False) as client:
            r = await client.post("/api/sessions/tab/start", json={"source_label": self.source_label})
            r.raise_for_status()
            self.session_id = str(r.json()["session"]["id"])

        chunk_samples = int(SAMPLE_RATE * 0.1)
        t = np.arange(chunk_samples, dtype=np.float32) / float(SAMPLE_RATE)
        tone_pcm = (0.08 * np.sin(2.0 * math.pi * 440.0 * t) * 32767.0).astype("<i2").tobytes()

        ws_url = f"{self.ws_base}/ws/tab-audio?session_id={self.session_id}&sample_rate={SAMPLE_RATE}&fmt=int16"
        try:
            async with websockets.connect(ws_url, additional_headers={"Origin": self.base_url}) as ws:
                self._ready_ev.set()
                while not self._stop_ev.is_set():
                    await ws.send(tone_pcm)
                    self.chunks_sent += 1
                    await asyncio.sleep(0.1)
                await ws.send(json.dumps({"type": "stop", "reason": "占用对照测试正常结束"}))
        except Exception as exc:
            if not self._stop_ev.is_set():
                self.closed_unexpectedly = True
                self.error = str(exc)
            self._ready_ev.set()


def probe_ws_extension_rejection(
    ws_url: str,
    *,
    origin: str,
    binding_id: str | None = None,
    send_raw_binary: bool = False,
) -> dict[str, Any]:
    """Run an isolated WS auth/audio probe in a separate thread (safe inside sync_playwright)."""
    result: dict[str, Any] = {}

    async def _run() -> dict[str, Any]:
        out: dict[str, Any] = {
            "connected": False,
            "hello_received": False,
            "response_type": None,
            "response_code": None,
            "rejected": False,
            "close_code": None,
        }
        try:
            async with websockets.connect(ws_url, additional_headers={"Origin": origin}, open_timeout=5.0) as ws:
                out["connected"] = True
                hello_raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                hello = json.loads(hello_raw) if isinstance(hello_raw, str) else {}
                out["hello_received"] = hello.get("type") == "hello"
                if send_raw_binary:
                    await ws.send(b"\x00\x00" * 1600)
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "auth",
                                "action": "capture",
                                "binding_id": binding_id or "ext_0000000000000000",
                                "client_nonce": "a" * 64,
                                "client_proof": "b" * 64,
                                "sample_rate": SAMPLE_RATE,
                                "fmt": "int16",
                            }
                        )
                    )
                try:
                    resp_raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                    if isinstance(resp_raw, str):
                        resp = json.loads(resp_raw)
                        out["response_type"] = resp.get("type")
                        out["response_code"] = resp.get("code")
                        if resp.get("type") == "error":
                            out["rejected"] = True
                except websockets.ConnectionClosed as cc:
                    out["rejected"] = True
                    out["close_code"] = cc.code
                try:
                    await asyncio.wait_for(ws.wait_closed(), timeout=2.0)
                    out["close_code"] = ws.close_code
                except Exception:
                    pass
                if out["close_code"] in (1008, 1003, 1009, 1011) or out["response_type"] == "error":
                    out["rejected"] = True
        except websockets.InvalidStatus as exc:
            out["rejected"] = True
            out["http_status"] = getattr(exc.response, "status_code", None)
        except websockets.ConnectionClosed as cc:
            out["rejected"] = True
            out["close_code"] = cc.code
        except Exception as exc:
            out["rejected"] = True
            out["error"] = type(exc).__name__
        return out

    def _worker() -> None:
        result.update(asyncio.run(_run()))

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    th.join(timeout=12.0)
    return result


def wait_server_ready(client: httpx.Client, timeout: float = 35.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_err = ""
    while time.monotonic() < deadline:
        try:
            r = client.get("/api/health")
            if r.status_code == 200:
                return r.json()
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.3)
    raise RuntimeError(f"TingBiao production server startup timed out: {last_err}")


def wait_live_state(
    client: httpx.Client,
    predicate: Callable[[dict[str, Any]], bool],
    timeout: float = 10.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        r = client.get("/api/health")
        if r.status_code == 200:
            last = r.json().get("live") or {}
            if predicate(last):
                return last
        time.sleep(0.15)
    return last


def wait_session_finalized(
    client: httpx.Client,
    session_id: str,
    timeout: float = 12.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        r = client.get(f"/api/sessions/{session_id}")
        if r.status_code == 200:
            last = r.json()
            st = (last.get("session") or {}).get("status")
            if st in {"completed", "failed", "recovered"}:
                return last
        time.sleep(0.2)
    return last


def wait_notifications_settled(
    client: httpx.Client,
    session_id: str,
    timeout: float = 5.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        r = client.get(f"/api/sessions/{session_id}")
        if r.status_code == 200:
            last = r.json()
            notifs = last.get("notifications") or []
            if all(n.get("status") not in {"pending", "retrying"} for n in notifs):
                return last
        time.sleep(0.2)
    return last


def list_session_ids(client: httpx.Client) -> set[str]:
    r = client.get("/api/sessions?limit=200")
    r.raise_for_status()
    return {str(s["id"]) for s in (r.json().get("sessions") or [])}


def trigger_execute_action(ctx: Any, page: Page) -> None:
    """Invoke the manifest _execute_action shortcut (MacCtrl+Shift+U) via CDP Input.dispatchKeyEvent."""
    page.bring_to_front()
    time.sleep(0.15)
    cdp = ctx.new_cdp_session(page)
    try:
        cdp.send(
            "Input.dispatchKeyEvent",
            {
                "type": "rawKeyDown",
                "modifiers": 2 | 8,  # Control + Shift
                "windowsVirtualKeyCode": 85,  # 'U'
                "nativeVirtualKeyCode": 32,  # macOS kVK_ANSI_U
                "key": "U",
                "code": "KeyU",
            },
        )
        cdp.send(
            "Input.dispatchKeyEvent",
            {
                "type": "keyUp",
                "modifiers": 2 | 8,
                "windowsVirtualKeyCode": 85,
                "nativeVirtualKeyCode": 32,
                "key": "U",
                "code": "KeyU",
            },
        )
    finally:
        cdp.detach()


def get_extension_state(options_page: Page) -> dict[str, Any]:
    """Read-only inspection of extension public state, action badge, and offscreen count."""
    return options_page.evaluate(
        """async () => {
          const state = await new Promise((resolve) =>
            chrome.runtime.sendMessage({ type: 'options:getState' }, resolve)
          );
          const badgeText = await chrome.action.getBadgeText({});
          const contexts = chrome.runtime.getContexts
            ? await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] })
            : [];
          return {
            ok: Boolean(state && state.ok),
            pairing: state ? state.pairing : null,
            uiStatus: state ? state.uiStatus : null,
            badgeText: badgeText || '',
            offscreenCount: contexts.length,
          };
        }"""
    )


def wait_extension_state(
    options_page: Page,
    predicate: Callable[[dict[str, Any]], bool],
    timeout: float = 8.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        try:
            last = get_extension_state(options_page)
            if predicate(last):
                return last
        except Exception:
            pass
        time.sleep(0.15)
    return last


def poll_ui_condition(
    desc: str,
    check_fn: Callable[[], bool],
    *,
    timeout: float = 6.0,
    interval: float = 0.15,
    raise_on_timeout: bool = True,
) -> bool:
    """Bounded Python polling for DOM state without Playwright wait_for_function eval (strict CSP safe)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if check_fn():
                return True
        except Exception:
            pass
        time.sleep(interval)
    try:
        if check_fn():
            return True
    except Exception:
        pass
    if raise_on_timeout:
        raise TimeoutError(f"Timed out after {timeout:.1f}s waiting for {desc}")
    return False


def locator_text(page: Page, selector: str) -> str:
    try:
        return page.locator(selector).inner_text(timeout=500).strip()
    except Exception:
        return ""


def locator_has_class(page: Page, selector: str, class_name: str) -> bool:
    try:
        cls = page.locator(selector).get_attribute("class", timeout=500) or ""
        return class_name in cls.split()
    except Exception:
        return False


def locator_is_disabled(page: Page, selector: str) -> bool:
    try:
        return bool(page.locator(selector).is_disabled(timeout=500))
    except Exception:
        return False


def get_active_tab_info(options_page: Page) -> dict[str, Any] | None:
    return options_page.evaluate(
        """async () => {
          const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
          const t = tabs && tabs[0];
          if (!t) return null;
          return {
            id: t.id,
            active: Boolean(t.active),
            audible: Boolean(t.audible),
            mutedInfo: t.mutedInfo || null,
          };
        }"""
    )


def get_tab_info_by_id(options_page: Page, tab_id: int) -> dict[str, Any] | None:
    return options_page.evaluate(
        """async (tid) => {
          try {
            const t = await chrome.tabs.get(tid);
            if (!t) return null;
            return {
              id: t.id,
              active: Boolean(t.active),
              audible: Boolean(t.audible),
              mutedInfo: t.mutedInfo || null,
            };
          } catch (_) {
            return null;
          }
        }""",
        tab_id,
    )


def probe_uninvoked_tabcapture(options_page: Page, tab_id: int) -> dict[str, Any]:
    """Negative probe: verify Chrome rejects tabCapture.getMediaStreamId without user action click."""
    return options_page.evaluate(
        """async (tid) => {
          return await new Promise((resolve) => {
            chrome.tabCapture.getMediaStreamId({ targetTabId: tid }, (streamId) => {
              if (chrome.runtime.lastError) {
                resolve({
                  rejected: true,
                  error: chrome.runtime.lastError.message || 'rejected',
                  unexpectedStreamId: false,
                });
              } else {
                resolve({
                  rejected: !streamId,
                  error: null,
                  unexpectedStreamId: Boolean(streamId),
                });
              }
            });
          });
        }""",
        tab_id,
    )


def find_or_open_options_page(ctx: Any, ext_options_url: str) -> Page:
    for p in ctx.pages:
        if not p.is_closed() and p.url.startswith(ext_options_url):
            return p
    p = ctx.new_page()
    p.goto(ext_options_url, wait_until="domcontentloaded")
    p.wait_for_selector("#status-badge")
    return p


def close_pages_matching(ctx: Any, prefixes: tuple[str, ...]) -> int:
    closed = 0
    for p in list(ctx.pages):
        if p.is_closed():
            continue
        if any(p.url.startswith(pref) for pref in prefixes):
            p.close()
            closed += 1
    return closed


def count_pages_matching(ctx: Any, prefixes: tuple[str, ...]) -> int:
    return sum(
        1
        for p in ctx.pages
        if not p.is_closed() and any(p.url.startswith(pref) for pref in prefixes)
    )


def ensure_tab_playing(page: Page) -> dict[str, Any]:
    st = page.evaluate("() => window.__playbackStatus ? window.__playbackStatus() : null")
    if st and st.get("paused"):
        page.evaluate("() => window.__startPlayback()")
        time.sleep(0.2)
        st = page.evaluate("() => window.__playbackStatus()")
    return st or {}


def read_page_visibility(page: Page) -> dict[str, Any]:
    """Read document.visibilityState/hidden via CDP evaluation without bringing page to foreground."""
    return page.evaluate(
        "() => ({ visibilityState: document.visibilityState, hidden: Boolean(document.hidden) })"
    )


def patch_crpage_disable_focus_emulation(cr_page_js: Path) -> int:
    """Strictly verify exact single setFocusEmulationEnabled(true) call in temp crPage.js and remove it."""
    if not cr_page_js.is_file():
        raise RuntimeError(f"Temp Playwright driver missing crPage.js: {cr_page_js.name}")
    content = cr_page_js.read_text(encoding="utf-8")
    total_mentions = content.count("Emulation.setFocusEmulationEnabled")
    exact_matches = content.count(PW_FOCUS_EMULATION_TARGET)
    if total_mentions != 1 or exact_matches != 1:
        raise RuntimeError(
            "Failed to disable Playwright auto focus emulation in temp driver copy: "
            f"expected 1 exact match in crPage.js, got exact={exact_matches}, mentions={total_mentions}"
        )
    patched = content.replace(PW_FOCUS_EMULATION_TARGET, PW_FOCUS_EMULATION_REPLACEMENT, 1)
    if "Emulation.setFocusEmulationEnabled" in patched:
        raise RuntimeError("Temp crPage.js still sends Emulation.setFocusEmulationEnabled")
    cr_page_js.write_text(patched, encoding="utf-8")
    return exact_matches


@contextmanager
def temp_playwright_no_focus_emulation_driver(*, enabled: bool) -> Iterator[dict[str, Any]]:
    """In --normal-background mode, run Playwright from a temp physical copy of driver/package
    with crPage.js's single auto Emulation.setFocusEmulationEnabled(true) call disabled.
    Restores compute_driver_executable and deletes the temp copy on exit; never modifies .venv."""
    if not enabled:
        yield {
            "method": "default_playwright_driver",
            "active": False,
            "crpage_exact_match_count": 0,
            "temp_driver_isolated": False,
        }
        return

    import playwright._impl._transport as pw_transport

    orig_compute = pw_transport.compute_driver_executable
    node_exe, orig_cli = orig_compute()
    orig_cli_path = Path(orig_cli).resolve()
    orig_pkg_dir = orig_cli_path.parent
    if orig_pkg_dir.name != "package" or not orig_cli_path.is_file():
        raise RuntimeError("Unexpected Playwright driver package layout; cannot create temp driver copy")

    tmp_drv_obj = tempfile.TemporaryDirectory(prefix="tingbiao_e15_pw_driver_")
    try:
        tmp_pkg_dir = Path(tmp_drv_obj.name) / "package"
        shutil.copytree(orig_pkg_dir, tmp_pkg_dir)
        tmp_cr_page = tmp_pkg_dir / "lib" / "server" / "chromium" / "crPage.js"
        exact_matches = patch_crpage_disable_focus_emulation(tmp_cr_page)
        tmp_cli_path = tmp_pkg_dir / orig_cli_path.name
        if not tmp_cli_path.is_file():
            raise RuntimeError("Temp Playwright driver copy missing cli.js entrypoint")

        pw_transport.compute_driver_executable = lambda: (node_exe, str(tmp_cli_path))
        yield {
            "method": "temp_playwright_driver_package_copy_without_auto_focus_emulation",
            "active": True,
            "crpage_exact_match_count": exact_matches,
            "temp_driver_isolated": True,
        }
    finally:
        pw_transport.compute_driver_executable = orig_compute
        tmp_drv_obj.cleanup()


def query_tabs_active_same_window_via_sw(
    ctx: Any,
    ext_id: str,
    tab_a_id: int,
    tab_b_id: int,
) -> dict[str, bool]:
    """Query Chrome native chrome.tabs.get from extension SW context; returns booleans only (zero pages opened)."""
    sw = None
    prefix = f"chrome-extension://{ext_id}/"
    for worker in ctx.service_workers:
        if worker.url.startswith(prefix):
            sw = worker
            break
    if sw is None:
        return {
            "sw_available": False,
            "both_tabs_found": False,
            "same_window": False,
            "a_active": False,
            "b_active": False,
        }
    return sw.evaluate(
        """async ([aId, bId]) => {
          try {
            const [ta, tb, captures] = await Promise.all([
              chrome.tabs.get(aId),
              chrome.tabs.get(bId),
              chrome.tabCapture.getCapturedTabs(),
            ]);
            if (!ta || !tb) {
              return {
                sw_available: true,
                both_tabs_found: false,
                same_window: false,
                a_active: false,
                b_active: false,
              };
            }
            const active = captures.filter(c => c.status === "active");
            return {
              sw_available: true,
              both_tabs_found: true,
              same_window: Boolean(ta.windowId === tb.windowId),
              a_active: Boolean(ta.active),
              b_active: Boolean(tb.active),
              only_a_captured: active.length === 1 && active[0].tabId === aId,
              no_active_capture: active.length === 0,
            };
          } catch (_) {
            return {
              sw_available: true,
              both_tabs_found: false,
              same_window: false,
              a_active: false,
              b_active: false,
            };
          }
        }""",
        [int(tab_a_id), int(tab_b_id)],
    )


def evaluate_normal_background_evidence(
    pre_capture: dict[str, Any],
    live_samples: list[dict[str, Any]],
    post_capture: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate pre-capture baseline and open/closed/reopened native-tab + visibility evidence."""
    pre_tabs = pre_capture.get("sw_tabs") or {}
    pre_baseline_ok = bool(
        pre_capture.get("tab_a_visibility") == "hidden"
        and pre_capture.get("tab_a_hidden") is True
        and pre_capture.get("tab_b_visibility") == "visible"
        and pre_capture.get("tab_b_hidden") is False
        and pre_tabs.get("sw_available") is True
        and pre_tabs.get("both_tabs_found") is True
        and pre_tabs.get("same_window") is True
        and pre_tabs.get("a_active") is False
        and pre_tabs.get("b_active") is True
    )

    phases_present = {str(s.get("phase") or "") for s in live_samples}
    all_three_phases_covered = {"open", "closed", "reopened"}.issubset(phases_present)

    def _sample_tabs_ok(s: dict[str, Any]) -> bool:
        t = s.get("sw_tabs") or {}
        return bool(
            t.get("sw_available") is True
            and t.get("both_tabs_found") is True
            and t.get("same_window") is True
            and t.get("a_active") is False
            and t.get("b_active") is True
        )

    def _sample_b_playing(s: dict[str, Any]) -> bool:
        return bool((not bool(s.get("tab_b_paused"))) and float(s.get("tab_b_rms") or 0.0) > 0.01)

    all_tabs_same_window_b_active = bool(live_samples) and all(_sample_tabs_ok(s) for s in live_samples)
    all_tab_a_hidden = bool(live_samples) and all(s.get("tab_a_visibility") == "hidden" for s in live_samples)
    all_tab_b_visible = bool(live_samples) and all(s.get("tab_b_visibility") == "visible" for s in live_samples)
    all_tab_b_playing = bool(live_samples) and all(_sample_b_playing(s) for s in live_samples)
    # Chrome can keep a captured WebContents visible even on an inactive tab.
    # Require a hidden -> captured -> hidden control with an unchanged selected tab.
    # Record visibility independently rather than inferring focus from it.
    post = post_capture or {}
    post_ok = bool(
        _sample_tabs_ok(post)
        and post["sw_tabs"].get("no_active_capture") is True
        and post.get("tab_a_visibility") == "hidden"
        and post.get("tab_a_hidden") is True
        and post.get("tab_b_visibility") == "visible"
        and post.get("tab_b_hidden") is False
        and _sample_b_playing(post)
    )
    captures_ok = bool(live_samples) and all(
        (s.get("sw_tabs") or {}).get("only_a_captured") is True
        and (s.get("sw_tabs") or {}).get("no_active_capture") is False
        and s.get("tab_a_visibility") in ("hidden", "visible")
        for s in live_samples
    )

    phase_summary: dict[str, dict[str, Any]] = {}
    for phase in ("open", "closed", "reopened"):
        ps = [s for s in live_samples if s.get("phase") == phase]
        phase_summary[phase] = {
            "sample_count": len(ps),
            "all_same_window_a_inactive_b_active": bool(ps) and all(_sample_tabs_ok(s) for s in ps),
            "all_tab_a_hidden": bool(ps) and all(s.get("tab_a_visibility") == "hidden" for s in ps),
            "all_tab_b_visible": bool(ps) and all(s.get("tab_b_visibility") == "visible" for s in ps),
            "all_tab_b_playing": bool(ps) and all(_sample_b_playing(s) for s in ps),
            "observed_tab_a_visibilities": sorted({str(s.get("tab_a_visibility") or "") for s in ps}),
            "observed_tab_b_visibilities": sorted({str(s.get("tab_b_visibility") or "") for s in ps}),
        }

    return {
        "post_capture_baseline_ok": post_ok,
        "inactive_captured_tab_control_ok": bool(
            pre_baseline_ok and pre_tabs.get("no_active_capture") is True
            and all_three_phases_covered and all_tabs_same_window_b_active
            and all_tab_b_visible and all_tab_b_playing and captures_ok and post_ok
        ),
        "only_a_captured_at_all_samples": captures_ok,
        "pre_capture_baseline_ok": pre_baseline_ok,
        "tabs_same_window_a_inactive_b_active_ok": bool(
            all_three_phases_covered and all_tabs_same_window_b_active and all_tab_b_playing
        ),
        "tab_a_hidden_while_b_foreground_ok": bool(
            all_three_phases_covered and all_tab_a_hidden and all_tab_b_visible and all_tab_b_playing
        ),
        "all_three_phases_covered": all_three_phases_covered,
        "all_tabs_same_window_b_active": all_tabs_same_window_b_active,
        "all_tab_a_hidden": all_tab_a_hidden,
        "all_tab_b_visible": all_tab_b_visible,
        "all_tab_b_playing": all_tab_b_playing,
        "phase_summary": phase_summary,
    }


def fetch_session_wav_and_markers(
    client: httpx.Client,
    session_id: str,
    tmp_scratch: Path,
    *,
    load_pcm: bool = True,
) -> dict[str, Any]:
    """Stream-download recorded WAV + exported marked WAV to disk and parse stats/markers in bounded RAM."""
    audio_path = tmp_scratch / f"audio_{session_id}.wav"
    audio_bytes = 0
    with client.stream("GET", f"/api/sessions/{session_id}/audio") as audio_resp:
        audio_resp.raise_for_status()
        with audio_path.open("wb") as fp:
            for chunk in audio_resp.iter_bytes(chunk_size=131072):
                fp.write(chunk)
                audio_bytes += len(chunk)

    exp_path = tmp_scratch / f"export_{session_id}.wav"
    exp_bytes = 0
    with client.stream("GET", f"/api/sessions/{session_id}/export/wav") as exp_resp:
        exp_resp.raise_for_status()
        with exp_path.open("wb") as fp:
            for chunk in exp_resp.iter_bytes(chunk_size=131072):
                fp.write(chunk)
                exp_bytes += len(chunk)

    stats = compute_wav_stats_streaming(audio_path)
    sr_exp, dur_exp_ms, markers = parse_wav_cue_markers(exp_path)
    pcm_f32: np.ndarray | None = None
    if load_pcm:
        _, pcm_f32 = read_wav_float32(audio_path)

    return {
        "sample_rate": stats["sample_rate"],
        "total_samples": stats["total_samples"],
        "audio_path": audio_path,
        "export_path": exp_path,
        "pcm_f32": pcm_f32,
        "audio_bytes": audio_bytes,
        "duration_sec": stats["duration_sec"],
        "rms": stats["rms"],
        "dbfs": stats["dbfs"],
        "export_wav_bytes": exp_bytes,
        "export_sample_rate": sr_exp,
        "export_duration_ms": dur_exp_ms,
        "markers": [
            {
                "id": m.cue_id,
                "ms": int(round(m.sample_offset * 1000 / max(1, sr_exp))),
                "label": m.label,
            }
            for m in markers
        ],
    }


def read_persisted_binding_token_for_redaction(tmp_data_dir: Path) -> str | None:
    """Read local temp runtime pairing token ONLY to add it to secret-leak redaction checks."""
    state_file = tmp_data_dir / "runtime" / "extension_pairing.json"
    try:
        if state_file.is_file():
            raw = json.loads(state_file.read_text(encoding="utf-8"))
            binding = raw.get("binding")
            if isinstance(binding, dict) and isinstance(binding.get("token"), str):
                return binding["token"]
    except Exception:
        pass
    return None


def scan_and_redact_secrets(report_text: str, forbidden_secrets: set[str]) -> tuple[str, list[str]]:
    """Verify report JSON text contains zero secrets/tokens/pair codes/private URLs; redact if found."""
    leaks: list[str] = []
    cleaned = report_text

    if PAIR_CODE_SEARCH_RE.search(cleaned):
        leaks.append("pair_code_pattern")
        cleaned = PAIR_CODE_SEARCH_RE.sub("[REDACTED_PAIR_CODE]", cleaned)

    if FEISHU_REAL_HOOK_RE.search(cleaned):
        leaks.append("real_feishu_webhook_url")
        cleaned = FEISHU_REAL_HOOK_RE.sub("[REDACTED_WEBHOOK_URL]", cleaned)

    if "/mock-feishu-hook" in cleaned:
        leaks.append("mock_feishu_webhook_path")
        cleaned = cleaned.replace("/mock-feishu-hook", "[REDACTED_WEBHOOK_PATH]")

    for idx, secret in enumerate(sorted(s for s in forbidden_secrets if s and len(s) >= 8)):
        if secret in cleaned:
            leaks.append(f"secret_value_{idx}")
            cleaned = cleaned.replace(secret, "[REDACTED_SECRET]")

    return cleaned, leaks


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PRD v2.1 E14/E15 production Chrome extension end-to-end acceptance verifier."
    )
    parser.add_argument("--chrome-path", type=Path, default=DEFAULT_CHROME)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument(
        "--trace-volume", action="store_true",
        help="Check macOS output settings around capture actions. Reads settings only, never audio.",
    )
    parser.add_argument(
        "--closed-sec",
        type=float,
        default=MIN_CLOSED_SEC,
        help=f"Seconds to keep workbench & extension options closed in Stage 2b (default: {MIN_CLOSED_SEC}, min: {MIN_CLOSED_SEC}).",
    )
    parser.add_argument(
        "--normal-background",
        action="store_true",
        help="Use native background scheduling. Verify tab selection and capture before, during and after sharing.",
    )
    args = parser.parse_args()

    if args.closed_sec < MIN_CLOSED_SEC:
        parser.error(f"--closed-sec must be >= {MIN_CLOSED_SEC}")
    closed_sec = float(args.closed_sec)
    long_soak_mode = closed_sec > MIN_CLOSED_SEC
    normal_background = bool(args.normal_background)
    ignore_default_args = build_chrome_ignore_default_args(normal_background=normal_background)

    if not EXT_DIR.is_dir() or not (EXT_DIR / "manifest.json").is_file():
        print(f"ERROR: Production chrome-extension directory missing: {EXT_DIR}", file=sys.stderr)
        return 2
    if not args.chrome_path.exists():
        print(f"ERROR: Chrome for Testing binary not found at {args.chrome_path}", file=sys.stderr)
        return 2
    if not FIXTURE_A_WAV.is_file() or not FIXTURE_B_WAV.is_file():
        print("ERROR: Expected local fixtures isolation_source_a.wav / isolation_source_b.wav", file=sys.stderr)
        return 2

    # Ensure loopback traffic never hits system proxies
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    started_at_utc = datetime.now(timezone.utc).isoformat()
    volume_before = read_macos_volume()
    # Preserve the original whole-run comparison. A separate opt-in trace
    # distinguishes the long period without UI actions from start/stop tests.
    volume_trace: list[dict[str, Any]] = []
    last_setting = volume_before
    trace_start = time.monotonic()

    def trace_volume(step: str) -> None:
        nonlocal last_setting
        if not args.trace_volume:
            return
        setting = read_macos_volume()
        volume_trace.append({
            "step": step,
            "elapsed_sec": round(time.monotonic() - trace_start, 2),
            "readable": bool(setting),
            "same_as_start": bool(setting) and setting == volume_before,
            "same_as_previous": bool(setting) and setting == last_setting,
        })
        last_setting = setting

    sr_a, pcm_a = read_wav_float32(FIXTURE_A_WAV)
    sr_b, pcm_b = read_wav_float32(FIXTURE_B_WAV)
    if sr_a != SAMPLE_RATE or sr_b != SAMPLE_RATE:
        raise ValueError(f"Expected 16kHz fixtures, got {sr_a}/{sr_b}")
    pcm_a_loop_unit = pcm_a[: min(len(pcm_a), int(round(47.2 * SAMPLE_RATE)))]
    if long_soak_mode:
        # Trim the 16s trailing silence buffer to a natural ~1.9s pause so looping Tab A
        # delivers continuous A speech/keywords across >=300s/1800s without spurious 10s silence alerts.
        wav_a_bytes = encode_wav_bytes(pcm_a_loop_unit, SAMPLE_RATE)
    else:
        wav_a_bytes = FIXTURE_A_WAV.read_bytes()
    wav_b_tone_bytes = mix_speech_and_tone(pcm_b, B_TONE_HZ, B_TONE_AMP, sr=SAMPLE_RATE)
    _, pcm_b_tone_unit = wav_bytes_to_float32(wav_b_tone_bytes)

    forbidden_secrets: set[str] = set()
    failure_points: list[dict[str, str]] = []
    stages: dict[str, dict[str, Any]] = {}
    all_checks: dict[str, bool] = {}

    def record_stage(stage_name: str, checks: dict[str, bool], measurements: dict[str, Any]) -> None:
        stage_pass = all(checks.values()) if checks else False
        stages[stage_name] = {
            "pass": stage_pass,
            "checks": checks,
            "measurements": measurements,
        }
        for k, v in checks.items():
            full_key = f"{stage_name}.{k}"
            all_checks[full_key] = bool(v)
            if not v:
                failure_points.append(
                    {
                        "stage": stage_name,
                        "check": k,
                        "detail": f"Check `{k}` evaluated to False in `{stage_name}`",
                    }
                )

    # ------------------------------------------------------------------
    # Stage 0: Manifest audit + temporary isolated servers
    # ------------------------------------------------------------------
    manifest = json.loads((EXT_DIR / "manifest.json").read_text(encoding="utf-8"))
    manifest_perms = list(manifest.get("permissions") or [])
    host_perms = list(manifest.get("host_permissions") or [])
    commands = manifest.get("commands") or {}
    perms_minimal = set(manifest_perms).issubset(ALLOWED_PERMISSIONS) and len(host_perms) == 0
    has_execute_action_cmd = "_execute_action" in commands

    mock_secret = f"tb_e15_mock_feishu_{int(time.time())}"
    mock_feishu = MockFeishuServer(secret=mock_secret)
    forbidden_secrets.add(mock_secret)
    forbidden_secrets.add(mock_feishu.url)
    mock_feishu.start()

    media_servers = LocalMediaServers(wav_a_bytes, wav_b_tone_bytes, tab_a_loop=long_soak_mode)
    media_servers.start()
    _, nav_start_ref_pcm = wav_bytes_to_float32(media_servers.wav_nav_start)

    tb_port = find_free_port()
    tb_base_url = f"http://127.0.0.1:{tb_port}"
    tb_ws_base = f"ws://127.0.0.1:{tb_port}"
    media_origin_a = f"http://127.0.0.1:{media_servers.port_a}"
    media_origin_b = f"http://127.0.0.1:{media_servers.port_b}"

    tmp_data_obj = tempfile.TemporaryDirectory(prefix="tingbiao_e15_data_")
    tmp_profile_obj = tempfile.TemporaryDirectory(prefix="tingbiao_e15_profile_")
    tmp_scratch_obj = tempfile.TemporaryDirectory(prefix="tingbiao_e15_scratch_")
    tmp_data_dir = Path(tmp_data_obj.name)
    profile_dir = tmp_profile_obj.name
    tmp_scratch_dir = Path(tmp_scratch_obj.name)

    server_env = os.environ.copy()
    server_env["TINGBIAO_DATA_DIR"] = str(tmp_data_dir)
    server_env["TINGBIAO_PORT"] = str(tb_port)
    server_env["TINGBIAO_TEST_WEBHOOK_ALLOWLIST"] = "127.0.0.1"
    server_env["NO_PROXY"] = "127.0.0.1,localhost"
    server_env["no_proxy"] = "127.0.0.1,localhost"

    log(f"Starting production TingBiao backend on 127.0.0.1:{tb_port} (temp data dir)")
    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tingbiao",
            "--port",
            str(tb_port),
            "--data-dir",
            str(tmp_data_dir),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        env=server_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    chrome_cmdline_audit: dict[str, Any] = {}
    pw_driver_info: dict[str, Any] = {
        "method": "default_playwright_driver",
        "active": False,
        "crpage_exact_match_count": 0,
        "temp_driver_isolated": False,
    }
    browser_version = ""
    ext_id = ""
    ext_options_url = ""
    paired_binding_id = ""

    http_timeout_sec = max(60.0, min(300.0, closed_sec / 20.0))
    try:
        with httpx.Client(base_url=tb_base_url, timeout=http_timeout_sec, trust_env=False) as client:
            health = wait_server_ready(client, timeout=35.0)
            asr_ready = bool((health.get("asr") or {}).get("ready"))
            log(f"TingBiao backend ready: asr_ready={asr_ready}, model={(health.get('asr') or {}).get('model_name')}")

            # Configure MockFeishuServer (cooldown=0 so open/closed/reopen hits all post) + keywords
            r_feishu = client.put(
                "/api/feishu/config",
                json={
                    "webhook_url": mock_feishu.url,
                    "secret": mock_secret,
                    "cooldown_sec": 0,
                },
            )
            r_feishu.raise_for_status()
            feishu_cfg_text = json.dumps(r_feishu.json(), ensure_ascii=False)
            feishu_config_no_echo = (
                mock_secret not in feishu_cfg_text and mock_feishu.url not in feishu_cfg_text
            )

            for term in (*A_KEYWORDS, *B_KEYWORDS):
                kr = client.post("/api/keywords", json={"term": term, "notify": True})
                kr.raise_for_status()

            with (
                temp_playwright_no_focus_emulation_driver(enabled=normal_background) as pw_driver_info,
                sync_playwright() as p,
            ):
                log(
                    f"Launching clean headless Chrome for Testing with production chrome-extension/ "
                    f"(normal_background={normal_background})"
                )
                ctx = p.chromium.launch_persistent_context(
                    profile_dir,
                    executable_path=str(args.chrome_path),
                    headless=False,
                    ignore_default_args=ignore_default_args,
                    args=[
                        "--headless=new",
                        "--disable-audio-output",
                        "--autoplay-policy=no-user-gesture-required",
                        "--no-first-run",
                        "--no-default-browser-check",
                        f"--disable-extensions-except={EXT_DIR}",
                        f"--load-extension={EXT_DIR}",
                    ],
                )
                try:
                    sw = (
                        ctx.service_workers[0]
                        if ctx.service_workers
                        else ctx.wait_for_event("serviceworker", timeout=10000)
                    )
                    ext_id = sw.url.split("/")[2]
                    ext_options_url = f"chrome-extension://{ext_id}/options.html"
                    chrome_cmdline_audit = audit_chrome_cmdline(profile_dir)

                    options_page = find_or_open_options_page(ctx, ext_options_url)
                    browser_version = options_page.evaluate("() => navigator.userAgent")

                    stage0_checks: dict[str, bool] = {
                        "permissions_minimal": perms_minimal,
                        "has_execute_action_command": has_execute_action_cmd,
                        "backend_asr_ready": asr_ready,
                        "feishu_config_no_secret_echo": feishu_config_no_echo,
                        "chrome_profile_matched": (
                            bool(chrome_cmdline_audit.get("found_browser_process"))
                            and bool(chrome_cmdline_audit.get("matches_temp_profile"))
                        ),
                        "chrome_headless_new": bool(chrome_cmdline_audit.get("has_headless_new")),
                        "chrome_disable_audio_output": bool(chrome_cmdline_audit.get("has_disable_audio_output")),
                        "chrome_no_mute_audio": not bool(chrome_cmdline_audit.get("has_mute_audio")),
                    }
                    if normal_background:
                        stage0_checks["chrome_normal_background_flags_absent"] = (
                            bool(chrome_cmdline_audit.get("found_browser_process"))
                            and bool(chrome_cmdline_audit.get("matches_temp_profile"))
                            and not bool(chrome_cmdline_audit.get("has_disable_background_timer_throttling"))
                            and not bool(chrome_cmdline_audit.get("has_disable_backgrounding_occluded_windows"))
                            and not bool(chrome_cmdline_audit.get("has_disable_renderer_backgrounding"))
                            and bool(pw_driver_info.get("active"))
                            and pw_driver_info.get("crpage_exact_match_count") == 1
                        )
                    record_stage(
                        "stage0_manifest_and_env",
                        stage0_checks,
                        {
                            "manifest_permissions": manifest_perms,
                            "host_permissions": host_perms,
                            "asr_model": (health.get("asr") or {}).get("model_name"),
                            "normal_background": normal_background,
                            "playwright_driver_focus_emulation": pw_driver_info,
                            "chrome_cmdline_audit": chrome_cmdline_audit,
                        },
                    )

                    if not asr_ready:
                        raise RuntimeError(f"Local ASR engine is not ready: {health.get('asr')}")

                    # ==============================================================
                    # STAGE 1: Unauth click, real UI pairing (/static/extension.html + options.html),
                    #          verify button, and busy/occupied non-interference
                    # ==============================================================
                    log("Stage 1: Testing unauthorized clicks, UI pairing, verification, and busy non-interference")
                    trace_volume("browser_open")
                    stage1_checks: dict[str, bool] = {}
                    stage1_m: dict[str, Any] = {}

                    # 1a. Negative probe: Chrome rejects uninvoked tabCapture + unpaired _execute_action
                    probe_tab = ctx.new_page()
                    probe_tab.goto(f"{media_origin_a}/tab-a", wait_until="load")
                    probe_tab.bring_to_front()
                    time.sleep(0.2)
                    probe_tab_info = get_active_tab_info(options_page)
                    uninvoked_probe = (
                        probe_uninvoked_tabcapture(options_page, int(probe_tab_info["id"]))
                        if probe_tab_info
                        else {"rejected": False, "error": "missing_tab_id"}
                    )

                    # Direct unauthenticated WS probe against /ws/extension-audio
                    unpaired_ws_probe = probe_ws_extension_rejection(
                        f"{tb_ws_base}/ws/extension-audio",
                        origin=f"chrome-extension://{ext_id}",
                    )

                    # Real unpaired _execute_action click on Tab A -> must NOT start session
                    sessions_before_unauth = list_session_ids(client)
                    trigger_execute_action(ctx, probe_tab)
                    st_unpaired = wait_extension_state(
                        options_page,
                        lambda s: (s.get("uiStatus") or {}).get("status") == "error",
                        timeout=4.0,
                    )
                    time.sleep(0.5)
                    live_after_unpaired = client.get("/api/health").json().get("live") or {}
                    sessions_after_unauth = list_session_ids(client)
                    probe_tab.close()

                    stage1_checks["uninvoked_tabcapture_rejected"] = bool(
                        uninvoked_probe.get("rejected") and not uninvoked_probe.get("unexpectedStreamId")
                    )
                    stage1_checks["unpaired_ws_rejected"] = bool(unpaired_ws_probe.get("rejected"))
                    stage1_checks["unpaired_action_click_blocked"] = (
                        (st_unpaired.get("uiStatus") or {}).get("status") == "error"
                        and not bool(live_after_unpaired.get("active"))
                        and sessions_after_unauth == sessions_before_unauth
                        and st_unpaired.get("offscreenCount") == 0
                    )
                    stage1_m["uninvoked_tabcapture_probe"] = uninvoked_probe
                    stage1_m["unpaired_ws_probe"] = unpaired_ws_probe
                    stage1_m["unpaired_action_state"] = {
                        "status": (st_unpaired.get("uiStatus") or {}).get("status"),
                        "badge": st_unpaired.get("badgeText"),
                        "offscreen_count": st_unpaired.get("offscreenCount"),
                        "server_live_active": bool(live_after_unpaired.get("active")),
                    }

                    # 1b. Real UI pairing through /static/extension.html and options.html (NO clipboard!)
                    guide_page = ctx.new_page()
                    guide_page.goto(f"{tb_base_url}/static/extension.html", wait_until="domcontentloaded")
                    poll_ui_condition(
                        "guide #pair-badge to show 未配对 and #meta-port to match backend port",
                        lambda: (
                            "未配对" in locator_text(guide_page, "#pair-badge")
                            and locator_text(guide_page, "#meta-port") == f"127.0.0.1:{tb_port}"
                        ),
                        timeout=6.0,
                    )
                    initial_guide_badge = locator_text(guide_page, "#pair-badge")
                    guide_meta_port = locator_text(guide_page, "#meta-port")
                    guide_page.click("#btn-generate-code")
                    poll_ui_condition(
                        "guide #pair-code-box visible with valid-length one-time code",
                        lambda: (
                            not locator_has_class(guide_page, "#pair-code-box", "hidden")
                            and len(locator_text(guide_page, "#pair-code-value")) > 20
                            and locator_text(guide_page, "#hint-port") == str(tb_port)
                        ),
                        timeout=6.0,
                    )
                    guide_hint_port = locator_text(guide_page, "#hint-port")
                    pair_code = locator_text(guide_page, "#pair-code-value")
                    pair_code_format_ok = bool(PAIR_CODE_RE.match(pair_code))
                    forbidden_secrets.add(pair_code)
                    if "." in pair_code:
                        for part in pair_code.split("."):
                            if len(part) >= 16:
                                forbidden_secrets.add(part)

                    # Reuse or focus options.html and enter port + pair code via real UI controls
                    options_page = find_or_open_options_page(ctx, ext_options_url)
                    options_page.bring_to_front()
                    options_page.fill("#input-port", str(tb_port))
                    options_page.click("#btn-save-port")
                    expected_ws_url = f"ws://127.0.0.1:{tb_port}/ws/extension-audio"
                    poll_ui_condition(
                        "options #kv-ws to match saved production port",
                        lambda: locator_text(options_page, "#kv-ws") == expected_ws_url,
                        timeout=5.0,
                    )

                    options_page.fill("#input-pair-code", pair_code)
                    options_page.click("#btn-pair")
                    poll_ui_condition(
                        "options pairing completion (#kv-binding + #feedback 配对成功)",
                        lambda: (
                            not locator_has_class(options_page, "#feedback", "hidden")
                            and locator_text(options_page, "#kv-binding").startswith("ext_")
                            and "配对成功" in locator_text(options_page, "#feedback")
                        ),
                        timeout=8.0,
                    )
                    pair_input_cleared = options_page.locator("#input-pair-code").input_value() == ""
                    options_pair_feedback = locator_text(options_page, "#feedback")
                    options_pair_badge = locator_text(options_page, "#status-badge")
                    options_binding_id = locator_text(options_page, "#kv-binding")
                    options_ws_url = locator_text(options_page, "#kv-ws")

                    # Capture persisted token strictly into redaction set (never written/printed)
                    persisted_tok = read_persisted_binding_token_for_redaction(tmp_data_dir)
                    if persisted_tok:
                        forbidden_secrets.add(persisted_tok)

                    # Click "测试本机服务连接" (#btn-verify) in options.html UI
                    options_page.click("#btn-verify")
                    poll_ui_condition(
                        "options #feedback to confirm connection verification",
                        lambda: "连接与双向身份验证通过" in locator_text(options_page, "#feedback"),
                        timeout=6.0,
                    )
                    verify_idle_feedback = locator_text(options_page, "#feedback")

                    # Refresh /static/extension.html and confirm pairing生效 & one-time code consumed
                    guide_page.bring_to_front()
                    guide_page.click("#btn-refresh")
                    poll_ui_condition(
                        "guide #pair-badge to show 已配对",
                        lambda: "已配对" in locator_text(guide_page, "#pair-badge"),
                        timeout=6.0,
                    )
                    guide_paired_badge = locator_text(guide_page, "#pair-badge")
                    guide_binding_id = locator_text(guide_page, "#meta-binding")
                    guide_code_box_hidden = locator_has_class(guide_page, "#pair-code-box", "hidden")
                    ext_api_status = client.get("/api/extension/status").json()
                    paired_binding_id = str(ext_api_status.get("binding_id") or "")

                    stage1_checks["pair_code_generated_valid_format"] = pair_code_format_ok
                    stage1_checks["ui_pairing_succeeded"] = (
                        bool(ext_api_status.get("paired"))
                        and not bool(ext_api_status.get("has_pending_pair_code"))
                        and guide_meta_port == f"127.0.0.1:{tb_port}"
                        and guide_hint_port == str(tb_port)
                        and options_ws_url == expected_ws_url
                        and options_binding_id == paired_binding_id
                        and guide_binding_id == paired_binding_id
                        and pair_input_cleared
                        and bool(guide_code_box_hidden)
                        and "配对成功" in options_pair_feedback
                    )
                    stage1_checks["ui_verify_connection_passed"] = "连接与双向身份验证通过" in verify_idle_feedback
                    stage1_m["pairing_ui"] = {
                        "initial_guide_badge": initial_guide_badge,
                        "guide_meta_port": guide_meta_port,
                        "guide_hint_port": guide_hint_port,
                        "options_ws_url": options_ws_url,
                        "guide_paired_badge": guide_paired_badge,
                        "options_pair_badge": options_pair_badge,
                        "binding_id": paired_binding_id,
                        "pair_input_cleared_after_submit": pair_input_cleared,
                        "guide_code_box_hidden_after_pair": bool(guide_code_box_hidden),
                        "options_pair_feedback": options_pair_feedback,
                        "verify_idle_feedback": verify_idle_feedback,
                    }

                    # 1c. Busy / Occupied by another unrelated session: must reject without stopping it
                    feeder = DummyTabAudioFeeder(tb_base_url, tb_ws_base)
                    occupied_sid = feeder.start(timeout=8.0)
                    try:
                        live_occupied_before = wait_live_state(
                            client,
                            lambda st: st.get("active") and st.get("session_id") == occupied_sid and st.get("status") == "recording",
                            timeout=6.0,
                        )
                        chunks_before_click = feeder.chunks_sent

                        # Verify button should report busy without disturbing occupied session
                        options_page.bring_to_front()
                        options_page.click("#btn-verify")
                        poll_ui_condition(
                            "options #feedback to report 另一场收听会话",
                            lambda: "另一场收听会话" in locator_text(options_page, "#feedback"),
                            timeout=6.0,
                        )
                        verify_busy_feedback = locator_text(options_page, "#feedback")

                        # Trigger real _execute_action on Tab A while server is occupied
                        busy_tab = ctx.new_page()
                        busy_tab.goto(f"{media_origin_a}/tab-a", wait_until="load")
                        busy_tab.bring_to_front()
                        time.sleep(0.2)
                        trigger_execute_action(ctx, busy_tab)
                        st_busy = wait_extension_state(
                            options_page,
                            lambda s: (s.get("uiStatus") or {}).get("status") == "error",
                            timeout=6.0,
                        )
                        time.sleep(1.0)
                        chunks_after_click = feeder.chunks_sent
                        live_occupied_after = client.get("/api/health").json().get("live") or {}
                        busy_tab.close()
                    finally:
                        feeder.stop()

                    occupied_final = wait_session_finalized(client, occupied_sid, timeout=10.0)
                    wait_live_state(client, lambda st: not st.get("active"), timeout=8.0)

                    stage1_checks["busy_verify_detected"] = "另一场收听会话" in verify_busy_feedback
                    stage1_checks["busy_action_rejected_without_stopping_other_session"] = (
                        (st_busy.get("uiStatus") or {}).get("status") == "error"
                        and "正在进行" in str((st_busy.get("uiStatus") or {}).get("lastError") or "")
                        and st_busy.get("offscreenCount") == 0
                        and bool(live_occupied_before.get("active"))
                        and bool(live_occupied_after.get("active"))
                        and live_occupied_after.get("session_id") == occupied_sid
                        and not feeder.closed_unexpectedly
                        and chunks_after_click > chunks_before_click
                        and (occupied_final.get("session") or {}).get("status") == "completed"
                    )
                    stage1_m["busy_check"] = {
                        "occupied_session_id": occupied_sid,
                        "verify_busy_feedback": verify_busy_feedback,
                        "extension_error_status": (st_busy.get("uiStatus") or {}).get("status"),
                        "extension_error_msg": (st_busy.get("uiStatus") or {}).get("lastError"),
                        "extension_offscreen_count": st_busy.get("offscreenCount"),
                        "occupied_chunks_before": chunks_before_click,
                        "occupied_chunks_after": chunks_after_click,
                        "occupied_still_active_after_click": (
                            bool(live_occupied_after.get("active"))
                            and live_occupied_after.get("session_id") == occupied_sid
                        ),
                        "occupied_closed_unexpectedly": feeder.closed_unexpectedly,
                        "occupied_final_status": (occupied_final.get("session") or {}).get("status"),
                    }

                    record_stage("stage1_pairing_auth_and_busy", stage1_checks, stage1_m)
                    if not stage1_checks["ui_pairing_succeeded"]:
                        raise RuntimeError("Stage 1 UI pairing failed; aborting capture stages")

                    # ==============================================================
                    # STAGE 2a: Positive Control on Tab B (Mandarin + 4871Hz tone)
                    #           via REAL extension + REAL TingBiao ASR + MockFeishu
                    # ==============================================================
                    log("Stage 2a: Positive control capturing Tab B (Mandarin + 4871Hz tone)")
                    trace_volume("after_pairing_before_b")
                    feishu_idx_pos = mock_feishu.count()
                    tab_b_pos = ctx.new_page()
                    tab_b_pos.goto(f"{media_origin_a}/tab-b", wait_until="load")
                    tab_b_pos.bring_to_front()
                    tab_b_pos.evaluate("() => window.__startPlayback()")
                    time.sleep(0.25)

                    trigger_execute_action(ctx, tab_b_pos)
                    live_pos_start = wait_live_state(
                        client,
                        lambda st: st.get("active") and st.get("status") == "recording",
                        timeout=8.0,
                    )
                    pos_sid = str(live_pos_start.get("session_id") or "")
                    if not pos_sid:
                        raise RuntimeError(f"Stage 2a positive control failed to start recording: {live_pos_start}")

                    time.sleep(13.5)
                    b_pos_playback = tab_b_pos.evaluate("() => window.__playbackStatus()")
                    trigger_execute_action(ctx, tab_b_pos)
                    wait_extension_state(
                        options_page,
                        lambda s: (s.get("uiStatus") or {}).get("status") == "stopped" and s.get("offscreenCount") == 0,
                        timeout=8.0,
                    )
                    wait_live_state(client, lambda st: not st.get("active"), timeout=8.0)
                    pos_detail = wait_session_finalized(client, pos_sid, timeout=12.0)
                    pos_detail = wait_notifications_settled(client, pos_sid, timeout=5.0)
                    tab_b_pos.close()

                    pos_wav = fetch_session_wav_and_markers(client, pos_sid, tmp_scratch_dir)
                    pos_tone_4871 = analyze_narrowband_tone(pos_wav["pcm_f32"], B_TONE_HZ)
                    pos_full_text = "".join(str(s.get("text") or "") for s in (pos_detail.get("segments") or []))
                    pos_b_word_counts = {w: pos_full_text.count(w) for w in B_EXTENDED_WORDS}
                    pos_hit_terms = [str(h.get("keyword_term") or "") for h in (pos_detail.get("hits") or [])]
                    pos_feishu_msgs = mock_feishu.snapshot_received(feishu_idx_pos)
                    pos_feishu_b_hits = [
                        m for m in pos_feishu_msgs if any(kw in m.get("text", "") for kw in B_KEYWORDS)
                    ]

                    stage2a_checks = {
                        "session_completed": (pos_detail.get("session") or {}).get("status") == "completed",
                        "wav_audible_and_duration_ok": pos_wav["rms"] > 0.01 and pos_wav["duration_sec"] >= 11.0,
                        "tone_4871hz_detected": pos_tone_4871["snr_db"] >= 25.0,
                        "b_unique_words_transcribed": sum(pos_b_word_counts[k] for k in B_KEYWORDS) >= 1,
                        "b_keyword_hits_and_markers_present": (
                            any(t in B_KEYWORDS for t in pos_hit_terms)
                            and len(pos_wav["markers"]) == len(pos_detail.get("hits") or [])
                            and len(pos_wav["markers"]) >= 1
                        ),
                        "mock_feishu_received_b_alert_valid_hmac": (
                            len(pos_feishu_b_hits) >= 1 and all(m["sign_ok"] for m in pos_feishu_msgs)
                        ),
                    }
                    stage2a_m = {
                        "session_id": pos_sid,
                        "duration_sec": pos_wav["duration_sec"],
                        "wav_rms": pos_wav["rms"],
                        "wav_dbfs": pos_wav["dbfs"],
                        "tone_4871hz": pos_tone_4871,
                        "tab_b_playback": b_pos_playback,
                        "segment_count": len(pos_detail.get("segments") or []),
                        "full_text": pos_full_text,
                        "b_word_counts": pos_b_word_counts,
                        "hit_terms": pos_hit_terms,
                        "embedded_marker_count": len(pos_wav["markers"]),
                        "mock_feishu_count": len(pos_feishu_msgs),
                        "mock_feishu_b_hit_count": len(pos_feishu_b_hits),
                        "mock_feishu_all_hmac_valid": all(m["sign_ok"] for m in pos_feishu_msgs),
                    }
                    record_stage("stage2a_positive_control_tab_b", stage2a_checks, stage2a_m)

                    # ==============================================================
                    # STAGE 2b: Tab A capture + Tab B same-origin focus switch
                    #           + Workbench & Options closed >=15s & reopened
                    #           + 10s silence alert & recovery
                    #           + Normal action stop & A/B mute state check
                    # ==============================================================
                    log("Stage 2b: Tab A/B isolation, >=15s control close/reopen, 10s silence alert/recovery, normal stop mute check")
                    trace_volume("after_b_capture")
                    # Close guide_page from Stage 1 so we control exact open workbench/options pages
                    close_pages_matching(ctx, (f"{tb_base_url}/",))

                    workbench_page = ctx.new_page()
                    workbench_page.goto(f"{tb_base_url}/", wait_until="domcontentloaded")
                    workbench_page.wait_for_selector("#session-state-text")
                    options_page = find_or_open_options_page(ctx, ext_options_url)

                    tab_a = ctx.new_page()
                    tab_a.goto(f"{media_origin_a}/tab-a", wait_until="load")
                    tab_a.bring_to_front()
                    time.sleep(0.15)
                    tab_a_init = get_active_tab_info(options_page)
                    tab_a_id = int(tab_a_init["id"]) if tab_a_init else -1

                    tab_b = ctx.new_page()
                    tab_b.goto(f"{media_origin_a}/tab-b", wait_until="load")
                    tab_b.bring_to_front()
                    time.sleep(0.15)
                    tab_b_init = get_active_tab_info(options_page)
                    tab_b_id = int(tab_b_init["id"]) if tab_b_init else -1

                    # Pre-capture baseline: B foreground, A inactive in same window.
                    # In --normal-background mode, Playwright temp driver never sent auto focus emulation.
                    if normal_background:
                        tab_b.bring_to_front()
                        time.sleep(0.25)

                    a_vis_pre = read_page_visibility(tab_a)
                    b_vis_pre = read_page_visibility(tab_b)
                    sw_tabs_pre = query_tabs_active_same_window_via_sw(ctx, ext_id, tab_a_id, tab_b_id)
                    pre_capture_visibility_evidence = {
                        "driver_focus_emulation_method": pw_driver_info["method"],
                        "tab_a_visibility": a_vis_pre.get("visibilityState"),
                        "tab_a_hidden": bool(a_vis_pre.get("hidden")),
                        "tab_b_visibility": b_vis_pre.get("visibilityState"),
                        "tab_b_hidden": bool(b_vis_pre.get("hidden")),
                        "sw_tabs": sw_tabs_pre,
                    }

                    # Start Tab B interferer (same-origin Mandarin speech + 4871Hz tone) first
                    tab_b.evaluate("() => window.__startPlayback()")
                    time.sleep(0.25)
                    b_status_start = tab_b.evaluate("() => window.__playbackStatus()")

                    feishu_idx_iso = mock_feishu.count()

                    # Focus Tab A, start Tab A playback, immediately trigger real _execute_action
                    trace_volume("before_start_a")
                    tab_a.bring_to_front()
                    tab_a.evaluate("() => window.__startPlayback()")
                    t_iso_start = time.monotonic()
                    trigger_execute_action(ctx, tab_a)

                    live_iso_start = wait_live_state(
                        client,
                        lambda st: st.get("active") and st.get("status") == "recording",
                        timeout=8.0,
                    )
                    iso_sid = str(live_iso_start.get("session_id") or "")
                    if not iso_sid:
                        raise RuntimeError(f"Stage 2b failed to start capturing Tab A: {live_iso_start}")
                    iso_wav_disk_path = tmp_data_dir / "recordings" / f"{iso_sid}.wav"
                    trace_volume("after_start_a")

                    ext_state_open = wait_extension_state(
                        options_page,
                        lambda s: (s.get("uiStatus") or {}).get("status") == "capturing",
                        timeout=6.0,
                    )
                    poll_ui_condition(
                        "workbench #session-state-text to show 收听中",
                        lambda: "收听中" in locator_text(workbench_page, "#session-state-text"),
                        timeout=4.0,
                        raise_on_timeout=False,
                    )
                    workbench_state_open = locator_text(workbench_page, "#session-state-text")
                    dur_open_start_ms = int(live_iso_start.get("duration_ms") or 0)
                    wav_bytes_open_start = iso_wav_disk_path.stat().st_size if iso_wav_disk_path.is_file() else 0

                    # Switch foreground focus to Tab B after ~3.5s
                    rem = (t_iso_start + 3.5) - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)
                    tab_b.bring_to_front()
                    time.sleep(1.0)
                    b_status_open_mid = tab_b.evaluate("() => window.__playbackStatus()")
                    a_vis_open_mid = read_page_visibility(tab_a)
                    b_vis_open_mid = read_page_visibility(tab_b)
                    sw_tabs_open_mid = query_tabs_active_same_window_via_sw(ctx, ext_id, tab_a_id, tab_b_id)
                    visibility_samples_while_b_fg: list[dict[str, Any]] = [
                        {
                            "phase": "open",
                            "tab_a_visibility": a_vis_open_mid.get("visibilityState"),
                            "tab_b_visibility": b_vis_open_mid.get("visibilityState"),
                            "sw_tabs": sw_tabs_open_mid,
                            "tab_b_paused": bool(b_status_open_mid.get("paused")),
                            "tab_b_rms": round(float(b_status_open_mid.get("rms") or 0.0), 5),
                        }
                    ]

                    # Stay with workbench & options open until t=15.3s (covers a_utt_1 & a_utt_2)
                    rem = (t_iso_start + 15.3) - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)

                    live_before_close = client.get("/api/health").json().get("live") or {}
                    dur_before_close_ms = int(live_before_close.get("duration_ms") or 0)
                    wav_bytes_before_close = iso_wav_disk_path.stat().st_size if iso_wav_disk_path.is_file() else 0

                    # Close BOTH TingBiao workbench AND extension options/guide pages for >= closed_sec!
                    close_pages_matching(ctx, (f"{tb_base_url}/", f"chrome-extension://{ext_id}/"))
                    t_ctrl_closed = time.monotonic()
                    remaining_ctrl_pages_while_closed = count_pages_matching(
                        ctx, (f"{tb_base_url}/", f"chrome-extension://{ext_id}/")
                    )
                    log(
                        f"Stage 2b: Closed workbench & extension options pages; keeping Tab B focused for {closed_sec:.1f}s"
                    )

                    # Periodic background checks without opening any control/workbench/options pages or focusing Tab A
                    trace_volume("both_control_pages_closed")
                    closed_periodic_samples: list[dict[str, Any]] = []
                    sample_interval = 60.0 if closed_sec > 1800.0 else min(30.0, max(5.0, closed_sec / 2.0))
                    midpoint_target = t_ctrl_closed + (closed_sec / 2.0)
                    closed_deadline = t_ctrl_closed + closed_sec
                    next_sample_t = min(t_ctrl_closed + sample_interval, closed_deadline - 0.5)
                    live_mid_closed: dict[str, Any] = {}
                    dur_mid_closed_ms = 0
                    wav_bytes_mid_closed = 0
                    b_status_closed_mid: dict[str, Any] = {}
                    mid_captured = False

                    while True:
                        now_m = time.monotonic()
                        if now_m >= closed_deadline:
                            break
                        wake_t = min(next_sample_t, closed_deadline)
                        if not mid_captured and midpoint_target < wake_t:
                            wake_t = midpoint_target
                        sleep_for = wake_t - now_m
                        if sleep_for > 0:
                            time.sleep(sleep_for)
                        now_m = time.monotonic()
                        if now_m >= closed_deadline - 0.05:
                            break
                        b_sample = tab_b.evaluate("() => window.__playbackStatus()")
                        a_vis_sample = read_page_visibility(tab_a)
                        b_vis_sample = read_page_visibility(tab_b)
                        sw_tabs_sample = query_tabs_active_same_window_via_sw(ctx, ext_id, tab_a_id, tab_b_id)
                        live_sample = client.get("/api/health").json().get("live") or {}
                        dur_sample_ms = int(live_sample.get("duration_ms") or 0)
                        bytes_sample = iso_wav_disk_path.stat().st_size if iso_wav_disk_path.is_file() else 0
                        elapsed_closed = round(now_m - t_ctrl_closed, 2)
                        sample_entry = {
                            "elapsed_closed_sec": elapsed_closed,
                            "live_active": bool(live_sample.get("active")),
                            "session_id": live_sample.get("session_id"),
                            "duration_ms": dur_sample_ms,
                            "wav_bytes": bytes_sample,
                            "tab_a_visibility": a_vis_sample.get("visibilityState"),
                            "tab_b_visibility": b_vis_sample.get("visibilityState"),
                            "sw_tabs": sw_tabs_sample,
                            "tab_b_paused": bool(b_sample.get("paused")),
                            "tab_b_rms": round(float(b_sample.get("rms") or 0.0), 5),
                        }
                        closed_periodic_samples.append(sample_entry)
                        visibility_samples_while_b_fg.append(
                            {
                                "phase": "closed",
                                "elapsed_closed_sec": elapsed_closed,
                                "tab_a_visibility": sample_entry["tab_a_visibility"],
                                "tab_b_visibility": sample_entry["tab_b_visibility"],
                                "sw_tabs": sw_tabs_sample,
                                "tab_b_paused": sample_entry["tab_b_paused"],
                                "tab_b_rms": sample_entry["tab_b_rms"],
                            }
                        )
                        if not mid_captured and now_m >= midpoint_target - 0.25:
                            mid_captured = True
                            live_mid_closed = live_sample
                            dur_mid_closed_ms = dur_sample_ms
                            wav_bytes_mid_closed = bytes_sample
                            b_status_closed_mid = b_sample
                        if long_soak_mode:
                            log(
                                f"Stage 2b soak: closed {elapsed_closed:.1f}/{closed_sec:.1f}s, "
                                f"dur={dur_sample_ms}ms, wav={bytes_sample}B, "
                                f"a_vis={sample_entry['tab_a_visibility']}, b_vis={sample_entry['tab_b_visibility']}, "
                                f"b_paused={b_sample.get('paused')}"
                            )
                        next_sample_t = min(now_m + sample_interval, closed_deadline)

                    if not mid_captured and closed_periodic_samples:
                        mid_idx = len(closed_periodic_samples) // 2
                        mid_entry = closed_periodic_samples[mid_idx]
                        live_mid_closed = {
                            "active": mid_entry["live_active"],
                            "session_id": mid_entry["session_id"],
                            "duration_ms": mid_entry["duration_ms"],
                        }
                        dur_mid_closed_ms = int(mid_entry["duration_ms"])
                        wav_bytes_mid_closed = int(mid_entry["wav_bytes"])
                        b_status_closed_mid = {
                            "paused": mid_entry["tab_b_paused"],
                            "rms": mid_entry["tab_b_rms"],
                        }

                    live_end_closed = client.get("/api/health").json().get("live") or {}
                    dur_end_closed_ms = int(live_end_closed.get("duration_ms") or 0)
                    wav_bytes_end_closed = iso_wav_disk_path.stat().st_size if iso_wav_disk_path.is_file() else 0

                    # Reopen BOTH TingBiao workbench AND extension options page
                    t_ctrl_reopened = time.monotonic()
                    closed_wall_sec = round(t_ctrl_reopened - t_ctrl_closed, 2)
                    trace_volume("before_reopen")
                    workbench_page = ctx.new_page()
                    workbench_page.goto(f"{tb_base_url}/", wait_until="domcontentloaded")
                    poll_ui_condition(
                        "reopened workbench #session-state-text to show 收听中",
                        lambda: "收听中" in locator_text(workbench_page, "#session-state-text"),
                        timeout=8.0,
                    )
                    workbench_state_reopened = locator_text(workbench_page, "#session-state-text")

                    options_page = find_or_open_options_page(ctx, ext_options_url)
                    ext_state_reopened = wait_extension_state(
                        options_page,
                        lambda s: (s.get("uiStatus") or {}).get("status") == "capturing",
                        timeout=6.0,
                    )
                    options_badge_reopened = locator_text(options_page, "#status-badge")

                    # Keep Tab B focused again during reopened A speech window
                    tab_b.bring_to_front()
                    time.sleep(0.5)
                    b_status_reopened_mid = tab_b.evaluate("() => window.__playbackStatus()")
                    a_vis_reopened_mid = read_page_visibility(tab_a)
                    b_vis_reopened_mid = read_page_visibility(tab_b)
                    sw_tabs_reopened_mid = query_tabs_active_same_window_via_sw(ctx, ext_id, tab_a_id, tab_b_id)
                    visibility_samples_while_b_fg.append(
                        {
                            "phase": "reopened",
                            "tab_a_visibility": a_vis_reopened_mid.get("visibilityState"),
                            "tab_b_visibility": b_vis_reopened_mid.get("visibilityState"),
                            "sw_tabs": sw_tabs_reopened_mid,
                            "tab_b_paused": bool(b_status_reopened_mid.get("paused")),
                            "tab_b_rms": round(float(b_status_reopened_mid.get("rms") or 0.0), 5),
                        }
                    )
                    if long_soak_mode:
                        # 18.0s guarantees >=1 complete A keyword utterance finalizes after reopen at any loop phase
                        rem = (t_ctrl_reopened + 18.0) - time.monotonic()
                    else:
                        rem = (t_iso_start + 45.6) - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)

                    live_after_utt6 = client.get("/api/health").json().get("live") or {}
                    dur_after_utt6_ms = int(live_after_utt6.get("duration_ms") or 0)

                    # ----------------------------------------------------------
                    # Silence alert (>10s) & recovery check on Tab A (while Tab B keeps playing!)
                    # ----------------------------------------------------------
                    log("Stage 2b: Pausing Tab A to verify >10s silence alert while Tab B keeps playing")
                    trace_volume("reopened_before_pause")
                    tab_a.evaluate("() => window.__pausePlayback()")
                    t_silence_start = time.monotonic()
                    st_silence_alert = wait_extension_state(
                        options_page,
                        lambda s: bool((s.get("uiStatus") or {}).get("silenceAlert")) and s.get("badgeText") == "静",
                        timeout=15.0,
                    )
                    silence_alert_elapsed_sec = round(time.monotonic() - t_silence_start, 2)
                    silence_banner_visible = poll_ui_condition(
                        "options #silence-banner visible",
                        lambda: not locator_has_class(options_page, "#silence-banner", "hidden"),
                        timeout=2.0,
                        raise_on_timeout=False,
                    )
                    silence_banner_text = locator_text(options_page, "#silence-banner")
                    b_status_during_silence = tab_b.evaluate("() => window.__playbackStatus()")

                    # Recover Tab A sound WITHOUT changing URL (replay A speech from 1.2s)
                    log("Stage 2b: Resuming Tab A speech (same URL) to verify silence alert recovery")
                    trace_volume("paused")
                    tab_a.evaluate("() => window.__startPlayback(1.2)")
                    t_recover_start = time.monotonic()
                    st_silence_recovered = wait_extension_state(
                        options_page,
                        lambda s: (
                            (s.get("uiStatus") or {}).get("status") == "capturing"
                            and not bool((s.get("uiStatus") or {}).get("silenceAlert"))
                            and s.get("badgeText") == "录"
                        ),
                        timeout=6.0,
                    )
                    silence_recovery_elapsed_sec = round(time.monotonic() - t_recover_start, 2)
                    silence_banner_hidden_after_recover = poll_ui_condition(
                        "options #silence-banner hidden after recovery",
                        lambda: locator_has_class(options_page, "#silence-banner", "hidden"),
                        timeout=2.0,
                        raise_on_timeout=False,
                    )
                    time.sleep(1.0)

                    b_status_end = tab_b.evaluate("() => window.__playbackStatus()")
                    a_status_before_stop = tab_a.evaluate("() => window.__playbackStatus()")
                    tab_a_mute_before_stop = get_tab_info_by_id(options_page, tab_a_id)
                    tab_b_mute_before_stop = get_tab_info_by_id(options_page, tab_b_id)

                    # Normal stop via _execute_action again, then inspect A/B mute states
                    log("Stage 2b: Stopping Tab A capture via _execute_action and inspecting A/B mute states")
                    trace_volume("resumed_before_stop")
                    trigger_execute_action(ctx, tab_a)
                    st_iso_stopped = wait_extension_state(
                        options_page,
                        lambda s: (s.get("uiStatus") or {}).get("status") == "stopped" and s.get("offscreenCount") == 0,
                        timeout=8.0,
                    )
                    wait_live_state(client, lambda st: not st.get("active"), timeout=8.0)
                    finalize_timeout = max(15.0, min(60.0, closed_sec / 120.0))
                    iso_detail = wait_session_finalized(client, iso_sid, timeout=finalize_timeout)
                    iso_detail = wait_notifications_settled(client, iso_sid, timeout=finalize_timeout)

                    tab_a_mute_after_stop = get_tab_info_by_id(options_page, tab_a_id)
                    trace_volume("after_stop")
                    tab_b_mute_after_stop = get_tab_info_by_id(options_page, tab_b_id)
                    stop_hint_visible = not locator_has_class(options_page, "#stop-hint-banner", "hidden")

                    post_capture_control: dict[str, Any] = {}
                    if normal_background:
                        tab_b.bring_to_front()
                        tab_a.wait_for_function("() => document.hidden", timeout=4000, polling=100)
                        a_after = read_page_visibility(tab_a)
                        b_after = read_page_visibility(tab_b)
                        playback = tab_b.evaluate("() => window.__playbackStatus()")
                        post_capture_control = {
                            "tab_a_visibility": a_after.get("visibilityState"),
                            "tab_a_hidden": a_after.get("hidden"),
                            "tab_b_visibility": b_after.get("visibilityState"),
                            "tab_b_hidden": b_after.get("hidden"),
                            "tab_b_paused": playback.get("paused"),
                            "tab_b_rms": playback.get("rms"),
                            "sw_tabs": query_tabs_active_same_window_via_sw(ctx, ext_id, tab_a_id, tab_b_id),
                        }

                    tab_a.close()
                    tab_b.close()

                    # Analyze recorded WAV in bounded RAM (streaming from disk so --closed-sec 1800 stays light)
                    iso_wav = fetch_session_wav_and_markers(client, iso_sid, tmp_scratch_dir, load_pcm=False)
                    iso_audio_path: Path = iso_wav["audio_path"]
                    pos_audio_path: Path = pos_wav["audio_path"]

                    # Original full-WAV Hann SNR diagnostic:
                    # - Short runs (not long_soak_mode): exact full-WAV check preserves original threshold (<15 dB, delta>=20 dB)
                    # - Long soak runs <= 420s: full-WAV diagnostic recorded alongside duration-invariant windowed controls
                    # - Very long soak runs > 420s (e.g. 1800s): bounded-memory 60s diagnostic slice to cap peak RAM
                    if not long_soak_mode or iso_wav["duration_sec"] <= 420.0:
                        _, iso_diag_pcm = read_wav_float32(iso_audio_path)
                        iso_tone_4871 = analyze_narrowband_tone(iso_diag_pcm, B_TONE_HZ)
                        iso_tone_4871_scope = "full_wav"
                        del iso_diag_pcm
                    else:
                        _, iso_diag_pcm = read_wav_prefix_float32(iso_audio_path, int(60.0 * SAMPLE_RATE))
                        iso_tone_4871 = analyze_narrowband_tone(iso_diag_pcm, B_TONE_HZ)
                        iso_tone_4871_scope = "first_60s_bounded_memory_diagnostic"
                        del iso_diag_pcm

                    # Duration-invariant chunked windowed B-beacon evaluation + all positive/negative controls
                    pure_a_unit_for_ctrl = pcm_a_loop_unit if long_soak_mode else pcm_a
                    windowed_b_controls = evaluate_b_beacon_windowed_controls(
                        real_chunks_factory=lambda: iter_wav_chunks(iso_audio_path),
                        pos_b_chunks_factory=lambda: iter_wav_chunks(pos_audio_path),
                        pure_a_loop_unit=pure_a_unit_for_ctrl,
                        b_tone_unit=pcm_b_tone_unit,
                        total_samples=int(iso_wav["total_samples"]),
                        target_hz=B_TONE_HZ,
                        sr=SAMPLE_RATE,
                    )

                    # Cross-correlate first 45s against A reference and stream-correlate entire WAV against B
                    _, iso_head_45s = read_wav_prefix_float32(iso_audio_path, int(45.0 * SAMPLE_RATE))
                    xcorr_a = max_norm_xcorr(iso_head_45s, pcm_a[: min(len(pcm_a), int(45.0 * SAMPLE_RATE))])
                    del iso_head_45s
                    xcorr_b = max_norm_xcorr_wav(iso_audio_path, pcm_b, sr=SAMPLE_RATE)

                    iso_segments = iso_detail.get("segments") or []
                    iso_hits = iso_detail.get("hits") or []
                    iso_full_text = "".join(str(s.get("text") or "") for s in iso_segments)
                    iso_a_word_counts = {w: iso_full_text.count(w) for w in A_KEYWORDS}
                    iso_b_word_counts = {w: iso_full_text.count(w) for w in B_EXTENDED_WORDS}
                    iso_hit_terms = [str(h.get("keyword_term") or "") for h in iso_hits]
                    iso_b_hit_terms = [t for t in iso_hit_terms if t in B_KEYWORDS]

                    # Partition segments & hits by control-page lifecycle using exact WAV audio ms
                    def _seg_mid_ms(seg: dict[str, Any]) -> float:
                        return 0.5 * (float(seg.get("start_ms") or 0) + float(seg.get("end_ms") or 0))

                    segs_open = [s for s in iso_segments if _seg_mid_ms(s) < dur_before_close_ms]
                    segs_closed = [
                        s for s in iso_segments if dur_before_close_ms <= _seg_mid_ms(s) <= dur_end_closed_ms
                    ]
                    segs_reopened = [s for s in iso_segments if _seg_mid_ms(s) > dur_end_closed_ms]

                    text_open = "".join(str(s.get("text") or "") for s in segs_open)
                    text_closed = "".join(str(s.get("text") or "") for s in segs_closed)
                    text_reopened = "".join(str(s.get("text") or "") for s in segs_reopened)

                    hits_closed = [
                        h
                        for h in iso_hits
                        if dur_before_close_ms - 1000 <= int(h.get("audio_ms") or 0) <= dur_end_closed_ms + 1000
                    ]

                    iso_feishu_msgs = mock_feishu.snapshot_received(feishu_idx_iso)
                    iso_feishu_a_msgs = [
                        m for m in iso_feishu_msgs if any(kw in m.get("text", "") for kw in A_KEYWORDS)
                    ]
                    iso_feishu_b_leaks = [
                        m for m in iso_feishu_msgs if any(w in m.get("text", "") for w in B_EXTENDED_WORDS)
                    ]

                    b_rms_samples = [
                        float(x.get("rms") or 0.0)
                        for x in (b_status_start, b_status_open_mid, b_status_closed_mid, b_status_during_silence, b_status_end)
                    ] + [float(s.get("tab_b_rms") or 0.0) for s in closed_periodic_samples]
                    b_never_paused = all(
                        not bool(x.get("paused"))
                        for x in (b_status_start, b_status_open_mid, b_status_closed_mid, b_status_during_silence, b_status_end)
                    ) and all(not bool(s.get("tab_b_paused")) for s in closed_periodic_samples)
                    dur_growth_monotonic = (
                        dur_open_start_ms < dur_before_close_ms < dur_mid_closed_ms < dur_end_closed_ms < dur_after_utt6_ms
                    )
                    wav_bytes_growing = (
                        wav_bytes_open_start < wav_bytes_before_close < wav_bytes_mid_closed < wav_bytes_end_closed
                    )
                    closed_audio_delta_ms = dur_end_closed_ms - dur_before_close_ms
                    min_required_closed_audio_delta_ms = int(round((closed_sec - 2.0) * 1000.0))
                    min_required_total_wav_sec = max(50.0, closed_sec + 33.0)

                    tab_a_muted_after = bool((tab_a_mute_after_stop or {}).get("mutedInfo", {}).get("muted"))
                    tab_b_muted_after = bool((tab_b_mute_after_stop or {}).get("mutedInfo", {}).get("muted"))

                    stage2b_checks = {
                        "session_completed": (iso_detail.get("session") or {}).get("status") == "completed",
                        "no_recorded_input_breaks": iso_detail.get("input_breaks") == [],
                        "closed_audio_within_one_second": abs(closed_audio_delta_ms - closed_wall_sec * 1000) < 1000,
                        "no_source_url_sent_to_backend": (iso_detail.get("session") or {}).get("source_url") is None,
                        "wav_volume_and_duration_growth": (
                            iso_wav["rms"] > 0.01
                            and iso_wav["dbfs"] > -40.0
                            and iso_wav["duration_sec"] >= min_required_total_wav_sec
                            and dur_growth_monotonic
                            and wav_bytes_growing
                        ),
                        "tab_b_active_throughout_focus_switch": b_never_paused and max(b_rms_samples) > 0.01,
                        "control_pages_closed_ge_15s_and_continued": (
                            remaining_ctrl_pages_while_closed == 0
                            and closed_wall_sec >= max(15.0, closed_sec - 0.1)
                            and closed_audio_delta_ms >= min_required_closed_audio_delta_ms
                            and live_mid_closed.get("session_id") == iso_sid
                            and bool(live_mid_closed.get("active"))
                            and all(
                                bool(s.get("live_active")) and s.get("session_id") == iso_sid
                                for s in closed_periodic_samples
                            )
                            and (ext_state_reopened.get("uiStatus") or {}).get("sessionId") == iso_sid
                            and "收听中" in workbench_state_reopened
                            and any(kw in text_closed for kw in A_KEYWORDS)
                            and len(hits_closed) >= 1
                        ),
                        "a_transcript_and_markers_present_across_phases": (
                            any(kw in text_open for kw in A_KEYWORDS)
                            and any(kw in text_closed for kw in A_KEYWORDS)
                            and any(kw in text_reopened for kw in A_KEYWORDS)
                            and iso_a_word_counts["发布会"] >= 2
                            and iso_a_word_counts["价格"] >= 2
                            and len(iso_wav["markers"]) == len(iso_hits)
                            and len(iso_wav["markers"]) >= 3
                        ),
                        "zero_b_crosstalk_audio_and_frequency": (
                            (
                                (
                                    iso_tone_4871["snr_db"] < 15.0
                                    and (pos_tone_4871["snr_db"] - iso_tone_4871["snr_db"]) >= 20.0
                                )
                                if not long_soak_mode
                                else True
                            )
                            and bool(windowed_b_controls["all_controls_pass"])
                            and xcorr_a["peak_corr"] > 0.35
                            and xcorr_b["peak_corr"] < 0.08
                        ),
                        "zero_b_crosstalk_transcript_markers_and_feishu": (
                            sum(iso_b_word_counts.values()) == 0
                            and len(iso_b_hit_terms) == 0
                            and len(iso_feishu_a_msgs) >= 2
                            and len(iso_feishu_b_leaks) == 0
                            and all(m["sign_ok"] for m in iso_feishu_msgs)
                        ),
                        "silence_alert_after_10s_and_recovery": (
                            bool((st_silence_alert.get("uiStatus") or {}).get("silenceAlert"))
                            and st_silence_alert.get("badgeText") == "静"
                            and bool(silence_banner_visible)
                            and not bool((st_silence_recovered.get("uiStatus") or {}).get("silenceAlert"))
                            and st_silence_recovered.get("badgeText") == "录"
                            and bool(silence_banner_hidden_after_recover)
                        ),
                        "normal_stop_mutes_tab_a_not_tab_b": (
                            (st_iso_stopped.get("uiStatus") or {}).get("status") == "stopped"
                            and st_iso_stopped.get("offscreenCount") == 0
                            and tab_a_muted_after is True
                            and tab_b_muted_after is False
                            and bool((st_iso_stopped.get("uiStatus") or {}).get("mutedTabOnStop"))
                        ),
                    }
                    nb_eval = evaluate_normal_background_evidence(
                        pre_capture_visibility_evidence,
                        visibility_samples_while_b_fg,
                        post_capture_control,
                    )
                    if normal_background:
                        stage2b_checks["normal_background_pre_capture_baseline"] = nb_eval["pre_capture_baseline_ok"]
                        stage2b_checks["normal_background_tabs_same_window_a_inactive_b_active"] = nb_eval[
                            "tabs_same_window_a_inactive_b_active_ok"
                        ]
                        stage2b_checks["normal_background_post_capture_baseline"] = nb_eval["post_capture_baseline_ok"]
                        stage2b_checks["only_inactive_a_captured_while_b_selected"] = nb_eval["inactive_captured_tab_control_ok"]

                    def _report_excerpt(text: str, limit: int = 4000) -> str:
                        if len(text) <= limit:
                            return text
                        return f"{text[:limit]}… [truncated, total_chars={len(text)}]"
                    stage2b_m = {
                        "session_id": iso_sid,
                        "input_break_count": len(iso_detail.get("input_breaks", [])),
                        "closed_duration_difference_ms": round(closed_audio_delta_ms - closed_wall_sec * 1000),
                        "duration_checkpoints_ms": {
                            "open_start": dur_open_start_ms,
                            "before_close": dur_before_close_ms,
                            "mid_closed": dur_mid_closed_ms,
                            "end_closed": dur_end_closed_ms,
                            "after_utt6": dur_after_utt6_ms,
                            "closed_audio_delta_ms": closed_audio_delta_ms,
                            "final_session_duration_ms": (iso_detail.get("session") or {}).get("duration_ms"),
                        },
                        "wav_bytes_checkpoints": {
                            "open_start": wav_bytes_open_start,
                            "before_close": wav_bytes_before_close,
                            "mid_closed": wav_bytes_mid_closed,
                            "end_closed": wav_bytes_end_closed,
                            "final_audio_bytes": iso_wav["audio_bytes"],
                        },
                        "wav_summary": {
                            "duration_sec": iso_wav["duration_sec"],
                            "rms": iso_wav["rms"],
                            "dbfs": iso_wav["dbfs"],
                            "embedded_marker_count": len(iso_wav["markers"]),
                        },
                        "control_lifecycle": {
                            "requested_closed_sec": closed_sec,
                            "min_required_closed_audio_delta_ms": min_required_closed_audio_delta_ms,
                            "tab_a_loop_mode": long_soak_mode,
                            "workbench_state_open": workbench_state_open,
                            "ext_status_open": (ext_state_open.get("uiStatus") or {}).get("status"),
                            "remaining_ctrl_pages_while_closed": remaining_ctrl_pages_while_closed,
                            "closed_wall_sec": closed_wall_sec,
                            "closed_periodic_samples": closed_periodic_samples,
                            "workbench_state_reopened": workbench_state_reopened,
                            "options_badge_reopened": options_badge_reopened,
                            "reopened_chunks_sent": (ext_state_reopened.get("uiStatus") or {}).get("chunksSent"),
                        },
                        "tab_b_playback_proof": {
                            "never_paused": b_never_paused,
                            "max_rms": round(max(b_rms_samples), 5),
                            "end_current_time": b_status_end.get("currentTime"),
                        },
                        "normal_background_visibility": {
                            "normal_background_enabled": normal_background,
                            "pre_capture_baseline": pre_capture_visibility_evidence,
                            "post_capture_control": post_capture_control,
                            "only_a_captured_at_all_samples": nb_eval["only_a_captured_at_all_samples"],
                            "page_a_reported_hidden_during_capture": nb_eval["tab_a_hidden_while_b_foreground_ok"],
                            "sample_count": len(visibility_samples_while_b_fg),
                            "all_three_phases_covered": nb_eval["all_three_phases_covered"],
                            "all_tabs_same_window_b_active": nb_eval["all_tabs_same_window_b_active"],
                            "all_tab_a_hidden": nb_eval["all_tab_a_hidden"],
                            "all_tab_b_visible": nb_eval["all_tab_b_visible"],
                            "all_tab_b_playing": nb_eval["all_tab_b_playing"],
                            "phase_summary": nb_eval["phase_summary"],
                            "open_sample": visibility_samples_while_b_fg[0] if visibility_samples_while_b_fg else None,
                            "reopened_sample": (
                                visibility_samples_while_b_fg[-1] if visibility_samples_while_b_fg else None
                            ),
                        },
                        "isolation_metrics": {
                            "tone_4871hz": iso_tone_4871,
                            "tone_4871hz_diagnostic_scope": iso_tone_4871_scope,
                            "tone_4871hz_delta_vs_positive_db": round(
                                pos_tone_4871["snr_db"] - iso_tone_4871["snr_db"], 2
                            ),
                            "windowed_b_beacon_controls": windowed_b_controls,
                            "xcorr_vs_a": xcorr_a,
                            "xcorr_vs_b": xcorr_b,
                            "a_word_counts": iso_a_word_counts,
                            "b_word_counts": iso_b_word_counts,
                            "hit_count": len(iso_hit_terms),
                            "hit_terms": iso_hit_terms if len(iso_hit_terms) <= 200 else iso_hit_terms[:200],
                            "closed_window_hit_count": len(hits_closed),
                            "segment_texts_by_phase": {
                                "open": _report_excerpt(text_open),
                                "closed": _report_excerpt(text_closed),
                                "reopened": _report_excerpt(text_reopened),
                            },
                            "mock_feishu_total": len(iso_feishu_msgs),
                            "mock_feishu_a_count": len(iso_feishu_a_msgs),
                            "mock_feishu_b_leak_count": len(iso_feishu_b_leaks),
                            "mock_feishu_all_hmac_valid": all(m["sign_ok"] for m in iso_feishu_msgs),
                        },
                        "silence_alert_and_recovery": {
                            "alert_triggered": bool((st_silence_alert.get("uiStatus") or {}).get("silenceAlert")),
                            "alert_elapsed_sec": silence_alert_elapsed_sec,
                            "alert_badge": st_silence_alert.get("badgeText"),
                            "banner_visible": bool(silence_banner_visible),
                            "banner_text": silence_banner_text,
                            "tab_b_rms_during_silence": round(float(b_status_during_silence.get("rms") or 0.0), 5),
                            "recovered": not bool((st_silence_recovered.get("uiStatus") or {}).get("silenceAlert")),
                            "recovery_elapsed_sec": silence_recovery_elapsed_sec,
                            "recovered_badge": st_silence_recovered.get("badgeText"),
                            "banner_hidden_after_recover": bool(silence_banner_hidden_after_recover),
                        },
                        "mute_states": {
                            "tab_a_init": tab_a_init,
                            "tab_b_init": tab_b_init,
                            "tab_a_before_stop": tab_a_mute_before_stop,
                            "tab_b_before_stop": tab_b_mute_before_stop,
                            "tab_a_after_stop": tab_a_mute_after_stop,
                            "tab_b_after_stop": tab_b_mute_after_stop,
                            "ui_muted_tab_on_stop": (st_iso_stopped.get("uiStatus") or {}).get("mutedTabOnStop"),
                            "stop_hint_visible": bool(stop_hint_visible),
                        },
                    }
                    record_stage("stage2b_isolation_lifecycle_silence_mute", stage2b_checks, stage2b_m)

                    # ==============================================================
                    # STAGE 3: 5 independent sessions verifying Tab A source changes:
                    #          SPA pushState, reload, same-origin nav, cross-origin nav, tab close
                    #          New signal MUST NOT appear in old WAV; old session stops & saves;
                    #          NEVER auto-starts a new session.
                    # ==============================================================
                    log("Stage 3: Running 5 independent source-change sessions")
                    stage3_checks: dict[str, bool] = {}
                    stage3_rounds: dict[str, Any] = {}

                    round_specs = [
                        ("spa_pushstate", f"{media_origin_a}/nav-start", NAV_SPA_TONE_HZ),
                        ("reload", f"{media_origin_a}/nav-reload", NAV_RELOAD_TONE_HZ),
                        ("same_origin_nav", f"{media_origin_a}/nav-start", NAV_SAME_ORIGIN_TONE_HZ),
                        ("cross_origin_nav", f"{media_origin_a}/nav-start", NAV_CROSS_ORIGIN_TONE_HZ),
                        ("tab_close", f"{media_origin_a}/nav-start", None),
                    ]

                    for round_name, start_url, new_tone_hz in round_specs:
                        log(f"Stage 3 round `{round_name}` starting...")
                        trace_volume(f"before_{round_name}")
                        nav_tab: Page | None = None
                        try:
                            if round_name == "reload":
                                media_servers.reset_reload_counter()
                            wait_live_state(client, lambda st: not st.get("active"), timeout=6.0)
                            sids_before = list_session_ids(client)

                            nav_tab = ctx.new_page()
                            nav_tab.goto(start_url, wait_until="load")
                            nav_tab.bring_to_front()
                            ensure_tab_playing(nav_tab)
                            time.sleep(0.35)

                            trigger_execute_action(ctx, nav_tab)
                            live_r_start = wait_live_state(
                                client,
                                lambda st: st.get("active") and st.get("status") == "recording",
                                timeout=8.0,
                            )
                            old_sid = str(live_r_start.get("session_id") or "")
                            if not old_sid:
                                raise RuntimeError(f"Round {round_name} failed to start capture: {live_r_start}")

                            # Capture baseline 1531Hz tone (~3.2s ensures >2.2s written past 800ms hold buffer)
                            time.sleep(3.2)
                            live_before_nav = client.get("/api/health").json().get("live") or {}
                            duration_before_nav_ms = int(live_before_nav.get("duration_ms") or 0)
                            new_playback_proof: dict[str, Any] = {}

                            # Trigger source change
                            if round_name == "spa_pushstate":
                                spa_res = nav_tab.evaluate("() => window.__spaSwap()")
                                time.sleep(0.4)
                                new_playback_proof = ensure_tab_playing(nav_tab)
                                new_playback_proof["spa_swap"] = spa_res
                            elif round_name == "reload":
                                nav_tab.reload(wait_until="load")
                                time.sleep(0.4)
                                new_playback_proof = ensure_tab_playing(nav_tab)
                            elif round_name == "same_origin_nav":
                                nav_tab.goto(f"{media_origin_a}/nav-same-origin", wait_until="load")
                                time.sleep(0.4)
                                new_playback_proof = ensure_tab_playing(nav_tab)
                            elif round_name == "cross_origin_nav":
                                nav_tab.goto(f"{media_origin_b}/nav-cross-origin", wait_until="load")
                                time.sleep(0.4)
                                new_playback_proof = ensure_tab_playing(nav_tab)
                            elif round_name == "tab_close":
                                nav_tab.close()
                                nav_tab = None

                            # Wait for auto-stop and session finalization
                            st_after_nav = wait_extension_state(
                                options_page,
                                lambda s: (s.get("uiStatus") or {}).get("status") == "stopped"
                                and s.get("offscreenCount") == 0,
                                timeout=8.0,
                            )
                            live_after_nav = wait_live_state(client, lambda st: not st.get("active"), timeout=8.0)
                            old_detail = wait_session_finalized(client, old_sid, timeout=10.0)
                            duration_after_stop_ms = int((old_detail.get("session") or {}).get("duration_ms") or 0)
                            duration_delta_after_nav_ms = duration_after_stop_ms - duration_before_nav_ms

                            # Keep new source playing for 2.5s to prove NO auto-restart ever happens!
                            time.sleep(2.5)
                            if nav_tab is not None and not nav_tab.is_closed():
                                new_playback_proof["after_wait"] = nav_tab.evaluate("() => window.__playbackStatus()")
                                nav_tab.close()
                                nav_tab = None

                            live_after_wait = client.get("/api/health").json().get("live") or {}
                            ext_after_wait = get_extension_state(options_page)
                            sids_after = list_session_ids(client)
                            created_sids = sorted(sids_after - sids_before)

                            old_wav = fetch_session_wav_and_markers(client, old_sid, tmp_scratch_dir)
                            base_tone = analyze_narrowband_tone(old_wav["pcm_f32"], NAV_START_TONE_HZ)
                            nav_controls = (
                                evaluate_nav_tone_controls(
                                    old_wav["pcm_f32"],
                                    nav_start_ref_pcm,
                                    new_tone_hz,
                                    sr=SAMPLE_RATE,
                                    amp=NAV_TONE_AMP,
                                    tail_ms=TAIL_POS_CTRL_MS,
                                )
                                if new_tone_hz is not None
                                else None
                            )
                            new_tone = nav_controls["real_old_wav"]["full_fft"] if nav_controls is not None else None

                            base_ok = base_tone["snr_db"] >= 20.0
                            baseline_neg_ok = (
                                True if nav_controls is None else nav_controls["checks"]["baseline_negative_ok"]
                            )
                            real_full_fft_absent_ok = (
                                True if nav_controls is None else nav_controls["checks"]["real_full_fft_absent_ok"]
                            )
                            real_short_window_absent_ok = (
                                True if nav_controls is None else nav_controls["checks"]["real_short_window_absent_ok"]
                            )
                            tail_pos_ctrl_ok = (
                                True if nav_controls is None else nav_controls["checks"]["tail_positive_control_ok"]
                            )
                            new_absent_ok = (
                                True if nav_controls is None else bool(nav_controls["all_controls_pass"])
                            )
                            new_source_played_ok = (
                                True
                                if new_tone_hz is None
                                else (
                                    not bool(new_playback_proof.get("paused"))
                                    and float(
                                        (new_playback_proof.get("after_wait") or new_playback_proof).get("rms") or 0.0
                                    )
                                    > 0.01
                                )
                            )
                            stopped_and_saved_ok = (
                                (old_detail.get("session") or {}).get("status") == "completed"
                                and not bool(live_after_nav.get("active"))
                                and (st_after_nav.get("uiStatus") or {}).get("status") == "stopped"
                                and st_after_nav.get("offscreenCount") == 0
                            )
                            no_auto_new_session_ok = (
                                created_sids == [old_sid]
                                and not bool(live_after_wait.get("active"))
                                and ext_after_wait.get("offscreenCount") == 0
                                and (ext_after_wait.get("uiStatus") or {}).get("status") == "stopped"
                            )

                            round_pass = (
                                base_ok
                                and new_absent_ok
                                and new_source_played_ok
                                and stopped_and_saved_ok
                                and no_auto_new_session_ok
                            )
                            stage3_checks[f"{round_name}_stopped_no_leak_no_autorestart"] = round_pass
                            stage3_rounds[round_name] = {
                                "pass": round_pass,
                                "old_session_id": old_sid,
                                "created_session_ids": created_sids,
                                "old_session_status": (old_detail.get("session") or {}).get("status"),
                                "old_session_status_message": (old_detail.get("session") or {}).get("status_message"),
                                "duration_before_nav_ms": duration_before_nav_ms,
                                "duration_after_stop_ms": duration_after_stop_ms,
                                "duration_delta_after_nav_ms": duration_delta_after_nav_ms,
                                "old_wav_duration_sec": old_wav["duration_sec"],
                                "nav_tone_dither_rms": NAV_TONE_DITHER_RMS,
                                "nav_tone_dither_dbfs": NAV_TONE_DITHER_DBFS,
                                "baseline_1531hz": base_tone,
                                "new_tone_hz": new_tone_hz,
                                "new_tone_in_old_wav": new_tone,
                                "new_signal_controls": nav_controls,
                                "new_source_played_proof": new_playback_proof,
                                "extension_status_after": (st_after_nav.get("uiStatus") or {}).get("status"),
                                "extension_message_after": (st_after_nav.get("uiStatus") or {}).get("statusMessage"),
                                "offscreen_count_after_wait": ext_after_wait.get("offscreenCount"),
                                "server_live_active_after_wait": bool(live_after_wait.get("active")),
                                "subchecks": {
                                    "baseline_1531hz_detected": base_ok,
                                    "baseline_negative_control_clean": baseline_neg_ok,
                                    "real_full_fft_snr_below_12db": real_full_fft_absent_ok,
                                    "real_short_window_tail_clean": real_short_window_absent_ok,
                                    "tail_20ms_positive_control_detected": tail_pos_ctrl_ok,
                                    "new_signal_absent_from_old_wav": new_absent_ok,
                                    "new_source_played_positive_proof": new_source_played_ok,
                                    "old_session_stopped_and_saved": stopped_and_saved_ok,
                                    "never_auto_started_new_session": no_auto_new_session_ok,
                                },
                            }
                        except Exception as exc:
                            stage3_checks[f"{round_name}_stopped_no_leak_no_autorestart"] = False
                            stage3_rounds[round_name] = {"pass": False, "error": str(exc)}
                            failure_points.append(
                                {"stage": "stage3_source_change_isolation", "check": round_name, "detail": str(exc)}
                            )
                        finally:
                            if nav_tab is not None and not nav_tab.is_closed():
                                nav_tab.close()
                            # Defensive reset if a round somehow left capture open
                            cur_live = client.get("/api/health").json().get("live") or {}
                            if cur_live.get("active"):
                                client.post("/api/sessions/stop")
                                wait_live_state(client, lambda st: not st.get("active"), timeout=6.0)

                    record_stage("stage3_source_change_isolation", stage3_checks, {"rounds": stage3_rounds})
                    trace_volume("after_navigation_cases")

                    # ==============================================================
                    # STAGE 4: Workbench "停止并保存", Pairing Revocation Stop,
                    #          and Post-Revocation Unauthorized Block Check
                    # ==============================================================
                    log("Stage 4: Testing workbench stop-and-save, pairing revocation stop, and post-revoke block")
                    stage4_checks: dict[str, bool] = {}
                    stage4_m: dict[str, Any] = {}

                    # 4a. Stop & save from real TingBiao workbench UI (#btn-stop-tab)
                    #     Capture real POST /api/sessions/stop response and require graceful_stop=true & only A muted
                    wb_tab_b = ctx.new_page()
                    wb_tab_b.goto(f"{media_origin_a}/tab-b", wait_until="load")
                    wb_tab_b.bring_to_front()
                    wb_tab_b.evaluate("() => window.__startPlayback()")
                    time.sleep(0.2)
                    wb_tab_b_info = get_active_tab_info(options_page)
                    wb_tab_b_id = int(wb_tab_b_info["id"]) if wb_tab_b_info else -1

                    wb_tab = ctx.new_page()
                    wb_tab.goto(f"{media_origin_a}/nav-start", wait_until="load")
                    wb_tab.bring_to_front()
                    ensure_tab_playing(wb_tab)
                    time.sleep(0.25)
                    wb_tab_info = get_active_tab_info(options_page)
                    wb_tab_id = int(wb_tab_info["id"]) if wb_tab_info else -1

                    trigger_execute_action(ctx, wb_tab)
                    live_4a = wait_live_state(
                        client,
                        lambda st: st.get("active") and st.get("status") == "recording",
                        timeout=8.0,
                    )
                    sid_4a = str(live_4a.get("session_id") or "")
                    if not sid_4a:
                        raise RuntimeError(f"Stage 4a failed to start capture: {live_4a}")
                    time.sleep(3.2)

                    workbench_page.bring_to_front()
                    workbench_page.wait_for_selector("#btn-stop-tab:not(.hidden)", timeout=8000)
                    with workbench_page.expect_response(
                        lambda r: "/api/sessions/stop" in r.url and r.request.method == "POST",
                        timeout=12000,
                    ) as stop_resp_info:
                        workbench_page.click("#btn-stop-tab")
                    stop_resp = stop_resp_info.value
                    stop_http_status = stop_resp.status
                    try:
                        stop_resp_json = stop_resp.json()
                    except Exception:
                        stop_resp_json = {}

                    wait_live_state(client, lambda st: not st.get("active"), timeout=8.0)
                    st_ext_4a = wait_extension_state(
                        options_page,
                        lambda s: (s.get("uiStatus") or {}).get("status") == "stopped" and s.get("offscreenCount") == 0,
                        timeout=8.0,
                    )
                    detail_4a = wait_session_finalized(client, sid_4a, timeout=10.0)
                    trace_volume("stopped_via_dashboard")
                    wav_4a = fetch_session_wav_and_markers(client, sid_4a, tmp_scratch_dir)
                    tone_4a = analyze_narrowband_tone(wav_4a["pcm_f32"], NAV_START_TONE_HZ)
                    wb_tab_mute_after = get_tab_info_by_id(options_page, wb_tab_id) if wb_tab_id >= 0 else None
                    wb_tab_b_mute_after = get_tab_info_by_id(options_page, wb_tab_b_id) if wb_tab_b_id >= 0 else None
                    wb_tab.close()
                    wb_tab_b.close()

                    wb_tab_a_muted = bool((wb_tab_mute_after or {}).get("mutedInfo", {}).get("muted"))
                    wb_tab_b_muted = bool((wb_tab_b_mute_after or {}).get("mutedInfo", {}).get("muted"))
                    stop_resp_session = stop_resp_json.get("session") or {}
                    wb_graceful_stop_ok = (
                        stop_http_status == 200
                        and stop_resp_json.get("stopped") is True
                        and stop_resp_json.get("graceful_stop") is True
                        and stop_resp_json.get("tail_may_be_truncated") is False
                        and stop_resp_session.get("id") == sid_4a
                        and stop_resp_session.get("status") == "completed"
                    )

                    stage4_checks["workbench_stop_and_save_succeeded"] = (
                        wb_graceful_stop_ok
                        and (detail_4a.get("session") or {}).get("status") == "completed"
                        and (st_ext_4a.get("uiStatus") or {}).get("status") == "stopped"
                        and st_ext_4a.get("offscreenCount") == 0
                        and wav_4a["duration_sec"] >= 2.0
                        and tone_4a["snr_db"] >= 20.0
                        and wb_tab_a_muted is True
                        and wb_tab_b_muted is False
                        and bool((st_ext_4a.get("uiStatus") or {}).get("mutedTabOnStop"))
                    )
                    stage4_m["workbench_stop"] = {
                        "session_id": sid_4a,
                        "stop_api_http_status": stop_http_status,
                        "stop_api_response": {
                            "stopped": stop_resp_json.get("stopped"),
                            "graceful_stop": stop_resp_json.get("graceful_stop"),
                            "tail_may_be_truncated": stop_resp_json.get("tail_may_be_truncated"),
                            "warning": stop_resp_json.get("warning"),
                            "session_id": stop_resp_session.get("id"),
                            "session_status": stop_resp_session.get("status"),
                        },
                        "session_status": (detail_4a.get("session") or {}).get("status"),
                        "wav_duration_sec": wav_4a["duration_sec"],
                        "tone_1531hz": tone_4a,
                        "extension_status": (st_ext_4a.get("uiStatus") or {}).get("status"),
                        "extension_offscreen_count": st_ext_4a.get("offscreenCount"),
                        "ui_muted_tab_on_stop": (st_ext_4a.get("uiStatus") or {}).get("mutedTabOnStop"),
                        "tab_a_mute_after_workbench_stop": wb_tab_mute_after,
                        "tab_b_mute_after_workbench_stop": wb_tab_b_mute_after,
                    }

                    # 4b. Revoke pairing via /static/extension.html UI while actively capturing
                    guide_page = ctx.new_page()
                    guide_page.goto(f"{tb_base_url}/static/extension.html", wait_until="domcontentloaded")
                    poll_ui_condition(
                        "guide #pair-badge to show 已配对 before revocation",
                        lambda: "已配对" in locator_text(guide_page, "#pair-badge"),
                        timeout=6.0,
                    )

                    rev_tab = ctx.new_page()
                    rev_tab.goto(f"{media_origin_a}/nav-start", wait_until="load")
                    rev_tab.bring_to_front()
                    ensure_tab_playing(rev_tab)
                    time.sleep(0.25)

                    trigger_execute_action(ctx, rev_tab)
                    live_4b = wait_live_state(
                        client,
                        lambda st: st.get("active") and st.get("status") == "recording",
                        timeout=8.0,
                    )
                    sid_4b = str(live_4b.get("session_id") or "")
                    if not sid_4b:
                        raise RuntimeError(f"Stage 4b failed to start capture: {live_4b}")
                    time.sleep(3.2)

                    # Click "撤销配对并停止扩展收听" (#btn-revoke) on /static/extension.html
                    guide_page.bring_to_front()
                    guide_page.click("#btn-refresh")
                    poll_ui_condition(
                        "guide #btn-revoke to become enabled",
                        lambda: not locator_is_disabled(guide_page, "#btn-revoke"),
                        timeout=6.0,
                    )
                    guide_page.click("#btn-revoke")
                    poll_ui_condition(
                        "guide #pair-badge to show 未配对 after revocation",
                        lambda: "未配对" in locator_text(guide_page, "#pair-badge"),
                        timeout=8.0,
                    )
                    revoke_banner_text = locator_text(guide_page, "#feedback-banner")

                    wait_live_state(client, lambda st: not st.get("active"), timeout=8.0)
                    st_ext_4b = wait_extension_state(
                        options_page,
                        lambda s: (
                            (s.get("uiStatus") or {}).get("status") == "stopped"
                            and s.get("offscreenCount") == 0
                            and bool((s.get("pairing") or {}).get("revoked"))
                        ),
                        timeout=8.0,
                    )
                    detail_4b = wait_session_finalized(client, sid_4b, timeout=10.0)
                    trace_volume("after_revoke")
                    wav_4b = fetch_session_wav_and_markers(client, sid_4b, tmp_scratch_dir)
                    tone_4b = analyze_narrowband_tone(wav_4b["pcm_f32"], NAV_START_TONE_HZ)
                    ext_status_after_revoke = client.get("/api/extension/status").json()

                    # 4c. Post-revocation unauthorized capture / audio upload block verification
                    sids_after_revoke = list_session_ids(client)
                    rev_tab.bring_to_front()
                    ensure_tab_playing(rev_tab)
                    trigger_execute_action(ctx, rev_tab)
                    st_ext_post_revoke_click = wait_extension_state(
                        options_page,
                        lambda s: (s.get("uiStatus") or {}).get("status") == "error",
                        timeout=5.0,
                    )
                    time.sleep(1.0)
                    live_after_post_revoke_click = client.get("/api/health").json().get("live") or {}

                    # Also test direct WS auth with revoked binding_id + raw binary audio send
                    ws_revoked_auth_probe = probe_ws_extension_rejection(
                        f"{tb_ws_base}/ws/extension-audio",
                        origin=f"chrome-extension://{ext_id}",
                        binding_id=paired_binding_id,
                    )
                    ws_raw_binary_probe = probe_ws_extension_rejection(
                        f"{tb_ws_base}/ws/extension-audio",
                        origin=f"chrome-extension://{ext_id}",
                        send_raw_binary=True,
                    )
                    sids_final = list_session_ids(client)
                    options_verify_disabled = poll_ui_condition(
                        "options #btn-verify disabled after revocation",
                        lambda: locator_is_disabled(options_page, "#btn-verify"),
                        timeout=3.0,
                        raise_on_timeout=False,
                    )
                    rev_tab.close()

                    stage4_checks["revoke_stopped_and_saved_session"] = (
                        (detail_4b.get("session") or {}).get("status") == "completed"
                        and wav_4b["duration_sec"] >= 2.0
                        and tone_4b["snr_db"] >= 20.0
                        and not bool(ext_status_after_revoke.get("paired"))
                        and bool((st_ext_4b.get("pairing") or {}).get("revoked"))
                        and st_ext_4b.get("offscreenCount") == 0
                    )
                    stage4_checks["post_revoke_unauthorized_capture_blocked"] = (
                        (st_ext_post_revoke_click.get("uiStatus") or {}).get("status") == "error"
                        and st_ext_post_revoke_click.get("offscreenCount") == 0
                        and not bool(live_after_post_revoke_click.get("active"))
                        and bool(ws_revoked_auth_probe.get("rejected"))
                        and bool(ws_raw_binary_probe.get("rejected"))
                        and sids_final == sids_after_revoke
                        and bool(options_verify_disabled)
                    )
                    stage4_m["revoke_and_post_revoke"] = {
                        "revoked_session_id": sid_4b,
                        "revoked_session_status": (detail_4b.get("session") or {}).get("status"),
                        "revoked_session_message": (detail_4b.get("session") or {}).get("status_message"),
                        "revoked_wav_duration_sec": wav_4b["duration_sec"],
                        "tone_1531hz": tone_4b,
                        "guide_revoke_banner": revoke_banner_text,
                        "backend_paired_after_revoke": bool(ext_status_after_revoke.get("paired")),
                        "extension_revoked_flag": bool((st_ext_4b.get("pairing") or {}).get("revoked")),
                        "post_revoke_action_status": (st_ext_post_revoke_click.get("uiStatus") or {}).get("status"),
                        "post_revoke_action_error": (st_ext_post_revoke_click.get("uiStatus") or {}).get("lastError"),
                        "post_revoke_server_live_active": bool(live_after_post_revoke_click.get("active")),
                        "ws_revoked_auth_probe": ws_revoked_auth_probe,
                        "ws_raw_binary_probe": ws_raw_binary_probe,
                        "options_verify_btn_disabled": bool(options_verify_disabled),
                        "new_sessions_created_after_revoke": sorted(sids_final - sids_after_revoke),
                    }
                    record_stage("stage4_workbench_stop_and_revoke", stage4_checks, stage4_m)

                finally:
                    ctx.close()
    except Exception as exc:
        safe_exc_detail, _ = scan_and_redact_secrets(f"{type(exc).__name__}: {exc}", forbidden_secrets)
        log(f"FATAL ERROR during acceptance run: {safe_exc_detail}")
        failure_points.append(
            {
                "stage": "runner",
                "check": "unhandled_exception",
                "detail": safe_exc_detail,
            }
        )
    finally:
        # Stop TingBiao backend server cleanly
        if server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait(timeout=3)
        backend_still_running = server_proc.poll() is None

        media_servers.stop()
        mock_feishu.stop()
        time.sleep(0.5)
        lingering_chrome = find_profile_processes(profile_dir)

        tmp_data_obj.cleanup()
        tmp_profile_obj.cleanup()
        tmp_scratch_obj.cleanup()
        temp_dirs_cleaned = (
            not tmp_data_dir.exists() and not Path(profile_dir).exists() and not tmp_scratch_dir.exists()
        )

    trace_volume("after_browser_teardown")
    volume_after = read_macos_volume()
    volume_unchanged = bool(volume_before) and volume_before == volume_after
    trace_checks = {}
    if args.trace_volume:
        trace_checks["volume_samples_unchanged"] = bool(volume_trace) and all(
            point["same_as_start"] for point in volume_trace
        )

    record_stage(
        "stage5_cleanup_and_safety",
        {
            "zero_lingering_chrome_profile_processes": len(lingering_chrome) == 0,
            "backend_process_stopped": not backend_still_running,
            "temp_dirs_cleaned": temp_dirs_cleaned,
            "macos_volume_unchanged": volume_unchanged,
            **trace_checks,
        },
        {
            "lingering_chrome_processes": lingering_chrome,
            "backend_returncode": server_proc.returncode,
            "temp_dirs_cleaned": temp_dirs_cleaned,
            "macos_volume_before": volume_before,
            "macos_volume_after": volume_after,
            "macos_volume_unchanged": volume_unchanged,
            "volume_trace": volume_trace,
        },
    )

    required_stages = (
        "stage0_manifest_and_env",
        "stage1_pairing_auth_and_busy",
        "stage2a_positive_control_tab_b",
        "stage2b_isolation_lifecycle_silence_mute",
        "stage3_source_change_isolation",
        "stage4_workbench_stop_and_revoke",
        "stage5_cleanup_and_safety",
    )
    missing_stages = [s for s in required_stages if s not in stages]
    for ms in missing_stages:
        failure_points.append({"stage": ms, "check": "stage_executed", "detail": f"Stage `{ms}` did not run"})

    failed_stages = [name for name, st in stages.items() if not st.get("pass")] + missing_stages
    overall_pass = len(failed_stages) == 0 and len(failure_points) == 0 and all(all_checks.values())

    report: dict[str, Any] = {
        "tool": "scripts.verify_production_extension",
        "prd_scope": "PRD v2.1 E14/E15 Production Chrome Extension End-to-End Verification",
        "started_at_utc": started_at_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_pass": overall_pass,
        "failed_stages": failed_stages,
        "failure_points": failure_points,
        "untested_items": UNTESTED_ITEMS,
        "environment": {
            "chrome_path": str(args.chrome_path),
            "browser_version": browser_version,
            "extension_dir": str(EXT_DIR.relative_to(PROJECT_ROOT)),
            "extension_id_masked": f"{ext_id[:4]}…{ext_id[-4:]}" if len(ext_id) >= 8 else "",
            "headless_mode": "--headless=new",
            "silent_audio_flag": "--disable-audio-output",
            "normal_background": normal_background,
            "playwright_driver_focus_emulation": pw_driver_info,
            "excluded_default_args": ignore_default_args,
            "requested_closed_sec": closed_sec,
            "nav_tone_dither_rms": NAV_TONE_DITHER_RMS,
            "nav_tone_dither_dbfs": NAV_TONE_DITHER_DBFS,
            "short_window_ms": SHORT_WIN_MS,
            "short_window_detect_threshold_dbfs": SHORT_WIN_DETECT_THRESHOLD_DBFS,
            "chrome_cmdline_audit": chrome_cmdline_audit,
            "loopback_ports": {
                "tingbiao_backend": tb_port,
                "media_origin_a": media_servers.port_a,
                "media_origin_b": media_servers.port_b,
                "mock_feishu_loopback": mock_feishu.port,
            },
        },
        "stages": stages,
        "checks": all_checks,
    }

    # Strict secret redaction & leak verification before writing JSON to disk
    raw_json = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    safe_json, detected_leaks = scan_and_redact_secrets(raw_json, forbidden_secrets)
    if detected_leaks:
        parsed_safe = json.loads(safe_json)
        parsed_safe["overall_pass"] = False
        parsed_safe["failed_stages"].append("report_secret_leak_guard")
        parsed_safe["failure_points"].append(
            {
                "stage": "report_secret_leak_guard",
                "check": "no_secrets_in_report",
                "detail": f"Redacted unexpected secret patterns before writing: {detected_leaks}",
            }
        )
        safe_json = json.dumps(parsed_safe, ensure_ascii=False, indent=2) + "\n"
        overall_pass = False

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(safe_json, encoding="utf-8")

    summary = {
        "overall_pass": overall_pass,
        "failed_stages": failed_stages,
        "failure_points_count": len(failure_points),
        "report_json": str(args.report_json),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if failure_points:
        print("Failure points:", json.dumps(failure_points, ensure_ascii=False, indent=2), flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

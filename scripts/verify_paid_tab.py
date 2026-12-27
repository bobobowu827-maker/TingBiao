#!/usr/bin/env python3
"""PRD v1.2 E12 真实 Chrome 付费/登录标签页采集链路端到端验收脚本。

严格隔离原则：
1. 仅使用本机回环地址（127.0.0.1）临时端口与临时数据目录，绝不写入正式 data/ 目录。
2. 使用项目 .venv 的 Playwright 启动干净、一次性、独立临时 Profile 的本机无头 Chrome，
   绝不连接用户正在运行的浏览器、账号、Cookie、设备、真实屏幕或麦克风。
3. 通过本机回环假登录页（虚构临时测试凭据）与认证后目标标签页 A，配合另一个独立播放
   不同中文语音且嵌入独特频率标记（4327 Hz）的标签页 B，验证真实浏览器 `getDisplayMedia`
   标签页音频采集链路与零串音隔离。
4. 仅通过 Chrome 仅限测试参数 `--auto-select-tab-capture-source-by-title=<唯一随机标题>`
   锁定脚本自建的本地测试页 A，严禁捕获屏幕/窗口/其他程序，严禁使用 `getUserMedia`
   或替换/伪造 `getDisplayMedia`。
5. 绝不修改系统音量，绝不外放到实际扬声器设备：
   - 默认 `--silence-mode disable-audio-output`：传入 `--disable-audio-output`（使 Chromium
     使用 FakeAudioOutputStream 彻底禁掉硬件音频输出）并显式排除 Playwright 默认注入的
     `--mute-audio`（`ignore_default_args=["--mute-audio"]`），避免 Playwright 默认
     `--mute-audio` 阻断 Chromium 内部标签页环回采集；同时通过本脚本子进程命令行核验
     实际启动参数中 `--disable-audio-output` 存在且 `--mute-audio` 不存在。
   - 可选 `--silence-mode mute-audio`：保留 `--mute-audio` 用于对比复现无声阻碍。
6. 拦截并记录任何非 127.0.0.1/localhost 外部请求；不配置飞书且零真实外发通知；结束时
   释放全部子进程与临时目录。
7. 绝不硬编码或虚构结果：
   - 对 B 页独特频率标记（4327 Hz）执行独立窄带频谱检测与 10% 混入阳性对照检测；
   - 独立采集工作台可见的无声/信号提示与分享结束 UI 表现证据；
   - 若本机桌面/无头环境无法完成标签页音频分享或采集到全零静音，如实输出具体阻碍、
     真实启动参数、采集轨参数与诊断数据，并以非零状态码退出。

================================================================================
如何运行（请在项目根目录执行）
================================================================================
1. 默认运行（推荐，输出报告至 test_artifacts/reports/paid_tab_e12_report.json）：
   .venv/bin/python scripts/verify_paid_tab.py

2. 指定自定义报告路径：
   .venv/bin/python scripts/verify_paid_tab.py --report-json test_artifacts/reports/paid_tab_e12_custom.json

3. 切换静音模式对比（默认 disable-audio-output；可选 mute-audio 复现被 --mute-audio 阻断）：
   .venv/bin/python scripts/verify_paid_tab.py --silence-mode mute-audio

4. 保留临时录音/日志目录用于排查：
   .venv/bin/python scripts/verify_paid_tab.py --keep-temp

================================================================================
如何查看结果
================================================================================
- 终端会输出完整摘要、真实 Chrome 启动参数核验、B 页频率标记与阳性对照结果、无声提示
  与分享结束 UI 证据、阻碍信息（如有）、可重跑命令与 JSON 报告路径。
- 详细结构化证据请查看 JSON 报告（默认：test_artifacts/reports/paid_tab_e12_report.json）：
    jq '{status, overall_pass, blockers, chrome: {version: .chrome.version, actual_process: .chrome.actual_process}, checks, frequency_isolation_and_positive_control: {pilot_freq_hz, source_b_detected: .source_b_pilot.detected, source_a_detected: .source_a_pilot.detected, positive_control_detected: .positive_control_mix.detected, recorded_wav_detected: .recorded_wav_pilot.detected, recorded_post_switch_detected: .recorded_post_switch_pilot.detected}, transcription_and_isolation: {a_keywords_hit, b_keywords_hit}, tab_switch_isolation: {post_switch_still_only_a, post_switch_a_keywords_hit}, pause_silence_and_resume: {digital_silence_verified, continuous_silence_warning_visible, continuous_silence_warning_text, continuous_silence_warning_latency_sec, resume_capture_recovered}, share_end_and_persistence: {auto_finalized_on_tab_close, final_session_status, wav_peak_int16: .wav_inspection.peak_int16}}' test_artifacts/reports/paid_tab_e12_report.json
- 退出码说明：
    0 = 全部真实端到端验收项通过
    2 = 本机无头环境存在明确阻碍（详见报告 blockers 字段，非脚本伪造通过）
    1 = 功能/断言未通过或运行异常
"""

from __future__ import annotations

import argparse
import html
import http.cookies
import json
import math
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import wave
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psutil
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.qa_playwright_teardown import (
    IsolatedPlaywrightSession,
    run_playwright_call_with_timeout,
)

DEFAULT_REPORT_PATH = PROJECT_ROOT / "test_artifacts" / "reports" / "paid_tab_e12_report.json"
SAMPLE_RATE = 16000
DEFAULT_TTS_VOICE = "Tingting"

# Unique tonal frequency marker embedded ONLY in Tab B's WAV (well inside 16kHz flat passband
# of tingbiao/audio_utils.py anti-aliasing filter, distinct from main Mandarin speech formants).
TAB_B_PILOT_FREQ_HZ = 4327.0
TAB_B_PILOT_AMPLITUDE = 0.14  # ~ -17 dBFS
POSITIVE_CONTROL_MIX_GAIN = 0.10  # 10% (-20 dB) Tab B mixed into actual recorded WAV
PILOT_DETECTION_THRESHOLD_DB = 14.0
PAUSE_SILENCE_DURATION_SEC = 15.0

# Tab A (authenticated local paid live room) — two distinct phases to prove:
#   Phase 1 (before switching active tab to B): unique keywords ["发布会", "人工智能"]
#   Phase 2 (AFTER switching active tab to B):  unique keywords ["价格", "优惠码"]
TAB_A_KEYWORDS_PRE_SWITCH = ["发布会", "人工智能"]
TAB_A_KEYWORDS_POST_SWITCH = ["价格", "优惠码"]
TAB_A_KEYWORDS_ALL = TAB_A_KEYWORDS_PRE_SWITCH + TAB_A_KEYWORDS_POST_SWITCH

TAB_A_SCRIPT = [
    {"id": "a_lead_silence", "type": "silence", "duration_sec": 3.0},
    {
        "id": "a_pre_switch_1",
        "type": "speech",
        "phase": "pre_switch",
        "text": "大家好，欢迎来到会员专属直播间，今天正式开启秋季发布会，重点介绍人工智能新架构。",
        "keywords": ["发布会", "人工智能"],
        "rate": 180,
    },
    {"id": "a_pause_1", "type": "silence", "duration_sec": 2.4},
    {
        "id": "a_pre_switch_2",
        "type": "speech",
        "phase": "pre_switch",
        "text": "本次发布会和人工智能演示仅对登录会员开放。",
        "keywords": ["发布会", "人工智能"],
        "rate": 180,
    },
    {"id": "a_switch_gap", "type": "silence", "duration_sec": 3.0},
    {
        "id": "a_post_switch_1",
        "type": "speech",
        "phase": "post_switch",
        "text": "接下来公布会员专属价格和限量优惠码，标准版价格非常实惠，请记住这个优惠码。",
        "keywords": ["价格", "优惠码"],
        "rate": 180,
    },
    {"id": "a_pause_2", "type": "silence", "duration_sec": 2.4},
    {
        "id": "a_post_switch_2",
        "type": "speech",
        "phase": "post_switch",
        "text": "最后再次提醒关注本次价格方案和优惠码。",
        "keywords": ["价格", "优惠码"],
        "rate": 180,
    },
    {"id": "a_pause_before_silence_test", "type": "silence", "duration_sec": 2.4},
    {
        "id": "a_post_resume_1",
        "type": "speech",
        "phase": "post_resume",
        "text": "现在恢复播放测试，确认暂停结束后继续正常收音和转写。",
        "keywords": [],
        "rate": 180,
    },
    {"id": "a_tail_silence", "type": "silence", "duration_sec": 2.0},
]

# Tab B (other tab playing simultaneously) — completely disjoint vocabulary + unique 4327 Hz pilot
TAB_B_KEYWORDS_FORBIDDEN = ["熊猫", "火锅", "西湖", "博物馆"]
TAB_B_EXTRA_FORBIDDEN_WORDS = ["西瓜", "向日葵", "高铁", "动物园"]

TAB_B_SCRIPT = [
    {
        "id": "b_utt_1",
        "type": "speech",
        "text": "今天天气非常晴朗，周末我们去动物园看大熊猫，晚上一起吃麻辣火锅和冰镇西瓜。",
        "keywords": ["熊猫", "火锅"],
        "rate": 185,
    },
    {"id": "b_pause_1", "type": "silence", "duration_sec": 1.0},
    {
        "id": "b_utt_2",
        "type": "speech",
        "text": "明天早上坐高铁去杭州西湖旅游，参观历史博物馆，顺便买一束向日葵。",
        "keywords": ["西湖", "博物馆"],
        "rate": 185,
    },
    {"id": "b_pause_2", "type": "silence", "duration_sec": 1.0},
]

# Read-only passive telemetry probe injected into the workbench page.
# IMPORTANT: Does NOT replace, mock, or alter getDisplayMedia, AudioWorklet, or WebSocket;
# every wrapped method transparently calls and returns the real browser implementation.
PASSIVE_WORKBENCH_PROBE_JS = r"""
(() => {
  if (window.__tbE12ProbeInstalled) return;
  window.__tbE12ProbeInstalled = true;

  const probe = {
    getDisplayMediaCalled: false,
    getDisplayMediaSucceeded: false,
    getDisplayMediaError: null,
    getDisplayMediaConstraints: null,
    getUserMediaCalled: false,
    streamId: null,
    videoTrackCount: 0,
    audioTrackCount: 0,
    videoTrack: null,
    audioTrack: null,
    trackEndedEvents: [],
    audioWorkletModules: [],
    wsTabAudioConnected: false,
    wsTabAudioUrl: null,
    wsBinaryFramesSent: 0,
    wsBinaryBytesSent: 0,
    wsNonZeroFrames: 0,
    wsMaxChunkRms: 0,
    wsControlMessagesSent: [],
    pageErrors: [],
    consoleErrors: [],
  };
  window.__tbE12Probe = probe;

  window.addEventListener("error", (ev) => {
    probe.pageErrors.push(String(ev.message || ev.error || "unknown error"));
  });

  if (navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function") {
    const origGUM = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = function (...args) {
      probe.getUserMediaCalled = true;
      return origGUM(...args);
    };
  }

  if (navigator.mediaDevices && typeof navigator.mediaDevices.getDisplayMedia === "function") {
    const origGDM = navigator.mediaDevices.getDisplayMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getDisplayMedia = async function (...args) {
      probe.getDisplayMediaCalled = true;
      try {
        probe.getDisplayMediaConstraints = JSON.parse(JSON.stringify(args[0] || null));
      } catch (_) {
        probe.getDisplayMediaConstraints = null;
      }
      try {
        const stream = await origGDM(...args);
        const vTracks = stream.getVideoTracks();
        const aTracks = stream.getAudioTracks();
        probe.getDisplayMediaSucceeded = true;
        probe.streamId = stream.id || null;
        probe.videoTrackCount = vTracks.length;
        probe.audioTrackCount = aTracks.length;
        if (vTracks[0]) {
          const vt = vTracks[0];
          probe.videoTrack = {
            kind: vt.kind,
            label: vt.label,
            readyState: vt.readyState,
            enabled: vt.enabled,
            settings: typeof vt.getSettings === "function" ? vt.getSettings() : null,
          };
          vt.addEventListener("ended", () => {
            probe.trackEndedEvents.push({ kind: "video", at_iso: new Date().toISOString() });
          });
        }
        if (aTracks[0]) {
          const at = aTracks[0];
          probe.audioTrack = {
            kind: at.kind,
            label: at.label,
            readyState: at.readyState,
            enabled: at.enabled,
            muted: at.muted,
            settings: typeof at.getSettings === "function" ? at.getSettings() : null,
          };
          at.addEventListener("ended", () => {
            probe.trackEndedEvents.push({ kind: "audio", at_iso: new Date().toISOString() });
          });
        }
        return stream;
      } catch (err) {
        probe.getDisplayMediaError = {
          name: err && err.name ? String(err.name) : "Error",
          message: err && err.message ? String(err.message) : String(err),
        };
        throw err;
      }
    };
  }

  if (typeof AudioWorklet !== "undefined" && AudioWorklet.prototype && AudioWorklet.prototype.addModule) {
    const origAddModule = AudioWorklet.prototype.addModule;
    AudioWorklet.prototype.addModule = function (moduleURL, options) {
      try {
        probe.audioWorkletModules.push(String(moduleURL));
      } catch (_) {}
      return origAddModule.call(this, moduleURL, options);
    };
  }

  if (typeof WebSocket !== "undefined" && WebSocket.prototype && WebSocket.prototype.send) {
    const origSend = WebSocket.prototype.send;
    WebSocket.prototype.send = function (data) {
      try {
        const url = String(this.url || "");
        if (url.includes("/ws/tab-audio")) {
          probe.wsTabAudioConnected = true;
          probe.wsTabAudioUrl = url;
          if (data instanceof ArrayBuffer) {
            probe.wsBinaryFramesSent += 1;
            probe.wsBinaryBytesSent += data.byteLength;
            if (data.byteLength >= 4 && data.byteLength % 4 === 0) {
              const samples = new Float32Array(data);
              let sumSq = 0;
              for (let i = 0; i < samples.length; i += 1) {
                sumSq += samples[i] * samples[i];
              }
              const rms = Math.sqrt(sumSq / Math.max(1, samples.length));
              if (rms > probe.wsMaxChunkRms) probe.wsMaxChunkRms = rms;
              if (rms > 0.0005) probe.wsNonZeroFrames += 1;
            }
          } else if (ArrayBuffer.isView(data)) {
            probe.wsBinaryFramesSent += 1;
            probe.wsBinaryBytesSent += data.byteLength;
          } else if (typeof data === "string") {
            probe.wsControlMessagesSent.push(data.slice(0, 200));
          }
        }
      } catch (_) {}
      return origSend.call(this, data);
    };
  }
})();
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def is_loopback_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme in {"data", "blob", "about", "chrome"}:
        return True
    if parsed.scheme in {"http", "https", "ws", "wss"}:
        return (parsed.hostname or "").lower() in {"127.0.0.1", "localhost"}
    return False


# ---------------------------------------------------------------------------
# Local Mandarin TTS Fixture Generation & Spectral Pilot Detection
# ---------------------------------------------------------------------------
def synthesize_utterance_pcm(text: str, voice: str = DEFAULT_TTS_VOICE, rate: int = 180) -> np.ndarray:
    """Synthesize Mandarin speech locally into 16kHz mono int16 PCM."""
    with tempfile.TemporaryDirectory(prefix="tb_e12_tts_") as tmp:
        aiff_path = Path(tmp) / "utt.aiff"
        wav_path = Path(tmp) / "utt.wav"
        subprocess.run(
            ["say", "-v", voice, "-r", str(rate), "-o", str(aiff_path), text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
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
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        with wave.open(str(wav_path), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        pcm = np.frombuffer(raw, dtype="<i2").copy()
        if pcm.size < SAMPLE_RATE // 4:
            raise RuntimeError(f"TTS 音频过短 ({pcm.size} samples)，请确认本机 macOS say 语音 {voice} 可用")
        return pcm


def build_fixture_wav(
    output_wav: Path,
    script: list[dict[str, Any]],
    *,
    voice: str = DEFAULT_TTS_VOICE,
    pilot_freq_hz: float | None = None,
    pilot_amplitude: float = 0.0,
) -> dict[str, Any]:
    """Assemble multi-segment Mandarin WAV (optionally with a continuous narrowband pilot tone)."""
    chunks: list[np.ndarray] = []
    manifest_items: list[dict[str, Any]] = []
    cursor = 0

    for item in script:
        if item["type"] == "silence":
            n_samples = int(round(float(item["duration_sec"]) * SAMPLE_RATE))
            pcm = np.zeros(n_samples, dtype=np.int16)
        else:
            pcm = synthesize_utterance_pcm(
                str(item["text"]),
                voice=str(item.get("voice") or voice),
                rate=int(item.get("rate", 180)),
            )
            n_samples = int(pcm.size)

        start_ms = int(round(cursor * 1000 / SAMPLE_RATE))
        cursor += n_samples
        end_ms = int(round(cursor * 1000 / SAMPLE_RATE))
        chunks.append(pcm)
        entry = dict(item)
        entry["start_ms"] = start_ms
        entry["end_ms"] = end_ms
        entry["duration_ms"] = end_ms - start_ms
        manifest_items.append(entry)

    full_pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
    if pilot_freq_hz is not None and pilot_amplitude > 0.0 and full_pcm.size > 0:
        t = np.arange(full_pcm.size, dtype=np.float64) / float(SAMPLE_RATE)
        # Keep speech headroom clean while embedding continuous narrowband pilot tone
        speech_f = (full_pcm.astype(np.float64) / 32768.0) * 0.82
        pilot_f = float(pilot_amplitude) * np.sin(2.0 * math.pi * float(pilot_freq_hz) * t)
        mixed = np.clip(speech_f + pilot_f, -0.99, 0.99)
        full_pcm = np.round(mixed * 32767.0).astype("<i2")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(full_pcm.tobytes())

    return {
        "wav_path": str(output_wav),
        "sample_rate": SAMPLE_RATE,
        "total_duration_ms": int(round(full_pcm.size * 1000 / SAMPLE_RATE)),
        "total_duration_sec": round(full_pcm.size / SAMPLE_RATE, 3),
        "peak_int16": int(np.max(np.abs(full_pcm))) if full_pcm.size else 0,
        "pilot_freq_hz": pilot_freq_hz,
        "pilot_amplitude": pilot_amplitude if pilot_freq_hz is not None else 0.0,
        "items": manifest_items,
    }


def load_wav_pcm_int16(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read mono/stereo 16-bit WAV into mono int16 numpy array + sample rate."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth != 2:
        raise ValueError(f"Unsupported sample width: {sampwidth}")
    frame_bytes = channels * sampwidth
    usable = len(raw) - (len(raw) % frame_bytes)
    pcm = np.frombuffer(raw[:usable], dtype="<i2")
    if channels > 1:
        pcm = np.round(pcm.reshape(-1, channels).astype(np.float64).mean(axis=1)).astype("<i2")
    return pcm.copy(), int(sample_rate)


def inspect_wav_file(wav_path: Path) -> dict[str, Any]:
    """Independently inspect recorded WAV duration and audio signal amplitude."""
    if not wav_path.is_file():
        return {"exists": False, "path": str(wav_path), "non_silent": False, "valid_audio": False}
    size_bytes = wav_path.stat().st_size
    if size_bytes <= 44:
        return {
            "exists": True,
            "path": str(wav_path),
            "file_size_bytes": size_bytes,
            "non_silent": False,
            "valid_audio": False,
        }
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth != 2:
        return {
            "exists": True,
            "path": str(wav_path),
            "file_size_bytes": size_bytes,
            "channels": channels,
            "sample_rate": sample_rate,
            "sampwidth": sampwidth,
            "non_silent": False,
            "valid_audio": False,
        }
    usable = len(raw) - (len(raw) % 2)
    pcm = np.frombuffer(raw[:usable], dtype="<i2")
    peak = int(np.max(np.abs(pcm))) if pcm.size else 0
    rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) if pcm.size else 0.0
    duration_ms = int(round(n_frames * 1000 / max(1, sample_rate)))
    return {
        "exists": True,
        "path": str(wav_path),
        "file_size_bytes": size_bytes,
        "channels": channels,
        "sample_rate": sample_rate,
        "sampwidth": sampwidth,
        "frames": n_frames,
        "duration_ms": duration_ms,
        "peak_int16": peak,
        "rms_int16": round(rms, 2),
        "non_silent": peak > 150 and rms > 20.0,
        "valid_audio": n_frames > 0,
    }


def detect_pilot_tone_snr_db(
    pcm_int16: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    target_hz: float = TAB_B_PILOT_FREQ_HZ,
    target_half_bw_hz: float = 18.0,
    guard_inner_hz: float = 45.0,
    guard_outer_hz: float = 260.0,
    threshold_db: float = PILOT_DETECTION_THRESHOLD_DB,
) -> dict[str, Any]:
    """Independently measure narrowband pilot tone SNR (dB) above local spectral floor."""
    n = int(pcm_int16.size)
    if n < max(512, sample_rate // 4):
        return {
            "valid": False,
            "reason": f"pcm_too_short({n})",
            "target_hz": target_hz,
            "snr_db": None,
            "median_frame_snr_db": None,
            "max_frame_snr_db": None,
            "threshold_db": threshold_db,
            "detected": False,
        }

    x = pcm_int16.astype(np.float64) / 32768.0
    if float(np.max(np.abs(x))) < 1e-6:
        return {
            "valid": True,
            "reason": "all_zero_pcm",
            "target_hz": target_hz,
            "peak_freq_hz": None,
            "frames_analyzed": 0,
            "snr_db": 0.0,
            "median_frame_snr_db": 0.0,
            "max_frame_snr_db": 0.0,
            "threshold_db": threshold_db,
            "detected": False,
        }

    win_len = min(n, sample_rate)  # 1.0s window -> ~1 Hz resolution
    hop = max(256, win_len // 2)
    window = np.hanning(win_len)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sample_rate)
    target_mask = np.abs(freqs - target_hz) <= target_half_bw_hz
    side_mask = (np.abs(freqs - target_hz) >= guard_inner_hz) & (
        np.abs(freqs - target_hz) <= guard_outer_hz
    )
    if not np.any(target_mask) or not np.any(side_mask):
        return {
            "valid": False,
            "reason": "frequency_out_of_band",
            "target_hz": target_hz,
            "snr_db": None,
            "threshold_db": threshold_db,
            "detected": False,
        }

    frame_snrs: list[float] = []
    psd_accum = np.zeros(freqs.size, dtype=np.float64)
    starts = list(range(0, max(1, n - win_len + 1), hop))
    for st in starts:
        seg = x[st : st + win_len]
        if seg.size < win_len:
            seg = np.pad(seg, (0, win_len - seg.size))
        spec = np.abs(np.fft.rfft(seg * window)) ** 2
        psd_accum += spec
        t_pow = float(np.max(spec[target_mask]))
        n_pow = float(np.median(spec[side_mask]))
        frame_snrs.append(10.0 * math.log10((t_pow + 1e-20) / (n_pow + 1e-20)))

    avg_psd = psd_accum / max(1, len(starts))
    target_indices = np.where(target_mask)[0]
    best_idx = int(target_indices[int(np.argmax(avg_psd[target_mask]))])
    peak_freq = float(freqs[best_idx])
    avg_t_pow = float(avg_psd[best_idx])
    avg_n_pow = float(np.median(avg_psd[side_mask]))
    avg_snr_db = 10.0 * math.log10((avg_t_pow + 1e-20) / (avg_n_pow + 1e-20))
    med_snr = float(np.median(frame_snrs)) if frame_snrs else avg_snr_db
    max_snr = float(np.max(frame_snrs)) if frame_snrs else avg_snr_db

    return {
        "valid": True,
        "target_hz": target_hz,
        "peak_freq_hz": round(peak_freq, 2),
        "frames_analyzed": len(starts),
        "snr_db": round(avg_snr_db, 2),
        "median_frame_snr_db": round(med_snr, 2),
        "max_frame_snr_db": round(max_snr, 2),
        "threshold_db": threshold_db,
        "detected": bool(avg_snr_db >= threshold_db),
    }


def run_pilot_isolation_and_positive_control(
    *,
    source_a_wav: Path,
    source_b_wav: Path,
    recorded_wav: Path,
    switch_duration_ms: int | None,
) -> dict[str, Any]:
    """Evaluate Tab B pilot tone absence on recorded WAV + real positive-control mixing test."""
    pcm_a, sr_a = load_wav_pcm_int16(source_a_wav)
    pcm_b, sr_b = load_wav_pcm_int16(source_b_wav)

    res: dict[str, Any] = {
        "pilot_freq_hz": TAB_B_PILOT_FREQ_HZ,
        "pilot_amplitude": TAB_B_PILOT_AMPLITUDE,
        "positive_control_mix_gain": POSITIVE_CONTROL_MIX_GAIN,
        "detection_threshold_db": PILOT_DETECTION_THRESHOLD_DB,
        "source_a_pilot": detect_pilot_tone_snr_db(pcm_a, sr_a),
        "source_b_pilot": detect_pilot_tone_snr_db(pcm_b, sr_b),
        "recorded_wav_pilot": {"valid": False, "detected": False},
        "recorded_post_switch_pilot": {"valid": False, "detected": False},
        "positive_control_mix": {"valid": False, "detected": False},
        "positive_control_post_switch_mix": {"valid": False, "detected": False},
        "verified": False,
    }

    if not recorded_wav.is_file() or recorded_wav.stat().st_size <= 44:
        res["error"] = "recorded_wav_missing_or_empty"
        return res

    pcm_rec, sr_rec = load_wav_pcm_int16(recorded_wav)
    res["recorded_wav_pilot"] = detect_pilot_tone_snr_db(pcm_rec, sr_rec)

    # Positive control: mix 10% (-20 dB) of real Tab B WAV into the actual recorded WAV
    if pcm_rec.size > 0 and pcm_b.size > 0:
        b_aligned = np.resize(pcm_b, pcm_rec.size).astype(np.float64)
        mixed_full = np.clip(
            pcm_rec.astype(np.float64) + POSITIVE_CONTROL_MIX_GAIN * b_aligned,
            -32768.0,
            32767.0,
        ).astype("<i2")
        res["positive_control_mix"] = detect_pilot_tone_snr_db(mixed_full, sr_rec)

    # Post-switch spectral isolation + post-switch positive control
    if switch_duration_ms is not None and pcm_rec.size > sr_rec:
        start_idx = max(0, min(pcm_rec.size, int(round(switch_duration_ms * sr_rec / 1000.0))))
        post_pcm = pcm_rec[start_idx:]
        res["recorded_post_switch_pilot"] = detect_pilot_tone_snr_db(post_pcm, sr_rec)
        if post_pcm.size >= sr_rec // 2 and pcm_b.size > 0:
            b_post_aligned = np.resize(pcm_b, post_pcm.size).astype(np.float64)
            mixed_post = np.clip(
                post_pcm.astype(np.float64) + POSITIVE_CONTROL_MIX_GAIN * b_post_aligned,
                -32768.0,
                32767.0,
            ).astype("<i2")
            res["positive_control_post_switch_mix"] = detect_pilot_tone_snr_db(mixed_post, sr_rec)

    res["verified"] = bool(
        res["source_b_pilot"].get("valid")
        and res["source_b_pilot"].get("detected") is True
        and res["source_a_pilot"].get("valid")
        and res["source_a_pilot"].get("detected") is False
        and res["positive_control_mix"].get("valid")
        and res["positive_control_mix"].get("detected") is True
        and res["recorded_wav_pilot"].get("valid")
        and res["recorded_wav_pilot"].get("detected") is False
        and (
            not res["recorded_post_switch_pilot"].get("valid")
            or (
                res["recorded_post_switch_pilot"].get("detected") is False
                and res["positive_control_post_switch_mix"].get("detected") is True
            )
        )
    )
    return res


# ---------------------------------------------------------------------------
# Local Loopback Mock Paid-Live Auth Server (127.0.0.1 ephemeral port)
# ---------------------------------------------------------------------------
class LocalPaidLiveMockServer:
    """Self-contained 127.0.0.1 HTTP server hosting mock login, Tab A, and Tab B."""

    def __init__(
        self,
        *,
        tab_a_title: str,
        tab_b_title: str,
        wav_a_bytes: bytes,
        wav_b_bytes: bytes,
    ) -> None:
        self.tab_a_title = tab_a_title
        self.tab_b_title = tab_b_title
        self.wav_a_bytes = wav_a_bytes
        self.wav_b_bytes = wav_b_bytes
        # Fictional, per-run ephemeral credentials only (never real user secrets)
        self.mock_username = f"demo_member_{secrets.token_hex(3)}"
        self.mock_password = f"mock_pass_{secrets.token_hex(6)}"
        self.auth_cookie_name = "tb_e12_mock_session"
        self.auth_cookie_value = secrets.token_hex(16)
        self.lock = threading.Lock()
        self.stats = {
            "login_posts": 0,
            "login_successes": 0,
            "unauth_room_a_rejects": 0,
            "unauth_media_a_rejects": 0,
            "auth_room_a_serves": 0,
            "auth_media_a_serves": 0,
            "tab_b_serves": 0,
            "media_b_serves": 0,
        }
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _is_authenticated(self, cookie_header: str | None) -> bool:
        if not cookie_header:
            return False
        jar = http.cookies.SimpleCookie()
        try:
            jar.load(cookie_header)
        except http.cookies.CookieError:
            return False
        morsel = jar.get(self.auth_cookie_name)
        return bool(morsel and secrets.compare_digest(morsel.value, self.auth_cookie_value))

    def start(self) -> None:
        parent = self

        class MockHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_bytes(
                self,
                status: int,
                body: bytes,
                content_type: str,
                *,
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _send_wav_with_range(self, data: bytes) -> None:
                total = len(data)
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    spec = rng[len("bytes=") :].split(",", 1)[0].strip()
                    start_s, _, end_s = spec.partition("-")
                    try:
                        start = int(start_s) if start_s else 0
                        end = int(end_s) if end_s else total - 1
                    except ValueError:
                        start, end = 0, total - 1
                    start = max(0, min(start, total - 1))
                    end = max(start, min(end, total - 1))
                    chunk = data[start : end + 1]
                    self._send_bytes(
                        206,
                        chunk,
                        "audio/wav",
                        extra_headers={
                            "Accept-Ranges": "bytes",
                            "Content-Range": f"bytes {start}-{end}/{total}",
                        },
                    )
                    return
                self._send_bytes(200, data, "audio/wav", extra_headers={"Accept-Ranges": "bytes"})

            def do_GET(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path
                if path == "/login":
                    body = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>本地模拟付费直播登录页</title></head>
<body>
  <h1>本地测试付费直播登录（仅临时回环虚构鉴权）</h1>
  <form id="mock-login-form" method="post" action="/login">
    <label>测试账号 <input id="mock-user" name="username" type="text" autocomplete="off" /></label>
    <label>测试口令 <input id="mock-pass" name="password" type="password" autocomplete="off" /></label>
    <button id="btn-mock-login" type="submit">登录进入付费直播间 A</button>
  </form>
</body>
</html>""".encode("utf-8")
                    self._send_bytes(200, body, "text/html; charset=utf-8")
                    return

                if path == "/paid-room-a":
                    if not parent._is_authenticated(self.headers.get("Cookie")):
                        with parent.lock:
                            parent.stats["unauth_room_a_rejects"] += 1
                        body = b"<!doctype html><html><head><meta charset='utf-8'><title>401</title></head><body>Unauthorized: mock login required</body></html>"
                        self._send_bytes(401, body, "text/html; charset=utf-8")
                        return
                    with parent.lock:
                        parent.stats["auth_room_a_serves"] += 1
                    safe_title = html.escape(parent.tab_a_title)
                    safe_user = html.escape(parent.mock_username)
                    body = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>{safe_title}</title></head>
<body>
  <h1 id="room-a-heading">已购会员直播间 A（本机虚构鉴权）</h1>
  <div id="auth-badge">已登录虚构测试账号：{safe_user}</div>
  <audio id="player-a" src="/media/a.wav" controls preload="auto"></audio>
  <button id="btn-play-a" type="button">播放直播间 A 音频</button>
  <script>
    const aud = document.getElementById("player-a");
    document.getElementById("btn-play-a").addEventListener("click", () => {{
      aud.muted = false;
      aud.volume = 1.0;
      aud.play().catch((e) => console.error("play-a failed", e));
    }});
  </script>
</body>
</html>""".encode("utf-8")
                    self._send_bytes(200, body, "text/html; charset=utf-8")
                    return

                if path == "/media/a.wav":
                    if not parent._is_authenticated(self.headers.get("Cookie")):
                        with parent.lock:
                            parent.stats["unauth_media_a_rejects"] += 1
                        self._send_bytes(403, b"Forbidden: mock auth required", "text/plain; charset=utf-8")
                        return
                    with parent.lock:
                        parent.stats["auth_media_a_serves"] += 1
                    self._send_wav_with_range(parent.wav_a_bytes)
                    return

                if path == "/other-tab-b":
                    with parent.lock:
                        parent.stats["tab_b_serves"] += 1
                    safe_title = html.escape(parent.tab_b_title)
                    body = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>{safe_title}</title></head>
<body>
  <h1 id="room-b-heading">另一独立标签页 B（干扰源 + {int(TAB_B_PILOT_FREQ_HZ)}Hz 频率标记）</h1>
  <audio id="player-b" src="/media/b.wav" loop controls preload="auto"></audio>
  <button id="btn-play-b" type="button">播放标签页 B 音频</button>
  <script>
    const aud = document.getElementById("player-b");
    document.getElementById("btn-play-b").addEventListener("click", () => {{
      aud.muted = false;
      aud.volume = 1.0;
      aud.play().catch((e) => console.error("play-b failed", e));
    }});
  </script>
</body>
</html>""".encode("utf-8")
                    self._send_bytes(200, body, "text/html; charset=utf-8")
                    return

                if path == "/media/b.wav":
                    with parent.lock:
                        parent.stats["media_b_serves"] += 1
                    self._send_wav_with_range(parent.wav_b_bytes)
                    return

                self._send_bytes(404, b"Not Found", "text/plain; charset=utf-8")

            def do_POST(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path
                if path != "/login":
                    self._send_bytes(404, b"Not Found", "text/plain; charset=utf-8")
                    return
                length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(max(0, min(length, 65536))).decode("utf-8", errors="replace")
                form = urllib.parse.parse_qs(raw_body)
                user = (form.get("username") or [""])[0]
                pw = (form.get("password") or [""])[0]
                with parent.lock:
                    parent.stats["login_posts"] += 1
                if secrets.compare_digest(user, parent.mock_username) and secrets.compare_digest(
                    pw, parent.mock_password
                ):
                    with parent.lock:
                        parent.stats["login_successes"] += 1
                    cookie = f"{parent.auth_cookie_name}={parent.auth_cookie_value}; Path=/; HttpOnly; SameSite=Lax"
                    self._send_bytes(
                        303,
                        b"",
                        "text/plain; charset=utf-8",
                        extra_headers={"Location": "/paid-room-a", "Set-Cookie": cookie},
                    )
                    return
                self._send_bytes(401, b"Invalid mock credentials", "text/plain; charset=utf-8")

        class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._httpd = _ReusableThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="mock-paid-live", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
            try:
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


# ---------------------------------------------------------------------------
# Process, Chrome Launch Flag & Workbench UI Inspection Helpers
# ---------------------------------------------------------------------------
def inspect_isolated_chrome_process(tmp_root: Path, tab_a_title: str) -> dict[str, Any]:
    """Inspect ONLY this script's own child Chrome main browser process cmdline via psutil.

    Strictly matches the exact per-run `--auto-select-tab-capture-source-by-title=<tab_a_title>`
    flag, excludes Chrome helper subprocesses (`--type=...`), and excludes Python processes so
    the TingBiao test backend can never be matched.
    """
    expected_title_arg = f"--auto-select-tab-capture-source-by-title={tab_a_title}"
    result: dict[str, Any] = {
        "pid": None,
        "executable": None,
        "cmdline_found": False,
        "has_disable_audio_output": False,
        "has_mute_audio": False,
        "has_auto_select_tab_title": False,
        "relevant_flags": [],
    }
    try:
        me = psutil.Process(os.getpid())
        children = me.children(recursive=True)
    except Exception as exc:
        result["error"] = str(exc)
        return result

    candidates: list[tuple[int, list[str]]] = []
    for child in children:
        try:
            cmd = child.cmdline()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
        if not cmd:
            continue
        exe_name = Path(cmd[0]).name.lower()
        if "python" in exe_name:
            continue
        if expected_title_arg not in cmd:
            continue
        if any(arg.startswith("--type=") for arg in cmd):
            continue
        candidates.append((child.pid, cmd))

    if not candidates:
        return result

    pid, cmd = candidates[0]
    relevant = [
        arg
        for arg in cmd
        if any(
            key in arg.lower()
            for key in ("audio", "mute", "headless", "auto-select", "host-resolver", "user-data-dir")
        )
    ]
    result.update(
        {
            "pid": pid,
            "executable": cmd[0],
            "cmdline_found": True,
            "has_disable_audio_output": "--disable-audio-output" in cmd,
            "has_mute_audio": "--mute-audio" in cmd,
            "has_auto_select_tab_title": expected_title_arg in cmd,
            "relevant_flags": relevant,
        }
    )
    return result


def wait_tingbiao_ready(base_url: str, timeout_sec: float = 35.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_err = ""
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        while time.monotonic() < deadline:
            try:
                resp = client.get(f"{base_url}/api/health")
                if resp.status_code == 200:
                    return resp.json()
                last_err = f"HTTP {resp.status_code}"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.3)
    raise RuntimeError(f"听标服务在 {timeout_sec:.0f}s 内未就绪（最后错误：{last_err}）")


def stop_subprocess_cleanly(proc: subprocess.Popen[bytes] | None) -> dict[str, Any]:
    if proc is None:
        return {"started": False, "exited": True, "returncode": None}
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=6.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)
    return {"started": True, "exited": proc.poll() is not None, "returncode": proc.returncode}


def read_audio_el_state(page: Any, selector: str) -> dict[str, Any]:
    try:
        return page.evaluate(
            """(sel) => {
              const a = document.querySelector(sel);
              if (!a) return { exists: false };
              return {
                exists: true,
                paused: Boolean(a.paused),
                ended: Boolean(a.ended),
                muted: Boolean(a.muted),
                volume: Number(a.volume),
                currentTime: Number(a.currentTime || 0),
                duration: Number.isFinite(a.duration) ? Number(a.duration) : null,
                readyState: Number(a.readyState || 0),
                visibilityState: document.visibilityState,
                hasFocus: document.hasFocus(),
              };
            }""",
            selector,
        )
    except Exception as exc:
        return {"exists": False, "error": str(exc)}


def read_workbench_ui_snapshot(page_wb: Any) -> dict[str, Any]:
    """Read visible workbench UI indicators using existing stable element IDs only."""
    try:
        return page_wb.evaluate(
            """() => {
              const isVis = (id) => {
                const el = document.getElementById(id);
                if (!el) return false;
                if (el.classList.contains("hidden")) return false;
                const st = window.getComputedStyle(el);
                return st.display !== "none" && st.visibility !== "hidden" && el.getBoundingClientRect().height > 0;
              };
              const txt = (id) => {
                const el = document.getElementById(id);
                return el ? String(el.innerText || el.textContent || "").trim() : "";
              };
              const cls = (id) => {
                const el = document.getElementById(id);
                return el ? String(el.className || "") : "";
              };
                const meterEl = document.getElementById("audio-meter-fill");
                const audioEl = document.getElementById("audio-el");
                const visibleAlerts = [];
                const alertNodes = document.querySelectorAll(
                  '[role="alert"], [role="status"], .room-feedback, .inline-warn, [data-silence-warn]'
                );
                for (const node of alertNodes) {
                  if (!node || node.classList.contains("hidden")) continue;
                  const st = window.getComputedStyle(node);
                  if (st.display === "none" || st.visibility === "hidden" || node.getBoundingClientRect().height <= 0) {
                    continue;
                  }
                  const nodeId = String(node.id || "");
                  if (nodeId === "audio-signal-label" || nodeId === "session-state-badge") continue;
                  const t = String(node.innerText || node.textContent || "").trim();
                  if (!t) continue;
                  visibleAlerts.push({
                    id: nodeId,
                    className: String(node.className || ""),
                    role: String(node.getAttribute("role") || ""),
                    text: t,
                  });
                }
                return {
                  session_state_text: txt("session-state-text"),
                  session_timer: txt("session-timer"),
                  audio_signal_label: txt("audio-signal-label"),
                  audio_meter_width: meterEl ? String(meterEl.style.width || "") : "",
                  tab_feedback_visible: isVis("tab-feedback"),
                  tab_feedback_class: cls("tab-feedback"),
                  tab_feedback_text: txt("tab-feedback"),
                  live_status_bar_visible: isVis("live-status-bar"),
                  live_status_source: txt("live-status-source"),
                  live_status_msg: txt("live-status-msg"),
                  global_alert_visible: isVis("global-alert"),
                  global_alert_title: txt("global-alert-title"),
                  global_alert_msg: txt("global-alert-msg"),
                  toast_visible: isVis("toast"),
                  toast_text: txt("toast"),
                  visible_alerts: visibleAlerts,
                  btn_start_tab_visible: isVis("btn-start-tab"),
                  btn_start_tab_disabled: Boolean(document.getElementById("btn-start-tab")?.disabled),
                  btn_stop_tab_visible: isVis("btn-stop-tab"),
                  player_card_visible: isVis("player-card"),
                  player_dur_time: txt("player-dur-time"),
                  audio_el_src: audioEl ? audioEl.getAttribute("src") : null,
                  transcript_list_visible: isVis("transcript-list"),
                  transcript_count_text: txt("transcript-count"),
                };
            }"""
        )
    except Exception as exc:
        return {"error": str(exc)}


def add_keyword_via_ui(page_wb: Any, term: str) -> None:
    """Add a silent ('仅标记') keyword via existing workbench IDs."""
    page_wb.fill("#kw-input", term)
    silent_radio = page_wb.locator('input[name="kw-notify"][value="0"]')
    if silent_radio.count() > 0:
        silent_radio.check()
    page_wb.click('#kw-add-form button[type="submit"]')
    page_wb.locator("#kw-list").get_by_text(term, exact=False).first.wait_for(state="visible", timeout=5000)


# ---------------------------------------------------------------------------
# Main End-to-End E12 Verification Workflow
# ---------------------------------------------------------------------------
def run_verification(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(4)
    tab_a_title = f"TB-E12-PAID-TAB-A-{run_id}"
    tab_b_title = f"TB-E12-OTHER-TAB-B-{run_id}"
    report_path = Path(args.report_json).resolve()
    try:
        report_arg_display = str(report_path.relative_to(PROJECT_ROOT))
    except ValueError:
        report_arg_display = str(report_path)
    rerun_cmd = (
        f".venv/bin/python scripts/verify_paid_tab.py "
        f"--silence-mode {args.silence_mode} --report-json {report_arg_display}"
    )

    tmp_root = Path(tempfile.mkdtemp(prefix=f"tingbiao_e12_{run_id}_")).resolve()
    tmp_data_dir = tmp_root / "data"
    tmp_fixtures_dir = tmp_root / "fixtures"
    tmp_chrome_profile = tmp_root / "chrome_profile"
    tmp_server_log = tmp_root / "tingbiao_server.log"

    report: dict[str, Any] = {
        "schema_version": "e12.paid_tab_acceptance.v2",
        "prd_ref": "PRD v1.2 / ENGINEERING E12",
        "evidence_category": "real_chrome_local_authenticated_tab_capture",
        "run_id": run_id,
        "started_at_utc": utc_now_iso(),
        "finished_at_utc": None,
        "status": "failed",
        "overall_pass": False,
        "rerun_command": rerun_cmd,
        "report_path": str(report_path),
        "blockers": [],
        "isolation": {
            "loopback_only": True,
            "temp_root": str(tmp_root),
            "temp_data_dir": str(tmp_data_dir),
            "formal_data_dir_used": False,
            "tingbiao_port": None,
            "mock_auth_port": None,
            "auto_select_tab_title_target": tab_a_title,
            "tab_b_title": tab_b_title,
            "feishu_configured": None,
            "external_notifications_sent": 0,
            "blocked_external_requests": [],
            "get_user_media_called": None,
            "mock_auth_unauthenticated_room_a_status": None,
            "mock_auth_unauthenticated_media_a_status": None,
            "mock_auth_login_succeeded": False,
            "mock_server_stats": None,
        },
        "chrome": {
            "channel": "chrome",
            "headless": True,
            "silence_mode": args.silence_mode,
            "system_volume_modified": False,
            "isolated_user_data_dir": str(tmp_chrome_profile),
            "requested_launch_args": [],
            "ignore_default_args": [],
            "actual_process": {},
            "version": None,
            "product": None,
            "user_agent": None,
            "revision": None,
        },
        "fixtures": {},
        "tab_capture": {},
        "simultaneous_playback": {
            "samples": [],
            "ui_signal_labels_seen_during_main_run": [],
            "a_and_b_simultaneous_verified": False,
        },
        "tab_switch_isolation": {
            "switched_to_b_at_wall_utc": None,
            "switched_to_b_tab_a_current_sec": None,
            "switched_to_b_session_duration_ms": None,
            "tab_b_state_after_switch": None,
            "tab_a_state_after_switch": None,
            "post_switch_segments": [],
            "post_switch_a_keywords_expected": TAB_A_KEYWORDS_POST_SWITCH,
            "post_switch_a_keywords_hit": [],
            "post_switch_b_leaks": [],
            "post_switch_still_only_a": False,
        },
        "frequency_isolation_and_positive_control": {},
        "transcription_and_isolation": {
            "session_id": None,
            "keywords_a_expected": TAB_A_KEYWORDS_ALL,
            "keywords_a_pre_switch": TAB_A_KEYWORDS_PRE_SWITCH,
            "keywords_a_post_switch": TAB_A_KEYWORDS_POST_SWITCH,
            "keywords_b_forbidden": TAB_B_KEYWORDS_FORBIDDEN,
            "extra_b_forbidden_words": TAB_B_EXTRA_FORBIDDEN_WORDS,
            "full_transcript": "",
            "segment_count": 0,
            "segments": [],
            "hit_count": 0,
            "hits": [],
            "a_keywords_hit": [],
            "a_keywords_missing": list(TAB_A_KEYWORDS_ALL),
            "b_keywords_hit": [],
            "b_forbidden_words_in_transcript": [],
            "only_a_hit": False,
        },
        "share_end_and_persistence": {
            "share_end_trigger": "close_tab_a",
            "auto_finalized_on_tab_close": False,
            "fallback_stop_used": False,
            "final_session_status": None,
            "final_status_message": None,
            "wav_inspection": {},
            "export_json_ok": False,
            "ui_snapshot_at_start": {},
            "ui_snapshot_after_share_end": {},
            "ui_tab_feedback_text": None,
            "ui_share_ended_feedback_visible": False,
            "ui_returned_to_idle_controls": False,
            "ui_player_card_visible": False,
            "ui_audio_el_src": None,
            "ui_history_contains_session": False,
        },
        "pause_silence_and_resume": {
            "executed": False,
            "pause_duration_sec": PAUSE_SILENCE_DURATION_SEC,
            "paused_at_wall_utc": None,
            "paused_at_tab_a_sec": None,
            "paused_at_session_duration_ms": None,
            "pre_pause_a_keywords_hit": [],
            "baseline_tab_feedback_text": "",
            "baseline_live_status_msg": "",
            "samples": [],
            "pause_ws_frames_after_drain": 0,
            "pause_ws_nonzero_after_drain": 0,
            "pause_max_audio_level_after_drain": None,
            "pause_max_dbfs_after_drain": None,
            "tab_a_stayed_paused": False,
            "tab_b_kept_playing_during_pause": False,
            "pause_wav_slice_peak_int16": None,
            "pause_wav_slice_rms_int16": None,
            "digital_silence_verified": False,
            "signal_label_silence_seen": False,
            "continuous_silence_warning_visible": False,
            "continuous_silence_warning_source": None,
            "continuous_silence_warning_text": None,
            "continuous_silence_warning_latency_sec": None,
            "resumed_at_wall_utc": None,
            "resumed_at_session_duration_ms": None,
            "resume_ws_nonzero_delta": 0,
            "resume_max_audio_level": 0.0,
            "resume_tab_a_advanced_sec": 0.0,
            "post_resume_segments": [],
            "resume_capture_recovered": False,
        },
        "checks": {},
        "cleanup": {},
        "errors": [],
    }

    mock_server: LocalPaidLiveMockServer | None = None
    tb_proc: subprocess.Popen[bytes] | None = None
    tb_log_file = None
    pw_session: IsolatedPlaywrightSession | None = None
    browser_teardown: dict[str, Any] = {}
    exit_code = 1

    try:
        # ------------------------------------------------------------------
        # 1. Synthesize isolated Mandarin WAV fixtures:
        #    - Tab A: clean speech (no 4327 Hz pilot)
        #    - Tab B: disjoint speech + continuous 4327 Hz narrowband pilot
        # ------------------------------------------------------------------
        wav_a_path = tmp_fixtures_dir / "tab_a_paid.wav"
        wav_b_path = tmp_fixtures_dir / "tab_b_other.wav"
        manifest_a = build_fixture_wav(wav_a_path, TAB_A_SCRIPT, voice=args.voice)
        manifest_b = build_fixture_wav(
            wav_b_path,
            TAB_B_SCRIPT,
            voice=args.voice,
            pilot_freq_hz=TAB_B_PILOT_FREQ_HZ,
            pilot_amplitude=TAB_B_PILOT_AMPLITUDE,
        )
        report["fixtures"] = {
            "voice": args.voice,
            "tab_a": {
                "total_duration_ms": manifest_a["total_duration_ms"],
                "peak_int16": manifest_a["peak_int16"],
                "pilot_freq_hz": manifest_a["pilot_freq_hz"],
                "items": manifest_a["items"],
            },
            "tab_b": {
                "total_duration_ms": manifest_b["total_duration_ms"],
                "peak_int16": manifest_b["peak_int16"],
                "pilot_freq_hz": manifest_b["pilot_freq_hz"],
                "pilot_amplitude": manifest_b["pilot_amplitude"],
                "items": manifest_b["items"],
            },
        }

        switch_gap = next(it for it in manifest_a["items"] if it["id"] == "a_switch_gap")
        switch_target_sec = (switch_gap["start_ms"] + switch_gap["duration_ms"] * 0.5) / 1000.0
        pause_gap = next(it for it in manifest_a["items"] if it["id"] == "a_pause_before_silence_test")
        pause_target_sec = (pause_gap["start_ms"] + pause_gap["duration_ms"] * 0.5) / 1000.0
        tab_a_total_sec = manifest_a["total_duration_ms"] / 1000.0

        # ------------------------------------------------------------------
        # 2. Start local 127.0.0.1 mock login + paid room A + other tab B server
        # ------------------------------------------------------------------
        mock_server = LocalPaidLiveMockServer(
            tab_a_title=tab_a_title,
            tab_b_title=tab_b_title,
            wav_a_bytes=wav_a_path.read_bytes(),
            wav_b_bytes=wav_b_path.read_bytes(),
        )
        mock_server.start()
        report["isolation"]["mock_auth_port"] = mock_server.port

        with httpx.Client(timeout=5.0, trust_env=False, follow_redirects=False) as http_client:
            r_unauth_page = http_client.get(f"{mock_server.base_url}/paid-room-a")
            r_unauth_wav = http_client.get(f"{mock_server.base_url}/media/a.wav")
            report["isolation"]["mock_auth_unauthenticated_room_a_status"] = r_unauth_page.status_code
            report["isolation"]["mock_auth_unauthenticated_media_a_status"] = r_unauth_wav.status_code

        # ------------------------------------------------------------------
        # 3. Launch real TingBiao backend on ephemeral port + isolated temp data
        # ------------------------------------------------------------------
        tb_port = find_free_loopback_port()
        tb_base_url = f"http://127.0.0.1:{tb_port}"
        report["isolation"]["tingbiao_port"] = tb_port

        tb_env = os.environ.copy()
        tb_env["TINGBIAO_DATA_DIR"] = str(tmp_data_dir)
        tb_env["TINGBIAO_PORT"] = str(tb_port)
        tb_env["NO_PROXY"] = "127.0.0.1,localhost"
        tb_env.pop("TINGBIAO_TEST_WEBHOOK_ALLOWLIST", None)

        tb_log_file = open(tmp_server_log, "wb")
        tb_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tingbiao",
                "--port",
                str(tb_port),
                "--data-dir",
                str(tmp_data_dir),
                "--models-dir",
                str(PROJECT_ROOT / "models"),
                "--log-level",
                "warning",
            ],
            cwd=str(PROJECT_ROOT),
            env=tb_env,
            stdout=tb_log_file,
            stderr=subprocess.STDOUT,
        )

        health_init = wait_tingbiao_ready(tb_base_url, timeout_sec=35.0)
        if not health_init.get("asr", {}).get("ready"):
            err = health_init.get("asr", {}).get("error") or "本地 ASR 模型未就绪"
            report["blockers"].append(
                {
                    "code": "asr_model_not_ready",
                    "message": f"听标本机识别模型未就绪：{err}。请先运行 ./scripts/install.sh。",
                }
            )
            report["status"] = "blocked"
            exit_code = 2
            return report, exit_code

        report["isolation"]["feishu_configured"] = bool(health_init.get("feishu", {}).get("configured"))

        # ------------------------------------------------------------------
        # 4. Launch isolated, clean, headless local Google Chrome via Playwright
        #    CRITICAL: In disable-audio-output mode, keep --disable-audio-output
        #    (FakeAudioOutputStream, zero hardware speaker output) AND exclude
        #    Playwright's default --mute-audio so Chromium internal tab loopback
        #    audio is NOT zeroed out.
        # ------------------------------------------------------------------
        if args.silence_mode == "disable-audio-output":
            silence_flag = "--disable-audio-output"
            ignore_default_args = ["--mute-audio"]
        else:
            silence_flag = "--mute-audio"
            ignore_default_args = []

        chrome_args = [
            f"--auto-select-tab-capture-source-by-title={tab_a_title}",
            silence_flag,
            "--autoplay-policy=no-user-gesture-required",
            "--disable-background-timer-throttling",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--no-first-run",
            "--no-default-browser-check",
            "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost",
        ]
        # Hard safety guard: never launch test Chrome without a hardware-silence switch
        assert ("--disable-audio-output" in chrome_args) or ("--mute-audio" in chrome_args)
        report["chrome"]["requested_launch_args"] = list(chrome_args)
        report["chrome"]["ignore_default_args"] = list(ignore_default_args)

        blocked_external: list[str] = []

        pw_session = IsolatedPlaywrightSession(
            session_name="e12_paid_tab",
            allowed_temp_roots=[tmp_root],
            sync_playwright_factory=sync_playwright,
        )
        with pw_session:
            p = pw_session.playwright
            before_e12_pids = pw_session.snapshot_driver_descendants()
            context = p.chromium.launch_persistent_context(
                user_data_dir=str(tmp_chrome_profile),
                channel="chrome",
                headless=True,
                viewport={"width": 1280, "height": 840},
                accept_downloads=False,
                permissions=[],
                args=chrome_args,
                ignore_default_args=ignore_default_args if ignore_default_args else None,
            )
            pw_session.track_browser(
                "e12_persistent_context",
                context,
                before_pids=before_e12_pids,
                expected_user_data_dir=tmp_chrome_profile,
                kind="persistent_context",
            )
            try:
                # Verify ACTUAL launched Chrome process cmdline flags (child of this script only)
                actual_proc = inspect_isolated_chrome_process(tmp_root, tab_a_title)
                report["chrome"]["actual_process"] = actual_proc

                # Enforce strict loopback-only network boundary inside browser
                def _route_guard(route: Any) -> None:
                    req_url = route.request.url
                    if is_loopback_url(req_url):
                        route.continue_()
                    else:
                        blocked_external.append(req_url)
                        route.abort("blockedbyclient")

                context.route("**/*", _route_guard)
                pw_session.register_pre_close_hook(
                    "unroute_context",
                    lambda: run_playwright_call_with_timeout(
                        context,
                        "unroute_all",
                        behavior="ignoreErrors",
                        timeout_sec=pw_session.timeouts.hook_sec,
                    ),
                )

                page_b = context.pages[0] if context.pages else context.new_page()

                # Query true Chrome version directly via CDP
                cdp = context.new_cdp_session(page_b)
                pw_session.register_pre_close_hook(
                    "detach_cdp_session",
                    lambda: run_playwright_call_with_timeout(
                        cdp,
                        "detach",
                        timeout_sec=pw_session.timeouts.hook_sec,
                    ),
                )
                pw_session.register_pre_close_hook(
                    "stop_tab_b_audio",
                    lambda: run_playwright_call_with_timeout(
                        page_b,
                        "evaluate",
                        "() => { const a = document.getElementById('player-b'); if (a) { a.pause(); a.removeAttribute('src'); a.load(); } }",
                        timeout_sec=pw_session.timeouts.hook_sec,
                    ),
                )
                ver_info = cdp.send("Browser.getVersion")
                report["chrome"]["product"] = ver_info.get("product")
                report["chrome"]["user_agent"] = ver_info.get("userAgent")
                report["chrome"]["revision"] = ver_info.get("revision")
                if context.browser is not None:
                    report["chrome"]["version"] = context.browser.version
                else:
                    prod = str(ver_info.get("product") or "")
                    report["chrome"]["version"] = prod.split("/", 1)[-1] if "/" in prod else prod

                # ----------------------------------------------------------
                # 5. Open Tab B (other tab) and start continuous playback
                # ----------------------------------------------------------
                page_b.goto(f"{mock_server.base_url}/other-tab-b", wait_until="networkidle")
                page_b.wait_for_function(
                    "() => { const a = document.getElementById('player-b'); return a && a.readyState >= 2; }",
                    timeout=10000,
                )
                page_b.click("#btn-play-b")
                time.sleep(0.5)
                b_initial = read_audio_el_state(page_b, "#player-b")
                if b_initial.get("paused", True):
                    page_b.evaluate("() => document.getElementById('player-b').play()")
                    time.sleep(0.4)

                # ----------------------------------------------------------
                # 6. Open Tab A: local mock login -> authenticated paid room A
                # ----------------------------------------------------------
                page_a = context.new_page()
                page_a.goto(f"{mock_server.base_url}/login", wait_until="networkidle")
                page_a.fill("#mock-user", mock_server.mock_username)
                page_a.fill("#mock-pass", mock_server.mock_password)
                with page_a.expect_navigation(wait_until="networkidle"):
                    page_a.click("#btn-mock-login")

                actual_a_title = page_a.title()
                auth_badge_visible = page_a.locator("#auth-badge").is_visible()
                report["isolation"]["mock_auth_login_succeeded"] = bool(
                    actual_a_title == tab_a_title and auth_badge_visible
                )
                if not report["isolation"]["mock_auth_login_succeeded"]:
                    raise RuntimeError(
                        f"本地模拟登录未进入目标认证页 A（title={actual_a_title!r}, expected={tab_a_title!r}）"
                    )

                page_a.wait_for_function(
                    "() => { const a = document.getElementById('player-a'); return a && a.readyState >= 2; }",
                    timeout=10000,
                )

                # ----------------------------------------------------------
                # 7. Open TingBiao Workbench page with passive read-only probe
                # ----------------------------------------------------------
                page_wb = context.new_page()
                page_wb.add_init_script(PASSIVE_WORKBENCH_PROBE_JS)
                wb_console_errors: list[str] = []
                page_wb.on(
                    "console",
                    lambda msg: wb_console_errors.append(msg.text) if msg.type == "error" else None,
                )
                page_wb.goto(tb_base_url, wait_until="networkidle")

                page_wb.wait_for_function(
                    "() => { const el = document.getElementById('txt-engine'); return el && el.textContent.includes('已就绪'); }",
                    timeout=15000,
                )

                # Add ALL monitored keywords (Tab A targets + Tab B crosstalk traps) via workbench UI
                for kw in TAB_A_KEYWORDS_ALL + TAB_B_KEYWORDS_FORBIDDEN:
                    add_keyword_via_ui(page_wb, kw)

                # Switch workbench to Chrome Tab Audio mode using existing IDs
                page_wb.click("#mode-tab")
                page_wb.locator("#panel-tab").wait_for(state="visible", timeout=5000)
                tab_label_remark = f"E12 付费登录页A实测 {run_id}"
                page_wb.fill("#tab-label-input", tab_label_remark)
                page_wb.wait_for_function(
                    "() => { const b = document.getElementById('btn-start-tab'); return b && !b.disabled; }",
                    timeout=10000,
                )

                # Start Tab A playback right before clicking workbench start button
                # (Tab A starts with 3.0s lead silence so AudioOutputStream is active while capture attaches)
                page_a.click("#btn-play-a")
                a_play_deadline = time.monotonic() + 2.5
                while time.monotonic() < a_play_deadline:
                    a_st = read_audio_el_state(page_a, "#player-a")
                    if a_st.get("paused") is False and float(a_st.get("currentTime") or 0.0) > 0.05:
                        break
                    if a_st.get("paused", True):
                        page_a.evaluate("() => document.getElementById('player-a').play()")
                    time.sleep(0.2)

                # Bring workbench to front and click its REAL '#btn-start-tab' button
                page_wb.bring_to_front()
                page_wb.click("#btn-start-tab")

                # Wait for getDisplayMedia outcome + backend session activation
                gdm_deadline = time.monotonic() + 12.0
                probe_snapshot: dict[str, Any] = {}
                active_session_id: str | None = None
                with httpx.Client(timeout=5.0, trust_env=False) as http_client:
                    while time.monotonic() < gdm_deadline:
                        probe_snapshot = page_wb.evaluate("() => window.__tbE12Probe || {}")
                        if probe_snapshot.get("getDisplayMediaError"):
                            break
                        h = http_client.get(f"{tb_base_url}/api/health").json()
                        live = h.get("live") or {}
                        if live.get("active") and live.get("session_id"):
                            active_session_id = str(live["session_id"])
                            if probe_snapshot.get("wsBinaryFramesSent", 0) > 0:
                                break
                        time.sleep(0.25)

                ui_at_start = read_workbench_ui_snapshot(page_wb)
                report["share_end_and_persistence"]["ui_snapshot_at_start"] = ui_at_start

                v_track = probe_snapshot.get("videoTrack") or {}
                a_track = probe_snapshot.get("audioTrack") or {}
                v_settings = v_track.get("settings") or {}
                a_settings = a_track.get("settings") or {}
                tab_fb_start = ui_at_start.get("tab_feedback_text") or ""

                report["isolation"]["get_user_media_called"] = bool(probe_snapshot.get("getUserMediaCalled", False))
                report["tab_capture"] = {
                    "workbench_button_clicked": "#btn-start-tab",
                    "get_display_media_called": bool(probe_snapshot.get("getDisplayMediaCalled")),
                    "get_display_media_succeeded": bool(probe_snapshot.get("getDisplayMediaSucceeded")),
                    "get_display_media_error": probe_snapshot.get("getDisplayMediaError"),
                    "video_track_count": probe_snapshot.get("videoTrackCount", 0),
                    "audio_track_count": probe_snapshot.get("audioTrackCount", 0),
                    "video_track_label": v_track.get("label"),
                    "video_track_settings": v_settings,
                    "is_browser_tab_surface": v_settings.get("displaySurface") == "browser",
                    "audio_track_present": int(probe_snapshot.get("audioTrackCount") or 0) > 0,
                    "audio_track_label": a_track.get("label"),
                    "audio_track_settings": a_settings,
                    "suppress_local_audio_playback": a_settings.get("suppressLocalAudioPlayback"),
                    "audio_worklet_modules": probe_snapshot.get("audioWorkletModules") or [],
                    "audio_worklet_pcm_loaded": any(
                        "pcm-worklet.js" in str(m) for m in (probe_snapshot.get("audioWorkletModules") or [])
                    ),
                    "ws_tab_audio_connected": bool(probe_snapshot.get("wsTabAudioConnected")),
                    "ws_tab_audio_url": probe_snapshot.get("wsTabAudioUrl"),
                    "tab_feedback_at_start": tab_fb_start,
                    "console_errors": wb_console_errors,
                }
                report["transcription_and_isolation"]["session_id"] = active_session_id

                if not probe_snapshot.get("getDisplayMediaSucceeded") or not active_session_id:
                    gdm_err = probe_snapshot.get("getDisplayMediaError")
                    report["blockers"].append(
                        {
                            "code": "headless_getdisplaymedia_unavailable",
                            "message": (
                                "本机无头 Chrome 调用工作台真实 getDisplayMedia 未成功建立标签页音频采集"
                                f"（error={gdm_err}, tab_feedback={tab_fb_start!r}, active_session_id={active_session_id}）。"
                            ),
                            "details": {
                                "gdm_error": gdm_err,
                                "video_track_settings": v_settings,
                                "audio_track_settings": a_settings,
                                "actual_chrome_process": actual_proc,
                            },
                        }
                    )
                    report["status"] = "blocked"
                    exit_code = 2
                    return report, exit_code

                # ----------------------------------------------------------
                # 8. Phase 1 (Pre-switch), Phase 2 (Post-switch with Tab B in front),
                #    Phase 3 (Pause SAME Tab A for 15s -> verify digital silence &
                #             continuous-silence warning), Phase 4 (Resume Tab A)
                # ----------------------------------------------------------
                switched_to_b = False
                pause_test_done = False
                resumed_from_pause = False
                resume_tab_a_start_sec = 0.0
                resume_ws_nonzero_start = 0
                resume_max_audio_level = 0.0
                playback_samples: list[dict[str, Any]] = []
                main_ui_signal_labels: list[str] = []
                loop_deadline = time.monotonic() + tab_a_total_sec + PAUSE_SILENCE_DURATION_SEC + 25.0

                with httpx.Client(timeout=5.0, trust_env=False) as http_client:
                    while time.monotonic() < loop_deadline:
                        st_a = read_audio_el_state(page_a, "#player-a")
                        st_b = read_audio_el_state(page_b, "#player-b")
                        wb_ui_now = read_workbench_ui_snapshot(page_wb)
                        sig_lbl = wb_ui_now.get("audio_signal_label") or ""
                        if sig_lbl and sig_lbl not in main_ui_signal_labels:
                            main_ui_signal_labels.append(sig_lbl)
                        h_now = http_client.get(f"{tb_base_url}/api/health").json()
                        live_now = h_now.get("live") or {}

                        cur_phase = (
                            "post_resume"
                            if resumed_from_pause
                            else ("post_switch" if switched_to_b else "pre_switch")
                        )
                        cur_level = float(live_now.get("audio_level") or 0.0)
                        if resumed_from_pause and cur_level > resume_max_audio_level:
                            resume_max_audio_level = cur_level

                        playback_samples.append(
                            {
                                "wall_utc": utc_now_iso(),
                                "phase": cur_phase,
                                "tab_a_current_sec": round(float(st_a.get("currentTime") or 0.0), 3),
                                "tab_a_paused": st_a.get("paused"),
                                "tab_a_ended": st_a.get("ended"),
                                "tab_a_muted": st_a.get("muted"),
                                "tab_a_volume": st_a.get("volume"),
                                "tab_b_current_sec": round(float(st_b.get("currentTime") or 0.0), 3),
                                "tab_b_paused": st_b.get("paused"),
                                "tab_b_muted": st_b.get("muted"),
                                "tab_b_volume": st_b.get("volume"),
                                "tab_b_visibility": st_b.get("visibilityState"),
                                "session_duration_ms": live_now.get("duration_ms", 0),
                                "audio_receiving": live_now.get("audio_receiving", False),
                                "audio_level": cur_level,
                                "ui_audio_signal_label": sig_lbl,
                            }
                        )

                        cur_a = float(st_a.get("currentTime") or 0.0)
                        if not switched_to_b and cur_a >= switch_target_sec:
                            page_b.bring_to_front()
                            time.sleep(0.35)
                            switched_to_b = True
                            h_sw = http_client.get(f"{tb_base_url}/api/health").json()
                            live_sw = h_sw.get("live") or {}
                            st_b_after = read_audio_el_state(page_b, "#player-b")
                            st_a_after = read_audio_el_state(page_a, "#player-a")
                            report["tab_switch_isolation"]["switched_to_b_at_wall_utc"] = utc_now_iso()
                            report["tab_switch_isolation"]["switched_to_b_tab_a_current_sec"] = round(cur_a, 3)
                            report["tab_switch_isolation"]["switched_to_b_session_duration_ms"] = int(
                                live_sw.get("duration_ms") or 0
                            )
                            report["tab_switch_isolation"]["tab_b_state_after_switch"] = st_b_after
                            report["tab_switch_isolation"]["tab_a_state_after_switch"] = st_a_after

                        # Phase 3: After switching to B & finishing all 4 A keywords, pause SAME Tab A
                        # for 15s (while Tab B keeps playing in front) to observe real digital silence
                        # and any NEW continuous-silence warning (~10s threshold), then resume Tab A.
                        if switched_to_b and not pause_test_done and cur_a >= pause_target_sec:
                            pause_test_done = True
                            pre_pause_detail = http_client.get(
                                f"{tb_base_url}/api/sessions/{active_session_id}"
                            ).json()
                            pre_pause_hit_terms = {
                                str(h.get("keyword_term") or "")
                                for h in (pre_pause_detail.get("hits") or [])
                            }
                            baseline_ui = read_workbench_ui_snapshot(page_wb)
                            base_fb = str(baseline_ui.get("tab_feedback_text") or "")
                            base_lm = str(baseline_ui.get("live_status_msg") or "")
                            base_al = (
                                f"{baseline_ui.get('global_alert_title', '')}: {baseline_ui.get('global_alert_msg', '')}".strip(
                                    ": "
                                )
                                if baseline_ui.get("global_alert_visible")
                                else ""
                            )
                            base_toast = str(baseline_ui.get("toast_text") or "") if baseline_ui.get("toast_visible") else ""
                            base_alert_texts = {
                                str(a.get("text") or "") for a in (baseline_ui.get("visible_alerts") or [])
                            }

                            # Pause the SAME Tab A audio element
                            page_a.evaluate("() => document.getElementById('player-a').pause()")
                            pause_mono_start = time.monotonic()
                            h_p0 = http_client.get(f"{tb_base_url}/api/health").json()
                            lv_p0 = h_p0.get("live") or {}

                            psr = report["pause_silence_and_resume"]
                            psr["executed"] = True
                            psr["paused_at_wall_utc"] = utc_now_iso()
                            psr["paused_at_tab_a_sec"] = round(cur_a, 3)
                            psr["paused_at_session_duration_ms"] = int(lv_p0.get("duration_ms") or 0)
                            psr["pre_pause_a_keywords_hit"] = [
                                k for k in TAB_A_KEYWORDS_ALL if k in pre_pause_hit_terms
                            ]
                            psr["baseline_tab_feedback_text"] = base_fb
                            psr["baseline_live_status_msg"] = base_lm

                            # Cues for a real continuous-silence warning (distinct from "静音段" label
                            # and distinct from initial sharing instructions captured in baseline_ui)
                            silence_warn_cues = (
                                "无声",
                                "未检测到声音",
                                "未收到声音",
                                "没有声音",
                                "持续静音",
                                "连续静音",
                                "持续无声",
                                "连续无声",
                                "排查播放",
                                "检查播放",
                                "共享设置",
                            )
                            pause_samples: list[dict[str, Any]] = []
                            ws_frames_drain_start: int | None = None
                            ws_nonzero_drain_start: int | None = None
                            warn_found = False
                            warn_source: str | None = None
                            warn_text: str | None = None
                            warn_latency: float | None = None
                            signal_label_silence_seen = False

                            while (time.monotonic() - pause_mono_start) < PAUSE_SILENCE_DURATION_SEC:
                                elapsed = time.monotonic() - pause_mono_start
                                st_a_p = read_audio_el_state(page_a, "#player-a")
                                st_b_p = read_audio_el_state(page_b, "#player-b")
                                ui_p = read_workbench_ui_snapshot(page_wb)
                                probe_p = page_wb.evaluate("() => window.__tbE12Probe || {}")
                                h_p = http_client.get(f"{tb_base_url}/api/health").json()
                                lv_p = h_p.get("live") or {}

                                ws_f = int(probe_p.get("wsBinaryFramesSent") or 0)
                                ws_nz = int(probe_p.get("wsNonZeroFrames") or 0)
                                if elapsed >= 2.0 and ws_frames_drain_start is None:
                                    ws_frames_drain_start = ws_f
                                    ws_nonzero_drain_start = ws_nz

                                sig_p = str(ui_p.get("audio_signal_label") or "")
                                if any(k in sig_p for k in ("静音段", "无声", "等待音频", "无信号")):
                                    signal_label_silence_seen = True

                                fb_p = str(ui_p.get("tab_feedback_text") or "") if ui_p.get("tab_feedback_visible") else ""
                                lm_p = str(ui_p.get("live_status_msg") or "") if ui_p.get("live_status_bar_visible") else ""
                                al_p = (
                                    f"{ui_p.get('global_alert_title', '')}: {ui_p.get('global_alert_msg', '')}".strip(
                                        ": "
                                    )
                                    if ui_p.get("global_alert_visible")
                                    else ""
                                )
                                ts_p = str(ui_p.get("toast_text") or "") if ui_p.get("toast_visible") else ""

                                if not warn_found:
                                    candidates_warn: list[tuple[str, str]] = []
                                    if fb_p and fb_p != base_fb:
                                        candidates_warn.append(("#tab-feedback", fb_p))
                                    if lm_p and lm_p != base_lm:
                                        candidates_warn.append(("#live-status-msg", lm_p))
                                    if al_p and al_p != base_al:
                                        candidates_warn.append(("#global-alert", al_p))
                                    if ts_p and ts_p != base_toast:
                                        candidates_warn.append(("#toast", ts_p))
                                    for al_item in ui_p.get("visible_alerts") or []:
                                        atxt = str(al_item.get("text") or "")
                                        aid = str(al_item.get("id") or "")
                                        if atxt and atxt not in base_alert_texts and atxt != base_fb:
                                            candidates_warn.append((f"#{aid}" if aid else "alert", atxt))

                                    for src_name, txt_val in candidates_warn:
                                        if any(cue in txt_val for cue in silence_warn_cues):
                                            warn_found = True
                                            warn_source = src_name
                                            warn_text = txt_val
                                            warn_latency = round(elapsed, 2)
                                            break

                                pause_samples.append(
                                    {
                                        "wall_utc": utc_now_iso(),
                                        "elapsed_sec": round(elapsed, 2),
                                        "tab_a_paused": st_a_p.get("paused"),
                                        "tab_a_current_sec": round(float(st_a_p.get("currentTime") or 0.0), 3),
                                        "tab_b_paused": st_b_p.get("paused"),
                                        "tab_b_current_sec": round(float(st_b_p.get("currentTime") or 0.0), 3),
                                        "duration_ms": int(lv_p.get("duration_ms") or 0),
                                        "audio_level": float(lv_p.get("audio_level") or 0.0),
                                        "audio_dbfs": float(lv_p.get("audio_dbfs") or -96.0),
                                        "audio_receiving": bool(lv_p.get("audio_receiving")),
                                        "ws_binary_frames_sent": ws_f,
                                        "ws_nonzero_frames": ws_nz,
                                        "ui_audio_signal_label": sig_p,
                                        "ui_tab_feedback_text": fb_p,
                                        "ui_live_status_msg": lm_p,
                                        "ui_global_alert_msg": al_p,
                                        "ui_toast_text": ts_p,
                                    }
                                )
                                time.sleep(1.0)

                            drain_samples = [s for s in pause_samples if s["elapsed_sec"] >= 2.0]
                            probe_p_end = page_wb.evaluate("() => window.__tbE12Probe || {}")
                            ws_f_end = int(probe_p_end.get("wsBinaryFramesSent") or 0)
                            ws_nz_end = int(probe_p_end.get("wsNonZeroFrames") or 0)
                            ws_f_delta = (
                                max(0, ws_f_end - ws_frames_drain_start)
                                if ws_frames_drain_start is not None
                                else 0
                            )
                            ws_nz_delta = (
                                max(0, ws_nz_end - ws_nonzero_drain_start)
                                if ws_nonzero_drain_start is not None
                                else 0
                            )
                            max_lvl = max((s["audio_level"] for s in drain_samples), default=1.0)
                            max_db = max((s["audio_dbfs"] for s in drain_samples), default=0.0)
                            a_stayed_paused = bool(
                                drain_samples and all(s["tab_a_paused"] is True for s in drain_samples)
                            )
                            b_pause_deltas = sum(
                                1
                                for i in range(1, len(pause_samples))
                                if pause_samples[i]["tab_b_paused"] is False
                                and pause_samples[i]["tab_b_current_sec"] != pause_samples[i - 1]["tab_b_current_sec"]
                            )
                            b_kept_playing = b_pause_deltas >= 4
                            digital_sil_ok = bool(
                                len(drain_samples) >= 8
                                and a_stayed_paused
                                and ws_f_delta >= 50
                                and ws_nz_delta == 0
                                and max_lvl <= 0.02
                                and max_db <= -55.0
                            )

                            # Phase 4: Resume the SAME Tab A and verify capture recovers
                            h_res = http_client.get(f"{tb_base_url}/api/health").json()
                            lv_res = h_res.get("live") or {}
                            resume_ws_nonzero_start = ws_nz_end
                            resume_tab_a_start_sec = float(
                                read_audio_el_state(page_a, "#player-a").get("currentTime") or cur_a
                            )
                            page_a.evaluate("() => document.getElementById('player-a').play()")
                            resumed_from_pause = True

                            psr.update(
                                {
                                    "samples": pause_samples,
                                    "pause_ws_frames_after_drain": ws_f_delta,
                                    "pause_ws_nonzero_after_drain": ws_nz_delta,
                                    "pause_max_audio_level_after_drain": round(max_lvl, 4),
                                    "pause_max_dbfs_after_drain": round(max_db, 1),
                                    "tab_a_stayed_paused": a_stayed_paused,
                                    "tab_b_kept_playing_during_pause": b_kept_playing,
                                    "digital_silence_verified": digital_sil_ok,
                                    "signal_label_silence_seen": signal_label_silence_seen,
                                    "continuous_silence_warning_visible": warn_found,
                                    "continuous_silence_warning_source": warn_source,
                                    "continuous_silence_warning_text": warn_text,
                                    "continuous_silence_warning_latency_sec": warn_latency,
                                    "resumed_at_wall_utc": utc_now_iso(),
                                    "resumed_at_session_duration_ms": int(lv_res.get("duration_ms") or 0),
                                }
                            )
                            time.sleep(0.5)
                            continue

                        if st_a.get("ended") or cur_a >= tab_a_total_sec - 0.15:
                            break
                        time.sleep(0.8)

                # Allow trailing PCM frames to travel through Worklet -> WS -> ASR
                time.sleep(1.5)

                probe_before_close = page_wb.evaluate("() => window.__tbE12Probe || {}")
                ws_nonzero_before_close = int(probe_before_close.get("wsNonZeroFrames") or 0)
                st_a_before_close = read_audio_el_state(page_a, "#player-a")
                resume_tab_a_advanced = max(
                    0.0,
                    float(st_a_before_close.get("currentTime") or 0.0) - resume_tab_a_start_sec,
                )
                report["pause_silence_and_resume"]["resume_ws_nonzero_delta"] = max(
                    0, ws_nonzero_before_close - resume_ws_nonzero_start
                )
                report["pause_silence_and_resume"]["resume_max_audio_level"] = round(
                    resume_max_audio_level, 4
                )
                report["pause_silence_and_resume"]["resume_tab_a_advanced_sec"] = round(
                    resume_tab_a_advanced, 3
                )
                report["tab_capture"]["ws_binary_frames_sent"] = int(
                    probe_before_close.get("wsBinaryFramesSent") or 0
                )
                report["tab_capture"]["ws_binary_bytes_sent"] = int(
                    probe_before_close.get("wsBinaryBytesSent") or 0
                )
                report["tab_capture"]["ws_nonzero_frames"] = ws_nonzero_before_close
                report["tab_capture"]["ws_max_chunk_rms"] = round(
                    float(probe_before_close.get("wsMaxChunkRms") or 0.0), 6
                )

                report["simultaneous_playback"]["samples"] = playback_samples
                report["simultaneous_playback"]["ui_signal_labels_seen_during_main_run"] = main_ui_signal_labels
                if len(playback_samples) >= 3:
                    a_times = [s["tab_a_current_sec"] for s in playback_samples if s["tab_a_paused"] is False]
                    both_unmuted = any(
                        (s["tab_a_paused"] is False and s["tab_a_muted"] is False and (s["tab_a_volume"] or 0) > 0)
                        and (s["tab_b_paused"] is False and s["tab_b_muted"] is False and (s["tab_b_volume"] or 0) > 0)
                        for s in playback_samples
                    )
                    a_advanced = len(a_times) >= 2 and (max(a_times) - min(a_times)) >= 5.0
                    b_deltas = sum(
                        1
                        for i in range(1, len(playback_samples))
                        if playback_samples[i]["tab_b_paused"] is False
                        and playback_samples[i]["tab_b_current_sec"] != playback_samples[i - 1]["tab_b_current_sec"]
                    )
                    report["simultaneous_playback"]["a_and_b_simultaneous_verified"] = bool(
                        both_unmuted and a_advanced and b_deltas >= 3
                    )

                # ----------------------------------------------------------
                # 9. Share Termination (close Tab A) -> verify clean auto-save & UI end state
                # ----------------------------------------------------------
                page_a.close()
                page_wb.bring_to_front()

                final_detail: dict[str, Any] | None = None
                auto_finalized = False
                with httpx.Client(timeout=5.0, trust_env=False) as http_client:
                    wait_end = time.monotonic() + 12.0
                    while time.monotonic() < wait_end:
                        detail = http_client.get(f"{tb_base_url}/api/sessions/{active_session_id}").json()
                        if detail.get("session", {}).get("status") == "completed":
                            final_detail = detail
                            auto_finalized = True
                            break
                        time.sleep(0.3)

                    if not auto_finalized:
                        report["share_end_and_persistence"]["fallback_stop_used"] = True
                        if page_wb.locator("#btn-stop-tab").is_visible():
                            page_wb.click("#btn-stop-tab")
                        else:
                            http_client.post(f"{tb_base_url}/api/sessions/stop")
                        wait_fb = time.monotonic() + 10.0
                        while time.monotonic() < wait_fb:
                            detail = http_client.get(f"{tb_base_url}/api/sessions/{active_session_id}").json()
                            if detail.get("session", {}).get("status") == "completed":
                                final_detail = detail
                                break
                            time.sleep(0.3)
                        if final_detail is None:
                            final_detail = http_client.get(f"{tb_base_url}/api/sessions/{active_session_id}").json()

                    r_exp_json = http_client.get(f"{tb_base_url}/api/sessions/{active_session_id}/export/json")
                    export_json_ok = r_exp_json.status_code == 200 and active_session_id in r_exp_json.text
                    notifs_resp = http_client.get(f"{tb_base_url}/api/notifications").json()
                    sent_notifs = [
                        n for n in (notifs_resp.get("notifications") or []) if n.get("status") == "sent"
                    ]
                    report["isolation"]["external_notifications_sent"] = len(sent_notifs)

                # Actively wait up to 6s for frontend session_finished UI render (avoids sleep race)
                ui_end_deadline = time.monotonic() + 6.0
                ui_after_end = read_workbench_ui_snapshot(page_wb)
                while time.monotonic() < ui_end_deadline:
                    ui_after_end = read_workbench_ui_snapshot(page_wb)
                    if (
                        ui_after_end.get("player_card_visible")
                        and ui_after_end.get("btn_start_tab_visible")
                        and not ui_after_end.get("btn_stop_tab_visible")
                    ):
                        break
                    time.sleep(0.25)

                probe_final = page_wb.evaluate("() => window.__tbE12Probe || {}")
                report["tab_capture"]["track_ended_events"] = list(probe_final.get("trackEndedEvents") or [])
                report["tab_capture"]["ws_control_messages_sent"] = list(
                    probe_final.get("wsControlMessagesSent") or []
                )
                report["tab_capture"]["page_errors"] = list(probe_final.get("pageErrors") or [])

                page_wb.click("#tab-history")
                time.sleep(0.3)
                ui_hist_has = (
                    page_wb.locator(f'#history-list [data-session-id="{active_session_id}"]').count() > 0
                    or page_wb.locator("#history-list").get_by_text(tab_label_remark, exact=False).count() > 0
                )

                # Inspect saved WAV file on disk + run Tab B frequency marker & positive control test
                wav_recorded_path = tmp_data_dir / "recordings" / f"{active_session_id}.wav"
                wav_info = inspect_wav_file(wav_recorded_path)
                sw_dur_ms = report["tab_switch_isolation"]["switched_to_b_session_duration_ms"]
                pilot_report = run_pilot_isolation_and_positive_control(
                    source_a_wav=wav_a_path,
                    source_b_wav=wav_b_path,
                    recorded_wav=wav_recorded_path,
                    switch_duration_ms=sw_dur_ms,
                )
                report["frequency_isolation_and_positive_control"] = pilot_report

                session_obj = (final_detail or {}).get("session") or {}
                segments = (final_detail or {}).get("segments") or []
                hits = (final_detail or {}).get("hits") or []
                full_transcript = "".join(str(s.get("text") or "") for s in segments)

                hit_terms = {str(h.get("keyword_term") or "") for h in hits}
                a_hit = [k for k in TAB_A_KEYWORDS_ALL if k in hit_terms]
                a_missing = [k for k in TAB_A_KEYWORDS_ALL if k not in hit_terms]
                b_hit = [k for k in TAB_B_KEYWORDS_FORBIDDEN if k in hit_terms]
                b_words_in_text = [
                    w
                    for w in (TAB_B_KEYWORDS_FORBIDDEN + TAB_B_EXTRA_FORBIDDEN_WORDS)
                    if w in full_transcript
                ]

                post_switch_segs = []
                if sw_dur_ms is not None:
                    post_switch_segs = [
                        s for s in segments if int(s.get("end_ms") or 0) > int(sw_dur_ms) + 500
                    ]
                post_switch_text = "".join(str(s.get("text") or "") for s in post_switch_segs)
                post_switch_a_hit = [
                    k
                    for k in TAB_A_KEYWORDS_POST_SWITCH
                    if any(
                        h.get("keyword_term") == k
                        and (sw_dur_ms is None or int(h.get("audio_ms") or 0) >= int(sw_dur_ms) - 1000)
                        for h in hits
                    )
                ]
                post_switch_b_leaks = [
                    w
                    for w in (TAB_B_KEYWORDS_FORBIDDEN + TAB_B_EXTRA_FORBIDDEN_WORDS)
                    if w in post_switch_text or w in b_hit
                ]

                report["transcription_and_isolation"].update(
                    {
                        "full_transcript": full_transcript,
                        "segment_count": len(segments),
                        "segments": [
                            {
                                "id": s.get("id"),
                                "start_ms": s.get("start_ms"),
                                "end_ms": s.get("end_ms"),
                                "text": s.get("text"),
                            }
                            for s in segments
                        ],
                        "hit_count": len(hits),
                        "hits": [
                            {
                                "id": h.get("id"),
                                "keyword_term": h.get("keyword_term"),
                                "audio_ms": h.get("audio_ms"),
                                "snippet": h.get("snippet"),
                            }
                            for h in hits
                        ],
                        "a_keywords_hit": a_hit,
                        "a_keywords_missing": a_missing,
                        "b_keywords_hit": b_hit,
                        "b_forbidden_words_in_transcript": b_words_in_text,
                        "only_a_hit": bool(len(a_hit) >= 3 and len(b_hit) == 0 and len(b_words_in_text) == 0),
                    }
                )

                report["tab_switch_isolation"].update(
                    {
                        "post_switch_segments": [
                            {
                                "id": s.get("id"),
                                "start_ms": s.get("start_ms"),
                                "end_ms": s.get("end_ms"),
                                "text": s.get("text"),
                            }
                            for s in post_switch_segs
                        ],
                        "post_switch_a_keywords_hit": post_switch_a_hit,
                        "post_switch_b_leaks": post_switch_b_leaks,
                        "post_switch_still_only_a": bool(
                            switched_to_b
                            and len(post_switch_segs) >= 1
                            and len(post_switch_a_hit) >= 1
                            and len(post_switch_b_leaks) == 0
                        ),
                    }
                )

                ui_fb_end = str(ui_after_end.get("tab_feedback_text") or "")
                ui_share_ended_feedback_visible = bool(
                    ui_after_end.get("tab_feedback_visible")
                    and any(tok in ui_fb_end for tok in ("中止", "结束", "断开", "保存"))
                )
                ui_returned_to_idle = bool(
                    ui_after_end.get("session_state_text") == "待命"
                    and ui_after_end.get("audio_signal_label") == "无信号"
                    and ui_after_end.get("btn_start_tab_visible")
                    and not ui_after_end.get("btn_stop_tab_visible")
                    and not ui_after_end.get("live_status_bar_visible")
                )

                report["share_end_and_persistence"].update(
                    {
                        "auto_finalized_on_tab_close": auto_finalized,
                        "final_session_status": session_obj.get("status"),
                        "final_status_message": session_obj.get("status_message"),
                        "wav_inspection": wav_info,
                        "export_json_ok": export_json_ok,
                        "ui_snapshot_after_share_end": ui_after_end,
                        "ui_tab_feedback_text": ui_fb_end,
                        "ui_share_ended_feedback_visible": ui_share_ended_feedback_visible,
                        "ui_returned_to_idle_controls": ui_returned_to_idle,
                        "ui_player_card_visible": bool(ui_after_end.get("player_card_visible")),
                        "ui_audio_el_src": ui_after_end.get("audio_el_src"),
                        "ui_history_contains_session": ui_hist_has,
                    }
                )

                # Corroborate pause digital silence directly on persisted WAV slice & check post-resume segments
                psr = report["pause_silence_and_resume"]
                p_start_ms = psr.get("paused_at_session_duration_ms")
                p_end_ms = psr.get("resumed_at_session_duration_ms")
                if (
                    wav_recorded_path.is_file()
                    and wav_recorded_path.stat().st_size > 44
                    and p_start_ms is not None
                    and p_end_ms is not None
                    and p_end_ms - p_start_ms > 4000
                ):
                    try:
                        rec_pcm, rec_sr = load_wav_pcm_int16(wav_recorded_path)
                        s0 = int(round((p_start_ms + 2000) * rec_sr / 1000.0))
                        s1 = int(round((p_end_ms - 500) * rec_sr / 1000.0))
                        if 0 <= s0 < s1 <= rec_pcm.size:
                            pause_slice = rec_pcm[s0:s1]
                            psr["pause_wav_slice_peak_int16"] = int(np.max(np.abs(pause_slice)))
                            psr["pause_wav_slice_rms_int16"] = round(
                                float(np.sqrt(np.mean(pause_slice.astype(np.float64) ** 2))), 2
                            )
                    except Exception:
                        pass

                post_resume_segs = []
                if p_end_ms is not None:
                    post_resume_segs = [
                        {
                            "id": s.get("id"),
                            "start_ms": s.get("start_ms"),
                            "end_ms": s.get("end_ms"),
                            "text": s.get("text"),
                        }
                        for s in segments
                        if int(s.get("end_ms") or 0) > int(p_end_ms) + 500
                    ]
                psr["post_resume_segments"] = post_resume_segs
                psr["resume_capture_recovered"] = bool(
                    psr.get("executed")
                    and float(psr.get("resume_tab_a_advanced_sec") or 0.0) >= 2.0
                    and int(psr.get("resume_ws_nonzero_delta") or 0) >= 5
                    and float(psr.get("resume_max_audio_level") or 0.0) > 0.05
                    and len(post_resume_segs) >= 1
                )

                # Detect silent-loopback environment blocker honestly (never fake pass)
                if (
                    report["tab_capture"]["get_display_media_succeeded"]
                    and report["tab_capture"]["ws_binary_frames_sent"] > 0
                    and not wav_info.get("non_silent")
                ):
                    report["blockers"].append(
                        {
                            "code": "headless_tab_audio_silent_pcm",
                            "message": (
                                f"本机无头 Chrome（{report['chrome']['version']}，silence_mode={args.silence_mode}，"
                                f"实际进程 has_disable_audio_output={actual_proc.get('has_disable_audio_output')}, "
                                f"has_mute_audio={actual_proc.get('has_mute_audio')}）"
                                "虽成功建立了标签页音频轨道并经 AudioWorklet/WebSocket 发送了 "
                                f"{report['tab_capture']['ws_binary_frames_sent']} 帧 PCM，但实际采集到的音频全为静音"
                                f"（ws_max_chunk_rms={report['tab_capture']['ws_max_chunk_rms']}, "
                                f"wav_peak_int16={wav_info.get('peak_int16')}）。"
                            ),
                            "details": {
                                "silence_mode": args.silence_mode,
                                "silence_flag": silence_flag,
                                "ignore_default_args": ignore_default_args,
                                "actual_process": actual_proc,
                                "ws_binary_frames_sent": report["tab_capture"]["ws_binary_frames_sent"],
                                "ws_nonzero_frames": report["tab_capture"]["ws_nonzero_frames"],
                                "ws_max_chunk_rms": report["tab_capture"]["ws_max_chunk_rms"],
                                "wav_inspection": wav_info,
                            },
                        }
                    )

                report["isolation"]["blocked_external_requests"] = blocked_external
                report["isolation"]["mock_server_stats"] = dict(mock_server.stats)

            finally:
                pw_session.teardown()

        browser_teardown = pw_session.teardown_report()

        # ------------------------------------------------------------------
        # 11. Compute Objective Checks & Final Verdict (zero hardcoded results)
        # ------------------------------------------------------------------
        act = report["chrome"].get("actual_process") or {}
        if args.silence_mode == "disable-audio-output":
            flags_ok = bool(
                act.get("cmdline_found")
                and act.get("has_disable_audio_output") is True
                and act.get("has_mute_audio") is False
                and act.get("has_auto_select_tab_title") is True
            )
        else:
            flags_ok = bool(
                act.get("cmdline_found")
                and act.get("has_mute_audio") is True
                and act.get("has_auto_select_tab_title") is True
            )

        checks = {
            "chrome_version_recorded": bool(report["chrome"].get("version")),
            "actual_chrome_audio_flags_verified": flags_ok,
            "mock_auth_gate_enforced_and_logged_in": bool(
                report["isolation"]["mock_auth_unauthenticated_room_a_status"] == 401
                and report["isolation"]["mock_auth_unauthenticated_media_a_status"] == 403
                and report["isolation"]["mock_auth_login_succeeded"]
            ),
            "no_getusermedia_cheat": report["isolation"]["get_user_media_called"] is False,
            "zero_external_network_requests": len(report["isolation"]["blocked_external_requests"]) == 0,
            "zero_real_notifications": report["isolation"]["external_notifications_sent"] == 0,
            "real_getdisplaymedia_browser_tab_track": bool(
                report["tab_capture"].get("get_display_media_succeeded")
                and report["tab_capture"].get("is_browser_tab_surface")
                and report["tab_capture"].get("audio_track_present")
            ),
            "suppress_local_audio_playback_true": (
                report["tab_capture"].get("suppress_local_audio_playback") is True
            ),
            "workbench_worklet_and_ws_active": bool(
                report["tab_capture"].get("audio_worklet_pcm_loaded")
                and report["tab_capture"].get("ws_tab_audio_connected")
                and report["tab_capture"].get("ws_binary_frames_sent", 0) > 10
            ),
            "captured_audio_non_silent": bool(
                report["share_end_and_persistence"].get("wav_inspection", {}).get("non_silent")
            ),
            "a_and_b_simultaneous_playback": bool(
                report["simultaneous_playback"].get("a_and_b_simultaneous_verified")
            ),
            "tab_b_pilot_absent_with_positive_control": bool(
                report["frequency_isolation_and_positive_control"].get("verified")
            ),
            "only_tab_a_keywords_hit": bool(
                report["transcription_and_isolation"].get("only_a_hit")
            ),
            "after_switch_to_b_still_only_transcribes_a": bool(
                report["tab_switch_isolation"].get("post_switch_still_only_a")
            ),
            "pause_15s_digital_silence_verified": bool(
                report["pause_silence_and_resume"].get("executed")
                and report["pause_silence_and_resume"].get("digital_silence_verified")
            ),
            "continuous_silence_warning_visible": bool(
                report["pause_silence_and_resume"].get("executed")
                and report["pause_silence_and_resume"].get("continuous_silence_warning_visible")
            ),
            "resume_capture_recovered": bool(
                report["pause_silence_and_resume"].get("resume_capture_recovered")
            ),
            "share_end_auto_saved_with_valid_wav_and_ui": bool(
                report["share_end_and_persistence"].get("auto_finalized_on_tab_close")
                and report["share_end_and_persistence"].get("final_session_status") == "completed"
                and report["share_end_and_persistence"].get("wav_inspection", {}).get("valid_audio")
                and report["share_end_and_persistence"].get("export_json_ok")
                and report["share_end_and_persistence"].get("ui_share_ended_feedback_visible")
                and report["share_end_and_persistence"].get("ui_returned_to_idle_controls")
                and report["share_end_and_persistence"].get("ui_player_card_visible")
                and report["share_end_and_persistence"].get("ui_history_contains_session")
            ),
            "isolated_browser_and_driver_cleanup_verified": bool(
                browser_teardown.get("cleanup_proven", False)
            ),
        }
        if not browser_teardown.get("cleanup_proven", False):
            report["errors"].append(
                f"隔离浏览器/Playwright 驱动收尾未通过可证明清理：{browser_teardown.get('diagnostic_summary')}"
            )
        report["checks"] = checks
        all_passed = all(checks.values()) and len(report["blockers"]) == 0
        report["overall_pass"] = all_passed
        if all_passed:
            report["status"] = "passed"
            exit_code = 0
        elif report["blockers"]:
            report["status"] = "blocked"
            exit_code = 2
        else:
            report["status"] = "failed"
            exit_code = 1
        return report, exit_code

    except PlaywrightError as exc:
        report["errors"].append(f"PlaywrightError: {exc}")
        report["blockers"].append(
            {
                "code": "playwright_chrome_launch_or_runtime_error",
                "message": f"Playwright / 本机 Chrome 运行失败：{exc}",
            }
        )
        report["status"] = "blocked"
        return report, 2
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["status"] = "failed"
        return report, 1
    finally:
        if pw_session is not None and not browser_teardown:
            browser_teardown = pw_session.teardown_report()
            if browser_teardown and not browser_teardown.get("cleanup_proven", False):
                msg = f"隔离浏览器/Playwright 驱动收尾未通过可证明清理：{browser_teardown.get('diagnostic_summary')}"
                if msg not in report["errors"]:
                    report["errors"].append(msg)

        if mock_server is not None:
            mock_server.stop()
        proc_cleanup = stop_subprocess_cleanly(tb_proc)
        if tb_log_file is not None:
            try:
                tb_log_file.close()
            except Exception:
                pass

        temp_removed = False
        if not args.keep_temp:
            shutil.rmtree(tmp_root, ignore_errors=True)
            temp_removed = not tmp_root.exists()

        report["cleanup"] = {
            "tingbiao_server": proc_cleanup,
            "mock_auth_server_stopped": True,
            "browser_teardown": browser_teardown,
            "temp_dir_removed": temp_removed,
            "temp_dir_kept": bool(args.keep_temp),
        }
        report["finished_at_utc"] = utc_now_iso()

        report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = report_path.with_suffix(report_path.suffix + ".tmp")
        tmp_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_out.replace(report_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="听标 PRD v1.2 E12 真实 Chrome 付费/登录标签页采集链路端到端验收脚本（隔离无头）"
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"隔离 JSON 验收报告输出路径（默认：{DEFAULT_REPORT_PATH.relative_to(PROJECT_ROOT)}）",
    )
    parser.add_argument(
        "--silence-mode",
        choices=("disable-audio-output", "mute-audio"),
        default="disable-audio-output",
        help=(
            "测试 Chrome 静音方式（绝不改系统音量、绝不外放到扬声器）："
            "disable-audio-output（默认，保留 --disable-audio-output 并排除 Playwright 默认 --mute-audio）"
            "或 mute-audio（保留 --mute-audio 对比复现）"
        ),
    )
    parser.add_argument(
        "--voice",
        default=DEFAULT_TTS_VOICE,
        help=f"本机 macOS `say` 普通话语音名称（默认：{DEFAULT_TTS_VOICE}）",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="保留本次运行生成的临时目录（含隔离录音与服务端日志）以便排错",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report, exit_code = run_verification(args)

    print("=" * 76)
    print(f"听标 E12 真实 Chrome 付费/登录标签页采集验收结果：{report['status'].upper()} (exit={exit_code})")
    print("=" * 76)
    print(f"Chrome 版本        : {report['chrome'].get('version')} ({report['chrome'].get('product')})")
    act = report["chrome"].get("actual_process") or {}
    print(
        f"实际进程音频参数    : found={act.get('cmdline_found')}, "
        f"--disable-audio-output={act.get('has_disable_audio_output')}, "
        f"--mute-audio={act.get('has_mute_audio')} (未修改系统音量)"
    )
    print(f"锁定唯一标题标签 A  : {report['isolation'].get('auto_select_tab_title_target')}")
    tc = report.get("tab_capture") or {}
    print(
        f"标签页音轨/抑制外放 : displaySurface={(tc.get('video_track_settings') or {}).get('displaySurface')}, "
        f"audioTrack={tc.get('audio_track_present')}, "
        f"suppressLocalAudioPlayback={tc.get('suppress_local_audio_playback')}"
    )
    print(
        f"Worklet / WS 流量   : worklet_loaded={tc.get('audio_worklet_pcm_loaded')}, "
        f"frames={tc.get('ws_binary_frames_sent')}, nonzero={tc.get('ws_nonzero_frames')}, "
        f"max_rms={tc.get('ws_max_chunk_rms')}"
    )
    fp = report.get("frequency_isolation_and_positive_control") or {}
    print(
        f"B 频率标记({int(TAB_B_PILOT_FREQ_HZ)}Hz)   : "
        f"sourceB={((fp.get('source_b_pilot') or {}).get('snr_db'))}dB(det={(fp.get('source_b_pilot') or {}).get('detected')}), "
        f"sourceA={((fp.get('source_a_pilot') or {}).get('snr_db'))}dB(det={(fp.get('source_a_pilot') or {}).get('detected')}), "
        f"posCtrl10%={((fp.get('positive_control_mix') or {}).get('snr_db'))}dB(det={(fp.get('positive_control_mix') or {}).get('detected')}), "
        f"recorded={((fp.get('recorded_wav_pilot') or {}).get('snr_db'))}dB(det={(fp.get('recorded_wav_pilot') or {}).get('detected')})"
    )
    ti = report.get("transcription_and_isolation") or {}
    print(f"A 关键词命中        : {ti.get('a_keywords_hit')} (缺失: {ti.get('a_keywords_missing')})")
    print(f"B 关键词串音        : hits={ti.get('b_keywords_hit')}, text_leaks={ti.get('b_forbidden_words_in_transcript')}")
    sw = report.get("tab_switch_isolation") or {}
    print(
        f"切到 B 后仍只转写 A : {sw.get('post_switch_still_only_a')} "
        f"(切页后命中 A: {sw.get('post_switch_a_keywords_hit')}, 泄漏 B: {sw.get('post_switch_b_leaks')})"
    )
    se = report.get("share_end_and_persistence") or {}
    wav_info = se.get("wav_inspection") or {}
    print(
        f"分享结束与 UI 表现  : auto_saved={se.get('auto_finalized_on_tab_close')}, "
        f"status={se.get('final_session_status')}, "
        f"ui_feedback={se.get('ui_share_ended_feedback_visible')}, "
        f"ui_idle={se.get('ui_returned_to_idle_controls')}, "
        f"wav_ms={wav_info.get('duration_ms')}, wav_peak={wav_info.get('peak_int16')}"
    )
    psr = report.get("pause_silence_and_resume") or {}
    print(
        f"暂停15s无声与恢复   : executed={psr.get('executed')}, "
        f"digital_silence={psr.get('digital_silence_verified')}, "
        f"continuous_warn={psr.get('continuous_silence_warning_visible')}"
        f"({psr.get('continuous_silence_warning_source')}, {psr.get('continuous_silence_warning_latency_sec')}s), "
        f"resume_ok={psr.get('resume_capture_recovered')}"
    )
    bt = (report.get("cleanup") or {}).get("browser_teardown") or {}
    if bt:
        print(
            f"浏览器/驱动收尾核验 : cleanup_proven={bt.get('cleanup_proven')}, "
            f"timeout_triggered={bt.get('timeout_triggered')}, "
            f"forced_cleanup={bt.get('forced_cleanup_used')}"
        )
        if not bt.get("cleanup_proven") or bt.get("timeout_triggered"):
            print(f"收尾诊断详情        : {bt.get('diagnostic_summary')}")

    if report.get("blockers"):
        print("-" * 76)
        print("检测到的具体阻碍（未投机、未伪造通过）：")
        for b in report["blockers"]:
            print(f"  - [{b.get('code')}] {b.get('message')}")
    if report.get("errors"):
        print("-" * 76)
        print("运行异常：")
        for err in report["errors"]:
            print(f"  - {err}")

    print("-" * 76)
    print("检查项明细：")
    for name, ok in (report.get("checks") or {}).items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    print("-" * 76)
    print("查看完整 JSON 报告：")
    print(f"  {report['report_path']}")
    print("可重跑命令：")
    print(f"  {report['rerun_command']}")
    print("=" * 76)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

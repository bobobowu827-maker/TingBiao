#!/usr/bin/env python3
"""Standalone model-layer acceptance & verification CLI for TingBiao (听标).

Feeds any WAV file in fixed-size PCM chunks (default 100ms) into the real
`tingbiao.asr_engine.StreamingASREngine` and `tingbiao.keywords.CrossSegmentMatcher`
without touching the formal data directory or network.

Features:
- Supports arbitrary WAV formats (mono/multi-channel, any sample rate, PCM 8/16/24/32-bit
  and IEEE float 32/64-bit), converting to 16kHz mono s16le via `tingbiao.audio_utils`.
- Optional `--realtime` pacing locked to an absolute monotonic schedule (no cumulative drift).
- Optional `--duration` continuous looping without recreating the recognizer or stream.
- Records first-appearance wall-clock time, audio position, and text for all partials and finals.
- Records actual keyword audio timestamp and appearance wall-clock time, plus end-of-stream flush.
- Records periodic (default 60s) RSS memory, progress, RTF, decode/ASR latency, and pacing drift.
- Optional `--out` structured JSON evidence output.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import struct
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tingbiao.asr_engine import FinalSegmentResult, PartialResult, StreamingASREngine
from tingbiao.audio_utils import SAMPLE_RATE, float32_to_int16, resample_float32_to_16k
from tingbiao.config import PROJECT_ROOT as CONFIG_PROJECT_ROOT
from tingbiao.config import Settings, load_settings
from tingbiao.keywords import (
    ActiveKeyword,
    CrossSegmentMatcher,
    MatchedHit,
    normalize_for_matching,
    validate_keyword_term,
)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(float(s[0]), 3)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(float(s[int(k)]), 3)
    return round(float(s[f] + (s[c] - s[f]) * (k - f)), 3)


def _stats_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "avg": None, "p50": None, "p95": None, "max": None}
    return {
        "count": len(values),
        "min": round(float(min(values)), 3),
        "avg": round(float(sum(values) / len(values)), 3),
        "p50": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
        "max": round(float(max(values)), 3),
    }


def _decode_pcm_bytes_to_float32(
    raw_bytes: bytes,
    channels: int,
    sample_width: int,
    audio_format: int = 1,
) -> np.ndarray:
    """Decode raw PCM or IEEE float WAV data bytes into mono float32 in [-1.0, 1.0]."""
    frame_size = channels * sample_width
    usable = len(raw_bytes) - (len(raw_bytes) % max(1, frame_size))
    data = raw_bytes[:usable]
    if not data:
        return np.zeros(0, dtype=np.float32)

    if audio_format == 3:
        if sample_width == 4:
            arr = np.frombuffer(data, dtype="<f4").astype(np.float32)
        elif sample_width == 8:
            arr = np.frombuffer(data, dtype="<f8").astype(np.float32)
        else:
            raise ValueError(f"不支持的 IEEE float 位宽: {sample_width * 8}-bit")
    elif audio_format == 1:
        if sample_width == 1:
            arr = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sample_width == 2:
            arr = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        elif sample_width == 3:
            b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
            # Sign-extend 24-bit little-endian to int32
            signed = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
            arr = signed.astype(np.float32) / 8388608.0
        elif sample_width == 4:
            arr = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"不支持的 PCM 位宽: {sample_width * 8}-bit")
    else:
        raise ValueError(f"不支持的 WAV 编码格式 (format tag={audio_format})")

    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return np.clip(arr, -1.0, 1.0)


def _read_riff_wav_fallback(wav_path: Path) -> tuple[int, int, int, int, bytes]:
    """Fallback RIFF WAV parser supporting IEEE float and extensible headers."""
    raw = wav_path.read_bytes()
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"无效 WAV 文件: {wav_path}")

    pos = 12
    audio_format = 0
    channels = 0
    sample_rate = 0
    bits_per_sample = 0
    data_chunks: list[bytes] = []

    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csize = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        payload = raw[pos + 8 : pos + 8 + csize]
        pos += 8 + csize + (csize & 1)

        if cid == b"fmt " and len(payload) >= 16:
            audio_format, channels, sample_rate, _byte_rate, _block_align, bits_per_sample = (
                struct.unpack("<HHIIHH", payload[:16])
            )
            if audio_format == 0xFFFE and len(payload) >= 40:
                # WAVE_FORMAT_EXTENSIBLE: SubFormat GUID starts at offset 24
                sub_format = struct.unpack("<H", payload[24:26])[0]
                audio_format = sub_format
        elif cid == b"data":
            data_chunks.append(payload)

    if sample_rate <= 0 or channels <= 0 or bits_per_sample <= 0 or not data_chunks:
        raise ValueError(f"WAV 文件缺少有效的 fmt/data 信息: {wav_path}")

    return audio_format, channels, sample_rate, bits_per_sample // 8, b"".join(data_chunks)


def load_wav_mono_16k_int16(wav_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load any PCM/float WAV file and convert to 16kHz mono int16 PCM."""
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV 文件不存在: {wav_path}")

    audio_format = 1
    try:
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            sample_width = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw_bytes = wf.readframes(n_frames)
    except wave.Error:
        audio_format, channels, sample_rate, sample_width, raw_bytes = _read_riff_wav_fallback(
            wav_path
        )

    orig_frames = len(raw_bytes) // max(1, channels * sample_width)
    orig_duration_ms = int(round(orig_frames * 1000 / max(1, sample_rate)))

    resampled = False
    downmixed = channels > 1
    if audio_format == 1 and channels == 1 and sample_rate == SAMPLE_RATE and sample_width == 2:
        frame_bytes = len(raw_bytes) - (len(raw_bytes) % 2)
        pcm_int16 = np.frombuffer(raw_bytes[:frame_bytes], dtype="<i2").copy()
    else:
        mono_f32 = _decode_pcm_bytes_to_float32(
            raw_bytes, channels=channels, sample_width=sample_width, audio_format=audio_format
        )
        if sample_rate != SAMPLE_RATE:
            mono_f32 = resample_float32_to_16k(mono_f32, src_rate=sample_rate, dst_rate=SAMPLE_RATE)
            resampled = True
        pcm_int16 = float32_to_int16(mono_f32)

    if pcm_int16.size == 0:
        raise ValueError(f"WAV 文件不包含有效音频采样: {wav_path}")

    wav_meta = {
        "path": str(wav_path.resolve()),
        "file_size_bytes": wav_path.stat().st_size,
        "original_format_tag": audio_format,
        "original_channels": channels,
        "original_sample_rate": sample_rate,
        "original_sample_width_bytes": sample_width,
        "original_duration_ms": orig_duration_ms,
        "downmixed_to_mono": downmixed,
        "resampled_to_16k": resampled,
        "pcm_samples_16k": int(pcm_int16.size),
        "pcm_duration_ms": int(round(pcm_int16.size * 1000 / SAMPLE_RATE)),
    }
    return pcm_int16, wav_meta


def extract_circular_chunk(pcm: np.ndarray, cursor: int, count: int) -> tuple[np.ndarray, int]:
    """Extract `count` samples from `pcm` wrapping around seamlessly without copying full array."""
    total = int(pcm.size)
    if count <= 0:
        return np.zeros(0, dtype=np.int16), cursor

    cursor = cursor % total
    if cursor + count <= total:
        chunk = pcm[cursor : cursor + count]
        return chunk, (cursor + count) % total

    parts: list[np.ndarray] = [pcm[cursor:]]
    remaining = count - (total - cursor)
    while remaining >= total:
        parts.append(pcm)
        remaining -= total
    if remaining > 0:
        parts.append(pcm[:remaining])
    return np.concatenate(parts), remaining % total


def build_keywords(raw_words: list[str]) -> list[ActiveKeyword]:
    """Validate and construct ActiveKeyword list using tingbiao.keywords."""
    keywords: list[ActiveKeyword] = []
    seen_norm: set[str] = set()
    for raw in raw_words:
        display, norm = validate_keyword_term(raw)
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        keywords.append(
            ActiveKeyword(
                id=len(keywords) + 1,
                term=display,
                normalized=norm,
                notify=True,
                enabled=True,
            )
        )
    return keywords


def _assert_not_formal_data_dir(out_path: Path) -> None:
    """Prevent accidental writes into the project's formal data directory."""
    resolved_out = out_path.resolve()
    formal_data_dir = (CONFIG_PROJECT_ROOT / "data").resolve()
    if resolved_out == formal_data_dir or formal_data_dir in resolved_out.parents:
        raise ValueError(
            f"禁止将验收输出写入正式数据目录 ({formal_data_dir})，请改用 /tmp 或 test_artifacts 等目录。"
        )


def _format_ms(ms: float | int) -> str:
    return f"{ms / 1000.0:7.3f}s"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="听标 (TingBiao) 独立模型层验收工具 — 真实流式 ASR + 关键词时间轴验证",
    )
    parser.add_argument(
        "wav",
        type=Path,
        help="待验收的任意 WAV 文件路径",
    )
    parser.add_argument(
        "--word",
        action="append",
        default=[],
        metavar="TERM",
        help="关键词（可多次指定，如 --word 发布会 --word 价格）",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="按墙钟 1x 匀速以 100ms 块输入（不指定则最快速度输入）",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        metavar="SEC",
        help="目标输入总时长（秒）；超过音频长度时自动循环输入且不重建识别器",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="JSON_PATH",
        help="输出结构化 JSON 验收证据路径（不得指向正式 data/ 目录）",
    )
    parser.add_argument(
        "--chunk-ms",
        type=int,
        default=100,
        help="每次喂入的音频块时长（毫秒，默认 100）",
    )
    parser.add_argument(
        "--stats-interval",
        type=float,
        default=60.0,
        help="长测指标采样周期（秒，默认 60；realtime 模式按墙钟，非 realtime 模式按音频时间）",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="本地模型根目录（默认遵循 tingbiao.config）",
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "int8"],
        default=None,
        help="覆盖模型精度（默认遵循 tingbiao.config）",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="覆盖 ASR 推理线程数（默认遵循 tingbiao.config）",
    )
    parser.add_argument(
        "--max-utterance-sec",
        type=float,
        default=None,
        help="覆盖强制分段最长句时长（秒，默认遵循 tingbiao.config）",
    )
    parser.add_argument(
        "--hide-partials",
        action="store_true",
        help="终端不逐条打印 partial（仍完整记录到 JSON）",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="静默模式：终端仅输出汇总结果（仍完整记录到 JSON）",
    )
    return parser.parse_args(argv)


def run_verification(args: argparse.Namespace) -> dict[str, Any]:
    if args.chunk_ms <= 0:
        raise ValueError("--chunk-ms 必须大于 0")
    if args.duration is not None and args.duration <= 0:
        raise ValueError("--duration 必须大于 0")
    if args.stats_interval <= 0:
        raise ValueError("--stats-interval 必须大于 0")
    if args.out is not None:
        _assert_not_formal_data_dir(args.out)

    pcm, wav_meta = load_wav_mono_16k_int16(args.wav)
    active_keywords = build_keywords(args.word)

    # Load settings without creating or writing to any formal data directory
    settings: Settings = load_settings(models_dir=args.models_dir)
    overrides: dict[str, Any] = {}
    if args.precision is not None:
        overrides["model_precision"] = args.precision
    if args.threads is not None:
        overrides["asr_num_threads"] = max(1, min(8, args.threads))
    if args.max_utterance_sec is not None:
        overrides["max_utterance_sec"] = float(args.max_utterance_sec)
    if overrides:
        settings = dataclasses.replace(settings, **overrides)

    proc = psutil.Process(os.getpid())
    rss_before_load = proc.memory_info().rss

    load_t0 = time.monotonic()
    engine = StreamingASREngine(settings)
    status = engine.load()
    load_ms = round((time.monotonic() - load_t0) * 1000.0, 2)
    if not status.ready:
        raise RuntimeError(status.error or "本地语音识别引擎加载失败")

    processor = engine.create_session_stream()
    matcher = CrossSegmentMatcher()

    wav_samples = int(pcm.size)
    wav_duration_ms = int(wav_meta["pcm_duration_ms"])
    chunk_samples = max(1, int(round(SAMPLE_RATE * args.chunk_ms / 1000.0)))
    target_samples = (
        int(round(args.duration * SAMPLE_RATE)) if args.duration is not None else wav_samples
    )
    target_audio_ms = int(round(target_samples * 1000 / SAMPLE_RATE))

    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, flush=True)

    log(
        f"[INIT] model={status.model_name} ({status.variant}) threads={settings.asr_num_threads} "
        f"load={load_ms:.1f}ms wav={args.wav} ({wav_duration_ms/1000:.3f}s) "
        f"target={target_audio_ms/1000:.3f}s realtime={args.realtime} chunk={args.chunk_ms}ms "
        f"words={[k.term for k in active_keywords]}"
    )

    started_at_iso = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    rss_start = proc.memory_info().rss

    partials: list[dict[str, Any]] = []
    finals: list[dict[str, Any]] = []
    keyword_hits: list[dict[str, Any]] = []
    periodic_metrics: list[dict[str, Any]] = []

    all_decode_ms: list[float] = []
    all_asr_latency_ms: list[float] = []
    all_drift_ms: list[float] = []
    late_chunks_gt_20ms = 0

    # Windowed accumulators for periodic (per-minute) reporting
    win_decode_ms: list[float] = []
    win_asr_latency_ms: list[float] = []
    win_drift_ms: list[float] = []
    win_audio_ms_start = 0
    last_asr_latency_ms: int | None = None

    fed_samples = 0
    wav_cursor = 0
    chunk_index = 0
    segment_id = 0
    utterance_index = 1
    utterance_partial_kw_sightings: dict[str, list[dict[str, Any]]] = {}
    interrupted = False

    def _count_overlapping(haystack: str, needle: str) -> int:
        if not haystack or not needle:
            return 0
        count = 0
        pos = 0
        while True:
            idx = haystack.find(needle, pos)
            if idx == -1:
                break
            count += 1
            pos = idx + 1
        return count

    def record_metric(trigger: str, now_mono: float) -> dict[str, Any]:
        nonlocal win_audio_ms_start
        wall_ms = round((now_mono - t0) * 1000.0, 2)
        audio_pos_ms = processor.current_audio_ms
        mem_rss = proc.memory_info().rss
        cpu_t = proc.cpu_times()
        win_audio_ms = max(0, audio_pos_ms - win_audio_ms_start)
        win_decode_sum = sum(win_decode_ms)
        sample = {
            "sample_index": len(periodic_metrics),
            "trigger": trigger,
            "wall_ms": wall_ms,
            "audio_pos_ms": audio_pos_ms,
            "target_audio_ms": target_audio_ms,
            "progress_pct": round(100.0 * audio_pos_ms / max(1, target_audio_ms), 2),
            "loops_completed": round(fed_samples / max(1, wav_samples), 4),
            "rss_bytes": mem_rss,
            "rss_mb": round(mem_rss / (1024 * 1024), 2),
            "cpu_user_sec": round(float(cpu_t.user), 3),
            "cpu_system_sec": round(float(cpu_t.system), 3),
            "chunks_fed": chunk_index,
            "partials_count": len(partials),
            "finals_count": len(finals),
            "keyword_hits_count": len(keyword_hits),
            "window_chunks": len(win_decode_ms),
            "window_decode_avg_ms": (
                round(win_decode_sum / len(win_decode_ms), 3) if win_decode_ms else None
            ),
            "window_decode_p95_ms": _percentile(win_decode_ms, 95.0),
            "window_decode_max_ms": round(max(win_decode_ms), 3) if win_decode_ms else None,
            "window_compute_rtf": (
                round(win_decode_sum / win_audio_ms, 4) if win_audio_ms > 0 else None
            ),
            "overall_wall_rtf": (
                round(wall_ms / audio_pos_ms, 4) if audio_pos_ms > 0 else None
            ),
            "window_schedule_drift_avg_ms": (
                round(sum(win_drift_ms) / len(win_drift_ms), 3)
                if (args.realtime and win_drift_ms)
                else None
            ),
            "window_schedule_drift_max_ms": (
                round(max(win_drift_ms), 3) if (args.realtime and win_drift_ms) else None
            ),
            "last_asr_latency_ms": last_asr_latency_ms,
            "window_asr_latency_avg_ms": (
                round(sum(win_asr_latency_ms) / len(win_asr_latency_ms), 2)
                if win_asr_latency_ms
                else None
            ),
            "window_asr_latency_max_ms": (
                round(max(win_asr_latency_ms), 2) if win_asr_latency_ms else None
            ),
        }
        periodic_metrics.append(sample)
        win_decode_ms.clear()
        win_asr_latency_ms.clear()
        win_drift_ms.clear()
        win_audio_ms_start = audio_pos_ms

        if trigger == "interval":
            drift_str = (
                f" drift_max={sample['window_schedule_drift_max_ms']}ms"
                if sample["window_schedule_drift_max_ms"] is not None
                else ""
            )
            log(
                f"[METRIC #{sample['sample_index']}] wall={_format_ms(wall_ms)} "
                f"audio={_format_ms(audio_pos_ms)} ({sample['progress_pct']:5.1f}%) "
                f"loops={sample['loops_completed']:.2f} rss={sample['rss_mb']:.1f}MB "
                f"dec_avg={sample['window_decode_avg_ms']}ms "
                f"rtf={sample['window_compute_rtf']}{drift_str} "
                f"finals={sample['finals_count']} hits={sample['keyword_hits_count']}"
            )
        return sample

    def record_final_and_hits(
        seg: FinalSegmentResult,
        seg_wall_ms: float,
        audio_pos_ms: int,
    ) -> None:
        nonlocal segment_id, utterance_index, last_asr_latency_ms
        segment_id += 1
        last_asr_latency_ms = seg.asr_latency_ms
        all_asr_latency_ms.append(float(seg.asr_latency_ms))
        win_asr_latency_ms.append(float(seg.asr_latency_ms))

        hits: list[MatchedHit] = []
        if active_keywords:
            hits = matcher.match_segment(
                segment_id=segment_id,
                raw_text=seg.text,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                keywords=active_keywords,
                token_timestamps_ms=seg.token_timestamps_ms,
            )
        hit_wall_ms = round((time.monotonic() - t0) * 1000.0, 2)

        final_entry = {
            "segment_id": segment_id,
            "utterance_index": utterance_index,
            "wall_ms": seg_wall_ms,
            "audio_pos_ms": audio_pos_ms,
            "start_ms": seg.start_ms,
            "end_ms": seg.end_ms,
            "text": seg.text,
            "reason": seg.reason,
            "asr_latency_ms": seg.asr_latency_ms,
            "token_count": len(seg.token_timestamps_ms),
            "first_token_ms": seg.token_timestamps_ms[0][1] if seg.token_timestamps_ms else None,
            "last_token_ms": seg.token_timestamps_ms[-1][1] if seg.token_timestamps_ms else None,
            "matched_keywords": [h.keyword_term for h in hits],
        }
        finals.append(final_entry)
        log(
            f"[FINAL #{segment_id} ({seg.reason})] wall={_format_ms(seg_wall_ms)} "
            f"pos={_format_ms(audio_pos_ms)} span=[{seg.start_ms/1000:.3f}s..{seg.end_ms/1000:.3f}s] "
            f"asr_lat={seg.asr_latency_ms}ms text={seg.text}"
        )

        per_word_occ_idx: dict[str, int] = {}
        for h in hits:
            sighting = None
            if not h.cross_segment:
                occ_idx = per_word_occ_idx.get(h.keyword_term, 0)
                per_word_occ_idx[h.keyword_term] = occ_idx + 1
                sightings = utterance_partial_kw_sightings.get(h.keyword_term, [])
                if occ_idx < len(sightings):
                    sighting = sightings[occ_idx]
            audio_to_wall = round(hit_wall_ms - h.audio_ms, 2) if args.realtime else None
            hit_entry = {
                "hit_index": len(keyword_hits) + 1,
                "keyword_id": h.keyword_id,
                "keyword": h.keyword_term,
                "audio_ms": h.audio_ms,
                "loop_index": h.audio_ms // wav_duration_ms if wav_duration_ms > 0 else 0,
                "loop_audio_ms": h.audio_ms % wav_duration_ms if wav_duration_ms > 0 else h.audio_ms,
                "wall_ms": hit_wall_ms,
                "detected_at_audio_pos_ms": audio_pos_ms,
                "audio_to_wall_latency_ms": audio_to_wall,
                "audio_to_detect_pos_ms": audio_pos_ms - h.audio_ms,
                "first_partial_wall_ms": sighting["wall_ms"] if sighting else None,
                "first_partial_audio_pos_ms": sighting["audio_pos_ms"] if sighting else None,
                "start_segment_id": h.start_segment_id,
                "end_segment_id": h.end_segment_id,
                "start_char_idx": h.start_char_idx,
                "end_char_idx": h.end_char_idx,
                "matched_text": h.matched_text,
                "snippet": h.snippet,
                "cross_segment": h.cross_segment,
                "spans": [
                    {
                        "segment_id": sp.segment_id,
                        "raw_start": sp.raw_start,
                        "raw_end": sp.raw_end,
                    }
                    for sp in h.spans
                ],
                "segment_reason": seg.reason,
            }
            keyword_hits.append(hit_entry)
            lat_part = (
                f" wall_lat={audio_to_wall:.1f}ms"
                if audio_to_wall is not None
                else f" pos_lag={hit_entry['audio_to_detect_pos_ms']}ms"
            )
            log(
                f"  [HIT #{hit_entry['hit_index']}] word='{h.keyword_term}' "
                f"audio={_format_ms(h.audio_ms)} (loop={hit_entry['loop_audio_ms']/1000:.3f}s) "
                f"wall={_format_ms(hit_wall_ms)}{lat_part} "
                f"seg={h.start_segment_id}->{h.end_segment_id} cross={h.cross_segment} "
                f"matched='{h.matched_text}'"
            )

        utterance_partial_kw_sightings.clear()
        utterance_index += 1

    # Initial baseline metric at t=0
    record_metric("start", t0)

    stats_interval_sec = float(args.stats_interval)
    stats_interval_ms = int(round(stats_interval_sec * 1000.0))
    next_metric_step = 1

    try:
        while fed_samples < target_samples:
            need = min(chunk_samples, target_samples - fed_samples)
            chunk, wav_cursor = extract_circular_chunk(pcm, wav_cursor, need)
            fed_samples += need
            chunk_index += 1

            # Drift-free absolute monotonic pacing anchored to t0 + exact sample timeline
            if args.realtime:
                target_wall = t0 + (fed_samples / SAMPLE_RATE)
                now = time.monotonic()
                sleep_sec = target_wall - now
                if sleep_sec > 0.0:
                    time.sleep(sleep_sec)
                feed_wall = time.monotonic()
                drift_ms = (feed_wall - target_wall) * 1000.0
                all_drift_ms.append(drift_ms)
                win_drift_ms.append(drift_ms)
                if drift_ms > 20.0:
                    late_chunks_gt_20ms += 1

            dec_t0 = time.monotonic()
            partial, seg_finals = processor.accept_pcm_int16(chunk)
            dec_t1 = time.monotonic()

            decode_ms = round((dec_t1 - dec_t0) * 1000.0, 3)
            all_decode_ms.append(decode_ms)
            win_decode_ms.append(decode_ms)

            event_wall_ms = round((dec_t1 - t0) * 1000.0, 2)
            audio_pos_ms = processor.current_audio_ms

            if partial is not None:
                partial_entry = {
                    "index": len(partials) + 1,
                    "utterance_index": utterance_index,
                    "wall_ms": event_wall_ms,
                    "audio_pos_ms": audio_pos_ms,
                    "start_ms": partial.start_ms,
                    "end_ms": partial.end_ms,
                    "text": partial.text,
                    "decode_ms": decode_ms,
                }
                partials.append(partial_entry)

                # Read-only partial sighting of keywords (does not mutate CrossSegmentMatcher)
                if active_keywords:
                    norm_partial = normalize_for_matching(partial.text)
                    for kw in active_keywords:
                        occ_count = _count_overlapping(norm_partial, kw.normalized)
                        if occ_count > 0:
                            sightings = utterance_partial_kw_sightings.setdefault(kw.term, [])
                            while len(sightings) < occ_count:
                                sightings.append(
                                    {
                                        "wall_ms": event_wall_ms,
                                        "audio_pos_ms": audio_pos_ms,
                                    }
                                )

                if not args.hide_partials:
                    log(
                        f"[PARTIAL #{partial_entry['index']}] wall={_format_ms(event_wall_ms)} "
                        f"pos={_format_ms(audio_pos_ms)} span=[{partial.start_ms/1000:.3f}s..{partial.end_ms/1000:.3f}s] "
                        f"text={partial.text}"
                    )

            for seg in seg_finals:
                record_final_and_hits(seg, event_wall_ms, audio_pos_ms)

            # Periodic metrics: wall-clock interval in realtime mode; audio interval in fast mode
            if args.realtime:
                while (dec_t1 - t0) >= next_metric_step * stats_interval_sec:
                    record_metric("interval", dec_t1)
                    next_metric_step += 1
            else:
                while audio_pos_ms >= next_metric_step * stats_interval_ms:
                    record_metric("interval", dec_t1)
                    next_metric_step += 1
    except KeyboardInterrupt:
        interrupted = True
        log("[WARN] 收到中断信号，执行末尾 flush 并输出已采集证据...")

    # Tail flush at EOF (or interrupt) so final short utterance is preserved
    flush_t0 = time.monotonic()
    flush_finals = processor.flush_tail()
    flush_t1 = time.monotonic()
    flush_ms = round((flush_t1 - flush_t0) * 1000.0, 3)
    flush_wall_ms = round((flush_t1 - t0) * 1000.0, 2)
    flush_audio_pos_ms = processor.current_audio_ms

    for seg in flush_finals:
        record_final_and_hits(seg, flush_wall_ms, flush_audio_pos_ms)

    end_mono = time.monotonic()
    end_metric = record_metric("end", end_mono)

    finished_at_iso = datetime.now(timezone.utc).isoformat()
    wall_total_ms = round((end_mono - t0) * 1000.0, 2)
    actual_audio_ms = processor.current_audio_ms
    compute_total_ms = sum(all_decode_ms) + flush_ms

    rss_values_mb = [m["rss_mb"] for m in periodic_metrics]
    rss_end = int(end_metric["rss_bytes"])

    hit_counts_by_word: dict[str, int] = {kw.term: 0 for kw in active_keywords}
    for h in keyword_hits:
        hit_counts_by_word[h["keyword"]] = hit_counts_by_word.get(h["keyword"], 0) + 1

    kw_wall_latencies = [
        float(h["audio_to_wall_latency_ms"])
        for h in keyword_hits
        if h["audio_to_wall_latency_ms"] is not None
    ]
    kw_pos_lags = [float(h["audio_to_detect_pos_ms"]) for h in keyword_hits]

    drift_summary: dict[str, Any] | None = None
    if args.realtime and all_drift_ms:
        drift_summary = {
            **_stats_summary(all_drift_ms),
            "max_abs": round(max(abs(x) for x in all_drift_ms), 3),
            "late_chunks_gt_20ms": late_chunks_gt_20ms,
        }

    report: dict[str, Any] = {
        "tool": "tingbiao.verify_audio",
        "started_at": started_at_iso,
        "finished_at": finished_at_iso,
        "interrupted": interrupted,
        "config": {
            "wav": str(args.wav.resolve()),
            "words": [kw.term for kw in active_keywords],
            "realtime": bool(args.realtime),
            "duration_sec": args.duration,
            "chunk_ms": args.chunk_ms,
            "chunk_samples": chunk_samples,
            "stats_interval_sec": stats_interval_sec,
            "model_name": status.model_name,
            "model_dir": status.model_dir,
            "model_variant": status.variant,
            "asr_num_threads": settings.asr_num_threads,
            "max_utterance_sec": settings.max_utterance_sec,
        },
        "wav_meta": wav_meta,
        "summary": {
            "model_load_ms": load_ms,
            "target_audio_ms": target_audio_ms,
            "actual_audio_ms": actual_audio_ms,
            "loops_completed": round(fed_samples / max(1, wav_samples), 4),
            "chunks_fed": chunk_index,
            "wall_total_ms": wall_total_ms,
            "flush_ms": flush_ms,
            "compute_total_ms": round(compute_total_ms, 3),
            "overall_wall_rtf": (
                round(wall_total_ms / actual_audio_ms, 4) if actual_audio_ms > 0 else None
            ),
            "compute_rtf": (
                round(compute_total_ms / actual_audio_ms, 4) if actual_audio_ms > 0 else None
            ),
            "partials_count": len(partials),
            "finals_count": len(finals),
            "flush_finals_count": len(flush_finals),
            "keyword_hits_count": len(keyword_hits),
            "keyword_hit_counts": hit_counts_by_word,
            "first_partial": partials[0] if partials else None,
            "first_final": finals[0] if finals else None,
            "decode_chunk_ms": _stats_summary(all_decode_ms),
            "asr_latency_ms": _stats_summary(all_asr_latency_ms),
            "keyword_audio_to_wall_latency_ms": (
                _stats_summary(kw_wall_latencies) if args.realtime else None
            ),
            "keyword_audio_to_detect_pos_ms": _stats_summary(kw_pos_lags),
            "schedule_drift_ms": drift_summary,
            "memory_rss_mb": {
                "before_model_load": round(rss_before_load / (1024 * 1024), 2),
                "start": round(rss_start / (1024 * 1024), 2),
                "end": round(rss_end / (1024 * 1024), 2),
                "min": min(rss_values_mb) if rss_values_mb else None,
                "max": max(rss_values_mb) if rss_values_mb else None,
                "delta_during_run": round((rss_end - rss_start) / (1024 * 1024), 2),
            },
        },
        "periodic_metrics": periodic_metrics,
        "partials": partials,
        "finals": finals,
        "keyword_hits": keyword_hits,
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # Always print compact final summary (even in --quiet mode)
    s = report["summary"]
    print(
        "\n=== VERIFY SUMMARY ===\n"
        f"WAV:        {wav_meta['path']} ({wav_duration_ms/1000:.3f}s, {wav_meta['original_sample_rate']}Hz/{wav_meta['original_channels']}ch)\n"
        f"Model:      {status.model_name} ({status.variant}), load={load_ms:.1f}ms, threads={settings.asr_num_threads}\n"
        f"Run:        audio={actual_audio_ms/1000:.3f}s ({s['loops_completed']:.2f} loops), "
        f"wall={wall_total_ms/1000:.3f}s, realtime={args.realtime}, "
        f"wall_rtf={s['overall_wall_rtf']}, compute_rtf={s['compute_rtf']}\n"
        f"Results:    partials={s['partials_count']}, finals={s['finals_count']} (flush={s['flush_finals_count']}), "
        f"hits={s['keyword_hits_count']} {hit_counts_by_word}\n"
        f"Latency:    decode_avg={s['decode_chunk_ms']['avg']}ms (p95={s['decode_chunk_ms']['p95']}ms, max={s['decode_chunk_ms']['max']}ms), "
        f"asr_avg={s['asr_latency_ms']['avg']}ms, flush={flush_ms}ms\n"
        f"Memory RSS: start={s['memory_rss_mb']['start']}MB -> end={s['memory_rss_mb']['end']}MB "
        f"(max={s['memory_rss_mb']['max']}MB, delta={s['memory_rss_mb']['delta_during_run']:+.2f}MB)"
        + (
            f"\nPacing:     drift_avg={drift_summary['avg']}ms, max_abs={drift_summary['max_abs']}ms, late(>20ms)={drift_summary['late_chunks_gt_20ms']}"
            if drift_summary is not None
            else ""
        )
        + (f"\nJSON Out:   {args.out.resolve()}" if args.out is not None else ""),
        flush=True,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        run_verification(args)
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

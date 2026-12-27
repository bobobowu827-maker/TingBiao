"""Portable session export: WAV with embedded RIFF cue/labl markers, JSON, TXT, SRT, ZIP."""

from __future__ import annotations

import json
import os
import uuid
import zipfile
from pathlib import Path
from typing import Any

from tingbiao.audio_utils import SAMPLE_RATE, WavCueMarker, write_wav_with_cue_markers
from tingbiao.db import Database
from tingbiao.feishu import format_audio_ms
from tingbiao.security import (
    PRIVATE_FILE_MODE,
    ensure_private_dir,
    ensure_within_dir,
    validate_safe_id,
    write_private_text,
)


def _format_srt_ts(ms: int) -> str:
    ms = max(0, int(ms))
    hours = ms // 3_600_000
    rem = ms % 3_600_000
    minutes = rem // 60_000
    rem %= 60_000
    seconds = rem // 1000
    millis = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def build_markers_json(detail: dict[str, Any]) -> dict[str, Any]:
    session = detail["session"]
    segments = detail["segments"]
    hits = detail["hits"]
    return {
        "schema_version": "tingbiao.export.v1",
        "input_breaks": [
            {key: item[key] for key in ("audio_ms", "interval_ms", "reason", "detected_at")}
            for item in detail.get("input_breaks", [])
        ],
        "session": {
            "id": session["id"],
            "source_type": session["source_type"],
            "source_label": session["source_label"],
            "source_url": session["source_url"],
            "room_id": session["room_id"],
            "status": session["status"],
            "duration_ms": session["duration_ms"],
            "started_at": session["started_at"],
            "ended_at": session["ended_at"],
            "sample_rate": SAMPLE_RATE,
        },
        "markers": [
            {
                "id": h["id"],
                "keyword": h["keyword_term"],
                "notify": h["notify"],
                "audio_ms": h["audio_ms"],
                "audio_time": format_audio_ms(h["audio_ms"]),
                "sample_offset": int(round(h["audio_ms"] * SAMPLE_RATE / 1000)),
                "matched_text": h["matched_text"],
                "snippet": h["snippet"],
                "cross_segment": h["cross_segment"],
                "start_segment_id": h["start_segment_id"],
                "end_segment_id": h["end_segment_id"],
            }
            for h in hits
        ],
        "segments": [
            {
                "id": seg["id"],
                "seq": seg["seq"],
                "start_ms": seg["start_ms"],
                "end_ms": seg["end_ms"],
                "start_time": format_audio_ms(seg["start_ms"]),
                "end_time": format_audio_ms(seg["end_ms"]),
                "text": seg["text"],
            }
            for seg in segments
        ],
    }


def build_transcript_txt(detail: dict[str, Any]) -> str:
    session = detail["session"]
    segments = detail["segments"]
    hits = detail["hits"]

    lines = [
        f"听标 · 直播听记导出",
        f"来源：{session['source_label']}",
        f"开始时间：{session['started_at']}",
        f"录音时长：{format_audio_ms(session['duration_ms'])}",
        f"命中总数：{len(hits)}",
    ]
    if session.get("source_url"):
        lines.append(f"原始链接：{session['source_url']}")
    if detail.get("input_breaks"):
        lines.extend(["", "=== 音频中断记录 ===", "等待时间按本机时钟估算，不能据此断定漏录时长。"])
        description = {"resumed": "重新收到音频", "reconnected": "直播流重连", "ended": "收听结束时仍未恢复"}
        for item in detail["input_breaks"]:
            lines.append(
                f"[{format_audio_ms(item['audio_ms'])}] {description[item['reason']]}，"
                f"等待约 {item['interval_ms'] / 1000:.1f} 秒"
            )
    lines.append("")
    lines.append("=== 关键词命中索引 ===")
    if not hits:
        lines.append("（无命中记录）")
    else:
        for idx, h in enumerate(hits, start=1):
            tag = "标记并通知" if h["notify"] else "仅标记"
            lines.append(
                f"{idx:02d}. [{format_audio_ms(h['audio_ms'])}] 【{h['keyword_term']}】({tag}) {h['snippet']}"
            )
    lines.append("")
    lines.append("=== 完整转写正文 ===")
    if not segments:
        lines.append("（无转写文本）")
    else:
        for seg in segments:
            lines.append(
                f"[{format_audio_ms(seg['start_ms'])} - {format_audio_ms(seg['end_ms'])}] {seg['text']}"
            )
    return "\n".join(lines) + "\n"


def build_transcript_srt(detail: dict[str, Any]) -> str:
    segments = detail["segments"]
    hits_by_seg: dict[int, list[str]] = {}
    for h in detail["hits"]:
        hits_by_seg.setdefault(int(h["start_segment_id"]), []).append(h["keyword_term"])

    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start_ms = int(seg["start_ms"])
        end_ms = max(start_ms + 300, int(seg["end_ms"]))
        kws = list(dict.fromkeys(hits_by_seg.get(int(seg["id"]), [])))
        prefix = f"[命中: {'/'.join(kws)}] " if kws else ""
        blocks.append(
            f"{idx}\n{_format_srt_ts(start_ms)} --> {_format_srt_ts(end_ms)}\n{prefix}{seg['text']}\n"
        )
    return "\n".join(blocks)


def export_session_file(
    db: Database,
    exports_dir: Path,
    session_id: str,
    fmt: str,
) -> tuple[Path, str, str]:
    """Generate an export artifact for a session.

    Supported formats:
    - wav  : WAV audio with embedded RIFF cue + LIST/adtl/labl keyword markers
    - json : Structured JSON with session metadata, markers, and timestamped segments
    - txt  : Human-readable transcript + hit index
    - srt  : Standard SRT subtitles
    - zip  : Complete portable bundle (marked WAV + JSON + TXT + SRT)

    Returns (file_path, media_type, download_filename).
    """
    validate_safe_id(session_id, "session_id")
    fmt = fmt.lower().strip()
    if fmt not in {"wav", "json", "txt", "srt", "zip"}:
        raise ValueError(f"不支持的导出格式: {fmt}")

    detail = db.get_session_detail(session_id)
    src_wav = db.get_session_audio_path(session_id)
    if src_wav.is_symlink():
        raise ValueError("非法录音文件路径")

    ensure_private_dir(exports_dir)
    raw_out_dir = exports_dir / session_id
    if raw_out_dir.is_symlink():
        raise ValueError("非法导出缓存目录")
    out_dir = ensure_within_dir(exports_dir, raw_out_dir)
    ensure_private_dir(out_dir)

    prefix = f"tingbiao_{session_id}"

    def _make_marked_wav() -> Path:
        wav_out = ensure_within_dir(exports_dir, out_dir / f"{prefix}_marked.wav")
        cue_markers = [
            WavCueMarker(
                cue_id=idx,
                sample_offset=int(round(int(h["audio_ms"]) * SAMPLE_RATE / 1000)),
                label=f"[{h['keyword_term']}] {h['snippet'][:60]}",
            )
            for idx, h in enumerate(detail["hits"], start=1)
        ]
        write_wav_with_cue_markers(src_wav, wav_out, cue_markers)
        return wav_out

    def _make_json() -> Path:
        p = ensure_within_dir(exports_dir, out_dir / f"{prefix}_markers.json")
        write_private_text(
            p, json.dumps(build_markers_json(detail), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return p

    def _make_txt() -> Path:
        p = ensure_within_dir(exports_dir, out_dir / f"{prefix}.txt")
        write_private_text(p, build_transcript_txt(detail), encoding="utf-8")
        return p

    def _make_srt() -> Path:
        p = ensure_within_dir(exports_dir, out_dir / f"{prefix}.srt")
        write_private_text(p, build_transcript_srt(detail), encoding="utf-8")
        return p

    if fmt == "wav":
        p = _make_marked_wav()
        return p, "audio/wav", p.name
    if fmt == "json":
        p = _make_json()
        return p, "application/json", p.name
    if fmt == "txt":
        p = _make_txt()
        return p, "text/plain; charset=utf-8", p.name
    if fmt == "srt":
        p = _make_srt()
        return p, "application/x-subrip; charset=utf-8", p.name

    # ZIP bundle with everything (written atomically with 0o600 permissions)
    json_p = _make_json()
    txt_p = _make_txt()
    srt_p = _make_srt()
    zip_p = ensure_within_dir(exports_dir, out_dir / f"{prefix}_bundle.zip")
    if zip_p.is_symlink():
        raise ValueError("非法导出压缩包路径")

    tmp_zip = out_dir / f".{zip_p.name}.{uuid.uuid4().hex[:8]}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(tmp_zip), flags, PRIVATE_FILE_MODE)
    try:
        try:
            os.fchmod(fd, PRIVATE_FILE_MODE)
        except OSError:
            pass
        with os.fdopen(fd, "wb") as tmp_fp:
            with zipfile.ZipFile(
                tmp_fp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
            ) as zf:
                if src_wav.is_file() and not src_wav.is_symlink() and src_wav.stat().st_size > 44:
                    wav_p = _make_marked_wav()
                    zf.write(wav_p, arcname=wav_p.name)
                zf.write(json_p, arcname=json_p.name)
                zf.write(txt_p, arcname=txt_p.name)
                zf.write(srt_p, arcname=srt_p.name)
            tmp_fp.flush()
        os.replace(tmp_zip, zip_p)
    except Exception:
        try:
            tmp_zip.unlink()
        except OSError:
            pass
        raise
    return zip_p, "application/zip", zip_p.name

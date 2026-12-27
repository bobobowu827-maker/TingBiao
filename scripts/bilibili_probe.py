#!/usr/bin/env python3
"""Standalone public Bilibili live room resolver & short audio-only capture verifier (E02)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import numpy as np

from tingbiao.asr_engine import StreamingASREngine
from tingbiao.audio_utils import compute_rms_and_dbfs
from tingbiao.bilibili import resolve_bilibili_room, spawn_ffmpeg_audio_stream, terminate_process_group
from tingbiao.config import load_settings


async def probe(room_input: str, capture_sec: float = 8.0, run_asr: bool = True) -> int:
    print(f"[bilibili_probe] 解析输入: {room_input}")
    info = await resolve_bilibili_room(room_input, fetch_stream=True)
    print(json.dumps(info.to_dict(include_stream_url=False), ensure_ascii=False, indent=2))

    if not info.playable or not info.stream_url:
        print(f"[bilibili_probe] 不可拉流: {info.status_text} -> {info.next_step}")
        return 2

    asr_proc = None
    if run_asr:
        eng = StreamingASREngine(load_settings())
        st = eng.load()
        if st.ready:
            asr_proc = eng.create_session_stream()

    print(f"[bilibili_probe] 启动 ffmpeg 仅音频解码，短时采样 {capture_sec:.1f}s（不保存无关数据）...")
    proc = await spawn_ffmpeg_audio_stream(info.stream_url)
    assert proc.stdout is not None
    total_bytes = 0
    max_meter = 0.0
    t0 = time.monotonic()
    finals_text: list[str] = []
    last_partial = ""

    try:
        while time.monotonic() - t0 < capture_sec:
            data = await asyncio.wait_for(proc.stdout.read(3200), timeout=10.0)
            if not data:
                break
            total_bytes += len(data)
            usable = len(data) - (len(data) % 2)
            if usable > 0:
                pcm = np.frombuffer(data[:usable], dtype="<i2")
                _rms, _db, meter = compute_rms_and_dbfs(pcm)
                max_meter = max(max_meter, meter)
                if asr_proc is not None:
                    partial, finals = asr_proc.accept_pcm_int16(pcm)
                    if partial:
                        last_partial = partial.text
                    for f in finals:
                        finals_text.append(f.text)
    finally:
        await terminate_process_group(proc)

    if asr_proc is not None:
        for f in asr_proc.flush_tail():
            finals_text.append(f.text)

    audio_sec = total_bytes / (16000 * 2)
    print(
        f"[bilibili_probe] 采样结束: 收到 {total_bytes} bytes ({audio_sec:.2f}s PCM), "
        f"峰值电平={max_meter:.2f}, ffmpeg returncode={proc.returncode}"
    )
    if finals_text:
        print(f"[bilibili_probe] 识别定稿: {' | '.join(finals_text)}")
    elif last_partial:
        print(f"[bilibili_probe] 识别增量: {last_partial}")
    return 0 if total_bytes >= 16000 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="B 站公开直播间解析与短时纯音频拉流验证")
    parser.add_argument("room", help="B 站房间号或公开链接（支持查询参数）")
    parser.add_argument("--sec", type=float, default=8.0, help="短时采样秒数（默认 8 秒）")
    parser.add_argument("--no-asr", action="store_true", help="跳过本地 ASR 识别")
    args = parser.parse_args()
    return asyncio.run(probe(args.room, capture_sec=args.sec, run_asr=not args.no_asr))


if __name__ == "__main__":
    raise SystemExit(main())

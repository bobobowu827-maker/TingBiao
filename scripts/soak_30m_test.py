#!/usr/bin/env python3
"""Standalone 30-minute real-time clock stability / soak test (E10).

Runs an isolated TingBiao server and streams real macOS Tingting Mandarin audio
continuously at 1.0x real-time wall-clock pace for `--duration-sec` (default 1800s = 30 min).
Monitors RSS memory, CPU, ASR RTF, queue depth, dropped chunks, ASR/Feishu latencies,
mid-run persistence, and final exported WAV RIFF cue marker integrity.

Usage:
    # Full 30-minute real-time soak test (default):
    .venv/bin/python scripts/soak_30m_test.py

    # Custom duration (e.g. 60 seconds quick smoke check):
    .venv/bin/python scripts/soak_30m_test.py --duration-sec 60
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import websockets

from scripts.realtime_ingest_test import DEFAULT_FIXTURE_WAV, MockFeishuServer, find_free_port, wait_server_ready
from tingbiao.audio_utils import parse_wav_cue_markers

PROJECT_ROOT = Path(__file__).resolve().parent.parent


async def run_soak_test(
    *,
    duration_sec: int,
    sample_interval_sec: int,
    wav_path: Path,
    work_dir: Path,
    report_dir: Path,
    port: int | None = None,
) -> dict[str, Any]:
    if not wav_path.is_file():
        raise FileNotFoundError(
            f"未找到普通话测试音频: {wav_path}。请先运行 `.venv/bin/python scripts/generate_test_audio.py`"
        )

    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2
        loop_pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").copy()

    # Add 3 seconds of clean silence between loops so utterances stay well-separated
    gap_pcm = np.zeros(sample_rate * 3, dtype="<i2")
    cycle_pcm = np.concatenate([loop_pcm, gap_pcm])

    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    isolated_data = work_dir / f"soak_data_{run_tag}"
    isolated_data.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    server_port = port or find_free_port()
    base_url = f"http://127.0.0.1:{server_port}"
    ws_base = f"ws://127.0.0.1:{server_port}"

    mock_secret = "tingbiao_soak_test_secret"
    mock_feishu = MockFeishuServer(secret=mock_secret)
    mock_feishu.start()

    env = os.environ.copy()
    env["TINGBIAO_DATA_DIR"] = str(isolated_data)
    env["TINGBIAO_PORT"] = str(server_port)
    env["TINGBIAO_TEST_WEBHOOK_ALLOWLIST"] = "127.0.0.1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tingbiao",
            "--port",
            str(server_port),
            "--data-dir",
            str(isolated_data),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    samples: list[dict[str, Any]] = []
    session_id = ""
    start_wall = time.monotonic()

    try:
        health = await wait_server_ready(base_url, timeout=30.0)
        if not health["asr"]["ready"]:
            raise RuntimeError(f"ASR 模型未就绪: {health['asr'].get('error')}")

        async with httpx.AsyncClient(base_url=base_url, timeout=15.0, trust_env=False) as client:
            await client.put(
                "/api/feishu/config",
                json={"webhook_url": mock_feishu.url, "secret": mock_secret, "cooldown_sec": 60},
            )
            for term, notify in [("发布会", True), ("价格", True), ("Pro", False), ("优惠码", True)]:
                await client.post("/api/keywords", json={"term": term, "notify": notify})

            sr = await client.post("/api/sessions/tab/start", json={"source_label": f"持续压测 ({duration_sec}s)"})
            sr.raise_for_status()
            session_id = sr.json()["session"]["id"]

            print(
                f"[soak] 启动压测 session={session_id} port={server_port} duration={duration_sec}s "
                f"data_dir={isolated_data}",
                flush=True,
            )

            chunk_samples = int(sample_rate * 0.1)  # 100ms
            start_wall = time.monotonic()
            next_sample_wall = start_wall + sample_interval_sec
            cursor = 0
            chunks_sent = 0
            mid_refresh_ok = True

            async with websockets.connect(
                f"{ws_base}/ws/tab-audio?session_id={session_id}&sample_rate={sample_rate}&fmt=int16",
                additional_headers={"Origin": base_url},
            ) as audio_ws:
                total_chunks = int(duration_sec * 10)
                for _ in range(total_chunks):
                    end = cursor + chunk_samples
                    if end <= len(cycle_pcm):
                        chunk = cycle_pcm[cursor:end]
                        cursor = end % len(cycle_pcm)
                    else:
                        part1 = cycle_pcm[cursor:]
                        rem = chunk_samples - len(part1)
                        part2 = cycle_pcm[:rem]
                        chunk = np.concatenate([part1, part2])
                        cursor = rem

                    await audio_ws.send(chunk.tobytes())
                    chunks_sent += 1

                    now = time.monotonic()
                    if now >= next_sample_wall:
                        m = (await client.get("/api/metrics")).json()
                        sess_now = (await client.get(f"/api/sessions/{session_id}")).json()
                        if sess_now["session"]["id"] != session_id:
                            mid_refresh_ok = False
                        elapsed_s = round(now - start_wall, 1)
                        snap = {
                            "elapsed_sec": elapsed_s,
                            "rss_mb": m["rss_mb"],
                            "cpu_percent": m["cpu_percent"],
                            "audio_duration_ms": m["audio_duration_ms"],
                            "queue_depth": m["queue_depth"],
                            "dropped_chunks": m["dropped_chunks"],
                            "asr_rtf": m["asr_rtf"],
                            "asr_latency_p50_ms": m["asr_latency_p50_ms"],
                            "asr_latency_p95_ms": m["asr_latency_p95_ms"],
                            "asr_latency_max_ms": m["asr_latency_max_ms"],
                            "segments_persisted": len(sess_now["segments"]),
                            "hits_persisted": len(sess_now["hits"]),
                            "feishu_received": len(mock_feishu.received),
                        }
                        samples.append(snap)
                        print(
                            f"  [t={elapsed_s:6.1f}s] RSS={snap['rss_mb']:6.1f}MB "
                            f"RTF={snap['asr_rtf']:.4f} q={snap['queue_depth']} drop={snap['dropped_chunks']} "
                            f"segs={snap['segments_persisted']} hits={snap['hits_persisted']} "
                            f"p95={snap['asr_latency_p95_ms']}ms",
                            flush=True,
                        )
                        next_sample_wall = now + sample_interval_sec

                    target_wall = start_wall + chunks_sent * 0.1
                    sleep_for = target_wall - time.monotonic()
                    if sleep_for > 0:
                        await asyncio.sleep(sleep_for)

                await audio_ws.send(json.dumps({"type": "stop", "reason": "持续压测正常完成"}))

            await asyncio.sleep(2.0)
            final_detail = (await client.get(f"/api/sessions/{session_id}")).json()
            final_metrics = (await client.get("/api/metrics")).json()

            # Export and independently verify WAV + cue markers
            er = await client.get(f"/api/sessions/{session_id}/export/wav")
            er.raise_for_status()
            exported_wav = isolated_data / f"soak_export_{session_id}.wav"
            exported_wav.write_bytes(er.content)
            sr_out, wav_dur_ms, cue_markers = parse_wav_cue_markers(exported_wav)

    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        mock_feishu.stop()

    wall_elapsed_sec = round(time.monotonic() - start_wall, 2)
    rss_values = [s["rss_mb"] for s in samples] or [final_metrics["rss_mb"]]
    rss_start = rss_values[0]
    rss_end = rss_values[-1]
    rss_max = max(rss_values)
    rss_growth_mb = round(rss_end - rss_start, 2)
    max_queue = max((s["queue_depth"] for s in samples), default=0)
    total_dropped = final_metrics["dropped_chunks"]
    duration_error_ms = abs(wav_dur_ms - duration_sec * 1000)

    passed = (
        final_detail["session"]["status"] == "completed"
        and mid_refresh_ok
        and duration_error_ms <= 3000
        and len(final_detail["segments"]) >= max(2, duration_sec // 20)
        and len(final_detail["hits"]) >= max(2, duration_sec // 20)
        and len(cue_markers) == len(final_detail["hits"])
        and total_dropped == 0
        and max_queue < 40
        and rss_growth_mb < 300.0
    )

    report = {
        "run_tag": run_tag,
        "pass": passed,
        "target_duration_sec": duration_sec,
        "actual_wall_sec": wall_elapsed_sec,
        "session_id": session_id,
        "isolated_data_dir": str(isolated_data),
        "session_status": final_detail["session"]["status"],
        "recorded_duration_ms": final_detail["session"]["duration_ms"],
        "exported_wav_duration_ms": wav_dur_ms,
        "exported_wav_sample_rate": sr_out,
        "exported_wav_cue_markers": len(cue_markers),
        "segments_count": len(final_detail["segments"]),
        "hits_count": len(final_detail["hits"]),
        "feishu_mock_received": len(mock_feishu.received),
        "rss_start_mb": rss_start,
        "rss_end_mb": rss_end,
        "rss_max_mb": rss_max,
        "rss_growth_mb": rss_growth_mb,
        "max_queue_depth": max_queue,
        "dropped_chunks": total_dropped,
        "final_asr_rtf": final_metrics["asr_rtf"],
        "final_p95_latency_ms": final_metrics["asr_latency_p95_ms"],
        "samples": samples,
    }

    json_path = report_dir / f"soak_report_{run_tag}.json"
    md_path = report_dir / f"soak_report_{run_tag}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# 听标持续稳定性压测报告（{duration_sec}s）",
        "",
        f"- 结论：**{'PASS' if passed else 'FAIL'}**",
        f"- 目标时长：{duration_sec}s | 实际墙钟：{wall_elapsed_sec}s",
        f"- 录音与导出 WAV 时长：{wav_dur_ms/1000:.2f}s（采样率 {sr_out}Hz，内嵌标记 {len(cue_markers)} 个）",
        f"- 累计转写定稿：{len(final_detail['segments'])} 段 | 关键词命中：{len(final_detail['hits'])} 次 | 飞书替身收到：{len(mock_feishu.received)} 条",
        f"- 内存 RSS：起始 {rss_start} MB -> 结束 {rss_end} MB（峰值 {rss_max} MB，净增 {rss_growth_mb:+.2f} MB）",
        f"- 实时因子 RTF：{final_metrics['asr_rtf']} | 队列峰值：{max_queue} | 丢包：{total_dropped}",
        f"- 隔离数据目录：`{isolated_data}`",
        "",
        "## 周期采样记录",
        "| 经过时间(s) | RSS(MB) | RTF | 队列深度 | 丢包 | 落盘段数 | 命中数 | P95延迟(ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in samples:
        md_lines.append(
            f"| {s['elapsed_sec']} | {s['rss_mb']} | {s['asr_rtf']} | {s['queue_depth']} | "
            f"{s['dropped_chunks']} | {s['segments_persisted']} | {s['hits_persisted']} | {s['asr_latency_p95_ms']} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\n[soak] 完成: {'PASS' if passed else 'FAIL'}")
    print(f"  报告 JSON: {json_path}")
    print(f"  报告 MD  : {md_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="听标 30 分钟实时稳定性压测入口 (E10)")
    parser.add_argument("--duration-sec", type=int, default=1800, help="压测时长（秒），默认 1800（30 分钟）")
    parser.add_argument("--sample-interval", type=int, default=30, help="资源采样周期（秒），默认 30")
    parser.add_argument("--wav", type=Path, default=DEFAULT_FIXTURE_WAV, help="循环灌入的普通话音频夹具")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=PROJECT_ROOT / "test_artifacts" / "soak_runs",
        help="隔离运行目录（不污染正式 ./data）",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=PROJECT_ROOT / "test_artifacts" / "reports",
        help="压测报告输出目录",
    )
    parser.add_argument("--port", type=int, default=None, help="指定监听端口（默认自动分配空闲回环端口）")
    args = parser.parse_args()

    rep = asyncio.run(
        run_soak_test(
            duration_sec=args.duration_sec,
            sample_interval_sec=args.sample_interval,
            wav_path=args.wav.resolve(),
            work_dir=args.work_dir.resolve(),
            report_dir=args.report_dir.resolve(),
            port=args.port,
        )
    )
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

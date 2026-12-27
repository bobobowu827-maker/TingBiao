#!/usr/bin/env python3
"""End-to-end 1.0x real-time Mandarin audio ingest verification script.

Exercises the FULL production TingBiao server (FastAPI + WebSocket + StreamingWavWriter +
sherpa-onnx ASR + CrossSegmentMatcher + FeishuNotifier + Exporter) against an isolated
data directory and a local mock Feishu webhook server (zero external notifications).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import websockets

from tingbiao.audio_utils import parse_wav_cue_markers
from tingbiao.feishu import compute_feishu_sign

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURE_WAV = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.wav"
DEFAULT_FIXTURE_JSON = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.json"


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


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
                with parent._lock:
                    parent.received.append(
                        {
                            "path": self.path,
                            "received_mono": recv_mono,
                            "sign_ok": sign_ok,
                            "body": body,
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

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


async def wait_server_ready(base_url: str, timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        while time.monotonic() < deadline:
            try:
                r = await client.get(f"{base_url}/api/health")
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
            await asyncio.sleep(0.3)
    raise RuntimeError("听标服务启动超时")


async def run_realtime_ingest(
    *,
    wav_path: Path,
    manifest_path: Path | None,
    report_dir: Path,
    speed: float = 1.0,
) -> dict[str, Any]:
    if not wav_path.is_file():
        raise FileNotFoundError(
            f"未找到实测音频夹具: {wav_path}。请先运行 `.venv/bin/python scripts/generate_test_audio.py`"
        )

    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path and manifest_path.is_file()
        else None
    )

    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2
        pcm_bytes = wf.readframes(wf.getnframes())
    pcm_int16 = np.frombuffer(pcm_bytes, dtype="<i2")
    total_audio_sec = len(pcm_int16) / sample_rate

    mock_secret = "tingbiao_local_test_secret_v1"
    mock_feishu = MockFeishuServer(secret=mock_secret)
    mock_feishu.start()

    server_port = find_free_port()
    base_url = f"http://127.0.0.1:{server_port}"
    ws_base = f"ws://127.0.0.1:{server_port}"

    with tempfile.TemporaryDirectory(prefix="tingbiao_realtime_test_") as tmp_data:
        env = os.environ.copy()
        env["TINGBIAO_DATA_DIR"] = tmp_data
        env["TINGBIAO_PORT"] = str(server_port)
        env["TINGBIAO_TEST_WEBHOOK_ALLOWLIST"] = "127.0.0.1"
        # Ensure localhost requests bypass any user proxy
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"

        server_proc = subprocess.Popen(
            [sys.executable, "-m", "tingbiao", "--port", str(server_port), "--data-dir", tmp_data, "--log-level", "warning"],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        try:
            health = await wait_server_ready(base_url, timeout=30.0)
            if not health["asr"]["ready"]:
                raise RuntimeError(f"ASR 模型未就绪: {health['asr'].get('error')}")

            async with httpx.AsyncClient(base_url=base_url, timeout=15.0, trust_env=False) as client:
                # 1. Configure local mock Feishu webhook (cooldown=60s)
                r = await client.put(
                    "/api/feishu/config",
                    json={
                        "webhook_url": mock_feishu.url,
                        "secret": mock_secret,
                        "cooldown_sec": 60,
                    },
                )
                r.raise_for_status()
                assert mock_secret not in json.dumps(r.json()), "API 不得回显密钥"
                assert mock_feishu.url not in json.dumps(r.json()), "API 不得回显完整 Webhook 地址"

                # 2. Add keywords: alert-enabled + silent
                kw_specs = [
                    ("发布会", True),
                    ("价格", True),
                    ("Pro", False),
                    ("人工智能", False),
                    ("优惠码", True),
                ]
                for term, notify in kw_specs:
                    kr = await client.post("/api/keywords", json={"term": term, "notify": notify})
                    kr.raise_for_status()

                # 3. Start tab audio session
                sr = await client.post("/api/sessions/tab/start", json={"source_label": "Tingting 实时普通话实测"})
                sr.raise_for_status()
                session_id = sr.json()["session"]["id"]

                # 4. Subscribe to /ws/events in parallel to measure live partial & final wall latencies
                first_partial_event: dict[str, Any] | None = None
                partial_count = 0
                stream_start_mono = 0.0
                events_seen: list[dict[str, Any]] = []

                async def listen_events(stop_ev: asyncio.Event):
                    nonlocal first_partial_event, partial_count
                    async with websockets.connect(
                        f"{ws_base}/ws/events",
                        additional_headers={"Origin": base_url},
                    ) as ev_ws:
                        while not stop_ev.is_set():
                            try:
                                raw_msg = await asyncio.wait_for(ev_ws.recv(), timeout=0.5)
                            except asyncio.TimeoutError:
                                continue
                            except websockets.ConnectionClosed:
                                break
                            msg = json.loads(raw_msg)
                            mtype = msg.get("type")
                            if mtype == "partial":
                                partial_count += 1
                                if first_partial_event is None and stream_start_mono > 0:
                                    first_partial_event = {
                                        "wall_since_start_ms": int(round((time.monotonic() - stream_start_mono) * 1000)),
                                        "text": msg["data"]["text"],
                                        "start_ms": msg["data"]["start_ms"],
                                        "end_ms": msg["data"]["end_ms"],
                                    }
                            elif mtype in {"segment", "notification", "session_finished"}:
                                events_seen.append({"t_ms": int(round((time.monotonic() - stream_start_mono) * 1000)), **msg})

                stop_ev = asyncio.Event()
                ev_task = asyncio.create_task(listen_events(stop_ev))
                await asyncio.sleep(0.2)

                # 5. Stream audio at real-time 1.0x speed (100ms chunks)
                chunk_samples = int(sample_rate * 0.1)  # 100ms
                print(
                    f"[realtime_ingest] 开始以 {speed:.1f}x 实时速度灌入 {total_audio_sec:.2f}s 婷婷普通话音频 "
                    f"(session={session_id})...",
                    flush=True,
                )
                stream_start_mono = time.monotonic()
                async with websockets.connect(
                    f"{ws_base}/ws/tab-audio?session_id={session_id}&sample_rate={sample_rate}&fmt=int16",
                    additional_headers={"Origin": base_url},
                ) as audio_ws:
                    chunk_idx = 0
                    for pos in range(0, len(pcm_int16), chunk_samples):
                        chunk = pcm_int16[pos : pos + chunk_samples]
                        await audio_ws.send(chunk.tobytes())
                        chunk_idx += 1
                        target_wall = stream_start_mono + (chunk_idx * 0.1) / speed
                        sleep_for = target_wall - time.monotonic()
                        if sleep_for > 0:
                            await asyncio.sleep(sleep_for)
                    await audio_ws.send(json.dumps({"type": "stop", "reason": "实测音频播放完毕"}))

                # Wait briefly for finalization & Feishu delivery queue to finish
                await asyncio.sleep(1.5)
                stop_ev.set()
                try:
                    await asyncio.wait_for(ev_task, timeout=2.0)
                except asyncio.TimeoutError:
                    ev_task.cancel()

                detail = (await client.get(f"/api/sessions/{session_id}")).json()
                metrics = (await client.get("/api/metrics")).json()

                # 6. Verify portable exports (WAV with RIFF cue markers, JSON, TXT, SRT, ZIP)
                export_checks: dict[str, Any] = {}
                for fmt in ("wav", "json", "txt", "srt", "zip"):
                    er = await client.get(f"/api/sessions/{session_id}/export/{fmt}")
                    er.raise_for_status()
                    out_p = Path(tmp_data) / f"verify_{fmt}.{fmt}"
                    out_p.write_bytes(er.content)
                    export_checks[fmt] = {"bytes": len(er.content)}
                    if fmt == "wav":
                        sr_out, dur_out, markers = parse_wav_cue_markers(out_p)
                        export_checks["wav"]["sample_rate"] = sr_out
                        export_checks["wav"]["duration_ms"] = dur_out
                        export_checks["wav"]["embedded_marker_count"] = len(markers)
                        export_checks["wav"]["markers"] = [
                            {"id": m.cue_id, "ms": int(round(m.sample_offset * 1000 / sr_out)), "label": m.label}
                            for m in markers
                        ]

        finally:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()
            mock_feishu.stop()

    # Analyze accuracy against manifest ground truth
    speech_start_ms = 0
    silence_windows: list[tuple[int, int]] = []
    if manifest:
        for item in manifest["items"]:
            if item["type"] == "speech" and speech_start_ms == 0:
                speech_start_ms = item["start_ms"]
            if item["type"] == "silence" and item["duration_ms"] >= 5000:
                silence_windows.append((item["start_ms"], item["end_ms"]))

    first_partial_from_speech_ms = None
    if first_partial_event is not None:
        first_partial_from_speech_ms = max(
            0, first_partial_event["wall_since_start_ms"] - int(round(speech_start_ms / speed))
        )

    # Check zero hallucinations strictly inside long silence window
    silence_hallucinations = []
    for seg in detail["segments"]:
        for s_start, s_end in silence_windows:
            if seg["start_ms"] >= s_start + 500 and seg["end_ms"] <= s_end - 500:
                silence_hallucinations.append(seg)

    hit_terms = [h["keyword_term"] for h in detail["hits"]]
    notifs = detail["notifications"]
    sent_notifs = [n for n in notifs if n["status"] == "sent"]
    cooled_notifs = [n for n in notifs if n["status"] == "cooled_down"]
    all_signs_valid = all(r["sign_ok"] for r in mock_feishu.received)
    max_delivery_ms = max((n["delivery_latency_ms"] or 0) for n in sent_notifs) if sent_notifs else None

    report = {
        "speed": speed,
        "input_wav": str(wav_path),
        "input_duration_ms": int(round(total_audio_sec * 1000)),
        "recorded_duration_ms": detail["session"]["duration_ms"],
        "status": detail["session"]["status"],
        "first_partial_event": first_partial_event,
        "first_partial_from_speech_ms": first_partial_from_speech_ms,
        "partial_update_count": partial_count,
        "segment_count": len(detail["segments"]),
        "segments": detail["segments"],
        "silence_hallucinations": silence_hallucinations,
        "hit_count": len(detail["hits"]),
        "hit_terms": hit_terms,
        "hits": detail["hits"],
        "notifications_total": len(notifs),
        "notifications_sent": len(sent_notifs),
        "notifications_cooled_down": len(cooled_notifs),
        "mock_feishu_received_count": len(mock_feishu.received),
        "mock_feishu_all_hmac_valid": all_signs_valid,
        "max_feishu_delivery_ms": max_delivery_ms,
        "export_checks": export_checks,
        "metrics_end": metrics,
        "pass": (
            detail["session"]["status"] == "completed"
            and len(detail["segments"]) >= 4
            and len(silence_hallucinations) == 0
            and len(set(hit_terms)) >= 4
            and all_signs_valid
            and len(sent_notifs) >= 2
            and len(cooled_notifs) >= 1
            and export_checks["wav"]["embedded_marker_count"] == len(detail["hits"])
        ),
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "realtime_ingest_report.json"
    md_path = report_dir / "realtime_ingest_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# 听标真实普通话 1.0x 实时灌入验证报告",
        "",
        f"- 判定结果：**{'PASS' if report['pass'] else 'FAIL'}**",
        f"- 输入音频：`{wav_path}`（{total_audio_sec:.2f}s，灌入速度 {speed:.1f}x）",
        f"- 录音落盘时长：{detail['session']['duration_ms'] / 1000:.2f}s",
        f"- 首个增量字幕延迟（距说话开始）：**{first_partial_from_speech_ms} ms**（增量更新次数：{partial_count}）",
        f"- 定稿句数：{len(detail['segments'])}（长静音幻觉数：{len(silence_hallucinations)}）",
        f"- 关键词命中：{len(detail['hits'])} 次（命中词：{', '.join(hit_terms)}）",
        f"- 飞书本地替身投递：{len(sent_notifs)} 条成功 / {len(cooled_notifs)} 条冷却拦截 / HMAC 验签全通过={all_signs_valid} / 最大投递耗时={max_delivery_ms} ms",
        f"- 导出 WAV 内嵌 RIFF Cue 标记数：{export_checks['wav']['embedded_marker_count']} / 时长 {export_checks['wav']['duration_ms'] / 1000:.2f}s",
        "",
        "## 定稿转写明细",
    ]
    for s in detail["segments"]:
        md_lines.append(
            f"- `[{s['start_ms']/1000:05.2f}s - {s['end_ms']/1000:05.2f}s]` ({s['reason']}, asr={s['asr_latency_ms']}ms): {s['text']}"
        )
    md_lines.append("")
    md_lines.append("## 关键词命中明细")
    for h in detail["hits"]:
        tag = "标记并通知" if h["notify"] else "仅标记"
        md_lines.append(f"- `[{h['audio_ms']/1000:05.2f}s]` **{h['keyword_term']}** ({tag}) -> `{h['matched_text']}`")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\n[realtime_ingest] 结果: {'PASS' if report['pass'] else 'FAIL'}")
    print(f"  首行可见延迟(距开讲): {first_partial_from_speech_ms} ms")
    print(f"  定稿句数: {len(detail['segments'])} | 静音幻觉: {len(silence_hallucinations)}")
    print(f"  命中次数: {len(detail['hits'])} ({', '.join(hit_terms)})")
    print(f"  飞书替身: sent={len(sent_notifs)}, cooled={len(cooled_notifs)}, hmac_ok={all_signs_valid}, max_delivery_ms={max_delivery_ms}")
    print(f"  WAV内嵌标记: {export_checks['wav']['embedded_marker_count']} 个")
    print(f"  报告已保存: {md_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="听标真实普通话实时灌入端到端验证")
    parser.add_argument("--wav", type=Path, default=DEFAULT_FIXTURE_WAV, help="16kHz 单声道测试音频")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_FIXTURE_JSON, help="音频标注清单 JSON")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=PROJECT_ROOT / "test_artifacts" / "reports",
        help="报告输出目录",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="灌入倍速（默认 1.0 实时）")
    args = parser.parse_args()

    report = asyncio.run(
        run_realtime_ingest(
            wav_path=args.wav.resolve(),
            manifest_path=args.manifest.resolve() if args.manifest else None,
            report_dir=args.report_dir.resolve(),
            speed=args.speed,
        )
    )
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

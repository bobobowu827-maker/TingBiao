#!/usr/bin/env python3
"""Repeatable ASR-only runtime memory regression check for TingBiao (听标).

Reuses `scripts/verify_audio.py` inside a fresh isolated child process to feed
`test_artifacts/fixtures/tingting_fixture.wav` repeatedly in accelerated mode
(ASR only, no keyword matching, no server, no writes to formal `data/`).

After an initial warmup window (default 50s audio, >1 full fixture loop), it
measures RSS growth across the remaining window (default 600s = 10 min, total
650s audio) and exits non-zero if RSS growth exceeds the configured limit
(default 50.0 MB).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VERIFY_AUDIO_SCRIPT = PROJECT_ROOT / "scripts" / "verify_audio.py"
DEFAULT_FIXTURE_WAV = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.wav"

DEFAULT_DURATION_SEC = 650.0
DEFAULT_WARMUP_SEC = 50.0
DEFAULT_STATS_INTERVAL_SEC = 10.0
DEFAULT_MAX_RSS_GROWTH_MB = 50.0


def _installed_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _assert_not_formal_data_dir(out_path: Path) -> None:
    resolved_out = out_path.resolve()
    formal_data_dir = (PROJECT_ROOT / "data").resolve()
    if resolved_out == formal_data_dir or formal_data_dir in resolved_out.parents:
        raise ValueError(
            f"禁止将内存回归输出写入正式数据目录 ({formal_data_dir})，请改用 /tmp 或 test_artifacts 等目录。"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="听标 (TingBiao) 轻量级 ASR 运行时内存回归检测（隔离进程，默认加速跑 650s 音频）",
    )
    parser.add_argument(
        "--wav",
        type=Path,
        default=DEFAULT_FIXTURE_WAV,
        help=f"待循环喂入的测试 WAV（默认: {DEFAULT_FIXTURE_WAV.relative_to(PROJECT_ROOT)}）",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_SEC,
        metavar="SEC",
        help=f"加速模式总喂入音频时长（秒，默认 {DEFAULT_DURATION_SEC:g}）",
    )
    parser.add_argument(
        "--warmup-sec",
        type=float,
        default=DEFAULT_WARMUP_SEC,
        metavar="SEC",
        help=f"预热音频时长（秒，默认 {DEFAULT_WARMUP_SEC:g}；预热结束后开始统计 RSS 增长）",
    )
    parser.add_argument(
        "--stats-interval",
        type=float,
        default=DEFAULT_STATS_INTERVAL_SEC,
        metavar="SEC",
        help=f"音频时间采样间隔（秒，默认 {DEFAULT_STATS_INTERVAL_SEC:g}）",
    )
    parser.add_argument(
        "--max-rss-growth-mb",
        type=float,
        default=DEFAULT_MAX_RSS_GROWTH_MB,
        metavar="MB",
        help=f"预热后允许的最大 RSS 增长上限（MB，默认 {DEFAULT_MAX_RSS_GROWTH_MB:g}）",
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
        help="覆盖模型精度（默认遵循 tingbiao.config 的 fp32）",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="覆盖 ASR 推理线程数（默认遵循 tingbiao.config）",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="JSON_PATH",
        help="可选：保存结构化内存回归结果 JSON（不得指向正式 data/ 目录）",
    )
    return parser.parse_args(argv)


def _bytes_to_mb(num_bytes: int) -> float:
    return num_bytes / (1024.0 * 1024.0)


def evaluate_memory_report(
    report: dict[str, Any],
    *,
    warmup_sec: float,
    max_rss_growth_mb: float,
) -> dict[str, Any]:
    periodic_metrics: list[dict[str, Any]] = report.get("periodic_metrics") or []
    if len(periodic_metrics) < 2:
        raise RuntimeError("verify_audio 采样点不足，无法评估预热后 RSS 增长。")

    warmup_ms = int(round(warmup_sec * 1000.0))
    post_warmup = [m for m in periodic_metrics if int(m.get("audio_pos_ms", 0)) >= warmup_ms]
    if len(post_warmup) < 2:
        raise RuntimeError(
            f"预热时间 ({warmup_sec:g}s) 之后采样点不足（仅 {len(post_warmup)} 个），"
            "请增大 --duration 或减小 --warmup-sec / --stats-interval。"
        )

    warmup_sample = post_warmup[0]
    end_sample = post_warmup[-1]

    warmup_rss_mb = _bytes_to_mb(int(warmup_sample["rss_bytes"]))
    end_rss_mb = _bytes_to_mb(int(end_sample["rss_bytes"]))
    peak_sample = max(post_warmup, key=lambda m: int(m["rss_bytes"]))
    peak_rss_mb = _bytes_to_mb(int(peak_sample["rss_bytes"]))

    delta_end_mb = end_rss_mb - warmup_rss_mb
    delta_peak_mb = peak_rss_mb - warmup_rss_mb

    warmup_audio_sec = int(warmup_sample["audio_pos_ms"]) / 1000.0
    end_audio_sec = int(end_sample["audio_pos_ms"]) / 1000.0
    observed_audio_sec = max(0.0, end_audio_sec - warmup_audio_sec)
    rate_mb_per_10min = (
        (delta_end_mb / observed_audio_sec) * 600.0 if observed_audio_sec > 0 else 0.0
    )

    summary = report.get("summary") or {}
    config = report.get("config") or {}
    finals_count = int(summary.get("finals_count", 0))

    failure_reasons: list[str] = []
    if finals_count <= 0:
        failure_reasons.append("ASR 未产出任何有效转写分段 (finals_count == 0)")
    if delta_end_mb > max_rss_growth_mb:
        failure_reasons.append(
            f"预热后末值 RSS 增长 {delta_end_mb:+.2f} MB 超过上限 {max_rss_growth_mb:.2f} MB"
        )
    if delta_peak_mb > max_rss_growth_mb:
        failure_reasons.append(
            f"预热后峰值 RSS 增长 {delta_peak_mb:+.2f} MB 超过上限 {max_rss_growth_mb:.2f} MB"
        )

    return {
        "passed": len(failure_reasons) == 0,
        "failure_reasons": failure_reasons,
        "packages": {
            "sherpa-onnx": _installed_version("sherpa-onnx"),
            "sherpa-onnx-core": _installed_version("sherpa-onnx-core"),
        },
        "model": {
            "name": config.get("model_name"),
            "variant": config.get("model_variant"),
            "threads": config.get("asr_num_threads"),
            "load_ms": summary.get("model_load_ms"),
        },
        "audio": {
            "wav": config.get("wav"),
            "actual_audio_sec": round(int(summary.get("actual_audio_ms", 0)) / 1000.0, 2),
            "warmup_audio_sec": round(warmup_audio_sec, 2),
            "observed_audio_sec": round(observed_audio_sec, 2),
            "loops_completed": summary.get("loops_completed"),
            "wall_total_sec": round(float(summary.get("wall_total_ms", 0.0)) / 1000.0, 2),
            "compute_rtf": summary.get("compute_rtf"),
            "finals_count": finals_count,
            "partials_count": int(summary.get("partials_count", 0)),
        },
        "memory_mb": {
            "before_model_load": (summary.get("memory_rss_mb") or {}).get("before_model_load"),
            "start": (summary.get("memory_rss_mb") or {}).get("start"),
            "warmup": round(warmup_rss_mb, 2),
            "end": round(end_rss_mb, 2),
            "peak_after_warmup": round(peak_rss_mb, 2),
            "peak_audio_sec": round(int(peak_sample["audio_pos_ms"]) / 1000.0, 2),
            "delta_end": round(delta_end_mb, 2),
            "delta_peak": round(delta_peak_mb, 2),
            "rate_per_10min": round(rate_mb_per_10min, 2),
            "max_allowed_growth": round(max_rss_growth_mb, 2),
        },
        "samples": [
            {
                "audio_sec": round(int(m["audio_pos_ms"]) / 1000.0, 2),
                "wall_sec": round(float(m["wall_ms"]) / 1000.0, 2),
                "rss_mb": round(_bytes_to_mb(int(m["rss_bytes"])), 2),
                "trigger": m.get("trigger"),
            }
            for m in periodic_metrics
        ],
    }


def run_check(args: argparse.Namespace) -> int:
    if args.duration <= 0:
        raise ValueError("--duration 必须大于 0")
    if args.warmup_sec < 0 or args.warmup_sec >= args.duration:
        raise ValueError("--warmup-sec 必须 >= 0 且小于 --duration")
    if args.stats_interval <= 0:
        raise ValueError("--stats-interval 必须大于 0")
    if args.max_rss_growth_mb <= 0:
        raise ValueError("--max-rss-growth-mb 必须大于 0")
    if args.out is not None:
        _assert_not_formal_data_dir(args.out)

    wav_path = args.wav if args.wav.is_absolute() else (PROJECT_ROOT / args.wav)
    if not wav_path.is_file():
        print(
            f"[ERROR] 未找到测试音频样本: {wav_path}\n"
            "请先生成默认普通话测试夹具后再运行本回归检测：\n"
            "  .venv/bin/python scripts/generate_test_audio.py",
            file=sys.stderr,
        )
        return 2

    if not VERIFY_AUDIO_SCRIPT.is_file():
        raise FileNotFoundError(f"未找到复用脚本: {VERIFY_AUDIO_SCRIPT}")

    with tempfile.TemporaryDirectory(prefix="tingbiao_asr_mem_") as tmp_dir:
        tmp_report_path = Path(tmp_dir) / "verify_report.json"
        cmd = [
            sys.executable,
            str(VERIFY_AUDIO_SCRIPT),
            str(wav_path),
            "--duration",
            str(args.duration),
            "--stats-interval",
            str(args.stats_interval),
            "--quiet",
            "--out",
            str(tmp_report_path),
        ]
        if args.models_dir is not None:
            cmd.extend(["--models-dir", str(args.models_dir)])
        if args.precision is not None:
            cmd.extend(["--precision", args.precision])
        if args.threads is not None:
            cmd.extend(["--threads", str(args.threads)])

        print(
            f"[ASR-MEM] Launching isolated ASR-only run: wav={wav_path.name} "
            f"duration={args.duration:g}s warmup={args.warmup_sec:g}s "
            f"limit={args.max_rss_growth_mb:g}MB",
            flush=True,
        )
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print(
                f"[ERROR] 隔离 ASR 子进程执行失败 (exit={proc.returncode}):",
                file=sys.stderr,
            )
            if proc.stdout.strip():
                print(proc.stdout.strip(), file=sys.stderr)
            if proc.stderr.strip():
                print(proc.stderr.strip(), file=sys.stderr)
            return proc.returncode or 1

        if not tmp_report_path.is_file():
            raise RuntimeError("隔离 ASR 子进程未输出统计报告文件。")

        report = json.loads(tmp_report_path.read_text(encoding="utf-8"))

    result = evaluate_memory_report(
        report,
        warmup_sec=args.warmup_sec,
        max_rss_growth_mb=args.max_rss_growth_mb,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    pkg = result["packages"]
    mdl = result["model"]
    aud = result["audio"]
    mem = result["memory_mb"]
    verdict = "PASS" if result["passed"] else "FAIL"

    print(
        "\n=== ASR MEMORY REGRESSION SUMMARY ===\n"
        f"Status:     {verdict}\n"
        f"Packages:   sherpa-onnx=={pkg['sherpa-onnx']}, sherpa-onnx-core=={pkg['sherpa-onnx-core']}\n"
        f"Model:      {mdl['name']} ({mdl['variant']}), threads={mdl['threads']}, load={mdl['load_ms']}ms\n"
        f"Audio:      total={aud['actual_audio_sec']}s ({aud['loops_completed']} loops), "
        f"warmup={aud['warmup_audio_sec']}s, observed={aud['observed_audio_sec']}s\n"
        f"Perf:       wall={aud['wall_total_sec']}s, compute_rtf={aud['compute_rtf']}, "
        f"finals={aud['finals_count']}, partials={aud['partials_count']}\n"
        f"RSS (MB):   before_load={mem['before_model_load']} -> start={mem['start']} -> "
        f"warmup={mem['warmup']} -> end={mem['end']} (peak={mem['peak_after_warmup']} @ {mem['peak_audio_sec']}s)\n"
        f"Growth:     end_delta={mem['delta_end']:+.2f}MB, peak_delta={mem['delta_peak']:+.2f}MB, "
        f"rate={mem['rate_per_10min']:+.2f}MB/10min (limit <= {mem['max_allowed_growth']:.2f}MB)"
        + (f"\nJSON Out:   {args.out.resolve()}" if args.out is not None else ""),
        flush=True,
    )

    if not result["passed"]:
        for reason in result["failure_reasons"]:
            print(f"[FAIL] {reason}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        return run_check(args)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

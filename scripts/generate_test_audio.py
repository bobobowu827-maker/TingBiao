#!/usr/bin/env python3
"""Generate deterministic Mandarin test audio fixtures via macOS `say -v Tingting`.

Creates a WAV (16kHz, mono, 16-bit PCM) plus a ground-truth JSON manifest listing
exact utterance start/end times and expected keywords so latency and timeline accuracy
can be measured objectively without fabricated transcripts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000

DEFAULT_SCRIPT = [
    {
        "id": "lead_silence",
        "type": "silence",
        "duration_sec": 1.0,
    },
    {
        "id": "utt_1",
        "type": "speech",
        "text": "大家好，欢迎来到今天的科技直播间，我们马上开始秋季发布会。",
        "keywords": ["发布会"],
        "rate": 185,
    },
    {
        "id": "pause_1",
        "type": "silence",
        "duration_sec": 2.2,
    },
    {
        "id": "utt_2",
        "type": "speech",
        "text": "大家最关心的价格方案来了，标准版售价三千九百九十九元，Pro版本价格也很有诚意。",
        "keywords": ["价格", "Pro"],
        "rate": 185,
    },
    {
        "id": "long_silence",
        "type": "silence",
        "duration_sec": 6.5,
    },
    {
        "id": "utt_3",
        "type": "speech",
        "text": "接下来我们聊一下人工智能和本地离线模型，本次发布会还会公布发货时间与价格补贴。",
        "keywords": ["发布会", "价格", "人工智能"],
        "rate": 185,
    },
    {
        "id": "pause_2",
        "type": "silence",
        "duration_sec": 2.0,
    },
    {
        "id": "short_tail",
        "type": "speech",
        "text": "最后强调优惠码。",
        "keywords": ["优惠码"],
        "rate": 185,
    },
]


def synthesize_utterance_pcm(text: str, voice: str = "Tingting", rate: int = 185) -> np.ndarray:
    """Synthesize Mandarin speech via macOS `say` and convert to 16kHz mono int16."""
    with tempfile.TemporaryDirectory(prefix="tingbiao_tts_") as tmp:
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
        pcm = np.frombuffer(frames, dtype=np.int16).copy()
        if len(pcm) < SAMPLE_RATE // 4:
            raise RuntimeError(f"macOS say 生成音频过短 ({len(pcm)} samples)，请检查系统语音服务或 Tingting 语音包")
        return pcm


def generate_fixture(output_dir: Path, name: str = "tingting_fixture", script: list[dict] | None = None) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    items = script or DEFAULT_SCRIPT
    chunks: list[np.ndarray] = []
    manifest_items: list[dict] = []
    cursor_samples = 0

    for item in items:
        if item["type"] == "silence":
            n_samples = int(round(item["duration_sec"] * SAMPLE_RATE))
            pcm = np.zeros(n_samples, dtype=np.int16)
        else:
            pcm = synthesize_utterance_pcm(
                item["text"],
                voice=item.get("voice", "Tingting"),
                rate=int(item.get("rate", 185)),
            )
            n_samples = len(pcm)

        start_ms = int(round(cursor_samples * 1000 / SAMPLE_RATE))
        cursor_samples += n_samples
        end_ms = int(round(cursor_samples * 1000 / SAMPLE_RATE))
        chunks.append(pcm)
        entry = dict(item)
        entry["start_ms"] = start_ms
        entry["end_ms"] = end_ms
        entry["duration_ms"] = end_ms - start_ms
        manifest_items.append(entry)

    full_pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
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
        "total_duration_ms": int(round(len(full_pcm) * 1000 / SAMPLE_RATE)),
        "wav_path": str(wav_path),
        "items": manifest_items,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return wav_path, manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="使用 macOS 婷婷语音生成普通话实测音频夹具")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("test_artifacts/fixtures"),
        help="夹具输出目录（与正式数据隔离）",
    )
    parser.add_argument("--name", default="tingting_fixture", help="夹具文件前缀")
    args = parser.parse_args()
    wav_path, manifest_path = generate_fixture(args.output_dir.resolve(), name=args.name)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(f"生成完成: {wav_path} ({data['total_duration_ms']/1000:.2f}s)")
    print(f"标注清单: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

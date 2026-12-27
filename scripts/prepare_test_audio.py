"""Generate local Mandarin test voices on macOS. No recordings are distributed."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.generate_test_audio import generate_fixture
from scripts.verify_isolation import (
    SAMPLE_RATE, SOURCE_A_SCRIPT, SOURCE_B_SCRIPT, generate_speech_fixture,
    preverify_source_b_with_real_asr, synthesize_tingting_pcm,
)

OUT = ROOT / "test_artifacts" / "fixtures"
PHRASES = [
    ("欢迎参加今天的新品发布会", "发布会"),
    ("大家更关心的是价格", "价格"),
    ("我们正在准备一场发布会", "发布会"),
    ("能不能透露一下价格", "价格"),
    ("一起回顾昨天的发布会", "发布会"),
    ("先来看看这款产品的价格", "价格"),
    ("下周将有一场发布会", "发布会"),
    ("我比较在意它的价格", "价格"),
    ("今天下午有场发布会", "发布会"),
    ("现在公布最终价格", "价格"),
    ("咱们聊聊这场发布会", "发布会"),
    ("稍后介绍各个版本的价格", "价格"),
]


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def timing_samples():
    # One spoken sentence per 33-second slot. An independent sample count labels
    # each end point. The model and the matcher never see the expected text.
    pcm = np.zeros(60 * 33 * SAMPLE_RATE, dtype="<i2")
    labels = []
    for index in range(60):
        text, keyword = PHRASES[index % len(PHRASES)]
        rate = 170 + (index // len(PHRASES)) * 5
        phrase = synthesize_tingting_pcm(text, rate=rate)
        start = (33 * index + 1) * SAMPLE_RATE
        if len(phrase) >= 8 * SAMPLE_RATE:
            raise RuntimeError("Spoken test phrase is longer than its time slot")
        pcm[start:start+len(phrase)] = phrase
        # Ignore trailing digital silence rendered by say.
        audible = np.flatnonzero(np.abs(phrase.astype(np.int32)) > 32)
        labels.append(dict(slot=index + 1, label=keyword, spoken=text, rate=rate,
                           offsetMs=start // 16, stopMs=(start + int(audible[-1]) + 1) // 16))
    samples = pcm.tobytes()
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "s16le", "-ar", str(SAMPLE_RATE),
        "-ac", "1", "-i", "pipe:0", "-map_metadata", "-1", str(OUT / "voice_60slots_33min.flac")
    ], input=samples, check=True)
    save_json("latency.json", {"s16le_mono_pcm_sha256": hashlib.sha256(samples).hexdigest(),
                               "expected": labels})


def interference_sample():
    script = [{"type": "silence", "duration_sec": 0.4}]
    for sentence in [
        "今天天气非常晴朗，我们一起去动物园看大熊猫和长颈鹿。",
        "果篮里面装满了菠萝，还有新鲜的草莓和西瓜。",
        "下午两点有一场发布会。",
        "大家都想知道门票的价格。",
    ]:
        script.append({"type": "speech", "text": sentence, "rate": 175})
        script.append({"type": "silence", "duration_sec": 1.45})
    path, _, m = generate_speech_fixture(OUT, "keyword_interference", script)
    check = preverify_source_b_with_real_asr(path)
    save_json("interference.json", {
        "total_samples": m["total_samples"],
        "wav_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "unique_terms": ["动物园", "大熊猫", "长颈鹿", "菠萝", "草莓", "西瓜"],
        "shared_terms": ["价格", "发布会"],
        "standalone_asr": {"full_transcript": check["full_transcript"]},
    })


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    generate_fixture(OUT)
    generate_speech_fixture(OUT, "isolation_source_a", SOURCE_A_SCRIPT)
    generate_speech_fixture(OUT, "isolation_source_b", SOURCE_B_SCRIPT)
    interference_sample()
    timing_samples()
    print("已生成本地合成语音和时间标注，保存在 test_artifacts/fixtures/。")

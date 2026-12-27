"""Tests for E04: Real sherpa-onnx streaming ASR — silence, short tail, forced long-utterance split, timeline."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from tingbiao.config import PROJECT_ROOT
from tingbiao.keywords import ActiveKeyword, CrossSegmentMatcher, validate_keyword_term


def test_e04_real_tingting_audio_accuracy_silence_and_tail(shared_asr_engine):
    assert shared_asr_engine.status().ready, "sherpa-onnx model must be installed"
    wav_path = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.wav"
    manifest_path = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.json"
    assert wav_path.is_file() and manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with wave.open(str(wav_path), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")

    proc = shared_asr_engine.create_session_stream()
    partials = []
    finals = []
    for pos in range(0, len(pcm), 1600):  # 100ms chunks
        p, f_list = proc.accept_pcm_int16(pcm[pos : pos + 1600])
        if p:
            partials.append(p)
        finals.extend(f_list)
    finals.extend(proc.flush_tail())

    assert len(partials) >= 5, "Must emit incremental partial updates during speech"
    assert len(finals) >= 4, f"Expected >=4 finalized utterances, got {len(finals)}"

    # Verify zero hallucination inside the 6.5s long_silence window
    long_sil = next(i for i in manifest["items"] if i["id"] == "long_silence")
    for seg in finals:
        assert not (
            seg.start_ms >= long_sil["start_ms"] + 500 and seg.end_ms <= long_sil["end_ms"] - 500
        ), f"Hallucinated segment inside silence: {seg}"

    # Verify short tail utterance preserved
    assert any("优惠码" in seg.text for seg in finals), "Short tail utterance was dropped"

    # Verify >= 3 keywords hit with audio timeline within 2 seconds of ground truth utterance window
    kws = []
    for idx, term in enumerate(["发布会", "价格", "Pro", "人工智能", "优惠码"], start=1):
        disp, norm = validate_keyword_term(term)
        kws.append(ActiveKeyword(id=idx, term=disp, normalized=norm, notify=False))

    matcher = CrossSegmentMatcher()
    all_hits = []
    for seg_id, seg in enumerate(finals, start=1):
        all_hits.extend(
            matcher.match_segment(
                segment_id=seg_id,
                raw_text=seg.text,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                keywords=kws,
                token_timestamps_ms=seg.token_timestamps_ms,
            )
        )

    hit_terms = {h.keyword_term for h in all_hits}
    assert {"发布会", "价格", "Pro", "优惠码"}.issubset(hit_terms)

    # Check timeline accuracy: first "发布会" hit must fall within utt_1's [start_ms, end_ms] (+/- 2000ms)
    utt1 = next(i for i in manifest["items"] if i["id"] == "utt_1")
    first_fabuhui = next(h for h in all_hits if h.keyword_term == "发布会")
    assert utt1["start_ms"] - 2000 <= first_fabuhui.audio_ms <= utt1["end_ms"] + 2000


def test_e04_pure_long_silence_zero_hallucination(shared_asr_engine):
    proc = shared_asr_engine.create_session_stream()
    # 15 seconds of silence + ultra-low thermal noise (-65 dBFS)
    rng = np.random.default_rng(42)
    low_noise = rng.integers(-12, 13, size=16000 * 15, dtype=np.int16)
    partials = []
    finals = []
    for pos in range(0, len(low_noise), 1600):
        p, f_list = proc.accept_pcm_int16(low_noise[pos : pos + 1600])
        if p:
            partials.append(p)
        finals.extend(f_list)
    finals.extend(proc.flush_tail())
    assert partials == []
    assert finals == []


def test_e04_forced_long_utterance_split(shared_asr_engine):
    """Continuous speech without pauses (> max_utterance_sec) must split cleanly without dropping text."""
    wav_path = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.wav"
    manifest_path = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with wave.open(str(wav_path), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")

    # Concatenate only speech segments back-to-back with ZERO silence (>25s continuous speech!)
    speech_slices = []
    for item in manifest["items"]:
        if item["type"] == "speech":
            s = int(item["start_ms"] * 16)
            e = int(item["end_ms"] * 16)
            speech_slices.append(pcm[s:e])
    continuous_speech = np.concatenate(speech_slices)
    assert len(continuous_speech) > 16000 * 20

    # Use a 10-second max_utterance_sec to force multiple splits
    proc = shared_asr_engine.create_session_stream()
    proc._max_utterance_samples = 16000 * 10
    finals = []
    for pos in range(0, len(continuous_speech), 1600):
        _p, f_list = proc.accept_pcm_int16(continuous_speech[pos : pos + 1600])
        finals.extend(f_list)
    finals.extend(proc.flush_tail())

    assert len(finals) >= 2, "Continuous speech must be forcibly segmented"
    combined = "".join(f.text for f in finals)
    assert "发布会" in combined and "价格" in combined and "优惠码" in combined

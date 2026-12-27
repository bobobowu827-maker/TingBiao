"""Regression tests for streaming stable-prefix incremental finalization and latency."""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from tingbiao.asr_engine import (
    ASRStreamProcessor,
    FinalSegmentResult,
    StreamingASREngine,
    _is_clean_token_boundary,
    format_asr_text,
)
from tingbiao.audio_utils import SAMPLE_RATE, int16_to_float32
from tingbiao.config import PROJECT_ROOT, load_settings
from tingbiao.keywords import (
    ActiveKeyword,
    CrossSegmentMatcher,
    MatchedHit,
    normalize_for_matching,
    validate_keyword_term,
)

FIXTURE_WAV = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.wav"
FIXTURE_JSON = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_keywords(terms: list[str]) -> list[ActiveKeyword]:
    kws: list[ActiveKeyword] = []
    for idx, raw in enumerate(terms, 1):
        display, norm = validate_keyword_term(raw)
        kws.append(ActiveKeyword(id=idx, term=display, normalized=norm, notify=True, enabled=True))
    return kws


def _load_fixture_pcm() -> tuple[np.ndarray, dict]:
    with wave.open(str(FIXTURE_WAV), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == SAMPLE_RATE
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").copy()
    manifest = json.loads(FIXTURE_JSON.read_text(encoding="utf-8"))
    return pcm, manifest


def _slice_item_pcm(pcm: np.ndarray, manifest: dict, item_id: str) -> np.ndarray:
    for item in manifest["items"]:
        if item["id"] == item_id:
            s0 = int(round(item["start_ms"] * SAMPLE_RATE / 1000.0))
            s1 = int(round(item["end_ms"] * SAMPLE_RATE / 1000.0))
            return pcm[s0:s1]
    raise KeyError(f"Fixture item not found: {item_id}")


def _decode_single_pass_reference(engine: StreamingASREngine, pcm: np.ndarray) -> str:
    """Decode PCM on a single sherpa-onnx stream without incremental splitting for ground truth."""
    rec = engine._recognizer
    assert rec is not None
    stream = rec.create_stream()
    stream.accept_waveform(SAMPLE_RATE, int16_to_float32(pcm))
    stream.accept_waveform(SAMPLE_RATE, np.zeros(int(SAMPLE_RATE * 0.8), dtype=np.float32))
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    res = rec.get_result_all(stream)
    return format_asr_text(getattr(res, "text", "") or "")


def _run_stream(
    processor: ASRStreamProcessor,
    pcm: np.ndarray,
    keywords: list[ActiveKeyword],
    *,
    chunk_ms: int = 100,
) -> tuple[list[tuple[FinalSegmentResult, int]], list[tuple[MatchedHit, int]], list[str]]:
    """Feed PCM in fixed chunks and return (finals_with_pos, hits_with_pos, partial_texts)."""
    matcher = CrossSegmentMatcher()
    chunk_samples = int(round(SAMPLE_RATE * chunk_ms / 1000.0))
    finals: list[tuple[FinalSegmentResult, int]] = []
    hits: list[tuple[MatchedHit, int]] = []
    partials: list[str] = []
    seg_id = 0

    for offset in range(0, len(pcm), chunk_samples):
        chunk = pcm[offset : offset + chunk_samples]
        partial, seg_finals = processor.accept_pcm_int16(chunk)
        pos_ms = processor.current_audio_ms
        if partial is not None:
            partials.append(partial.text)
        for seg in seg_finals:
            seg_id += 1
            finals.append((seg, pos_ms))
            for h in matcher.match_segment(
                segment_id=seg_id,
                raw_text=seg.text,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                keywords=keywords,
                token_timestamps_ms=seg.token_timestamps_ms,
            ):
                hits.append((h, pos_ms))

    flush_pos = processor.current_audio_ms
    for seg in processor.flush_tail():
        seg_id += 1
        finals.append((seg, flush_pos))
        for h in matcher.match_segment(
            segment_id=seg_id,
            raw_text=seg.text,
            start_ms=seg.start_ms,
            end_ms=seg.end_ms,
            keywords=keywords,
            token_timestamps_ms=seg.token_timestamps_ms,
        ):
            hits.append((h, flush_pos))

    return finals, hits, partials


def _tone_pcm(duration_sec: float, amplitude: int = 3000) -> np.ndarray:
    """Generate a non-silent synthetic int16 waveform above SILENCE_RMS_THRESHOLD."""
    n = int(round(SAMPLE_RATE * duration_sec))
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    wave_f = np.sin(2.0 * np.pi * 440.0 * t) * amplitude
    return wave_f.astype(np.int16)


# ---------------------------------------------------------------------------
# Lightweight deterministic fake recognizer for unit tests
# ---------------------------------------------------------------------------
@dataclass
class _FakeResult:
    text: str
    tokens: list[str]
    timestamps: list[float]
    start_time: float | None = 0.0


class _FakeStream:
    def __init__(self) -> None:
        self.fed_samples: int = 0
        self.decoded_samples: int = 0
        self.start_time_sec: float = 0.0
        self.finished: bool = False

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        self.fed_samples += int(samples.size)

    def input_finished(self) -> None:
        self.finished = True


class _ScriptedRecognizer:
    """Deterministic fake OnlineRecognizer emitting scripted (tok, abs_sec) tokens."""

    def __init__(
        self,
        script: list[tuple[str, float]],
        *,
        endpoint_at_sec: set[float] | None = None,
        expose_tokens: bool = True,
        expose_start_time: bool = True,
    ) -> None:
        self.script = script
        self.endpoint_at_sec = endpoint_at_sec or set()
        self.expose_tokens = expose_tokens
        self.expose_start_time = expose_start_time
        self.reset_calls: int = 0
        self.create_calls: int = 0

    def create_stream(self) -> _FakeStream:
        self.create_calls += 1
        return _FakeStream()

    def reset(self, stream: _FakeStream) -> None:
        self.reset_calls += 1
        # Simulate sherpa-onnx: start_time advances to the last decoded frame boundary (320ms grid)
        grid = int(SAMPLE_RATE * 0.32)
        decoded_grid = (stream.decoded_samples // grid) * grid
        stream.start_time_sec = decoded_grid / SAMPLE_RATE

    def is_ready(self, stream: _FakeStream) -> bool:
        return stream.decoded_samples < stream.fed_samples

    def decode_stream(self, stream: _FakeStream) -> None:
        stream.decoded_samples = stream.fed_samples

    def is_endpoint(self, stream: _FakeStream) -> bool:
        cur_sec = round(stream.decoded_samples / SAMPLE_RATE, 2)
        return cur_sec in self.endpoint_at_sec

    def get_result_all(self, stream: _FakeStream) -> _FakeResult:
        cur_sec = stream.decoded_samples / SAMPLE_RATE
        st = stream.start_time_sec
        active = [(tok, t - st) for tok, t in self.script if st <= t <= cur_sec - 0.15]
        raw_text = "".join(tok for tok, _ in active)
        if not self.expose_tokens:
            return _FakeResult(
                text=raw_text,
                tokens=[],
                timestamps=[],
                start_time=st if self.expose_start_time else None,
            )
        return _FakeResult(
            text=raw_text,
            tokens=[tok for tok, _ in active],
            timestamps=[rel_t for _, rel_t in active],
            start_time=st if self.expose_start_time else None,
        )


# ---------------------------------------------------------------------------
# Unit tests (no model required)
# ---------------------------------------------------------------------------
def test_english_bpe_boundary_not_split() -> None:
    tokens = ["元", " COMP", "AN", "Y", " PRO", "版", "本"]
    assert _is_clean_token_boundary(tokens, 1) is True   # 元 | _COMP
    assert _is_clean_token_boundary(tokens, 2) is False  # _COMP | AN
    assert _is_clean_token_boundary(tokens, 3) is False  # AN | Y
    assert _is_clean_token_boundary(tokens, 4) is True   # Y | _PRO
    assert _is_clean_token_boundary(tokens, 5) is True   # _PRO | 版
    assert _is_clean_token_boundary(tokens, 6) is True   # 版 | 本

    # Scripted stream where an English BPE word lands right at the stability cutoff
    script = [
        ("关", 0.1),
        ("于", 0.3),
        ("价", 0.5),
        ("格", 0.7),
        (" COMP", 1.8),
        ("AN", 2.0),
        ("Y", 2.2),
        ("很", 2.4),
        ("好", 2.6),
        ("看", 2.8),
    ]
    rec = _ScriptedRecognizer(script)
    proc = ASRStreamProcessor(rec, max_utterance_sec=18.0)
    finals, _, _ = _run_stream(proc, _tone_pcm(3.5), [])

    # Ensure no incremental commit cuts inside "COMPANY"
    for seg, _ in finals:
        assert "COMP" not in seg.text or "COMPANY" in seg.text
        assert not seg.text.startswith("AN")
        assert not seg.text.startswith("Y")
    merged = "".join(seg.text for seg, _ in finals)
    assert "COMPANY" in merged
    assert normalize_for_matching(merged) == normalize_for_matching("关于价格COMPANY很好看")


def test_soft_reset_preserves_start_time_alignment_and_no_duplication() -> None:
    # Continuous speech crossing max_utterance_sec=6.0s; soft reset should keep start_time aligned
    script = [
        ("今", 0.2),
        ("天", 0.5),
        ("价", 0.8),
        ("格", 1.1),
        ("很", 1.5),
        ("好", 2.0),
        ("接", 2.5),
        ("下", 3.0),
        ("来", 3.5),
        ("继", 4.0),
        ("续", 4.5),
        ("讨", 5.0),
        ("论", 5.5),
        ("新", 6.1),
        ("发", 6.4),
        ("布", 6.7),
        ("会", 7.0),
        ("内", 7.4),
        ("容", 7.8),
    ]
    rec = _ScriptedRecognizer(script)
    proc = ASRStreamProcessor(rec, max_utterance_sec=6.0)
    kws = _make_keywords(["价格", "发布会"])
    finals, hits, _ = _run_stream(proc, _tone_pcm(8.4), kws)

    assert rec.reset_calls >= 1, "Mid-speech max_length must use soft reset(stream)"
    merged = "".join(seg.text for seg, _ in finals)
    expected = "".join(tok for tok, _ in script)
    assert merged == expected

    # Verify timestamps strictly non-overlapping and post-reset keyword aligned to ~6400ms
    for idx in range(1, len(finals)):
        assert finals[idx][0].start_ms >= finals[idx - 1][0].end_ms

    hit_map = {h.keyword_term: (h, pos) for h, pos in hits}
    assert set(hit_map.keys()) == {"价格", "发布会"}
    assert abs(hit_map["价格"][0].audio_ms - 800) <= 100
    assert abs(hit_map["发布会"][0].audio_ms - 6400) <= 100
    assert hit_map["价格"][1] - hit_map["价格"][0].audio_ms <= 3500
    assert hit_map["发布会"][1] - hit_map["发布会"][0].audio_ms <= 3500


def test_stale_short_tail_commits_within_max_latency_under_noise() -> None:
    # Only 2 tokens spoken early ("价格"), followed by 5s of non-speech noise (no endpoint, no new tokens)
    script = [("价", 0.4), ("格", 0.6)]
    rec = _ScriptedRecognizer(script)
    proc = ASRStreamProcessor(rec, max_utterance_sec=18.0)
    kws = _make_keywords(["价格"])
    finals, hits, _ = _run_stream(proc, _tone_pcm(6.0), kws)

    assert len(hits) == 1
    hit, det_pos_ms = hits[0]
    assert hit.keyword_term == "价格"
    assert det_pos_ms - hit.audio_ms <= 5000
    assert "".join(seg.text for seg, _ in finals) == "价格"


def test_tokenless_recognizer_backward_compatibility() -> None:
    script = [("大", 0.2), ("家", 0.4), ("好", 0.6)]
    rec = _ScriptedRecognizer(
        script,
        endpoint_at_sec={1.5},
        expose_tokens=False,
        expose_start_time=False,
    )
    proc = ASRStreamProcessor(rec, max_utterance_sec=18.0)
    finals, _, partials = _run_stream(proc, _tone_pcm(1.6), [])
    assert partials
    assert len(finals) == 1
    assert finals[0][0].text == "大家好"
    assert finals[0][0].reason == "endpoint"


# ---------------------------------------------------------------------------
# Real sherpa-onnx model regression tests
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_engine() -> StreamingASREngine:
    settings = load_settings()
    engine = StreamingASREngine(settings)
    status = engine.load()
    if not status.ready:
        pytest.skip(f"Local sherpa-onnx model not available: {status.error}")
    if not FIXTURE_WAV.is_file() or not FIXTURE_JSON.is_file():
        pytest.skip("Project Mandarin audio fixture not available")
    return engine


def test_real_model_long_continuous_early_keyword_latency_and_integrity(
    real_engine: StreamingASREngine,
) -> None:
    """17s continuous speech with early '价格' must finalize in ~2-3s (<=6s) with zero char loss/dup."""
    pcm, manifest = _load_fixture_pcm()
    utt2 = _slice_item_pcm(pcm, manifest, "utt_2")  # starts with 大家最关心的价格方案来了...
    utt3 = _slice_item_pcm(pcm, manifest, "utt_3")  # 接下来我们聊一下人工智能...发布会...价格补贴
    continuous_pcm = np.concatenate([utt2, utt3])
    assert len(continuous_pcm) / SAMPLE_RATE > 16.5

    reference_text = _decode_single_pass_reference(real_engine, continuous_pcm)

    proc = real_engine.create_session_stream()
    kws = _make_keywords(["价格", "Pro", "人工智能", "发布会"])
    finals, hits, _ = _run_stream(proc, continuous_pcm, kws)

    # Must have emitted incremental segments well before EOF
    reasons = [seg.reason for seg, _ in finals]
    assert "incremental" in reasons
    assert len(finals) >= 5

    # Merged text must match full single-pass decode with zero dropped or duplicated characters
    merged_text = "".join(seg.text for seg, _ in finals)
    assert normalize_for_matching(merged_text) == normalize_for_matching(reference_text)

    # All spans must be strictly monotonic and non-overlapping
    for idx in range(1, len(finals)):
        prev_seg = finals[idx - 1][0]
        cur_seg = finals[idx][0]
        assert prev_seg.start_ms <= prev_seg.end_ms
        assert cur_seg.start_ms >= prev_seg.end_ms, (
            f"Overlapping spans: {prev_seg} vs {cur_seg}"
        )

    # Verify early '价格' hit latency and all hits <= 6s
    price_hits = [(h, pos) for h, pos in hits if h.keyword_term == "价格"]
    assert len(price_hits) >= 3
    first_price_hit, first_price_pos = price_hits[0]
    first_lag_ms = first_price_pos - first_price_hit.audio_ms
    assert first_price_hit.audio_ms < 2500
    assert first_lag_ms <= 4000, f"Early keyword lag too high: {first_lag_ms}ms"

    # Every hit in the 17s continuous stream must be detected within 6s
    for h, det_pos in hits:
        lag_ms = det_pos - h.audio_ms
        assert 0 <= lag_ms <= 6000, f"Hit {h.keyword_term} lag={lag_ms}ms exceeded 6000ms"

    hit_terms = {h.keyword_term for h, _ in hits}
    assert {"价格", "Pro", "人工智能", "发布会"}.issubset(hit_terms)


def test_real_model_cross_max_utterance_soft_reset_alignment_and_no_loss(
    real_engine: StreamingASREngine,
) -> None:
    """23.4s continuous speech crossing max_utterance_sec must soft-reset with aligned timestamps and no loss."""
    pcm, manifest = _load_fixture_pcm()
    utt1 = _slice_item_pcm(pcm, manifest, "utt_1")
    utt2 = _slice_item_pcm(pcm, manifest, "utt_2")
    utt3 = _slice_item_pcm(pcm, manifest, "utt_3")
    long_pcm = np.concatenate([utt2, utt1, utt3])
    utt3_offset_ms = int(round((len(utt2) + len(utt1)) * 1000 / SAMPLE_RATE))
    assert len(long_pcm) / SAMPLE_RATE > 23.0

    # Decode each constituent utterance cleanly as reference text
    ref_merged = (
        _decode_single_pass_reference(real_engine, utt2)
        + _decode_single_pass_reference(real_engine, utt1)
        + _decode_single_pass_reference(real_engine, utt3)
    )

    proc = real_engine.create_session_stream()
    kws = _make_keywords(["价格", "Pro", "发布会", "人工智能"])
    finals, hits, _ = _run_stream(proc, long_pcm, kws)

    # Should have crossed max_utterance_sec (~18s) via soft reset and flushed tail cleanly
    assert any(seg.reason in ("max_length", "endpoint") for seg, _ in finals)
    assert finals[-1][0].reason == "flush"

    # Check zero span overlap across the entire 23.4s including across the 18s reset boundary
    for idx in range(1, len(finals)):
        assert finals[idx][0].start_ms >= finals[idx - 1][0].end_ms

    # Check text integrity (no missing sentences / no duplicated prefixes across reset)
    merged_norm = normalize_for_matching("".join(seg.text for seg, _ in finals))
    ref_norm = normalize_for_matching(ref_merged)
    assert abs(len(merged_norm) - len(ref_norm)) <= 3
    for phrase in ("价格方案", "秋季发布会", "人工智能", "价格补贴"):
        assert merged_norm.count(phrase) == 1, f"Phrase {phrase!r} count mismatch in {merged_norm}"

    # Verify post-reset timestamps align to utt_3's actual position in the concatenated audio
    # '价格补贴' appears near the end of utt_3 (offset ~utt3_offset_ms + 7000ms)
    price_hits = [(h, pos) for h, pos in hits if h.keyword_term == "价格"]
    assert len(price_hits) == 3
    last_price_hit, last_price_pos = price_hits[-1]
    expected_last_price_ms = utt3_offset_ms + 7400
    assert abs(last_price_hit.audio_ms - expected_last_price_ms) <= 1200, (
        f"Post-reset timestamp misaligned: got {last_price_hit.audio_ms}ms vs ~{expected_last_price_ms}ms"
    )
    assert last_price_pos - last_price_hit.audio_ms <= 6000


def test_real_model_fixture_with_pauses_silence_cross_segment_and_tail_flush(
    real_engine: StreamingASREngine,
) -> None:
    """Full fixture test: zero silence hallucinations, cross-segment matching, tail flush, <=6s lag."""
    pcm, manifest = _load_fixture_pcm()
    proc = real_engine.create_session_stream()
    kws = _make_keywords(["价格", "发布会", "人工智能", "Pro", "优惠码"])
    finals, hits, _ = _run_stream(proc, pcm, kws)

    # Zero hallucinations strictly inside the 6.5s silence window (18107..24607ms)
    for seg, _ in finals:
        assert not (seg.start_ms >= 18600 and seg.end_ms <= 24100), (
            f"Hallucination inside long silence: {seg}"
        )

    # All 8 expected hits present and within 6s detection lag
    counts: dict[str, int] = {}
    for h, det_pos in hits:
        counts[h.keyword_term] = counts.get(h.keyword_term, 0) + 1
        lag_ms = det_pos - h.audio_ms
        assert 0 <= lag_ms <= 6000, f"Hit {h.keyword_term} lag={lag_ms}ms exceeded 6000ms"

    assert counts == {"价格": 3, "发布会": 2, "人工智能": 1, "Pro": 1, "优惠码": 1}

    # Short final utterance preserved by flush_tail with accurate timestamp (~35.1s..36.99s)
    assert finals[-1][0].reason == "flush"
    assert "优惠码" in finals[-1][0].text
    assert 34500 <= finals[-1][0].start_ms <= 36000

    # Post-silence speech onset timestamps remain accurately aligned (utt_3 starts at ~24.6s)
    ai_hits = [h for h, _ in hits if h.keyword_term == "人工智能"]
    assert len(ai_hits) == 1
    assert 25500 <= ai_hits[0].audio_ms <= 27500

    # Non-overlapping monotonic spans
    for idx in range(1, len(finals)):
        assert finals[idx][0].start_ms >= finals[idx - 1][0].end_ms

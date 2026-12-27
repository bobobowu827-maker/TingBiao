"""Local streaming Mandarin+English ASR engine built on sherpa-onnx.

Key guarantees:
- Strict audio-sample timeline (start_ms, end_ms, and token timestamps come from
  ingested PCM sample count, NEVER wall-clock time).
- Energy-based silence gating so prolonged silence never hallucinates text.
- Clean separation between incremental partial updates and finalized segments.
- Forced segmentation for long continuous utterances without dropping words.
- Tail flush on session stop so the final short utterance is preserved.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tingbiao.audio_utils import SAMPLE_RATE, compute_rms_and_dbfs, int16_to_float32
from tingbiao.config import ModelFiles, Settings

logger = logging.getLogger("tingbiao.asr")

_MULTI_SPACE_RE = re.compile(r"\s+")
# Remove spaces between two CJK characters while keeping spaces around English words
_CJK_INNER_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in ("'", "-"))


def _is_clean_token_boundary(tokens: list[str], cut_idx: int) -> bool:
    """Return False if splitting at `cut_idx` would break an English BPE subword."""
    if cut_idx <= 0 or cut_idx >= len(tokens):
        return True
    prev_tok = tokens[cut_idx - 1]
    next_tok = tokens[cut_idx]
    if not prev_tok or not next_tok:
        return True
    # SentencePiece word-initial tokens start with whitespace or U+2581
    if next_tok[0].isspace() or next_tok[0] == "\u2581":
        return True
    if prev_tok[-1].isspace():
        return True
    if _is_ascii_word_char(prev_tok[-1]) and _is_ascii_word_char(next_tok[0]):
        return False
    return True


def format_asr_text(raw: str) -> str:
    """Clean transducer token output into natural Chinese+English text."""
    text = (raw or "").strip()
    if not text:
        return ""
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _CJK_INNER_SPACE_RE.sub("", text)
    return text.strip()


@dataclass(frozen=True)
class PartialResult:
    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class FinalSegmentResult:
    text: str
    start_ms: int
    end_ms: int
    token_timestamps_ms: list[tuple[str, int]] = field(default_factory=list)
    asr_latency_ms: int = 0
    reason: str = "endpoint"  # "endpoint" | "incremental" | "max_length" | "flush"


@dataclass
class EngineStatus:
    ready: bool
    model_name: str
    model_dir: str | None = None
    variant: str | None = None
    error: str | None = None


class StreamingASREngine:
    """Thread-safe holder of the loaded sherpa-onnx OnlineRecognizer."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._recognizer: Any | None = None
        self._model_files: ModelFiles | None = None
        self._load_error: str | None = None

    def load(self) -> EngineStatus:
        """Load the sherpa-onnx OnlineRecognizer if model files are present."""
        mf = self.settings.resolve_model_files()
        if mf is None:
            self._recognizer = None
            self._model_files = None
            self._load_error = (
                f"未找到本地语音识别模型（期望目录: {self.settings.models_dir / self.settings.model_name}）。"
                "请运行 `./scripts/install.sh` 或 `.venv/bin/python scripts/download_model.py` 完成首次模型安装。"
            )
            return self.status()

        try:
            import sherpa_onnx

            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(mf.tokens),
                encoder=str(mf.encoder),
                decoder=str(mf.decoder),
                joiner=str(mf.joiner),
                num_threads=self.settings.asr_num_threads,
                sample_rate=SAMPLE_RATE,
                feature_dim=80,
                decoding_method="greedy_search",
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=2.2,
                rule2_min_trailing_silence=1.0,
                rule3_min_utterance_length=float(self.settings.max_utterance_sec),
                provider="cpu",
            )
            self._model_files = mf
            self._load_error = None
            logger.info("Loaded sherpa-onnx model %s (%s)", mf.model_dir.name, mf.variant)
        except Exception as exc:
            self._recognizer = None
            self._model_files = None
            self._load_error = f"本地识别引擎加载失败: {exc}"
            logger.exception("Failed to load sherpa-onnx recognizer")

        return self.status()

    def status(self) -> EngineStatus:
        return EngineStatus(
            ready=self._recognizer is not None,
            model_name=self.settings.model_name,
            model_dir=str(self._model_files.model_dir) if self._model_files else None,
            variant=self._model_files.variant if self._model_files else None,
            error=self._load_error,
        )

    def create_session_stream(self) -> "ASRStreamProcessor":
        if self._recognizer is None:
            self.load()
        if self._recognizer is None:
            raise RuntimeError(self._load_error or "本地语音识别引擎未就绪")
        return ASRStreamProcessor(
            recognizer=self._recognizer,
            sample_rate=SAMPLE_RATE,
            max_utterance_sec=self.settings.max_utterance_sec,
        )


class ASRStreamProcessor:
    """Per-recording-session streaming ASR processor with exact audio timeline."""

    # Silence RMS threshold on normalized float32 [-1, 1] (~ -52 dBFS)
    SILENCE_RMS_THRESHOLD = 0.0025
    # After this many samples of pure silence while no text is active, idle-gate the stream
    IDLE_GATE_SAMPLES = int(SAMPLE_RATE * 1.2)
    # Tail padding fed on stop/flush to let the transducer emit the last syllable
    TAIL_PAD_SAMPLES = int(SAMPLE_RATE * 0.8)

    # Stable-prefix incremental finalization thresholds (audio timeline ms / token counts)
    STABLE_TOKEN_AGE_MS = 1000
    STABLE_OBSERVE_MS = 400
    MIN_TAIL_TOKENS = 2
    MIN_COMMIT_TOKENS = 4
    INCREMENTAL_COMMIT_AGE_MS = 3000
    FORCE_COMMIT_AGE_MS = 4200
    INCREMENTAL_COMMIT_MAX_TOKENS = 16
    ENDPOINT_DEFER_MIN_SILENCE_MS = 100
    ENDPOINT_DEFER_MAX_SILENCE_MS = 1800
    # Distinguish trailing-silence reset (safe to recreate stream) vs mid-speech reset
    TRAILING_SILENCE_RECREATE_MS = 300

    def __init__(
        self,
        recognizer: Any,
        sample_rate: int = SAMPLE_RATE,
        max_utterance_sec: float = 18.0,
    ) -> None:
        self._recognizer = recognizer
        self._sample_rate = sample_rate
        self._max_utterance_samples = int(max_utterance_sec * sample_rate)
        self._stream = recognizer.create_stream()

        # Exact audio timeline counters (samples)
        self.total_samples: int = 0
        # Audio sample index corresponding to t=0 of the CURRENT self._stream object.
        # Invariant: every sample fed to self._stream is contiguous from _stream_base_sample.
        self._stream_base_sample: int = 0
        self._stream_is_fresh: bool = True
        # Fallback origin sample if a custom/mock recognizer result does not expose start_time
        self._stream_origin_sample: int = 0
        self._stream_fed_samples: int = 0

        # Active utterance & incremental stable-prefix tracking
        self._last_partial_text: str = ""
        self._has_speech_in_stream: bool = False
        self._consecutive_silence_samples: int = 0
        self._last_speech_wall_ts: float = 0.0
        self._last_speech_sample: int = 0

        self._prev_tokens: list[str] = []
        self._token_first_seen_ms: list[int] = []
        self._committed_token_count: int = 0

    @property
    def current_audio_ms(self) -> int:
        return int(round(self.total_samples * 1000 / self._sample_rate))

    def _clear_utterance_tracking(self) -> None:
        self._stream_fed_samples = 0
        self._last_partial_text = ""
        self._prev_tokens.clear()
        self._token_first_seen_ms.clear()
        self._committed_token_count = 0

    def _recreate_stream(self, origin_sample: int) -> None:
        """Create a fresh stream anchored at `origin_sample` (safe when trailing audio is silence)."""
        self._stream = self._recognizer.create_stream()
        self._stream_base_sample = origin_sample
        self._stream_is_fresh = True
        self._stream_origin_sample = origin_sample
        self._has_speech_in_stream = False
        self._clear_utterance_tracking()

    def _soft_reset_stream(self, origin_sample: int) -> None:
        """Reset decoder state in-place without dropping undecoded speech frames.

        Preserves `_stream_base_sample` so sherpa-onnx's cumulative `res.start_time`
        keeps token timestamps strictly aligned to the audio timeline after reset.
        """
        self._recognizer.reset(self._stream)
        self._stream_origin_sample = origin_sample
        # Keep _stream_is_fresh=False and _has_speech_in_stream=True so silence gating
        # never skips chunks while this stream retains its internal frame clock.
        self._has_speech_in_stream = True
        self._clear_utterance_tracking()

    def _reset_stream(self, origin_sample: int) -> None:
        """Reset stream choosing recreate vs soft-reset based on trailing silence."""
        silence_ms = int(round(self._consecutive_silence_samples * 1000 / self._sample_rate))
        if silence_ms >= self.TRAILING_SILENCE_RECREATE_MS:
            self._recreate_stream(origin_sample)
        else:
            self._soft_reset_stream(origin_sample)

    def _extract_result(self) -> tuple[str, list[tuple[str, int]], int, int]:
        """Extract formatted text, token timestamps, and exact audio start/end ms."""
        res = self._recognizer.get_result_all(self._stream)
        raw_text = getattr(res, "text", "") or ""
        text = format_asr_text(raw_text)
        tokens = list(getattr(res, "tokens", []) or [])
        timestamps = list(getattr(res, "timestamps", []) or [])

        res_start_time = getattr(res, "start_time", None)
        if isinstance(res_start_time, (int, float)):
            base_ms = self._stream_base_sample * 1000.0 / self._sample_rate
            origin_ms = int(round(base_ms + float(res_start_time) * 1000.0))
        else:
            origin_ms = int(round(self._stream_origin_sample * 1000.0 / self._sample_rate))

        origin_ms = max(0, min(self.current_audio_ms, origin_ms))
        stream_end_ms = min(
            self.current_audio_ms,
            int(
                round(
                    (self._stream_origin_sample + self._stream_fed_samples)
                    * 1000
                    / self._sample_rate
                )
            ),
        )

        token_ts_ms: list[tuple[str, int]] = []
        if tokens and len(tokens) == len(timestamps):
            for tok, t_sec in zip(tokens, timestamps):
                abs_ms = origin_ms + int(round(float(t_sec) * 1000.0))
                abs_ms = max(origin_ms, min(self.current_audio_ms, abs_ms))
                token_ts_ms.append((str(tok), abs_ms))

        if token_ts_ms:
            start_ms = token_ts_ms[0][1]
            # End of utterance is roughly last token + small trailing window, capped at current audio
            last_tok_ms = token_ts_ms[-1][1]
            end_ms = max(
                last_tok_ms + 250,
                min(stream_end_ms, self._last_speech_sample * 1000 // self._sample_rate + 200),
            )
            end_ms = max(start_ms, min(self.current_audio_ms, end_ms))
        else:
            start_ms = origin_ms
            end_ms = max(start_ms, min(self.current_audio_ms, stream_end_ms))

        return text, token_ts_ms, start_ms, end_ms

    def _update_token_stability(self, token_ts_ms: list[tuple[str, int]]) -> None:
        """Track how long each token in the active prefix has stayed unchanged."""
        tokens = [tok for tok, _ in token_ts_ms]
        lcp = 0
        limit = min(len(self._prev_tokens), len(tokens))
        while lcp < limit and self._prev_tokens[lcp] == tokens[lcp]:
            lcp += 1

        now_ms = self.current_audio_ms
        if lcp < len(self._token_first_seen_ms):
            self._token_first_seen_ms = self._token_first_seen_ms[:lcp]
        while len(self._token_first_seen_ms) < len(tokens):
            self._token_first_seen_ms.append(now_ms)

        if self._committed_token_count > len(tokens):
            self._committed_token_count = len(tokens)

        self._prev_tokens = tokens

    def _build_token_slice(
        self,
        token_ts_ms: list[tuple[str, int]],
        start_idx: int,
        end_idx: int,
        *,
        is_final_tail: bool,
        fallback_start_ms: int,
        fallback_end_ms: int,
    ) -> tuple[str, list[tuple[str, int]], int, int]:
        """Build formatted text, token timestamps, and non-overlapping [start_ms, end_ms] for a slice."""
        sliced = token_ts_ms[start_idx:end_idx]
        if not sliced:
            return "", [], fallback_start_ms, fallback_end_ms

        raw_slice = "".join(tok for tok, _ in sliced)
        text = format_asr_text(raw_slice)
        start_ms = sliced[0][1]
        last_tok_ms = sliced[-1][1]

        if is_final_tail:
            end_ms = max(start_ms, max(last_tok_ms, fallback_end_ms))
            end_ms = min(self.current_audio_ms, end_ms)
        else:
            # Keep incremental segment span strictly non-overlapping with the next token
            if end_idx < len(token_ts_ms):
                next_tok_ms = token_ts_ms[end_idx][1]
                candidate_end = min(last_tok_ms + 200, next_tok_ms)
            else:
                candidate_end = last_tok_ms + 200
            end_ms = max(last_tok_ms, candidate_end)
            end_ms = max(start_ms, min(self.current_audio_ms, end_ms))

        return text, sliced, start_ms, end_ms

    def _select_incremental_commit_end(
        self,
        token_ts_ms: list[tuple[str, int]],
    ) -> int | None:
        """Choose exclusive token index for stable-prefix incremental commit, or None."""
        n = len(token_ts_ms)
        committed = self._committed_token_count
        uncommitted = n - committed
        if uncommitted <= 0:
            return None

        now_ms = self.current_audio_ms
        oldest_tok_ms = token_ts_ms[committed][1]
        oldest_age_ms = now_ms - oldest_tok_ms

        # Defer briefly during short trailing silence so imminent natural endpoints stay whole
        silence_ms = int(round(self._consecutive_silence_samples * 1000 / self._sample_rate))
        if self.ENDPOINT_DEFER_MIN_SILENCE_MS <= silence_ms < self.ENDPOINT_DEFER_MAX_SILENCE_MS:
            return None

        # Normally hold back MIN_TAIL_TOKENS as the live frontier; if the entire tail has gone
        # stale (e.g. non-speech noise after speech without endpoint), allow committing all stable tokens.
        last_tok_ms = token_ts_ms[-1][1]
        last_seen_ms = (
            self._token_first_seen_ms[-1]
            if len(self._token_first_seen_ms) == n
            else now_ms
        )
        tail_is_stale = (
            oldest_age_ms >= self.FORCE_COMMIT_AGE_MS
            and (now_ms - last_tok_ms) >= (self.STABLE_TOKEN_AGE_MS * 2)
            and (now_ms - last_seen_ms) >= self.STABLE_OBSERVE_MS
        )

        if tail_is_stale:
            max_cut = n
        else:
            if uncommitted <= self.MIN_TAIL_TOKENS:
                return None
            max_cut = n - self.MIN_TAIL_TOKENS

        stable_end = committed
        for idx in range(committed, max_cut):
            tok_ms = token_ts_ms[idx][1]
            seen_ms = (
                self._token_first_seen_ms[idx]
                if idx < len(self._token_first_seen_ms)
                else now_ms
            )
            if (
                (now_ms - tok_ms) >= self.STABLE_TOKEN_AGE_MS
                and (now_ms - seen_ms) >= self.STABLE_OBSERVE_MS
            ):
                stable_end = idx + 1
            else:
                break

        if stable_end <= committed:
            return None

        tokens = [tok for tok, _ in token_ts_ms]
        cut_idx = stable_end
        while cut_idx > committed and not _is_clean_token_boundary(tokens, cut_idx):
            cut_idx -= 1

        commit_count = cut_idx - committed
        if commit_count <= 0:
            return None

        if commit_count >= self.MIN_COMMIT_TOKENS and (
            oldest_age_ms >= self.INCREMENTAL_COMMIT_AGE_MS
            or commit_count >= self.INCREMENTAL_COMMIT_MAX_TOKENS
        ):
            return cut_idx

        if oldest_age_ms >= self.FORCE_COMMIT_AGE_MS:
            return cut_idx

        return None

    def _extract_uncommitted_tail(
        self,
        full_text: str,
        token_ts_ms: list[tuple[str, int]],
        start_ms: int,
        end_ms: int,
    ) -> tuple[str, list[tuple[str, int]], int, int]:
        """Extract only the uncommitted suffix of the current utterance."""
        if token_ts_ms:
            return self._build_token_slice(
                token_ts_ms,
                self._committed_token_count,
                len(token_ts_ms),
                is_final_tail=True,
                fallback_start_ms=start_ms,
                fallback_end_ms=end_ms,
            )
        if self._committed_token_count == 0:
            return full_text, token_ts_ms, start_ms, end_ms
        return "", [], start_ms, end_ms

    def accept_pcm_int16(
        self,
        pcm_int16: np.ndarray,
    ) -> tuple[PartialResult | None, list[FinalSegmentResult]]:
        """Feed 16kHz mono int16 PCM audio chunk and return (partial, finals)."""
        if pcm_int16.size == 0:
            return None, []

        chunk_start_sample = self.total_samples
        n_samples = int(pcm_int16.size)
        self.total_samples += n_samples

        rms, _dbfs, _meter = compute_rms_and_dbfs(pcm_int16)
        is_speech = rms >= self.SILENCE_RMS_THRESHOLD
        now_wall = time.monotonic()

        if is_speech:
            self._consecutive_silence_samples = 0
            self._last_speech_wall_ts = now_wall
            self._last_speech_sample = self.total_samples
            if self._stream_is_fresh:
                self._stream_base_sample = chunk_start_sample
                self._stream_origin_sample = chunk_start_sample
            self._has_speech_in_stream = True
        else:
            self._consecutive_silence_samples += n_samples

        # Anti-hallucination silence gate:
        # Only skip audio when the current stream is fresh (empty) or ready to be recreated,
        # preserving the invariant that fed audio in any stream is strictly contiguous.
        if not self._has_speech_in_stream:
            if self._consecutive_silence_samples >= self.IDLE_GATE_SAMPLES:
                if not self._stream_is_fresh:
                    self._recreate_stream(self.total_samples)
                else:
                    self._stream_base_sample = self.total_samples
                    self._stream_origin_sample = self.total_samples
                return None, []
            if self._stream_is_fresh:
                self._stream_base_sample = self.total_samples
                self._stream_origin_sample = self.total_samples
                return None, []

        samples_f32 = int16_to_float32(pcm_int16)
        self._stream.accept_waveform(self._sample_rate, samples_f32)
        self._stream_is_fresh = False
        self._stream_fed_samples += n_samples

        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)

        finals: list[FinalSegmentResult] = []
        partial: PartialResult | None = None

        text, token_ts_ms, start_ms, end_ms = self._extract_result()
        self._update_token_stability(token_ts_ms)

        is_endpoint = self._recognizer.is_endpoint(self._stream)
        exceeded_max_len = (
            self._stream_fed_samples >= self._max_utterance_samples and bool(text)
        )

        # Also finalize if we had speech + text and then sustained silence >= 1.8s even if endpoint missed
        sustained_post_speech_silence = (
            bool(text)
            and self._consecutive_silence_samples >= int(self._sample_rate * 1.8)
        )

        if is_endpoint or exceeded_max_len or sustained_post_speech_silence:
            silence_ms = int(round(self._consecutive_silence_samples * 1000 / self._sample_rate))
            will_soft_reset = (
                not sustained_post_speech_silence
                and silence_ms < self.TRAILING_SILENCE_RECREATE_MS
            )
            rem_text, rem_toks, rem_start, rem_end = self._extract_uncommitted_tail(
                text, token_ts_ms, start_ms, end_ms
            )
            if rem_text:
                if will_soft_reset and rem_toks:
                    # Mid-speech reset: avoid stretching end_ms over buffered frames of next utterance
                    rem_end = max(rem_start, min(self.current_audio_ms, rem_toks[-1][1] + 100))
                reason = (
                    "max_length"
                    if exceeded_max_len and not is_endpoint
                    else "endpoint"
                )
                if will_soft_reset:
                    latency_ms = max(0, self.current_audio_ms - rem_end)
                else:
                    latency_ms = (
                        max(0, int(round((now_wall - self._last_speech_wall_ts) * 1000)))
                        if self._last_speech_wall_ts > 0
                        else 0
                    )
                finals.append(
                    FinalSegmentResult(
                        text=rem_text,
                        start_ms=rem_start,
                        end_ms=rem_end,
                        token_timestamps_ms=rem_toks,
                        asr_latency_ms=latency_ms,
                        reason=reason,
                    )
                )
            if will_soft_reset:
                self._soft_reset_stream(self.total_samples)
            else:
                self._recreate_stream(self.total_samples)
        else:
            cut_idx = self._select_incremental_commit_end(token_ts_ms)
            if cut_idx is not None:
                inc_text, inc_toks, inc_start, inc_end = self._build_token_slice(
                    token_ts_ms,
                    self._committed_token_count,
                    cut_idx,
                    is_final_tail=False,
                    fallback_start_ms=start_ms,
                    fallback_end_ms=end_ms,
                )
                self._committed_token_count = cut_idx
                if inc_text:
                    inc_latency_ms = max(0, self.current_audio_ms - inc_end)
                    finals.append(
                        FinalSegmentResult(
                            text=inc_text,
                            start_ms=inc_start,
                            end_ms=inc_end,
                            token_timestamps_ms=inc_toks,
                            asr_latency_ms=inc_latency_ms,
                            reason="incremental",
                        )
                    )
                    # Clear last partial so the uncommitted tail is emitted cleanly on the next chunk
                    self._last_partial_text = ""

            if not finals:
                rem_text, _rem_toks, rem_start, rem_end = self._extract_uncommitted_tail(
                    text, token_ts_ms, start_ms, end_ms
                )
                if rem_text and rem_text != self._last_partial_text:
                    self._last_partial_text = rem_text
                    partial = PartialResult(text=rem_text, start_ms=rem_start, end_ms=rem_end)
                elif not text and self._consecutive_silence_samples >= self.IDLE_GATE_SAMPLES:
                    # Noise briefly passed RMS threshold but produced no words; reset cleanly
                    self._recreate_stream(self.total_samples)

        return partial, finals

    def flush_tail(self) -> list[FinalSegmentResult]:
        """Flush trailing speech at stop/EOF so short final utterances are preserved."""
        if not self._has_speech_in_stream and not self._last_partial_text:
            return []

        now_wall = time.monotonic()
        tail_zeros = np.zeros(self.TAIL_PAD_SAMPLES, dtype=np.float32)
        self._stream.accept_waveform(self._sample_rate, tail_zeros)
        self._stream.input_finished()
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)

        text, token_ts_ms, start_ms, end_ms = self._extract_result()
        self._update_token_stability(token_ts_ms)
        rem_text, rem_toks, rem_start, rem_end = self._extract_uncommitted_tail(
            text, token_ts_ms, start_ms, end_ms
        )
        finals: list[FinalSegmentResult] = []
        if rem_text:
            latency_ms = (
                max(0, int(round((now_wall - self._last_speech_wall_ts) * 1000)))
                if self._last_speech_wall_ts > 0
                else 0
            )
            finals.append(
                FinalSegmentResult(
                    text=rem_text,
                    start_ms=rem_start,
                    end_ms=rem_end,
                    token_timestamps_ms=rem_toks,
                    asr_latency_ms=latency_ms,
                    reason="flush",
                )
            )
        # Re-create fresh stream after input_finished()
        self._recreate_stream(self.total_samples)
        return finals

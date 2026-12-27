"""Keyword normalization, exact span mapping, and cross-segment boundary matching."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Strip spaces, Chinese & ASCII punctuation / sentence separators during matching
STRIP_CHARS_RE = re.compile(
    r"[\s\u3000，。！？、；：\u201c\u201d\u2018\u2019（）()【】\[\]《》<>·—\-….,!?;:'\"`~|\\/]+"
)
LONG_PAUSE_MS = 10_000


def normalize_for_matching(text: str) -> str:
    """Normalize text for keyword equivalence & matching.

    - NFKC converts full-width letters/digits/symbols to half-width
    - casefold handles English case insensitivity
    - strips spaces, Chinese inter-char spaces, and punctuation/clause dividers
    """
    if not text:
        return ""
    nfkc = unicodedata.normalize("NFKC", text).casefold()
    return STRIP_CHARS_RE.sub("", nfkc)


def validate_keyword_term(raw_term: str) -> tuple[str, str]:
    """Validate and return (display_term, normalized_term)."""
    display = (raw_term or "").strip()
    if not display:
        raise ValueError("关键词不能为空")
    if len(display) > 64:
        raise ValueError("关键词长度不能超过 64 个字符")
    norm = normalize_for_matching(display)
    if not norm:
        raise ValueError("关键词不能仅包含空格或标点符号")
    return display, norm


@dataclass(frozen=True)
class ActiveKeyword:
    id: int
    term: str
    normalized: str
    notify: bool
    enabled: bool = True


@dataclass(frozen=True)
class CharOrigin:
    segment_id: int
    raw_start: int
    raw_end: int  # exclusive
    audio_ms: int


@dataclass(frozen=True)
class SegmentSpan:
    segment_id: int
    raw_start: int
    raw_end: int  # exclusive


@dataclass(frozen=True)
class MatchedHit:
    keyword_id: int
    keyword_term: str
    notify: bool
    start_segment_id: int
    end_segment_id: int
    start_char_idx: int
    end_char_idx: int
    audio_ms: int
    matched_text: str
    snippet: str
    cross_segment: bool
    spans: tuple[SegmentSpan, ...]

    @property
    def dedup_key(self) -> tuple[int, int, int]:
        return (self.keyword_id, self.start_segment_id, self.start_char_idx)


def build_char_timeline(
    text: str,
    segment_start_ms: int,
    segment_end_ms: int,
    token_timestamps_ms: list[tuple[str, int]] | None = None,
) -> list[int]:
    """Produce per-raw-character audio timestamp (ms) aligned to the audio timeline."""
    n = len(text)
    if n == 0:
        return []

    dur = max(0, segment_end_ms - segment_start_ms)

    # Try aligning sherpa-onnx token timestamps directly onto raw text characters
    if token_timestamps_ms:
        char_ts: list[int | None] = [None] * n
        cursor = 0
        text_lower = text.casefold()
        for tok, ts_ms in token_timestamps_ms:
            clean_tok = tok.strip()
            if not clean_tok:
                continue
            needle = clean_tok.casefold()
            pos = text_lower.find(needle, cursor)
            if pos == -1 and cursor > 0:
                pos = text_lower.find(needle, max(0, cursor - 2))
            if pos != -1:
                clamped_ts = max(segment_start_ms, min(segment_end_ms, int(ts_ms)))
                for i in range(pos, min(n, pos + len(needle))):
                    char_ts[i] = clamped_ts
                cursor = pos + len(needle)

        # Fill any gaps by forward/linear interpolation
        if any(t is not None for t in char_ts):
            filled: list[int] = [segment_start_ms] * n
            last_known_idx = -1
            last_known_ts = segment_start_ms
            for i in range(n):
                if char_ts[i] is not None:
                    cur_ts = int(char_ts[i])  # type: ignore[arg-type]
                    if last_known_idx < i - 1:
                        gap = i - last_known_idx
                        for j in range(last_known_idx + 1, i):
                            frac = (j - last_known_idx) / gap
                            filled[j] = int(round(last_known_ts + frac * (cur_ts - last_known_ts)))
                    filled[i] = cur_ts
                    last_known_idx = i
                    last_known_ts = cur_ts
            if last_known_idx < n - 1:
                rem = n - 1 - last_known_idx
                for j in range(last_known_idx + 1, n):
                    frac = (j - last_known_idx) / max(1, rem)
                    filled[j] = int(round(last_known_ts + frac * (segment_end_ms - last_known_ts)))
            return filled

    # Fallback: linear interpolation across segment audio duration
    if n == 1:
        return [segment_start_ms]
    return [
        int(round(segment_start_ms + (i / max(1, n - 1)) * dur))
        for i in range(n)
    ]


def normalize_segment_with_map(
    segment_id: int,
    raw_text: str,
    char_timestamps_ms: list[int],
) -> tuple[str, list[CharOrigin]]:
    """Normalize a single segment while keeping exact character origin mapping."""
    norm_chars: list[str] = []
    origins: list[CharOrigin] = []

    for raw_idx, ch in enumerate(raw_text):
        ts_ms = char_timestamps_ms[raw_idx] if raw_idx < len(char_timestamps_ms) else 0
        # Normalize single character with NFKC + casefold (may expand e.g. ligature or full-width)
        piece = unicodedata.normalize("NFKC", ch).casefold()
        cleaned = STRIP_CHARS_RE.sub("", piece)
        for out_ch in cleaned:
            norm_chars.append(out_ch)
            origins.append(
                CharOrigin(
                    segment_id=segment_id,
                    raw_start=raw_idx,
                    raw_end=raw_idx + 1,
                    audio_ms=ts_ms,
                )
            )
    return "".join(norm_chars), origins


def _merge_spans(origins: list[CharOrigin]) -> tuple[SegmentSpan, ...]:
    """Merge contiguous origins within each segment into clean raw highlight spans."""
    if not origins:
        return ()
    by_seg: dict[int, list[tuple[int, int]]] = {}
    seg_order: list[int] = []
    for o in origins:
        if o.segment_id not in by_seg:
            by_seg[o.segment_id] = []
            seg_order.append(o.segment_id)
        by_seg[o.segment_id].append((o.raw_start, o.raw_end))

    result: list[SegmentSpan] = []
    for seg_id in seg_order:
        ranges = sorted(by_seg[seg_id])
        # Cover full raw span from first matched char to last matched char in this segment
        # so inter-character punctuation/spaces inside e.g. "发 布 会" highlight cleanly as one unit.
        result.append(SegmentSpan(segment_id=seg_id, raw_start=ranges[0][0], raw_end=ranges[-1][1]))
    return tuple(result)


@dataclass
class CrossSegmentMatcher:
    """Stateful per-session matcher supporting cross-segment boundary detection and dedup."""

    max_tail_chars: int = 80
    _tail_norm: str = ""
    _tail_origins: list[CharOrigin] = field(default_factory=list)
    _segment_texts: dict[int, str] = field(default_factory=dict)
    _seen_keys: set[tuple[int, int, int]] = field(default_factory=set)
    _last_text_end_ms: int | None = None

    def break_continuity(self) -> None:
        """Do not join unrelated utterances. Keep the session's dedup history."""
        self._tail_norm = ""
        self._tail_origins.clear()
        self._segment_texts.clear()
        self._last_text_end_ms = None

    def reset(self) -> None:
        self.break_continuity()
        self._seen_keys.clear()

    def seed_seen(self, keys: list[tuple[int, int, int]]) -> None:
        self._seen_keys.update(keys)

    def match_segment(
        self,
        *,
        segment_id: int,
        raw_text: str,
        start_ms: int,
        end_ms: int,
        keywords: list[ActiveKeyword],
        token_timestamps_ms: list[tuple[str, int]] | None = None,
    ) -> list[MatchedHit]:
        """Match active keywords against [previous_tail + current_segment].

        Only emits hits that end inside the current segment and have not already
        been recorded for the same (keyword_id, start_segment_id, start_char_idx).
        """
        if self._last_text_end_ms is not None and start_ms - self._last_text_end_ms >= LONG_PAUSE_MS:
            self.break_continuity()
        self._segment_texts[segment_id] = raw_text
        # Bound cached texts to recent 20 segments
        if len(self._segment_texts) > 20:
            oldest = sorted(self._segment_texts.keys())[0]
            self._segment_texts.pop(oldest, None)

        char_ts = build_char_timeline(raw_text, start_ms, end_ms, token_timestamps_ms)
        cur_norm, cur_origins = normalize_segment_with_map(segment_id, raw_text, char_ts)
        if cur_norm:
            self._last_text_end_ms = end_ms

        prev_len = len(self._tail_norm)
        combined_norm = self._tail_norm + cur_norm
        combined_origins = self._tail_origins + cur_origins

        hits: list[MatchedHit] = []
        active_kws = [k for k in keywords if k.enabled and k.normalized]

        if cur_norm and active_kws:
            for kw in active_kws:
                needle = kw.normalized
                nlen = len(needle)
                search_start = max(0, prev_len - nlen + 1)
                while True:
                    idx = combined_norm.find(needle, search_start)
                    if idx == -1:
                        break
                    end_idx = idx + nlen  # exclusive
                    # Must include at least 1 character from the current segment
                    if end_idx > prev_len:
                        matched_origins = combined_origins[idx:end_idx]
                        first_origin = matched_origins[0]
                        last_origin = matched_origins[-1]
                        dedup_key = (kw.id, first_origin.segment_id, first_origin.raw_start)
                        if dedup_key not in self._seen_keys:
                            self._seen_keys.add(dedup_key)
                            spans = _merge_spans(matched_origins)
                            cross = first_origin.segment_id != last_origin.segment_id
                            matched_parts = [
                                self._segment_texts.get(sp.segment_id, "")[sp.raw_start : sp.raw_end]
                                for sp in spans
                            ]
                            matched_text = "".join(matched_parts)
                            snippet = self._build_snippet(spans, keyword_term=kw.term)
                            hits.append(
                                MatchedHit(
                                    keyword_id=kw.id,
                                    keyword_term=kw.term,
                                    notify=kw.notify,
                                    start_segment_id=first_origin.segment_id,
                                    end_segment_id=last_origin.segment_id,
                                    start_char_idx=first_origin.raw_start,
                                    end_char_idx=last_origin.raw_end,
                                    audio_ms=first_origin.audio_ms,
                                    matched_text=matched_text,
                                    snippet=snippet,
                                    cross_segment=cross,
                                    spans=spans,
                                )
                            )
                    # Advance by 1 so overlapping occurrences of the same keyword (e.g. "哈哈" in "哈哈哈") are found
                    search_start = idx + 1

        # Update sliding tail buffer
        if len(combined_norm) > self.max_tail_chars:
            keep_from = len(combined_norm) - self.max_tail_chars
            self._tail_norm = combined_norm[keep_from:]
            self._tail_origins = combined_origins[keep_from:]
        else:
            self._tail_norm = combined_norm
            self._tail_origins = combined_origins

        # Sort hits chronologically by audio_ms then raw_start
        hits.sort(key=lambda h: (h.audio_ms, h.start_segment_id, h.start_char_idx, h.keyword_id))
        return hits

    def _build_snippet(
        self,
        spans: tuple[SegmentSpan, ...],
        context_chars: int = 24,
        keyword_term: str = "",
    ) -> str:
        if not spans:
            return ""
        if len(spans) == 1:
            sp = spans[0]
            txt = self._segment_texts.get(sp.segment_id, "")
            left = max(0, sp.raw_start - context_chars)
            right = min(len(txt), sp.raw_end + context_chars)
            prefix = "…" if left > 0 else ""
            suffix = "…" if right < len(txt) else ""
            return f"{prefix}{txt[left:right]}{suffix}"

        parts: list[str] = []
        for idx, sp in enumerate(spans):
            txt = self._segment_texts.get(sp.segment_id, "")
            if idx == 0:
                left = max(0, sp.raw_start - context_chars)
                prefix = "…" if left > 0 else ""
                parts.append(f"{prefix}{txt[left:]}")
            elif idx == len(spans) - 1:
                right = min(len(txt), sp.raw_end + context_chars)
                suffix = "…" if right < len(txt) else ""
                parts.append(f"{txt[:right]}{suffix}")
            else:
                parts.append(txt)

        joined = parts[0]
        kw_has_space = any(ch.isspace() for ch in keyword_term)
        for part in parts[1:]:
            if not part:
                continue
            if not joined:
                joined = part
                continue
            need_space = (
                joined[-1].isascii()
                and joined[-1].isalnum()
                and part[0].isascii()
                and part[0].isalnum()
                and (kw_has_space or not keyword_term)
            )
            joined = f"{joined} {part}" if need_space else f"{joined}{part}"
        return joined

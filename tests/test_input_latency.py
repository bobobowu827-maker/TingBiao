"""Offline checks for E20's clock and receipt matching, using synthetic events."""
import wave

import pytest

from scripts.verify_input_latency import (
    TERMS, control_source, control_terms, direct_proof, source_times, summarize,
)


def test_browser_clock_uses_local_interpolation_http_uses_arrival():
    clock = [(0, 1900), (3300, 5300), (3500, 5600)]
    ref = [{"stopMs": 3400}]
    assert source_times(clock, ref, packet_clock=False) == [(5450, 300)]
    assert source_times(clock, ref, packet_clock=True) == [(5600, 300)]
    for invalid in (clock[:-1], clock[::-1], [(3440, 0), (4100, 150)]):
        with pytest.raises(ValueError):
            source_times(invalid, ref, packet_clock=False)


def test_duplicate_wrong_word_and_missing_slot_do_not_inflate_recall():
    labels = [{"slot": 1, "label": "价格", "offsetMs": 1000, "stopMs": 3000},
              {"slot": 2, "label": "发布会", "offsetMs": 34000, "stopMs": 37000}]
    def req(term, ms, signed=True):
        return {"body_without_sign": {"content": {"text": f"命中词：{term}\n录音位置：00:03\n"}},
                "received_rel_ms": ms, "signature_valid": signed, "path_matched": True}
    result = summarize(labels, [(5300, 100), (39000, 100)],
                       [{"keyword_term": "价格", "audio_ms": 3600},
                        {"keyword_term": "发布会", "audio_ms": 43000}],
                       [req("价格", 6800), req("价格", 7100), req("发布会", 9050, False)], 1200)
    assert result["received"] == result["recognized"] == 1
    assert result["missing_slots"] == [2]
    assert result["extra_receipts"] == 2
    assert result["duplicates"] == result["extra_hits"] == result["invalid_signatures"] == 1
    assert result["p95_ms"] == result["max_ms"] == 1500


def test_missed_all_has_no_fabricated_delays():
    results = summarize([{"slot": 1, "label": "价格", "offsetMs": 1000, "stopMs": 3000}],
                        [(3150, 15)], [], [], 0)
    assert results["p95_ms"] is None and results["median_ms"] is None
    assert results["missing_slots"] == [1]


def test_control_fixture_contains_target_terms_and_six_distinct_identifiers():
    b, terms = control_source()
    assert b.startswith(b"RIFF") and b[8:12] == b"WAVE"
    assert set(terms) == {"动物园", "大熊猫", "长颈鹿", "菠萝", "草莓", "西瓜"}
    assert set(terms).isdisjoint(TERMS)


def test_original_collision_stays_visible_and_cross_segment_leak_is_counted():
    _, terms = control_source()
    counts, old = control_terms([
        {"start_ms": 199200, "end_ms": 203000, "text": "香蕉间的心理发布会"},
    ], terms, 300)
    assert old[0]["slot"] == 7 and old[0]["term"] == "香蕉"
    assert not old[0]["exclusive_to_new_control"] and not any(counts.values())
    counts, leak = control_terms([
        {"start_ms": 5000, "end_ms": 5500, "text": "一起看大熊"},
        {"start_ms": 5500, "end_ms": 6000, "text": " 猫"},
    ], terms, 0)
    assert counts["大熊猫"] == 1 and leak[0]["exclusive_to_new_control"]
    assert (leak[0]["start_ms"], leak[0]["end_ms"]) == (5000, 6000)


@pytest.mark.parametrize("suffix,passed", [
    (b"", True), (bytes(42), True), (b"\x01\x00", False),
])
def test_direct_requires_exact_pcm_and_only_silence_at_stop(tmp_path, suffix, passed):
    original = b"\x00\x08\x00\x35"
    path = tmp_path / "captured.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(original + suffix)
    assert direct_proof(path, original)["passed"] is passed
    assert not direct_proof(path, bytes(len(original)))["passed"]
    assert not direct_proof(path, original + bytes(100))["passed"]

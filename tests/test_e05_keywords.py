"""Tests for E05: Keyword CRUD, normalization, cross-segment matching, dedup, live edits."""

from __future__ import annotations

import pytest

from tingbiao.keywords import ActiveKeyword, CrossSegmentMatcher, normalize_for_matching, validate_keyword_term


def test_e05_normalization_and_validation():
    assert normalize_for_matching("发布会") == "发布会"
    assert normalize_for_matching("发 布 会") == "发布会"
    assert normalize_for_matching("发，布、会！") == "发布会"
    assert normalize_for_matching("ＰＲＯ") == "pro"
    assert normalize_for_matching("iPhone 16 Pro") == "iphone16pro"

    with pytest.raises(ValueError):
        validate_keyword_term("")
    with pytest.raises(ValueError):
        validate_keyword_term("   ，。！？  ")


def test_e05_cross_segment_overlapping_repeated_english_fullwidth():
    kws = [
        ActiveKeyword(id=1, term="发布会", normalized="发布会", notify=True),
        ActiveKeyword(id=2, term="发布", normalized="发布", notify=False),
        ActiveKeyword(id=3, term="Pro", normalized="pro", notify=True),
        ActiveKeyword(id=4, term="价格", normalized="价格", notify=True),
    ]
    matcher = CrossSegmentMatcher()

    # Segment 1 ends mid-word: "新品发" + repeated "价格" + fullwidth "Ｐｒｏ" + spaces/punctuation
    hits1 = matcher.match_segment(
        segment_id=10,
        raw_text="先看价 格，再看价，格，Ｐｒｏ版马上发",
        start_ms=1000,
        end_ms=5000,
        keywords=kws,
    )
    terms1 = [h.keyword_term for h in hits1]
    assert terms1.count("价格") == 2
    assert terms1.count("Pro") == 1
    assert "发布会" not in terms1

    # Segment 2 starts with "布会" -> completes cross-segment "发布" AND "发布会"!
    hits2 = matcher.match_segment(
        segment_id=11,
        raw_text="布会现场公布了最终价格",
        start_ms=5000,
        end_ms=8000,
        keywords=kws,
    )
    by_term = {h.keyword_term: h for h in hits2}
    assert "发布会" in by_term
    assert "发布" in by_term
    assert "价格" in by_term

    # Cross-segment hit must anchor back to start_segment_id=10 and its word-start audio_ms (<5000ms)
    h_cross = by_term["发布会"]
    assert h_cross.cross_segment is True
    assert h_cross.start_segment_id == 10
    assert h_cross.end_segment_id == 11
    assert h_cross.audio_ms <= 5000
    assert len(h_cross.spans) == 2
    assert h_cross.spans[0].segment_id == 10
    assert h_cross.spans[1].segment_id == 11

    # Re-matching the exact same segment (e.g. reconnect/replay) MUST NOT duplicate hits
    dup_hits = matcher.match_segment(
        segment_id=11,
        raw_text="布会现场公布了最终价格",
        start_ms=5000,
        end_ms=8000,
        keywords=kws,
    )
    assert dup_hits == []


def test_e05_keyword_api_crud_duplicates_and_online_edit_preserves_history(app_client):
    client, app, _cfg = app_client

    # Default notify=False ("仅标记")
    r1 = client.post("/api/keywords", json={"term": "发布会"})
    assert r1.status_code == 201
    kw1 = r1.json()["keyword"]
    assert kw1["notify"] is False
    assert kw1["enabled"] is True

    # Reject equivalent duplicates (spaces / punctuation / full-width / case)
    r_dup1 = client.post("/api/keywords", json={"term": "发 布 会"})
    assert r_dup1.status_code == 400

    r2 = client.post("/api/keywords", json={"term": "Pro", "notify": True})
    assert r2.status_code == 201
    r_dup2 = client.post("/api/keywords", json={"term": "ｐｒｏ"})
    assert r_dup2.status_code == 400

    # Reject empty/punctuation-only
    assert client.post("/api/keywords", json={"term": "   "}).status_code == 400
    assert client.post("/api/keywords", json={"term": "，。！"}).status_code == 400

    # Edit, pause, resume, delete
    kid = kw1["id"]
    upd = client.patch(f"/api/keywords/{kid}", json={"term": "秋季发布会", "notify": True, "enabled": False})
    assert upd.status_code == 200
    assert upd.json()["keyword"]["term"] == "秋季发布会"
    assert upd.json()["keyword"]["notify"] is True
    assert upd.json()["keyword"]["enabled"] is False

    resumed = client.patch(f"/api/keywords/{kid}", json={"enabled": True})
    assert resumed.status_code == 200
    assert resumed.json()["keyword"]["enabled"] is True

    # Historical hits are NOT rewritten when a keyword is edited or deleted
    db = app.state.db
    wav_p = app.state.settings.recordings_dir / "s_hist_kw_test.wav"
    wav_p.write_bytes(b"RIFF" + b"\x00" * 60)
    db.create_session(
        session_id="s_hist_kw_test",
        source_type="tab_audio",
        source_label="历史不变测试",
        audio_path=wav_p,
        status="completed",
    )
    seg = db.add_segment(session_id="s_hist_kw_test", seq=1, text="秋季发布会开始", start_ms=0, end_ms=2000)
    matcher = CrossSegmentMatcher()
    hits = matcher.match_segment(
        segment_id=seg["id"],
        raw_text=seg["text"],
        start_ms=0,
        end_ms=2000,
        keywords=db.get_active_keywords(),
    )
    db.add_hits("s_hist_kw_test", hits)

    # Delete keyword now — history hit MUST remain intact
    assert client.delete(f"/api/keywords/{kid}").status_code == 200
    detail = client.get("/api/sessions/s_hist_kw_test").json()
    assert len(detail["hits"]) == 1
    assert detail["hits"][0]["keyword_term"] == "秋季发布会"

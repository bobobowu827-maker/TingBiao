"""Tests for E07: Feishu official URL allowlist, HMAC-SHA256, cooldown, merge, retries, redaction."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tingbiao.db import Database
from tingbiao.feishu import BilibiliRoomLink, FeishuNotifier, build_feishu_payload, compute_feishu_sign
from tingbiao.security import redact_secrets, validate_feishu_webhook_url
from scripts.feishu_receipt import visible_text


@pytest.mark.parametrize("url", [
    None, "http://live.bilibili.com/6", "https://live.bilibili.com/6?auth_key=test",
    "https://live.bilibili.com.evil.test/6", "https://live.bilibili.com/6#private",
    "https://live.bilibili.com/0", "https://live.bilibili.com/１２３",
    "https://live.bilibili.com/1\nhttps://example.org", "https://live.bilibili.com/1/path",
])
def test_link_requires_a_canonical_room_url(url):
    assert BilibiliRoomLink.from_source(url) is None


def test_room_metadata_is_plain_text_not_markup():
    room = BilibiliRoomLink(
        "6", '小明<at user_id="all">All</at>\n\u202e', '甲 & 乙 · [跳转](https://example.org)'
    )
    body = build_feishu_payload(title="【听标提醒】", lines=["命中词：价格"], room=room)
    post = body["content"]["post"]["zh_cn"]
    assert post["title"] == "【听标提醒】小明"
    assert post["content"][0][0]["text"].startswith("甲 & 乙 · [跳转]")
    nodes = [node for row in post["content"] for node in row]
    assert [node["tag"] for node in nodes] == ["a", "text"]
    assert [node["href"] for node in nodes if "href" in node] == ["https://live.bilibili.com/6"]


@pytest.mark.asyncio
async def test_private_preview_has_one_signed_request_and_no_clip(tmp_path, mock_feishu_server):
    db = Database(tmp_path / "t.db", tmp_path / "rec")
    notifier = FeishuNotifier(db, allow_test_loopback=True)
    db.save_feishu_config(
        webhook_url=mock_feishu_server.url, secret=mock_feishu_server.secret, cooldown_sec=60
    )
    try:
        rec = await notifier.send_test_message(room=BilibiliRoomLink("6", "甲", "乙"))
        assert rec["status"] == "sent" and rec["attempts"] == 1
        assert len(mock_feishu_server.requests) == 1
        req = mock_feishu_server.requests[0]
        assert req["sign_ok"]
        assert req["body"]["content"]["post"]["zh_cn"] == {
            "title": "【听标测试】甲",
            "content": [
                [{"tag": "a", "text": "乙  ·  进入直播间 →", "href": "https://live.bilibili.com/6"}],
                [{"tag": "text", "text": "示例词：发布会"}],
            ],
        }
    finally:
        await notifier.stop()
        db.close()


def test_e07_official_webhook_url_validation():
    ok1 = validate_feishu_webhook_url("https://open.feishu.cn/open-apis/bot/v2/hook/abc12345-def6-7890")
    assert ok1.startswith("https://open.feishu.cn/")
    ok2 = validate_feishu_webhook_url("https://open.larksuite.com/open-apis/bot/v2/hook/abc12345-def6")
    assert ok2.startswith("https://open.larksuite.com/")

    # Production MUST reject arbitrary URLs, http, query params, and localhost
    for bad in [
        "http://open.feishu.cn/open-apis/bot/v2/hook/abc12345",
        "https://evil.com/open-apis/bot/v2/hook/abc12345",
        "http://127.0.0.1:9999/hook",
        "https://open.feishu.cn/wrong/path",
        "https://open.feishu.cn/open-apis/bot/v2/hook/abc12345?x=1",
    ]:
        with pytest.raises(ValueError):
            validate_feishu_webhook_url(bad, allow_test_loopback=False)

    # Redaction hides webhook token and secret
    secret = "my_super_secret_signing_key"
    raw = f"error posting to https://open.feishu.cn/open-apis/bot/v2/hook/tok_secret_9999 with {secret}"
    redacted = redact_secrets(raw, [secret])
    assert "tok_secret_9999" not in redacted
    assert secret not in redacted


def test_e07_feishu_config_never_echoes_secret_or_full_url(app_client):
    client, _app, _cfg = app_client
    url = "https://open.feishu.cn/open-apis/bot/v2/hook/secret_token_987654321"
    secret = "very_private_hmac_key"

    r = client.put("/api/feishu/config", json={"webhook_url": url, "secret": secret, "cooldown_sec": 45})
    assert r.status_code == 200
    body = r.text
    assert secret not in body
    assert "secret_token_987654321" not in body
    assert r.json()["feishu"]["configured"] is True
    assert r.json()["feishu"]["has_secret"] is True

    # GET config also never leaks secret or full URL
    r2 = client.get("/api/feishu/config")
    assert secret not in r2.text
    assert "secret_token_987654321" not in r2.text


@pytest.mark.asyncio
async def test_e07_mock_delivery_hmac_merge_cooldown_retries_and_business_errors(
    tmp_path: Path, mock_feishu_server
):
    db = Database(tmp_path / "t.db", tmp_path / "rec")
    sid = "s_feishu_test_01"
    db.create_session(
        session_id=sid,
        source_type="bilibili",
        source_label="科技直播间",
        source_url="https://live.bilibili.com/12345678",
        room_id="12345678",
        audio_path=tmp_path / "rec" / f"{sid}.wav",
        status="recording",
    )

    notifier = FeishuNotifier(
        db,
        allow_test_loopback=True,
        http_timeout_sec=3.0,
        retry_delays_sec=(0.05, 0.05),
    )
    await notifier.start()

    try:
        # 1. Unconfigured status when alert keyword hits
        recs0 = await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="科技直播间",
            source_url="https://live.bilibili.com/12345678",
            segment_text="发布会价格来了",
            hits=[{"id": 1, "keyword_id": 1, "keyword_term": "发布会", "notify": True, "audio_ms": 2000}],
        )
        assert recs0[0]["status"] == "unconfigured"

        # Configure mock Feishu with HMAC secret and 60s cooldown
        db.save_feishu_config(webhook_url=mock_feishu_server.url, secret=mock_feishu_server.secret, cooldown_sec=60)

        # 2. Test message succeeds & verifies HMAC
        test_rec = await notifier.send_test_message()
        assert test_rec["status"] == "sent"
        assert test_rec["http_status"] == 200
        assert test_rec["feishu_code"] == 0
        assert mock_feishu_server.requests[-1]["sign_ok"] is True

        # 3. Multiple alert keywords in one finalized segment merge into ONE Feishu message;
        #    silent keyword (notify=False) does NOT trigger!
        await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="科技直播间",
            source_url="https://live.bilibili.com/12345678",
            segment_text="今天发布会公布了最终价格和Pro版本",
            room_anchor="主播 · 甲",
            room_title="今天的发布会",
            hits=[
                {"id": 2, "keyword_id": 1, "keyword_term": "发布会", "notify": True, "audio_ms": 5000},
                {"id": 3, "keyword_id": 2, "keyword_term": "价格", "notify": True, "audio_ms": 6200},
                {"id": 4, "keyword_id": 3, "keyword_term": "Pro", "notify": False, "audio_ms": 7000},
            ],
            asr_latency_ms=320,
        )
        await notifier.wait_idle(timeout=3.0)
        assert len(mock_feishu_server.requests) == 2  # 1 test + 1 merged alert
        body = mock_feishu_server.requests[-1]["body"]
        assert body["msg_type"] == "post"
        post = body["content"]["post"]["zh_cn"]
        merged_txt = visible_text(body)
        assert "发布会、价格" in merged_txt
        assert post["title"] == "【听标提醒】主播 · 甲"
        assert post["content"][0] == [
            {"tag": "a", "text": "今天的发布会  ·  进入直播间 →", "href": "https://live.bilibili.com/12345678"}
        ]
        assert mock_feishu_server.requests[-1]["sign_ok"] is True

        # 4. Cooldown: "价格" within 60s -> cooled_down, while OTHER alert keyword "优惠码" still sends!
        recs_cd = await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="科技直播间",
            source_url="https://live.bilibili.com/12345678",
            segment_text="价格优惠码马上发",
            hits=[
                {"id": 5, "keyword_id": 2, "keyword_term": "价格", "notify": True, "audio_ms": 12000},
                {"id": 6, "keyword_id": 4, "keyword_term": "优惠码", "notify": True, "audio_ms": 12500},
            ],
        )
        await notifier.wait_idle(timeout=3.0)
        statuses = {tuple(r["keywords"]): r["status"] for r in recs_cd}
        assert statuses[("价格",)] == "cooled_down"
        assert len(mock_feishu_server.requests) == 3  # 优惠码 sent!

        # 5. Rate limit (HTTP 429) retries and succeeds on 2nd attempt
        mock_feishu_server.response_queue.append((429, {"code": 11232, "msg": "rate limit"}))
        mock_feishu_server.response_queue.append((200, {"code": 0, "msg": "ok"}))
        await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="科技直播间",
            source_url=None,
            segment_text="抽奖开始",
            hits=[{"id": 7, "keyword_id": 5, "keyword_term": "抽奖", "notify": True, "audio_ms": 20000}],
        )
        await notifier.wait_idle(timeout=3.0)
        latest = db.list_notifications(session_id=sid, limit=1)[0]
        assert latest["status"] == "sent"
        assert latest["attempts"] == 2

        # 6. Non-zero Feishu business error (code=19021 invalid sign) fails cleanly without infinite spam
        mock_feishu_server.response_queue.append((200, {"code": 19021, "msg": "sign match fail"}))
        await notifier.dispatch_segment_hits(
            session_id=sid,
            source_label="科技直播间",
            source_url=None,
            segment_text="现货开售",
            hits=[{"id": 8, "keyword_id": 6, "keyword_term": "现货", "notify": True, "audio_ms": 25000}],
        )
        await notifier.wait_idle(timeout=3.0)
        latest_err = db.list_notifications(session_id=sid, limit=1)[0]
        assert latest_err["status"] == "failed"
        assert latest_err["feishu_code"] == 19021
        assert latest_err["attempts"] == 1  # No retry on non-retryable auth/sign error
        assert mock_feishu_server.secret not in latest_err["error_message"]
    finally:
        await notifier.stop()
        db.close()

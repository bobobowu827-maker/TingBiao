"""Isolated timeliness, concurrency, rate-limit, cancellation & resilience tests for FeishuNotifier."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from tingbiao.db import Database
from tingbiao.feishu import FeishuNotifier

MOCK_WEBHOOK_URL = "http://127.0.0.1:18080/hook/mock-primary"
MOCK_WEBHOOK_URL_ALT = "http://127.0.0.1:18080/hook/mock-secondary"
MOCK_SECRET = "mock_feishu_hmac_secret_for_tests"


def _add_session(db: Database, tmp_path: Path, session_id: str, label: str = "测试直播间") -> None:
    db.create_session(
        session_id=session_id,
        source_type="bilibili",
        source_label=label,
        source_url="https://live.bilibili.com/12345678",
        room_id="12345678",
        audio_path=tmp_path / "rec" / f"{session_id}.wav",
        status="recording",
    )


def _setup_db_and_session(
    tmp_path: Path,
    session_id: str = "s_timeliness_01",
    *,
    webhook_url: str = MOCK_WEBHOOK_URL,
    secret: str = MOCK_SECRET,
    cooldown_sec: int = 60,
) -> Database:
    db = Database(tmp_path / "t.db", tmp_path / "rec", tmp_path / "exp")
    _add_session(db, tmp_path, session_id, label="及时性回归测试直播间")
    if webhook_url:
        db.save_feishu_config(webhook_url=webhook_url, secret=secret, cooldown_sec=cooldown_sec)
    return db


def _make_hit(hit_id: int, keyword_id: int, term: str, audio_ms: int = 1000) -> dict[str, Any]:
    return {
        "id": hit_id,
        "keyword_id": keyword_id,
        "keyword_term": term,
        "notify": True,
        "audio_ms": audio_ms,
    }


def _request_text(request: httpx.Request) -> str:
    payload = json.loads(request.content.decode("utf-8"))
    return str(payload.get("content", {}).get("text", ""))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["read_timeout", "write_timeout", "lost_response", "missing_code",
                                  "boolean_code", "float_code", "empty response", "rate_then_lost"])
async def test_lost_receipt_does_not_duplicate_or_block_the_next_mention(tmp_path: Path, kind):
    sid = "s_lost_receipt"
    db = _setup_db_and_session(tmp_path, sid)
    accepted = []
    calls = 0

    async def handler(request: httpx.Request):
        nonlocal calls
        calls += 1
        if kind == "rate_then_lost" and calls == 1:
            return httpx.Response(429, json={"code": 11232})
        accepted.append(_request_text(request))
        if len(accepted) > 1:
            return httpx.Response(200, json={"StatusCode": "0"})
        if kind in {"read_timeout", "rate_then_lost"}:
            raise httpx.ReadTimeout(MOCK_SECRET, request=request)
        if kind == "write_timeout":
            raise httpx.WriteTimeout(MOCK_SECRET, request=request)
        if kind == "lost_response":
            raise httpx.RemoteProtocolError(MOCK_SECRET, request=request)
        if kind == "empty response":
            return httpx.Response(204)
        code = {"boolean_code": False, "float_code": 0.2, "missing_code": None}[kind]
        return httpx.Response(200, json={"code": code})

    notifier = FeishuNotifier(db, allow_test_loopback=True, retry_delays_sec=(0.01,))
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await notifier.start()
    try:
        for i, text in enumerate(["第一次谈价格", "第二次谈价格"], 1):
            await notifier.dispatch_segment_hits(
                session_id=sid, source_label="本机测试", source_url=None, segment_text=text,
                hits=[_make_hit(i, 1, "价格", i * 1000)],
            )
            await notifier.wait_idle(timeout=1.0)
            assert len(accepted) == i and text in accepted[-1]
            latest = db.list_notifications(session_id=sid, limit=1)[0]
            if i == 1:
                assert latest["status"] == "uncertain"
                assert latest["attempts"] == (2 if kind == "rate_then_lost" else 1)
                assert "不再自动重发" in latest["error_message"]
                assert MOCK_SECRET not in str(latest)
                if kind == "rate_then_lost":
                    assert latest["http_status"] is None and latest["feishu_code"] is None
            else:
                assert latest["status"] == "sent"
        db.recover_stale_notifications()
        assert [item["status"] for item in db.list_notifications(session_id=sid)] == ["sent", "uncertain"]
    finally:
        await notifier.stop()
        db.close()


@pytest.mark.asyncio
async def test_connection_timeout_retries_but_manual_test_explains_missing_reply(tmp_path: Path):
    sid = "s_timeout_before_sending"
    db = _setup_db_and_session(tmp_path, sid)
    calls = []

    async def handler(request: httpx.Request):
        calls.append(_request_text(request))
        if len(calls) == 1:
            raise httpx.ConnectTimeout(MOCK_SECRET, request=request)
        if len(calls) == 2:
            return httpx.Response(200, json={"code": 0})
        raise httpx.ReadError(MOCK_SECRET, request=request)

    notifier = FeishuNotifier(db, allow_test_loopback=True, retry_delays_sec=(0.01,))
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await notifier.start()
    try:
        await notifier.dispatch_segment_hits(
            session_id=sid, source_label="模拟直播", source_url=None,
            segment_text="价格", hits=[_make_hit(1, 1, "价格")],
        )
        await notifier.wait_idle(timeout=1.0)
        rec = db.list_notifications(session_id=sid)[0]
        assert rec["status"] == "sent" and rec["attempts"] == 2
        assert len(calls) == 2 and calls[0] == calls[1]
        result = await notifier.send_test_message()
        assert len(calls) == 3 and result["status"] == "uncertain"
        assert MOCK_SECRET not in str(result)
    finally:
        await notifier.stop()
        db.close()


@pytest.mark.asyncio
async def test_feishu_slow_request_does_not_block_new_keyword_alert(tmp_path: Path):
    """Keyword A stuck in a slow request must not delay keyword B's first alert past 1s or until A unblocks."""
    db = _setup_db_and_session(tmp_path, "s_slow_ab")
    a_entered = asyncio.Event()
    a_release = asyncio.Event()
    b_started = asyncio.Event()

    timings: dict[str, float] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        text = _request_text(request)
        if "关键词A" in text:
            timings["a_started"] = time.monotonic()
            a_entered.set()
            try:
                await asyncio.wait_for(a_release.wait(), timeout=2.5)
            except asyncio.TimeoutError:
                pass
            timings["a_unblocked"] = time.monotonic()
            return httpx.Response(200, json={"code": 0, "msg": "ok"})

        if "关键词B" in text:
            timings["b_started"] = time.monotonic()
            b_started.set()
            return httpx.Response(200, json={"code": 0, "msg": "ok"})

        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    notifier = FeishuNotifier(
        db,
        allow_test_loopback=True,
        http_timeout_sec=5.0,
        retry_delays_sec=(1.0, 2.5),
    )
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=5.0)
    await notifier.start()
    try:
        await notifier.dispatch_segment_hits(
            session_id="s_slow_ab",
            source_label="及时性回归测试直播间",
            source_url=None,
            segment_text="命中关键词A慢请求",
            hits=[_make_hit(1, 1, "关键词A", 1000)],
        )
        await asyncio.wait_for(a_entered.wait(), timeout=1.0)

        b_enqueued = time.monotonic()
        await notifier.dispatch_segment_hits(
            session_id="s_slow_ab",
            source_label="及时性回归测试直播间",
            source_url=None,
            segment_text="命中关键词B应立即发送",
            hits=[_make_hit(2, 2, "关键词B", 2000)],
        )

        async def _release_a_later() -> None:
            await asyncio.sleep(1.5)
            a_release.set()

        releaser = asyncio.create_task(_release_a_later())
        try:
            await asyncio.wait_for(b_started.wait(), timeout=3.0)
            b_dispatch_delay = timings["b_started"] - b_enqueued
            a_release.set()
            await notifier.wait_idle(timeout=3.0)
        finally:
            if not releaser.done():
                releaser.cancel()
            await asyncio.gather(releaser, return_exceptions=True)

        assert "a_unblocked" in timings
        assert b_dispatch_delay < 1.0, (
            f"Keyword B took {b_dispatch_delay:.3f}s to start while A was slow (must be < 1.0s)"
        )
        assert timings["b_started"] < timings["a_unblocked"], (
            f"Keyword B started at {timings['b_started']:.3f}s, not before A unblocked at "
            f"{timings['a_unblocked']:.3f}s"
        )

        notifs = db.list_notifications(session_id="s_slow_ab", limit=10)
        by_kw = {tuple(n["keywords"]): n for n in notifs}
        assert by_kw[("关键词B",)]["status"] == "sent"
        assert by_kw[("关键词A",)]["status"] == "sent"
    finally:
        await notifier.stop()
        db.close()


@pytest.mark.asyncio
async def test_feishu_single_5xx_backoff_does_not_block_new_keyword_alert(tmp_path: Path):
    """Keyword A in ordinary 5xx retry backoff (1.0s/2.5s) must not block keyword B's first alert."""
    db = _setup_db_and_session(tmp_path, "s_5xx_ab")
    a_first_failed = asyncio.Event()
    b_started = asyncio.Event()

    a_attempts = 0
    timings: dict[str, float] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal a_attempts
        text = _request_text(request)
        if "关键词A" in text:
            a_attempts += 1
            if a_attempts == 1:
                timings["a_attempt1"] = time.monotonic()
                a_first_failed.set()
                return httpx.Response(500, json={"code": 500, "msg": "internal error"})
            timings["a_attempt2"] = time.monotonic()
            return httpx.Response(200, json={"code": 0, "msg": "ok"})

        if "关键词B" in text:
            timings["b_started"] = time.monotonic()
            b_started.set()
            return httpx.Response(200, json={"code": 0, "msg": "ok"})

        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    notifier = FeishuNotifier(
        db,
        allow_test_loopback=True,
        http_timeout_sec=5.0,
        retry_delays_sec=(1.2, 2.5),
    )
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=5.0)
    await notifier.start()
    try:
        await notifier.dispatch_segment_hits(
            session_id="s_5xx_ab",
            source_label="及时性回归测试直播间",
            source_url=None,
            segment_text="命中关键词A触发500退避",
            hits=[_make_hit(1, 1, "关键词A", 1000)],
        )
        await asyncio.wait_for(a_first_failed.wait(), timeout=1.0)
        await asyncio.sleep(0.05)

        b_enqueued = time.monotonic()
        await notifier.dispatch_segment_hits(
            session_id="s_5xx_ab",
            source_label="及时性回归测试直播间",
            source_url=None,
            segment_text="命中关键词B应立即发送",
            hits=[_make_hit(2, 2, "关键词B", 2000)],
        )

        await asyncio.wait_for(b_started.wait(), timeout=3.0)
        b_dispatch_delay = timings["b_started"] - b_enqueued
        await notifier.wait_idle(timeout=4.0)

        assert "a_attempt2" in timings
        assert b_dispatch_delay < 1.0, (
            f"Keyword B took {b_dispatch_delay:.3f}s to start while A was in 5xx backoff (must be < 1.0s)"
        )
        assert timings["b_started"] < timings["a_attempt2"], (
            f"Keyword B started at {timings['b_started']:.3f}s, not before A's 2nd attempt at "
            f"{timings['a_attempt2']:.3f}s"
        )

        notifs = db.list_notifications(session_id="s_5xx_ab", limit=10)
        by_kw = {tuple(n["keywords"]): n for n in notifs}
        assert by_kw[("关键词B",)]["status"] == "sent"
        assert by_kw[("关键词A",)]["status"] == "sent"
        assert by_kw[("关键词A",)]["attempts"] == 2
    finally:
        await notifier.stop()
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rl_status,rl_body",
    [
        (429, {"code": 11232, "msg": "too many requests"}),
        (200, {"code": 11232, "msg": "frequency limit"}),
    ],
)
async def test_feishu_global_rate_limit_backoff_throttles_other_keywords(
    tmp_path: Path,
    rl_status: int,
    rl_body: dict[str, Any],
):
    """On HTTP 429 or Feishu rate-limit business code, global backoff must prevent B from bypassing limits."""
    db = _setup_db_and_session(tmp_path, "s_rl_ab")
    a_rl_hit = asyncio.Event()
    a_calls = 0
    timings: dict[str, float] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal a_calls
        text = _request_text(request)
        if "限流词A" in text:
            a_calls += 1
            if a_calls == 1:
                timings["a_rl"] = time.monotonic()
                a_rl_hit.set()
                return httpx.Response(rl_status, json=rl_body)
            timings["a_retry"] = time.monotonic()
            return httpx.Response(200, json={"code": 0, "msg": "ok"})
        if "新词B" in text:
            timings["b_started"] = time.monotonic()
            return httpx.Response(200, json={"code": 0, "msg": "ok"})
        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    backoff_sec = 0.45
    notifier = FeishuNotifier(
        db,
        allow_test_loopback=True,
        http_timeout_sec=5.0,
        retry_delays_sec=(backoff_sec, 0.5),
    )
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=5.0)
    await notifier.start()
    try:
        await notifier.dispatch_segment_hits(
            session_id="s_rl_ab",
            source_label="及时性回归测试直播间",
            source_url=None,
            segment_text="限流词A触发全局限流",
            hits=[_make_hit(1, 1, "限流词A", 1000)],
        )
        await asyncio.wait_for(a_rl_hit.wait(), timeout=1.0)
        await asyncio.sleep(0.03)

        await notifier.dispatch_segment_hits(
            session_id="s_rl_ab",
            source_label="及时性回归测试直播间",
            source_url=None,
            segment_text="新词B在限流窗口内命中",
            hits=[_make_hit(2, 2, "新词B", 2000)],
        )
        await notifier.wait_idle(timeout=3.0)

        assert "b_started" in timings
        gap = timings["b_started"] - timings["a_rl"]
        assert gap >= backoff_sec - 0.06, (
            f"Keyword B fired only {gap:.3f}s after rate limit (expected >= {backoff_sec - 0.06:.2f}s)"
        )
        notifs = db.list_notifications(session_id="s_rl_ab", limit=10)
        by_kw = {tuple(n["keywords"]): n for n in notifs}
        assert by_kw[("限流词A",)]["status"] == "sent"
        assert by_kw[("新词B",)]["status"] == "sent"
    finally:
        await notifier.stop()
        db.close()


@pytest.mark.asyncio
async def test_feishu_bounded_concurrency_and_no_unbounded_tasks(tmp_path: Path):
    """Concurrent deliveries must stay strictly bounded by max_concurrency with no unbounded asyncio tasks."""
    db = _setup_db_and_session(tmp_path, "s_bound_conc")
    max_conc = 3
    total_alerts = 10

    release_gate = asyncio.Event()
    reached_limit = asyncio.Event()
    in_flight = 0
    peak_in_flight = 0
    completed = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak_in_flight, completed
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        if in_flight >= max_conc:
            reached_limit.set()
        try:
            await asyncio.wait_for(release_gate.wait(), timeout=3.0)
        finally:
            in_flight -= 1
            completed += 1
        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    notifier = FeishuNotifier(
        db,
        allow_test_loopback=True,
        http_timeout_sec=5.0,
        retry_delays_sec=(0.05, 0.05),
        max_concurrency=max_conc,
    )
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=5.0)
    await notifier.start()
    try:
        baseline_tasks = len(asyncio.all_tasks())
        for idx in range(1, total_alerts + 1):
            await notifier.dispatch_segment_hits(
                session_id="s_bound_conc",
                source_label="并发上限测试",
                source_url=None,
                segment_text=f"触发词{idx}",
                hits=[_make_hit(idx, idx, f"触发词{idx}", idx * 1000)],
            )

        await asyncio.wait_for(reached_limit.wait(), timeout=1.0)
        await asyncio.sleep(0.05)

        assert peak_in_flight == max_conc
        assert len(notifier._worker_tasks) == max_conc
        # Only worker tasks + at most max_conc active request tasks exist; never grows with total_alerts
        assert len(asyncio.all_tasks()) - baseline_tasks <= max_conc + 1

        release_gate.set()
        await notifier.wait_idle(timeout=3.0)

        assert completed == total_alerts
        assert len(notifier._active_deliveries) == 0
        notifs = db.list_notifications(session_id="s_bound_conc", limit=20)
        assert len(notifs) == total_alerts
        assert all(n["status"] == "sent" for n in notifs)
    finally:
        release_gate.set()
        await notifier.stop()
        db.close()


@pytest.mark.asyncio
async def test_feishu_stale_backlog_expires_without_burst_sending(tmp_path: Path):
    """Long-queued backlog alerts must expire instead of burst-sending stale messages once workers unblock."""
    db = _setup_db_and_session(tmp_path, "s_stale_backlog")
    block_gate = asyncio.Event()
    two_blocked = asyncio.Event()
    blocked_count = 0
    sent_terms: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal blocked_count
        text = _request_text(request)
        if "阻塞词" in text:
            blocked_count += 1
            if blocked_count >= 2:
                two_blocked.set()
            await asyncio.wait_for(block_gate.wait(), timeout=3.0)
        sent_terms.append(text)
        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    notifier = FeishuNotifier(
        db,
        allow_test_loopback=True,
        http_timeout_sec=5.0,
        retry_delays_sec=(0.05, 0.05),
        max_concurrency=2,
        max_delivery_age_sec=0.30,
    )
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=5.0)
    await notifier.start()
    try:
        # Occupy both workers with slow requests
        for i in (1, 2):
            await notifier.dispatch_segment_hits(
                session_id="s_stale_backlog",
                source_label="积压陈旧测试",
                source_url=None,
                segment_text=f"阻塞词{i}",
                hits=[_make_hit(i, i, f"阻塞词{i}", i * 1000)],
            )
        await asyncio.wait_for(two_blocked.wait(), timeout=1.0)

        # Queue 5 backlog alerts while workers are blocked
        for i in range(3, 8):
            await notifier.dispatch_segment_hits(
                session_id="s_stale_backlog",
                source_label="积压陈旧测试",
                source_url=None,
                segment_text=f"积压旧词{i}",
                hits=[_make_hit(i, i, f"积压旧词{i}", i * 1000)],
            )

        # Wait past max_delivery_age_sec so the 5 queued alerts become stale
        await asyncio.sleep(0.38)
        block_gate.set()
        await notifier.wait_idle(timeout=3.0)

        # None of the 5 stale queued alerts should have been sent over HTTP
        for i in range(3, 8):
            assert not any(f"积压旧词{i}" in t for t in sent_terms), f"Stale alert 积压旧词{i} must not be sent"

        notifs = db.list_notifications(session_id="s_stale_backlog", limit=20)
        by_kw = {tuple(n["keywords"]): n for n in notifs}
        for i in range(3, 8):
            assert by_kw[(f"积压旧词{i}",)]["status"] == "failed"
            assert "陈旧" in by_kw[(f"积压旧词{i}",)]["error_message"]

        # Cooldown for expired keyword must be released, so a fresh hit sends immediately!
        recs = await notifier.dispatch_segment_hits(
            session_id="s_stale_backlog",
            source_label="积压陈旧测试",
            source_url=None,
            segment_text="积压旧词3再次实时命中",
            hits=[_make_hit(99, 3, "积压旧词3", 99000)],
        )
        assert recs[0]["status"] == "pending"
        await notifier.wait_idle(timeout=2.0)
        latest = db.list_notifications(session_id="s_stale_backlog", limit=1)[0]
        assert latest["status"] == "sent"
        assert latest["keywords"] == ["积压旧词3"]
    finally:
        block_gate.set()
        await notifier.stop()
        db.close()


@pytest.mark.asyncio
async def test_feishu_cancel_multiple_concurrent_blocked_and_retrying_notifications(tmp_path: Path):
    """Session cancel, config replace/clear, and stop must abort ALL concurrent blocked/retrying/queued tasks."""
    db = _setup_db_and_session(tmp_path, "s_cancel_target")
    _add_session(db, tmp_path, "s_keep_alive", label="保留会话")
    _add_session(db, tmp_path, "s_cfg_replace", label="配置替换会话")
    _add_session(db, tmp_path, "s_stop_target", label="停止服务会话")

    slow_gate = asyncio.Event()
    keep_gate = asyncio.Event()
    events_ready: dict[str, asyncio.Event] = {
        "slow1": asyncio.Event(),
        "slow2": asyncio.Event(),
        "retry1": asyncio.Event(),
        "retry2": asyncio.Event(),
        "keep": asyncio.Event(),
        "cfg_slow": asyncio.Event(),
        "cfg_retry": asyncio.Event(),
        "stop_slow": asyncio.Event(),
        "stop_retry": asyncio.Event(),
    }
    request_log: list[tuple[str, str]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        text = _request_text(request)
        request_log.append((url, text))

        for tag in ("slow1", "slow2", "cfg_slow", "stop_slow"):
            if tag in text:
                events_ready[tag].set()
                await asyncio.wait_for(slow_gate.wait(), timeout=5.0)
                return httpx.Response(200, json={"code": 0, "msg": "ok"})

        for tag in ("retry1", "retry2", "cfg_retry", "stop_retry"):
            if tag in text:
                events_ready[tag].set()
                return httpx.Response(500, json={"code": 500, "msg": "temp 500"})

        if "keep_kw" in text:
            events_ready["keep"].set()
            await asyncio.wait_for(keep_gate.wait(), timeout=3.0)
            return httpx.Response(200, json={"code": 0, "msg": "ok"})

        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    notifier = FeishuNotifier(
        db,
        allow_test_loopback=True,
        http_timeout_sec=5.0,
        retry_delays_sec=(0.40, 0.40),
        max_concurrency=5,
    )
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=5.0)
    await notifier.start()
    try:
        # --- Part A: cancel_session_notifications aborts 2 slow + 2 retrying + 2 queued without hurting s_keep_alive ---
        for idx, tag in enumerate(("slow1", "slow2", "retry1", "retry2"), start=1):
            await notifier.dispatch_segment_hits(
                session_id="s_cancel_target",
                source_label="待取消会话",
                source_url=None,
                segment_text=f"命中 {tag}",
                hits=[_make_hit(idx, idx, tag, idx * 1000)],
            )
        await notifier.dispatch_segment_hits(
            session_id="s_keep_alive",
            source_label="保留会话",
            source_url=None,
            segment_text="命中 keep_kw",
            hits=[_make_hit(5, 5, "keep_kw", 5000)],
        )
        # Wait until all 5 workers are occupied (2 slow, 2 retrying, 1 keep)
        await asyncio.gather(
            asyncio.wait_for(events_ready["slow1"].wait(), timeout=1.0),
            asyncio.wait_for(events_ready["slow2"].wait(), timeout=1.0),
            asyncio.wait_for(events_ready["retry1"].wait(), timeout=1.0),
            asyncio.wait_for(events_ready["retry2"].wait(), timeout=1.0),
            asyncio.wait_for(events_ready["keep"].wait(), timeout=1.0),
        )
        # Queue 2 more notifications for s_cancel_target while all 5 workers are busy
        for idx, tag in enumerate(("queued1", "queued2"), start=6):
            await notifier.dispatch_segment_hits(
                session_id="s_cancel_target",
                source_label="待取消会话",
                source_url=None,
                segment_text=f"命中 {tag}",
                hits=[_make_hit(idx, idx, tag, idx * 1000)],
            )

        t_cancel = time.monotonic()
        notifier.cancel_session_notifications("s_cancel_target")
        keep_gate.set()
        await notifier.wait_idle(timeout=1.5)
        cancel_elapsed = time.monotonic() - t_cancel

        # Must abort immediately (well under slow_gate 5.0s and retry delay 0.40s)
        assert cancel_elapsed < 0.35, f"Session cancellation took {cancel_elapsed:.3f}s"

        # Wait past retry backoff to prove zero retries or queued sends ever fire for s_cancel_target
        await asyncio.sleep(0.50)
        assert sum(1 for _u, t in request_log if "retry1" in t) == 1
        assert sum(1 for _u, t in request_log if "retry2" in t) == 1
        assert not any("queued1" in t or "queued2" in t for _u, t in request_log)

        # s_cancel_target notifications must NOT remain pending/retrying (even before session row deletion)
        cancelled_notifs = db.list_notifications(session_id="s_cancel_target", limit=20)
        assert len(cancelled_notifs) == 6
        assert all(n["status"] == "failed" for n in cancelled_notifs)

        # s_keep_alive notification must have succeeded cleanly
        keep_notifs = db.list_notifications(session_id="s_keep_alive", limit=5)
        assert len(keep_notifs) == 1
        assert keep_notifs[0]["status"] == "sent"

        # --- Part B: Config replacement (on_config_cleared) aborts concurrent blocked/retrying & serves new URL ---
        await notifier.dispatch_segment_hits(
            session_id="s_cfg_replace",
            source_label="配置替换会话",
            source_url=None,
            segment_text="命中 cfg_slow",
            hits=[_make_hit(20, 20, "cfg_slow", 1000)],
        )
        await notifier.dispatch_segment_hits(
            session_id="s_cfg_replace",
            source_label="配置替换会话",
            source_url=None,
            segment_text="命中 cfg_retry",
            hits=[_make_hit(21, 21, "cfg_retry", 2000)],
        )
        await asyncio.gather(
            asyncio.wait_for(events_ready["cfg_slow"].wait(), timeout=1.0),
            asyncio.wait_for(events_ready["cfg_retry"].wait(), timeout=1.0),
        )

        # Replace webhook URL and trigger on_config_cleared
        db.save_feishu_config(webhook_url=MOCK_WEBHOOK_URL_ALT, secret=MOCK_SECRET, cooldown_sec=60)
        notifier.on_config_cleared()
        await notifier.wait_idle(timeout=1.5)

        # New alert immediately delivers to new webhook URL
        await notifier.dispatch_segment_hits(
            session_id="s_cfg_replace",
            source_label="配置替换会话",
            source_url=None,
            segment_text="命中 new_webhook_kw",
            hits=[_make_hit(22, 22, "new_webhook_kw", 3000)],
        )
        await notifier.wait_idle(timeout=1.5)
        await asyncio.sleep(0.45)

        assert sum(1 for u, t in request_log if u == MOCK_WEBHOOK_URL and "cfg_retry" in t) == 1
        assert any(u == MOCK_WEBHOOK_URL_ALT and "new_webhook_kw" in t for u, t in request_log)

        cfg_notifs = {tuple(n["keywords"]): n for n in db.list_notifications(session_id="s_cfg_replace", limit=10)}
        assert cfg_notifs[("cfg_slow",)]["status"] == "failed"
        assert cfg_notifs[("cfg_retry",)]["status"] == "failed"
        assert cfg_notifs[("new_webhook_kw",)]["status"] == "sent"

        # --- Part C: stop() aborts concurrent blocked/retrying tasks cleanly without leaving pending ---
        await notifier.dispatch_segment_hits(
            session_id="s_stop_target",
            source_label="停止服务会话",
            source_url=None,
            segment_text="命中 stop_slow",
            hits=[_make_hit(30, 30, "stop_slow", 1000)],
        )
        await notifier.dispatch_segment_hits(
            session_id="s_stop_target",
            source_label="停止服务会话",
            source_url=None,
            segment_text="命中 stop_retry",
            hits=[_make_hit(31, 31, "stop_retry", 2000)],
        )
        await asyncio.gather(
            asyncio.wait_for(events_ready["stop_slow"].wait(), timeout=1.0),
            asyncio.wait_for(events_ready["stop_retry"].wait(), timeout=1.0),
        )

        t_stop = time.monotonic()
        await notifier.stop()
        assert time.monotonic() - t_stop < 0.5
        assert len(notifier._worker_tasks) == 0
        assert len(notifier._active_deliveries) == 0

        stop_notifs = db.list_notifications(session_id="s_stop_target", limit=10)
        assert len(stop_notifs) == 2
        assert all(n["status"] == "failed" for n in stop_notifs)
    finally:
        slow_gate.set()
        keep_gate.set()
        await notifier.stop()
        db.close()


@pytest.mark.asyncio
async def test_feishu_bounded_queue_drops_overflow_and_releases_cooldown(tmp_path: Path):
    """Queue overflow must fail fast without setting cooldown so the keyword can alert once drained."""
    db = _setup_db_and_session(tmp_path, "s_bounded_q")
    worker_entered = asyncio.Event()
    release_gate = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        text = _request_text(request)
        if "占位词" in text:
            worker_entered.set()
            await asyncio.wait_for(release_gate.wait(), timeout=3.0)
        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    notifier = FeishuNotifier(
        db,
        allow_test_loopback=True,
        http_timeout_sec=5.0,
        retry_delays_sec=(0.05, 0.05),
        max_concurrency=1,
        max_queue_size=2,
    )
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=5.0)
    await notifier.start()
    try:
        # 1. Occupy the single worker
        await notifier.dispatch_segment_hits(
            session_id="s_bounded_q",
            source_label="有界队列测试",
            source_url=None,
            segment_text="占位词",
            hits=[_make_hit(1, 1, "占位词", 1000)],
        )
        await asyncio.wait_for(worker_entered.wait(), timeout=1.0)

        # 2. Fill queue to capacity (maxsize=2)
        for i in (2, 3):
            recs = await notifier.dispatch_segment_hits(
                session_id="s_bounded_q",
                source_label="有界队列测试",
                source_url=None,
                segment_text=f"排队词{i}",
                hits=[_make_hit(i, i, f"排队词{i}", i * 1000)],
            )
            assert recs[0]["status"] == "pending"

        # 3. Overflow item must fail immediately and NOT set cooldown
        await notifier.dispatch_segment_hits(
            session_id="s_bounded_q",
            source_label="有界队列测试",
            source_url=None,
            segment_text="溢出词",
            hits=[_make_hit(4, 4, "溢出词", 4000)],
        )
        overflow_rec = db.list_notifications(session_id="s_bounded_q", limit=1)[0]
        assert overflow_rec["keywords"] == ["溢出词"]
        assert overflow_rec["status"] == "failed"
        assert "队列已满" in overflow_rec["error_message"]

        # 4. Release worker and verify the overflow keyword is NOT cooled down and delivers cleanly
        release_gate.set()
        await notifier.wait_idle(timeout=3.0)

        recs_after = await notifier.dispatch_segment_hits(
            session_id="s_bounded_q",
            source_label="有界队列测试",
            source_url=None,
            segment_text="溢出词再次命中",
            hits=[_make_hit(5, 4, "溢出词", 5000)],
        )
        assert recs_after[0]["status"] == "pending"
        await notifier.wait_idle(timeout=2.0)
        latest = db.list_notifications(session_id="s_bounded_q", limit=1)[0]
        assert latest["status"] == "sent"
        assert latest["keywords"] == ["溢出词"]
    finally:
        release_gate.set()
        await notifier.stop()
        db.close()


@pytest.mark.asyncio
async def test_feishu_unhandled_error_does_not_leave_pending_or_break_next_alert(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """An unexpected worker error must mark the alert failed (no permanent pending), release only its cooldown, and not break subsequent alerts."""
    db = _setup_db_and_session(tmp_path, "s_err_recover")

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    notifier = FeishuNotifier(
        db,
        allow_test_loopback=True,
        http_timeout_sec=5.0,
        retry_delays_sec=(0.05, 0.05),
        max_concurrency=2,
    )
    notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=5.0)
    await notifier.start()
    try:
        # First deliver keyword B successfully so B enters active cooldown
        await notifier.dispatch_segment_hits(
            session_id="s_err_recover",
            source_label="异常恢复测试",
            source_url=None,
            segment_text="正常词B首次命中",
            hits=[_make_hit(1, 2, "正常词B", 1000)],
        )
        await notifier.wait_idle(timeout=2.0)
        assert db.list_notifications(session_id="s_err_recover", limit=1)[0]["status"] == "sent"

        # Inject an unexpected exception for keyword A inside _send_once
        orig_send_once = notifier._send_once
        boom_once = True

        async def _flaky_send_once(**kwargs: Any):
            nonlocal boom_once
            lines = kwargs.get("lines") or []
            if boom_once and any("故障词A" in line for line in lines):
                boom_once = False
                raise RuntimeError(f"unexpected crash leaking {MOCK_SECRET}")
            return await orig_send_once(**kwargs)

        monkeypatch.setattr(notifier, "_send_once", _flaky_send_once)

        # 1. Keyword A hits unexpected exception -> must become failed (NOT pending) & redact secret
        await notifier.dispatch_segment_hits(
            session_id="s_err_recover",
            source_label="异常恢复测试",
            source_url=None,
            segment_text="故障词A首次命中",
            hits=[_make_hit(2, 1, "故障词A", 2000)],
        )
        await notifier.wait_idle(timeout=2.0)

        a_failed = db.list_notifications(session_id="s_err_recover", limit=1)[0]
        assert a_failed["keywords"] == ["故障词A"]
        assert a_failed["status"] == "failed"
        assert MOCK_SECRET not in a_failed["error_message"]

        # 2. Keyword B's cooldown must remain intact while A's cooldown was released
        recs_b_again = await notifier.dispatch_segment_hits(
            session_id="s_err_recover",
            source_label="异常恢复测试",
            source_url=None,
            segment_text="正常词B冷却期内再次命中",
            hits=[_make_hit(3, 2, "正常词B", 3000)],
        )
        assert recs_b_again[0]["status"] == "cooled_down"

        # 3. Both a retry hit of keyword A and a brand-new keyword C succeed normally
        recs_a_retry = await notifier.dispatch_segment_hits(
            session_id="s_err_recover",
            source_label="异常恢复测试",
            source_url=None,
            segment_text="故障词A恢复后再次命中",
            hits=[_make_hit(4, 1, "故障词A", 4000)],
        )
        recs_c = await notifier.dispatch_segment_hits(
            session_id="s_err_recover",
            source_label="异常恢复测试",
            source_url=None,
            segment_text="全新词C命中",
            hits=[_make_hit(5, 3, "全新词C", 5000)],
        )
        assert recs_a_retry[0]["status"] == "pending"
        assert recs_c[0]["status"] == "pending"
        await notifier.wait_idle(timeout=2.0)

        notifs = db.list_notifications(session_id="s_err_recover", limit=10)
        assert not any(n["status"] in ("pending", "retrying") for n in notifs)
        latest_two = {tuple(n["keywords"]): n["status"] for n in notifs[:2]}
        assert latest_two == {("故障词A",): "sent", ("全新词C",): "sent"}
    finally:
        await notifier.stop()
        db.close()

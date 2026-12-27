"""Tests for E02: Bilibili URL/room parsing, arbitrary URL rejection, ffmpeg cleanup."""

from __future__ import annotations

import asyncio

import pytest

import tingbiao.bilibili as bilibili
from tingbiao.bilibili import terminate_process_group
from tingbiao.security import parse_bilibili_room_input


@pytest.mark.parametrize(
    "raw,expected_id,expected_url",
    [
        ("12345678", "12345678", "https://live.bilibili.com/12345678"),
        ("  6  ", "6", "https://live.bilibili.com/6"),
        ("https://live.bilibili.com/12345678", "12345678", "https://live.bilibili.com/12345678"),
        (
            "https://live.bilibili.com/12345678?broadcast_type=0&is_room_feed=1&spm_id_from=333.999",
            "12345678",
            "https://live.bilibili.com/12345678",
        ),
        ("https://live.bilibili.com/h5/123456?foo=bar", "123456", "https://live.bilibili.com/123456"),
        ("live.bilibili.com/998877?a=1", "998877", "https://live.bilibili.com/998877"),
    ],
)
def test_e02_valid_bilibili_inputs(raw: str, expected_id: str, expected_url: str):
    rid, url = parse_bilibili_room_input(raw)
    assert rid == expected_id
    assert url == expected_url


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   ",
        "0",
        "https://example.com/12345",
        "http://127.0.0.1:8765/api/health",
        "file:///etc/passwd",
        "https://live.bilibili.com/not_a_room",
        "https://user:pass@live.bilibili.com/12345",
        "12345678; rm -rf /",
        "https://evil-live.bilibili.com/12345",
    ],
)
def test_e02_rejects_arbitrary_urls_and_injection(bad_input: str):
    with pytest.raises(ValueError):
        parse_bilibili_room_input(bad_input)


def test_e02_api_rejects_non_bilibili_url(app_client):
    client, _app, _cfg = app_client
    r = client.post("/api/sources/bilibili/resolve", json={"input": "https://example.com/stream"})
    assert r.status_code == 400
    assert "live.bilibili.com" in r.json()["detail"]


@pytest.mark.asyncio
async def test_e02_terminate_process_group_leaves_no_zombie():
    proc = await asyncio.create_subprocess_exec(
        "sleep",
        "30",
        start_new_session=True,
    )
    assert proc.returncode is None
    await terminate_process_group(proc, grace_sec=1.0)
    assert proc.returncode is not None


@pytest.mark.asyncio
async def test_e02_ytdlp_fallback_args_disable_local_config(monkeypatch):
    captured: dict[str, object] = {}
    terminated: list[object] = []

    class _FakeProc:
        def __init__(self) -> None:
            self.pid = 43210
            self.returncode: int | None = None

        async def communicate(self) -> tuple[bytes, bytes]:
            self.returncode = 0
            return b"https://example.com/live/audio.flv\n", b""

    fake_proc = _FakeProc()

    async def fake_exec(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return fake_proc

    async def fake_terminate(proc, grace_sec: float = 2.0):
        terminated.append(proc)

    monkeypatch.setattr(bilibili.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(bilibili, "terminate_process_group", fake_terminate)

    public_url = "https://live.bilibili.com/12345678"
    result = await bilibili._fetch_stream_url_via_ytdlp(public_url)

    assert result == "https://example.com/live/audio.flv"
    args = captured["args"]
    assert isinstance(args, tuple)
    assert args[0] == "yt-dlp"
    assert args[-1] == public_url
    for flag in (
        "--ignore-config",
        "--no-cookies-from-browser",
        "--no-plugin-dirs",
        "--no-cookies",
        "--no-playlist",
        "--no-warnings",
        "--get-url",
    ):
        assert flag in args
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["start_new_session"] is True
    assert kwargs["stdin"] == asyncio.subprocess.DEVNULL
    assert kwargs["stdout"] == asyncio.subprocess.PIPE
    assert kwargs["stderr"] == asyncio.subprocess.PIPE
    assert terminated == []


@pytest.mark.asyncio
async def test_e02_ytdlp_fallback_timeout_cleans_up_process_group(monkeypatch):
    terminated: list[object] = []

    class _HangingProc:
        def __init__(self) -> None:
            self.pid = 43211
            self.returncode: int | None = None

        async def communicate(self) -> tuple[bytes, bytes]:
            await asyncio.Event().wait()
            return b"", b""

    fake_proc = _HangingProc()

    async def fake_exec(*args, **kwargs):
        return fake_proc

    async def fake_terminate(proc, grace_sec: float = 2.0):
        terminated.append(proc)
        proc.returncode = -15

    monkeypatch.setattr(bilibili.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(bilibili, "terminate_process_group", fake_terminate)

    result = await bilibili._fetch_stream_url_via_ytdlp(
        "https://live.bilibili.com/12345678",
        timeout=0.05,
    )

    assert result is None
    assert terminated == [fake_proc]
    assert fake_proc.returncode == -15


@pytest.mark.asyncio
async def test_e02_ytdlp_fallback_cancellation_cleans_up_and_propagates(monkeypatch):
    started = asyncio.Event()
    terminated: list[object] = []

    class _HangingProc:
        def __init__(self) -> None:
            self.pid = 43212
            self.returncode: int | None = None

        async def communicate(self) -> tuple[bytes, bytes]:
            started.set()
            await asyncio.Event().wait()
            return b"", b""

    fake_proc = _HangingProc()

    async def fake_exec(*args, **kwargs):
        return fake_proc

    async def fake_terminate(proc, grace_sec: float = 2.0):
        terminated.append(proc)
        proc.returncode = -15

    monkeypatch.setattr(bilibili.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(bilibili, "terminate_process_group", fake_terminate)

    task = asyncio.create_task(
        bilibili._fetch_stream_url_via_ytdlp(
            "https://live.bilibili.com/12345678",
            timeout=10.0,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=1.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert terminated == [fake_proc]
    assert fake_proc.returncode == -15

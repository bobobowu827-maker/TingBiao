"""Isolated headless Chrome regression tests for Chrome tab capture, AudioWorklet, WS recovery, and R3 UX.

Guarantees:
- Never captures real user screen, window, or audio (uses in-memory synthesized Mandarin WAV via Web Audio).
- Launches Chrome with --mute-audio and never touches system volume or sends external notifications.
- Runs against an isolated temporary data directory and ephemeral localhost port.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import wave
from pathlib import Path
from typing import Callable

import httpx
import numpy as np
import pytest
import websockets
from playwright.sync_api import sync_playwright

from tingbiao.config import PROJECT_ROOT
from tingbiao.db import Database
from tingbiao.extension_bridge import (
    compute_auth_client_proof,
    compute_pair_client_proof,
    derive_binding_token,
)
from tingbiao.keywords import MatchedHit, SegmentSpan

FIXTURE_WAV = PROJECT_ROOT / "test_artifacts" / "fixtures" / "tingting_fixture.wav"

CHROME_ARGS = [
    "--mute-audio",
    "--autoplay-policy=no-user-gesture-required",
]

# Injects a lightweight WebSocket registry & synthetic MediaDevices harness (zero real device capture).
HARNESS_INIT_SCRIPT = r"""
(() => {
  const OrigWS = window.WebSocket;
  window.__tbTestWs = [];
  window.WebSocket = function(url, protocols) {
    const urlStr = String(url);
    if (window.__tbCaptureState?.failNextTabWs && urlStr.includes("/ws/tab-audio")) {
      window.__tbCaptureState.failNextTabWs = false;
      const fake = {
        readyState: OrigWS.CONNECTING,
        bufferedAmount: 0,
        binaryType: "arraybuffer",
        send() {},
        close() { this.readyState = OrigWS.CLOSED; },
      };
      setTimeout(() => {
        fake.readyState = OrigWS.CLOSED;
        if (typeof fake.onerror === "function") fake.onerror(new Event("error"));
        if (typeof fake.onclose === "function") fake.onclose(new CloseEvent("close", { code: 1006 }));
      }, 20);
      window.__tbTestWs.push({ url: urlStr, ws: fake });
      return fake;
    }
    const ws = protocols !== undefined ? new OrigWS(url, protocols) : new OrigWS(url);
    window.__tbTestWs.push({ url: urlStr, ws });
    return ws;
  };
  window.WebSocket.prototype = OrigWS.prototype;
  window.WebSocket.CONNECTING = OrigWS.CONNECTING;
  window.WebSocket.OPEN = OrigWS.OPEN;
  window.WebSocket.CLOSING = OrigWS.CLOSING;
  window.WebSocket.CLOSED = OrigWS.CLOSED;

  window.__tbCaptureState = {
    getDisplayMediaCalls: [],
    getUserMediaCalls: 0,
    nextScenario: null,
    lastTracks: [],
    sourceAudioCtx: null,
    activeGainNode: null,
    stallWorkletFrames: false,
    failNextTabWs: false,
  };

  const OrigAudioWorkletNode = window.AudioWorkletNode;
  const origPortOnMessageDesc = Object.getOwnPropertyDescriptor(MessagePort.prototype, "onmessage");
  if (OrigAudioWorkletNode && origPortOnMessageDesc && origPortOnMessageDesc.set) {
    window.AudioWorkletNode = function(...args) {
      const node = new OrigAudioWorkletNode(...args);
      const port = node.port;
      let userHandler = null;
      Object.defineProperty(port, "onmessage", {
        configurable: true,
        get: () => userHandler,
        set: (fn) => {
          userHandler = fn;
          origPortOnMessageDesc.set.call(
            port,
            fn
              ? (ev) => {
                  if (window.__tbCaptureState.stallWorkletFrames) return;
                  fn(ev);
                }
              : null
          );
        },
      });
      return node;
    };
    window.AudioWorkletNode.prototype = OrigAudioWorkletNode.prototype;
  }

  async function buildSyntheticStream(scenario) {
    const tracks = [];

    // Build real canvas-backed video MediaStreamTrack with controlled displaySurface
    if (scenario.includeVideo !== false) {
      const canvas = document.createElement("canvas");
      canvas.width = 64;
      canvas.height = 36;
      const ctx2d = canvas.getContext("2d");
      ctx2d.fillStyle = "#111";
      ctx2d.fillRect(0, 0, 64, 36);
      const videoStream = canvas.captureStream(5);
      const vTrack = videoStream.getVideoTracks()[0];
      const origGetSettings = vTrack.getSettings ? vTrack.getSettings.bind(vTrack) : () => ({});
      const surface = scenario.displaySurface;
      Object.defineProperty(vTrack, "getSettings", {
        configurable: true,
        value: () => {
          const base = origGetSettings();
          if (surface === "__OMIT__") {
            delete base.displaySurface;
            return base;
          }
          return { ...base, displaySurface: surface };
        },
      });
      tracks.push(vTrack);
    }

    // Build real Web Audio synthesized Mandarin MediaStreamTrack (never routed to speakers)
    if (scenario.includeAudio !== false) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const srcCtx = new AudioCtx();
      if (srcCtx.state === "suspended") {
        await srcCtx.resume();
      }
      window.__tbCaptureState.sourceAudioCtx = srcCtx;
      const dest = srcCtx.createMediaStreamDestination();

      if (scenario.wavBase64) {
        const bin = atob(scenario.wavBase64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const audioBuf = await srcCtx.decodeAudioData(bytes.buffer.slice(0));
        const srcNode = srcCtx.createBufferSource();
        srcNode.buffer = audioBuf;
        srcNode.loop = Boolean(scenario.loopAudio);
        srcNode.connect(dest);
        srcNode.start(0);
      } else {
        // Gentle silent-to-user oscillator solely to keep synthetic track alive for rejection/silence tests
        const osc = srcCtx.createOscillator();
        const gain = srcCtx.createGain();
        gain.gain.value = typeof scenario.initialGain === "number" ? scenario.initialGain : 0.05;
        osc.connect(gain);
        gain.connect(dest);
        osc.start();
        window.__tbCaptureState.activeGainNode = gain;
      }

      const aTrack = dest.stream.getAudioTracks()[0];
      const origAudioSettings = aTrack.getSettings ? aTrack.getSettings.bind(aTrack) : () => ({});
      Object.defineProperty(aTrack, "getSettings", {
        configurable: true,
        value: () => {
          const base = { ...origAudioSettings() };
          if (scenario.suppressLocalAudioPlayback === "__OMIT__" || !("suppressLocalAudioPlayback" in scenario)) {
            delete base.suppressLocalAudioPlayback;
            return base;
          }
          base.suppressLocalAudioPlayback = scenario.suppressLocalAudioPlayback;
          return base;
        },
      });
      tracks.push(aTrack);
    }

    window.__tbCaptureState.lastTracks = tracks;
    return new MediaStream(tracks);
  }

  const fakeMediaDevices = {
    getUserMedia: async () => {
      window.__tbCaptureState.getUserMediaCalls += 1;
      throw new Error("getUserMedia must never be called");
    },
    getDisplayMedia: async (constraints) => {
      window.__tbCaptureState.getDisplayMediaCalls.push(JSON.parse(JSON.stringify(constraints || {})));
      const scenario = window.__tbCaptureState.nextScenario || { type: "cancel" };
      if (scenario.type === "cancel") {
        throw new DOMException("Permission denied by user", "NotAllowedError");
      }
      return await buildSyntheticStream(scenario);
    },
  };

  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: fakeMediaDevices,
  });
})();
"""


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(url: str, timeout: float = 25.0) -> None:
    deadline = time.monotonic() + timeout
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        while time.monotonic() < deadline:
            try:
                r = client.get(f"{url}/api/health")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.3)
    raise RuntimeError("Server did not start in time")


def _wait_until(predicate: Callable[[], bool], timeout: float = 15.0, interval: float = 0.15, desc: str = "") -> None:
    """CSP-safe polling helper (avoids Playwright wait_for_function eval under strict script-src 'self')."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    raise AssertionError(f"Timed out after {timeout}s waiting for condition: {desc}")


def _feed_wav_over_tab_ws_in_thread(base_url: str, session_id: str, seconds: float) -> None:
    """Stream synthesized Mandarin WAV over /ws/tab-audio in a background thread (safe inside sync Playwright)."""
    error_holder: list[BaseException] = []

    async def _run() -> None:
        with wave.open(str(FIXTURE_WAV), "rb") as wf:
            n_frames = min(wf.getnframes(), int(16000 * seconds))
            pcm_16k = np.frombuffer(wf.readframes(n_frames), dtype="<i2").astype(np.float32) / 32768.0
        ws_url = (
            base_url.replace("http://", "ws://")
            + f"/ws/tab-audio?session_id={session_id}&sample_rate=16000&fmt=float32"
        )
        async with websockets.connect(ws_url, additional_headers={"Origin": base_url}) as ws:
            step = 1600  # 100ms
            for pos in range(0, len(pcm_16k), step):
                await ws.send(pcm_16k[pos : pos + step].tobytes())
            await ws.send('{"type":"stop","reason":"feed complete"}')

    def _thread_main() -> None:
        try:
            asyncio.run(_run())
        except BaseException as exc:  # pragma: no cover
            error_holder.append(exc)

    t = threading.Thread(target=_thread_main, daemon=True)
    t.start()
    t.join(timeout=30.0)
    assert not t.is_alive(), "WS audio feeder thread timed out"
    if error_holder:
        raise error_holder[0]


def _extract_wav_clip_b64(wav_path: Path, max_seconds: float = 8.5) -> str:
    """Slice first N seconds of the synthesized Mandarin fixture WAV and return base64 WAV bytes."""
    assert wav_path.is_file(), f"Missing synthesized Mandarin fixture: {wav_path}"
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = min(wf.getnframes(), int(sr * max_seconds))
        pcm = wf.readframes(n_frames)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(sampwidth)
        out.setframerate(sr)
        out.writeframes(pcm)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _start_isolated_server(tmp_path: Path):
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    data_dir = tmp_path / "tab_ui_data"
    env = os.environ.copy()
    env["TINGBIAO_DATA_DIR"] = str(data_dir)
    env["TINGBIAO_PORT"] = str(port)
    env["NO_PROXY"] = "127.0.0.1,localhost"

    proc = subprocess.Popen(
        [sys.executable, "-m", "tingbiao", "--port", str(port), "--data-dir", str(data_dir), "--log-level", "warning"],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    _wait_ready(base_url)
    return proc, base_url, data_dir


def _stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


class _RealExtensionSessionRunner:
    """Pairs with the real local /api/extension/* & /ws/extension-audio bridge and streams real WAV audio."""

    def __init__(
        self,
        base_url: str,
        wav_seconds: float = 12.0,
        *,
        cooperate_stop_request: bool = True,
    ) -> None:
        self.base_url = base_url
        self.wav_seconds = wav_seconds
        self.cooperate_stop_request = cooperate_stop_request
        self.ext_id = "a" * 32
        self.origin = f"chrome-extension://{self.ext_id}"
        self.session_id: str | None = None
        self.ready = threading.Event()
        self.stop_signal = threading.Event()
        self.error: BaseException | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        self._thread = threading.Thread(target=self._thread_main, daemon=True)
        self._thread.start()
        assert self.ready.wait(timeout=15.0), "Extension session runner timed out waiting for session_ready"
        if self.error is not None:
            raise self.error
        assert self.session_id, "Extension session did not receive session_id"
        return self.session_id

    def stop(self) -> None:
        self.stop_signal.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except BaseException as exc:  # pragma: no cover
            self.error = exc
            self.ready.set()

    async def _run(self) -> None:
        with httpx.Client(timeout=5.0, trust_env=False) as client:
            r = client.post(f"{self.base_url}/api/extension/pair-code")
            assert r.status_code == 200, f"pair-code failed: {r.text}"
            pair_code = r.json()["pair_code"]
        _, pair_id, pair_secret = pair_code.split(".", 2)
        ws_url = self.base_url.replace("http://", "ws://") + "/ws/extension-audio"

        # 1. Mutual HMAC pairing
        async with websockets.connect(ws_url, additional_headers={"Origin": self.origin}) as ws:
            hello = json.loads(await ws.recv())
            assert hello["type"] == "hello"
            c_nonce = secrets.token_hex(16)
            c_proof = compute_pair_client_proof(
                pair_secret,
                server_id=hello["server_id"],
                server_nonce=hello["server_nonce"],
                client_nonce=c_nonce,
                extension_id=self.ext_id,
                pair_id=pair_id,
            )
            await ws.send(
                json.dumps(
                    {
                        "type": "pair_request",
                        "pair_id": pair_id,
                        "client_nonce": c_nonce,
                        "client_proof": c_proof,
                    }
                )
            )
            pair_ok = json.loads(await ws.recv())
            assert pair_ok["type"] == "pair_ok", f"pair failed: {pair_ok}"
            binding_id = pair_ok["binding_id"]
            token = derive_binding_token(
                pair_secret,
                server_id=hello["server_id"],
                binding_id=binding_id,
                extension_id=self.ext_id,
                server_nonce=hello["server_nonce"],
                client_nonce=c_nonce,
            )

        with wave.open(str(FIXTURE_WAV), "rb") as wf:
            n_frames = min(wf.getnframes(), int(16000 * self.wav_seconds))
            pcm_16k = np.frombuffer(wf.readframes(n_frames), dtype="<i2").astype(np.float32) / 32768.0

        # 2. Authenticated capture session streaming real audio until stopped by workbench or caller
        async with websockets.connect(ws_url, additional_headers={"Origin": self.origin}) as ws:
            hello = json.loads(await ws.recv())
            assert hello["type"] == "hello"
            c_nonce = secrets.token_hex(16)
            c_proof = compute_auth_client_proof(
                token,
                server_id=hello["server_id"],
                binding_id=binding_id,
                extension_id=self.ext_id,
                server_nonce=hello["server_nonce"],
                client_nonce=c_nonce,
                action="capture",
            )
            await ws.send(
                json.dumps(
                    {
                        "type": "auth",
                        "action": "capture",
                        "binding_id": binding_id,
                        "client_nonce": c_nonce,
                        "client_proof": c_proof,
                        "sample_rate": 16000,
                        "fmt": "float32",
                    }
                )
            )
            ready_msg = json.loads(await ws.recv())
            assert ready_msg["type"] == "session_ready", f"capture auth failed: {ready_msg}"
            self.session_id = ready_msg["session_id"]
            self.ready.set()

            step = 1600  # 100ms
            pos = 0
            while not self.stop_signal.is_set():
                chunk = pcm_16k[pos : pos + step]
                if len(chunk) < step:
                    pos = 0
                    chunk = pcm_16k[0:step]
                else:
                    pos += step
                try:
                    await ws.send(chunk.tobytes())
                except Exception:
                    break
                try:
                    incoming = await asyncio.wait_for(ws.recv(), timeout=0.08)
                    if isinstance(incoming, str):
                        data = json.loads(incoming)
                        mtype = data.get("type")
                        if mtype == "stop_request" and self.cooperate_stop_request:
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "stop",
                                        "reason_code": "workbench_stop",
                                        "discard_tail": False,
                                    }
                                )
                            )
                            break
                        if mtype in {"stopped", "session_stopped", "revoked", "error"}:
                            break
                except asyncio.TimeoutError:
                    pass
                except Exception:
                    break


@pytest.mark.skipif(
    not Path("/Applications/Google Chrome.app").exists(),
    reason="Requires local Google Chrome for headless browser regression tests",
)
def test_tab_capture_real_worklet_mandarin_stop_and_rejections(tmp_path: Path):
    """Verify real AudioWorklet Mandarin capture, stop, cancel, no-audio, and non-tab rejections."""
    wav_b64 = _extract_wav_clip_b64(FIXTURE_WAV, max_seconds=8.5)
    proc, base_url, _data_dir = _start_isolated_server(tmp_path)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
            context = browser.new_context(viewport={"width": 1280, "height": 860})
            context.add_init_script(HARNESS_INIT_SCRIPT)
            page = context.new_page()

            page_errors: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(base_url, wait_until="networkidle")

            # Verify clear two-option mode labels (no outdated "备用" anywhere)
            bili_btn_text = page.locator("#mode-bilibili").inner_text()
            tab_btn_text = page.locator("#mode-tab").inner_text()
            assert "公开直播链接" in bili_btn_text and "B 站" in bili_btn_text
            assert "已购或登录直播" in tab_btn_text and "Chrome 单标签" in tab_btn_text
            assert "备用" not in tab_btn_text
            assert "备用" not in page.locator("#empty-state").inner_text()

            # Verify default Bilibili direct mode copy & silent background guidance
            assert page.locator("#panel-bilibili").is_visible()
            bili_panel_text = page.locator("#panel-bilibili").inner_text()
            assert "后台静默收听，只听这个房间，其他声音不会录入。关闭页面仍在收听，回来点停止并保存（Mac 要保持唤醒）" in bili_panel_text

            # Add silent keyword "发布会" (notify=False so zero notifications ever sent)
            page.fill("#kw-input", "发布会")
            page.click('#kw-add-form button[type="submit"]')
            page.wait_for_selector('#kw-list .kw-term:has-text("发布会")')

            # Switch to Purchased/Logged-in Desktop Chrome Single-Tab mode & verify PRD v2.0 guidance
            page.click("#mode-tab")
            assert page.locator("#panel-tab").is_visible()
            tab_panel_text = page.locator("#panel-tab").inner_text()
            assert "备用" not in tab_panel_text
            assert "单个浏览器标签页" in tab_panel_text
            assert "共享标签页音频" in tab_panel_text
            assert "不要在同一页换台" in tab_panel_text
            assert "保持来源页和工作台都开着" in tab_panel_text
            assert "刷新或关闭会中断" in tab_panel_text
            assert "恢复外放" in tab_panel_text
            assert "暂停来源" in tab_panel_text
            assert "获准的内容" in tab_panel_text
            assert "保持 Mac 唤醒" in tab_panel_text
            assert "合盖休眠" in tab_panel_text

            # --------------------------------------------------------------
            # 1. Cancel selection -> clean warning, no session started, stays re-selectable
            # --------------------------------------------------------------
            page.evaluate("() => { window.__tbCaptureState.nextScenario = { type: 'cancel' }; }")
            page.click("#btn-start-tab")
            page.wait_for_selector("#tab-feedback:not(.hidden)")
            assert "已取消" in page.locator("#tab-feedback").inner_text()
            assert page.locator("#btn-start-tab").is_visible()
            assert page.locator("#btn-start-tab").is_enabled()
            assert not page.locator("#btn-stop-tab").is_visible()

            # Verify getDisplayMedia constraints enforce single browser tab + suppressLocalAudioPlayback + no surfaceSwitching
            call_constraints = page.evaluate("() => window.__tbCaptureState.getDisplayMediaCalls[0]")
            assert call_constraints["video"]["displaySurface"] == "browser"
            assert call_constraints["audio"]["suppressLocalAudioPlayback"] is True
            assert call_constraints["surfaceSwitching"] == "exclude"
            assert call_constraints["systemAudio"] == "exclude"
            assert call_constraints["selfBrowserSurface"] == "exclude"
            assert call_constraints["monitorTypeSurfaces"] == "exclude"

            # --------------------------------------------------------------
            # 2. Reject non-tab surfaces: window, monitor (screen), missing
            # --------------------------------------------------------------
            for surface, expected_msg in [
                ("window", "应用窗口"),
                ("monitor", "整个屏幕"),
                ("__OMIT__", "非浏览器标签页"),
            ]:
                page.evaluate(
                    "(surf) => { window.__tbCaptureState.nextScenario = { type: 'stream', displaySurface: surf, includeAudio: true, suppressLocalAudioPlayback: true }; }",
                    surface,
                )
                page.click("#btn-start-tab")
                page.wait_for_selector("#tab-feedback.err")
                fb_text = page.locator("#tab-feedback").inner_text()
                assert expected_msg in fb_text, f"Expected {expected_msg} in {fb_text}"
                track_states = page.evaluate("() => window.__tbCaptureState.lastTracks.map(t => t.readyState)")
                assert track_states and all(st == "ended" for st in track_states), f"Leaked tracks for {surface}: {track_states}"

            # --------------------------------------------------------------
            # 3. Reject missing audio track (video browser tab only)
            # --------------------------------------------------------------
            page.evaluate(
                "() => { window.__tbCaptureState.nextScenario = { type: 'stream', displaySurface: 'browser', includeAudio: false }; }"
            )
            page.click("#btn-start-tab")
            page.wait_for_selector("#tab-feedback.warn")
            assert "未检测到标签页音频轨道" in page.locator("#tab-feedback").inner_text()
            track_states = page.evaluate("() => window.__tbCaptureState.lastTracks.map(t => t.readyState)")
            assert track_states and all(st == "ended" for st in track_states)

            # --------------------------------------------------------------
            # 3b. Reject unconfirmed silence (suppressLocalAudioPlayback !== true)
            # --------------------------------------------------------------
            for suppress_val in (False, "__OMIT__"):
                page.evaluate(
                    "(val) => { window.__tbCaptureState.nextScenario = { type: 'stream', displaySurface: 'browser', includeAudio: true, suppressLocalAudioPlayback: val }; }",
                    suppress_val,
                )
                page.click("#btn-start-tab")
                page.wait_for_selector("#tab-feedback.err")
                fb_text = page.locator("#tab-feedback").inner_text()
                assert "未确认已静默" in fb_text and "未开始录音" in fb_text
                assert "suppressLocalAudioPlayback" not in fb_text
                assert page.locator("#btn-start-tab").is_visible()
                assert page.locator("#btn-start-tab").is_enabled()
                assert not page.locator("#btn-stop-tab").is_visible()
                track_states = page.evaluate("() => window.__tbCaptureState.lastTracks.map(t => t.readyState)")
                assert track_states and all(st == "ended" for st in track_states)

            # Still zero sessions persisted after all rejections & unconfirmed silence
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                assert client.get(f"{base_url}/api/sessions").json()["sessions"] == []

            # --------------------------------------------------------------
            # 4. Valid browser tab with real AudioWorklet + synthesized Mandarin WAV
            # --------------------------------------------------------------
            page.fill("#tab-label-input", "合成普通话实测标签页")
            page.evaluate(
                "(b64) => { window.__tbCaptureState.nextScenario = { type: 'stream', displaySurface: 'browser', includeAudio: true, wavBase64: b64, suppressLocalAudioPlayback: true }; }",
                wav_b64,
            )
            page.click("#btn-start-tab")

            # Wait for live recording state & real AudioWorklet -> WS -> sherpa-onnx transcription
            page.wait_for_selector("#btn-stop-tab:not(.hidden)", timeout=8000)
            _wait_until(
                lambda: "发布会"
                in (
                    (page.locator("#transcript-list").inner_text() if page.locator("#transcript-list").is_visible() else "")
                    + (page.locator("#partial-text").inner_text() if page.locator("#partial-row").is_visible() else "")
                ),
                timeout=15.0,
                desc="real AudioWorklet Mandarin transcription containing '发布会'",
            )

            # Verify getUserMedia was NEVER called
            assert page.evaluate("() => window.__tbCaptureState.getUserMediaCalls") == 0

            # Stop and save cleanly
            page.click("#btn-stop-tab")
            page.wait_for_selector("#player-card:not(.hidden)", timeout=10000)

            # All captured media tracks must be stopped
            track_states = page.evaluate("() => window.__tbCaptureState.lastTracks.map(t => t.readyState)")
            assert track_states and all(st == "ended" for st in track_states)

            # Completed transcript has "发布会" highlighted & timeline pin rendered
            assert "发布会" in page.locator("#transcript-list").inner_text()
            assert page.locator("#transcript-list mark.hl-silent").count() >= 1
            assert page.locator("#timeline-markers .timeline-pin").count() >= 1

            # Player MUST NOT auto-play after finishing capture
            assert page.evaluate("() => document.querySelector('#audio-el').paused") is True

            # Friendly local timestamps (NO raw ISO strings like 2026-12-26T23:30:00+08:00)
            iso_pattern = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
            player_sub = page.locator("#player-session-sub").inner_text()
            assert not iso_pattern.search(player_sub), f"Raw ISO time leaked in player: {player_sub}"
            page.click("#tab-history")
            hist_text = page.locator("#history-list").inner_text()
            assert not iso_pattern.search(hist_text), f"Raw ISO time leaked in history: {hist_text}"

            # Starting a new listening action MUST immediately pause any active history playback
            page.evaluate(
                """async () => {
                    const a = document.querySelector('#audio-el');
                    a.muted = true;
                    await a.play();
                }"""
            )
            assert page.evaluate("() => document.querySelector('#audio-el').paused") is False
            page.evaluate("() => { window.__tbCaptureState.nextScenario = { type: 'cancel' }; }")
            page.click("#btn-start-tab")
            page.wait_for_timeout(120)
            assert page.evaluate("() => document.querySelector('#audio-el').paused") is True

            # Same guarantee when starting Bilibili mode
            page.click("#mode-bilibili")
            page.evaluate(
                """async () => {
                    const a = document.querySelector('#audio-el');
                    a.muted = true;
                    await a.play();
                }"""
            )
            assert page.evaluate("() => document.querySelector('#audio-el').paused") is False
            page.fill("#bili-input", "")
            page.click("#btn-start-bili")
            page.wait_for_timeout(80)
            assert page.evaluate("() => document.querySelector('#audio-el').paused") is True

            assert page_errors == [], f"JS page errors: {page_errors}"
            browser.close()
    finally:
        _stop_server(proc)


@pytest.mark.skipif(
    not Path("/Applications/Google Chrome.app").exists(),
    reason="Requires local Google Chrome for headless browser regression tests",
)
def test_tab_audio_ws_disconnect_and_events_ws_reconnect_backfill(tmp_path: Path):
    """Verify: (1) audio WS drop stops sharing & warns; (2) events WS reconnect backfills missed segments/hits."""
    wav_b64 = _extract_wav_clip_b64(FIXTURE_WAV, max_seconds=8.5)
    proc, base_url, _data_dir = _start_isolated_server(tmp_path)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
            context = browser.new_context(viewport={"width": 1280, "height": 860})
            context.add_init_script(HARNESS_INIT_SCRIPT)
            page = context.new_page()

            page_errors: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(base_url, wait_until="networkidle")

            # Add keyword "发布会"
            page.fill("#kw-input", "发布会")
            page.click('#kw-add-form button[type="submit"]')
            page.wait_for_selector('#kw-list .kw-term:has-text("发布会")')

            # --------------------------------------------------------------
            # Part A: Audio WS disconnect MUST stop sharing tracks and prompt
            # --------------------------------------------------------------
            page.click("#mode-tab")
            close_guard = "() => !window.dispatchEvent(new Event('beforeunload', {cancelable: true}))"
            assert not page.evaluate(close_guard)
            page.evaluate(
                "(b64) => { window.__tbCaptureState.nextScenario = { type: 'stream', displaySurface: 'browser', includeAudio: true, suppressLocalAudioPlayback: true, wavBase64: b64, loopAudio: true }; }",
                wav_b64,
            )
            page.click("#btn-start-tab")
            page.wait_for_selector("#btn-stop-tab:not(.hidden)", timeout=8000)

            _wait_until(
                lambda: page.evaluate(
                    "() => window.__tbTestWs.some(x => x.url.includes('/ws/tab-audio') && x.ws.readyState === WebSocket.OPEN)"
                ),
                timeout=5.0,
                desc="/ws/tab-audio open",
            )
            page.wait_for_timeout(400)
            assert page.evaluate(close_guard)

            # Force-close /ws/tab-audio with valid browser close code (4000) to simulate unexpected audio WS drop
            page.evaluate(
                """() => {
                    const entry = [...window.__tbTestWs].reverse().find(x => x.url.includes('/ws/tab-audio'));
                    if (entry) entry.ws.close(4000, 'simulated drop');
                }"""
            )

            # Tracks MUST immediately end and visible error prompt MUST appear
            page.wait_for_selector("#tab-feedback.err", timeout=5000)
            fb_text = page.locator("#tab-feedback").inner_text()
            assert "断开" in fb_text and "停止标签页共享" in fb_text
            track_states = page.evaluate("() => window.__tbCaptureState.lastTracks.map(t => t.readyState)")
            assert track_states and all(st == "ended" for st in track_states)

            # Wait for backend session to finish cleanly before starting Part B
            page.wait_for_selector("#btn-start-tab:not(.hidden)", timeout=8000)
            assert not page.evaluate(close_guard)

            # --------------------------------------------------------------
            # Part B: Status WS (/ws/events) disconnect -> reconnect backfills missed text & hits
            # --------------------------------------------------------------
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                resp = client.post(f"{base_url}/api/sessions/tab/start", json={"source_label": "断线重连补齐测试"})
                assert resp.status_code == 200
                sid = resp.json()["session"]["id"]

            page.reload(wait_until="networkidle")
            _wait_until(
                lambda: page.evaluate(
                    "() => window.__tbTestWs.some(x => x.url.includes('/ws/events') && x.ws.readyState === WebSocket.OPEN)"
                ),
                timeout=5.0,
                desc="/ws/events open",
            )

            events_count_before = page.evaluate(
                "() => window.__tbTestWs.filter(x => x.url.includes('/ws/events')).length"
            )
            page.evaluate(
                """() => {
                    const entry = [...window.__tbTestWs].reverse().find(x => x.url.includes('/ws/events'));
                    if (entry) entry.ws.close(4001, 'simulated events ws drop');
                }"""
            )

            # Stream 8s of synthesized Mandarin WAV into /ws/tab-audio while /ws/events is dropped
            _feed_wav_over_tab_ws_in_thread(base_url, sid, seconds=8.0)

            # Wait for /ws/events to reconnect AND automatically backfill missed finalized segment & hit!
            _wait_until(
                lambda: page.evaluate(
                    "(prev) => window.__tbTestWs.filter(x => x.url.includes('/ws/events')).length > prev && window.__tbTestWs.some(x => x.url.includes('/ws/events') && x.ws.readyState === WebSocket.OPEN)",
                    events_count_before,
                ),
                timeout=8.0,
                desc="/ws/events reconnected",
            )
            _wait_until(
                lambda: page.evaluate(
                    """() => {
                        const text = document.querySelector('#transcript-list')?.innerText || '';
                        const hitBadge = Number(document.querySelector('#badge-hit-count')?.innerText || '0');
                        return text.includes('发布会') && hitBadge >= 1;
                    }"""
                ),
                timeout=10.0,
                desc="missed segment and hit backfilled after /ws/events reconnect",
            )

            assert page_errors == [], f"JS page errors: {page_errors}"
            browser.close()
    finally:
        _stop_server(proc)


@pytest.mark.skipif(
    not Path("/Applications/Google Chrome.app").exists(),
    reason="Requires local Google Chrome for headless browser regression tests",
)
def test_ux_734px_quick_access_container_scroll_and_partial_dom_stability(tmp_path: Path):
    """Verify R3 UX fixes: 734px first-screen access, no Feishu wrap, container-only marker scroll, no partial DOM rebuild."""
    proc, base_url, _data_dir = _start_isolated_server(tmp_path)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
            context = browser.new_context(viewport={"width": 734, "height": 900})
            context.add_init_script(HARNESS_INIT_SCRIPT)
            page = context.new_page()

            page_errors: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(base_url, wait_until="networkidle")

            # 1. At 734px empty state: zero overflow, first-screen quick-nav near top, side-col well above Y=700 (was 969!)
            metrics = page.evaluate(
                """() => {
                    const quickNav = document.querySelector('#mobile-quick-nav').getBoundingClientRect();
                    const sideCol = document.querySelector('#side-col').getBoundingClientRect();
                    const feishuBtn = document.querySelector('#btn-feishu-status').getBoundingClientRect();
                    return {
                        overflow: document.documentElement.scrollWidth > window.innerWidth,
                        quickNavVisible: quickNav.height > 20,
                        quickNavY: quickNav.y,
                        sideColY: sideCol.y,
                        feishuBtnHeight: feishuBtn.height,
                    };
                }"""
            )
            assert metrics["overflow"] is False
            assert metrics["quickNavVisible"] is True
            assert metrics["quickNavY"] < 120
            assert metrics["sideColY"] < 700, f"Side col still too low on 734px empty screen: Y={metrics['sideColY']}"
            assert metrics["feishuBtnHeight"] <= 36, f"Feishu topbar chip wrapped: height={metrics['feishuBtnHeight']}"

            # Add notify keyword -> verify inline Feishu "立即配置" button stays single-line
            page.fill("#kw-input", "价格")
            page.check('input[name="kw-notify"][value="1"]')
            page.click('#kw-add-form button[type="submit"]')
            page.wait_for_selector("#feishu-unconfig-warn:not(.hidden)")
            inline_btn_h = page.evaluate("() => document.querySelector('#btn-open-feishu-inline').getBoundingClientRect().height")
            assert inline_btn_h <= 30, f"Feishu inline config button wrapped: height={inline_btn_h}"

            # 2. Verify clicking timeline marker scrolls ONLY inside #transcript-viewport (window.scrollY stays unchanged)
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                client.post(f"{base_url}/api/keywords", json={"term": "发布会", "notify": False})
                r = client.post(f"{base_url}/api/sessions/tab/start", json={"source_label": "滚动与局部更新测试"})
                sid = r.json()["session"]["id"]

            _feed_wav_over_tab_ws_in_thread(base_url, sid, seconds=22.0)

            with httpx.Client(timeout=5.0, trust_env=False) as client:
                for _ in range(80):
                    d = client.get(f"{base_url}/api/sessions/{sid}").json()
                    if d["session"]["status"] == "completed":
                        break
                    time.sleep(0.1)

            page.set_viewport_size({"width": 1280, "height": 840})
            page.reload(wait_until="networkidle")
            page.wait_for_selector("#player-card:not(.hidden)")
            page.wait_for_selector("#timeline-markers .timeline-pin")

            scroll_check = page.evaluate(
                """() => {
                    const vp = document.querySelector('#transcript-viewport');
                    const list = document.querySelector('#transcript-list');
                    const rows = list.querySelectorAll('.segment-row');
                    const lastRow = rows[rows.length - 1];
                    for (let i = 0; i < 15; i++) {
                        const filler = document.createElement('div');
                        filler.className = 'segment-row';
                        filler.style.height = '44px';
                        filler.textContent = '占位段落 ' + i;
                        list.insertBefore(filler, lastRow);
                    }
                    vp.scrollTop = 0;
                    window.scrollTo(0, 0);
                    return { scrollHeight: vp.scrollHeight, clientHeight: vp.clientHeight };
                }"""
            )
            assert scroll_check["scrollHeight"] > scroll_check["clientHeight"] + 100

            pins = page.locator("#timeline-markers .timeline-pin")
            pins.nth(pins.count() - 1).click()
            page.wait_for_timeout(450)

            after_click = page.evaluate(
                """() => {
                    const vp = document.querySelector('#transcript-viewport');
                    const track = document.querySelector('#timeline-track').getBoundingClientRect();
                    const title = document.querySelector('#player-session-title').getBoundingClientRect();
                    return {
                        winScrollY: window.scrollY,
                        vpScrollTop: vp.scrollTop,
                        trackTop: track.top,
                        trackBottom: track.bottom,
                        titleTop: title.top,
                        vh: window.innerHeight,
                    };
                }"""
            )
            assert after_click["winScrollY"] == 0, f"Page scrolled on marker click: scrollY={after_click['winScrollY']}"
            assert after_click["vpScrollTop"] > 0, "Transcript container did not scroll to target segment"
            assert 0 <= after_click["trackTop"] and after_click["trackBottom"] <= after_click["vh"]
            assert 0 <= after_click["titleTop"]

            # 3. Verify partial updates do NOT rebuild finalized segment DOM nodes
            page.reload(wait_until="networkidle")
            page.wait_for_selector("#transcript-list .segment-row")

            dom_preserved = page.evaluate(
                """() => {
                    const rows = Array.from(document.querySelectorAll('#transcript-list .segment-row'));
                    if (rows.length === 0) return { ok: false, reason: 'no rows' };
                    rows.forEach((r, idx) => { r.__tbStableToken = 'row_' + idx; });

                    const evWsEntry = [...window.__tbTestWs].reverse().find(x => x.url.includes('/ws/events'));
                    if (!evWsEntry || !evWsEntry.ws.onmessage) return { ok: false, reason: 'no events ws' };
                    const sid = document.querySelector('#audio-el').dataset.sessionId;

                    evWsEntry.ws.onmessage({ data: JSON.stringify({
                        type: 'state',
                        data: { active: true, session_id: sid, status: 'recording', source_type: 'bilibili', duration_ms: 12000, audio_level: 0.4, audio_receiving: true }
                    }) });
                    for (let k = 1; k <= 5; k++) {
                        evWsEntry.ws.onmessage({ data: JSON.stringify({
                            type: 'partial',
                            data: { session_id: sid, text: '增量识别文本第' + k + '次更新', start_ms: 12000, end_ms: 12500 + k * 100 }
                        }) });
                    }

                    const afterRows = Array.from(document.querySelectorAll('#transcript-list .segment-row'));
                    const allSameNodes = afterRows.length === rows.length && afterRows.every((r, idx) => r === rows[idx] && r.__tbStableToken === 'row_' + idx);
                    const partialText = document.querySelector('#partial-text')?.textContent || '';
                    return { ok: allSameNodes && partialText.includes('第5次更新'), allSameNodes, partialText };
                }"""
            )
            assert dom_preserved["ok"] is True, f"Partial update rebuilt finalized DOM: {dom_preserved}"

            assert page_errors == [], f"JS page errors: {page_errors}"
            browser.close()
    finally:
        _stop_server(proc)


@pytest.mark.skipif(
    not Path("/Applications/Google Chrome.app").exists(),
    reason="Requires local Google Chrome for headless browser regression tests",
)
def test_tab_silence_no_frames_detection_and_recovery(tmp_path: Path):
    """Verify distinct ~10s digital-silence vs no-frames warnings, no false normal, no auto-stop, and auto-recovery."""
    proc, base_url, _data_dir = _start_isolated_server(tmp_path)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
            context = browser.new_context(viewport={"width": 1280, "height": 860})
            context.add_init_script(HARNESS_INIT_SCRIPT)
            page = context.new_page()

            page_errors: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(base_url, wait_until="networkidle")
            page.click("#mode-tab")

            # --------------------------------------------------------------
            # 1. Digital silence (real worklet receiving all-zero PCM for ~10s) -> warning -> recovery
            # --------------------------------------------------------------
            page.evaluate(
                """() => {
                    window.__tbCaptureState.stallWorkletFrames = false;
                    window.__tbCaptureState.nextScenario = {
                        type: 'stream',
                        displaySurface: 'browser',
                        includeAudio: true,
                        suppressLocalAudioPlayback: true,
                        initialGain: 0,
                    };
                }"""
            )
            page.click("#btn-start-tab")
            page.wait_for_selector("#btn-stop-tab:not(.hidden)", timeout=8000)

            # Before warning: must NOT falsely report "音频正常" while receiving all-zero PCM
            page.wait_for_timeout(1200)
            assert page.locator("#audio-signal-label").inner_text() != "音频正常"

            # Wait for ~10s digital silence warning (distinct from no-frames)
            _wait_until(
                lambda: page.locator("#tab-feedback.warn").is_visible()
                and "数字静音" in page.locator("#tab-feedback").inner_text(),
                timeout=13.0,
                desc="10s digital silence warning",
            )
            silence_warn_text = page.locator("#tab-feedback").inner_text()
            assert "已收到标签页音频，但连续约 10 秒没有声音（数字静音）。" in silence_warn_text
            assert "PCM" not in silence_warn_text
            assert "suppressLocalAudioPlayback" not in silence_warn_text
            assert "正在播放" in silence_warn_text
            assert "共享标签页音频" in silence_warn_text
            assert "登录" in silence_warn_text
            assert "限制" in silence_warn_text
            assert "恢复外放" in silence_warn_text
            # Must NOT auto-stop recording
            assert page.locator("#btn-stop-tab").is_visible()
            assert page.locator("#audio-signal-label").inner_text() != "音频正常"

            # Recover real audible signal through the real Web Audio GainNode & AudioWorklet
            page.evaluate("() => { window.__tbCaptureState.activeGainNode.gain.value = 0.2; }")
            _wait_until(
                lambda: page.locator("#tab-feedback.ok").is_visible()
                and "已恢复" in page.locator("#tab-feedback").inner_text()
                and page.locator("#audio-signal-label").inner_text() == "音频正常",
                timeout=5.0,
                desc="auto-recovery from digital silence",
            )

            # Stop cleanly and verify tracks & state cleaned up
            page.click("#btn-stop-tab")
            page.wait_for_selector("#btn-start-tab:not(.hidden)", timeout=10000)
            track_states = page.evaluate("() => window.__tbCaptureState.lastTracks.map(t => t.readyState)")
            assert track_states and all(st == "ended" for st in track_states)

            # --------------------------------------------------------------
            # 2. No frames arriving (0 PCM frames for ~10s) -> distinct warning, never reports normal, recovers
            # --------------------------------------------------------------
            page.evaluate(
                """() => {
                    window.__tbCaptureState.stallWorkletFrames = true;
                    window.__tbCaptureState.nextScenario = {
                        type: 'stream',
                        displaySurface: 'browser',
                        includeAudio: true,
                        suppressLocalAudioPlayback: true,
                        initialGain: 0.2,
                    };
                }"""
            )
            page.click("#btn-start-tab")
            page.wait_for_selector("#btn-stop-tab:not(.hidden)", timeout=8000)

            # Zero frames -> must NEVER report "音频正常"
            page.wait_for_timeout(1200)
            assert page.locator("#audio-signal-label").inner_text() != "音频正常"

            # Wait for ~10s no-frames warning (distinct from digital silence!)
            _wait_until(
                lambda: page.locator("#tab-feedback.warn").is_visible()
                and "未收到任何音频帧" in page.locator("#tab-feedback").inner_text(),
                timeout=13.0,
                desc="10s no-frames warning",
            )
            no_frame_text = page.locator("#tab-feedback").inner_text()
            assert "数字静音" not in no_frame_text
            assert "正在播放" in no_frame_text
            assert "共享标签页音频" in no_frame_text
            assert "登录" in no_frame_text
            assert "限制" in no_frame_text
            assert page.locator("#btn-stop-tab").is_visible()
            assert page.locator("#audio-signal-label").inner_text() != "音频正常"

            # Release frames -> warning automatically clears & signal reports normal
            page.evaluate("() => { window.__tbCaptureState.stallWorkletFrames = false; }")
            _wait_until(
                lambda: page.locator("#tab-feedback.ok").is_visible()
                and "已恢复" in page.locator("#tab-feedback").inner_text()
                and page.locator("#audio-signal-label").inner_text() == "音频正常",
                timeout=5.0,
                desc="auto-recovery from no-frames",
            )

            page.click("#btn-stop-tab")
            page.wait_for_selector("#btn-start-tab:not(.hidden)", timeout=10000)
            track_states = page.evaluate("() => window.__tbCaptureState.lastTracks.map(t => t.readyState)")
            assert track_states and all(st == "ended" for st in track_states)

            assert page_errors == [], f"JS page errors: {page_errors}"
            browser.close()
    finally:
        _stop_server(proc)


@pytest.mark.skipif(
    not Path("/Applications/Google Chrome.app").exists(),
    reason="Requires local Google Chrome for headless browser regression tests",
)
def test_other_session_untouched_backpressure_stop_feishu_cooldown_zero_and_keyboard(tmp_path: Path):
    """Verify: (1) failed start / second workbench never stops active session; (2) WS backpressure stops & saves; (3) Feishu disclosure + cooldown=0 + keyboard."""
    proc, base_url, _data_dir = _start_isolated_server(tmp_path)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
            context = browser.new_context(viewport={"width": 1280, "height": 860})
            context.add_init_script(HARNESS_INIT_SCRIPT)

            page1 = context.new_page()
            page_errors: list[str] = []
            page1.on("pageerror", lambda err: page_errors.append(str(err)))

            page1.goto(base_url, wait_until="networkidle")

            # --------------------------------------------------------------
            # 1. Feishu disclosure + REAL 0-second cooldown persistence (no mock!) + keyboard accessibility
            # --------------------------------------------------------------
            feishu_put_payloads: list[dict] = []

            def _capture_feishu_put(req):
                if req.method == "PUT" and "/api/feishu/config" in req.url:
                    feishu_put_payloads.append(req.post_data_json)

            page1.on("request", _capture_feishu_put)

            page1.click("#btn-feishu-status")
            assert page1.locator("#modal-settings").is_visible()
            modal_text = page1.locator("#modal-settings").inner_text()
            assert "命中词" in modal_text and "文字片段" in modal_text and "飞书群" in modal_text
            assert "绝不发送音频" in modal_text

            page1.fill("#feishu-cooldown", "0")
            page1.click('#feishu-form button[type="submit"]')
            page1.wait_for_selector("#feishu-form-feedback:not(.hidden)")
            saved_message = page1.locator("#feishu-form-feedback").inner_text()
            assert "已保存至本机" in saved_message and "密钥不回显" in saved_message
            assert page1.locator("#feishu-secret").input_value() == ""
            assert feishu_put_payloads and feishu_put_payloads[-1]["cooldown_sec"] == 0

            # Real backend GET /api/feishu/config and GET /api/health MUST both return cooldown_sec == 0
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                assert client.get(f"{base_url}/api/feishu/config").json()["feishu"]["cooldown_sec"] == 0
                assert client.get(f"{base_url}/api/health").json()["feishu"]["cooldown_sec"] == 0

            # Escape closes modal and restores focus to trigger button
            page1.keyboard.press("Escape")
            assert not page1.locator("#modal-settings").is_visible()
            assert page1.evaluate("() => document.activeElement?.id") == "btn-feishu-status"

            # Reload real page and reopen settings -> cooldown input MUST still be "0"
            page1.reload(wait_until="networkidle")
            page1.click("#btn-feishu-status")
            assert page1.locator("#feishu-cooldown").input_value() == "0"
            page1.keyboard.press("Escape")

            # Keyboard ArrowRight switches mode tab from #mode-bilibili to #mode-tab
            page1.locator("#mode-bilibili").focus()
            page1.keyboard.press("ArrowRight")
            assert page1.locator("#panel-tab").is_visible()
            assert page1.evaluate("() => document.activeElement?.id") == "mode-tab"

            # --------------------------------------------------------------
            # 2. Active session on Page 1 MUST NOT be stopped by Page 2 conflict or start failure
            # --------------------------------------------------------------
            # Open Page 2 while idle and freeze its /ws/events handler to simulate a stale second workbench racing with Page 1
            page2 = context.new_page()
            page2.on("pageerror", lambda err: page_errors.append(str(err)))
            stop_requests_from_page2: list[str] = []
            page2.on(
                "request",
                lambda req: stop_requests_from_page2.append(req.url) if "/api/sessions/stop" in req.url else None,
            )
            page2.goto(base_url, wait_until="networkidle")
            page2.click("#mode-tab")
            page2.evaluate(
                """() => {
                    window.__tbTestWs.filter(x => x.url.includes('/ws/events')).forEach(x => { x.ws.onmessage = null; });
                }"""
            )

            page1.evaluate(
                """() => {
                    window.__tbCaptureState.nextScenario = {
                        type: 'stream',
                        displaySurface: 'browser',
                        includeAudio: true,
                        suppressLocalAudioPlayback: true,
                        initialGain: 0.15,
                    };
                }"""
            )
            page1.click("#btn-start-tab")
            page1.wait_for_selector("#btn-stop-tab:not(.hidden)", timeout=8000)

            with httpx.Client(timeout=5.0, trust_env=False) as client:
                active_sid = client.get(f"{base_url}/api/health").json()["live"]["session_id"]
                assert active_sid

            page2.evaluate(
                """() => {
                    window.__tbCaptureState.nextScenario = {
                        type: 'stream',
                        displaySurface: 'browser',
                        includeAudio: true,
                        suppressLocalAudioPlayback: true,
                        initialGain: 0.15,
                    };
                }"""
            )
            # Stale second workbench races and hits 409 conflict: must release its tracks & NEVER call /api/sessions/stop
            page2.click("#btn-start-tab")
            page2.wait_for_selector("#tab-feedback.err", timeout=5000)
            assert stop_requests_from_page2 == []
            p2_tracks = page2.evaluate("() => window.__tbCaptureState.lastTracks.map(t => t.readyState)")
            assert p2_tracks and all(st == "ended" for st in p2_tracks)

            # Confirm Page 1's active session is STILL active and recording untouched!
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                live_now = client.get(f"{base_url}/api/health").json()["live"]
                assert live_now["active"] is True
                assert live_now["session_id"] == active_sid
            page2.close()

            # --------------------------------------------------------------
            # 3. WS backpressure on Page 1 MUST explicitly stop & save (never silently drop middle frames)
            # --------------------------------------------------------------
            _wait_until(
                lambda: page1.evaluate(
                    "() => window.__tbTestWs.some(x => x.url.includes('/ws/tab-audio') && x.ws.readyState === WebSocket.OPEN)"
                ),
                timeout=5.0,
                desc="Page 1 /ws/tab-audio open",
            )
            page1.wait_for_timeout(400)
            page1.evaluate(
                """() => {
                    const entry = [...window.__tbTestWs].reverse().find(x => x.url.includes('/ws/tab-audio'));
                    if (entry) {
                        Object.defineProperty(entry.ws, 'bufferedAmount', { configurable: true, get: () => 600 * 1024 });
                    }
                }"""
            )
            page1.wait_for_selector("#tab-feedback.err", timeout=5000)
            bp_text = page1.locator("#tab-feedback").inner_text()
            assert "背压" in bp_text and "停止" in bp_text and "保存" in bp_text
            p1_tracks = page1.evaluate("() => window.__tbCaptureState.lastTracks.map(t => t.readyState)")
            assert p1_tracks and all(st == "ended" for st in p1_tracks)
            page1.wait_for_selector("#btn-start-tab:not(.hidden)", timeout=10000)

            # --------------------------------------------------------------
            # 4. Startup WS failure MUST NOT call unconditional /api/sessions/stop
            # --------------------------------------------------------------
            stop_requests_on_fail: list[str] = []
            page1.on(
                "request",
                lambda req: stop_requests_on_fail.append(req.url) if "/api/sessions/stop" in req.url else None,
            )
            page1.evaluate(
                """() => {
                    window.__tbCaptureState.failNextTabWs = true;
                    window.__tbCaptureState.nextScenario = {
                        type: 'stream',
                        displaySurface: 'browser',
                        includeAudio: true,
                        suppressLocalAudioPlayback: true,
                        initialGain: 0.15,
                    };
                }"""
            )
            page1.click("#btn-start-tab")
            page1.wait_for_selector("#tab-feedback.err", timeout=5000)
            assert "启动标签页音频采集失败" in page1.locator("#tab-feedback").inner_text()
            assert stop_requests_on_fail == []
            fail_tracks = page1.evaluate("() => window.__tbCaptureState.lastTracks.map(t => t.readyState)")
            assert fail_tracks and all(st == "ended" for st in fail_tracks)

            assert page_errors == [], f"JS page errors: {page_errors}"
            browser.close()
    finally:
        _stop_server(proc)


@pytest.mark.skipif(
    not Path("/Applications/Google Chrome.app").exists(),
    reason="Requires local Google Chrome for headless browser regression tests",
)
def test_extension_entry_guidance_live_status_and_scoped_stop(tmp_path: Path):
    """Verify PRD v2.1 extension entry link, /static/extension.html copy, live extension session UI, and scoped stop."""
    proc, base_url, _data_dir = _start_isolated_server(tmp_path)
    runner = _RealExtensionSessionRunner(base_url, wav_seconds=12.0)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
            context = browser.new_context(viewport={"width": 1280, "height": 860})
            context.add_init_script(HARNESS_INIT_SCRIPT)
            page1 = context.new_page()

            page_errors: list[str] = []
            page1.on("pageerror", lambda err: page_errors.append(str(err)))

            page1.goto(base_url, wait_until="networkidle")
            page1.click("#mode-tab")

            # 1. Verify extension entry link under "已购或登录直播"
            ext_link = page1.locator("#link-extension-setup")
            assert ext_link.is_visible()
            assert "关掉工作台也想听？设置 Chrome 扩展" in ext_link.inner_text()
            assert ext_link.get_attribute("href") == "/static/extension.html"
            assert ext_link.get_attribute("target") == "_blank"
            assert "noopener" in (ext_link.get_attribute("rel") or "")

            # Clicking opens /static/extension.html in a new tab without navigating away from workbench
            with context.expect_page() as ext_page_info:
                ext_link.click()
            ext_page = ext_page_info.value
            ext_page.wait_for_load_state("networkidle")
            assert ext_page.url.endswith("/static/extension.html")
            assert page1.url.rstrip("/") == base_url.rstrip("/")

            # 2. Verify /static/extension.html plain copy, shortcuts, pairing warning, Feishu notice & button IDs
            ext_text = ext_page.locator("body").inner_text()
            assert "可选交付件" not in ext_text
            assert "Control+Shift+U" in ext_text
            assert "Alt+Shift+U" in ext_text
            assert "Ctrl+Shift+U" not in ext_text
            assert "贴给" in ext_text
            assert "飞书" in ext_text and "命中词" in ext_text and "部分原话" in ext_text
            for btn_id in ("#btn-generate-code", "#btn-refresh", "#btn-revoke", "#btn-copy-code", "#btn-hide-code"):
                assert ext_page.locator(btn_id).count() == 1
            ext_page.close()

            # 3. Start a REAL paired Chrome extension session while workbench page1 is already open
            ext_sid = runner.start()

            # Existing workbench page1 MUST detect extension session via /api/extension/status:
            # - Hide webpage-share "keep workbench open" notice
            # - Show extension notice & background status pill clearly
            page1.wait_for_selector("#tab-notice-extension:not(.hidden)", timeout=8000)
            assert not page1.locator("#tab-notice-share").is_visible()
            ext_notice_text = page1.locator("#tab-notice-extension").inner_text()
            assert "Chrome 扩展" in ext_notice_text
            assert "关掉" in ext_notice_text
            assert "保留来源标签页" in ext_notice_text
            assert "保持 Mac 唤醒" in ext_notice_text
            assert "合盖休眠" in ext_notice_text
            assert page1.evaluate("() => window.dispatchEvent(new Event('beforeunload', {cancelable:true}))")
            assert "不要在同一页换台" in ext_notice_text
            bg_pill_text = page1.locator("#live-bg-pill").inner_text()
            assert page1.locator("#live-bg-pill").is_visible()
            assert "扩展" in bg_pill_text and "可关工作台" in bg_pill_text

            # A freshly opened second workbench tab MUST also recognize the active extension session
            page2 = context.new_page()
            page2.on("pageerror", lambda err: page_errors.append(str(err)))
            page2.goto(base_url, wait_until="networkidle")
            page2.wait_for_selector("#tab-notice-extension:not(.hidden)", timeout=8000)
            assert not page2.locator("#tab-notice-share").is_visible()
            assert page2.locator("#live-bg-pill").is_visible()
            assert "扩展" in page2.locator("#live-bg-pill").inner_text()
            page2.close()

            # 4. Clicking "停止并保存" stops the extension session with scoped ?session_id= and refreshes history
            stop_urls: list[str] = []
            page1.on(
                "request",
                lambda req: stop_urls.append(req.url) if req.method == "POST" and "/api/sessions/stop" in req.url else None,
            )
            page1.click("#btn-stop-tab")
            page1.wait_for_selector("#player-card:not(.hidden)", timeout=10000)

            assert stop_urls, "Expected scoped POST /api/sessions/stop request"
            parsed = urllib.parse.urlparse(stop_urls[-1])
            qs = urllib.parse.parse_qs(parsed.query)
            assert qs.get("session_id") == [ext_sid], f"Stop URL missing exact session_id: {stop_urls[-1]}"

            # Normal graceful stop feedback must NOT guarantee source stayed muted; asks user to check target tab only
            page1.wait_for_selector("#tab-feedback.ok", timeout=10000)
            ok_fb = page1.locator("#tab-feedback.ok").inner_text()
            assert "请本人检查目标来源标签页" in ok_fb
            assert "不会改动其他页面或系统音量" in ok_fb
            assert "取消静音" not in ok_fb

            # History tab automatically refreshes with the saved extension session
            page1.click("#tab-history")
            assert page1.locator(f'#history-list .hist-item[data-session-id="{ext_sid}"]').is_visible()

            assert page_errors == [], f"JS page errors: {page_errors}"
            browser.close()
    finally:
        runner.stop()
        _stop_server(proc)


@pytest.mark.skipif(
    not Path("/Applications/Google Chrome.app").exists(),
    reason="Requires local Google Chrome for headless browser regression tests",
)
def test_r12_extension_degraded_stop_warning_persists_and_refreshes_idle(tmp_path: Path):
    """R12: Uncooperative extension WS triggers real backend degraded stop warning; UI surfaces escaped warning, never falsely reports complete, keeps warning across disconnect/session_finished, and refreshes history & idle state."""
    proc, base_url, _data_dir = _start_isolated_server(tmp_path)
    runner = _RealExtensionSessionRunner(base_url, wav_seconds=12.0, cooperate_stop_request=False)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
            context = browser.new_context(viewport={"width": 1280, "height": 860})
            context.add_init_script(HARNESS_INIT_SCRIPT)
            page = context.new_page()

            page_errors: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(base_url, wait_until="networkidle")

            # Start real paired extension session whose WS ignores stop_request
            ext_sid = runner.start()
            page.wait_for_selector("#tab-notice-extension:not(.hidden)", timeout=8000)

            stop_urls: list[str] = []
            page.on(
                "request",
                lambda req: stop_urls.append(req.url) if req.method == "POST" and "/api/sessions/stop" in req.url else None,
            )

            # Click Stop -> backend waits for graceful_stop timeout then force-stops ONLY ext_sid with warning
            page.click("#btn-stop-tab")
            page.wait_for_selector("#tab-feedback.warn", timeout=15000)

            assert len(stop_urls) == 1
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(stop_urls[0]).query)
            assert qs.get("session_id") == [ext_sid], f"Expected scoped stop for {ext_sid}, got {stop_urls[0]}"

            warn_text = page.locator("#tab-feedback.warn").inner_text()
            assert "0.8" in warn_text or "尾段" in warn_text
            assert "外放" in warn_text
            assert "检查" in warn_text
            assert not page.locator("#tab-feedback.ok").is_visible()

            toast_text = page.locator("#toast").inner_text() if page.locator("#toast").is_visible() else ""
            assert "完成保存" not in toast_text

            # Wait briefly for any trailing session_finished / WS disconnect events and confirm warning is NOT overwritten
            page.wait_for_timeout(600)
            assert page.locator("#tab-feedback.warn").is_visible()
            assert "外放" in page.locator("#tab-feedback.warn").inner_text()

            # Workbench refreshed back to idle state and history includes ext_sid
            page.wait_for_selector("#btn-start-tab:not(.hidden)", timeout=8000)
            page.wait_for_selector("#player-card:not(.hidden)", timeout=8000)
            page.click("#tab-history")
            assert page.locator(f'#history-list .hist-item[data-session-id="{ext_sid}"]').is_visible()

            # Also verify HTML-escaping of warning text (no script/tag injection) when tail_may_be_truncated=true
            def _mock_xss_warning_stop(route):
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "session": {"id": ext_sid, "status": "completed"},
                            "stopped": True,
                            "graceful_stop": False,
                            "tail_may_be_truncated": True,
                            "warning": "收尾异常 <img id='xss-probe' src=x onerror=alert(1)> 尾部可能缺失",
                        }
                    ),
                )

            page.route("**/api/sessions/stop**", _mock_xss_warning_stop)
            page.evaluate(
                """(sid) => {
                    const evWs = [...window.__tbTestWs].reverse().find(x => x.url.includes('/ws/events'));
                    if (evWs && evWs.ws.onmessage) {
                        evWs.ws.onmessage({ data: JSON.stringify({
                            type: 'state',
                            data: { active: true, session_id: sid, status: 'recording', source_type: 'tab_audio', source_label: '扩展收听 · 指定标签页', duration_ms: 5000, audio_level: 0.2, audio_receiving: true }
                        }) });
                    }
                }""",
                ext_sid,
            )
            page.wait_for_selector("#btn-stop-tab:not(.hidden)", timeout=5000)
            page.click("#btn-stop-tab")
            page.wait_for_selector("#tab-feedback.warn", timeout=5000)
            assert page.locator("#xss-probe").count() == 0, "Warning text was not safely HTML-escaped!"
            assert "<img id='xss-probe'" in page.locator("#tab-feedback.warn").inner_text()
            page.unroute("**/api/sessions/stop**", _mock_xss_warning_stop)

            assert page_errors == [], f"JS page errors: {page_errors}"
            browser.close()
    finally:
        runner.stop()
        _stop_server(proc)


@pytest.mark.skipif(
    not Path("/Applications/Google Chrome.app").exists(),
    reason="Requires local Google Chrome for headless browser regression tests",
)
def test_r11_scoped_stop_stale_panel_does_not_stop_next_session(tmp_path: Path):
    """R11: Stale panel clicking Stop sends displayed session_id, never stops next session, warns & refreshes."""
    proc, base_url, _data_dir = _start_isolated_server(tmp_path)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
            context = browser.new_context(viewport={"width": 1280, "height": 860})
            context.add_init_script(HARNESS_INIT_SCRIPT)

            page1 = context.new_page()
            page2 = context.new_page()
            page_errors: list[str] = []
            page1.on("pageerror", lambda err: page_errors.append(str(err)))
            page2.on("pageerror", lambda err: page_errors.append(str(err)))

            page1.goto(base_url, wait_until="networkidle")
            page1.click("#mode-tab")

            # 1. Start Session 1 on page1
            page1.fill("#tab-label-input", "第一场直播")
            page1.evaluate(
                """() => {
                    window.__tbCaptureState.nextScenario = {
                        type: 'stream',
                        displaySurface: 'browser',
                        includeAudio: true,
                        suppressLocalAudioPlayback: true,
                        initialGain: 0.15,
                    };
                }"""
            )
            page1.click("#btn-start-tab")
            page1.wait_for_selector("#btn-stop-tab:not(.hidden)", timeout=8000)

            with httpx.Client(timeout=5.0, trust_env=False) as client:
                sid1 = client.get(f"{base_url}/api/health").json()["live"]["session_id"]
                assert sid1

            # 2. Open page2 so it displays Session 1 as active, then freeze its /ws/events so it stays stale on sid1
            page2.goto(base_url, wait_until="networkidle")
            page2.wait_for_selector("#btn-stop-tab:not(.hidden)", timeout=8000)
            page2.evaluate(
                """() => {
                    window.__tbTestWs.filter(x => x.url.includes('/ws/events')).forEach(x => { x.ws.onmessage = null; });
                }"""
            )

            # 3. Stop Session 1 cleanly from page1 (verifying scoped ?session_id=sid1)
            p1_stop_urls: list[str] = []
            page1.on(
                "request",
                lambda req: p1_stop_urls.append(req.url) if req.method == "POST" and "/api/sessions/stop" in req.url else None,
            )
            page1.click("#btn-stop-tab")
            page1.wait_for_selector("#btn-start-tab:not(.hidden)", timeout=10000)
            assert p1_stop_urls
            assert urllib.parse.parse_qs(urllib.parse.urlparse(p1_stop_urls[-1]).query).get("session_id") == [sid1]

            # 4. Start Session 2 on page1 while page2 is STILL stale displaying Session 1
            page1.fill("#tab-label-input", "第二场直播")
            page1.evaluate(
                """() => {
                    window.__tbCaptureState.nextScenario = {
                        type: 'stream',
                        displaySurface: 'browser',
                        includeAudio: true,
                        suppressLocalAudioPlayback: true,
                        initialGain: 0.15,
                    };
                }"""
            )
            page1.click("#btn-start-tab")
            page1.wait_for_selector("#btn-stop-tab:not(.hidden)", timeout=8000)

            with httpx.Client(timeout=5.0, trust_env=False) as client:
                sid2 = client.get(f"{base_url}/api/health").json()["live"]["session_id"]
                assert sid2 and sid2 != sid1

            # 5. Stale page2 clicks Stop -> MUST send ?session_id=sid1, MUST NOT stop sid2, MUST warn & refresh!
            p2_stop_urls: list[str] = []
            page2.on(
                "request",
                lambda req: p2_stop_urls.append(req.url) if req.method == "POST" and "/api/sessions/stop" in req.url else None,
            )
            page2.click("#btn-stop-tab")
            page2.wait_for_selector("#tab-feedback.warn", timeout=6000)

            assert len(p2_stop_urls) == 1, f"Expected single scoped stop from stale page2, got: {p2_stop_urls}"
            p2_qs = urllib.parse.parse_qs(urllib.parse.urlparse(p2_stop_urls[0]).query)
            assert p2_qs.get("session_id") == [sid1], f"Stale page2 must send displayed sid1, got: {p2_stop_urls[0]}"

            # Must NOT falsely report saved
            toast_text = page2.locator("#toast").inner_text() if page2.locator("#toast").is_visible() else ""
            assert "完成保存" not in toast_text
            assert "已保存" not in toast_text
            fb_warn = page2.locator("#tab-feedback").inner_text()
            assert "已变化" in fb_warn or "已结束" in fb_warn or "不一致" in fb_warn or "切换" in fb_warn

            # Session 2 MUST still be active on server AND page2 refreshed to show Session 2!
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                live_after = client.get(f"{base_url}/api/health").json()["live"]
                assert live_after["active"] is True
                assert live_after["session_id"] == sid2

            _wait_until(
                lambda: "第二场直播" in page2.locator("#live-status-source").inner_text(),
                timeout=6.0,
                desc="stale page2 refreshed to display active Session 2",
            )

            # 6. Cleanly stop Session 2 from page1 with scoped ?session_id=sid2
            page1.click("#btn-stop-tab")
            page1.wait_for_selector("#btn-start-tab:not(.hidden)", timeout=10000)
            assert urllib.parse.parse_qs(urllib.parse.urlparse(p1_stop_urls[-1]).query).get("session_id") == [sid2]

            assert page_errors == [], f"JS page errors: {page_errors}"
            browser.close()
    finally:
        _stop_server(proc)


@pytest.mark.skipif(
    not Path("/Applications/Google Chrome.app").exists(),
    reason="Requires local Google Chrome for headless browser regression tests",
)
def test_r14_long_session_hits_sort_filter_feishu_visibility_and_focus_stability(tmp_path: Path):
    """R14: 2h38m long session — newest-first hits, sort toggle, filter, 1-click Feishu, incremental DOM/anchor/focus, no live autoplay."""
    data_dir = tmp_path / "tab_ui_data"
    recordings_dir = data_dir / "recordings"
    exports_dir = data_dir / "exports"
    recordings_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)

    sid = "s_20261227_r14long01"
    wav_path = recordings_dir / f"{sid}.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000, dtype="<i2").tobytes())

    db = Database(data_dir / "tingbiao.db", recordings_dir, exports_dir)
    kw_price = db.create_keyword("价格", notify=True)
    kw_launch = db.create_keyword("发布会", notify=False)

    db.create_session(
        session_id=sid,
        source_type="tab_audio",
        source_label="2小时38分长时直播回听",
        audio_path=wav_path,
        status="completed",
        status_message="已完成收听并保存",
    )

    total_hits = 400
    duration_ms = 9_480_000  # 02:38:00
    matched_hits: list[MatchedHit] = []
    last_seg_id = 0
    for idx in range(total_hits):
        # Spread from 00:06 (6000ms) to 02:38:00 (9,480,000ms)
        t_ms = 6000 + int(round(idx * (duration_ms - 6000) / (total_hits - 1)))
        is_price = idx % 2 == 0
        term = "价格" if is_price else "发布会"
        kw_id = int(kw_price["id"] if is_price else kw_launch["id"])
        text = f"第{idx + 1}条讲解提到{term}重点细节"
        seg = db.add_segment(
            session_id=sid,
            seq=idx + 1,
            text=text,
            start_ms=t_ms,
            end_ms=t_ms + 3000,
        )
        seg_id = int(seg["id"])
        last_seg_id = seg_id
        pos = text.index(term)
        matched_hits.append(
            MatchedHit(
                keyword_id=kw_id,
                keyword_term=term,
                notify=is_price,
                start_segment_id=seg_id,
                end_segment_id=seg_id,
                start_char_idx=pos,
                end_char_idx=pos + len(term),
                audio_ms=t_ms,
                matched_text=term,
                snippet=text,
                cross_segment=False,
                spans=(SegmentSpan(segment_id=seg_id, raw_start=pos, raw_end=pos + len(term)),),
            )
        )
    db.add_hits(sid, matched_hits)
    db.create_notification(
        session_id=sid,
        hit_ids=[1],
        keywords=["价格"],
        audio_ms=6000,
        snippet="最早一次价格提醒",
        status="sent",
    )
    db.create_notification(
        session_id=sid,
        hit_ids=[399],
        keywords=["价格"],
        audio_ms=duration_ms - 5000,
        snippet="最近一次价格提醒失败",
        status="failed",
        error_message="模拟网络超时",
    )
    db.update_session(sid, status="completed", duration_ms=duration_ms, ended=True)
    db._conn.close()

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["TINGBIAO_DATA_DIR"] = str(data_dir)
    env["TINGBIAO_PORT"] = str(port)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    proc = subprocess.Popen(
        [sys.executable, "-m", "tingbiao", "--port", str(port), "--data-dir", str(data_dir), "--log-level", "warning"],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        _wait_ready(base_url)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
            context = browser.new_context(viewport={"width": 1280, "height": 860})
            context.add_init_script(HARNESS_INIT_SCRIPT)
            page = context.new_page()

            page_errors: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(base_url, wait_until="networkidle")
            page.wait_for_selector("#player-card:not(.hidden)", timeout=8000)

            # Open Hits & Feishu tab
            page.click("#tab-hits")
            page.wait_for_selector("#hits-list .hit-card")

            # 1. Default order is newest-first (02:38:00 at top, NOT 00:06), chunked for performance
            assert page.locator("#btn-hits-sort-newest").get_attribute("aria-pressed") == "true"
            first_hit_text = page.locator("#hits-list .hit-card").first.inner_text()
            assert "02:38:00" in first_hit_text, f"Expected latest hit at top, got: {first_hit_text}"
            initial_rendered = page.locator("#hits-list .hit-card").count()
            assert 50 <= initial_rendered < total_hits, f"Expected chunked initial render, got {initial_rendered}"
            assert page.locator("#btn-hits-load-more").is_visible()

            # 2. 1-click Feishu visibility: subtab is near top of pane (NOT buried below 400 hits!)
            subtab_notifs_box = page.locator("#subtab-notifs").bounding_box()
            assert subtab_notifs_box is not None and subtab_notifs_box["y"] < 320
            assert "失败" in page.locator("#notif-latest-tag").inner_text()

            page.click("#subtab-notifs")
            assert page.locator("#notifs-section").is_visible()
            first_notif_text = page.locator("#notifs-list .notif-item").first.inner_text()
            assert "失败" in first_notif_text and "模拟网络超时" in first_notif_text
            page.click("#subtab-hits")

            # 3. Switch to oldest-first -> 00:06 at top; timeline order stays strictly chronological
            page.click("#btn-hits-sort-oldest")
            assert page.locator("#btn-hits-sort-oldest").get_attribute("aria-pressed") == "true"
            assert "00:06" in page.locator("#hits-list .hit-card").first.inner_text()

            timeline_clusters = page.evaluate(
                """() => Array.from(document.querySelectorAll('#timeline-markers .timeline-cluster')).map(el => ({
                    startMs: Number(el.dataset.startMs),
                    endMs: Number(el.dataset.endMs),
                    count: Number(el.dataset.hitCount),
                }))"""
            )
            assert 6 <= len(timeline_clusters) <= 24
            assert sum(c["count"] for c in timeline_clusters) == total_hits
            assert timeline_clusters[0]["startMs"] == 6000 and timeline_clusters[-1]["endMs"] == duration_ms
            starts = [c["startMs"] for c in timeline_clusters]
            assert starts == sorted(starts), "Timeline markers must remain in original chronological order"

            # 4. Switch back to newest-first and verify "显示全部" reaches all old hits including 00:06
            page.click("#btn-hits-sort-newest")
            page.click("#btn-hits-load-all")
            assert page.locator("#hits-list .hit-card").count() == total_hits
            assert "00:06" in page.locator("#hits-list .hit-card").last.inner_text()

            # 5. Keyword filter searches across ALL hits and keeps newest-first order
            page.select_option("#hits-filter-select", "价格")
            filtered_first = page.locator("#hits-list .hit-card").first.inner_text()
            assert "价格" in filtered_first and "发布会" not in filtered_first
            assert "第399条" in filtered_first
            page.select_option("#hits-filter-select", "")

            # 6. Live incoming hit preserves scroll anchor, DOM node identity, focus & filter, and NEVER auto-plays audio
            live_check = page.evaluate(
                """(args) => {
                    const { sid, lastSegId } = args;
                    const evWsEntry = [...window.__tbTestWs].reverse().find(x => x.url.includes('/ws/events'));
                    if (!evWsEntry || !evWsEntry.ws.onmessage) return { ok: false, reason: 'no events ws' };

                    // Simulate live active recording on this session
                    evWsEntry.ws.onmessage({ data: JSON.stringify({
                        type: 'state',
                        data: { active: true, session_id: sid, status: 'recording', source_type: 'tab_audio', source_label: '2小时38分长时直播回听', duration_ms: 9500000, audio_level: 0.3, audio_receiving: true }
                    }) });

                    const vp = document.querySelector('#hits-list-viewport');
                    const cardsBefore = Array.from(document.querySelectorAll('#hits-list .hit-card'));
                    const targetCard = cardsBefore[10];
                    targetCard.__tbFocusToken = 'keep_me';
                    targetCard.focus({ preventScroll: true });
                    vp.scrollTop = 600;
                    const scrollBefore = vp.scrollTop;

                    // Deliver new live segment with a new hit
                    const newSegId = lastSegId + 1;
                    const newHitId = 999999;
                    evWsEntry.ws.onmessage({ data: JSON.stringify({
                        type: 'segment',
                        data: {
                            session_id: sid,
                            segment: { id: newSegId, seq: 999, text: '最新刚才聊到了价格变化', start_ms: 9500000, end_ms: 9503000 },
                            hits: [{
                                id: newHitId,
                                keyword_term: '价格',
                                notify: true,
                                start_segment_id: newSegId,
                                end_segment_id: newSegId,
                                start_char_idx: 7,
                                end_char_idx: 9,
                                audio_ms: 9500000,
                                snippet: '最新刚才聊到了价格变化',
                                cross_segment: false,
                                spans: [{ segment_id: newSegId, raw_start: 7, raw_end: 9 }],
                            }]
                        }
                    }) });

                    const firstAfter = document.querySelector('#hits-list .hit-card');
                    const activeEl = document.activeElement;
                    const scrollAfter = vp.scrollTop;
                    return {
                        ok: true,
                        firstIsNew: firstAfter && firstAfter.dataset.hitId === String(newHitId),
                        focusPreserved: activeEl === targetCard && activeEl.__tbFocusToken === 'keep_me',
                        anchorShiftedDown: scrollAfter > scrollBefore,
                    };
                }""",
                {"sid": sid, "lastSegId": last_seg_id},
            )
            assert live_check["ok"] is True, f"Live check setup failed: {live_check}"
            assert live_check["firstIsNew"] is True
            assert live_check["focusPreserved"] is True
            assert live_check["anchorShiftedDown"] is True

            # Clicking a hit card while live recording MUST NOT auto-play <audio>
            page.locator("#hits-list .hit-card").first.click()
            page.wait_for_timeout(120)
            assert page.evaluate("() => document.querySelector('#audio-el').paused") is True

            # 7. Narrow screen (415px): zero horizontal overflow & clean sub-tabs
            page.set_viewport_size({"width": 415, "height": 840})
            page.wait_for_timeout(120)
            assert page.evaluate("() => document.documentElement.scrollWidth > window.innerWidth") is False
            assert page.locator("#subtab-hits").is_visible()
            assert page.locator("#subtab-notifs").is_visible()

            assert page_errors == [], f"JS page errors: {page_errors}"
            browser.close()
    finally:
        _stop_server(proc)

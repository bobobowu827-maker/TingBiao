"""E20: same timed speech through direct HTTP, native tab sharing or the MV3 extension.

The labels never go to the application.  Delivery timestamps come from an
independently signed loopback receiver, with a common monotonic clock.  A
sleep, an unbracketed speech endpoint or a missing marker invalidates timing.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import re
import secrets
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_delivery as delivery
from scripts import verify_isolation as direct
from scripts import verify_production_extension as ext
from scripts.feishu_receipt import visible_text

MANIFEST = ROOT / "test_artifacts/fixtures/latency.json"
INTERFERENCE = ROOT / "test_artifacts/fixtures/interference.json"
SLOT = 33000
TERMS = ("发布会", "价格")


def inputs(slots):
    ref = json.loads(MANIFEST.read_text(encoding="utf-8"))
    samples = subprocess.check_output([
        "ffmpeg", "-loglevel", "error", "-nostdin", "-i",
        str(ROOT / "test_artifacts/fixtures/voice_60slots_33min.flac"),
        "-ar", "16000", "-ac", "1", "-f", "s16le", "-",
    ])
    if hashlib.sha256(samples).hexdigest() != ref["s16le_mono_pcm_sha256"]:
        raise ValueError("PCM differs from the labeled recording")
    if len(samples) != 60 * SLOT * 32 or not 1 <= slots <= 60:
        raise ValueError("Incorrect recording duration or slot count")
    labels = ref["expected"][:slots]
    if len(labels) != slots or any(
        x["slot"] != i + 1 or x["label"] not in TERMS
        or not i * SLOT < x["offsetMs"] < x["stopMs"] < i * SLOT + 9000
        for i, x in enumerate(labels)
    ):
        raise ValueError("Invalid timing manifest")
    return samples[:slots * SLOT * 32], labels


def control_source():
    """The other tab says both target terms as well as six unrelated terms."""
    m = json.loads(INTERFERENCE.read_text(encoding="utf-8"))
    data = (ROOT / "test_artifacts/fixtures/keyword_interference.wav").read_bytes()
    if hashlib.sha256(data).hexdigest() != m["wav_sha256"]:
        raise ValueError("Control audio differs from the standalone ASR check")
    sr, b = ext.wav_bytes_to_float32(data)
    unique = tuple(m["unique_terms"])
    if (sr != 16000 or len(b) != m["total_samples"] or set(m["shared_terms"]) != set(TERMS)
            or len(set(unique)) != 6 or set(unique).intersection(TERMS)
            or not all(w in m["standalone_asr"]["full_transcript"] for w in unique + TERMS)):
        raise ValueError("Invalid interference calibration")
    return ext.mix_speech_and_tone(b, ext.B_TONE_HZ, ext.B_TONE_AMP, sr=sr), unique


def control_terms(segments, unique, lead_ms):
    """Keep the original word-list diagnostics, including A-only ASR errors."""
    text, owners = "", []
    for seg in segments:
        part = "".join(seg["text"].split())
        text += part
        owners.extend([seg] * len(part))
    diagnostics = []
    for term in dict.fromkeys((*ext.B_EXTENDED_WORDS, *unique)):
        for match in re.finditer(re.escape(term), text):
            first, last = owners[match.start()], owners[match.end() - 1]
            diagnostics.append({
                "term": term, "exclusive_to_new_control": term in unique,
                "slot": (first["start_ms"] - lead_ms) // SLOT + 1,
                "start_ms": first["start_ms"], "end_ms": last["end_ms"],
                "text": first["text"] if first is last else first["text"] + last["text"],
            })
    return {w: text.count(w) for w in unique}, diagnostics


def direct_proof(path, pcm):
    """The served stream is exactly A, followed by silence while capture stops."""
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
            raise ValueError("Unexpected recording format")
        recorded = f.readframes(len(pcm) // 2)
        tail = f.readframes(f.getnframes())
    return {
        "source_samples": len(pcm) // 2, "tail_samples": len(tail) // 2,
        "source_pcm_sha256": hashlib.sha256(pcm).hexdigest(),
        "recorded_prefix_sha256": hashlib.sha256(recorded).hexdigest(),
        "identical": recorded == pcm, "silent_tail": not any(tail),
        "passed": recorded == pcm and not any(tail),
    }


def browser_proof(wav, pcm, b_wav):
    # Reuse E15's fixed 4-second and 100-ms thresholds for the full duration.
    # E20's positive is the generated B signal. E15 also captures B in Chrome.
    _, b = ext.wav_bytes_to_float32(b_wav)
    a = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    analysis = ext.evaluate_b_beacon_windowed_controls(
        real_chunks_factory=lambda: ext.iter_wav_chunks(wav["audio_path"]),
        pos_b_chunks_factory=lambda: iter([b]),
        pure_a_loop_unit=a, b_tone_unit=b, total_samples=wav["total_samples"],
    )
    analysis["generated_b_positive_control"] = analysis.pop("tab_b_positive_control")
    analysis["checks"]["generated_b_positive_alarmed"] = analysis["checks"].pop("tab_b_positive_alarmed")
    return {
        "b_playback_sha256": hashlib.sha256(b_wav).hexdigest(),
        "source_pcm_sha256": hashlib.sha256(pcm).hexdigest(),
        "beacon": analysis, "passed": analysis["all_controls_pass"],
    }


def source_times(points, labels, *, packet_clock):
    """Convert speech-end offsets to local times using adjacent source readings."""
    offsets = [p[0] for p in points]
    if any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("The source clock went backwards")
    result = []
    for label in labels:
        end = label["stopMs"]
        j = bisect.bisect_left(offsets, end)
        if j == 0 or j == len(offsets):
            raise ValueError("Missing source timestamps on one side of a word")
        left, right = points[j-1], points[j]
        # HTTP: delivery of the packet containing the final sample. Browser:
        # interpolation around HTMLMediaElement.currentTime at actual playback.
        t = right[1] if packet_clock else (
            left[1] + (right[1] - left[1]) * (end - left[0]) / (right[0] - left[0])
        )
        result.append((round(t, 2), round(right[1] - left[1], 2)))
    return result


def summarize(labels, times, hits, requests, lead_ms):
    """Require the same word, audio position, and slot. Count extras separately."""
    events = []
    for req in requests:
        body = visible_text(req["body_without_sign"])
        term = re.search(r"^命中词：(.+)$", body, re.M)
        pos = re.search(r"^录音位置：(\d+):(\d+)$", body, re.M)
        events.append({
            "term": term[1] if term else None,
            "second": int(pos[1])*60 + int(pos[2]) if pos else None,
            "time_ms": req["received_rel_ms"],
            "signed": bool(req["path_matched"] and req["signature_valid"]),
        })
    rows, used_hits, used_events = [], set(), set()
    for label, (end, gap) in zip(labels, times, strict=True):
        idx, word = label["slot"], label["label"]
        eligible = [
            (i, h) for i, h in enumerate(hits)
            if h["keyword_term"] == word
            and label["offsetMs"] - 500 <= h["audio_ms"] - lead_ms <= label["stopMs"] + 1000
        ]
        hit = eligible[0][1]["audio_ms"] if eligible else None
        if hit is not None:
            used_hits.add(eligible[0][0])
        matches = [
            (i, ev) for i, ev in enumerate(events)
            if hit is not None and ev["term"] == word and ev["second"] == hit // 1000
        ]
        first = matches[0][1] if matches else None
        if first:
            used_events.add(matches[0][0])
        rows.append({
            "slot": idx, "term": word, "source_end_ms": end, "probe_gap_ms": gap,
            "hit_ms": hit, "receipts": len(matches),
            "received_ms": first["time_ms"] if first else None,
            "delay_ms": round(first["time_ms"] - end, 2) if first else None,
        })
    delays = sorted(row["delay_ms"] for row in rows if row["delay_ms"] is not None)
    return {
        "expected": len(rows), "recognized": len(used_hits), "received": len(delays),
        "missing_slots": [r["slot"] for r in rows if r["hit_ms"] is None],
        "extra_hits": len(hits) - len(used_hits),
        "extra_receipts": len(events) - len(used_events),
        "duplicates": sum(max(0, r["receipts"] - 1) for r in rows),
        "invalid_signatures": sum(not ev["signed"] for ev in events),
        "before_labeled_end": sum(t < 0 for t in delays),
        "median_ms": round(statistics.median(delays), 2) if delays else None,
        "p95_ms": delays[math.ceil(0.95 * len(delays)) - 1] if delays else None,
        "max_ms": max(delays, default=None), "over_6s": sum(t > 6000 for t in delays),
        "observations": rows,
    }


def prepare_service(stack, tmp, mock, secret, stream_url):
    port = direct.find_free_port()
    env = dict(os.environ, TINGBIAO_DATA_DIR=str(tmp / "data"),
               TINGBIAO_MODELS_DIR=str(ROOT / "models"), TINGBIAO_PORT=str(port),
               TINGBIAO_TEST_WEBHOOK_ALLOWLIST="127.0.0.1",
               NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    args = ["--port", str(port), "--data-dir", str(tmp / "data")]
    cmd = [sys.executable, "-m", "tingbiao", *args, "--log-level", "warning"]
    if stream_url:
        cmd = [sys.executable, str(ROOT / "scripts/verify_isolation.py"), "--qa-server",
               *args, "--models-dir", str(ROOT / "models"), "--mock-room-id",
               direct.TEST_ROOM_ID, "--mock-stream-url", stream_url]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    stack.callback(direct.terminate_subprocess_group, proc)
    client = stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{port}",
                                              timeout=30, trust_env=False))
    if not ext.wait_server_ready(client)["asr"]["ready"]:
        raise RuntimeError("Local speech model not available")
    client.put("/api/feishu/config", json={
        "webhook_url": mock, "secret": secret, "cooldown_sec": 60,
    }).raise_for_status()
    for word in TERMS:
        client.post("/api/keywords", json={"term": word, "notify": True}).raise_for_status()
    return client


def pair(ctx, dashboard, client):
    sw = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker")
    origin = sw.url.split("/")[2]
    options = ext.find_or_open_options_page(ctx, f"chrome-extension://{origin}/options.html")
    guide = ctx.new_page()
    guide.goto(str(client.base_url.join("/static/extension.html")))
    guide.click("#btn-generate-code")
    guide.wait_for_selector("#pair-code-value:visible")
    code = guide.locator("#pair-code-value").inner_text().strip()
    if not ext.PAIR_CODE_RE.fullmatch(code):
        raise RuntimeError("Pairing code not generated")
    options.bring_to_front()
    options.fill("#input-port", str(client.base_url.port))
    options.click("#btn-save-port")
    ext.poll_ui_condition("local port", lambda: f":{client.base_url.port}/" in ext.locator_text(options, "#kv-ws"))
    options.fill("#input-pair-code", code)
    options.click("#btn-pair")
    ext.poll_ui_condition("pairing complete", lambda: ext.locator_text(options, "#kv-binding").startswith("ext_"))
    for page in (guide, options, dashboard):
        page.close()


def play_browser(stack, tmp, client, mode, pcm, b_wav, points, origin):
    # Both browser paths use the same Chrome binary, the same two local
    # players, and the same untouched media element clock.
    title = "E20-" + secrets.token_hex(10)
    media = ext.LocalMediaServers(
        direct.build_wav_header_bytes(len(pcm)) + pcm, b_wav,
        source_title=title,
    )
    stack.callback(media.stop)
    media.start()
    driver = stack.enter_context(ext.temp_playwright_no_focus_emulation_driver(enabled=True))
    pw = stack.enter_context(sync_playwright())
    args = ["--headless=new", "--disable-audio-output", "--autoplay-policy=no-user-gesture-required",
            "--no-first-run", "--no-default-browser-check",
            "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost"]
    if mode == "tab":
        args += [f"--auto-select-tab-capture-source-by-title={title}"]
    else:
        args += [f"--disable-extensions-except={ext.EXT_DIR}", f"--load-extension={ext.EXT_DIR}"]
    profile = str(tmp / "profile")
    ctx = pw.chromium.launch_persistent_context(
        profile, executable_path=str(ext.DEFAULT_CHROME), headless=False, args=args,
        ignore_default_args=ext.build_chrome_ignore_default_args(normal_background=True),
    )
    stack.callback(ctx.close)
    flags = ext.audit_chrome_cmdline(profile)
    if (not flags["found_browser_process"] or not flags["has_disable_audio_output"]
            or flags["has_mute_audio"] or any(flags["has_" + s[2:].replace("-", "_")]
                                               for s in ext.NORMAL_BACKGROUND_EXCLUDED_FLAGS)):
        raise RuntimeError("Unexpected test browser configuration")
    dashboard = ctx.new_page()
    dashboard.goto(str(client.base_url))
    dashboard.wait_for_selector("#session-state-text")
    if mode == "extension":
        pair(ctx, dashboard, client)
    source, other = ctx.new_page(), ctx.new_page()
    source.goto(f"http://127.0.0.1:{media.port_a}/tab-a")
    source.bring_to_front()
    inspector = ctx.new_cdp_session(source)
    chrome_version = inspector.send("Browser.getVersion")["product"]
    inspector.detach()
    source.wait_for_function("() => document.querySelector('audio').readyState >= 2",
                             polling=100, timeout=8000)
    other.goto(f"http://127.0.0.1:{media.port_a}/tab-b")
    other.bring_to_front()
    other.evaluate("() => window.__startPlayback()")
    if mode == "tab":
        dashboard.bring_to_front()
        dashboard.click("#mode-tab")
        dashboard.click("#btn-start-tab")
    else:
        ext.trigger_execute_action(ctx, source)
    live = ext.wait_live_state(client, lambda st: st.get("active") and st.get("duration_ms", 0) >= 200)
    if not live.get("active") or not live.get("duration_ms"):
        raise RuntimeError(f"{mode}: no audio frames received")
    sid = live["session_id"]
    other.bring_to_front()
    source.evaluate("() => window.__startPlayback()")
    duration = len(pcm) / 32000
    deadline = time.monotonic() + duration + 12
    max_rtt = 0
    last_log = -1
    checks = 0
    while True:
        start = time.monotonic()
        ms, paused, ended = source.evaluate(
            "() => {const a=document.querySelector('audio');return [1000*a.currentTime,a.paused,a.ended]}"
        )
        done = time.monotonic()
        max_rtt = max(max_rtt, (done - start) * 1000)
        points.append((ms, ((start + done)/2 - origin) * 1000))
        if int(ms / 30000) > last_log:
            last_log = int(ms / 30000)
            checks += 1
            good = other.evaluate("""() => {
                const b=window.__playbackStatus();
                return document.visibilityState==='visible' && !b.paused && b.rms > 0.01
            }""")
            if not good or client.get("/api/health").json()["live"].get("session_id") != sid:
                raise RuntimeError("Foreground player or target stopped")
            print(f"{mode}: {ms/1000:.1f}s / {duration:.0f}s", flush=True)
        if ended:
            break
        if paused or done > deadline:
            raise RuntimeError("Playback paused or exceeded clock bound")
        time.sleep(0.25)
    # Allow the real worklet/offscreen tail to reach the backend.
    time.sleep(1.1)
    if mode == "tab":
        dashboard.bring_to_front()
        if not dashboard.locator("#btn-stop-tab").is_visible():
            dashboard.click("#mode-tab", timeout=5000)
        dashboard.click("#btn-stop-tab", timeout=5000)
    else:
        client.post("/api/sessions/stop", params={"session_id": sid}).raise_for_status()
    return sid, {"chrome": chrome_version, "foreground_checks": checks,
                 "driver": driver, "flags": flags, "max_clock_rtt_ms": round(max_rtt, 2)}


def run(mode, slots):
    pcm, labels = inputs(slots)
    b_wav, unique = control_source()
    points = []
    start_utc = datetime.now(timezone.utc)
    origin = time.monotonic()
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="hearing_e20_")))
        secret = secrets.token_hex(24)
        receiver = delivery.LocalFeishuStandIn("/open-apis/bot/v2/hook/" + secrets.token_hex(16), secret)
        url = receiver.start()
        stack.callback(receiver.stop)
        receiver.set_input_start_mono(origin)
        stream_url = None
        if mode == "direct":
            # Extra silence keeps FFmpeg connected while the workbench stops.
            source = direct.LocalLiveAudioStreamServer(
                np.frombuffer(pcm + bytes(32000 * 15), dtype="<i2"), chunk_ms=20,
            )
            source.on_chunk_sent = lambda n, t: points.append((n/16, (t-origin)*1000))
            stream_url = source.start()
            stack.callback(source.stop)
        client = prepare_service(stack, tmp, url, secret, stream_url)
        if mode == "direct":
            resp = client.post("/api/sessions/bilibili/start", json={"input": direct.TEST_ROOM_ID})
            resp.raise_for_status()
            sid = resp.json()["session"]["id"]
            last_log, deadline = -1, time.monotonic() + slots * 33 + 10
            while True:
                state = client.get("/api/health").json()["live"]
                if state.get("session_id") != sid or time.monotonic() > deadline:
                    raise RuntimeError("Direct stream stopped early or timed out")
                ms = state.get("duration_ms", 0)
                if ms // 30000 > last_log:
                    last_log = ms // 30000
                    print(f"direct: {ms/1000:.1f}s / {slots*33}s", flush=True)
                if ms >= slots * SLOT:
                    break
                time.sleep(0.25)
            client.post("/api/sessions/stop", params={"session_id": sid}).raise_for_status()
            if len(source.requests) != 1:
                raise RuntimeError("Unexpected reconnection")
            info = {"http_chunk_ms": 20, "stream_requests": 1}
        else:
            sid, info = play_browser(stack, tmp, client, mode, pcm, b_wav, points, origin)
        detail = ext.wait_session_finalized(client, sid)
        if detail.get("session", {}).get("status") != "completed":
            raise RuntimeError("Session not finalized")
        detail = ext.wait_notifications_settled(client, sid)
        times = source_times(list(points), labels, packet_clock=mode == "direct")
        wav = ext.fetch_session_wav_and_markers(client, sid, tmp, load_pcm=False)
        _, head = ext.read_wav_prefix_float32(wav["audio_path"], 25 * 16000)
        ref = np.frombuffer(pcm, dtype="<i2", count=20*16000).astype(np.float32) / 32768
        alignment = ext.max_norm_xcorr(head, ref, ds=1)
        lead_ms = round(alignment["best_lag_sec"] * 1000)
        hits = detail["hits"]
        summary = summarize(labels, times, hits, receiver.snapshot_received(), lead_ms)
        notices = detail["notifications"]
        elapsed = [n["delivery_latency_ms"] for n in notices if n["delivery_latency_ms"] is not None]
        counts, diagnostics = control_terms(detail["segments"], unique, lead_ms)
        b_words = sum(counts.values())
        end_utc = datetime.now(timezone.utc)
        time_diff = abs((end_utc-start_utc).total_seconds() - (time.monotonic()-origin))
        proof = (direct_proof(wav["audio_path"], pcm) if mode == "direct"
                 else browser_proof(wav, pcm, b_wav))
        checks = {
            "no_sleep_detected": time_diff < 0.5,
            "word_clock_brackets": max(gap for _, gap in times) < 500,
            "clock_roundtrip": info.get("max_clock_rtt_ms", 0) < 150,
            "alignment": alignment["peak_corr"] > 0.35 and -250 <= lead_ms <= 5000,
            "duration": abs(wav["export_duration_ms"] - slots*SLOT - lead_ms) < 2500,
            "no_control_terms": b_words == 0,
            "audio_control": proof["passed"],
            "no_recorded_input_breaks": detail.get("input_breaks") == [],
            "no_negative_intervals": summary["before_labeled_end"] == 0,
            "at_least_50_receipts_for_full_run": slots < 60 or summary["received"] >= 50,
            "loopback_ack_within_one_second": (
                len(elapsed) == len(notices) and max(elapsed, default=1001) <= 1000
                and all(n["attempts"] == 1 for n in notices)
            ),
            "cues_match_terms_and_positions": (
                len(hits) == len(wav["markers"]) and all(
                    h["audio_ms"] == m["ms"] and m["label"].startswith(f"[{h['keyword_term']}]")
                    for h, m in zip(hits, wav["markers"])
                )
            ),
            "all_notices_accounted": (
                len(hits) == len(notices) == summary["recognized"] == summary["received"]
                and not summary["extra_receipts"] and not summary["invalid_signatures"]
                and all(n["status"] == "sent" for n in notices)
            ),
            "p95_within_goal": summary["p95_ms"] is not None and summary["p95_ms"] <= 6000,
        }
        return {
            "mode": mode, "started_utc": start_utc.isoformat(), "ended_utc": end_utc.isoformat(),
            "elapsed_clock_difference_ms": round(time_diff * 1000, 2), "source": info,
            "clock_readings": len(points), "audio_ms": wav["export_duration_ms"],
            "input_break_count": len(detail.get("input_breaks", [])),
            "alignment": alignment, "wav_cues": len(wav["markers"]), "b_terms": b_words,
            "b_played": mode != "direct", "b_exclusive_counts": counts,
            "vocabulary_diagnostics": diagnostics, "audio_control": proof,
            "max_notification_delivery_ms": max(elapsed, default=None),
            "checks": checks, "passed": all(checks.values()), **summary,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("direct", "tab", "extension"), required=True)
    parser.add_argument("--slots", type=int, default=60)
    parser.add_argument("--report-json", type=Path, required=True)
    args = parser.parse_args()
    delivery.assert_not_formal_data_dir(args.report_json)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    if args.report_json.exists():
        parser.error("Choose a new report filename")
    try:
        report = run(args.mode, args.slots)
    except Exception as exc:
        # Playwright error payloads can contain a temporary pairing code.
        detail = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else ""
        print(f"{args.mode} failed: {type(exc).__name__} {ext.PAIR_CODE_SEARCH_RE.sub('[redacted]', detail)[:180]}")
        import traceback
        for frame in traceback.extract_tb(exc.__traceback__):
            if frame.filename == __file__:
                print(f"{frame.name} at line {frame.lineno}")
        return 2
    with args.report_json.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")
    print({k: v for k, v in report.items() if k not in {"source", "observations", "audio_control"}})
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

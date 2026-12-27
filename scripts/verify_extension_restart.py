"""E23. Exercise worker loss only in our own unpacked extension's disposable Chrome.

Keep A and B playing in separate tabs of the same window, with B selected.
Close the dashboard. Force the *extension service worker* to exit without
closing the offscreen page, then observe what really happens to the session.
No user browser, real accounts, hardware audio or external requests required.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import sys
import tempfile
import time

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verify_input_latency import delivery, ext, pair, prepare_service


def target(inspector, expected_url):
    found = [item for item in inspector.send("Target.getTargets")["targetInfos"]
             if item["type"] == "service_worker" and item["url"] == expected_url]
    return found[0]["targetId"] if len(found) == 1 else None


def stage_health(client, sid, minimum):
    state = ext.wait_live_state(
        client, lambda s: s.get("session_id") == sid and s.get("duration_ms", 0) >= minimum,
        timeout=12,
    )
    if not (state.get("active") and state.get("session_id") == sid
            and state.get("duration_ms", 0) >= minimum):
        raise RuntimeError("The original session stopped or failed to advance")
    return state["duration_ms"]


def interrupt(inspector, expected_url, events):
    old = target(inspector, expected_url)
    events.clear()
    if not old or not inspector.send("Target.closeTarget", {"targetId": old}).get("success"):
        raise RuntimeError("Could not stop the isolated extension worker")
    return old


def watch_recovery(inspector, expected_url, old, events, page):
    # Chrome can reuse its DevTools target while replacing the JS execution
    # context. Playwright 1.51 retains a stale worker handle on this path.
    # Observe Chrome lifecycle events without reopening either control page.
    start = time.monotonic()
    while time.monotonic() - start < 7:
        page.wait_for_timeout(50)
        phases = list(dict.fromkeys(events))
        if "stopped" in events:
            stopped = events.index("stopped")
            if "starting" in events[stopped+1:]:
                starting = events.index("starting", stopped+1)
                if "running" in events[starting+1:]:
                    current = target(inspector, expected_url)
                    return {"observed_states": phases, "target_id_reused": current == old,
                            "running_after_ms": round((time.monotonic()-start)*1000)}
    raise RuntimeError("Chrome did not report stopped, starting, and running in order")


def inspect_recovered_status(ctx, expected_url, sid, foreground):
    # Only after measuring ongoing audio with all controls closed, open a
    # *fresh* extension page to independently read the new worker's status.
    page = ctx.new_page()
    try:
        page.goto(expected_url.removesuffix("background.js") + "options.html")
        foreground.bring_to_front()
        return page.evaluate("""async sid => {
            const {activeCapture: cap} = await chrome.storage.session.get('activeCapture');
            const {uiStatus: state} = await chrome.storage.local.get('uiStatus');
            const captures = await chrome.tabCapture.getCapturedTabs();
            const badge = await chrome.action.getBadgeText({});
            const a = cap ? await chrome.tabs.get(cap.targetTabId) : null;
            const selected = a ? await chrome.tabs.query({active: true, windowId:a.windowId}) : [];
            return {
                badge_restored: badge === '录',
                same_session: state?.status === 'capturing' && state?.sessionId === sid
                                  && cap?.sessionId === sid,
                inactive_source: a?.active === false && selected.length === 1,
                only_a_captured: captures.length === 1 && captures[0].status === 'active'
                                  && captures[0].tabId === cap?.targetTabId
            };
        }""", sid)
    finally:
        page.close()


def run():
    started = datetime.now(timezone.utc)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="hearing_restart_")))
        secret = secrets.token_hex(20)
        bot = delivery.LocalFeishuStandIn("/hook/" + secrets.token_hex(12), secret)
        url = bot.start()
        stack.callback(bot.stop)
        bot.set_input_start_mono(time.monotonic())
        client = prepare_service(stack, tmp, url, secret, None)
        _, b_speech = ext.read_wav_float32(ext.FIXTURE_B_WAV)
        media = ext.LocalMediaServers(
            ext.FIXTURE_A_WAV.read_bytes(),
            ext.mix_speech_and_tone(b_speech, ext.B_TONE_HZ, ext.B_TONE_AMP),
            tab_a_loop=True,
        )
        stack.callback(media.stop)
        media.start()
        stack.enter_context(ext.temp_playwright_no_focus_emulation_driver(enabled=True))
        pw = stack.enter_context(sync_playwright())
        profile = str(tmp / "chrome")
        ctx = pw.chromium.launch_persistent_context(
            profile, executable_path=str(ext.DEFAULT_CHROME), headless=False,
            args=["--headless=new", "--disable-audio-output", "--autoplay-policy=no-user-gesture-required",
                  "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost",
                  f"--disable-extensions-except={ext.EXT_DIR}", f"--load-extension={ext.EXT_DIR}"],
            ignore_default_args=ext.build_chrome_ignore_default_args(normal_background=True),
        )
        stack.callback(ctx.close)
        flags = ext.audit_chrome_cmdline(profile)
        if not (flags["matches_temp_profile"] and flags["has_load_extension"]
                and flags["has_disable_audio_output"] and not flags["has_mute_audio"]):
            raise RuntimeError("The isolation check failed")
        dashboard = ctx.new_page()
        dashboard.goto(str(client.base_url))
        worker = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker")
        expected_url = worker.url
        if not (expected_url.startswith("chrome-extension://") and expected_url.endswith("/background.js")
                and len(ctx.service_workers) == 1):
            raise RuntimeError("Expected only the disposable extension worker")
        pair(ctx, dashboard, client)
        a, b = ctx.new_page(), ctx.new_page()
        a.goto(f"http://127.0.0.1:{media.port_a}/tab-a")
        b.goto(f"http://127.0.0.1:{media.port_a}/tab-b")
        b.evaluate("() => window.__startPlayback()")
        inspect = ctx.new_cdp_session(b)
        transitions = []
        inspect.on("ServiceWorker.workerVersionUpdated",
                   lambda ev: transitions.extend(v.get("runningStatus") for v in ev.get("versions", [])
                                                 if v.get("scriptURL") == expected_url))
        inspect.send("ServiceWorker.enable")
        chrome = inspect.send("Browser.getVersion")["product"]
        results = {}
        for mode in ("user_stop", "navigation", "offscreen_loss", "simultaneous_loss"):
            loss = mode in {"offscreen_loss", "simultaneous_loss"}
            if loss:
                a.goto(f"http://127.0.0.1:{media.port_a}/tab-a")
            a.bring_to_front()
            a.evaluate("() => window.__startPlayback()")
            ext.trigger_execute_action(ctx, a)
            live = ext.wait_live_state(client, lambda s: s.get("duration_ms", 0) > 1200)
            if not live.get("active"):
                raise RuntimeError("Could not start isolated recording")
            sid = live["session_id"]
            b.bring_to_front()
            before = stage_health(client, sid, 3000)
            t0 = time.monotonic()
            old = interrupt(inspect, expected_url, transitions)
            try:
                restart = watch_recovery(inspect, expected_url, old, transitions, b)
            except Exception:
                check = client.get("/api/health").json()["live"]
                print("Same session after interruption:", check.get("session_id") == sid,
                      "duration:", check.get("duration_ms"), flush=True)
                print("Worker status events:", transitions[-12:], flush=True)
                raise
            after = stage_health(client, sid, before + 7000)
            elapsed = round((time.monotonic() - t0) * 1000)
            increase = after - before
            status = inspect_recovered_status(ctx, expected_url, sid, b)
            after = stage_health(client, sid, after)
            foreground = b.evaluate("""() => {
                const status = window.__playbackStatus();
                return document.visibilityState === 'visible' && !status.paused && status.rms > 0.01;
            }""")
            if mode == "user_stop":
                ext.trigger_execute_action(ctx, b)
            elif loss:
                # Reclaim the capture document after the service worker restart.
                # Check both ends: backend completion AND no stale 'recording' badge.
                witness = ctx.new_page()
                witness.goto(expected_url.removesuffix("background.js") + "options.html")
                b.bring_to_front()
                after = stage_health(client, sid, after)
                if mode == "simultaneous_loss":
                    old = interrupt(inspect, expected_url, transitions)
                witness.evaluate("() => chrome.offscreen.closeDocument()")
                if mode == "simultaneous_loss":
                    restart["at_capture_loss"] = watch_recovery(inspect, expected_url, old, transitions, b)
            else:
                # Lose the worker a second time, immediately before a same-tab
                # route change. The next page plays a distinctive pilot signal.
                a.evaluate("() => window.__pausePlayback()")
                after = stage_health(client, sid, after + 2400)
                old = interrupt(inspect, expected_url, transitions)
                a.evaluate("""async () => {
                    history.pushState({}, '', '/changed-source');
                    let au=document.querySelector('audio');
                    au.src='/audio/nav_spa.wav';
                    await au.play();
                }""")
                restart["at_navigation"] = watch_recovery(inspect, expected_url, old, transitions, b)
            detail = ext.wait_session_finalized(client, sid)
            if detail.get("session", {}).get("status") != "completed":
                raise RuntimeError("Source could not be stopped after restart")
            b.wait_for_timeout(1200)
            detail = ext.wait_notifications_settled(client, sid)
            data = ext.fetch_session_wav_and_markers(client, sid, tmp)
            b_tone = ext.analyze_narrowband_tone(data["pcm_f32"], ext.B_TONE_HZ)["snr_db"]
            post = data["export_duration_ms"] - after
            event = {
                "restart": restart, "b_playing": foreground, "after_resume": status,
                "recording_increase_ms": increase, "wall_increase_ms": elapsed,
                "duration_ms": data["export_duration_ms"], "tail_ms": post,
                "hits": len(detail["hits"]), "cues": len(data["markers"]),
                "b_tone_snr_db": b_tone,
                "b_words": sum(s["text"].count(w) for s in detail["segments"] for w in ext.B_EXTENDED_WORDS),
                "no_auto_restart": not client.get("/api/health").json()["live"]["active"],
            }
            if loss:
                final_ui = witness.evaluate("""async () => {
                    const {activeCapture} = await chrome.storage.session.get('activeCapture');
                    const {uiStatus} = await chrome.storage.local.get('uiStatus');
                    return {
                        binding_released: !activeCapture,
                        status_stopped: uiStatus?.status === 'stopped' || uiStatus?.status === 'error',
                        badge_cleared: !['录', '静', '...'].includes(await chrome.action.getBadgeText({})),
                        no_captured_tab: !(await chrome.tabCapture.getCapturedTabs()).some(
                            c => c.status === 'active' || c.status === 'pending')
                    };
                }""")
                event["after_crash"] = final_ui
                stop_ok = all(final_ui.values())
                witness.close()
                if stop_ok:
                    ext.trigger_execute_action(ctx, a)
                    fresh = ext.wait_live_state(client, lambda s: s.get("duration_ms", 0) >= 1300)
                    if fresh.get("session_id") == sid or fresh.get("duration_ms", 0) < 1300:
                        raise RuntimeError("New user click failed to start a new recording")
                    ext.trigger_execute_action(ctx, a)
                    saved = ext.wait_session_finalized(client, fresh["session_id"])
                    event["new_session_and_stop"] = saved["session"]["status"] == "completed"
                    stop_ok = event["new_session_and_stop"]
            elif mode == "navigation":
                sig = ext.NAV_SPA_TONE_HZ
                check = ext.analyze_short_window_tone(data["pcm_f32"], sig)
                mixed = ext.inject_tail_tone_positive_control(data["pcm_f32"], sig)
                ctrl = ext.analyze_short_window_tone(mixed, sig)
                event.update(real_tail_dbfs=check["tail_max_tone_dbfs"],
                             injected_20ms_dbfs=ctrl["final_20ms_tone_dbfs"])
                stop_ok = (post <= 200 and event["real_tail_dbfs"] < ext.SHORT_WIN_DETECT_THRESHOLD_DBFS
                           and event["injected_20ms_dbfs"] > ext.SHORT_WIN_DETECT_THRESHOLD_DBFS)
            else:
                stop_ok = 700 <= post <= 1400
                a.evaluate("() => window.__pausePlayback()")
                a.reload()
                a.wait_for_load_state("load")
            event["passed"] = bool(stop_ok and all(status.values()) and abs(increase - elapsed) < 450
                                   and foreground and event["no_auto_restart"] and b_tone < 12
                                   and not event["b_words"] and event["hits"] == event["cues"] > 0)
            results[mode] = event
            print(mode, json.dumps(event), flush=True)
        inspect.detach()
        return {"started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
                "browser": chrome, "flags": flags, "scenarios": results,
                "passed": all(v["passed"] for v in results.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-json", type=Path, required=True)
    args = parser.parse_args()
    delivery.assert_not_formal_data_dir(args.report_json)
    if args.report_json.exists():
        parser.error("Choose a new report filename")
    try:
        report = run()
    except Exception as exc:
        import traceback
        print("Worker test stopped:", type(exc).__name__)
        if isinstance(exc, RuntimeError):
            print(ext.PAIR_CODE_SEARCH_RE.sub("[redacted]", str(exc))[:130])
        for frame in traceback.extract_tb(exc.__traceback__):
            if frame.filename == __file__:
                print(frame.name, frame.lineno)
        raise SystemExit(2)
    args.report_json.parent.mkdir(exist_ok=True, parents=True)
    with args.report_json.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    raise SystemExit(0 if report["passed"] else 1)

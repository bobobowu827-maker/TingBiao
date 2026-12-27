"""Standalone unit tests for QA-only bounded Playwright browser/driver teardown (R17).

Purely uses in-memory fakes (no real Chrome launch, no real OS signals, no
network traffic, no global Playwright mutations).
"""

from __future__ import annotations

import ast
import asyncio
import signal
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import greenlet
import psutil
import pytest

from scripts.qa_playwright_teardown import (
    IsolatedPlaywrightSession,
    ProcessSnapshot,
    PsutilProcessOps,
    TeardownTimeouts,
    extract_user_data_dir,
    is_playwright_driver_cmdline,
    is_safe_temp_profile_dir,
    run_playwright_call_with_timeout,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FAST_TIMEOUTS = TeardownTimeouts(
    hook_sec=0.15,
    page_close_sec=0.15,
    context_close_sec=0.15,
    browser_close_sec=0.15,
    driver_stop_sec=0.15,
    post_close_poll_sec=0.05,
    terminate_grace_sec=0.1,
    kill_wait_sec=0.1,
)


# ---------------------------------------------------------------------------
# Pure In-Memory Fakes (Zero Real OS Processes or Chrome Launches)
# ---------------------------------------------------------------------------
class FakeProcessOps(PsutilProcessOps):
    """In-memory OS process table recording every signal without touching real PIDs."""

    def __init__(self, my_pid: int = 1000) -> None:
        self._my_pid = my_pid
        self._lock = threading.Lock()
        self.procs: dict[int, ProcessSnapshot] = {}
        self.access_denied_pids: set[int] = set()
        self.unkillable_pids: set[int] = set()
        self.ignore_sigterm_pids: set[int] = set()
        self.signals_sent: list[tuple[int, int]] = []
        self.on_signal: dict[int, Any] = {}

    def current_pid(self) -> int:
        return self._my_pid

    def add_proc(
        self,
        pid: int,
        ppid: int,
        cmdline: list[str] | tuple[str, ...],
        *,
        create_time: float = 1000.0,
        status: str = psutil.STATUS_RUNNING,
    ) -> None:
        with self._lock:
            self.procs[pid] = ProcessSnapshot(
                pid=pid,
                ppid=ppid,
                create_time=create_time,
                cmdline=tuple(cmdline),
                status=status,
            )

    def remove_proc(self, pid: int) -> None:
        with self._lock:
            self.procs.pop(pid, None)

    def inspect(self, pid: int):
        with self._lock:
            if pid in self.access_denied_pids:
                return ("access_denied", None)
            snap = self.procs.get(pid)
            if snap is None:
                return ("gone", None)
            return ("ok", snap)

    def children(self, pid: int, *, recursive: bool):
        with self._lock:
            if pid in self.access_denied_pids:
                return ("access_denied", [])
            if pid != self._my_pid and pid not in self.procs:
                return ("gone", [])
            out: list[ProcessSnapshot] = []
            queue = [pid]
            seen = {pid}
            while queue:
                cur = queue.pop(0)
                for p in self.procs.values():
                    if p.ppid == cur and p.pid not in seen:
                        seen.add(p.pid)
                        out.append(p)
                        if recursive:
                            queue.append(p.pid)
            return ("ok", out)

    def send_signal(self, pid: int, sig: int) -> str:
        cb = None
        with self._lock:
            self.signals_sent.append((pid, sig))
            if pid in self.access_denied_pids:
                return "access_denied"
            if pid not in self.procs:
                return "gone"
            if pid in self.unkillable_pids:
                return "sent"
            if sig == signal.SIGTERM and pid in self.ignore_sigterm_pids:
                return "sent"
            self.procs.pop(pid, None)
            cb = self.on_signal.get(pid)
        if cb is not None:
            cb(sig)
        return "sent"


class FakeSyncGreenletBase:
    """Minimal replica of Playwright SyncBase (`_sync` + `_impl_obj` on a greenlet event loop)."""

    def __init__(self, loop: asyncio.AbstractEventLoop, dispatcher_fiber: greenlet.greenlet, impl_obj: Any) -> None:
        self._loop = loop
        self._dispatcher_fiber = dispatcher_fiber
        self._impl_obj = impl_obj

    def _sync(self, coro: Any) -> Any:
        g_self = greenlet.getcurrent()
        task = self._loop.create_task(coro)
        task.add_done_callback(lambda _: g_self.switch())
        while not task.done():
            self._dispatcher_fiber.switch()
        return task.result()


class FakePage:
    def __init__(
        self,
        label: str,
        events: list[str],
        *,
        hang_close: bool = False,
        already_closed: bool = False,
        raise_target_closed: bool = False,
    ) -> None:
        self.label = label
        self._events = events
        self._hang_close = hang_close
        self._closed = already_closed
        self._raise_target_closed = raise_target_closed
        self._unblock = threading.Event()

    def is_closed(self) -> bool:
        return self._closed

    def evaluate(self, expr: str) -> dict[str, Any]:
        self._events.append(f"eval:{self.label}")
        return {"ok": True}

    def close(self) -> None:
        self._events.append(f"close_page:{self.label}")
        if self._raise_target_closed:
            raise RuntimeError("Target page, context or browser has been closed")
        if self._hang_close:
            self._unblock.wait(timeout=5.0)
            return
        self._closed = True


class FakeContext:
    def __init__(
        self,
        label: str,
        events: list[str],
        pages: list[FakePage],
        *,
        hang_close: bool = False,
        on_close: Any = None,
    ) -> None:
        self.label = label
        self._events = events
        self.pages = list(pages)
        self._hang_close = hang_close
        self._on_close = on_close
        self._unblock = threading.Event()

    def unroute_all(self, behavior: str | None = None) -> None:
        self._events.append(f"unroute:{self.label}")

    def close(self) -> None:
        self._events.append(f"close_ctx:{self.label}")
        if self._hang_close:
            self._unblock.wait(timeout=5.0)
            return
        if self._on_close is not None:
            self._on_close()


class FakeBrowser:
    def __init__(
        self,
        label: str,
        events: list[str],
        contexts: list[FakeContext],
        *,
        hang_close: bool = False,
        on_close: Any = None,
    ) -> None:
        self.label = label
        self._events = events
        self.contexts = list(contexts)
        self._hang_close = hang_close
        self._on_close = on_close
        self._unblock = threading.Event()

    def close(self) -> None:
        self._events.append(f"close_browser:{self.label}")
        if self._hang_close:
            self._unblock.wait(timeout=5.0)
            return
        if self._on_close is not None:
            self._on_close()


class FakePlaywrightCM:
    """Simulates `sync_playwright()` with controllable driver PID & exit hang."""

    def __init__(
        self,
        ops: FakeProcessOps,
        *,
        driver_pid: int | None = 2000,
        driver_ppid: int | None = None,
        driver_cmdline: list[str] | None = None,
        hang_exit_until_driver_killed: bool = False,
        expose_transport_proc: bool = True,
    ) -> None:
        self._ops = ops
        self._driver_pid = driver_pid
        self._driver_ppid = driver_ppid if driver_ppid is not None else ops.current_pid()
        self._driver_cmdline = driver_cmdline or [
            "/venv/lib/python3.12/site-packages/playwright/driver/node",
            "/venv/lib/python3.12/site-packages/playwright/driver/package/cli.js",
            "run-driver",
        ]
        self._hang_exit = hang_exit_until_driver_killed
        self._expose_transport_proc = expose_transport_proc
        self._exit_unblock = threading.Event()
        self._connection: Any = None

    def start(self) -> object:
        if self._driver_pid is not None:
            self._ops.add_proc(
                self._driver_pid,
                self._driver_ppid,
                self._driver_cmdline,
                create_time=2000.0,
            )
            self._ops.on_signal[self._driver_pid] = lambda _sig: self._exit_unblock.set()
            if self._expose_transport_proc:
                proc_stub = type("_Proc", (), {"pid": self._driver_pid})()
                transport_stub = type("_Transport", (), {"_proc": proc_stub})()
                self._connection = type("_Conn", (), {"_transport": transport_stub})()
        return object()

    def __exit__(self, *args: Any) -> None:
        if self._hang_exit:
            self._exit_unblock.wait(timeout=5.0)
            return
        if self._driver_pid is not None:
            self._ops.remove_proc(self._driver_pid)


# ---------------------------------------------------------------------------
# 1. Identity & Safety Validation Tests
# ---------------------------------------------------------------------------
def test_profile_dir_safety_checks_reject_real_user_chrome_and_accept_temp_only(tmp_path: Path):
    # Real user Chrome profiles must ALWAYS be rejected — even if passed as expected_dir!
    real_mac_profile = "/Users/example/Library/Application Support/Google/Chrome"
    real_mac_default = "/Users/example/Library/Application Support/Google/Chrome/Default"
    assert not is_safe_temp_profile_dir(real_mac_profile)
    assert not is_safe_temp_profile_dir(real_mac_default, expected_dir=Path(real_mac_default))
    assert not is_safe_temp_profile_dir("")
    assert not is_safe_temp_profile_dir(None)
    assert not is_safe_temp_profile_dir("/Users/example/custom_profile")

    # Playwright ephemeral temp profile under system temp dir is accepted
    pw_temp_profile = Path(tempfile.gettempdir()) / "playwright_chromiumdev_profile-abc123"
    assert is_safe_temp_profile_dir(str(pw_temp_profile))

    # Explicit E12 temp profile directory must match exact expected_dir
    e12_profile = tmp_path / "chrome_profile"
    e12_profile.mkdir()
    other_profile = tmp_path / "other_profile"
    other_profile.mkdir()
    assert is_safe_temp_profile_dir(str(e12_profile), expected_dir=e12_profile)
    assert not is_safe_temp_profile_dir(str(other_profile), expected_dir=e12_profile)


def test_driver_cmdline_and_user_data_dir_extraction():
    assert is_playwright_driver_cmdline(
        ["/path/playwright/driver/node", "/path/playwright/driver/package/cli.js", "run-driver"]
    )
    assert not is_playwright_driver_cmdline(
        ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "run-driver"]
    )
    assert not is_playwright_driver_cmdline(["/usr/local/bin/node", "server.js"])

    assert (
        extract_user_data_dir(["chrome", "--headless", "--user-data-dir=/tmp/pw_profile_1"])
        == "/tmp/pw_profile_1"
    )
    assert (
        extract_user_data_dir(["chrome", "--user-data-dir", "/tmp/pw_profile_2"])
        == "/tmp/pw_profile_2"
    )
    assert extract_user_data_dir(["chrome", "--headless"]) is None


# ---------------------------------------------------------------------------
# 2. Real Asyncio + Greenlet Bounded Timeout Test (SyncBase Path)
# ---------------------------------------------------------------------------
def test_run_playwright_call_with_timeout_cancels_hung_sync_coro_without_breaking_loop():
    loop = asyncio.new_event_loop()
    stop_driver = loop.create_future()

    def dispatcher_main() -> None:
        loop.run_until_complete(stop_driver)

    dispatcher = greenlet.greenlet(dispatcher_main)

    class HungImpl:
        def __init__(self) -> None:
            self.cancelled = False
            self.second_call_ok = False

        async def close(self) -> None:
            try:
                await asyncio.Future()  # hangs forever until cancelled
            except asyncio.CancelledError:
                self.cancelled = True
                raise

        async def ok_close(self) -> None:
            await asyncio.sleep(0.01)
            self.second_call_ok = True

    impl = HungImpl()
    wrapper = FakeSyncGreenletBase(loop, dispatcher, impl)

    try:
        t0 = time.monotonic()
        outcome, detail = run_playwright_call_with_timeout(wrapper, "close", timeout_sec=0.12)
        elapsed = time.monotonic() - t0
        assert outcome == "timeout"
        assert detail is not None and "timed out" in detail
        assert elapsed < 1.0
        assert impl.cancelled is True

        # Subsequent call on the SAME event loop / dispatcher must still work cleanly!
        outcome2, detail2 = run_playwright_call_with_timeout(wrapper, "ok_close", timeout_sec=0.5)
        assert outcome2 == "ok"
        assert detail2 is None
        assert impl.second_call_ok is True
    finally:
        loop.call_soon(stop_driver.set_result, None)
        if not dispatcher.dead:
            dispatcher.switch()
        loop.close()


# ---------------------------------------------------------------------------
# 3. Happy Path & Active Page Reclamation Order
# ---------------------------------------------------------------------------
def test_clean_teardown_reclaims_hooks_pages_contexts_browsers_and_driver_without_signals(tmp_path: Path):
    ops = FakeProcessOps(my_pid=1000)
    # Real user Chrome running elsewhere on the machine — must NEVER be touched!
    ops.add_proc(
        9999,
        1,
        [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "--user-data-dir=/Users/example/Library/Application Support/Google/Chrome",
        ],
    )

    events: list[str] = []
    profile_b = Path(tempfile.gettempdir()) / "playwright_chromiumdev_profile-cleanB"
    profile_ui = Path(tempfile.gettempdir()) / "playwright_chromiumdev_profile-cleanUI"

    session = IsolatedPlaywrightSession(
        session_name="e11_clean",
        timeouts=FAST_TIMEOUTS,
        sync_playwright_factory=lambda: FakePlaywrightCM(ops, driver_pid=2000),
        process_ops=ops,
    )
    with session:
        before_b = session.snapshot_driver_descendants()
        ops.add_proc(3001, 2000, ["chrome", f"--user-data-dir={profile_b}"])
        ops.add_proc(3002, 3001, ["chrome-helper", "--type=renderer"])
        page_b = FakePage("b", events)
        ctx_b = FakeContext("b", events, [page_b])
        browser_b = FakeBrowser(
            "b",
            events,
            [ctx_b],
            on_close=lambda: (ops.remove_proc(3002), ops.remove_proc(3001)),
        )
        session.track_browser("browser_b", browser_b, before_pids=before_b, kind="browser")
        session.register_pre_close_hook(
            "stop_b",
            lambda: run_playwright_call_with_timeout(page_b, "evaluate", "stop()", timeout_sec=0.15),
        )

        before_ui = session.snapshot_driver_descendants()
        ops.add_proc(3101, 2000, ["chrome", f"--user-data-dir={profile_ui}"])
        page_ui = FakePage("ui", events)
        ctx_ui = FakeContext("ui", events, [page_ui])
        browser_ui = FakeBrowser(
            "ui",
            events,
            [ctx_ui],
            on_close=lambda: ops.remove_proc(3101),
        )
        session.track_browser("browser_ui", browser_ui, before_pids=before_ui, kind="browser")

    rep = session.teardown_report()
    assert rep["cleanup_proven"] is True
    assert rep["timeout_triggered"] is False
    assert rep["forced_cleanup_used"] is False
    assert rep["unproven_reasons"] == []
    assert ops.signals_sent == []
    # Real user Chrome untouched
    assert ops.inspect(9999)[0] == "ok"
    # Verify exact teardown order: hook -> pages -> contexts -> browsers
    assert events == [
        "eval:b",
        "close_page:b",
        "close_page:ui",
        "close_ctx:b",
        "close_ctx:ui",
        "close_browser:b",
        "close_browser:ui",
    ]


# ---------------------------------------------------------------------------
# 4. E11 Regression: browser_ui.close() Hangs After Chrome Exited, B Still Open
# ---------------------------------------------------------------------------
def test_e11_browser_ui_close_hang_with_driver_hang_still_closes_b_and_proves_cleanup():
    ops = FakeProcessOps(my_pid=1000)
    # Unrelated user Chrome process must NEVER receive any signal
    ops.add_proc(
        8888,
        1,
        [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "--user-data-dir=/Users/example/Library/Application Support/Google/Chrome",
        ],
    )
    events: list[str] = []
    profile_b = Path(tempfile.gettempdir()) / "playwright_chromiumdev_profile-e11B"
    profile_ui = Path(tempfile.gettempdir()) / "playwright_chromiumdev_profile-e11UI"

    session = IsolatedPlaywrightSession(
        session_name="e11_hang_regression",
        timeouts=FAST_TIMEOUTS,
        sync_playwright_factory=lambda: FakePlaywrightCM(
            ops, driver_pid=2000, hang_exit_until_driver_killed=True
        ),
        process_ops=ops,
    )
    with session:
        before_b = session.snapshot_driver_descendants()
        ops.add_proc(3001, 2000, ["chrome", f"--user-data-dir={profile_b}"])
        page_b = FakePage("b", events)
        ctx_b = FakeContext("b", events, [page_b])
        browser_b = FakeBrowser(
            "b",
            events,
            [ctx_b],
            on_close=lambda: ops.remove_proc(3001),
        )
        session.track_browser("browser_b", browser_b, before_pids=before_b, kind="browser")
        session.register_pre_close_hook(
            "stop_b",
            lambda: run_playwright_call_with_timeout(page_b, "evaluate", "stop()", timeout_sec=0.15),
        )

        before_ui = session.snapshot_driver_descendants()
        ops.add_proc(3101, 2000, ["chrome", f"--user-data-dir={profile_ui}"])
        page_ui = FakePage("ui", events)
        ctx_ui = FakeContext(
            "ui",
            events,
            [page_ui],
            # Simulate Chrome 159 auto-exiting as soon as last context closes,
            # while Playwright driver hangs on subsequent browser_ui.close()!
            on_close=lambda: ops.remove_proc(3101),
        )
        browser_ui = FakeBrowser("ui", events, [ctx_ui], hang_close=True)
        session.track_browser("browser_ui", browser_ui, before_pids=before_ui, kind="browser")

    rep = session.teardown_report()
    assert rep["cleanup_proven"] is True
    assert rep["timeout_triggered"] is True
    assert rep["forced_cleanup_used"] is True
    assert rep["remaining_browser_pids"] == []
    assert rep["driver"]["final_state"] == "exited"
    assert rep["driver"]["stop_timed_out"] is True

    # Confirm browser_ui timeout explicitly diagnosed that Chrome had ALREADY exited!
    ui_close_steps = [
        s for s in rep["steps"] if s["stage"] == "browser_close" and s["label"] == "browser_ui"
    ]
    assert len(ui_close_steps) == 1
    assert ui_close_steps[0]["outcome"] == "timeout"
    assert ui_close_steps[0]["chrome_already_exited_at_timeout"] is True

    # Confirm B was actively stopped & closed normally (no leaked B process!)
    assert "eval:b" in events
    assert "close_browser:b" in events
    assert ops.inspect(3001)[0] == "gone"

    # Confirm ONLY verified driver PID 2000 was signalled; real user Chrome 8888 untouched!
    signalled_pids = {pid for pid, _ in ops.signals_sent}
    assert signalled_pids == {2000}
    assert ops.inspect(8888)[0] == "ok"


# ---------------------------------------------------------------------------
# 5. E12 Regression: context.close() Hangs With Lingering Isolated Chrome
# ---------------------------------------------------------------------------
def test_e12_context_close_hang_terminates_only_verified_temp_profile_and_proves_cleanup(tmp_path: Path):
    ops = FakeProcessOps(my_pid=1000)
    ops.add_proc(
        7777,
        1,
        [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "--user-data-dir=/Users/example/Library/Application Support/Google/Chrome",
        ],
    )
    e12_profile = tmp_path / "chrome_profile"
    e12_profile.mkdir()
    events: list[str] = []

    session = IsolatedPlaywrightSession(
        session_name="e12_hang_regression",
        timeouts=FAST_TIMEOUTS,
        allowed_temp_roots=[tmp_path],
        sync_playwright_factory=lambda: FakePlaywrightCM(ops, driver_pid=2000),
        process_ops=ops,
    )
    with session:
        before = session.snapshot_driver_descendants()
        ops.add_proc(4001, 2000, ["chrome", f"--user-data-dir={e12_profile}"])
        ops.add_proc(4002, 4001, ["chrome-helper", "--type=renderer"])
        page_b = FakePage("tab_b", events)
        page_wb = FakePage("wb", events)
        ctx = FakeContext("e12", events, [page_b, page_wb], hang_close=True)
        session.track_browser(
            "e12_persistent_context",
            ctx,
            before_pids=before,
            expected_user_data_dir=e12_profile,
            kind="persistent_context",
        )
        session.register_pre_close_hook(
            "unroute",
            lambda: run_playwright_call_with_timeout(ctx, "unroute_all", timeout_sec=0.15),
        )
        # Simulate a helper process spawned later during the test (e.g. AudioService)
        ops.add_proc(4003, 4001, ["chrome-helper", "--type=utility"])
        # Require SIGKILL escalation for main Chrome process 4001 to verify SIGTERM->SIGKILL path
        ops.ignore_sigterm_pids.add(4001)

    rep = session.teardown_report()
    assert rep["cleanup_proven"] is True
    assert rep["timeout_triggered"] is True
    assert rep["forced_cleanup_used"] is True
    assert rep["remaining_browser_pids"] == []
    assert events[:3] == ["unroute:e12", "close_page:tab_b", "close_page:wb"]

    # Verified isolated Chrome + helpers (4001, 4002, 4003) terminated; user Chrome 7777 untouched!
    signalled_pids = {pid for pid, _ in ops.signals_sent}
    assert signalled_pids <= {4001, 4002, 4003}
    assert (4001, signal.SIGTERM) in ops.signals_sent
    assert (4001, signal.SIGKILL) in ops.signals_sent
    assert ops.inspect(7777)[0] == "ok"


# ---------------------------------------------------------------------------
# 6. Unproven Cleanup MUST Mark cleanup_proven=False (No False-Positive Pass!)
# ---------------------------------------------------------------------------
def test_unkillable_tracked_browser_marks_cleanup_unproven_with_explicit_reason(tmp_path: Path):
    ops = FakeProcessOps(my_pid=1000)
    e12_profile = tmp_path / "chrome_profile"
    e12_profile.mkdir()
    events: list[str] = []

    session = IsolatedPlaywrightSession(
        session_name="e12_unkillable",
        timeouts=FAST_TIMEOUTS,
        allowed_temp_roots=[tmp_path],
        sync_playwright_factory=lambda: FakePlaywrightCM(ops, driver_pid=2000),
        process_ops=ops,
    )
    with session:
        before = session.snapshot_driver_descendants()
        ops.add_proc(4101, 2000, ["chrome", f"--user-data-dir={e12_profile}"])
        ops.unkillable_pids.add(4101)
        ctx = FakeContext("e12", events, [], hang_close=True)
        session.track_browser(
            "e12_persistent_context",
            ctx,
            before_pids=before,
            expected_user_data_dir=e12_profile,
            kind="persistent_context",
        )

    rep = session.teardown_report()
    assert rep["cleanup_proven"] is False
    assert rep["timeout_triggered"] is True
    assert rep["remaining_browser_pids"] == [4101]
    assert any("4101" in r for r in rep["unproven_reasons"])
    assert "无法证明" in rep["diagnostic_summary"]


def test_unverified_driver_is_never_killed_and_marks_cleanup_unproven():
    ops = FakeProcessOps(my_pid=1000)
    # Wrong ppid (not a direct child of our script) -> driver identity must fail!
    cm = FakePlaywrightCM(
        ops,
        driver_pid=2500,
        driver_ppid=999,
        hang_exit_until_driver_killed=False,
    )
    session = IsolatedPlaywrightSession(
        session_name="unverified_driver",
        timeouts=FAST_TIMEOUTS,
        sync_playwright_factory=lambda: cm,
        process_ops=ops,
    )
    with session:
        assert session.driver_ref is None

    rep = session.teardown_report()
    assert rep["driver"]["identity_verified"] is False
    assert rep["cleanup_proven"] is False
    assert ops.signals_sent == []
    assert any("驱动身份未确认" in r for r in rep["unproven_reasons"])


def test_unsafe_user_chrome_profile_is_never_signalled_and_marks_cleanup_unproven():
    ops = FakeProcessOps(my_pid=1000)
    events: list[str] = []
    session = IsolatedPlaywrightSession(
        session_name="unsafe_profile",
        timeouts=FAST_TIMEOUTS,
        sync_playwright_factory=lambda: FakePlaywrightCM(ops, driver_pid=2000),
        process_ops=ops,
    )
    with session:
        before = session.snapshot_driver_descendants()
        ops.add_proc(
            5001,
            2000,
            [
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                "--user-data-dir=/Users/example/Library/Application Support/Google/Chrome",
            ],
        )
        ctx = FakeContext("bad", events, [], hang_close=True)
        tb = session.track_browser("bad_ctx", ctx, before_pids=before, kind="persistent_context")
        assert tb.identity_verified is False

    rep = session.teardown_report()
    assert rep["cleanup_proven"] is False
    # Process 5001 MUST NOT be signalled because its profile failed safety validation!
    assert ops.signals_sent == []
    assert ops.inspect(5001)[0] == "ok"
    assert any("身份未验证" in r for r in rep["unproven_reasons"])


def test_access_denied_during_verification_marks_cleanup_unproven(tmp_path: Path):
    ops = FakeProcessOps(my_pid=1000)
    e12_profile = tmp_path / "chrome_profile"
    e12_profile.mkdir()
    events: list[str] = []

    session = IsolatedPlaywrightSession(
        session_name="access_denied",
        timeouts=FAST_TIMEOUTS,
        allowed_temp_roots=[tmp_path],
        sync_playwright_factory=lambda: FakePlaywrightCM(ops, driver_pid=2000),
        process_ops=ops,
    )
    with session:
        before = session.snapshot_driver_descendants()
        ops.add_proc(4201, 2000, ["chrome", f"--user-data-dir={e12_profile}"])
        ctx = FakeContext("e12", events, [], hang_close=False)
        session.track_browser(
            "e12_persistent_context",
            ctx,
            before_pids=before,
            expected_user_data_dir=e12_profile,
            kind="persistent_context",
        )
        # After launch, OS denies inspection of PID 4201
        ops.access_denied_pids.add(4201)

    rep = session.teardown_report()
    assert rep["cleanup_proven"] is False
    assert 4201 in rep["unverifiable_pids"]
    assert ops.signals_sent == []


def test_pid_reuse_detected_by_create_time_never_signals_new_unrelated_process(tmp_path: Path):
    ops = FakeProcessOps(my_pid=1000)
    e12_profile = tmp_path / "chrome_profile"
    e12_profile.mkdir()
    events: list[str] = []

    session = IsolatedPlaywrightSession(
        session_name="pid_reuse",
        timeouts=FAST_TIMEOUTS,
        allowed_temp_roots=[tmp_path],
        sync_playwright_factory=lambda: FakePlaywrightCM(ops, driver_pid=2000),
        process_ops=ops,
    )
    with session:
        before = session.snapshot_driver_descendants()
        ops.add_proc(4301, 2000, ["chrome", f"--user-data-dir={e12_profile}"], create_time=5000.0)
        ctx = FakeContext("e12", events, [], hang_close=True)
        session.track_browser(
            "e12_persistent_context",
            ctx,
            before_pids=before,
            expected_user_data_dir=e12_profile,
            kind="persistent_context",
        )
        # Original Chrome exited and OS reused PID 4301 for an unrelated process with newer create_time
        ops.add_proc(4301, 1, ["/usr/bin/vim", "notes.txt"], create_time=5010.0)

    rep = session.teardown_report()
    assert rep["cleanup_proven"] is True
    assert ops.signals_sent == []
    # Reused PID 4301 (vim) MUST remain completely untouched!
    assert ops.inspect(4301)[0] == "ok"


# ---------------------------------------------------------------------------
# 7. Script Integration & Boundary Contract Tests (Static AST Checks)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("script_rel", "expected_check_token"),
    [
        ("scripts/verify_isolation.py", "browser_teardown_ok"),
        ("scripts/verify_paid_tab.py", "isolated_browser_and_driver_cleanup_verified"),
    ],
)
def test_verification_scripts_wire_shared_teardown_and_fail_on_unproven_cleanup(
    script_rel: str, expected_check_token: str
):
    src = (PROJECT_ROOT / script_rel).read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert tree is not None
    assert "IsolatedPlaywrightSession" in src
    assert "qa_playwright_teardown" in src
    assert "cleanup_proven" in src
    assert expected_check_token in src
    # Never monkey-patch global Playwright internals
    assert "PipeTransport." not in src
    assert "Connection.stop_sync" not in src


# ---------------------------------------------------------------------------
# 8. R17b Offline Unit Tests: E11 Browser Selection, Path-Free Metadata & Degradation
# ---------------------------------------------------------------------------
def test_e11_browser_selection_prefers_local_cft_falls_back_to_chrome_and_supports_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import json
    from scripts import verify_isolation as vi

    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)

    # Confirm default Chrome for Testing relative layout matches E15 (Chromium 1208)
    assert vi.DEFAULT_CHROME_FOR_TESTING.as_posix().endswith(
        "Library/Caches/ms-playwright/chromium-1208/chrome-mac-arm64/"
        "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
    )

    fake_cft = (
        tmp_path
        / "chromium-1208"
        / "chrome-mac-arm64"
        / "Google Chrome for Testing.app"
        / "Contents"
        / "MacOS"
        / "Google Chrome for Testing"
    )
    fake_cft.parent.mkdir(parents=True, exist_ok=True)
    fake_cft.write_text("#!/bin/sh\n", encoding="utf-8")

    # 1) Default prefers existing local Chrome for Testing; metadata has NO absolute paths
    launch_kwargs, meta = vi.resolve_isolation_browser_launch(
        browser_choice=vi.BROWSER_CHOICE_CFT,
        default_cft_path=fake_cft,
    )
    assert launch_kwargs == {"executable_path": str(fake_cft)}
    assert meta["requested_browser"] == "chrome-for-testing"
    assert meta["selected_channel"] == "chrome-for-testing"
    assert meta["launch_mode"] == "executable_path"
    assert meta["browser_brand"] == "Google Chrome for Testing"
    assert meta["fallback_used"] is False
    assert meta["fallback_reason"] is None
    assert str(tmp_path) not in json.dumps(meta, ensure_ascii=False)
    assert "executable_path" not in meta

    # 2) Missing local Chrome for Testing cleanly falls back to installed stable Chrome channel
    missing_cft = tmp_path / "missing" / "Google Chrome for Testing"
    fb_kwargs, fb_meta = vi.resolve_isolation_browser_launch(
        browser_choice=vi.BROWSER_CHOICE_CFT,
        default_cft_path=missing_cft,
    )
    assert fb_kwargs == {"channel": "chrome"}
    assert fb_meta["requested_browser"] == "chrome-for-testing"
    assert fb_meta["selected_channel"] == "chrome"
    assert fb_meta["launch_mode"] == "channel"
    assert fb_meta["fallback_used"] is True
    assert fb_meta["fallback_reason"] == "local_chrome_for_testing_not_found"
    assert str(tmp_path) not in json.dumps(fb_meta, ensure_ascii=False)

    # 3) Explicit --browser chrome selects stable desktop Chrome even when local CfT exists
    st_kwargs, st_meta = vi.resolve_isolation_browser_launch(
        browser_choice=vi.BROWSER_CHOICE_CHROME,
        default_cft_path=fake_cft,
    )
    assert st_kwargs == {"channel": "chrome"}
    assert st_meta["requested_browser"] == "chrome"
    assert st_meta["selected_channel"] == "chrome"
    assert st_meta["fallback_used"] is False
    assert str(tmp_path) not in json.dumps(st_meta, ensure_ascii=False)

    # 4) Explicit --chrome-path uses custom local binary without leaking its absolute path
    custom_kwargs, custom_meta = vi.resolve_isolation_browser_launch(
        browser_choice=vi.BROWSER_CHOICE_CFT,
        chrome_path=fake_cft,
        default_cft_path=missing_cft,
    )
    assert custom_kwargs == {"executable_path": str(fake_cft)}
    assert custom_meta["selected_channel"] == "chrome-for-testing"
    assert custom_meta["custom_executable_override"] is True
    assert str(tmp_path) not in json.dumps(custom_meta, ensure_ascii=False)

    # 5) Explicit missing --chrome-path fails fast (never downloads) and conflicting flags error
    with pytest.raises(FileNotFoundError):
        vi.resolve_isolation_browser_launch(
            browser_choice=vi.BROWSER_CHOICE_CFT,
            chrome_path=missing_cft,
        )
    with pytest.raises(ValueError):
        vi.resolve_isolation_browser_launch(
            browser_choice=vi.BROWSER_CHOICE_CHROME,
            chrome_path=fake_cft,
        )


def test_e11_teardown_summary_and_markdown_explicitly_report_cleanup_degradation_without_abs_paths(
    tmp_path: Path,
):
    import json
    from scripts import verify_isolation as vi

    # Clean exit -> cleanup_degraded=False
    clean_rep = vi.summarize_browser_teardown_for_report(
        {
            "cleanup_proven": True,
            "timeout_triggered": False,
            "forced_cleanup_used": False,
            "timeout_events": [],
            "forced_terminations": [],
            "unproven_reasons": [],
            "diagnostic_summary": "隔离浏览器与 Playwright 驱动均在超时内正常关闭并证实完全退出",
            "browsers": [
                {
                    "label": "browser_b",
                    "resolved_user_data_dir": "/private/var/folders/xx/T/playwright_chromiumdev_profile-aaa",
                }
            ],
        }
    )
    assert clean_rep["cleanup_degraded"] is False
    assert clean_rep["cleanup_status"] == "clean"
    assert clean_rep["degradation_reasons"] == []
    assert clean_rep["browsers"][0]["resolved_user_data_dir_name"] == "playwright_chromiumdev_profile-aaa"
    assert "/private/var/folders" not in json.dumps(clean_rep, ensure_ascii=False)

    # Desktop Chrome 159 timeout + driver SIGTERM -> cleanup_proven=True AND cleanup_degraded=True
    degraded_rep = vi.summarize_browser_teardown_for_report(
        {
            "cleanup_proven": True,
            "timeout_triggered": True,
            "forced_cleanup_used": True,
            "timeout_events": [
                {
                    "stage": "browser_close",
                    "label": "browser_ui",
                    "elapsed_sec": 10.01,
                    "chrome_already_exited_at_timeout": True,
                },
                {
                    "stage": "driver_stop",
                    "label": "playwright_driver",
                    "elapsed_sec": 10.02,
                },
            ],
            "forced_terminations": [
                {
                    "role": "driver",
                    "label": "playwright_driver",
                    "signal": "SIGTERM",
                    "pid": 2000,
                }
            ],
            "unproven_reasons": [],
            "diagnostic_summary": "触发有界收尾超时，已仅针对已验证临时进程完成回收并证实驱动与浏览器全部退出",
            "browsers": [
                {
                    "label": "browser_ui",
                    "resolved_user_data_dir": "/private/var/folders/xx/T/playwright_chromiumdev_profile-bbb",
                }
            ],
        }
    )
    assert degraded_rep["cleanup_proven"] is True
    assert degraded_rep["cleanup_degraded"] is True
    assert degraded_rep["cleanup_status"] == "degraded_proven"
    assert "清理降级" in degraded_rep["diagnostic_summary"]
    assert any("chrome_already_exited=True" in r for r in degraded_rep["degradation_reasons"])
    assert any("SIGTERM" in r for r in degraded_rep["degradation_reasons"])
    assert "/private/var/folders" not in json.dumps(degraded_rep, ensure_ascii=False)

    # Unproven exit -> failed_unproven + cleanup_degraded=True
    unproven_rep = vi.summarize_browser_teardown_for_report(
        {
            "cleanup_proven": False,
            "timeout_triggered": True,
            "forced_cleanup_used": False,
            "timeout_events": [],
            "forced_terminations": [],
            "unproven_reasons": ["Playwright 直接子驱动身份未确认"],
            "diagnostic_summary": "无法证明隔离浏览器/驱动清理完成",
            "browsers": [],
        }
    )
    assert unproven_rep["cleanup_proven"] is False
    assert unproven_rep["cleanup_degraded"] is True
    assert unproven_rep["cleanup_status"] == "failed_unproven"

    # Markdown rendering explicitly surfaces selected channel, real versions, and degradation banner
    sample_report = {
        "passed": True,
        "started_utc": "2026-12-27T00:00:00+00:00",
        "completed_utc": "2026-12-27T00:01:00+00:00",
        "total_wall_sec": 60.0,
        "repro_command": ".venv/bin/python scripts/verify_isolation.py --browser chrome",
        "browser_runtime": {
            "requested_browser": "chrome",
            "selected_channel": "chrome",
            "launch_mode": "channel",
            "browser_brand": "Google Chrome",
            "fallback_used": False,
            "fallback_reason": None,
            "browser_b_version": "159.0.0.0",
            "browser_ui_version": "159.0.0.0",
        },
        "checks": {"all_temp_processes_exited_cleanly": True},
        "step_b_standalone_asr": {
            "model_name": "zipformer",
            "model_variant": "fp32",
            "audio_meta": {"duration_sec": 12.0},
            "segment_count": 3,
            "full_transcript": "香蕉 动物园",
            "keyword_hit_counts": {"香蕉": 2, "动物园": 2},
        },
        "local_http_stream_a": {"room_input_used": "https://live.bilibili.com/1234567"},
        "arbitrary_url_guard": {
            "resolve_local_stream_url_status": 400,
            "start_arbitrary_https_status": 400,
        },
        "workbench_lifecycle": {
            "duration_before_close_ms": 9600,
            "segments_before_close": 2,
            "hits_before_close": 2,
            "duration_end_of_closed_ms": 23600,
            "duration_gained_while_closed_ms": 14000,
            "segments_end_of_closed": 4,
            "hits_end_of_closed": 4,
            "reopened_state_text": "收听中",
            "reopened_timer_initial": "00:24",
            "reopened_timer_before_stop": "00:32",
            "duration_gained_after_reopen_ms": 8000,
            "final_duration_ms": 33000,
            "segments_final": 6,
            "hits_final": 6,
            "ui_audio_element_before_close": {"paused": True},
            "ui_audio_element_after_reopen": {"paused": True},
        },
        "source_b_browser_playback": {
            "played_sec_during_a": 25.0,
            "stats_before_a_stop": {"loopCount": 2, "maxRms": 0.15},
        },
        "pcm_comparison": {
            "aligned_overlap_sec": 30.0,
            "best_lag_samples": 0,
            "best_lag_ms": 0.0,
            "pearson_corr_recorded_vs_a": 1.0,
            "exact_sample_match_ratio": 1.0,
            "max_abs_sample_diff_int16": 0,
            "residual_rms_ratio": 0.0,
            "snr_db": "inf",
            "max_sliding_xcorr_recorded_vs_b": 0.02,
            "max_sliding_xcorr_residual_vs_b": 0.0,
        },
        "source_b_zero_leakage": {
            "b_hit_markers_db_count": 0,
            "b_hit_markers_wav_count": 0,
            "b_transcript_total_occurrences": 0,
            "b_transcript_word_counts": {},
            "b_feishu_notifications_db_count": 0,
            "b_feishu_standin_received_count": 0,
        },
        "source_a_results": {
            "keyword_hit_counts": {"发布会": 3, "价格": 3},
            "feishu_standin_valid_count": 2,
            "feishu_standin_received_count": 2,
            "feishu_standin_terms_received": {"发布会": 1, "价格": 1},
            "feishu_standin_has_room_url": True,
            "exported_wav_cues": {"marker_count": 6},
        },
        "audio_output_boundary": {
            "real_speaker_audio_output": False,
            "system_mute_or_volume_modified": False,
            "macos_volume_snapshot_before": {"raw": "N/A"},
            "macos_volume_snapshot_after": {"raw": "N/A"},
            "user_real_chrome_profile_touched": False,
            "external_network_traffic": False,
            "boundary_statement": "isolated",
        },
        "process_cleanup": {
            "passed": True,
            "cleanup_degraded": degraded_rep["cleanup_degraded"],
            "cleanup_status": degraded_rep["cleanup_status"],
            "degradation_reasons": degraded_rep["degradation_reasons"],
            "qa_server": {"exited": True},
            "ffmpeg_still_alive_pids": [],
            "browser_teardown": degraded_rep,
        },
    }
    md = vi.render_markdown_report(sample_report, PROJECT_ROOT / "test_artifacts/reports/isolation_report.json")
    assert "channel=`chrome`" in md
    assert "159.0.0.0" in md
    assert "清理降级提示" in md
    assert "degraded_proven" in md
    assert str(PROJECT_ROOT) not in md
    assert "/Library/Caches/ms-playwright" not in md

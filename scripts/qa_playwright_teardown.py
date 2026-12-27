"""QA-only bounded synchronous Playwright browser & driver teardown helper.

Shared exclusively by verification scripts (`scripts/verify_isolation.py` and
`scripts/verify_paid_tab.py`). Never imported by production code and never
mutates global Playwright internals.

Design goals (R17):
1. Actively reclaim temporary pages/audio/CDP sessions and attempt normal close
   first, with per-step diagnosable bounded timeouts.
2. Strictly scope any process inspection or fallback termination to:
   - the identity-verified direct child Playwright driver (`ppid == os.getpid()`,
     matching `create_time`, `run-driver` cmdline), and
   - isolated temporary-profile browser processes and descendants observed
     strictly inside that verified driver's process subtree (with verified
     temporary `--user-data-dir` and `create_time`).
   Never scan unrelated system processes and never touch user processes or
   real Chrome profiles.
3. Produce machine-readable and human-readable diagnostics. Whenever cleanup
   cannot be strictly proven (e.g., unverified driver/browser identity,
   remaining alive PIDs, or `AccessDenied`), set `cleanup_proven = False` with
   explicit reasons so the verification script marks the run FAILED rather than
   falsely reporting PASS.
"""

from __future__ import annotations

import asyncio
import os
import signal
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import psutil

CREATE_TIME_TOLERANCE_SEC = 0.05

# Paths that must NEVER be accepted as a temporary test profile directory.
_FORBIDDEN_PROFILE_MARKERS = (
    "library/application support",
    "google/chrome",
    ".config/google-chrome",
    "appdata/local/google/chrome",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TeardownTimeouts:
    """Bounded timeouts (seconds) for each synchronous Playwright teardown phase."""

    hook_sec: float = 3.0
    page_close_sec: float = 5.0
    context_close_sec: float = 8.0
    browser_close_sec: float = 10.0
    driver_stop_sec: float = 10.0
    post_close_poll_sec: float = 1.5
    terminate_grace_sec: float = 3.0
    kill_wait_sec: float = 2.0


@dataclass(frozen=True)
class ProcessSnapshot:
    """Point-in-time identity snapshot of a single OS process."""

    pid: int
    ppid: int
    create_time: float
    cmdline: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class ProcessRef:
    """Pinned identity reference for a verified driver or isolated browser process."""

    pid: int
    ppid: int
    create_time: float
    cmdline: tuple[str, ...]
    role: Literal["driver", "browser_main", "browser_child"]
    user_data_dir: str | None = None


@dataclass
class TrackedBrowser:
    """Tracked isolated browser or persistent context launched under this session."""

    label: str
    handle: Any
    kind: Literal["browser", "persistent_context"]
    expected_user_data_dir: str | None
    raw_user_data_dir: str | None
    resolved_user_data_dir: str | None
    identity_verified: bool
    verification_error: str | None
    main_procs: list[ProcessRef] = field(default_factory=list)
    descendant_procs: dict[int, ProcessRef] = field(default_factory=dict)


class PsutilProcessOps:
    """Thin OS process inspection/signaling adapter (swappable for pure unit tests)."""

    def current_pid(self) -> int:
        return os.getpid()

    def inspect(self, pid: int) -> tuple[Literal["ok", "gone", "access_denied"], ProcessSnapshot | None]:
        try:
            proc = psutil.Process(pid)
            with proc.oneshot():
                status = str(proc.status())
                ppid = int(proc.ppid())
                create_time = float(proc.create_time())
                cmdline = tuple(str(x) for x in (proc.cmdline() or ()))
            return (
                "ok",
                ProcessSnapshot(
                    pid=pid,
                    ppid=ppid,
                    create_time=create_time,
                    cmdline=cmdline,
                    status=status,
                ),
            )
        except psutil.NoSuchProcess:
            return ("gone", None)
        except psutil.AccessDenied:
            return ("access_denied", None)

    def children(
        self, pid: int, *, recursive: bool
    ) -> tuple[Literal["ok", "gone", "access_denied"], list[ProcessSnapshot]]:
        try:
            proc = psutil.Process(pid)
            raw_children = proc.children(recursive=recursive)
        except psutil.NoSuchProcess:
            return ("gone", [])
        except psutil.AccessDenied:
            return ("access_denied", [])

        snaps: list[ProcessSnapshot] = []
        for child in raw_children:
            try:
                with child.oneshot():
                    snaps.append(
                        ProcessSnapshot(
                            pid=int(child.pid),
                            ppid=int(child.ppid()),
                            create_time=float(child.create_time()),
                            cmdline=tuple(str(x) for x in (child.cmdline() or ())),
                            status=str(child.status()),
                        )
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return ("ok", snaps)

    def send_signal(self, pid: int, sig: int) -> str:
        try:
            os.kill(pid, sig)
            return "sent"
        except ProcessLookupError:
            return "gone"
        except PermissionError:
            return "access_denied"
        except OSError as exc:
            return f"error:{exc}"


def extract_user_data_dir(cmdline: Sequence[str]) -> str | None:
    """Extract `--user-data-dir` value from a Chromium/Chrome cmdline, if present."""
    args = list(cmdline)
    for idx, arg in enumerate(args):
        if arg.startswith("--user-data-dir="):
            val = arg.split("=", 1)[1].strip()
            return val or None
        if arg == "--user-data-dir" and idx + 1 < len(args):
            val = args[idx + 1].strip()
            return val or None
    return None


def _is_within_dir(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return path != root
    except ValueError:
        return False


def is_safe_temp_profile_dir(
    profile_path: str | None,
    *,
    expected_dir: Path | None = None,
    allowed_temp_roots: Sequence[Path] = (),
) -> bool:
    """Strictly verify that a Chrome `--user-data-dir` is a temporary test profile.

    - Rejects empty paths and any path resembling a real user Chrome profile.
    - When `expected_dir` is provided, requires exact resolved path equality.
    - Otherwise (Playwright ephemeral `launch()` profile), requires the path to
      live inside a temp root and either start with `playwright_chromiumdev_profile-`
      or live inside an explicitly supplied `allowed_temp_roots` directory.
    """
    if not profile_path or not profile_path.strip():
        return False

    norm_raw = profile_path.replace("\\", "/").lower()
    if any(marker in norm_raw for marker in _FORBIDDEN_PROFILE_MARKERS):
        return False

    try:
        actual = Path(profile_path).resolve()
    except OSError:
        return False

    norm_resolved = str(actual).replace("\\", "/").lower()
    if any(marker in norm_resolved for marker in _FORBIDDEN_PROFILE_MARKERS):
        return False

    if expected_dir is not None:
        try:
            expected_resolved = Path(expected_dir).resolve()
        except OSError:
            return False
        return actual == expected_resolved

    explicit_roots: list[Path] = []
    for root in allowed_temp_roots:
        try:
            explicit_roots.append(Path(root).resolve())
        except OSError:
            continue

    if any(_is_within_dir(actual, root) for root in explicit_roots):
        return True

    system_temp_roots: list[Path] = []
    for candidate in (
        Path(tempfile.gettempdir()),
        Path("/tmp"),
        Path("/private/tmp"),
        Path("/var/folders"),
        Path("/private/var/folders"),
    ):
        try:
            resolved = candidate.resolve()
            if resolved not in system_temp_roots:
                system_temp_roots.append(resolved)
        except OSError:
            continue

    in_temp_root = any(_is_within_dir(actual, root) for root in system_temp_roots)
    return bool(in_temp_root and actual.name.startswith("playwright_chromiumdev_profile-"))


def is_playwright_driver_cmdline(cmdline: Sequence[str]) -> bool:
    """Confirm cmdline belongs to a Playwright `run-driver` process, not a browser."""
    if not cmdline:
        return False
    args = [str(a) for a in cmdline]
    if "run-driver" not in args:
        return False
    exe_name = Path(args[0]).name.lower()
    if "chrome" in exe_name or "chromium" in exe_name:
        return False
    joined = " ".join(args).lower()
    return "playwright" in joined or "cli.js" in joined or exe_name in {"node", "node.exe"}


def _is_target_closed_error(exc: BaseException) -> bool:
    if type(exc).__name__ == "TargetClosedError":
        return True
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "target page, context or browser has been closed",
            "target closed",
            "browser has been closed",
            "context has been closed",
            "page has been closed",
            "event loop is closed",
            "connection closed",
        )
    )


async def _await_with_timeout(coro: Any, timeout_sec: float) -> Any:
    return await asyncio.wait_for(coro, timeout=timeout_sec)


def run_playwright_call_with_timeout(
    obj: Any,
    method_name: str,
    *args: Any,
    timeout_sec: float,
    **kwargs: Any,
) -> tuple[Literal["ok", "already_closed", "timeout", "error"], str | None]:
    """Execute a synchronous Playwright method with a strict wall-clock timeout.

    For real Playwright SyncBase objects (`_sync` + `_impl_obj`), wraps the
    underlying coroutine with `asyncio.wait_for` on Playwright's own event loop
    without modifying any global Playwright state. For non-Playwright objects
    (e.g. fakes in unit tests without `_dispatcher_fiber`), runs the call on a
    daemon thread bounded by `join(timeout=timeout_sec)`.
    """
    if obj is None:
        return ("already_closed", None)

    if method_name == "close":
        is_closed_fn = getattr(obj, "is_closed", None)
        if callable(is_closed_fn):
            try:
                if is_closed_fn():
                    return ("already_closed", None)
            except Exception:
                pass

    sync_runner = getattr(obj, "_sync", None)
    impl_obj = getattr(obj, "_impl_obj", None)
    impl_method = getattr(impl_obj, method_name, None) if impl_obj is not None else None

    if callable(sync_runner) and callable(impl_method):
        coro = impl_method(*args, **kwargs)
        try:
            sync_runner(_await_with_timeout(coro, timeout_sec))
            return ("ok", None)
        except (TimeoutError, asyncio.TimeoutError):
            return ("timeout", f"timed out after {timeout_sec:.2f}s")
        except Exception as exc:
            if _is_target_closed_error(exc):
                return ("already_closed", str(exc))
            return ("error", f"{type(exc).__name__}: {exc}")
        finally:
            try:
                coro.close()
            except Exception:
                pass

    # Fallback for plain/mock objects that are not greenlet-bound Playwright SyncBase instances
    method = getattr(obj, method_name, None)
    if not callable(method):
        return ("error", f"missing method {method_name!r}")

    if hasattr(obj, "_dispatcher_fiber"):
        return ("error", f"cannot safely thread-wrap greenlet object for {method_name!r}")

    err_holder: list[BaseException] = []

    def _worker() -> None:
        try:
            method(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001
            err_holder.append(exc)

    thread = threading.Thread(target=_worker, name=f"qa-pw-{method_name}", daemon=True)
    thread.start()
    thread.join(timeout=timeout_sec)
    if thread.is_alive():
        return ("timeout", f"timed out after {timeout_sec:.2f}s")
    if err_holder:
        exc = err_holder[0]
        if _is_target_closed_error(exc):
            return ("already_closed", str(exc))
        return ("error", f"{type(exc).__name__}: {exc}")
    return ("ok", None)


class IsolatedPlaywrightSession:
    """Managed synchronous Playwright session with bounded, verifiable teardown."""

    def __init__(
        self,
        *,
        session_name: str,
        timeouts: TeardownTimeouts | None = None,
        allowed_temp_roots: Sequence[Path] = (),
        sync_playwright_factory: Callable[[], Any] | None = None,
        process_ops: PsutilProcessOps | None = None,
    ) -> None:
        self.session_name = session_name
        self.timeouts = timeouts or TeardownTimeouts()
        self.allowed_temp_roots = tuple(Path(p).resolve() for p in allowed_temp_roots)
        self._sync_playwright_factory = sync_playwright_factory
        self._ops = process_ops or PsutilProcessOps()

        self._cm: Any = None
        self._playwright: Any = None
        self._entered = False
        self._teardown_done = False

        self._driver_ref: ProcessRef | None = None
        self._driver_identity_error: str | None = None
        self._tracked_browsers: list[TrackedBrowser] = []
        self._pre_close_hooks: list[tuple[str, Callable[[], Any]]] = []
        self._teardown_report: dict[str, Any] = {}

    @property
    def playwright(self) -> Any:
        if self._playwright is None:
            raise RuntimeError("IsolatedPlaywrightSession has not been entered")
        return self._playwright

    @property
    def driver_ref(self) -> ProcessRef | None:
        return self._driver_ref

    def __enter__(self) -> IsolatedPlaywrightSession:
        _, before_direct = self._ops.children(self._ops.current_pid(), recursive=False)
        before_direct_pids = {s.pid for s in before_direct}

        factory = self._sync_playwright_factory
        if factory is None:
            from playwright.sync_api import sync_playwright

            factory = sync_playwright

        self._cm = factory()
        self._playwright = self._cm.start()
        self._entered = True
        self._discover_driver_ref(before_direct_pids)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        self.teardown()
        return False

    def _verify_driver_snapshot(
        self, snap: ProcessSnapshot, *, expected_ref: ProcessRef | None = None
    ) -> tuple[bool, str]:
        if snap.ppid != self._ops.current_pid():
            return (False, f"ppid_mismatch(got={snap.ppid}, expected={self._ops.current_pid()})")
        if not is_playwright_driver_cmdline(snap.cmdline):
            return (False, "cmdline_not_playwright_driver")
        if expected_ref is not None:
            if snap.pid != expected_ref.pid:
                return (False, f"pid_mismatch(got={snap.pid}, expected={expected_ref.pid})")
            if abs(snap.create_time - expected_ref.create_time) >= CREATE_TIME_TOLERANCE_SEC:
                return (False, "create_time_mismatch_pid_reused")
        return (True, "ok")

    def _discover_driver_ref(self, before_direct_pids: set[int]) -> None:
        # Path 1: exact PID from Playwright's own PipeTransport._proc
        conn = getattr(self._cm, "_connection", None)
        transport = getattr(conn, "_transport", None)
        proc = getattr(transport, "_proc", None)
        proc_pid = getattr(proc, "pid", None)

        if isinstance(proc_pid, int) and proc_pid > 0:
            state, snap = self._ops.inspect(proc_pid)
            if state == "ok" and snap is not None:
                ok, reason = self._verify_driver_snapshot(snap)
                if ok:
                    self._driver_ref = ProcessRef(
                        pid=snap.pid,
                        ppid=snap.ppid,
                        create_time=snap.create_time,
                        cmdline=snap.cmdline,
                        role="driver",
                    )
                    self._driver_identity_error = None
                    return
                self._driver_identity_error = f"transport_driver_verification_failed:{reason}"
                return
            self._driver_identity_error = f"transport_driver_inspect_{state}"
            return

        # Path 2 (fallback): newly spawned direct child of this Python PID with run-driver cmdline
        state, after_direct = self._ops.children(self._ops.current_pid(), recursive=False)
        if state != "ok":
            self._driver_identity_error = f"direct_children_inspect_{state}"
            return
        candidates = [
            s
            for s in after_direct
            if s.pid not in before_direct_pids and self._verify_driver_snapshot(s)[0]
        ]
        if len(candidates) == 1:
            snap = candidates[0]
            self._driver_ref = ProcessRef(
                pid=snap.pid,
                ppid=snap.ppid,
                create_time=snap.create_time,
                cmdline=snap.cmdline,
                role="driver",
            )
            self._driver_identity_error = None
        else:
            self._driver_identity_error = f"ambiguous_direct_driver_candidates(count={len(candidates)})"

    def snapshot_driver_descendants(self) -> set[int]:
        """Return PIDs currently inside the verified Playwright driver subtree."""
        if self._driver_ref is None:
            return set()
        state, snap = self._ops.inspect(self._driver_ref.pid)
        if state != "ok" or snap is None or not self._verify_driver_snapshot(snap, expected_ref=self._driver_ref)[0]:
            return set()
        c_state, children = self._ops.children(self._driver_ref.pid, recursive=True)
        if c_state != "ok":
            return set()
        return {c.pid for c in children}

    def track_browser(
        self,
        label: str,
        handle: Any,
        *,
        before_pids: set[int],
        expected_user_data_dir: Path | str | None = None,
        kind: Literal["browser", "persistent_context"] = "browser",
    ) -> TrackedBrowser:
        """Record identity-verified processes newly spawned under the driver for a browser."""
        expected_path = Path(expected_user_data_dir).resolve() if expected_user_data_dir else None
        expected_str = str(expected_path) if expected_path is not None else None

        if self._driver_ref is None:
            tb = TrackedBrowser(
                label=label,
                handle=handle,
                kind=kind,
                expected_user_data_dir=expected_str,
                raw_user_data_dir=None,
                resolved_user_data_dir=None,
                identity_verified=False,
                verification_error="driver_identity_unverified",
            )
            self._tracked_browsers.append(tb)
            return tb

        d_state, d_snap = self._ops.inspect(self._driver_ref.pid)
        if (
            d_state != "ok"
            or d_snap is None
            or not self._verify_driver_snapshot(d_snap, expected_ref=self._driver_ref)[0]
        ):
            tb = TrackedBrowser(
                label=label,
                handle=handle,
                kind=kind,
                expected_user_data_dir=expected_str,
                raw_user_data_dir=None,
                resolved_user_data_dir=None,
                identity_verified=False,
                verification_error="driver_no_longer_verified_at_launch",
            )
            self._tracked_browsers.append(tb)
            return tb

        c_state, all_children = self._ops.children(self._driver_ref.pid, recursive=True)
        if c_state != "ok":
            tb = TrackedBrowser(
                label=label,
                handle=handle,
                kind=kind,
                expected_user_data_dir=expected_str,
                raw_user_data_dir=None,
                resolved_user_data_dir=None,
                identity_verified=False,
                verification_error=f"driver_children_inspect_{c_state}",
            )
            self._tracked_browsers.append(tb)
            return tb

        new_snaps = [s for s in all_children if s.pid not in before_pids]
        main_candidates: list[tuple[ProcessSnapshot, str]] = []
        for s in new_snaps:
            if any(arg.startswith("--type=") for arg in s.cmdline):
                continue
            udd = extract_user_data_dir(s.cmdline)
            if udd:
                main_candidates.append((s, udd))

        if not main_candidates:
            tb = TrackedBrowser(
                label=label,
                handle=handle,
                kind=kind,
                expected_user_data_dir=expected_str,
                raw_user_data_dir=None,
                resolved_user_data_dir=None,
                identity_verified=False,
                verification_error=f"no_browser_main_with_user_data_dir(new_children={len(new_snaps)})",
            )
            self._tracked_browsers.append(tb)
            return tb

        # Validate EVERY main candidate's --user-data-dir before trusting it
        safe_mains: list[ProcessRef] = []
        raw_udd: str | None = None
        resolved_udd: str | None = None
        verification_error: str | None = None
        for snap, udd in main_candidates:
            if not is_safe_temp_profile_dir(
                udd,
                expected_dir=expected_path,
                allowed_temp_roots=self.allowed_temp_roots,
            ):
                verification_error = f"unsafe_or_mismatched_user_data_dir:{udd}"
                safe_mains.clear()
                break
            res_udd = str(Path(udd).resolve())
            if resolved_udd is None:
                raw_udd = udd
                resolved_udd = res_udd
            elif res_udd != resolved_udd:
                verification_error = f"multiple_distinct_user_data_dirs:{resolved_udd},{res_udd}"
                safe_mains.clear()
                break
            safe_mains.append(
                ProcessRef(
                    pid=snap.pid,
                    ppid=snap.ppid,
                    create_time=snap.create_time,
                    cmdline=snap.cmdline,
                    role="browser_main",
                    user_data_dir=res_udd,
                )
            )

        descendants: dict[int, ProcessRef] = {}
        if safe_mains and verification_error is None:
            main_pid_set = {m.pid for m in safe_mains}
            # Include only newly spawned descendants rooted at the verified main browser PID(s)
            by_ppid: dict[int, list[ProcessSnapshot]] = {}
            for s in new_snaps:
                by_ppid.setdefault(s.ppid, []).append(s)
            queue = list(main_pid_set)
            visited = set(main_pid_set)
            while queue:
                cur = queue.pop(0)
                for child in by_ppid.get(cur, ()):
                    if child.pid in visited:
                        continue
                    visited.add(child.pid)
                    queue.append(child.pid)
                    descendants[child.pid] = ProcessRef(
                        pid=child.pid,
                        ppid=child.ppid,
                        create_time=child.create_time,
                        cmdline=child.cmdline,
                        role="browser_child",
                        user_data_dir=resolved_udd,
                    )

        tb = TrackedBrowser(
            label=label,
            handle=handle,
            kind=kind,
            expected_user_data_dir=expected_str,
            raw_user_data_dir=raw_udd,
            resolved_user_data_dir=resolved_udd,
            identity_verified=bool(safe_mains and verification_error is None),
            verification_error=verification_error,
            main_procs=safe_mains,
            descendant_procs=descendants,
        )
        self._tracked_browsers.append(tb)
        return tb

    def register_pre_close_hook(self, label: str, fn: Callable[[], Any]) -> None:
        """Register a bounded pre-close cleanup hook (e.g. stop audio / detach CDP / unroute)."""
        self._pre_close_hooks.append((label, fn))

    def refresh_tracked_processes(self) -> None:
        """Capture any helper subprocesses spawned under verified browser mains since launch."""
        for tb in self._tracked_browsers:
            if not tb.identity_verified:
                continue
            for mref in tb.main_procs:
                m_state, m_snap = self._ops.inspect(mref.pid)
                if m_state != "ok" or m_snap is None:
                    continue
                if abs(m_snap.create_time - mref.create_time) >= CREATE_TIME_TOLERANCE_SEC:
                    continue
                if extract_user_data_dir(m_snap.cmdline) not in {tb.raw_user_data_dir, tb.resolved_user_data_dir}:
                    cur_udd = extract_user_data_dir(m_snap.cmdline)
                    if not cur_udd or str(Path(cur_udd).resolve()) != tb.resolved_user_data_dir:
                        continue
                c_state, children = self._ops.children(mref.pid, recursive=True)
                if c_state != "ok":
                    continue
                for child in children:
                    if child.pid not in tb.descendant_procs:
                        tb.descendant_procs[child.pid] = ProcessRef(
                            pid=child.pid,
                            ppid=child.ppid,
                            create_time=child.create_time,
                            cmdline=child.cmdline,
                            role="browser_child",
                            user_data_dir=tb.resolved_user_data_dir,
                        )

    def _inspect_tracked_ref_state(
        self,
        ref: ProcessRef,
        tb: TrackedBrowser,
        *,
        valid_parent_pids: set[int],
    ) -> tuple[Literal["exited", "verified_alive", "access_denied", "identity_mismatch"], str]:
        state, snap = self._ops.inspect(ref.pid)
        if state == "gone":
            return ("exited", "no_such_process")
        if state == "access_denied" or snap is None:
            return ("access_denied", "access_denied")
        if abs(snap.create_time - ref.create_time) >= CREATE_TIME_TOLERANCE_SEC:
            return ("exited", "pid_reused")
        if snap.status == psutil.STATUS_ZOMBIE:
            return ("exited", "zombie")

        if ref.role == "browser_main":
            cur_udd = extract_user_data_dir(snap.cmdline)
            if not cur_udd:
                return ("identity_mismatch", "missing_user_data_dir")
            try:
                cur_resolved = str(Path(cur_udd).resolve())
            except OSError:
                return ("identity_mismatch", "unresolvable_user_data_dir")
            if cur_resolved != tb.resolved_user_data_dir:
                return ("identity_mismatch", f"user_data_dir_changed:{cur_resolved}")
            if not is_safe_temp_profile_dir(
                cur_udd,
                expected_dir=Path(tb.expected_user_data_dir) if tb.expected_user_data_dir else None,
                allowed_temp_roots=self.allowed_temp_roots,
            ):
                return ("identity_mismatch", f"unsafe_user_data_dir:{cur_udd}")
            return ("verified_alive", "ok")

        # browser_child: verify exact executable and either tracked ancestor, temp profile arg,
        # or reparented-to-PID-1 exact cmdline match for the recorded create_time incarnation.
        if not snap.cmdline or not ref.cmdline or snap.cmdline[0] != ref.cmdline[0]:
            return ("identity_mismatch", "child_executable_mismatch")
        joined = " ".join(snap.cmdline)
        has_profile_ref = bool(
            (tb.resolved_user_data_dir and tb.resolved_user_data_dir in joined)
            or (tb.raw_user_data_dir and tb.raw_user_data_dir in joined)
        )
        if snap.ppid in valid_parent_pids or has_profile_ref or (snap.ppid == 1 and snap.cmdline == ref.cmdline):
            return ("verified_alive", "ok")
        return ("identity_mismatch", f"child_parent_mismatch(ppid={snap.ppid})")

    def _inspect_browser_liveness(self, tb: TrackedBrowser) -> dict[str, Any]:
        valid_parents = {m.pid for m in tb.main_procs} | set(tb.descendant_procs.keys())
        if self._driver_ref is not None:
            valid_parents.add(self._driver_ref.pid)

        verified_alive: list[ProcessRef] = []
        access_denied_pids: list[int] = []
        mismatch_pids: list[dict[str, Any]] = []

        # Check children before main so fallback termination can run bottom-up
        ordered_refs = list(tb.descendant_procs.values()) + list(tb.main_procs)
        for ref in ordered_refs:
            st, reason = self._inspect_tracked_ref_state(ref, tb, valid_parent_pids=valid_parents)
            if st == "verified_alive":
                verified_alive.append(ref)
            elif st == "access_denied":
                access_denied_pids.append(ref.pid)
            elif st == "identity_mismatch":
                mismatch_pids.append({"pid": ref.pid, "role": ref.role, "reason": reason})

        return {
            "verified_alive": verified_alive,
            "access_denied_pids": access_denied_pids,
            "mismatch_pids": mismatch_pids,
        }

    def _poll_until_refs_exit(
        self,
        tb: TrackedBrowser,
        timeout_sec: float,
        *,
        poll_interval_sec: float = 0.1,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + max(0.0, timeout_sec)
        info = self._inspect_browser_liveness(tb)
        while info["verified_alive"] and time.monotonic() < deadline:
            time.sleep(min(poll_interval_sec, max(0.01, deadline - time.monotonic())))
            info = self._inspect_browser_liveness(tb)
        return info

    def _terminate_verified_browser_procs(
        self, tb: TrackedBrowser, forced_actions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        if not tb.identity_verified:
            return self._inspect_browser_liveness(tb)

        info = self._inspect_browser_liveness(tb)
        if not info["verified_alive"]:
            return info

        # Phase 1: SIGTERM to verified alive processes (children then main)
        for ref in info["verified_alive"]:
            sig_res = self._ops.send_signal(ref.pid, signal.SIGTERM)
            forced_actions.append(
                {
                    "at_utc": _utc_now_iso(),
                    "label": tb.label,
                    "role": ref.role,
                    "pid": ref.pid,
                    "signal": "SIGTERM",
                    "result": sig_res,
                }
            )
        info = self._poll_until_refs_exit(tb, self.timeouts.terminate_grace_sec)
        if not info["verified_alive"]:
            return info

        # Phase 2: SIGKILL to any verified processes still alive after SIGTERM grace
        for ref in info["verified_alive"]:
            sig_res = self._ops.send_signal(ref.pid, signal.SIGKILL)
            forced_actions.append(
                {
                    "at_utc": _utc_now_iso(),
                    "label": tb.label,
                    "role": ref.role,
                    "pid": ref.pid,
                    "signal": "SIGKILL",
                    "result": sig_res,
                }
            )
        return self._poll_until_refs_exit(tb, self.timeouts.kill_wait_sec)

    def _inspect_driver_state(self) -> tuple[Literal["exited", "verified_alive", "access_denied", "unverified"], str]:
        if self._driver_ref is None:
            return ("unverified", self._driver_identity_error or "driver_identity_unverified")
        state, snap = self._ops.inspect(self._driver_ref.pid)
        if state == "gone":
            return ("exited", "no_such_process")
        if state == "access_denied" or snap is None:
            return ("access_denied", "access_denied")
        if abs(snap.create_time - self._driver_ref.create_time) >= CREATE_TIME_TOLERANCE_SEC:
            return ("exited", "pid_reused")
        if snap.status == psutil.STATUS_ZOMBIE:
            return ("exited", "zombie")
        ok, reason = self._verify_driver_snapshot(snap, expected_ref=self._driver_ref)
        if not ok:
            return ("unverified", f"driver_identity_mismatch:{reason}")
        return ("verified_alive", "ok")

    def _poll_driver_exit(self, timeout_sec: float, *, poll_interval_sec: float = 0.05) -> tuple[str, str]:
        deadline = time.monotonic() + max(0.0, timeout_sec)
        st, reason = self._inspect_driver_state()
        while st == "verified_alive" and time.monotonic() < deadline:
            time.sleep(min(poll_interval_sec, max(0.01, deadline - time.monotonic())))
            st, reason = self._inspect_driver_state()
        return st, reason

    def _force_terminate_verified_driver_and_remaining_children(
        self, forced_actions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "triggered": True,
            "refused_unverified": False,
            "refusal_reason": None,
            "driver_final_state": None,
        }
        st, reason = self._inspect_driver_state()
        if st == "exited":
            result["driver_final_state"] = "exited"
            return result
        if st != "verified_alive" or self._driver_ref is None:
            result["refused_unverified"] = True
            result["refusal_reason"] = reason
            result["driver_final_state"] = st
            return result

        # Terminate any remaining verified tracked browsers first
        for tb in self._tracked_browsers:
            if tb.identity_verified:
                self._terminate_verified_browser_procs(tb, forced_actions)

        # Also check direct/recursive children still strictly inside verified driver_pid's tree
        driver_pid = self._driver_ref.pid
        c_state, remaining_children = self._ops.children(driver_pid, recursive=True)
        if c_state == "ok":
            for child in remaining_children:
                # Never touch non-temp user Chrome even if somehow present
                udd = extract_user_data_dir(child.cmdline)
                if udd and not is_safe_temp_profile_dir(udd, allowed_temp_roots=self.allowed_temp_roots):
                    forced_actions.append(
                        {
                            "at_utc": _utc_now_iso(),
                            "label": "driver_descendant",
                            "role": "browser_child",
                            "pid": child.pid,
                            "signal": "REFUSED",
                            "result": f"unsafe_user_data_dir:{udd}",
                        }
                    )
                    continue
                sig_res = self._ops.send_signal(child.pid, signal.SIGTERM)
                forced_actions.append(
                    {
                        "at_utc": _utc_now_iso(),
                        "label": "driver_descendant",
                        "role": "browser_child",
                        "pid": child.pid,
                        "signal": "SIGTERM",
                        "result": sig_res,
                    }
                )

        # Now SIGTERM the verified direct child Playwright driver itself
        sig_res = self._ops.send_signal(driver_pid, signal.SIGTERM)
        forced_actions.append(
            {
                "at_utc": _utc_now_iso(),
                "label": "playwright_driver",
                "role": "driver",
                "pid": driver_pid,
                "signal": "SIGTERM",
                "result": sig_res,
            }
        )
        st, _ = self._poll_driver_exit(self.timeouts.terminate_grace_sec)

        if st == "verified_alive":
            # Escalate to SIGKILL on remaining verified children + driver
            c_state2, remaining_children2 = self._ops.children(driver_pid, recursive=True)
            if c_state2 == "ok":
                for child in remaining_children2:
                    udd = extract_user_data_dir(child.cmdline)
                    if udd and not is_safe_temp_profile_dir(udd, allowed_temp_roots=self.allowed_temp_roots):
                        continue
                    sig_res = self._ops.send_signal(child.pid, signal.SIGKILL)
                    forced_actions.append(
                        {
                            "at_utc": _utc_now_iso(),
                            "label": "driver_descendant",
                            "role": "browser_child",
                            "pid": child.pid,
                            "signal": "SIGKILL",
                            "result": sig_res,
                        }
                    )
            sig_res = self._ops.send_signal(driver_pid, signal.SIGKILL)
            forced_actions.append(
                {
                    "at_utc": _utc_now_iso(),
                    "label": "playwright_driver",
                    "role": "driver",
                    "pid": driver_pid,
                    "signal": "SIGKILL",
                    "result": sig_res,
                }
            )
            st, _ = self._poll_driver_exit(self.timeouts.kill_wait_sec)

        result["driver_final_state"] = st
        return result

    def teardown(self) -> dict[str, Any]:
        """Run ordered, bounded teardown and prove process/driver cleanup."""
        if self._teardown_done:
            return self.teardown_report()
        self._teardown_done = True

        t0 = time.monotonic()
        steps: list[dict[str, Any]] = []
        forced_actions: list[dict[str, Any]] = []
        timeout_events: list[dict[str, Any]] = []

        # 1. Refresh tracked browser helper PIDs while processes are still alive
        self.refresh_tracked_processes()

        # 2. Run pre-close hooks (stop audio playback, detach CDP, unroute, etc.)
        for hook_label, hook_fn in self._pre_close_hooks:
            hs = time.monotonic()
            try:
                res = hook_fn()
                if isinstance(res, tuple) and len(res) == 2 and res[0] in {"ok", "already_closed", "timeout", "error"}:
                    outcome, detail = res
                else:
                    outcome, detail = ("ok", None)
            except (TimeoutError, asyncio.TimeoutError):
                outcome, detail = ("timeout", f"hook timed out ({self.timeouts.hook_sec:.2f}s)")
            except Exception as exc:
                if _is_target_closed_error(exc):
                    outcome, detail = ("already_closed", str(exc))
                else:
                    outcome, detail = ("error", f"{type(exc).__name__}: {exc}")
            elapsed = round(time.monotonic() - hs, 3)
            rec = {
                "stage": "pre_close_hook",
                "label": hook_label,
                "outcome": outcome,
                "elapsed_sec": elapsed,
                "detail": detail,
            }
            steps.append(rec)
            if outcome == "timeout":
                timeout_events.append(rec)

        # 3a. Actively reclaim ALL remaining open temporary pages across all tracked browsers first
        for tb in self._tracked_browsers:
            pages_to_close: list[tuple[str, Any]] = []
            try:
                if tb.kind == "persistent_context":
                    for idx, pg in enumerate(list(getattr(tb.handle, "pages", ()) or ())):
                        pages_to_close.append((f"{tb.label}.page[{idx}]", pg))
                else:
                    for c_idx, ctx in enumerate(list(getattr(tb.handle, "contexts", ()) or ())):
                        for p_idx, pg in enumerate(list(getattr(ctx, "pages", ()) or ())):
                            pages_to_close.append((f"{tb.label}.ctx[{c_idx}].page[{p_idx}]", pg))
            except Exception as exc:
                steps.append(
                    {
                        "stage": "enumerate_pages",
                        "label": tb.label,
                        "outcome": "already_closed" if _is_target_closed_error(exc) else "error",
                        "elapsed_sec": 0.0,
                        "detail": str(exc),
                    }
                )

            for page_label, pg in pages_to_close:
                ps = time.monotonic()
                outcome, detail = run_playwright_call_with_timeout(
                    pg, "close", timeout_sec=self.timeouts.page_close_sec
                )
                rec = {
                    "stage": "page_close",
                    "label": page_label,
                    "outcome": outcome,
                    "timeout_sec": self.timeouts.page_close_sec,
                    "elapsed_sec": round(time.monotonic() - ps, 3),
                    "detail": detail,
                }
                steps.append(rec)
                if outcome == "timeout":
                    timeout_events.append(rec)

        # 3b. Close remaining non-persistent contexts
        for tb in self._tracked_browsers:
            if tb.kind != "browser":
                continue
            try:
                contexts = list(getattr(tb.handle, "contexts", ()) or ())
            except Exception:
                contexts = []
            for c_idx, ctx in enumerate(contexts):
                cs = time.monotonic()
                outcome, detail = run_playwright_call_with_timeout(
                    ctx, "close", timeout_sec=self.timeouts.context_close_sec
                )
                rec = {
                    "stage": "context_close",
                    "label": f"{tb.label}.ctx[{c_idx}]",
                    "outcome": outcome,
                    "timeout_sec": self.timeouts.context_close_sec,
                    "elapsed_sec": round(time.monotonic() - cs, 3),
                    "detail": detail,
                }
                steps.append(rec)
                if outcome == "timeout":
                    timeout_events.append(rec)

        # 3c. Close each tracked browser / persistent context with its own bounded timeout
        close_had_issue_by_label: dict[str, bool] = {}
        for tb in self._tracked_browsers:
            bs = time.monotonic()
            stage_name = "context_close" if tb.kind == "persistent_context" else "browser_close"
            limit_sec = (
                self.timeouts.context_close_sec
                if tb.kind == "persistent_context"
                else self.timeouts.browser_close_sec
            )
            outcome, detail = run_playwright_call_with_timeout(
                tb.handle, "close", timeout_sec=limit_sec
            )
            elapsed = round(time.monotonic() - bs, 3)
            rec: dict[str, Any] = {
                "stage": stage_name,
                "label": tb.label,
                "outcome": outcome,
                "timeout_sec": limit_sec,
                "elapsed_sec": elapsed,
                "detail": detail,
            }
            if outcome in {"timeout", "error"}:
                close_had_issue_by_label[tb.label] = True
                live_now = self._inspect_browser_liveness(tb) if tb.identity_verified else None
                if live_now is not None:
                    alive_pids = [r.pid for r in live_now["verified_alive"]]
                    rec["tracked_pids_alive_at_timeout"] = alive_pids
                    rec["chrome_already_exited_at_timeout"] = bool(
                        len(alive_pids) == 0
                        and len(live_now["access_denied_pids"]) == 0
                        and len(live_now["mismatch_pids"]) == 0
                    )
            else:
                close_had_issue_by_label[tb.label] = False
            steps.append(rec)
            if outcome == "timeout":
                timeout_events.append(rec)

        # 4. Poll briefly for tracked Chrome processes to finish exiting; force-reclaim ONLY
        #    verified lingering isolated browser processes if still alive.
        for tb in self._tracked_browsers:
            if not tb.identity_verified:
                continue
            live_info = self._poll_until_refs_exit(tb, self.timeouts.post_close_poll_sec)
            if live_info["verified_alive"]:
                self._terminate_verified_browser_procs(tb, forced_actions)

        # 5. Bounded Playwright driver stop (`cm.__exit__`) with watchdog
        driver_stop_timed_out = False
        driver_stop_error: str | None = None
        watchdog_result: dict[str, Any] = {
            "triggered": False,
            "refused_unverified": False,
            "refusal_reason": None,
            "driver_final_state": None,
        }
        driver_stop_t0 = time.monotonic()

        if self._cm is not None and self._entered:
            stop_done = threading.Event()
            watchdog_lock = threading.Lock()

            def _driver_watchdog() -> None:
                nonlocal driver_stop_timed_out, watchdog_result
                if stop_done.wait(timeout=self.timeouts.driver_stop_sec):
                    return
                with watchdog_lock:
                    if stop_done.is_set():
                        return
                    driver_stop_timed_out = True
                    watchdog_result = self._force_terminate_verified_driver_and_remaining_children(
                        forced_actions
                    )

            watchdog = threading.Thread(
                target=_driver_watchdog,
                name=f"qa-pw-driver-watchdog-{self.session_name}",
                daemon=True,
            )
            watchdog.start()
            try:
                self._cm.__exit__(None, None, None)
            except Exception as exc:
                driver_stop_error = f"{type(exc).__name__}: {exc}"
            finally:
                with watchdog_lock:
                    stop_done.set()
                watchdog.join(
                    timeout=self.timeouts.terminate_grace_sec + self.timeouts.kill_wait_sec + 2.0
                )

        driver_stop_elapsed = round(time.monotonic() - driver_stop_t0, 3)
        driver_step: dict[str, Any] = {
            "stage": "driver_stop",
            "label": "playwright_driver",
            "outcome": (
                "timeout"
                if driver_stop_timed_out
                else ("error" if driver_stop_error else "ok")
            ),
            "timeout_sec": self.timeouts.driver_stop_sec,
            "elapsed_sec": driver_stop_elapsed,
            "detail": driver_stop_error,
            "watchdog": watchdog_result,
        }
        steps.append(driver_step)
        if driver_stop_timed_out:
            timeout_events.append(driver_step)

        # Brief poll in case the OS is finalizing driver/child exit right after cm.__exit__
        driver_final_state, driver_final_reason = self._poll_driver_exit(0.5)

        # 6. Final strict cleanup verification (zero false positives)
        unproven_reasons: list[str] = []
        browser_reports: list[dict[str, Any]] = []
        remaining_browser_pids: list[int] = []
        unverifiable_pids: list[int] = []

        if self._driver_ref is None:
            unproven_reasons.append(
                f"Playwright 直接子驱动身份未确认（{self._driver_identity_error or 'unknown'}），无法证明驱动已退出"
            )
        elif driver_final_state != "exited":
            unproven_reasons.append(
                f"Playwright 驱动进程 pid={self._driver_ref.pid} 收尾后状态为 {driver_final_state}（{driver_final_reason}）"
            )

        if watchdog_result.get("refused_unverified"):
            unproven_reasons.append(
                f"驱动退出超时后拒绝终止未验证进程（{watchdog_result.get('refusal_reason')}）"
            )

        refused_actions = [a for a in forced_actions if a.get("signal") == "REFUSED"]
        if refused_actions:
            refused_pids = [a.get("pid") for a in refused_actions]
            unproven_reasons.append(
                f"收尾阶段检测到非临时 profile 子进程并已拒绝终止（pids={refused_pids}），无法证明清理"
            )

        for tb in self._tracked_browsers:
            if not tb.identity_verified:
                unproven_reasons.append(
                    f"临时浏览器 {tb.label} 进程/临时目录身份未验证（{tb.verification_error}），无法证明清理"
                )
                browser_reports.append(
                    {
                        "label": tb.label,
                        "kind": tb.kind,
                        "identity_verified": False,
                        "verification_error": tb.verification_error,
                        "expected_user_data_dir": tb.expected_user_data_dir,
                        "resolved_user_data_dir": tb.resolved_user_data_dir,
                        "tracked_main_pids": [m.pid for m in tb.main_procs],
                        "tracked_descendant_pids": sorted(tb.descendant_procs.keys()),
                        "remaining_alive_pids": [],
                        "access_denied_pids": [],
                        "identity_mismatch_pids": [],
                        "all_exited": False,
                    }
                )
                continue

            final_live = self._poll_until_refs_exit(tb, 0.5)
            alive_pids = [r.pid for r in final_live["verified_alive"]]
            denied_pids = list(final_live["access_denied_pids"])
            mismatch_pids = list(final_live["mismatch_pids"])

            remaining_browser_pids.extend(alive_pids)
            unverifiable_pids.extend(denied_pids)
            unverifiable_pids.extend(int(m["pid"]) for m in mismatch_pids)

            if alive_pids:
                unproven_reasons.append(
                    f"临时浏览器 {tb.label} 仍有已跟踪进程存活：{alive_pids}"
                )
            if denied_pids:
                unproven_reasons.append(
                    f"临时浏览器 {tb.label} 存在无权核验的进程：{denied_pids}"
                )
            if mismatch_pids:
                unproven_reasons.append(
                    f"临时浏览器 {tb.label} 存在身份核验不匹配的进程：{mismatch_pids}"
                )

            browser_reports.append(
                {
                    "label": tb.label,
                    "kind": tb.kind,
                    "identity_verified": True,
                    "verification_error": None,
                    "expected_user_data_dir": tb.expected_user_data_dir,
                    "resolved_user_data_dir": tb.resolved_user_data_dir,
                    "tracked_main_pids": [m.pid for m in tb.main_procs],
                    "tracked_descendant_pids": sorted(tb.descendant_procs.keys()),
                    "remaining_alive_pids": alive_pids,
                    "access_denied_pids": denied_pids,
                    "identity_mismatch_pids": mismatch_pids,
                    "all_exited": len(alive_pids) == 0 and len(denied_pids) == 0 and len(mismatch_pids) == 0,
                }
            )

        timeout_triggered = len(timeout_events) > 0
        forced_cleanup_used = any(a.get("signal") in {"SIGTERM", "SIGKILL"} for a in forced_actions)
        cleanup_proven = len(unproven_reasons) == 0

        if cleanup_proven and not timeout_triggered and not forced_cleanup_used:
            diagnostic_summary = "隔离浏览器与 Playwright 驱动均在超时内正常关闭并证实完全退出"
        elif cleanup_proven:
            timed_labels = ", ".join(f"{e['stage']}:{e['label']}({e['elapsed_sec']}s)" for e in timeout_events)
            diagnostic_summary = (
                f"触发有界收尾超时（{timed_labels or 'forced_cleanup'}），"
                f"已仅针对已验证临时进程完成回收并证实驱动与浏览器全部退出"
                f"（forced_cleanup={forced_cleanup_used}）"
            )
        else:
            timed_labels = ", ".join(f"{e['stage']}:{e['label']}({e['elapsed_sec']}s)" for e in timeout_events)
            prefix = f"触发有界收尾超时（{timed_labels}）且" if timed_labels else ""
            diagnostic_summary = f"{prefix}无法证明隔离浏览器/驱动清理完成：{'; '.join(unproven_reasons)}"

        self._teardown_report = {
            "session_name": self.session_name,
            "completed_utc": _utc_now_iso(),
            "total_teardown_sec": round(time.monotonic() - t0, 3),
            "cleanup_proven": cleanup_proven,
            "timeout_triggered": timeout_triggered,
            "forced_cleanup_used": forced_cleanup_used,
            "unproven_reasons": unproven_reasons,
            "diagnostic_summary": diagnostic_summary,
            "timeouts_sec": {
                "hook_sec": self.timeouts.hook_sec,
                "page_close_sec": self.timeouts.page_close_sec,
                "context_close_sec": self.timeouts.context_close_sec,
                "browser_close_sec": self.timeouts.browser_close_sec,
                "driver_stop_sec": self.timeouts.driver_stop_sec,
                "post_close_poll_sec": self.timeouts.post_close_poll_sec,
                "terminate_grace_sec": self.timeouts.terminate_grace_sec,
                "kill_wait_sec": self.timeouts.kill_wait_sec,
            },
            "driver": {
                "identity_verified": self._driver_ref is not None,
                "identity_error": self._driver_identity_error,
                "pid": self._driver_ref.pid if self._driver_ref else None,
                "ppid": self._driver_ref.ppid if self._driver_ref else None,
                "final_state": driver_final_state,
                "final_reason": driver_final_reason,
                "stop_timed_out": driver_stop_timed_out,
                "stop_elapsed_sec": driver_stop_elapsed,
                "stop_error": driver_stop_error,
            },
            "browsers": browser_reports,
            "remaining_browser_pids": sorted(set(remaining_browser_pids)),
            "unverifiable_pids": sorted(set(unverifiable_pids)),
            "timeout_events": timeout_events,
            "forced_terminations": forced_actions,
            "steps": steps,
        }
        return self.teardown_report()

    def teardown_report(self) -> dict[str, Any]:
        return dict(self._teardown_report)

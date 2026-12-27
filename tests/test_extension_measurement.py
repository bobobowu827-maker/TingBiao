"""Unit tests verifying E15 signal generation, dither reproducibility, and tail-leakage detection."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.verify_production_extension as vpe
from scripts.verify_production_extension import (
    B_TONE_AMP,
    B_TONE_HZ,
    FIXTURE_A_WAV,
    FIXTURE_B_WAV,
    NAV_CROSS_ORIGIN_TONE_HZ,
    NAV_RELOAD_TONE_HZ,
    NAV_SAME_ORIGIN_TONE_HZ,
    NAV_SPA_TONE_HZ,
    NAV_START_TONE_HZ,
    NAV_TONE_AMP,
    NAV_TONE_DITHER_RMS,
    NORMAL_BACKGROUND_EXCLUDED_FLAGS,
    PW_FOCUS_EMULATION_TARGET,
    SAMPLE_RATE,
    analyze_narrowband_tone,
    analyze_short_window_tone,
    analyze_windowed_beacon_chunks,
    build_chrome_ignore_default_args,
    encode_wav_bytes,
    evaluate_b_beacon_windowed_controls,
    evaluate_nav_tone_controls,
    evaluate_normal_background_evidence,
    inject_tail_tone_positive_control,
    iter_looped_pcm_chunks,
    iter_mixed_overlay_chunks,
    make_tone_wav,
    max_norm_xcorr,
    max_norm_xcorr_wav,
    mix_speech_and_tone,
    parse_chrome_cmdline_audit,
    patch_crpage_disable_focus_emulation,
    read_wav_float32,
    temp_playwright_no_focus_emulation_driver,
    wav_bytes_to_float32,
)

NAV_FREQS = (
    NAV_SPA_TONE_HZ,
    NAV_RELOAD_TONE_HZ,
    NAV_SAME_ORIGIN_TONE_HZ,
    NAV_CROSS_ORIGIN_TONE_HZ,
)


def test_dithered_float64_tone_is_reproducible_and_matches_recorded_rms() -> None:
    wav1 = make_tone_wav(NAV_START_TONE_HZ, 3.5)
    wav2 = make_tone_wav(NAV_START_TONE_HZ, 3.5)
    assert wav1 == wav2

    sr, pcm = wav_bytes_to_float32(wav1)
    assert sr == SAMPLE_RATE
    t = np.arange(len(pcm), dtype=np.float64) / float(sr)
    pure = NAV_TONE_AMP * np.sin(2.0 * math.pi * NAV_START_TONE_HZ * t)
    residual = pcm.astype(np.float64) - pure
    residual_rms = float(np.sqrt(np.mean(residual * residual)))
    assert abs(residual_rms - NAV_TONE_DITHER_RMS) / NAV_TONE_DITHER_RMS < 0.15


@pytest.mark.parametrize("target_hz", NAV_FREQS)
def test_baseline_negative_control_has_no_false_positive_spurs(target_hz: float) -> None:
    _, base_pcm = wav_bytes_to_float32(make_tone_wav(NAV_START_TONE_HZ, 3.5))

    base_self = analyze_narrowband_tone(base_pcm, NAV_START_TONE_HZ)
    assert base_self["snr_db"] >= 60.0
    assert -18.0 <= base_self["tone_dbfs"] <= -15.0

    fft_res = analyze_narrowband_tone(base_pcm, target_hz)
    sw_res = analyze_short_window_tone(base_pcm, target_hz)
    assert fft_res["snr_db"] < 12.0, f"Unexpected spur at {target_hz}Hz: {fft_res}"
    assert sw_res["detected"] is False, f"Unexpected short-window hit at {target_hz}Hz: {sw_res}"
    assert sw_res["max_tone_dbfs"] < -60.0


@pytest.mark.parametrize("target_hz", NAV_FREQS)
def test_tail_20ms_positive_control_detected_even_when_long_hann_attenuates_tail(target_hz: float) -> None:
    _, base_pcm = wav_bytes_to_float32(make_tone_wav(NAV_START_TONE_HZ, 3.5))
    controls = evaluate_nav_tone_controls(base_pcm, base_pcm, target_hz)

    assert controls["all_controls_pass"] is True
    assert controls["checks"]["baseline_negative_ok"] is True
    assert controls["checks"]["real_full_fft_absent_ok"] is True
    assert controls["checks"]["real_short_window_absent_ok"] is True
    assert controls["checks"]["tail_positive_control_ok"] is True

    pos_sw = controls["tail_20ms_positive_control"]["short_window"]
    assert pos_sw["detected"] is True
    assert pos_sw["final_20ms_tone_dbfs"] >= -20.0
    assert pos_sw["tail_max_tone_dbfs"] >= -20.0


@pytest.mark.parametrize("target_hz", NAV_FREQS)
def test_real_20ms_tail_leak_fails_short_window_even_at_quarter_amplitude(target_hz: float) -> None:
    _, base_pcm = wav_bytes_to_float32(make_tone_wav(NAV_START_TONE_HZ, 3.5))
    leaked_pcm = inject_tail_tone_positive_control(
        base_pcm,
        target_hz,
        duration_ms=20.0,
        amp=NAV_TONE_AMP * 0.25,  # -28 dBFS attenuated 20ms tail leak
    )

    controls = evaluate_nav_tone_controls(leaked_pcm, base_pcm, target_hz)
    assert controls["checks"]["real_short_window_absent_ok"] is False
    assert controls["all_controls_pass"] is False
    assert controls["real_old_wav"]["short_window"]["detected"] is True
    assert controls["real_old_wav"]["short_window"]["final_20ms_tone_dbfs"] >= -34.0


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_non_finite_pcm_inputs_fail_instead_of_false_no_leak(bad_val: float) -> None:
    _, base_pcm = wav_bytes_to_float32(make_tone_wav(NAV_START_TONE_HZ, 3.5))
    bad_pcm = base_pcm.copy()
    bad_pcm[-10] = bad_val

    with pytest.raises(ValueError, match="non-finite"):
        analyze_narrowband_tone(bad_pcm, NAV_CROSS_ORIGIN_TONE_HZ)
    with pytest.raises(ValueError, match="non-finite"):
        analyze_short_window_tone(bad_pcm, NAV_CROSS_ORIGIN_TONE_HZ)
    with pytest.raises(ValueError, match="non-finite"):
        inject_tail_tone_positive_control(bad_pcm, NAV_CROSS_ORIGIN_TONE_HZ)
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_nav_tone_controls(bad_pcm, base_pcm, NAV_CROSS_ORIGIN_TONE_HZ)
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_nav_tone_controls(base_pcm, bad_pcm, NAV_CROSS_ORIGIN_TONE_HZ)
    with pytest.raises(ValueError, match="non-finite"):
        max_norm_xcorr(bad_pcm, base_pcm)

    # Short arrays containing non-finite values must also fail rather than hit early-return defaults
    short_bad = np.array([0.0, bad_val, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        analyze_narrowband_tone(short_bad, NAV_CROSS_ORIGIN_TONE_HZ)
    with pytest.raises(ValueError, match="non-finite"):
        analyze_short_window_tone(short_bad, NAV_CROSS_ORIGIN_TONE_HZ)


@pytest.mark.parametrize("bad_metric", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_output_metrics_fail_instead_of_false_pass(
    monkeypatch: pytest.MonkeyPatch, bad_metric: float
) -> None:
    _, base_pcm = wav_bytes_to_float32(make_tone_wav(NAV_START_TONE_HZ, 3.5))
    orig_sw = vpe.analyze_short_window_tone

    def fake_sw(pcm_f32: np.ndarray, target_hz: float, **kwargs):
        res = orig_sw(pcm_f32, target_hz, **kwargs)
        res["max_tone_dbfs"] = bad_metric
        res["detected"] = False
        return res

    monkeypatch.setattr(vpe, "analyze_short_window_tone", fake_sw)
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_nav_tone_controls(base_pcm, base_pcm, NAV_SAME_ORIGIN_TONE_HZ)


def test_max_norm_xcorr_finite_without_runtime_warnings() -> None:
    _, base_pcm = wav_bytes_to_float32(make_tone_wav(NAV_START_TONE_HZ, 3.5))
    res = max_norm_xcorr(base_pcm, base_pcm)
    assert res["peak_corr"] > 0.99
    assert abs(res["best_lag_sec"]) < 0.01


def test_max_norm_xcorr_unequal_lengths_peak_past_nfft_half(tmp_path: Path) -> None:
    """Regression: when len(a) >> len(b) and peak lies past full n_fft//2, lag must stay positive & accurate."""
    rng = np.random.default_rng(20261227)
    sr = SAMPLE_RATE
    # 120s signal vs 6s reference: downsampled len(a)=240000, len(b)=12000 -> full n_fft=262144, n_fft//2=131072 (65.536s)
    # Place ref at t = 90.0s (ds lag = 180000 > 131072 = n_fft//2!)
    ref = rng.standard_normal(int(6.0 * sr)).astype(np.float32) * 0.2
    cap = rng.standard_normal(int(120.0 * sr)).astype(np.float32) * 0.02
    inject_sec = 90.0
    inject_idx = int(inject_sec * sr)
    cap[inject_idx : inject_idx + len(ref)] = ref

    res_mem = max_norm_xcorr(cap, ref, sr=sr, ds=8)
    assert res_mem["peak_corr"] > 0.98
    assert abs(res_mem["best_lag_sec"] - inject_sec) < 0.02

    wav_p = tmp_path / "xcorr_long.wav"
    wav_p.write_bytes(encode_wav_bytes(cap, sr))
    res_wav = max_norm_xcorr_wav(wav_p, ref, sr=sr, ds=8)
    assert res_wav["peak_corr"] > 0.98
    assert abs(res_wav["best_lag_sec"] - inject_sec) < 0.02

    # Negative-lag regression: ref starts 2.5s before cap (lag = -2.5s)
    neg_shift = int(2.5 * sr)
    cap_neg = rng.standard_normal(int(12.0 * sr)).astype(np.float32) * 0.02
    cap_neg[: len(ref) - neg_shift] = ref[neg_shift:]
    res_neg = max_norm_xcorr(cap_neg, ref, sr=sr, ds=8)
    assert res_neg["peak_corr"] > 0.98
    assert abs(res_neg["best_lag_sec"] - (-2.5)) < 0.02

    # Uncorrelated long signal must return valid lag within bounds (never -216s out-of-range!)
    noise_cap = rng.standard_normal(int(120.0 * sr)).astype(np.float32) * 0.1
    res_noise = max_norm_xcorr(noise_cap, ref, sr=sr, ds=8)
    assert res_noise["peak_corr"] < 0.15
    assert -5.1 <= res_noise["best_lag_sec"] <= 119.1


def test_long_345s_looped_pure_a_negative_and_low_ratio_b_positive_controls() -> None:
    """Reproduce 345.6s looped pure A (0% B) negative control + 1% continuous B & 100ms 10% B positive controls."""
    if not FIXTURE_A_WAV.is_file() or not FIXTURE_B_WAV.is_file():
        pytest.skip("Local fixtures isolation_source_a.wav / isolation_source_b.wav not present")

    sr_a, pcm_a = read_wav_float32(FIXTURE_A_WAV)
    sr_b, pcm_b = read_wav_float32(FIXTURE_B_WAV)
    assert sr_a == SAMPLE_RATE and sr_b == SAMPLE_RATE

    pcm_a_loop = pcm_a[: int(round(47.2 * SAMPLE_RATE))]
    _, pcm_b_tone = wav_bytes_to_float32(mix_speech_and_tone(pcm_b, B_TONE_HZ, B_TONE_AMP, sr=SAMPLE_RATE))
    total_samples = int(round(345.6 * SAMPLE_RATE))

    controls = evaluate_b_beacon_windowed_controls(
        real_chunks_factory=lambda: iter_looped_pcm_chunks(pcm_a_loop, total_samples),
        pos_b_chunks_factory=lambda: iter_looped_pcm_chunks(pcm_b_tone, int(round(14.7 * SAMPLE_RATE))),
        pure_a_loop_unit=pcm_a_loop,
        b_tone_unit=pcm_b_tone,
        total_samples=total_samples,
        target_hz=B_TONE_HZ,
        sr=SAMPLE_RATE,
    )
    assert controls["all_controls_pass"] is True, controls["checks"]
    assert controls["checks"]["pure_a_loop_negative_no_alarm"] is True
    assert controls["checks"]["real_captured_no_alarm"] is True
    assert controls["checks"]["tab_b_positive_alarmed"] is True
    assert controls["checks"]["positive_relative_margin_ge_20db"] is True
    assert controls["checks"]["low_ratio_1pct_continuous_b_alarmed"] is True
    assert controls["checks"]["low_ratio_100ms_10pct_b_alarmed"] is True

    # Real leakage regression (100ms 10% B burst): real check MUST FAIL!
    burst_samples = int(round(0.100 * SAMPLE_RATE))
    leaked_controls = evaluate_b_beacon_windowed_controls(
        real_chunks_factory=lambda: iter_mixed_overlay_chunks(
            iter_looped_pcm_chunks(pcm_a_loop, total_samples),
            pcm_b_tone,
            burst_start_sample=int(round(200.0 * SAMPLE_RATE)),
            burst_samples=burst_samples,
            burst_gain=0.10,
        ),
        pos_b_chunks_factory=lambda: iter_looped_pcm_chunks(pcm_b_tone, int(round(14.7 * SAMPLE_RATE))),
        pure_a_loop_unit=pcm_a_loop,
        b_tone_unit=pcm_b_tone,
        total_samples=total_samples,
        target_hz=B_TONE_HZ,
        sr=SAMPLE_RATE,
    )
    assert leaked_controls["checks"]["real_captured_no_alarm"] is False
    assert leaked_controls["all_controls_pass"] is False

    # Real leakage regression (1% continuous B): real check MUST FAIL!
    cont_leaked_controls = evaluate_b_beacon_windowed_controls(
        real_chunks_factory=lambda: iter_mixed_overlay_chunks(
            iter_looped_pcm_chunks(pcm_a_loop, total_samples),
            pcm_b_tone,
            continuous_gain=0.01,
        ),
        pos_b_chunks_factory=lambda: iter_looped_pcm_chunks(pcm_b_tone, int(round(14.7 * SAMPLE_RATE))),
        pure_a_loop_unit=pcm_a_loop,
        b_tone_unit=pcm_b_tone,
        total_samples=total_samples,
        target_hz=B_TONE_HZ,
        sr=SAMPLE_RATE,
    )
    assert cont_leaked_controls["checks"]["real_captured_no_alarm"] is False
    assert cont_leaked_controls["all_controls_pass"] is False

    # Exact 345.6s pure A loop vs real B xcorr must stay < 0.08 with strictly valid lag
    a_345 = np.concatenate(list(iter_looped_pcm_chunks(pcm_a_loop, total_samples)))
    xcorr_ab = max_norm_xcorr(a_345, pcm_b, sr=SAMPLE_RATE, ds=8)
    assert xcorr_ab["peak_corr"] < 0.08
    assert -(len(pcm_b) / SAMPLE_RATE) <= xcorr_ab["best_lag_sec"] <= (total_samples / SAMPLE_RATE)


def test_windowed_beacon_1800s_streaming_duration_invariant() -> None:
    """Verify 1800s streaming chunked evaluation runs in bounded memory with zero false alarm on pure A."""
    if not FIXTURE_A_WAV.is_file():
        pytest.skip("Local fixture isolation_source_a.wav not present")
    _, pcm_a = read_wav_float32(FIXTURE_A_WAV)
    pcm_a_loop = pcm_a[: int(round(47.2 * SAMPLE_RATE))]
    total_1800s = int(round(1800.0 * SAMPLE_RATE))

    res = analyze_windowed_beacon_chunks(
        iter_looped_pcm_chunks(pcm_a_loop, total_1800s),
        target_hz=B_TONE_HZ,
        sr=SAMPLE_RATE,
    )
    assert res["alarmed"] is False
    assert res["duration_sec"] == 1800.0
    assert res["medium_window"]["window_count"] >= 890
    assert res["short_window"]["window_count"] >= 71900


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_windowed_beacon_rejects_non_finite_chunks(bad_val: float) -> None:
    chunk = np.zeros(int(5.0 * SAMPLE_RATE), dtype=np.float32)
    chunk[1234] = bad_val
    with pytest.raises(ValueError, match="non-finite"):
        analyze_windowed_beacon_chunks(iter([chunk]), target_hz=B_TONE_HZ, sr=SAMPLE_RATE)


def test_build_chrome_ignore_default_args_normal_background() -> None:
    default_ignored = build_chrome_ignore_default_args(normal_background=False)
    assert default_ignored == ["--mute-audio"]

    nb_ignored = build_chrome_ignore_default_args(normal_background=True)
    assert nb_ignored[0] == "--mute-audio"
    for flag in NORMAL_BACKGROUND_EXCLUDED_FLAGS:
        assert flag in nb_ignored
    assert len(nb_ignored) == 1 + len(NORMAL_BACKGROUND_EXCLUDED_FLAGS)


def test_parse_chrome_cmdline_audit_booleans_only_and_profile_scoped(tmp_path: Path) -> None:
    profile = str(tmp_path / "tingbiao_e15_profile_test")
    main_argv_clean = [
        "/opt/Google Chrome for Testing",
        f"--user-data-dir={profile}",
        "--headless=new",
        "--disable-audio-output",
        "--load-extension=/repo/chrome-extension",
    ]
    res_clean = parse_chrome_cmdline_audit(main_argv_clean, profile)
    assert all(isinstance(v, bool) for v in res_clean.values())
    assert res_clean["found_browser_process"] is True
    assert res_clean["matches_temp_profile"] is True
    assert res_clean["has_headless_new"] is True
    assert res_clean["has_disable_audio_output"] is True
    assert res_clean["has_mute_audio"] is False
    assert res_clean["has_disable_background_timer_throttling"] is False
    assert res_clean["has_disable_backgrounding_occluded_windows"] is False
    assert res_clean["has_disable_renderer_backgrounding"] is False

    # Main process with throttling flags present must be caught
    main_argv_throttled = main_argv_clean + list(NORMAL_BACKGROUND_EXCLUDED_FLAGS)
    res_throttled = parse_chrome_cmdline_audit(main_argv_throttled, profile)
    assert res_throttled["found_browser_process"] is True
    assert res_throttled["has_disable_background_timer_throttling"] is True
    assert res_throttled["has_disable_backgrounding_occluded_windows"] is True
    assert res_throttled["has_disable_renderer_backgrounding"] is True

    # Renderer child process (--type=renderer) must NOT be treated as main browser process
    renderer_argv = main_argv_clean + ["--type=renderer"]
    res_renderer = parse_chrome_cmdline_audit(renderer_argv, profile)
    assert res_renderer["found_browser_process"] is False
    assert res_renderer["matches_temp_profile"] is True

    # Unrelated user Chrome profile must NEVER match
    other_argv = [
        "/Applications/Google Chrome",
        "--user-data-dir=/Users/example/Library/Application Support/Google/Chrome",
        "--headless=new",
        "--disable-audio-output",
    ]
    res_other = parse_chrome_cmdline_audit(other_argv, profile)
    assert res_other["found_browser_process"] is False
    assert res_other["matches_temp_profile"] is False


def test_evaluate_normal_background_evidence_pre_capture_and_three_phases() -> None:
    good_sw = {
        "sw_available": True,
        "both_tabs_found": True,
        "same_window": True,
        "a_active": False,
        "b_active": True,
    }
    good_pre = {
        "tab_a_visibility": "hidden",
        "tab_a_hidden": True,
        "tab_b_visibility": "visible",
        "tab_b_hidden": False,
        "sw_tabs": good_sw,
    }
    good_live = [
        {"phase": "open", "tab_a_visibility": "hidden", "tab_b_visibility": "visible", "sw_tabs": good_sw, "tab_b_paused": False, "tab_b_rms": 0.12},
        {"phase": "closed", "tab_a_visibility": "hidden", "tab_b_visibility": "visible", "sw_tabs": good_sw, "tab_b_paused": False, "tab_b_rms": 0.15},
        {"phase": "reopened", "tab_a_visibility": "hidden", "tab_b_visibility": "visible", "sw_tabs": good_sw, "tab_b_paused": False, "tab_b_rms": 0.11},
    ]
    res_ok = evaluate_normal_background_evidence(good_pre, good_live)
    assert res_ok["pre_capture_baseline_ok"] is True
    assert res_ok["tabs_same_window_a_inactive_b_active_ok"] is True
    assert res_ok["tab_a_hidden_while_b_foreground_ok"] is True

    # If Chrome capture makes A report visible while A is still inactive in same window,
    # baseline & native tab checks stay true while visibility assertion fails cleanly for diagnosis.
    cap_vis_live = [{**s, "tab_a_visibility": "visible"} for s in good_live]
    res_cap = evaluate_normal_background_evidence(good_pre, cap_vis_live)
    assert res_cap["pre_capture_baseline_ok"] is True
    assert res_cap["tabs_same_window_a_inactive_b_active_ok"] is True
    assert res_cap["tab_a_hidden_while_b_foreground_ok"] is False
    # A rendered WebContents is not necessarily a selected tab. Accept only a
    # matched pre/post control with Chrome explicitly reporting the captured ID.
    base = {**good_pre, "sw_tabs": {**good_sw, "no_active_capture": True, "only_a_captured": False}}
    post = {**base, "tab_b_paused": False, "tab_b_rms": 0.1}
    captured = {**good_sw, "only_a_captured": True, "no_active_capture": False}
    trace = [{**s, "sw_tabs": captured} for s in cap_vis_live]
    def certified(samples, after=post):
        return evaluate_normal_background_evidence(base, samples, after)["inactive_captured_tab_control_ok"]
    assert certified(trace)
    assert not certified(trace[:2])
    assert not certified(trace, {})
    assert not certified(trace, {**post, "tab_a_visibility": "visible"})
    assert not certified(trace, {**post, "sw_tabs": captured})
    for key, val in (("a_active", True), ("b_active", False), ("same_window", False),
                     ("only_a_captured", False), ("no_active_capture", True)):
        assert not certified([trace[0], {**trace[1], "sw_tabs": {**captured, key: val}}, trace[2]])
    for key, val in (("tab_a_visibility", None), ("tab_b_visibility", "hidden"),
                     ("tab_b_paused", True), ("tab_b_rms", 0.0)):
        assert not certified([trace[0], {**trace[1], key: val}, trace[2]])

    # Different window must fail native tab check
    diff_win_sw = {**good_sw, "same_window": False}
    res_diff_win = evaluate_normal_background_evidence(good_pre, [{**s, "sw_tabs": diff_win_sw} for s in good_live])
    assert res_diff_win["tabs_same_window_a_inactive_b_active_ok"] is False

    # Pre-capture A visible must fail baseline check
    bad_pre = {**good_pre, "tab_a_visibility": "visible", "tab_a_hidden": False}
    assert evaluate_normal_background_evidence(bad_pre, good_live)["pre_capture_baseline_ok"] is False


def test_temp_playwright_driver_copy_disables_focus_emulation_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import playwright._impl._transport as pw_transport

    # Build a synthetic fake driver/package tree (never touches .venv)
    orig_pkg = tmp_path / "orig_driver" / "package"
    cr_page = orig_pkg / "lib" / "server" / "chromium" / "crPage.js"
    cr_page.parent.mkdir(parents=True, exist_ok=True)
    orig_cli = orig_pkg / "cli.js"
    orig_cli.write_text("// fake cli\n", encoding="utf-8")
    orig_crpage_text = f"    if (!isSettingStorageState) {{\n{PW_FOCUS_EMULATION_TARGET}\n    }}\n"
    cr_page.write_text(orig_crpage_text, encoding="utf-8")

    fake_node = "/fake/node"
    orig_fn = lambda: (fake_node, str(orig_cli))
    monkeypatch.setattr(pw_transport, "compute_driver_executable", orig_fn)

    # Disabled mode leaves compute_driver_executable untouched
    with temp_playwright_no_focus_emulation_driver(enabled=False) as info_off:
        assert info_off["active"] is False
        assert pw_transport.compute_driver_executable() == (fake_node, str(orig_cli))

    # Enabled mode patches ONLY a temp physical copy, redirects compute_driver_executable, and cleans up on exit
    temp_cli_seen: Path | None = None
    with temp_playwright_no_focus_emulation_driver(enabled=True) as info_on:
        assert info_on["active"] is True
        assert info_on["crpage_exact_match_count"] == 1
        assert info_on["temp_driver_isolated"] is True
        node_out, cli_out = pw_transport.compute_driver_executable()
        assert node_out == fake_node
        temp_cli_seen = Path(cli_out)
        assert temp_cli_seen != orig_cli
        assert temp_cli_seen.is_file()
        patched_cr = temp_cli_seen.parent / "lib" / "server" / "chromium" / "crPage.js"
        patched_text = patched_cr.read_text(encoding="utf-8")
        assert "this._client.send('Emulation.setFocusEmulationEnabled'" not in patched_text
        # Original file MUST be 100% untouched
        assert cr_page.read_text(encoding="utf-8") == orig_crpage_text

    # Restored & temp directory deleted on exit
    assert pw_transport.compute_driver_executable is orig_fn
    assert temp_cli_seen is not None and not temp_cli_seen.parent.exists()

    with pytest.raises(RuntimeError, match="interrupted QA"):
        with temp_playwright_no_focus_emulation_driver(enabled=True):
            interrupted_cli = Path(pw_transport.compute_driver_executable()[1])
            assert interrupted_cli.is_file()
            raise RuntimeError("interrupted QA")
    assert not interrupted_cli.parent.exists()
    assert pw_transport.compute_driver_executable is orig_fn
    assert cr_page.read_text(encoding="utf-8") == orig_crpage_text

    # Exact-once guard: 0 or 2 matches MUST fail explicitly
    zero_file = tmp_path / "zero_crPage.js"
    zero_file.write_text("function noop() {}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="expected 1 exact match"):
        patch_crpage_disable_focus_emulation(zero_file)

    dup_file = tmp_path / "dup_crPage.js"
    dup_file.write_text(orig_crpage_text + "\n" + orig_crpage_text, encoding="utf-8")
    with pytest.raises(RuntimeError, match="expected 1 exact match"):
        patch_crpage_disable_focus_emulation(dup_file)

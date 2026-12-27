/* 听标 · 直播听记 — Frontend Workbench Controller */
(() => {
  "use strict";

  const STATE_META = {
    idle: { label: "待命", symbol: "○" },
    connecting: { label: "连接中", symbol: "◌" },
    recording: { label: "收听中", symbol: "●" },
    reconnecting: { label: "断流重连中", symbol: "↻" },
    finalizing: { label: "收尾保存中", symbol: "◐" },
    completed: { label: "已完成", symbol: "✓" },
    recovered: { label: "已恢复", symbol: "✓" },
    failed: { label: "失败", symbol: "!" },
  };

  const NOTIF_STATUS_LABEL = {
    sent: "已发送",
    uncertain: "送达待确认",
    cooled_down: "冷却中",
    unconfigured: "未配置",
    pending: "待发送",
    retrying: "重试中",
    failed: "失败",
  };

  const PLAY_SPEEDS = [1.0, 1.25, 1.5, 2.0];
  const PRE_ROLL_SEC = 2.0;
  const HITS_PAGE_SIZE = 120;
  const NOTIFS_PAGE_SIZE = 100;
  const TIMELINE_MIN_SPARSE_GAP_PX = 16;
  const TIMELINE_DENSE_SLOT_PX = 34;
  const TIMELINE_MAX_CLUSTERS = 24;
  const TIMELINE_MIN_CLUSTERS = 6;
  const CLUSTER_DETAIL_PAGE_SIZE = 80;
  const TAB_SILENCE_WARN_MS = 10000;
  const TAB_NO_FRAME_STALE_MS = 2500;
  const TAB_SOUND_HOLD_MS = 1200;
  const TAB_SIGNAL_PEAK_MIN = 0.0008;
  const TAB_SIGNAL_RMS_MIN = 0.00025;
  const TAB_WS_MAX_BUFFERED_BYTES = 512 * 1024;

  const state = {
    health: null,
    live: null,
    extensionStatus: null,
    extStatusCheckedForSid: null,
    extStatusPendingSid: null,
    lastLiveSessionId: null,
    stoppingSession: false,
    mode: "bilibili", // "bilibili" | "tab"
    keywords: [],
    sessions: [],
    viewingSessionId: null,
    viewingDetail: null, // { session, segments, hits, notifications }
    sessionDetailReqSeq: 0,
    filterKeyword: "", // "" | "__hits_only__" | "<keyword_term>"
    hitsSubTab: "hits", // "hits" | "notifs"
    hitsSortOrder: "newest", // "newest" | "oldest" (display-only; never mutates detail.hits)
    hitsFilterTerm: "",
    hitsRenderLimit: HITS_PAGE_SIZE,
    renderedHitIds: new Set(),
    notifsRenderLimit: NOTIFS_PAGE_SIZE,
    timelineMode: "empty", // "empty" | "sparse" | "dense"
    timelineClusters: [],
    timelineLastWidth: 0,
    activeClusterIdx: null,
    clusterDetailLimit: CLUSTER_DETAIL_PAGE_SIZE,
    autoScroll: true,
    speedIdx: 0,
    editingKeywordId: null,
    pendingDeleteSessionId: null,
    cleanupRefreshTimer: null,
    lastModalTrigger: null,
    eventsWs: null,
    eventsReconnectTimer: null,
    eventsConnectedOnce: false,
    eventsDisconnected: false,
    // Desktop Chrome single-tab capture handles
    tabStarting: false,
    tabStream: null,
    tabAudioCtx: null,
    tabWorkletNode: null,
    tabWs: null,
    tabSessionId: null,
    tabStoppingByUser: false,
    tabBackpressureTriggered: false,
    tabMonitor: null,
    tabMonitorTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------
  // Utilities
  // ------------------------------------------------------------------
  function formatMs(ms, includeHours = false) {
    const totalSec = Math.max(0, Math.floor((ms || 0) / 1000));
    const h = Math.floor(totalSec / 3600);
    const m = Math.floor((totalSec % 3600) / 60);
    const s = totalSec % 60;
    const pad = (n) => String(n).padStart(2, "0");
    if (includeHours || h > 0) {
      return `${pad(h)}:${pad(m)}:${pad(s)}`;
    }
    return `${pad(m)}:${pad(s)}`;
  }

  function formatLocalTime(isoStr) {
    if (!isoStr) return "";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr);
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const hm = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
    const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const targetStart = new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
    const diffDays = Math.round((todayStart - targetStart) / 86400000);
    if (diffDays === 0) return `今天 ${hm}`;
    if (diffDays === 1) return `昨天 ${hm}`;
    if (d.getFullYear() === now.getFullYear()) {
      return `${d.getMonth() + 1}月${d.getDate()}日 ${hm}`;
    }
    return `${d.getFullYear()}年${d.getMonth() + 1}月${d.getDate()}日 ${hm}`;
  }

  function formatLocalFullTime(isoStr) {
    if (!isoStr) return "";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr);
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(
      d.getMinutes()
    )}:${pad(d.getSeconds())}`;
  }

  function formatBytes(bytes) {
    const b = Number(bytes || 0);
    if (b < 1024) return `${b} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
    return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  let toastTimer = null;
  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 3200);
  }

  async function apiFetch(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (!res.ok) {
      const err = new Error(data.detail || `请求失败 (${res.status})`);
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  function setPlayToggleUI(isPlaying) {
    const txt = $("txt-play-toggle");
    const iconPlay = $("icon-play");
    const iconPause = $("icon-pause");
    if (txt) txt.textContent = isPlaying ? "暂停" : "播放";
    if (iconPlay) iconPlay.classList.toggle("hidden", isPlaying);
    if (iconPause) iconPause.classList.toggle("hidden", !isPlaying);
  }

  function stopPlayback() {
    const audio = $("audio-el");
    if (!audio) return;
    try {
      if (!audio.paused) {
        audio.pause();
      }
    } catch {}
    setPlayToggleUI(false);
  }

  function syncCountBadges() {
    const kwCount = String(state.keywords.length);
    const hitCount = String((state.viewingDetail?.hits || []).length);
    const notifCount = String((state.viewingDetail?.notifications || []).length);
    const histCount = String(state.sessions.length);

    $("badge-kw-count").textContent = kwCount;
    $("badge-hit-count").textContent = hitCount;
    $("badge-hist-count").textContent = histCount;

    const subHits = $("badge-subtab-hits");
    const subNotifs = $("badge-subtab-notifs");
    if (subHits) subHits.textContent = hitCount;
    if (subNotifs) subNotifs.textContent = notifCount;

    const qKw = $("qbadge-kw-count");
    const qHit = $("qbadge-hit-count");
    const qHist = $("qbadge-hist-count");
    if (qKw) qKw.textContent = kwCount;
    if (qHit) qHit.textContent = hitCount;
    if (qHist) qHist.textContent = histCount;
  }

  // ------------------------------------------------------------------
  // Global Health, Engine, Storage & Feishu Indicators
  // ------------------------------------------------------------------
  async function loadExtensionStatus() {
    try {
      const data = await apiFetch("/api/extension/status");
      state.extensionStatus = data;
      return data;
    } catch {
      return null;
    }
  }

  function isCurrentLiveExtensionSession(live = state.live) {
    if (!live || !live.active || !live.session_id) return false;
    if (state.tabSessionId && live.session_id === state.tabSessionId) return false;
    return Boolean(
      state.extensionStatus &&
        state.extensionStatus.active_extension_session_id === live.session_id
    );
  }

  async function syncExtensionStatusForLive(live) {
    if (!live || !live.active || !live.session_id) {
      state.extStatusCheckedForSid = null;
      state.extStatusPendingSid = null;
      if (state.extensionStatus?.active_extension_session_id) {
        await loadExtensionStatus();
        renderLiveControls();
      }
      return;
    }
    if (live.source_type !== "tab_audio" || live.session_id === state.tabSessionId) {
      return;
    }
    if (state.extStatusCheckedForSid === live.session_id || state.extStatusPendingSid === live.session_id) {
      return;
    }
    const sid = live.session_id;
    const statusAtCheck = live.status;
    state.extStatusPendingSid = sid;
    renderLiveControls();
    const ext = await loadExtensionStatus();
    if (state.extStatusPendingSid === sid) {
      state.extStatusPendingSid = null;
    }
    if (ext && ext.active_extension_session_id === sid) {
      state.extStatusCheckedForSid = sid;
    } else if (statusAtCheck !== "connecting") {
      state.extStatusCheckedForSid = sid;
    }
    if (isCurrentLiveExtensionSession(state.live)) {
      const fb = $("tab-feedback");
      if (fb && !fb.classList.contains("err") && !fb.classList.contains("warn")) {
        fb.classList.add("hidden");
      }
    }
    renderLiveControls();
  }

  async function loadHealth() {
    const data = await apiFetch("/api/health");
    state.health = data;
    state.live = data.live;
    if (data.live?.active && data.live.source_type === "tab_audio" && data.live.session_id !== state.tabSessionId) {
      state.extStatusCheckedForSid = data.live.session_id;
      await loadExtensionStatus();
    } else if (!data.live?.active && state.extensionStatus?.active_extension_session_id) {
      state.extStatusCheckedForSid = null;
      await loadExtensionStatus();
    }
    renderTopStatus();
    renderLiveControls();
    renderFeishuBanner();
    return data;
  }

  function renderTopStatus() {
    const h = state.health;
    if (!h) return;

    // ASR Engine
    const engDot = $("dot-engine");
    const engTxt = $("txt-engine");
    if (h.asr.ready) {
      engDot.className = "chip-dot ok";
      engTxt.textContent = "本地识别已就绪";
      $("diag-engine").textContent = `就绪（${h.asr.model_name} · ${h.asr.variant || "cpu"}）`;
      $("diag-recovery-box").classList.add("hidden");
    } else {
      engDot.className = "chip-dot err";
      engTxt.textContent = "缺少识别模型";
      $("diag-engine").textContent = h.asr.error || "模型未加载";
      $("diag-recovery-box").classList.remove("hidden");
      showGlobalAlert(
        "本地语音识别模型尚未安装",
        h.asr.error || "请运行 ./scripts/install.sh 下载官方中文流式模型后重试。",
        true,
        true
      );
    }

    // Feishu status
    const fDot = $("dot-feishu");
    const fTxt = $("txt-feishu");
    if (h.feishu.configured) {
      fDot.className = "chip-dot ok";
      fTxt.textContent = h.feishu.has_secret ? "飞书：已配置（含签名）" : "飞书：已配置";
      $("cfg-feishu-state").textContent = h.feishu.has_secret ? "已配置（已启用签名校验）" : "已配置";
      $("cfg-feishu-masked").textContent = h.feishu.webhook_masked || "";
      $("row-clear-secret").classList.toggle("hidden", !h.feishu.has_secret);
    } else {
      fDot.className = "chip-dot warn";
      fTxt.textContent = "飞书：未配置";
      $("cfg-feishu-state").textContent = "未配置";
      $("cfg-feishu-masked").textContent = "";
      $("row-clear-secret").classList.add("hidden");
    }
    if ($("modal-settings").classList.contains("hidden")) {
      $("feishu-cooldown").value = String(h.feishu.cooldown_sec ?? 60);
    }

    // Storage
    const st = h.storage;
    $("txt-storage").textContent = st.privacy_cleanup_pending
      ? "存储清理中" : `本机存储 · ${formatBytes(st.total_bytes)}`;
    $("diag-pending-cleanup").classList.toggle("hidden", !st.privacy_cleanup_pending);
    clearTimeout(state.cleanupRefreshTimer);
    if (st.privacy_cleanup_pending) {
      state.cleanupRefreshTimer = setTimeout(() => loadHealth().catch(() => {}), 4000);
    }
    $("diag-data-dir").textContent = st.data_dir;
    $("diag-disk").textContent = `当前已用 ${formatBytes(st.total_bytes)}（其中录音 ${formatBytes(
      st.recording_bytes
    )}；16kHz 单声道 WAV 估算约 ${st.estimate_mb_per_hour} MB / 小时）`;

    if (h.recovered_sessions && h.recovered_sessions.length > 0 && !sessionStorage.getItem("tb_recovery_shown")) {
      sessionStorage.setItem("tb_recovery_shown", "1");
      showGlobalAlert(
        "已自动恢复上次中断的听记",
        `检测到 ${h.recovered_sessions.length} 条上次异常退出的记录，已修复录音并保留已落盘文字，可在「历史」中回听与导出。`,
        false,
        false
      );
    }
  }

  function showGlobalAlert(title, msg, isError = false, showRetry = false) {
    const box = $("global-alert");
    box.classList.toggle("is-error", isError);
    $("global-alert-title").textContent = title;
    $("global-alert-msg").textContent = msg;
    $("btn-global-retry").classList.toggle("hidden", !showRetry);
    box.classList.remove("hidden");
  }

  // ------------------------------------------------------------------
  // Source Mode Switching & Live Controls
  // ------------------------------------------------------------------
  function setMode(mode) {
    if (state.live && state.live.active) return;
    state.mode = mode;
    const isBili = mode === "bilibili";
    $("mode-bilibili").classList.toggle("active", isBili);
    $("mode-bilibili").setAttribute("aria-selected", String(isBili));
    $("mode-tab").classList.toggle("active", !isBili);
    $("mode-tab").setAttribute("aria-selected", String(!isBili));
    $("panel-bilibili").classList.toggle("hidden", !isBili);
    $("panel-tab").classList.toggle("hidden", isBili);
  }

  function renderAudioSignal() {
    const live = state.live || { active: false, audio_level: 0, audio_receiving: false };
    const active = Boolean(live.active);
    const fillEl = $("audio-meter-fill");
    const labelEl = $("audio-signal-label");
    const mon = state.tabMonitor;
    const useLocalTab = Boolean(
      mon && state.tabSessionId && (!live.session_id || live.session_id === state.tabSessionId)
    );

    if (useLocalTab) {
      const now = Date.now();
      const hasFreshFrame = mon.framesCount > 0 && now - mon.lastFrameAt < TAB_NO_FRAME_STALE_MS;
      const hasRecentSound = hasFreshFrame && mon.lastSoundAt > 0 && now - mon.lastSoundAt < TAB_SOUND_HOLD_MS;
      const pct = hasRecentSound ? Math.round((mon.lastLevel || 0) * 100) : 0;
      fillEl.style.width = `${pct}%`;
      if (!hasFreshFrame) {
        labelEl.textContent = mon.warningKind === "no_frames" ? "未收到音频帧" : "等待音频帧";
      } else if (hasRecentSound) {
        labelEl.textContent = "音频正常";
      } else {
        labelEl.textContent = mon.warningKind === "digital_silence" ? "持续数字静音" : "静音段";
      }
      return;
    }

    const pct = active && live.audio_receiving ? Math.round((live.audio_level || 0) * 100) : 0;
    fillEl.style.width = `${pct}%`;
    if (!active) {
      labelEl.textContent = "无信号";
    } else if (live.audio_receiving) {
      labelEl.textContent = pct > 6 ? "音频正常" : "静音段";
    } else {
      labelEl.textContent = "等待音频";
    }
  }

  function renderLiveControls() {
    const live = state.live || { active: false, status: "idle", duration_ms: 0, audio_level: 0 };
    const active = Boolean(live.active);

    // Never allow historical audio playback to keep playing when live listening is active
    if (active) {
      stopPlayback();
    }

    const meta = STATE_META[live.status] || STATE_META.idle;
    const badge = $("session-state-badge");
    badge.className = `state-badge state-${live.status}`;
    $("session-state-symbol").textContent = meta.symbol;
    $("session-state-text").textContent = meta.label;

    const displayDurationMs = active
      ? live.duration_ms
      : state.viewingDetail?.session?.duration_ms || 0;
    $("session-timer").textContent = formatMs(displayDurationMs, true);

    renderAudioSignal();

    const asrReady = Boolean(state.health?.asr?.ready);
    const isExtSession = isCurrentLiveExtensionSession(live);
    const isExtCheckPending = Boolean(
      active &&
        live.source_type === "tab_audio" &&
        live.session_id !== state.tabSessionId &&
        state.extStatusPendingSid === live.session_id
    );

    $("mode-bilibili").disabled = active || state.tabStarting;
    $("mode-tab").disabled = active || state.tabStarting;
    $("bili-input").disabled = active;
    $("btn-bili-resolve").disabled = active;
    $("btn-start-bili").classList.toggle("hidden", active);
    $("btn-start-bili").disabled = active || !asrReady;
    $("btn-stop-live").classList.toggle("hidden", !active);
    $("btn-stop-live").disabled = state.stoppingSession;

    $("tab-label-input").disabled = active || state.tabStarting;
    $("btn-start-tab").classList.toggle("hidden", active);
    $("btn-start-tab").disabled = active || state.tabStarting || !asrReady;
    $("btn-stop-tab").classList.toggle("hidden", !active);
    $("btn-stop-tab").disabled = state.stoppingSession;

    const shareNotice = $("tab-notice-share");
    const extNotice = $("tab-notice-extension");
    if (shareNotice) {
      shareNotice.classList.toggle("hidden", isExtSession || isExtCheckPending);
    }
    if (extNotice) {
      extNotice.classList.toggle("hidden", !isExtSession);
    }

    const statusBar = $("live-status-bar");
    const bgPill = $("live-bg-pill");
    if (active) {
      if (live.source_type === "tab_audio" && state.mode !== "tab") {
        state.mode = "tab";
        $("mode-bilibili").classList.remove("active");
        $("mode-bilibili").setAttribute("aria-selected", "false");
        $("mode-tab").classList.add("active");
        $("mode-tab").setAttribute("aria-selected", "true");
        $("panel-bilibili").classList.add("hidden");
        $("panel-tab").classList.remove("hidden");
      } else if (live.source_type === "bilibili" && state.mode !== "bilibili") {
        state.mode = "bilibili";
        $("mode-bilibili").classList.add("active");
        $("mode-bilibili").setAttribute("aria-selected", "true");
        $("mode-tab").classList.remove("active");
        $("mode-tab").setAttribute("aria-selected", "false");
        $("panel-bilibili").classList.remove("hidden");
        $("panel-tab").classList.add("hidden");
      }
      statusBar.classList.remove("hidden");
      $("live-status-source").textContent = live.source_label || "正在收听";
      $("live-status-msg").textContent = live.status_message || "";
      if (bgPill) {
        if (live.source_type === "bilibili") {
          bgPill.textContent = "后台静默收听中 · 关闭此页仍继续";
          bgPill.classList.remove("hidden");
        } else if (isExtSession) {
          bgPill.textContent = "Chrome 扩展收听中 · 可关工作台，保留来源页";
          bgPill.classList.remove("hidden");
        } else {
          bgPill.classList.add("hidden");
        }
      }
      const link = $("live-status-link");
      if (live.source_url) {
        link.href = live.source_url;
        link.classList.remove("hidden");
      } else {
        link.classList.add("hidden");
      }
    } else {
      statusBar.classList.add("hidden");
      if (bgPill) bgPill.classList.add("hidden");
    }
  }

  // ------------------------------------------------------------------
  // Bilibili Resolve & Start (Default Direct Silent Mode)
  // ------------------------------------------------------------------
  function showRoomFeedback(targetEl, type, html) {
    targetEl.className = `room-feedback ${type}`;
    targetEl.innerHTML = html;
    targetEl.classList.remove("hidden");
  }

  async function resolveBilibili() {
    const raw = $("bili-input").value.trim();
    const box = $("bili-room-card");
    if (!raw) {
      showRoomFeedback(box, "err", "请先粘贴 B 站公开直播间链接或输入数字房间号。");
      return;
    }
    $("btn-bili-resolve").disabled = true;
    $("btn-bili-resolve").textContent = "解析中…";
    try {
      const { room } = await apiFetch("/api/sources/bilibili/resolve", {
        method: "POST",
        body: JSON.stringify({ input: raw }),
      });
      const kind = room.playable ? "ok" : "warn";
      const anchor = room.uname ? ` · 主播：${escapeHtml(room.uname)}` : "";
      const area = room.area_name ? ` · ${escapeHtml(room.area_name)}` : "";
      showRoomFeedback(
        box,
        kind,
        `<div class="room-meta-line">
          <strong>${escapeHtml(room.title)}</strong>
          <span class="mono muted">房间 ${escapeHtml(room.room_id)}</span>
          <span class="muted">${anchor}${area}</span>
          <a class="ext-link" href="${escapeHtml(room.public_url)}" target="_blank" rel="noopener noreferrer">打开原页 ↗</a>
        </div>
        <div style="margin-top:4px;">状态：<strong>${escapeHtml(room.status_text)}</strong> — ${escapeHtml(room.next_step)}</div>`
      );
    } catch (err) {
      showRoomFeedback(
        box,
        "err",
        `${escapeHtml(err.message)}（已保留当前输入，方便修改后重试或切换「已购或登录直播」）`
      );
    } finally {
      $("btn-bili-resolve").disabled = Boolean(state.live?.active);
      $("btn-bili-resolve").textContent = "解析房间";
    }
  }

  async function startBilibili() {
    // Always stop existing historical playback before starting any new listening
    stopPlayback();

    const raw = $("bili-input").value.trim();
    const box = $("bili-room-card");
    if (!raw) {
      showRoomFeedback(box, "err", "请先输入 B 站直播间链接或房间号。");
      return;
    }
    const startBtn = $("btn-start-bili");
    const labelSpan = startBtn.querySelector("span");
    startBtn.disabled = true;
    if (labelSpan) labelSpan.textContent = "连接中…";
    try {
      const { session } = await apiFetch("/api/sessions/bilibili/start", {
        method: "POST",
        body: JSON.stringify({ input: raw }),
      });
      state.lastLiveSessionId = session.id;
      box.classList.add("hidden");
      showToast("已开始后台静默收听 B 站直播间");
      await loadSessionDetail(session.id);
      await loadSessions();
    } catch (err) {
      showRoomFeedback(box, "err", `${escapeHtml(err.message)}（已保留当前输入）`);
    } finally {
      if (labelSpan) labelSpan.textContent = "开始收听";
      renderLiveControls();
    }
  }

  // ------------------------------------------------------------------
  // Desktop Chrome Single-Tab Audio Capture (Purchased / Logged-in Streams)
  // ------------------------------------------------------------------
  function stopMediaStreamTracks(stream) {
    if (!stream) return;
    try {
      stream.getTracks().forEach((t) => {
        try {
          t.stop();
        } catch {}
      });
    } catch {}
  }

  function inspectPcmChunk(buffer) {
    const samples = new Float32Array(buffer);
    if (samples.length === 0) {
      return { peak: 0, rms: 0, audible: false, level: 0 };
    }
    let sumSq = 0;
    let peak = 0;
    for (let i = 0; i < samples.length; i++) {
      const v = samples[i];
      const av = v < 0 ? -v : v;
      if (av > peak) peak = av;
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / samples.length);
    const audible = peak >= TAB_SIGNAL_PEAK_MIN || rms >= TAB_SIGNAL_RMS_MIN;
    const level = audible ? Math.min(1, Math.max(0.12, Math.sqrt(rms) * 2.2)) : 0;
    return { peak, rms, audible, level };
  }

  function refreshAfterTabStop(sessionId) {
    setTimeout(() => {
      loadHealth().catch(() => {});
      loadSessions().catch(() => {});
      if (sessionId) {
        loadSessionDetail(sessionId, { preserveFilter: true }).catch(() => {});
      }
    }, 450);
  }

  function evaluateTabAudioMonitor() {
    const mon = state.tabMonitor;
    if (!mon || !state.tabWs || state.tabStoppingByUser) return;

    const now = Date.now();
    const fb = $("tab-feedback");
    const noFrameElapsed = now - (mon.lastFrameAt || mon.startedAt);
    const hasFreshFrame = mon.framesCount > 0 && now - mon.lastFrameAt < TAB_NO_FRAME_STALE_MS;

    if (!hasFreshFrame && noFrameElapsed >= TAB_SILENCE_WARN_MS) {
      if (mon.warningKind !== "no_frames") {
        mon.warningKind = "no_frames";
        showRoomFeedback(
          fb,
          "warn",
          "已共享标签页，但连续约 10 秒未收到任何音频帧。请检查：来源页是否正在播放、共享时是否勾选「共享标签页音频」、登录状态是否正常，以及播放器或浏览器是否限制采集。不会自动停录，恢复后自动解除；停止或断开可能恢复外放，结束前建议先暂停来源。"
        );
      }
    } else if (hasFreshFrame && mon.silentSince > 0 && now - mon.silentSince >= TAB_SILENCE_WARN_MS) {
      if (mon.warningKind !== "digital_silence") {
        mon.warningKind = "digital_silence";
        showRoomFeedback(
          fb,
          "warn",
          "已收到标签页音频，但连续约 10 秒没有声音（数字静音）。请检查：来源页是否正在播放或页面播放器被静音、是否勾选「共享标签页音频」、登录与权限是否有效、播放器是否限制采集。不会自动停录，恢复声音后自动解除；停止或断开可能恢复外放，结束前建议先暂停来源。"
        );
      }
    }

    renderAudioSignal();
  }

  function handleTabBackpressureStop(ws) {
    if (state.tabBackpressureTriggered || state.tabWs !== ws || state.tabStoppingByUser) return;
    state.tabBackpressureTriggered = true;
    const sid = state.tabSessionId;
    showRoomFeedback(
      $("tab-feedback"),
      "err",
      "音频上传通道出现背压积压，为避免丢掉中间音频帧导致录音与标记错位，已自动停止标签页共享并保存已录制内容（来源页可能恢复外放）。请稍后重新开始。"
    );
    showToast("音频上传出现背压，已停止共享并保存");
    cleanupTabCapture("音频通道出现背压，为防丢帧已停止并保存", { skipFlush: true }).then(() =>
      refreshAfterTabStop(sid)
    );
  }

  function onTabPcmFrame(buffer, ws) {
    const mon = state.tabMonitor;
    if (!mon || state.tabWs !== ws || state.tabStoppingByUser || state.tabBackpressureTriggered) return;
    if (ws.readyState !== WebSocket.OPEN) return;

    // Never silently drop intermediate PCM frames on WS backpressure: stop and save cleanly instead.
    if (ws.bufferedAmount >= TAB_WS_MAX_BUFFERED_BYTES) {
      handleTabBackpressureStop(ws);
      return;
    }

    const now = Date.now();
    const stats = inspectPcmChunk(buffer);
    mon.framesCount += 1;
    mon.lastFrameAt = now;

    if (stats.audible) {
      mon.lastSoundAt = now;
      mon.lastLevel = stats.level;
      mon.silentSince = 0;
      if (mon.warningKind !== null) {
        mon.warningKind = null;
        mon.hasConfirmedSound = true;
        showRoomFeedback(
          $("tab-feedback"),
          "ok",
          `已恢复检测到「${escapeHtml(mon.sourceLabel)}」正常声音（已确认静默播放），正在实时听记。保持来源页和工作台开启，不要在同一页换台或自动连播；结束前建议先暂停来源。`
        );
      } else if (!mon.hasConfirmedSound) {
        mon.hasConfirmedSound = true;
        showRoomFeedback(
          $("tab-feedback"),
          "ok",
          `已接入「${escapeHtml(mon.sourceLabel)}」单标签页音频（已确认静默播放，已收到正常声音），正在实时听记。保持来源页和工作台开启，不要在同一页换台或自动连播；停止或断开可能恢复外放，结束前建议先暂停来源。`
        );
      }
    } else {
      mon.lastLevel = 0;
      if (mon.silentSince === 0) {
        mon.silentSince = now;
      }
    }

    ws.send(buffer);
    evaluateTabAudioMonitor();
  }

  // Only the workbench that owns a live web share will end it on reload.
  function warnOnLeavingWebShare(event) {
    if (!state.tabStream?.active || state.tabStoppingByUser) return;
    event.preventDefault();
    event.returnValue = true;
  }

  async function startTabAudio() {
    // Always stop existing historical playback before starting any new listening
    stopPlayback();
    if (state.tabStarting) return;

    const fb = $("tab-feedback");
    fb.classList.add("hidden");

    if (state.live?.active) {
      showRoomFeedback(fb, "warn", "当前已有正在进行的收听会话，请先停止现有会话后再开始新的收听。");
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
      showRoomFeedback(fb, "err", "当前浏览器不支持标签页音频共享，请使用桌面版 Chrome 打开本页面。");
      return;
    }

    state.tabStarting = true;
    renderLiveControls();

    let stream = null;
    let audioCtx = null;
    let workletNode = null;
    let sourceNode = null;
    let zeroGain = null;
    let ws = null;

    const releaseLocalCapture = async () => {
      if (workletNode) {
        try {
          workletNode.port.onmessage = null;
          workletNode.port.postMessage({ type: "stop" });
          workletNode.disconnect();
        } catch {}
      }
      if (sourceNode) {
        try {
          sourceNode.disconnect();
        } catch {}
      }
      if (zeroGain) {
        try {
          zeroGain.disconnect();
        } catch {}
      }
      if (audioCtx) {
        try {
          await audioCtx.close();
        } catch {}
      }
      stopMediaStreamTracks(stream);
    };

    try {
      try {
        stream = await navigator.mediaDevices.getDisplayMedia({
          video: {
            displaySurface: "browser",
          },
          audio: {
            suppressLocalAudioPlayback: true,
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
          },
          preferCurrentTab: false,
          selfBrowserSurface: "exclude",
          systemAudio: "exclude",
          monitorTypeSurfaces: "exclude",
          surfaceSwitching: "exclude",
        });
      } catch (err) {
        const name = err?.name || "";
        if (name === "NotAllowedError" || name === "AbortError") {
          showRoomFeedback(fb, "warn", "已取消标签页选择。需要收听时可随时重新点击「选择标签页并开始」。");
        } else {
          showRoomFeedback(fb, "err", `无法打开浏览器标签页共享：${escapeHtml(err.message || name)}`);
        }
        return;
      }

      // Stop playback again in case user resumed while chooser was open
      stopPlayback();

      const videoTracks = stream.getVideoTracks();
      const audioTracks = stream.getAudioTracks();

      // Strict verification: MUST be a single browser tab (displaySurface === 'browser')
      const videoSettings =
        videoTracks[0] && typeof videoTracks[0].getSettings === "function"
          ? videoTracks[0].getSettings()
          : {};
      const displaySurface = videoSettings?.displaySurface;

      if (!videoTracks.length || displaySurface !== "browser") {
        stopMediaStreamTracks(stream);
        const surfaceLabel =
          displaySurface === "window"
            ? "应用窗口"
            : displaySurface === "monitor"
            ? "整个屏幕"
            : "非浏览器标签页来源";
        showRoomFeedback(
          fb,
          "err",
          `已拒绝「${surfaceLabel}」共享并停止共享：为防止串音，「已购或登录直播」仅允许选择桌面 Chrome 单个浏览器标签页。请重新点击并在弹窗顶部切换到「Chrome 标签页」后选择目标页。`
        );
        return;
      }

      // Strict verification: MUST have an audio track
      if (!audioTracks.length) {
        stopMediaStreamTracks(stream);
        showRoomFeedback(
          fb,
          "warn",
          "未检测到标签页音频轨道，已停止共享。请重新选择目标标签页，并确认勾选弹窗底部的「同时共享标签页音频」。"
        );
        return;
      }

      // Strict silence verification: NEVER silently record when suppressLocalAudioPlayback !== true
      const audioSettings =
        audioTracks[0] && typeof audioTracks[0].getSettings === "function"
          ? audioTracks[0].getSettings()
          : {};
      if (audioSettings?.suppressLocalAudioPlayback !== true) {
        stopMediaStreamTracks(stream);
        showRoomFeedback(
          fb,
          "err",
          "浏览器未确认已静默该标签页，已结束共享且未开始录音。请使用桌面版 Chrome 重新选择正在播放的单个标签页并勾选「共享标签页音频」（不会改动系统音量）。"
        );
        return;
      }

      // Never record or display video — disable video track cleanly while keeping share handle alive
      videoTracks.forEach((t) => {
        t.enabled = false;
      });

      const userLabel = $("tab-label-input").value.trim();
      const trackLabel = audioTracks[0].label ? `标签页 · ${audioTracks[0].label}` : "Chrome 标签页音频";
      const sourceLabel = userLabel || trackLabel;

      // Initialize AudioContext & AudioWorklet BEFORE creating a backend session
      const audioOnlyStream = new MediaStream(audioTracks);
      audioCtx = new AudioContext();
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      await audioCtx.audioWorklet.addModule("/static/pcm-worklet.js");
      sourceNode = audioCtx.createMediaStreamSource(audioOnlyStream);
      workletNode = new AudioWorkletNode(audioCtx, "tingbiao-pcm-processor");
      // Connect to a muted sink so Chrome keeps processing the audio graph without local echo
      zeroGain = audioCtx.createGain();
      zeroGain.gain.value = 0;

      // Request backend session (returns 409 if another workbench is already recording; never stop it)
      let session = null;
      try {
        const resp = await apiFetch("/api/sessions/tab/start", {
          method: "POST",
          body: JSON.stringify({ source_label: sourceLabel }),
        });
        session = resp.session;
      } catch (err) {
        await releaseLocalCapture();
        showRoomFeedback(fb, "err", escapeHtml(err.message));
        loadHealth().catch(() => {});
        return;
      }

      const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${wsProto}//${location.host}/ws/tab-audio?session_id=${encodeURIComponent(
        session.id
      )}&sample_rate=${audioCtx.sampleRate}&fmt=float32`;
      ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";

      await new Promise((resolve, reject) => {
        ws.onopen = () => resolve();
        ws.onerror = () => reject(new Error("音频上传通道连接失败"));
        ws.onclose = () => reject(new Error("音频上传通道已关闭"));
      });

      const startedAt = Date.now();
      state.tabStream = stream;
      window.addEventListener("beforeunload", warnOnLeavingWebShare);
      state.tabAudioCtx = audioCtx;
      state.tabWorkletNode = workletNode;
      state.tabWs = ws;
      state.tabSessionId = session.id;
      state.lastLiveSessionId = session.id;
      state.tabStoppingByUser = false;
      state.tabBackpressureTriggered = false;
      state.tabMonitor = {
        sessionId: session.id,
        sourceLabel,
        startedAt,
        framesCount: 0,
        lastFrameAt: 0,
        lastSoundAt: 0,
        silentSince: startedAt,
        lastLevel: 0,
        warningKind: null,
        hasConfirmedSound: false,
      };

      workletNode.port.onmessage = (ev) => onTabPcmFrame(ev.data, ws);
      sourceNode.connect(workletNode);
      workletNode.connect(zeroGain);
      zeroGain.connect(audioCtx.destination);

      clearInterval(state.tabMonitorTimer);
      state.tabMonitorTimer = setInterval(evaluateTabAudioMonitor, 1000);

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "backpressure") {
            showRoomFeedback(fb, "warn", "识别处理负载较高，正在自动调节缓冲，录音仍会完整保存。");
          } else if (msg.type === "error" && state.tabWs === ws && !state.tabStoppingByUser) {
            const errMsg = msg.data?.message || "音频上传发生异常";
            showRoomFeedback(
              fb,
              "err",
              `${escapeHtml(errMsg)}，已自动停止标签页共享并保存已录制内容（来源页可能恢复外放）。`
            );
            showToast("音频上传异常，已停止标签页共享");
            cleanupTabCapture(errMsg, { skipFlush: true }).then(() => refreshAfterTabStop(session.id));
          }
        } catch {}
      };

      // Audio WS disconnect MUST immediately stop sharing tracks and warn the user
      let wsDropHandled = false;
      const handleAudioWsDrop = (msgText) => {
        if (wsDropHandled || state.tabStoppingByUser || state.tabBackpressureTriggered) return;
        if (state.tabWs !== ws) return;
        wsDropHandled = true;
        showRoomFeedback(
          fb,
          "err",
          `${msgText}，已自动停止标签页共享并保存已录制内容（来源页可能恢复外放）。如需继续请重新点击「选择标签页并开始」。`
        );
        showToast("音频连接断开，已停止标签页共享");
        cleanupTabCapture("音频通道异常断开，已停止共享并保存", { skipFlush: true }).then(() =>
          refreshAfterTabStop(session.id)
        );
      };

      ws.onclose = () => handleAudioWsDrop("音频上传连接已断开");
      ws.onerror = () => handleAudioWsDrop("音频上传连接发生异常");

      const onTrackEnded = () => {
        if (!state.tabStoppingByUser && state.tabStream === stream) {
          showRoomFeedback(
            fb,
            "warn",
            "Chrome 标签页共享已中止（来源页可能恢复外放），正在收尾并保存已录制内容。"
          );
          cleanupTabCapture("标签页共享已中止，已保存已录内容", { skipFlush: true }).then(() =>
            refreshAfterTabStop(session.id)
          );
        }
      };
      audioTracks[0].addEventListener("ended", onTrackEnded, { once: true });
      if (videoTracks[0]) {
        videoTracks[0].addEventListener("ended", onTrackEnded, { once: true });
      }

      showRoomFeedback(
        fb,
        "ok",
        `已接入「${escapeHtml(sourceLabel)}」单标签页音频并已确认静默播放，等待音频到达。收听期间请保持来源页和工作台开启，不要在同一页换台或自动连播；停止或断开可能恢复外放，结束前建议先暂停来源。`
      );
      renderAudioSignal();

      showToast("已接入单标签页音频，开始实时听记");
      await loadSessionDetail(session.id);
      await loadSessions();
    } catch (err) {
      // NEVER call unconditional global /api/sessions/stop on startup failure!
      if (ws) {
        ws.onopen = null;
        ws.onclose = null;
        ws.onerror = null;
        ws.onmessage = null;
        if (ws.readyState === WebSocket.OPEN) {
          try {
            ws.send(JSON.stringify({ type: "stop", reason: "启动标签页采集失败，已取消" }));
          } catch {}
          try {
            ws.close();
          } catch {}
        }
      }
      if (stream && state.tabStream === stream) {
        await cleanupTabCapture("启动标签页采集失败，已取消", { skipFlush: true });
      } else {
        await releaseLocalCapture();
      }
      showRoomFeedback(fb, "err", `启动标签页音频采集失败：${escapeHtml(err.message)}`);
      loadHealth().catch(() => {});
    } finally {
      state.tabStarting = false;
      renderLiveControls();
    }
  }

  async function cleanupTabCapture(reason = "已手动停止并保存", { skipFlush = false, closeWs = true } = {}) {
    window.removeEventListener("beforeunload", warnOnLeavingWebShare);
    const ws = state.tabWs;
    const worklet = state.tabWorkletNode;
    const audioCtx = state.tabAudioCtx;
    const stream = state.tabStream;

    clearInterval(state.tabMonitorTimer);
    state.tabMonitorTimer = null;
    state.tabMonitor = null;
    state.tabWs = null;
    state.tabSessionId = null;
    state.tabWorkletNode = null;
    state.tabAudioCtx = null;
    state.tabStream = null;
    state.tabBackpressureTriggered = false;

    if (worklet) {
      const canFlush = !skipFlush && ws && ws.readyState === WebSocket.OPEN;
      if (canFlush) {
        worklet.port.onmessage = (ev) => {
          if (ws.readyState === WebSocket.OPEN && ws.bufferedAmount < TAB_WS_MAX_BUFFERED_BYTES) {
            ws.send(ev.data);
          }
        };
      } else {
        worklet.port.onmessage = null;
      }
      try {
        if (canFlush) {
          worklet.port.postMessage({ type: "flush" });
        }
        worklet.port.postMessage({ type: "stop" });
      } catch {}
      // Give worklet micro-window to post final <100ms tail chunk if WS is open
      if (canFlush) {
        await new Promise((r) => setTimeout(r, 30));
      }
      try {
        worklet.port.onmessage = null;
        worklet.disconnect();
      } catch {}
    }
    if (audioCtx) {
      try {
        await audioCtx.close();
      } catch {}
    }
    if (stream) {
      stopMediaStreamTracks(stream);
    }
    if (ws) {
      ws.onopen = null;
      ws.onclose = null;
      ws.onerror = null;
      ws.onmessage = null;
      if (closeWs && ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(JSON.stringify({ type: "stop", reason }));
        } catch {}
        try {
          ws.close();
        } catch {}
      }
    }
    renderAudioSignal();
    return closeWs ? null : ws;
  }

  async function stopActiveSession() {
    if (state.stoppingSession) return;
    // Synchronously capture the displayed active recording session_id before any await (R11).
    const targetSid =
      (state.live?.active && state.live.session_id) ||
      state.tabSessionId ||
      null;
    const wasExtensionSession = isCurrentLiveExtensionSession(state.live);
    const ownsLocalTabCapture = Boolean(
      targetSid &&
        state.tabSessionId === targetSid &&
        (state.tabWs || state.tabStream || state.tabAudioCtx || state.tabWorkletNode || state.tabMonitor)
    );

    if (!targetSid) {
      showToast("当前显示的收听会话已变化，正在刷新状态");
      state.extStatusCheckedForSid = null;
      await Promise.all([
        loadHealth().catch(() => {}),
        loadExtensionStatus().catch(() => {}),
        loadSessions().catch(() => {}),
      ]);
      return;
    }

    state.stoppingSession = true;
    renderLiveControls();

    let deferredWs = null;
    if (ownsLocalTabCapture) {
      state.tabStoppingByUser = true;
      deferredWs = await cleanupTabCapture("已手动停止并保存", { closeWs: false });
    }

    const closeDeferredWs = () => {
      if (!deferredWs) return;
      try {
        if (deferredWs.readyState === WebSocket.OPEN || deferredWs.readyState === WebSocket.CONNECTING) {
          deferredWs.close();
        }
      } catch {}
      deferredWs = null;
    };

    const handleSessionChanged = async (detailMsg) => {
      const msg = detailMsg
        ? `当前显示的收听会话已变化（${detailMsg}），未停止其他会话，已刷新最新状态。`
        : "当前显示的收听会话已结束或已切换，未停止其他会话，已刷新最新状态。";
      if (state.mode === "tab") {
        showRoomFeedback($("tab-feedback"), "warn", escapeHtml(msg));
      } else {
        showRoomFeedback($("bili-room-card"), "warn", escapeHtml(msg));
      }
      showToast("会话状态已变化，已刷新");
      state.extStatusCheckedForSid = null;
      await Promise.all([
        loadHealth().catch(() => {}),
        loadExtensionStatus().catch(() => {}),
        loadSessions().catch(() => {}),
      ]);
      if (state.live?.active && state.live.session_id) {
        state.lastLiveSessionId = state.live.session_id;
        await loadSessionDetail(state.live.session_id).catch(() => {});
      }
    };

    try {
      const stopUrl = `/api/sessions/stop?session_id=${encodeURIComponent(targetSid)}`;
      const res = await apiFetch(stopUrl, { method: "POST" });
      closeDeferredWs();

      if (!res || res.stopped === false) {
        await handleSessionChanged(res?.detail || res?.message);
        return;
      }

      const rawWarning = typeof res.warning === "string" ? res.warning.trim() : "";
      const hasDegradedStop = Boolean(
        rawWarning || res.tail_may_be_truncated === true || res.graceful_stop === false
      );

      if (hasDegradedStop) {
        const baseWarn =
          rawWarning ||
          "扩展未正常完成收尾，已保存此前落盘内容，最后约 0.8 秒尾段可能缺失。";
        let suffix = "";
        if (!baseWarn.includes("外放")) {
          suffix = baseWarn.includes("手动检查")
            ? "停止后来源页可能恢复外放（不会改动其他页面或系统音量）。"
            : "停止后来源页可能恢复外放，请手动检查来源页播放与静音状态（不会改动其他页面或系统音量）。";
        } else if (!baseWarn.includes("检查")) {
          suffix = "请手动检查来源页播放与静音状态（不会改动其他页面或系统音量）。";
        }
        const targetFb =
          wasExtensionSession || res.graceful_stop === false || state.mode === "tab"
            ? $("tab-feedback")
            : $("bili-room-card");
        showRoomFeedback(
          targetFb,
          "warn",
          suffix ? `${escapeHtml(baseWarn)} ${suffix}` : escapeHtml(baseWarn)
        );
        showToast("已停止收听（收尾有警告，请手动检查来源页）");
      } else if (wasExtensionSession || res.graceful_stop === true) {
        showRoomFeedback(
          $("tab-feedback"),
          "ok",
          "已停止 Chrome 扩展收听并保存本次听记。请本人检查目标来源标签页的播放与静音状态（不会改动其他页面或系统音量）。"
        );
        showToast("已停止收听并完成保存");
      } else if (ownsLocalTabCapture) {
        showRoomFeedback(
          $("tab-feedback"),
          "ok",
          "已停止标签页共享并保存本次听记（来源页可能恢复外放，请手动检查来源页播放与静音状态）。"
        );
        showToast("已停止收听并完成保存");
      } else {
        showToast("已停止收听并完成保存");
      }
      state.extStatusCheckedForSid = null;
      await Promise.all([
        loadHealth().catch(() => {}),
        loadExtensionStatus().catch(() => {}),
        loadSessions().catch(() => {}),
      ]);
      await loadSessionDetail(targetSid, { preserveFilter: true }).catch(() => {});
    } catch (err) {
      closeDeferredWs();
      if (err && err.status === 409) {
        await handleSessionChanged(err.message);
      } else {
        showToast(`停止失败：${err.message}`);
        await Promise.all([
          loadHealth().catch(() => {}),
          loadExtensionStatus().catch(() => {}),
        ]);
      }
    } finally {
      state.stoppingSession = false;
      renderLiveControls();
    }
  }

  // ------------------------------------------------------------------
  // Sessions, Transcript Rendering & Incremental DOM Updates
  // ------------------------------------------------------------------
  async function loadSessions() {
    const { sessions } = await apiFetch("/api/sessions");
    state.sessions = sessions;
    syncCountBadges();
    renderHistory();
  }

  async function loadSessionDetail(sessionId, { preserveFilter = false } = {}) {
    if (!sessionId) return null;
    const reqSeq = ++state.sessionDetailReqSeq;
    const detail = await apiFetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
    if (reqSeq !== state.sessionDetailReqSeq) {
      return null;
    }
    const sameSession = state.viewingSessionId === sessionId;
    state.viewingSessionId = sessionId;
    if (!preserveFilter || !sameSession) {
      state.filterKeyword = "";
      state.hitsFilterTerm = "";
      state.hitsRenderLimit = HITS_PAGE_SIZE;
      state.notifsRenderLimit = NOTIFS_PAGE_SIZE;
    }
    if (sameSession && state.viewingDetail && preserveFilter) {
      reconcileSessionDetail(detail);
    } else {
      state.viewingDetail = detail;
      renderAllSessionViews();
    }
    return detail;
  }

  async function loadSessionDetailSafe(sessionId, { preserveFilter = false, fromLiveEvent = false } = {}) {
    if (!sessionId) return false;
    const expectedSeq = state.sessionDetailReqSeq + 1;
    try {
      const detail = await loadSessionDetail(sessionId, { preserveFilter });
      return detail !== null;
    } catch (err) {
      // Ignore stale error if a newer session detail request has already started
      if (state.sessionDetailReqSeq > expectedSeq) {
        return false;
      }
      const isMissing = Boolean(err && (err.status === 404 || err.status === 400));
      if (isMissing) {
        await loadSessions().catch(() => {});
        if (state.viewingSessionId === sessionId) {
          state.viewingSessionId = null;
          state.viewingDetail = null;
          const fallbackSid =
            (state.live?.active && state.live.session_id && state.live.session_id !== sessionId
              ? state.live.session_id
              : null) ||
            state.sessions.find((s) => s.id !== sessionId)?.id ||
            null;
          if (fallbackSid) {
            await loadSessionDetail(fallbackSid).catch(() => {
              renderAllSessionViews();
            });
          } else {
            renderAllSessionViews();
          }
          showToast("该会话记录已不存在，已切换至最新可用记录");
        } else if (fromLiveEvent) {
          showToast("收到已失效会话的事件，已刷新列表");
        } else {
          showToast("该会话记录已不存在，已刷新历史列表");
        }
      } else {
        showToast(`加载会话详情失败：${err?.message || "请稍后重试"}`);
      }
      return false;
    }
  }

  function renderAllSessionViews() {
    renderInputBreaks();
    renderTranscript();
    renderHitsAndNotifs();
    renderPlayer();
    renderHistory();
    renderLiveControls();
    syncCountBadges();
  }

  function renderInputBreaks() {
    const box = $("input-breaks");
    const detail = state.viewingDetail;
    const items = detail?.input_breaks || [];
    const sid = detail?.session?.id || "";
    if (box.dataset.session !== sid) {
      box.open = false;
      box.dataset.session = sid;
    }
    box.classList.toggle("hidden", items.length === 0);
    $("input-breaks-summary").textContent = items.length ? `音频接收曾中断 ${items.length} 次，查看位置` : "";
    const labels = { resumed: "重新收到音频", reconnected: "直播流重连", ended: "收听结束时仍未恢复" };
    $("input-breaks-list").replaceChildren(...items.map(item => {
      const li = document.createElement("li");
      li.textContent = `${formatMs(item.audio_ms)}　${labels[item.reason] || "音频中断"}，等待约 ${(item.interval_ms / 1000).toFixed(1)} 秒`;
      return li;
    }));
  }

  function buildSpansBySegment(hits) {
    const map = new Map();
    for (const h of hits || []) {
      const spans =
        h.spans && h.spans.length
          ? h.spans
          : [{ segment_id: h.start_segment_id, raw_start: h.start_char_idx, raw_end: h.end_char_idx }];
      for (const sp of spans) {
        const sid = sp.segment_id;
        if (!map.has(sid)) map.set(sid, []);
        map.get(sid).push({
          start: sp.raw_start,
          end: sp.raw_end,
          hit: h,
        });
      }
    }
    return map;
  }

  function renderSegmentHighlightedText(text, segSpans) {
    if (!segSpans || segSpans.length === 0) {
      return escapeHtml(text);
    }
    const len = text.length;
    const charHit = new Array(len).fill(null);
    for (const sp of segSpans) {
      const s = Math.max(0, Math.min(len, sp.start));
      const e = Math.max(s, Math.min(len, sp.end));
      for (let i = s; i < e; i++) {
        if (!charHit[i] || (sp.hit.notify && !charHit[i].notify)) {
          charHit[i] = sp.hit;
        }
      }
    }

    let out = "";
    let i = 0;
    while (i < len) {
      const hit = charHit[i];
      let j = i + 1;
      while (j < len && charHit[j] === hit) j++;
      const slice = escapeHtml(text.slice(i, j));
      if (!hit) {
        out += slice;
      } else {
        const cls = hit.notify ? "hl-notify" : "hl-silent";
        const tag = hit.notify ? "标记并通知" : "仅标记";
        const title = `${hit.keyword_term}（${tag} · ${formatMs(hit.audio_ms)}）点击跳至此处回听`;
        out += `<mark class="${cls}" tabindex="0" role="button" data-seek-ms="${hit.audio_ms}" data-hit-id="${hit.id}" title="${escapeHtml(
          title
        )}">${slice}</mark>`;
      }
      i = j;
    }
    return out;
  }

  function segmentMatchesFilter(seg, segSpans) {
    if (!state.filterKeyword) return true;
    if (state.filterKeyword === "__hits_only__") return segSpans.length > 0;
    return segSpans.some((sp) => sp.hit.keyword_term === state.filterKeyword);
  }

  function createSegmentRowElement(seg, segSpans) {
    const row = document.createElement("div");
    row.className = "segment-row";
    row.dataset.segId = String(seg.id);
    row.dataset.startMs = String(seg.start_ms);

    const timeBtn = document.createElement("button");
    timeBtn.className = "seg-time";
    timeBtn.type = "button";
    timeBtn.dataset.seekMs = String(seg.start_ms);
    timeBtn.title = "点击从此处前约 2 秒开始回听";
    timeBtn.textContent = formatMs(seg.start_ms);

    const body = document.createElement("div");
    body.className = "seg-body";
    body.innerHTML = renderSegmentHighlightedText(seg.text, segSpans);

    row.appendChild(timeBtn);
    row.appendChild(body);
    return row;
  }

  function setTranscriptEmptyClass(isEmpty) {
    const card = $("transcript-card");
    if (card) card.classList.toggle("is-empty", isEmpty);
  }

  // O(1) partial update: NEVER rebuilds finalized segment DOM nodes in #transcript-list
  function updatePartialRow() {
    const detail = state.viewingDetail;
    const segments = detail?.segments || [];
    const isLiveViewing = Boolean(state.live?.active && state.viewingSessionId === state.live.session_id);
    const hasPartial = isLiveViewing && Boolean(state.live?.partial?.text);

    const emptyEl = $("empty-state");
    const listEl = $("transcript-list");
    const partialEl = $("partial-row");

    if (segments.length === 0 && !hasPartial && !isLiveViewing) {
      emptyEl.classList.remove("hidden");
      listEl.classList.add("hidden");
      partialEl.classList.add("hidden");
      setTranscriptEmptyClass(true);
      return;
    }

    emptyEl.classList.add("hidden");
    listEl.classList.remove("hidden");
    setTranscriptEmptyClass(false);

    if (hasPartial) {
      // Remove empty-mini hint if live listening was previously waiting for first speech
      const mini = listEl.querySelector(".empty-mini");
      if (mini) mini.remove();

      partialEl.classList.remove("hidden");
      $("partial-time").textContent = formatMs(state.live.partial.start_ms);
      $("partial-text").textContent = state.live.partial.text;
    } else {
      partialEl.classList.add("hidden");
    }

    if (state.autoScroll && isLiveViewing) {
      scrollTranscriptToBottom();
    }
  }

  // Incremental append when a new finalized segment arrives
  function appendLiveSegment(segment, newHits) {
    if (!state.viewingDetail) return;

    const segs = state.viewingDetail.segments;
    const hits = state.viewingDetail.hits;
    const alreadyExists = segs.some((s) => s.id === segment.id);
    if (!alreadyExists) {
      segs.push(segment);
    }

    const touchedSegIds = new Set([segment.id]);
    for (const h of newHits || []) {
      if (!hits.some((x) => x.id === h.id)) {
        hits.push(h);
      }
      const spans =
        h.spans && h.spans.length ? h.spans : [{ segment_id: h.start_segment_id }];
      for (const sp of spans) {
        touchedSegIds.add(sp.segment_id);
      }
    }

    $("transcript-count").textContent = `${segs.length} 段`;
    if (newHits && newHits.length > 0) {
      renderTranscriptFilters(hits);
    }

    const emptyEl = $("empty-state");
    const listEl = $("transcript-list");
    emptyEl.classList.add("hidden");
    listEl.classList.remove("hidden");
    setTranscriptEmptyClass(false);

    const mini = listEl.querySelector(".empty-mini");
    if (mini) mini.remove();

    const spansBySeg = buildSpansBySegment(hits);

    // Update any earlier segment whose highlights changed (e.g., cross-segment keyword hit)
    for (const sid of touchedSegIds) {
      if (sid === segment.id) continue;
      const existingRow = listEl.querySelector(`.segment-row[data-seg-id="${sid}"]`);
      const segObj = segs.find((s) => s.id === sid);
      if (!segObj) continue;
      const segSpans = spansBySeg.get(sid) || [];
      if (existingRow) {
        const bodyEl = existingRow.querySelector(".seg-body");
        if (bodyEl) bodyEl.innerHTML = renderSegmentHighlightedText(segObj.text, segSpans);
      } else if (segmentMatchesFilter(segObj, segSpans)) {
        // Rare case: filter active and earlier segment now matches via cross-segment hit
        renderTranscript();
        return;
      }
    }

    // Append the newly finalized segment row without rebuilding existing rows
    const newSegSpans = spansBySeg.get(segment.id) || [];
    if (segmentMatchesFilter(segment, newSegSpans)) {
      const existingNew = listEl.querySelector(`.segment-row[data-seg-id="${segment.id}"]`);
      if (existingNew) {
        const bodyEl = existingNew.querySelector(".seg-body");
        if (bodyEl) bodyEl.innerHTML = renderSegmentHighlightedText(segment.text, newSegSpans);
      } else {
        listEl.appendChild(createSegmentRowElement(segment, newSegSpans));
      }
    }

    updatePartialRow();
  }

  // Reconcile full session detail after WS reconnect without tearing down unaffected segment DOM
  function reconcileSessionDetail(detail) {
    const prevHits = state.viewingDetail?.hits || [];
    const prevHitIds = new Set(prevHits.map((h) => h.id));
    state.viewingDetail = detail;
    renderInputBreaks();

    const segs = detail.segments || [];
    const hits = detail.hits || [];
    const spansBySeg = buildSpansBySegment(hits);

    const listEl = $("transcript-list");
    const isLiveViewing = Boolean(state.live?.active && state.viewingSessionId === state.live.session_id);

    $("transcript-count").textContent = `${segs.length} 段`;
    renderTranscriptFilters(hits);

    // If list currently has no rendered rows or filter changed structure, do a clean render
    const existingRows = listEl.querySelectorAll(".segment-row");
    if (existingRows.length === 0 || state.filterKeyword) {
      renderTranscript();
    } else {
      const emptyEl = $("empty-state");
      emptyEl.classList.add("hidden");
      listEl.classList.remove("hidden");
      setTranscriptEmptyClass(false);
      const mini = listEl.querySelector(".empty-mini");
      if (mini) mini.remove();

      const newlyHitSegIds = new Set();
      for (const h of hits) {
        if (!prevHitIds.has(h.id)) {
          const spans = h.spans && h.spans.length ? h.spans : [{ segment_id: h.start_segment_id }];
          spans.forEach((sp) => newlyHitSegIds.add(sp.segment_id));
        }
      }

      const existingIds = new Set(Array.from(existingRows).map((el) => Number(el.dataset.segId)));
      const fragment = document.createDocumentFragment();
      for (const seg of segs) {
        const segSpans = spansBySeg.get(seg.id) || [];
        if (existingIds.has(seg.id)) {
          if (newlyHitSegIds.has(seg.id)) {
            const row = listEl.querySelector(`.segment-row[data-seg-id="${seg.id}"]`);
            const bodyEl = row?.querySelector(".seg-body");
            if (bodyEl) bodyEl.innerHTML = renderSegmentHighlightedText(seg.text, segSpans);
          }
        } else {
          fragment.appendChild(createSegmentRowElement(seg, segSpans));
        }
      }
      if (fragment.childNodes.length > 0) {
        listEl.appendChild(fragment);
      }
      updatePartialRow();
    }

    const newlyAddedHits = hits.filter((h) => !prevHitIds.has(h.id));
    if (state.renderedHitIds.size > 0 && prevHits.length > 0) {
      if (newlyAddedHits.length > 0) {
        appendLiveHits(newlyAddedHits);
      } else {
        syncHitsFilterOptions(hits);
        updateHitsListMetaAndControls(getFilteredOrderedHits(hits).length, hits.length);
      }
      renderNotifsList({ preserveScroll: true });
    } else {
      renderHitsAndNotifs();
    }
    renderPlayer();
    renderHistory();
    renderLiveControls();
    syncCountBadges();

    if (state.autoScroll && isLiveViewing) {
      scrollTranscriptToBottom();
    }
  }

  function renderTranscript() {
    const detail = state.viewingDetail;
    const segments = detail?.segments || [];
    const hits = detail?.hits || [];
    const isLiveViewing = Boolean(state.live?.active && state.viewingSessionId === state.live.session_id);
    const hasPartial = isLiveViewing && Boolean(state.live?.partial?.text);

    $("transcript-count").textContent = `${segments.length} 段`;
    renderTranscriptFilters(hits);

    const emptyEl = $("empty-state");
    const listEl = $("transcript-list");
    const partialEl = $("partial-row");

    if (segments.length === 0 && !hasPartial && !isLiveViewing) {
      emptyEl.classList.remove("hidden");
      listEl.classList.add("hidden");
      partialEl.classList.add("hidden");
      setTranscriptEmptyClass(true);
      return;
    }

    emptyEl.classList.add("hidden");
    listEl.classList.remove("hidden");
    setTranscriptEmptyClass(false);

    const spansBySeg = buildSpansBySegment(hits);

    const filteredSegs = segments.filter((seg) => {
      const segSpans = spansBySeg.get(seg.id) || [];
      return segmentMatchesFilter(seg, segSpans);
    });

    listEl.innerHTML = "";
    if (filteredSegs.length === 0 && !hasPartial) {
      listEl.innerHTML = `<div class="empty-mini">${
        isLiveViewing ? "正在静默收听，出现清晰语音后将实时显示中文转写…" : "当前筛选条件下暂无匹配段落。"
      }</div>`;
    } else {
      const fragment = document.createDocumentFragment();
      for (const seg of filteredSegs) {
        const segSpans = spansBySeg.get(seg.id) || [];
        fragment.appendChild(createSegmentRowElement(seg, segSpans));
      }
      listEl.appendChild(fragment);
    }

    updatePartialRow();
  }

  function renderTranscriptFilters(hits) {
    const bar = $("transcript-filter-bar");
    if (!hits || hits.length === 0) {
      bar.innerHTML = "";
      return;
    }
    const counts = new Map();
    for (const h of hits) {
      counts.set(h.keyword_term, (counts.get(h.keyword_term) || 0) + 1);
    }
    const chips = [
      { value: "", label: "全部" },
      { value: "__hits_only__", label: `仅命中 (${hits.length})` },
      ...Array.from(counts.entries()).map(([term, cnt]) => ({ value: term, label: `${term} (${cnt})` })),
    ];
    bar.innerHTML = chips
      .map(
        (c) =>
          `<button type="button" class="filter-chip ${
            state.filterKeyword === c.value ? "active" : ""
          }" data-filter="${escapeHtml(c.value)}">${escapeHtml(c.label)}</button>`
      )
      .join("");
  }

  function scrollTranscriptToBottom() {
    const vp = $("transcript-viewport");
    vp.scrollTop = vp.scrollHeight;
    $("btn-jump-latest").classList.add("hidden");
  }

  // ------------------------------------------------------------------
  // Audio Player & Timeline Marker Bar
  // ------------------------------------------------------------------
  function renderPlayer() {
    const card = $("player-card");
    const detail = state.viewingDetail;
    const session = detail?.session;
    const isLive = Boolean(state.live?.active && session && state.live.session_id === session.id);

    if (!session || isLive || !session.audio_exists) {
      stopPlayback();
      closeTimelineClusterPanel({ restoreFocus: false });
      card.classList.add("hidden");
      return;
    }

    card.classList.remove("hidden");
    $("player-session-title").textContent = session.source_label;
    const stLabel = STATE_META[session.status]?.label || session.status;
    const friendlyTime = formatLocalTime(session.started_at);
    const fullTime = formatLocalFullTime(session.started_at);
    const subEl = $("player-session-sub");
    subEl.textContent = `${friendlyTime} · ${stLabel} · 录音 ${formatMs(session.duration_ms)} · ${detail.hits.length} 处命中`;
    subEl.title = fullTime;

    const audio = $("audio-el");
    const srcUrl = `/api/sessions/${encodeURIComponent(session.id)}/audio`;
    if (audio.dataset.sessionId !== session.id) {
      stopPlayback();
      closeTimelineClusterPanel({ restoreFocus: false });
      audio.dataset.sessionId = session.id;
      audio.src = srcUrl;
      audio.playbackRate = PLAY_SPEEDS[state.speedIdx];
      setPlayToggleUI(false);
      $("player-cur-time").textContent = "00:00";
    }
    $("player-dur-time").textContent = formatMs(session.duration_ms);
    renderTimelineMarkers(detail.hits, session.duration_ms);
  }

  function getTimelineTrackWidth() {
    const track = $("timeline-track");
    if (!track) return 640;
    const w = track.clientWidth || track.getBoundingClientRect().width;
    return w > 40 ? w : 640;
  }

  function buildTimelineLayout(hits, durationMs, trackWidth) {
    const list = hits || [];
    if (list.length === 0) {
      return { mode: "empty", items: [], clusters: [] };
    }
    const w = Math.max(200, Math.round(trackWidth || 640));
    const total = Math.max(1, durationMs || 1);
    const maxSparse = Math.max(6, Math.min(TIMELINE_MAX_CLUSTERS, Math.floor(w / TIMELINE_MIN_SPARSE_GAP_PX)));

    if (list.length <= maxSparse) {
      const xs = list
        .map((h) => Math.max(0.005, Math.min(0.995, (h.audio_ms || 0) / total)) * w)
        .sort((a, b) => a - b);
      let collides = false;
      for (let i = 1; i < xs.length; i++) {
        if (xs[i] - xs[i - 1] < TIMELINE_MIN_SPARSE_GAP_PX) {
          collides = true;
          break;
        }
      }
      if (!collides) {
        return { mode: "sparse", items: list, clusters: [] };
      }
    }

    const bucketCount = Math.max(
      TIMELINE_MIN_CLUSTERS,
      Math.min(TIMELINE_MAX_CLUSTERS, Math.floor(w / TIMELINE_DENSE_SLOT_PX))
    );
    const buckets = Array.from({ length: bucketCount }, () => []);
    for (const h of list) {
      const ratio = Math.max(0, Math.min(0.999999, (h.audio_ms || 0) / total));
      const bi = Math.min(bucketCount - 1, Math.floor(ratio * bucketCount));
      buckets[bi].push(h);
    }

    const clusters = [];
    let maxCount = 1;
    for (let bi = 0; bi < bucketCount; bi++) {
      const bh = buckets[bi];
      if (!bh.length) continue;
      if (bh.length > maxCount) maxCount = bh.length;
      clusters.push({
        bucketIdx: bi,
        leftPct: (bi / bucketCount) * 100,
        widthPct: (1 / bucketCount) * 100,
        hits: bh,
        count: bh.length,
        hasNotify: bh.some((x) => x.notify),
        startMs: bh[0].audio_ms,
        endMs: bh[bh.length - 1].audio_ms,
        rangeStartMs: Math.round((bi / bucketCount) * total),
        rangeEndMs: Math.round(((bi + 1) / bucketCount) * total),
      });
    }
    for (const c of clusters) {
      c.density = Math.max(0.22, c.count / maxCount);
    }
    return { mode: "dense", bucketCount, items: [], clusters };
  }

  function closeTimelineClusterPanel({ restoreFocus = false } = {}) {
    const panel = $("timeline-cluster-panel");
    const wasOpen = Boolean(panel && !panel.classList.contains("hidden"));
    const prevIdx = state.activeClusterIdx;
    state.activeClusterIdx = null;
    if (panel) panel.classList.add("hidden");
    const container = $("timeline-markers");
    if (container) {
      container.querySelectorAll(".timeline-cluster").forEach((btn) => {
        btn.classList.remove("is-selected");
        btn.setAttribute("aria-expanded", "false");
      });
      if (restoreFocus && wasOpen && prevIdx !== null) {
        const trigger = container.querySelector(`.timeline-cluster[data-cluster-idx="${prevIdx}"]`);
        if (trigger) trigger.focus();
      }
    }
  }

  function renderClusterDetailList(cluster) {
    const listEl = $("cluster-panel-list");
    const moreWrap = $("cluster-panel-more-wrap");
    const moreBtn = $("btn-cluster-load-more");
    if (!listEl || !cluster) return;

    const total = cluster.hits.length;
    const limit = Math.min(total, Math.max(CLUSTER_DETAIL_PAGE_SIZE, state.clusterDetailLimit));
    const frag = document.createDocumentFragment();
    for (let i = 0; i < limit; i++) {
      const h = cluster.hits[i];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cluster-hit-item";
      btn.dataset.seekMs = String(h.audio_ms);
      btn.dataset.segId = String(h.start_segment_id);
      btn.dataset.hitId = String(h.id);
      const modeCls = h.notify ? "notify" : "silent";
      const modeTxt = h.notify ? "通知" : "仅标";
      btn.innerHTML = `<div class="cluster-hit-top">
        <span class="kw-mode-tag ${modeCls}">${escapeHtml(h.keyword_term)} · ${modeTxt}</span>
        <span class="mono muted">${formatMs(h.audio_ms)}</span>
      </div>
      <div class="cluster-hit-snippet">${escapeHtml(h.snippet)}</div>`;
      frag.appendChild(btn);
    }
    listEl.innerHTML = "";
    listEl.appendChild(frag);

    const remaining = Math.max(0, total - limit);
    if (moreWrap && moreBtn) {
      if (remaining > 0) {
        moreBtn.textContent = `加载该时段更多命中（剩余 ${remaining} 条）`;
        moreWrap.classList.remove("hidden");
      } else {
        moreWrap.classList.add("hidden");
      }
    }
  }

  function openTimelineClusterPanel(clusterIdx) {
    const cluster = state.timelineClusters[clusterIdx];
    const panel = $("timeline-cluster-panel");
    if (!cluster || !panel) return;

    if (state.activeClusterIdx === clusterIdx && !panel.classList.contains("hidden")) {
      closeTimelineClusterPanel({ restoreFocus: false });
      return;
    }

    state.activeClusterIdx = clusterIdx;
    state.clusterDetailLimit = CLUSTER_DETAIL_PAGE_SIZE;

    const container = $("timeline-markers");
    if (container) {
      container.querySelectorAll(".timeline-cluster").forEach((btn) => {
        const isSel = Number(btn.dataset.clusterIdx) === clusterIdx;
        btn.classList.toggle("is-selected", isSel);
        btn.setAttribute("aria-expanded", String(isSel));
      });
    }

    const useHours = (state.viewingDetail?.session?.duration_ms || 0) >= 3600000;
    const rangeText = `${formatMs(cluster.rangeStartMs, useHours)} – ${formatMs(cluster.rangeEndMs, useHours)}`;
    $("cluster-panel-range").textContent = rangeText;
    $("cluster-panel-summary").textContent = state.live?.active
      ? `共 ${cluster.count} 处命中（收听中仅定位原文，不自动播音）`
      : `共 ${cluster.count} 处命中（点任一项回退约 2 秒定位并回听）`;

    const kwCounts = new Map();
    for (const h of cluster.hits) {
      kwCounts.set(h.keyword_term, (kwCounts.get(h.keyword_term) || 0) + 1);
    }
    $("cluster-panel-keywords").innerHTML = Array.from(kwCounts.entries())
      .map(
        ([term, cnt]) =>
          `<span class="cluster-kw-pill">${escapeHtml(term)} ×${cnt}</span>`
      )
      .join("");

    renderClusterDetailList(cluster);
    panel.classList.remove("hidden");
  }

  function renderTimelineMarkers(hits, durationMs) {
    const container = $("timeline-markers");
    const stage = $("timeline-stage");
    const legendText = $("timeline-legend-text");
    if (!container) return;

    const total = Math.max(1, durationMs || 1);
    const trackWidth = getTimelineTrackWidth();
    state.timelineLastWidth = trackWidth;
    const layout = buildTimelineLayout(hits, total, trackWidth);
    state.timelineMode = layout.mode;
    state.timelineClusters = layout.clusters || [];

    const isDense = layout.mode === "dense";
    if (stage) stage.classList.toggle("is-dense", isDense);

    if (!isDense) {
      closeTimelineClusterPanel({ restoreFocus: false });
      if (legendText) {
        legendText.textContent = "进度条标记（点单点回退约 2 秒起播；点空白轨道仅定位）";
      }
      container.innerHTML = layout.items
        .map((h) => {
          const pct = Math.max(0.5, Math.min(99.5, (h.audio_ms / total) * 100));
          const cls = h.notify ? "timeline-pin is-notify" : "timeline-pin";
          const label = `${h.keyword_term} (${formatMs(h.audio_ms)}) ${h.snippet}`;
          return `<button type="button" class="${cls}" style="left:${pct.toFixed(
            3
          )}%" data-seek-ms="${h.audio_ms}" data-seg-id="${h.start_segment_id}" title="${escapeHtml(
            label
          )}" aria-label="${escapeHtml(label)}"></button>`;
        })
        .join("");
      return;
    }

    if (legendText) {
      legendText.textContent = `共 ${(hits || []).length} 处命中已按当前宽度聚合为 ${layout.clusters.length} 组：点上方色块展开时段明细（不自动播音），点下方轨道定位。`;
    }

    const useHours = total >= 3600000;
    const frag = document.createDocumentFragment();
    layout.clusters.forEach((c, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = c.hasNotify ? "timeline-cluster is-notify" : "timeline-cluster";
      btn.style.left = `calc(${c.leftPct.toFixed(4)}% + 1.5px)`;
      btn.style.width = `calc(${c.widthPct.toFixed(4)}% - 3px)`;
      btn.dataset.clusterIdx = String(idx);
      btn.dataset.startMs = String(c.startMs);
      btn.dataset.endMs = String(c.endMs);
      btn.dataset.hitCount = String(c.count);
      btn.setAttribute("aria-expanded", "false");
      btn.setAttribute("aria-controls", "timeline-cluster-panel");
      const rangeStr = `${formatMs(c.rangeStartMs, useHours)}–${formatMs(c.rangeEndMs, useHours)}`;
      const label = `${rangeStr} 共 ${c.count} 处命中，点击展开时段明细（不自动播音）`;
      btn.title = label;
      btn.setAttribute("aria-label", label);

      const fill = document.createElement("span");
      fill.className = "timeline-cluster-fill";
      fill.style.height = `${Math.round(c.density * 100)}%`;

      const countSpan = document.createElement("span");
      countSpan.className = "timeline-cluster-count";
      countSpan.textContent = c.count > 999 ? "999+" : String(c.count);

      btn.appendChild(fill);
      btn.appendChild(countSpan);
      frag.appendChild(btn);
    });
    container.innerHTML = "";
    container.appendChild(frag);
    closeTimelineClusterPanel({ restoreFocus: false });
  }

  function seekToAudioMs(audioMs, { autoPlay = true, preRoll = PRE_ROLL_SEC } = {}) {
    const detail = state.viewingDetail;
    const session = detail?.session;
    if (!session) return;
    if (state.live?.active) {
      showToast("正在收听中，暂不自动播音；停止并保存后即可点词回听原声。");
      return;
    }
    if (!session.audio_exists) {
      showToast("该记录暂无可播放的录音文件");
      return;
    }
    const audio = $("audio-el");
    const targetSec = Math.max(0, audioMs / 1000 - preRoll);
    const applySeek = () => {
      const maxDur = Number.isFinite(audio.duration) ? audio.duration : session.duration_ms / 1000;
      audio.currentTime = Math.max(0, Math.min(maxDur || targetSec, targetSec));
      updatePlayerProgressUI();
      if (autoPlay) {
        audio.play().catch(() => {});
      }
    };
    if (audio.readyState >= 1) {
      applySeek();
    } else {
      audio.addEventListener("loadedmetadata", applySeek, { once: true });
      audio.load();
    }
  }

  function updatePlayerProgressUI() {
    const audio = $("audio-el");
    const durSec =
      Number.isFinite(audio.duration) && audio.duration > 0
        ? audio.duration
        : (state.viewingDetail?.session?.duration_ms || 0) / 1000;
    const curSec = audio.currentTime || 0;
    const pct = durSec > 0 ? Math.max(0, Math.min(100, (curSec / durSec) * 100)) : 0;
    $("timeline-progress").style.width = `${pct}%`;
    $("timeline-playhead").style.left = `${pct}%`;
    $("timeline-track").setAttribute("aria-valuenow", String(Math.round(pct)));
    $("player-cur-time").textContent = formatMs(curSec * 1000);
    if (durSec > 0) {
      $("player-dur-time").textContent = formatMs(durSec * 1000);
    }
  }

  // Strictly scroll ONLY inside #transcript-viewport so page title & player progress bar stay in view
  function scrollSegmentRowIntoViewport(row) {
    const vp = $("transcript-viewport");
    if (!vp || !row) return;
    const vpRect = vp.getBoundingClientRect();
    const rowRect = row.getBoundingClientRect();
    const targetTop =
      vp.scrollTop + (rowRect.top - vpRect.top) - Math.max(0, (vp.clientHeight - rowRect.height) / 2);
    const maxScroll = Math.max(0, vp.scrollHeight - vp.clientHeight);
    vp.scrollTo({
      top: Math.max(0, Math.min(maxScroll, targetTop)),
      behavior: "smooth",
    });
  }

  function highlightSegmentRow(segId) {
    const row = document.querySelector(`#transcript-list .segment-row[data-seg-id="${segId}"]`);
    if (!row) return;
    scrollSegmentRowIntoViewport(row);
    row.classList.remove("is-flash");
    void row.offsetWidth;
    row.classList.add("is-flash");
  }

  // ------------------------------------------------------------------
  // Keywords CRUD Panel
  // ------------------------------------------------------------------
  async function loadKeywords() {
    const { keywords } = await apiFetch("/api/keywords");
    state.keywords = keywords;
    syncCountBadges();
    renderKeywords();
    renderFeishuBanner();
  }

  function renderFeishuBanner() {
    const hasNotifyKw = state.keywords.some((k) => k.enabled && k.notify);
    const configured = Boolean(state.health?.feishu?.configured);
    $("feishu-unconfig-warn").classList.toggle("hidden", !(hasNotifyKw && !configured));
  }

  function renderKeywords() {
    const list = $("kw-list");
    if (state.keywords.length === 0) {
      list.innerHTML = `<div class="empty-mini">还没有关注词。添加后，定稿命中会自动高亮并在时间轴打点。</div>`;
      return;
    }

    list.innerHTML = state.keywords
      .map((kw) => {
        if (state.editingKeywordId === kw.id) {
          return `<div class="kw-item" data-kw-id="${kw.id}">
            <input class="text-input kw-edit-input" type="text" value="${escapeHtml(kw.term)}" maxlength="64" />
            <div class="kw-actions">
              <button class="btn-tiny" data-kw-action="save-edit" data-kw-id="${kw.id}" type="button">保存</button>
              <button class="btn-tiny" data-kw-action="cancel-edit" data-kw-id="${kw.id}" type="button">取消</button>
            </div>
          </div>`;
        }
        const modeCls = kw.notify ? "notify" : "silent";
        const modeText = kw.notify ? "铃 · 标记并通知" : "标 · 仅标记";
        return `<div class="kw-item ${kw.enabled ? "" : "is-paused"}" data-kw-id="${kw.id}">
          <div class="kw-item-top">
            <span class="kw-term">${escapeHtml(kw.term)}${kw.enabled ? "" : "（已暂停）"}</span>
            <span class="kw-mode-tag ${modeCls}">${modeText}</span>
          </div>
          <div class="kw-actions">
            <button class="btn-tiny" data-kw-action="toggle-notify" data-kw-id="${kw.id}" type="button">${
          kw.notify ? "改为仅标记" : "开启飞书提醒"
        }</button>
            <button class="btn-tiny" data-kw-action="toggle-enabled" data-kw-id="${kw.id}" type="button">${
          kw.enabled ? "暂停" : "恢复"
        }</button>
            <button class="btn-tiny" data-kw-action="edit" data-kw-id="${kw.id}" type="button">编辑</button>
            <button class="btn-tiny danger" data-kw-action="delete" data-kw-id="${kw.id}" type="button">删除</button>
          </div>
        </div>`;
      })
      .join("");
  }

  // ------------------------------------------------------------------
  // Hits & Feishu Notification Log Panel (R14: Latest-First + Incremental + 1-Click Feishu)
  // ------------------------------------------------------------------
  function setHitsSubTab(subTab) {
    state.hitsSubTab = subTab === "notifs" ? "notifs" : "hits";
    const isHits = state.hitsSubTab === "hits";
    $("subtab-hits").classList.toggle("active", isHits);
    $("subtab-hits").setAttribute("aria-selected", String(isHits));
    $("subtab-notifs").classList.toggle("active", !isHits);
    $("subtab-notifs").setAttribute("aria-selected", String(!isHits));
    $("hits-section").classList.toggle("hidden", !isHits);
    $("notifs-section").classList.toggle("hidden", isHits);
  }

  function setHitsSortOrder(order) {
    const nextOrder = order === "oldest" ? "oldest" : "newest";
    if (state.hitsSortOrder === nextOrder) return;
    state.hitsSortOrder = nextOrder;
    state.hitsRenderLimit = HITS_PAGE_SIZE;
    updateHitsSortButtons();
    renderHitsList({ resetScroll: true });
  }

  function updateHitsSortButtons() {
    const isNewest = state.hitsSortOrder !== "oldest";
    const btnNew = $("btn-hits-sort-newest");
    const btnOld = $("btn-hits-sort-oldest");
    if (btnNew) {
      btnNew.classList.toggle("active", isNewest);
      btnNew.setAttribute("aria-pressed", String(isNewest));
    }
    if (btnOld) {
      btnOld.classList.toggle("active", !isNewest);
      btnOld.setAttribute("aria-pressed", String(!isNewest));
    }
  }

  // Returns filtered hits in display order WITHOUT mutating state.viewingDetail.hits (preserves timeline/WAV order)
  function getFilteredOrderedHits(hits) {
    const src = hits || [];
    const filterTerm = state.hitsFilterTerm || "";
    const filtered = filterTerm ? src.filter((h) => h.keyword_term === filterTerm) : src;
    if (state.hitsSortOrder === "oldest") {
      return filtered;
    }
    const reversed = new Array(filtered.length);
    for (let i = 0; i < filtered.length; i++) {
      reversed[i] = filtered[filtered.length - 1 - i];
    }
    return reversed;
  }

  function createHitCardElement(h) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "hit-card";
    btn.dataset.hitId = String(h.id);
    btn.dataset.seekMs = String(h.audio_ms);
    btn.dataset.segId = String(h.start_segment_id);
    const modeCls = h.notify ? "notify" : "silent";
    const modeTxt = h.notify ? "通知" : "仅标";
    const crossTxt = h.cross_segment ? " · 跨段" : "";
    btn.innerHTML = `<div class="hit-card-head">
      <span class="kw-mode-tag ${modeCls}">${escapeHtml(h.keyword_term)} · ${modeTxt}${crossTxt}</span>
      <span class="mono muted">${formatMs(h.audio_ms)}</span>
    </div>
    <div class="hit-snippet">${escapeHtml(h.snippet)}</div>`;
    return btn;
  }

  function createNotifItemElement(n) {
    const div = document.createElement("div");
    div.className = "notif-item";
    div.dataset.notifId = String(n.id);
    updateNotifItemContent(div, n);
    return div;
  }

  function updateNotifItemContent(el, n) {
    const stLabel = NOTIF_STATUS_LABEL[n.status] || n.status;
    const latParts = [];
    if (n.asr_latency_ms > 0) latParts.push(`识别 ${n.asr_latency_ms}ms`);
    if (n.delivery_latency_ms != null) latParts.push(`投递 ${n.delivery_latency_ms}ms`);
    if (n.http_status != null) latParts.push(`HTTP ${n.http_status}`);
    if (n.feishu_code != null) latParts.push(`code=${n.feishu_code}`);
    const friendlyCreated = formatLocalTime(n.created_at);
    el.innerHTML = `<div class="notif-head">
      <strong>${escapeHtml((n.keywords || []).join("、"))}</strong>
      <span class="notif-status ${escapeHtml(n.status)}">${escapeHtml(stLabel)}</span>
    </div>
    <div class="muted" title="${escapeHtml(formatLocalFullTime(n.created_at))}">${formatMs(
      n.audio_ms
    )} · ${escapeHtml(latParts.join(" · ") || friendlyCreated)}</div>
    ${n.error_message ? `<div class="muted">${escapeHtml(n.error_message)}</div>` : ""}`;
  }

  // Incrementally sync filter <select> options without replacing innerHTML when unchanged (keeps focus!)
  function syncHitsFilterOptions(hits) {
    const sel = $("hits-filter-select");
    if (!sel) return;
    const terms = Array.from(new Set((hits || []).map((h) => h.keyword_term)));
    const allLabel = `全部命中词 (${(hits || []).length})`;
    const existingOpts = Array.from(sel.options);
    const existingTerms = existingOpts.slice(1).map((o) => o.value);
    const sameTerms =
      existingOpts.length === terms.length + 1 &&
      existingOpts[0].value === "" &&
      terms.every((t, idx) => existingTerms[idx] === t);

    if (sameTerms) {
      if (existingOpts[0].textContent !== allLabel) {
        existingOpts[0].textContent = allLabel;
      }
    } else {
      sel.innerHTML =
        `<option value="">${escapeHtml(allLabel)}</option>` +
        terms.map((t) => `<option value="${escapeHtml(t)}">${escapeHtml(t)}</option>`).join("");
    }
    if (state.hitsFilterTerm && terms.includes(state.hitsFilterTerm)) {
      sel.value = state.hitsFilterTerm;
    } else if (!state.hitsFilterTerm) {
      sel.value = "";
    } else {
      state.hitsFilterTerm = "";
      sel.value = "";
    }
  }

  function updateHitsListMetaAndControls(totalVisible, totalAll) {
    const metaEl = $("hits-list-meta");
    const wrapEl = $("hits-load-more-wrap");
    const moreBtn = $("btn-hits-load-more");
    const renderedCount = state.renderedHitIds.size;
    const remaining = Math.max(0, totalVisible - renderedCount);
    const orderText = state.hitsSortOrder === "oldest" ? "最早在前" : "最近在前";

    if (metaEl) {
      if (totalAll === 0) {
        metaEl.classList.add("hidden");
      } else {
        const filterPart = state.hitsFilterTerm ? ` · 筛选「${state.hitsFilterTerm}」` : "";
        const countPart =
          remaining > 0 ? `已显示 ${renderedCount} / ${totalVisible} 条` : `共 ${totalVisible} 条`;
        metaEl.textContent = `${countPart}${filterPart} · ${orderText}`;
        metaEl.classList.remove("hidden");
      }
    }
    if (wrapEl && moreBtn) {
      if (remaining > 0) {
        moreBtn.textContent =
          state.hitsSortOrder === "oldest"
            ? `加载更新命中（剩余 ${remaining} 条）`
            : `加载更早命中（剩余 ${remaining} 条）`;
        wrapEl.classList.remove("hidden");
      } else {
        wrapEl.classList.add("hidden");
      }
    }
  }

  function renderHitsList({ resetScroll = false } = {}) {
    const hits = state.viewingDetail?.hits || [];
    syncHitsFilterOptions(hits);
    updateHitsSortButtons();

    const ordered = getFilteredOrderedHits(hits);
    const hitsList = $("hits-list");
    state.renderedHitIds = new Set();
    hitsList.innerHTML = "";

    if (ordered.length === 0) {
      hitsList.innerHTML = `<div class="empty-mini">${
        state.hitsFilterTerm ? "当前筛选词暂无命中记录。" : "当前会话暂无关键词命中。"
      }</div>`;
      updateHitsListMetaAndControls(0, hits.length);
      return;
    }

    const limit = Math.min(ordered.length, Math.max(HITS_PAGE_SIZE, state.hitsRenderLimit));
    const frag = document.createDocumentFragment();
    for (let i = 0; i < limit; i++) {
      const h = ordered[i];
      state.renderedHitIds.add(h.id);
      frag.appendChild(createHitCardElement(h));
    }
    hitsList.appendChild(frag);
    updateHitsListMetaAndControls(ordered.length, hits.length);

    if (resetScroll) {
      const vp = $("hits-list-viewport");
      if (vp) vp.scrollTop = 0;
    }
  }

  function appendMoreHits({ showAll = false } = {}) {
    const hits = state.viewingDetail?.hits || [];
    const ordered = getFilteredOrderedHits(hits);
    const currentCount = state.renderedHitIds.size;
    if (currentCount >= ordered.length) {
      updateHitsListMetaAndControls(ordered.length, hits.length);
      return;
    }
    const targetLimit = showAll
      ? ordered.length
      : Math.min(ordered.length, currentCount + HITS_PAGE_SIZE);
    state.hitsRenderLimit = Math.max(state.hitsRenderLimit, targetLimit);

    const hitsList = $("hits-list");
    const frag = document.createDocumentFragment();
    for (let i = currentCount; i < targetLimit; i++) {
      const h = ordered[i];
      if (state.renderedHitIds.has(h.id)) continue;
      state.renderedHitIds.add(h.id);
      frag.appendChild(createHitCardElement(h));
    }
    if (frag.childNodes.length > 0) {
      hitsList.appendChild(frag);
    }
    updateHitsListMetaAndControls(ordered.length, hits.length);
  }

  // Incremental live hit insertion: never rebuilds existing cards, preserves focus & scroll anchor
  function appendLiveHits(newHits) {
    if (!newHits || newHits.length === 0) return;
    const allHits = state.viewingDetail?.hits || [];
    syncCountBadges();
    syncHitsFilterOptions(allHits);

    const filterTerm = state.hitsFilterTerm || "";
    const matching = newHits.filter(
      (h) => !state.renderedHitIds.has(h.id) && (!filterTerm || h.keyword_term === filterTerm)
    );
    const orderedAll = getFilteredOrderedHits(allHits);
    if (matching.length === 0) {
      updateHitsListMetaAndControls(orderedAll.length, allHits.length);
      return;
    }

    const hitsList = $("hits-list");
    const vp = $("hits-list-viewport");
    const mini = hitsList.querySelector(".empty-mini");
    if (mini) mini.remove();

    if (state.hitsSortOrder === "newest") {
      const wasScrolledDown = Boolean(vp && vp.scrollTop > 24);
      const prevScrollHeight = vp ? vp.scrollHeight : 0;
      const prevScrollTop = vp ? vp.scrollTop : 0;

      const frag = document.createDocumentFragment();
      // Insert newest of the batch at the very top
      for (let i = matching.length - 1; i >= 0; i--) {
        const h = matching[i];
        state.renderedHitIds.add(h.id);
        frag.appendChild(createHitCardElement(h));
      }
      state.hitsRenderLimit += matching.length;
      hitsList.insertBefore(frag, hitsList.firstChild);

      if (wasScrolledDown && vp) {
        const delta = vp.scrollHeight - prevScrollHeight;
        if (delta > 0) {
          vp.scrollTop = prevScrollTop + delta;
        }
      }
    } else {
      // Oldest-first: only append to DOM if user already has the tail loaded
      const alreadyAtTail = state.renderedHitIds.size + matching.length >= orderedAll.length;
      if (alreadyAtTail) {
        const frag = document.createDocumentFragment();
        for (const h of matching) {
          state.renderedHitIds.add(h.id);
          frag.appendChild(createHitCardElement(h));
        }
        state.hitsRenderLimit += matching.length;
        hitsList.appendChild(frag);
      }
    }

    updateHitsListMetaAndControls(orderedAll.length, allHits.length);
  }

  function updateNotifLatestTag(notifs) {
    const tag = $("notif-latest-tag");
    if (!tag) return;
    if (!notifs || notifs.length === 0) {
      tag.className = "notif-latest-tag hidden";
      tag.textContent = "";
      return;
    }
    const latest = notifs[0];
    tag.className = `notif-latest-tag ${latest.status}`;
    tag.textContent = NOTIF_STATUS_LABEL[latest.status] || latest.status;
  }

  function updateNotifsLoadMore(totalCount, renderedCount) {
    const wrap = $("notifs-load-more-wrap");
    const btn = $("btn-notifs-load-more");
    if (!wrap || !btn) return;
    const rem = Math.max(0, totalCount - renderedCount);
    if (rem > 0) {
      btn.textContent = `加载更早记录（剩余 ${rem} 条）`;
      wrap.classList.remove("hidden");
    } else {
      wrap.classList.add("hidden");
    }
  }

  function renderNotifsList({ preserveScroll = false } = {}) {
    const notifs = state.viewingDetail?.notifications || [];
    updateNotifLatestTag(notifs);
    const vp = $("notifs-list-viewport");
    const prevTop = preserveScroll && vp ? vp.scrollTop : 0;

    const notifsList = $("notifs-list");
    notifsList.innerHTML = "";
    if (notifs.length === 0) {
      notifsList.innerHTML = `<div class="empty-mini">暂无飞书提醒投递记录。</div>`;
      updateNotifsLoadMore(0, 0);
      return;
    }
    const limit = Math.min(notifs.length, Math.max(NOTIFS_PAGE_SIZE, state.notifsRenderLimit));
    const frag = document.createDocumentFragment();
    for (let i = 0; i < limit; i++) {
      frag.appendChild(createNotifItemElement(notifs[i]));
    }
    notifsList.appendChild(frag);
    updateNotifsLoadMore(notifs.length, limit);
    if (preserveScroll && vp) {
      vp.scrollTop = prevTop;
    }
  }

  function appendMoreNotifs() {
    const notifs = state.viewingDetail?.notifications || [];
    const notifsList = $("notifs-list");
    const cur = notifsList.querySelectorAll(".notif-item").length;
    if (cur >= notifs.length) {
      updateNotifsLoadMore(notifs.length, cur);
      return;
    }
    const nextLimit = Math.min(notifs.length, cur + NOTIFS_PAGE_SIZE);
    state.notifsRenderLimit = Math.max(state.notifsRenderLimit, nextLimit);
    const frag = document.createDocumentFragment();
    for (let i = cur; i < nextLimit; i++) {
      frag.appendChild(createNotifItemElement(notifs[i]));
    }
    notifsList.appendChild(frag);
    updateNotifsLoadMore(notifs.length, nextLimit);
  }

  function upsertLiveNotification(rec) {
    const notifs = state.viewingDetail?.notifications || [];
    syncCountBadges();
    updateNotifLatestTag(notifs);
    const notifsList = $("notifs-list");
    const existing = notifsList.querySelector(`.notif-item[data-notif-id="${rec.id}"]`);
    if (existing) {
      updateNotifItemContent(existing, rec);
      return;
    }
    const mini = notifsList.querySelector(".empty-mini");
    if (mini) mini.remove();

    const vp = $("notifs-list-viewport");
    const wasScrolledDown = Boolean(vp && vp.scrollTop > 24);
    const prevScrollHeight = vp ? vp.scrollHeight : 0;
    const prevScrollTop = vp ? vp.scrollTop : 0;

    const el = createNotifItemElement(rec);
    state.notifsRenderLimit += 1;
    notifsList.insertBefore(el, notifsList.firstChild);

    if (wasScrolledDown && vp) {
      const delta = vp.scrollHeight - prevScrollHeight;
      if (delta > 0) vp.scrollTop = prevScrollTop + delta;
    }
    updateNotifsLoadMore(notifs.length, notifsList.querySelectorAll(".notif-item").length);
  }

  function renderHitsAndNotifs() {
    syncCountBadges();
    renderHitsList();
    renderNotifsList();
  }

  // ------------------------------------------------------------------
  // History List Panel
  // ------------------------------------------------------------------
  function renderHistory() {
    const list = $("history-list");
    if (state.sessions.length === 0) {
      list.innerHTML = `<div class="empty-mini">尚无历史听记。完成一次收听后将自动保存在这里。</div>`;
      return;
    }
    list.innerHTML = state.sessions
      .map((s) => {
        const selected = s.id === state.viewingSessionId;
        const st = STATE_META[s.status]?.label || s.status;
        const srcTag = s.source_type === "bilibili" ? "B站" : "标签页";
        const friendlyTime = formatLocalTime(s.started_at);
        const fullTime = formatLocalFullTime(s.started_at);
        return `<div class="hist-item ${selected ? "is-selected" : ""}" data-session-id="${escapeHtml(
          s.id
        )}" tabindex="0" role="button">
          <div class="hist-top">
            <span class="hist-title" title="${escapeHtml(s.source_label)}">${escapeHtml(s.source_label)}</span>
            <span class="count-pill">${escapeHtml(st)}</span>
          </div>
          <div class="hist-meta">
            <span>${srcTag}</span>
            <span class="mono">${formatMs(s.duration_ms)}</span>
            <span>${s.segment_count} 段</span>
            <span>${s.hit_count} 命中</span>
          </div>
          <div class="hist-meta">
            <span title="${escapeHtml(fullTime)}">${escapeHtml(friendlyTime)}</span>
            ${s.break_count > 0 ? `<span>音频中断 ${Number(s.break_count)} 次</span>` : ""}
          </div>
        </div>`;
      })
      .join("");
  }

  // ------------------------------------------------------------------
  // Side Tabs, Narrow Quick Nav & Modals
  // ------------------------------------------------------------------
  function setSideTab(tabName) {
    for (const name of ["keywords", "hits", "history"]) {
      const btn = $(`tab-${name}`);
      const pane = $(`pane-${name}`);
      const active = name === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
      pane.classList.toggle("hidden", !active);
    }
    updateQuickNavActive(tabName);
  }

  function updateQuickNavActive(target) {
    document.querySelectorAll("[data-quick-nav]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.quickNav === target);
    });
  }

  function handleQuickNav(target) {
    updateQuickNavActive(target);
    if (target === "transcript") {
      const card = $("transcript-card");
      if (card) card.scrollIntoView({ behavior: "smooth", block: "start" });
      return;
    }
    setSideTab(target);
    const side = $("side-col");
    if (side) side.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function openSettingsModal() {
    state.lastModalTrigger = document.activeElement;
    $("feishu-form-feedback").classList.add("hidden");
    $("feishu-url").value = "";
    $("feishu-secret").value = "";
    $("feishu-clear-secret").checked = false;
    $("feishu-cooldown").value = String(state.health?.feishu?.cooldown_sec ?? 60);
    $("modal-settings").classList.remove("hidden");
    $("feishu-url").focus();
    loadHealth().catch(() => {});
  }

  function closeSettingsModal() {
    const modal = $("modal-settings");
    if (modal.classList.contains("hidden")) return;
    modal.classList.add("hidden");
    if (state.lastModalTrigger && document.contains(state.lastModalTrigger)) {
      state.lastModalTrigger.focus();
    }
    state.lastModalTrigger = null;
  }

  function openDeleteConfirm(sessionId, label) {
    state.lastModalTrigger = document.activeElement;
    state.pendingDeleteSessionId = sessionId;
    $("confirm-msg").textContent = `确认删除「${label}」？将同时永久删除本机 WAV 录音、转写文本及全部命中标记。`;
    $("modal-confirm").classList.remove("hidden");
    $("btn-confirm-cancel").focus();
  }

  function closeDeleteConfirm() {
    const modal = $("modal-confirm");
    if (modal.classList.contains("hidden")) return;
    state.pendingDeleteSessionId = null;
    modal.classList.add("hidden");
    if (state.lastModalTrigger && document.contains(state.lastModalTrigger)) {
      state.lastModalTrigger.focus();
    }
    state.lastModalTrigger = null;
  }

  // ------------------------------------------------------------------
  // WebSocket Live Events Stream (/ws/events) + Reconnect Backfill
  // ------------------------------------------------------------------
  async function backfillAfterEventsReconnect() {
    try {
      const [health] = await Promise.all([loadHealth(), loadSessions()]);
      const targetSid = state.viewingSessionId || health.live?.session_id;
      if (targetSid) {
        await loadSessionDetail(targetSid, { preserveFilter: true });
      }
      showToast("连接已恢复，已补齐最新转写与标记");
    } catch {
      // Next reconnect or user action will retry
    }
  }

  function connectEventsWs() {
    if (
      state.eventsWs &&
      (state.eventsWs.readyState === WebSocket.OPEN || state.eventsWs.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }
    const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${wsProto}//${location.host}/ws/events`);
    state.eventsWs = ws;

    ws.onopen = () => {
      const wasDisconnected = state.eventsDisconnected;
      state.eventsConnectedOnce = true;
      state.eventsDisconnected = false;
      if (wasDisconnected) {
        backfillAfterEventsReconnect();
      }
    };

    ws.onmessage = async (ev) => {
      let msg = null;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      const { type, data } = msg;

      try {
        if (type === "state") {
          state.live = data;
          renderLiveControls();
          syncExtensionStatusForLive(data).catch(() => {});
          if (data.active && data.session_id) {
            const isNewLive = data.session_id !== state.lastLiveSessionId;
            state.lastLiveSessionId = data.session_id;
            if (!state.viewingSessionId || (isNewLive && state.viewingSessionId !== data.session_id)) {
              await loadSessionDetailSafe(data.session_id, { fromLiveEvent: true });
              await loadSessions().catch(() => {});
            }
          }
        } else if (type === "partial") {
          if (state.live && state.live.session_id === data.session_id) {
            state.live.partial = { text: data.text, start_ms: data.start_ms, end_ms: data.end_ms };
            if (state.viewingSessionId === data.session_id) {
              updatePartialRow();
            }
          }
        } else if (type === "input_break") {
          if (state.viewingSessionId === data.session_id && state.viewingDetail) {
            const items = (state.viewingDetail.input_breaks ??= []);
            if (!items.some(item => item.id === data.id)) items.push(data);
            renderInputBreaks();
          }
          loadSessions().catch(() => {});
        } else if (type === "segment") {
          if (state.live && state.live.session_id === data.session_id) {
            state.live.partial = null;
          }
          if (state.viewingSessionId === data.session_id && state.viewingDetail) {
            const segHits = data.hits || [];
            appendLiveSegment(data.segment, segHits);
            if (segHits.length > 0) {
              appendLiveHits(segHits);
            }
          }
        } else if (type === "notification") {
          const rec = data.notification;
          if (state.viewingDetail && (!rec.session_id || rec.session_id === state.viewingSessionId)) {
            const list = state.viewingDetail.notifications;
            const idx = list.findIndex((n) => n.id === rec.id);
            if (idx >= 0) list[idx] = rec;
            else list.unshift(rec);
            upsertLiveNotification(rec);
          }
        } else if (type === "session_finished") {
          const sid = data.session?.id;
          if (sid && state.tabSessionId === sid) {
            await cleanupTabCapture("会话已结束", { skipFlush: true });
          }
          state.extStatusCheckedForSid = null;
          await Promise.all([
            loadHealth().catch(() => {}),
            loadExtensionStatus().catch(() => {}),
            loadSessions().catch(() => {}),
          ]);
          const liveSid = state.live?.active ? state.live.session_id : null;
          if (
            sid &&
            (!liveSid || liveSid === sid) &&
            (!state.viewingSessionId || state.viewingSessionId === sid)
          ) {
            await loadSessionDetailSafe(sid, { preserveFilter: true, fromLiveEvent: true });
          }
        }
      } catch (err) {
        showToast(`同步状态时出现异常：${err?.message || "已忽略失效事件"}`);
      }
    };

    ws.onclose = () => {
      if (state.eventsConnectedOnce) {
        state.eventsDisconnected = true;
      }
      clearTimeout(state.eventsReconnectTimer);
      state.eventsReconnectTimer = setTimeout(connectEventsWs, 1000);
    };
  }

  // ------------------------------------------------------------------
  // Event Wiring
  // ------------------------------------------------------------------
  function bindEvents() {
    $("mode-bilibili").addEventListener("click", () => setMode("bilibili"));
    $("mode-tab").addEventListener("click", () => setMode("tab"));
    $("btn-bili-resolve").addEventListener("click", resolveBilibili);
    $("btn-start-bili").addEventListener("click", startBilibili);
    $("btn-stop-live").addEventListener("click", stopActiveSession);
    $("btn-start-tab").addEventListener("click", startTabAudio);
    $("btn-stop-tab").addEventListener("click", stopActiveSession);

    $("bili-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        resolveBilibili();
      }
    });

    // Narrow-screen first-screen quick navigation
    document.querySelectorAll("[data-quick-nav]").forEach((btn) => {
      btn.addEventListener("click", () => handleQuickNav(btn.dataset.quickNav));
    });

    // Topbar status chips -> open settings/diagnostics modal
    $("btn-engine-status").addEventListener("click", openSettingsModal);
    $("btn-feishu-status").addEventListener("click", openSettingsModal);
    $("btn-storage-status").addEventListener("click", openSettingsModal);
    $("btn-open-feishu-inline").addEventListener("click", openSettingsModal);
    $("btn-close-settings").addEventListener("click", closeSettingsModal);
    $("modal-settings").addEventListener("click", (e) => {
      if (e.target === $("modal-settings")) closeSettingsModal();
    });

    $("btn-global-dismiss").addEventListener("click", () => $("global-alert").classList.add("hidden"));
    $("btn-global-retry").addEventListener("click", async () => {
      await apiFetch("/api/engine/reload", { method: "POST" });
      await loadHealth();
      if (state.health?.asr?.ready) {
        $("global-alert").classList.add("hidden");
        showToast("本地识别模型检测就绪");
      }
    });
    $("btn-reload-engine").addEventListener("click", async () => {
      await apiFetch("/api/engine/reload", { method: "POST" });
      await loadHealth();
      showToast(state.health?.asr?.ready ? "本地识别模型已就绪" : "仍未检测到模型文件");
    });

    // Side tabs
    $("tab-keywords").addEventListener("click", () => setSideTab("keywords"));
    $("tab-hits").addEventListener("click", () => setSideTab("hits"));
    $("tab-history").addEventListener("click", () => setSideTab("history"));

    // Keywords add form
    $("kw-add-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errEl = $("kw-error");
      errEl.classList.add("hidden");
      const term = $("kw-input").value.trim();
      const notify = document.querySelector('input[name="kw-notify"]:checked')?.value === "1";
      try {
        await apiFetch("/api/keywords", {
          method: "POST",
          body: JSON.stringify({ term, notify }),
        });
        $("kw-input").value = "";
        await loadKeywords();
        showToast(`已添加关注词「${term}」`);
      } catch (err) {
        errEl.textContent = err.message;
        errEl.classList.remove("hidden");
      }
    });

    // Keywords item actions delegation
    $("kw-list").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-kw-action]");
      if (!btn) return;
      const action = btn.dataset.kwAction;
      const id = Number(btn.dataset.kwId);
      const kw = state.keywords.find((k) => k.id === id);
      if (!kw) return;

      try {
        if (action === "toggle-notify") {
          await apiFetch(`/api/keywords/${id}`, {
            method: "PATCH",
            body: JSON.stringify({ notify: !kw.notify }),
          });
          await loadKeywords();
        } else if (action === "toggle-enabled") {
          await apiFetch(`/api/keywords/${id}`, {
            method: "PATCH",
            body: JSON.stringify({ enabled: !kw.enabled }),
          });
          await loadKeywords();
        } else if (action === "edit") {
          state.editingKeywordId = id;
          renderKeywords();
        } else if (action === "cancel-edit") {
          state.editingKeywordId = null;
          renderKeywords();
        } else if (action === "save-edit") {
          const item = btn.closest(".kw-item");
          const newTerm = item.querySelector(".kw-edit-input").value.trim();
          await apiFetch(`/api/keywords/${id}`, {
            method: "PATCH",
            body: JSON.stringify({ term: newTerm }),
          });
          state.editingKeywordId = null;
          await Promise.all([loadKeywords(), loadHealth()]);
          showToast("关注词已更新（下段定稿生效）");
        } else if (action === "delete") {
          await apiFetch(`/api/keywords/${id}`, { method: "DELETE" });
          await Promise.all([loadKeywords(), loadHealth()]);
          showToast(`已删除关注词「${kw.term}」`);
        }
      } catch (err) {
        showToast(err.message);
      }
    });

    // Transcript filter chips
    $("transcript-filter-bar").addEventListener("click", (e) => {
      const chip = e.target.closest("[data-filter]");
      if (!chip) return;
      state.filterKeyword = chip.dataset.filter;
      renderTranscript();
    });

    // Transcript click-to-seek & keyboard activation (timestamps and inline marks)
    $("transcript-list").addEventListener("click", (e) => {
      const target = e.target.closest("[data-seek-ms]");
      if (!target) return;
      seekToAudioMs(Number(target.dataset.seekMs));
    });
    $("transcript-list").addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      const target = e.target.closest("mark[data-seek-ms]");
      if (!target) return;
      e.preventDefault();
      seekToAudioMs(Number(target.dataset.seekMs));
    });

    // WAI-ARIA tablist ArrowLeft / ArrowRight navigation
    document.querySelectorAll('[role="tablist"]').forEach((tablist) => {
      tablist.addEventListener("keydown", (e) => {
        if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
        const tabs = Array.from(tablist.querySelectorAll('[role="tab"]:not(:disabled)'));
        const idx = tabs.indexOf(document.activeElement);
        if (idx < 0 || tabs.length < 2) return;
        e.preventDefault();
        const next = tabs[(idx + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
        next.focus();
        next.click();
      });
    });

    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible" && state.tabMonitor) {
        evaluateTabAudioMonitor();
      }
    });
    window.addEventListener("pagehide", () => {
      if (state.tabStream) {
        stopMediaStreamTracks(state.tabStream);
      }
    });

    // Transcript scroll detection for "回到最新"
    $("transcript-viewport").addEventListener("scroll", () => {
      const vp = $("transcript-viewport");
      const nearBottom = vp.scrollHeight - vp.scrollTop - vp.clientHeight < 60;
      state.autoScroll = nearBottom;
      const isLive = Boolean(state.live?.active && state.viewingSessionId === state.live.session_id);
      $("btn-jump-latest").classList.toggle("hidden", nearBottom || !isLive);
    });
    $("btn-jump-latest").addEventListener("click", () => {
      state.autoScroll = true;
      scrollTranscriptToBottom();
    });

    // Hits sub-tabs, sort toggle, filter, load-more & click-to-jump
    $("subtab-hits").addEventListener("click", () => setHitsSubTab("hits"));
    $("subtab-notifs").addEventListener("click", () => setHitsSubTab("notifs"));
    $("btn-hits-sort-newest").addEventListener("click", () => setHitsSortOrder("newest"));
    $("btn-hits-sort-oldest").addEventListener("click", () => setHitsSortOrder("oldest"));
    $("btn-hits-load-more").addEventListener("click", () => appendMoreHits({ showAll: false }));
    $("btn-hits-load-all").addEventListener("click", () => appendMoreHits({ showAll: true }));
    $("btn-notifs-load-more").addEventListener("click", appendMoreNotifs);

    $("hits-list-viewport").addEventListener("scroll", () => {
      const vp = $("hits-list-viewport");
      if (vp.scrollHeight - vp.scrollTop - vp.clientHeight < 240) {
        appendMoreHits({ showAll: false });
      }
    });
    $("notifs-list-viewport").addEventListener("scroll", () => {
      const vp = $("notifs-list-viewport");
      if (vp.scrollHeight - vp.scrollTop - vp.clientHeight < 200) {
        appendMoreNotifs();
      }
    });

    $("hits-filter-select").addEventListener("change", () => {
      state.hitsFilterTerm = $("hits-filter-select").value;
      state.hitsRenderLimit = HITS_PAGE_SIZE;
      renderHitsList({ resetScroll: true });
    });
    $("hits-list").addEventListener("click", (e) => {
      const card = e.target.closest(".hit-card");
      if (!card) return;
      const segId = Number(card.dataset.segId);
      const ms = Number(card.dataset.seekMs);
      if (
        !document.querySelector(`#transcript-list .segment-row[data-seg-id="${segId}"]`) &&
        state.filterKeyword
      ) {
        state.filterKeyword = "";
        renderTranscript();
      }
      highlightSegmentRow(segId);
      seekToAudioMs(ms);
    });

    $("btn-refresh-notifs").addEventListener("click", async () => {
      if (state.viewingSessionId) {
        await loadSessionDetailSafe(state.viewingSessionId, { preserveFilter: true });
      }
    });
    $("btn-refresh-history").addEventListener("click", loadSessions);

    // History item click / keyboard
    $("history-list").addEventListener("click", async (e) => {
      const item = e.target.closest(".hist-item");
      if (!item) return;
      await loadSessionDetailSafe(item.dataset.sessionId);
    });
    $("history-list").addEventListener("keydown", async (e) => {
      if (e.key === "Enter" || e.key === " ") {
        const item = e.target.closest(".hist-item");
        if (!item) return;
        e.preventDefault();
        await loadSessionDetailSafe(item.dataset.sessionId);
      }
    });

    // Audio player controls & timeline scrubber
    const audio = $("audio-el");
    audio.addEventListener("timeupdate", updatePlayerProgressUI);
    audio.addEventListener("loadedmetadata", updatePlayerProgressUI);
    audio.addEventListener("play", () => setPlayToggleUI(true));
    audio.addEventListener("pause", () => setPlayToggleUI(false));
    audio.addEventListener("ended", () => setPlayToggleUI(false));

    $("btn-play-toggle").addEventListener("click", () => {
      if (audio.paused) audio.play().catch(() => {});
      else audio.pause();
    });
    $("btn-seek-back").addEventListener("click", () => {
      audio.currentTime = Math.max(0, (audio.currentTime || 0) - 5);
      updatePlayerProgressUI();
    });
    $("btn-seek-fwd").addEventListener("click", () => {
      const dur = Number.isFinite(audio.duration) ? audio.duration : 999999;
      audio.currentTime = Math.min(dur, (audio.currentTime || 0) + 5);
      updatePlayerProgressUI();
    });
    $("btn-speed").addEventListener("click", () => {
      state.speedIdx = (state.speedIdx + 1) % PLAY_SPEEDS.length;
      const spd = PLAY_SPEEDS[state.speedIdx];
      audio.playbackRate = spd;
      $("btn-speed").textContent = `${spd.toFixed(spd % 1 === 0 ? 1 : 2).replace(/0$/, "")}x`;
    });

    // Timeline markers (sparse single-pin jump OR dense cluster expand without autoplay)
    $("timeline-markers").addEventListener("click", (e) => {
      const clusterBtn = e.target.closest(".timeline-cluster");
      if (clusterBtn) {
        e.stopPropagation();
        openTimelineClusterPanel(Number(clusterBtn.dataset.clusterIdx));
        return;
      }
      const pin = e.target.closest(".timeline-pin");
      if (pin) {
        e.stopPropagation();
        const segId = Number(pin.dataset.segId);
        if (
          !document.querySelector(`#transcript-list .segment-row[data-seg-id="${segId}"]`) &&
          state.filterKeyword
        ) {
          state.filterKeyword = "";
          renderTranscript();
        }
        highlightSegmentRow(segId);
        seekToAudioMs(Number(pin.dataset.seekMs));
      }
    });

    // Cluster detail drawer actions: close, load more, or jump to exact hit (~2s pre-roll)
    $("btn-close-cluster-panel").addEventListener("click", () =>
      closeTimelineClusterPanel({ restoreFocus: true })
    );
    $("btn-cluster-load-more").addEventListener("click", () => {
      const cluster =
        state.activeClusterIdx !== null ? state.timelineClusters[state.activeClusterIdx] : null;
      if (!cluster) return;
      state.clusterDetailLimit += CLUSTER_DETAIL_PAGE_SIZE;
      renderClusterDetailList(cluster);
    });
    $("cluster-panel-list").addEventListener("click", (e) => {
      const item = e.target.closest(".cluster-hit-item");
      if (!item) return;
      const segId = Number(item.dataset.segId);
      const ms = Number(item.dataset.seekMs);
      if (
        !document.querySelector(`#transcript-list .segment-row[data-seg-id="${segId}"]`) &&
        state.filterKeyword
      ) {
        state.filterKeyword = "";
        renderTranscript();
      }
      highlightSegmentRow(segId);
      seekToAudioMs(ms);
    });

    // Scrubbing blank timeline track: seeks ONLY, NEVER auto-plays when paused
    $("timeline-track").addEventListener("click", (e) => {
      const rect = $("timeline-track").getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      const durMs =
        Number.isFinite(audio.duration) && audio.duration > 0
          ? audio.duration * 1000
          : state.viewingDetail?.session?.duration_ms || 0;
      seekToAudioMs(ratio * durMs, { autoPlay: !audio.paused, preRoll: 0 });
    });

    // Re-aggregate timeline markers cleanly on viewport/track resize
    let timelineResizeTimer = null;
    const scheduleTimelineResize = () => {
      clearTimeout(timelineResizeTimer);
      timelineResizeTimer = setTimeout(() => {
        const detail = state.viewingDetail;
        if (!detail || $("player-card").classList.contains("hidden")) return;
        const w = getTimelineTrackWidth();
        if (Math.abs(w - state.timelineLastWidth) >= 20) {
          renderTimelineMarkers(detail.hits, detail.session?.duration_ms || 0);
        }
      }, 100);
    };
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(scheduleTimelineResize);
      ro.observe($("timeline-track"));
    }
    window.addEventListener("resize", scheduleTimelineResize);

    $("timeline-track").addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        audio.currentTime = Math.max(0, (audio.currentTime || 0) - 5);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        audio.currentTime = (audio.currentTime || 0) + 5;
      }
    });

    // Export buttons
    document.querySelectorAll("[data-export]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sid = state.viewingSessionId;
        if (!sid) return;
        const fmt = btn.dataset.export;
        window.location.href = `/api/sessions/${encodeURIComponent(sid)}/export/${encodeURIComponent(fmt)}`;
      });
    });

    // Delete session with confirmation modal
    $("btn-delete-current").addEventListener("click", () => {
      const s = state.viewingDetail?.session;
      if (!s) return;
      openDeleteConfirm(s.id, s.source_label);
    });
    $("btn-close-confirm").addEventListener("click", closeDeleteConfirm);
    $("btn-confirm-cancel").addEventListener("click", closeDeleteConfirm);
    $("btn-confirm-ok").addEventListener("click", async () => {
      const sid = state.pendingDeleteSessionId;
      closeDeleteConfirm();
      if (!sid) return;
      try {
        await apiFetch(`/api/sessions/${encodeURIComponent(sid)}`, { method: "DELETE" });
        stopPlayback();
        state.viewingSessionId = null;
        state.viewingDetail = null;
        await loadSessions();
        await loadHealth();
        if (state.sessions.length > 0) {
          await loadSessionDetail(state.sessions[0].id);
        } else {
          renderAllSessionViews();
        }
        showToast(state.health.storage.privacy_cleanup_pending
          ? "记录已移除，数据库仍在清理。详情见本机存储。" : "记录已删除");
      } catch (err) {
        showToast(err.message);
      }
    });

    // Feishu config form
    $("feishu-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const fb = $("feishu-form-feedback");
      fb.classList.add("hidden");
      const urlVal = $("feishu-url").value.trim();
      const secretVal = $("feishu-secret").value.trim();
      const clearSecret = $("feishu-clear-secret").checked;
      const rawCooldown = $("feishu-cooldown").value.trim();
      const cooldown = rawCooldown === "" ? 60 : Number(rawCooldown);
      if (!Number.isFinite(cooldown) || cooldown < 0 || cooldown > 3600) {
        fb.textContent = "冷却时间需为 0 至 3600 秒之间的数字（设 0 表示不冷却）。";
        fb.className = "form-feedback is-error";
        return;
      }

      const payload = {
        cooldown_sec: Math.round(cooldown),
        clear_secret: clearSecret,
      };
      if (urlVal) payload.webhook_url = urlVal;
      if (secretVal) payload.secret = secretVal;

      try {
        await apiFetch("/api/feishu/config", {
          method: "PUT",
          body: JSON.stringify(payload),
        });
        $("feishu-url").value = "";
        $("feishu-secret").value = "";
        $("feishu-clear-secret").checked = false;
        await loadHealth();
        $("feishu-cooldown").value = String(state.health?.feishu?.cooldown_sec ?? payload.cooldown_sec);
        fb.textContent = state.health.storage.privacy_cleanup_pending
          ? "新配置已保存，数据库中的旧数据仍在清理。"
          : "飞书配置已保存至本机（密钥不回显）。";
        fb.className = "form-feedback";
      } catch (err) {
        fb.textContent = err.message;
        fb.className = "form-feedback is-error";
      }
    });

    $("btn-feishu-test").addEventListener("click", async () => {
      const fb = $("feishu-form-feedback");
      const testButton = $("btn-feishu-test");
      if (testButton.disabled) return;
      testButton.disabled = true;
      fb.classList.add("hidden");
      try {
        const res = await apiFetch("/api/feishu/test", { method: "POST" });
        const rec = res.notification;
        if (res.ok) {
          fb.textContent = `测试消息发送成功（耗时 ${rec.delivery_latency_ms}ms，HTTP ${rec.http_status}，code=${rec.feishu_code}）。`;
          fb.className = "form-feedback";
        } else if (rec.status === "uncertain") {
          fb.textContent = `送达待确认。${rec.error_message}`;
          fb.className = "form-feedback is-error";
        } else {
          fb.textContent = `测试发送未通过：${rec.error_message || rec.status}`;
          fb.className = "form-feedback is-error";
        }
      } catch (err) {
        fb.textContent = err.message;
        fb.className = "form-feedback is-error";
      } finally {
        testButton.disabled = false;
      }
    });

    $("btn-feishu-clear").addEventListener("click", async () => {
      const fb = $("feishu-form-feedback");
      try {
        await apiFetch("/api/feishu/config", { method: "DELETE" });
        $("feishu-url").value = "";
        $("feishu-secret").value = "";
        $("feishu-clear-secret").checked = false;
        await loadHealth();
        $("feishu-cooldown").value = String(state.health?.feishu?.cooldown_sec ?? 60);
        fb.textContent = state.health.storage.privacy_cleanup_pending
          ? "已停用飞书，数据库中的旧配置仍在清理。" : "已清除飞书配置。";
        fb.className = "form-feedback";
      } catch (err) {
        fb.textContent = err.message;
        fb.className = "form-feedback is-error";
      }
    });

    // Global keyboard shortcuts (Esc closes modals; Space toggles audio playback when idle in inputs)
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!$("modal-confirm").classList.contains("hidden")) {
          closeDeleteConfirm();
        } else if (!$("modal-settings").classList.contains("hidden")) {
          closeSettingsModal();
        } else {
          closeTimelineClusterPanel({ restoreFocus: true });
        }
      } else if (
        e.key === " " &&
        !["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(document.activeElement?.tagName || "") &&
        !$("player-card").classList.contains("hidden")
      ) {
        e.preventDefault();
        if (audio.paused) audio.play().catch(() => {});
        else audio.pause();
      }
    });
  }

  // ------------------------------------------------------------------
  // Bootstrap
  // ------------------------------------------------------------------
  async function init() {
    bindEvents();
    connectEventsWs();
    try {
      const [health] = await Promise.all([
        loadHealth(),
        loadExtensionStatus().catch(() => null),
        loadKeywords(),
        loadSessions(),
      ]);
      renderLiveControls();
      if (health.live?.active && health.live.session_id) {
        state.lastLiveSessionId = health.live.session_id;
        await loadSessionDetail(health.live.session_id);
      } else if (state.sessions.length > 0) {
        await loadSessionDetail(state.sessions[0].id);
      } else {
        renderAllSessionViews();
      }
    } catch (err) {
      showGlobalAlert("无法连接听标本机服务", err.message, true, false);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();

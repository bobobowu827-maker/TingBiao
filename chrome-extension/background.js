// TingBiao MV3 Service Worker
// Permissions strictly limited to: activeTab, tabCapture, offscreen, storage.
// - Capture starts ONLY from a real user action click / _execute_action (MacCtrl+Shift+U).
// - Monitors ONLY the selected targetTabId via tabs.onUpdated/onRemoved/onReplaced for SPA URL
//   changes, reload, same/cross-origin navigation, close, or replace -> auto-stops & discards ~0.8s tail.
// - Only the numeric ID of a Bilibili live room may accompany audio. Never send raw
//   URLs, page titles or text, and never persist raw URLs to disk.
// - Never touches OS volume or other tabs; on normal stop attempts best-effort mute ONLY on the
//   still-original target tab A before releasing capture, and NEVER auto-unmutes.

importScripts("protocol.js");

const P = self.TingBiaoProtocol;
const OFFSCREEN_PATH = "offscreen.html";
const STORAGE_PAIRING_KEY = "pairingConfig";
const STORAGE_UI_STATUS_KEY = "uiStatus";
const SESSION_CAPTURE_KEY = "activeCapture";

const DEFAULT_PAIRING = {
  port: P.DEFAULT_PORT,
  serverId: "",
  bindingId: "",
  token: "",
  pairedAt: "",
  revoked: false,
};

let uiStatus = {
  status: "idle", // idle | starting | capturing | stopped | error
  statusMessage: "待命：在直播标签页点击扩展图标或按 Control+Shift+U 开始静默收听",
  lastError: "",
  sessionId: "",
  chunksSent: 0,
  samplesSent: 0,
  lastRms: 0,
  silenceAlert: false,
  silentSec: 0,
  backpressure: false,
  mutedTabOnStop: null, // true | false | null
  stopHint: "",
  updatedAtMs: Date.now(),
};

// In-memory capture context (also mirrored without raw URL into chrome.storage.session)
let activeCapture = null;
// Raw URL kept ONLY in ephemeral SW memory for O(1) synchronous SPA change check (never persisted)
let activeCaptureRawUrl = null;
// Reference to the single live keepalive port bound to the current captureId
let activeOffscreenPort = null;
let activeOffscreenPortCaptureId = "";
let stateHydrated = false;
// Serializes start/stop transitions to prevent race conditions on double-click or rapid events
let opChain = Promise.resolve();

async function hydrateStateOnce() {
  if (stateHydrated) return;
  stateHydrated = true;
  try {
    const stored = await chrome.storage.local.get([STORAGE_UI_STATUS_KEY]);
    if (stored && stored[STORAGE_UI_STATUS_KEY]) {
      uiStatus = { ...uiStatus, ...stored[STORAGE_UI_STATUS_KEY] };
    }
  } catch (_) {}
  await restoreSessionCapture();
}

function enqueueOp(fn) {
  const next = opChain.then(async () => {
    await hydrateStateOnce();
    return fn();
  });
  opChain = next.catch(() => {});
  return next;
}

async function loadPairingConfig() {
  const res = await chrome.storage.local.get([STORAGE_PAIRING_KEY]);
  return { ...DEFAULT_PAIRING, ...(res[STORAGE_PAIRING_KEY] || {}) };
}

async function savePairingConfig(nextCfg) {
  const sanitized = {
    port: P.validatePort(nextCfg.port || P.DEFAULT_PORT),
    serverId: String(nextCfg.serverId || ""),
    bindingId: String(nextCfg.bindingId || ""),
    token: String(nextCfg.token || ""),
    pairedAt: String(nextCfg.pairedAt || ""),
    revoked: Boolean(nextCfg.revoked),
  };
  await chrome.storage.local.set({ [STORAGE_PAIRING_KEY]: sanitized });
  return sanitized;
}

function isPaired(cfg) {
  return Boolean(cfg && cfg.serverId && cfg.bindingId && cfg.token && !cfg.revoked);
}

function getPublicPairingInfo(cfg) {
  const paired = isPaired(cfg);
  return {
    port: cfg.port || P.DEFAULT_PORT,
    paired,
    revoked: Boolean(cfg.revoked),
    bindingId: paired ? cfg.bindingId : "",
    serverIdMasked:
      cfg.serverId && cfg.serverId.length > 12
        ? `${cfg.serverId.slice(0, 10)}…${cfg.serverId.slice(-4)}`
        : "",
    pairedAt: paired ? cfg.pairedAt : "",
  };
}

async function persistUiStatus(patch = {}) {
  uiStatus = {
    ...uiStatus,
    ...patch,
    updatedAtMs: Date.now(),
  };
  await chrome.storage.local.set({ [STORAGE_UI_STATUS_KEY]: uiStatus });
  await refreshActionBadge();
}

async function saveSessionCapture(cap, rawUrl = undefined) {
  activeCapture = cap;
  if (!cap) {
    activeCaptureRawUrl = null;
  } else if (rawUrl !== undefined) {
    activeCaptureRawUrl = typeof rawUrl === "string" && rawUrl.length > 0 ? rawUrl : null;
  }
  if (!chrome.storage.session) return;
  if (!cap) {
    await chrome.storage.session.remove(SESSION_CAPTURE_KEY);
    return;
  }
  // Store ONLY non-sensitive metadata + URL SHA-256 hash in ephemeral session storage (never disk)
  await chrome.storage.session.set({
    [SESSION_CAPTURE_KEY]: {
      targetTabId: cap.targetTabId,
      captureId: cap.captureId || "",
      offscreenInstanceId: cap.offscreenInstanceId || "",
      sessionId: cap.sessionId || "",
      initialUrlHash: cap.initialUrlHash,
      initialHadUrl: cap.initialHadUrl,
      initialComplete: cap.initialComplete,
      startedAtMs: cap.startedAtMs,
    },
  });
}

async function restoreSessionCapture() {
  if (activeCapture) return activeCapture;
  if (!chrome.storage.session) return null;
  const res = await chrome.storage.session.get([SESSION_CAPTURE_KEY]);
  if (res && res[SESSION_CAPTURE_KEY]) {
    activeCapture = res[SESSION_CAPTURE_KEY];
  }
  return activeCapture;
}

async function refreshActionBadge() {
  const cfg = await loadPairingConfig();
  let text = "";
  let color = "#0f766e";
  let title = "听标：点击开始或停止收听当前标签页";

  if (uiStatus.status === "capturing") {
    if (uiStatus.silenceAlert) {
      text = "静";
      color = "#d97706";
      title =
        "听标：已连续静音超过 10 秒（可能因播放器暂停、登录失效、静音或播放器限制），请切回原标签页检查播放状态；再次点击可停止";
    } else {
      text = "录";
      color = "#0f766e";
      title = "听标：正在后台静默收听指定标签页（再次点击图标可停止并保存）";
    }
  } else if (uiStatus.status === "starting") {
    text = "...";
    color = "#0f766e";
    title = "听标：正在校验本机服务并准备采集…";
  } else if (uiStatus.status === "error") {
    if (!isPaired(cfg)) {
      text = "配对";
      color = "#b45309";
      title = cfg.revoked
        ? "听标：配对已撤销，请点击打开设置页重新配对"
        : "听标：尚未配对本机服务，请点击打开设置页完成首次配对";
    } else {
      text = "!";
      color = "#b91c1c";
      title = `听标：${uiStatus.lastError || "上次启动失败，请点击重试或打开设置页查看指引"}`;
    }
  } else if (uiStatus.status === "stopped") {
    // Never leave any badge behind after stopping; keep helpful Chinese status in tooltip
    text = "";
    title = `听标：${uiStatus.statusMessage || "已停止收听并保存"}`;
  } else if (!isPaired(cfg)) {
    text = "";
    title = cfg.revoked
      ? "听标：配对已撤销，请点击打开设置页重新配对"
      : "听标：尚未配对本机服务，请点击打开设置页完成首次配对";
  }

  try {
    await chrome.action.setBadgeText({ text });
    if (text) {
      await chrome.action.setBadgeBackgroundColor({ color });
    }
    await chrome.action.setTitle({ title });
  } catch (_) {}
}

async function pingOffscreen(timeoutMs = 250) {
  try {
    const sendPromise = Promise.resolve(
      chrome.runtime.sendMessage({ target: "offscreen", type: "offscreen:ping" })
    ).catch(() => null);
    const resp = await Promise.race([
      sendPromise,
      new Promise((resolve) => setTimeout(() => resolve(null), timeoutMs)),
    ]);
    if (resp && resp.ok && resp.alive) {
      return resp;
    }
  } catch (_) {}
  return null;
}

async function hasOffscreenDocument() {
  // 1. Official chrome.runtime.getContexts without overly strict documentUrls filter
  if (chrome.runtime && typeof chrome.runtime.getContexts === "function") {
    try {
      const contexts = await chrome.runtime.getContexts({
        contextTypes: ["OFFSCREEN_DOCUMENT"],
      });
      if (Array.isArray(contexts) && contexts.length > 0) {
        return true;
      }
    } catch (_) {}
  }
  // 2. Official chrome.offscreen.hasDocument compatibility check
  if (chrome.offscreen && typeof chrome.offscreen.hasDocument === "function") {
    try {
      if (await chrome.offscreen.hasDocument()) {
        return true;
      }
    } catch (_) {}
  }
  // 3. Official Service Worker Clients API
  if (self.clients && typeof self.clients.matchAll === "function") {
    try {
      const targetUrl = chrome.runtime.getURL(OFFSCREEN_PATH);
      const matched = await self.clients.matchAll({
        includeUncontrolled: true,
        type: "window",
      });
      if (Array.isArray(matched) && matched.some((c) => c && c.url === targetUrl)) {
        return true;
      }
    } catch (_) {}
  }
  // 4. Controlled runtime ping fallback
  const pong = await pingOffscreen(200);
  return Boolean(pong);
}

async function ensureOffscreenDocument() {
  if (await hasOffscreenDocument()) return;
  try {
    await chrome.offscreen.createDocument({
      url: OFFSCREEN_PATH,
      reasons: ["USER_MEDIA"],
      justification:
        "Silently capture authorized active tab audio and stream 16kHz PCM to the paired local TingBiao service.",
    });
  } catch (err) {
    const msg = String(err && err.message ? err.message : err);
    // If Chrome reports an offscreen document already exists despite visibility APIs, continue cleanly
    if (/single offscreen document|already exists/i.test(msg)) {
      return;
    }
    throw err;
  }
}

// Always attempt to close the offscreen document even when visibility checks report 0.
async function closeOffscreenDocument() {
  try {
    await chrome.offscreen.closeDocument();
  } catch (_) {}
}

async function sendOffscreenStopSafe({ reasonCode, discardTail, alreadyClosedSocket }, timeoutMs = 1500) {
  try {
    const sendPromise = Promise.resolve(
      chrome.runtime.sendMessage({
        target: "offscreen",
        type: "offscreen:stop",
        reasonCode,
        discardTail,
        alreadyClosedSocket,
      })
    ).catch(() => null);
    return await Promise.race([
      sendPromise,
      new Promise((resolve) => setTimeout(() => resolve(null), timeoutMs)),
    ]);
  } catch (_) {
    return null;
  }
}

function isRestrictedTabUrl(url) {
  if (typeof url !== "string" || !url) return false;
  return /^(chrome|chrome-extension|edge|about|devtools|view-source):/i.test(url);
}

// Use only the tab supplied by the action. Ignore query, hash, other Bilibili
// pages, userinfo, non-standard ports and lookalike hosts.
function selectedBilibiliRoomId(url) {
  if (typeof url !== "string") return "";
  const match = /^https?:\/\/live\.bilibili\.com\/(?:h5\/)?([0-9]{1,12})\/?(?:[?#]|$)/i.exec(url);
  return match ? match[1].replace(/^0+/, "") : "";
}

// Strictly verify that cap.targetTabId still exists, still retains activeTab URL visibility,
// is not reloading/navigating, and still matches the original page A hash.
// Never queries or touches any tab other than cap.targetTabId.
async function verifyOriginalTargetTab(cap) {
  if (!cap || typeof cap.targetTabId !== "number") {
    return { isOriginal: false, reason: "tab_missing" };
  }
  try {
    const tab = await chrome.tabs.get(cap.targetTabId);
    if (!tab) return { isOriginal: false, reason: "tab_missing" };
    if (tab.id !== cap.targetTabId) return { isOriginal: false, reason: "tab_mismatch" };
    if (tab.status === "loading") return { isOriginal: false, reason: "loading" };
    if (!cap.initialHadUrl || !cap.initialUrlHash) {
      return { isOriginal: false, reason: "unverifiable" };
    }
    if (typeof tab.url !== "string" || !tab.url) {
      return { isOriginal: false, reason: "permission_lost" };
    }
    const curHash = await P.sha256Hex(tab.url);
    if (curHash !== cap.initialUrlHash) {
      return { isOriginal: false, reason: "navigated" };
    }
    return { isOriginal: true, reason: "ok" };
  } catch (_) {
    return { isOriginal: false, reason: "tab_missing" };
  }
}

// Best-effort mute ONLY the verified original target tab A before releasing capture.
// NEVER called on abnormal stops, NEVER called on non-target tabs, and NEVER unmutes.
async function muteVerifiedOriginalTab(targetTabId) {
  if (typeof targetTabId !== "number") return false;
  try {
    await chrome.tabs.update(targetTabId, { muted: true });
    return true;
  } catch (_) {
    return false;
  }
}

const STOP_MESSAGES = {
  manual: "已手动停止收听并保存本次内容。",
  workbench_stop: "已从听标工作台正常停止并保存本次内容。",
  navigation: "检测到目标标签页发生地址变化或跳转，已舍弃尾部缓冲并自动停止保存；如需继续请重新点击扩展图标。",
  reload: "检测到目标标签页重新加载，已舍弃尾部缓冲并自动停止保存；如需继续请重新点击扩展图标。",
  tab_closed: "目标标签页已关闭，已自动停止并保存已录内容。",
  tab_replaced: "目标标签页已被替换，已舍弃尾部缓冲并自动停止保存。",
  track_ended: "浏览器已结束标签页音频采集，已自动停止并保存已录内容。",
  forced_stop: "本机听标服务已超时降级或强制停止本次收听；最后约 0.8 秒尾段音频可能缺失。",
  revoked: "扩展配对已在本机撤销，已立即停止收听。",
  disconnected: "与本机听标服务的连接已断开，已释放采集；最后约 0.8 秒尾段音频可能未完整写入。",
};

async function stopCaptureInternal({
  reasonCode = "manual",
  discardTail = false,
  tryQuietMute = false,
  customMessage = "",
  alreadyClosedSocket = false,
  expectedSessionId = "",
  expectedCaptureId = "",
} = {}) {
  const cap = await restoreSessionCapture();

  // Never let a stale stop request for an older capture/session interrupt a newer one
  if (expectedCaptureId && cap && cap.captureId && cap.captureId !== expectedCaptureId) {
    return;
  }
  if (expectedSessionId && cap && cap.sessionId && cap.sessionId !== expectedSessionId) {
    return;
  }

  // If already idle/stopped, still verify no zombie offscreen document or badge lingers
  if (!cap && uiStatus.status !== "capturing" && uiStatus.status !== "starting") {
    const pong = await pingOffscreen(150);
    if (pong) {
      await sendOffscreenStopSafe({
        reasonCode: "manual",
        discardTail: true,
        alreadyClosedSocket: false,
      });
    }
    await closeOffscreenDocument();
    await refreshActionBadge();
    return;
  }

  let effectiveReasonCode = reasonCode;
  let effectiveDiscardTail = Boolean(discardTail);
  let mutedTabOnStop = null;
  const hints = [];

  // Only normal stops (manual / workbench_stop) may attempt quiet mute on the verified original tab A.
  // Abnormal stops (navigation / reload / tab_replaced / revoked / disconnected / forced_stop)
  // NEVER touch any tab's mute state and NEVER flush suspicious/revoked tail audio.
  if (tryQuietMute && cap) {
    const check = await verifyOriginalTargetTab(cap);
    if (check.isOriginal) {
      const muted = await muteVerifiedOriginalTab(cap.targetTabId);
      mutedTabOnStop = muted;
      if (muted) {
        hints.push(
          "已在释放采集前保持原标签页静音，防止突然外放。如需恢复声音，请在 Chrome 标签栏右键该标签页选择「取消静音网站」或点击静音图标。"
        );
      } else {
        hints.push("受浏览器限制未能自动保持原标签页静音；建议停止前先在原标签页手动暂停播放器。");
      }
    } else if (
      check.reason === "navigated" ||
      check.reason === "loading" ||
      check.reason === "permission_lost"
    ) {
      effectiveDiscardTail = true;
      effectiveReasonCode = check.reason === "loading" ? "reload" : "navigation";
      hints.push(
        "停止前检测到原标签页已发生跳转、刷新或授权失效，未对其执行静音，并已舍弃尾部约 0.8 秒缓冲以防混入新页面声音。"
      );
    } else if (check.reason === "tab_missing") {
      effectiveReasonCode = "tab_closed";
    } else {
      hints.push("无法确认目标标签页仍停留在原页面，未自动静音，建议先手动暂停或静音目标播放器。");
    }
  } else if (reasonCode === "forced_stop" || reasonCode === "disconnected") {
    hints.push(
      "扩展未能完成正常尾段刷新，最后约 0.8 秒音频可能缺失，且未自动静音原标签页，请手动检查原标签页播放与静音状态。"
    );
  }

  // Clear active capture tracking and bound port reference BEFORE stopping offscreen so
  // planned port disconnect can never be misclassified as an unexpected crash.
  await saveSessionCapture(null);
  activeOffscreenPort = null;
  activeOffscreenPortCaptureId = "";

  // Always attempt safe stop + close unconditionally, even if getContexts reports 0.
  const stopResp = await sendOffscreenStopSafe({
    reasonCode: effectiveReasonCode,
    discardTail: effectiveDiscardTail,
    alreadyClosedSocket,
  });
  await closeOffscreenDocument();

  if (
    !effectiveDiscardTail &&
    !alreadyClosedSocket &&
    (!stopResp || !stopResp.ok || stopResp.flushIncomplete || !stopResp.ackReceived)
  ) {
    hints.push(
      "未能收到本机服务的完整尾段确认，最后约 0.8 秒音频可能未完整保存，请在听标工作台核对录音。"
    );
  }

  const message =
    (effectiveReasonCode === reasonCode && customMessage) ||
    STOP_MESSAGES[effectiveReasonCode] ||
    "已停止收听并保存。";
  await persistUiStatus({
    status: "stopped",
    statusMessage: message,
    lastError:
      effectiveReasonCode === "disconnected" || effectiveReasonCode === "forced_stop"
        ? message
        : "",
    sessionId: "",
    silenceAlert: false,
    silentSec: 0,
    backpressure: false,
    mutedTabOnStop,
    stopHint: hints.join(" "),
  });
}

async function startCaptureOnTabInternal(tab) {
  const cfg = await loadPairingConfig();

  // If already capturing or starting, clicking action toggles normal stop
  const existing = await restoreSessionCapture();
  if (existing || uiStatus.status === "capturing" || uiStatus.status === "starting") {
    await stopCaptureInternal({
      reasonCode: "manual",
      discardTail: false,
      tryQuietMute: true,
    });
    return;
  }

  // Require valid pairing BEFORE touching tabCapture
  if (!isPaired(cfg)) {
    const msg = cfg.revoked
      ? "扩展配对已在本机撤销，请前往本机 /static/extension.html 重新生成一次性配对串并在设置页重新配对。"
      : "尚未配对本机听标服务：请先在本机打开 /static/extension.html 生成一次性配对串，再到扩展设置页粘贴配对。";
    await persistUiStatus({
      status: "error",
      statusMessage: msg,
      lastError: msg,
      mutedTabOnStop: null,
      stopHint: "",
    });
    try {
      await chrome.runtime.openOptionsPage();
    } catch (_) {}
    return;
  }

  if (!tab || typeof tab.id !== "number") {
    await persistUiStatus({
      status: "error",
      statusMessage: "未能识别当前标签页，请在直播页面重试。",
      lastError: "未获取到当前活动标签页",
    });
    return;
  }

  if (isRestrictedTabUrl(tab.url)) {
    const msg = "当前页面为浏览器内置页面，无法采集音频；请切换到直播标签页后再点击扩展图标。";
    await persistUiStatus({
      status: "error",
      statusMessage: msg,
      lastError: msg,
    });
    return;
  }

  await persistUiStatus({
    status: "starting",
    statusMessage: "正在校验本机听标服务身份并启动静默采集…",
    lastError: "",
    sessionId: "",
    chunksSent: 0,
    samplesSent: 0,
    lastRms: 0,
    silenceAlert: false,
    silentSec: 0,
    backpressure: false,
    mutedTabOnStop: null,
    stopHint: "",
  });

  try {
    // 1. Obtain activeTab-scoped mediaStreamId synchronously on user click gesture
    const streamId = await new Promise((resolve, reject) => {
      chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id }, (id) => {
        if (chrome.runtime.lastError) {
          reject(new Error(chrome.runtime.lastError.message));
        } else if (!id) {
          reject(new Error("浏览器未返回标签页音频流标识"));
        } else {
          resolve(id);
        }
      });
    });

    // 2. Capture minimal local-only tab fingerprint for navigation detection (NEVER sent to backend)
    const captureId = P.randomHex(8);
    const initialHadUrl = typeof tab.url === "string" && tab.url.length > 0;
    const initialUrlHash = initialHadUrl ? await P.sha256Hex(tab.url) : null;
    const initialCap = {
      targetTabId: tab.id,
      captureId,
      offscreenInstanceId: "",
      sessionId: "",
      initialUrlHash,
      initialHadUrl,
      initialComplete: tab.status === "complete",
      startedAtMs: Date.now(),
    };
    await saveSessionCapture(initialCap, initialHadUrl ? tab.url : null);

    // 3. Ensure offscreen document exists and run mutual auth + idle check + audio capture
    await ensureOffscreenDocument();
    const resp = await chrome.runtime.sendMessage({
      target: "offscreen",
      type: "offscreen:start",
      captureId,
      streamId,
      roomId: selectedBilibiliRoomId(tab.url),
      port: cfg.port || P.DEFAULT_PORT,
      serverId: cfg.serverId,
      bindingId: cfg.bindingId,
      token: cfg.token,
      extensionId: chrome.runtime.id,
    });

    if (!resp || !resp.ok) {
      const code = resp?.code || "start_failed";
      const errText = resp?.error || "离屏音频采集启动失败";
      if (code === "auth_failed" || code === "pairing_revoked") {
        await savePairingConfig({ ...cfg, revoked: true });
      }
      throw new Error(errText);
    }

    await saveSessionCapture({
      ...initialCap,
      offscreenInstanceId: resp.offscreenInstanceId || "",
      sessionId: resp.sessionId || "",
    });

    await persistUiStatus({
      status: "capturing",
      statusMessage: "正在后台静默收听指定标签页（关闭或刷新听标工作台不影响继续录写）",
      lastError: "",
      sessionId: resp.sessionId || "",
      silenceAlert: false,
      silentSec: 0,
    });
  } catch (err) {
    const errMsg = String(err && err.message ? err.message : err);
    await saveSessionCapture(null);
    activeOffscreenPort = null;
    activeOffscreenPortCaptureId = "";
    await sendOffscreenStopSafe({
      reasonCode: "capture_failed",
      discardTail: true,
      alreadyClosedSocket: false,
    });
    await closeOffscreenDocument();
    await persistUiStatus({
      status: "error",
      statusMessage: `未能启动收听：${errMsg}`,
      lastError: errMsg,
      sessionId: "",
      silenceAlert: false,
      silentSec: 0,
    });
  }
}

// Only user-invoked action click or _execute_action shortcut can start capture
chrome.action.onClicked.addListener((tab) => {
  enqueueOp(() => startCaptureOnTabInternal(tab));
});

// Keepalive port listener strictly bound to each captureId so stale ports NEVER disturb new sessions
chrome.runtime.onConnect.addListener((port) => {
  const prefix = "tingbiao-offscreen:";
  if (!port || typeof port.name !== "string" || !port.name.startsWith(prefix)) return;
  const portCaptureId = port.name.slice(prefix.length);
  if (!portCaptureId) return;

  // Reject stale port connections from an older captureId without disturbing active capture
  if (activeCapture && activeCapture.captureId && portCaptureId !== activeCapture.captureId) {
    try {
      port.disconnect();
    } catch (_) {}
    return;
  }

  activeOffscreenPort = port;
  activeOffscreenPortCaptureId = portCaptureId;

  port.onDisconnect.addListener(() => {
    // Ignore stale ports already superseded by a newer capture or planned stop
    if (activeOffscreenPort !== port || activeOffscreenPortCaptureId !== portCaptureId) {
      return;
    }
    activeOffscreenPort = null;
    activeOffscreenPortCaptureId = "";

    enqueueOp(async () => {
      const cap = await restoreSessionCapture();
      // Only treat as unexpected crash if this EXACT captureId is still the active capture
      if (!cap || !cap.captureId || cap.captureId !== portCaptureId) {
        return;
      }
      if (uiStatus.status !== "capturing" && uiStatus.status !== "starting") {
        return;
      }
      await saveSessionCapture(null);
      // Ensure no zombie offscreen document continues streaming audio after crash reset
      await sendOffscreenStopSafe({
        reasonCode: "disconnected",
        discardTail: true,
        alreadyClosedSocket: false,
      });
      await closeOffscreenDocument();
      await persistUiStatus({
        status: "stopped",
        statusMessage: "离屏采集进程已意外退出，已自动复位并释放采集，可重新点击图标开始收听。",
        lastError: "离屏文档意外断开",
        sessionId: "",
        silenceAlert: false,
        silentSec: 0,
        backpressure: false,
        stopHint: "离屏采集进程意外退出，最后约 0.8 秒尾段可能未完整保存，且未自动静音原标签页。",
      });
    });
  });
});

// If the worker and the audio document disappear together, the next worker
// has no live port from which to observe the disconnect. Let a normal stop
// or track-ended handler finish first. A delayed event for an earlier
// capture must not stop a new session on the same tab.
if (chrome.tabCapture.onStatusChanged) {
  chrome.tabCapture.onStatusChanged.addListener(({ tabId, status }) => {
    if (status !== "stopped" && status !== "error") return;
    enqueueOp(async () => {
      const cap = await restoreSessionCapture();
      if (!cap || cap.targetTabId !== tabId || uiStatus.status !== "capturing") return;
      const expected = cap.captureId;
      setTimeout(() => {
        enqueueOp(async () => {
          const current = await restoreSessionCapture();
          if (!current || current.captureId !== expected || uiStatus.status !== "capturing") return;
          if (activeOffscreenPort && activeOffscreenPortCaptureId === expected) return;
          const pong = await pingOffscreen(250);
          if (pong && pong.capturing) return;
          const captures = await chrome.tabCapture.getCapturedTabs();
          if (captures.some(c => c.tabId === tabId && (c.status === "pending" || c.status === "active"))) return;
          await stopCaptureInternal({
            reasonCode: "disconnected",
            customMessage: "标签页采集意外结束，已停止收听。请检查录音，继续收听需重新点击扩展图标。",
            expectedCaptureId: expected,
            discardTail: true,
            alreadyClosedSocket: true,
          });
        });
      }, 400);
    });
  });
}

// Monitor ONLY the selected targetTabId for SPA URL changes, reload, same/cross-origin navigation
chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  enqueueOp(async () => {
    const cap = await restoreSessionCapture();
    if (!cap || tabId !== cap.targetTabId) return;

    // 1. Detect SPA pushState / replaceState / hashchange / URL change while activeTab holds
    const visibleUrl =
      typeof changeInfo.url === "string"
        ? changeInfo.url
        : typeof tab?.url === "string"
          ? tab.url
          : null;
    if (visibleUrl) {
      if (activeCaptureRawUrl && visibleUrl !== activeCaptureRawUrl) {
        await stopCaptureInternal({
          reasonCode: "navigation",
          discardTail: true,
          tryQuietMute: false,
          expectedCaptureId: cap.captureId,
        });
        return;
      }
      if (cap.initialUrlHash) {
        const currentHash = await P.sha256Hex(visibleUrl);
        if (currentHash !== cap.initialUrlHash) {
          await stopCaptureInternal({
            reasonCode: "navigation",
            discardTail: true,
            tryQuietMute: false,
            expectedCaptureId: cap.captureId,
          });
          return;
        }
      }
    }

    // 2. Detect cross-origin navigation (activeTab is revoked so tab.url disappears)
    if (cap.initialHadUrl && !visibleUrl) {
      await stopCaptureInternal({
        reasonCode: "navigation",
        discardTail: true,
        tryQuietMute: false,
        expectedCaptureId: cap.captureId,
      });
      return;
    }

    // 3. Detect reload or full-page navigation (DidStartLoading fires status="loading")
    if (changeInfo.status === "loading") {
      await stopCaptureInternal({
        reasonCode: "reload",
        discardTail: true,
        tryQuietMute: false,
        expectedCaptureId: cap.captureId,
      });
    }
  });
});

// Stop and save when target tab is closed (flush tail because tab died cleanly)
chrome.tabs.onRemoved.addListener((tabId) => {
  enqueueOp(async () => {
    const cap = await restoreSessionCapture();
    if (!cap || tabId !== cap.targetTabId) return;
    await stopCaptureInternal({
      reasonCode: "tab_closed",
      discardTail: false,
      tryQuietMute: false,
      expectedCaptureId: cap.captureId,
    });
  });
});

// Stop and discard tail when target tab is replaced (e.g. prerender swap)
chrome.tabs.onReplaced.addListener((_addedTabId, removedTabId) => {
  enqueueOp(async () => {
    const cap = await restoreSessionCapture();
    if (!cap || removedTabId !== cap.targetTabId) return;
    await stopCaptureInternal({
      reasonCode: "tab_replaced",
      discardTail: true,
      tryQuietMute: false,
      expectedCaptureId: cap.captureId,
    });
  });
});

// Internal messages strictly between extension pages (options.html / offscreen.html) and SW
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  // Reject any unexpected message not originating from this exact extension
  if (!sender || sender.id !== chrome.runtime.id) {
    return false;
  }
  if (!msg || typeof msg !== "object") return false;

  if (msg.type === "options:getState") {
    enqueueOp(async () => {
      const cfg = await loadPairingConfig();
      const cap = await restoreSessionCapture();
      // Sync live stats from offscreen when capturing so reopened options page is always accurate
      if (cap && uiStatus.status === "capturing") {
        const pong = await pingOffscreen(200);
        if (pong && pong.capturing && (!pong.captureId || pong.captureId === cap.captureId)) {
          await persistUiStatus({
            sessionId: pong.sessionId || uiStatus.sessionId,
            chunksSent: pong.chunksSent ?? uiStatus.chunksSent,
            samplesSent: pong.samplesSent ?? uiStatus.samplesSent,
            lastRms: pong.lastRms ?? uiStatus.lastRms,
            silenceAlert: Boolean(pong.silenceAlert),
            backpressure: Boolean(pong.backpressure),
          });
        }
      }
      return {
        ok: true,
        pairing: getPublicPairingInfo(cfg),
        uiStatus,
        extensionId: chrome.runtime.id,
      };
    })
      .then((res) => sendResponse(res))
      .catch((err) =>
        sendResponse({ ok: false, error: String(err && err.message ? err.message : err) })
      );
    return true;
  }

  if (msg.type === "options:pair") {
    enqueueOp(async () => {
      const port = P.validatePort(msg.port || P.DEFAULT_PORT);
      const pairCode = String(msg.pairCode || "");
      const newCfg = await P.pairWithLocalServer({
        port,
        pairCode,
        extensionId: chrome.runtime.id,
      });
      await savePairingConfig(newCfg);
      await persistUiStatus({
        status: "idle",
        statusMessage: "配对成功并已通过本机服务双向验证！现在可切换到直播标签页点击扩展图标开始收听。",
        lastError: "",
        mutedTabOnStop: null,
        stopHint: "",
      });
      return { ok: true, pairing: getPublicPairingInfo(newCfg), uiStatus };
    })
      .then((res) => sendResponse(res))
      .catch((err) =>
        sendResponse({ ok: false, error: String(err && err.message ? err.message : err) })
      );
    return true;
  }

  if (msg.type === "options:savePort") {
    enqueueOp(async () => {
      const port = P.validatePort(msg.port);
      const cfg = await loadPairingConfig();
      const updated = await savePairingConfig({ ...cfg, port });
      await refreshActionBadge();
      return { ok: true, pairing: getPublicPairingInfo(updated), uiStatus };
    })
      .then((res) => sendResponse(res))
      .catch((err) =>
        sendResponse({ ok: false, error: String(err && err.message ? err.message : err) })
      );
    return true;
  }

  if (msg.type === "options:verify") {
    enqueueOp(async () => {
      const cfg = await loadPairingConfig();
      if (!isPaired(cfg)) {
        throw new Error("当前尚未配对本机听标服务");
      }
      try {
        const res = await P.verifyLocalServer({
          port: cfg.port || P.DEFAULT_PORT,
          serverId: cfg.serverId,
          bindingId: cfg.bindingId,
          token: cfg.token,
          extensionId: chrome.runtime.id,
        });
        return { ok: true, busy: res.busy };
      } catch (err) {
        if (err && err.code === "auth_failed") {
          await savePairingConfig({ ...cfg, revoked: true });
          await refreshActionBadge();
        }
        throw err;
      }
    })
      .then((res) => sendResponse(res))
      .catch((err) =>
        sendResponse({ ok: false, error: String(err && err.message ? err.message : err) })
      );
    return true;
  }

  if (msg.type === "options:clearPairing") {
    enqueueOp(async () => {
      if (uiStatus.status === "capturing" || uiStatus.status === "starting") {
        await stopCaptureInternal({
          reasonCode: "manual",
          discardTail: false,
          tryQuietMute: true,
        });
      }
      const cfg = await loadPairingConfig();
      const cleared = await savePairingConfig({
        ...DEFAULT_PAIRING,
        port: cfg.port || P.DEFAULT_PORT,
      });
      await persistUiStatus({
        status: "idle",
        statusMessage: "已清除扩展本地配对凭据；如需再次使用，请在本机引导页重新配对。",
        lastError: "",
      });
      return { ok: true, pairing: getPublicPairingInfo(cleared), uiStatus };
    })
      .then((res) => sendResponse(res))
      .catch((err) =>
        sendResponse({ ok: false, error: String(err && err.message ? err.message : err) })
      );
    return true;
  }

  if (msg.type === "options:stop") {
    enqueueOp(async () => {
      await stopCaptureInternal({
        reasonCode: "manual",
        discardTail: false,
        tryQuietMute: true,
      });
      return { ok: true, uiStatus };
    })
      .then((res) => sendResponse(res))
      .catch((err) =>
        sendResponse({ ok: false, error: String(err && err.message ? err.message : err) })
      );
    return true;
  }

  if (msg.type === "offscreen:stats") {
    enqueueOp(async () => {
      const cap = await restoreSessionCapture();
      if (!cap || uiStatus.status !== "capturing") return;
      if (msg.captureId && cap.captureId && msg.captureId !== cap.captureId) return;
      await persistUiStatus({
        chunksSent: msg.chunksSent ?? uiStatus.chunksSent,
        samplesSent: msg.samplesSent ?? uiStatus.samplesSent,
        lastRms: msg.lastRms ?? uiStatus.lastRms,
        silenceAlert: Boolean(msg.silenceAlert),
        silentSec: Number(msg.silentSec || 0),
        backpressure: Boolean(msg.backpressure),
      });
    });
    sendResponse({ ok: true });
    return false;
  }

  if (msg.type === "offscreen:silence") {
    enqueueOp(async () => {
      const cap = await restoreSessionCapture();
      if (!cap || uiStatus.status !== "capturing") return;
      if (msg.captureId && cap.captureId && msg.captureId !== cap.captureId) return;
      const alert = Boolean(msg.silenceAlert);
      const sec = Number(msg.silentSec || 0);
      await persistUiStatus({
        silenceAlert: alert,
        silentSec: sec,
        statusMessage: alert
          ? `已连续静音超过 ${Math.max(10, sec)} 秒：请切回原直播标签页检查是否暂停、静音、登录失效或播放器受限`
          : "正在后台静默收听指定标签页（关闭或刷新听标工作台不影响继续录写）",
      });
    });
    sendResponse({ ok: true });
    return false;
  }

  if (msg.type === "offscreen:stopRequest") {
    // Workbench requested a normal graceful stop: use the exact same path as toolbar stop
    // (verify original tab A -> mute A only -> flush ~800ms tail -> send stop & await stop_ack).
    enqueueOp(() =>
      stopCaptureInternal({
        reasonCode: msg.reasonCode || "workbench_stop",
        discardTail: msg.flushTail === false,
        tryQuietMute: true,
        customMessage: "",
        alreadyClosedSocket: false,
        expectedSessionId: msg.sessionId || "",
        expectedCaptureId: msg.captureId || "",
      })
    );
    sendResponse({ ok: true });
    return false;
  }

  if (msg.type === "offscreen:forcedStop") {
    // Forced/timeout/shutdown stop: NEVER mute any tab and NEVER flush tail
    enqueueOp(() =>
      stopCaptureInternal({
        reasonCode: "forced_stop",
        discardTail: true,
        tryQuietMute: false,
        customMessage: msg.reason || STOP_MESSAGES.forced_stop,
        alreadyClosedSocket: true,
        expectedSessionId: msg.sessionId || "",
        expectedCaptureId: msg.captureId || "",
      })
    );
    sendResponse({ ok: true });
    return false;
  }

  if (msg.type === "offscreen:revoked") {
    // Pairing revoked: NEVER mute any tab and NEVER flush post-revocation tail
    enqueueOp(async () => {
      const cfg = await loadPairingConfig();
      await savePairingConfig({ ...cfg, revoked: true });
      await stopCaptureInternal({
        reasonCode: "revoked",
        discardTail: true,
        tryQuietMute: false,
        customMessage: msg.reason || STOP_MESSAGES.revoked,
        alreadyClosedSocket: true,
        expectedSessionId: msg.sessionId || "",
        expectedCaptureId: msg.captureId || "",
      });
    });
    sendResponse({ ok: true });
    return false;
  }

  if (msg.type === "offscreen:trackEnded") {
    enqueueOp(() =>
      stopCaptureInternal({
        reasonCode: "track_ended",
        discardTail: false,
        tryQuietMute: false,
        expectedSessionId: msg.sessionId || "",
        expectedCaptureId: msg.captureId || "",
      })
    );
    sendResponse({ ok: true });
    return false;
  }

  if (msg.type === "offscreen:disconnected" || msg.type === "offscreen:remoteError") {
    // Network/service failure: NEVER mute any tab and NEVER flush tail
    enqueueOp(() =>
      stopCaptureInternal({
        reasonCode: "disconnected",
        discardTail: true,
        tryQuietMute: false,
        customMessage: msg.error || msg.reason || STOP_MESSAGES.disconnected,
        alreadyClosedSocket: true,
        expectedSessionId: msg.sessionId || "",
        expectedCaptureId: msg.captureId || "",
      })
    );
    sendResponse({ ok: true });
    return false;
  }

  return false;
});

async function recoverOnBoot() {
  await saveSessionCapture(null);
  activeOffscreenPort = null;
  activeOffscreenPortCaptureId = "";
  await closeOffscreenDocument();
  await persistUiStatus({
    status: "idle",
    statusMessage: "待命：在直播标签页点击扩展图标或按 Control+Shift+U 开始静默收听",
    lastError: "",
    sessionId: "",
    silenceAlert: false,
    silentSec: 0,
    backpressure: false,
  });
}

chrome.runtime.onStartup.addListener(() => {
  enqueueOp(recoverOnBoot);
});

chrome.runtime.onInstalled.addListener(() => {
  enqueueOp(recoverOnBoot);
});

refreshActionBadge();

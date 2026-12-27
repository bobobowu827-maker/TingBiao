(() => {
  "use strict";

  const elBadge = document.getElementById("pair-badge");
  const elPort = document.getElementById("meta-port");
  const elBinding = document.getElementById("meta-binding");
  const elExtId = document.getElementById("meta-ext-id");
  const elSession = document.getElementById("meta-session");
  const elPairedAt = document.getElementById("meta-paired-at");
  const elLastSeen = document.getElementById("meta-last-seen");
  const elHintPort = document.getElementById("hint-port");

  const btnGenerate = document.getElementById("btn-generate-code");
  const btnRefresh = document.getElementById("btn-refresh");
  const btnRevoke = document.getElementById("btn-revoke");
  const btnCopy = document.getElementById("btn-copy-code");
  const btnHide = document.getElementById("btn-hide-code");

  const elBanner = document.getElementById("feedback-banner");
  const elPairBox = document.getElementById("pair-code-box");
  const elPairCode = document.getElementById("pair-code-value");
  const elCountdown = document.getElementById("pair-countdown");

  let activePairCode = "";
  let pairExpiresAtMs = 0;
  let countdownTimer = null;
  let pollTimer = null;

  function formatLocalTime(iso) {
    if (!iso) return "—";
    try {
      const d = new Date(iso);
      if (Number.isNaN(d.getTime())) return iso;
      return d.toLocaleString("zh-CN", { hour12: false });
    } catch (_) {
      return iso;
    }
  }

  function showBanner(text, level = "ok") {
    elBanner.textContent = text;
    elBanner.className = `banner banner-${level}`;
    elBanner.classList.remove("hidden");
  }

  function clearPairCodeDisplay() {
    activePairCode = "";
    pairExpiresAtMs = 0;
    elPairCode.textContent = "";
    elPairBox.classList.add("hidden");
    if (countdownTimer) {
      clearInterval(countdownTimer);
      countdownTimer = null;
    }
  }

  function updateCountdown() {
    if (!activePairCode || !pairExpiresAtMs) {
      clearPairCodeDisplay();
      return;
    }
    const leftSec = Math.max(0, Math.ceil((pairExpiresAtMs - Date.now()) / 1000));
    if (leftSec <= 0) {
      clearPairCodeDisplay();
      showBanner("刚才生成的一次性配对串已过期，如需配对请重新生成。", "warn");
      refreshStatus();
      return;
    }
    elCountdown.textContent = `剩余 ${leftSec} 秒`;
  }

  function renderStatus(data) {
    if (!data || typeof data !== "object") return;
    const portText = String(data.port || 18761);
    elPort.textContent = `127.0.0.1:${portText}`;
    elHintPort.textContent = portText;
    elBinding.textContent = data.binding_id || "未配对";
    elExtId.textContent = data.extension_id_masked || "—";
    elPairedAt.textContent = formatLocalTime(data.paired_at);
    elLastSeen.textContent = formatLocalTime(data.last_seen_at);

    if (data.active_extension_session_id) {
      elSession.textContent = `正在收听（${data.active_extension_session_id}）`;
    } else {
      elSession.textContent = "空闲";
    }

    if (data.paired) {
      btnRevoke.disabled = false;
      if (data.active_extension_session_id) {
        elBadge.textContent = "已配对 · 收听中";
        elBadge.className = "badge badge-active";
      } else {
        elBadge.textContent = "已配对";
        elBadge.className = "badge badge-ok";
      }
      // If a pending pair code was just consumed, clear it from screen automatically
      if (activePairCode && !data.has_pending_pair_code) {
        clearPairCodeDisplay();
        showBanner("配对已生效！一次性配对串已自动作废并清除。", "ok");
      }
    } else {
      btnRevoke.disabled = !data.has_pending_pair_code;
      if (data.has_pending_pair_code) {
        elBadge.textContent = "等待扩展完成配对";
        elBadge.className = "badge badge-warn";
      } else {
        elBadge.textContent = "未配对";
        elBadge.className = "badge badge-idle";
      }
    }
  }

  async function refreshStatus() {
    try {
      const resp = await fetch("/api/extension/status", {
        method: "GET",
        cache: "no-store",
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data = await resp.json();
      renderStatus(data);
    } catch (err) {
      showBanner(`无法读取本机扩展配对状态（${err.message || err}），请确认听标服务正在运行。`, "error");
    }
  }

  async function generatePairCode() {
    btnGenerate.disabled = true;
    try {
      const resp = await fetch("/api/extension/pair-code", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        cache: "no-store",
      });
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${resp.status}`);
      }
      const data = await resp.json();
      activePairCode = String(data.pair_code || "");
      const ttlSec = Number(data.expires_in_sec || 180);
      pairExpiresAtMs = Date.now() + ttlSec * 1000;
      elPairCode.textContent = activePairCode;
      elPairBox.classList.remove("hidden");
      if (countdownTimer) clearInterval(countdownTimer);
      updateCountdown();
      countdownTimer = setInterval(updateCountdown, 1000);
      renderStatus(data.status);
      showBanner("已生成一次性配对串，请在有效期内粘贴到 Chrome 扩展设置页完成配对。", "ok");
    } catch (err) {
      showBanner(`生成配对串失败：${err.message || err}`, "error");
    } finally {
      btnGenerate.disabled = false;
    }
  }

  async function revokePairing() {
    btnRevoke.disabled = true;
    try {
      const resp = await fetch("/api/extension/revoke", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        cache: "no-store",
      });
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${resp.status}`);
      }
      const data = await resp.json();
      clearPairCodeDisplay();
      renderStatus(data.status);
      if (data.stopped_session_id) {
        showBanner(
          `已撤销扩展配对，并立即停止保存了进行中的扩展会话（${data.stopped_session_id}）。`,
          "warn"
        );
      } else {
        showBanner("已撤销本机扩展配对；扩展须重新生成配对串才可再次连接。", "warn");
      }
    } catch (err) {
      showBanner(`撤销配对失败：${err.message || err}`, "error");
    } finally {
      refreshStatus();
    }
  }

  async function copyPairCode() {
    if (!activePairCode) return;
    try {
      await navigator.clipboard.writeText(activePairCode);
      showBanner("已复制一次性配对串，请粘贴到 Chrome 扩展设置页。", "ok");
    } catch (_) {
      const range = document.createRange();
      range.selectNodeContents(elPairCode);
      const sel = window.getSelection();
      if (sel) {
        sel.removeAllRanges();
        sel.addRange(range);
      }
      showBanner("已选中配对串，请按 Cmd+C / Ctrl+C 复制。", "warn");
    }
  }

  btnGenerate.addEventListener("click", generatePairCode);
  btnRefresh.addEventListener("click", refreshStatus);
  btnRevoke.addEventListener("click", revokePairing);
  btnCopy.addEventListener("click", copyPairCode);
  btnHide.addEventListener("click", clearPairCodeDisplay);

  refreshStatus();
  pollTimer = setInterval(refreshStatus, 4000);
  window.addEventListener("beforeunload", () => {
    if (countdownTimer) clearInterval(countdownTimer);
    if (pollTimer) clearInterval(pollTimer);
  });
})();

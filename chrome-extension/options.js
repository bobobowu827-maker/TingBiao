(() => {
  "use strict";

  const P = window.TingBiaoProtocol;

  const elBadge = document.getElementById("status-badge");
  const elStatusMsg = document.getElementById("status-message");
  const elSilenceBanner = document.getElementById("silence-banner");
  const elStopHint = document.getElementById("stop-hint-banner");
  const elKvSession = document.getElementById("kv-session");
  const elKvChunks = document.getElementById("kv-chunks");
  const elKvWs = document.getElementById("kv-ws");
  const elKvBinding = document.getElementById("kv-binding");

  const inputPort = document.getElementById("input-port");
  const inputPairCode = document.getElementById("input-pair-code");
  const pairForm = document.getElementById("pair-form");
  const btnSavePort = document.getElementById("btn-save-port");
  const btnOpenGuide = document.getElementById("btn-open-guide");
  const btnPair = document.getElementById("btn-pair");
  const btnVerify = document.getElementById("btn-verify");
  const btnClear = document.getElementById("btn-clear-pairing");
  const btnStop = document.getElementById("btn-stop");
  const elFeedback = document.getElementById("feedback");

  let currentPort = P.DEFAULT_PORT;
  let portDirty = false;

  function showFeedback(text, level = "ok") {
    elFeedback.textContent = text;
    elFeedback.className = `banner banner-${level}`;
    elFeedback.classList.remove("hidden");
  }

  function renderState(resp) {
    if (!resp || !resp.ok) return;
    const pairing = resp.pairing || {};
    const ui = resp.uiStatus || {};

    currentPort = pairing.port || P.DEFAULT_PORT;
    if (!portDirty) {
      inputPort.value = String(currentPort);
    }
    elKvWs.textContent = P.buildWsUrl(currentPort);
    elKvBinding.textContent = pairing.paired ? pairing.bindingId : pairing.revoked ? "已撤销（需重新配对）" : "未配对";
    elKvSession.textContent = ui.sessionId || "—";
    elKvChunks.textContent = String(ui.chunksSent || 0);
    elStatusMsg.textContent = ui.statusMessage || "待命";

    const isActive = ui.status === "capturing" || ui.status === "starting";
    btnStop.disabled = !isActive;
    btnVerify.disabled = !pairing.paired;

    if (ui.status === "capturing" && ui.silenceAlert) {
      elSilenceBanner.classList.remove("hidden");
      elSilenceBanner.textContent = `已连续静音超过 ${Math.max(10, ui.silentSec || 10)} 秒：请切回原直播标签页检查播放器是否暂停、静音、登录失效或存在播放器限制。`;
    } else {
      elSilenceBanner.classList.add("hidden");
    }

    if (ui.stopHint) {
      elStopHint.textContent = ui.stopHint;
      elStopHint.classList.remove("hidden");
    } else {
      elStopHint.classList.add("hidden");
    }

    if (ui.status === "capturing") {
      elBadge.textContent = ui.silenceAlert ? "收听中 · 静音告警" : "正在静默收听";
      elBadge.className = ui.silenceAlert ? "badge badge-warn" : "badge badge-active";
    } else if (!pairing.paired) {
      elBadge.textContent = pairing.revoked ? "配对已撤销" : "未配对";
      elBadge.className = "badge badge-warn";
    } else if (ui.status === "error") {
      elBadge.textContent = "异常";
      elBadge.className = "badge badge-error";
    } else {
      elBadge.textContent = "已配对 · 待命";
      elBadge.className = "badge badge-ok";
    }
  }

  function refresh() {
    chrome.runtime.sendMessage({ type: "options:getState" }, (resp) => {
      if (chrome.runtime.lastError) return;
      renderState(resp);
    });
  }

  inputPort.addEventListener("input", () => {
    portDirty = true;
  });

  btnSavePort.addEventListener("click", () => {
    let port;
    try {
      port = P.validatePort(inputPort.value);
    } catch (err) {
      showFeedback(err.message, "error");
      return;
    }
    chrome.runtime.sendMessage({ type: "options:savePort", port }, (resp) => {
      if (chrome.runtime.lastError || !resp?.ok) {
        showFeedback(resp?.error || "保存端口失败", "error");
        return;
      }
      portDirty = false;
      renderState(resp);
      showFeedback(`已保存本机端口为 ${port}（ws://127.0.0.1:${port}/ws/extension-audio）。`, "ok");
    });
  });

  btnOpenGuide.addEventListener("click", () => {
    let port = currentPort;
    try {
      port = P.validatePort(inputPort.value);
    } catch (_) {}
    chrome.tabs.create({ url: P.buildGuideUrl(port) });
  });

  pairForm.addEventListener("submit", (evt) => {
    evt.preventDefault();
    let port;
    try {
      port = P.validatePort(inputPort.value);
    } catch (err) {
      showFeedback(err.message, "error");
      return;
    }
    const pairCode = inputPairCode.value.trim();
    if (!pairCode) {
      showFeedback("请先从本机 /static/extension.html 复制一次性配对串并粘贴。", "warn");
      return;
    }
    btnPair.disabled = true;
    chrome.runtime.sendMessage({ type: "options:pair", port, pairCode }, (resp) => {
      btnPair.disabled = false;
      // Clear secret input immediately regardless of outcome
      inputPairCode.value = "";
      if (chrome.runtime.lastError || !resp?.ok) {
        showFeedback(resp?.error || "配对失败，请确认听标服务已启动且配对串未过期。", "error");
        refresh();
        return;
      }
      portDirty = false;
      renderState(resp);
      showFeedback("配对成功并完成本机服务双向校验！可以切回直播标签页点击扩展图标开始收听。", "ok");
    });
  });

  btnVerify.addEventListener("click", () => {
    btnVerify.disabled = true;
    chrome.runtime.sendMessage({ type: "options:verify" }, (resp) => {
      btnVerify.disabled = false;
      if (chrome.runtime.lastError || !resp?.ok) {
        showFeedback(resp?.error || "连接校验失败", "error");
        refresh();
        return;
      }
      showFeedback(
        resp.busy
          ? "连接与双向身份验证通过；当前听标服务正在进行另一场收听会话。"
          : "连接与双向身份验证通过，本机听标服务当前空闲，可随时开始收听。",
        "ok"
      );
      refresh();
    });
  });

  btnClear.addEventListener("click", () => {
    chrome.runtime.sendMessage({ type: "options:clearPairing" }, (resp) => {
      if (chrome.runtime.lastError || !resp?.ok) {
        showFeedback(resp?.error || "清除失败", "error");
        return;
      }
      renderState(resp);
      showFeedback("已清除扩展本地配对凭据；如需彻底撤销服务端绑定，请在本机引导页点「撤销配对」。", "warn");
    });
  });

  btnStop.addEventListener("click", () => {
    btnStop.disabled = true;
    chrome.runtime.sendMessage({ type: "options:stop" }, (resp) => {
      if (chrome.runtime.lastError || !resp?.ok) {
        showFeedback(resp?.error || "停止失败", "error");
      } else {
        showFeedback("已停止当前收听并保存。", "ok");
      }
      refresh();
    });
  });

  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName === "local" && (changes.uiStatus || changes.pairingConfig)) {
      refresh();
    }
  });

  refresh();
})();

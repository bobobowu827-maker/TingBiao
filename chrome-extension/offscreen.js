// Offscreen audio capture worker for TingBiao MV3 extension.
// - Connects ONLY to ws://127.0.0.1:<port>/ws/extension-audio
// - Verifies server identity & idle session_ready via mutual HMAC BEFORE capturing/sending audio
// - Uses real tabCapture audio-only stream + 16kHz AudioWorklet + zero-gain silent sink
// - Maintains an ~800ms delay hold buffer: flushed on normal stop, DISCARDED on navigation/reload/replace
// - Detects continuous silence (>10s) and reports status to service worker

(() => {
  "use strict";

  const P = self.TingBiaoProtocol;
  const TARGET_SAMPLE_RATE = 16000;
  const CHUNK_MS = 100;
  const HOLD_CHUNKS = 8; // 8 * 100ms = 800ms navigation safety buffer
  const SILENCE_RMS_THRESHOLD = 0.0015;
  const SILENCE_ALERT_MS = 10000;
  const STOP_ACK_TIMEOUT_MS = 500;
  const STOP_REQUEST_FALLBACK_MS = 1800;

  const offscreenInstanceId = P.randomHex(8);

  let keepalivePort = null;
  let keepaliveCaptureId = "";
  let mediaStream = null;
  let audioCtx = null;
  let sourceNode = null;
  let workletNode = null;
  let silentGain = null;
  let ws = null;
  let statsTimer = null;
  let stopRequestFallbackTimer = null;

  let capturing = false;
  let verifiedServer = false;
  let activeCaptureId = "";
  let sessionId = null;
  let chunksSent = 0;
  let samplesSent = 0;
  let lastRms = 0;
  let lastNonSilentAtMs = 0;
  let silenceAlert = false;
  let backpressure = false;
  let pendingChunks = [];
  let stopInProgress = false;

  function ensureKeepalivePort(captureId) {
    const targetId = String(captureId || "");
    if (!targetId) return;
    if (keepalivePort && keepaliveCaptureId === targetId) return;
    disconnectKeepalivePort();
    try {
      const port = chrome.runtime.connect({ name: `tingbiao-offscreen:${targetId}` });
      keepalivePort = port;
      keepaliveCaptureId = targetId;
      port.onDisconnect.addListener(() => {
        if (keepalivePort === port) {
          keepalivePort = null;
          keepaliveCaptureId = "";
        }
      });
      try {
        port.postMessage({
          type: "offscreen:bound",
          captureId: targetId,
          sessionId: sessionId || "",
          offscreenInstanceId,
        });
      } catch (_) {}
    } catch (_) {
      keepalivePort = null;
      keepaliveCaptureId = "";
    }
  }

  function disconnectKeepalivePort() {
    const port = keepalivePort;
    keepalivePort = null;
    keepaliveCaptureId = "";
    if (!port) return;
    try {
      port.disconnect();
    } catch (_) {}
  }

  function notifyBackground(payload) {
    chrome.runtime.sendMessage(payload).catch(() => {});
  }

  function releaseMediaResources() {
    capturing = false;
    verifiedServer = false;
    pendingChunks = [];
    if (statsTimer) {
      clearInterval(statsTimer);
      statsTimer = null;
    }
    if (stopRequestFallbackTimer) {
      clearTimeout(stopRequestFallbackTimer);
      stopRequestFallbackTimer = null;
    }
    try {
      if (workletNode) {
        workletNode.port.onmessage = null;
        workletNode.disconnect();
      }
    } catch (_) {}
    try {
      if (sourceNode) sourceNode.disconnect();
    } catch (_) {}
    try {
      if (silentGain) silentGain.disconnect();
    } catch (_) {}
    try {
      if (audioCtx) audioCtx.close();
    } catch (_) {}
    try {
      if (mediaStream) {
        for (const track of mediaStream.getTracks()) {
          track.stop();
        }
      }
    } catch (_) {}

    workletNode = null;
    sourceNode = null;
    silentGain = null;
    audioCtx = null;
    mediaStream = null;
  }

  function closeSocket(code = 1000, reason = "capture_stopped") {
    const socket = ws;
    ws = null;
    if (!socket) return;
    socket.onclose = null;
    socket.onerror = null;
    socket.onmessage = null;
    try {
      if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) {
        socket.close(code, reason);
      }
    } catch (_) {}
  }

  async function stopCapture({ reasonCode = "manual", discardTail = false } = {}) {
    if (stopInProgress) {
      return {
        ok: true,
        chunksSent,
        samplesSent,
        flushedChunks: 0,
        flushIncomplete: false,
        ackReceived: false,
      };
    }
    stopInProgress = true;
    let flushedChunks = 0;
    let flushIncomplete = false;
    let ackReceived = false;
    try {
      if (stopRequestFallbackTimer) {
        clearTimeout(stopRequestFallbackTimer);
        stopRequestFallbackTimer = null;
      }
      // Stop accepting new frames from worklet immediately
      if (workletNode) {
        try {
          workletNode.port.onmessage = null;
        } catch (_) {}
      }

      const hadBufferedTail = pendingChunks.length > 0;
      const socket = ws;
      if (socket && socket.readyState === WebSocket.OPEN && verifiedServer) {
        if (discardTail) {
          // Drop the ~800ms tail buffer so suspicious/post-navigation/revoked audio is never sent
          pendingChunks = [];
        } else {
          // Normal stop (toolbar or workbench): flush buffered tail audio before sending stop
          while (pendingChunks.length > 0) {
            const buf = pendingChunks.shift();
            if (!buf) continue;
            if (socket.readyState !== WebSocket.OPEN || !verifiedServer) {
              flushIncomplete = true;
              pendingChunks = [];
              break;
            }
            try {
              socket.send(buf);
              chunksSent += 1;
              samplesSent += buf.byteLength / 2;
              flushedChunks += 1;
            } catch (_) {
              flushIncomplete = true;
              pendingChunks = [];
              break;
            }
          }
        }

        // Send safe reason_code stop notification and await bounded stop_ack
        if (socket.readyState === WebSocket.OPEN && verifiedServer) {
          ackReceived = await new Promise((resolve) => {
            let finished = false;
            const finish = (acked) => {
              if (finished) return;
              finished = true;
              clearTimeout(ackTimer);
              socket.removeEventListener("message", onAck);
              socket.removeEventListener("close", onClose);
              resolve(Boolean(acked));
            };
            const ackTimer = setTimeout(() => finish(false), STOP_ACK_TIMEOUT_MS);
            const onAck = (evt) => {
              if (typeof evt.data !== "string") return;
              try {
                const parsed = JSON.parse(evt.data);
                if (parsed && parsed.type === "stop_ack") {
                  finish(true);
                }
              } catch (_) {}
            };
            const onClose = () => finish(false);
            socket.addEventListener("message", onAck);
            socket.addEventListener("close", onClose);
            try {
              socket.send(
                JSON.stringify({
                  type: "stop",
                  reason_code: reasonCode,
                  discard_tail: Boolean(discardTail),
                })
              );
            } catch (_) {
              finish(false);
            }
          });
        }
      } else if (!discardTail && hadBufferedTail) {
        flushIncomplete = true;
      }

      closeSocket(1000, reasonCode);
      releaseMediaResources();
      disconnectKeepalivePort();
      return {
        ok: true,
        chunksSent,
        samplesSent,
        flushedChunks,
        flushIncomplete,
        ackReceived,
      };
    } finally {
      activeCaptureId = "";
      sessionId = null;
      stopInProgress = false;
    }
  }

  async function authenticateAndReserveSession({
    port,
    serverId,
    bindingId,
    token,
    extensionId,
  }) {
    const socket = await P.openLoopbackWs(port, 5000);
    try {
      const hello = await P.waitNextJsonMessage(socket, 5000);
      if (
        !hello ||
        hello.type !== "hello" ||
        hello.protocol !== P.PROTOCOL_VERSION ||
        typeof hello.server_id !== "string" ||
        typeof hello.server_nonce !== "string"
      ) {
        throw new Error("目标端口运行的服务不是受支持的听标服务");
      }
      if (!P.constantTimeEqual(hello.server_id, String(serverId || ""))) {
        const err = new Error("本机服务身份与已配对的听标服务不匹配，已阻止发送音频，请确认端口或重新配对");
        err.code = "server_mismatch";
        throw err;
      }

      const clientNonce = P.randomHex(32);
      const clientProof = await P.computeAuthClientProof({
        token,
        serverId: hello.server_id,
        bindingId,
        extensionId,
        serverNonce: hello.server_nonce,
        clientNonce,
        action: "capture",
      });

      socket.send(
        JSON.stringify({
          type: "auth",
          action: "capture",
          binding_id: bindingId,
          client_nonce: clientNonce,
          client_proof: clientProof,
          sample_rate: TARGET_SAMPLE_RATE,
          fmt: "int16",
        })
      );

      const resp = await P.waitNextJsonMessage(socket, 5000);
      if (!resp || resp.type !== "session_ready") {
        const err = new Error(resp?.message || "本机听标服务拒绝了本次收听请求");
        err.code = resp?.code || "start_rejected";
        throw err;
      }

      const expectedServerProof = await P.computeAuthServerProof({
        token,
        serverId: hello.server_id,
        bindingId,
        extensionId,
        serverNonce: hello.server_nonce,
        clientNonce,
        action: "capture",
      });
      if (!P.constantTimeEqual(expectedServerProof, String(resp.server_proof || ""))) {
        const err = new Error("本机服务双向证明校验失败，已阻止传输任何音频");
        err.code = "server_proof_invalid";
        throw err;
      }

      return {
        socket,
        sessionId: String(resp.session_id || ""),
        sourceLabel: String(resp.source_label || "扩展收听 · 指定标签页"),
      };
    } catch (err) {
      try {
        socket.close(1008, "handshake_failed");
      } catch (_) {}
      throw err;
    }
  }

  async function startCapture({
    captureId,
    streamId,
    roomId,
    port,
    serverId,
    bindingId,
    token,
    extensionId,
  }) {
    // Only tear down previous resources if a prior capture actually existed;
    // never create/disconnect a throwaway keepalive port during normal initialization.
    if (capturing || ws || mediaStream || audioCtx || keepalivePort) {
      await stopCapture({ reasonCode: "manual", discardTail: true });
    }

    const thisCaptureId = String(captureId || P.randomHex(8));
    activeCaptureId = thisCaptureId;
    chunksSent = 0;
    samplesSent = 0;
    lastRms = 0;
    silenceAlert = false;
    backpressure = false;
    pendingChunks = [];

    // 1. Authenticate with local TingBiao backend, verify mutual server proof, and confirm idle FIRST.
    const handshake = await authenticateAndReserveSession({
      port,
      serverId,
      bindingId,
      token,
      extensionId,
    });
    ws = handshake.socket;
    sessionId = handshake.sessionId;
    verifiedServer = true;

    // This is deliberately NOT part of the auth request. The peer must first
    // prove its identity. Send at most one numeric ID, before the first PCM frame.
    if (typeof roomId === "string" && /^[1-9][0-9]{0,11}$/.test(roomId)) {
      ws.send(JSON.stringify({ type: "bilibili_room", room_id: roomId }));
    }

    // 2. Attach live backend control message listener (workbench stop / revocation / backpressure).
    ws.onmessage = (evt) => {
      if (typeof evt.data !== "string") return;
      let msg;
      try {
        msg = JSON.parse(evt.data);
      } catch (_) {
        return;
      }
      if (!msg || typeof msg !== "object") return;

      if (msg.type === "backpressure") {
        backpressure = Boolean(msg.data && msg.data.backpressure);
        return;
      }

      if (msg.type === "revoked") {
        // Pairing revoked: NEVER flush tail; halt immediately and release everything
        const activeSid = sessionId || "";
        const capId = activeCaptureId;
        verifiedServer = false;
        pendingChunks = [];
        closeSocket(1008, "pairing_revoked");
        releaseMediaResources();
        notifyBackground({
          type: "offscreen:revoked",
          captureId: capId,
          sessionId: activeSid,
          reason: msg.reason || "扩展配对已在本机撤销，已立即停止收听",
        });
        return;
      }

      if (msg.type === "stop_request") {
        // Workbench requested a normal graceful stop:
        // Ignore stale requests for a different session_id; stop enqueuing new worklet frames,
        // keep WS & pendingChunks intact, and route through background's exact normal-stop path
        // (verify original tab A -> mute A only -> flush ~800ms tail -> send stop & await stop_ack).
        if (stopInProgress) return;
        if (msg.session_id && sessionId && msg.session_id !== sessionId) return;
        if (workletNode) {
          try {
            workletNode.port.onmessage = null;
          } catch (_) {}
        }
        const activeSid = msg.session_id || sessionId || "";
        const capId = activeCaptureId;
        notifyBackground({
          type: "offscreen:stopRequest",
          captureId: capId,
          sessionId: activeSid,
          reasonCode: msg.reason_code || "workbench_stop",
          flushTail: msg.flush_tail !== false,
          reason: msg.reason || "听标工作台请求正常停止并保存本次收听",
        });
        if (stopRequestFallbackTimer) clearTimeout(stopRequestFallbackTimer);
        stopRequestFallbackTimer = setTimeout(() => {
          // Safety fallback if SW cannot respond: never flush unverified tail, release cleanly
          verifiedServer = false;
          pendingChunks = [];
          closeSocket(1000, "stop_fallback");
          releaseMediaResources();
          notifyBackground({
            type: "offscreen:forcedStop",
            captureId: capId,
            sessionId: activeSid,
            code: "stop_fallback",
            reason: "工作台停止响应超时，已安全释放采集，最后约 0.8 秒尾段可能缺失。",
          });
        }, STOP_REQUEST_FALLBACK_MS);
        return;
      }

      if (msg.type === "stopped") {
        // Forced/timeout/shutdown stop from backend: NEVER flush tail, release immediately
        const activeSid = sessionId || "";
        const capId = activeCaptureId;
        verifiedServer = false;
        pendingChunks = [];
        closeSocket(1000, msg.code || "session_stopped");
        releaseMediaResources();
        notifyBackground({
          type: "offscreen:forcedStop",
          captureId: capId,
          sessionId: activeSid,
          code: msg.code || "session_stopped",
          reason: msg.reason || "本机听标服务已强制停止本次收听，最后约 0.8 秒尾段可能缺失。",
        });
        return;
      }

      if (msg.type === "error") {
        const activeSid = sessionId || "";
        const capId = activeCaptureId;
        verifiedServer = false;
        pendingChunks = [];
        closeSocket(1008, msg.code || "server_error");
        releaseMediaResources();
        notifyBackground({
          type: "offscreen:remoteError",
          captureId: capId,
          sessionId: activeSid,
          code: msg.code || "server_error",
          error: msg.message || "本机听标服务中止了本次收听",
        });
      }
    };

    ws.onclose = (evt) => {
      if (stopInProgress || !capturing) return;
      const activeSid = sessionId || "";
      const capId = activeCaptureId;
      const reason = evt.reason || "";
      verifiedServer = false;
      pendingChunks = [];
      releaseMediaResources();
      ws = null;
      if (reason === "pairing_revoked") {
        notifyBackground({
          type: "offscreen:revoked",
          captureId: capId,
          sessionId: activeSid,
          reason: "扩展配对已撤销，已停止收听",
        });
      } else {
        notifyBackground({
          type: "offscreen:disconnected",
          captureId: capId,
          sessionId: activeSid,
          code: evt.code,
          reason: "与本机听标服务的连接已断开，已释放标签页采集",
        });
      }
    };

    ws.onerror = () => {
      // onclose handles cleanup cleanly
    };

    // 3. Only AFTER server identity + idle session_ready are verified, start audio-only tab capture.
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          mandatory: {
            chromeMediaSource: "tab",
            chromeMediaSourceId: streamId,
          },
        },
        video: false,
      });

      const audioTracks = mediaStream.getAudioTracks();
      const videoTracks = mediaStream.getVideoTracks();
      if (audioTracks.length === 0 || videoTracks.length > 0) {
        throw new Error("未能获取到仅包含音频的标签页音轨");
      }

      const audioTrack = audioTracks[0];
      audioTrack.addEventListener("ended", () => {
        if (stopInProgress) return;
        notifyBackground({
          type: "offscreen:trackEnded",
          captureId: thisCaptureId,
          sessionId: sessionId || "",
          reason: "浏览器已结束标签页音频采集",
        });
      });

      audioCtx = new AudioContext({ sampleRate: TARGET_SAMPLE_RATE });
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      await audioCtx.audioWorklet.addModule(chrome.runtime.getURL("pcm-worklet.js"));

      sourceNode = audioCtx.createMediaStreamSource(mediaStream);
      workletNode = new AudioWorkletNode(audioCtx, "tingbiao-pcm-processor", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
        processorOptions: {
          chunkSamples: Math.round((audioCtx.sampleRate * CHUNK_MS) / 1000),
        },
      });

      // Zero-gain sink keeps WebAudio pulling while guaranteeing zero speaker output.
      silentGain = audioCtx.createGain();
      silentGain.gain.value = 0.0;

      sourceNode.connect(workletNode);
      workletNode.connect(silentGain);
      silentGain.connect(audioCtx.destination);

      lastNonSilentAtMs = Date.now();
      capturing = true;
      // Bind ONE keepalive port to this exact captureId only after audio capture is live.
      ensureKeepalivePort(thisCaptureId);

      workletNode.port.onmessage = (event) => {
        if (!capturing || !verifiedServer) return;
        const buf = event.data;
        if (!(buf instanceof ArrayBuffer)) return;

        const pcm = new Int16Array(buf);
        let sumSq = 0;
        for (let i = 0; i < pcm.length; i++) {
          const v = pcm[i] / 32768.0;
          sumSq += v * v;
        }
        lastRms = Math.sqrt(sumSq / Math.max(1, pcm.length));

        const now = Date.now();
        if (lastRms >= SILENCE_RMS_THRESHOLD) {
          lastNonSilentAtMs = now;
          if (silenceAlert) {
            silenceAlert = false;
            notifyBackground({
              type: "offscreen:silence",
              captureId: thisCaptureId,
              sessionId: sessionId || "",
              silenceAlert: false,
              silentSec: 0,
            });
          }
        } else if (!silenceAlert && now - lastNonSilentAtMs >= SILENCE_ALERT_MS) {
          silenceAlert = true;
          notifyBackground({
            type: "offscreen:silence",
            captureId: thisCaptureId,
            sessionId: sessionId || "",
            silenceAlert: true,
            silentSec: Math.floor((now - lastNonSilentAtMs) / 1000),
          });
        }

        // Hold the most recent ~800ms in memory so navigation/reload can discard it cleanly.
        pendingChunks.push(buf);
        while (pendingChunks.length > HOLD_CHUNKS) {
          const oldest = pendingChunks.shift();
          if (oldest && ws && ws.readyState === WebSocket.OPEN && verifiedServer) {
            ws.send(oldest);
            chunksSent += 1;
            samplesSent += oldest.byteLength / 2;
          }
        }
      };

      statsTimer = setInterval(() => {
        if (!capturing || stopInProgress || activeCaptureId !== thisCaptureId) return;
        // A worker restart can sever the control port without interrupting
        // audio. Rebind only if that port was lost; never restart capture.
        ensureKeepalivePort(thisCaptureId);
        const silentSec =
          lastRms >= SILENCE_RMS_THRESHOLD
            ? 0
            : Math.floor((Date.now() - lastNonSilentAtMs) / 1000);
        if (!silenceAlert && silentSec >= Math.floor(SILENCE_ALERT_MS / 1000)) {
          silenceAlert = true;
          notifyBackground({
            type: "offscreen:silence",
            captureId: thisCaptureId,
            sessionId: sessionId || "",
            silenceAlert: true,
            silentSec,
          });
        }
        notifyBackground({
          type: "offscreen:stats",
          captureId: thisCaptureId,
          sessionId: sessionId || "",
          chunksSent,
          samplesSent,
          lastRms,
          silenceAlert,
          silentSec,
          backpressure,
        });
      }, 1000);

      return {
        ok: true,
        captureId: thisCaptureId,
        offscreenInstanceId,
        sessionId,
        sampleRate: audioCtx.sampleRate,
        sourceLabel: handshake.sourceLabel,
      };
    } catch (err) {
      await stopCapture({ reasonCode: "capture_failed", discardTail: true });
      throw err;
    }
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || msg.target !== "offscreen") return false;

    if (msg.type === "offscreen:ping") {
      sendResponse({
        ok: true,
        alive: true,
        offscreenInstanceId,
        captureId: activeCaptureId,
        capturing,
        sessionId: sessionId || "",
        chunksSent,
        samplesSent,
        lastRms,
        silenceAlert,
        backpressure,
      });
      return false;
    }

    if (msg.type === "offscreen:start") {
      startCapture(msg)
        .then((res) => sendResponse(res))
        .catch((err) => {
          sendResponse({
            ok: false,
            code: err && err.code ? err.code : "capture_error",
            error: String(err && err.message ? err.message : err),
          });
        });
      return true;
    }

    if (msg.type === "offscreen:stop") {
      stopCapture({
        reasonCode: msg.reasonCode || "manual",
        discardTail: Boolean(msg.discardTail),
      })
        .then((res) => sendResponse(res))
        .catch((err) => sendResponse({ ok: false, error: String(err) }));
      return true;
    }

    return false;
  });
})();

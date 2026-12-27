// Shared cryptographic pairing and strict loopback WebSocket protocol helpers.
// Uses only browser standard Web Crypto API (HMAC-SHA256) and strictly binds to ws://127.0.0.1:<port>/ws/extension-audio.

(function initTingBiaoProtocol(root) {
  "use strict";

  const PROTOCOL_VERSION = 1;
  const DEFAULT_PORT = 18761;
  const WS_PATH = "/ws/extension-audio";
  const PAIR_CODE_RE = /^TB1\.([0-9a-f]{16})\.([0-9a-f]{48})$/;
  const EXTENSION_ID_RE = /^[a-p]{32}$/;

  const encoder = new TextEncoder();

  function validatePort(raw) {
    const num = Number(raw);
    if (!Number.isInteger(num) || num < 1 || num > 65535) {
      throw new Error("本机端口必须为 1–65535 之间的整数");
    }
    return num;
  }

  function buildWsUrl(port) {
    const validPort = validatePort(port);
    return `ws://127.0.0.1:${validPort}${WS_PATH}`;
  }

  function buildGuideUrl(port) {
    const validPort = validatePort(port);
    return `http://127.0.0.1:${validPort}/static/extension.html`;
  }

  function parsePairCode(raw) {
    if (typeof raw !== "string") return null;
    const trimmed = raw.trim();
    const match = PAIR_CODE_RE.exec(trimmed);
    if (!match) return null;
    return { pairId: match[1], pairSecret: match[2] };
  }

  function bytesToHex(bytes) {
    let out = "";
    for (let i = 0; i < bytes.length; i++) {
      out += bytes[i].toString(16).padStart(2, "0");
    }
    return out;
  }

  function randomHex(byteLength = 32) {
    const buf = new Uint8Array(byteLength);
    crypto.getRandomValues(buf);
    return bytesToHex(buf);
  }

  async function sha256Hex(text) {
    const digest = await crypto.subtle.digest("SHA-256", encoder.encode(String(text || "")));
    return bytesToHex(new Uint8Array(digest));
  }

  async function hmacSha256Hex(secretKey, message) {
    const key = await crypto.subtle.importKey(
      "raw",
      encoder.encode(secretKey),
      { name: "HMAC", hash: "SHA-256" },
      false,
      ["sign"]
    );
    const sig = await crypto.subtle.sign("HMAC", key, encoder.encode(message));
    return bytesToHex(new Uint8Array(sig));
  }

  function constantTimeEqual(a, b) {
    if (typeof a !== "string" || typeof b !== "string") return false;
    if (a.length !== b.length) return false;
    let diff = 0;
    for (let i = 0; i < a.length; i++) {
      diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
    }
    return diff === 0;
  }

  function computePairClientProof({
    pairSecret,
    serverId,
    serverNonce,
    clientNonce,
    extensionId,
    pairId,
  }) {
    const msg =
      `tingbiao-pair-client|${PROTOCOL_VERSION}|${serverId}|${serverNonce}|` +
      `${clientNonce}|${extensionId}|${pairId}`;
    return hmacSha256Hex(pairSecret, msg);
  }

  function computePairServerProof({
    pairSecret,
    serverId,
    bindingId,
    extensionId,
    serverNonce,
    clientNonce,
  }) {
    const msg =
      `tingbiao-pair-server|${PROTOCOL_VERSION}|${serverId}|${bindingId}|` +
      `${extensionId}|${serverNonce}|${clientNonce}`;
    return hmacSha256Hex(pairSecret, msg);
  }

  function deriveBindingToken({
    pairSecret,
    serverId,
    bindingId,
    extensionId,
    serverNonce,
    clientNonce,
  }) {
    const msg =
      `tingbiao-derive-token|${PROTOCOL_VERSION}|${serverId}|${bindingId}|` +
      `${extensionId}|${serverNonce}|${clientNonce}`;
    return hmacSha256Hex(pairSecret, msg);
  }

  function computeAuthClientProof({
    token,
    serverId,
    bindingId,
    extensionId,
    serverNonce,
    clientNonce,
    action,
  }) {
    const msg =
      `tingbiao-auth-client|${PROTOCOL_VERSION}|${serverId}|${bindingId}|` +
      `${extensionId}|${serverNonce}|${clientNonce}|${action}`;
    return hmacSha256Hex(token, msg);
  }

  function computeAuthServerProof({
    token,
    serverId,
    bindingId,
    extensionId,
    serverNonce,
    clientNonce,
    action,
  }) {
    const msg =
      `tingbiao-auth-server|${PROTOCOL_VERSION}|${serverId}|${bindingId}|` +
      `${extensionId}|${serverNonce}|${clientNonce}|${action}`;
    return hmacSha256Hex(token, msg);
  }

  function openLoopbackWs(port, timeoutMs = 5000) {
    const wsUrl = buildWsUrl(port);
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      let settled = false;
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        try {
          ws.close();
        } catch (_) {}
        reject(new Error(`连接本机听标服务超时（127.0.0.1:${port}），请确认听标服务已启动`));
      }, timeoutMs);

      ws.addEventListener(
        "open",
        () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          resolve(ws);
        },
        { once: true }
      );
      ws.addEventListener(
        "error",
        () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          reject(new Error(`无法连接本机听标服务（127.0.0.1:${port}），请确认服务已启动且端口一致`));
        },
        { once: true }
      );
    });
  }

  function waitNextJsonMessage(ws, timeoutMs = 5000) {
    return new Promise((resolve, reject) => {
      let done = false;
      const cleanup = () => {
        clearTimeout(timer);
        ws.removeEventListener("message", onMessage);
        ws.removeEventListener("close", onClose);
        ws.removeEventListener("error", onError);
      };
      const timer = setTimeout(() => {
        if (done) return;
        done = true;
        cleanup();
        reject(new Error("等待本机听标服务响应超时"));
      }, timeoutMs);
      const onMessage = (evt) => {
        if (done) return;
        if (typeof evt.data !== "string") return;
        done = true;
        cleanup();
        try {
          resolve(JSON.parse(evt.data));
        } catch (_) {
          reject(new Error("本机服务返回了无法解析的消息格式"));
        }
      };
      const onClose = (evt) => {
        if (done) return;
        done = true;
        cleanup();
        reject(new Error(evt.reason ? `本机服务关闭了连接（${evt.reason}）` : "本机服务关闭了连接"));
      };
      const onError = () => {
        if (done) return;
        done = true;
        cleanup();
        reject(new Error("与本机服务通信时发生连接错误"));
      };
      ws.addEventListener("message", onMessage);
      ws.addEventListener("close", onClose);
      ws.addEventListener("error", onError);
    });
  }

  async function pairWithLocalServer({ port, pairCode, extensionId }) {
    const validPort = validatePort(port);
    if (!EXTENSION_ID_RE.test(String(extensionId || ""))) {
      throw new Error("扩展标识格式无效");
    }
    const parsed = parsePairCode(pairCode);
    if (!parsed) {
      throw new Error("配对串格式不正确，请从本机 /static/extension.html 完整复制一次性配对串");
    }

    const ws = await openLoopbackWs(validPort);
    try {
      const hello = await waitNextJsonMessage(ws);
      if (
        !hello ||
        hello.type !== "hello" ||
        hello.protocol !== PROTOCOL_VERSION ||
        typeof hello.server_id !== "string" ||
        typeof hello.server_nonce !== "string"
      ) {
        throw new Error("端口上的服务不是受支持的听标服务");
      }

      const clientNonce = randomHex(32);
      const clientProof = await computePairClientProof({
        pairSecret: parsed.pairSecret,
        serverId: hello.server_id,
        serverNonce: hello.server_nonce,
        clientNonce,
        extensionId,
        pairId: parsed.pairId,
      });

      ws.send(
        JSON.stringify({
          type: "pair_request",
          pair_id: parsed.pairId,
          client_nonce: clientNonce,
          client_proof: clientProof,
        })
      );

      const resp = await waitNextJsonMessage(ws);
      if (!resp || resp.type !== "pair_ok") {
        throw new Error(resp?.message || "配对未通过，请重新生成一次性配对串");
      }

      const expectedServerProof = await computePairServerProof({
        pairSecret: parsed.pairSecret,
        serverId: hello.server_id,
        bindingId: resp.binding_id,
        extensionId,
        serverNonce: hello.server_nonce,
        clientNonce,
      });
      if (!constantTimeEqual(expectedServerProof, String(resp.server_proof || ""))) {
        throw new Error("本机服务双向身份证明校验失败，已拒绝保存凭据");
      }

      const token = await deriveBindingToken({
        pairSecret: parsed.pairSecret,
        serverId: hello.server_id,
        bindingId: resp.binding_id,
        extensionId,
        serverNonce: hello.server_nonce,
        clientNonce,
      });

      return {
        port: validPort,
        serverId: hello.server_id,
        bindingId: resp.binding_id,
        token,
        pairedAt: new Date().toISOString(),
        revoked: false,
      };
    } finally {
      try {
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
          ws.close(1000, "done");
        }
      } catch (_) {}
    }
  }

  async function verifyLocalServer({ port, serverId, bindingId, token, extensionId }) {
    const validPort = validatePort(port);
    const ws = await openLoopbackWs(validPort);
    try {
      const hello = await waitNextJsonMessage(ws);
      if (!hello || hello.type !== "hello" || typeof hello.server_id !== "string") {
        throw new Error("端口上的服务不是听标服务");
      }
      if (!constantTimeEqual(hello.server_id, String(serverId || ""))) {
        throw new Error("检测到该端口的服务身份与已配对的听标实例不匹配，请核对端口或重新配对");
      }

      const clientNonce = randomHex(32);
      const clientProof = await computeAuthClientProof({
        token,
        serverId: hello.server_id,
        bindingId,
        extensionId,
        serverNonce: hello.server_nonce,
        clientNonce,
        action: "verify",
      });

      ws.send(
        JSON.stringify({
          type: "auth",
          action: "verify",
          binding_id: bindingId,
          client_nonce: clientNonce,
          client_proof: clientProof,
        })
      );

      const resp = await waitNextJsonMessage(ws);
      if (!resp || resp.type !== "auth_ok") {
        const err = new Error(resp?.message || "本机服务拒绝了配对凭据，可能已被撤销");
        err.code = resp?.code || "auth_failed";
        throw err;
      }

      const expectedServerProof = await computeAuthServerProof({
        token,
        serverId: hello.server_id,
        bindingId,
        extensionId,
        serverNonce: hello.server_nonce,
        clientNonce,
        action: "verify",
      });
      if (!constantTimeEqual(expectedServerProof, String(resp.server_proof || ""))) {
        throw new Error("本机服务身份回执校验失败，已阻止信任该连接");
      }

      return {
        ok: true,
        busy: Boolean(resp.busy),
        serverId: hello.server_id,
      };
    } finally {
      try {
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
          ws.close(1000, "done");
        }
      } catch (_) {}
    }
  }

  root.TingBiaoProtocol = {
    PROTOCOL_VERSION,
    DEFAULT_PORT,
    WS_PATH,
    validatePort,
    buildWsUrl,
    buildGuideUrl,
    parsePairCode,
    randomHex,
    sha256Hex,
    hmacSha256Hex,
    constantTimeEqual,
    computePairClientProof,
    computePairServerProof,
    deriveBindingToken,
    computeAuthClientProof,
    computeAuthServerProof,
    openLoopbackWs,
    waitNextJsonMessage,
    pairWithLocalServer,
    verifyLocalServer,
  };
})(typeof self !== "undefined" ? self : window);

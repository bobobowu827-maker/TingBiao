"""Isolated MV3 lifecycle tests executing chrome-extension/background.js + offscreen.js under Node VM.

Covers E15 trial-2 regressions without touching any real browser, user profile, or network:
1. Offscreen initialization does not open/disconnect a throwaway keepalive port.
2. A stale port's onDisconnect (whether connected before or after capture start) cannot reset an active
   capture or clear activeCapture.
3. An unexpected disconnect of the *current* capture's port stops recording & closes offscreen (no zombie capture).
4. Offscreen visibility fallbacks (getContexts -> hasDocument -> clients.matchAll -> offscreen:ping)
   and unconditional safe stop/close even when getContexts returns [].
5. Silence alert (>10s) and recovery update badge/status cleanly while capturing.
6. All source changes on Tab A (SPA pushState, reload, same-origin nav, cross-origin nav, tab close)
   stop & discard tail (or flush on tab_closed) without touching Tab B or muting any tab.
7. Toolbar normal stop & workbench stop_request mute ONLY verified original Tab A (never Tab B),
   flush tail, and clear badge/offscreen; if Tab A already navigated, skip mute & discard tail.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = PROJECT_ROOT / "chrome-extension"


def _run_node_harness(test_body_js: str) -> dict:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not available in PATH")

    harness = f"""
const fs = require("fs");
const vm = require("vm");
const crypto = require("crypto");
const path = require("path");

const EXT_DIR = {json.dumps(str(EXT_DIR))};
const EXT_ID = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const DEFAULT_PORT = 18761;

function cloneVal(v) {{
  return v === undefined ? undefined : JSON.parse(JSON.stringify(v));
}}

function makeEventBus() {{
  const listeners = [];
  return {{
    addListener(fn) {{ listeners.push(fn); }},
    removeListener(fn) {{
      const i = listeners.indexOf(fn);
      if (i >= 0) listeners.splice(i, 1);
    }},
    emit(...args) {{
      for (const fn of [...listeners]) {{
        fn(...args);
      }}
    }},
    listeners,
  }};
}}

function createEnv(opts = {{}}) {{
  const portNum = opts.port || DEFAULT_PORT;
  const storageLocal = {{
    pairingConfig: {{
      port: portNum,
      serverId: "tb_srv_" + "12345678".repeat(4),
      bindingId: "ext_0123456789abcdef",
      token: "ab".repeat(32),
      pairedAt: "2026-12-27T00:00:00Z",
      revoked: false,
    }},
  }};
  const storageSession = {{}};

  const tabsMap = new Map([
    [101, {{ id: 101, url: "http://127.0.0.1:50001/tab-a", status: "complete", mutedInfo: {{ muted: false }} }}],
    [202, {{ id: 202, url: "http://127.0.0.1:50001/tab-b", status: "complete", mutedInfo: {{ muted: false }} }}],
  ]);

  const log = {{
    connectCalls: [],
    offscreenCreateCalls: 0,
    offscreenCloseCalls: 0,
    offscreenStopMsgs: [],
    tabsUpdateCalls: [],
    badgeHistory: [],
    badgeColorHistory: [],
    wsUrls: [],
    wsSent: [],
    wsClosed: 0,
    trackStopped: 0,
    authVerifiedCount: 0,
  }};

  let offscreenOpen = false;
  let offscreenMsgListeners = [];
  let bgMsgListeners = [];
  let bgConnectEvent = makeEventBus();
  let actionClicked = makeEventBus();
  let tabsUpdated = makeEventBus();
  let tabsRemoved = makeEventBus();
  let tabsReplaced = makeEventBus();
  let captureStatus = makeEventBus();
  let onStartup = makeEventBus();
  let onInstalled = makeEventBus();
  let currentBadge = "";
  let currentBadgeColor = "";
  let currentTitle = "";
  let sessionCounter = 0;
  let activeFakeWs = null;
  let activeOffInt16Array = null;
  let activeWorkletOnMessage = null;
  const openPorts = [];

  function makePortPair(name, fromOffscreen = false) {{
    const offDisc = makeEventBus();
    const bgDisc = makeEventBus();
    const bgMsg = makeEventBus();
    const offMsg = makeEventBus();
    let disconnected = false;
    const offPort = {{
      name,
      onDisconnect: offDisc,
      onMessage: offMsg,
      postMessage(m) {{ if (!disconnected) setImmediate(() => bgMsg.emit(cloneVal(m))); }},
      disconnect() {{
        if (disconnected) return;
        disconnected = true;
        setImmediate(() => bgDisc.emit());
      }},
    }};
    const bgPort = {{
      name,
      onDisconnect: bgDisc,
      onMessage: bgMsg,
      postMessage(m) {{ if (!disconnected) setImmediate(() => offMsg.emit(cloneVal(m))); }},
      disconnect() {{
        if (disconnected) return;
        disconnected = true;
        setImmediate(() => offDisc.emit());
      }},
    }};
    const entry = {{ name, offPort, bgPort, fromOffscreen, isDisconnected: () => disconnected }};
    openPorts.push(entry);
    return entry;
  }}

  function dispatchMessage(listeners, msg, sender) {{
    return new Promise((resolve) => {{
      setImmediate(() => {{
        let responded = false;
        const sendResponse = (res) => {{
          if (!responded) {{
            responded = true;
            resolve(cloneVal(res));
          }}
        }};
        let keptOpen = false;
        for (const fn of [...listeners]) {{
          const ret = fn(cloneVal(msg), sender, sendResponse);
          if (ret === true) keptOpen = true;
        }}
        if (!keptOpen && !responded) {{
          resolve(undefined);
        }}
      }});
    }});
  }}

  // Realistic async loopback WebSocket implementing full protocol.js mutual HMAC verification
  class FakeWebSocket {{
    constructor(url) {{
      this.url = url;
      this.readyState = FakeWebSocket.CONNECTING;
      this.binaryType = "arraybuffer";
      this._listeners = {{ open: [], message: [], close: [], error: [] }};
      this.onopen = null;
      this.onmessage = null;
      this.onclose = null;
      this.onerror = null;
      this._serverNonce = "22".repeat(32);
      this._sid = "";
      log.wsUrls.push(url);
      activeFakeWs = this;

      // Deliver "open" first, then "hello" on a subsequent macrotask just like real TCP WebSocket
      setImmediate(() => {{
        if (this.readyState !== FakeWebSocket.CONNECTING) return;
        this.readyState = FakeWebSocket.OPEN;
        this._emit("open", {{}});
        setImmediate(() => {{
          if (this.readyState !== FakeWebSocket.OPEN) return;
          this._emit("message", {{
            data: JSON.stringify({{
              type: "hello",
              protocol: 1,
              server_id: storageLocal.pairingConfig.serverId,
              server_nonce: this._serverNonce,
            }}),
          }});
        }});
      }});
    }}
    addEventListener(type, fn, o) {{
      const wrap = o && o.once
        ? (ev) => {{ this.removeEventListener(type, wrap); fn(ev); }}
        : fn;
      wrap._orig = fn;
      this._listeners[type].push(wrap);
    }}
    removeEventListener(type, fn) {{
      this._listeners[type] = this._listeners[type].filter((f) => f !== fn && f._orig !== fn);
    }}
    _emit(type, ev) {{
      const prop = this["on" + type];
      if (typeof prop === "function") prop(ev);
      for (const fn of [...this._listeners[type]]) fn(ev);
    }}
    send(data) {{
      if (this.readyState !== FakeWebSocket.OPEN) {{
        throw new Error("WebSocket is not open");
      }}
      if (typeof data === "string") {{
        const msg = JSON.parse(data);
        log.wsSent.push(msg);
        if (msg.type === "auth" && msg.action === "capture") {{
          const sid = "s_test_" + (++sessionCounter);
          this._sid = sid;
          const P = bgSandbox.TingBiaoProtocol;
          const cfg = storageLocal.pairingConfig;
          Promise.all([
            P.computeAuthClientProof({{
              token: cfg.token,
              serverId: cfg.serverId,
              bindingId: cfg.bindingId,
              extensionId: EXT_ID,
              serverNonce: this._serverNonce,
              clientNonce: msg.client_nonce,
              action: "capture",
            }}),
            P.computeAuthServerProof({{
              token: cfg.token,
              serverId: cfg.serverId,
              bindingId: cfg.bindingId,
              extensionId: EXT_ID,
              serverNonce: this._serverNonce,
              clientNonce: msg.client_nonce,
              action: "capture",
            }}),
          ]).then(([expectedClientProof, serverProof]) => {{
            if (this.readyState !== FakeWebSocket.OPEN) return;
            if (msg.binding_id !== cfg.bindingId || msg.client_proof !== expectedClientProof) {{
              this._emit("message", {{
                data: JSON.stringify({{
                  type: "error",
                  code: "auth_failed",
                  message: "mock auth proof mismatch",
                }}),
              }});
              this.close(1008, "auth_failed");
              return;
            }}
            log.authVerifiedCount += 1;
            setImmediate(() => {{
              if (this.readyState !== FakeWebSocket.OPEN) return;
              this._emit("message", {{
                data: JSON.stringify({{
                  type: "session_ready",
                  session_id: sid,
                  server_id: cfg.serverId,
                  server_proof: opts.badServerProof ? "" : serverProof,
                  source_label: "扩展收听 · 指定标签页",
                }}),
              }});
            }});
          }});
        }} else if (msg.type === "stop") {{
          setImmediate(() => {{
            if (this.readyState !== FakeWebSocket.OPEN) return;
            this._emit("message", {{
              data: JSON.stringify({{
                type: "stop_ack",
                session_id: this._sid || "",
                reason: "stopped",
              }}),
            }});
          }});
        }}
      }} else {{
        log.wsSent.push({{ type: "binary", byteLength: data.byteLength }});
      }}
    }}
    serverPush(obj) {{
      setImmediate(() => {{
        if (this.readyState !== FakeWebSocket.OPEN) return;
        this._emit("message", {{ data: JSON.stringify(obj) }});
      }});
    }}
    close(code = 1000, reason = "") {{
      if (this.readyState === FakeWebSocket.CLOSED) return;
      this.readyState = FakeWebSocket.CLOSED;
      log.wsClosed += 1;
      setImmediate(() => this._emit("close", {{ code, reason }}));
    }}
  }}
  FakeWebSocket.CONNECTING = 0;
  FakeWebSocket.OPEN = 1;
  FakeWebSocket.CLOSING = 2;
  FakeWebSocket.CLOSED = 3;

  function bootOffscreen() {{
    offscreenMsgListeners = [];
    const offChrome = {{
      runtime: {{
        id: EXT_ID,
        getURL: (p) => `chrome-extension://${{EXT_ID}}/${{p}}`,
        connect({{ name }}) {{
          log.connectCalls.push(name);
          const entry = makePortPair(name, true);
          bgConnectEvent.emit(entry.bgPort);
          return entry.offPort;
        }},
        sendMessage(msg) {{
          return dispatchMessage(bgMsgListeners, msg, {{ id: EXT_ID }});
        }},
        onMessage: {{
          addListener(fn) {{ offscreenMsgListeners.push(fn); }},
        }},
      }},
    }};

    const offSandbox = {{
      chrome: offChrome,
      crypto: crypto.webcrypto,
      TextEncoder,
      WebSocket: FakeWebSocket,
      console,
      setTimeout,
      clearTimeout,
      setInterval,
      clearInterval,
      navigator: {{
        mediaDevices: {{
          async getUserMedia() {{
            const track = {{
              readyState: "live",
              muted: false,
              addEventListener() {{}},
              stop() {{ log.trackStopped += 1; }},
            }};
            return {{
              getAudioTracks: () => [track],
              getVideoTracks: () => [],
              getTracks: () => [track],
            }};
          }},
        }},
      }},
      AudioContext: class {{
        constructor() {{
          this.sampleRate = 16000;
          this.state = "running";
          this.destination = {{}};
          this.audioWorklet = {{ async addModule() {{}} }};
        }}
        async resume() {{}}
        createMediaStreamSource() {{ return {{ connect() {{}}, disconnect() {{}} }}; }}
        createGain() {{ return {{ gain: {{ value: 0 }}, connect() {{}}, disconnect() {{}} }}; }}
        async close() {{}}
      }},
      AudioWorkletNode: class {{
        constructor() {{
          this.port = {{
            set onmessage(fn) {{ activeWorkletOnMessage = fn; }},
            get onmessage() {{ return activeWorkletOnMessage; }},
          }};
        }}
        connect() {{}}
        disconnect() {{}}
      }},
    }};
    offSandbox.self = offSandbox;
    const offCtx = vm.createContext(offSandbox);
    vm.runInContext(fs.readFileSync(path.join(EXT_DIR, "protocol.js"), "utf8"), offCtx);
    vm.runInContext(fs.readFileSync(path.join(EXT_DIR, "offscreen.js"), "utf8"), offCtx);
    activeOffInt16Array = vm.runInContext("Int16Array", offCtx);
    offscreenOpen = true;
  }}

  const bgChrome = {{
    runtime: {{
      id: EXT_ID,
      lastError: null,
      getURL: (p) => `chrome-extension://${{EXT_ID}}/${{p}}`,
      async getContexts() {{
        if (opts.hideFromGetContexts) return [];
        return offscreenOpen ? [{{ contextType: "OFFSCREEN_DOCUMENT", documentUrl: `chrome-extension://${{EXT_ID}}/offscreen.html` }}] : [];
      }},
      onConnect: bgConnectEvent,
      onStartup,
      onInstalled,
      onMessage: {{
        addListener(fn) {{ bgMsgListeners.push(fn); }},
      }},
      sendMessage(msg) {{
        if (msg && msg.target === "offscreen") {{
          if (msg.type === "offscreen:stop") {{
            log.offscreenStopMsgs.push(cloneVal(msg));
          }}
          if (!offscreenOpen) {{
            return Promise.reject(new Error("Could not establish connection. Receiving end does not exist."));
          }}
          return dispatchMessage(offscreenMsgListeners, msg, {{ id: EXT_ID }});
        }}
        return Promise.resolve(undefined);
      }},
      async openOptionsPage() {{}},
    }},
    storage: {{
      local: {{
        async get(keys) {{
          const out = {{}};
          for (const k of keys) {{
            if (Object.prototype.hasOwnProperty.call(storageLocal, k)) {{
              out[k] = cloneVal(storageLocal[k]);
            }}
          }}
          return out;
        }},
        async set(obj) {{
          for (const [k, v] of Object.entries(obj)) {{
            storageLocal[k] = cloneVal(v);
          }}
        }},
      }},
      session: {{
        async get(keys) {{
          const out = {{}};
          for (const k of keys) {{
            if (Object.prototype.hasOwnProperty.call(storageSession, k)) {{
              out[k] = cloneVal(storageSession[k]);
            }}
          }}
          return out;
        }},
        async set(obj) {{
          for (const [k, v] of Object.entries(obj)) {{
            storageSession[k] = cloneVal(v);
          }}
        }},
        async remove(key) {{
          delete storageSession[key];
        }},
      }},
    }},
    action: {{
      onClicked: actionClicked,
      async setBadgeText({{ text }}) {{
        currentBadge = text;
        log.badgeHistory.push(text);
      }},
      async setBadgeBackgroundColor({{ color }}) {{
        currentBadgeColor = color;
        log.badgeColorHistory.push(color);
      }},
      async setTitle({{ title }}) {{ currentTitle = title; }},
    }},
    tabCapture: {{
      onStatusChanged: captureStatus,
      getCapturedTabs: async () => offscreenOpen && storageSession.activeCapture
        ? [{{ tabId: storageSession.activeCapture.targetTabId, status: "active" }}] : [],
      getMediaStreamId({{ targetTabId }}, cb) {{
        setImmediate(() => cb("stream_" + targetTabId));
      }},
    }},
    offscreen: {{
      hasDocument: opts.hideFromHasDocument ? undefined : async () => offscreenOpen,
      async createDocument() {{
        log.offscreenCreateCalls += 1;
        if (offscreenOpen) throw new Error("Only a single offscreen document may be created.");
        bootOffscreen();
      }},
      async closeDocument() {{
        log.offscreenCloseCalls += 1;
        if (!offscreenOpen) throw new Error("No current offscreen document.");
        offscreenOpen = false;
        offscreenMsgListeners = [];
        activeWorkletOnMessage = null;
        activeOffInt16Array = null;
        // Closing an offscreen document disconnects all ports created by it
        for (const p of openPorts) {{
          if (p.fromOffscreen && !p.isDisconnected()) {{
            p.offPort.disconnect();
          }}
        }}
      }},
    }},
    tabs: {{
      onUpdated: tabsUpdated,
      onRemoved: tabsRemoved,
      onReplaced: tabsReplaced,
      async get(tabId) {{
        const t = tabsMap.get(tabId);
        if (!t) throw new Error("No tab with id: " + tabId);
        return cloneVal(t);
      }},
      async update(tabId, props) {{
        log.tabsUpdateCalls.push({{ tabId, props: cloneVal(props) }});
        const t = tabsMap.get(tabId);
        if (t && typeof props.muted === "boolean") {{
          t.mutedInfo = {{ muted: props.muted }};
        }}
        return cloneVal(t);
      }},
    }},
  }};

  const bgSandbox = {{
    chrome: bgChrome,
    crypto: crypto.webcrypto,
    TextEncoder,
    WebSocket: FakeWebSocket,
    console,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    clients: opts.hideFromClients
      ? undefined
      : {{
          async matchAll() {{
            return offscreenOpen ? [{{ url: `chrome-extension://${{EXT_ID}}/offscreen.html` }}] : [];
          }},
        }},
    importScripts(file) {{
      vm.runInNewContext(fs.readFileSync(path.join(EXT_DIR, file), "utf8"), bgSandbox);
    }},
  }};
  bgSandbox.self = bgSandbox;
  vm.runInNewContext(fs.readFileSync(path.join(EXT_DIR, "background.js"), "utf8"), bgSandbox);

  function snapshot() {{
    return {{
      uiStatus: storageLocal.uiStatus || null,
      activeCapture: storageSession.activeCapture || null,
      badge: currentBadge,
      badgeColor: currentBadgeColor,
      offscreenOpen,
      connectCalls: log.connectCalls,
      wsUrls: log.wsUrls,
      wsSentTypes: log.wsSent.map((m) => m.type),
      tabsUpdateCalls: log.tabsUpdateCalls,
    }};
  }}

  async function waitFor(predicate, label, timeoutMs = 3000) {{
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {{
      if (predicate()) return;
      await new Promise((r) => setTimeout(r, 10));
    }}
    throw new Error(
      `Timed out waiting for [${{label}}] after ${{timeoutMs}}ms. State: ` +
        JSON.stringify(snapshot())
    );
  }}

  async function syncWorkerQueue() {{
    // options:getState runs through background.js enqueueOp, acting as a deterministic barrier
    // that resolves strictly AFTER all previously queued events/ops have completed.
    return dispatchMessage(bgMsgListeners, {{ type: "options:getState" }}, {{ id: EXT_ID }});
  }}

  function feedWorkletChunks(count, amplitude = 5000) {{
    if (!activeOffInt16Array || !activeWorkletOnMessage) {{
      throw new Error("feedWorkletChunks called when offscreen worklet is not active");
    }}
    // Allocate Int16Array in offscreen VM's own realm so `buf instanceof ArrayBuffer` is true
    const OffInt16Array = activeOffInt16Array;
    for (let c = 0; c < count; c++) {{
      const pcm = new OffInt16Array(1600);
      pcm.fill(amplitude);
      activeWorkletOnMessage({{ data: pcm.buffer }});
    }}
  }}

  return {{
    storageLocal,
    storageSession,
    tabsMap,
    log,
    openPorts,
    get offscreenOpen() {{ return offscreenOpen; }},
    get badge() {{ return currentBadge; }},
    get badgeColor() {{ return currentBadgeColor; }},
    get title() {{ return currentTitle; }},
    get activeWs() {{ return activeFakeWs; }},
    actionClicked,
    tabsUpdated,
    tabsRemoved,
    tabsReplaced,
    captureStatus,
    bgConnectEvent,
    bgMsgListeners,
    dispatchBgMessage: (m) => dispatchMessage(bgMsgListeners, m, {{ id: EXT_ID }}),
    makePortPair,
    waitFor,
    syncWorkerQueue,
    feedWorkletChunks,
    snapshot,
  }};
}}

(async () => {{
  {test_body_js}
}})().catch((err) => {{
  console.error(err && err.stack ? err.stack : err);
  process.exit(1);
}});
"""
    proc = subprocess.run([node_bin, "-e", harness], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"Node lifecycle harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip())


def test_room_number_sent_only_from_selected_tab_once_after_server_proof():
    cases = _run_node_harness(
        r"""
const results = [];
for (const [url, badServerProof] of [
    ["https://live.bilibili.com/1234567890?token=ShouldNeverLeak#abc"],
    ["https://live.bilibili.com/h5/0006/?spm_id_from=ShouldNeverLeak"],
    ["https://live.bilibili.com/123", true],
    ["https://live.bilibili.com/0"],
    ["https://live.bilibili.com/1234567890123"],
    ["https://live.bilibili.com/123/456"],
    ["https://live.bilibili.com.evil.test/123"],
    ["https://live.bilibili.com@evil.test/123"],
    ["https://live.bilibili.com:8000/123"],
    ["https://www.bilibili.com/video/123?room_id=456"],
]) {
  const env = createEnv({badServerProof});
  await env.syncWorkerQueue();
  Object.assign(env.tabsMap.get(101), {url, title: "ShouldNeverLeak"});
  env.tabsMap.get(202).url = "https://live.bilibili.com/99988877";
  env.actionClicked.emit(env.tabsMap.get(101));
  await env.syncWorkerQueue();
  const sent = env.log.wsSent;
  const wire = JSON.stringify(sent);
  results.push({
    state: env.storageLocal.uiStatus.status,
    rooms: sent.filter(x => x.type === "bilibili_room"),
    leaks: /ShouldNeverLeak|99988877|live\.bilibili\.com/.test(wire),
    authFields: Object.keys(sent[0]).sort(),
    order: sent.map(x => x.type),
  });
  if (!badServerProof) {
    env.actionClicked.emit(env.tabsMap.get(101));
    await env.syncWorkerQueue();
  }
}
console.log(JSON.stringify(results));
"""
    )
    for i, result in enumerate(cases):
        assert result["state"] == ("error" if i == 2 else "capturing")
        assert not result["leaks"]
        assert result["authFields"] == sorted([
            "type", "action", "binding_id", "client_nonce", "client_proof", "sample_rate", "fmt"
        ])
        if i in (0, 1):
            assert result["order"] == ["auth", "bilibili_room"]
            assert result["rooms"] == [{"type": "bilibili_room", "room_id": ("1234567890", "6")[i]}]
        else:
            assert result["rooms"] == []


def test_startup_single_bound_port_and_stale_port_cannot_kill_active_capture():
    res = _run_node_harness(
        """
const env = createEnv();
await env.syncWorkerQueue();

// Pre-existing stale port connected BEFORE capture starts (exact E15 trial-2 race pattern)
const preStale = env.makePortPair("tingbiao-offscreen:pre_stale_cap");
env.bgConnectEvent.emit(preStale.bgPort);

// Start capture on Tab A (101)
env.actionClicked.emit(env.tabsMap.get(101));
await env.waitFor(
  () =>
    env.storageLocal.uiStatus?.status === "capturing" &&
    env.badge === "录" &&
    Boolean(env.storageSession.activeCapture?.captureId) &&
    Boolean(env.storageSession.activeCapture?.sessionId) &&
    env.log.connectCalls.length === 1,
  "Tab A capture started with single bound port"
);

const afterStartStatus = env.storageLocal.uiStatus.status;
const afterStartBadge = env.badge;
const connectCount = env.log.connectCalls.length;
const activeCapId = env.storageSession.activeCapture.captureId;
const wsUrl = env.log.wsUrls[0];

// 1. Pre-existing stale port disconnects AFTER capture #1 started -> MUST NOT disturb capture #1
preStale.offPort.disconnect();
// 2. Late stale port connects & disconnects while capture #1 is active -> MUST be rejected cleanly
const lateStale = env.makePortPair("tingbiao-offscreen:late_stale_cap");
env.bgConnectEvent.emit(lateStale.bgPort);
lateStale.offPort.disconnect();
await env.syncWorkerQueue();

const afterStaleStatus = env.storageLocal.uiStatus.status;
const afterStaleBadge = env.badge;
const afterStaleCap = env.storageSession.activeCapture;

// 3. Now disconnect the *current* active capture's real port (unexpected offscreen crash)
const livePort = env.openPorts.find((p) => p.name === "tingbiao-offscreen:" + activeCapId);
if (!livePort) {
  throw new Error("Expected live bound port for captureId=" + activeCapId);
}
livePort.offPort.disconnect();
await env.waitFor(
  () =>
    env.storageLocal.uiStatus?.status === "stopped" &&
    env.badge === "" &&
    !env.storageSession.activeCapture &&
    !env.offscreenOpen,
  "Active port crash cleanly stops capture and closes offscreen"
);

console.log(JSON.stringify({
  wsUrl,
  authVerifiedCount: env.log.authVerifiedCount,
  afterStartStatus,
  afterStartBadge,
  connectCount,
  afterStaleStatus,
  afterStaleBadge,
  afterStaleCapPresent: Boolean(afterStaleCap && afterStaleCap.captureId === activeCapId),
  afterCrashStatus: env.storageLocal.uiStatus.status,
  afterCrashBadge: env.badge,
  afterCrashCap: env.storageSession.activeCapture || null,
  afterCrashOffscreenOpen: env.offscreenOpen,
  afterCrashCloseCalls: env.log.offscreenCloseCalls,
  tabsUpdateCount: env.log.tabsUpdateCalls.length,
}));
"""
    )
    assert res["wsUrl"] == "ws://127.0.0.1:18761/ws/extension-audio"
    assert res["authVerifiedCount"] == 1
    assert res["afterStartStatus"] == "capturing"
    assert res["afterStartBadge"] == "录"
    assert res["connectCount"] == 1
    assert res["afterStaleStatus"] == "capturing"
    assert res["afterStaleBadge"] == "录"
    assert res["afterStaleCapPresent"] is True
    assert res["afterCrashStatus"] == "stopped"
    assert res["afterCrashBadge"] == ""
    assert res["afterCrashCap"] is None
    assert res["afterCrashOffscreenOpen"] is False
    assert res["afterCrashCloseCalls"] >= 1
    assert res["tabsUpdateCount"] == 0


def test_control_port_rebind_does_not_reopen_media_and_watches_subsequent_loss():
    res = _run_node_harness(
        """
const env = createEnv();
await env.syncWorkerQueue();
env.actionClicked.emit(env.tabsMap.get(101));
await env.waitFor(() => env.badge === "录" && env.log.connectCalls.length === 1, "first port");
const sid = env.storageSession.activeCapture.sessionId;
const first = env.openPorts.find(p => p.fromOffscreen);
first.bgPort.disconnect();
await env.waitFor(() => env.log.connectCalls.length === 2, "reconnected control channel");
const fresh = env.openPorts.find(p => p.fromOffscreen && !p.isDisconnected());
const sameSession = env.storageSession.activeCapture.sessionId === sid;
env.feedWorkletChunks(12);
fresh.offPort.disconnect();
await env.waitFor(() => !env.offscreenOpen && !env.storageSession.activeCapture && env.badge === "", "clean stop");
console.log(JSON.stringify({
  sameSession,
  sameName: first.name === fresh.name,
  streams: env.log.wsUrls.length,
  documents: env.log.offscreenCreateCalls,
  recorded: env.log.wsSent.filter(m => m.type === "binary").length,
  mutedTabs: env.log.tabsUpdateCalls.length,
}));
"""
    )
    assert res == {"sameSession": True, "sameName": True, "streams": 1, "documents": 1,
                   "recorded": 4, "mutedTabs": 0}


def test_delayed_capture_ended_event_cannot_stop_new_session_on_same_tab():
    res = _run_node_harness(
        """
const env = createEnv();
await env.syncWorkerQueue();
env.actionClicked.emit(env.tabsMap.get(101));
await env.waitFor(() => env.badge === "录", "first recording");
const first = env.storageSession.activeCapture.captureId;
env.captureStatus.emit({ tabId: 101, status: "stopped" });
env.actionClicked.emit(env.tabsMap.get(101));
await env.waitFor(() => env.badge === "" && !env.storageSession.activeCapture, "first stop");
env.actionClicked.emit(env.tabsMap.get(101));
await env.waitFor(() => env.badge === "录", "second recording");
const second = env.storageSession.activeCapture.captureId;
env.captureStatus.emit({ tabId: 202, status: "error" });
env.captureStatus.emit({ tabId: 101, status: "stopped" });
await new Promise(r => setTimeout(r, 700));
await env.syncWorkerQueue();
const active = env.storageSession.activeCapture?.captureId === second && env.badge === "录";
env.actionClicked.emit(env.tabsMap.get(101));
await env.waitFor(() => !env.offscreenOpen, "second stop");
console.log(JSON.stringify({distinct: first !== second, active, streams: env.log.wsUrls.length}));
"""
    )
    assert res == {"distinct": True, "active": True, "streams": 2}


def test_hidden_getcontexts_still_stops_and_closes_offscreen_and_silence_recovers():
    res = _run_node_harness(
        """
const env = createEnv({ hideFromGetContexts: true, hideFromHasDocument: true, hideFromClients: true });
await env.syncWorkerQueue();

env.actionClicked.emit(env.tabsMap.get(101));
await env.waitFor(
  () =>
    env.storageLocal.uiStatus?.status === "capturing" &&
    env.badge === "录" &&
    Boolean(env.storageSession.activeCapture?.captureId) &&
    Boolean(env.storageSession.activeCapture?.sessionId),
  "Tab A capture started with hidden getContexts/hasDocument/clients"
);

const capId = env.storageSession.activeCapture.captureId;
const sid = env.storageSession.activeCapture.sessionId;

// Silence alert (>10s) and recovery
await env.dispatchBgMessage({ type: "offscreen:silence", captureId: capId, sessionId: sid, silenceAlert: true, silentSec: 11 });
await env.waitFor(
  () => env.badge === "静" && env.storageLocal.uiStatus?.silenceAlert === true,
  "silence alert badge and state activated"
);
const badgeSilent = env.badge;
const flagSilent = env.storageLocal.uiStatus.silenceAlert;

await env.dispatchBgMessage({ type: "offscreen:silence", captureId: capId, sessionId: sid, silenceAlert: false, silentSec: 0 });
await env.waitFor(
  () => env.badge === "录" && env.storageLocal.uiStatus?.silenceAlert === false,
  "silence alert recovered back to capturing badge"
);
const badgeRecovered = env.badge;
const flagRecovered = env.storageLocal.uiStatus.silenceAlert;

// Feed 12 chunks (4 sent immediately, 8 held in ~800ms tail buffer)
env.feedWorkletChunks(12, 4000);
const binaryBeforeStop = env.log.wsSent.filter((m) => m.type === "binary").length;

// Normal stop even though getContexts/hasDocument/clients all hide offscreen
// User clicks toolbar icon while focused on Tab B (202) -> MUST still mute only Tab A (101)
env.actionClicked.emit(env.tabsMap.get(202));
await env.waitFor(
  () =>
    env.storageLocal.uiStatus?.status === "stopped" &&
    env.badge === "" &&
    !env.offscreenOpen &&
    !env.storageSession.activeCapture,
  "normal toolbar stop flushed tail, muted Tab A, and closed offscreen"
);

const binaryAfterStop = env.log.wsSent.filter((m) => m.type === "binary").length;

console.log(JSON.stringify({
  badgeSilent,
  flagSilent,
  badgeRecovered,
  flagRecovered,
  binaryBeforeStop,
  binaryAfterStop,
  finalStatus: env.storageLocal.uiStatus.status,
  finalBadge: env.badge,
  offscreenOpen: env.offscreenOpen,
  tabsUpdateCalls: env.log.tabsUpdateCalls,
  tabAMuted: env.tabsMap.get(101).mutedInfo.muted,
  tabBMuted: env.tabsMap.get(202).mutedInfo.muted,
}));
"""
    )
    assert res["badgeSilent"] == "静"
    assert res["flagSilent"] is True
    assert res["badgeRecovered"] == "录"
    assert res["flagRecovered"] is False
    assert res["binaryBeforeStop"] == 4
    assert res["binaryAfterStop"] == 12  # Full 800ms tail flushed on normal stop
    assert res["finalStatus"] == "stopped"
    assert res["finalBadge"] == ""
    assert res["offscreenOpen"] is False
    assert res["tabsUpdateCalls"] == [{"tabId": 101, "props": {"muted": True}}]
    assert res["tabAMuted"] is True
    assert res["tabBMuted"] is False


def test_source_changes_discard_tail_and_never_mute_or_affect_tab_b():
    res = _run_node_harness(
        """
async function runCase(kind) {
  const env = createEnv({ hideFromGetContexts: true });
  await env.syncWorkerQueue();

  env.actionClicked.emit(env.tabsMap.get(101));
  await env.waitFor(
    () =>
      env.storageLocal.uiStatus?.status === "capturing" &&
      env.badge === "录" &&
      Boolean(env.storageSession.activeCapture?.sessionId),
    `capture started for ${kind}`
  );

  // Feed 10 chunks: 2 sent, 8 held in tail buffer
  env.feedWorkletChunks(10, 4000);
  const sentBefore = env.log.wsSent.filter((m) => m.type === "binary").length;

  // Noise on Tab B MUST NOT stop Tab A
  env.tabsUpdated.emit(
    202,
    { status: "loading", url: "http://127.0.0.1:50001/tab-b-nav" },
    { id: 202, url: "http://127.0.0.1:50001/tab-b-nav", status: "loading" }
  );
  env.tabsRemoved.emit(202);
  await env.syncWorkerQueue();
  const stillCapturingAfterB =
    env.storageLocal.uiStatus?.status === "capturing" && env.badge === "录";

  // Trigger source change on Tab A
  if (kind === "spa_pushstate") {
    const newUrl = "http://127.0.0.1:50001/nav-spa-route";
    env.tabsMap.get(101).url = newUrl;
    env.tabsUpdated.emit(101, { url: newUrl }, env.tabsMap.get(101));
  } else if (kind === "reload") {
    env.tabsMap.get(101).status = "loading";
    env.tabsUpdated.emit(101, { status: "loading" }, env.tabsMap.get(101));
  } else if (kind === "cross_origin") {
    env.tabsMap.get(101).url = undefined;
    env.tabsUpdated.emit(101, {}, env.tabsMap.get(101));
  } else if (kind === "tab_close") {
    env.tabsMap.delete(101);
    env.tabsRemoved.emit(101);
  }

  await env.waitFor(
    () =>
      env.storageLocal.uiStatus?.status === "stopped" &&
      env.badge === "" &&
      !env.offscreenOpen &&
      !env.storageSession.activeCapture,
    `source change [${kind}] stopped capture cleanly`
  );

  const sentAfter = env.log.wsSent.filter((m) => m.type === "binary").length;
  const stopMsg = env.log.wsSent.find((m) => m.type === "stop") || null;
  return {
    kind,
    stillCapturingAfterB,
    sentBefore,
    sentAfter,
    stopMsg,
    status: env.storageLocal.uiStatus.status,
    badge: env.badge,
    offscreenOpen: env.offscreenOpen,
    tabsUpdateCount: env.log.tabsUpdateCalls.length,
  };
}

const results = {};
for (const k of ["spa_pushstate", "reload", "cross_origin", "tab_close"]) {
  results[k] = await runCase(k);
}
console.log(JSON.stringify(results));
"""
    )
    for nav_kind in ("spa_pushstate", "reload", "cross_origin"):
        r = res[nav_kind]
        assert r["stillCapturingAfterB"] is True
        assert r["sentBefore"] == 2
        assert r["sentAfter"] == 2  # Tail ~800ms strictly DISCARDED
        assert r["stopMsg"] is not None
        assert r["stopMsg"]["discard_tail"] is True
        assert r["status"] == "stopped"
        assert r["badge"] == ""
        assert r["offscreenOpen"] is False
        assert r["tabsUpdateCount"] == 0

    rc = res["tab_close"]
    assert rc["stillCapturingAfterB"] is True
    assert rc["sentAfter"] == 10  # Tab closed cleanly flushes tail
    assert rc["stopMsg"]["reason_code"] == "tab_closed"
    assert rc["status"] == "stopped"
    assert rc["badge"] == ""
    assert rc["offscreenOpen"] is False
    assert rc["tabsUpdateCount"] == 0


def test_workbench_stop_request_mutes_original_a_only_and_skips_mute_if_navigated():
    res = _run_node_harness(
        """
// Case 1: Tab A still on original URL -> workbench stop_request mutes A only and flushes tail
const env1 = createEnv();
await env1.syncWorkerQueue();
env1.actionClicked.emit(env1.tabsMap.get(101));
await env1.waitFor(
  () =>
    env1.storageLocal.uiStatus?.status === "capturing" &&
    env1.badge === "录" &&
    Boolean(env1.storageSession.activeCapture?.sessionId),
  "case1 capture started"
);
env1.feedWorkletChunks(10, 4000);
const sid1 = env1.storageSession.activeCapture.sessionId;
env1.activeWs.serverPush({
  type: "stop_request",
  session_id: sid1,
  reason_code: "workbench_stop",
  flush_tail: true,
});
await env1.waitFor(
  () =>
    env1.storageLocal.uiStatus?.status === "stopped" &&
    env1.badge === "" &&
    !env1.offscreenOpen &&
    !env1.storageSession.activeCapture,
  "case1 workbench stop_request finished"
);

// Case 2: Tab A already navigated right before stop_request -> MUST NOT mute and MUST discard tail
const env2 = createEnv();
await env2.syncWorkerQueue();
env2.actionClicked.emit(env2.tabsMap.get(101));
await env2.waitFor(
  () =>
    env2.storageLocal.uiStatus?.status === "capturing" &&
    env2.badge === "录" &&
    Boolean(env2.storageSession.activeCapture?.sessionId),
  "case2 capture started"
);
env2.feedWorkletChunks(10, 4000);
const sid2 = env2.storageSession.activeCapture.sessionId;
env2.tabsMap.get(101).url = "http://127.0.0.1:50001/different-page";
env2.activeWs.serverPush({
  type: "stop_request",
  session_id: sid2,
  reason_code: "workbench_stop",
  flush_tail: true,
});
await env2.waitFor(
  () =>
    env2.storageLocal.uiStatus?.status === "stopped" &&
    env2.badge === "" &&
    !env2.offscreenOpen &&
    !env2.storageSession.activeCapture,
  "case2 navigated workbench stop_request finished"
);

console.log(JSON.stringify({
  case1: {
    binarySent: env1.log.wsSent.filter((m) => m.type === "binary").length,
    stopMsg: env1.log.wsSent.find((m) => m.type === "stop") || null,
    tabsUpdateCalls: env1.log.tabsUpdateCalls,
    tabAMuted: env1.tabsMap.get(101).mutedInfo.muted,
    tabBMuted: env1.tabsMap.get(202).mutedInfo.muted,
    status: env1.storageLocal.uiStatus.status,
    badge: env1.badge,
    offscreenOpen: env1.offscreenOpen,
  },
  case2: {
    binarySent: env2.log.wsSent.filter((m) => m.type === "binary").length,
    stopMsg: env2.log.wsSent.find((m) => m.type === "stop") || null,
    tabsUpdateCalls: env2.log.tabsUpdateCalls,
    tabAMuted: env2.tabsMap.get(101).mutedInfo.muted,
    status: env2.storageLocal.uiStatus.status,
    badge: env2.badge,
    offscreenOpen: env2.offscreenOpen,
  },
}));
"""
    )
    c1 = res["case1"]
    assert c1["binarySent"] == 10
    assert c1["stopMsg"]["reason_code"] == "workbench_stop"
    assert c1["stopMsg"]["discard_tail"] is False
    assert c1["tabsUpdateCalls"] == [{"tabId": 101, "props": {"muted": True}}]
    assert c1["tabAMuted"] is True
    assert c1["tabBMuted"] is False
    assert c1["status"] == "stopped"
    assert c1["badge"] == ""
    assert c1["offscreenOpen"] is False

    c2 = res["case2"]
    assert c2["binarySent"] == 2  # Tail discarded!
    assert c2["stopMsg"]["reason_code"] == "navigation"
    assert c2["stopMsg"]["discard_tail"] is True
    assert c2["tabsUpdateCalls"] == []  # Did NOT mute navigated tab!
    assert c2["tabAMuted"] is False
    assert c2["status"] == "stopped"
    assert c2["badge"] == ""
    assert c2["offscreenOpen"] is False
